"""Serveur : WebSocket pour les joueurs, fichiers du client web, boucle de simulation."""

import asyncio
import http
import json
import os
import pathlib
import shutil
import time

import torch
import websockets

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu
from ..art import Art
from ..game.partie import Partie
from ..game.profile import Profile
from ..game.telemetry import Telemetry
from ..game.view import View, _to_bytes
from ..sim.carte import MAPS_DIR, MODIFIERS, RANDOM, list_maps, map_info
from ..sim.world import World
from websockets.datastructures import Headers
from websockets.http11 import Response

WEB_DIR = pathlib.Path(__file__).resolve().parents[2] / "web"
WEB_FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
             "/style.css": ("style.css", "text/css; charset=utf-8")}


# ───────────────────────────── Serveur ─────────────────────────────
class Client:
    def __init__(self, ws, view):
        self.ws, self.view = ws, view
        self.frame, self.ready = None, asyncio.Event()
        self.confirm = (None, 0.0)          # commande qui efface le monde, en attente de son second appui (commande, échéance)


class Server:
    def __init__(self, args, device):
        self.args, self.dev = args, device
        self.world = World(device, args.capacity, args.min_agents, args.map)
        self.art = Art(device)
        self.clients = {}
        self.commands = asyncio.Queue()
        self.gpu_info = ""
        self.step_ms = 0.0
        self.paused, self.speed, self.credit = False, SPEEDS.index(1), 0.0
        self.timelapse, self.shots = args.timelapse, 0
        self.next_shot = self.next_save = time.monotonic()
        self.next_save += args.autosave * 60
        self.last_stats = 0
        self.profiles = {}                  # pseudo -> Profile : le personnage survit aux déconnexions et aux redémarrages
        try:
            with open(PLAYERS_FILE, encoding="utf-8") as f:
                self.profiles = {str(name)[:16]: Profile(data) for name, data in json.load(f).items()}
        except (OSError, ValueError, AttributeError):
            pass
        # Partie (défaut, sauf --libre) : monde en ère glaciaire, une quête par joueur, télémétrie
        self.partie_mode = bool(getattr(args, "partie", False))
        self.telemetry = Telemetry(TELEMETRY_FILE)                 # en partie comme en survie libre
        if self.partie_mode:
            self.world.scenario = PARTIE_SCENARIO
            self.world.reset()

    def profile(self, name):
        """Profil d'un pseudo, avec son numéro de lignée : la lignée suit le pseudo, pas la place de connexion."""
        p = self.profiles.get(name)
        if p is None:
            p = self.profiles[name] = Profile()
        if not p.lid:
            p.lid = max((q.lid for q in self.profiles.values()), default=0) + 1
        return p

    def save_profiles(self):
        with open(PLAYERS_FILE + ".tmp", "w", encoding="utf-8") as f:
            json.dump({name: p.data() for name, p in self.profiles.items()}, f, ensure_ascii=False)
        os.replace(PLAYERS_FILE + ".tmp", PLAYERS_FILE)

    # ───────────────────────────── Connexions ─────────────────────────────
    def http(self, connection, request):
        """Une requête HTTP ordinaire reçoit un fichier du client web ; une demande WebSocket suit son cours."""
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        path = request.path.split("?")[0]
        if path.startswith("/maps/") and path.endswith(".png") and path[6:-4] in list_maps():   # miniature d'une carte connue
            body = (MAPS_DIR / path[6:]).read_bytes()
            return Response(200, "OK", Headers([("Content-Type", "image/png"), ("Content-Length", str(len(body))),
                                                ("Cache-Control", "no-cache")]), body)
        name, kind = WEB_FILES.get(path, (None, None))
        if name is None:                               # rien d'autre n'est servi : pas d'accès au disque par l'URL
            return connection.respond(http.HTTPStatus.NOT_FOUND, "introuvable\n")
        try:
            body = (WEB_DIR / name).read_text(encoding="utf-8")   # relu à chaque requête : rafraîchir le navigateur suffit
        except OSError:
            return connection.respond(http.HTTPStatus.INTERNAL_SERVER_ERROR, "client web absent : %s\n" % WEB_DIR)
        response = connection.respond(http.HTTPStatus.OK, body)
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = kind
        response.headers["Cache-Control"] = "no-cache"
        return response

    async def _sender(self, client):
        """Envoie toujours la frame la plus récente : un client lent saute des frames au lieu de bloquer."""
        while True:
            await client.ready.wait()
            client.ready.clear()
            await client.ws.send(client.frame)

    async def handler(self, ws):
        used = {c.view.pid for c in self.clients.values()}
        pid = next(i for i in range(1, len(used) + 2) if i not in used)
        client = Client(ws, View(self.world, self.art, pid))
        client.view.profile = self.profile(client.view.name)
        if self.partie_mode:
            client.view.partie = Partie(client.view, self.telemetry)
        else:
            client.view.telemetry = self.telemetry
        self.clients[ws] = client
        sender = asyncio.create_task(self._sender(client))
        try:
            async for msg in ws:
                if isinstance(msg, str) and len(msg) < 96:      # entrée réseau : on borne et on valide
                    await self.commands.put((client, msg.strip()))
        except websockets.ConnectionClosed:
            pass
        finally:
            sender.cancel()
            client.view.release()
            if client.view.partie is not None:
                client.view.partie.disconnect()
            elif client.view.spawned:
                client.view._log("deconnexion", issue="en_cours")
            del self.clients[ws]
            self.save_profiles()

    async def _gpu_monitor(self):
        """Température / charge / puissance via nvidia-smi (si présent), sans bloquer la boucle."""
        if self.dev.type != "cuda" or not shutil.which("nvidia-smi"):
            return
        while True:
            try:
                p = await asyncio.create_subprocess_exec(
                    "nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
                out, _ = await asyncio.wait_for(p.communicate(), 5)
                v = [s.strip() for s in out.decode().splitlines()[0].split(",")]
                parts = []
                for val, unit in zip(v, ("°C", "%", "W")):
                    try:
                        parts.append("%.0f%s" % (float(val), unit))
                    except ValueError:      # "[N/A]" sur certaines plateformes à mémoire unifiée
                        pass
                self.gpu_info = " ".join(parts)
            except Exception:
                self.gpu_info = ""
            await asyncio.sleep(2)

    # ───────────────────────────── Commandes ─────────────────────────────
    def _say(self, text):
        for c in self.clients.values():
            c.view.message = text

    def _command(self, client, text):
        """Applique une commande d'un client ; renvoie True pour un WARP."""
        parts = text.split()
        if not parts:
            return False
        cmd, args, view, w = parts[0].upper(), parts[1:], client.view, self.world
        if view.partie is not None:
            view.partie.count(args[2].upper() if cmd == "AT" and len(args) == 3 else cmd)
        if self.partie_mode and cmd in ("FASTER", "SLOWER", "WARP", "SCENARIO", "LOAD", "NEXTMAP"):
            view.message = "%s : verrouillé pendant les parties (les mesures doivent rester comparables)" % cmd
            return False
        if self.partie_mode and cmd == "SPONSOR":               # parrainer un sauvage le ferait entrer dans la lignée
            view.message = "PARRAINER : impossible pendant les parties, ta lignée ne grandit que par ses naissances"
            return False
        if cmd == "PARTIE":
            return self._new_partie(client)
        if cmd == "HELLO" and len(args) == 3 and args[1].isdigit() and args[2].isdigit():
            view.resize(int(args[1]), int(args[2]), True)
        elif cmd == "SIZE" and len(args) == 2 and args[0].isdigit() and args[1].isdigit():
            view.resize(int(args[0]), int(args[1]), False)
        elif cmd == "MOVE" and len(args) == 2 and all(a in ("-1", "0", "1") for a in args):
            view.move(int(args[0]), int(args[1]))
        elif cmd == "PAUSE":
            self.paused = not self.paused
        elif cmd in ("FASTER", "SLOWER"):
            self.speed = min(max(self.speed + (1 if cmd == "FASTER" else -1), 0), len(SPEEDS) - 1)
        elif cmd == "WARP":
            return True
        elif cmd in ("RESET", "LOAD", "SCENARIO", "NEXTMAP"):
            # Le monde est partagé : une seule touche ne doit pas effacer la partie de tout le monde
            now = time.monotonic()
            maps = [RANDOM] + list_maps()
            nxt = maps[(maps.index(w.map_id) + 1) % len(maps)] if w.map_id in maps else maps[0]
            if client.confirm[0] != cmd or now > client.confirm[1]:
                client.confirm = (cmd, now + CONFIRM_SECONDS)
                view.message = "%s : appuie encore dans les %d s pour confirmer (%s, pour tous les joueurs)" % (
                    cmd, CONFIRM_SECONDS, {"RESET": "nouveau monde", "LOAD": "retour à la dernière sauvegarde",
                                           "SCENARIO": "nouveau monde, scénario suivant",
                                           "NEXTMAP": "nouveau monde sur la carte « %s »" % map_info(nxt)["name"]}[cmd])
                return False
            client.confirm = (None, 0.0)
            for c in self.clients.values():                     # les indices de créatures ne valent plus rien
                c.view.release()
            if cmd == "LOAD":
                self._say(w.load(SAVE_FILE))
            else:
                if cmd == "SCENARIO":
                    w.scenario = (w.scenario + 1) % len(SCENARIOS)
                if cmd == "NEXTMAP":
                    try:
                        w.set_map(nxt)
                    except (OSError, ValueError) as err:            # PNG abîmée ou retirée entre-temps : on garde la carte
                        self._say("CARTE illisible (%s) : %s" % (nxt, err))
                        return False
                w.reset()
                self._say("GENÈSE : carte « %s », scénario « %s »" % (w.info["name"], SCENARIOS[w.scenario]["name"]))
        elif cmd == "SAVE":
            self.save_profiles()
            self._say(w.save(SAVE_FILE))
        elif cmd == "TIMELAPSE":
            self.timelapse = 0 if self.timelapse else 5
            self._say("TIMELAPSE : " + ("une image toutes les 5 s dans %s/" % TIMELAPSE_DIR if self.timelapse else "arrêté"))
        else:
            if cmd == "AT" and len(args) == 3:                  # AT x y COMMANDE
                cmd, args = args[2].upper(), args[:2]
            message = view.command(cmd, args)
            if message:
                view.message = message
            if cmd == "NAME":                                   # le pseudo retrouve son personnage et sa lignée
                view.release()
                view.profile = self.profile(view.name)
                if not self.partie_mode:                        # survie libre : on arrive incarné dans sa lignée
                    view.spawn()
        return False

    def _new_partie(self, client):
        """K : nouvelle partie. Seul sur le serveur, on repart d'un monde neuf (mesures comparables d'une partie à l'autre)."""
        view, p = client.view, client.view.partie
        if p is None:
            view.message = "PARTIE : le serveur tourne en survie libre (--libre) ; relance-le sans --libre pour jouer la quête"
            return False
        now = time.monotonic()
        if p.t0 is not None and p.result is None and (client.confirm[0] != "PARTIE" or now > client.confirm[1]):
            client.confirm = ("PARTIE", now + CONFIRM_SECONDS)
            view.message = "PARTIE en cours : appuie encore sur K dans les %d s pour l'abandonner et recommencer" % CONFIRM_SECONDS
            return False
        client.confirm = (None, 0.0)
        if len(self.clients) == 1:
            p.wait()                                            # la partie démarrera quand le monde neuf aura évolué
            self.world.reset()
        else:
            p.start()
        return False

    async def _prepare(self):
        """Mode partie, monde neuf : quelques générations d'évolution en accéléré, avant que les parties ne commencent."""
        w, t0 = self.world, time.perf_counter()
        while w.step_count < PARTIE_WARMUP:
            w.step()
            if w.step_count % 20 == 0:
                await asyncio.sleep(0)                          # garde les pings WebSocket vivants
            if time.perf_counter() - t0 > 0.25:                 # une image de temps en temps : la barre de préparation avance
                self._render_all("PRÉPARATION du monde : %d %%" % (100 * w.step_count // PARTIE_WARMUP))
                t0 = time.perf_counter()
        self._sync()

    # ───────────────────────────── Images, sauvegardes, statistiques ─────────────────────────────
    def _tag(self):
        return "[PAUSE]" if self.paused else "[vitesse x%g]" % SPEEDS[self.speed] if SPEEDS[self.speed] != 1 else ""

    def _render_all(self, extra=""):
        w = self.world
        if not self.clients:
            return
        w.camps = [(c.view.profile.camp[0], c.view.profile.camp[1], tuple(map(float, c.view.rgb)))
                   for c in self.clients.values() if c.view.profile.camp]
        if w.notice:                        # message venu de la simulation (défi réussi)
            self._say(w.notice)
            w.notice = ""
        gmax, counts, eggs = w.stats()
        sps = 1000.0 / max(self.step_ms, 1e-6)
        vram = " | VRAM %d Mo" % (torch.cuda.memory_reserved() >> 20) if self.dev.type == "cuda" else " | CPU (pas de CUDA !)"
        players = [[c.view.name, ",".join(map(str, c.view.rgb)), c.view.score(), c.view.pid] for c in self.clients.values()]
        tr = time.perf_counter()
        for c in self.clients.values():
            v = c.view
            if v.web:
                c.frame = v.web_frame(dict(
                    t=dict(gen=gmax, counts=counts, eggs=eggs, when=w.when(), step=w.step_count, sps=round(sps), ms=round(self.step_ms, 2),
                           gpu=self.gpu_info),
                    world=[C.WW, C.WH], species=w.species_list, n_species=w.n_species, players=players, hist=w.history, tag=extra or self._tag(),
                    scenario=SCENARIOS[w.scenario]["name"], timelapse=bool(self.timelapse),
                    map=dict(id=w.map_id, name=w.info["name"], description=w.info["description"],
                             mods={MODIFIERS[k]: v for k, v in w.mods.items() if v != 1.0},
                             thumb=None if w.map_id == RANDOM else "/maps/%s.png" % w.map_id)))
            else:
                tele = " Gén. %d | Lapins %d | Renards %d | Dinos %d (+%d œufs) | Sangliers %d | %d espèces | %s | %s | %s | Pas %d | GPU %.0f pas/s (%.2f ms)%s%s" % (
                    gmax, counts[0], counts[1], counts[2], eggs, counts[3], w.n_species, extra or v.message, w.when(), v.where(),
                    w.step_count, sps, self.step_ms, vram, " | " + self.gpu_info if self.gpu_info else "")
                c.frame = v.ansi(tele, self._tag())
            c.ready.set()
        # télémétrie « etat » : de quoi dater un ralentissement (pas de simulation, images, créatures en vie)
        w.perf = dict(ms_pas=round(self.step_ms, 1), ms_images=round((time.perf_counter() - tr) * 1000, 1),
                      vivants=int(counts[0] + counts[1] + counts[2] + counts[3]))
        for c in w.craters:                 # les flashs s'estompent une fois par image, pas une fois par joueur
            c[3] -= 1
        w.craters = [c for c in w.craters if c[3] > 0]
        w.scars = [s for s in w.scars if s[3] > w.step_count]

    def _housekeeping(self, dt):
        """Mana, export CSV, sauvegarde automatique, timelapse."""
        w, now = self.world, time.monotonic()
        for c in self.clients.values():
            c.view.mana = min(MANA_MAX, c.view.mana + MANA_REGEN * dt)
        if w.step_count - self.last_stats >= 200 or w.step_count < self.last_stats:
            self.last_stats = w.step_count
            new = not os.path.exists(STATS_FILE)
            with open(STATS_FILE, "a", encoding="utf-8") as f:
                if new:
                    f.write("pas,herbivores,carnivores,dinosaures,omnivores,oeufs,especes,generation_max,regime_moyen,fourrure_moyenne,taille_moyenne\n")
                f.write(",".join(map(str, w.stats_row())) + "\n")
        if self.args.autosave and now >= self.next_save:
            self.next_save = now + self.args.autosave * 60
            self.save_profiles()
            print(w.save(SAVE_FILE), flush=True)
        if self.timelapse and now >= self.next_shot and not self.paused:
            self.next_shot = now + self.timelapse
            self.snapshot()

    def snapshot(self):
        """Écrit une vue d'ensemble du monde en PPM (format image sans dépendance, lisible par ffmpeg)."""
        os.makedirs(TIMELAPSE_DIR, exist_ok=True)
        v = View(self.world, self.art, 0)
        v.web, v.W, v.H, v.view_w, v.show_map = True, 768, 384, float(C.WW), False
        v.cam = v.cam_target = [C.WW / 2, C.WH / 2]
        path = os.path.join(TIMELAPSE_DIR, "frame_%06d.ppm" % self.shots)
        with open(path, "wb") as f:
            f.write(b"P6 768 384 255\n" + _to_bytes(v.image().to(torch.uint8)))
        self.shots += 1
        return path

    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()

    async def _warp(self):
        self._render_all(">>> WARP : %.0f s à pleine vitesse GPU, affichage coupé..." % WARP_SECONDS)
        await asyncio.sleep(0.05)                               # laisse partir la dernière frame
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < WARP_SECONDS:
            self.world.step()
            n += 1
            if n % 20 == 0:
                await asyncio.sleep(0)                          # garde les pings WebSocket vivants
        self._sync()
        dt = time.perf_counter() - t0
        self.step_ms = dt * 1000.0 / n
        self._say("WARP : %d pas en %.1f s (%.0f pas/s)" % (n, dt, n / dt))

    async def run(self):
        period = 1.0 / self.args.fps
        asyncio.create_task(self._gpu_monitor())
        while True:
            t0 = time.perf_counter()
            warp = False
            while not self.commands.empty():
                client, text = self.commands.get_nowait()
                if client.ws in self.clients:
                    warp |= self._command(client, text)
            if warp:
                await self._warp()
                continue
            if self.partie_mode and self.world.step_count < PARTIE_WARMUP:
                await self._prepare()
                continue
            self.credit += 0.0 if self.paused else SPEEDS[self.speed] * self.args.steps_per_frame
            n = int(self.credit)
            self.credit -= n
            if n:
                ts = time.perf_counter()
                for _ in range(n):
                    self.world.step()
                self._sync()
                self.step_ms = 0.9 * self.step_ms + 0.1 * (time.perf_counter() - ts) * 1000.0 / n
            self._render_all()
            self._housekeeping(period)
            await asyncio.sleep(max(0.0, period - (time.perf_counter() - t0)))
