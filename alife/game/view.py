"""Ce que voit et fait un joueur : caméra, incarnation, personnage, parcours guidé, rendu de sa vue."""

import json
import math
import struct
import time

import torch

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu
from ..sim.world import species_name
from .partie import compass
from .profile import Profile


DIGITS = {1: ("010", "110", "010", "010", "111"), 2: ("111", "001", "111", "100", "111"), 3: ("111", "001", "011", "001", "111")}
# Icônes d'état au-dessus de la créature incarnée : danger (!), prête à s'accoupler (éclair), froid (goutte)
ICONS = {"danger": (("010", "010", "010", "000", "010"), (255, 80, 80)),
         "ready": (("001", "010", "111", "010", "100"), (255, 230, 60)),
         "cold": (("010", "010", "111", "111", "010"), (120, 190, 255)),
         "hungry": (("010", "111", "111", "111", "010"), (255, 150, 60))}      # au-dessus des membres affamés de sa lignée


def _fit(segments, cols):
    """Assemble des segments (texte, 'r;g;b') en une ligne ANSI d'au plus cols caractères visibles."""
    out, left = [], cols
    for text, rgb in segments:
        text = text[:left]
        left -= len(text)
        out.append("\x1b[38;2;%sm%s" % (rgb, text))
    return "\x1b[0m" + "".join(out) + "\x1b[0m\x1b[K"


class View:
    """Ce que voit un client : sa caméra, son zoom, la créature qu'il suit, son mana. Sait dessiner la scène."""

    def __init__(self, world, art, pid):
        self.world, self.art, self.pid = world, art, pid
        self.web = False
        self.W, self.H = 160, 80                                    # taille de l'image en pixels
        self.cam = [C.WW / 2, C.WH / 2]                                 # centre de la vue (lissé) et sa cible (= viseur)
        self.cam_target = [C.WW / 2, C.WH / 2]
        self.view_w = min(VIEW_DEFAULT * 1.35, C.WW)                  # largeur de monde visible : le zoom
        self.follow, self.possess, self.show_map = -1, False, True
        self.mana = MANA_MAX
        self.name = "Joueur %d" % pid
        self.message = "bienvenue"
        self.profile = Profile()
        self.sgr_cache = {}
        self.follow_age = 0             # âge de la créature suivie au dernier rendu : s'il baisse, sa place a été reprise
        self.floats, self.float_id = [], 0
        self.hover, self.death = None, None
        self.pull = None                                            # butin ramassé, en route vers la créature : [cause, cellule, images restantes]
        self.tuto_origin, self.rained = None, False
        self.partie = None              # prototype --partie : la quête de ce joueur
        self.mating = None              # choix du partenaire en cours : {"ids": [...], "until": échéance}
        self.mate_target = None         # partenaire choisi, à rejoindre : {"id", "k" (son numéro), "age" (pour le reconnaître)}
        self.incarn_step = 0            # pas où l'incarnation en cours a commencé
        self.cry_ready, self.cry_wave = 0.0, None   # cri d'alerte : fin de la recharge ; (x, y, pas) de la dernière onde
        self.hungry = False                         # alerte de faim déjà donnée pour ce passage sous HUNGRY_E
        self.goldwave = None            # cap de trait franchi : (pas de départ) de l'onde dorée sur le troupeau
        self.telemetry = None           # survie libre : journal des événements (le serveur le pose ; en partie, c'est Partie.log)
        self.hungry_steps, self.hunger_step = 0, 0   # pas passés sous HUNGRY_E dans cette incarnation ; dernier pas compté
        self.last_input = 0.0           # dernier clic ou touche : au-delà de IDLE_SECONDS, le cerveau de la créature reprend la main
        self.cam_off = [0.0, 0.0]       # incarné : décalage de la vue pendant un glisser (RECENTER le remet à zéro)
        self.goto = None                # clic sur la carte, incarné : {"x", "y"} ou {"id", "age"} (rejoindre un partenaire)
        self.born, self.spawned = time.monotonic(), False   # survie libre : arrivée incarné dans sa lignée (spawn)

    @property
    def lid(self):
        """Numéro de la lignée du joueur, lié à son pseudo : c'est lui qu'on écrit dans world.owner."""
        return self.profile.lid or self.pid

    @property
    def rgb(self):
        return PLAYER_COLORS[(self.lid - 1) % len(PLAYER_COLORS)]

    def _log(self, event, **detail):
        if self.partie is not None:
            self.partie.log(event, **detail)
        elif self.telemetry is not None:                            # survie libre : mêmes événements, sans la partie
            self.telemetry.log(self, event, **detail)

    # ───────────────────────────── Caméra, suivi, incarnation ─────────────────────────────
    def aim(self):
        return self.cam_target[0] % C.WW, self.cam_target[1] % C.WH

    def resize(self, w, h, web):
        self.web = web
        self.W, self.H = (min(max(w, 160), 768), min(max(h, 90), 432)) if web else (min(max(w, 40), 400), 2 * min(max(h, 10), 120))
        if web and self.view_w == min(VIEW_DEFAULT * 1.35, C.WW):     # première taille : 5,8 pixels par unité de monde, soit une
            self.view_w = min(self.W / 5.8, C.WW)                     # trentaine de créatures à l'écran (à 2,6 : ~150, illisible)

    def zoom(self, factor):
        self.view_w = min(max(self.view_w * factor, VIEW_MIN), C.WW)

    def release(self):
        """Lâche la créature suivie (et rend la main à son cerveau, sans son équipement)."""
        if self.possess and self.follow >= 0:
            self.world.controls.pop(self.follow, None)       # un simple suivi ne touche pas aux commandes d'un autre joueur
            self.world.lift.pop(self.follow, None)
            self.world.gear[self.follow] = 0.0
            self.world.played[self.follow] = False
            if bool(self.world.alive[self.follow]):
                self._log("fin_incarnation", vie_s=self._incarn_seconds(), faim_s=round(self.hungry_steps / 30, 1))
        self.follow, self.possess, self.mating, self.mate_target, self.goto = -1, False, None, None, None
        self.cam_off = [0.0, 0.0]

    def _incarn_seconds(self):
        return round((self.world.step_count - self.incarn_step) / 30, 1)

    def _vigor(self, ids):
        """Note des créatures ids pour y incarner le joueur : la mieux nourrie, hors de la seconde moitié de sa vie.
        Un choix parmi les membres existants (pas un bonus) : la plus proche pouvait être affamée ou mourante de vieillesse."""
        w = self.world
        return w.energy[ids] - E_MAX * (w.age[ids] > MAX_AGE // 2)

    def steer(self, dx, dy, steps):
        """Incarné : la créature va vers le nord, le sud, l'est, l'ouest ou une diagonale (rien = elle s'arrête)."""
        if dx or dy:
            self.world.controls[self.follow] = [0.0, 1.0, steps, math.atan2(dy, dx)]
        else:
            self.world.controls[self.follow] = [0.0, 0.0, 0, None]

    def _delta(self, x, y):
        """Écart (dx, dy) au plus court sur le tore, de la créature suivie vers le point (x, y)."""
        w, i = self.world, self.follow
        return ((x - float(w.pos[i, 0]) + C.WW / 2) % C.WW - C.WW / 2, (y - float(w.pos[i, 1]) + C.WH / 2) % C.WH - C.WH / 2)

    def _goal(self):
        """Point visé par le clic (ou position du partenaire à rejoindre), ou None."""
        g, w = self.goto, self.world
        if g is None:
            return None
        if "id" in g:
            j = g["id"]
            if not bool(w.alive[j]) or int(w.age[j]) < g["age"]:
                return None
            return float(w.pos[j, 0]), float(w.pos[j, 1])
        return g["x"], g["y"]

    def _walk(self):
        """Une fois par image : la créature incarnée marche vers le point cliqué, par les mêmes commandes que les flèches
        (même vitesse, même virage) ; arrivée près d'un partenaire choisi, elle s'accouple (mêmes conditions que U)."""
        if self.goto is None or not self.possess or self.follow < 0:
            return
        goal = self._goal()
        if goal is None:
            self.goto = None
            self.steer(0, 0, 0)
            return
        dx, dy = self._delta(*goal)
        d = math.hypot(dx, dy)
        if "id" in self.goto and self.mate_target is not None and d <= MATE_REACH:
            self.goto = None
            self.steer(0, 0, 0)
            self.message = self._mate_with(self.mate_target["id"])
            return
        if d < GOTO_REACH:
            gather = self.goto.get("gather")
            self.goto = None
            self.steer(0, 0, 0)
            # Arrivée sur une ressource, camp établi : récolte d'elle-même (l'herbe, elle, se broute sans rien faire)
            if gather and self.profile.camp is not None and self.gather_hint() in ("herbe médicinale", "viande et peau", "pierre"):
                self.message = self._character("GATHER", [])
            return
        self.steer(dx, dy, max(1, int(d / 0.6)))        # s'arrête d'elle-même avant de dépasser le but (vitesse max ~0,55)

    def _pick(self, x, y, pool, px=14.0):
        """La créature de pool la plus proche de (x, y), à moins d'environ px pixels écran ; -1 sinon."""
        w = self.world
        dist = w.torus_dist(w.pos[:, 0], w.pos[:, 1], x % C.WW, y % C.WH)
        dist[~pool] = float("inf")
        j = int(dist.argmin())
        return j if float(dist[j]) <= max(2.0, px * self.view_w / self.W) else -1

    def _target(self, x, y):
        """La créature que vise la souris en (x, y), la même pour l'infobulle et pour le clic ; -1 dans le vide.
        Pendant le choix d'un partenaire, les partenaires proposés passent devant les autres."""
        w = self.world
        free = w.alive & (w.egg == 0)
        if self.possess and self.mating:
            pool = torch.zeros_like(free)
            pool[torch.tensor(self.mating["ids"], device=w.dev)] = True
            j = self._pick(x, y, pool & free)
            if j >= 0:
                return j
        return self._pick(x, y, free)

    def click(self, x, y):
        """Clic gauche sur la carte. Incarné : choisir un partenaire proposé, rejoindre la cible, ou aller au point.
        Dieu : un membre de sa lignée est incarné aussitôt ; une autre créature est suivie."""
        w = self.world
        j = self._target(x, y)
        if self.possess and self.follow >= 0:
            if self.mating and j in self.mating["ids"]:
                return self._mate_choose(self.mating["ids"].index(j))
            if self.mate_target is not None and j == self.mate_target["id"]:
                t = self.mate_target
                self.goto = dict(id=t["id"], age=t["age"])
                return "CIBLE : " + self.mate_text()
            if j >= 0 and j != self.follow:                     # une créature : partenaire compatible, sinon on la suit
                i = self.follow
                genes = w._genes(w.W1, w.diet, w.fur, w.size, w.wing, w.color, w.dino)
                self.goto = dict(id=j, age=int(w.age[j]))
                if int(w.cls()[j]) == int(w.cls()[i]) and float((genes[j] - genes[i]).norm()) < MATE_DIST:
                    self.mate_target = dict(id=j, k=1, age=int(w.age[j]))
                    return "PARTENAIRE : " + self.mate_text() + ". En route : l'accouplement se fera à l'arrivée"
                self.mate_target = None
                return "POURSUITE : " + w.describe(j).split("  ")[0] + " (un carnivore mord sa proie en la rattrapant)"
            self.goto = dict(x=x % C.WW, y=y % C.WH, gather=True)
            return ""
        if j < 0:
            return ""
        self.release()
        self.death = None
        self.follow, self.follow_age = j, int(w.age[j])
        if int(w.owner[j]) != self.lid:
            return "SUIVI : " + w.describe(j).split("  ")[0]
        self.possess = True
        self._take()
        return "INCARNÉ : clique sur la carte pour t'y rendre · U s'accoupler · I redevenir dieu"

    def spawn(self):
        """Survie libre : on arrive incarné dans un membre de sa lignée. Sans lignée vivante, on adopte un troupeau de
        START_HERD herbivores sauvages près d'un bon départ (comme en partie : mêmes créatures, mêmes règles)."""
        w = self.world
        self.spawned = True
        if not bool((w.alive & (w.egg == 0) & (w.owner == self.lid)).any()) and not w.adopt_herd(self.lid, START_HERD):
            return
        ids = (w.alive & (w.egg == 0) & (w.owner == self.lid)).nonzero().squeeze(1)     # action de joueur, hors du pas
        self._log("partie_debut", scenario="survie libre", troupeau=int(ids.numel()))
        if ids.numel():
            self.release()
            self.death = None
            j = int(ids[int(self._vigor(ids).argmax())])
            self.follow, self.follow_age = j, int(w.age[j])
            x, y = float(w.pos[j, 0]), float(w.pos[j, 1])
            self.cam, self.cam_target = [x, y], [x, y]
            self.possess = True
            self._take()
            self.message = "Tu es ce lapin (chevron vert) ; ta lignée a un halo à ta couleur. Clique sur la carte pour y aller."

    def switch(self, x=None, y=None):
        """Clic droit ou Tab : incarne le membre de sa lignée sous la souris (Tab : le plus proche de la caméra, autre que
        l'actuel). Clic droit dans le vide, incarné : retour en dieu."""
        w = self.world
        pool = w.alive & (w.egg == 0) & (w.owner == self.lid)
        if self.possess and self.follow >= 0:
            pool[self.follow] = False
        j = self._pick(x, y, pool) if x is not None else self._pick(*self.cam, pool, px=1e9)
        if j < 0:
            return self.command("POSSESS", []) if self.possess and x is not None else \
                ("" if x is not None else "CHANGER : aucun autre membre de ta lignée")
        self.release()
        self.death = None
        self.follow, self.possess = j, True
        self._take()
        return "INCARNÉ : " + w.describe(j).split("  ")[0]

    def _cry(self):
        """Cri d'alerte : les membres de sa lignée à portée fuient un instant dans la direction de la créature incarnée
        (même vitesse et mêmes virages que d'habitude), puis leur cerveau reprend la main. Recharge de quelques secondes."""
        w, i, now = self.world, self.follow, time.monotonic()
        if not self.possess or i < 0 or not bool(w.alive[i]):
            return "CRI D'ALERTE : incarne d'abord une créature (I)"
        if now < self.cry_ready:
            return "CRI D'ALERTE : encore %.0f s avant de pouvoir crier" % (self.cry_ready - now)
        self.cry_ready = now + CRY_COOLDOWN
        x, y, ang = float(w.pos[i, 0]), float(w.pos[i, 1]), float(w.ang[i])
        herd = w.near(x, y, CRY_RADIUS) & (w.egg == 0) & (w.owner == self.lid)
        herd[i] = False
        for j in w.controls:                                    # pas les créatures incarnées par d'autres joueurs
            herd[j] = False
        w.flee_until[herd] = w.step_count + CRY_STEPS
        w.flee_ang[herd] = ang
        w.craters.append([x, y, CRY_RADIUS, 20, (255.0, 236.0, 190.0)])               # onde du cri, visible de tous
        self.cry_wave = (x, y, w.step_count)
        return "CRI D'ALERTE : %d membres de ta lignée te suivent dans ta fuite" % int(herd.sum())

    def move(self, dx, dy):
        if self.possess:            # incarné, terminal : chaque appui donne une impulsion d'environ 0,7 s dans cette direction
            self.goto = None
            self.steer(dx, dy, 20)
            return
        self.release()
        self.cam_target[0] += dx * self.view_w * CAM_STEP
        self.cam_target[1] += dy * self.view_w * CAM_STEP

    def follow_near(self, x, y, mine=False):
        """Accroche la caméra à la créature la plus proche du point (une autre que celle déjà suivie).
        mine : de préférence un membre de sa propre lignée, s'il en reste."""
        self.death = None
        w = self.world
        dist = w.torus_dist(w.pos[:, 0], w.pos[:, 1], x % C.WW, y % C.WH)
        dist[~(w.alive & (w.egg == 0))] = float("inf")
        if mine and bool((torch.isfinite(dist) & (w.owner == self.lid)).any()):
            dist[w.owner != self.lid] = float("inf")
        if self.follow >= 0:
            dist[self.follow] = float("inf")
        i = int(dist.argmin())
        if not math.isfinite(float(dist[i])):
            return "SUIVI : personne à suivre"
        self.release()
        self.follow, self.follow_age = i, int(w.age[i])
        return "SUIVI : " + w.describe(i).split("  ")[0]

    def command(self, cmd, args):
        """Commandes propres à ce joueur ; renvoie un message, ou None si la commande n'est pas pour lui."""
        w = self.world
        if cmd != "HOVER":                                          # le survol part tout seul : ce n'est pas une action
            self.last_input = time.monotonic()
        if self.mating and cmd in ("RAIN", "DROUGHT", "FIRE"):         # choix ouvert : 1, 2, 3 choisissent le partenaire
            return self._mate_choose(("RAIN", "DROUGHT", "FIRE").index(cmd))
        if cmd == "CHOOSE" and len(args) == 1 and self.mating:
            return self._mate_choose(int(args[0]) - 1 if args[0].isdigit() else -1)
        if cmd == "MATE":
            return self._mate_open()
        if cmd == "FOLLOW":
            return self.follow_near(*self.aim())
        if cmd in ("UNFOLLOW", "CANCEL"):                       # CANCEL (clic droit) : n'annule que l'action en cours
            if self.mating or self.mate_target is not None:  # Échap pendant le choix ou la poursuite : on annule seulement ça
                self.mating = self.mate_target = self.goto = None
                if self.possess:
                    self.steer(0, 0, 0)
                return "ACCOUPLEMENT : annulé"
            if self.goto is not None and self.possess:       # Échap pendant une marche au clic : on s'arrête
                self.goto = None
                self.steer(0, 0, 0)
                return "Arrêt"
            if cmd == "CANCEL":
                return ""
            self.release()
            if self.death:                                   # Échap sur l'écran de mort : on reste dieu
                self.death = None
                return "Tu observes le monde en dieu"
            return "SUIVI : arrêté"
        if cmd == "MAP":
            self.show_map = not self.show_map
            return "MINICARTE : " + ("affichée" if self.show_map else "masquée")
        if cmd == "POSSESS":
            if self.death and self.death["options"]:         # après la mort, I continue avec la première proposition
                return self._reincarnate(self.death["options"][0]["id"])
            if not self.possess:                             # en un geste : un membre de sa lignée, sinon le plus proche du viseur
                has_line = bool((w.alive & (w.egg == 0) & (w.owner == self.lid)).any())
                if self.follow < 0 or (has_line and int(w.owner[self.follow]) != self.lid):   # suivre un sauvage n'en fait
                    found = self.follow_near(*self.aim(), mine=True)                         # pas sa créature : incarner
                    if self.follow < 0:                                                      # l'ajouterait à sa lignée
                        return found
            self.possess = not self.possess
            if self.possess:
                self._take()
                return "INCARNÉ : clic sur la carte (ou flèches) pour t'y rendre · U partenaire · I redevenir dieu (pouvoirs)"
            w.controls.pop(self.follow, None)
            w.lift.pop(self.follow, None)
            w.gear[self.follow] = 0.0
            w.played[self.follow] = False
            self.mating = self.mate_target = self.goto = None
            self._log("fin_incarnation", vie_s=self._incarn_seconds(), faim_s=round(self.hungry_steps / 30, 1))
            return "INCARNATION terminée : son cerveau reprend la main"
        if cmd == "STEER" and len(args) == 2 and self.possess:       # web : flèches maintenues, direction absolue
            if all(a in ("-1", "0", "1") for a in args):
                self.goto = None                                     # les flèches reprennent la main sur la marche au clic
                self.steer(int(args[0]), int(args[1]), 10 ** 9)
            return ""
        if cmd == "CRY":
            return self._cry()
        if cmd == "WALK" and len(args) == 2 and self.possess and self.follow >= 0:   # web : bouton gauche maintenu
            try:
                x, y = float(args[0]), float(args[1])
            except ValueError:
                return ""
            if math.isfinite(x) and math.isfinite(y):
                self.goto, self.cam_off = dict(x=x % C.WW, y=y % C.WH), [0.0, 0.0]   # vers la souris, vue recentrée
            return ""
        if cmd == "CLICK" and len(args) == 2:                       # clic gauche sur la carte (client web)
            try:
                x, y = float(args[0]), float(args[1])
            except ValueError:
                return ""
            return self.click(x, y) if math.isfinite(x) and math.isfinite(y) else ""
        if cmd == "SPONSOR":
            if self.follow < 0:
                return "PARRAINER : suis d'abord une créature (Tab ou clic)"
            w.owner[self.follow] = self.lid
            return "PARRAINAGE : la descendance de cette créature compte pour %s" % self.name
        if cmd == "NAME" and args:
            self.name = "".join(ch for ch in " ".join(args) if ch.isalnum() or ch in " _-")[:16] or self.name
            return "Pseudo : " + self.name
        if cmd == "ZOOM" and len(args) in (1, 3):                   # facteur, puis (web) le point du monde sous la souris
            try:
                f, at = float(args[0]), [float(a) for a in args[1:]]
            except ValueError:
                return ""
            if not math.isfinite(f):
                return ""
            old = self.view_w
            self.zoom(min(4.0, max(0.25, f)))
            # Sans créature suivie, le point sous la souris reste sous la souris ; sinon le zoom reste centré sur elle
            if at and self.follow < 0 and all(math.isfinite(a) and abs(a - c) <= old for a, c in zip(at, self.cam)):
                self.cam = [a + (c - a) * self.view_w / old for a, c in zip(at, self.cam)]
                self.cam_target = list(self.cam)
            return ""
        if cmd == "PAN" and len(args) == 2:
            try:
                dx, dy = float(args[0]), float(args[1])
            except ValueError:
                return ""
            if not (math.isfinite(dx) and math.isfinite(dy)):
                return ""
            if self.possess:                                        # incarné : on regarde autour, à un écran au plus
                self.cam_off = [max(-self.view_w, min(self.view_w, o + v)) for o, v in zip(self.cam_off, (dx, dy))]
            else:
                self.release()
                self.cam_target[0] += max(-C.WW, min(C.WW, dx))
                self.cam_target[1] += max(-C.WH, min(C.WH, dy))
            return ""
        if cmd == "RECENTER":                                       # glisser relâché : la vue revient sur la créature
            self.cam_off = [0.0, 0.0]
            return ""
        if cmd == "SWITCH":                                             # clic droit (x y) ou Tab (sans argument)
            try:
                x, y = (float(args[0]), float(args[1])) if len(args) == 2 else (None, None)
            except ValueError:
                return ""
            return self.switch(x, y) if x is None or (math.isfinite(x) and math.isfinite(y)) else ""
        # Le corps d'un côté, les pouvoirs de l'autre ; seule la Manne se lance incarné, à ses pieds (gros bouton du bas)
        if cmd in MANA_COST and self.possess and not (cmd == "FOOD" and self.follow >= 0 and self.partie is None):
            return "POUVOIRS : redeviens dieu (I) pour lancer %s" % POWER_NAMES.get(cmd, cmd)
        if cmd in MANA_COST:
            try:
                x, y = (float(args[0]), float(args[1])) if len(args) == 2 and not self.possess else \
                    (float(self.world.pos[self.follow, 0]), float(self.world.pos[self.follow, 1])) if self.possess else self.aim()
            except ValueError:
                return ""
            if not (math.isfinite(x) and math.isfinite(y)):
                return ""
            if self.mana < MANA_COST[cmd]:
                return "MANA insuffisant pour %s (%d requis)" % (cmd, MANA_COST[cmd])
            self.mana -= MANA_COST[cmd]
            if cmd == "RAIN":
                self.rained = True
            if self.partie is not None:
                self.partie.done_power = True
            self._float(POWER_NAMES.get(cmd, cmd), (190, 215, 255), x, y)
            return w.event(cmd, x, y)
        if cmd in ("GATHER", "STASH", "EAT", "CRAFT", "HEAL", "FLY"):
            msg = self._character(cmd, args)
            if self.partie is not None and msg.startswith("FABRIQUÉ") and "baume" not in msg:   # un objet, pas un baume
                self.partie.crafted = True                      # acte 1 de la quête
            if self.partie is not None and cmd == "STASH" and msg.startswith(("CAMP", "STOCK")):
                self.partie.camped = True                       # acte 1 : G pendant la partie, même près d'un ancien camp
            if cmd == "CRAFT":
                self._log("fabrication", objet=args[0][:12] if args else "", resultat=msg.split(" :")[0][:40])
            return msg
        if cmd == "HOVER" and len(args) == 2:
            try:
                x, y = float(args[0]), float(args[1])
            except ValueError:
                return ""
            self.hover = (x % C.WW, y % C.WH, time.monotonic()) if math.isfinite(x) and math.isfinite(y) else None
            return ""
        if cmd == "REINCARNATE" and len(args) == 1 and self.death:
            return self._reincarnate(int(args[0]) if args[0].isdigit() else -1)
        if cmd == "DISMISS":
            self.death = None
            return "Tu observes le monde en dieu"
        if cmd == "TUTO" and args and args[0].upper() == "SKIP":
            if self.partie is not None and not self.partie.waiting and not self.partie.clock_on:
                self.partie.skip_onboarding()
                return self.message
            self.profile.tuto = len(TUTORIAL)
            return "GUIDE : masqué"
        if cmd == "FOLLOWAT" and len(args) == 2:
            try:
                return self.follow_near(float(args[0]), float(args[1]))
            except ValueError:
                return ""
        return None

    # ───────────────────────────── Personnage : récolte, camp, fabrication ─────────────────────────────
    def _reincarnate(self, i):
        """Reprend le jeu après la mort dans une des créatures proposées (et seulement elles)."""
        w = self.world
        if i not in [o["id"] for o in self.death["options"]] or not bool(w.alive[i]) or int(w.egg[i]) > 0:
            return "RÉINCARNATION : cette créature n'est plus disponible"
        self.release()
        self.follow, self.possess, self.death = i, True, None
        self._take()
        return "RÉINCARNÉ : " + w.describe(i).split("  ")[0]

    def _take(self):
        """Prend la main sur la créature suivie : contrôle, équipement, et sa descendance compte pour le joueur."""
        w = self.world
        w.controls[self.follow] = [0.0, 0.0, 0]
        w.played[self.follow] = True
        self.last_input = time.monotonic()
        w.owner[self.follow] = self.lid
        self.follow_age = int(w.age[self.follow])
        self.incarn_step = w.step_count
        self.hungry_steps, self.hunger_step = 0, w.step_count
        self._equip()
        self._log("incarnation", fourrure=round(float(w.fur[self.follow]), 2), energie=round(float(w.energy[self.follow])))

    # ───────────────────────────── Choix du partenaire ─────────────────────────────
    def _mate_open(self):
        """U : cible à portée -> accouplement ; sinon, jusqu'à 3 partenaires à moins de 30 m, selon les règles de la simulation
        (même classe, gènes proches, assez vigoureux) : le plus proche, la meilleure fourrure, le plus grand."""
        w, i = self.world, self.follow
        if not self.possess or i < 0 or not bool(w.alive[i]):
            return "S'ACCOUPLER : incarne d'abord une créature (I)"
        if self.mate_target is not None and self._target_dist() <= MATE_REACH:
            return self._mate_with(self.mate_target["id"])
        thr = w._lerp(w.k_repro)
        cls = w.cls()
        dist = w.torus_dist(w.pos[:, 0], w.pos[:, 1], w.pos[i, 0], w.pos[i, 1])
        genes = w._genes(w.W1, w.diet, w.fur, w.size, w.wing, w.color, w.dino)
        cand = w.alive & (w.egg == 0) & (cls == cls[i]) & (dist < MATE_RADIUS) & (w.energy > 0.6 * thr) \
            & ((genes - genes[i]).norm(dim=1) < MATE_DIST)
        cand[i] = False
        if not bool(cand.any()):
            return "S'ACCOUPLER : aucun partenaire compatible et assez vigoureux à moins de %d m" % MATE_RADIUS
        inf = torch.full_like(dist, float("inf"))
        ids = []
        for score in (torch.where(cand, dist, inf), torch.where(cand, -w.fur, inf), torch.where(cand, -w.size, inf), torch.where(cand, dist, inf)):
            for j in torch.argsort(score)[:4].tolist():                 # le premier de chaque critère, sans doublon
                if bool(cand[j]) and j not in ids:
                    ids.append(j)
                    break
            if len(ids) == 3:
                break
        self.mating = dict(ids=ids, until=time.monotonic() + MATE_SECONDS)
        return "CHOISIS (1, 2, 3) : " + self.mate_text()

    def _gain(self, j):
        """Ce qu'apporte le partenaire j par rapport à la créature incarnée : le trait qui change le plus, en points."""
        w, i = self.world, self.follow
        gains = {"fourrure": float(w.fur[j] - w.fur[i]), "taille": float(w.size[j] - w.size[i]), "régime": float(w.diet[j] - w.diet[i])}
        gene = max(gains, key=lambda g: abs(gains[g]))
        return gene, round(gains[gene] * 100)

    def _where(self, j):
        """Distance et direction du partenaire j depuis la créature incarnée."""
        dx, dy = self._delta(float(self.world.pos[j, 0]), float(self.world.pos[j, 1]))
        d = math.hypot(dx, dy)
        return "à portée" if d <= MATE_REACH else "à %d m %s" % (d, compass(dx, dy))

    def _tag(self, j):
        gene, delta = self._gain(j)
        return "%s %+d" % (gene, delta) if delta else "pareil"

    def mate_text(self):
        """Les partenaires proposés ou la cible : ce qu'ils transmettraient et où ils sont, de quoi décider en un coup d'œil."""
        w = self.world
        if self.mating:
            return "  ".join("[%d] %s (fourrure %d %%, taille %d %%) %s%s" % (
                k + 1, self._tag(j), float(w.fur[j]) * 100, float(w.size[j]) * 100, self._where(j),
                ", ta lignée" if int(w.owner[j]) == self.lid else "") for k, j in enumerate(self.mating["ids"])) + "  · Échap annule"
        if self.mate_target is not None:
            j = self.mate_target["id"]
            return "Cible %d : %s, %s%s" % (self.mate_target["k"], self._tag(j), self._where(j),
                                            " : U pour t'accoupler" if self._target_dist() <= MATE_REACH else "")
        return ""

    def _target_dist(self):
        w, i, j = self.world, self.follow, self.mate_target["id"]
        return float(w.torus_dist(w.pos[i, 0], w.pos[i, 1], w.pos[j, 0], w.pos[j, 1]))

    def _mate_choose(self, k):
        w, i = self.world, self.follow
        ids, self.mating = self.mating["ids"], None
        if not 0 <= k < len(ids):
            return "S'ACCOUPLER : choix invalide"
        j = ids[k]
        if not self.possess or i < 0 or not (bool(w.alive[i]) and bool(w.alive[j]) and int(w.egg[j]) == 0):
            return "S'ACCOUPLER : ce partenaire n'est plus là"
        self.mate_target = dict(id=j, k=k + 1, age=int(w.age[j]))
        gene, delta = self._gain(j)
        self._log("cible", trait=gene, gain=delta, distance=round(self._target_dist()))
        if self._target_dist() <= MATE_REACH:
            return self._mate_with(j)
        self.goto = dict(id=j, age=int(w.age[j]))              # on la rejoint d'elle-même ; flèches ou clic pour reprendre la main
        return "CIBLE : " + self.mate_text() + ". En route : l'accouplement se fera à l'arrivée"

    def _mate_with(self, j):
        """L'accouplement lui-même : il faut l'énergie de reproduction, et un partenaire toujours vigoureux."""
        w, i = self.world, self.follow
        thr = w._lerp(w.k_repro)
        if float(w.energy[i]) < float(thr[i]):
            return "S'ACCOUPLER : il te faut %d d'énergie, tu en as %d. Mange d'abord" % (float(thr[i]), float(w.energy[i]))
        if not bool(w.alive[j]) or float(w.energy[j]) <= 0.6 * float(thr[j]):
            self.mate_target = None
            return "S'ACCOUPLER : ce partenaire est trop affaibli maintenant"
        if float(w.z[i]) > 0 or float(w.z[j]) > 0:
            return "S'ACCOUPLER : pas en vol, il faut être tous deux au sol" + (" (A pour atterrir)" if float(w.z[i]) > 0 else "")
        fur_me, fur_mate = float(w.fur[i]), float(w.fur[j])
        child = w.mate(i, j)
        if child < 0:
            return "S'ACCOUPLER : le monde est plein, aucune place pour un petit"
        self.mate_target = None
        if self.partie is not None:
            self.partie.done_birth = True
        self._float("Naissance !", (255, 200, 230))
        self._log("naissance_choisie", fourrure_toi=round(fur_me, 2), fourrure_partenaire=round(fur_mate, 2),
                  fourrure_petit=round(float(w.fur[child]), 2), gen=int(w.gen[child]))
        return "NAISSANCE : petit n°%d, fourrure %d %% (toi %d %%, partenaire %d %%)" % (
            child, float(w.fur[child]) * 100, fur_me * 100, fur_mate * 100)

    def mate_marks(self):
        """Partenaires proposés (ou la cible) à signaler sur la carte : (créature, numéro, texte, couleur du trait)."""
        if self.mating:
            pairs = [(j, k + 1) for k, j in enumerate(self.mating["ids"])]
        elif self.mate_target is not None:
            pairs = [(self.mate_target["id"], self.mate_target["k"])]
        else:
            return []
        return [(j, k, "%d · %s" % (k, self._tag(j)), GENE_RGB.get(self._gain(j)[0], (255, 255, 255))) for j, k in pairs]

    # ───────────────────────────── Ce que ressent la créature incarnée ─────────────────────────────
    def sensors(self):
        """États lus sur les capteurs (pas des pensées) : faim, soif, froid, blizzard, prédateur le plus proche."""
        w, i = self.world, self.follow
        if not self.possess or i < 0 or not bool(w.alive[i]):
            return []
        out = []
        if float(w.energy[i]) < HUNGRY_E:
            out.append("faim")
        if float(w.water[i]) < 0.3:
            out.append("soif")
        cell = int(w._cell(w.pos[i:i + 1]))
        if int(w.clim[cell]) == 1 and float(w.fur[i]) < 0.5:
            out.append("froid")
        if self._in_storm(i):
            out.append("blizzard")
        h = self._hunter(i)
        if h is not None:
            j, d, dx, dy = h
            out.append("⚠ %s à %d m %s" % (CLASS_NAMES[int(w.cls()[j])], d, compass(dx, dy)))
        return out

    def _in_storm(self, i):
        w = self.world
        return w.storm is not None and float(w.torus_dist(w.pos[i, 0], w.pos[i, 1], w.storm[0], w.storm[1])) < w.storm[2]

    def _hunter(self, i, reach=DANGER_REACH):
        """Le prédateur le plus proche de i (renard ou dinosaure ; un renard ne craint que les dinosaures) : (j, distance, dx, dy)."""
        w = self.world
        x, y = float(w.pos[i, 0]), float(w.pos[i, 1])
        cls = w.cls()
        hunters = w.alive & (w.egg == 0) & (w.dino | ((cls == 1) & (int(cls[i]) != 1)))
        hunters[i] = False
        dist = torch.where(hunters, w.torus_dist(w.pos[:, 0], w.pos[:, 1], x, y), torch.full((w.N,), float("inf"), device=w.dev))
        j = int(dist.argmin())
        if float(dist[j]) >= reach:
            return None
        dx = (float(w.pos[j, 0]) - x + C.WW / 2) % C.WW - C.WW / 2
        dy = (float(w.pos[j, 1]) - y + C.WH / 2) % C.WH - C.WH / 2
        return j, float(dist[j]), dx, dy

    def _food_dir(self, x, y, reach=20):
        """Vers le meilleur coin d'herbe proche (fenêtre locale, pas tout le monde) : (dx, dy), ou None.
        Un coin = l'herbe moyenne sur 5x5 cellules : viser la touffe la plus proche (une demi-seconde de broutage) faisait
        courir d'une touffe à l'autre, et le joueur qui suivait la flèche mangeait moins bien que le pilote automatique."""
        w, d = self.world, self.world.dev
        off = torch.arange(-reach, reach + 1, device=d)
        ys, xs = torch.meshgrid(off, off, indexing="ij")
        cells = ((int(y) + ys) % C.WH) * C.WW + (int(x) + xs) % C.WW
        dist = torch.hypot(xs.float(), ys.float())
        grass = torch.where(w.biome[cells] != LAC, (w.food[cells] - FOOD_FLOOR).clamp(min=0), torch.zeros_like(dist))
        patch = torch.nn.functional.avg_pool2d(grass[None, None], 5, stride=1, padding=2, count_include_pad=False)[0, 0]
        ok = (patch > 0.25) & (dist > 1.5)
        if not bool(ok.any()):
            return None
        # le plus riche, à distance égale : 0,1 d'herbe moyenne en plus vaut un détour de 10 cellules
        k = int(torch.where(ok, patch - 0.01 * dist, torch.full_like(dist, -float("inf"))).argmax())
        return float(xs.flatten()[k]), float(ys.flatten()[k])

    def cues(self):
        """Repères dessinés autour de la créature incarnée : jauge d'énergie (verte au seuil d'accouplement), icône d'état,
        et une flèche vers le plus urgent : fuir le prédateur, sinon la cible choisie, sinon de l'herbe quand elle a faim."""
        w, i = self.world, self.follow
        if not self.possess or i < 0 or not bool(w.alive[i]):
            return None
        thr, e = float(w._lerp(w.k_repro)[i]), float(w.energy[i])
        cell = int(w._cell(w.pos[i:i + 1]))
        cold = (int(w.clim[cell]) == 1 and float(w.fur[i]) < 0.5) or self._in_storm(i)
        h, arrow = self._hunter(i), None
        if h is not None:                                           # flèche rouge : par où fuir (elle montrait le prédateur, et la suivre tuait)
            arrow = (-h[2], -h[3], (255, 80, 80))
        elif self._in_storm(i):                                     # blizzard : flèche glacée vers la sortie la plus proche
            sx, sy = self._delta(*w.storm[:2])
            arrow = (-sx, -sy, (180, 225, 255)) if sx or sy else (1.0, 0.0, (180, 225, 255))
        elif self.mate_target is not None:
            j = self.mate_target["id"]
            dx, dy = self._delta(float(w.pos[j, 0]), float(w.pos[j, 1]))
            arrow = (dx, dy, GENE_RGB.get(self._gain(j)[0], (255, 200, 230)))
        elif e < HUNGRY_E:                                          # affamée : l'herbe passe avant la balise
            f = self._food_dir(float(w.pos[i, 0]), float(w.pos[i, 1]))
            arrow = (f[0], f[1], (120, 255, 120)) if f else None
        elif self.quest_goal() is not None:                         # quête : boussole dorée vers la balise de l'acte
            arrow = (*self._delta(*self.quest_goal()), QUEST_RGB)
        elif e < thr:
            f = self._food_dir(float(w.pos[i, 0]), float(w.pos[i, 1]))
            arrow = (f[0], f[1], (120, 255, 120)) if f else None
        icon = "danger" if h is not None else "ready" if e >= thr else "cold" if cold else None
        return dict(energy=e, thr=thr, icon=icon, arrow=arrow)

    def quest_goal(self):
        """Balise de la quête vers laquelle mener la lignée (Point de passage, puis Sanctuaire), ou None."""
        return self.partie.goal() if self.partie is not None else None

    def _float(self, text, rgb, x=None, y=None):
        """Texte qui monte et s'efface au-dessus d'un point du monde (par défaut : la créature suivie)."""
        if x is None:
            if self.follow < 0:
                return
            x, y = float(self.world.pos[self.follow, 0]), float(self.world.pos[self.follow, 1])
        self.float_id += 1
        self.floats.append(dict(id=self.float_id, x=round(x % C.WW, 2), y=round(y % C.WH, 2), t=text, c="%d,%d,%d" % rgb,
                                born=time.monotonic()))

    def _herb_here(self, i):
        """Herbe médicinale : une fleur épanouie à portée de pattes, en prairie ou en forêt (pas sous la neige)."""
        w = self.world
        cell = int(w._cell(w.pos[i:i + 1]))
        if int(w.biome_vis[cell]) not in (PRAIRIE, FORET):
            return False
        near = w.torus_dist(w.site_pos[:, 0], w.site_pos[:, 1], w.pos[i, 0], w.pos[i, 1]) < 3.0
        return bool((near & (w.site_kind == 1) & (w.food[w._cell(w.site_pos)] > 0.40)).any())   # 1 = fleur ; 0.40 = art.PLANT_STAGES[1] (plant visible)

    def gather_hint(self):
        """Ce que la touche E récolterait sous les pattes de la créature incarnée."""
        w, i = self.world, self.follow
        if not self.possess or i < 0:
            return ""
        if float(w.z[i]) > 0:
            return ""
        cell = int(w._cell(w.pos[i:i + 1]))
        if self._herb_here(i):
            return "herbe médicinale"
        if float(w.meat[cell]) > 2.0:
            return "viande et peau"
        if int(w.biome[cell]) == MONTAGNE:
            return "pierre"
        if float(w.food[cell]) > 0.15:
            return "bois" if int(w.biome_vis[cell]) == FORET else "fibre"
        return ""

    def _equip(self):
        p = self.profile.items
        self.world.gear[self.follow] = torch.tensor([p["lance"], p["manteau"], p["gourde"]], device=self.world.dev).float()

    def _near_camp(self):
        w, p = self.world, self.profile
        return p.camp is not None and float(w.torus_dist(w.pos[self.follow, 0], w.pos[self.follow, 1], p.camp[0], p.camp[1])) <= CAMP_RADIUS

    def _character(self, cmd, args):
        """Actions du personnage incarné. Le sac est perdu si la créature meurt ; la réserve du camp et les objets restent."""
        w, p, i = self.world, self.profile, self.follow
        if not self.possess or i < 0 or not bool(w.alive[i]):
            return "PERSONNAGE : incarne d'abord une créature (suis-la, puis I)"
        cell = int(w._cell(w.pos[i:i + 1]))
        if cmd == "FLY":                                         # mêmes règles que les sauvages : ailes, énergie, relief
            if float(w.wing[i]) <= WING_MIN:
                return "VOLER : ta créature n'a pas assez d'ailes (aile %d %%, il faut plus de %d %%)" % (
                    float(w.wing[i]) * 100, WING_MIN * 100)
            up = float(w.z[i]) <= 0
            if up and float(w.energy[i]) <= FLY_LOW_E:
                return "VOLER : trop faible pour décoller (énergie %d, il faut plus de %d)" % (float(w.energy[i]), FLY_LOW_E)
            w.lift[i] = 1.0 if up else -1.0
            return "DÉCOLLAGE : en vol, ni manger, ni boire, ni s'accoupler (A pour atterrir)" if up else "ATTERRISSAGE"
        if cmd == "HEAL":
            if p.carry["baume"] < 1:
                return "SOIGNER : pas de baume dans le sac (9 au camp : %s)" % ", ".join("%d %s" % (n, r) for r, n in BALM_COST.items())
            top = HP_PER_SIZE * float(w.size[i])
            if float(w.hp[i]) >= top:
                return "SOIGNER : ta créature n'est pas blessée"
            p.carry["baume"] -= 1
            w.hp[i] = min(top, float(w.hp[i]) + BALM_HEAL)
            self._float("+%d PV" % BALM_HEAL, (150, 235, 160))
            return "SOIGNÉ : +%d PV (%d/%d)" % (BALM_HEAL, float(w.hp[i]), top)
        if float(w.z[i]) > 0 and cmd in ("GATHER", "STASH"):
            return "EN VOL : atterris d'abord (A)"
        if cmd == "GATHER":
            if sum(p.carry.values()) >= p.capacity():
                return "RÉCOLTE : sac plein (%d), retourne au camp et stocke (G)" % p.capacity()
            biome = int(w.biome_vis[cell])
            if self._herb_here(i):                              # une fleur épanouie : herbe médicinale
                w.food[cell] -= 0.10
                p.carry["herbe"] += 1
                self._float("+1 herbe médicinale", (150, 235, 160))
                return "RÉCOLTE : +1 herbe médicinale (baume : touche 9 au camp)"
            if float(w.meat[cell]) > 2.0:                       # une carcasse : viande et peau
                w.meat[cell] -= 2.0
                p.carry["viande"] += 1
                p.carry["peau"] += 1
                self._float("+1 viande  +1 peau", (255, 170, 150))
                return "RÉCOLTE : +1 viande, +1 peau sur une carcasse"
            if int(w.biome[cell]) == MONTAGNE:
                p.carry["pierre"] += 1
                self._float("+1 pierre", (210, 210, 210))
                return "RÉCOLTE : +1 pierre"
            if float(w.food[cell]) > 0.15:                      # la végétation récoltée disparaît du sol
                what = "bois" if biome == FORET else "fibre"
                w.food[cell] -= 0.10
                p.carry[what] += 1
                self._float("+1 " + what, (200, 160, 110) if what == "bois" else (150, 235, 130))
                return "RÉCOLTE : +1 %s" % what
            return "RÉCOLTE : rien ici (bois en forêt, pierre en montagne, fibre dans l'herbe, viande et peau sur les carcasses)"
        if cmd == "EAT":
            if p.carry["viande"] < 1:
                return "MANGER : pas de viande dans le sac"
            p.carry["viande"] -= 1
            w.energy[i] = min(E_MAX, float(w.energy[i]) + MEAL)
            self._float("+%d énergie" % MEAL, (255, 230, 90))
            return "MANGER : +%d énergie" % MEAL
        if cmd == "STASH":
            if p.camp is None or not self._near_camp():         # loin du camp : on le déplace ici (la réserve suit)
                moved = p.camp is not None
                p.camp = [float(w.pos[i, 0]), float(w.pos[i, 1])]
                self._float("Camp déplacé" if moved else "Camp établi", (255, 230, 90))
                return ("CAMP déplacé ici, ta réserve suit" if moved else "CAMP établi ici") + \
                    " : reviens-y pour stocker (G) et fabriquer (5-8)"
            moved = sum(p.carry.values())
            for r in RESOURCES:
                p.stock[LOOT_AS.get(r, r)] += p.carry[r]
                p.carry[r] = 0
            self._float("+%d au camp" % moved if moved else "sac vide", (255, 230, 90))
            return "STOCK : %d ressources déposées au camp" % moved
        key = args[0].lower() if args else ""
        if key not in p.items and key != "baume":
            return "FABRIQUER : objet inconnu"
        if not self._near_camp():
            return "FABRIQUER : il faut être au camp" + ("" if p.camp else " (G pour l'établir)")
        if key == "baume":                                      # consommable : va dans le sac, se fabrique sans fin
            missing = {r: n - p.stock[r] - p.carry[r] for r, n in BALM_COST.items() if p.stock[r] + p.carry[r] < n}
            if missing:
                return "BAUME : il manque %s" % ", ".join("%d %s" % (n, r) for r, n in missing.items())
            for r, n in BALM_COST.items():
                from_stock = min(n, p.stock[r])
                p.stock[r] -= from_stock
                p.carry[r] -= n - from_stock
            p.carry["baume"] += 1
            self._float("+1 baume", (150, 235, 160))
            return "FABRIQUÉ : 1 baume (Y pour soigner, +%d PV)" % BALM_HEAL
        if p.items[key] >= ITEM_MAX:
            return "FABRIQUER : %s est déjà au niveau maximal" % key
        cost = p.cost(key)
        missing = {r: n - p.stock[r] - p.carry[r] for r, n in cost.items() if p.stock[r] + p.carry[r] < n}
        if missing:
            return "FABRIQUER %s niv. %d : il manque %s" % (key, p.items[key] + 1, ", ".join("%d %s" % (n, r) for r, n in missing.items()))
        for r, n in cost.items():                               # on puise d'abord dans la réserve, puis dans le sac
            from_stock = min(n, p.stock[r])
            p.stock[r] -= from_stock
            p.carry[r] -= n - from_stock
        p.items[key] += 1
        self._equip()
        self._float("%s niveau %d !" % (next(n for k, n, *_ in ITEMS if k == key), p.items[key]), (255, 215, 90))
        return "FABRIQUÉ : %s niveau %d" % (key, p.items[key])

    def character(self):
        """État du personnage pour l'affichage."""
        p = self.profile
        vit = None
        if self.possess and self.follow >= 0:                    # jauges de survie de la créature incarnée
            w = self.world
            j = self.follow
            vit = dict(energy=round(float(w.energy[j])), energy_max=E_MAX, water=round(float(w.water[j]) * 100),
                       sick=bool(w.sick[j]), hp=round(float(w.hp[j])), hp_max=round(HP_PER_SIZE * float(w.size[j])),
                       z=round(float(w.z[j]) * 100), wing=float(w.wing[j]) > WING_MIN)
        # Le baume suit les objets (touche 9) : son « niveau » est le nombre de baumes dans le sac
        return dict(carry=p.carry, stock=p.stock, cap=p.capacity(), camp=p.camp, vit=vit,
                    near=self.possess and self.follow >= 0 and self._near_camp(),
                    items=[[key, name, p.items[key], p.cost(key) if p.items[key] < ITEM_MAX else None, effect] for key, name, _, effect in ITEMS]
                    + [["baume", "Baume", p.carry["baume"], BALM_COST, "soigne +%d PV (Y) ; nombre dans le sac" % BALM_HEAL]])

    def score(self):
        return int((self.world.alive & (self.world.owner == self.lid)).sum())

    # ───────────────────────────── Parcours guidé, infobulle, mort ─────────────────────────────
    def _tutorial_done(self, key):
        w, p = self.world, self.profile
        if key == "bouger":
            if not self.possess:
                return False
            here = (float(w.pos[self.follow, 0]), float(w.pos[self.follow, 1]))
            if self.tuto_origin is None:
                self.tuto_origin = here
            return float(w.torus_dist(torch.tensor(here[0]), torch.tensor(here[1]), *self.tuto_origin)) > 3.0
        if key == "fibres":
            return p.carry["fibre"] + p.stock["fibre"] >= 3 or p.items["sac"] > 0
        if key == "camp":
            return p.camp is not None
        if key == "stocker":
            return sum(p.stock.values()) > 0 or p.items["sac"] > 0
        if key == "sac":
            return p.items["sac"] > 0
        if key == "pluie":
            return self.rained
        return p.items["lance"] > 0

    def tick(self):
        """Une fois par image : avance le parcours guidé et oublie les textes flottants éteints."""
        p, now = self.profile, time.monotonic()
        if self.mating and now > self.mating["until"]:
            self.mating = None
            self.message = "ACCOUPLEMENT : trop tard, le choix est refermé"
        t = self.mate_target
        if t is not None and (not bool(self.world.alive[t["id"]]) or int(self.world.age[t["id"]]) < t["age"]):
            self.mate_target = None                                 # morte (sa place a pu être reprise par une naissance)
            self.message = "CIBLE perdue : ton partenaire est mort"
        if self.web and self.partie is None and not self.spawned and now - self.born > 1.5:   # pseudo reçu (ou pas) : on arrive
            self.spawn()
        self._walk()
        self._loot()
        # Pilote automatique : incarné, immobile et sans action depuis IDLE_SECONDS, son cerveau reprend la main (elle broute
        # et fuit comme les autres) ; le premier clic ou la première flèche la rend au joueur (steer)
        c = self.world.controls.get(self.follow) if self.possess else None
        if c is not None and self.goto is None and not (c[1] > 0 and c[2] > 0) and now - self.last_input > IDLE_SECONDS:
            del self.world.controls[self.follow]
            self.message = "PILOTE AUTOMATIQUE : ta créature se débrouille seule ; clique sur la carte pour reprendre la main"
        hungry = self.hunger_alert()
        self.hungry_steps += (self.world.step_count - self.hunger_step) * bool(hungry)     # télémétrie : temps passé affamée
        self.hunger_step = self.world.step_count
        if hungry and not self.hungry:                              # une fois par passage sous le seuil
            self.message = hungry
        self.hungry = hungry is not None
        if self.partie is not None:
            self.partie.tick()
        if p.tuto < len(TUTORIAL) and self.partie is None and self._tutorial_done(TUTORIAL[p.tuto][0]):
            p.tuto += 1
            self.rained = False
            self.tuto_origin = None
            if self.possess and self.follow >= 0:               # point de départ de l'étape « bouger », pris dès maintenant
                self.tuto_origin = (float(self.world.pos[self.follow, 0]), float(self.world.pos[self.follow, 1]))
            if p.tuto == len(TUTORIAL):
                self.message = "Guide terminé !"
            self._float("Étape réussie !", (120, 230, 160))
        self.floats = [f for f in self.floats if now - f["born"] < FLOAT_SECONDS]

    def hunger_alert(self):
        """Texte d'alerte si la créature incarnée a moins de HUNGRY_E d'énergie, sinon None."""
        w, i = self.world, self.follow
        if not self.possess or i < 0 or not bool(w.alive[i]) or float(w.energy[i]) >= HUNGRY_E:
            return None
        meal = " ou H : un repas du sac" if self.profile.carry["viande"] > 0 else ""
        return "AFFAMÉE (énergie %d) : suis la flèche verte vers l'herbe%s" % (float(w.energy[i]), meal)

    def tutorial(self):
        p = self.profile
        if p.tuto >= len(TUTORIAL) or self.partie is not None:     # en partie, l'objectif remplace le guide de fabrication
            return None
        return dict(step=p.tuto + 1, total=len(TUTORIAL), text=TUTORIAL[p.tuto][1])

    def hover_info(self):
        """Lignes de l'infobulle pour la créature sous la souris : celle que le clic toucherait (_target), sinon un œuf.
        Elle reste tant que la souris est sur la carte (le client envoie « HOVER nan nan » en la quittant)."""
        if not self.hover:
            return None
        w = self.world
        i = self._target(self.hover[0], self.hover[1])
        if i < 0:
            i = self._pick(self.hover[0], self.hover[1], w.alive)
        if i < 0:
            return None
        sp = int(w.species[i])
        name = species_name(int(w.sp_seed[sp]), int(w.sp_class[sp]))
        if int(w.egg[i]) > 0:
            return ["Œuf de dinosaure", name, "éclosion dans %d pas" % int(w.egg[i])]
        cls = int(w._cls_of(w.dino[i:i + 1], w.diet[i:i + 1]))
        lines = ["%s%s" % (CLASS_NAMES[cls], " (toi)" if self.possess and i == self.follow else ""), name,
                 "énergie %d · PV %d · eau %d %% · âge %d · gén. %d" % (float(w.energy[i]), float(w.hp[i]), float(w.water[i]) * 100,
                                                                      int(w.age[i]), int(w.gen[i]))]
        if float(w.z[i]) > 0:
            lines.append("en vol, altitude %d %%" % (float(w.z[i]) * 100))
        if bool(w.sick[i]):
            lines.append("malade")
        if int(w.owner[i]) == self.lid:
            lines.append("de ta lignée")
        return lines

    def _died(self, i, replaced):
        """La créature incarnée est morte : sac perdu, le reste demeure, et on propose des descendants."""
        w, p = self.world, self.profile
        kind = int(w.death_cause[i])                         # notée par la simulation ; 0 : place reprise sans mort notée
        cause = DEATH_TEXT.get(kind, "Elle est morte.")
        lost = {r: n for r, n in p.carry.items() if n}
        for r in RESOURCES:
            p.carry[r] = 0
        p.deaths += 1
        x, y = float(w.pos[i, 0]), float(w.pos[i, 1])
        free = w.alive & (w.egg == 0)
        dist = w.torus_dist(w.pos[:, 0], w.pos[:, 1], x, y)
        options = []
        for pool in (free & (w.owner == self.lid), free):                    # d'abord sa lignée, sinon les plus proches
            d = torch.where(pool, dist, torch.full_like(dist, float("inf")))
            for j in torch.argsort(d)[:3].tolist():
                if math.isfinite(float(d[j])) and j not in [o["id"] for o in options] and len(options) < 3:
                    options.append(dict(id=j, label=w.describe(j).split("  ")[0], mine=int(w.owner[j]) == self.lid,
                                        dist=round(float(dist[j]))))
            if options:
                break
        if options and options[0]["mine"]:                  # parmi les trois membres les plus proches : le plus vigoureux d'abord
            order = self._vigor(torch.tensor([o["id"] for o in options], device=w.energy.device)).argsort(descending=True).tolist()
            options = [options[k] for k in order]
        self.death = dict(cause=cause, lost=lost, stock={r: n for r, n in p.stock.items() if n},
                          items={n: p.items[k] for k, n, *_ in ITEMS if p.items[k]}, camp=p.camp is not None, options=options)
        self.message = "MORT : " + cause[:-1].lower().replace("elle ", "ta créature ", 1) + " ; ton sac est perdu"
        self._log("mort", cause=kind,
                  vie_s=self._incarn_seconds(), age=int(w.age[i]) if not replaced else -1, faim_s=round(self.hungry_steps / 30, 1))
        self.possess = False                                # déjà comptée : release() ne la note pas une seconde fois
        if options and options[0]["mine"]:                  # pas d'écran d'arrêt : on continue aussitôt dans sa lignée
            self._reincarnate(options[0]["id"])
            self._float("Nouveau membre incarné", (120, 230, 160))
            self.message = "MORT → nouveau membre incarné (%s). Ton sac est perdu, le camp et les objets restent" % cause[:-1].lower()

    def where(self):
        """Position du viseur et biome dessous."""
        x, y = self.aim()
        return "(%d,%d) %s" % (x, y, BIOMES[int(self.world.biome_vis[int(y) * C.WW + int(x)])][0])

    def brain(self):
        """Entrées, couche cachée et sorties du cerveau de la créature suivie."""
        w = self.world
        if self.follow < 0 or w.last_x is None:
            return None
        r = lambda t: [round(v, 2) for v in t.tolist()]
        return dict(x=r(w.last_x[self.follow]), h=r(w.last_h[self.follow, 0]), o=r(w.last_o[self.follow]))

    # ───────────────────────────── Dessin ─────────────────────────────
    def _draw_dots(self, img, px, py, vis):
        """Vue d'ensemble : 1 créature = 1 pixel, couleur de sa classe (les prédateurs priment)."""
        w, cols, ph = self.world, self.W, self.H
        m = vis & (w.egg == 0) & (px >= 0) & (px < cols - 1) & (py >= 0) & (py < ph - 1)
        pidx = (py * cols + px)[m]
        cls = w.cls()[m] % 3                                        # trois types à l'écran : l'omnivore (3) se dessine en lapin
        wt = self.art.dot_weight[cls]
        acc, cnt = torch.zeros_like(img), torch.zeros(len(img), device=img.device)
        for off in ((0, 1, cols, cols + 1) if cols >= 320 else (0,)):         # points de 2x2 pixels sur les grandes images
            acc.index_add_(0, pidx + off, self.art.dot_rgb[cls] * wt[:, None])
            cnt.index_add_(0, pidx + off, wt)
        img[:] = torch.where(cnt[:, None] > 0, acc / cnt.clamp(min=1e-6)[:, None], img)

    def _draw_scene(self, img, to_screen, k, dark):
        """Végétaux + créatures en vue 3/4, tout en indexation vectorisée ; un z-buffer trie par profondeur.
        Renvoie aussi les pixels des yeux des prédateurs qui luisent (la nuit, ou dans le blizzard)."""
        w, art, cols, ph = self.world, self.art, self.W, self.H
        d, margin, lod = w.dev, 44 * k, art.lod[k]                # 34 : plus grand arbre, +10 : recul des cachés
        n_sites = len(w.site_pos)
        big = n_sites + w.N
        tg, pr, cl, gl = [], [], [], []

        def cells(t, px, py):
            h, wd = t.shape[1:]
            x = px[:, None, None] + torch.arange(wd, device=d).view(1, 1, wd) - wd // 2
            y = py[:, None, None] + torch.arange(h, device=d).view(1, h, 1) - (h - 1)      # ancré au pied
            return y * cols + x, (x >= 0) & (x < cols) & (y >= 0) & (y < ph)

        def add(t, px, py, rgb, tie, glow=None, depth=None):
            idx, ok = cells(t, px, py)
            m = ok & (t > 0)
            tg.append(idx[m])
            pr.append((((py if depth is None else depth) + margin) * big + tie)[:, None, None].expand_as(t)[m])
            cl.append(rgb[m])
            gl.append(glow[m] if glow is not None else torch.zeros_like(idx[m], dtype=torch.bool))

        def lit(t, body):
            """Couleur de chaque pixel : ton du motif x couleur du corps, plus clair en haut qu'en bas."""
            light = torch.linspace(1.10, 0.88, t.shape[1], device=d).view(1, -1, 1, 1)
            return body[:, None, None, :] * art.shade_mul[t][..., None] * light + art.shade_add[t]

        # Végétaux visibles : le stade de croissance suit la nourriture autour du plant (on les voit se faire brouter)
        if w.site_cell is None:
            w.site_cell = w._cell(w.site_pos)
        px, py, vis = to_screen(w.site_pos, margin)
        sites = vis.nonzero().squeeze(1)
        near = w.site_cell[sites]
        f = (w.food[near] + w.food[(near + 1) % (C.WW * C.WH)] + w.food[(near - 1) % (C.WW * C.WH)]) / 3
        stage = torch.bucketize(f, art.plant_stages, right=True)                # 0 = rien, 1..3
        kind = w.site_kind[sites]
        for bank, first in ((lod["small"], 0), (lod["tall"], art.n_small)):
            g = (stage > 1) & ((kind > 0) | (stage == 3)) & (kind >= first) & (kind < first + len(bank))   # herbe : haute seulement
            s = sites[g]
            t = bank[kind[g] - first, stage[g] - 1]
            light = torch.linspace(1.12, 0.86, t.shape[1], device=d).view(1, -1, 1, 1)
            rgb = torch.where((t == 4)[..., None], w.site_accent[s][:, None, None, :], art.plant_pal[t] * light)
            add(t, px[s], py[s], rgb, s)
        # Créatures visibles. Couleur : gène de couleur, éclairci par la fourrure, verdi par la maladie
        px, py, vis = to_screen(w.pos, margin)
        vis = vis & w.alive
        # Gènes bien visibles : une fourrure épaisse blanchit l'animal jusqu'à la boule de poils et l'arrondit (classe de
        # gabarit au-dessus) ; la taille choisit entre trois gabarits très contrastés
        white = (w.fur[:, None] ** 1.4) * 0.92
        body = w.color * (1 - white) + torch.tensor([0.92, 0.95, 1.0], device=d) * white
        body = torch.where(w.sick[:, None], body * 0.55 + torch.tensor([0.16, 0.27, 0.04], device=d), body) * 255.0
        is_egg = w.egg > 0
        eff = w.size * torch.where(w.age < 150, 0.7, 1.0) * (1 + 0.12 * (w.fur > 0.8))   # jeunes plus petits, poils gonflés
        size_cls = (eff > 0.9).long() + (eff > 1.1).long()
        cls = w.cls() % 3                                           # idem : pas de quatrième silhouette
        flying = w.z > 0
        in_water = (w.biome[w._cell(w.pos)] == LAC) & ~flying
        # Yeux luisants : prédateurs (renards, dinosaures), la nuit partout, sinon dans le blizzard seulement
        shine = (cls == 1) | w.dino
        if not dark:
            shine = shine & (w.torus_dist(w.pos[:, 0], w.pos[:, 1], w.storm[0], w.storm[1]) < w.storm[2]) if w.storm is not None \
                else torch.zeros_like(shine)
        sel = (vis & is_egg).nonzero().squeeze(1)
        t = lod["egg"].expand(sel.numel(), -1, -1)
        add(t, px[sel], py[sel], lit(t, body[sel]), n_sites + sel)
        for c, (bank, bank_dino, bank_bird) in enumerate(lod["bodies"]):
            for dino in (False, True):
                sel = (vis & ~is_egg & (size_cls == c) & (w.dino == dino)).nonzero().squeeze(1)
                co, si = torch.cos(w.ang[sel]), torch.sin(w.ang[sel])
                view = torch.where(si.abs() > co.abs(), torch.where(si > 0, 0, 1), 2)   # face, dos, profil
                air = flying[sel]
                pose = (torch.where(air, w.step_count // 2, w.step_count // 4) + sel) % 2   # en vol, les ailes battent plus vite
                t = bank_dino[view, pose] if dino else \
                    torch.where(air[:, None, None], bank_bird[view, pose], bank[art.class_bank[cls[sel]], view, pose])
                t = torch.where(((view == 2) & (co < 0))[:, None, None], t.flip(2), t)
                wet = in_water[sel]
                below = (torch.arange(t.shape[1], device=d) >= int(t.shape[1] * 0.6)).view(1, -1, 1)
                t = torch.where(wet[:, None, None] & below, 0, t)                # à la nage : seul le haut du corps dépasse
                wd = t.shape[2]
                # Ombre portée : ellipse sous les pattes ; en vol, elle rétrécit et pâlit avec l'altitude
                alt = w.z[sel]
                shadow = torch.ones(sel.numel(), 3 * k, wd, dtype=torch.bool, device=d)
                shadow[:, :k, :2 * k] = shadow[:, :k, -2 * k:] = shadow[:, -k:, :2 * k] = shadow[:, -k:, -2 * k:] = False
                col = (torch.arange(wd, device=d) - (wd - 1) / 2).abs().view(1, 1, -1)
                shadow &= col <= (wd / 2) * (1 - 0.6 * alt).view(-1, 1, 1)
                idx, ok = cells(shadow, px[sel], py[sel] + k)
                m = ok & shadow & ~wet[:, None, None]
                img[idx[m]] *= (0.45 + 0.4 * alt).view(-1, 1, 1).expand_as(m)[m][:, None]
                lift = (alt * 10 * k).round().long()                            # le corps monte avec l'altitude, l'ombre reste au sol
                mine = ok & shadow & (w.owner[sel] == self.lid)[:, None, None]      # sa lignée : un halo à sa couleur au sol
                gold = self.goldwave is not None and 0 <= w.step_count - self.goldwave[0] < 90      # cap franchi : troupeau doré
                img[idx[mine]] = img[idx[mine]] * 0.35 + torch.tensor((255, 215, 90) if gold else self.rgb, device=d).float() * 0.65
                upper = (torch.arange(t.shape[1], device=d) < int(t.shape[1] * 0.55)).view(1, -1, 1)
                depth = py[sel] + air.long() * ph                               # les volants passent devant tout ce qui est au sol
                # À couvert : le corps passe derrière le feuillage proche, un peu assombri ; les oreilles et le dos dépassent
                low = w.hidden[sel][:, None, None] & (torch.arange(t.shape[1], device=d) >= int(t.shape[1] * 0.35)).view(1, -1, 1)
                add(torch.where(low, 0, t), px[sel], py[sel] - lift, lit(t, body[sel]), n_sites + sel,
                    (t == 6) & upper & shine[sel][:, None, None], depth)
                add(torch.where(low, t, 0), px[sel], py[sel] - lift, lit(t, body[sel] * 0.8), n_sites + sel, None, depth - 10 * k)
        # Z-buffer : pour chaque pixel, le motif dont le pied est le plus bas à l'écran l'emporte
        tgt, prio, rgb, glow = torch.cat(tg), torch.cat(pr), torch.cat(cl), torch.cat(gl)
        zbuf = torch.full((cols * ph,), -1, dtype=torch.long, device=d).scatter_reduce_(0, tgt, prio, "amax")
        win = zbuf[tgt] == prio
        img[tgt[win]] = rgb[win]
        eyes = tgt[win & glow]
        # Lignées des autres joueurs : petit trait à leur couleur au-dessus de la tête (la sienne a déjà son halo au sol)
        hungry, line, _ = self._head_slot()                         # un seul repère par tête : faim, sinon lignée
        own = (vis & line).nonzero().squeeze(1)
        if own.numel():
            colors = torch.tensor(PLAYER_COLORS, device=d).float()[(w.owner[own] - 1) % len(PLAYER_COLORS)]
            for dx in range(-k, k + 1):
                x, y = px[own] + dx, py[own] - 12 * k
                ok = (x >= 0) & (x < cols) & (y >= 0) & (y < ph)
                img[(y * cols + x)[ok]] = colors[ok]
        sel = (hungry & vis).nonzero().squeeze(1)                   # faim de sa lignée : une icône au-dessus de la tête
        if sel.numel():
            rows, rgb = ICONS["hungry"]
            pat = torch.tensor([[b == "1" for b in r] for r in rows], device=d).repeat_interleave(k, 0).repeat_interleave(k, 1)
            t = pat[None].expand(sel.numel(), -1, -1)
            idx, ok = cells(t, px[sel], py[sel] - 14 * k - (w.z[sel] * 10 * k).round().long())
            img[idx[ok & t]] = torch.tensor(rgb, device=d).float()
        return px, py, eyes

    def _head_slot(self, cue=None):
        """Un seul repère au-dessus de chaque tête, par priorité : icône de l'incarnée (danger d'abord) ou numéro de
        partenaire, puis faim de sa lignée, puis lignée. Renvoie (masque faim, masque trait des autres lignées, chevron ?)."""
        w, f = self.world, self.follow
        ok = w.alive & (w.egg == 0)
        hungry = ok & (w.owner == self.lid) & (w.energy < HUNGRY_E) & (self.lid > 0)
        line = ok & (w.owner > 0) & (w.owner != self.lid)
        for j, *_ in self.mate_marks():                             # le numéro prend la place
            hungry[j] = line[j] = False
        if f < 0:
            return hungry, line, False
        line[f] = False                                             # la créature suivie a son chevron, pas de trait
        if self.possess:
            hungry[f] = False                                       # l'incarnée a sa jauge
        return hungry, line, not (cue and cue["icon"]) and not bool(hungry[f])

    def _loot(self):
        """Butin des traces de mort : la créature incarnée le ramasse en passant, au sol, s'il reste de la place au sac."""
        w, p, i = self.world, self.profile, self.follow
        if not self.possess or i < 0 or not bool(w.alive[i]) or float(w.z[i]) > 0 or sum(p.carry.values()) >= p.capacity():
            return
        x, y, r = float(w.pos[i, 0]), float(w.pos[i, 1]), math.ceil(LOOT_REACH)
        o = torch.arange(-r, r + 1, device=w.dev)
        cells = (((int(y) + o) % C.WH)[:, None] * C.WW + ((int(x) + o) % C.WW)[None, :]).reshape(-1)
        age = w.step_count - w.gore_t[cells]
        hit = (w.gore_loot[cells] & (w.gore_kind[cells] > 0) & (age >= LOOT_DELAY) & (age < LOOT_STEPS)
               & (w.torus_dist(w.cell_x[cells], w.cell_y[cells], x, y) < LOOT_REACH)).nonzero()
        if not hit.numel():
            return
        c = int(cells[hit[0, 0]])
        kind = int(w.gore_kind[c])
        w.gore_loot[c] = False
        if LOOT[kind] == "viande":
            w.meat[c] = (w.meat[c] - 2.0).clamp(min=0)          # prise sur la carcasse, comme une récolte
        p.carry[LOOT[kind]] += 1
        self._float("+1 " + LOOT[kind], (255, 230, 90), float(w.cell_x[c]), float(w.cell_y[c]))
        self.pull = [kind, c, LOOT_PULL]
        self.message = "BUTIN : +1 %s, ramassé au passage" % LOOT[kind]

    def _draw_gore(self, img, x0, y0, sx, k, layers=range(GORE_LAYERS)):
        """Traces de mort des cellules visibles : chaque gabarit (art.gore) est tourné selon la direction notée par la
        simulation (sauf ses lignes en repère fixe : fumée, flammes, bulles, butin), posé couche par couche ; chaque ligne
        passe de sa couleur de début à sa couleur de fin sur sa propre durée, et la trace s'efface à la fin. Le butin
        reste net tant qu'il est là, oscille d'un pixel, prend un contour doré à l'approche de la créature incarnée, et
        file vers elle quand elle le ramasse."""
        w, d, cols, ph = self.world, self.world.dev, self.W, self.H
        gx = torch.arange(math.floor(x0 / sx) - 2, math.ceil((x0 + cols) / sx) + 2, device=d)
        gy = torch.arange(math.floor(y0 / sx) - 2, math.ceil((y0 + ph) / sx) + 2, device=d)
        cell = ((gy % C.WH)[:, None] * C.WW + (gx % C.WW)[None, :]).reshape(-1)
        age = w.step_count - w.gore_t[cell]
        sel = ((w.gore_kind[cell] > 0) & (age >= 0) & ((age < GORE_STEPS) | (w.gore_loot[cell] & (age < LOOT_STEPS)))).nonzero().squeeze(1)
        c, age = cell[sel], age[sel].float()[:, None]
        px = (torch.floor((gx[sel % len(gx)] + 0.5) * sx) - x0).long()[:, None]
        py = (torch.floor((gy[sel // len(gx)] + 0.5) * sx) - y0).long()[:, None]
        kind, loot = w.gore_kind[c].long()[:, None], w.gore_loot[c][:, None]
        near = only = torch.zeros_like(loot)
        if self.possess and self.follow >= 0:
            fx, fy = float(w.pos[self.follow, 0]), float(w.pos[self.follow, 1])
            near = (w.torus_dist(w.cell_x[c], w.cell_y[c], fx, fy) < 2 * LOOT_REACH)[:, None]
            if self.pull and GORE_LAYERS - 1 in layers:             # l'objet ramassé : une trace de plus, butin seul, en route
                pk, pc, left = self.pull
                self.pull = [pk, pc, left - 1] if left > 1 else None
                to_px = lambda v, cam, size, o: math.floor((cam + (v - cam + size / 2) % size - size / 2) * sx) - o
                f = 1 - left / (LOOT_PULL + 1)
                ends = [[to_px(float(a), cam, size, o) for a in (b, e)] for b, e, cam, size, o in
                        ((w.cell_x[pc], fx, self.cam[0], C.WW, x0), (w.cell_y[pc], fy, self.cam[1], C.WH, y0))]
                one = lambda v, like: torch.tensor([[v]], device=d, dtype=like.dtype)
                c = torch.cat([c, one(pc, c)[0]])
                px, py = (torch.cat([q, one(round(b + (e - b) * f), q)]) for q, (b, e) in zip((px, py), ends))
                age, kind = torch.cat([age, one(GORE_T[4] * GORE_STEPS + 1, age)]), torch.cat([kind, one(pk, kind)])
                loot, near, only = (torch.cat([q, one(v, loot)]) for q, v in ((loot, True), (near, True), (only, True)))
        if not c.numel():
            return
        frac = age / GORE_STEPS
        co, si = w.gore_dir[c].cos()[:, None], w.gore_dir[c].sin()[:, None]
        flip = torch.where(torch.frac(c * 0.618034) > 0.5, 1.0, -1.0)[:, None]     # miroir selon la cellule : traces variées
        fade = ((1 - frac) / 0.15).clamp(max=1.0)
        blink, bob = torch.floor(age / 12) % 2 == 0, (torch.floor(age / 15) % 2).long()
        block = torch.arange(k, device=d)
        gold = torch.tensor([255.0, 215.0, 0.0], device=d)
        for g in (self.art.gore[n] for n in layers):
            fixed, item = g[:, 15] > 0, g[:, 17] > 0
            u, v = g[:, 2], torch.where(fixed, g[:, 3], g[:, 3] * flip)
            seed = torch.frac(torch.sin(c[:, None] * 12.9898 + torch.arange(len(g), device=d) * 78.233) * 43758.5453).abs()
            live = (kind == g[:, 0].long()) & (frac >= g[:, 11]) & (frac < g[:, 12]) & (age >= g[:, 13]) & (seed < g[:, 14]) \
                & (loot | ~item) & (item | ~only) & (blink | (g[:, 16] == 0))
            i, r = live.nonzero().unbind(1)
            if not i.numel():
                continue
            cr, sr = torch.where(fixed[r], 1.0, co[i, 0]), torch.where(fixed[r], 0.0, si[i, 0])
            x = px[i, 0] + (u[r] * cr - v[i, r] * sr).round().long() * k
            y = py[i, 0] + ((u[r] * sr + v[i, r] * cr).round().long() - bob[i, 0] * item[r]) * k
            x = (x[:, None, None] + block.view(1, 1, -1)).expand(-1, k, k).reshape(-1)
            y = (y[:, None, None] + block.view(1, -1, 1)).expand(-1, k, k).reshape(-1)
            f = ((frac[i] - g[r, 11:12]) / (g[r, 12:13] - g[r, 11:12]).clamp(min=1e-6)).clamp(0, 1)
            rgb = g[r, 4:7] * (1 - f) + g[r, 7:10] * f
            rgb = torch.where(((g[r, 17] == 2) & near[i, 0])[:, None], gold, rgb).repeat_interleave(k * k, 0)
            a = (g[r, 10:11] * torch.where(item[r][:, None], 1.0, fade[i])).repeat_interleave(k * k, 0)
            ok = (x >= 0) & (x < cols) & (y >= 0) & (y < ph)
            idx = (y * cols + x)[ok]
            img[idx] = img[idx] * (1 - a[ok]) + rgb[ok] * a[ok]

    def _plot(self, img, cols, ph, points, rgb):
        """Pose quelques pixels (liste de (x, y)) en ignorant ceux hors écran : une seule écriture sur le GPU."""
        idx = [y * cols + x for x, y in points if 0 <= x < cols and 0 <= y < ph]
        if idx:
            img[torch.tensor(idx, device=img.device)] = torch.tensor(rgb, device=img.device, dtype=img.dtype)

    def _glyph(self, img, cols, ph, x0, y0, rows, lod, rgb):
        """Petit motif pixel (chiffre, icône) agrandi lod fois, avec une ombre : lisible sur la neige comme sur l'herbe."""
        cells = [(x0 + c * lod + a, y0 + r * lod + b) for r, row in enumerate(rows) for c, bit in enumerate(row)
                 if bit == "1" for a in range(lod) for b in range(lod)]
        self._plot(img, cols, ph, [(x + 1, y + 1) for x, y in cells], (20.0, 20.0, 30.0))
        self._plot(img, cols, ph, cells, tuple(map(float, rgb)))

    def _draw_cues(self, img, cols, ph, fx, fy, lod, cue):
        """Jauge d'énergie sous les pattes, icône au-dessus de la tête, flèche en orbite vers le plus urgent."""
        # Jauge : rouge quand elle a faim, jaune en chemin, vert vif dès qu'elle peut s'accoupler (seuil de reproduction)
        width, y = 12 * lod, fy + 4 * lod
        fill = min(1.0, cue["energy"] / max(cue["thr"], 1e-6))
        rgb = (90.0, 255.0, 110.0) if fill >= 1 else (255.0, 90.0, 80.0) if cue["energy"] < HUNGRY_E else (255.0, 210.0, 70.0)
        bar = [(fx - width // 2 + a, y + b) for a in range(width) for b in range(lod)]
        self._plot(img, cols, ph, bar, (25.0, 25.0, 35.0))
        self._plot(img, cols, ph, bar[:int(len(bar) * fill) // lod * lod], rgb)
        if cue["icon"]:
            rows, color = ICONS[cue["icon"]]
            self._glyph(img, cols, ph, fx - lod, fy - 18 * lod, rows, lod, color)
        if cue["arrow"]:
            dx, dy, color = cue["arrow"]
            n = math.hypot(dx, dy) or 1.0
            ux, uy = dx / n, dy / n
            cx, cy, r = fx, fy - 5 * lod, 11 * lod
            head = []
            for t in range(3 * lod):                                 # pointe de flèche : s'élargit en reculant
                for s in range(-(t // 2), t // 2 + 1):
                    head.append((round(cx + ux * (r - t) - uy * s), round(cy + uy * (r - t) + ux * s)))
            self._plot(img, cols, ph, [(x + 1, y + 1) for x, y in head], (20.0, 20.0, 30.0))
            self._plot(img, cols, ph, head, tuple(map(float, color)))

    def _draw_minimap(self, img):
        """Plan du monde en haut à droite : biomes, dinosaures, lignée du joueur, créature suivie, cadre de la vue."""
        w, cols, ph, d = self.world, self.W, self.H, self.world.dev
        mh, mw = w.mini.shape[:2]
        zoom = 2 if cols >= 320 else 1
        if cols < mw * zoom + 12 or ph < mh * zoom + 8:
            return
        stride = C.WW / mw
        m = w.mini.clone().view(-1, 3)
        active = w.alive & (w.egg == 0)
        mcell = (w.pos[:, 1] / stride).long().clamp(max=mh - 1) * mw + (w.pos[:, 0] / stride).long().clamp(max=mw - 1)
        m[mcell[active & w.dino]] = torch.tensor([255.0, 90.0, 255.0], device=d)
        m[mcell[active & (w.owner == self.lid)]] = torch.tensor(self.rgb, device=d).float()
        if self.follow >= 0:
            m[mcell[self.follow]] = torch.tensor([255.0, 240.0, 60.0], device=d)
        vw, vh = max(1, int(self.view_w / stride)), max(1, int(self.view_w * ph / cols / stride))
        x0, y0 = int((self.cam[0] - self.view_w / 2) // stride), int((self.cam[1] - self.view_w * ph / cols / 2) // stride)
        frame = [((x0 + i) % mw, (y0 + j) % mh) for i in range(min(vw, mw) + 1) for j in (0, vh)] + \
                [((x0 + i) % mw, (y0 + j) % mh) for j in range(min(vh, mh) + 1) for i in (0, vw)]
        self._plot(m, mw, mh, frame, (255.0, 255.0, 255.0))
        qg = self.quest_goal()
        if qg is not None and (w.step_count // 10) % 2:            # balise de la quête : point doré qui clignote
            gx, gy = int(qg[0] / stride), int(qg[1] / stride)
            self._plot(m, mw, mh, [((gx + a) % mw, (gy + b) % mh) for a in (-1, 0, 1) for b in (-1, 0, 1)], tuple(map(float, QUEST_RGB)))
        m = m.view(mh, mw, 3).repeat_interleave(zoom, 0).repeat_interleave(zoom, 1)
        view = img.view(ph, cols, 3)
        left = cols - mw * zoom - 2
        view[1:mh * zoom + 3, left - 1:left + mw * zoom + 1] = 12.0               # bordure sombre
        view[2:mh * zoom + 2, left:left + mw * zoom] = m

    def image(self):
        """Image RGB quantifiée [hauteur_px, largeur_px, 3] de la vue courante."""
        w, d, cols, ph = self.world, self.world.dev, self.W, self.H
        self.tick()
        if self.follow >= 0:                                        # la caméra suit la créature, au plus court sur le tore
            replaced = bool(w.alive[self.follow]) and int(w.age[self.follow]) < self.follow_age
            if not bool(w.alive[self.follow]) or replaced:          # morte, ou sa place déjà reprise par une naissance
                dead = self.follow
                if self.possess:
                    self._died(dead, replaced)
                else:
                    self.message = "SUIVI : la créature n°%d est morte" % dead
                if self.follow == dead:                             # sinon _died vient d'incarner un autre membre : on le garde
                    self.release()
            else:
                self.follow_age = int(w.age[self.follow])
                for i, size in ((0, C.WW), (1, C.WH)):
                    delta = (float(w.pos[self.follow, i]) + self.cam_off[i] - self.cam_target[i]) % size
                    self.cam_target[i] += delta - size if delta > size / 2 else delta
        for i in (0, 1):                                            # caméra lissée vers sa cible
            self.cam[i] += (self.cam_target[i] - self.cam[i]) * 0.3
        sx = cols / self.view_w                                     # pixels par unité de monde
        sprites = sx >= (SPRITE_WEB if self.web else SPRITE_PX)     # web : pas de sprites minuscules entassés, des points
        lod = 1 if sx < 2.2 else 2 if sx < 4.4 else 4
        cx, cy = self.cam
        x0, y0 = round(cx * sx) - cols // 2, round(cy * sx) - ph // 2
        # Sol : chaque pixel écran -> pixel monde -> cellule (biome + nourriture). Le grain est ancré au monde.
        k = torch.arange(cols * ph, device=d)
        X, Y = k % cols + x0, k // cols + y0
        xh, yh = X % 4093, Y % 4091
        n1 = torch.frac(torch.sin(xh * 12.9898 + yh * 78.233) * 43758.5453).abs()
        n2 = torch.frac(torch.sin(xh * 39.3468 + yh * 11.135) * 24634.6345).abs()
        wx, wy = (X + 0.5) / sx, (Y + 0.5) / sx
        jit = 1.4 if sprites else 0.0                               # frontières de biomes tramées plutôt qu'en escalier
        cell = ((wy + (n2 - 0.5) * jit) % C.WH).long().clamp(max=C.WH - 1) * C.WW + ((wx + (n1 - 0.5) * jit) % C.WW).long().clamp(max=C.WW - 1)
        b = w.biome_vis[cell]
        t = w.step_count
        T = lambda *v: torch.tensor(v, device=d, dtype=torch.float32)

        def h(a, c):
            """Hachage d'un couple d'entiers (pixels du monde) -> [0, 1) : grain, décor et particules, sans état."""
            return torch.frac(torch.sin((a % 4093) * 12.9898 + (c % 4091) * 78.233) * 43758.5453).abs()

        def at(ox, oy):
            """Cellule du monde sous chaque pixel, décalée de (ox, oy) unités."""
            return ((wy + oy) % C.WH).long().clamp(max=C.WH - 1) * C.WW + ((wx + ox) % C.WW).long().clamp(max=C.WW - 1)

        light = min(1.0, max(0.0, 0.5 + 0.9 * math.sin(math.tau * t / DAY_STEPS)))     # 1 plein jour .. 0 nuit noire
        img = w.b_bare[b] + w.food[cell][:, None] * (w.b_lush[b] - w.b_bare[b])
        img = img + (0.5 * w.dry[cell] * (b != LAC))[:, None] * (T(112.0, 94.0, 62.0) - img)        # sol desséché
        # Grain organique (par pixel et par tuile du monde), relief accentué, berges assombries : de la profondeur
        tile = torch.frac(torch.sin(cell.float() * 0.731 + 1.7) * 43758.5453).abs()
        grain = (0.89 + 0.12 * n1 + 0.10 * (tile - 0.5)) * (1 - 0.32 * w.bank[cell])
        waves = 0.88 + 0.10 * torch.sin(wx * 1.1 + wy * 0.7 + t * 0.12) + 0.30 * w.shore[cell]             # écume au bord
        img = img * (torch.where(b == LAC, waves, grain) * w.shade[cell] ** 1.5)[:, None]
        if sprites:                                                 # décor : mousse, brins d'herbe, cailloux, ossements
            green = (b == PRAIRIE) | (b == FORET)
            stony = (b == MONTAGNE) | (b == DESERT) | (b == TOUNDRA)
            for m, rgb, a in ((green & (n2 > 0.955) & (tile > 0.35), (26.0, 58.0, 34.0), 0.45),
                              (green & (n1 > 0.972) & (w.food[cell] > 0.35), (92.0, 128.0, 66.0), 0.6),
                              (stony & (n2 > 0.982) & (n1 < 0.6), (128.0, 130.0, 138.0), 0.7),
                              ((w.meat[cell] > 4.0) & (n2 > 0.55), (196.0, 186.0, 166.0), 1.0)):
                img = torch.where(m[:, None], img * (1 - a) + T(*rgb) * a, img)
            self._draw_gore(img, x0, y0, sx, lod, range(GORE_LAYERS - 2))   # traces de mort, sous les créatures
        flames = w.fire[cell]

        def to_screen(pos, margin=24):
            px = torch.floor((cx + (pos[:, 0] - cx + C.WW / 2) % C.WW - C.WW / 2) * sx).long() - x0
            py = torch.floor((cy + (pos[:, 1] - cy + C.WH / 2) % C.WH - C.WH / 2) * sx).long() - y0
            return px, py, (px > -margin) & (px < cols + margin) & (py > -margin) & (py < ph + margin)

        eyes = None
        if sprites:
            px, py, eyes = self._draw_scene(img, to_screen, lod, light < 0.35)
            self._draw_gore(img, x0, y0, sx, lod, range(GORE_LAYERS - 2, GORE_LAYERS))   # butin : par-dessus arbres et créatures
        embers = None
        if w.fire_on:                                               # flammes vacillantes, fumée qui monte, braises
            flick = torch.frac(n1 * 7.0 + t * 0.37)
            flames = flames & (torch.frac(n2 * 5.0 + t * 0.21) > 0.3)
            fire_rgb = T(255.0, 80.0, 20.0) + flick[:, None] * T(0.0, 150.0, 40.0)
            img = torch.where(flames[:, None], fire_rgb, img)
            sway = 0.6 * torch.sin(wy * 0.8 + t * 0.15)
            below = w.fire[at(sway, 2.0)] | w.fire[at(-sway, 4.0)]
            smoke = below & ~flames & (h(X // 3, (Y + t // 2) // 3) > 0.3)
            img = torch.where(smoke[:, None], img * 0.55 + T(70.0, 66.0, 64.0) * 0.45, img)
            embers = (w.fire[at(0.0, 1.5)] | below) & (h(X, Y + t) > 0.985)      # le motif remonte d'un pixel par pas
        snow = None
        if w.storm is not None:                                     # blizzard : voile glacé et neige oblique
            sxc, syc, sr = w.storm[:3]
            dist = w.torus_dist(wx % C.WW, wy % C.WH, sxc, syc)
            inside = ((sr - dist) / 4.0).clamp(0, 1)
            ring = (dist - sr).abs() < max(0.3, 1.5 * self.view_w / cols)  # bord du blizzard au sol : on voit où en sortir
            img = torch.where(ring[:, None], img * 0.35 + T(225.0, 238.0, 255.0) * 0.65, img)
            if bool((inside > 0).any()):
                img = img + (0.30 * inside)[:, None] * (T(176.0, 190.0, 214.0) - img)
                u, v = X + 2 * t, Y - 3 * t
                snow = ((h(u, v) > 0.986) | (h(u - 1, v + 1) > 0.986)) & (inside > 0)
        # Nuages proches de la vue : voile blanc, traits de pluie dessous
        reach = self.view_w * 0.75 + 25
        close = w.torus_dist(w.cloud_pos[:, 0], w.cloud_pos[:, 1], cx % C.WW, cy % C.WH) < reach
        if bool(close.any()):
            cp, cr = w.cloud_pos[close], w.cloud_r[close]
            dx = ((wx[None, :] - cp[:, 0:1] + C.WW / 2) % C.WW - C.WW / 2).abs()
            dy = ((wy[None, :] - cp[:, 1:2] + C.WH / 2) % C.WH - C.WH / 2).abs()
            cover = (1 - torch.hypot(dx, dy) / cr[:, None]).clamp(min=0).max(0).values
            drops = (cover > 0.3) & (torch.frac(n1 * 3.0 + (Y + t * 2) * 0.137) > 0.86)
            img = img + (cover.clamp(max=0.75) * 0.45)[:, None] * (T(150.0, 160.0, 176.0) - img)              # brume grise
            img = torch.where(drops[:, None], img * 0.6 + T(50.0, 76.0, 120.0), img)
        # Jour / nuit : la nuit est sombre et bleue (le feu reste lumineux)
        lit = img * T(0.40 + 0.60 * light, 0.45 + 0.55 * light, 0.62 + 0.38 * light)
        img = torch.where(flames[:, None], img, lit) if w.fire_on else lit
        if not sprites:                                             # vue d'ensemble : points lumineux, de jour comme de nuit
            px, py, vis = to_screen(w.pos, 0)
            self._draw_dots(img, px, py, vis & w.alive)
        else:                                                       # lumières, après la nuit : elles ressortent dans le noir
            spores = h(X + t // 3, Y - t // 5) > 0.9988             # poussière et spores en suspension, qui dérivent
            img = torch.where(spores[:, None], img * 0.55 + T(196.0, 206.0, 150.0) * 0.45, img)
            if self.possess and self.follow >= 0:                   # halo chaud autour de la créature incarnée
                hx, hy = int(px[self.follow]), int(py[self.follow]) - 4 * lod
                dd = torch.hypot((k % cols - hx).float(), (k // cols - hy).float())
                g = ((1 - dd / (30.0 * lod)).clamp(min=0) ** 2) * (0.10 + 0.30 * (1 - light))
                img = img + g[:, None] * (T(255.0, 196.0, 130.0) - img)
            if eyes is not None and eyes.numel():
                img[eyes] = T(255.0, 150.0, 60.0)
            if embers is not None:
                img = torch.where(embers[:, None], T(255.0, 180.0, 70.0), img)
            if snow is not None:
                img = torch.where(snow[:, None], img * 0.2 + T(232.0, 238.0, 250.0) * 0.8, img)

            def ring(x, y, r, rgb, a, width=0.7):
                """Anneau lumineux de rayon r (unités du monde) centré en (x, y), épais d'environ width x lod pixels."""
                m = ((w.torus_dist(wx % C.WW, wy % C.WH, x, y) - r).abs() * sx < width * lod).float() * a
                return img + m[:, None] * (T(*rgb) - img)

            for x, y, r, end in w.scars:                            # cratères fumants : sol calciné, braises, fumée qui monte
                left = (end - t) / SCAR_STEPS
                if left <= 0:
                    continue
                dist = w.torus_dist(wx % C.WW, wy % C.WH, x, y)
                burnt = (1 - dist / r).clamp(0, 1) ** 0.5 * min(1.0, 3 * left)
                img = img + (0.75 * burnt)[:, None] * (T(26.0, 22.0, 20.0) - img)
                glow = (burnt > 0.3) & (h(X, Y) > 0.97 - 0.02 * left)
                img = torch.where(glow[:, None], T(255.0, 120.0, 40.0), img)
                smoke = (dist < r * 1.4) & (h(X // 2, (Y + t // 2) // 2) > 1.05 - 0.5 * left)
                img = torch.where(smoke[:, None], img * 0.5 + T(96.0, 92.0, 90.0) * 0.5, img)
            for cx_, cy_, r, kind, front in w.waves:               # front de pousse de la Manne et de la Pluie
                img = ring(cx_, cy_, front, (140.0, 255.0, 140.0) if kind == "FOOD" else (130.0, 200.0, 255.0), 0.55)
            if self.cry_wave is not None and 0 <= t - self.cry_wave[2] < 20:     # onde du cri d'alerte
                img = ring(self.cry_wave[0], self.cry_wave[1], CRY_RADIUS * (t - self.cry_wave[2] + 1) / 20, (255.0, 236.0, 190.0), 0.7)
            if self.goldwave is not None and 0 <= t - self.goldwave[0] < 60:     # cap franchi : onde dorée sur le troupeau
                img = ring(self.goldwave[1], self.goldwave[2], 40.0 * (t - self.goldwave[0] + 1) / 60, (255.0, 215.0, 90.0), 0.8, 1.2)
            qg = self.quest_goal()
            if qg is not None and float(w.torus_dist(torch.tensor(cx % C.WW), torch.tensor(cy % C.WH), *qg)) < self.view_w + QUEST_RADIUS:
                img = ring(qg[0], qg[1], QUEST_RADIUS * (0.9 + 0.1 * math.sin(t * 0.15)), QUEST_RGB, 0.6, 1.2)   # balise qui pulse
            if w.last_x is not None:                                # renards en chasse : cercle rouge dès qu'ils sentent une proie
                hunt = (w.cls() == 1) & w.alive & (w.egg == 0) & (w.last_x[:, 3:6].max(1).values > 0.3)
                if self.possess and self.follow >= 0:               # seulement ceux qui menacent la créature incarnée
                    hunt &= w.near(float(w.pos[self.follow, 0]), float(w.pos[self.follow, 1]), HUNT_RING)
                else:
                    hunt &= False
                vis_hunt = hunt & (px > -8 * lod) & (px < cols + 8 * lod) & (py > -8 * lod) & (py < ph + 12 * lod)
                sel = vis_hunt.nonzero().squeeze(1)
                if sel.numel():
                    a = torch.arange(32, device=d) / 32 * math.tau
                    rx = (px[sel, None] + (7 * lod * torch.cos(a))).round().long()
                    ry = (py[sel, None] - 3 * lod + (4 * lod * torch.sin(a))).round().long()
                    ok = (rx >= 0) & (rx < cols) & (ry >= 0) & (ry < ph)
                    idx = (ry * cols + rx)[ok]
                    img[idx] = img[idx] * 0.4 + T(255.0, 60.0, 50.0) * 0.6
        for c in w.craters:                                         # flashs (météore, pluie) et éclats de mana
            glow = ((1 - w.torus_dist(wx % C.WW, wy % C.WH, c[0], c[1]) / c[2]).clamp(min=0) * (c[3] / 45.0))
            img = img + glow[:, None] * (T(*c[4]) - img)
            img = torch.where(((glow > 0.05) & (h(X, Y + 2 * t) > 0.99))[:, None], T(200.0, 222.0, 255.0), img)
        cue = self.cues() if sprites else None
        if self.follow >= 0 and sprites:                            # chevron jaune au-dessus de la créature suivie
            if self._head_slot(cue)[2]:                             # sauf si une icône (état, faim) occupe déjà la place
                fx, fy = int(px[self.follow]), int(py[self.follow]) - 13 * lod
                rgb = (120.0, 255.0, 140.0) if self.possess else (255.0, 235.0, 60.0)
                self._plot(img, cols, ph, [(fx + i * lod + j, fy + (2 - abs(i)) * lod + j2) for i in range(-2, 3)
                                           for j in range(lod) for j2 in range(lod)], rgb)
        elif not self.web:                                          # viseur au centre (terminal) : là où tombent les pouvoirs
            mx, my = cols // 2, ph // 2
            self._plot(img, cols, ph, [(mx - 3, my), (mx - 2, my), (mx + 2, my), (mx + 3, my),
                                       (mx, my - 3), (mx, my - 2), (mx, my + 2), (mx, my + 3)], (255.0, 255.0, 255.0))
        for j, k, _, rgb in self.mate_marks() if sprites else ():  # partenaires proposés ou cible : numéro à la couleur du trait
            self._glyph(img, cols, ph, int(px[j]) - 2 * lod, int(py[j]) - 15 * lod, DIGITS[k], lod, rgb)
        if cue is not None:                                         # repères de la créature incarnée, dans le monde
            fx, fy = int(px[self.follow]), int(py[self.follow])
            self._draw_cues(img, cols, ph, fx, fy, lod, cue)
        goal = self._goal() if sprites and self.possess and self.goto is not None and "x" in self.goto else None
        if goal is not None:                                        # repère au sol du clic : un anneau qui pulse
            gx = math.floor((cx + (goal[0] - cx + C.WW / 2) % C.WW - C.WW / 2) * sx) - x0
            gy = math.floor((cy + (goal[1] - cy + C.WH / 2) % C.WH - C.WH / 2) * sx) - y0
            r = (3 + (t // 6) % 3) * lod
            ring = {(gx + round(r * math.cos(a / 16 * math.tau)), gy + round(0.6 * r * math.sin(a / 16 * math.tau))) for a in range(16)}
            self._plot(img, cols, ph, [(x + 1, y + 1) for x, y in ring], (20.0, 20.0, 30.0))
            self._plot(img, cols, ph, list(ring) + [(gx, gy)], (255.0, 228.0, 150.0))
        for x, y, rgb in w.camps if sprites else ():                # camps des joueurs : une petite tente
            tx = math.floor((cx + (x - cx + C.WW / 2) % C.WW - C.WW / 2) * sx) - x0
            ty = math.floor((cy + (y - cy + C.WH / 2) % C.WH - C.WH / 2) * sx) - y0
            if -20 < tx < cols + 20 and -20 < ty < ph + 20:
                h = 5 * lod
                self._plot(img, cols, ph, [(tx + i, ty - r) for r in range(h) for i in range(-(h - r), h - r + 1)], rgb)
                self._plot(img, cols, ph, [(tx + i, ty - r) for r in range(h // 2) for i in range(1 - lod, lod)], (30.0, 24.0, 20.0))
        if self.show_map:
            self._draw_minimap(img)
        # Quantification (pas de 8) : plus de répétitions -> meilleure compression
        return ((img / 8).round() * 8).clamp(0, 255).view(ph, cols, 3)

    def status(self, tag):
        """Ligne d'état du terminal : courbes de population, puis fiche de la créature suivie ou défi en cours."""
        w, seg = self.world, []
        if self.partie is not None:                                 # en partie : l'objectif et la crise d'abord
            info = self.partie.info()
            seg.append((" %s | %s " % (info["title"], info["text"]), "255;215;120"))
        felt = self.sensors()
        if felt:
            seg.append((" " + "  ".join(felt) + " ", "255;120;120"))
        if (self.mating or self.mate_target is not None) and self.partie is None:
            seg.append((" " + self.mate_text() + " ", "255;200;230"))
        for k, (name, rgb) in enumerate((("Lapins", "150;200;255"), ("Renards", "255;150;80"), ("Dinos", "200;120;255"))):
            vals = [h[k] for h in w.history] or [0]
            top = max(max(vals), 1)
            seg.append((" %s " % name, "150;150;150"))
            seg.append(("".join(SPARK[min(7, v * 8 // top)] for v in vals[-8:]), rgb))
        seg.append(("  Mana %d  Lignée %d " % (self.mana, self.score()), "%d;%d;%d" % self.rgb))
        if self.possess and self.follow >= 0:
            p = self.profile
            seg.append((" Sac %d/%d %s | Camp %s | %s  " % (
                sum(p.carry.values()), p.capacity(), " ".join("%s %d" % (r, n) for r, n in p.carry.items() if n) or "vide",
                " ".join("%s %d" % (r, n) for r, n in p.stock.items() if n) or ("vide" if p.camp else "aucun (G)"),
                " ".join("%s %d" % (name, p.items[key]) for key, name, *_ in ITEMS)), "255;190;120"))
        if self.death:                                              # écran de mort du terminal : tient sur la ligne d'état
            d = self.death
            nxt = d["options"][0] if d["options"] else None
            seg.append((" MORT. " + ("I : continuer avec %s%s, " % (nxt["label"], " (ta lignée)" if nxt["mine"] else "") if nxt else "")
                        + "Échap : rester dieu ", "255;120;120"))
        guide = self.tutorial()
        if guide:
            seg.append((" Étape %d/%d : %s " % (guide["step"], guide["total"], guide["text"]), "120;230;160"))
        if self.possess and self.gather_hint():
            seg.append((" Ici : %s (E) " % self.gather_hint(), "150;235;130"))
        if self.follow >= 0:
            seg.append((" " + w.describe(self.follow), "255;230;90"))
        elif guide or self.partie is not None:
            pass
        elif w.chal < len(CHALLENGES):
            goal = w._goal(w.chal)
            seg.append((" Défi %d/%d : %s (%d/%d)" % (w.chal + 1, len(CHALLENGES), CHALLENGES[w.chal] % goal,
                                                      min(w._progress(), goal), goal), "120;230;160"))
        else:
            seg.append((" Tous les défis sont réussis !", "120;230;160"))
        seg.append(("  " + tag, "255;255;255"))
        return _fit(seg, self.W)

    def ansi(self, telemetry, tag):
        """Frame pour le terminal : demi-blocs TrueColor, puis télémétrie et ligne d'état."""
        q = self.image().long()
        rgb = (q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]
        keys = ((rgb[0::2] << 24) | rgb[1::2]).tolist()         # haut = avant-plan, bas = arrière-plan de "▀"
        cache, out = self.sgr_cache, []
        if len(cache) > 200000:
            cache.clear()
        for row in keys:
            prev = -1
            for k in row:
                if k != prev:
                    sgr = cache.get(k)
                    if sgr is None:
                        t, b = k >> 24, k & 0xFFFFFF
                        sgr = cache[k] = "\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm▀" % (
                            t >> 16, (t >> 8) & 255, t & 255, b >> 16, (b >> 8) & 255, b & 255)
                    out.append(sgr)
                    prev = k
                else:
                    out.append("▀")
            out.append("\x1b[0m\r\n")
        out.append(_fit([(telemetry, "255;215;90")], self.W) + "\r\n" + self.status(tag))
        return "".join(out)

    def web_frame(self, header):
        """Frame pour le navigateur : [longueur u32][JSON][pixels RGB bruts]."""
        w = self.world
        pixels = _to_bytes(self.image().to(torch.uint8))
        goal = w._goal(w.chal) if w.chal < len(CHALLENGES) else 0
        header.update(w=self.W, h=self.H, cam=[round(self.cam[0], 2), round(self.cam[1], 2)], vw=round(self.view_w, 2),
                      mana=int(self.mana), me=self.pid, where=self.where(), msg=self.message, char=self.character(),
                      follow=w.describe(self.follow) if self.follow >= 0 else "", possess=self.possess, brain=self.brain(),
                      chal=("Défi %d/%d : %s" % (w.chal + 1, len(CHALLENGES), CHALLENGES[w.chal] % goal)) if goal else "Tous les défis sont réussis !",
                      chal_p=[min(w._progress(), goal), goal] if goal else [1, 1],
                      tuto=self.tutorial(), hint=self.gather_hint(), hover=self.hover_info(), death=self.death,
                      partie=self.partie.info() if self.partie is not None else None, sensors=self.sensors(),
                      mating=self.mate_text(), choosing=bool(self.mating),
                      marks=[dict(x=round(float(w.pos[j, 0]), 2), y=round(float(w.pos[j, 1]), 2), t=t, c="%d,%d,%d" % rgb)
                             for j, _, t, rgb in self.mate_marks()],
                      floats=[dict(id=f["id"], x=f["x"], y=f["y"], t=f["t"], c=f["c"]) for f in self.floats])
        head = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
        return struct.pack("<I", len(head)) + head + pixels


def _to_bytes(t):
    """Tenseur uint8 -> octets. NumPy est bien plus rapide, mais le serveur fonctionne sans."""
    try:
        return t.cpu().numpy().tobytes()
    except RuntimeError:
        return bytes(t.flatten().tolist())
