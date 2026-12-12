"""Parties automatiques (--jouer) : des joueurs simulés jouent la partie en 4 actes, sans écran ; un tableau de mesures.

Deux joueurs simulés, mêmes commandes qu'un vrai client (par Server._command et View.goto) :
- « seul » : passe la prise en main, puis ne touche plus à rien (ce que vit un joueur qui regarde) ;
- « guide » : suit la flèche de sa créature (prédateur, herbe, balise), s'accouple dès la jauge verte, pose son camp,
  récolte des fibres, fabrique un sac, crie pour entraîner sa lignée et campe au Sanctuaire.
Sert à mesurer un réglage avant / après : lignée à 1 min, extinctions, vies incarnées, temps affamé, actes finis.
"""

import collections
import math
import multiprocessing as mp
import os
import statistics
import time
import types

import torch

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu
from ..game.partie import Partie
from ..game.view import View
from ..net.server import Client, Server

POLICIES = ("seul", "guide")
STEP = 15                                      # le joueur simulé agit toutes les 15 images (0,5 s), comme une main humaine


def _guide(srv, cl, v, p, w, s):
    """Une décision du joueur « guide » : les mêmes gestes qu'au clavier et à la souris."""
    i = v.follow
    thr = float(w._lerp(w.k_repro)[i])
    prof = v.profile
    if p.clock_on and prof.camp is None and s > 300:
        srv._command(cl, "STASH")                                   # camp posé après 10 s
    if p.act == 2 and p.goal() is not None and w.torus_dist(w.pos[i, 0], w.pos[i, 1], *p.goal()) < QUEST_RADIUS / 2:
        srv._command(cl, "STASH")                                   # acte 3 : camper au Sanctuaire
    if p.act >= 1 and s % 150 == 0:
        srv._command(cl, "CRY")                                     # la lignée suit vers la balise
    if not p.crafted and prof.camp is not None:
        if prof.carry["fibre"] + prof.stock["fibre"] < 3:
            srv._command(cl, "GATHER")                              # sans effet hors de l'herbe
        elif w.torus_dist(w.pos[i, 0], w.pos[i, 1], *prof.camp) > CAMP_RADIUS / 2:
            v.goto = dict(x=prof.camp[0], y=prof.camp[1])
            return
        else:
            srv._command(cl, "STASH")
            srv._command(cl, "CRAFT sac")
    if float(w.energy[i]) >= thr and v.mate_target is None and not v.mating:
        srv._command(cl, "MATE")
        if v.mating:
            srv._command(cl, "CHOOSE 1")
        return
    cue = v.cues()
    if v.goto is None and cue and cue["arrow"]:
        dx, dy = cue["arrow"][:2]
        n = math.hypot(dx, dy) or 1.0
        k = min(n, 12.0)                                            # un clic à 12 unités au plus dans la direction de la flèche
        v.goto = dict(x=(float(w.pos[i, 0]) + dx / n * k) % C.WW, y=(float(w.pos[i, 1]) + dy / n * k) % C.WH)


def play(size, policy, seed, minutes, device="cpu", map_name="continent"):
    """Une partie complète d'un joueur simulé ; renvoie ses mesures (dict)."""
    torch.manual_seed(seed)
    w_, h_, cap, floor, cell = SIZES[size]
    C.WW, C.WH, C.BIOME_CELL = w_, h_, cell
    args = types.SimpleNamespace(capacity=cap, min_agents=floor, map=map_name, partie=True, timelapse=0, autosave=0)
    srv = Server(args, torch.device(device))
    srv.telemetry, srv.profiles = None, {}                      # ni télémétrie ni personnages du serveur réel
    w = srv.world
    while w.step_count < PARTIE_WARMUP:
        w.step()
    v = View(w, srv.art, 1)
    v.web, v.W, v.H = True, 320, 180
    v.profile = srv.profile("joueur%d" % seed)
    v.partie = p = Partie(v, None)
    cl = Client(None, v)
    srv.clients[0] = cl
    p.created -= 5                                                  # le pseudo est « reçu » : la partie démarre au premier tick
    p.tick()
    srv._command(cl, "TUTO SKIP")                                   # la prise en main se juge en jeu, pas ici
    causes, log = [], v._log
    v._log = lambda ev, **d: (causes.append(DEATH_TEXT.get(d["cause"], "?")) if ev == "mort" else None, log(ev, **d))
    lives, deaths, born, hungry, poss, n1 = [], p.view.profile.deaths, w.step_count, 0, 0, None
    total = int(minutes * 60 * 30)
    s = 0
    for s in range(total):
        w.step()
        if s % STEP == 0:
            v.image()                                               # caméra : constate aussi la mort de la créature incarnée
            v.mana = min(MANA_MAX, v.mana + MANA_REGEN * STEP / 30)
            if policy == "guide" and v.possess and v.follow >= 0:
                _guide(srv, cl, v, p, w, s)
        else:
            v.tick()
        i = v.follow
        if v.possess and i >= 0:
            poss += 1
            hungry += float(w.energy[i]) < HUNGRY_E
        if v.profile.deaths != deaths:
            deaths = v.profile.deaths
            lives.append((w.step_count - born) / 30)
            born = w.step_count
        if s == 1800:
            n1 = p.n
        if p.result is not None:
            break
    if v.possess and v.follow >= 0:
        lives.append((w.step_count - born) / 30)                    # la vie en cours compte aussi (au moins aussi longue)
    acts = p.act                                                    # 4 = quête accomplie
    return dict(policy=policy, seed=seed, n1=p.n if n1 is None else n1, n=p.n, dead=p.n == 0, acts=acts,
                minutes=round((s + 1) / 1800, 1), lives=lives, causes=causes, camp=v.profile.camp is not None, hungry=hungry / max(1, poss), crises=(p.won, p.total))


def _one(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    return play(*job)


def table(results):
    """Tableau texte : une ligne par joueur simulé."""
    head = "%-6s %7s %12s %11s %10s %14s %8s %9s" % ("joueur", "parties", "lignée 1 min", "extinctions", "acte fini",
                                                    "vie méd. (min)", "affamée", "crises")
    lines = [head, "-" * len(head)]
    for pol in POLICIES:
        r = [x for x in results if x["policy"] == pol]
        if not r:
            continue
        lives = [t for x in r for t in x["lives"]] or [0.0]
        won, tot = sum(x["crises"][0] for x in r), sum(x["crises"][1] for x in r)
        lines.append("%-6s %7d %12s %11s %10s %14.1f %7.0f %% %9s" % (
            pol, len(r), "%d-%d" % (min(x["n1"] for x in r), max(x["n1"] for x in r)),
            "%d/%d" % (sum(x["dead"] for x in r), len(r)), "%d/%d" % (sum(x["acts"] >= 1 for x in r), len(r)),
            statistics.median(lives) / 60, 100 * statistics.mean(x["hungry"] for x in r), "%d/%d" % (won, tot)))
    return "\n".join(lines)


def jouer(args, device):
    """--jouer N : N parties par joueur simulé, en parallèle sur processeur (une à la fois sur GPU)."""
    t0 = time.time()
    jobs = [(args.size, pol, seed, args.minutes, device.type, args.map or "continent")
            for pol in POLICIES for seed in range(1, args.jouer + 1)]
    if device.type == "cpu":
        with mp.get_context("fork").Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
            results = pool.map(_one, jobs)
    else:
        results = [play(*j) for j in jobs]
    for r in results:
        print("%-6s graine %d : lignée %d → %d, acte %d, %.1f min, vies %s" % (
            r["policy"], r["seed"], r["n1"], r["n"], r["acts"], r["minutes"], [round(t) for t in r["lives"]]))
    print("\nParties automatiques : %s, %d graines, %g min, carte %s (%.0f s de calcul)\n" % (
        args.size, args.jouer, args.minutes, args.map or "continent", time.time() - t0))
    print(table(results))
    for pol in POLICIES:
        c = collections.Counter(k for r in results if r["policy"] == pol for k in r["causes"])
        print("morts (%s) : %s" % (pol, ", ".join("%s %d" % (k[:-1], n) for k, n in c.most_common()) or "aucune"))
    return results
