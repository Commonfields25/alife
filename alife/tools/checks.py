"""Auto-test (--selftest) et banc d'essai (--bench)."""

import json
import math
import os
import pathlib
import struct
import time

import numpy as np
import torch

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu
from ..art import Art
from ..game.partie import Partie
from ..game.profile import Profile
from ..game.telemetry import Telemetry, rapport
from ..game.view import View
from ..net.server import Client, Server
from ..sim import carte
from ..sim.carte import RANDOM, list_maps, map_info, read_png
from ..sim.world import World


HERB_COST = 0.25            # dépense moyenne estimée d'un herbivore par pas : métabolisme ~0,15-0,2 + déplacement ~0,05


def herbivore_density(world, winter, grazed):
    """Herbivores par cellule que l'herbe peut nourrir, par le calcul (sans simuler).
    Repousse = (GROW_BASE + GROW_SPREAD·f)·(1-f)·fertilité : maximale pour f = (SPREAD-BASE)/(2·SPREAD),
    minimale quand l'herbe est rasée au plancher. Les averses (rayon moyen 16 × 0,7) ajoutent quelques pour cent."""
    f = FOOD_FLOOR if grazed else (GROW_SPREAD - GROW_BASE) / (2 * GROW_SPREAD)
    rain = 1 + 1.5 * math.pi * (0.7 * 16) ** 2 / CLOUD_AREA
    fert = float(world.fertility(winter)[2].mean())
    return fert * (GROW_BASE + GROW_SPREAD * f) * (1 - f) * FOOD_ENERGY * rain / HERB_COST


def quest_checks(server, pv, p, w, lid):
    """Quête en 4 actes : balises tirées dans les bonnes bandes, chaque objectif vérifié sur l'état du monde, dans l'ordre."""
    v, prof = pv.view, pv.view.profile
    assert p.act == 0 and p.goal() is None and v.possess, (p.act, v.message)
    i = v.follow                                                # en partie aussi, le pilote automatique promis par l'aide
    w.controls[i] = [0.0, 0.0, 0]
    v.goto, v.last_input = None, time.monotonic() - IDLE_SECONDS - 1
    v.tick()
    assert i not in w.controls and "PILOTE AUTOMATIQUE" in v.message, v.message
    v.cam_off = [3.0, 0.0]                                      # clic gauche maintenu : elle marche vers la souris, vue recentrée
    server._command(pv, "WALK %.1f %.1f" % (float(w.pos[i, 0]) + 9, float(w.pos[i, 1])))
    assert v.goto is not None and v.cam_off == [0.0, 0.0], (v.goto, v.cam_off)
    v.goto = None
    server._command(pv, "WALK nan 3")                           # entrée invalide : ignorée
    assert v.goto is None
    (hx, hy), (wp, sd) = p.home, p.points
    band = lambda pt, lo, hi: lo <= float(w.torus_dist(torch.tensor(pt[0]), torch.tensor(pt[1]), hx, hy)) / C.WW <= hi
    assert band(wp, 0.30, 0.40) and band(sd, 0.45, 0.6), (p.home, p.points)    # carte au hasard : points calculés
    p.tick()                                                    # acte 1 : le sol se dessèche autour du départ
    assert float(w.dry[w._disc_cells(hx, hy, 3)].min()) >= QUEST_DRY - 1e-6
    w.step_count = max(w.step_count, p.next_crisis)
    p.tick()
    assert p.crisis is None, p.crisis                           # pas de crise pendant la fondation
    wild = (w.alive & (w.egg == 0) & (w.owner == 0) & (w.cls() == 0)).nonzero().squeeze(1)[:QUEST_FINAL]
    w.owner[wild] = lid                                         # la lignée a grandi (on n'attend pas les naissances),
    w.species[wild] = min(p.sp0)                                # sans changer d'espèce
    mine = lambda: (w.alive & (w.egg == 0) & (w.owner == lid)).nonzero().squeeze(1)
    assert mine().numel() >= QUEST_FINAL, mine().numel()
    i = v.follow
    w.wing[i], w.z[i] = 0.0, 0.0                                # au sol (vol moins coûteux avec ENERGY_PACE : il décolle plus)
    prof.camp = [(float(w.pos[i, 0]) + 50) % C.WW, float(w.pos[i, 1])]    # camp d'une partie passée : il ne compte pas
    p.camp0 = list(prof.camp)
    prof.items["sac"] = min(prof.items["sac"], ITEM_MAX - 1)
    prof.carry["fibre"] = prof.stock["fibre"] = 0
    p.tick()                                                    # consigne pas à pas, avec la touche : E, puis G, puis 8
    assert "camp ✗" in p.progress[1] and "appuie sur E" in p.info()["text"], (p.progress, p.info())
    prof.stock["fibre"] = prof.cost("sac")["fibre"]
    p.tick()
    assert "appuie sur G" in p.hint, p.hint
    server._command(pv, "STASH")                                # loin de l'ancien : le camp est déplacé ici, pendant la partie
    assert "déplacé" in v.message, v.message
    p.tick()
    assert "appuie sur 8" in p.hint, p.hint
    p.camp0, p.camped = list(prof.camp), False                  # ancien camp juste ici : G le valide quand même
    p.tick()
    assert "camp ✗" in p.progress[1], p.progress
    server._command(pv, "STASH")
    p.tick()
    assert "camp ✓" in p.progress[1], p.progress
    server._command(pv, "CRAFT sac")
    assert p.crafted, v.message
    p.tick()
    assert p.act == 1 and p.goal() == wp and "Acte 2/4" in p.info()["title"] and "Point de passage à" in p.info()["text"], p.info()
    hunters = w.near(float(w.pos[i, 0]), float(w.pos[i, 1]), DANGER_REACH + 1) & ((w.cls() == 1) | w.dino)
    w.alive &= ~hunters                                         # sans danger ni partenaire visé : la boussole est dorée
    v.mate_target = None
    thr = float(w._lerp(w.k_repro)[i])
    w.energy[i] = 0.6 * thr
    assert v.cues()["arrow"][2] == QUEST_RGB, v.cues()
    w.energy[i] = 0.2 * thr                                     # affamée : la flèche vers l'herbe passe devant
    w.food[w._disc_cells(float(w.pos[i, 0]) + 6, float(w.pos[i, 1]), 2)] = 1.0
    assert v.cues()["arrow"][2] == (120, 255, 120), v.cues()
    x0, y0 = float(w.pos[i, 0]), float(w.pos[i, 1])         # flèche vers le meilleur coin, pas vers la touffe isolée
    saved, biome = w.food.clone(), w.biome.clone()
    w.food[w._disc_cells(x0, y0, 22)] = 0.0
    w.food[w._disc_cells(x0 - 3, y0, 0.5)] = 1.0
    w.food[w._disc_cells(x0 + 10, y0, 3)] = 0.9
    w.biome[w._disc_cells(x0, y0, 22)] = PRAIRIE
    fx, fy = v._food_dir(x0, y0)
    assert fx > 5 and abs(fy) < 4, (fx, fy)
    w.food[:], w.biome[:] = saved, biome
    w.energy[i] = thr
    v.show_map = True
    v.image()                                                   # anneau au sol et point de la minicarte : sans erreur
    put = lambda k, pt: w.pos.__setitem__(mine()[:k], torch.tensor(pt, device=w.dev))
    put(mine().numel(), (hx, hy))                               # toute la lignée au départ, puis 7 seulement à la balise
    put(QUEST_GUIDE - 1, wp)
    p.tick()
    assert p.act == 1 and "%d/%d" % (QUEST_GUIDE - 1, QUEST_GUIDE) in p.progress[1], p.progress
    put(QUEST_GUIDE, wp)
    p.tick()                                                    # acte 3 : des gardiens au Sanctuaire
    assert p.act == 2 and p.goal() == sd and int((w.near(*sd, 12.0) & (w.cls() == 1)).sum()) >= QUEST_GUARDS
    w.alive &= ~(w.near(*sd, 15.0) & ((w.cls() == 1) | w.dino))
    put(QUEST_GUIDE, sd)
    p.tick()
    assert p.act == 2 and "camp ✗" in p.progress[1], p.progress     # il faut aussi y camper
    w.pos[i] = torch.tensor(sd, device=w.dev)
    server._command(pv, "STASH")
    assert "déplacé" in v.message, v.message
    p.tick()
    assert p.act == 3, p.progress
    put(QUEST_FINAL, sd)
    p.tick()
    assert p.act == 3 and "nouvelle espèce ✗" in p.progress[1], p.progress   # 35 au Sanctuaire, mais pas encore d'espèce neuve
    w.species[mine()[0]] = w.next_species                      # une naissance a fondé une espèce
    w.next_species += 1
    p.tick()
    assert p.act == 4 and p.result is not None and p.goal() is None and "ODYSSÉE" in v.message, v.message


def survie_checks(server, w):
    """Survie libre (mode par défaut) : arrivée incarné dans un troupeau, clic sur une créature, clic droit / Tab, mort sans arrêt."""
    w.energy[w.alive & (w.owner == 0)] = 100.0
    sv = Client(5, View(w, server.art, 8))
    sv.view.profile = server.profile("Survivant")
    sv.view.name = "Survivant"
    server.clients[5] = sv
    sv.view.telemetry = server.telemetry                        # comme Server.handler en survie libre
    server._command(sv, "NAME Survivant")                       # le pseudo arrive : troupeau adopté, créature incarnée
    v, lid = sv.view, sv.view.lid
    assert v.possess and int(w.owner[v.follow]) == lid and w.lineage(lid)[0] == START_HERD, (v.message, w.lineage(lid)[0])
    # Arrivée : le membre le mieux nourri, hors de la seconde moitié de sa vie (pas le plus proche, affamé ou mourant)
    ids = (w.alive & (w.owner == lid)).nonzero().squeeze(1)
    w.energy[ids], w.age[ids] = 40.0, 10
    w.energy[ids[0]], w.age[ids[0]] = 150.0, MAX_AGE - 500       # bien nourri mais vieux : écarté
    w.energy[ids[1]] = 60.0
    v.spawn()
    assert v.possess and v.follow == int(ids[1]), (v.follow, ids.tolist())
    w.energy[ids], w.age[ids[0]] = 100.0, 10
    v.follow_age = int(w.age[v.follow])
    # Pilote automatique : sans action depuis IDLE_SECONDS, son cerveau reprend la main ; un clic la rend au joueur
    i = v.follow
    assert i in w.controls and bool(w.played[i])
    v.last_input = time.monotonic() - IDLE_SECONDS - 1
    v.tick()
    assert i not in w.controls and bool(w.played[i]) and "PILOTE AUTOMATIQUE" in v.message, v.message
    server._command(sv, "CLICK %.2f %.2f" % ((float(w.pos[i, 0]) + 30.0) % C.WW, float(w.pos[i, 1])))
    v.tick()
    assert not bool(w.alive[i]) or i in w.controls, v.goto
    server._command(sv, "CANCEL")
    # Clic sur un membre compatible de sa lignée : partenaire visé ; sur une créature d'une autre classe : poursuite
    i = v.follow
    j = next(k for k in (w.alive & (w.owner == lid)).nonzero().squeeze(1).tolist() if k != i)
    for g in ("W1", "diet", "fur", "size", "wing", "color", "dino"):
        getattr(w, g)[j] = getattr(w, g)[i]
    msg = v.click(float(w.pos[j, 0]), float(w.pos[j, 1]))
    assert msg.startswith("PARTENAIRE") and v.mate_target["id"] == j and v.goto["id"] == j, msg
    fox = (w.alive & (w.egg == 0) & (w.cls() == 1)).nonzero().squeeze(1)
    if fox.numel():
        assert v.click(float(w.pos[fox[0], 0]), float(w.pos[fox[0], 1])).startswith("POURSUITE") and v.mate_target is None
    # Manne incarné : à ses pieds
    mana = v.mana
    server._command(sv, "FOOD")
    assert v.mana == mana - MANA_COST["FOOD"] and v.possess, v.message
    # Tab : un autre membre ; clic droit dans le vide : dieu ; clic droit sur un membre : incarné
    server._command(sv, "SWITCH")
    assert v.possess and v.follow != i and int(w.owner[v.follow]) == lid, v.message
    k = v.follow
    server._command(sv, "SWITCH %f %f" % ((float(w.pos[k, 0]) + C.WW / 2) % C.WW, (float(w.pos[k, 1]) + C.WH / 2) % C.WH))
    if not bool((w.near((float(w.pos[k, 0]) + C.WW / 2) % C.WW, (float(w.pos[k, 1]) + C.WH / 2) % C.WH, 3.0) & (w.owner == lid)).any()):
        assert not v.possess, v.message
    server._command(sv, "SWITCH %f %f" % (float(w.pos[i, 0]), float(w.pos[i, 1])))
    assert v.possess and v.follow == i, v.message
    # Mort : on continue aussitôt dans un membre de sa lignée, sans écran d'arrêt
    w.alive[i] = False
    v.image()                                                   # le vrai chemin : image() détecte la mort et appelle _died
    assert v.possess and v.death is None and v.follow != i and int(w.owner[v.follow]) == lid and "nouveau membre" in v.message, v.message
    # Télémétrie en survie libre : arrivée et mort écrites, avec le temps passé affamée ; le rapport les lit
    events = open(TELEMETRY_FILE, encoding="utf-8").read()
    assert "scenario=survie libre" in events and "faim_s=" in events and ",mort," in events, events[-300:]
    assert "survie libre" in rapport(TELEMETRY_FILE)
    # Rythme de l'énergie : dépenses et gains réduits ensemble (la densité d'équilibre ne bouge pas)
    w.energy[v.follow] = 80.0
    w.food[w._disc_cells(float(w.pos[v.follow, 0]), float(w.pos[v.follow, 1]), 2)] = 0.0   # sans brouter : on mesure la dépense
    w.step()
    assert 0.0 < 80.0 - float(w.energy[v.follow]) < 1.0 or not bool(w.alive[v.follow])
    v.release()
    w.owner[w.owner == lid] = 0
    del server.clients[5]


def cover_checks(w):
    """Cachettes : chaque cellule couverte pointe vers un plant de la bonne sorte, dans son rayon ; caché = plant assez haut."""
    site_of, need = w.cover
    covered = need < float("inf")
    assert 0.05 < float(covered.float().mean()) < 0.6, float(covered.float().mean())
    kinds = {food: kind for kind, _, food in HIDE_PLANTS}
    radius = {kind: r for kind, r, _ in HIDE_PLANTS}
    sites = {int(c): int(k) for c, k in zip(w._cell(w.site_pos), w.site_kind)}
    for c in covered.nonzero().squeeze(1)[::97].tolist():
        kind = sites[int(site_of[c])]
        assert kinds.get(float(need[c])) in (kind, None) and kind in radius, (c, kind)
        assert float(w.torus_dist(w.cell_x[c], w.cell_y[c], w.cell_x[site_of[c]], w.cell_y[site_of[c]])) < radius[kind] + 2.0
    w.step()
    cell = w._cell(w.pos)
    assert not (w.hidden & (w.food[site_of[cell]] < need[cell])).any() and not (w.hidden & ~w.alive).any()
    # un lapin posé sous un buisson épanoui est caché ; le même, buisson brouté, ne l'est plus
    i = int((w.alive & (w.cls() == 0) & (w.egg == 0) & (w.z == 0)).nonzero()[0])
    bush = int((w.site_kind == 2).nonzero()[0])
    w.food[w._cell(w.site_pos[bush:bush + 1])] = 1.0
    w.pos[i] = w.site_pos[bush]
    w.step()
    assert bool(w.hidden[i]) or not bool(w.alive[i]), "lapin sous un buisson épanoui non caché"


def partie_checks(server, w):
    """Prototype --partie : lignée liée au pseudo, partie, choix du partenaire, capteurs, crises, verrous, télémétrie."""
    # La lignée suit le pseudo, pas la place de connexion
    lid = server.profile("Testeur").lid
    assert lid and server.profile("Testeur").lid == lid and server.profile("Autre").lid not in (0, lid)
    pv = Client(4, View(w, server.art, 7))                      # place 7 : sans rapport avec le numéro de lignée
    pv.view.profile = server.profile("Testeur")
    pv.view.name = "Testeur"
    assert pv.view.lid == lid
    server.clients[4] = pv
    p = pv.view.partie = Partie(pv.view, Telemetry(TELEMETRY_FILE))
    p.start()
    n, center = w.lineage(lid)
    assert 2 <= n <= PARTIE_HERD and p.n == n and center is not None, n
    # On commence incarné dans un membre de son troupeau ; I, depuis le mode dieu, reprend un membre de sa lignée
    assert pv.view.possess and int(w.owner[pv.view.follow]) == lid, pv.view.message
    # Prise en main (premier pseudo) : chrono arrêté ; étape 1 franchie quand la jauge passe au vert
    info = p.info()
    assert not p.clock_on and info["alert"]["kind"] == "guide" and p.act is None and "Prise en main" in info["title"], info
    w.energy[pv.view.follow] = 150.0
    p.tick()
    assert p.onboard == 1 and not p.clock_on, p.onboard
    server._command(pv, "FOOD")
    assert "redeviens dieu" in pv.view.message, pv.view.message          # incarné : pas de pouvoirs
    pv.view.release()
    pv.view.cam_target = [(center[0] + C.WW / 2) % C.WW, center[1]]      # viseur à l'autre bout du monde
    server._command(pv, "POSSESS")
    i = pv.view.follow
    assert pv.view.possess and int(w.owner[i]) == lid, pv.view.message
    server._command(pv, "POSSESS")                              # redevenir dieu, suivre un sauvage, puis I :
    wild = int((w.alive & (w.egg == 0) & (w.owner == 0)).nonzero().squeeze(1)[0])
    pv.view.follow_near(float(w.pos[wild, 0]), float(w.pos[wild, 1]))
    wild = pv.view.follow
    server._command(pv, "POSSESS")                              # c'est un membre de sa lignée qu'on incarne, pas le sauvage
    assert pv.view.possess and int(w.owner[pv.view.follow]) == lid and int(w.owner[wild]) != lid, pv.view.message
    i = pv.view.follow
    # Pilotage par direction : face à l'ouest, flèche droite -> elle se tourne vers l'est, puis y va
    w.ang[i], w.energy[i] = math.pi, 150.0
    server._command(pv, "STEER 1 0")
    for _ in range(16):
        w.step()
    assert not bool(w.alive[i]) or math.cos(float(w.ang[i])) > 0.9, float(w.ang[i])
    server._command(pv, "STEER 0 0")
    assert w.controls[i][1] == 0.0
    # Choix du partenaire : partenaires compatibles (même lignée, gènes proches) autour de la créature incarnée
    if not bool(w.alive[i]):                                    # morte pendant le test de pilotage : on en reprend une
        server._command(pv, "POSSESS")
        i = pv.view.follow
    others = [int(k) for k in ((w.owner == lid) & w.alive).nonzero().squeeze(1).tolist() if k != i]
    j, q = others[0], others[1]
    crowd = w.torus_dist(w.pos[:, 0], w.pos[:, 1], w.pos[i, 0], w.pos[i, 1]) < MATE_RADIUS + 20
    crowd[[i, j, q]] = False                                    # les autres membres et les sauvages voisins au loin : seuls j et q proposés
    w.pos[crowd] = w._wrap(w.pos[crowd] + torch.tensor([C.WW / 2, 0.0], device=w.dev))
    for k in (j, q):                                            # partenaires compatibles : mêmes gènes que la créature incarnée
        for name in ("W1", "Wr", "W2", "diet", "size", "color", "dino"):
            getattr(w, name)[k] = getattr(w, name)[i]
    w.pos[j] = w._wrap(w.pos[i:i + 1] + 0.2)[0]                 # j tout près, fourrure moyenne
    w.pos[q] = w._wrap(w.pos[i:i + 1] + torch.tensor([[15.4, 0.0]], device=w.dev))[0]     # q à 15 m à l'est, fourrure d'élite
    w.fur[i], w.fur[j], w.fur[q] = 0.2, 0.5, 0.95
    w.wing[[i, j, q]], w.z[[i, j, q]] = 0.0, 0.0                 # au sol : ce test porte sur l'accouplement, pas le vol
    w.energy[i], w.energy[j], w.energy[q] = 50.0, 100.0, 100.0
    gen = int(w.gen[i])
    server._command(pv, "MATE")
    ids = pv.view.mating["ids"] if pv.view.mating else []
    assert j in ids and q in ids and ids[0] == j, (ids, pv.view.message)                 # le plus proche d'abord
    assert "fourrure +75" in pv.view.mate_text() and "à 15 m à l'est" in pv.view.mate_text(), pv.view.mate_text()
    assert {(k, n) for k, n, _, _ in pv.view.mate_marks()} >= {(j, 1), (q, ids.index(q) + 1)}
    server._command(pv, "RAIN")                                 # touche 1 : choisit j (à portée), ne fait pas pleuvoir
    assert "il te faut" in pv.view.message and pv.view.mate_target["id"] == j, pv.view.message   # pas assez d'énergie
    w.energy[i] = 150.0
    server._command(pv, "MATE")                                 # cible à portée : U accouple
    assert pv.view.mate_target is None and "NAISSANCE" in pv.view.message, pv.view.message
    child = int(pv.view.message.split("n°")[1].split(",")[0])
    assert bool(w.alive[child]) and int(w.owner[child]) == lid and int(w.gen[child]) == gen + 1 and float(w.energy[i]) == 75.0
    assert 0.2 < float(w.fur[child]) < 0.5, float(w.fur[child])     # moyenne des parents (0,35) + petite mutation
    # Partenaire d'élite au loin : il devient une cible, la boussole guide, on s'accouple une fois arrivé
    w.energy[i] = 150.0
    server._command(pv, "MATE")
    ids = pv.view.mating["ids"]
    server._command(pv, "CLICK %.2f %.2f" % (float(w.pos[q, 0]), float(w.pos[q, 1])))     # à la souris : clic sur le partenaire
    assert pv.view.mate_target["id"] == q and "CIBLE" in pv.view.message and "à 15 m à l'est" in pv.view.message, pv.view.message
    assert pv.view.goto is not None and pv.view.goto.get("id") == q, pv.view.goto     # en route vers lui
    pv.view.image()                                             # numéros dessinés au-dessus des partenaires : sans erreur
    w.pos[i] = w._wrap(w.pos[q:q + 1] - 1.0)[0]
    assert "U pour t'accoupler" in pv.view.mate_text()
    pv.view.tick()                                              # arrivé : l'accouplement se fait de lui-même
    assert "NAISSANCE" in pv.view.message and int(w.children[q]) >= 1 and pv.view.goto is None, pv.view.message
    w.energy[i] = 50.0                                          # trop faible : la cible choisie reste en attente
    server._command(pv, "MATE")
    server._command(pv, "CHOOSE 1")
    assert pv.view.mate_target is not None, pv.view.message
    server._command(pv, "UNFOLLOW")                             # Échap : annule le choix ou la poursuite, reste incarné
    assert pv.view.mating is None and pv.view.mate_target is None and pv.view.possess
    server._command(pv, "MATE")
    server._command(pv, "CHOOSE %d" % len(pv.view.mating["ids"]))
    t = pv.view.mate_target
    if t is not None:                                           # cible morte : la poursuite s'arrête, avec un message
        w.alive[t["id"]] = False
        pv.view.tick()
        assert pv.view.mate_target is None and "CIBLE perdue" in pv.view.message
        w.alive[t["id"]] = True
    before = int(w.children[i])                                 # incarnée : ne se reproduit pas d'elle-même
    w.energy[i] = 199.0
    w.step()
    assert not bool(w.alive[i]) or int(w.children[i]) == before
    # Capteurs : un renard posé à 3 unités à l'est est signalé, avec sa direction
    if bool(w.alive[i]):
        fox = (~w.alive).nonzero().squeeze(1)[:1]
        w._spawn_founders(fox, torch.ones(1, dtype=torch.long, device=w.dev),(float(w.pos[i, 0]) + 3.0, float(w.pos[i, 1])), 0.0)
        w.diet[fox] = 1.0                                       # un vrai renard (la mutation pourrait en faire un sanglier)
        felt = pv.view.sensors()
        assert any(s.startswith("⚠ Renard à") and s.endswith("à l'est") for s in felt), felt
        cue = pv.view.cues()                                    # repères : « ! » rouge, flèche rouge vers l'ouest (la fuite)
        assert cue["icon"] == "danger" and cue["arrow"][0] < -2 and abs(cue["arrow"][1]) < 1 and cue["arrow"][2] == (255, 80, 80), cue
        pv.view.image()
        w.alive[fox] = False
        hunters = w.near(float(w.pos[i, 0]), float(w.pos[i, 1]), DANGER_REACH + 1) & ((w.cls() == 1) | w.dino)
        hunters[i] = False
        w.alive &= ~hunters                                     # pas d'autre prédateur réel dans les parages
        w.energy[i] = 20.0                                     # affamée, sans danger ni cible : flèche verte vers l'herbe
        w.food[w._disc_cells(float(w.pos[i, 0]) + 6, float(w.pos[i, 1]), 2)] = 1.0
        cue = pv.view.cues()
        assert cue["icon"] != "ready" and cue["arrow"] is not None and cue["arrow"][2] == (120, 255, 120), cue
    # Prise en main, étapes 2 et 3 : la naissance choisie plus haut, puis un pouvoir lancé en dieu ; alors le chrono démarre
    assert p.done_birth
    p.tick()
    assert p.onboard == 2, p.onboard
    if pv.view.possess:
        server._command(pv, "POSSESS")
    server._command(pv, "FOOD")
    p.tick()
    assert p.done_power and p.clock_on and "C'EST PARTI" in pv.view.message and pv.view.profile.onboarded, pv.view.message
    assert p.act == 0 and p.info()["alert"]["kind"] == "guide" and "Acte 1/4" in p.info()["title"], p.info()
    # Crises : chacune est annoncée, agit sur le monde, puis est jugée
    for key in ("famine", "renards", "blizzard"):
        meat_eaters = lambda: int((w.alive & ~w.dino & (w.diet > 0.35)).sum())
        foxes = meat_eaters()
        p.announce(key)
        assert p.crisis["phase"] == "annonce" and "Dans 10 s" in pv.view.message
        w.step_count = p.crisis["at"]
        food = w.food.clone()
        p.tick()
        assert p.crisis["phase"] == "active", p.crisis
        n, (cx, cy) = w.lineage(lid)
        if key == "famine":
            m = w._disc_cells(cx, cy, 5)
            assert torch.allclose(w.food[m], food[m] * FAMINE_KEEP) and float(w.dry[m].min()) >= FAMINE_DRY - 1e-6
        elif key == "renards":
            assert meat_eaters() >= foxes + 6
        else:
            assert w.storm is not None and w.storm[3] == w.step_count + CRISIS_STEPS
        w.step_count = p.crisis["at"]
        p.tick()
    assert p.crisis is None and p.total == 3 and "CRISE" in pv.view.message, pv.view.message
    w.storm = None
    # Repli vers le camp à l'annonce (exception annoncée) : les membres non incarnés fuient vers le camp pendant le préavis
    camp = pv.view.profile.camp
    herd = (w.alive & (w.egg == 0) & (w.owner == lid)).nonzero().squeeze(1)
    gx, gy = (float(w.pos[herd[0], 0]) + 30) % C.WW, float(w.pos[herd[0], 1])
    pv.view.profile.camp = [gx, gy]
    w.pos[herd] = torch.tensor([(gx - 30) % C.WW, gy], device=w.dev)   # tous à 30 m à l'ouest du camp
    p.announce("famine")
    j = next(k for k in herd.tolist() if k not in w.controls)
    assert int(w.flee_until[j]) == w.step_count + CRISIS_WARN and abs(float(w.flee_ang[j])) < 1e-3, float(w.flee_ang[j])
    pv.view.profile.camp = camp
    # Jugement : un seul mort, crise surmontée même pour une petite lignée ; plus de 25 % de pertes, crise perdue
    won, total = p.won, p.total
    p.crisis = dict(key="famine", name="Famine", hint="", phase="active", at=w.step_count, n0=p.n + 1)
    p._resolve()
    p.crisis = dict(key="famine", name="Famine", hint="", phase="active", at=w.step_count, n0=2 * p.n + 2)
    p._resolve()
    assert p.won == won + 1 and p.total == total + 2, (p.won, p.total)
    p.total, p.won = total, won
    # Alerte de faim (une fois par passage sous le seuil), icônes de la lignée, cercle et flèche de sortie du blizzard
    i = pv.view.follow
    if pv.view.possess and i >= 0 and bool(w.alive[i]):
        e = float(w.energy[i])
        w.energy[i], pv.view.hungry = HUNGRY_E - 10, False
        pv.view.tick()
        assert pv.view.message.startswith("AFFAMÉE") and p.info()["alert"]["text"].startswith("AFFAMÉE"), pv.view.message
        w.storm = (float(w.pos[i, 0]), float(w.pos[i, 1]) + 1.0, 10.0, w.step_count + 100)
        cue = pv.view.cues()
        assert pv.view._hunter(i) is not None or cue["arrow"][2] == (180, 225, 255), cue
        w.energy[i] = e
    w.flee_until[herd[::2]] = w.step_count + 50
    w.energy[herd[1::2]] = 20.0
    pv.view.image()                                             # icônes peur / froid / faim et bord du blizzard dessinés
    w.storm = None
    # Traits de la lignée : la moyenne de fourrure franchit des caps, annoncés et notés
    w.fur[w.alive & (w.owner == lid)] = 0.935
    p._check_traits(w.lineage(lid)[1])
    assert "CAP ATTEINT" in pv.view.message and "pertes au blizzard -" in pv.view.message and pv.view.goldwave and p.caps["fourrure"] == 100 and "→93 %" in p.traits_text(), p.traits_text()
    # Verrous du mode partie, et K : relance seulement après confirmation
    server.partie_mode, speed = True, server.speed
    server._command(pv, "FASTER")
    assert server.speed == speed and "verrouillé" in pv.view.message
    owners = w.owner.clone()
    server._command(pv, "SPONSOR")                              # parrainer : pas de croissance de lignée sans naissance
    assert torch.equal(w.owner, owners) and "PARRAINER" in pv.view.message
    server._command(pv, "PARTIE")
    assert p.result is None and "appuie encore" in pv.view.message
    step = w.step_count
    server._command(pv, "PARTIE")                               # d'autres joueurs connectés : le monde n'est pas recréé
    assert p.result is None and p.total == 0 and w.step_count == step and w.lineage(lid)[0] >= 1
    assert p.clock_on                                           # prise en main déjà faite par ce pseudo : chrono tout de suite
    p.onboard = 0                                               # et X la passe, au besoin
    server._command(pv, "TUTO SKIP")
    assert p.clock_on and "passée" in pv.view.message, pv.view.message
    server.partie_mode = False
    p.wait()                                                    # monde recréé : on attend, puis on repart dès qu'il est prêt
    assert p.waiting and pv.view.partie.info()["frac"] == 1.0
    p.created -= 2.0                                            # le délai laissé au client pour envoyer son pseudo est passé
    p.tick()
    assert not p.waiting and p.result is None, pv.view.message
    w.energy[w.alive & (w.owner == 0)] = 40.0                   # sous l'ancien seuil (50) : le troupeau doit quand même être complet
    assert w.adopt_herd(999, PARTIE_HERD) == PARTIE_HERD and int((w.owner == 999).sum()) == PARTIE_HERD   # sans maître seulement
    w.owner[w.owner == 999] = 0
    # Fin de partie, score, puis rapport de télémétrie
    server._command(pv, "MOVE 1 0")
    server._command(pv, "FOOD")
    quest_checks(server, pv, p, w, lid)
    assert p.result and p.result["issue"] == "terminee" and p.result["score"] == p.result["n"], p.result
    end = p.info()["end"]                                       # écran de fin : bilan, puis Rejouer (K) sans confirmation
    assert end["won"] and "Actes accomplis : 4/4" in end["lines"], end
    p.disconnect()
    report = rapport(TELEMETRY_FILE)
    assert "Testeur" in report and "terminee" in report and "relancee" in report and "FOOD:1" in report, report
    events = open(TELEMETRY_FILE, encoding="utf-8").read()
    assert events.count("acte_debut") >= 4 and events.count("acte_fin") >= 4, "acte_debut / acte_fin absents de la télémétrie"
    started, pv.confirm = [], (None, 0.0)                       # Rejouer après la fin : pas de confirmation, on repart tout de suite
    p.start = lambda: started.append(1)                         # sans relancer pour de vrai : le monde des tests suivants ne bouge pas
    server._command(pv, "PARTIE")
    del p.start
    assert started and "appuie encore" not in pv.view.message, pv.view.message
    pv.view.release()
    del server.clients[4]


def selftest(args, device):
    import tempfile
    os.chdir(tempfile.mkdtemp())                                # sauvegarde, CSV et timelapse de test hors du dossier courant
    torch.manual_seed(0)                                        # monde de départ fixe : le contrôle de capacité ne dépend plus du tirage
    server = Server(args, device)
    w = server.world
    term, web = Client(None, View(w, server.art, 1)), Client(None, View(w, server.art, 2))
    web.view.spawned = True                                     # reste dieu : l'arrivée incarnée est testée dans survie_checks
    server.clients = {1: term, 2: web}
    for c in (term, web):
        c.view.profile = server.profile(c.view.name)
    term.ws, web.ws = 1, 2
    server._command(web, "HELLO WEB 480 270")
    server._command(term, "SIZE 159 38")
    # Renard en pixels fins : dès le niveau x2, le profil vient de FOX_FINE (codes tous connus), pas du 12x10 doublé
    from ..art import FOX_FINE, SHADE_MUL, SHADE_ADD
    fox2 = server.art.lod[2]["bodies"][1][0][1, 2]
    assert len(SHADE_MUL) == len(SHADE_ADD) and int(server.art.lod[4]["bodies"][1][0].max()) < len(SHADE_MUL)
    assert fox2.shape[-2:] == (20, 24) and bool((fox2[:, 1::2] != fox2[:, ::2]).any()), "renard x2 : pas de pixels fins"
    assert int(fox2[0, -len(FOX_FINE[0]):].count_nonzero()) == sum(ch != "." for r in FOX_FINE[0] for ch in r)
    # Équilibre par le calcul : la capacité doit dépasser l'équilibre d'été (sinon les naissances s'arrêtent),
    # et le plancher d'immigration rester sous l'équilibre d'hiver le plus maigre (sinon l'immigration fait la population).
    # La fertilité moyenne ne dépend presque pas de la taille (rivières un peu plus larges en small) : on extrapole, avec 5 % de marge.
    summer, winter = herbivore_density(w, 0.0, False) * 1.05, herbivore_density(w, 1.0, True)
    for size, (ww, wh, cap, floor, _) in SIZES.items():
        assert summer * ww * wh < 0.8 * cap, "%s : équilibre d'été ~%d herbivores pour %d places" % (size, summer * ww * wh, cap)
        assert floor < 0.5 * winter * ww * wh, "%s : plancher %d trop haut (hiver ~%d)" % (size, floor, winter * ww * wh)
    for _ in range(100):
        w.step()
    for view in (term.view, web.view):
        view.mana = 10 ** 6
    for text in ("MOVE 1 -1", "FOOD", "METEOR", "PREDATOR", "DINO", "RAIN", "DROUGHT", "FIRE", "PLAGUE", "FOLLOW", "SPONSOR",
                 "POSSESS", "MOVE 1 0", "POSSESS", "MAP", "MAP", "ZOOM 0.5", "ZOOM 2", "PAN 3 -2", "NAME Zoé <b>", "TIMELAPSE", "TIMELAPSE"):
        server._command(term, text)
        assert term.view.message, text
    assert term.view.name == "Zoé b", term.view.name
    server._command(web, "AT 40.5 30.25 FIRE")
    server._command(web, "FOLLOWAT 40 30")
    # SPONSOR et POSSESS ont marqué la lignée de « Joueur 1 » ; le pseudo a changé depuis, et la lignée suit le pseudo
    assert web.view.follow >= 0 and web.view.brain() and int((w.alive & (w.owner == server.profile("Joueur 1").lid)).sum()) >= 1
    assert term.view.lid == server.profile("Zoé b").lid != server.profile("Joueur 1").lid
    # Personnage : récolte sur une carcasse, camp, stock, fabrication, repas
    server._command(web, "POSSESS")
    i, p = web.view.follow, web.view.profile
    w.wing[i], w.z[i] = 0.0, 0.0                                # au sol (voir plus haut : le vol coûte moins, elle décolle plus)
    w.meat[w._cell(w.pos[i:i + 1])] = 50.0
    for _ in range(4):
        server._command(web, "GATHER")
    assert p.carry["viande"] == 4 and p.carry["peau"] == 4, p.carry
    server._command(web, "EAT")
    server._command(web, "CRAFT gourde")
    assert "camp" in web.view.message, web.view.message
    server._command(web, "STASH")                               # établit le camp
    server._command(web, "STASH")                               # y dépose le sac
    assert p.camp and p.stock["peau"] == 4 and sum(p.carry.values()) == 0
    p.stock["fibre"] = 9
    server._command(web, "CRAFT gourde")
    server._command(web, "CRAFT gourde")
    server._command(web, "CRAFT bidule")
    assert p.items["gourde"] == 2 and p.stock["peau"] == 1 and float(w.gear[i, 2]) == 2.0, (p.items, p.stock)
    server._command(web, "CRAFT lance")
    assert "manque" in web.view.message
    # Baume : fabriqué au camp (herbe médicinale + fibre), il soigne ; le sac garde l'herbe d'une partie à l'autre
    server._command(web, "CRAFT baume")
    assert "manque" in web.view.message and "herbe" in web.view.message, web.view.message
    p.stock["herbe"], p.stock["fibre"] = BALM_COST["herbe"], BALM_COST["fibre"]
    server._command(web, "CRAFT baume")
    assert p.carry["baume"] == 1 and p.stock["herbe"] == 0, (p.carry, web.view.message)
    top = HP_PER_SIZE * float(w.size[i])
    w.hp[i] = 10.0
    server._command(web, "HEAL")
    assert abs(float(w.hp[i]) - 10.0 - BALM_HEAL) < 1e-3 and p.carry["baume"] == 0, web.view.message
    server._command(web, "HEAL")
    assert "pas de baume" in web.view.message and float(w.hp[i]) <= top
    # Vol du joueur : sans ailes, refusé ; avec, A décolle, puis A atterrit (le monde applique ses règles à tous)
    w.wing[i] = 0.2
    server._command(web, "FLY")
    assert "ailes" in web.view.message and i not in w.lift, web.view.message
    w.wing[i], w.energy[i] = 0.9, 150.0
    server._command(web, "FLY")
    assert w.lift.get(i) == 1.0, web.view.message
    w.step()
    assert not bool(w.alive[i]) or float(w.z[i]) > 0
    server._command(web, "GATHER")
    assert not bool(w.alive[i]) or "atterris" in web.view.message, web.view.message
    server._command(web, "FLY")
    assert not bool(w.alive[i]) or w.lift.get(i) == -1.0
    for _ in range(12):
        w.step()
    over_mount = int(w.biome[w._cell(w.pos[i:i + 1])]) == MONTAGNE     # au-dessus d'une montagne, on ne se pose pas (MOUNT_FLOOR)
    assert not bool(w.alive[i]) or over_mount or float(w.z[i]) == 0.0, float(w.z[i])
    server.save_profiles()
    assert Profile(json.load(open(PLAYERS_FILE, encoding="utf-8"))[web.view.name]).items["gourde"] == 2
    assert Profile({"items": {"sac": 99}, "carry": "x", "camp": [1, "a"]}).items["sac"] == ITEM_MAX     # fichier abîmé : toléré
    server._command(web, "POSSESS")
    assert float(w.gear[i].sum()) == 0.0
    # UX : incarnation en un geste, parcours guidé, textes flottants, infobulle, mort et réincarnation
    ux = Client(3, View(w, server.art, 3))
    server.clients[3] = ux
    ux.view.profile = server.profile("ux")
    server._command(ux, "HELLO WEB 480 270")
    server._command(ux, "POSSESS")                              # sans créature suivie : prend la plus proche du viseur
    assert ux.view.possess and ux.view.follow >= 0 and int(w.owner[ux.view.follow]) == ux.view.lid, ux.view.message
    ux.view.image()
    assert ux.view.profile.tuto == 0, ux.view.profile.tuto     # on arrive incarné : le guide commence à « bouger »
    w.pos[ux.view.follow] += 6.0                                # « bouger » : on la déplace de 6 unités
    w.pos[:] = w._wrap(w.pos)
    ux.view.image()
    assert ux.view.profile.tuto == 1, ux.view.profile.tuto
    cell = w._cell(w.pos[ux.view.follow:ux.view.follow + 1])
    w.biome[cell], w.biome_vis[cell], w.food[cell], w.meat[cell] = PRAIRIE, PRAIRIE, 1.0, 0.0
    assert ux.view.gather_hint() == "fibre"
    for _ in range(3):
        server._command(ux, "GATHER")
    frame = ux.view.web_frame({})
    head = json.loads(frame[4:4 + struct.unpack("<I", frame[:4])[0]])
    texts = [f["t"] for f in head["floats"]]
    assert texts.count("+1 fibre") == 3 and "Étape réussie !" in texts and head["tuto"]["step"] == 3, (texts, head["tuto"])
    i = ux.view.follow
    ux.view.hover = (float(w.pos[i, 0]), float(w.pos[i, 1]), time.monotonic())
    assert ux.view.hover_info()[0].endswith("(toi)"), ux.view.hover_info()
    w.alive[i] = False                                          # mort, et sa place aussitôt reprise par une naissance
    w._spawn_founders(torch.tensor([i], device=w.dev), torch.zeros(1, dtype=torch.long, device=w.dev))
    ux.view.image()
    d = ux.view.death
    assert d and not ux.view.possess and d["lost"] == {"fibre": 3} and ux.view.profile.carry["fibre"] == 0 and d["options"], d
    server._command(ux, "REINCARNATE %d" % d["options"][0]["id"])
    assert ux.view.possess and ux.view.death is None and ux.view.follow == d["options"][0]["id"], ux.view.message
    server._command(ux, "REINCARNATE 999999")                   # hors propositions : refusé sans erreur
    for key in ("POSSESS", "UNFOLLOW"):                         # au clavier (terminal) : I continue, Échap reste dieu
        w.alive[ux.view.follow] = False                         # morte, sans remplaçante (la réincarnée peut avoir 0 pas d'âge)
        ux.view.image()
        d = ux.view.death
        assert d and "MORT" in ux.view.status(""), ux.view.status("")
        server._command(ux, key)
        assert ux.view.death is None and ux.view.possess == (key == "POSSESS"), (key, ux.view.message)
        if key == "POSSESS":
            assert ux.view.follow == d["options"][0]["id"], ux.view.message
    server._command(ux, "TUTO SKIP")
    assert ux.view.tutorial() is None
    # Souris : en dieu, clic sur un membre de sa lignée = l'incarner ; incarné, clic sur la carte = y aller
    if ux.view.possess:
        server._command(ux, "POSSESS")
    j = int((w.alive & (w.egg == 0)).nonzero()[0])
    w.owner[j], w.energy[j] = ux.view.lid, 150.0
    server._command(ux, "CLICK %.2f %.2f" % (float(w.pos[j, 0]), float(w.pos[j, 1])))
    assert ux.view.possess and ux.view.follow == j, ux.view.message
    goal = ((float(w.pos[j, 0]) + 8.0) % C.WW, float(w.pos[j, 1]))
    server._command(ux, "CLICK %.2f %.2f" % goal)
    assert ux.view.goto is not None
    for _ in range(150):
        ux.view.tick()
        w.step()
    assert not bool(w.alive[j]) or ux.view.goto is None or float(w.torus_dist(w.pos[j, 0], w.pos[j, 1], *goal)) < 6.0, ux.view.goto
    ux.view.goto = dict(x=goal[0], y=goal[1])
    ux.view.image()                                             # repère au sol dessiné sans erreur
    server._command(ux, "STEER 0 0")                            # les flèches reprennent la main
    assert ux.view.goto is None
    server._command(ux, "CLICK nan 3")                          # entrée invalide : ignorée
    # Souris fluide : l'infobulle montre la créature que le clic toucherait et ne s'éteint pas toute seule ; clic droit
    # (CANCEL) n'annule que l'action en cours ; glisser incarné décale la vue, RECENTER la ramène ; zoom vers la souris
    if bool(w.alive[j]) and ux.view.possess:
        v, at = ux.view, (float(w.pos[j, 0]) + 0.4, float(w.pos[j, 1]))
        server._command(ux, "HOVER %.2f %.2f" % at)
        v.hover = v.hover[:2] + (0.0,)                          # survol ancien : toujours affiché
        assert v._target(*at) == j and v.hover_info()[0].endswith("(toi)"), v.hover_info()
        server._command(ux, "HOVER nan nan")
        assert v.hover_info() is None
        server._command(ux, "CLICK %.2f %.2f" % goal)
        server._command(ux, "CANCEL")
        assert v.goto is None and v.possess and v.follow == j, v.message
        server._command(ux, "CANCEL")                           # rien à annuler : on reste incarné
        assert v.possess and v.follow == j
        server._command(ux, "PAN 5 -3")
        assert v.possess and v.cam_off == [5.0, -3.0], v.cam_off
        server._command(ux, "PAN nan 1")
        server._command(ux, "RECENTER")
        assert v.cam_off == [0.0, 0.0]
        w.energy[j] = HUNGRY_E - 1                              # un seul seuil : capteur, jauge et alerte ensemble
        assert "faim" in v.sensors() and v.hunger_alert()
        w.energy[j] = HUNGRY_E + 1
        assert "faim" not in v.sensors() and v.hunger_alert() is None
        w.energy[j] = 150.0
        server._command(ux, "POSSESS")
        server._command(ux, "UNFOLLOW")                         # dieu, sans créature suivie : le point visé reste sous la souris
        pt, vw = (v.cam[0] + 10.0, v.cam[1] - 4.0), v.view_w
        fx, fy = (pt[0] - v.cam[0]) / vw, (pt[1] - v.cam[1]) / vw
        server._command(ux, "ZOOM 0.87 %.3f %.3f" % pt)
        assert v.view_w < vw or vw == VIEW_MIN
        assert abs((pt[0] - v.cam[0]) / v.view_w - fx) < 1e-3 and abs((pt[1] - v.cam[1]) / v.view_w - fy) < 1e-3, v.cam
        server._command(ux, "ZOOM 0.87 nan 2")                  # entrée invalide : zoom centré, sans erreur
        server._command(ux, "CLICK %.2f %.2f" % (float(w.pos[j, 0]), float(w.pos[j, 1])))
        assert v.possess and v.follow == j, v.message           # de retour dans sa créature, pour la suite (cri d'alerte)
    # Cri d'alerte : un membre de la lignée à portée fuit dans la direction de la créature incarnée, puis son cerveau reprend
    if bool(w.alive[j]) and ux.view.possess:
        m = next(k for k in (w.alive & (w.egg == 0)).nonzero().squeeze(1).tolist() if k != j and k not in w.controls)
        w.owner[m], w.energy[m] = ux.view.lid, HUNGRY_E - 1
        v, o = ux.view, int(w.owner[j])
        kin, line, chev = v._head_slot()                        # icône de faim : sa lignée, pas la créature incarnée
        assert bool(kin[m]) and not bool(kin[j]) and not bool(line[m]) and chev
        assert not v._head_slot({"icon": "danger"})[2]          # un seul repère par tête : l'icône d'état remplace le chevron
        v.image()
        w.energy[m], w.owner[m], w.owner[j] = 150.0, v.lid + 1, v.lid + 1
        kin, line, _ = v._head_slot()                           # autre lignée : un trait, sauf la créature suivie (chevron)
        assert not bool(kin[m]) and bool(line[m]) and not bool(line[j])
        v.possess = False                                       # suivie sans être incarnée, affamée : la faim passe avant le chevron
        w.owner[j], w.energy[j] = v.lid, HUNGRY_E - 1
        kin, _, chev = v._head_slot()
        assert bool(kin[j]) and not chev
        v.possess, w.owner[j], w.owner[m], w.energy[j] = True, o, v.lid, 150.0
        w.pos[m] = w._wrap(w.pos[j:j + 1] + 3.0)[0]
        server._command(ux, "CRY")
        assert m not in w.controls and int(w.flee_until[m]) > w.step_count and "CRI D'ALERTE" in ux.view.message, ux.view.message
        assert int(w.flee_until[j]) == 0                        # la créature incarnée ne fuit pas : le joueur la mène
        server._command(ux, "CRY")
        assert "encore" in ux.view.message, ux.view.message     # recharge
        ux.view.image()                                         # onde du cri dessinée sans erreur
        w.ang[m] = float(w.flee_ang[m]) + math.pi               # dos à la fuite : elle doit se retourner
        a0 = float(w.ang[m])
        w.step()
        turned = abs((float(w.ang[m]) - a0 + math.pi) % math.tau - math.pi)
        # elle vire au maximum vers la fuite (sauf si la créature incarnée vient de mourir : le joueur a repris m, qui lui obéit)
        assert not bool(w.alive[m]) or m in w.controls or turned > 0.5 * MAX_TURN, turned
        for _ in range(CRY_STEPS):
            w.step()
        assert int(w.flee_until[m]) <= w.step_count             # fuite finie : son cerveau reprend la main
    del server.clients[3]
    survie_checks(server, w)
    partie_checks(server, w)
    cover_checks(w)
    # Manne en vague : le centre reverdit d'abord, le bord ensuite
    land = w.biome != LAC
    k = int((land & (w.bank == 0)).nonzero()[0])                # terre ferme : un point fixe tombe dans un lac en grand monde
    cx, cy = float(w.cell_x[k]), float(w.cell_y[k])
    dist = w.torus_dist(w.cell_x, w.cell_y, cx, cy)
    inner, outer = land & (dist < 1.5), land & (dist > 8.0) & (dist < 9.5)
    w.food[land & (dist < 10.5)] = 0.0
    w.event("FOOD", cx, cy)
    for _ in range(4):
        w.step()
    assert float(w.food[inner].mean()) > 0.8 and float(w.food[outer].mean()) < 0.3, (float(w.food[inner].mean()), float(w.food[outer].mean()))
    for _ in range(18):
        w.step()
    assert not w.waves and float(w.food[outer].mean()) > 0.6, float(w.food[outer].mean())
    # Météore : onde de choc qui repousse les survivantes au-delà du rayon mortel, et cratère fumant
    m = int((w.alive & (w.egg == 0)).nonzero()[0])
    w.pos[m] = torch.tensor([cx + 15.0, cy], device=w.dev)
    web.view.mana = 100
    server._command(web, "METEOR %.1f %.1f" % (cx, cy))
    assert float(w.pos[m, 0]) > cx + 16.0 and w.scars, float(w.pos[m, 0])
    web.view.view_w = 60.0
    web.view.image()                                            # cratère, front de pousse, cercles de chasse : sans erreur
    gore_checks(w, web.view)
    server._command(web, "STEER nan x")                         # entrées invalides : ignorées sans erreur
    server._command(web, "FOOD inf 3")
    web.view.mana = 0
    server._command(web, "METEOR")
    assert "MANA" in web.view.message
    for _ in range(200):
        w.step()
    gmax, counts, eggs = w.stats()
    n = int(w.alive.sum())
    assert args.min_agents * 0.9 <= n <= args.capacity, n
    assert torch.isfinite(w.energy).all() and torch.isfinite(w.W1).all() and torch.isfinite(w.hid).all()
    assert 0 <= float(w.food.min()) and float(w.food.max()) <= 1 and float(w.meat.min()) >= -1e-4
    assert float(w.pos[:, 0].max()) < C.WW and float(w.pos[:, 1].max()) < C.WH and float(w.pos.min()) >= 0
    a = w.alive & (w.egg == 0)
    assert float(((w.z > 0) & a).sum()) < 0.2 * float(a.sum()), "trop de volants"       # le coût du vol les garde minoritaires
    assert torch.isfinite(w.hp).all() and bool((w.hp[a] <= HP_PER_SIZE * w.size[a] + 1e-3).all())
    w.z[a.nonzero().squeeze(1)[::3]] = 0.6                      # des volants à l'écran : sprite, ombre, altitude dessinés
    for zoom in (VIEW_MIN, 96.0, float(C.WW)):                    # sprites détaillés, sprites, vue d'ensemble en points
        web.view.view_w = term.view.view_w = min(zoom, C.WW)
        server._render_all()
        n_head = struct.unpack("<I", web.frame[:4])[0]
        head = json.loads(web.frame[4:4 + n_head])
        assert len(web.frame) == 4 + n_head + 480 * 270 * 3 and head["t"]["counts"] == counts, zoom
        assert term.frame.count("\r\n") == 39 and term.frame.count("▀") >= 159 * 38
    assert os.path.getsize(server.snapshot()) == 15 + 768 * 384 * 3
    server._housekeeping(1.0)
    assert os.path.exists(STATS_FILE)
    w.save(SAVE_FILE)                                           # aller-retour de sauvegarde
    energy, step = w.energy.clone(), w.step_count
    server._command(term, "SCENARIO")                           # un seul appui : simple demande de confirmation
    assert w.step_count == step and w.scenario == 0 and "appuie encore" in term.view.message, term.view.message
    server._command(web, "SCENARIO")                            # le second appui doit venir du même joueur
    server._command(term, "LOAD")                               # une autre commande ne confirme pas la première
    assert w.step_count == step and w.scenario == 0
    server._command(term, "SCENARIO")
    server._command(term, "SCENARIO")
    assert w.step_count == 0 and w.scenario == 1 and term.view.follow == -1
    server._command(term, "LOAD")
    server._command(term, "LOAD")
    assert w.step_count == step and w.scenario == 0 and torch.equal(w.energy, energy), term.view.message
    state = torch.load(SAVE_FILE, weights_only=True)            # sauvegarde incomplète : refusée, monde intact
    del state["energy"]
    torch.save(state, SAVE_FILE + ".bad")
    assert "refusé" in w.load(SAVE_FILE + ".bad") and torch.equal(w.energy, energy)
    os.remove(SAVE_FILE + ".bad")
    w.step()
    server._render_all()
    maps = [RANDOM] + list_maps()                               # carte suivante (O) : deux appuis, relance sur la carte
    server._command(term, "NEXTMAP")
    assert w.map_id == RANDOM and "appuie encore" in term.view.message, term.view.message
    server._command(term, "NEXTMAP")
    assert w.map_id == maps[1] and w.step_count == 0 and w.map is not None, w.map_id
    server._render_all()                                        # en-tête : carte, description, modificateurs
    map_checks(args, device)
    bio_checks(args, device)
    flight_checks(args, device)
    jouer_checks(device)
    print("selftest OK sur %s, monde %dx%d : gén. max %d, herbivores/carnivores/dinosaures/omnivores %s, %d œufs, %d espèces"
          % (device, C.WW, C.WH, gmax, counts, eggs, w.n_species))


def gore_checks(w, v):
    """Traces de mort : la simulation note la cause (prédation et son sens, épuisement, feu, vieillesse, météore) ;
    le rendu projette le sang dans le sens du prédateur, et rien autour d'une mort de faim. Les morts d'épuisement sont
    distinguées (noyade, maladie, froid, soif, faim) et chaque cause a un dessin différent des autres."""
    land = ((w.biome != LAC) & (w.biome != MONTAGNE)).nonzero().squeeze(1)
    k = int(land[len(land) // 2])
    x, y = (float(w.cell_x[k]) // HUNT) * HUNT + HUNT / 2, (float(w.cell_y[k]) // HUNT) * HUNT + HUNT / 2   # centre d'une cellule de chasse
    w.alive &= ~((w.diet >= 0.35) | w.dino)                     # pas d'autres chasseurs : les morts viennent de nos réglages
    herb = (w.alive & (w.egg == 0)).nonzero().squeeze(1)
    a, b, c, prey = herb[:4].tolist()
    dinos = herb[4:34]
    w.dino[dinos], w.diet[dinos], w.wing[dinos], w.z[dinos] = True, 1.0, 0.0, 0.0
    w.ang[dinos] = 0.0                                          # la meute charge vers l'est
    for j in dinos.tolist():
        w.controls[j] = [0.0, 1.0, 10]
    w.size[prey] = 0.7                                          # petite proie : 30 dinosaures la tuent à coup sûr
    for j, dx in ((a, 0.0), (b, 48.0), (c, 96.0), (prey, 144.0)):   # bien séparées : une seule trace par image
        w.pos[j] = torch.tensor([(x + dx) % C.WW, y], device=w.dev)
        w.controls[j] = [0.0, 0.0, 10]                          # immobiles
        w.hp[j], w.energy[j], w.water[j], w.z[j], w.wing[j] = HP_PER_SIZE * w.size[j], 80.0, 1.0, 0.0, 0.0
    w.pos[dinos] = w.pos[prey] - torch.tensor([0.5, 0.0], device=w.dev)
    w.energy[a], w.hp[b] = -1.0, -1.0                           # épuisement ; PV à zéro sans morsure = le feu
    # Sans cachettes pour ce pas : cachée dans un buisson, la proie n'était tuée qu'à ~68 % (échec selon le tirage, sur CUDA)
    w.cover = (torch.arange(C.WW * C.WH, device=w.dev), torch.full((C.WW * C.WH,), float("inf"), device=w.dev))
    w.step()
    w.cover = None                                              # recalculée au pas suivant
    cell = lambda j: int(w._cell(w.pos[j:j + 1]))
    assert int(w.gore_kind[cell(a)]) == DEATH_HUNGER and int(w.death_cause[a]) == DEATH_HUNGER and int(w.gore_kind[cell(b)]) == DEATH_FIRE
    assert int(w.gore_kind[cell(prey)]) == DEATH_PRED and abs(float(w.gore_dir[cell(prey)])) < 0.3, float(w.gore_dir[cell(prey)])
    keep = torch.zeros(w.gore_kind.numel(), dtype=torch.bool, device=w.dev)
    keep[[cell(j) for j in (a, b, c, prey)]] = True
    w.gore_kind[~keep] = 0                                      # les autres morts du pas, parfois voisines, effacées
    # Rendu : 4 pixels par unité, sur une image vierge, 30 pas plus tard (les projections ont eu le temps de partir)
    w.gore_t[w.gore_kind > 0] -= 30
    sx = 4.0
    img = torch.zeros(v.W * v.H, 3, device=w.dev)
    for j in (prey, a):
        img.zero_()
        px, py = float(w.cell_x[cell(j)]), float(w.cell_y[cell(j)])
        x0, y0 = round(px * sx) - v.W // 2, round(py * sx) - v.H // 2
        v._draw_gore(img, x0, y0, sx, 2)
        im = img.view(v.H, v.W, 3)
        red = (im[..., 0] > 40) & (im[..., 0] > 1.8 * im[..., 1])
        ink = im.sum(-1) > 0
        near = red[v.H // 2 - 30:v.H // 2 + 30]                 # autour de la mort seulement (d'autres morts du pas sont loin)
        left, right = near[:, v.W // 2 - 40:v.W // 2 - 8].sum(), near[:, v.W // 2 + 8:v.W // 2 + 40].sum()
        if j == prey:
            assert int(right) > 2 * int(left) and int(right) > 10, (int(left), int(right))     # le jet part vers l'est
        else:                                                   # épuisement : un corps, aucune projection autour
            ring = torch.zeros_like(ink)
            ring[v.H // 2 - 30:v.H // 2 + 30, v.W // 2 - 30:v.W // 2 + 30] = True
            ring[v.H // 2 - 16:v.H // 2 + 16, v.W // 2 - 16:v.W // 2 + 16] = False
            assert int(ink.sum()) > 0 and not bool((ink & ring).any())
    v.image()                                                   # rendu complet : sans erreur
    w.alive[dinos] = False                                      # la meute s'en va : elle ne chassera pas la vieille
    w.age[c] = MAX_AGE + 1                                      # vieillesse : 1 % de chances par pas, nourrie et soignée
    for _ in range(2000):
        w.energy[c], w.water[c], w.hp[c] = 80.0, 1.0, HP_PER_SIZE * w.size[c]
        w.step()
        if not bool(w.alive[c]):
            break
    assert not bool(w.alive[c]) and int(w.gore_kind[cell(c)]) == DEATH_OLD
    w.controls.clear()
    group = (w.alive & (w.egg == 0)).nonzero().squeeze(1)[:12]  # météore sur un groupe : au moins une vaporisée (70 % touchées)
    w.pos[group], w.hp[group] = torch.tensor([x, y], device=w.dev), 50.0
    w.event("METEOR", x, y)
    assert int(w.gore_kind[cell(int(group[0]))]) == DEATH_METEOR
    # Énergie nulle : une seule cause, dans l'ordre noyade, maladie, froid (blizzard), soif, faim
    dry = int(((w.biome != LAC) & ~w.near_water & ~w.raining).nonzero().squeeze(1)[0])
    wet = int((w.biome == LAC).nonzero().squeeze(1)[0])
    four = (w.alive & (w.egg == 0)).nonzero().squeeze(1)[:4].tolist()
    assert len(four) == 4
    thirsty, sick, cold, drowned = four
    for n, j in enumerate(four):
        k2 = wet if j == drowned else dry
        w.pos[j] = torch.tensor([float(w.cell_x[k2]) + 0.5, float(w.cell_y[k2]) + 0.5], device=w.dev)
        w.controls[j] = [0.0, 0.0, 10]
        w.energy[j], w.hp[j], w.water[j], w.z[j], w.wing[j], w.sick[j], w.age[j] = -50.0, HP_PER_SIZE, 1.0, 0.0, 0.0, False, 0
    w.water[thirsty], w.sick[sick] = 0.0, True
    for j, want in ((thirsty, DEATH_THIRST), (sick, DEATH_SICK), (cold, DEATH_COLD), (drowned, DEATH_DROWN)):
        keep = {q: w.energy[q].clone() for q in four}           # une à la fois : elles partagent la cellule sèche
        w.energy[[q for q in four if q != j]] = 80.0
        w.storm = (float(w.pos[j, 0]), float(w.pos[j, 1]), 3.0, w.step_count + 5) if j == cold else None
        w.step()
        assert not bool(w.alive[j]) and int(w.death_cause[j]) == want == int(w.gore_kind[cell(j)]), (want, int(w.death_cause[j]))
        for q in four:
            if q != j and bool(w.alive[q]):
                w.energy[q], w.water[q] = keep[q], 1.0 if q != thirsty else 0.0
    w.storm = None
    w.controls.clear()
    # Chaque cause a son dessin, et chacune de ses six étapes diffère des autres (aucune image figée)
    kinds = sorted(DEATH_TEXT) + [DEATH_EGG]
    px, py = float(w.cell_x[dry]), float(w.cell_y[dry])
    x0, y0 = round(px * sx) - v.W // 2, round(py * sx) - v.H // 2
    seen = []
    for kd in kinds:
        stages = []
        for n in range(6):
            w._gore_reset()
            w.gore_kind[dry], w.gore_t[dry] = kd, w.step_count - round((GORE_T[n] + GORE_T[n + 1]) / 2 * GORE_STEPS)
            w.gore_loot[dry] = True
            img.zero_()
            v._draw_gore(img, x0, y0, sx, 2)
            assert float(img.sum()) > 0, kd
            assert all(not torch.equal(img, other) for other in stages), (kd, n)
            stages.append(img.clone())
        assert all(not torch.equal(stages[1], other) for other in seen), kd
        seen.append(stages[1])
    # Même anatomie au départ : à l'instant de la mort, toutes les causes posent le même corps (l'œuf n'en a pas)
    table = torch.cat(v.art.gore)
    start = lambda kd: sorted(map(tuple, table[(table[:, 0] == kd) & (table[:, 1] == 2) & (table[:, 11] == 0)][:, 2:4].tolist()))
    assert all(len(start(kd)) > 20 and start(kd) == start(DEATH_PRED) for kd in sorted(DEATH_TEXT))
    # Butin : seul à l'écran après la trace, net (blanc pur du reflet ou de l'objet), disparu une fois ramassé ou périmé
    for kd in kinds:
        for age, there, shown in ((GORE_STEPS + 24, True, True), (GORE_STEPS + 24, False, False), (LOOT_STEPS, True, False)):
            w._gore_reset()
            w.gore_kind[dry], w.gore_t[dry], w.gore_loot[dry] = kd, w.step_count - age, there
            img.zero_()
            v._draw_gore(img, x0, y0, sx, 2)
            assert bool((img.sum(1) > 0).any()) == shown, (kd, age, there)
    # Ramassage au passage : pas avant LOOT_DELAY, puis l'objet va au sac une seule fois, avec son texte ; jamais sac plein
    j = int((w.alive & (w.egg == 0)).nonzero()[0])
    was = v.follow, v.possess, dict(v.profile.carry), v.profile.camp
    v.follow, v.possess, v.profile.carry = j, True, {r: 0 for r in RESOURCES}
    w.z[j], here = 0.0, cell(j)
    w._gore_reset()
    w.gore_kind[here], w.gore_t[here], w.gore_loot[here] = DEATH_COLD, w.step_count - LOOT_DELAY + 1, True
    v._loot()
    assert v.profile.carry["glaçon"] == 0 and bool(w.gore_loot[here])
    w.gore_t[here] -= 1
    v.profile.carry["bois"] = v.profile.capacity()
    v._loot()
    assert v.profile.carry["glaçon"] == 0 and bool(w.gore_loot[here])              # sac plein : le butin reste
    v.profile.carry["bois"] = 0
    v._loot()
    v._loot()
    assert v.profile.carry["glaçon"] == 1 and not bool(w.gore_loot[here]) and v.pull and v.floats[-1]["t"] == "+1 glaçon"
    for _ in range(LOOT_PULL + 1):                              # l'objet file vers la créature, puis c'est fini
        img.zero_()
        v._draw_gore(img, x0, y0, sx, 2)
    assert v.pull is None and set(LOOT.values()) <= set(RESOURCES) and set(LOOT) == set(kinds)
    # Déposé au camp, le butin devient la ressource de base des recettes : aucun objet sans usage
    assert set(LOOT.values()) - {"viande", "peau"} == set(LOOT_AS) and set(LOOT_AS.values()) <= set(RESOURCES)
    v.profile.camp = [float(w.pos[j, 0]), float(w.pos[j, 1])]
    stone = v.profile.stock["pierre"]
    v.command("STASH", [])
    assert v.profile.stock["pierre"] == stone + 1 and v.profile.stock["glaçon"] == 0 and v.profile.carry["glaçon"] == 0
    v.follow, v.possess, v.profile.carry, v.profile.camp = was
    w._gore_reset()


    # Créature incarnée : une meute de dinosaures ne la tue pas d'un coup (morsure plafonnée, puis répit) ; sauvage, si
    herb = (w.alive & (w.egg == 0) & ~w.dino & (w.diet < 0.35)).nonzero().squeeze(1)
    if herb.numel() >= 21:
        prey, pack = int(herb[0]), herb[1:21]
        w.dino[pack], w.diet[pack] = True, 1.0
        for j in [prey] + pack.tolist():
            w.pos[j] = torch.tensor([x, y], device=w.dev)
            w.controls[j] = [0.0, 0.0, 10]
            w.z[j], w.wing[j], w.energy[j], w.water[j] = 0.0, 0.0, 80.0, 1.0
        w.size[prey], w.hp[prey], w.played[prey], w.grace_until[prey] = 1.0, HP_PER_SIZE, True, 0
        w.step()
        left = HP_PER_SIZE * (1 - PLAYER_BITE)
        assert bool(w.alive[prey]) and abs(float(w.hp[prey]) - left) < 1e-3 and int(w.grace_until[prey]) > w.step_count, float(w.hp[prey])
        w.step()                                                # répit : aucune nouvelle morsure
        assert bool(w.alive[prey]) and abs(float(w.hp[prey]) - left) < 1e-3, float(w.hp[prey])
        w.played[prey], w.grace_until[prey] = False, 0
        for _ in range(3):
            w.step()
        assert not bool(w.alive[prey])                          # la même, rendue à la vie sauvage : tuée d'un coup
        w.alive[pack] = False
        for j in [prey] + pack.tolist():
            w.controls.pop(j, None)

def map_checks(args, device):
    """Cartes : lecteur PNG, toutes les cartes de maps/, repères et climat du continent, réglages .json bornés."""
    try:                                                        # défiltrage PNG (Sub, Up, Average, Paeth) : comparé à Pillow
        from PIL import Image                                   # s'il est installé (absent du serveur de jeu : on saute)
        img = (np.arange(40 * 30 * 3).reshape(30, 40, 3) * 7 % 251).astype(np.uint8)
        img[::3] = np.random.default_rng(1).integers(0, 255, (10, 40, 3))
        Image.fromarray(img).save("filtres.png")
        assert (read_png("filtres.png") == img).all()
    except ImportError:
        pass
    open("abime.png", "wb").write(b"pas une image")
    for bad in ("abime.png", "nimporte"):                       # PNG abîmée, nom inconnu : refusés proprement
        try:
            World(device, args.capacity, args.min_agents, bad)
            raise AssertionError("carte %s acceptée" % bad)
        except ValueError:
            pass
    names = list_maps()
    assert "continent" in names and not any(n.endswith("_debug") for n in names), names
    for name in names:                                          # toute carte de maps/ se charge et se joue
        w = World(device, args.capacity, args.min_agents, name)
        assert w.map_id == name and int(torch.bincount(w.biome, minlength=6).gt(0).sum()) >= 4 and w.starts is not None, name
        w.step()
    w = World(device, args.capacity, args.min_agents, "continent")
    counts = torch.bincount(w.biome, minlength=6)
    assert (counts > 0).all() and w.biome.numel() == C.WW * C.WH and len(w.starts) == 27, counts
    cells = w._cell(w.starts)
    assert ((w.biome[cells] == PRAIRIE) | (w.biome[cells] == FORET)).all()     # départs : vallée tempérée, sous le repère
    pred = w.alive & ((w.diet > 0.5) | w.dino)
    dist = torch.cdist(w.pos[pred], w.lairs).min(1).values
    assert bool(pred.any()) and float(dist.max()) < 6 * LAIR_RADIUS * C.WW / MAP_SIZE[0] + 2, float(dist.max())   # près des repaires
    x, y = w.good_spot()
    assert float(torch.cdist(torch.tensor([[x, y]], device=device), w.starts).min()) < 1e-3
    # Troupeau adopté : complet (les plus proches, quitte à rallier des isolés), centré sur la zone de départ
    free = w.alive & (w.egg == 0) & (w.cls() == 0) & (w.owner == 0) & (w.energy > 30)
    zone = max(START_RADIUS * C.WW / MAP_SIZE[0], 40.0)
    wrap = torch.tensor([C.WW, C.WH], device=device)
    to_start = lambda p: (lambda d: torch.minimum(d, wrap - d).norm(dim=-1).min(1).values)((p[:, None] - w.starts[None]).abs())   # monde torique
    in_zone = free & (to_start(w.pos) < zone)
    if bool(in_zone.any()):
        assert w.adopt_herd(99, 10) == min(10, int(free.sum()))
        herd = (w.owner == 99).nonzero().squeeze(1)
        assert float(to_start(w.pos[herd]).min()) < zone + 1
    tundra = int(counts[TOUNDRA])
    w.scenario = 2                                              # ère glaciaire : la toundra gagne sur la même géographie
    w.reset()
    assert int((w.biome == TOUNDRA).sum()) > 1.5 * tundra and torch.equal(w.biome == LAC, w.map == LAC)
    idx = torch.arange(200, device=w.dev)                     # immigrants : sur la terre ferme, jamais dans la mer du continent
    w._spawn_founders(idx, torch.zeros(200, dtype=torch.long, device=w.dev))
    assert not bool((w.biome[w._cell(w.pos[idx])] == LAC).any()), "immigrant né dans l'eau"
    j, k = 300, torch.tensor([301], device=w.dev)              # immigrant : copie d'un adulte sauvage bien nourri, pas un hasard
    w.age[:], w.diet[j], w.dino[j], w.egg[j], w.owner[j] = 0, 0.1, False, 0, 0
    w.alive[j], w.age[j], w.energy[j], w.species[j] = True, IMMIG_ADULT + 1, 80.0, 4242
    w._spawn_founders(k, torch.zeros(1, dtype=torch.long, device=w.dev))
    assert int(w.species[301]) == 4242 and float((w.W1[301] - w.W1[j]).abs().mean()) < 0.2, "immigrant sans parent sauvage"
    w.save("carte_test.pt")                                     # la sauvegarde garde sa carte : départs et réglages suivent
    w.set_map(RANDOM)
    w.reset()
    assert "repris" in w.load("carte_test.pt") and w.map_id == "continent" and w.starts is not None, w.map_id
    # Réglages .json : bornés, valeurs invalides ignorées ; sans fichier, les valeurs standard
    real = carte.MAPS_DIR
    try:
        carte.MAPS_DIR = pathlib.Path("maps_test")
        carte.MAPS_DIR.mkdir(exist_ok=True)
        for n in ("a", "b"):
            (carte.MAPS_DIR / (n + ".png")).write_bytes((real / "continent.png").read_bytes())
        (carte.MAPS_DIR / "a.json").write_text(json.dumps(dict(name="Île A", scenario_default="Ère glaciaire", modifiers=dict(
            mutation=2, fertility=99, weather="vite", population=0.5), quest=dict(waypoint=[576, 288], sanctuary=[1152, -1]))),
            encoding="utf-8")
        (carte.MAPS_DIR / "b.json").write_text("{ pas du json", encoding="utf-8")
        a, b = map_info("a"), map_info("b")
        assert a["quest"] == dict(waypoint=[576.0, 288.0], sanctuary=[0.0, 575.0]) and b["quest"] is None, a["quest"]
        for bad in ([1e999, 3], ["x", 3], [1, 2, 3], True):     # balise invalide : pas de quête dessinée, points calculés
            (carte.MAPS_DIR / "b.json").write_text(json.dumps(dict(quest=dict(waypoint=bad, sanctuary=[1, 2]))), encoding="utf-8")
            assert map_info("b")["quest"] is None, bad
        assert a["name"] == "Île A" and a["scenario"] == 2 and a["modifiers"] == dict(mutation=2.0, fertility=4.0, weather=1.0,
                                                                                     population=0.5), a
        assert b["modifiers"] == dict(mutation=1.0, fertility=1.0, weather=1.0, population=1.0) and b["scenario"] is None, b
        w = World(device, args.capacity, args.min_agents, "a")
        assert w.scenario == 2 and w.mods["population"] == 0.5
        assert w.quest_points(0, 0)[0] == (C.WW / 2, C.WH / 2), w.quest_points(0, 0)     # balises mises à l'échelle du monde
        assert int(w.alive.sum()) == min(w.N, max(w.min_agents, int(w.N * START_FRAC * 0.5))), int(w.alive.sum())
        w.step()
    finally:
        carte.MAPS_DIR = real
    w = World(device, args.capacity, args.min_agents, "random")
    assert w.map is None and w.map_id == RANDOM and set(w.mods.values()) == {1.0}


def bio_checks(args, device):
    """Règles du vivant : Bergmann (taille face au climat), métabolisme réduit au repos, vigueur hybride."""
    w = World(device, args.capacity, args.min_agents)
    i, j = (w.alive & (w.egg == 0) & ~w.dino).nonzero().squeeze(1)[:2].tolist()
    cold = int(((w.clim == 1) & (w.biome == TOUNDRA)).nonzero()[0])
    for k, size in ((i, 1.3), (j, 0.7)):                        # deux herbivores identiques sauf la taille, au froid, immobiles
        for name in ("W1", "Wr", "W2", "diet", "fur", "wing", "color", "dino"):   # tous les gènes de _genes : distance fixe
            getattr(w, name)[k] = getattr(w, name)[i]
        w.diet[k], w.fur[k], w.size[k], w.energy[k], w.water[k] = 0.0, 0.5, size, 90.0, 1.0      # sous le seuil de ponte (100)
        w.pos[k] = torch.tensor([cold % C.WW + 0.5, cold // C.WW + 0.5], device=device)
        w.controls[k] = [0.0, 0.0, 10]                          # poussée nulle : au repos
    w.food[cold], w.storm = 0.0, None
    w.step()
    li, lj = 90.0 - float(w.energy[i]), 90.0 - float(w.energy[j])
    plain = 1.3 / 0.7
    assert 1.2 < li / lj < 0.92 * plain, (li, lj)               # plus gros, mais pas en proportion de sa taille : Bergmann
    w.energy[i], w.controls[i] = 90.0, [0.0, 0.08, 10]         # même créature, qui avance à peine (au-dessus du seuil de repos)
    w.pos[i] = w.pos[j]
    w.step()
    moving = 90.0 - float(w.energy[i])
    assert 0.7 < li / moving < 0.8, (li, moving)                # au repos : -25 % de métabolisme de base
    w.controls.clear()
    w.energy[i] = w.energy[j] = 200.0                           # vigueur hybride : parents éloignés, petit +10 %
    # parents éloignés par la taille seule (1,3 contre 0,7 : distance 0,6) ; un décalage de W1 passait par une projection aléatoire
    far = float((w._genes_of(torch.tensor([i], device=device)) - w._genes_of(torch.tensor([j], device=device))).norm())
    assert far > VIGOR_FAR and far < MATE_DIST, far
    child = w.mate(i, j)
    assert abs(float(w.energy[child]) - 100.0 * (1 + VIGOR)) < 1e-3, float(w.energy[child])
    w.energy[i] = 200.0                                         # avec soi-même (consanguinité totale) : -10 %
    child = w.mate(i, i)
    assert abs(float(w.energy[child]) - 100.0 * (1 - VIGOR)) < 1e-3, float(w.energy[child])


def flight_checks(args, device):
    """Ailes et vol, points de vie : hérédité, règles du vol, couches de chasse, morsures, régénération, vieilles sauvegardes."""
    w = World(device, args.capacity, args.min_agents)
    assert bool((w.pool_gene[:, 3] > WING_MIN).any()) and not bool((w.wing[w.alive & w.dino] > 0).any())   # fondateurs ailés, pas de dino
    assert BITE_APEX > HP_PER_SIZE * 1.3 and 2 * BITE_CARN >= HP_PER_SIZE > BITE_CARN     # dino mortel ; lapin moyen : 2 morsures
    herb = (w.alive & (w.egg == 0) & ~w.dino).nonzero().squeeze(1)
    i, j = herb[:2].tolist()
    for k in (i, j):                                            # deux herbivores purs, compatibles, d'ailes différentes
        for name in ("W1", "Wr", "W2", "fur", "size", "color"):
            getattr(w, name)[k] = getattr(w, name)[i]
        w.diet[k], w.energy[k] = 0.0, 200.0
    w.wing[i], w.wing[j] = 0.9, 0.3
    child = w.mate(i, j)                                        # l'aile s'hérite (moyenne des parents) et mute
    assert abs(float(w.wing[child]) - 0.6) < 0.3 and abs(float(w.hp[child]) - HP_PER_SIZE * float(w.size[child])) < 1e-3
    w.alive[child] = False
    # En vol : on passe l'eau sans nager, on ne boit pas, on ne broute pas
    lake = int((w.biome == LAC).nonzero()[0])
    w.pos[i] = torch.tensor([lake % C.WW + 0.5, lake // C.WW + 0.5], device=device)
    w.z[i], w.water[i], w.energy[i] = 0.5, 0.5, 150.0
    w.controls[i], w.lift[i] = [0.0, 0.0, 10], 1.0
    w.step()
    assert float(w.z[i]) > 0.5 and float(w.water[i]) < 0.5, (float(w.z[i]), float(w.water[i]))
    land = int(((w.biome == PRAIRIE) & ~w.near_water).nonzero()[0])
    here = torch.tensor([land % C.WW + 0.5, land // C.WW + 0.5], device=device)
    w.pos[i], w.food[land] = here, 1.0
    w.step()
    assert float(w.food[land]) >= 1.0 - 1e-6, float(w.food[land])   # pas une bouchée en vol
    assert w.mate(i, j) == -1                                   # pas d'accouplement en vol
    # Chasse en couches : une meute au sol ne mord pas un volant ; un renard volant, si. Puis 2 morsures pour un lapin moyen.
    foxes = herb[2:8]
    w.diet[foxes], w.wing[foxes], w.z[foxes], w.gear[foxes] = 1.0, 0.0, 0.0, 0.0
    w.dino[foxes] = False
    near = w.alive & ((w.diet > 0.35) | w.dino) & (w.torus_dist(w.pos[:, 0], w.pos[:, 1], *here.tolist()) < 2 * HUNT)
    w.alive &= ~near                                            # aucun autre chasseur dans les parages
    w.alive[foxes] = True
    w.pos[foxes] = here
    for f in foxes.tolist():
        w.controls[f] = [0.0, 0.0, 10]
        w.energy[f] = 150.0
    w.size[i], w.energy[i] = 1.0, 90.0                          # sous le seuil de régénération
    w.hp[i] = HP_PER_SIZE
    for _ in range(6):
        w.step()
    assert bool(w.alive[i]) and float(w.hp[i]) == HP_PER_SIZE and float(w.z[i]) > 0, float(w.hp[i])
    w.wing[foxes[0]], w.z[foxes[0]], w.lift[int(foxes[0])] = 0.9, float(w.z[i]), 1.0     # un renard volant à la même hauteur
    hp = []
    for _ in range(40):
        w.step()
        hp.append(float(w.hp[i]) if bool(w.alive[i]) else 0.0)
        if not bool(w.alive[i]):
            break
    assert HP_PER_SIZE - BITE_CARN in hp and hp[-1] == 0.0, hp       # blessée à la 1re morsure, tuée à la 2e
    # Régénération : lente, et seulement si l'on mange à sa faim
    k = int(herb[10])
    w.controls.clear()
    w.lift.clear()
    w.hp[k], w.energy[k], w.z[k] = 50.0, 150.0, 0.0
    w.step()
    assert not bool(w.alive[k]) or 50.0 < float(w.hp[k]) <= 50.0 + HP_REGEN + 1e-4, float(w.hp[k])
    # Sauvegarde d'une version d'avant les ailes et les PV : refusée avec un message clair, monde intact
    w.save("ancienne.pt")
    state = torch.load("ancienne.pt", weights_only=True)
    state["meta"] = state["meta"][:4] + state["meta"][5:]
    for key in ("wing", "z", "hp"):
        del state[key]
    torch.save(state, "ancienne.pt")
    step = w.step_count
    msg = w.load("ancienne.pt")
    assert "ancienne version" in msg and w.step_count == step, msg


def jouer_checks(device):
    """--jouer : une courte partie du joueur simulé « guide » se joue sans erreur, pose son camp et rend ses mesures."""
    from .jouer import play, table
    r = play("small", "guide", 1, 0.25, device.type)
    assert r["camp"] and r["lives"] and 0.0 <= r["hungry"] <= 1.0 and r["minutes"] > 0, r
    assert "guide" in table([r]), table([r])


def bench(device):
    """Mesure, pour chaque taille de monde, le temps d'un pas de simulation et d'un rendu (web et terminal)."""
    def timed(fn, budget=4.0, most=300):
        n, t0 = 0, time.perf_counter()
        while n < most and time.perf_counter() - t0 < budget:
            fn()
            n += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / n

    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("Banc d'essai sur %s — PyTorch %s" % (name, torch.__version__))
    print("%-7s %10s %10s | %9s %9s | %12s %12s %9s" % ("taille", "monde", "créatures", "ms/pas", "pas/s", "web 640x360", "term 160x40", "VRAM Mo"))
    for size, (w, h, capacity, floor, cell) in SIZES.items():
        C.WW, C.WH, C.BIOME_CELL = w, h, cell
        try:
            world, art = World(device, capacity, floor), Art(device)
            for _ in range(20):                                 # échauffement
                world.step()
            step_ms = timed(world.step)
            web, term = View(world, art, 1), View(world, art, 2)
            web.resize(640, 360, True)
            web_ms = timed(lambda: web.web_frame({}), 2.0, 60)
            term_ms = timed(lambda: term.ansi("banc", ""), 2.0, 60)
            vram = torch.cuda.max_memory_allocated() >> 20 if device.type == "cuda" else 0
            print("%-7s %10s %10d | %9.2f %9.0f | %9.1f ms %9.1f ms %9d" % (
                size, "%dx%d" % (w, h), int(world.alive.sum()), step_ms, 1000.0 / step_ms, web_ms, term_ms, vram), flush=True)
            print("        herbivores attendus : hiver %d .. été %d (capacité %d, plancher %d)" % (
                herbivore_density(world, 1.0, True) * w * h, herbivore_density(world, 0.0, False) * w * h, capacity, floor))
            del world, art, web, term
        except RuntimeError as err:                             # typiquement : mémoire insuffisante
            print("%-7s échec : %s" % (size, str(err).splitlines()[0][:90]), flush=True)
    print("Pour 30 images/s il faut : ms/pas + rendu de chaque client < 33 ms.")
