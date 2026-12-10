"""Télémétrie du prototype : un fichier CSV d'événements par joueur, et son rapport (--rapport).

Une ligne = un événement : horodatage, joueur, lignée, secondes depuis le début de sa partie, pas de simulation, événement, détail.
Le détail est une liste « clé=valeur » séparées par des « ; », lisible à l'œil comme dans un tableur.
"""

import csv
import os
import time

COLUMNS = ("horodatage", "joueur", "lignee", "partie_s", "pas", "evenement", "detail")


class Telemetry:
    def __init__(self, path):
        self.path = path

    def log(self, view, event, **detail):
        p = view.partie
        t0 = view.born if p is None else p.t0                       # survie libre : secondes depuis la connexion
        elapsed = round(time.monotonic() - t0, 1) if t0 is not None else ""
        new = not os.path.exists(self.path)
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            out = csv.writer(f)
            if new:
                out.writerow(COLUMNS)
            out.writerow((time.strftime("%Y-%m-%d %H:%M:%S"), view.name, view.lid, elapsed, view.world.step_count, event,
                          ";".join("%s=%s" % kv for kv in detail.items())))


def _detail(text):
    out = {}
    for part in (text or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def sessions(path):
    """Regroupe les événements par partie (de « partie_debut » à la suivante, pour chaque joueur)."""
    current, done = {}, []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            who = row.get("joueur", "?")
            ev, det, t = row.get("evenement", ""), _detail(row.get("detail")), _num(row.get("partie_s"))
            if ev == "partie_debut":
                if who in current:
                    done.append(current[who])
                current[who] = dict(joueur=who, debut=row.get("horodatage", ""), duree=0.0, issue="en cours", score=0, membres=0,
                                    crises=0, crises_ok=0, actions=0, deplacements=0, morts=0, vies=[], incarne=0.0, naissances=0,
                                    pouvoirs={}, repit_morts=0, repit_naiss=0, faim=0.0)
                if det.get("scenario") == "survie libre":
                    current[who]["issue"] = "survie libre"
                continue
            s = current.get(who)
            if s is None:
                continue
            s["duree"] = max(s["duree"], t)
            if ev == "activite":
                s["actions"] += int(_num(det.get("actions")))
                s["deplacements"] += int(_num(det.get("deplacements")))
            elif ev == "commande" and det.get("nom") in POWERS:
                s["pouvoirs"][det["nom"]] = s["pouvoirs"].get(det["nom"], 0) + 1
            elif ev == "crise_fin":
                s["crises"] += 1
                s["crises_ok"] += det.get("issue") == "surmontee"
            elif ev == "mort":
                s["morts"] += 1
                s["vies"].append(_num(det.get("vie_s")))
                s["incarne"] += _num(det.get("vie_s"))           # une incarnation finie par la mort compte aussi
                s["faim"] += _num(det.get("faim_s"))
            elif ev == "fin_incarnation":
                s["incarne"] += _num(det.get("vie_s"))
                s["faim"] += _num(det.get("faim_s"))
            elif ev == "naissance_choisie":
                s["naissances"] += 1
            elif ev == "etat" and det.get("phase") == "repit":
                s["repit_morts"] += int(_num(det.get("morts")))
                s["repit_naiss"] += int(_num(det.get("naissances")))
            elif ev == "partie_fin":
                s["issue"], s["score"], s["membres"] = det.get("issue", "?"), int(_num(det.get("score"))), int(_num(det.get("membres")))
            elif ev == "deconnexion" and s["issue"] == "en cours":
                s["issue"] = "abandon à %d:%02d" % (t // 60, t % 60)
    return done + list(current.values())


POWERS = ("FOOD", "RAIN", "PREDATOR", "DROUGHT", "FIRE", "DINO", "PLAGUE", "METEOR")


def rapport(path):
    """Résumé lisible des parties : ce qu'il faut rapporter après une séance de test."""
    if not os.path.exists(path):
        return "Aucune télémétrie (%s) : lance le serveur avec --partie et joue une partie." % path
    rows = sessions(path)
    if not rows:
        return "Aucune partie dans %s." % path
    lines = ["%-12s %-19s %7s %-16s %5s %7s %6s %6s %6s %7s %6s %6s %11s  %s" % (
        "joueur", "début", "durée", "issue", "score", "crises", "act/min", "morts", "vie moy", "incarné", "affamé", "naiss.", "répit m/n",
        "pouvoirs")]
    for s in rows:
        minutes = max(s["duree"] / 60, 1e-6)
        vie = sum(s["vies"]) / len(s["vies"]) if s["vies"] else 0
        lines.append("%-12s %-19s %4d:%02d %-16s %5d %3d/%-3d %6.1f %6d %5.0f s %6.0f %% %4.0f %% %6d %5d/%-5d  %s" % (
            s["joueur"][:12], s["debut"], s["duree"] // 60, s["duree"] % 60, s["issue"][:16], s["score"], s["crises_ok"], s["crises"],
            (s["actions"] + s["deplacements"]) / minutes, s["morts"], vie, min(100, 100 * s["incarne"] / max(s["duree"], 1e-6)),
            min(100, 100 * s["faim"] / max(s["incarne"], 1e-6)),           # part du temps incarné passée sous le seuil de faim
            s["naissances"], s["repit_morts"], s["repit_naiss"], " ".join("%s:%d" % kv for kv in sorted(s["pouvoirs"].items())) or "-"))
    n = len(rows)
    ended = [s for s in rows if s["issue"] in ("terminee", "extinction")]
    crises = sum(s["crises"] for s in rows)
    lines.append("")
    lines.append("%d parties : %d menées au bout (%d avec la lignée vivante), %d abandons ; crises surmontées %d/%d (%d %%)" % (
        n, len(ended), sum(s["issue"] == "terminee" for s in rows), sum(s["issue"].startswith("abandon") for s in rows),
        sum(s["crises_ok"] for s in rows), crises, 100 * sum(s["crises_ok"] for s in rows) // max(crises, 1)))
    return "\n".join(lines)
