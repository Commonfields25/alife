"""Point d'entrée : lecture des options, puis serveur, auto-test ou banc d'essai."""

import argparse
import asyncio

import torch
import websockets

from . import config as C
from .config import *  # noqa: F401,F403 — constantes du jeu
from .game.telemetry import rapport
from .net.server import Server
from .sim.carte import list_maps
from .tools.checks import bench, selftest
from .tools.jouer import jouer


async def amain(args, device):
    from websockets.asyncio.server import serve
    try:
        server = Server(args, device)
    except (OSError, ValueError) as err:
        raise SystemExit("CARTE illisible (%s) : %s" % (args.map, err))
    if args.load:
        print(server.world.load(SAVE_FILE))
    origins = [None] + ["http://%s:%d" % (h, args.port) for h in ("localhost", "127.0.0.1", args.host)]   # pas de page d'un autre site
    async with serve(server.handler, args.host, args.port, process_request=server.http, max_size=1024, origins=origins,
                     ping_interval=20, ping_timeout=20):
        print("A-Life v2 : monde %dx%d, %d créatures max, sur %s\n  client web : http://<adresse-de-cette-machine>:%d/\n"
              "  client terminal : ws://<adresse>:%d — Ctrl+C pour arrêter"
              % (C.WW, C.WH, args.capacity, torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", args.port, args.port), flush=True)
        try:
            await server.run()
        finally:
            server.save_profiles()                              # Ctrl+C : les personnages ne sont pas perdus


def main():
    ap = argparse.ArgumentParser(description="Serveur Artificial Life GPU : simulation, WebSocket et client web")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 pour écouter sur le réseau (défaut : cette machine seule)")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--size", choices=tuple(SIZES), default="medium",
                    help="small : 288x144, 2 200 créatures | medium : 1152x576, 35 000 | large : 2304x1152, 140 000")
    ap.add_argument("--capacity", type=int, help="population maximale (défaut selon --size)")
    ap.add_argument("--min-agents", type=int, help="plancher de population (défaut selon --size)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--steps-per-frame", type=int, default=1, help="pas de simulation par image, à vitesse x1")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--load", action="store_true", help="reprend la sauvegarde %s au démarrage" % SAVE_FILE)
    ap.add_argument("--autosave", type=float, default=10.0, help="sauvegarde automatique toutes les N minutes (0 = jamais)")
    ap.add_argument("--timelapse", type=float, default=0.0, help="écrit une vue d'ensemble toutes les N secondes dans %s/" % TIMELAPSE_DIR)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench", action="store_true", help="mesure les performances sur les trois tailles de monde, puis quitte")
    ap.add_argument("--libre", action="store_true",
                    help="survie libre (bac à sable) au lieu de la partie : la quête en 4 actes est le jeu par défaut")
    ap.add_argument("--partie", action="store_true", help=argparse.SUPPRESS)   # ancien nom : la partie est le défaut
    ap.add_argument("--map", help="carte de maps/ (nom, ex. archipel), chemin d'une PNG, ou random pour une genèse au hasard "
                                  "(défaut : random ; continent en partie, le mode par défaut). Légende des couleurs : maps/LISEZMOI.md")
    ap.add_argument("--jouer", type=int, metavar="N", help="N parties automatiques par joueur simulé (seul, guide), "
                                                         "puis un tableau de mesures (lignée, vies, faim, actes)")
    ap.add_argument("--minutes", type=float, default=8.0, help="durée de chaque partie automatique (--jouer)")
    ap.add_argument("--rapport",action="store_true", help="résume la télémétrie des parties (%s), puis quitte" % TELEMETRY_FILE)
    args = ap.parse_args()
    args.partie = not (args.libre or args.selftest or args.bench or args.jouer)   # quête en 4 actes, crises, télémétrie dans TELEMETRY_FILE
    if args.map is None and args.partie and "continent" in list_maps():
        args.map = "continent"                                  # les parties se jouent sur la carte principale
    if args.rapport:
        print(rapport(TELEMETRY_FILE))
        return
    w, h, capacity, floor, cell = SIZES[args.size]
    C.WW, C.WH, C.BIOME_CELL = w, h, cell
    args.capacity = args.capacity or capacity
    args.min_agents = floor if args.min_agents is None else args.min_agents
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cpu":
        print("ATTENTION : CUDA indisponible, simulation sur CPU (vérifie l'installation de PyTorch cu130).")
    if tuple(map(int, websockets.__version__.split(".")[:1])) < (13,):
        raise SystemExit("websockets >= 13 requis : pip install -U websockets")
    torch.set_grad_enabled(False)
    if args.bench:
        return bench(device)
    if args.selftest:
        return selftest(args, device)
    if args.jouer:
        return jouer(args, device)
    try:
        asyncio.run(amain(args, device))
    except KeyboardInterrupt:
        print("\nArrêt.")
