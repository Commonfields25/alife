"""Cartes dessinées : une image PNG où chaque couleur est un biome (légende MAP_COLORS dans config.py),
plus deux couleurs de repère (départ du troupeau du joueur, repaire de prédateurs).
Lecteur et écrivain PNG minimaux (zlib + numpy) : pas de dépendance à ajouter sur le serveur."""

import json
import math
import pathlib
import struct
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu

MAPS_DIR = pathlib.Path(__file__).resolve().parents[2] / "maps"
RANDOM = "aleatoire"                # genèse au hasard, sans carte


def list_maps():
    """Noms des cartes de maps/ (toute PNG ajoutée y apparaît ; les copies *_debug.png sont ignorées)."""
    return sorted(p.stem for p in MAPS_DIR.glob("*.png") if not p.stem.endswith("_debug"))


MODIFIERS = {"mutation": "mutations", "fertility": "fertilité des plantes", "weather": "vitesse de la météo",
             "population": "population de départ"}


def map_info(name):
    """Réglages d'une carte (maps/<nom>.json, facultatif) : nom, description, scénario par défaut, modificateurs.
    Fichier absent ou abîmé, valeur inconnue ou hors bornes : ignorée, la valeur standard du jeu reste (multiplicateur 1)."""
    info = dict(id=name, name=name.capitalize(), description="", scenario=None, modifiers={k: 1.0 for k in MODIFIERS}, quest=None)
    if name == RANDOM:
        info.update(name="Aléatoire", description="Une genèse au hasard, différente à chaque partie.")
        return info
    try:
        data = json.loads((MAPS_DIR / (name + ".json")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return info
    if not isinstance(data, dict):
        return info
    for key in ("name", "description"):
        if isinstance(data.get(key), str):
            info[key] = data[key][:200]
    names = [s["name"] for s in SCENARIOS]
    if data.get("scenario_default") in names:
        info["scenario"] = names.index(data["scenario_default"])
    mods = data.get("modifiers")
    for key in MODIFIERS:
        val = mods.get(key) if isinstance(mods, dict) else None
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            info["modifiers"][key] = min(max(float(val), 0.25), 4.0)
    q = data.get("quest")                   # balises de la quête, en pixels de MAP_SIZE : les deux, valides, ou aucune
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    pts = {k: q.get(k) for k in ("waypoint", "sanctuary")} if isinstance(q, dict) else {}
    if len(pts) == 2 and all(isinstance(v, list) and len(v) == 2 and all(map(num, v)) for v in pts.values()):
        info["quest"] = {k: [float(v[0]) % MAP_SIZE[0], float(v[1]) % MAP_SIZE[1]] for k, v in pts.items()}
    return info


def map_path(name):
    """Nom de carte (« archipel ») ou chemin d'une PNG -> chemin ; None pour la genèse au hasard (« random », « aleatoire »)."""
    if name is None or name.lower() in ("random", RANDOM, "aléatoire"):
        return None
    p = pathlib.Path(name)
    if p.suffix.lower() == ".png" and p.exists():
        return str(p)
    if name in list_maps():
        return str(MAPS_DIR / (name + ".png"))
    raise ValueError("carte inconnue « %s » (cartes de %s : %s, ou random)" % (name, MAPS_DIR.name, ", ".join(list_maps()) or "aucune"))


def write_png(path, rgb):
    """Écrit une image RGB 8 bits (tableau numpy H x W x 3)."""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.astype(np.uint8).reshape(h, w * 3)], 1).tobytes()   # filtre 0 par ligne

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def read_png(path):
    """Lit une PNG 8 bits non entrelacée (RGB, RGBA, niveaux de gris ou palette) : tableau numpy H x W x 3."""
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("ce n'est pas un fichier PNG")
    pos, idat, plte = 8, [], None
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            plte = np.frombuffer(body, np.uint8).reshape(-1, 3)
        elif kind == b"IDAT":
            idat.append(body)
        pos += 12 + n
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ctype)
    if depth != 8 or interlace or channels is None or (ctype == 3 and plte is None):
        raise ValueError("format non pris en charge : enregistre en PNG 24 bits (RGB), sans entrelacement")
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8)
    stride = w * channels
    if raw.size != h * (stride + 1):
        raise ValueError("image PNG tronquée")
    rows, prev = raw.reshape(h, stride + 1), np.zeros(stride, np.int64)
    out = np.empty((h, stride), np.uint8)
    for y in range(h):              # défiltrage ligne par ligne (une boucle par pixel seulement pour Average et Paeth)
        f, line = rows[y, 0], rows[y, 1:].astype(np.int64)
        if f == 0:
            cur = line
        elif f == 1:
            cur = line.reshape(-1, channels).cumsum(0).reshape(-1) & 255
        elif f == 2:
            cur = (line + prev) & 255
        elif f in (3, 4):
            cur, b = line.tolist(), prev.tolist()
            for i in range(stride):
                a = cur[i - channels] if i >= channels else 0
                if f == 3:
                    cur[i] = (cur[i] + (a + b[i]) // 2) & 255
                else:
                    c = b[i - channels] if i >= channels else 0
                    p = a + b[i] - c
                    pa, pb, pc = abs(p - a), abs(p - b[i]), abs(p - c)
                    cur[i] = (cur[i] + (a if pa <= pb and pa <= pc else b[i] if pb <= pc else c)) & 255
            cur = np.array(cur, np.int64)
        else:
            raise ValueError("image PNG abîmée (filtre %d)" % f)
        out[y], prev = cur, cur
    px = out.reshape(h, w, channels)
    if ctype == 3:
        return plte[px[..., 0]]
    return np.repeat(px[..., :1], 3, 2) if ctype in (0, 4) else px[..., :3]


def load_map(path, dev):
    """Carte -> (biome par cellule à la taille du monde, points de départ [K,2] ou None, repaires [K,2] ou None).
    Chaque pixel prend la couleur de légende la plus proche ; l'image est mise à l'échelle sans mélange (plus proche voisin)."""
    rgb = torch.tensor(read_png(path), device=dev).float()
    h, w, _ = rgb.shape
    legend = torch.tensor(MAP_COLORS, device=dev).float()                 # 6 biomes, puis départ, puis repaire
    cls = torch.cdist(rgb.view(-1, 3), legend).argmin(1).view(h, w)
    sx, sy = C.WW / w, C.WH / h

    def marks(k):                   # repères : pixels de cette couleur, en coordonnées du monde (64 au plus)
        yx = (cls == k).nonzero().float()
        if not len(yx):
            return None
        yx = yx[torch.randperm(len(yx), device=dev)[:64]]
        return torch.stack([(yx[:, 1] + 0.5) * sx, (yx[:, 0] + 0.5) * sy], 1)
    starts, lairs = marks(6), marks(7)
    # Sous un repère, le biome majoritaire autour (fenêtre 9x9)
    onehot = F.one_hot(cls.clamp(max=5), 6).permute(2, 0, 1).float() * (cls < 6).float()
    around = F.avg_pool2d(F.pad(onehot[None], (4, 4, 4, 4), mode="circular"), 9, stride=1)[0].argmax(0)
    cls = torch.where(cls < 6, cls, around)
    biome = F.interpolate(cls[None, None].float(), size=(C.WH, C.WW), mode="nearest").long().view(-1)
    return biome, starts, lairs


def map_climate(world, biome):
    """Altitude et température déduites des biomes dessinés, ramenées à un rang uniforme 0..1 comme le bruit de la genèse :
    les seuils des scénarios (froid de l'ère glaciaire, neige d'hiver, sommets enneigés) gardent le même sens."""
    rank = lambda g: torch.argsort(torch.argsort(g)).float() / g.numel()
    blur = lambda t, r: F.avg_pool2d(F.pad(t.view(1, 1, C.WH, C.WW), (r, r, r, r), mode="circular"), 2 * r + 1, stride=1).view(-1)
    base = torch.tensor(MAP_TEMP, device=world.dev)[biome]               # froid en toundra et en montagne, chaud au désert
    temp = rank(blur(base, 6) + 0.08 * world._noise(C.BIOME_CELL, 0.35))
    alt = rank(blur((biome == MONTAGNE).float(), 3) + 0.15 * world._noise(C.BIOME_CELL, 0.35))
    return alt, temp
