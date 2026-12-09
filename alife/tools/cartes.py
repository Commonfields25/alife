"""Générateur des cartes du dossier maps/ (taille medium, 1152x576) :
    python -m alife.tools.cartes              toutes les cartes
    python -m alife.tools.cartes archipel     une seule (continent, archipel, caldeira, deltas) ; graine en option après le nom
(outil de conception, lancé à la main : il demande scipy ; le jeu, lui, ne lit que les PNG produites)

Méthode de Minecraft (« multi-noise » et splines) :
- bruits fractals (Perlin en octaves, raccordés sur le tore, déformés) : continentalité, érosion, crêtes et vallées
  (« weirdness » replié en PV = 1 - |3|W| - 2|), humidité, température ;
- altitude = splines (interpolations par morceaux) : continentalité -> niveau de base, érosion -> amplitude du relief,
  PV -> crêtes ou vallées ; rivières là où W passe par zéro (fonds de vallée du bruit), jusqu'à la mer ;
- biomes par table (température x humidité x altitude) : l'humidité ne saute aucun palier (désert, prairie, forêt) ;
- chaque carte n'ajoute que des biais doux et déformés par le bruit (océan aux bords, froid au nord...) ou des
  reliefs propres à son thème (anneau de la caldeira, vallées des deltas, volcans et atolls de l'archipel).
Chaque carte sort aussi en <nom>_debug.png : cercles blancs sur les départs, rouges sur les repaires (ignorée par le jeu)."""

import sys

import numpy as np
from scipy import ndimage

from ..config import MAP_COLORS, MAP_SIZE, PRAIRIE, FORET, DESERT, TOUNDRA, LAC, MONTAGNE
from ..sim.carte import MAPS_DIR, write_png

SEEDS = dict(continent=6, archipel=11, caldeira=3, deltas=5)
disk = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r


def make_noise(rng, W, H):
    Y, X = np.mgrid[0:H, 0:W].astype(np.float64)

    def fbm(period, octaves, warp=None):
        """fBm de Perlin raccordé sur le tore (périodes entières), ramené à -1..1."""
        u0, v0 = X / W, Y / H
        if warp is not None:
            u0, v0 = u0 + warp[0], v0 + warp[1]
        out, amp = 0.0, 1.0
        for k in range(octaves):
            px, py = period * 2 ** k, max(1, period * 2 ** k // 2)
            perm, ang = rng.permutation(256), rng.random(256) * 2 * np.pi
            u, v = u0 * px, v0 * py
            xi, yi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
            xf, yf = u - xi, v - yi
            fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)

            def corner(dx, dy):
                a = ang[perm[(perm[(xi + dx) % px % 256] + (yi + dy) % py) % 256]]
                return np.cos(a) * (xf - dx) + np.sin(a) * (yf - dy)
            fu, fv = fade(xf), fade(yf)
            top = corner(0, 0) + fu * (corner(1, 0) - corner(0, 0))
            bot = corner(0, 1) + fu * (corner(1, 1) - corner(0, 1))
            out, amp = out + amp * (top + fv * (bot - top)), amp * 0.5
        return np.clip(out / np.quantile(np.abs(out), 0.995), -1, 1)
    return X, Y, fbm


def splines(C, E, PV):
    """Altitude (0 = niveau de la mer) et amplitude du relief, à partir des trois bruits de forme."""
    base = np.interp(C, [-1, -0.4, -0.15, -0.02, 0.06, 0.35, 1], [-0.6, -0.35, -0.12, -0.01, 0.03, 0.12, 0.22])
    inland = np.interp(C, [-0.05, 0.15, 0.6], [0, 0.6, 1])
    amp = np.interp(E, [-1, -0.45, -0.1, 0.3, 1], [1.0, 0.7, 0.3, 0.1, 0.04])           # faible érosion : montagnes
    shape = np.interp(PV, [-1, -0.8, -0.3, 0.2, 0.6, 1], [-0.18, -0.12, -0.02, 0.1, 0.45, 0.85])
    return base + inland * amp * shape, amp


def angle_gap(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def generate(kind, seed):
    W, H = MAP_SIZE
    rng = np.random.default_rng(seed)
    X, Y, fbm = make_noise(rng, W, H)
    warp = (0.06 * fbm(4, 4), 0.06 * fbm(4, 4))                    # déformation commune : rien n'est rond ni droit
    u, v = X / W + warp[0], Y / H + warp[1]
    C = fbm(4, 7, warp)                                             # continentalité
    E = fbm(6, 5, warp)                                             # érosion
    Wd = fbm(8, 5, warp)                                            # « weirdness » : crêtes et vallées
    PV = 1 - np.abs(3 * np.abs(Wd) - 2)                             # -1 fond de vallée .. 1 sommet de crête
    Hm = fbm(4, 6, warp)                                            # humidité
    T = fbm(3, 5, warp)                                             # température
    river_noise = fbm(12, 3)
    r = np.hypot(u * W - W / 2, v * H - H / 2)                      # distance au centre, en pixels (coordonnées déformées)
    th = np.arctan2(v * H - H / 2, u * W - W / 2)
    dry, extra_water, start_ok, widen_paths = 0.0, np.zeros((H, W), bool), None, True

    if kind == "continent":         # océan vers les bords (plus large à l'est : archipel), froid au nord, chaud au sud
        edge = np.hypot((u - 0.46) / 0.5, (v - 0.5) / 0.5)
        C = C + 0.55 - 1.1 * np.clip(edge - 0.45, 0, None) ** 1.3
        T = 0.45 * T + 1.3 * (v - 0.5)
        dry = 0.45 * np.clip((v - 0.55) / 0.45, 0, 1) * (0.6 + 0.4 * np.clip(u, 0, 1))  # sud et sud-est : déserts plus grands
        z, amp = splines(C, E, PV)
    elif kind == "archipel":        # bruit de continentalité plus fin et abaissé : un semis d'îles, une grande au centre
        Ci = fbm(10, 6, warp) + 0.8 * np.exp(-(r / 140) ** 2)
        T = 0.4 * T + 1.5 * (v - 0.5)
        dry = 0.5 * np.clip((v - 0.62) / 0.3, 0, 1)
        best = None
        for off in np.linspace(-0.7, 0.2, 19):                     # niveau de la mer choisi pour 15 à 20 îles
            zz, _ = splines(Ci + off, E, PV)
            lab, n = ndimage.label(zz >= 0)
            sizes = np.bincount(lab.ravel())[1:]
            count = int((sizes >= 60).sum())
            if best is None or abs(count - 18) < abs(best[1] - 18):
                best = (off, count)
        C = Ci + best[0]
        z, amp = splines(C, E, PV)
        lab, n = ndimage.label(z >= 0)
        sizes = np.bincount(lab.ravel())
        z[(lab > 0) & (sizes[lab] < 60)] = -0.01                    # poussière d'îlots : noyée
        lab, n = ndimage.label(z >= 0)
        isles = []
        for k in range(1, n + 1):
            ys, xs = np.nonzero(lab == k)
            isles.append((k, xs.mean(), ys.mean(), np.sqrt(len(xs) / np.pi)))
        central = lab[H // 2, W // 2]
        mids = sorted((i for i in isles if 0.3 < i[2] / H < 0.68 and i[0] != central and i[3] > 8), key=lambda i: -i[3])
        for k, cx, cy, rad in mids[:4]:                             # îles volcaniques : un cône au centre
            d = np.hypot(X - cx, Y - cy)
            z = np.where(lab == k, z + 0.55 * np.clip(1 - d / (1.1 * rad), 0, None) ** 1.4, z)
        for k, cx, cy, rad in isles:                                # atolls au sud : lagon au cœur de l'île
            if cy / H > 0.72 and rad > 6:
                d = np.hypot(X - cx, Y - cy)
                z = np.where((lab == k) & (d < 0.45 * rad * (1 + 0.3 * river_noise)), -0.02, z)
                Hm = np.where(lab == k, Hm - 0.6, Hm)
    elif kind == "caldeira":        # continent massif ; au centre un cratère fertile dans un anneau de montagnes à 3 canyons
        edge = np.hypot((u - 0.5) / 0.5, (v - 0.5) / 0.5)
        C = 0.4 * C + 0.75 - 2.5 * np.clip(edge - 0.78, 0, None)
        T = 0.35 * T + 1.8 * (v - 0.5)
        Hm = Hm - 0.3                                               # dehors : terres arides
        z, amp = splines(C, E, PV)
        R, w = 165.0, 15 + 7 * fbm(24, 3)
        ring = np.abs(r - R) < w
        crater = r < R - w
        z = np.where(ring, np.maximum(z, 0.42 + 0.3 * np.abs(fbm(20, 4))), z)                  # anneau escarpé
        z = np.where(crater, 0.02 + 0.05 * (r / R) ** 2 + 0.015 * river_noise, z)             # fond plat du cratère
        z = np.where(crater & (r < 0.22 * R * (1 + 0.35 * fbm(10, 3))), -0.01, z)              # grand lac central
        th0 = rng.random() * 2 * np.pi
        for k in range(3):                                          # trois canyons étroits et sinueux
            gap = angle_gap(th + 0.12 * fbm(16, 3), th0 + k * 2 * np.pi / 3) * r
            z = np.where((np.abs(r - R) < w + 8) & (gap < 2.6), 0.03, z)
        T = np.where(crater, 0.05 + 0.12 * fbm(6, 3), T)            # climat doux, abrité
        Hm = np.where(crater, Hm + 0.75, Hm)
        start_ok = r > R + w + 30                                   # départs dispersés à l'extérieur
        widen_paths = False                                         # les canyons restent étroits
    elif kind == "deltas":          # climat froid, hautes montagnes ; 3 grandes vallées en deltas vers une mer intérieure
        edge = np.hypot((u - 0.5) / 0.5, (v - 0.5) / 0.5)
        C = 0.4 * C + 0.65 - 2.5 * np.clip(edge - 0.82, 0, None) - 1.6 * np.exp(-(r / 115) ** 2)
        T = 0.4 * T + 0.6 * (v - 0.5) - 0.6
        E = E - 0.35                                                # moins d'érosion : plus de montagnes
        z, amp = splines(C, E, PV)
        th0, valley, warm = rng.random() * 2 * np.pi, np.zeros((H, W), bool), np.zeros((H, W))
        for k in range(3):
            gap = angle_gap(th + 0.22 * fbm(5, 3), th0 + k * 2 * np.pi / 3) * r
            width = 12 + 70 * np.clip(1 - (r - 105) / 320, 0, 1) ** 1.5   # étroite en amont, très large à l'embouchure
            near = np.clip(1 - gap / width, 0, 1) * (r > 70) * (r < 430)
            valley |= near > 0
            warm = np.maximum(warm, near)
            z = np.where(near > 0, np.minimum(z, 0.01 + 0.09 * (1 - near) ** 2), z)            # vallée profonde
            mouth = np.clip(1 - (r - 105) / 140, 0, 1)
            extra_water |= (near > 0) & (gap < 1.4 + 1.6 * mouth) & (z >= 0)                    # le fleuve
            extra_water |= (near > 0) & (r < 210) & (np.abs(fbm(30, 3)) < 0.035) & (z >= 0)     # bras du delta
        T = T + 0.75 * warm                                         # vallées abritées, plus douces
        Hm = Hm + 0.7 * warm
    else:
        raise ValueError("carte inconnue : %s" % kind)
    T = T - 1.6 * np.clip(z, 0, None)                               # plus froid en altitude

    # Rivières et lacs : fonds de vallée du bruit (|W| ~ 0), à l'intérieur, sous les hauts sommets
    river_w = 0.035 * np.interp(C, [0, 0.4], [1.4, 0.8])
    river = (np.abs(Wd) < river_w) & (z > -0.005) & (z < 0.3) & (C > -0.05)
    flat = (np.abs(Wd) < 0.11) & (E > 0.25) & (z > 0) & (z < 0.12) & (river_noise > 0.35)
    ocean = z < 0
    fresh = river | flat | extra_water
    water = ocean | fresh

    # Biomes : température x humidité x altitude
    Hm = Hm + 0.35 * np.clip(ndimage.uniform_filter(fresh.astype(float), 25, mode="wrap") * 5, 0, 1)   # bords d'eau
    m = np.full((H, W), PRAIRIE)
    m[Hm > 0.12] = FORET
    sand = np.minimum(-0.12 + dry, 0.02)                                               # le désert ne touche jamais la forêt
    m[(Hm < sand) & (T > 0.15)] = DESERT
    m[(Hm < sand) & (T > 0.15) & (Hm > sand - 0.1)] = PRAIRIE                          # lisière : prairie sèche
    m[z > 0.3] = MONTAGNE
    m[(PV > 0.75) & (amp > 0.2) & (z > 0.12)] = MONTAGNE                               # arêtes rocheuses, affleurements
    m[(T < -0.55) | ((z > 0.4) & (T < -0.2))] = TOUNDRA                                # grand nord, neiges des sommets
    if kind != "continent":         # roche visible même dans le froid : seuls les plus hauts sommets restent enneigés
        m[((z > 0.3) | ((PV > 0.75) & (amp > 0.2) & (z > 0.12))) & (z < 0.55)] = MONTAGNE
    m[water] = LAC

    # Goulets : un isthme ou un passage (entre roche et eau) plus étroit que ~6 cases est élargi d'environ 2 cases
    land = ~ocean
    thin = land & ~ndimage.binary_opening(land, disk(3))
    grow = ocean & ndimage.binary_dilation(thin, disk(2))
    _, (iy, ix) = ndimage.distance_transform_edt(~land, return_indices=True)            # la terre gagnée prend le biome voisin
    m[grow] = m[iy[grow], ix[grow]]
    ocean &= ~grow
    if widen_paths:
        walk = (m != LAC) & (m != MONTAGNE)
        pinch = walk & ~ndimage.binary_opening(walk, disk(3))
        cut = (m == MONTAGNE) & ndimage.binary_dilation(pinch, disk(2))                 # passages autour des montagnes
        if kind == "continent":
            m[cut] = PRAIRIE
        else:                                                                           # la roche ôtée prend le biome voisin
            _, (iy, ix) = ndimage.distance_transform_edt(~walk, return_indices=True)
            m[cut] = m[iy[cut], ix[cut]]

    # Plages : 1 à 2 cases de sable sur une partie des côtes basses, tempérées ou chaudes
    shore = ~ocean & ndimage.binary_dilation(ocean, disk(2)) & (z < 0.04) & (T > -0.15)
    m[shore & np.isin(m, (PRAIRIE, FORET)) & (fbm(16, 3) > 0.1)] = DESERT

    if kind == "archipel":          # ponts terrestres très étroits (2 cases) entre quelques îles voisines : migrations rares
        lab, n = ndimage.label(~ocean)
        links = []
        for a in range(1, n + 1):
            dist, (iy, ix) = ndimage.distance_transform_edt(lab != a, return_indices=True)
            for b in range(a + 1, n + 1):
                k = np.argmin(np.where(lab == b, dist, np.inf))
                links.append((dist.flat[k], divmod(int(k), W), (iy.flat[k], ix.flat[k])))
        for d, (y1, x1), (y0, x0) in sorted(links)[:5]:
            if d > 90:
                break
            t = np.linspace(0, 1, int(d * 3) + 2)
            wob = 4 * np.sin(t * np.pi) * np.sin(t * 9 + x0)        # léger zigzag, pas une règle
            nx, ny = -(y1 - y0) / max(d, 1), (x1 - x0) / max(d, 1)
            px = np.round(x0 + t * (x1 - x0) + wob * nx).astype(int) % W
            py = np.round(y0 + t * (y1 - y0) + wob * ny).astype(int) % H
            bridge = np.zeros((H, W), bool)
            bridge[py, px] = True
            bridge = ndimage.binary_dilation(bridge, np.ones((2, 2), bool)) & ocean
            m[bridge] = np.where(T[bridge] < -0.4, TOUNDRA, np.where(T[bridge] > 0.3, DESERT, PRAIRIE))
            ocean &= ~bridge
    return m, dict(T=T, z=z, river=fresh, ocean=ocean, X=X, Y=Y, start_ok=start_ok)


def place_marks(m, f, scatter=False):
    """Repères dans l'image : 3 départs (dans une même vallée tempérée et fertile, ou dispersés), 4 repaires de prédateurs."""
    W, H = MAP_SIZE
    X, Y, T = f["X"], f["Y"], f["T"]
    rgb = np.array(MAP_COLORS, np.uint8)[m]
    low = max(0.1, float(np.quantile(f["z"][~f["ocean"]], 0.4)))                    # « bas » : relatif aux terres de la carte
    good = np.isin(m, (PRAIRIE, FORET)) & (np.abs(T) < 0.3) & (f["z"] < low)
    if f["start_ok"] is not None:
        good &= f["start_ok"]
    lands, _ = ndimage.label(~f["ocean"], structure=np.ones((3, 3)))        # les rivières ne coupent pas une terre
    home = lands == np.bincount(lands[good], minlength=lands.max() + 1)[1:].argmax() + 1   # la terre la plus accueillante

    def square(kinds, where):           # centre d'un carré 11x11 de ces biomes
        return ndimage.minimum_filter((np.isin(m, kinds) & where).astype(np.uint8), 11, mode="wrap") > 0

    def mark(ok, n, color, spread, group=None):
        """n repères 3x3 aux meilleurs endroits, espacés d'au moins spread pixels (et à moins de group du premier)."""
        done = []
        for _ in range(n):
            allowed = np.ones((H, W), bool)
            for i, (x, y) in enumerate(done):
                d = np.hypot((X - x + W // 2) % W - W // 2, (Y - y + H // 2) % H - H // 2)
                allowed &= d > spread
                if group and i == 0:
                    allowed &= d < group
            score = np.where(allowed, ok, -np.inf)
            k = int(np.argmax(score))
            if not np.isfinite(score.flat[k]) or score.flat[k] < 0:                   # plus de place valable : on s'arrête
                break
            y, x = divmod(k, W)
            done.append((x, y))
            rgb[y - 1:y + 2, x - 1:x + 2] = color
        return done
    fertile = ndimage.uniform_filter(good.astype(float), 101, mode="wrap") \
        + 1.5 * ndimage.uniform_filter(f["river"].astype(float), 41, mode="wrap")                 # vaste d'abord, arrosée ensuite
    where = good if scatter else good & home
    starts = mark(np.where(square((PRAIRIE, FORET), where), fertile, -1), 3, MAP_COLORS[6],
                  *((130,) if scatter else (35, 90)))
    lairs = []
    for b in (TOUNDRA, DESERT if (m == DESERT).mean() > 0.02 else MONTAGNE):         # repaires : froid, et chaleur ou hauteurs
        spot = square((b,), ~f["ocean"] if f["start_ok"] is None else f["start_ok"])
        lairs += mark(np.where(spot, ndimage.uniform_filter((m == b).astype(float), 41, mode="wrap"), -1), 2,
                      MAP_COLORS[7], 150)
    return rgb, starts, lairs


def debug_image(rgb, starts, lairs):
    """Copie de contrôle : cercle et croix bien visibles sur chaque repère (blanc : départ, rouge : repaire)."""
    W, H = MAP_SIZE
    out = rgb.copy()
    Y, X = np.mgrid[0:H, 0:W]
    for pts, color in ((starts, (255, 255, 255)), (lairs, (255, 40, 40))):
        for x, y in pts:
            dx, dy = (X - x + W // 2) % W - W // 2, (Y - y + H // 2) % H - H // 2
            r = np.hypot(dx, dy)
            out[(np.abs(r - 12) < 2.2) | ((np.minimum(abs(dx), abs(dy)) < 1) & (r < 18) & (r > 4))] = (0, 0, 0)   # contour
            out[(np.abs(r - 12) < 1.2) | ((np.minimum(abs(dx), abs(dy)) < 0.5) & (r < 17) & (r > 5))] = color
    return out


def build(kind, seed=None):
    m, f = generate(kind, SEEDS[kind] if seed is None else seed)
    rgb, starts, lairs = place_marks(m, f, scatter=kind == "caldeira")
    MAPS_DIR.mkdir(exist_ok=True)
    write_png(str(MAPS_DIR / (kind + ".png")), rgb)
    write_png(str(MAPS_DIR / (kind + "_debug.png")), debug_image(rgb, starts, lairs))
    names = ("prairie", "forêt", "désert", "toundra", "eau", "montagne")
    print("%s : " % kind + ", ".join("%s %d %%" % (n, 100 * (m == k).mean()) for k, n in enumerate(names))
          + " ; îles %d" % ndimage.label(~f["ocean"])[1] + " ; départs %s ; repaires %s" % (starts, lairs), flush=True)


if __name__ == "__main__":
    kinds = sys.argv[1:2] or list(SEEDS)
    for kind in kinds:
        build(kind, int(sys.argv[2]) if len(sys.argv) > 2 else None)
