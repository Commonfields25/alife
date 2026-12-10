"""Pixel art : sprites des créatures et des plantes, et leurs banques préparées sur le GPU."""

import math

import torch
import torch.nn.functional as F

from .config import *  # noqa: F401,F403

# ───────────────────────────── Pixel art ─────────────────────────────
# Créatures en vue 3/4 (mammifères 12x10, dinosaures 16x14) : trois vues (face, dos, profil droit ; le profil est retourné
# pour aller à gauche) et deux poses de marche (la 2e remplace les dernières lignes de la 1re).
# . transparent | 1 couleur génétique | 2 ombre | 3 contour sombre | 4 reflet | 5 blanc | 6 noir | 7 rose
SPRITES = {
    "herbivore": {
        "face": (("...3....3...",
                  "..373..373..",
                  "..373..373..",
                  "..31333313..",
                  ".3144111113.",
                  ".3165111563.",
                  ".3111771113.",
                  "..32111123..",
                  "..32211223..",
                  "...33..33..."),
                 ("..32211223..",
                  "..33....33..")),
        "dos": (("...3....3...",
                 "..313..313..",
                 "..313..313..",
                 "..31333313..",
                 ".3144111113.",
                 ".3141111123.",
                 ".3111111223.",
                 "..32155223..",
                 "..32255223..",
                 "...33..33..."),
                ("..32255223..",
                 "..33....33..")),
        "profil": ((".......33...",
                    "......3173..",
                    "......3173..",
                    "..33333113..",
                    ".3441111413.",
                    "53411111653.",
                    "53111111173.",
                    ".3221111123.",
                    "..32222233..",
                    "..33..33...."),
                   ("..32222233..",
                    ".33....33...")),
    },
    "carnivore": {
        "face": ((".33......33.",
                  ".313....313.",
                  ".3113333113.",
                  ".3141111113.",
                  ".3365115633.",
                  ".3115555113.",
                  "..31566513..",
                  "..32575723..",
                  "..32211223..",
                  "..33....33.."),
                 ("..32211223..",
                  "...33..33...")),
        "dos": ((".33......33.",
                 ".313....313.",
                 ".3113333113.",
                 ".3141111113.",
                 ".3141111123.",
                 ".3111111223.",
                 "..31144223..",
                 "..32145223..",
                 "..32255223..",
                 "..33.55.33.."),
                ("..32255223..",
                 "...3355.33..")),
        "profil": (("........3.3.",
                    ".33....31313",
                    "3443...31113",
                    "311433311653",
                    ".31141111113",
                    "..3111111556",
                    "..3211112573",
                    "..322222233.",
                    "..323..323..",
                    "..33...33..."),
                   ("..332..332..",
                    "...33...33..")),
    },    "dinosaure": {
        "face": (("....33333333....",
                  "...3144111113...",
                  "...3111111113...",
                  "..316511115613..",
                  "..311111111113..",
                  "..313555555313..",
                  "..313777777313..",
                  "...3355555533...",
                  ".35311441111353.",
                  "...3114411113...",
                  "...3211111123...",
                  "...3221111223...",
                  "...3233..3323...",
                  "..33533..33533.."),
                 ("..3233....3323..",
                  ".33533....33533.")),
        "dos": (("....33333333....",
                 "...3144111113...",
                 "...3141111123...",
                 "..311131131223..",
                 "..311111111223..",
                 "..311131131223..",
                 "...3111111223...",
                 "..331113311233..",
                 "...3111111223...",
                 "...3211441223...",
                 "...3221441223...",
                 "...3233143323...",
                 "..33533143533...",
                 ".......33......."),
                ("..3233.14.3323..",
                 ".33533.33.33533.")),
        "profil": (("..........33333.",
                    ".........3441113",
                    ".........3165113",
                    ".........3111113",
                    "........31115553",
                    "33.....31112333.",
                    "3133..3111123...",
                    ".31133111112353.",
                    "..3111411111233.",
                    "...31144111123..",
                    "....3221112223..",
                    ".....32233223...",
                    ".....323..323...",
                    "....3353.3353..."),
                   ("....323....323..",
                    "...3353...3353..")),
    },
}
VIEWS = ("face", "dos", "profil")
# Contour (3) presque noir : silhouettes nettes sur le décor sombre
SHADE_MUL = (0.0, 1.0, 0.68, 0.10, 0.70, 0.0, 0.0, 0.0)
SHADE_ADD = ((0, 0, 0), (0, 0, 0), (0, 0, 0), (8, 7, 12), (85, 85, 85), (250, 250, 245), (20, 16, 24), (245, 140, 160))

# Végétaux, trois stades de croissance chacun (selon la nourriture locale).
# 1 vert sombre | 2 vert moyen | 3 vert clair | 4 fleur/fruit (couleur propre au plant) | 5 bois | 6 reflet | 7 neige | 8 bois sombre
E7, E9 = ".......", "........."
PLANTS_SMALL = {           # 7x6
    "herbe": ((E7, E7, E7, "...3...", "..2.2..", "..121.."),
              (E7, E7, ".3...3.", "..3.2..", ".2.32.2", "..2121."),
              ("3.....6", ".3.6.3.", ".23.32.", "..2323.", ".212.21", "..1211.")),
    "fleur": ((E7, E7, E7, "...3...", "..32...", "...2..."),
              (E7, "...4...", "..444..", "...2...", "..32...", "...23.."),
              ("..444..", ".44644.", "..444..", "...2...", ".3.2.3.", "..323..")),
    "buisson": ((E7, E7, E7, "..23...", "..122..", "...5..."),
                (E7, "..23...", ".2336..", ".12332.", "..121..", "...5..."),
                ("..233..", ".23336.", "2343332", "1233432", ".12221.", "..5.5..")),
    "cactus": ((E7, E7, E7, "...3...", "...23..", "...23.."),
               (E7, "...23..", "2..23..", "22223..", "...23..", "...23.."),
               ("...4...", "2..23..", "2..23.2", "22223.2", "...2322", "...23..")),
}
PLANTS_TALL = {            # 9x12
    "arbre": ((E9, E9, E9, E9, E9, E9, E9, E9, "....3....", "...232...", "...121...", "....5...."),
              (E9, E9, E9, "...232...", "..23362..", ".2333332.", ".1233321.", "..12221..", "....5....", "....5....", "....5....", "...158..."),
              ("..23332..", ".2333632.", "233363332", "233333332", "123343321", "123333221", ".1223221.", "..12521..",
               "...558...", "...558...", "...558...", "..15581..")),
    "sapin": ((E9, E9, E9, E9, E9, E9, E9, E9, "....3....", "...232...", "..12321..", "....5...."),
              (E9, E9, E9, E9, E9, "....7....", "...323...", "..72327..", "...232...", ".1232321.", "....5....", "....8...."),
              ("....7....", "...323...", "..72327..", "...232...", "..23232..", ".7232327.", "..12321..", ".1232321.",
               "723232327", ".1122211.", "....5....", "....8....")),
}
PLANT_PAL = ((0, 0, 0), (12, 40, 24), (28, 72, 36), (62, 112, 54), (0, 0, 0), (84, 60, 38), (112, 150, 78),
             (196, 210, 228), (46, 32, 22))
PLANT_ACCENTS = ((214, 184, 72), (196, 110, 150), (210, 212, 200), (178, 52, 56), (140, 104, 196))
PLANT_STAGES = (0.15, 0.40, 0.70)      # nourriture locale -> pousse / plant / plant épanoui
#              herbe fleur buisson cactus arbre sapin      (proportions par biome)
PLANT_MIX = ((0.50, 0.35, 0.12, 0.00, 0.03, 0.00),        # Prairie
             (0.15, 0.05, 0.25, 0.00, 0.55, 0.00),        # Forêt
             (0.25, 0.00, 0.00, 0.75, 0.00, 0.00),        # Désert
             (0.45, 0.00, 0.05, 0.00, 0.00, 0.50),        # Toundra
             (1.00, 0.00, 0.00, 0.00, 0.00, 0.00),        # Eau (rien n'y pousse)
             (0.55, 0.00, 0.10, 0.00, 0.00, 0.35))        # Montagne

SPRITES["omnivore"] = {     # sanglier : apparaît quand le gène de régime passe entre herbivore et carnivore
    "face": (("............",
              "..33....33..",
              ".3113333113.",
              ".3144111113.",
              ".3165115613.",
              ".3111331113.",
              "..31377313..",
              "..35211253..",
              "..32211223..",
              "..33....33.."),
             ("..32211223..",
              "...33..33...")),
    "dos": (("............",
             "..33....33..",
             ".3113333113.",
             ".3144111113.",
             ".3141111123.",
             ".3111111223.",
             "..31111223..",
             "..32132223..",
             "..32211223..",
             "..33....33.."),
            ("..32211223..",
             "...33..33...")),
    "profil": (("............",
                ".......3.3..",
                "..33333313..",
                ".3144111113.",
                "33111111653.",
                ".31111111773",
                ".32111111253",
                ".3222222233.",
                "..323..323..",
                "..33...33..."),
               ("..332..332..",
                "...33...33..")),
}
# Volant, vu de dessus (le même pour les trois vues) : ailes levées, puis ailes basses (la 2e pose remplace tout le motif)
_WINGS = (("3..........3",
           "33........33",
           "313......313",
           "3113.33.3113",
           ".3113113113.",
           "..31611613..",
           "...311113...",
           "...321123...",
           "....3223....",
           "....3..3...."),
          ("............",
           ".....33.....",
           "....3113....",
           "...314413...",
           "..31611613..",
           "311311113113",
           "311111111113",
           ".3321111233.",
           "...321123...",
           "....3333...."))
SPRITES["volant"] = {v: _WINGS for v in ("face", "dos", "profil")}
EGG = ("..333..",              # œuf de dinosaure : coquille blanche, taches de la couleur du parent
       ".35553.",
       "3551553",
       "3515553",
       "3555153",
       ".35553.",
       "..333..")


def _grid(rows):
    return [[0 if ch == "." else int(ch) for ch in row] for row in rows]


def _poses(kind):
    """[vue, pose, h, w] : la 2e pose remplace les dernières lignes de la 1re."""
    return [[_grid(a), _grid(a[:-len(b)] + b)] for a, b in (SPRITES[kind][v] for v in VIEWS)]


# Traces de mort : le même corps couché pour toutes les causes (tête vers la direction notée), puis le même squelette.
# 1 dos, 2 ventre (plus clair), 3 pattes (plus sombre), 4 tête, 5 œil ; 6 os. Largeurs et hauteurs impaires : centre entier.
GORE_BODY = (".......44..",
             ".1111114444",
             "11111114454",
             "11111112444",
             "1222222244.",
             ".3322..33..",
             ".3.....3...")
GORE_SKEL = ("...........",
             ".6.6.6..666",
             ".6.6.6..6.6",
             "66666666666",
             ".6.6.6..66.",
             ".6.6.6.....",
             "...........")
GORE_SKEL_OLD = ("...........",
                 ".6...6..666",
                 ".6...6..6.6",
                 "66.6666.666",
                 "...6.6..66.",
                 ".6...6.....",
                 "...........")
GORE_SHELL = (".11", "111", "11.", "111", ".11")       # moitié gauche de la coquille ; la droite est son miroir
GORE_LAYERS = 6                                       # 0 sol, 1 contours, 2 corps, 3 détails, 4 voiles (glace, flammes), 5 particules


def _gore_table():
    """Gabarits des traces de mort, en pixels (x1) dans le repère de la mort : u le long de la direction, v en travers.
    Une ligne : cause, couche, u, v, couleur de début, couleur de fin (interpolées sur la durée de la ligne), opacité,
    âge de début et de fin (fractions de GORE_STEPS), délai (pas), probabilité d'être là, repère fixe (1 : la ligne n'est
    pas tournée, v négatif = vers le haut de l'écran : fumée, flammes, bulles)."""
    T, rows = GORE_T, []
    dark, blood, old_blood, bone, old_bone = (22, 18, 18), (150, 16, 22), (62, 30, 26), (226, 218, 196), (170, 162, 140)
    live = (156, 130, 102)                                           # pelage du corps à l'instant de la mort : le même partout

    def put(kind, layer, u, v, c0, c1=None, a=1.0, t0=0.0, t1=1.0, delay=0.0, p=1.0, fixed=0):
        rows.append([kind, layer, u, v, *c0, *(c1 or c0), a, t0, t1, delay, p, fixed])

    def mul(c, f):
        return tuple(min(255, round(x * f)) for x in c)

    def fur(m):
        return {"1": m, "2": mul(m, 1.25), "3": mul(m, 0.7), "4": mul(m, 1.1), "5": dark, "6": m}

    def scale(grid, su, sv):
        """Rétrécit ou gonfle une grille autour de son centre (plus proche voisin)."""
        h, w = len(grid), len(grid[0])
        pick = lambda x, y: grid[y][x] if 0 <= x < w and 0 <= y < h else "."
        return ["".join(pick(round((x - w // 2) / su) + w // 2, round((y - h // 2) / sv) + h // 2) for x in range(w)) for y in range(h)]

    def cells(grid):
        return {(x - len(grid[0]) // 2, y - len(grid) // 2): ch for y, row in enumerate(grid) for x, ch in enumerate(row) if ch != "."}

    def grow(pts, n=1):
        for _ in range(n):
            pts = pts | {(u + du, v + dv) for u, v in pts for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        return pts

    def sprite(kind, grid, pal, t0, t1, pal1=None, edge=dark, a=1.0, du=0, dv=0, s=(1, 1)):
        """Pose une grille et son contour sombre d'un pixel (toute case vide voisine d'une case pleine)."""
        full = cells(scale(grid, *s))
        for (u, v), ch in full.items():
            put(kind, 2, u + du, v + dv, pal[ch], (pal1 or pal)[ch], a, t0, t1)
        for u, v in (grow(set(full)) - set(full)) if edge else ():
            put(kind, 1, u + du, v + dv, edge, None, a, t0, t1)

    def disc(r):
        n = math.ceil(r)
        return {(u, v) for u in range(-n, n + 1) for v in range(-n, n + 1) if u * u + v * v <= r * r + 0.3}

    def blob(kind, layer, u, v, r, c0, c1=None, a=1.0, t0=0.0, t1=1.0, fixed=0):
        """Tache pleine : r = 1 fait une croix de 5 pixels, 1,5 un carré de 9, 2 un disque de 13."""
        for du, dv in disc(r):
            put(kind, layer, u + du, v + dv, c0, c1, a, t0, t1, fixed=fixed)

    def ring(kind, r, c, a, t0, t1):
        for u, v in grow(disc(r)) - disc(r):
            put(kind, 0, u, round(0.7 * v), c, None, a, t0, t1)

    def rise(kind, u, v, radii, c, a, t0, t1, step=-3):
        """Particule qui monte à l'écran par paliers (fumée, bulle), un rayon par palier."""
        dt = (t1 - t0) / len(radii)
        for n, r in enumerate(radii):
            blob(kind, 5, u, v + step * n, r, c, None, a * (1 - 0.25 * n), t0 + n * dt, t0 + (n + 1) * dt, fixed=1)

    def corpse(kind, cols, scales=(), edges=(), alphas=()):
        """Le corps, étape par étape : cols[n] est sa teinte au début de l'étape n, et il glisse vers cols[n + 1]."""
        for n in range(len(cols) - 1):
            sprite(kind, GORE_BODY, fur(cols[n]), T[n], T[n + 1], fur(cols[n + 1]), edges[n] if n < len(edges) else dark,
                   alphas[n] if n < len(alphas) else 1.0, s=scales[n] if n < len(scales) else (1, 1))

    def bones(kind, c=bone, c_old=old_bone):
        sprite(kind, GORE_SKEL, fur(c), T[4], T[5], fur(mul(c, 0.9)))
        sprite(kind, GORE_SKEL_OLD, fur(c_old), T[5], 1.0, fur(mul(c_old, 0.85)))    # étape finale : disloqué, à demi enfoui

    def ribs(kind, t0, t1, us=(-3, -1, 1)):
        for u in us:
            for v in (-1, 0):
                put(kind, 3, u, v, bone, old_bone, 0.85, t0, t1)

    # Prédation : morsure et giclée dans le sens de l'élan du prédateur, viscères, ventre ouvert, chairs brunies, squelette
    corpse(DEATH_PRED, [live, live, (132, 78, 66), (100, 58, 50), (82, 52, 46)], [(1, 1), (1, 1), (1, 1), (0.9, 0.85)])
    blob(DEATH_PRED, 3, 0, 0, 1, (190, 22, 28), (150, 18, 24), 1.0, 0.0, T[1])
    blob(DEATH_PRED, 3, 0, 0, 1.5, (180, 20, 26), (120, 18, 22), 1.0, T[1], T[2])
    blob(DEATH_PRED, 3, 0, 0, 2, (120, 18, 22), (66, 28, 26), 1.0, T[2], T[4])
    ribs(DEATH_PRED, T[3], T[4], (-1, 1))
    blob(DEATH_PRED, 0, 7, 0, 1.5, blood, old_blood, 0.9)
    for u, v, r, n in ((9, -1, 1.5, 1), (11, 1, 1, 1), (13, 0, 1.5, 1), (10, 3, 1, 1), (15, -1, 1, 2), (17, 1, 1, 2)):
        blob(DEATH_PRED, 0, u, v, r, blood, old_blood, 0.9, T[n], T[5])
    for u in range(-10, -6):
        put(DEATH_PRED, 0, u, 0, blood, old_blood, 0.6, 0.0, T[5])               # traînée derrière le corps
    for u, v in ((7, 2), (8, 3)):
        blob(DEATH_PRED, 3, u, v, 1, (186, 96, 100), (84, 50, 44), 1.0, T[1], T[4])     # viscères
    for u, c in ((8, (120, 70, 60)), (9, (120, 70, 60)), (10, bone)):
        put(DEATH_PRED, 3, u, -4, c, mul(c, 0.7), 1.0, T[1], T[5])               # membre arraché
    blob(DEATH_PRED, 0, 8, 0, 2, old_blood, mul(old_blood, 0.8), 0.5, T[5], 1.0)         # tache sèche
    bones(DEATH_PRED)
    # Faim : rien n'est projeté ; le pelage ternit, les côtes percent la peau, le corps s'aplatit, puis le squelette
    corpse(DEATH_HUNGER, [live, (136, 122, 104), (114, 102, 88), (92, 82, 70), (82, 74, 64)], [(1, 1), (1, 1), (1, 0.8), (0.95, 0.6)])
    ribs(DEATH_HUNGER, T[1], T[4])
    bones(DEATH_HUNGER)
    # Soif : langue pendante, le sol se craquelle de proche en proche, le corps tanne et se ratatine en momie, puis les os
    corpse(DEATH_THIRST, [live, (196, 164, 112), (172, 134, 86), (132, 98, 64), (104, 80, 54)], [(1, 1), (1, 1), (0.9, 0.85), (0.8, 0.7)])
    for u in (6, 7):
        put(DEATH_THIRST, 3, u, 1, (170, 50, 60), (40, 22, 24), 1.0, 0.0, T[4])
    for a in (0.5, 1.7, 2.9, 4.1, 5.4):
        seen = set()
        for r in (7 + n / 3 for n in range(19)):                                 # pas fin : une fissure continue
            pt = (round(r * math.cos(a + 0.2 * math.sin(r))), round(0.8 * r * math.sin(a + 0.2 * math.sin(r))))
            if pt not in seen:
                seen.add(pt)
                put(DEATH_THIRST, 0, *pt, (40, 30, 24), None, 0.7, min(T[1] + (r - 7) * 0.07, T[4]))
    bones(DEATH_THIRST)
    # Froid : le givre prend autour du corps, la glace l'enrobe couche après couche jusqu'au bloc translucide, puis la
    # neige le recouvre ; le corps reste intact, figé à l'intérieur (ni pourriture ni squelette)
    corpse(DEATH_COLD, [live, (146, 148, 150), (128, 146, 166), (118, 148, 178), (120, 154, 186), (124, 158, 190), (124, 158, 190)])
    ice, rim, snow = (160, 230, 244), (70, 132, 168), (238, 246, 252)
    inside = set(cells(GORE_BODY))
    for u, v in ((-7, -3), (7, 3), (0, 5)):
        blob(DEATH_COLD, 0, u, v, 1, ice, None, 0.7, 0.0, T[1])
    for n, pad, a_out, a_in in ((1, 1, 0.55, 0.0), (2, 2, 0.6, 0.25), (3, 3, 0.7, 0.35), (4, 3, 0.7, 0.35), (5, 3, 0.7, 0.35)):
        block = grow(inside, pad)
        for u, v in block:
            if (u, v) not in inside or a_in:
                put(DEATH_COLD, 4, u, v, ice, None, a_in if (u, v) in inside else a_out, T[n], T[n + 1])
        for u, v in (grow(block) - block) if n >= 2 else ():
            put(DEATH_COLD, 4, u, v, rim, None, 0.85, T[n], T[n + 1])
        for u, v in block if n >= 4 else ():
            if v <= (-3 if n == 4 else -1):
                put(DEATH_COLD, 5, u, v, snow, None, 0.9, T[n], T[n + 1])
    for d in range(3):
        put(DEATH_COLD, 5, -6 + d, 1 - d, (255, 255, 255), None, 0.9, T[3], T[5])    # reflet sur la glace
    # Maladie : bile à la gueule, corps verdi couvert de pustules, qui gonfle puis crève (éclaboussures), squelette verdi
    corpse(DEATH_SICK, [live, (132, 150, 86), (106, 138, 72), (100, 66, 58), (80, 60, 52)], [(1, 1), (1, 1), (1.1, 1.2), (1, 0.7)])
    bile, old_bile, pus = (156, 166, 50), (76, 80, 40), (160, 60, 132)
    blob(DEATH_SICK, 0, 7, 1, 1, bile, old_bile, 0.85)
    blob(DEATH_SICK, 0, 8, 1, 1.5, bile, old_bile, 0.85, T[1])
    blob(DEATH_SICK, 0, 9, 2, 2, bile, old_bile, 0.85, T[2])
    for u, v in ((-3, -1), (0, 0), (-2, 1)):
        put(DEATH_SICK, 3, u, v, pus, None, 1.0, T[1], T[2])
        put(DEATH_SICK, 3, u + 1, v, pus, None, 1.0, T[1], T[2])
        blob(DEATH_SICK, 3, u, v, 1, pus, mul(pus, 0.7), 1.0, T[2], T[3])
    for n, (u, v) in enumerate(((-7, -4), (-1, -6), (6, -5), (-6, 5), (2, 6))):
        blob(DEATH_SICK, 0, u, v, 1, (120, 44, 54) if n % 2 else (108, 126, 56), (60, 46, 38), 0.85, T[3])
    put(DEATH_SICK, 3, 5, 0, (96, 12, 22), None, 1.0, T[1], T[4])                    # sang noir à la gueule
    bones(DEATH_SICK, (168, 180, 132), (130, 136, 108))
    # Noyade : éclaboussures, un rond dans l'eau qui s'élargit, des bulles qui remontent ; le corps blêmit, rétrécit et
    # s'assombrit en coulant, jusqu'à disparaître (pas de squelette)
    deep = (20, 38, 58)
    corpse(DEATH_DROWN, [live, (138, 146, 152), (98, 120, 140), (66, 94, 120), (44, 72, 100), (34, 60, 88)],
           [(1, 1), (1, 1), (0.85, 0.85), (0.65, 0.65), (0.45, 0.45)], [dark, dark, deep, deep, deep], [1, 1, 0.9, 0.75, 0.5])
    for u, v in ((-7, -4), (7, -4), (-7, 4), (7, 4)):
        blob(DEATH_DROWN, 0, u, v, 1, (206, 228, 242), None, 0.8, 0.0, T[1])
    for n, r, a in ((1, 8, 0.45), (2, 10, 0.3), (3, 12, 0.18)):
        ring(DEATH_DROWN, r, (176, 206, 226), a, T[n], T[n + 1])
    for u, v, t0, t1, radii in ((2, -2, T[1], T[3], (1, 1, 0)), (-3, -1, T[2], T[4], (1, 1, 0)), (4, 0, T[3], T[5], (1, 0))):
        rise(DEATH_DROWN, u, v, radii, (224, 240, 248), 0.9, t0, t1)
    blob(DEATH_DROWN, 0, 0, 0, 1.5, deep, None, 0.3, T[5], 1.0)                       # une ombre sous l'eau, puis plus rien
    # Feu : le corps s'embrase, carbonise (liseré de braise), fume, puis il reste un squelette gris au milieu des cendres
    ember, flame, core, smoke, ash = (236, 74, 30), (250, 134, 40), (255, 226, 100), (128, 124, 120), (156, 152, 146)
    corpse(DEATH_FIRE, [live, (100, 66, 46), (40, 34, 32), (34, 30, 30), (34, 30, 30)], [(1, 1), (1, 1), (1, 1), (0.9, 0.9)],
           [dark, dark, (176, 72, 22), (100, 46, 28)])
    for u, v in ((-3, -1), (1, 0), (4, -1)):
        blob(DEATH_FIRE, 4, u, v, 1, flame, None, 0.95, 0.0, T[1])
        blob(DEATH_FIRE, 4, u, v - 1, 1.5, flame, ember, 0.95, T[1], T[2])
        blob(DEATH_FIRE, 4, u, v - 2, 1, core, flame, 1.0, T[1], T[2])
        put(DEATH_FIRE, 3, u, v, ember, mul(ember, 0.5), 1.0, T[2], T[4])
        put(DEATH_FIRE, 3, u + 1, v, ember, mul(ember, 0.5), 1.0, T[2], T[3])
    rise(DEATH_FIRE, 0, -4, (1, 1), core, 0.9, 0.0, T[1], -2)
    blob(DEATH_FIRE, 4, 0, -2, 1, flame, ember, 0.9, T[2], T[3])
    rise(DEATH_FIRE, -1, -6, (1, 2), smoke, 0.55, T[2], T[3])
    rise(DEATH_FIRE, 1, -7, (2, 2), smoke, 0.45, T[3], T[4])
    for n in range(6):
        a = n * math.tau / 6 + 0.4
        blob(DEATH_FIRE, 0, round(8 * math.cos(a)), round(6 * math.sin(a)), 1, ash, None, 0.6, T[4], T[5])
        blob(DEATH_FIRE, 0, round(11 * math.cos(a + 0.3)), round(8 * math.sin(a + 0.3)), 1, ash, None, 0.35, T[5], 1.0)
    bones(DEATH_FIRE, (140, 136, 128), (108, 104, 100))
    # Vieillesse : couchée, intacte ; le pelage grisonne puis pâlit, des touffes tombent, le corps s'affaisse, squelette
    corpse(DEATH_OLD, [live, (158, 152, 144), (176, 170, 160), (134, 126, 114), (106, 98, 88)], [(1, 1), (1, 1), (1, 0.9), (0.95, 0.75)])
    for u, v in ((-4, -5), (2, 5)):
        blob(DEATH_OLD, 0, u, v, 1, (206, 202, 194), None, 0.8, T[2], T[4])
    ribs(DEATH_OLD, T[3], T[4], (-3, 1))
    bones(DEATH_OLD)
    # Météore : la silhouette dans l'éclair, puis vaporisée ; cratère aux braises rouges, suie projetée vers l'extérieur,
    # la fumée monte seule, et il ne reste qu'une marque de brûlé et des cendres
    white = fur((255, 255, 236))
    sprite(DEATH_METEOR, GORE_BODY, dict(white, **{"5": white["1"]}), 0.0, T[1], edge=(255, 176, 60))
    for u, v in disc(6):
        put(DEATH_METEOR, 0, u, v, (255, 246, 190), None, 0.9, 0.0, T[1])
    for u, v in disc(8) - disc(6):
        put(DEATH_METEOR, 0, u, v, (255, 200, 80), None, 0.6, 0.0, T[1])
    hole, soot = (30, 24, 22), (28, 24, 22)
    for n, a in ((1, 0.9), (2, 0.9), (3, 0.5), (4, 0.3), (5, 0.18)):
        blob(DEATH_METEOR, 0, 0, 0, 4, hole, None, a, T[n], T[n + 1])
        for u, v in (disc(5) - disc(4)) if n < 3 else ():
            put(DEATH_METEOR, 0, u, v, (92, 72, 56), None, 0.8, T[n], T[n + 1])
    for u, v in ((-2, -1), (1, 1), (2, -2), (-1, 2)):
        for du in (0, 1):
            put(DEATH_METEOR, 3, u + du, v, (244, 72, 30), (200, 50, 26), 1.0, T[1], T[2])
        put(DEATH_METEOR, 3, u, v, (160, 42, 24), (70, 30, 24), 1.0, T[2], T[3])
    for u, v, r in ((8, 0, 1.5), (11, 1, 1), (13, -1, 1)):
        blob(DEATH_METEOR, 0, u, v, r, soot, None, 0.7, T[1], T[4])
    rise(DEATH_METEOR, 0, -2, (1, 1.5), (156, 154, 150), 0.6, T[2], T[3])
    rise(DEATH_METEOR, 0, -5, (2, 2), (150, 148, 144), 0.55, T[3], T[4])
    blob(DEATH_METEOR, 5, 1, -2, 1.5, (150, 148, 144), None, 0.45, T[3], T[4], fixed=1)
    rise(DEATH_METEOR, -1, -11, (2, 1), (150, 148, 144), 0.3, T[4], T[5])
    for u, v in ((-6, 3), (5, 5), (7, -4)):
        blob(DEATH_METEOR, 0, u, v, 1, (136, 132, 126), None, 0.45, T[5], 1.0)
    # Œuf mangé : la coquille se brise en deux, le jaune s'étale puis s'infiltre, un filet de sang part dans le sens du
    # prédateur ; les deux moitiés vides s'écartent, puis s'enfoncent dans le sol
    left, right = GORE_SHELL, [row[::-1] for row in GORE_SHELL]
    shell, yolk, yolk_old = (232, 226, 206), (240, 182, 44), (150, 112, 50)
    for n, gap, dv, c, s, a in ((0, 1, 0, shell, 1, 1.0), (1, 4, 0, shell, 1, 1.0), (2, 5, 1, shell, 1, 1.0),
                                (3, 5, 1, mul(shell, 0.88), 1, 1.0), (4, 5, 1, mul(shell, 0.7), 0.7, 1.0), (5, 5, 1, mul(shell, 0.52), 0.45, 0.75)):
        sprite(DEATH_EGG, left, fur(c), T[n], T[n + 1], a=a, du=-gap - (n > 0), dv=dv, s=(s, s))
        sprite(DEATH_EGG, right, fur(c), T[n], T[n + 1], a=a, du=gap, dv=-dv, s=(s, s))
    blob(DEATH_EGG, 0, 0, 0, 2, yolk, None, 0.95, T[1], T[2])
    blob(DEATH_EGG, 3, 0, 0, 1, (244, 134, 30), None, 1.0, T[1], T[3])
    blob(DEATH_EGG, 0, 0, 0, 3, yolk, yolk_old, 0.9, T[2], T[3])
    blob(DEATH_EGG, 0, 0, 0, 3.5, yolk_old, None, 0.55, T[3], T[4])
    blob(DEATH_EGG, 0, 0, 0, 3.5, yolk_old, None, 0.25, T[4], T[5])
    blob(DEATH_EGG, 0, 0, 0, 3, yolk_old, None, 0.12, T[5], 1.0)
    for u in range(8, 12):
        put(DEATH_EGG, 0, u, 2, blood, old_blood, 0.7, T[2], T[5])
    return rows


class Art:
    """Banques de sprites, préparées une fois : 3 niveaux de détail (x1, x2, x4) et 3 tailles de corps."""

    def __init__(self, device):
        t = lambda x: torch.tensor(x, device=device)
        base = t([_poses("herbivore"), _poses("carnivore"), _poses("omnivore")])    # [espèce, vue, pose, 10, 12]
        dino, egg, bird = t(_poses("dinosaure")), t(_grid(EGG))[None], t(_poses("volant"))   # bird : [vue, pose, 10, 12]
        small = t([[_grid(s) for s in PLANTS_SMALL[k]] for k in ("herbe", "fleur", "buisson", "cactus")])
        tall = t([[_grid(s) for s in PLANTS_TALL[k]] for k in ("arbre", "sapin")])
        self.n_small = len(small)
        self.lod = {}
        for k in (1, 2, 4):
            if k > 1:               # double la taille en répétant les pixels : du pixel art net, sans lissage baveux
                base, dino, egg, bird, small, tall = (b.repeat_interleave(2, -1).repeat_interleave(2, -2)
                                                      for b in (base, dino, egg, bird, small, tall))
            self.lod[k] = dict(bodies=[(self._scale(base, s), self._scale(dino, s), self._scale(bird, s)) for s in (0.65, 1.0, 1.35)],
                               egg=egg[0], small=small, tall=tall)
        self.shade_mul, self.shade_add = t(SHADE_MUL), t(SHADE_ADD).float()
        self.plant_pal = t(PLANT_PAL).float()
        self.plant_stages = t(PLANT_STAGES)
        self.class_bank = t([0, 1, 0, 2])                           # classe d'affichage -> rang dans la banque des mammifères
        self.dot_rgb = t([[200.0, 225.0, 255.0], [255.0, 140.0, 50.0], [235.0, 90.0, 255.0], [200.0, 150.0, 80.0]])
        self.dot_weight = t([1.0, 6.0, 40.0, 3.0])
        gore = t(_gore_table()).float()
        self.gore = [gore[gore[:, 1] == layer] for layer in range(GORE_LAYERS)]    # traces de mort, une table par couche

    @staticmethod
    def _scale(bank, s):
        if s == 1.0:
            return bank
        h, w = bank.shape[-2:]
        out = F.interpolate(bank.reshape(-1, 1, h, w).float(), size=(round(h * s), round(w * s)), mode="nearest").long()
        return out.reshape(*bank.shape[:-2], *out.shape[-2:])
