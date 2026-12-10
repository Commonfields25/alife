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
# 8 à p : tons du renard en pixels fins (FOX_FINE) : reflet doré, ombres et contours tirés vers le violet, blancs et
# chaussettes en 4 tons, rose de l'oreille
SHADE_MUL = (0.0, 1.0, 0.68, 0.10, 0.70, 0.0, 0.0, 0.0,
             1.12, 0.45, 0.25, 0.72, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.315, 0.0, 0.0, 0.0, 0.173, 0.0)
SHADE_ADD = ((0, 0, 0), (0, 0, 0), (0, 0, 0), (8, 7, 12), (85, 85, 85), (250, 250, 245), (20, 16, 24), (245, 140, 160),
             (18, 22, 0), (-4, -8, 26), (-2, -4, 14), (-6, -10, 18), (240, 232, 220), (196, 186, 190), (150, 140, 152),
             (90, 78, 92), (92, 64, 58), (48, 32, 34), (36, 24, 28), (26, 18, 24), (-3, -6, 18), (22, 14, 20),
             (250, 170, 175), (210, 120, 140), (-2, -3, 10), (115, 66, 77))
# Renard de profil en pixels fins (24x18, deux fois la résolution des mammifères) : même place à l'écran que le renard
# 12x10, mais dessiné en courbes puis réduit (outil vfox.py, hors dépôt). Deux images de course : extension, regroupement.
# Codes en base 36 (voir SHADE_*). Utilisé dès le niveau de détail x2 ; en x1, le renard 12x10 reste.
FOX_FINE = (('........................',
              '................o...a...',
              '...............o9o.a8a..',
              '...............o99a8ba..',
              '...............o9181ba..',
              'ffaaaaaaaaaaaaaa811168al',
              '55888888888888891cccbb86',
              'ccb11111111111119ccdddll',
              'ddbbb11111111111199lll..',
              'lllbb11111111b11cbl.....',
              '...ll8bb1bbbbdcbc9o.....',
              '.....b11bbbbblbbbk9o....',
              '....a81k9llll.llbbkkoo..',
              '...l81k9l.......lbbik9..',
              '...gik9l.........lllil..',
              '...ll9l.............l...',
              '.....l..................',
              '........................'),
             ('........................',
              '................oo..a...',
              '...............o99aa8a..',
              '...............o9988ba..',
              '...............a8111ba..',
              '.aaaaaaaaaaaaaa9111168al',
              'f8888888888888819cccdb86',
              '5cb111111111111119ddllll',
              'ccbbb111111111111bll....',
              'ddlbbb1111111b11cl......',
              'll.llbbbbbbbbdcbdf......',
              '.....l81bbbbblbbl.......',
              '......8blllll.lb8.......',
              '......8b.......l8l......',
              '......gb........ig......',
              '......il........li......',
              '......l..........l......',
              '........................'))

# Végétaux, au stade épanoui ; les deux premiers stades de croissance s'en déduisent en réduisant (Art._plants).
# Tailles choisies face au lapin 12x10 : l'herbe haute le dépasse, le buisson le cache, les arbres le dominent.
# 1 vert sombre | 2 vert moyen | 3 vert clair | 4 fleur/fruit (couleur propre au plant) | 5 bois | 6 reflet | 7 neige | 8 bois sombre
PLANTS_SMALL = {
    "herbe": ("......3......", "..3...3...3..", "..3..63..3...", "...3.3..3..6.", "6..3.32.3..3.", ".3.2.2.32.3..",
              ".3.2.32.2.3..", "..2.2.2.2.2..", "..2.2223.2...", "...2.22.22...", "...12.2.21...", "....12121....",
              "....11111...."),
    "fleur": ("....4....", "...444...", "..44644..", "...444...", "....4....", "....2....", "....2.3..", "..3.23.3.",
              ".3.32....", "....1....", "....1...."),
    "buisson": ("...................", "..........3...22...", "........363663222..", "....33.36333332342.",
                "..36343433333232221", "..3332423333232222.", "..33363233336622211", "..33231223323222211",
                ".632312264222222211", "136322212222222211.", "..122224122222211..", "...12111111111111..",
                "......11....11.....", "......15...5.1....."),
    "cactus": ("......4.....", ".....321....", ".....321....", ".....321.21.", ".4...321.21.", ".32..321.21.",
               ".32..321.21.", ".32..321.21.", ".32..321222.", ".32..321111.", ".2222321....", ".1111321....",
               ".....321....", ".....321....", ".....321....", ".....321....", ".....321...."),
}
PLANTS_TALL = {
    "arbre": ("........3.....32.......", "........33...2332......", ".......3333.322222.....", "...33366633233222222...",
              "...333333333323232221..", "..3333333336622622221..", "...36333336332222221...", "....3333263232223222...",
              "....333333323233232611.", "..333333223263333332211", ".1333323322233336663221", "12363632322223332222211",
              ".1336332221166233222211", "..332322321232623221111", ".323222222211222221211.", "..123222221111222211...",
              "...121111111211111.....", "......11..11111.11.....", "..........5111.........", "..........511..........",
              "..........558..........", "..........558..........", "..........558..........", "..........558..........",
              "..........558..........", "..........558..........", "..........558..........", "..........558..........",
              ".........5558..........", "..........5588.........", ".........15581........."),
    "sapin": ("........77.........", ".........71........", "........321........", ".......3321........",
              ".......3322........", ".......33221.......", ".......33221.......", "......1132111......",
              "......1332211......", ".......33221.......", "......333221.......", ".......37711.......",
              "......3337111......", "......3332111......", "......33322111.....", ".....1333221111....",
              ".....1333221111....", "......3327211......", ".....333771211.....", ".....333322111.....",
              ".....3333221111....", "....33332221111....", "...1133322221111...", "...1333322221111...",
              "....3333222211.....", "....33332222111....", "...3333322222111...", "...13332222221111..",
              "..111111111111111..", "........58.........", "........58.........", "........58.........",
              ".......1581........"),
}
PLANT_PAL = ((0, 0, 0), (12, 40, 24), (28, 72, 36), (62, 112, 54), (0, 0, 0), (84, 60, 38), (112, 150, 78),
             (196, 210, 228), (46, 32, 22))
PLANT_ACCENTS = ((214, 184, 72), (196, 110, 150), (210, 212, 200), (178, 52, 56), (140, 104, 196))
PLANT_STAGES = (0.15, 0.40, 0.70)      # nourriture locale -> pousse / plant / plant épanoui
PLANT_GROWTH = (0.4, 0.7, 1.0)         # taille de chaque stade, en fraction du plant épanoui
#              herbe fleur buisson cactus arbre sapin      (proportions par biome)
PLANT_MIX = ((0.50, 0.35, 0.12, 0.00, 0.03, 0.00),        # Prairie
             (0.25, 0.08, 0.35, 0.00, 0.32, 0.00),        # Forêt : un tiers d'arbres, sinon les cimes font un mur
             (0.25, 0.00, 0.00, 0.75, 0.00, 0.00),        # Désert
             (0.60, 0.00, 0.08, 0.00, 0.00, 0.32),        # Toundra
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
    return [[0 if ch == "." else int(ch, 36) for ch in row] for row in rows]


def _poses(kind):
    """[vue, pose, h, w] : la 2e pose remplace les dernières lignes de la 1re."""
    return [[_grid(a), _grid(a[:-len(b)] + b)] for a, b in (SPRITES[kind][v] for v in VIEWS)]


# Traces de mort, style « trash » : le même corps couché pour toutes les causes à l'instant de la mort (œil exorbité,
# langue pendante, tête vers la direction notée), puis chaque cause le déforme à sa façon et laisse un butin.
# 1 dos, 2 ventre, 3 pattes, 4 tête, 5 noir (pupille, fissure), 6 os, 7 blanc, 8 langue, 9 iris.
# Largeurs et hauteurs impaires : le centre tombe sur un pixel entier.
GORE_BODY = (".......44..",
             ".111111444.",
             "1111111475.",
             "11111112444",
             "1222222248.",
             ".3322..33.8",
             ".3.....3...")
GORE_HOLLOW = ((".......44..",                # faim : le ventre se creuse d'un pixel par étape, la tête paraît énorme
                ".111111444.",
                "1161616475.",
                "11616162444",
                ".12222.248.",
                ".3.....3..8",
                ".3.....3..."),
               ("........44.",
                ".......4444",
                ".111111475.",
                "1616161444.",
                ".222222.48.",
                ".3.....3.8.",
                ".3.....3..."),
               ("........44.",
                ".......4444",
                "......44554",
                "6161616.444",
                "1616161..8.",
                ".3.....3...",
                "..........."))
GORE_SHELL = (".11", "111", "11.", "111", ".11")       # moitié gauche de la coquille ; la droite est son miroir
GORE_TEETH = ("777", "7.7")
# Butin laissé par chaque cause : (grille, couleurs des cases 1, 2, 3)
GORE_LOOT = {
    DEATH_PRED: ((".......", ".11.11.", "1211111", "1111111", ".11111.", "..111..", "...1..."),          # cœur
                 ((224, 22, 44), (255, 150, 150), (127, 0, 0))),
    DEATH_HUNGER: ((".66656.", "6665666", "6556556", "6665666", ".66666.", ".65656.", "......."), ()),   # crâne fissuré
    DEATH_THIRST: (("1.111.1", "1111111", ".13231.", "1111111", "1.111.1"),                              # peau séchée
                   ((222, 180, 126), (246, 220, 170), (150, 104, 66))),
    DEATH_COLD: ((".11111.", "1222221", "1277721", "1279721", "1277721", "1222221", ".11111."),          # œil dans un glaçon
                 ((70, 180, 230), (170, 234, 252))),
    DEATH_SICK: ((".111.", "12211", "12111", "11113", ".113."), ((132, 204, 22), (226, 255, 130), (62, 124, 20))),   # glande
    DEATH_DROWN: ((".777.", "77977", "79597", "77977", ".777."), ()),                                    # œil qui flotte
    DEATH_FIRE: ((".1111..", "1123111", "1233311", "1113211", ".1111.."), ((96, 88, 84), (214, 60, 24), (255, 150, 40))),   # braise (charbon gris : lisible sur sol sombre)
    DEATH_OLD: ((".11111.", "7777777", "5757575", "7777777", ".11111."), ((240, 112, 152),)),            # dentier
    DEATH_METEOR: (("..1..", ".121.", "11231", ".131.", "..3.."), ((132, 72, 204), (206, 176, 255), (244, 114, 182))),      # minerai gluant
    DEATH_EGG: (("..111..", ".12111.", "1211131", "1113111", "1.1.3.1"), ((244, 228, 176), (255, 255, 255), (190, 20, 30))),   # demi-coquille
}


def _gore_table():
    """Gabarits des traces de mort, en pixels (x1) dans le repère de la mort : u le long de la direction, v en travers.
    Une ligne : cause, couche, u, v, couleur de début, couleur de fin (interpolées sur la durée de la ligne), opacité,
    âge de début et de fin (fractions de GORE_STEPS), délai (pas), probabilité d'être là, repère fixe (1 : la ligne n'est
    pas tournée, v négatif = vers le haut de l'écran : fumée, flammes, bulles, mouches, butin), clignotant (1),
    butin (1 objet, 2 contour : dessinés tant que le butin est là, sans fondu, et qui oscillent d'un pixel)."""
    T, rows = GORE_T, []
    dark, bone, white, tongue = (30, 20, 24), (245, 240, 225), (255, 255, 255), (236, 110, 150)
    blood, bright, old_blood, guts, acid = (127, 0, 0), (255, 30, 30), (62, 26, 22), (244, 114, 182), (132, 204, 22)
    live = (156, 130, 102)                                           # pelage du corps à l'instant de la mort : le même partout

    def put(kind, layer, u, v, c0, c1=None, a=1.0, t0=0.0, t1=1.0, delay=0.0, p=1.0, fixed=0, blink=0, loot=0):
        rows.append([kind, layer, u, v, *c0, *(c1 or c0), a, t0, t1, delay, p, fixed, blink, loot])

    def mul(c, f):
        return tuple(min(255, round(x * f)) for x in c)

    def fur(m, lick=tongue):
        return {"1": m, "2": mul(m, 1.25), "3": mul(m, 0.7), "4": mul(m, 1.1), "5": dark, "6": bone, "7": white, "8": lick,
                "9": (60, 130, 220)}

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

    def sprite(kind, grid, pal, t0, t1, pal1=None, edge=dark, a=1.0, du=0, dv=0, s=(1, 1), layer=2, **kw):
        """Pose une grille et son contour sombre d'un pixel (toute case vide voisine d'une case pleine ; pour le butin,
        les coins aussi : le même contour plein autour de chaque objet)."""
        full = cells(scale(grid, *s))
        for (u, v), ch in full.items():
            put(kind, layer, u + du, v + dv, pal[ch], (pal1 or pal)[ch], a, t0, t1, **kw)
        around = grow(set(full)) | ({(u + i, v + j) for u, v in full for i in (-1, 1) for j in (-1, 1)} if kw.get("loot") else set())
        for u, v in (around - set(full)) if edge else ():
            put(kind, layer - 1, u + du, v + dv, edge, None, a, t0, t1, **dict(kw, loot=2 * kw.get("loot", 0)))

    def halves(grid):
        """Le corps coupé en deux : l'arrière-train et l'avant."""
        mid = len(grid[0]) // 2
        return [row[:mid] + "." * (mid + 1) for row in grid], ["." * (mid + 1) + row[mid + 1:] for row in grid]

    def disc(r):
        n = math.ceil(r)
        return {(u, v) for u in range(-n, n + 1) for v in range(-n, n + 1) if u * u + v * v <= r * r + 0.3}

    def blob(kind, layer, u, v, r, c0, c1=None, a=1.0, t0=0.0, t1=1.0, fixed=0):
        """Tache pleine : r = 1 fait une croix de 5 pixels, 1,5 un carré de 9, 2 un disque de 13."""
        for du, dv in disc(r):
            put(kind, layer, u + du, v + dv, c0, c1, a, t0, t1, fixed=fixed)

    def bubble(kind, u, v, size, c, a, t0, t1):
        """Bulle ronde : creuse à 3 pixels, pleine à 2, un point à 1."""
        for du in range(size):
            for dv in range(size):
                if size < 3 or (du, dv) != (1, 1):
                    put(kind, 5, u + du, v + dv, c, None, a, t0, t1, fixed=1)

    def bubbles(kind, u, v, sizes, c, a, t0, t1, step=-3):
        """Bulle qui remonte à l'écran par paliers en rétrécissant."""
        dt = (t1 - t0) / len(sizes)
        for n, size in enumerate(sizes):
            bubble(kind, u + n % 2, v + step * n, size, c, a, t0 + n * dt, t0 + (n + 1) * dt)

    def ring(kind, r, c, a, t0, t1):
        for u, v in grow(disc(r), 2) - disc(r):
            put(kind, 0, u, round(0.7 * v), c, None, a, t0, t1)

    def rise(kind, u, v, radii, c, a, t0, t1, step=-3):
        """Particule qui monte à l'écran par paliers (fumée, poussière), un rayon par palier."""
        dt = (t1 - t0) / len(radii)
        for n, r in enumerate(radii):
            blob(kind, 5, u, v + step * n, r, c, None, a * (1 - 0.2 * n), t0 + n * dt, t0 + (n + 1) * dt, fixed=1)

    def flies(kind, t0=T[3], t1=1.0):
        """Trois mouches en zigzag au-dessus des restes."""
        for k, (u, v) in enumerate(((-3, -6), (2, -8), (5, -5))):
            dt = (t1 - t0) / 10
            for n in range(10):
                put(kind, 5, u + (2 if (n + k) % 2 else -1) + n % 3, v - (n * 2 + k) % 3, (8, 8, 8), None, 1.0,
                    t0 + n * dt, t0 + (n + 1) * dt, fixed=1)

    def corpse(kind, cols, scales=(), edges=(), alphas=(), grids=(), first=0):
        """Le corps, étape par étape : cols[n] est sa teinte au début de l'étape first + n, et il glisse vers cols[n + 1]."""
        for n in range(len(cols) - 1):
            sprite(kind, grids[n] if n < len(grids) else GORE_BODY, fur(cols[n]), T[first + n], T[first + n + 1], fur(cols[n + 1]),
                   edges[n] if n < len(edges) else dark, alphas[n] if n < len(alphas) else 1.0, s=scales[n] if n < len(scales) else (1, 1))

    def imprint(kind, grid=GORE_BODY):
        """Ce qui reste sous le butin : l'empreinte sombre du corps, qui s'efface."""
        for n, a in ((4, 0.35), (5, 0.18)):
            for u, v in cells(grid):
                put(kind, 0, u, v, (20, 16, 14), None, a, T[n], T[n + 1])

    def loot(kind, du=0, dv=0):
        """L'objet à ramasser, dès l'étape 4 et tant qu'il est là : droit à l'écran, contour net, reflet blanc qui clignote."""
        grid, cols = GORE_LOOT[kind]
        pal = dict(fur(live), **{str(n + 1): c for n, c in enumerate(cols)})
        sprite(kind, grid, pal, T[4], LOOT_STEPS / GORE_STEPS, du=du, dv=dv, layer=7, fixed=1, loot=1)
        put(kind, 7, -(len(grid[0]) // 2) + du, -(len(grid) // 2) + dv, white, None, 1.0, T[4], LOOT_STEPS / GORE_STEPS, fixed=1, blink=1, loot=1)

    def crack(kind, pts, t0):
        """Fissure du sol : une ligne brisée, anguleuse, d'un point à l'autre."""
        for (u0, v0), (u1, v1) in zip(pts, pts[1:]):
            n = max(abs(u1 - u0), abs(v1 - v0))
            for k in range(n + 1):
                u, v = round(u0 + (u1 - u0) * k / n), round(v0 + (v1 - v0) * k / n)
                put(kind, 0, u, v + 1, (214, 190, 140), None, 0.7, t0)                  # lèvre claire : le relief de la terre
                put(kind, 1, u, v, (36, 26, 20), None, 0.9, t0)
                put(kind, 1, u + 1, v, (36, 26, 20), None, 0.9, t0)
                put(kind, 0, u + 1, v + 1, (214, 190, 140), None, 0.7, t0)

    def flame(kind, u, v, t0, t1, tall=1):
        """Flamme en goutte, pointe en haut de l'écran : base orange de 3 pixels, cœur jaune."""
        for du, dv in ((-1, 0), (0, 0), (1, 0), (-1, -1), (0, -1), (1, -1)) + tuple((0, -2 - n) for n in range(1 + tall)):
            put(kind, 4, u + du, v + dv, (255, 226, 100) if du == 0 and dv > -2 else (250, 134, 40), None, 1.0, t0, t1, fixed=1)

    # Prédation (éventrée) : morsure et giclée dans le sens de l'élan du prédateur, puis le corps est coupé en deux,
    # les boyaux roses entre les morceaux, une flaque sombre aux reflets vifs qui s'étale ; mouches ; butin : le cœur
    back, front = halves(GORE_BODY)
    sprite(DEATH_PRED, GORE_BODY, fur(live), 0.0, T[1])
    for n, gap, c0, c1 in ((1, 1, live, (150, 96, 80)), (2, 2, (150, 96, 80), (112, 62, 52)), (3, 3, (112, 62, 52), (84, 50, 44))):
        sprite(DEATH_PRED, back, fur(c0), T[n], T[n + 1], fur(c1), du=-gap)
        sprite(DEATH_PRED, front, fur(c0), T[n], T[n + 1], fur(c1), du=gap)
        for u in range(-gap, gap + 1):
            for v in (-1, 0, 1):
                put(DEATH_PRED, 3, u, v + u % 2, guts, mul(guts, 0.75), 1.0, T[n], T[n + 1])
        for u, v in ((0, 2), (1, 3), (0, 4), (-1, 4))[:n + 1]:
            put(DEATH_PRED, 3, u, v, guts, mul(guts, 0.75), 1.0, T[n], T[n + 1])        # une anse d'intestin qui se déroule
        blob(DEATH_PRED, 0, 0, 1, 2 + 1.5 * n, blood, mul(blood, 0.8), 0.9, T[n], T[n + 1])
        for u, v in ((-2, 3), (2, 4))[:n]:
            put(DEATH_PRED, 0, u, v + n - 1, bright, None, 1.0, T[n], T[n + 1])
            put(DEATH_PRED, 0, u + 1, v + n - 1, bright, None, 1.0, T[n], T[n + 1])
    blob(DEATH_PRED, 3, 0, 0, 1, bright, blood, 1.0, 0.0, T[1])
    blob(DEATH_PRED, 0, 7, 0, 1.5, bright, blood, 0.9, 0.0, T[4])
    for u, v, r, n in ((9, -1, 1.5, 1), (11, 1, 1, 1), (13, 0, 1.5, 1), (10, 3, 1, 1), (15, -1, 1, 2), (17, 1, 1, 2)):
        blob(DEATH_PRED, 0, u, v, r, bright, blood, 0.9, T[n], T[4])
    for n, a in ((4, 0.7), (5, 0.4)):
        blob(DEATH_PRED, 0, 0, 1, 6, old_blood, None, a, T[n], T[n + 1])
    flies(DEATH_PRED)
    loot(DEATH_PRED)
    # Faim (squelettique) : le ventre se creuse à l'extrême, peau tendue sur les côtes, tête énorme aux yeux caves ;
    # rien n'est projeté ; butin : le crâne fissuré
    corpse(DEATH_HUNGER, [live, (172, 154, 128), (160, 142, 116), (146, 128, 104), (134, 116, 94)], grids=(GORE_BODY,) + GORE_HOLLOW)
    imprint(DEATH_HUNGER, GORE_HOLLOW[2])
    loot(DEATH_HUNGER)
    # Soif (momifiée) : une énorme langue violette pend jusqu'au sol, le corps se ratatine et se ride comme un raisin sec
    # sur un sol qui se craquelle sous lui, en lignes brisées ; butin : un lambeau de peau séchée
    purple = (150, 70, 160)
    sprite(DEATH_THIRST, GORE_BODY, fur(live), 0.0, T[1])
    for n, s, c0, c1 in ((1, 1, live, (196, 160, 108)), (2, 0.85, (196, 160, 108), (160, 118, 74)), (3, 0.7, (160, 118, 74), (118, 84, 54))):
        sprite(DEATH_THIRST, GORE_BODY, fur(c0, purple), T[n], T[n + 1], fur(c1, mul(purple, 0.6)), s=(s, s))
        for u, v in ((6, 2), (6, 3), (7, 3), (7, 4), (6, 4), (8, 4))[:2 * n]:
            put(DEATH_THIRST, 3, u, v, purple, mul(purple, 0.6), 1.0, T[n], T[n + 1])
        for u in ((), (-3, 0), (-3, -1, 1))[n - 1]:
            put(DEATH_THIRST, 3, u, -1, mul(c1, 0.6), None, 1.0, T[n], T[n + 1])           # rides
            put(DEATH_THIRST, 3, u, 0, mul(c1, 0.6), None, 1.0, T[n], T[n + 1])
    crack(DEATH_THIRST, ((-4, 3), (-1, 5), (3, 3), (6, 5)), T[1])                    # sous le corps, puis ça gagne
    crack(DEATH_THIRST, ((-4, 3), (-8, 5), (-11, 3)), T[2])
    crack(DEATH_THIRST, ((6, 5), (10, 4), (12, 6)), T[2])
    crack(DEATH_THIRST, ((-1, 5), (-2, 8), (-5, 10)), T[2])
    crack(DEATH_THIRST, ((-8, 5), (-9, 9)), T[3])
    crack(DEATH_THIRST, ((10, 4), (11, 0), (14, -2)), T[3])
    crack(DEATH_THIRST, ((-2, 8), (1, 10)), T[3])
    imprint(DEATH_THIRST)
    loot(DEATH_THIRST)
    # Froid (gelée, éclatée) : la peau violace, une stalactite de morve bleue pend du nez, la glace enrobe le corps couche
    # après couche, puis il se fend en deux dans le bloc, un œil gelé au milieu ; la neige recouvre ; butin : l'œil en glaçon
    ice, rim, snow, snot = (160, 230, 244), (70, 132, 168), (238, 246, 252), (110, 180, 255)
    cold = [live, (150, 126, 168), (136, 118, 176), (124, 116, 184), (120, 120, 190), (120, 124, 196), (120, 124, 196)]
    corpse(DEATH_COLD, cold[:4])
    for n in (3, 4, 5):
        sprite(DEATH_COLD, back, fur(cold[n]), T[n], T[n + 1], fur(cold[n + 1]), du=-1)
        sprite(DEATH_COLD, front, fur(cold[n]), T[n], T[n + 1], fur(cold[n + 1]), du=1)
        if n == 3:                                                   # l'œil gelé dans la fente (ensuite, c'est le butin)
            put(DEATH_COLD, 3, 0, 0, white, None, 1.0, T[3], T[4])
            put(DEATH_COLD, 3, 0, 1, dark, None, 1.0, T[3], T[4])
    for n in range(1, 6):
        for v in range(1, min(n, 3) + 2):
            put(DEATH_COLD, 3, 6, v, snot, None, 1.0, T[n], T[n + 1])
    inside = set(cells(GORE_BODY))
    for u, v in ((-7, -3), (7, 3), (0, 5)):
        bubble(DEATH_COLD, u, v, 2, ice, 0.8, 0.0, T[1])
    for n, pad, a_out, a_in in ((1, 1, 0.55, 0.0), (2, 2, 0.6, 0.2), (3, 3, 0.7, 0.3), (4, 3, 0.7, 0.3), (5, 3, 0.7, 0.3)):
        block = grow(inside, pad)
        for u, v in block:
            if (u, v) not in inside or a_in:
                put(DEATH_COLD, 4, u, v, ice, None, a_in if (u, v) in inside else a_out, T[n], T[n + 1])
        for u, v in (grow(block) - block) if n >= 2 else ():
            put(DEATH_COLD, 4, u, v, rim, None, 0.85, T[n], T[n + 1])
        for u, v in block if n >= 4 else ():
            if v <= (-4 if n == 4 else -2):
                put(DEATH_COLD, 5, u, v, snow, None, 0.9, T[n], T[n + 1])
    for d in range(3):
        put(DEATH_COLD, 5, -6 + d, 1 - d, white, None, 0.9, T[3], T[5])            # reflet sur la glace
    loot(DEATH_COLD)
    # Maladie (pustules et vomi) : bave à la gueule, des boutons vert fluo gonflent sur le dos puis éclatent en projetant
    # du pus partout, flaque de vomi, le corps crevé s'affaisse, mouches ; butin : une glande toxique
    corpse(DEATH_SICK, [live, (132, 150, 86), (106, 138, 72), (100, 66, 58), (80, 60, 52)], [(1, 1), (1, 1), (1.1, 1.2), (1, 0.7)])
    blob(DEATH_SICK, 0, 7, 2, 1, acid, mul(acid, 0.6), 0.9, 0.0, T[4])
    blob(DEATH_SICK, 0, 8, 2, 1.5, acid, mul(acid, 0.6), 0.9, T[1], T[5])
    blob(DEATH_SICK, 0, 9, 3, 2.5, acid, mul(acid, 0.5), 0.9, T[2], T[5])
    blob(DEATH_SICK, 0, 9, 3, 2.5, mul(acid, 0.5), None, 0.5, T[5])
    for u in (-3, 0, 2):
        put(DEATH_SICK, 3, u, -2, acid, None, 1.0, T[1] / 2, T[1])
        blob(DEATH_SICK, 3, u, -3, 1, acid, (226, 255, 130), 1.0, T[1], T[2])            # la pustule gonfle sur le dos
        put(DEATH_SICK, 3, u, -3, white, None, 1.0, T[1], T[2])
    for n, (u, v) in enumerate(((-7, -5), (-1, -7), (6, -6), (-8, 3), (-2, 6), (4, 7))):
        blob(DEATH_SICK, 0, u, v, 1.5 if n % 2 else 1, acid, mul(acid, 0.55), 0.9, T[2], T[5])
        put(DEATH_SICK, 0, u, v, (226, 255, 130), mul(acid, 0.55), 1.0, T[2], T[4])
    for u in (-3, 0, 2):
        blob(DEATH_SICK, 3, u, -1, 1, (120, 20, 40), (70, 30, 34), 1.0, T[2], T[4])      # cratères des pustules crevées
    flies(DEATH_SICK)
    imprint(DEATH_SICK)
    loot(DEATH_SICK)
    # Noyade (ballonnée) : des bulles à la surface, le corps gonfle comme un ballon bleu-violet aux yeux exorbités et
    # lâche des bulles de gaz vertes, puis coule en s'assombrissant ; butin : un œil qui flotte dans son rond d'eau
    deep, water = (20, 38, 58), (206, 228, 242)
    corpse(DEATH_DROWN, [live, (130, 118, 182), (112, 92, 176), (60, 70, 120), (40, 62, 96)],
           [(1, 1), (1.2, 1.3), (1.35, 1.5), (0.8, 0.8)], [dark, dark, dark, deep], [1, 1, 1, 0.7])
    for u, v, size in ((-6, -5, 2), (1, -7, 1), (5, -6, 2)):
        bubble(DEATH_DROWN, u, v, size, water, 0.9, 0.0, T[1] / 2)
        bubble(DEATH_DROWN, u, v - 2, size, water, 0.9, T[1] / 2, T[1])
    for n in (1, 2):
        put(DEATH_DROWN, 3, 5 + n, -2, white, None, 1.0, T[n], T[n + 1])               # les yeux sortent de la tête
        put(DEATH_DROWN, 3, 6 + n, -2, dark, None, 1.0, T[n], T[n + 1])
    for n, r, a in ((1, 9, 0.45), (2, 11, 0.3), (3, 13, 0.18)):
        ring(DEATH_DROWN, r, (176, 206, 226), a, T[n], T[n + 1])
    for u, v, t0, t1, sizes in ((2, -5, T[1], T[3], (3, 3, 2, 1)), (-3, -5, T[2], T[4], (3, 2, 2, 1)), (4, -3, T[3], T[4], (2, 2, 1))):
        bubbles(DEATH_DROWN, u, v, sizes, acid if t0 > T[1] else water, 0.9, t0, t1)
    ring(DEATH_DROWN, 4, (176, 206, 226), 0.5, T[4], T[5])
    ring(DEATH_DROWN, 6, (176, 206, 226), 0.3, T[5], 1.0)
    loot(DEATH_DROWN)
    # Feu (carbonisée vive) : elle s'embrase et se débat, les yeux blancs de panique, puis ce n'est plus qu'une croûte
    # noire craquelée qui laisse voir la chair rouge vif, et de la fumée ; cendres ; butin : un morceau de viande en braise
    ash, crust = (176, 172, 166), (30, 26, 26)
    sprite(DEATH_FIRE, GORE_BODY, fur(live), 0.0, T[1])
    for n, (du, dv) in enumerate(((1, -1), (-1, 1), (1, 0))):                    # trois sursauts pendant l'étape 1
        t0, t1 = T[1] + n * (T[2] - T[1]) / 3, T[1] + (n + 1) * (T[2] - T[1]) / 3
        sprite(DEATH_FIRE, GORE_BODY, dict(fur((110, 70, 48)), **{"5": white}), t0, t1, du=du, dv=dv)
        put(DEATH_FIRE, 3, 3 + du, -1 + dv, white, None, 1.0, t0, t1)
        for k, (u, v) in enumerate(((-3, -2), (0, -3), (3, -2))):
            flame(DEATH_FIRE, u + du, v + dv, t0, t1, (n + k) % 2 + 1)
    for u, v in ((-2, -2), (1, -2)):
        flame(DEATH_FIRE, u, v, 0.0, T[1], 0)
    corpse(DEATH_FIRE, [crust, crust, crust], [(1, 1), (0.9, 0.9)], [(176, 72, 22), (100, 46, 28)], first=2)
    for n, c in ((2, bright), (3, (170, 30, 26))):
        for u, v in ((-4, -1), (-3, 0), (-2, 0), (-1, 1), (1, -1), (2, 0), (3, 0), (0, -1)):
            put(DEATH_FIRE, 3, round(u * (1 if n == 2 else 0.9)), v, c, mul(c, 0.7), 1.0, T[n], T[n + 1])
    flame(DEATH_FIRE, 0, -3, T[2], T[3], 0)
    rise(DEATH_FIRE, -1, -7, (1, 2), (190, 186, 180), 0.7, T[2], T[3])
    rise(DEATH_FIRE, 1, -7, (2, 2), (190, 186, 180), 0.7, T[3], T[4])
    for u in (-1, 0, 1):
        put(DEATH_FIRE, 3, u, 0, (255, 150, 40), (255, 90, 20), 1.0, T[3], T[4])
    for n in range(6):
        a = n * math.tau / 6 + 0.4
        blob(DEATH_FIRE, 0, round(8 * math.cos(a)), round(6 * math.sin(a)), 1, ash, None, 0.6, T[4], T[5])
        blob(DEATH_FIRE, 0, round(11 * math.cos(a + 0.3)), round(8 * math.sin(a + 0.3)), 1, ash, None, 0.35, T[5], 1.0)
    imprint(DEATH_FIRE)
    loot(DEATH_FIRE)
    # Vieillesse (flasque) : le pelage grisonne, une poussière dorée s'élève, puis le corps s'affaisse comme une crêpe
    # molle et crache son dentier à côté de lui ; mouches ; butin : le dentier
    shut = lambda c: dict(fur(c), **{"7": mul(c, 1.1), "5": dark, "8": white})   # yeux fermés, barbiche blanche
    old = [live, (176, 170, 160), (192, 186, 176), (204, 198, 188), (196, 190, 180)]
    sprite(DEATH_OLD, GORE_BODY, fur(live), 0.0, T[1])
    for n, s in ((1, (1, 0.9)), (2, (1.05, 0.75)), (3, (1.1, 0.6))):           # le dos se voûte, puis elle s'affaisse peu à peu
        sprite(DEATH_OLD, GORE_BODY, shut(old[n]), T[n], T[n + 1], shut(old[n + 1]), s=s)
        for u, v in ((4, 2), (5, 2), (4, 3))[:n + 1]:
            put(DEATH_OLD, 3, u, v - (n > 1), white, None, 1.0, T[n], T[n + 1])
    for k, (u, v) in enumerate(((-3, -4), (1, -5), (4, -4))):
        dt = (T[3] - T[1]) / 6
        for n in range(6):
            put(DEATH_OLD, 5, u + (n + k) % 2, v - 2 * n, (255, 236, 170), None, 1.0 - 0.1 * n, T[1] + n * dt, T[1] + (n + 1) * dt, fixed=1)
    for n, u in ((2, 8), (3, 10)):
        sprite(DEATH_OLD, GORE_TEETH, fur(live), T[n], T[n + 1], du=u, dv=3)
    flies(DEATH_OLD)
    imprint(DEATH_OLD, scale(GORE_BODY, 1.1, 0.6))
    loot(DEATH_OLD)
    # Météore (écrasée) : la silhouette dans l'éclair, puis une crêpe rouge et brune au fond du cratère aux braises, un
    # œil qui roule sur le bord, la suie projetée vers l'extérieur ; la fumée monte seule ; butin : un minerai gluant
    flash = dict(fur((255, 255, 236), (255, 255, 236)), **{"5": (255, 255, 236)})
    sprite(DEATH_METEOR, GORE_BODY, flash, 0.0, T[1], edge=(255, 176, 60))
    for u, v in disc(6):
        put(DEATH_METEOR, 0, u, v, (255, 246, 190), None, 0.9, 0.0, T[1])
    for u, v in disc(8) - disc(6):
        put(DEATH_METEOR, 0, u, v, (255, 200, 80), None, 0.6, 0.0, T[1])
    hole, soot, grey = (30, 24, 22), (28, 24, 22), (156, 154, 150)
    for n in range(1, 6):
        blob(DEATH_METEOR, 0, 0, 0, 4, hole, None, 0.9, T[n], T[n + 1])
        for u, v in disc(5) - disc(4):
            put(DEATH_METEOR, 0, u, v, (104, 82, 62) if n < 4 else (16, 12, 12), None, 0.9, T[n], T[n + 1])   # bord, puis contour
        for u, v in (disc(6) - disc(5)) if n < 4 else ():
            put(DEATH_METEOR, 0, u, v, (16, 12, 12), None, 0.8, T[n], T[n + 1])
    for n, c, a in ((1, bright, 1.0), (2, blood, 1.0), (3, (96, 30, 24), 0.9)):
        blob(DEATH_METEOR, 3, 0, 0, 3 - 0.5 * (n - 1), c, mul(c, 0.7), a, T[n], T[n + 1])            # la crêpe
        blob(DEATH_METEOR, 3, -1, 1, 1, (112, 64, 40), None, a, T[n], T[n + 1])
        for (u, v) in (((5, -3), (6, 0), (5, 3))[n - 1],):                                      # l'œil roule sur le bord
            for du, dv in disc(1):
                put(DEATH_METEOR, 5, u + du, v + dv, white, None, 1.0, T[n], T[n + 1])
            put(DEATH_METEOR, 5, u + (n - 2), v, dark, None, 1.0, T[n], T[n + 1])
    for u, v in ((-3, -3), (3, 3), (3, -3), (-3, 3)):
        for du in (0, 1):
            put(DEATH_METEOR, 3, u + du, v, (255, 120, 30), bright, 1.0, T[1], T[2])
        put(DEATH_METEOR, 3, u, v, (160, 42, 24), (70, 30, 24), 1.0, T[2], T[3])
    for u, v, r in ((9, 0, 1.5), (12, 1, 1), (14, -1, 1)):
        blob(DEATH_METEOR, 0, u, v, r, soot, None, 0.7, T[1], T[4])
    rise(DEATH_METEOR, 0, -4, (1, 1.5), grey, 0.6, T[2], T[3])
    rise(DEATH_METEOR, 0, -6, (2, 2), grey, 0.55, T[3], T[4])
    blob(DEATH_METEOR, 5, 1, -3, 1.5, grey, None, 0.45, T[3], T[4], fixed=1)
    rise(DEATH_METEOR, -1, -11, (2, 1), grey, 0.35, T[4], T[5])
    for u, v in ((-8, 4), (7, 6), (9, -5)):
        blob(DEATH_METEOR, 0, u, v, 1, (136, 132, 126), None, 0.45, T[5], 1.0)
    loot(DEATH_METEOR)
    # Œuf mangé (gluant) : la coquille éclate en deux, le jaune gicle en paquets, un embryon minuscule (un œil) au
    # milieu, qui sèche ; un filet de sang dans le sens du prédateur ; butin : une demi-coquille poisseuse
    left, right = GORE_SHELL, [row[::-1] for row in GORE_SHELL]
    shell, yolk, yolk_old = (240, 232, 208), (250, 196, 40), (150, 112, 50)
    for n, gap, dv, f in ((0, 1, 0, 1.0), (1, 5, 0, 1.0), (2, 7, 1, 1.0), (3, 7, 1, 0.9), (4, 8, 2, 0.75), (5, 8, 2, 0.6)):
        sprite(DEATH_EGG, left, fur(mul(shell, f)), T[n], T[n + 1], du=-gap - (n > 0), dv=dv)
        sprite(DEATH_EGG, right, fur(mul(shell, f)), T[n], T[n + 1], du=gap, dv=-dv)
    for n, r, a, c in ((1, 2, 0.95, yolk), (2, 3, 0.95, yolk), (3, 3.5, 0.8, mul(yolk, 0.8)), (4, 3.5, 0.5, yolk_old), (5, 3, 0.3, yolk_old)):
        blob(DEATH_EGG, 0, 0, 0, r, c, None, a, T[n], T[n + 1])
    for n, (u, v) in enumerate(((-3, -6), (4, -5), (-5, 5), (3, 6), (0, -8))):
        blob(DEATH_EGG, 0, u, v, 1.5 if n % 2 else 1, yolk, yolk_old, 0.9, T[1], T[4])       # paquets de jaune projetés
    for n, c in ((1, guts), (2, guts), (3, mul(guts, 0.6))):                                  # l'embryon : un œil
        blob(DEATH_EGG, 3, 0, 0, 1 if n < 3 else 0, c, None, 1.0, T[n], T[n + 1])
        put(DEATH_EGG, 4, 0, 0, white if n < 3 else dark, None, 1.0, T[n], T[n + 1])
        put(DEATH_EGG, 4, 1, 0, dark, None, 1.0, T[n], T[n + 1])
    for u in range(9, 13):
        put(DEATH_EGG, 0, u, 3, bright, blood, 0.8, T[2], T[5])
    loot(DEATH_EGG)
    return rows


def _plants(bank, kinds):
    """Trois stades par plant (réduits du plant épanoui, au plus proche), posés au pied et centrés dans une grille commune."""
    grids = [_grid(bank[k]) for k in kinds]
    h, w = max(len(g) for g in grids), max(len(g[0]) for g in grids)
    out = []
    for g in grids:
        stages = []
        for s in PLANT_GROWTH:
            gh, gw = max(1, round(len(g) * s)), max(1, round(len(g[0]) * s))
            small = [[g[y * len(g) // gh][x * len(g[0]) // gw] for x in range(gw)] for y in range(gh)]
            pad = (w - gw) // 2
            stages.append([[0] * w for _ in range(h - gh)] + [[0] * pad + r + [0] * (w - gw - pad) for r in small])
        out.append(stages)
    return out


class Art:
    """Banques de sprites, préparées une fois : 3 niveaux de détail (x1, x2, x4) et 3 tailles de corps."""

    def __init__(self, device):
        t = lambda x: torch.tensor(x, device=device)
        base = t([_poses("herbivore"), _poses("carnivore"), _poses("omnivore")])    # [espèce, vue, pose, 10, 12]
        dino, egg, bird = t(_poses("dinosaure")), t(_grid(EGG))[None], t(_poses("volant"))   # bird : [vue, pose, 10, 12]
        small = t(_plants(PLANTS_SMALL, ("herbe", "fleur", "buisson", "cactus")))     # [sorte, stade, h, l]
        tall = t(_plants(PLANTS_TALL, ("arbre", "sapin")))
        self.n_small = len(small)
        self.lod = {}
        for k in (1, 2, 4):
            if k > 1:               # double la taille en répétant les pixels : du pixel art net, sans lissage baveux
                base, dino, egg, bird, small, tall = (b.repeat_interleave(2, -1).repeat_interleave(2, -2)
                                                      for b in (base, dino, egg, bird, small, tall))
            if k == 2:              # renard de profil : ses vrais pixels fins, posés au pied d'une grille 20x24
                base = base.clone()
                base[1, VIEWS.index("profil")] = 0
                base[1, VIEWS.index("profil"), :, -len(FOX_FINE[0]):] = t([_grid(f) for f in FOX_FINE])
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
