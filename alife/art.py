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


def _gore_table():
    """Gabarits des traces de mort, en pixels (x1) dans le repère de la mort : u le long de la direction, v en travers.
    Une ligne : cause, couche (0 sol, 1 projections, 2 corps, 3 détails), u, v, couleur fraîche, couleur vieillie, opacité,
    âge de début et de fin (fractions de GORE_STEPS), délai (pas : les projections partent du corps), probabilité d'être là."""
    g = torch.Generator().manual_seed(7)
    rnd = lambda: float(torch.rand(1, generator=g))
    rows = []
    blood, old_blood, bone, old_bone = (118, 14, 18), (52, 30, 26), (178, 170, 148), (142, 136, 122)

    def put(kind, layer, u, v, c0, c1, a, t0=0.0, t1=1.0, delay=0.0, p=1.0):
        rows.append([kind, layer, u, v, *c0, *c1, a, t0, t1, delay, p])

    def body(kind, rx, ry, c0, c1, t0, t1):
        for u in range(-rx, rx + 1):
            for v in range(-ry, ry + 1):
                if (u / (rx + 0.5)) ** 2 + (v / (ry + 0.5)) ** 2 <= 1:
                    put(kind, 2, u, v, c0, c1, 1.0, t0, t1)

    def skeleton(kind, t0, c0=bone, c1=old_bone):
        for u in range(-3, 4):
            put(kind, 3, u, 0, c0, c1, 1.0, t0)                       # colonne
        for u in (-2, 0, 2):
            put(kind, 3, u, 1, c0, c1, 0.9, t0)                       # côtes
            put(kind, 3, u, -1, c0, c1, 0.9, t0)
        put(kind, 3, 4, 0, c0, c1, 1.0, t0)                           # crâne
        put(kind, 3, 4, 1, c0, c1, 1.0, t0)

    # Prédation : jet de sang dans le sens de l'élan du prédateur, viscères dans un cône de 45°, membre arraché,
    # traînée derrière le corps, carcasse éventrée puis squelette
    for _ in range(26):
        u = 3 + 10 * rnd() ** 0.7
        put(DEATH_PRED, 0, u, (rnd() - 0.5) * (0.35 * u + 1), blood, old_blood, 0.9, delay=0.8 * u, p=0.75)
    for u in range(-7, -1):
        put(DEATH_PRED, 0, u, round((rnd() - 0.5) * 1.2), blood, old_blood, 0.55, p=0.85)
    for _ in range(12):
        a, r = (rnd() - 0.5) * math.pi / 4, 3 + 4 * rnd()
        put(DEATH_PRED, 1, r * math.cos(a), r * math.sin(a), (150, 78, 82), (66, 40, 36), 1.0, 0.0, 0.75, 0.8 * r, 0.8)
    for u in (6, 7, 8):
        put(DEATH_PRED, 1, u, 3, (110, 66, 56) if u < 8 else bone, (70, 54, 44), 1.0, 0.0, 0.9, 6.0)
    body(DEATH_PRED, 3, 2, (96, 60, 50), (70, 56, 46), 0.0, 0.5)
    for u in (-1, 0, 1):
        put(DEATH_PRED, 3, u, 0, (150, 20, 26), (70, 30, 28), 1.0, 0.0, 0.5)    # ventre ouvert
    skeleton(DEATH_PRED, 0.5)
    # Faim : chute sur place, rien n'est projeté ; amaigrie, les côtes percent la peau, puis squelette
    body(DEATH_HUNGER, 3, 1, (106, 94, 78), (90, 80, 66), 0.0, 0.33)
    body(DEATH_HUNGER, 3, 1, (74, 64, 52), (62, 54, 44), 0.33, 0.6)
    for u in (-1, 1):
        put(DEATH_HUNGER, 3, u, 0, bone, old_bone, 0.7, 0.0, 0.6)
    skeleton(DEATH_HUNGER, 0.6)
    # Soif : sol craquelé en étoile, corps ratatiné et tanné qui se momifie (squelette tardif), langue noire pendante
    for a in (0.4, 1.5, 2.6, 3.7, 4.9, 5.8):
        for r in (3, 4, 5, 6):
            put(DEATH_THIRST, 0, r * math.cos(a + 0.12 * r), r * math.sin(a + 0.12 * r), (150, 132, 100), (128, 114, 90), 0.5, p=0.8)
    body(DEATH_THIRST, 2, 1, (128, 96, 62), (100, 78, 54), 0.0, 0.85)
    put(DEATH_THIRST, 3, 3, 0, (40, 22, 24), (34, 26, 24), 1.0, 0.0, 0.85)
    put(DEATH_THIRST, 3, 4, 0, (40, 22, 24), (34, 26, 24), 0.8, 0.0, 0.85)
    skeleton(DEATH_THIRST, 0.85)
    # Froid : gelée d'un bloc, intacte jusqu'au bout (ni pourriture ni squelette) ; givre autour, éclats de glace,
    # extrémités noircies par les engelures
    for _ in range(18):
        a, r = rnd() * math.tau, 2.5 + 3 * rnd()
        put(DEATH_COLD, 0, r * math.cos(a), 0.7 * r * math.sin(a), (200, 220, 235), (170, 190, 205), 0.6, p=0.8)
    body(DEATH_COLD, 3, 2, (112, 132, 156), (140, 162, 184), 0.0, 1.0)
    for u, v in ((-2, 1), (0, -1), (2, 0), (1, 1)):
        put(DEATH_COLD, 3, u, v, (235, 245, 255), (210, 225, 240), 0.9)
    for u, v in ((-3, 0), (3, 0), (-2, -2), (2, 2)):
        put(DEATH_COLD, 3, u, v, (40, 36, 48), (52, 50, 62), 1.0)
    # Maladie : flaque de bile devant la gueule, corps gonflé et verdâtre couvert de pustules, qui crève au tiers du temps
    # (éclaboussures sombres tout autour), puis squelette verdi
    for _ in range(14):
        u = 4 + 4 * rnd()
        put(DEATH_SICK, 0, u, (rnd() - 0.5) * 3, (124, 132, 40), (70, 72, 36), 0.8, delay=1.5 * (u - 4), p=0.85)
    body(DEATH_SICK, 3, 2, (98, 112, 70), (70, 76, 54), 0.0, 0.33)
    body(DEATH_SICK, 3, 1, (80, 60, 52), (62, 56, 46), 0.33, 0.6)
    for u, v in ((-2, 1), (-1, -1), (0, 1), (1, 0), (2, -1)):
        put(DEATH_SICK, 3, u, v, (136, 50, 112), (72, 40, 60), 1.0, 0.0, 0.33)
    put(DEATH_SICK, 3, 4, 0, (90, 10, 20), (50, 26, 26), 1.0, 0.0, 0.6)             # sang noir à la gueule
    for _ in range(16):
        a, r = rnd() * math.tau, 2.5 + 3 * rnd()
        put(DEATH_SICK, 1, r * math.cos(a), r * math.sin(a), (104, 44, 52) if rnd() < 0.5 else (96, 110, 50), (58, 44, 36),
            0.85, 0.33, 1.0, p=0.8)
    skeleton(DEATH_SICK, 0.6, (150, 160, 120), (124, 128, 104))
    # Noyade : corps gonflé et blême qui flotte, ronds dans l'eau et bulles, puis il coule (pas de squelette)
    for a in range(0, 360, 20):
        for r, t0, t1 in ((4.5, 0.0, 0.2), (6.0, 0.1, 0.35)):
            put(DEATH_DROWN, 0, r * math.cos(math.radians(a)), 0.7 * r * math.sin(math.radians(a)), (160, 190, 210), (160, 190, 210), 0.35, t0, t1)
    body(DEATH_DROWN, 3, 2, (118, 128, 134), (70, 92, 108), 0.0, 0.7)
    for u, v in ((4, 1), (5, -1), (4, -2)):
        put(DEATH_DROWN, 3, u, v, (210, 230, 240), (210, 230, 240), 0.8, 0.0, 0.3)
    # Œuf mangé : jaune répandu, filet de sang dans le sens du prédateur, éclats de coquille
    for u in range(-1, 2):
        for v in range(-1, 2):
            put(DEATH_EGG, 0, u, v, (204, 152, 40), (118, 92, 44), 0.85, p=0.9)
    for u in (2, 3, 4):
        put(DEATH_EGG, 0, u, 0, blood, old_blood, 0.7, delay=2.0 * u, p=0.8)
    for _ in range(7):
        a, r = (rnd() - 0.5) * math.pi * 1.4, 1.5 + 2.5 * rnd()
        put(DEATH_EGG, 3, r * math.cos(a), r * math.sin(a), (222, 216, 198), (170, 166, 152), 1.0, delay=1.5 * r)
    # Feu : cendres autour, corps calciné aux braises, squelette noirci
    for _ in range(14):
        a, r = rnd() * math.tau, 3 + 2.5 * rnd()
        put(DEATH_FIRE, 0, r * math.cos(a), r * math.sin(a), (118, 112, 104), (96, 92, 88), 0.55, p=0.8)
    body(DEATH_FIRE, 3, 2, (30, 26, 24), (40, 38, 36), 0.0, 0.7)
    for _ in range(5):
        put(DEATH_FIRE, 3, round(rnd() * 4 - 2), round(rnd() * 2 - 1), (255, 120, 40), (60, 30, 20), 1.0, 0.0, 0.25)
    skeleton(DEATH_FIRE, 0.7, (92, 88, 82), (78, 76, 72))
    # Vieillesse : corps intact couché, puis squelette
    body(DEATH_OLD, 3, 2, (112, 98, 84), (88, 78, 66), 0.0, 0.6)
    skeleton(DEATH_OLD, 0.6)
    # Météore : vaporisée, pas de carcasse ; suie projetée vers l'extérieur, quelques braises
    for _ in range(18):
        a, r = (rnd() - 0.5) * math.pi * 0.8, 1 + 6 * rnd()
        put(DEATH_METEOR, 0, r * math.cos(a), r * math.sin(a), (28, 24, 22), (44, 42, 40), 0.8, delay=0.5 * r, p=0.85)
    for _ in range(4):
        put(DEATH_METEOR, 3, rnd() * 3, rnd() * 2 - 1, (255, 140, 50), (60, 30, 20), 1.0, 0.0, 0.2)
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
        self.gore = [gore[gore[:, 1] == layer] for layer in range(4)]    # traces de mort, une table par couche

    @staticmethod
    def _scale(bank, s):
        if s == 1.0:
            return bank
        h, w = bank.shape[-2:]
        out = F.interpolate(bank.reshape(-1, 1, h, w).float(), size=(round(h * s), round(w * s)), mode="nearest").long()
        return out.reshape(*bank.shape[:-2], *out.shape[-2:])
