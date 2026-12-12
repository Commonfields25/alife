"""Constantes du jeu. WW, WH et BIOME_CELL changent selon --size : les lire toujours comme config.WW."""

# ───────────────────────────── Paramètres ─────────────────────────────
#                 largeur hauteur capacité plancher taille des biomes
# La capacité doit dépasser l'équilibre d'été des herbivores (sinon plus aucune naissance) : vérifié par le selftest
# Monde lisible : capacités, planchers et repousse de l'herbe divisés par 3,5 (une dizaine de lapins à l'écran, pas cent)
SIZES = {"small": (288, 144, 650, 45, 24), "medium": (1152, 576, 10000, 600, 48), "large": (2304, 1152, 40000, 2800, 96)}
WW, WH = 288, 144          # monde torique, en cellules (remplacé au démarrage selon --size)
HUNT = 6                   # taille (unités) d'une cellule de chasse / de rencontre
BIOME_CELL = 24            # taille des "taches" de biome (remplacée selon --size)
N_IN, N_HID, N_OUT = 20, 16, 3            # sorties : rotation, poussée, monter / descendre
PROBE_DIST, PROBE_ANGLE = 5.0, 0.7   # 3 "antennes" : gauche / face / droite
MAX_TURN = 0.25            # rad / pas
# Créature incarnée (exception annoncée dans l'aide) : une morsure lui retire au plus PLAYER_BITE de ses PV max, puis
# PLAYER_GRACE pas sans nouvelle morsure : jamais tuée d'un coup, quelques secondes pour fuir
PLAYER_BITE, PLAYER_GRACE = 0.4, 90
# Incarné, arrivé et sans clic ni touche : son cerveau reprend la main (elle broute et fuit seule). 5 -> 2 s : une cellule
# d'herbe ne vaut qu'une demi-seconde de course, donc brouter demande de bouger sans cesse ; à l'arrêt entre deux clics, la
# créature jeûnait sur sa cellule rasée (immobile, elle meurt de faim en ~100 s) et le joueur ne faisait que la nourrir
IDLE_SECONDS = 2.0
DANGER_REACH = 20.0        # distance à laquelle un prédateur est signalé à la créature incarnée
PLAYER_TURN = 1.5          # créature incarnée pilotée par direction : virage 50 % plus vif (exception annoncée dans l'aide)
# Mammifères : valeur pour un herbivore pur, pour un carnivore pur (interpolée par le gène de régime) ; puis dinosaures
SPEED = (0.40, 0.55, 0.50)
COST_BASE = (0.15, 0.5, 0.7)
E_REPRO = (100.0, 140.0, 180.0)
COST_MOVE = 0.9
# Dans l'eau (herbivore pur, carnivore pur, dinosaure) : le renard nage bien d'instinct, le lapin ne nage que pour survivre
SWIM_SPEED = (0.30, 0.85, 0.60)              # part de la vitesse conservée
SWIM_COST = (2.2, 1.0, 1.2)                  # effort ; une fourrure dense, gorgée d'eau, l'alourdit encore
E_START, E_MAX = 50.0, 200.0
BITE, FOOD_ENERGY = 0.25, 4.0        # nourriture mangée / pas, énergie par unité ; la densité de lapins lui est proportionnelle
# Rythme de l'énergie, le même pour toutes les créatures : dépenses ET gains (herbe, viande, charognes) multipliés par ce
# facteur. Les équilibres ne bougent pas (densité ∝ gain / dépense), mais une réserve dure deux fois plus longtemps :
# un lapin qui court, à 50 d'énergie, tient ~11 s sans manger au lieu de ~6 s. Baisser les seules dépenses doublerait les lapins
# (été ~3 400 pour 2 200 places en small) : la capacité ne suivrait pas.
ENERGY_PACE = 0.25         # 0,5 -> 0,25 : une vie incarnée doit durer des minutes (à 50 d'énergie, ~22 s de course sans manger)
FOOD_FLOOR = 0.05                   # racines non broutables : l'herbe peut toujours repousser
GROW_BASE, GROW_SPREAD = 0.0007, 0.0035
IMMIG_ADULT = 900                    # immigrants : copies d'adultes sauvages de plus de 30 s (World._donors)
START_FRAC = 0.2                     # population de départ, en part de la capacité
# Morsure de mammifère carnivore : probabilité par pas (comme avant une mise à mort), mais elle ne retire que BITE_CARN PV.
# Un lapin moyen (taille 1, 100 PV) meurt à la 2e morsure : délai moyen 2/p au lieu de 1/p, d'où p 0,15 -> 0,28
# (meute de 1 : 6,7 -> 7,1 pas ; de 2 : 3,6 -> 4,1). La taille protège par les PV, plus par une probabilité réduite.
KILL_PROB, MEAT_FRAC = 0.28, 0.5             # mammifères carnivores -> mammifères herbivores
KILL_APEX, MEAT_APEX = 0.30, 0.5             # dinosaures -> mammifères
# Cachettes, les mêmes pour tous : au sol, près du pied d'un buisson ou d'un arbre dessiné (herbe du plant ≥ 0,40) ou dans
# une herbe haute (≥ 0,70, stade où on la dessine), le risque d'être mordu baisse de HIDE. Brouter le plant détruit la cachette.
HIDE = 0.42
HIDE_PLANTS = ((0, 2.5, 0.70), (2, 4.0, 0.40), (4, 2.5, 0.40), (5, 2.5, 0.40))   # (sorte, rayon en unités, herbe minimale)
HP_PER_SIZE, BITE_CARN, BITE_APEX = 100.0, 60.0, 150.0   # PV max = 100 x taille (70..130) ; morsure de dinosaure toujours mortelle
HP_REGEN, HP_REGEN_E = 0.05, 100.0           # régénération par pas, si l'énergie dépasse 100 (moins de 2 PV entre deux morsures)
METEOR_DAMAGE = (100.0, 60.0)                # touchée : 100 PV au bord du cratère, +60 au centre (les grands survivent au bord)
# Vol : décollage si aile > WING_MIN. En vol, vitesse x (1 + FLY_SPEED·aile), ni terrain ni nage, mais ni manger, ni boire,
# ni s'accoupler, et un coût FLY_COST·taille²/aile par pas (gros corps et petites ailes : vol ruineux). Les ailes coûtent
# aussi au sol (WING_UPKEEP·aile) : sans ce prix, le gène dériverait librement et les volants ne resteraient pas minoritaires.
WING_MIN, FLY_SPEED, FLY_COST, WING_UPKEEP = 0.5, 0.5, 0.35, 0.02
CLIMB, FLY_LOW_E, MOUNT_FLOOR = 0.1, 20.0, 0.5   # altitude gagnée par pas (0..1) ; atterrissage forcé ; plancher sur la montagne
BALM_COST, BALM_HEAL = {"herbe": 2, "fibre": 1}, 50.0   # baume fabriqué au camp (touche 9), soin (touche Y)
MAX_AGE = 15000            # 8 min à vitesse x1 (à 3000, on mourait de vieillesse après 100 s : aucune vie jouable)
MUT_W, MUT_COLOR, MUT_GENE, MUT_DIET = 0.08, 0.04, 0.05, 0.03
SEX_COST, SOLO_FACTOR = 0.15, 1.25           # part d'énergie donnée par le second parent ; seuil majoré pour se diviser seul
SPECIES_DIST = 1.1                           # distance génétique au fondateur au-delà de laquelle naît une espèce
MATE_DIST = 1.5                              # distance génétique maximale entre deux partenaires
VIGOR, VIGOR_FAR, VIGOR_NEAR = 0.10, 0.3, 0.1   # énergie du petit : +10 % si parents éloignés (> 0,3), -10 % seul ou consanguin (< 0,1)
BERGMANN = 0.3                               # règle de Bergmann : au froid, coût x (1 + 0,3·(1 - taille)) ; au désert, x (1 + 0,3·(taille - 1))
REST_THRUST, REST_SAVE = 0.05, 0.25          # presque à l'arrêt (poussée < 5 % du max) : métabolisme de base -25 %
SPECIES_MAX = 8192
FOUNDERS = (16, 8, 4)                        # espèces fondatrices : herbivores, carnivores, dinosaures
CAM_STEP = 0.085           # déplacement de la caméra par appui, en fraction de la largeur vue
VIEW_MIN, VIEW_DEFAULT = 40.0, 96.0          # largeur de vue (unités) : zoom maximal, zoom de départ
SPRITE_PX = 1.0            # en dessous de ce nombre de pixels par unité, on passe des sprites aux points
SPRITE_WEB = 2.2           # même seuil pour le client web : en dézoomant, des points plutôt que des sprites minuscules entassés
HUNT_RING = 15.0           # cercle rouge des renards en chasse : seulement à cette distance de la créature incarnée
WARP_SECONDS = 3.0
CONFIRM_SECONDS = 3                          # délai du second appui pour Reset, Charger, Scénario (le monde est partagé)
SPEEDS = (0.5, 1, 2, 4, 8)                   # vitesses de simulation (touches + et -)
DAY_STEPS, YEAR_DAYS = 600, 8                # un jour = 600 pas, une année = 8 jours
THIRST_RATE, THIRST_COST = 0.0003, 0.5       # perte d'eau par pas (à sec en ~110 s) ; énergie perdue par pas une fois à sec
EGG_STEPS, EGG_MEAT = 120, 30.0              # incubation des œufs de dinosaure ; énergie d'un œuf mangé
CARCASS, CARRION_BITE, CARRION_DECAY = 15.0, 1.5, 0.997
PLAGUE_SPREAD, PLAGUE_COST, PLAGUE_RECOVER, PLAGUE_IMMUNE = 0.12, 0.6, 0.01, 800
FIRE_SPREAD, FIRE_BURN, FIRE_DAMAGE = 0.35, 0.02, 4.0
CLOUD_AREA = 14000                           # une averse pour autant de cellules de monde
SPARK_LEN = 16                               # longueur des courbes de population (un point toutes les 20 pas)
MANA_MAX, MANA_REGEN = 100.0, 2.0            # mana par joueur, recharge par seconde
MANA_COST = {"FOOD": 10, "RAIN": 10, "PREDATOR": 15, "DROUGHT": 15, "FIRE": 20, "DINO": 25, "PLAGUE": 25, "METEOR": 30}
PLAYER_COLORS = ((255, 230, 60), (90, 220, 255), (255, 120, 200), (140, 255, 120),
                 (255, 160, 60), (190, 150, 255), (255, 255, 255), (255, 90, 90))
SAVE_FILE, STATS_FILE, TIMELAPSE_DIR = "alife_save.pt", "alife_stats.csv", "timelapse"
PLAYERS_FILE = "alife_players.json"
# Personnage incarné : ressources récoltées, puis objets fabriqués au camp. Chaque objet monte de niveau (coût x niveau visé).
RESOURCES = ("bois", "pierre", "fibre", "viande", "peau", "herbe", "baume",   # herbe médicinale ; baume fabriqué
             "crâne", "glaçon", "glande", "œil", "braise", "dentier", "minerai", "coquille")   # butin des traces de mort
#         clé        nom        coût du niveau 1            effet par niveau
ITEMS = (("lance",   "Lance",   {"bois": 2, "pierre": 1},   "+40 % de force de chasse"),
         ("manteau", "Manteau", {"peau": 2, "fibre": 1},    "-12 % de dépense au froid"),
         ("gourde",  "Gourde",  {"peau": 1, "fibre": 1},    "-15 % de soif"),
         ("sac",     "Sac",     {"fibre": 3},               "+10 places"))
ITEM_MAX, CARRY_BASE, CAMP_RADIUS, MEAL = 5, 12, 8.0, 30.0
# Parcours guidé des vingt premières minutes : une étape à la fois, validée par View._tutorial_done
TUTORIAL = (
    ("bouger", "Déplace-toi : clique sur la carte, ta créature s'y rend"),
    ("fibres", "Récolte 3 fibres : va dans l'herbe, puis clique sur « Récolter » (E)"),
    ("camp", "Construis ton camp ici : bouton « Construire le camp » (G)"),
    ("stocker", "Dépose ton sac au camp : bouton « Déposer » (G), près de ta tente"),
    ("sac", "Fabrique un sac : bouton « Sac » (8), au camp ; il faut 3 fibres"),
    ("pluie", "Redeviens dieu (bouton « Dieu », I), clique sur « Pluie » (1), puis sur ton camp"),
    ("lance", "Prochain objectif : du bois en forêt et de la pierre en montagne, puis le bouton « Lance » (5) au camp"),
)
# Prototype « Partie » (--partie) : la quête en 4 actes d'une lignée, crises du directeur, télémétrie.
# Les durées sont en pas de simulation : 30 pas = 1 s à vitesse x1.
PARTIE_SCENARIO = 2                          # « Ère glaciaire »
# Quête « L'Odyssée de la Lignée » : membres à réunir (acte 1, actes 2-3, acte 4), rayon des balises (unités du monde)
QUEST_HERD, QUEST_GUIDE, QUEST_FINAL, QUEST_RADIUS = 14, 8, 35, 20.0
QUEST_RGB = (255, 215, 90)                   # balises dorées : boussole, anneau au sol, point de la minicarte
QUEST_GUARDS = 6                            # prédateurs lâchés au Sanctuaire au début de l'acte 3
QUEST_DRY_EVERY, QUEST_DRY_R, QUEST_DRY = 430, (8.0, 30.0), 0.5   # acte 1 : le sol se dessèche (repousse /2) autour du départ,
                                             # sur un disque qui grandit de 2 unités toutes les 14 s (30 % plus lent qu'à 300 :
                                             # un débutant a le temps d'apprendre, fabriquer et migrer)
START_HERD = 8                               # survie libre (mode par défaut) : troupeau adopté à l'arrivée d'un joueur
PARTIE_HERD = 12                            # lignée de départ : un troupeau adopté (des fondateurs neufs, au cerveau tiré
                                             # au hasard, s'éteignent en quelques secondes)
PARTIE_WARMUP = 1500                         # pas d'évolution, en accéléré, avant chaque partie sur un monde neuf (50 s)
CRISIS_FIRST, CRISIS_GAP = 1350, (1800, 2400)   # première crise à 45 s, puis toutes les 60 à 80 s
CRISIS_WARN, CRISIS_STEPS = 300, 600             # préavis 10 s, durée 20 s
# Surmontée si la lignée perd au plus 25 % de ses membres, et toujours si elle n'en perd qu'un (à 3 membres, un seul mort
# faisait perdre la crise)
CRISIS_KEEP, CRISIS_MANA, CRISIS_SCORE = 0.75, 30, 10
# Blizzard : énergie perdue par pas, divisée jusqu'à 5 par une fourrure épaisse. Fourrure 0,3 : +0,11/pas, soit ~70 d'énergie
# sur les 20 s d'une crise (à 0,30 et 40 s, c'était 276, plus que l'énergie maximale : mort certaine) ; fourrure 0,9 : +0,04.
STORM_COST, STORM_RADIUS = 0.15, 20.0
HUNGRY_E = 30.0                              # seuil unique de la faim : alerte, capteur, jauge rouge, icône de la lignée (10 morts sur 11 : épuisement)
# Famine : l'herbe d'un disque perd une part de sa masse et repousse moins vite (sécheresse). Rasée au plancher, même sur un
# rayon de 14, la lignée sans joueur ratait 12 famines sur 13. Herbe gardée (GPU, 5 graines, sans joueur) : 50 % → 1/7 surmontées,
# 70 % → 3/8, 100 % (sécheresse seule) → 3/8 : à 70 %, les échecs restants viennent de lignées qui s'effondraient déjà.
FAMINE_RADIUS, FAMINE_DRY, FAMINE_KEEP = 14.0, 0.6, 0.7
#          clé         nom                 annonce                               parade suggérée (le feu ne prend pas sur la neige)
CRISES = (("famine",   "Famine",           "l'herbe gèle sur ta lignée",         "en dieu (I) : Manne (F) ou Pluie (1) sur ta lignée"),
          ("renards",  "Meute de renards", "une meute arrive %s de ta lignée",   "fuis, ou en dieu (I) : Météore (M) sur la meute"),
          ("blizzard", "Blizzard",         "un blizzard s'abat sur ta lignée",   "les fourrures épaisses tiennent ; en dieu (I) : Manne (F)"))
# Choix du partenaire : recherche à 30 m (les meilleurs gènes sont souvent loin, en terrain dangereux), accouplement
# une fois à portée, temps pour choisir dans la liste. Couleur de chaque trait, sur la carte comme dans le texte.
MATE_RADIUS, MATE_REACH, MATE_SECONDS = 30.0, 4.0, 15.0
GENE_RGB = {"fourrure": (170, 215, 255), "taille": (255, 170, 80), "régime": (255, 110, 110)}
TRAIT_CAPS = {"fourrure": 10, "taille": 5}   # un message à chaque fois que la moyenne de la lignée gagne autant de points
TELEMETRY_FILE = "alife_telemetry.csv"
# Prise en main de la première partie d'un pseudo : le chrono et les crises attendent qu'elle soit faite (X pour la passer)
ONBOARD = (("manger", "Clique sur l'herbe pour y aller et manger, jusqu'à ce que ta jauge passe au vert (la flèche verte montre l'herbe)"),
           ("accoupler", "Jauge verte : clique sur S'accoupler (U), puis sur un partenaire numéroté"),
           ("pouvoir", "Passe en Mode Dieu (I), clique sur un pouvoir en bas, puis sur ton troupeau"))
WAVE_SPEED = 0.5                             # Manne, Pluie : avancée du front de pousse, en unités par pas (~1 s pour 14)
METEOR_PUSH, SCAR_STEPS = 6.0, 900           # onde de choc du météore (unités au centre) ; cratère fumant 30 s
# Traces de mort (affichage) : cause notée par cellule, effacée au bout de GORE_STEPS pas (6 s : sang frais -> brun -> os).
# Une énergie nulle a une seule cause affichée, dans cet ordre : noyade (morte dans l'eau), maladie, froid (sous un blizzard),
# soif (à sec), sinon faim. Un œuf mangé laisse une coquille, pas une carcasse.
DEATH_PRED, DEATH_HUNGER, DEATH_FIRE, DEATH_OLD, DEATH_METEOR = 1, 2, 3, 4, 5
DEATH_THIRST, DEATH_COLD, DEATH_SICK, DEATH_DROWN, DEATH_EGG = 6, 7, 8, 9, 10
DEATH_TEXT = {DEATH_PRED: "Elle a été dévorée par un prédateur.", DEATH_HUNGER: "Elle est morte de faim.",
              DEATH_FIRE: "Elle a brûlé dans l'incendie.", DEATH_OLD: "Elle est morte de vieillesse.",
              DEATH_METEOR: "Elle a été vaporisée par un météore.", DEATH_THIRST: "Elle est morte de soif.",
              DEATH_COLD: "Elle est morte de froid dans le blizzard.", DEATH_SICK: "Elle a succombé à la maladie.",
              DEATH_DROWN: "Elle s'est noyée, à bout de forces."}
GORE_STEPS = 180
# Six étapes par trace, en fractions de GORE_STEPS : impact (0-1), décomposition ou dissipation (2-3), état final (4-5)
GORE_T = (0.0, 0.08, 0.22, 0.39, 0.56, 0.78, 1.0)
# Butin : chaque trace laisse un objet dès l'étape 4, que la créature incarnée ramasse en passant dessus (au sol, sac non
# plein), sans clic. LOOT_STEPS : il reste 30 s ; LOOT_DELAY : pas avant 0,5 s (le temps de voir la mort) ; LOOT_REACH :
# portée, 1,5 fois le dessin ; LOOT_PULL : images pendant lesquelles l'objet file vers la créature.
LOOT = {DEATH_PRED: "viande", DEATH_HUNGER: "crâne", DEATH_THIRST: "peau", DEATH_COLD: "glaçon", DEATH_SICK: "glande",
        DEATH_DROWN: "œil", DEATH_FIRE: "braise", DEATH_OLD: "dentier", DEATH_METEOR: "minerai", DEATH_EGG: "coquille"}
LOOT_STEPS, LOOT_DELAY, LOOT_REACH, LOOT_PULL = 900, 15, 2.6, 4
# Déposé au camp (G), un butin devient la ressource de base qu'il remplace dans les recettes existantes
LOOT_AS = {"crâne": "pierre", "dentier": "pierre", "minerai": "pierre", "glaçon": "pierre", "braise": "bois",
           "coquille": "peau", "glande": "herbe", "œil": "herbe"}
GORE_LAYERS = 8      # 0 sol, 1 contours, 2 corps, 3 détails, 4 voiles (glace, flammes), 5 particules, 6-7 butin (contour, objet)
CRY_RADIUS, CRY_STEPS, CRY_COOLDOWN = 15.0, 45, 5.0   # cri d'alerte : portée, durée de la fuite (pas), recharge (s)
GOTO_REACH = 1.2                           # clic sur la carte : distance à laquelle la créature incarnée est arrivée
POWER_NAMES = {"FOOD": "Manne", "RAIN": "Pluie", "PREDATOR": "Renards", "DROUGHT": "Sécheresse", "FIRE": "Incendie",
               "DINO": "Dinosaures", "PLAGUE": "Épidémie", "METEOR": "Météore"}
FLOAT_SECONDS = 1.6                          # durée de vie d'un texte flottant (+1 fibre…)
# Scénarios (touche N) : réglages appliqués à la genèse
SCENARIOS = (
    dict(name="Monde libre"),
    dict(name="Île sans prédateurs", predators=False),
    dict(name="Ère glaciaire", winter=1.0, cold=0.25),
    dict(name="Grande sécheresse", fert=0.45, lakes=0.95),
    dict(name="Jurassique", dinos=8.0),
)

# ───────────────────────────── Biomes ─────────────────────────────
#            nom        fertilité vitesse coût   sol nu            sol couvert
# Palette sombre et désaturée (terre humide, vert forêt, ardoise, neige bleu nuit) : créatures et effets ressortent
BIOMES = (("Prairie",   1.00,     1.00,   1.0,  (58, 47, 32),     (40, 78, 42)),
          ("Forêt",     1.40,     0.80,   1.0,  (34, 30, 23),     (20, 50, 32)),
          ("Désert",    0.12,     1.00,   1.3,  (142, 118, 82),   (124, 110, 76)),
          ("Toundra",   0.35,     0.85,   1.3,  (150, 164, 186),  (112, 134, 140)),
          ("Eau",       0.00,     1.00,   1.0,  (16, 38, 66),     (22, 50, 82)),       # la nage est réglée par SWIM_*
          ("Montagne",  0.15,     0.55,   1.3,  (72, 76, 84),     (62, 72, 68)))
PRAIRIE, FORET, DESERT, TOUNDRA, LAC, MONTAGNE = range(6)

# Cartes dessinées (--carte fichier.png) : légende des couleurs, dans l'ordre des biomes, puis les deux repères.
# Une couleur approchée (bord adouci d'un pinceau) compte pour la plus proche de la légende.
MAP_COLORS = ((120, 200, 80),    # Prairie
              (30, 110, 50),     # Forêt
              (230, 200, 120),   # Désert
              (225, 235, 245),   # Toundra
              (40, 90, 200),     # Eau
              (120, 110, 100),   # Montagne
              (255, 0, 255),     # départ du troupeau du joueur (--partie)
              (255, 0, 0))       # repaire de prédateurs (renards et dinosaures y naissent)
MAP_TEMP = (0.55, 0.45, 0.95, 0.05, 0.5, 0.2)     # température de base de chaque biome, d'où le climat de la carte
MAP_SIZE = (1152, 576)                           # taille de référence (medium) ; mise à l'échelle pour small et large
START_RADIUS, LAIR_RADIUS = 30.0, 8.0            # rayon autour d'un départ où le troupeau est adopté ; dispersion des prédateurs

SPARK = "▁▂▃▄▅▆▇█"
SEASONS = ("printemps", "été", "automne", "hiver")
CLASS_NAMES = ("Lapin", "Renard", "Dinosaure", "Lapin")          # trois types affichés : l'omnivore (classe 3 de la simulation) est montré en lapin
GENUS = ("Lepus", "Vulpes", "Tyrannus", "Sus")
SYLLABLES = ("ka", "ro", "mi", "ta", "lu", "ne", "vi", "so", "da", "ze", "bo", "ri", "fa", "gu", "pe", "xo")
CHALLENGES = (                                  # intitulé ; l'objectif est calculé dans World._goal
    "garder herbivores, carnivores et dinosaures en vie %d pas d'affilée",
    "obtenir une lignée de génération %d",
    "avoir %d dinosaures adultes en même temps",
    "lapins de toundra à fourrure épaisse (moyenne %d %%)",
    "atteindre %d créatures en même temps",
    "faire cohabiter %d espèces vivantes",
)
AGENT_KEYS = ("pos", "ang", "energy", "color", "dino", "diet", "fur", "size", "wing", "z", "hp", "water", "sick", "immune", "egg", "children",
              "alive", "gen", "age", "species", "owner", "W1", "Wr", "W2", "hid")
STATE_KEYS = AGENT_KEYS + ("biome", "temp", "alt", "fert_noise", "food", "meat", "dry", "fire", "site_pos", "site_kind",
                           "site_accent", "cloud_pos", "cloud_r", "sp_proto", "sp_parent", "sp_birth", "sp_class", "sp_color", "sp_seed",
                           "pool_W1", "pool_Wr", "pool_W2", "pool_gene", "pool_color", "sig_proj")

# Les dimensions sont exclues de « import * » : une copie importée resterait figée sur l'ancienne taille.
__all__ = [n for n in dir() if not n.startswith('_') and n not in ('WW', 'WH', 'BIOME_CELL')]
