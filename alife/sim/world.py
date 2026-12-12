"""La simulation : tout l'état vit dans des tenseurs sur le GPU."""

import math
import os
import pathlib

import torch
import torch.nn.functional as F

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu
from ..art import *  # noqa: F401,F403
from .carte import RANDOM, load_map, map_climate, map_info, map_path


def species_name(seed, cls):
    """Nom latinisant, stable pour un numéro de série d'espèce donné."""
    h = (seed * 2654435761) & 0xFFFFFFFF
    return "%s %s%s%s" % (GENUS[cls], SYLLABLES[h & 15], SYLLABLES[(h >> 4) & 15], ("us", "is", "a", "ex")[(h >> 8) & 3])


class World:
    """La simulation : tout l'état vit dans des tenseurs sur le GPU, un pas = quelques dizaines d'opérations vectorisées."""

    def __init__(self, device, capacity, min_agents, carte=None):
        self.dev, self.N, self.min_agents = device, capacity, min_agents
        assert C.WW % HUNT == 0 and C.WH % HUNT == 0 and C.WW % (2 * C.BIOME_CELL) == 0 and C.WH % (2 * C.BIOME_CELL) == 0
        t = lambda x: torch.tensor(x, device=device)
        self.k_speed, self.k_cost, self.k_repro = t(SPEED), t(COST_BASE), t(E_REPRO)
        self.k_swim_speed, self.k_swim_cost = t(SWIM_SPEED), t(SWIM_COST)
        self.b_fert, self.b_speed, self.b_cost = (t([b[i] for b in BIOMES]) for i in (1, 2, 3))
        self.b_bare, self.b_lush = (t([b[i] for b in BIOMES]).float() for i in (4, 5))
        self.plant_mix, self.plant_accents = t(PLANT_MIX), t(PLANT_ACCENTS).float()
        self.probe_off = t([-PROBE_ANGLE, 0.0, PROBE_ANGLE])
        self.scenario = 0
        self.controls = {}          # créatures incarnées : indice -> [rotation, poussée, pas restants]
        self.set_map(carte)
        self.reset()

    def set_map(self, name):
        """Carte : nom d'une carte de maps/, chemin d'une PNG, ou None / « aleatoire » (genèse au hasard). Biomes, repères
        et réglages (maps/<nom>.json : scénario par défaut, modificateurs) valent pour tous, dès la prochaine genèse."""
        path = map_path(name)
        self.map, self.starts, self.lairs = load_map(path, self.dev) if path else (None, None, None)
        self.map_id = pathlib.Path(path).stem if path else RANDOM
        self.info = map_info(self.map_id)
        self.mods = self.info["modifiers"]
        if self.info["scenario"] is not None:
            self.scenario = self.info["scenario"]

    # ───────────────────────────── Genèse ─────────────────────────────
    def _raw_noise(self, cell):
        g = torch.rand(1, 1, C.WH // cell, C.WW // cell, device=self.dev)
        return F.interpolate(F.pad(g, (1, 1, 1, 1), mode="circular"), scale_factor=cell,
                             mode="bilinear", align_corners=False)[..., cell:-cell, cell:-cell].reshape(-1)

    def _noise(self, cell, detail=0.0):
        """Bruit lisse et torique sur le monde, ramené à un rang uniforme 0..1 (un seuil = une part de surface).
        detail ajoute une octave 4 fois plus fine, pour des contours moins ronds."""
        g = self._raw_noise(cell)
        if detail:
            g = g + detail * self._raw_noise(cell // 4)
        return torch.argsort(torch.argsort(g)).float() / g.numel()

    def reset(self):
        d, N, sc = self.dev, self.N, SCENARIOS[self.scenario]
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=d)
        self.pos, self.ang, self.energy, self.color = z(N, 2), z(N), z(N), z(N, 3)
        self.dino, self.alive, self.sick = (z(N, dtype=torch.bool) for _ in range(3))
        self.diet, self.fur, self.size, self.water = z(N), z(N), z(N), z(N)   # gènes régime (0 herbivore..1 carnivore), fourrure, taille ; hydratation
        self.wing, self.z, self.hp = z(N), z(N), z(N)              # gène aile (0..1), altitude (0 = au sol..1), points de vie
        self.lift = {}                                             # créatures incarnées : consigne monter (+1) / descendre (-1)
        self.gen, self.age, self.immune, self.egg, self.children, self.species, self.owner = (z(N, dtype=torch.long) for _ in range(7))
        self.W1, self.Wr, self.W2, self.hid = z(N, N_IN, N_HID), z(N, N_HID, N_HID), z(N, N_HID, N_OUT), z(N, 1, N_HID)
        self.gear = z(N, 3)                                        # niveaux lance / manteau / gourde de la créature incarnée
        self.flee_until, self.flee_ang = z(N, dtype=torch.long), z(N)   # cri d'alerte : fuite jusqu'au pas donné, dans cette direction
        self.played, self.grace_until = z(N, dtype=torch.bool), z(N, dtype=torch.long)   # incarnée par un joueur ; répit après une morsure
        self.hidden = z(N, dtype=torch.bool)                            # à couvert dans la végétation (recalculé à chaque pas)
        self.camps = []                                            # [x, y, couleur] des camps des joueurs, pour l'affichage
        # Relief, rivières et biomes : cartes de bruit (altitude, température, humidité) découpées par seuils
        self.alt, self.temp, wet = (self._noise(C.BIOME_CELL, 0.35) for _ in range(3))
        river = (self._noise(2 * C.BIOME_CELL) - 0.5).abs() < 0.5 / C.BIOME_CELL     # ligne de niveau d'un bruit = cours sinueux, large de ~2 cellules
        biome = torch.full((C.WW * C.WH,), PRAIRIE, device=d)
        biome[wet > 0.60] = FORET
        biome[(self.temp > 0.65) & (wet < 0.45)] = DESERT
        biome[self.temp < 0.25 + sc.get("cold", 0.0)] = TOUNDRA
        biome[(wet > sc.get("lakes", 0.88)) & (self.temp >= 0.25)] = LAC
        biome[river & (biome != TOUNDRA)] = LAC
        biome[self.alt > 0.86] = MONTAGNE
        if self.map is not None:                                   # carte dessinée : sa géographie, son climat déduit des biomes,
            biome = self.map.clone()                               # et le froid du scénario par-dessus (l'ère glaciaire gagne
            self.alt, self.temp = map_climate(self, biome)         # du terrain depuis les régions froides)
            if sc.get("cold"):
                biome[(self.temp < 0.25 + sc["cold"]) & (biome != LAC) & (biome != MONTAGNE)] = TOUNDRA
        self.biome = biome
        self.fert_noise = (0.5 + 0.5 * self._noise(8)) * sc.get("fert", 1.0) * self.mods["fertility"]
        self.meat, self.dry = z(C.WW * C.WH), z(C.WW * C.WH)               # charognes (en énergie), sécheresse (0..1)
        self.fire = z(C.WW * C.WH, dtype=torch.bool)
        self._gore_reset()
        self.dens = z(3, C.WW * C.WH)                                  # densité : mammifères herbivores, carnivores, dinosaures
        self.step_count = 0
        self._terrain()
        self.food = (self.fert.clamp(max=1) * torch.rand(C.WW * C.WH, device=d)).contiguous()
        self._place_sites()
        # Averses : des nuages qui dérivent avec le vent
        k = max(3, C.WW * C.WH // CLOUD_AREA)
        self.cloud_pos = torch.rand(k, 2, device=d) * torch.tensor([C.WW, C.WH], device=d)
        self.cloud_r = 10 + 12 * torch.rand(k, device=d)
        # Espèces fondatrices : quelques génomes de départ, dont toute la population initiale dérive
        nf = sum(FOUNDERS)
        group = torch.repeat_interleave(torch.arange(3, device=d), torch.tensor(FOUNDERS, device=d))
        self.pool_W1 = torch.randn(nf, N_IN, N_HID, device=d) * 0.5
        self.pool_Wr = torch.randn(nf, N_HID, N_HID, device=d) * 0.1
        self.pool_W2 = torch.randn(nf, N_HID, N_OUT, device=d) * 0.5
        diet = torch.where(group == 0, torch.rand(nf, device=d) * 0.15, 0.85 + torch.rand(nf, device=d) * 0.15)
        # Ailes : 3 espèces d'herbivores sur 16 et la 1re de carnivores naissent ailées, les autres à peine ; jamais les dinosaures
        ar = torch.arange(nf, device=d)
        winged = (ar < 3) | (ar == FOUNDERS[0])
        wing = torch.where(winged, 0.6 + 0.3 * torch.rand(nf, device=d), 0.3 * torch.rand(nf, device=d)) * (group != 2)
        self.pool_gene = torch.stack([diet, torch.rand(nf, device=d), 0.85 + 0.3 * torch.rand(nf, device=d), wing], 1)   # régime, fourrure, taille, aile
        self.pool_color = self._clamp_color(torch.rand(nf, 3, device=d), torch.where(group == 2, 2, group))
        self.sig_proj = torch.randn(N_IN * N_HID, 6, device=d) / math.sqrt(N_IN * N_HID)   # signature du cerveau en 6 nombres
        self.sp_proto = z(SPECIES_MAX, 14)
        self.sp_parent, self.sp_birth, self.sp_class, self.sp_seed = (z(SPECIES_MAX, dtype=torch.long) for _ in range(4))
        self.sp_color = z(SPECIES_MAX, 3)
        ids = torch.arange(1, nf + 1, device=d)                   # l'espèce 0 n'existe pas
        self.sp_proto[ids] = self._genes(self.pool_W1, self.pool_gene[:, 0], self.pool_gene[:, 1], self.pool_gene[:, 2],
                                         self.pool_gene[:, 3], self.pool_color, group == 2)
        self.sp_class[ids] = torch.where(group == 2, 2, group)
        self.sp_color[ids] = self.pool_color
        self.sp_parent[ids] = -1
        self.sp_seed[ids] = ids                                    # numéro de série : ne change jamais, donne son nom à l'espèce
        self.next_species = self.sp_total = nf + 1
        self.species_list = []      # espèces vivantes les plus nombreuses, pour l'affichage
        self.n_species = 0
        self.craters = []                                          # flashs : [x, y, rayon, frames restantes, couleur]
        self.waves = []                                            # pousse en vague : [x, y, rayon, pouvoir, front]
        self.scars = []                                            # cratères fumants (affichage) : [x, y, rayon, pas de fin]
        self.notice = ""
        self.fire_on = self.plague_on = False
        self.history, self.coexist, self.chal = [], 0, 0
        self.controls.clear()
        self.lift.clear()
        self.storm = None                                          # blizzard en cours : (x, y, rayon, pas de fin)
        self.last_x = self.last_h = self.last_o = None             # dernier état des cerveaux, pour le visualiseur
        n0 = min(N, max(self.min_agents, int(N * START_FRAC * self.mods["population"])))
        u = torch.rand(n0, device=d)
        group = (u < 0.06).long() + (u < 0.005 * sc.get("dinos", 1.0)).long()
        if not sc.get("predators", True):
            group.zero_()
        self._spawn_founders(torch.arange(n0, device=d), group)
        self._count()
        self._meta()

    def _terrain(self):
        """Tout ce qui se déduit du relief et des biomes : eau, ombrage, puis climat de saison."""
        lake = (self.biome == LAC).float().view(1, 1, C.WH, C.WW)
        self.near_water = (F.max_pool2d(F.pad(lake, (2, 2, 2, 2), mode="circular"), 5, stride=1) > 0).view(-1)
        s = lake
        for _ in range(4):          # "odeur" de l'eau : un gradient large que les antennes peuvent remonter
            s = F.avg_pool2d(F.pad(s, (7, 7, 7, 7), mode="circular"), 15, stride=1)
        self.water_scent = ((s / s.max().clamp(min=1e-6)) ** 0.25).view(-1)
        self.shore = ((lake > 0) & (F.max_pool2d(F.pad(1 - lake, (1, 1, 1, 1), mode="circular"), 3, stride=1) > 0)).view(-1).float()
        # Berge : terre au bord de l'eau, assombrie au rendu (affichage seulement)
        k = torch.arange(C.WW * C.WH, device=self.dev)
        self.cell_x, self.cell_y = (k % C.WW).float() + 0.5, (k // C.WW).float() + 0.5     # centre de chaque cellule
        self.bank = ((lake == 0) & (F.max_pool2d(F.pad(lake, (1, 1, 1, 1), mode="circular"), 3, stride=1) > 0)).view(-1).float()
        a = self.alt.view(C.WH, C.WW)                                   # ombrage du relief : lumière venant du nord-ouest
        slope = (torch.roll(a, 1, 1) - torch.roll(a, -1, 1)) + (torch.roll(a, 1, 0) - torch.roll(a, -1, 0))
        self.shade = (1 + 4.0 * slope).clamp(0.78, 1.22).view(-1)
        self.site_cell = self.cover = None      # recalculés à la demande
        # Grille grossière des averses (1 case = 8x8 cellules)
        cy, cx = torch.meshgrid(torch.arange(C.WH // 8, device=self.dev), torch.arange(C.WW // 8, device=self.dev), indexing="ij")
        self.coarse_xy = torch.stack([cx.reshape(-1) * 8 + 4.0, cy.reshape(-1) * 8 + 4.0], 1)
        self.raining = torch.zeros(C.WW * C.WH, dtype=torch.bool, device=self.dev)
        self._climate()

    def _season(self):
        f = (self.step_count / (DAY_STEPS * YEAR_DAYS)) % 1.0
        winter = SCENARIOS[self.scenario].get("winter")
        return f, (1 - math.sin(math.tau * f)) / 2 if winter is None else winter   # fraction d'année, "hivernité" 0..1

    def fertility(self, winter):
        """Neige, biome visible et fertilité pour une « hivernité » donnée (0 plein été .. 1 plein hiver)."""
        b = self.biome
        snow = (b == TOUNDRA) | (self.alt > 0.94) | ((self.temp < 0.15 + 0.25 * winter) & (b != LAC) & (b != DESERT))
        vis = torch.where(snow, TOUNDRA, b)
        return snow, vis, (self.fert_noise * self.b_fert[vis] * (1.15 - 0.55 * winter)).contiguous()

    def _climate(self):
        """Saison : la neige avance en hiver, la repousse ralentit ; recalculé toutes les 50 pas."""
        _, winter = self._season()
        b = self.biome
        self.snow, self.biome_vis, self.fert = self.fertility(winter)
        self.speed_mul, self.cost_mul = self.b_speed[self.biome_vis] * torch.where(b == MONTAGNE, 0.65, 1.0), self.b_cost[b]
        self.clim = self.snow.long() + 2 * (b == DESERT).long()    # 0 tempéré, 1 froid, 2 chaud
        stride = max(1, C.WW // 48)                                   # fond de la minicarte (48 x 24)
        self.mini = (self.b_lush[self.biome_vis].view(C.WH, C.WW, 3)[stride // 2::stride, stride // 2::stride] * 0.85).contiguous()

    def _weather(self):
        """Toutes les 10 pas : les nuages dérivent, il pleut dessous (plus de sécheresse ni de feu, la végétation repart)."""
        wind = self.step_count / 4000.0 * self.mods["weather"]       # modificateur de carte : météo plus ou moins changeante
        self.cloud_pos = self._wrap(self.cloud_pos + 0.8 * self.mods["weather"] * torch.tensor([math.cos(wind), 0.5 * math.sin(wind)], device=self.dev))
        dx = (self.coarse_xy[None, :, 0] - self.cloud_pos[:, None, 0]).abs()
        dy = (self.coarse_xy[None, :, 1] - self.cloud_pos[:, None, 1]).abs()
        dist = torch.hypot(torch.minimum(dx, C.WW - dx), torch.minimum(dy, C.WH - dy))
        rain = (dist < self.cloud_r[:, None] * 0.7).any(0).view(C.WH // 8, C.WW // 8)
        self.raining = rain.repeat_interleave(8, 0).repeat_interleave(8, 1).reshape(-1)
        self.dry[self.raining] = 0.0
        self.fire &= ~self.raining

    # ───────────────────────────── Gènes, espèces, naissances ─────────────────────────────
    def _genes(self, W1, diet, fur, size, wing, color, dino):
        """Vecteur de 14 nombres qui résume un individu ; la distance entre deux vecteurs = distance génétique."""
        return torch.cat([diet[:, None] * 3, fur[:, None], size[:, None], wing[:, None], color, dino[:, None].float() * 5,
                          W1.flatten(1) @ self.sig_proj], 1)

    def _genes_of(self, idx):
        return self._genes(self.W1[idx], self.diet[idx], self.fur[idx], self.size[idx], self.wing[idx], self.color[idx], self.dino[idx])

    @staticmethod
    def _cls_of(dino, diet):
        return torch.where(dino, 2, torch.where(diet > 0.65, 1, torch.where(diet > 0.35, 3, 0)))

    def cls(self):
        return self._cls_of(self.dino, self.diet)

    def _lerp(self, table):
        """Valeur par individu : interpolée entre herbivore et carnivore par le régime, fixe pour les dinosaures."""
        return torch.where(self.dino, table[2], table[0] + (table[1] - table[0]) * self.diet)

    @staticmethod
    def _clamp_color(c, cls):
        """La couleur mute librement dans la palette de la classe : pastels froids, roux, violets, bruns."""
        c = c.clamp(0.0, 1.0)
        r, g, b = c[:, 0], c[:, 1], c[:, 2]
        herb = torch.stack([r.clamp(min=0.35), g.clamp(min=0.55), b.clamp(min=0.65)], 1)
        carn = torch.stack([r.clamp(min=0.85), g.clamp(max=0.55), b.clamp(max=0.45)], 1)
        apex = torch.stack([r.clamp(0.45, 0.80), g.clamp(max=0.35), b.clamp(min=0.70)], 1)
        omni = torch.stack([r.clamp(0.55, 0.80), g.clamp(0.40, 0.60), b.clamp(max=0.35)], 1)
        k = cls[:, None]
        return torch.where(k == 0, herb, torch.where(k == 1, carn, torch.where(k == 2, apex, omni)))

    def _spawn_common(self, idx, k):
        d = self.dev
        self.ang[idx] = torch.rand(k, device=d) * math.tau
        self.alive[idx] = True
        self.age[idx] = 0
        self.water[idx] = 1.0
        self.sick[idx] = False
        self.immune[idx] = 0
        self.children[idx] = 0
        self.hid[idx] = 0.0
        self.gear[idx] = 0.0
        self.flee_until[idx] = 0
        self.played[idx] = False
        self.grace_until[idx] = 0
        self.z[idx] = 0.0                                           # on naît au sol ; les PV suivent la taille (voir _full_hp)

    def _full_hp(self, idx):
        self.hp[idx] = HP_PER_SIZE * self.size[idx]

    def _spawn_founders(self, idx, group, center=None, radius=0.0):
        """Crée des individus tirés des espèces fondatrices (groupe 0 herbivore, 1 carnivore, 2 dinosaure)."""
        k, d = idx.numel(), self.dev
        if k == 0:
            return
        first = torch.tensor([0, FOUNDERS[0], FOUNDERS[0] + FOUNDERS[1]], device=d)[group]
        f = first + (torch.rand(k, device=d) * torch.tensor(FOUNDERS, device=d)[group]).long()
        if center is None:
            # Sur la terre ferme : 16 tirages, le premier hors de l'eau (sur « continent », 38 % d'eau : 4 immigrants sur 10 s'y noyaient)
            c = torch.rand(k, 16, 2, device=d) * torch.tensor([C.WW, C.WH], device=d)
            land = self.biome[self._cell(c.view(-1, 2))].view(k, 16) != LAC
            p = c[torch.arange(k, device=d), land.int().argmax(1)]
            if self.lairs is not None:                              # carte : renards et dinosaures naissent près d'un repaire
                lair = self.lairs[torch.randint(len(self.lairs), (k,), device=d)]
                p = torch.where((group > 0)[:, None], lair + torch.randn(k, 2, device=d) * LAIR_RADIUS * C.WW / MAP_SIZE[0], p)
        else:
            p = torch.tensor(center, device=d) + torch.randn(k, 2, device=d) * radius
        self.pos[idx] = self._wrap(p)
        self._spawn_common(idx, k)
        self.energy[idx] = E_START
        self.dino[idx] = group == 2
        # Cousins des survivants : chacun copie un adulte sauvage bien nourri de son groupe, s'il y en a, sinon une espèce
        # fondatrice. Des cerveaux tirés au hasard mouraient en ~30 s : en ère glaciaire, la population ne tenait que par eux.
        donor = self._donors(group)
        has, dn = donor >= 0, donor.clamp(min=0)
        h3 = has[:, None, None]
        pick = lambda own, pool: torch.where(has, own[dn], pool)
        self.diet[idx] = (pick(self.diet, self.pool_gene[f, 0]) + torch.randn(k, device=d) * MUT_DIET).clamp(0, 1)
        self.fur[idx] = (pick(self.fur, self.pool_gene[f, 1]) + torch.randn(k, device=d) * MUT_GENE).clamp(0, 1)
        self.size[idx] = (pick(self.size, self.pool_gene[f, 2]) + torch.randn(k, device=d) * MUT_GENE).clamp(0.7, 1.3)
        self.wing[idx] = torch.where(group == 2, 0.0, (pick(self.wing, self.pool_gene[f, 3]) + torch.randn(k, device=d) * MUT_GENE).clamp(0, 1))
        self._full_hp(idx)
        self.color[idx] = self._clamp_color(torch.where(has[:, None], self.color[dn], self.pool_color[f]) + torch.randn(k, 3, device=d) * MUT_COLOR,
                                            self._cls_of(self.dino[idx], self.diet[idx]))
        self.gen[idx] = 0
        self.egg[idx] = 0
        self.species[idx] = pick(self.species, f + 1)
        self.owner[idx] = 0
        self.W1[idx] = torch.where(h3, self.W1[dn], self.pool_W1[f]) + torch.randn(k, N_IN, N_HID, device=d) * MUT_W
        self.Wr[idx] = torch.where(h3, self.Wr[dn], self.pool_Wr[f]) + torch.randn(k, N_HID, N_HID, device=d) * MUT_W * 0.5
        self.W2[idx] = torch.where(h3, self.W2[dn], self.pool_W2[f]) + torch.randn(k, N_HID, N_OUT, device=d) * MUT_W

    def _donors(self, group):
        """Pour chaque nouveau venu, un adulte sauvage (âge > IMMIG_ADULT) bien nourri de son groupe, au hasard ; -1 si aucun."""
        grp = torch.where(self.dino, 2, (self.diet > 0.5).long())
        ok = self.alive & (self.egg == 0) & (self.owner == 0) & (self.age > IMMIG_ADULT) & (self.energy > HUNGRY_E)
        donor = torch.full_like(group, -1)
        for g in range(3):
            m, wgt = group == g, (ok & (grp == g)).float()
            if bool(m.any()) and float(wgt.sum()) > 0:
                donor[m] = torch.multinomial(wgt, int(m.sum()), replacement=True)
        return donor

    def _spawn_children(self, idx, mother, father=None, sexual=None):
        """Naissance : avec deux parents, chaque poids du cerveau vient de l'un ou de l'autre ; puis mutations."""
        k, d = idx.numel(), self.dev
        if k == 0:
            return
        W1, Wr, W2 = self.W1[mother], self.Wr[mother], self.W2[mother]
        diet, fur, size, wing, color = self.diet[mother], self.fur[mother], self.size[mother], self.wing[mother], self.color[mother]
        if father is not None and bool(sexual.any()):
            s3 = sexual[:, None, None]
            W1 = torch.where(s3 & (torch.rand_like(W1) < 0.5), self.W1[father], W1)
            Wr = torch.where(s3 & (torch.rand_like(Wr) < 0.5), self.Wr[father], Wr)
            W2 = torch.where(s3 & (torch.rand_like(W2) < 0.5), self.W2[father], W2)
            diet = torch.where(sexual, (diet + self.diet[father]) / 2, diet)
            fur = torch.where(sexual, (fur + self.fur[father]) / 2, fur)
            size = torch.where(sexual, (size + self.size[father]) / 2, size)
            wing = torch.where(sexual, (wing + self.wing[father]) / 2, wing)
            color = torch.where((sexual & (torch.rand(k, device=d) < 0.5))[:, None], self.color[father], color)
        dino = self.dino[mother]
        # Vigueur hybride : parents éloignés, petit plus vigoureux ; seul ou consanguin, plus faible
        dist = (self._genes_of(mother) - self._genes_of(father if father is not None else mother)).norm(dim=1)
        both = sexual if sexual is not None else torch.zeros(k, dtype=torch.bool, device=d)
        self.energy[idx] *= torch.where(both & (dist > VIGOR_FAR), 1 + VIGOR, torch.where(~both | (dist < VIGOR_NEAR), 1 - VIGOR, 1.0))
        self.pos[idx] = self._wrap(self.pos[mother] + torch.randn(k, 2, device=d) * 1.5)
        self._spawn_common(idx, k)
        self.dino[idx] = dino
        mu = self.mods["mutation"]                                  # modificateur de carte, le même pour toutes les naissances
        self.diet[idx] = torch.where(dino, 1.0, (diet + torch.randn(k, device=d) * MUT_DIET * mu).clamp(0, 1))
        self.fur[idx] = (fur + torch.randn(k, device=d) * MUT_GENE * mu).clamp(0, 1)
        self.size[idx] = (size + torch.randn(k, device=d) * MUT_GENE * mu).clamp(0.7, 1.3)
        self.wing[idx] = torch.where(dino, 0.0, (wing + torch.randn(k, device=d) * MUT_GENE * mu).clamp(0, 1))
        self._full_hp(idx)
        cls = self._cls_of(dino, self.diet[idx])
        self.color[idx] = self._clamp_color(color + torch.randn(k, 3, device=d) * MUT_COLOR * mu, cls)
        self.gen[idx] = self.gen[mother] + 1
        self.egg[idx] = torch.where(dino, EGG_STEPS, 0)            # les dinosaures pondent : l'œuf éclot plus tard
        self.owner[idx] = self.owner[mother]
        self.W1[idx] = W1 + torch.randn_like(W1) * MUT_W * mu
        self.Wr[idx] = Wr + torch.randn_like(Wr) * MUT_W * 0.5 * mu
        self.W2[idx] = W2 + torch.randn_like(W2) * MUT_W * mu
        # Spéciation : un enfant trop éloigné du fondateur de son espèce en fonde une nouvelle
        sp = self.species[mother]
        g = self._genes_of(idx)
        far = ((g - self.sp_proto[sp]).norm(dim=1) > SPECIES_DIST).nonzero().squeeze(1)
        far = far[:max(0, SPECIES_MAX - self.next_species)]
        if far.numel():
            new = torch.arange(self.next_species, self.next_species + far.numel(), device=d)
            self.sp_proto[new], self.sp_parent[new], self.sp_birth[new] = g[far], sp[far], self.step_count
            self.sp_class[new], self.sp_color[new] = cls[far], self.color[idx][far]
            self.sp_seed[new] = torch.arange(self.sp_total, self.sp_total + far.numel(), device=d)
            self.sp_total += far.numel()
            sp = sp.clone()
            sp[far] = new
            self.next_species += far.numel()
        self.species[idx] = sp

    @staticmethod
    def _wrap(p):
        x = torch.remainder(p[:, 0], C.WW).clamp(max=C.WW - 1e-3)
        y = torch.remainder(p[:, 1], C.WH).clamp(max=C.WH - 1e-3)
        return torch.stack([x, y], 1)

    def _cell(self, pos):
        return pos[:, 1].long() * C.WW + pos[:, 0].long()

    def _count(self):
        """Grilles de densité (hors œufs) : servent aux capteurs du pas suivant."""
        cell = self._cell(self.pos)
        active = self.alive & (self.egg == 0)
        self.dens.zero_()
        self.dens[0].index_add_(0, cell, (active & ~self.dino & (self.diet < 0.5)).float())
        self.dens[1].index_add_(0, cell, (active & ~self.dino & (self.diet >= 0.5)).float())
        self.dens[2].index_add_(0, cell, (active & self.dino).float())

    # ───────────────────────────── Un pas de simulation ─────────────────────────────
    def step(self):
        d, N, dino, diet = self.dev, self.N, self.dino, self.diet
        is_egg = self.alive & (self.egg > 0)
        active = self.alive & ~is_egg
        mammal = active & ~dino
        plant_eff = torch.where(dino, 0.0, (1 - diet * 1.25).clamp(0, 1))          # ce qu'on tire des plantes
        meat_eff = torch.where(dino, 1.0, ((diet - 0.2) * 1.25).clamp(0, 1))       # ce qu'on tire de la viande
        # 1) Capteurs : champs lissés sondés par 3 antennes (gauche, face, droite)
        fields = torch.cat([self.food[None], self.dens, self.meat[None]]).view(1, 5, C.WH, C.WW)
        blur = F.avg_pool2d(F.pad(fields, (3, 3, 3, 3), mode="circular"), 7, stride=1).view(5, -1)
        food_blur = blur[0]
        a = self.ang[:, None] + self.probe_off                                  # [N,3]
        px = torch.remainder(self.pos[:, 0:1] + PROBE_DIST * torch.cos(a), C.WW).long().clamp(max=C.WW - 1)
        py = torch.remainder(self.pos[:, 1:2] + PROBE_DIST * torch.sin(a), C.WH).long().clamp(max=C.WH - 1)
        probe = (py * C.WW + px).view(-1)
        s = blur[:, probe].view(5, N, 3)                                        # [champ, agent, antenne]
        x = torch.cat([
            plant_eff[:, None] * s[0] + meat_eff[:, None] * torch.tanh(s[4] * 2.0),   # à manger : plantes et/ou charognes, selon le régime
            torch.tanh(s[1] * 12.0),                # mammifères herbivores
            torch.tanh(s[2] * 12.0),                # mammifères carnivores
            torch.tanh(s[3] * 12.0),                # dinosaures
            self.water_scent[probe].view(N, 3),     # odeur de l'eau
            (self.energy / 100.0)[:, None],
            self.water[:, None],                    # hydratation
            self.z[:, None],                        # altitude
            torch.rand(N, 1, device=d) * 2 - 1,     # bruit : permet l'exploration
            torch.ones(N, 1, device=d),             # biais
        ], 1)
        # 2) Cerveau récurrent : la couche cachée reçoit aussi son propre état précédent (mémoire)
        h = torch.tanh(torch.bmm(x[:, None, :], self.W1) + torch.bmm(self.hid, self.Wr))
        o = torch.tanh(torch.bmm(h, self.W2)).squeeze(1)                        # [N,3] rotation, poussée, monter / descendre
        self.hid = h * active[:, None, None]
        flee = self.flee_until > self.step_count                                # cri d'alerte : fuite au virage et à la vitesse
        diff = torch.remainder(self.flee_ang - self.ang + math.pi, math.tau) - math.pi   # ordinaires, puis le cerveau reprend
        o = torch.where(flee[:, None], torch.stack([(diff / MAX_TURN).clamp(-1, 1), diff.cos().clamp(min=0) * 1.3 - 0.3, o[:, 2]], 1), o)
        for i, c in list(self.controls.items()):                                # créatures incarnées : le joueur remplace le cerveau
            turn, thrust = c[0], c[1]
            if len(c) > 3 and c[3] is not None and thrust > 0:                  # direction absolue (haut = nord) : la créature
                diff = (c[3] - float(self.ang[i]) + math.pi) % math.tau - math.pi   # s'y tourne en gardant de l'élan : elle
                turn = max(-PLAYER_TURN, min(PLAYER_TURN, diff / MAX_TURN))     # décrit une courbe au lieu de piler sur place.
                thrust *= 0.35 + 0.65 * max(0.0, math.cos(diff))                # Exception annoncée (aide) : virage x1,5 au joueur
            o[i, 0], o[i, 1], o[i, 2] = turn, thrust * 2 - 1, self.lift.get(i, 0.0)   # sans consigne : garde son altitude
            c[2] -= 1
            if c[2] <= 0:
                c[0] = c[1] = 0.0                                               # plus de touche : on s'arrête
        self.last_x, self.last_h, self.last_o = x, h, o
        # 3) Vol : seules les ailes au-delà de WING_MIN décollent ; énergie basse = descente forcée. Au-dessus d'une montagne,
        #    un plancher d'altitude (évitement du relief), sauf atterrissage forcé.
        here = self._cell(self.pos)
        can_fly = active & (self.wing > WING_MIN) & (self.energy > FLY_LOW_E)
        floor = torch.where((self.biome[here] == MONTAGNE) & (self.z > 0), MOUNT_FLOOR, 0.0)
        self.z = torch.where(can_fly, torch.maximum(self.z + o[:, 2] * CLIMB, floor).clamp(max=1.0), (self.z - CLIMB).clamp(min=0.0))
        fly = self.z > 0
        ground = active & ~fly
        # 4) Mouvement. Le terrain freine (pas en vol) ; le coût dépend de la taille et de la fourrure face au climat
        swimming = (self.biome[here] == LAC) & ~fly
        swim_speed = torch.where(swimming, self._lerp(self.k_swim_speed), 1.0)
        swim_cost = torch.where(swimming, self._lerp(self.k_swim_cost) * (1 + 0.5 * self.fur), 1.0)
        terrain = torch.where(fly, 1.0 + FLY_SPEED * self.wing, self.speed_mul[here] * swim_speed)
        speed = (o[:, 1] + 1) * 0.5 * self._lerp(self.k_speed) * terrain * active
        self.ang = torch.remainder(self.ang + o[:, 0] * MAX_TURN, math.tau)
        self.pos = self._wrap(self.pos + speed[:, None] * torch.stack([torch.cos(self.ang), torch.sin(self.ang)], 1))
        clim = self.clim[here]
        fur_cost = torch.where(clim == 1, (1.6 - 0.8 * self.fur) * (1 - 0.12 * self.gear[:, 1]), torch.where(clim == 2, 0.8 + 0.8 * self.fur, 1.0))
        # Règle de Bergmann : un grand corps perd moins de chaleur (avantage au froid) mais la dissipe mal (surchauffe au désert)
        bergmann = torch.where(clim == 1, 1 + BERGMANN * (1 - self.size), torch.where(clim == 2, 1 + BERGMANN * (self.size - 1), 1.0))
        rest = torch.where((o[:, 1] + 1) * 0.5 < REST_THRUST, 1 - REST_SAVE, 1.0)     # au repos : métabolisme de base réduit
        self.energy -= (self._lerp(self.k_cost) * self.size * fur_cost * bergmann * rest * torch.where(fly, 1.0, self.cost_mul[here]) * swim_cost
                        + COST_MOVE * speed * speed + WING_UPKEEP * self.wing
                        + FLY_COST * self.size ** 2 / self.wing.clamp(min=WING_MIN) * fly) * active * ENERGY_PACE
        under = torch.zeros(N, dtype=torch.bool, device=d)
        if self.storm is not None:                                              # blizzard : le même pour tous ceux qui sont dessous
            sx, sy, sr, until = self.storm
            if self.step_count >= until:
                self.storm = None
            else:
                under = active & (self.torus_dist(self.pos[:, 0], self.pos[:, 1], sx, sy) < sr)
                self.energy -= STORM_COST * (1 - 0.8 * self.fur) * (1 + BERGMANN * (1 - self.size)) * under * ENERGY_PACE
        self.age += 1
        cell = self._cell(self.pos)
        # 5) Soif : on boit au bord de l'eau ou sous la pluie, au sol seulement ; à sec, on perd de l'énergie
        self.water -= THIRST_RATE * torch.where(clim == 2, 2.0, 1.0) * (1 - 0.15 * self.gear[:, 2]) * active
        self.water = torch.where((self.near_water[cell] | self.raining[cell]) & ground, 1.0, self.water.clamp(min=0))
        self.energy -= THIRST_COST * ((self.water <= 0) & active) * ENERGY_PACE
        # 6) Brouter (au sol) : la cellule est partagée entre ceux qui mangent des plantes
        grazer = mammal & ~fly & (plant_eff > 0)
        n_here = torch.zeros(C.WW * C.WH, device=d).index_add_(0, cell, grazer.float())
        eat = torch.minimum(torch.full((N,), BITE, device=d),
                            (self.food[cell] - FOOD_FLOOR).clamp(min=0) / n_here[cell].clamp(min=1)) * grazer
        self.food.index_add_(0, cell, -eat)
        self.energy += eat * FOOD_ENERGY * plant_eff * ENERGY_PACE
        # 7) Charognes (au sol) : partagées entre ceux qui mangent de la viande
        scavenger = ground & (meat_eff > 0)
        n_scav = torch.zeros(C.WW * C.WH, device=d).index_add_(0, cell, scavenger.float())
        scav = torch.minimum(torch.full((N,), CARRION_BITE, device=d), self.meat[cell] / n_scav[cell].clamp(min=1)) * scavenger
        self.meat.index_add_(0, cell, -scav)
        self.energy += scav * meat_eff * ENERGY_PACE
        # 8) Chasse dans la cellule de chasse. Force de chasse = somme des appétits carnés des mammifères présents ;
        #    proies = mammifères plutôt herbivores (régime < 0,5) et œufs. Les dinosaures chassent tous les mammifères.
        #    Deux couches qui ne se mêlent pas : au sol, et en vol (seul un volant attaque un volant). Une morsure retire
        #    des PV ; la proie meurt à 0 PV. Les œufs et les morsures de dinosaure tuent d'un coup (BITE_APEX > 130 PV),
        #    sauf la créature incarnée (PLAYER_BITE, PLAYER_GRACE).
        hcell = (self.pos[:, 1] / HUNT).long() * (C.WW // HUNT) + (self.pos[:, 0] / HUNT).long()
        zeros = torch.zeros((C.WW // HUNT) * (C.WH // HUNT), device=d)
        hunt = meat_eff * (mammal & (diet >= 0.35)) + 0.4 * self.gear[:, 0] * mammal    # une lance fait de n'importe qui un chasseur
        pack = torch.where(fly, zeros.index_add(0, hcell, hunt * fly)[hcell], zeros.index_add(0, hcell, hunt * ~fly)[hcell])
        na = zeros.index_add(0, hcell, (active & dino).float())[hcell] * ~fly   # les dinosaures n'ont pas d'ailes
        if self.cover is None:
            self.cover = self._cover_map()
        self.hidden = active & ~fly & (self.food[self.cover[0][cell]] >= self.cover[1][cell])   # même règle pour tous, joueur compris
        unseen = 1 - HIDE * self.hidden
        vuln = torch.where(is_egg, 0.5, 1.6 - 0.6 * self.size)                  # face aux dinosaures, les gros s'en tirent mieux
        by_apex = mammal & (torch.rand(N, device=d) < (1 - (1 - KILL_APEX) ** na) * vuln * unseen)
        bitten = ((mammal & (diet < 0.5) & ~by_apex) | is_egg) \
            & (torch.rand(N, device=d) < (1 - (1 - KILL_PROB) ** (pack - hunt).clamp(min=0)) * torch.where(is_egg, 0.25, 1.0) * unseen)
        bite = BITE_APEX * by_apex + torch.where(is_egg, BITE_APEX, BITE_CARN) * bitten
        # Créature incarnée (exception annoncée) : morsure plafonnée, puis un répit ; masques de taille fixe
        bite = torch.where(self.played, torch.minimum(bite, PLAYER_BITE * HP_PER_SIZE * self.size), bite) \
            * ~(self.played & (self.grace_until > self.step_count))
        self.grace_until = torch.where(self.played & (bite > 0), self.step_count + PLAYER_GRACE, self.grace_until)
        self.hp -= bite
        killed = (by_apex | bitten) & (self.hp <= 0)
        e = torch.where(is_egg, EGG_MEAT, self.energy.clamp(min=0))
        meat_a = zeros.index_add(0, hcell, MEAT_APEX * e * (by_apex & killed))
        meat_g = zeros.index_add(0, hcell, MEAT_FRAC * e * (bitten & killed & ~fly))
        meat_f = zeros.index_add(0, hcell, MEAT_FRAC * e * (bitten & killed & fly))
        self.energy += (meat_a[hcell] / na.clamp(min=1) * (active & dino)
                        + torch.where(fly, meat_f[hcell], meat_g[hcell]) * hunt / pack.clamp(min=1e-6)) * ENERGY_PACE
        self.energy.clamp_(max=E_MAX)
        # Régénération lente des PV, si l'on mange à sa faim
        self.hp = torch.minimum(self.hp + HP_REGEN * (active & (self.energy > HP_REGEN_E)), HP_PER_SIZE * self.size)
        # 9) Épidémie : contagion dans la cellule de chasse, guérison puis immunité temporaire
        if self.plague_on:
            ns = zeros.index_add(0, hcell, (self.sick & active).float())[hcell]
            catch = active & ~self.sick & (self.immune < self.step_count) & (torch.rand(N, device=d) < 1 - (1 - PLAGUE_SPREAD) ** ns)
            heal = self.sick & (torch.rand(N, device=d) < PLAGUE_RECOVER)
            self.immune[heal] = self.step_count + PLAGUE_IMMUNE
            self.sick = (self.sick | catch) & ~heal
            self.energy -= PLAGUE_COST * (self.sick & active) * ENERGY_PACE
            if self.step_count % 25 == 0:
                self.plague_on = bool((self.sick & self.alive).any())
        # 10) Incendie : se propage de proche en proche tant qu'il y a de la végétation, s'éteint sur l'eau, la neige, sous la pluie
        if self.fire_on:
            near = (F.max_pool2d(F.pad(self.fire.float().view(1, 1, C.WH, C.WW), (1, 1, 1, 1), mode="circular"), 3, stride=1) > 0).view(-1)
            ignite = near & (self.food > 0.12) & (self.biome != LAC) & ~self.snow & ~self.raining \
                & (torch.rand(C.WW * C.WH, device=d) < FIRE_SPREAD * (0.3 + self.food) * (1 + self.dry))
            self.fire |= ignite
            self.food -= FIRE_BURN * self.fire
            out = self.fire & (self.food <= FOOD_FLOOR + 0.02)
            self.dry[out] = 1.0                                                 # sol calciné : la repousse sera lente
            self.fire &= ~out
            self.hp -= FIRE_DAMAGE * (self.fire[cell] & self.alive & ~fly)          # en vol, on passe au-dessus des flammes
            if self.step_count % 10 == 0:
                self.fire_on = bool(self.fire.any())
        # 11) Mort : prédation, famine, soif, feu, maladie, vieillesse. Ce qui n'est pas mangé laisse une carcasse
        old = (self.age > MAX_AGE) & (torch.rand(N, device=d) < 0.01)
        died = self.alive & ~killed & ((self.energy <= 0) | (self.hp <= 0) | old)
        self.meat.index_add_(0, cell, CARCASS * self.size * died + (1 - MEAT_FRAC) * 0.3 * e * killed)
        # Trace de mort : cause et direction (prédation : élan moyen des chasseurs de la cellule de chasse ; sinon, cap de la
        # victime). Un PV nul sans morsure mortelle vient du feu. Une énergie nulle n'a qu'une cause affichée, dans l'ordre
        # de config : noyade (morte dans l'eau), maladie, froid (sous le blizzard), soif (à sec), sinon faim.
        push = (hunt + (active & dino)) * speed
        pred_dir = torch.atan2(zeros.index_add(0, hcell, push * torch.sin(self.ang)), zeros.index_add(0, hcell, push * torch.cos(self.ang)))[hcell]
        spent = torch.where((self.biome[cell] == LAC) & ~fly, DEATH_DROWN, torch.where(self.sick, DEATH_SICK, torch.where(
            under, DEATH_COLD, torch.where(self.water <= 0, DEATH_THIRST, DEATH_HUNGER))))
        cause = torch.where(killed, torch.where(is_egg, DEATH_EGG, DEATH_PRED), torch.where(self.hp <= 0, DEATH_FIRE, torch.where(self.energy <= 0, spent, DEATH_OLD)))
        self._mark_death(killed | died, cause, torch.where(killed, pred_dir, self.ang))
        self.alive &= ~killed & ~died
        self.egg = (self.egg - 1).clamp(min=0)                                  # incubation
        # 12) Reproduction, au sol. Une créature incarnée ne se reproduit pas d'elle-même : c'est le joueur qui choisit (World.mate)
        steered = torch.zeros(N, dtype=torch.bool, device=d)
        if self.controls:
            steered[torch.tensor(list(self.controls), device=d)] = True
        free = self._reproduce(ground & self.alive & ~steered, hcell)
        # 13) Immigration : maintient le plancher de population et quelques prédateurs de chaque sorte
        sc = SCENARIOS[self.scenario]
        n = min(max(self.min_agents - (N - free.numel()), 0), max(1, self.min_agents // 200), free.numel())
        if n:
            self._spawn_founders(free[:n], torch.zeros(n, dtype=torch.long, device=d))
            free = free[n:]
        if self.step_count % 50 == 0:
            if sc.get("predators", True):
                floors = ((1, int((mammal & (diet > 0.65)).sum()), N // 200, max(1, N // 400)),     # moitié moins de proies, moitié moins de prédateurs
                          (2, int((active & dino).sum()), int(N // 800 * sc.get("dinos", 1.0)), max(1, N // 1200)))
                for group, count, floor, n in floors:
                    if count < floor and free.numel() >= n:
                        self._spawn_founders(free[:n], torch.full((n,), group, device=d))
                        free = free[n:]
            self._climate()
        if self.step_count % 10 == 0:
            self._weather()
        # 14) Repousse (freinée par la sécheresse, aidée par la pluie), décomposition des charognes
        self.food += (GROW_BASE + GROW_SPREAD * food_blur) * self.fert * (1 - 0.9 * self.dry) * (1 + 1.5 * self.raining) * (1 - self.food)
        for wv in self.waves:                   # Manne, Pluie : la végétation pousse en anneau qui s'élargit depuis le centre
            cx, cy, r, kind, front = wv          # (masque sur toute la grille, de taille fixe : portable en compute shader)
            dist = self.torus_dist(self.cell_x, self.cell_y, cx, cy)
            ring = (dist < min(front + WAVE_SPEED, r)) & (dist >= front) & (self.biome != LAC)
            self.food = torch.where(ring, 1.0 if kind == "FOOD" else (self.food + 0.4).clamp(max=1.0), self.food)
            wv[4] = front + WAVE_SPEED
        self.waves = [wv for wv in self.waves if wv[4] < wv[2]]
        self.food.clamp_(0.0, 1.0)
        self.dry *= 0.9985
        self.meat *= CARRION_DECAY
        self._count()
        self.step_count += 1
        if self.step_count % 20 == 0:
            self._meta()

    def _reproduce(self, active, hcell):
        """Reproduction sexuée si un partenaire compatible est dans la cellule (le plus vigoureux), sinon division, plus coûteuse."""
        d, N = self.dev, self.N
        free = (~self.alive).nonzero().squeeze(1)
        thr = self._lerp(self.k_repro)
        parents = (active & (self.energy > thr)).nonzero().squeeze(1)
        if not parents.numel() or not free.numel():
            return free
        ar = torch.arange(N, device=d)
        cand = active & (self.energy > 0.6 * thr)                               # partenaires disponibles
        key = hcell * 4 + self.cls()
        prio = torch.where(cand, (self.energy * 100).long() * N + ar, -1)
        size = (C.WW // HUNT) * (C.WH // HUNT) * 4
        top1 = torch.full((size,), -1, dtype=torch.long, device=d).scatter_reduce_(0, key, prio, "amax")
        is_top = cand & (prio == top1[key])
        top2 = torch.full((size,), -1, dtype=torch.long, device=d).scatter_reduce_(0, key, torch.where(is_top, -1, prio), "amax")
        best = torch.where(is_top, top2[key], top1[key])[parents]               # le meilleur de la cellule, hormis soi-même
        father = best.clamp(min=0) % N
        sexual = (best >= 0) & ((self._genes_of(parents) - self._genes_of(father)).norm(dim=1) < MATE_DIST)
        go = sexual | (self.energy[parents] > thr[parents] * SOLO_FACTOR)
        parents, father, sexual = parents[go], father[go], sexual[go]
        k = min(parents.numel(), free.numel())
        if not k:
            return free
        if parents.numel() > k:
            pick = torch.randperm(parents.numel(), device=d)[:k]
            parents, father, sexual = parents[pick], father[pick], sexual[pick]
        self.energy[parents] *= 0.5
        self.energy[free[:k]] = self.energy[parents]
        self.energy[father[sexual]] *= 1 - SEX_COST
        self.children.index_add_(0, torch.cat([parents, father[sexual]]), torch.ones(k + int(sexual.sum()), dtype=torch.long, device=d))
        self._spawn_children(free[:k], parents, father, sexual)
        return free[k:]

    # ───────────────────────────── Courbes, espèces, défis, sauvegarde ─────────────────────────────
    def stats(self):
        """Génération max, effectifs [herbivores, carnivores, dinosaures, omnivores], œufs."""
        active = self.alive & (self.egg == 0)
        counts = torch.bincount(self.cls()[active], minlength=4).tolist()
        return int((self.gen * self.alive).max()), counts, int((self.alive & (self.egg > 0)).sum())

    def _goal(self, i):
        return (3000, 40, max(4, self.N // 200), 75, int(self.N * 0.3), 12)[i]

    def _progress(self):
        gmax, counts, _ = self.stats()
        if self.chal == 0:
            return self.coexist
        if self.chal == 1:
            return gmax
        if self.chal == 2:
            return counts[2]
        if self.chal == 3:      # il faut au moins 10 lapins sur la neige pour que la moyenne ait un sens
            m = self.alive & (self.cls() == 0) & self.snow[self._cell(self.pos)]
            return int(self.fur[m].mean() * 100) if int(m.sum()) >= 10 else 0
        if self.chal == 4:
            return sum(counts)
        return self.n_species

    def _meta(self):
        """Toutes les 20 pas : historique, recensement des espèces, avancement du défi en cours."""
        _, counts, _ = self.stats()
        self.history = (self.history + [counts])[-SPARK_LEN:]
        self.coexist = self.coexist + 20 if min(counts[:3]) > 0 else 0
        per = torch.bincount(self.species[self.alive], minlength=self.next_species)
        if self.next_species > SPECIES_MAX - 512:                   # table presque pleine : on retire les espèces éteintes
            self._compact_species(per)
            per = torch.bincount(self.species[self.alive], minlength=self.next_species)
        self.n_species = int((per > 0).sum())
        top = torch.topk(per, min(14, per.numel()))
        seed_of = lambda s: int(self.sp_seed[s]) if s >= 0 else -1
        self.species_list = [
            dict(id=seed_of(s), name=species_name(seed_of(s), int(self.sp_class[s])), n=n, parent=seed_of(int(self.sp_parent[s])),
                 cls=int(self.sp_class[s]), age=self.step_count - int(self.sp_birth[s]),
                 rgb=[int(v * 255) for v in self.sp_color[s].tolist()])
            for n, s in zip(top.values.tolist(), top.indices.tolist()) if n > 0]
        if self.chal < len(CHALLENGES) and self._progress() >= self._goal(self.chal):
            self.notice = "DÉFI RÉUSSI : " + CHALLENGES[self.chal] % self._goal(self.chal)
            self.chal += 1

    def _compact_species(self, per):
        """Renumérote les espèces vivantes de 1 à n ; les éteintes libèrent leur place (les noms, liés au numéro de série, ne changent pas)."""
        d = self.dev
        live = torch.zeros(SPECIES_MAX, dtype=torch.bool, device=d)
        live[:per.numel()] = per > 0
        live[0] = False
        old = live.nonzero().squeeze(1)
        n = old.numel()
        remap = torch.zeros(SPECIES_MAX, dtype=torch.long, device=d)
        remap[old] = torch.arange(1, n + 1, device=d)
        parent = self.sp_parent[old]
        parent = torch.where((parent >= 0) & live[parent.clamp(min=0)], remap[parent.clamp(min=0)], -1)
        for name in ("sp_proto", "sp_birth", "sp_class", "sp_color", "sp_seed"):
            table = getattr(self, name)
            new = torch.zeros_like(table)
            new[1:n + 1] = table[old]
            setattr(self, name, new)
        self.sp_parent = torch.zeros_like(self.sp_parent)
        self.sp_parent[1:n + 1] = parent
        self.species = remap[self.species]
        self.next_species = n + 1

    def stats_row(self):
        """Une ligne de l'export CSV."""
        gmax, counts, eggs = self.stats()
        a = self.alive & ~self.dino
        mean = lambda t: round(float(t[a].mean()), 3) if bool(a.any()) else 0
        return [self.step_count, *counts, eggs, self.n_species, gmax, mean(self.diet), mean(self.fur), mean(self.size)]

    def save(self, path):
        state = {k: getattr(self, k) for k in STATE_KEYS}
        state.update(meta=[C.WW, C.WH, self.N, N_IN, N_OUT, self.step_count, self.chal, self.coexist, self.next_species, self.scenario, self.sp_total],
                     history=self.history, map=self.map_id)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)                             # écriture atomique : jamais de sauvegarde à moitié écrite
        return "SAUVEGARDE faite au pas %d (%s)" % (self.step_count, path)

    def _place_sites(self):
        """Emplacements des végétaux : treillis en quinconce avec un peu de désordre ; espèce selon le biome. Pas de 8 x 6,4 unités :
        au zoom de départ, un buisson fait ~13 unités de large. Les arbres (sortes 4 et 5), plus larges, un sur quatre."""
        d = self.dev
        gx, gy = C.WW // 8, C.WH * 5 // 32
        iy, ix = torch.meshgrid(torch.arange(gy, device=d), torch.arange(gx, device=d), indexing="ij")
        site = torch.stack([(ix + 0.5 * (iy % 2) + 0.25) * (C.WW / gx), (iy + 0.5) * (C.WH / gy)], -1).view(-1, 2)
        self.site_pos = self._wrap(site + torch.rand_like(site) * 4.8 - 2.4)
        mix = self.plant_mix[self.biome[self._cell(self.site_pos)]]
        mix[:, 4:] *= 4 * ((ix % 2 == 0) & (iy % 2 == 0)).reshape(-1, 1)   # arbres sur un emplacement sur 4 : clairières lisibles
        self.site_kind = torch.multinomial(mix + 1e-6, 1).squeeze(1)
        self.site_accent = self.plant_accents[torch.randint(len(PLANT_ACCENTS), (len(site),), device=d)]
        self.site_cell = self.cover = None

    def _cover_map(self):
        """Pour chaque cellule : la cellule du plant qui la couvre et l'herbe qu'il y faut pour qu'il soit dessiné assez grand
        (inf : pas de cachette). Hors du pas : les plants ne bougent pas. Les sortes de HIDE_PLANTS écrites en dernier l'emportent."""
        cells = torch.arange(C.WW * C.WH, device=self.dev)
        need = torch.full((C.WW * C.WH,), float("inf"), device=self.dev)
        for kind, r, food in HIDE_PLANTS:
            p = self.site_pos[self.site_kind == kind]
            n = int(r)
            for dx in range(-n, n + 1):
                for dy in range(-n, n + 1):
                    if dx * dx + dy * dy <= r * r:
                        c = self._cell(self._wrap(p + torch.tensor([dx, dy], device=self.dev, dtype=p.dtype)))
                        cells[c] = self._cell(p)
                        need[c] = food
        return cells, need

    def load(self, path):
        try:
            state = torch.load(path, map_location=self.dev, weights_only=True)
        except FileNotFoundError:
            return "CHARGEMENT : aucune sauvegarde (%s)" % path
        except Exception as err:
            return "CHARGEMENT impossible : %s" % type(err).__name__
        if not isinstance(state, dict) or list(state.get("meta", []))[:3] != [C.WW, C.WH, self.N]:
            return "CHARGEMENT refusé : sauvegarde incomplète ou d'une autre taille de monde"
        if list(state["meta"])[3:5] != [N_IN, N_OUT] or len(state["meta"]) != 11 or "history" not in state \
                or any(k not in state for k in STATE_KEYS):
            return "CHARGEMENT refusé : sauvegarde d'une ancienne version (avant les ailes et les points de vie) : R pour un monde neuf"
        name = state.get("map", RANDOM)                             # départs, repaires et réglages de la carte sauvée
        try:
            self.set_map(name if isinstance(name, str) else RANDOM)
        except (OSError, ValueError):
            return "CHARGEMENT refusé : la carte « %s » de cette sauvegarde n'est plus dans maps/" % name
        for k in STATE_KEYS:
            setattr(self, k, state[k])
        self.gear.zero_()
        self.flee_until.zero_()
        self.step_count, self.chal, self.coexist, self.next_species, self.scenario, self.sp_total = state["meta"][5:]
        self.history = state["history"]
        self.craters, self.notice, self.storm, self.waves, self.scars = [], "", None, [], []
        self._gore_reset()
        self.controls.clear()
        self.lift.clear()
        self.fire_on, self.plague_on = bool(self.fire.any()), bool(self.sick.any())
        self._terrain()
        if len(self.site_pos) != (C.WW // 8) * (C.WH * 5 // 32):     # sauvegarde d'avant les grands végétaux : nouveau treillis
            self._place_sites()
        self._weather()
        self._count()
        self._meta()
        return "CHARGEMENT : monde repris au pas %d" % self.step_count

    def _gore_reset(self):
        """Traces de mort par cellule (affichage) : pas de la mort, cause (0 = aucune), direction. Une case de plus à la fin
        sert de poubelle : les vivants y écrivent, ce qui garde des écritures de taille fixe (pas de nonzero dans le pas)."""
        n = C.WW * C.WH + 1
        self.gore_t = torch.full((n,), -GORE_STEPS, dtype=torch.long, device=self.dev)
        self.gore_kind = torch.zeros(n, dtype=torch.uint8, device=self.dev)
        self.gore_dir = torch.zeros(n, device=self.dev)
        self.gore_loot = torch.zeros(n, dtype=torch.bool, device=self.dev)          # le butin de la trace est encore là
        self.death_cause = torch.zeros(self.N, dtype=torch.uint8, device=self.dev)   # par créature : cause de sa dernière mort

    def _mark_death(self, dead, cause, ang):
        tgt = torch.where(dead, self._cell(self.pos), C.WW * C.WH)
        self.gore_t[tgt] = self.step_count
        self.gore_kind[tgt] = cause.to(torch.uint8) if torch.is_tensor(cause) else cause
        self.gore_dir[tgt] = ang
        self.gore_loot[tgt] = True
        self.death_cause = torch.where(dead, torch.as_tensor(cause, device=self.dev).to(torch.uint8), self.death_cause)

    # ───────────────────────────── Événements divins ─────────────────────────────
    def torus_dist(self, x, y, cx, cy):
        dx, dy = (x - cx).abs(), (y - cy).abs()
        return torch.hypot(torch.minimum(dx, C.WW - dx), torch.minimum(dy, C.WH - dy))

    def _disc_cells(self, cx, cy, r):
        """Cellules à moins de r de (cx, cy) : on ne calcule que sur un carré local, pas sur tout le monde."""
        d = self.dev
        n = int(r) + 1
        off = torch.arange(-n, n + 1, device=d)
        ys, xs = torch.meshgrid(off, off, indexing="ij")
        m = (xs * xs + ys * ys) < r * r
        cells = ((int(cy) + ys[m]) % C.WH) * C.WW + (int(cx) + xs[m]) % C.WW
        mask = torch.zeros(C.WW * C.WH, dtype=torch.bool, device=d)
        mask[cells] = True
        return mask

    def near(self, cx, cy, r):
        return self.alive & (self.torus_dist(self.pos[:, 0], self.pos[:, 1], cx, cy) < r)

    def _inject(self, group, k, cx, cy):
        """Lâche k prédateurs autour d'un point : clones mutés de ceux qui existent, sinon fondateurs."""
        d = self.dev
        free = (~self.alive).nonzero().squeeze(1)
        if free.numel() < k:       # monde plein : on remplace des herbivores au hasard
            herb = (self.alive & (self.cls() == 0)).nonzero().squeeze(1)
            free = torch.cat([free, herb[torch.randperm(herb.numel(), device=d)[:k - free.numel()]]])
        idx = free[:k]
        self.alive[idx] = False
        self.death_cause[idx] = 0                                   # remplacée, pas morte : aucune cause à annoncer
        src = (self.alive & (self.egg == 0) & (self.cls() == group)).nonzero().squeeze(1)
        if src.numel():
            self._spawn_children(idx, src[torch.randint(src.numel(), (idx.numel(),), device=d)])
            self.pos[idx] = self._wrap(torch.tensor([cx, cy], device=d) + torch.randn(idx.numel(), 2, device=d) * 3)
            self.energy[idx] = E_START * 1.5
            self.egg[idx] = 0
            self.owner[idx] = 0
        else:
            self._spawn_founders(idx, torch.full((idx.numel(),), group, device=d), (cx, cy), 3.0)
        self._count()
        return idx.numel()

    # ───────────────────────────── Lignées des joueurs ─────────────────────────────
    def lineage(self, lid):
        """Membres actifs d'une lignée et leur centre (moyenne circulaire : le monde est un tore)."""
        m = self.alive & (self.egg == 0) & (self.owner == lid)
        n = int(m.sum())
        if not n:
            return 0, None
        size = torch.tensor([C.WW, C.WH], device=self.dev, dtype=torch.float32)
        a = self.pos[m] * (math.tau / size)
        c = torch.remainder(torch.atan2(torch.sin(a).mean(0), torch.cos(a).mean(0)), math.tau) * size / math.tau
        return n, (float(c[0]), float(c[1]))

    def good_spot(self, tries=256):
        """Un endroit fertile hors de l'eau, pour poser une lignée de départ (sur une carte : un de ses points de départ)."""
        if self.starts is not None:
            x, y = self.starts[int(torch.randint(len(self.starts), (1,)))].tolist()
            return x, y
        cells = torch.randint(C.WW * C.WH, (tries,), device=self.dev)
        score = torch.where(self.biome[cells] == LAC, -1.0, self.fert[cells] + 0.5 * self.food[cells])
        c = int(cells[int(score.argmax())])
        return c % C.WW + 0.5, c // C.WW + 0.5

    def quest_points(self, x, y):
        """Point de passage et Sanctuaire de la quête, pour une lignée partie de (x, y) : ceux de la carte (.json, en pixels de
        MAP_SIZE), sinon deux endroits fertiles hors de l'eau, tirés au hasard : le passage à 30-40 % de la largeur du monde,
        le Sanctuaire au plus loin (45 % et plus : sur un tore, rien n'est à plus de 56 %) et à 20 % au moins du passage."""
        q = self.info.get("quest")
        if q:
            return tuple((q[k][0] * C.WW / MAP_SIZE[0], q[k][1] * C.WH / MAP_SIZE[1]) for k in ("waypoint", "sanctuary"))
        cells = torch.randint(C.WW * C.WH, (4096,), device=self.dev)
        cx, cy = (cells % C.WW).float() + 0.5, (cells // C.WW).float() + 0.5
        b = self.biome[cells]
        score = torch.where(b == LAC, -2.0, torch.where((b == PRAIRIE) | (b == FORET), self.fert[cells], -1.0))
        far = self.torus_dist(cx, cy, x, y) / C.WW

        def pick(ok):                       # le meilleur endroit dans la bande, à défaut le meilleur ailleurs
            k = int(torch.where(ok, score, score - 10).argmax())
            return float(cx[k]), float(cy[k])
        wp = pick((far >= 0.30) & (far <= 0.40))
        return wp, pick((far >= 0.45) & (self.torus_dist(cx, cy, *wp) / C.WW >= 0.20))

    def found_lineage(self, lid, cx, cy, k):
        """Pose k herbivores fondateurs autour de (cx, cy), tous de la lignée lid."""
        idx = (~self.alive).nonzero().squeeze(1)[:k]
        self._spawn_founders(idx, torch.zeros(idx.numel(), dtype=torch.long, device=self.dev), (cx, cy), 4.0)
        self.owner[idx] = lid
        self._count()
        return idx.numel()

    def adopt_herd(self, lid, k):
        """Le joueur adopte un troupeau existant : les k herbivores vigoureux et sans maître les plus regroupés.
        Leurs cerveaux ont déjà passé la sélection, contrairement à des fondateurs neufs."""
        d = self.dev
        # Seuil 30 (pas 50) : en ère glaciaire, à 50 il ne restait souvent que 1 à 4 candidats (télémétrie, 9 parties)
        anywhere = self.alive & (self.egg == 0) & (self.cls() == 0) & (self.owner == 0) & (self.energy > 30)
        cand = anywhere.clone()
        if self.starts is not None:                                 # carte : le troupeau se centre sur la zone de départ
            dx = (self.pos[:, None, 0] - self.starts[None, :, 0]).abs()
            dy = (self.pos[:, None, 1] - self.starts[None, :, 1]).abs()
            near = torch.hypot(torch.minimum(dx, C.WW - dx), torch.minimum(dy, C.WH - dy)).min(1).values
            cand &= near < max(START_RADIUS * C.WW / MAP_SIZE[0], 40.0)
            if not bool(cand.any()):
                cand = anywhere
        ids = cand.nonzero().squeeze(1)
        if not ids.numel():
            return 0
        sample = ids[torch.randperm(ids.numel(), device=d)[:32]]          # le plus entouré de 32 candidats tirés au hasard
        dx = (self.pos[sample, None, 0] - self.pos[None, :, 0]).abs()
        dy = (self.pos[sample, None, 1] - self.pos[None, :, 1]).abs()
        near = torch.hypot(torch.minimum(dx, C.WW - dx), torch.minimum(dy, C.WH - dy)) < 10
        c = int(sample[int((near & cand[None]).sum(1).argmax())])
        # Les k plus proches du centre, pris dans toute la carte : un troupeau complet, quitte à rallier des isolés
        dist = torch.where(anywhere, self.torus_dist(self.pos[:, 0], self.pos[:, 1], self.pos[c, 0], self.pos[c, 1]),
                           torch.full((self.N,), float("inf"), device=d))
        herd = torch.argsort(dist)[:k]
        herd = herd[torch.isfinite(dist[herd])]
        self.owner[herd] = lid
        return herd.numel()

    def mate(self, mother, father):
        """Naissance choisie par un joueur : mêmes règles que World._reproduce (énergie, gènes, mutations, espèces)."""
        free = (~self.alive).nonzero().squeeze(1)[:1]
        if not free.numel() or float(self.z[mother]) > 0 or float(self.z[father]) > 0:     # pas d'accouplement en vol
            return -1
        d = self.dev
        m, f = torch.tensor([mother], device=d), torch.tensor([father], device=d)
        self.energy[m] *= 0.5
        self.energy[free] = self.energy[m]
        self.energy[f] *= 1 - SEX_COST
        self.children[m] += 1
        self.children[f] += 1
        self._spawn_children(free, m, f, torch.ones(1, dtype=torch.bool, device=d))
        self._count()
        return int(free[0])

    def event(self, name, cx, cy):
        """Pouvoirs appliqués au point (cx, cy) du monde."""
        cx, cy = cx % C.WW, cy % C.WH
        if name == "FOOD":
            self.waves.append([cx, cy, 10.0, "FOOD", 0.0])       # la manne pousse en vague depuis le centre
            return "FOOD : manne céleste en (%d,%d)" % (cx, cy)
        if name == "METEOR":
            r = 11.0
            dx = (self.pos[:, 0] - cx + C.WW / 2) % C.WW - C.WW / 2
            dy = (self.pos[:, 1] - cy + C.WH / 2) % C.WH - C.WH / 2
            dist = torch.hypot(dx, dy).clamp(min=0.3)
            hurt = self.near(cx, cy, r) & (torch.rand(self.N, device=self.dev) < 0.70)    # touchées : PV perdus selon la distance
            self.hp -= (METEOR_DAMAGE[0] + METEOR_DAMAGE[1] * (1 - dist / r).clamp(min=0)) * hurt
            hit = hurt & (self.hp <= 0)
            self._mark_death(hit, DEATH_METEOR, torch.atan2(dy, dx))          # suie projetée vers l'extérieur
            self.alive &= ~hit
            # Onde de choc : les survivantes à moins de 2r sont projetées vers l'extérieur, d'autant plus fort qu'elles
            # étaient près du point d'impact
            push = (METEOR_PUSH * (1 - dist / (2 * r))).clamp(min=0) * self.alive
            self.pos = self._wrap(self.pos + torch.stack([dx, dy], 1) / dist[:, None] * push[:, None])
            self.food[self._disc_cells(cx, cy, r * 0.6)] = 0.0
            self.craters.append([cx, cy, r, 45, (255.0, 140.0, 30.0)])
            self.scars.append([cx, cy, r * 0.6, self.step_count + SCAR_STEPS])
            self._count()
            return "METEOR : %d créatures vaporisées en (%d,%d), onde de choc" % (int(hit.sum()), cx, cy)
        if name == "RAIN":
            r = 14.0
            m = self._disc_cells(cx, cy, r)
            self.waves.append([cx, cy, r, "RAIN", 0.0])         # la végétation reverdit en vague
            self.dry[m] = 0.0
            self.fire[m] = False
            self.water[self.near(cx, cy, r)] = 1.0
            self.craters.append([cx, cy, r, 30, (90.0, 150.0, 255.0)])
            return "PLUIE en (%d,%d) : ça repousse, tout le monde boit" % (cx, cy)
        if name == "DROUGHT":
            m = self._disc_cells(cx, cy, 14)
            self.dry[m] = 1.0
            self.food[m] *= 0.3
            return "SÉCHERESSE : la zone (%d,%d) se dessèche" % (cx, cy)
        if name == "FIRE":
            m = self._disc_cells(cx, cy, 2.5) & (self.food > 0.12) & (self.biome != LAC) & ~self.snow
            if not bool(m.any()):
                return "INCENDIE : rien à brûler ici"
            self.fire |= m
            self.fire_on = True
            return "INCENDIE : départ de feu en (%d,%d)" % (cx, cy)
        if name == "PLAGUE":
            m = self.near(cx, cy, 12) & (self.egg == 0)
            self.sick |= m
            self.plague_on = True
            return "ÉPIDÉMIE : %d créatures contaminées" % int(m.sum())
        if name == "PREDATOR":
            return "PREDATOR : %d carnivores lâchés en (%d,%d)" % (self._inject(1, 5, cx, cy), cx, cy)
        if name == "DINO":
            return "DINO : %d dinosaures lâchés en (%d,%d)" % (self._inject(2, 2, cx, cy), cx, cy)
        return ""

    def when(self):
        """Jour, saison et moment de la journée."""
        f, _ = self._season()
        light = math.sin(math.tau * self.step_count / DAY_STEPS)
        return "Jour %d, %s, %s" % (self.step_count // DAY_STEPS + 1, SEASONS[int(((f + 0.125) % 1) * 4)],
                                    "nuit" if light < -0.45 else "jour")

    def describe(self, i):
        """Fiche d'une créature."""
        cls = int(self._cls_of(self.dino[i:i + 1], self.diet[i:i + 1]))
        sp = int(self.species[i])
        return "%s n°%d (%s)  énergie %d  PV %d  eau %d %%  âge %d  gén. %d  enfants %d  régime %d %%  fourrure %d %%  taille %d %%  aile %d %%%s%s" % (
            CLASS_NAMES[cls], i, species_name(int(self.sp_seed[sp]), int(self.sp_class[sp])), float(self.energy[i]), float(self.hp[i]),
            float(self.water[i]) * 100, int(self.age[i]), int(self.gen[i]), int(self.children[i]), float(self.diet[i]) * 100,
            float(self.fur[i]) * 100, float(self.size[i]) * 100, float(self.wing[i]) * 100,
            "  EN VOL (altitude %d %%)" % (float(self.z[i]) * 100) if float(self.z[i]) > 0 else "", "  MALADE" if bool(self.sick[i]) else "")
