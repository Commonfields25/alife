"""Prototype « Partie » : la quête « L'Odyssée de la Lignée » en 4 actes, et le directeur qui envoie des crises en chemin.

Actes : fonder (camp, objet, lignée), traverser jusqu'au Point de passage, gagner le Sanctuaire gardé et y camper,
puis y faire naître une nouvelle espèce. Chaque acte est vérifié dans tick() sur l'état du monde, sans règle cachée :
la sécheresse de l'acte 1 et les gardiens de l'acte 3 frappent tout ce qui vit là.
Chaque crise est annoncée (direction, parade possible), dure 20 s, puis est jugée : surmontée si la lignée perd au plus 25 %
de ses membres (ou un seul). À l'annonce, les membres non incarnés se replient vers le camp (exception annoncée dans l'aide).
Les crises passent par les mécanismes ordinaires du monde (nourriture, sécheresse, prédateurs, blizzard pour tous).
Toutes les durées sont comptées en pas de simulation : la pause arrête la partie.
"""

import math
import random
import time

import torch

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu

CRISIS_ICON = {"famine": "🌾", "renards": "🦊", "blizzard": "❄"}
DIRS = ("à l'est", "au sud-est", "au sud", "au sud-ouest", "à l'ouest", "au nord-ouest", "au nord", "au nord-est")
PASSIVE = ("HELLO", "SIZE", "HOVER", "NAME")                 # pas des actions du joueur
MOVES = ("MOVE", "PAN", "ZOOM", "CLICK")                   # comptées en bloc, pas une ligne par appui
ACTS = (("Fondation", "établis ton camp (G), fabrique un objet au camp (5-8), fais grandir ta lignée à %d" % QUEST_HERD),
        ("La Grande Traversée", "mène %d membres au Point de passage (cri : Espace, partenaires : U)" % QUEST_GUIDE),
        ("La Terre Promise", "gagne le Sanctuaire avec %d membres et établis-y ton camp (G)" % QUEST_GUIDE),
        ("L'Ascension", "fais naître une nouvelle espèce et installe %d membres au Sanctuaire" % QUEST_FINAL))


def compass(dx, dy):
    """Direction écrite d'un déplacement (dx, dy) ; y croît vers le sud."""
    return DIRS[round(math.atan2(dy, dx) / (math.pi / 4)) % 8]


def clock(steps):
    s = max(0, int(steps)) // 30
    return "%d:%02d" % (s // 60, s % 60)


class Partie:
    def __init__(self, view, telemetry):
        self.view, self.tele = view, telemetry
        self.created = time.monotonic()
        self.t0 = None                      # début de la partie (horloge murale) ; None tant qu'elle n'a pas commencé
        self.waiting = True                 # en attente : du pseudo du joueur, puis d'un monde qui a assez évolué
        self.result, self.crisis = None, None
        self.actions = self.moves = 0
        self.next_activity = None
        self.rng = random.Random()
        self.act, self.crafted, self.points, self.progress, self.hint, self.camped = None, False, None, (0.0, ""), "", False

    def log(self, event, **detail):
        if self.tele is not None:
            self.tele.log(self.view, event, **detail)

    # ───────────────────────────── Début, fin ─────────────────────────────
    def start(self):
        v, w = self.view, self.view.world
        if self.t0 is not None and self.result is None:
            self._finish("relancee")
        v.release()
        v.death = v.mating = None
        n = w.adopt_herd(v.lid, PARTIE_HERD)
        if n:
            x, y = w.lineage(v.lid)[1]
        else:                                       # aucun troupeau (monde tout neuf) : des fondateurs, à défaut
            x, y = w.good_spot()
            n = w.found_lineage(v.lid, x, y, PARTIE_HERD)
        v.cam, v.cam_target = [x, y], [x, y]
        v.view_w = max(VIEW_MIN, min(C.WW, v.W / 8))   # zoomé sur sa créature : ~80 unités, repères lisibles, moins de foule
        v.mana = MANA_MAX
        self.waiting = False
        self.t0 = time.monotonic()
        self.next_activity = self.t0 + 60
        self.start_step = w.step_count
        self.next_crisis = w.step_count + CRISIS_FIRST
        self.crisis, self.last_key, self.result = None, None, None
        # Quête : balises tirées depuis le départ, espèces de départ de la lignée (une autre, plus tard = spéciation)
        self.home, self.points = (x, y), w.quest_points(x, y)
        self.sp0 = set(w.species[w.alive & (w.owner == v.lid)].tolist())
        self.act, self.crafted, self.progress, self.hint, self.camped = None, False, (0.0, ""), "", False
        self.camp0 = list(v.profile.camp) if v.profile.camp else None     # camp d'une partie passée : à refaire ici
        self.won = self.total = 0
        self.n = n
        self.births, self.last_n, self.next_state = 0, n, w.step_count + 300   # bilan naissances / morts toutes les 10 s
        self.base = self.now_traits = self._traits() or {g: 0.0 for g in TRAIT_CAPS}   # traits moyens : au départ, maintenant
        self.caps = {g: (int(self.base[g]) // s + 1) * s for g, s in TRAIT_CAPS.items()}  # prochain cap à franchir
        self.actions = self.moves = 0
        # Prise en main (première partie d'un pseudo) : le chrono et les crises attendent qu'elle soit faite
        self.onboard = 0 if not v.profile.onboarded else len(ONBOARD)
        self.done_birth = self.done_power = False                # notés par la vue : naissance choisie, pouvoir lancé
        self.log("partie_debut", scenario=SCENARIOS[w.scenario]["name"], troupeau=n, x=int(x), y=int(y), prise_en_main=self.onboard == 0)
        v.follow_near(x, y, mine=True)              # on commence incarné dans un membre du troupeau : pas de « et maintenant ? »
        if v.follow >= 0:
            v.possess = True
            v._take()
        v.message = "Tu es ce lapin (chevron vert) ; ton troupeau a un halo à ta couleur. Clique sur la carte pour y aller."
        if self.clock_on:
            self._act(0)

    @property
    def clock_on(self):
        return self.onboard >= len(ONBOARD)

    def _onboard_check(self):
        """Avance la prise en main d'une étape quand le joueur a fait le geste demandé."""
        v, w = self.view, self.view.world
        key = ONBOARD[self.onboard][0]
        if key == "manger":
            i = v.follow
            done = v.possess and i >= 0 and float(w.energy[i]) >= float(w._lerp(w.k_repro)[i])
        else:
            done = self.done_birth if key == "accoupler" else self.done_power
        if done:
            self.onboard += 1
            self.log("prise_en_main", etape=key)
            v._float("Étape réussie !", (120, 230, 160))
            if self.clock_on:
                self._start_clock("C'EST PARTI : l'Odyssée commence. Garde ta lignée en vie, les crises arrivent.")

    def skip_onboarding(self):
        if not self.clock_on:
            self.onboard = len(ONBOARD)
            self.log("prise_en_main", etape="passee")
            self._start_clock("Prise en main passée : l'Odyssée commence.")

    def _start_clock(self, message):
        w = self.view.world
        self.view.profile.onboarded = 1
        self.start_step = w.step_count
        self.next_crisis = w.step_count + CRISIS_FIRST
        if self.act is None:
            self._act(0)
        self.view.message = message

    # ───────────────────────────── Quête en 4 actes ─────────────────────────────
    def _act(self, k):
        """Clôt l'acte en cours et ouvre l'acte k (k = 4 : quête accomplie)."""
        v, w = self.view, self.view.world
        if self.act is not None:
            self.log("acte_fin", acte=self.act + 1, membres=self.n, duree_pas=w.step_count - self.act_step)
            v.goldwave = (w.step_count, *(w.lineage(v.lid)[1] or self.home))
        self.act, self.act_step, self.next_dry = k, w.step_count, w.step_count
        if k == len(ACTS):
            return self._finish("terminee")
        name, goal = ACTS[k]
        self.log("acte_debut", acte=k + 1, nom=name)
        v.message = "ACTE %d/4 · %s : %s" % (k + 1, name, goal)
        if k == 1:                                  # le directeur attend la fin de la fondation : première crise 45 s après
            self.next_crisis = w.step_count + CRISIS_FIRST
        if k == 2:                                  # gardiens du Sanctuaire : des prédateurs ordinaires, comme les renards
            w._inject(1, QUEST_GUARDS, *self.points[1])

    def goal(self):
        """Balise à rejoindre : Point de passage (acte 2), Sanctuaire (acte 3), sinon None."""
        if self.result is not None or self.act not in (1, 2):
            return None
        return self.points[self.act - 1]

    def _quest(self):
        """Vérifie l'objectif de l'acte en cours ; note l'avancement (fraction, texte) pour l'affichage."""
        v, w, k = self.view, self.view.world, self.act
        mine = w.alive & (w.egg == 0) & (w.owner == v.lid)
        if k == 0:
            if w.step_count >= self.next_dry:       # le sol se dessèche autour du départ : il faut partir
                r = min(QUEST_DRY_R[1], QUEST_DRY_R[0] + 2 * (w.step_count - self.act_step) / QUEST_DRY_EVERY)
                m = w._disc_cells(*self.home, r)
                w.dry[m] = w.dry[m].clamp(min=QUEST_DRY)
                self.next_dry = w.step_count + QUEST_DRY_EVERY
            camp, n = v.profile.camp is not None and (v.profile.camp != self.camp0 or self.camped), min(self.n, QUEST_HERD)
            frac = (camp + self.crafted + n / QUEST_HERD) / 3
            text = "camp %s · objet %s · lignée %d/%d" % ("✓" if camp else "✗", "✓" if self.crafted else "✗", self.n, QUEST_HERD)
            done = camp and self.crafted and self.n >= QUEST_HERD
            self.hint = self._fondation_hint(camp)
        else:
            gx, gy = self.points[0 if k == 1 else 1]
            near = int((mine & (w.torus_dist(w.pos[:, 0], w.pos[:, 1], gx, gy) < QUEST_RADIUS)).sum())
            need = QUEST_FINAL if k == 3 else QUEST_GUIDE
            frac = min(near, need) / need
            text = "%d/%d membres à la balise" % (near, need)
            done = near >= need
            if k == 2:
                c = v.profile.camp
                camp = c is not None and float(w.torus_dist(torch.tensor(c[0]), torch.tensor(c[1]), gx, gy)) < QUEST_RADIUS
                frac, text, done = (frac + camp) / 2, text + " · camp %s" % ("✓" if camp else "✗"), done and camp
            elif k == 3:
                # shortcut: les numéros d'espèce de départ ne suivent pas un compactage de la table (rare), à remapper si gênant
                new = bool(mine.any()) and not set(w.species[mine].unique().tolist()) <= self.sp0
                frac, text, done = (frac + new) / 2, text + " · nouvelle espèce %s" % ("✓" if new else "✗"), done and new
        self.progress = (frac, text)
        if done:
            self._act(k + 1)

    def _fondation_hint(self, camp):
        """Acte 1 : la prochaine chose à faire, avec sa touche (un joueur ne devinait pas E, G puis 8)."""
        v, prof = self.view, self.view.profile
        if not self.crafted and prof.items["sac"] < ITEM_MAX:
            need = prof.cost("sac")["fibre"]
            have = prof.carry["fibre"] + prof.stock["fibre"]
            if have < need:
                return "va dans l'herbe et appuie sur E (Récolter) : %d/%d fibres" % (have, need)
            if not camp:
                return "appuie sur G (Camp) : ton camp s'établit ici"
            if not v._near_camp():
                return "retourne au camp, ou appuie sur G pour le déplacer ici"
            return "au camp, appuie sur 8 : fabrique un sac (%d fibres)" % need
        if not camp:
            return "appuie sur G (Camp) : ton camp s'établit ici"
        if not self.crafted:
            return "au camp, fabrique un objet (5 à 8)"
        return "jauge verte : U (S'accoupler), puis clique sur un partenaire : lignée %d/%d" % (self.n, QUEST_HERD)

    def beacon_text(self):
        """Distance et direction de la balise, depuis la créature suivie (sinon le centre de la lignée)."""
        g, v, w = self.goal(), self.view, self.view.world
        if g is None:
            return ""
        if v.follow >= 0:
            dx, dy = v._delta(*g)
        else:
            c = w.lineage(v.lid)[1] or self.home
            dx, dy = ((g[0] - c[0] + C.WW / 2) % C.WW - C.WW / 2, (g[1] - c[1] + C.WH / 2) % C.WH - C.WH / 2)
        return " · %s à %d m %s" % ("Point de passage" if self.act == 1 else "Sanctuaire", math.hypot(dx, dy), compass(dx, dy))

    def _finish(self, issue):
        v, w = self.view, self.view.world
        if self.crisis is not None and self.crisis["phase"] == "active":     # crise en cours : comptée comme perdue
            self.total += 1
            self.log("crise_fin", crise=self.crisis["key"], issue="ratee", avant=self.crisis["n0"], apres=self.n)
        self.crisis = None
        self._state()
        score = self.n + CRISIS_SCORE * self.won
        self.result = dict(issue=issue, score=score, n=self.n, won=self.won, total=self.total,
                           act=self.act, time=clock(w.step_count - self.start_step),
                           traits=self.traits_text().strip(" ·"))
        self.flush()
        self.log("partie_fin", issue=issue, score=score, membres=self.n, crises="%d/%d" % (self.won, self.total),
                 duree_pas=w.step_count - self.start_step)
        if issue != "relancee":
            v.message = ("ODYSSÉE ACCOMPLIE : score %d" % score if issue == "terminee" else "LIGNÉE ÉTEINTE : score %d" % score) + \
                " (K pour rejouer)"

    def wait(self):
        """Le monde va être recréé : la partie en cours s'arrête, la suivante attend qu'il ait évolué."""
        if self.t0 is not None and self.result is None:
            self._finish("relancee")
        self.view.release()
        self.waiting = True
        self.view.message = "Le monde se prépare : quelques générations d'évolution avant ta partie…"

    def disconnect(self):
        if self.t0 is None:
            return
        self.flush()
        self.log("deconnexion", issue=self.result["issue"] if self.result else "en_cours")

    # ───────────────────────────── Activité du joueur ─────────────────────────────
    def count(self, cmd):
        """Appelé pour chaque commande reçue : compte l'activité, note les commandes qui comptent."""
        if self.t0 is None or cmd in PASSIVE:
            return
        if cmd in MOVES:
            self.moves += 1
        else:
            self.actions += 1
            self.log("commande", nom=cmd)

    def flush(self):
        if self.actions or self.moves:
            self.log("activite", actions=self.actions, deplacements=self.moves)
        self.actions = self.moves = 0

    # ───────────────────────────── Directeur de crises ─────────────────────────────
    def tick(self):
        v, w, now = self.view, self.view.world, time.monotonic()
        if self.waiting:                            # pseudo reçu (1 s) et monde assez évolué : c'est parti
            if now - self.created > 1.0 and w.step_count >= PARTIE_WARMUP:
                self.start()
            return
        if now >= self.next_activity:
            self.flush()
            self.next_activity = now + 60
        step = w.step_count
        if step < self.start_step:                  # le monde a été recréé (R ou K) : on attend le nouveau
            self.wait()
            return
        if self.result is not None:
            return
        self.n, center = w.lineage(v.lid)
        self.births += int((w.alive & (w.owner == v.lid) & (w.age == 0)).sum())   # nés à ce pas (une image = un pas à x1)
        if step >= self.next_state:
            self._state()
        if step % 30 == 0 and center is not None:
            self._check_traits(center)
        if self.n == 0:
            return self._finish("extinction")
        if not self.clock_on:                       # prise en main : ni chrono, ni crise
            return self._onboard_check()
        self._quest()
        if self.result is not None:                 # dernier acte accompli
            return
        c = self.crisis
        if c is None and self.act >= 1 and step >= self.next_crisis:     # pas de crise pendant l'acte 1
            self.announce()
        elif c is not None and c["phase"] == "annonce" and step >= c["at"]:
            self._unleash(center)
        elif c is not None and c["phase"] == "active" and step >= c["at"]:
            self._resolve()

    # ───────────────────────────── Traits de la lignée ─────────────────────────────
    def _traits(self):
        """Fourrure et taille moyennes de la lignée, en %."""
        w = self.view.world
        m = w.alive & (w.egg == 0) & (w.owner == self.view.lid)
        if not bool(m.any()):
            return None
        return {"fourrure": float(w.fur[m].mean()) * 100, "taille": float(w.size[m].mean()) * 100}

    def _check_traits(self, center):
        """Chaque cap franchi par la moyenne de la lignée est annoncé : c'est la sélection du joueur qui se voit."""
        now = self._traits()
        if now is None:
            return
        self.now_traits = now
        caps = []
        for g, s in TRAIT_CAPS.items():
            if now[g] >= self.caps[g]:
                gain = ""
                if g == "fourrure":                 # bénéfice réel : la perte au blizzard vaut STORM_COST·(1 - 0,8·fourrure)
                    gain = " : pertes au blizzard -%d %% depuis le départ" % round(
                        100 * (1 - (1 - 0.8 * now[g] / 100) / (1 - 0.8 * self.base[g] / 100)))
                caps.append("%s moyenne de ta lignée %d %% (au départ %d %%)%s" % (g, now[g], self.base[g], gain))
                self.view.message = "CAP ATTEINT : " + " · ".join(caps)
                self.view.goldwave = (self.view.world.step_count, *center)
                self.view._float("%s %d %% !" % (g.capitalize(), now[g]), GENE_RGB[g], *center)
                self.log("cap", trait=g, moyenne=round(now[g]), depart=round(self.base[g]))
                while now[g] >= self.caps[g]:
                    self.caps[g] += s

    def traits_text(self):
        t, b = self.now_traits, self.base
        return "".join(" · %s %d→%d %%" % (g, b[g], t[g]) for g in TRAIT_CAPS)

    def _state(self):
        """Bilan de la lignée depuis le précédent : membres, naissances, morts, et la phase (répit ou crise)."""
        deaths = max(0, self.last_n + self.births - self.n)
        phase = "crise" if self.crisis is not None and self.crisis["phase"] == "active" else "repit"
        self.log("etat", membres=self.n, naissances=self.births, morts=deaths, phase=phase, **getattr(self.view.world, "perf", {}))
        self.births, self.last_n = 0, self.n
        self.next_state = self.view.world.step_count + 300

    def announce(self, key=None):
        v, w = self.view, self.view.world
        key = key or self.rng.choice([k for k, *_ in CRISES if k != self.last_key])
        _, name, text, hint = next(c for c in CRISES if c[0] == key)
        angle = self.rng.uniform(0, math.tau)
        self.crisis = dict(key=key, name=name, hint=hint, phase="annonce", at=w.step_count + CRISIS_WARN, angle=angle,
                           text=text % compass(math.cos(angle), math.sin(angle)) if "%s" in text else text)
        self.last_key = key
        v.message = "⚠ Dans 10 s : %s, %s" % (name, self.crisis["text"])
        self.log("crise_annonce", crise=key, repli=self._fall_back())

    def _fall_back(self):
        """Exception annoncée dans l'aide : à l'annonce d'une crise, les membres non incarnés de la lignée se replient vers
        le camp (à défaut, vers la créature incarnée) pendant le préavis, par la fuite du cri d'alerte. Renvoie leur nombre."""
        v, w = self.view, self.view.world
        if v.profile.camp is not None:
            gx, gy = v.profile.camp[:2]
        elif v.possess and v.follow >= 0:
            gx, gy = float(w.pos[v.follow, 0]), float(w.pos[v.follow, 1])
        else:
            return 0
        herd = w.alive & (w.egg == 0) & (w.owner == v.lid)
        for j in w.controls:                                    # pas les créatures incarnées (par lui ou par d'autres)
            herd[j] = False
        dx = (gx - w.pos[:, 0] + C.WW / 2) % C.WW - C.WW / 2
        dy = (gy - w.pos[:, 1] + C.WH / 2) % C.WH - C.WH / 2
        herd &= torch.hypot(dx, dy) > CAMP_RADIUS              # déjà au camp : rien à faire
        w.flee_until[herd] = w.step_count + CRISIS_WARN
        w.flee_ang[herd] = torch.atan2(dy, dx)[herd]
        return int(herd.sum())

    def _unleash(self, center):
        v, w, c = self.view, self.view.world, self.crisis
        cx, cy = center
        if c["key"] == "famine":
            m = w._disc_cells(cx, cy, FAMINE_RADIUS)
            w.food[m] *= FAMINE_KEEP
            w.dry[m] = FAMINE_DRY
        elif c["key"] == "renards":
            cx, cy = (cx + 12 * math.cos(c["angle"])) % C.WW, (cy + 12 * math.sin(c["angle"])) % C.WH
            w._inject(1, 6, cx, cy)
        else:
            w.storm = (cx, cy, STORM_RADIUS, w.step_count + CRISIS_STEPS)
        c.update(phase="active", at=w.step_count + CRISIS_STEPS, n0=self.n, x=cx, y=cy)
        v._float(c["name"] + " !", (255, 120, 120), cx, cy)
        v.message = "CRISE : %s. Parade : %s" % (c["name"], c["hint"])
        self.log("crise_debut", crise=c["key"], membres=self.n)

    def _resolve(self):
        v, w, c = self.view, self.view.world, self.crisis
        ok = c["n0"] - self.n <= max(1.0, (1 - CRISIS_KEEP) * c["n0"])
        self.total += 1
        if ok:
            self.won += 1
            v.mana = min(MANA_MAX, v.mana + CRISIS_MANA)
            v.message = "CRISE SURMONTÉE : %s (+%d mana, +%d points)" % (c["name"], CRISIS_MANA, CRISIS_SCORE)
        else:
            v.message = "CRISE PERDUE : %s, ta lignée est passée de %d à %d membres" % (c["name"], c["n0"], self.n)
        self.log("crise_fin", crise=c["key"], issue="surmontee" if ok else "ratee", avant=c["n0"], apres=self.n)
        self.crisis = None
        self.next_crisis = w.step_count + self.rng.randint(*CRISIS_GAP)

    # ───────────────────────────── Affichage ─────────────────────────────
    def info(self):
        """Titre, texte et avancement de la partie : le client web et le terminal affichent les mêmes mots."""
        v, w = self.view, self.view.world
        if self.waiting:
            ready = min(1.0, w.step_count / PARTIE_WARMUP)
            text = "Le monde évolue quelques générations, puis tu adoptes un troupeau…"
            return dict(title="Ère glaciaire · préparation %d %%" % (100 * ready), text=text, frac=ready,
                        alert=dict(kind="guide", text="Préparation du monde : " + text, frac=ready))
        if self.result is not None:
            r = self.result
            why = {"terminee": "Odyssée accomplie, ta lignée a trouvé sa terre", "extinction": "Ta lignée s'est éteinte",
                   "relancee": "Partie relancée"}[r["issue"]]
            text = "%s : %d membres, crises surmontées %d/%d. K pour rejouer." % (why, r["n"], r["won"], r["total"])
            # Écran de fin du client web : le bilan de la partie, et Rejouer (K)
            lines = ["Score %d : %d membres + %d par crise surmontée" % (r["score"], r["n"], CRISIS_SCORE),
                     "Actes accomplis : %d/4%s" % (r["act"] or 0, " (arrêtée pendant « %s »)" % ACTS[r["act"]][0]
                                                    if r["act"] is not None and r["act"] < len(ACTS) else ""),
                     "Crises surmontées : %d/%d" % (r["won"], r["total"]), "Durée : %s" % r["time"]]
            if r["traits"]:
                lines.append("Évolution de ta lignée : " + r["traits"])
            return dict(title="PARTIE TERMINÉE · score %d" % r["score"], text=text, frac=1.0, n=r["n"], score=r["score"],
                        alert=dict(kind="fin", text="FIN · score %d · %s" % (r["score"], text), frac=1.0),
                        end=dict(won=r["issue"] == "terminee", title=why, lines=lines))
        step = w.step_count
        k = self.act
        quest = "Prise en main" if k is None else "Acte %d/4 · %s" % (k + 1, ACTS[k][0])
        title = "%s · lignée %d · crises %d/%d · score %d" % (quest, self.n, self.won, self.total, self.n + CRISIS_SCORE * self.won)
        frac, progress = self.progress
        todo = self.hint if k == 0 and self.hint else None if k is None else ACTS[k][1]
        goal = "" if k is None else "ACTE %d/4 : %s (%s)%s" % (k + 1, todo, progress, self.beacon_text())
        c = self.crisis
        # Bandeau du haut (web) : une seule chose à la fois, la plus urgente
        if not self.clock_on:
            k = self.onboard
            alert = dict(kind="guide", text="Étape %d/%d : %s" % (k + 1, len(ONBOARD), ONBOARD[k][1]), frac=k / len(ONBOARD))
            text = alert["text"] + " (X pour passer)"
        elif c is not None and c["phase"] == "annonce":
            secs = max(0, c["at"] - step) // 30 + 1
            alert = dict(kind="annonce", text="%s %s dans %d s : %s" % (CRISIS_ICON[c["key"]], c["name"].upper(), secs, c["hint"]),
                         frac=1 - (c["at"] - step) / CRISIS_WARN)
            text = "⚠ Dans %d s : %s, %s" % (secs, c["name"], c["text"])
        elif c is not None:
            alert = dict(kind="crise", text="%s %s · %s · %s" % (CRISIS_ICON[c["key"]], c["name"].upper(), clock(c["at"] - step), c["hint"]),
                         frac=1 - (c["at"] - step) / CRISIS_STEPS)
            text = "CRISE %s (%s) : %s" % (c["name"], clock(c["at"] - step), c["hint"])
        else:                                                       # pas de crise : l'objectif de l'acte dans le bandeau
            alert = dict(kind="guide", text=goal, frac=frac)
            text = goal if k == 0 else "%s · prochaine crise dans %s" % (goal, clock(self.next_crisis - step))
        hungry = v.hunger_alert()
        if hungry and (c is None or c["phase"] == "annonce"):      # la faim tue plus que les crises : elle passe devant l'objectif
            alert = dict(kind="crise", text=hungry, frac=float(v.world.energy[v.follow]) / HUNGRY_E)
        if v.mating or v.mate_target is not None:                  # le choix ou la poursuite du partenaire passent devant
            text = v.mate_text() + "  |  " + text
        return dict(title=title + self.traits_text(), text=text, frac=frac, act=None if k is None else k + 1,
                    n=self.n, fur=round(self.now_traits["fourrure"]), fur0=round(self.base["fourrure"]),
                    score=self.n + CRISIS_SCORE * self.won, alert=alert)
