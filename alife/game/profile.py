"""Ce qu'un joueur garde d'une incarnation à l'autre."""


import math

from .. import config as C
from ..config import *  # noqa: F401,F403 — constantes du jeu


class Profile:
    """Ce qu'un joueur garde d'une incarnation à l'autre : sac, réserve du camp, niveaux de ses objets."""

    def __init__(self, data=None):
        data = data if isinstance(data, dict) else {}
        num = lambda d, k: max(0, int(d.get(k, 0))) if isinstance(d, dict) and isinstance(d.get(k, 0), (int, float)) else 0
        self.carry = {r: num(data.get("carry"), r) for r in RESOURCES}
        self.stock = {r: num(data.get("stock"), r) for r in RESOURCES}
        self.items = {key: min(ITEM_MAX, num(data.get("items"), key)) for key, *_ in ITEMS}
        camp = data.get("camp")
        ok = isinstance(camp, list) and len(camp) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in camp)
        self.camp = [float(camp[0]) % C.WW, float(camp[1]) % C.WH] if ok else None
        self.tuto = min(len(TUTORIAL), num(data, "tuto"))          # étape du parcours guidé
        self.deaths = num(data, "deaths")
        self.lid = num(data, "lid")             # numéro de lignée : attribué par le serveur, lié au pseudo (0 = pas encore)
        self.onboarded = min(1, num(data, "onboarded"))     # prise en main de la partie déjà faite

    def data(self):
        return dict(carry=self.carry, stock=self.stock, items=self.items, camp=self.camp, tuto=self.tuto, deaths=self.deaths, lid=self.lid,
                    onboarded=self.onboarded)

    def capacity(self):
        return CARRY_BASE + 10 * self.items["sac"]

    def cost(self, key):
        """Coût du prochain niveau de l'objet."""
        base = next(c for k, _, c, _ in ITEMS if k == key)
        return {r: n * (self.items[key] + 1) for r, n in base.items()}
