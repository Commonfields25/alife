# Cartes

Chaque `<nom>.png` de ce dossier est une carte jouable : `--map <nom>` au lancement, ou touche **O** en jeu (menu Partie)
pour passer d'une carte à l'autre (et au mode Aléatoire). Une PNG ajoutée ici apparaît d'elle-même ; les `*_debug.png`
(copies annotées : cercles blancs sur les départs, rouges sur les repaires) sont ignorées.

Taille de référence : 1152 x 576 (monde medium). Une autre taille est mise à l'échelle au plus proche voisin, sans mélange
des couleurs. Enregistrer en PNG 24 bits (RGB) ou 32 bits, sans entrelacement.

## Légende des couleurs (RGB)

| Couleur | RGB | Effet |
|---|---|---|
| Prairie | 120, 200, 80 | biome Prairie |
| Forêt | 30, 110, 50 | biome Forêt |
| Désert | 230, 200, 120 | biome Désert (aussi les plages) |
| Toundra | 225, 235, 245 | biome Toundra (aussi les neiges des sommets) |
| Eau | 40, 90, 200 | océan, lacs, rivières |
| Montagne | 120, 110, 100 | biome Montagne |
| Départ | 255, 0, 255 | point de départ du troupeau du joueur (`--partie`) ; le biome dessous est celui d'alentour |
| Repaire | 255, 0, 0 | renards et dinosaures naissent près d'ici ; le biome dessous est celui d'alentour |

Une couleur approchée (bord adouci d'un pinceau) compte pour la plus proche de la légende.
Le relief et la température se déduisent des biomes dessinés : les scénarios (ère glaciaire, hiver) jouent par-dessus.

## Réglages facultatifs : `<nom>.json`

```json
{
  "name": "Caldeira",
  "description": "Texte affiché dans le menu.",
  "scenario_default": "Grande sécheresse",
  "modifiers": {"mutation": 1.0, "fertility": 1.15, "weather": 0.8, "population": 0.8}
}
```

- `scenario_default` : nom exact d'un scénario (Monde libre, Île sans prédateurs, Ère glaciaire, Grande sécheresse, Jurassique).
  Les parties (`--partie`) gardent leur ère glaciaire.
- `modifiers` : multiplicateurs, bornés de 0,25 à 4 ; absent = 1 (valeur standard du jeu). Ils valent pour toutes les
  créatures et tous les joueurs de la carte, et sont affichés dans le menu.
  - `mutation` : ampleur des mutations à chaque naissance ;
  - `fertility` : fertilité des plantes ;
  - `weather` : vitesse de la météo (dérive des nuages, rotation du vent) ;
  - `population` : population de départ.

## Régénérer les cartes fournies

`python -m alife.tools.cartes` (toutes) ou `python -m alife.tools.cartes caldeira [graine]`. Outil de conception :
il demande scipy, pas le jeu.
