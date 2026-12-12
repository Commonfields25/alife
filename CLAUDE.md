# A-Life

Simulation d'évolution de créatures sur GPU (PyTorch), jouable dans un navigateur ou dans un terminal Windows.
Direction du projet : « un Spore en plus poussé » (stades créature → tribu → civilisation). L'utilisateur écrit en français :
répondre, commenter le code et écrire l'interface en français.

## Commandes

```bash
python alife_server.py --size small --selftest   # auto-test complet (~1 min sur CPU) : à lancer avant toute livraison
python alife_server.py --bench                   # ms par pas et temps de rendu pour les trois tailles de monde
python alife_server.py --size large --port 8766  # serveur de jeu (partie : quête en 4 actes, ère glaciaire, télémétrie) ; http://localhost:8766/
python alife_server.py --libre ...               # survie libre (bac à sable) au lieu de la partie
python alife_server.py --size small --jouer 5    # parties automatiques (joueurs simulés « seul » et « guide »), tableau de mesures ;
                                                 # à citer avant / après dans toute PR d'équilibrage (--minutes, défaut 8)
python alife_server.py --rapport                 # résumé de la télémétrie des parties (alife_telemetry.csv)
node --check web/app.js                          # vérification de syntaxe du client web
python -m pyflakes alife                         # noms indéfinis (ignorer les avertissements dus aux imports en étoile)
```

Tailles : `small` 288×144 (650 créatures max), `medium` 1152×576 (10 000), `large` 2304×1152 (40 000).
Densité voulue : une dizaine de créatures à l'écran au zoom de départ (trois types affichés : lapins, renards, dinosaures).
La capacité doit rester au-dessus de l'équilibre d'été des herbivores (vérifié par le calcul dans le selftest, affiché par `--bench`).

## Architecture

```
alife_server.py        point d'entrée (appelle alife.main.main)
alife/config.py        toutes les constantes et réglages d'équilibre
alife/art.py           pixel art (grilles de chiffres) et banques de sprites sur le GPU
alife/sim/world.py     la simulation : tout l'état est en tenseurs, un pas = opérations vectorisées
alife/game/profile.py  ce qu'un joueur garde : sac, camp, objets, étape du guide, numéro de lignée
alife/game/partie.py   la partie (mode par défaut) : quête en 4 actes, directeur de crises, bilan de fin
alife/game/telemetry.py  événements des parties (CSV) et leur rapport (--rapport)
alife/game/view.py     une vue par joueur : caméra, incarnation, fabrication, guide, mort, rendu de l'image
alife/net/server.py    WebSocket, fichiers du client web, boucle principale
alife/tools/checks.py  --selftest et --bench
alife/tools/jouer.py   --jouer : parties automatiques sans écran, mesures de jouabilité
web/                   client navigateur (index.html, app.js, style.css), relu à chaque chargement de page
clients/               client terminal PowerShell et lanceur Windows en un clic
godot/sim/             squelette du portage Godot 4 (C# + compute shader GLSL), pas encore branché au jeu
```

Les dépendances descendent : `net` → `game` → `sim`, `art`, `config`. `sim` ne connaît ni le réseau ni l'affichage.

## Règles à respecter

- **Dimensions du monde :** `WW`, `WH` et `BIOME_CELL` changent au démarrage selon `--size` (et plusieurs fois dans `--bench`).
  Toujours les lire comme `C.WW` (`from .. import config as C`), jamais les importer par valeur : une copie resterait figée.
  `config.__all__` les exclut volontairement de `import *`.
- **Pas de boucle Python par créature** dans la simulation ou le rendu : tout est vectorisé sur les tenseurs.
- **Portage futur en compute shaders (Godot) :** dans `World.step()`, tout nouveau code s'écrit en tableaux de taille fixe
  et en masques ; pas de `nonzero`, de tri ni de taille variable (ils restent permis hors du pas, sur une action de joueur).
- **Mêmes règles pour tous :** une action de joueur passe par les mécanismes de la simulation (reproduction, prédateurs,
  blizzard…). Pas de bonus caché réservé au joueur ; une exception assumée doit être visible et annoncée.
- **Lignée :** `world.owner` contient le numéro de lignée du profil (lié au pseudo), jamais la place de connexion.
- **Entrées réseau :** chaque commande d'un client est bornée et validée (nombres finis, indices vérifiés) ; une entrée
  invalide est ignorée sans exception.
- **Équilibre :** la densité de lapins est proportionnelle à `FOOD_ENERGY` (raisonner par le calcul avant de simuler).
  Les planchers d'immigration doivent rester sous l'équilibre naturel, sinon c'est l'immigration qui fait la population.
- **Client web :** vue épurée par défaut (monde plein écran, vignette, barre d'actions cliquable, lignes d'état) ;
  les panneaux s'affichent avec J. Jouable entièrement à la souris (clic = aller / incarner, glisser = vue, pouvoir armé
  puis clic) **et** au clavier. Pixels nets : agrandissement entier, pas de lissage.
- **Direction artistique :** sombre, organique, désaturée (façon Rain World / Noita) ; les effets (lumières, particules)
  se calculent au rendu, en opérations sur toute l'image, jamais par créature en Python.
- **Exceptions de jeu annoncées (les trois seules) :** la créature incarnée vire 50 % plus vite (`PLAYER_TURN`) ; une morsure
  lui retire au plus 40 % de ses PV, puis 3 s de répit (`PLAYER_BITE`, `PLAYER_GRACE`) ; en partie,
  à l'annonce d'une crise, la lignée du joueur se replie vers son camp pendant le préavis (`Partie._fall_back`). Écrites dans l'aide.
- Toute nouveauté non triviale ajoute sa vérification dans `alife/tools/checks.py`.

## Déploiement

- Le jeu tourne sur **le serveur de jeu** (machine personnelle avec GPU NVIDIA), dans `~/alife`, avec l'environnement `~/alife/.venv`.
  Son nom d'hôte et le compte SSH ne sont **jamais écrits dans le dépôt** (dépôt public) : ils sont dans la mémoire privée
  du projet et, côté Windows, dans les variables d'environnement `ALIFE_HOTE` et `ALIFE_COMPTE`. Ci-dessous : `<compte>@<hote>`.
- **Aucune donnée personnelle dans le dépôt** (noms de machines, comptes, chemins, adresses, matériel) : ni dans les fichiers,
  ni dans les messages de commit, ni dans les titres et descriptions de PR. Écrire « le serveur de jeu ».
- **Ne pas utiliser le port 8765 sur le serveur de jeu** : il est pris par un autre service. Le jeu utilise 8766.
- **Aucun port n'est ouvert** dans le pare-feu du serveur (choix de l'utilisateur) : on joue par tunnel SSH, en écoutant
  seulement sur 127.0.0.1. C'est ce que fait `clients/lancer_alife.ps1` (raccourci « A-Life » sur le bureau Windows).
- Mise à jour du serveur : copier les fichiers dans `~/alife` (sans toucher à `.venv`), puis relancer le jeu.
  Un serveur déjà lancé garde l'ancien code en mémoire jusqu'à son redémarrage. Depuis Windows (PowerShell) :
  ```
  tar --exclude=__pycache__ --exclude=*.pt -cf $env:TEMP\alife.tar alife web clients maps alife_server.py CLAUDE.md
  scp $env:TEMP\alife.tar "${env:ALIFE_COMPTE}@${env:ALIFE_HOTE}:/tmp/alife.tar"
  ssh "${env:ALIFE_COMPTE}@${env:ALIFE_HOTE}" "tar -xf /tmp/alife.tar -C ~/alife; pkill -f '^.venv/bin/python alife_server'; sleep 2; cd ~/alife; nohup .venv/bin/python alife_server.py --size large --host 127.0.0.1 --port 8766 > server.log 2>&1 < /dev/null & disown"
  ```
  `^` : sans cette ancre, `pkill -f` tue aussi le shell distant qui porte cette ligne (elle contient « alife_server.py »),
  et le serveur n'est jamais relancé, sans aucun message. `cd ~/alife` : le serveur lit `maps/` et écrit ses fichiers
  dans le dossier courant. `scp` plutôt qu'un tar envoyé par un pipe PowerShell, qui peut abîmer les données binaires.
- Ne jamais lancer de service permanent sur le serveur de jeu sans que l'utilisateur le demande.

## Fichiers produits à l'exécution (ne pas versionner)

`alife_save.pt` (monde), `alife_players.json` (personnages), `alife_stats.csv`, `alife_telemetry.csv`, `timelapse/`.
