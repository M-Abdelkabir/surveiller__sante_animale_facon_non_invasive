# SheepWatch AI

SheepWatch analyse les vidéos d’une caméra fixe, repère les pistes animales et signale les séjours prolongés près d’une mangeoire configurée. L’interface permet de relire les extraits, d’enregistrer un verdict humain et d’exporter la revue. Le déploiement vise un pilote local sur un seul site.

## Lancer le projet

Placez les vidéos dans `data/` (MP4 H.264 conseillé pour la lecture dans le navigateur) et les poids `yolov8n-seg.pt` à la racine du dépôt. Ces fichiers sont distribués séparément du code Git.

```bash
docker compose up --build -d app
```

Ouvrez [SheepWatch sur le port 5003](http://127.0.0.1:5003). Le volume `sheepwatch_state` conserve SQLite et les images de revue. `GET /healthz` vérifie l’accès à la base, aux poids et au répertoire des vidéos. `docker compose logs -f app` affiche les journaux.

Pour un lancement local avec Python 3.12 et un processeur CPU :

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

L’application locale écoute par défaut sur `127.0.0.1:5000`. `PORT`, `SHEEPWATCH_DATA`, `SHEEPWATCH_STATE`, `SHEEPWATCH_MODEL` et `SHEEPWATCH_CPU_THREADS` permettent d’adapter le déploiement. Utilisez un seul processus serveur par emplacement de stockage. Le serveur démarre avec Waitress. Les vidéos restent en lecture seule dans Docker. Sauvegardez le volume pour conserver les revues et gardez la vidéo source avec le même nom et le même contenu pour la relecture.

## Examiner un passage à la mangeoire

1. Ouvrez **Nouvelle analyse**, choisissez une vidéo locale et un extrait de 5 à 600 secondes. Délimitez le sol devant une ou deux mangeoires. Sans calibration, les pistes et les estimations de mouvement restent disponibles.
2. YOLO et BoT-SORT traitent un échantillon toutes les 0,5 seconde. Deux secondes de présence stable dans une zone peuvent déclencher **Mange (estimé)**. Une rupture de détection ou un changement de mangeoire remet ce compteur à zéro. Les boîtes coupées au bord restent **Indéterminées**. Les identifiants désignent des pistes locales à l’extrait et peuvent changer après une occultation.
3. La revue propose un repère toutes les cinq secondes. Choisissez une piste, regardez l’extrait autour du repère et sélectionnez **Prise visible**, **Absence visible de prise** ou **Indéterminé**. En cas de museau masqué, de geste ambigu ou d’espèce douteuse, utilisez **Indéterminé** ou documentez le cas séparément pendant le pilote.
4. Le tableau de validation compare le signal aux revues interprétables. La précision correspond à `VP/(VP+FP)` et le rappel à `VP/(VP+FN)`. Une valeur sans dénominateur reste vide. Les verdicts indéterminés et les pistes sans signal exploitable sont comptés à part. Le CSV contient une ligne par piste et par repère.

Les durées sont des estimations par piste à partir des échantillons. Leur somme peut dépasser la durée de l’extrait quand plusieurs animaux sont visibles. Le débit affiché inclut décodage, traitement et écritures, après initialisation du modèle. Le signal mesure un séjour dans la zone calibrée. La vidéo permet de valider une prise visible lorsque le cadrage le permet. La reconnaissance du type et de la quantité d’aliment ainsi que le suivi entre plusieurs vidéos demandent une validation supplémentaire. L’accès distant ou multi-site exige une authentification et HTTPS devant le service.

Le notebook `notebooks/SheepWatch_QuasiTempsReel_v4.ipynb` conserve les expériences initiales. Pour l’ouvrir séparément, lancez `docker compose --profile lab up -d jupyter` et consultez `docker compose logs jupyter` pour obtenir le lien d’accès.

## Résultats de la démonstration

Les livrables sont dans `livrables/`. La nouvelle démonstration utilise `Sheep.mp4`, début 0 s, durée 60 s. Les rectangles normalisés sont `[0.38, 0.22, 0.68, 0.43]` pour la mangeoire 1 et `[0.08, 0.23, 0.28, 0.43]` pour la mangeoire 2 à gauche. Sur l’instance de démonstration, ouvrez `/analyses?run=6&path=95#trajectory` pour le trajet présenté dans la vidéo sous le numéro affiché **38**. L’analyse initiale et ses huit verdicts restent consultables à `/analyses?run=4&tick=20&track=26`.

## Live, calibration et trajectoires

- **Live** (`/live`) affiche en continu une caméra autorisée dans le navigateur sur `localhost`, ou rejoue un fichier local à vitesse réelle. La vidéo de démonstration `Sheep.mp4` propose deux zones préchargées, avec la mangeoire 2 à gauche. La caméra nécessite l’autorisation du navigateur. Démarrez-la pour obtenir un aperçu puis arrêtez-la avant d’appliquer une calibration à partir de la dernière image.
- **Analyses et trajectoires** (`/analyses#trajectory`) permet de choisir une piste, rejouer son chemin, déplacer le curseur et ouvrir le repère de revue le plus proche. Le tracé s’interrompt sur les images où la piste disparaît. La durée par état et les verdicts sont exportés en CSV.
- Dans l’éditeur partagé, choisissez la mangeoire 1 ou 2, tracez un rectangle au sol au glisser-déposer ou en cliquant sur deux coins opposés. Le bouton **Effacer la zone sélectionnée** agit sur la mangeoire courante. La calibration est mémorisée pour la source lors du lancement.
- **Actif** correspond à un déplacement visible dans une fenêtre récente. **Immobile** signale l’absence de déplacement significatif après cette fenêtre. **Mange (estimé)** désigne une présence stable d’au moins deux secondes dans une des zones. En cas de cadrage incomplet ou d’historique trop court, l’état reste **Indéterminé**. Ces intitulés sont des estimations vidéo. La prise d’aliment se vérifie en revue.
- Le serveur CPU traite le Live et les nouvelles analyses à tour de rôle. Une analyse historique reste consultable pendant le Live.

## Numéros de piste et comptage

Le Live affiche uniquement des numéros de **1 à 40**. Une piste garde son numéro tant que celui-ci reste disponible. Si les 40 numéros sont occupés, un numéro appartenant à une piste hors champ peut être réattribué. Si 40 pistes sont visibles à la fois, les autres restent sans numéro affiché pendant cet instant. Le serveur garde une clé distincte pour chaque parcours, ainsi que ses points et ses verdicts, même si un numéro est réutilisé. Le CSV contient cette clé et le numéro d’affichage.

Le **pic de pistes simultanées** compte les pistes visibles sur une même image. Le nombre de **parcours enregistrés** couvre tout l’extrait et peut inclure des pistes fragmentées à la suite d’une occultation. Sur l’extrait de démonstration de 60 s, le pic est de 28 pistes et l’historique comporte 44 parcours. La carte permet de les afficher ensemble ou individuellement après traitement.
