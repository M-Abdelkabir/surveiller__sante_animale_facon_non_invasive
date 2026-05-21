# SheepWatch AI — Présentation

**Surveillance non invasive de la santé animale (moutons)**  
Projet AMAN-AI · MVP vision par ordinateur

---

## Plan

1. Contexte et objectifs  
2. **Partie 1** — Analyse hors temps réel (mode Batch / Précision)  
3. **Partie 2** — Surveillance quasi temps réel (mode Hybride)  
4. Comparaison des deux approches  
5. Interprétation des résultats  
6. Démonstration (captures d’écran)

---

## 1. Contexte

- **Problème :** suivre l’activité des moutons en bergerie sans capteur invasif.  
- **Capteur :** caméra fixe (fichier vidéo, webcam ou flux YouTube).  
- **Sorties :** états **Actif**, **Mange**, **Immobile** + suivi par ID.  
- **Limite actuelle :** proxy comportemental, pas un diagnostic vétérinaire certifié.

---

# PARTIE 1 — Détection hors temps réel

## Objectif

Analyse **différée** de la vidéo avec **haute précision** pour l’état « mange » et des **rapports exportables**.

## Pourquoi ce mode ?

| Raison | Détail |
|--------|--------|
| Coût CPU | GrabCut + ratio pixelique par frame analysée |
| Précision | Segmentation du mouton vs simple bbox |
| Livrables | Trajectoires, heatmap, CSV `rapport_moutons.csv` |

## Pipeline

```
Vidéo → YOLOv8 (mouton) → BoT-SORT → GrabCut → ratio surface ∩ zone repas
       → si hors zone : MOG2+KNN → ACTIF / IMMOBILE
       → cumul durées + trajectoire + vitesse max
```

## Approches clés

- **YOLOv8n-seg** — détection (classe COCO 18 = sheep)  
- **BoT-SORT** — ID stable par mouton  
- **GrabCut** — masque précis du corps  
- **Ratio surface** — seuils 35 % (MANGE), 8 % (APPROCHE)  
- **Zones repas** — polygones calibrés manuellement  

## Code — classification précise

```python
# analyze_behavior_precise() — ratio pixels mouton dans la zone
if ratio > 35.0:   state = 'MANGE'
elif ratio > 8.0:  state = 'APPROCHE'
else:              state = 'HORS ZONE'  → puis ACTIF/IMMOBILE via mouvement
```

## Capture d’écran — Mode Précision (accueil)

![Mode précision — accueil](screenshots/02_precision_accueil.png)

*Page `/precision` : lancement de l’analyse batch, export CSV.*

## Capture d’écran — Analyse en cours

![Analyse batch](screenshots/03_precision_analyse_en_cours.png)

*Barre de progression, traitement par sous-échantillonnage des frames.*

## Capture d’écran — Résultats et trajectoires

![Résultats batch](screenshots/04_precision_resultats.png)

*Tableau par mouton : temps Mange / Actif / Immobile, ratio surface, vitesse max ; carte des trajectoires.*

---

# PARTIE 2 — Quasi temps réel

## Objectif

**Surveillance continue** avec annotation vidéo et statistiques mises à jour en direct.

## Pourquoi « quasi » temps réel ?

- Threads séparés : **capture** et **IA**  
- Traitement de la dernière frame disponible (pas chaque frame)  
- Pipeline lourd sur **CPU** → latence variable  

## Pipeline hybride

```
Frame → MOG2+KNN + YOLOv8 + vision classique (3 passes)
      → fusion Soft-NMS → BoT-SORT
      → zone repas (20 % bbox) → MANGE
      → sinon mouvement → ACTIF / IMMOBILE
```

## Pourquoi l’hybride ?

| Composant | Rôle |
|-----------|------|
| YOLO | Détection robuste |
| MOG2 + KNN | Mouvements lents et rapides |
| Canny, Scharr, LBP | Rattrapage si YOLO manque un mouton |
| Soft-NMS | Fusion sans doublons agressifs |

## Capture d’écran — Dashboard live

![Dashboard temps réel](screenshots/01_dashboard_live.png)

*Page `/` : flux brut + flux annoté, tableau par ID, graphique de répartition des états.*

---

# Comparaison

| | Quasi temps réel | Hors temps réel |
|--|------------------|-----------------|
| **URL** | `/` | `/precision` |
| **Détection** | Hybride | YOLO seul |
| **« Mange »** | 20 % bbox dans zone | GrabCut + 35 % surface |
| **Usage** | Surveillance | Rapport / recherche |

---

# Interprétation des résultats

## Métriques produites

- Durées (s) par état et par mouton  
- Ratio surface moyen (%) — mode batch  
- Vitesse max (px/s) — mode batch  
- Comptes instantanés — mode live  

## Exemples d’interprétation

| Observation | Interprétation possible |
|-------------|-------------------------|
| Temps Mange élevé + ratio > 35 % | Alimentation normale prolongée |
| Temps Immobile élevé, ratio faible | Repos ou apathie — à contextualiser |
| Écart live « Mange » vs batch ratio bas | Le live surestime parfois (bbox vs surface réelle) |
| Vitesse max élevée | Déplacement brusque (stress, fuite, conflit) |

## Limites

- Seuils empiriques, pas de validation clinique dans le dépôt  
- Zones repas à recalibrer si la caméra bouge  
- Pas de métriques ML (accuracy, F1) commitées  

---

# Lancer la démo et régénérer les captures

```bash
# 1. Build (requirements allégés — voir README)
docker compose up --build app

# 2. Ouvrir
#    http://localhost:5003/          → live
#    http://localhost:5003/precision → batch

# 3. Captures automatiques (optionnel)
pip install playwright && playwright install chromium
python presentation/capture_screenshots.py
```

Les images sont enregistrées dans `presentation/screenshots/`.

---

*SheepWatch AI — AMAN-AI © 2024*
