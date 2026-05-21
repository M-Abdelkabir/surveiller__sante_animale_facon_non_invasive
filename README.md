# SheepWatch AI - Surveillance Santé Animale

Système de surveillance non-invasive et analyse comportementale des moutons en quasi temps réel, basé sur YOLOv8-seg, BoT-SORT et MOG2.

## Fonctionnalités du MVP
- **Suivi Multi-Objets** : Identification unique persistante via BoT-SORT.
- **Analyse Comportementale** : Classification automatique (Actif, Mange, Immobile) basée sur le mouvement et la géométrie.
- **Interface Premium** : Dashboard web moderne avec flux vidéo haute performance.
- **Mise à jour Dynamique** : Changez de source vidéo (Fichier, Webcam, YouTube) directement depuis l'interface sans redémarrage.
- **Pipeline Hybride** : Combine Deep Learning (segmentation) et Vision Classique (mouvement).

## Installation et Lancement

### Localement
1. **Prérequis** : Python 3.10+
2. **Installation** :
   ```bash
   pip install -r requirements.txt
   ```
3. **Lancement** :
   ```bash
   python app.py
   ```
4. **Accès** : [http://localhost:5000](http://localhost:5000)

### via Docker (Recommandé)
```bash
docker compose up --build app
```
- **Dashboard** : [http://localhost:5003](http://localhost:5003) (port mappé dans `docker-compose.yml`)
- **Jupyter Lab** (optionnel) : `docker compose up -d jupyter` → [http://localhost:8894](http://localhost:8894)

> **Note build :** `requirements.txt` n’installe que les paquets manquants dans l’image Ultralytics (Flask, BoxMOT, scikit-image, yt-dlp). Les anciennes versions figées (`numpy==1.24.3`, `opencv-python==4.8`, Jupyter dans le même fichier) provoquaient des conflits et des timeouts pip.

## Structure du Projet
- `app.py` : Serveur Flask et coeur du traitement vidéo.
- `templates/` : Dashboard web (design premium).
- `notebooks/` : Expérimentations et reproduction du MVP.
    - `sheep_monitoring_step_by_step.ipynb` : **Tutoriel pas-à-pas** (nouveau).
    - `mvp_reproduction.ipynb` : Reproduction directe du pipeline.
    - `behavior_analysis_deep_dive.ipynb` : Analyse approfondie des seuils.
- `requirements.txt` : Liste des dépendances.

## Configuration
Utilisez le **Panneau de Configuration** sur le dashboard pour changer la source :
- **Fichier local** : `sheep.mp4`
- **Webcam** : `0`
- **YouTube** : Collez simplement le lien (ex: `https://www.youtube.com/watch?v=...`)

---
&copy; 2024 Project AMAN-AI
# surveiller__sante_animale_facon_non_invasive
