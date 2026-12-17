# 🐑 Comment suivre un Mouton sans jamais le perdre ?

Le suivi d'animaux individuels au sein d'un troupeau homogène est l'un des plus grands défis de la vision par ordinateur. Les moutons se ressemblent visuellement, se chevauchent fréquemment (occlusions) et se déplacent de manière imprévisible.

Ce document explique **comment fonctionne le suivi persistant actuel** dans SheepWatch AI, et fournit des **solutions concrètes** pour optimiser le système afin de ne perdre aucun ID.

---

## 🛠️ 1. Comment le système actuel évite de perdre les ID ?

SheepWatch AI utilise **BoT-SORT** (State-of-the-Art en Multi-Object Tracking) qui repose sur quatre mécanismes pour maintenir l'identité d'un animal d'une image à l'autre.

```mermaid
graph TD
    A[Frame t : Détections Fusionnées] --> B[BoT-SORT Tracker]
    
    subgraph Mecanismes ["Moteurs de Persistance"]
        B --> C[1. Filtre de Kalman : Prédiction de trajectoire]
        B --> D[2. Algorithme Hongrois : Association IoU optimale]
        B --> E[3. Détecteur Hybride : Évite les trous de détection]
        B --> F[4. Compensation de Mouvement : Caméra instable]
    end
    
    C & D & E & F --> G[Frame t+1 : Maintien de l'ID unique #X]
```

### A. Le Filtre de Kalman (Prédiction Cinématique)
Si un mouton se déplace derrière une barrière ou est masqué temporairement par un autre mouton, sa boîte de détection disparaît. 
* **Le rôle du Filtre de Kalman** : Il estime en continu la position future de l'animal en fonction de sa vitesse et de sa direction historique.
* **L'effet** : Même si le mouton est caché pendant 1 à 2 secondes (occlusion), le système prédit où il se trouve et recolle son ID dès qu'il réapparaît.

### B. L'Algorithme Hongrois (Association Mathématique)
À chaque nouvelle image, le système calcule le coût de chevauchement (**IoU - Intersection over Union**) entre les positions prédites par le Filtre de Kalman et les nouvelles détections réelles.
* **Le rôle de l'algorithme** : Il résout le problème d'affectation globale en s'assurant que la somme globale des distances de chevauchement est minimisée. Cela évite que deux ID soient intervertis lorsque deux moutons se croisent de très près.

### C. La Robustesse du Détecteur Hybride
Un tracker ne peut suivre que ce qui est détecté. Si YOLO rate un mouton à cause d'une mauvaise exposition lumineuse, la piste risque de s'éteindre.
* **La solution hybride** : Le détecteur classique (MOG2, KNN, gradients Canny/Scharr) prend le relais si YOLO faiblit, garantissant une détection continue qui alimente le tracker sans interruption.

### D. La Compensation de Mouvement de la Caméra (GMC / Global Motion Compensation)
Dans une bergerie, la caméra peut vibrer (vent sur le poteau, chocs physiques sur la structure) ou être orientée à distance par un opérateur (PTZ - Pan/Tilt/Zoom).
* **Le Problème** : Si la caméra tremble ou bouge, tous les pixels de l'image se déplacent. Le Filtre de Kalman, qui suppose que la caméra est fixe, va projeter la boîte prédiction à un endroit erroné, ce qui conduit à une perte immédiate de l'ID.
* **Le rôle de la GMC** : BoT-SORT extrait dynamiquement des points d'intérêt à l'arrière-plan (via l'algorithme d'analyse d'image classique **ORB** ou des techniques d'alignement de flux optique) pour mesurer le déplacement global de la caméra entre deux images.
* **L'effet** : Il calcule une matrice de transformation affine pour modéliser le mouvement de la caméra et applique la correction inverse aux prédictions du Filtre de Kalman. Les boîtes restent virtuellement "soudées" sur les moutons, même si la caméra tremble violemment.

---

## 🚀 2. Comment optimiser le code pour un suivi infaillible ?

Si vous constatez que des moutons perdent parfois leur ID dans des conditions complexes (longues occlusions, troupeau très dense), voici **deux leviers majeurs** à activer directement dans le code.

### Levier A : Activer la Ré-identification Profonde (ReID)
Actuellement, pour fonctionner de manière ultra-rapide sur CPU, la ré-identification par deep learning est désactivée :
```python
TRACKER_KWARGS = {'evolve_param_dict': {'with_reid': False}}
```
* **Le concept ReID** : Le tracker extrait un vecteur de caractéristiques visuelles (Embedding) de la laine et de la tête du mouton grâce à un réseau de neurones CNN léger. 
* **L'avantage** : Même si le mouton disparaît pendant 10 secondes et réapparaît à l'autre bout de l'enclos, le système compare sa signature visuelle et retrouve son ID historique (ex: Mouton #4) au lieu d'en créer un nouveau.

👉 **Comment l'activer dans le code ?**
Modifiez la ligne 103 de `app.py` par :
```python
TRACKER_KWARGS = {
    'evolve_param_dict': {
        'with_reid': True,
        'reid_model': 'osnet_x0_25_market1501.pt' # Modèle ultra-léger et performant
    }
}
```

---

### Levier B : Ajuster les Hyperparamètres du Tracker
Dans `app.py`, vous pouvez configurer finement le comportement de BoT-SORT pour lui donner une meilleure "mémoire" et une plus grande tolérance aux perturbations.

Ajoutez ou modifiez les paramètres de création du tracker à la ligne 109 de `app.py` :

```python
# Configuration avancée du Tracker pour éviter la perte d'ID
TRACKER_KWARGS = {
    'evolve_param_dict': {
        'with_reid': False, # Reste False si uniquement sur CPU sans GPU
        'track_high_thresh': 0.35, # Seuil de détection élevée pour initier une piste
        'track_low_thresh': 0.10,  # Seuil de détection basse pour maintenir une piste existante
        'new_track_thresh': 0.45,  # Seuil pour créer un nouvel ID
        'track_buffer': 90,        # Mémoire historique (en frames) ! 
                                   # À 30 FPS, le tracker attend 3 secondes complètes
                                   # avant de déclarer une piste morte et de perdre l'ID.
        'match_thresh': 0.70       # Seuil d'association IoU (plus bas = plus tolérant aux sauts)
    }
}
```

---

## 💡 3. Bonnes Pratiques d'Installation de la Caméra

Au-delà de l'algorithme, la disposition physique de la caméra joue un rôle critique dans la persistance du suivi :

1. **L'Angle de Vue (La Plongée est reine)** : 
   - ❌ **À éviter** : Caméra installée à hauteur d'homme (vue horizontale). Les moutons s'occluent constamment les uns les autres.
   -  **À privilégier** : Caméra fixée en hauteur orientée vers le bas (vue de dessus ou plongée à 45°). Cela sépare visuellement les animaux et élimine 90% des occlusions.
2. **L'Éclairage Constant** :
   - Évitez les ombres portées mouvantes ou les rayons directs du soleil qui altèrent la détection de texture (LBP) et modifient brutalement les couleurs nécessaires au tracker.
3. **Délimitation des Zones d'Alimentation** :
   - Assurez-vous que les zones repas dessinées sur l'interface sont larges pour englober le mouton même s'il recule légèrement sa boîte de détection.
