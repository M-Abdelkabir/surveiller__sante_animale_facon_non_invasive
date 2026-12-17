# 🐑 SheepWatch AI - Analyse Technique et Explication des Pipelines

Ce document présente une analyse approfondie de l'architecture logicielle de **SheepWatch AI** (le serveur `app.py`) et explique en détail le fonctionnement et le code des **deux pipelines de traitement vidéo** :
1. **Le Pipeline Hybride Quasi Temps Réel** (Real-Time Hybrid Pipeline)
2. **Le Pipeline Batch Haute Précision** (High-Precision Batch Pipeline)

---

## 🛠️ Architecture Générale & Flux de Données

Le système repose sur un serveur **Flask** qui coordonne la capture vidéo et le traitement IA/Vision par ordinateur à travers plusieurs threads :
* **Thread de Capture** (`capture_and_process`) : Récupère les frames depuis la source configurée (Webcam, fichier vidéo local, ou flux YouTube extrait via `yt-dlp`) et les stocke de façon thread-safe dans la variable globale `raw_frame`.
* **Thread de Traitement Temps Réel** (`ai_worker`) : Récupère la dernière frame brute, applique le pipeline de traitement hybride (`process_frame`) et écrit le résultat dans `annotated_frame` qui est diffusé en MJPEG via le endpoint HTTP `/video_feed_annot`.
* **Thread Batch Haute Précision** (`batch_worker`) : Lancé de manière asynchrone à la demande, il exécute un traitement plus lourd sur un échantillon de frames sans bloquer le flux temps réel.

---

## ⚡ 1. Le Pipeline Hybride Quasi Temps Réel

Le but de ce pipeline est d'offrir une détection rapide et un suivi persistant des moutons tout en restant performant (idéalement exécutable sur CPU ou dans un conteneur léger).

### 🧬 Fonctionnement étape par étape

```mermaid
graph TD
    A[Frame brute BGR] --> B[Soustraction d'arrière-plan MOG2 + KNN]
    A --> C[Détection YOLOv8-seg]
    A --> D[Prétraitement d'images classique]
    
    B --> E[Détection de candidats classiques]
    D --> E
    
    C --> F[Fusion des Détections & Soft-NMS]
    E --> F
    
    F --> G[Tracking Multi-Objets BoT-SORT]
    G --> H[Classification comportementale temps réel]
    H --> I[Annotation premium & Rendu MJPEG]
```

### 🔍 Détails du Code & Implémentation

#### A. Soustraction d'arrière-plan (Vision par ordinateur classique)
Pour capturer le mouvement des moutons (qu'ils soient rapides ou lents), le code combine deux algorithmes célèbres : **MOG2** (mélange de gaussiennes) et **KNN** (k-plus proches voisins).

```python
# Initialisation des soustracteurs de fond
mog2 = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=40, detectShadows=False)
knn  = cv2.createBackgroundSubtractorKNN(history=400, dist2Threshold=400, detectShadows=False)

def get_fg_mask(bgr):
    """Union MOG2 + KNN — couvre moutons rapides ET lents."""
    blur  = cv2.GaussianBlur(bgr, (5, 5), 0)
    m_mog = mog2.apply(blur, learningRate=0.002)
    m_knn = knn.apply(blur,  learningRate=0.002)
    def clean(m):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  mkernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, mkernel, iterations=2)
        return m
    combined = cv2.bitwise_or(clean(m_mog), clean(m_knn))
    return cv2.morphologyEx(combined, cv2.MORPH_CLOSE, mkernel, iterations=2)
```
* **Bruit & Morphologie :** Les masques de mouvements bruts subissent une ouverture morphologique (`MORPH_OPEN`) pour supprimer le bruit de sel et poivre, puis une fermeture (`MORPH_CLOSE`) pour combler les trous à l'intérieur des silhouettes détectées.

#### B. Détection classique de candidats (`detect_classic`)
Pour suppléer l'apprentissage profond (Deep Learning) si YOLO rate un mouton à cause d'une mauvaise exposition ou d'une occlusion partielle, trois passes classiques cherchent des contours candidats :
1. **Passes MOG2+KNN :** Analyse les contours des zones en mouvement.
2. **Contours Canny + Scharr :** Combine le filtre de Canny (contours fins) et les gradients de Scharr (contours épais) sur l'image filtrée par CLAHE (rehaussement de contraste local adaptatif).
3. **Texture Adaptative :** Seuil adaptatif sur CLAHE pour capturer la texture de la laine.

Chaque boîte englobante (bounding box) candidate est validée via le score de **LBP (Local Binary Patterns)** qui analyse la rugosité de la texture (laine du mouton vs arrière-plan) :
```python
def lbp_score(gray_roi):
    if gray_roi.size < 100: return 0.5
    try:
        lbp = local_binary_pattern(gray_roi, P=8, R=1, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0,10), density=True)
        return float(np.sum(hist**2)) # Somme des carrés : homogénéité de la texture
    except:
        return 0.5
```

#### C. Fusion de modèles et Soft-NMS (`fuse_detections`)
YOLOv8-seg et le détecteur classique produisent tous deux des boîtes englobantes.
* YOLOv8-seg a une priorité absolue.
* Les candidats classiques sont conservés uniquement si leur intersection (IoU) avec les boîtes YOLO est faible (inférieure à `NMS_IOU = 0.40`).
* **Soft-NMS** applique une décroissance exponentielle du score de confiance aux boîtes qui se chevauchent fortement, plutôt qu'une suppression stricte, ce qui évite de rater deux moutons serrés l'un contre l'autre.

```python
def soft_nms(boxes, scores, sigma=0.5, min_score=0.08):
    # Les scores des boîtes superposées sont réduits selon la formule :
    # score_j = score_j * exp(- IoU(best, j)^2 / sigma)
```

#### D. Tracking Multi-Objets BoT-SORT
Les boîtes de détection fusionnées sont envoyées au tracker de l'état de l'art **BoT-SORT** (`boxmot.trackers.tracker_zoo.create_tracker`). Afin de maximiser les performances sur CPU et Docker, la fonction de ré-identification (ReID) par réseau de neurones profond est désactivée (`with_reid: False`). Le suivi se fait par filtre de Kalman et association par l'algorithme hongrois sur l'IoU des boîtes.

#### E. Classification comportementale temps réel (`process_frame`)
Pour chaque mouton suivi (ID unique persistant), le comportement est classé en temps réel selon une logique géométrique et cinématique rapide :
1. **Mange (`MANGE`) :** Si le chevauchement entre la boîte englobante du mouton et le masque de la zone d'alimentation manuelle dépasse le seuil :
   $$\text{Ratio d'Overlap} = \frac{\text{Pixels de la Zone d'Alimentation dans la Bounding Box}}{\text{Surface totale de la Bounding Box}} \ge 20\%$$
2. **Actif (`ACTIF`) :** Si le mouton n'est pas dans la zone de repas, on calcule la densité de mouvement local au sein de sa boîte englobante grâce au masque de soustraction de fond `fg_mask`. Si cette proportion dépasse $7\%$, le mouton est classifié comme **Actif**.
3. **Immobile (`IMMOBILE`) :** Si le mouvement local est inférieur à $7\%$, le mouton est au repos.

---

## 🔬 2. Le Pipeline Batch Haute Précision

Destiné à l'analyse fine (par exemple pour la recherche comportementale en différé), ce pipeline tourne en tâche de fond de manière asynchrone sur un nombre défini de frames. Il élimine les approximations géométriques des boîtes englobantes au profit d'une segmentation pixel par pixel.

### 🧬 Fonctionnement étape par étape

```mermaid
graph TD
    A[Lancement de l'Analyse Batch] --> B[Lecture frame par frame avec pas 'step']
    B --> C[Détection YOLOv8 + Tracking BoT-SORT]
    C --> D[Découpage de la Bounding Box]
    D --> E[Segmentation fine par l'algorithme GrabCut]
    E --> F[Intersection pixel-à-pixel avec le masque de zone]
    F --> G[Classification précise : MANGE / APPROCHE / HORS ZONE]
    G --> H[Calcul de la trajectoire et de la vitesse réelle px/s]
    H --> I[Mise à jour des stats & Export CSV]
```

### 🔍 Détails du Code & Implémentation

#### A. Traitement Asynchrone & Échantillonnage
Le pipeline batch est initié via `/api/batch/start` qui lance le thread `batch_worker()`. Pour des raisons d'optimisation, il utilise un pas de saut de frames (`step=4` ou `5`). Si une vidéo tourne à 30 FPS, un pas de 5 signifie qu'on analyse 6 images par seconde réelles, ce qui est largement suffisant pour du comportement animal et divise le temps de calcul par 5.

```python
for _ in range(step - 1): 
    cap.read() # Saute les frames intermédiaires
ret, frame = cap.read() # Lit la frame à analyser
```

#### B. Segmentation pixel-par-pixel via l'algorithme GrabCut
Le pipeline hybride temps réel utilise une boîte englobante rectangulaire pour détecter si un mouton est dans la zone de repas. Cependant, un rectangle contient beaucoup de pixels de fond inutile (ex. le sol, les barrières).

Pour résoudre ce problème, le mode haute précision isole la silhouette exacte du mouton avec **l'algorithme GrabCut** :
```python
def segment_sheep_grabcut(img, bbox, iter_count=GRABCUT_ITER):
    """Segmentation fine par GrabCut (Modèle GMM + Graph Cut)."""
    x1, y1, x2, y2 = bbox
    # ... Sécurisation des coordonnées ...
    mask = np.zeros((h, w), np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    rect = (x1, y1, bw, bh)
    
    try:
        # GrabCut initialise une segmentation automatique basée sur un rectangle
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, iter_count, cv2.GC_INIT_WITH_RECT)
        # On ne garde que les pixels classés comme "certainement premier plan" ou "probablement premier plan"
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        return mask2
    except:
        # Fallback sur un masque rectangulaire si GrabCut échoue
        mask2 = np.zeros((h, w), np.uint8)
        mask2[y1:y2, x1:x2] = 1
        return mask2
```
* **Principe Mathématique :** GrabCut modélise l'arrière-plan et le premier plan à l'aide de **mélanges de gaussiennes (GMM - Gaussian Mixture Models)**. Il formule ensuite la segmentation comme un problème de **coupe minimale de graphe (Graph Cut / Min-Cut)** en minimisant une fonction d'énergie qui pénalise les discontinuités de couleur et de texture aux frontières du mouton.

#### C. Classification comportementale haute précision
Une fois le masque binaire précis du corps du mouton obtenu (`sheep_mask`), le pipeline calcule l'intersection pixel par pixel avec le masque de la zone d'alimentation (`zone_mask`) :
```python
def analyze_behavior_precise(sheep_mask, zone_mask):
    """Classification par ratio de surface réelle."""
    sheep_pixels = cv2.countNonZero(sheep_mask)
    if sheep_pixels == 0: return 'HORS ZONE', 0.0

    # Intersection logique AND entre le corps du mouton et la zone
    overlap = cv2.bitwise_and(sheep_mask, sheep_mask, mask=zone_mask)
    overlap_pixels = cv2.countNonZero(overlap)
    ratio = (overlap_pixels / sheep_pixels) * 100.0

    # Classification selon des seuils précis
    if ratio > THRESH_MANGE: # > 35% du corps du mouton est dans la mangeoire
        state = 'MANGE'
    elif ratio > THRESH_APPROCHE: # Entre 8% et 35% (le mouton s'approche)
        state = 'APPROCHE'
    else:
        state = 'HORS ZONE'

    return state, round(ratio, 2)
```

Cette méthode permet d'identifier très précisément les phases d'approche distinctes des phases d'alimentation réelle.

#### D. Trajectographie & Profil de Vitesse réel
Le pipeline batch calcule également :
* **Le centroïde exact** de chaque mouton à chaque frame $t$ : $C_t = (cx, cy)$.
* **La vitesse instantanée** entre deux frames $t-1$ et $t$ séparées par un intervalle de temps $\Delta t$ :
  $$\text{Distance } d = \sqrt{(cx_t - cx_{t-1})^2 + (cy_t - cy_{t-1})^2}$$
  $$\text{Vitesse } v = \frac{d}{\Delta t} \text{ (en pixels par seconde)}$$
* **La vitesse maximale** enregistrée pour chaque individu, permettant d'étudier la réactivité physique des moutons.

Ces trajectoires sont ensuite dessinées dynamiquement sur l'interface via un composant **HTML5 Canvas** (dans `precision.html`), avec des fonctionnalités avancées de **Heatmap** (carte de chaleur de présence) et de sélection individuelle interactive.

---

## 📊 Tableau Comparatif Synthétique

| Caractéristique | ⚡ Pipeline Hybride Temps Réel | 🔬 Pipeline Batch Haute Précision |
| :--- | :--- | :--- |
| **Objectif** | Monitoring continu et alertes instantanées | Analyse scientifique, trajectoires et rapports détaillés |
| **Vitesse d'exécution** | Rapide (Quasi-Temps Réel) | Plus lente (Exécutée en tâche de fond asynchrone) |
| **Type de Segmentation** | Boîtes englobantes rectangulaires (Bbox) | Segmentation fine des contours (GrabCut - pixel-perfect) |
| **Calcul comportemental** | Ratio de surface de la Bbox sur la zone | Ratio de surface réelle du corps (pixels) sur la zone |
| **Comportements détectés** | `MANGE`, `ACTIF`, `IMMOBILE` | `MANGE`, `APPROCHE`, `ACTIF`, `IMMOBILE` |
| **Trajectoires** | Non représentées graphiquement | Tracées sur carte, Heatmap interactive |
| **Calcul cinématique** | Non disponible | Vitesse instantanée & Vitesse maximale (px/s) |
| **Exportation** | Dashboard Web dynamique | Export CSV complet & Tableaux statistiques |

---

> [!NOTE]
> La force de **SheepWatch AI** réside dans ce couplage hybride : la réactivité du modèle temps réel assure le flux d'affichage dynamique, tandis que la robustesse mathématique du mode batch fournit des métriques fiables et scientifiquement rigoureuses pour l'analyse comportementale sur le long terme.
