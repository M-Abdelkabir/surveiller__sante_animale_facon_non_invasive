# 🐑 Architecture Globale & Pipelines Technologiques de SheepWatch AI

Ce document présente l'architecture logicielle complète et le fonctionnement des **pipelines de traitement** de **SheepWatch AI**, un système d'analyse et de surveillance non invasive de la santé et du comportement des animaux (moutons) basé sur la vision par ordinateur hybride et le Deep Learning.

---

## 🏗️ 1. L'Orchestrateur Multi-Threaded (Flask & Concurrence)

Pour concilier l'acquisition vidéo en continu (jusqu'à 30 FPS) et le traitement par intelligence artificielle gourmand en ressources, le système s'articule autour d'un serveur **Flask** orchestrant **trois threads asynchrones** qui communiquent de manière thread-safe via des verrous (`threading.Lock`) :

1. **Thread de Capture (`capture_and_process`)** : Récupère les trames de la source (Webcam local USB, fichier vidéo ou flux YouTube résolu via `yt-dlp`) et écrit continuellement l'image brute dans la variable globale `raw_frame`.
2. **Thread Temps Réel (`ai_worker`)** : Lit en continu la dernière `raw_frame`, applique le **Pipeline Hybride Temps Réel**, et écrit le flux annoté dans `annotated_frame` (diffusé en MJPEG via le endpoint HTTP `/video_feed_annot`).
3. **Thread Batch Haute Précision (`batch_worker`)** : Lancé à la demande via une requête POST sur `/api/batch/start`, il analyse une vidéo à un rythme optimisé (saut de frames) en tâche de fond en appliquant le **Pipeline Haute Précision** sans bloquer le flux temps réel.

### 📊 Schéma d'Orchestration Globale

```mermaid
graph TD
    %% Source et Acquisition %%
    subgraph Acquisition ["Flux d'Entrée Vidéo"]
        Src[Caméra / Fichier MP4 / YouTube] -->|yt-dlp| Cap[Thread de Capture : capture_and_process]
    end

    %% Base de données en mémoire protégée %%
    subgraph SharedMemory ["Mémoire Partagée Thread-Safe"]
        RF[raw_frame]
        AF[annotated_frame]
        SS[sheep_stats : stats réelles]
        BS[batch_status : stats haute-précision]
        FZ[MANUAL_FEEDING_ZONES : Zones utilisateur]
        
        lock1((frame_lock)) -.-> RF
        lock1 -.-> AF
        lock2((stats_lock)) -.-> SS
        lock3((batch_lock)) -.-> BS
        lock4((zones_lock)) -.-> FZ
    end

    %% Pipeline Temps Réel %%
    subgraph RealTimePipeline ["Pipeline Temps Réel (ai_worker)"]
        RF -->|Lecture| AI[process_frame : Pipeline Hybride CV + YOLO]
        AI -->|Écriture| AF
        AI -->|Mise à jour| SS
        FZ -->|Lecture| AI
    end

    %% Pipeline Batch %%
    subgraph BatchPipeline ["Pipeline Haute Précision (batch_worker)"]
        RF2[Vidéo Source] -->|Saut de Trames 'step'| BP[batch_worker : GrabCut + YOLO]
        BP -->|Mise à jour| BS
        FZ -->|Lecture| BP
    end

    %% Frontend et Consommateurs %%
    subgraph Interfaces ["Serveur HTTP Flask & Clients UI"]
        UI_Dash[Dashboard Temps Réel : /video_feed_annot]
        UI_Prec[Rapports & Trajectoires : /precision]
        
        AF -->|Flux MJPEG| UI_Dash
        SS -->|API /api/stats| UI_Dash
        BS -->|API /api/batch/status| UI_Prec
        UI_Prec -->|Dessin dynamique| UI_Canvas[HTML5 Canvas Overlay]
    end
    
    style SharedMemory fill:#1e1e2f,stroke:#6c5ce7,stroke-width:2px,color:#fff
    style RealTimePipeline fill:#1b2a47,stroke:#00d2ff,stroke-width:2px,color:#fff
    style BatchPipeline fill:#2a1b47,stroke:#a832a4,stroke-width:2px,color:#fff
    style Interfaces fill:#131516,stroke:#2ed573,stroke-width:2px,color:#fff
```

---

## ⚡ 2. Le Pipeline Hybride Quasi Temps Réel

Ce pipeline a pour objectif de détecter instantanément les animaux et de suivre leur comportement (`MANGE`, `ACTIF`, `IMMOBILE`) de manière fluide. Il intègre de la **Vision par ordinateur classique** pour pallier les éventuels ratés du Deep Learning en cas d'occlusions ou de mauvaise luminosité, le tout fusionné intelligemment.

### 🧬 Algorithme étape par étape

1. **Extraction du Masque de Mouvement (`get_fg_mask`)** :
   - Fusionne les résultats de deux soustracteurs de fond complémentaires : **MOG2** (Mélange de Gaussiennes) et **KNN** (k-Plus Proches Voisins) pour capturer les mouvements rapides et lents.
   - Applique des filtres morphologiques (Ouverture morphologique pour éliminer le bruit, puis Fermetures morphologiques itératives pour lisser et regrouper les silhouettes).
2. **Détection de Candidats Classiques (`detect_classic`)** :
   - Analyse les contours du masque de mouvement.
   - Extrait les contours à partir des filtres de gradients **Canny** et **Scharr** renforcés par une égalisation adaptative du contraste (**CLAHE**).
   - Valide chaque boîte candidate par une analyse de rugosité de texture via des **LBP (Local Binary Patterns)** pour confirmer qu'il s'agit de la texture de la laine du mouton (et non du vent dans les feuillages).
3. **Détection par Apprentissage Profond (`detect_yolo`)** :
   - Exécute un modèle de segmentation léger **YOLOv8-seg** ciblant la classe *sheep* (ID 18).
4. **Fusion des Détections et Soft-NMS (`fuse_detections`)** :
   - Les détections YOLOv8-seg reçoivent une priorité absolue.
   - Les candidats classiques ne sont retenus que s'ils ne se superposent pas aux boîtes YOLO (IoU < 0,40).
   - Application d'un **Soft-NMS** (Non-Maximum Suppression doux) : au lieu de supprimer brusquement les boîtes adjacentes, il applique une décote exponentielle aux scores de confiance, permettant de dissocier deux moutons collés.
5. **Tracking Multi-Objets (BoT-SORT)** :
   - Associe les détections d'une frame à l'autre à l'aide d'un filtre de Kalman et de l'algorithme hongrois. Pour préserver les performances CPU, la ré-identification par deep learning (ReID) est désactivée.
6. **Classification du Comportement** :
   - **`MANGE`** : Si l'intersection entre le rectangle du mouton (Bounding Box) et le masque de la mangeoire (Zone repas) est supérieure ou égale à **$20\%$**.
   - **`ACTIF`** : Si non-mangeur, calcule la densité de pixels en mouvement à l'intérieur de sa boîte. Si cette densité est supérieure à **$7\%$**, le mouton est classé Actif.
   - **`IMMOBILE`** : Si le mouvement est inférieur ou égal à **$7\%$**.

```mermaid
flowchart TD
    A[Frame brute BGR] --> B1[Soustraction d'Arrière-Plan MOG2 + KNN]
    A --> B2[Gradient & Texture : CLAHE + Canny + Scharr]
    A --> B3[Deep Learning : YOLOv8-seg]
    
    B1 --> C1[Contours de Mouvement]
    B2 --> C2[Fermeture morphologique]
    C1 --> D1[Candidats Classiques]
    C2 --> D1
    
    D1 --> D2[Validation de Texture par LBP]
    
    B3 --> E[Fusion des Détections]
    D2 -->|Si IoU < 0.40 avec YOLO| E
    
    E --> F[Soft-NMS]
    F --> G[Tracking Multi-Objets BoT-SORT]
    
    G --> H{Mouton dans Zone Repas ?}
    H -->|Oui : Overlap Bbox >= 20%| I1[Comportement : MANGE]
    H -->|Non| J{Mouvement local > 7%}
    J -->|Oui| I2[Comportement : ACTIF]
    J -->|Non| I3[Comportement : IMMOBILE]
    
    I1 & I2 & I3 --> K[Calcul & Rendu d'Annotations Premium]
    K --> L[Diffusion MJPEG /video_feed_annot]
```

---

## 🔬 3. Le Pipeline Batch Haute Précision

Ce second pipeline est destiné aux analyses statistiques rigoureuses et scientifiques. Il élimine les approximations spatiales des boîtes englobantes rectangulaires (qui contiennent souvent du décor indésirable) en segmentant précisément la silhouette de chaque animal à l'aide d'une approche hybride pixel-à-pixel.

### 🧬 Algorithme étape par étape

1. **Échantillonnage Temporel (Saut de Trames)** :
   - Pour ne pas saturer le CPU, le worker saute un nombre prédéfini de trames (`step=5`). Sur une vidéo à 30 FPS, cela correspond à analyser 6 trames par seconde, largement suffisant pour de la cinématique animale.
2. **Détection YOLOv8 & Tracking** :
   - Isole les boîtes englobantes des moutons d'une trame échantillonnée à l'autre.
3. **Segmentation Fine par GrabCut (`segment_sheep_grabcut`)** :
   - Initialise l'algorithme **GrabCut** (modélisation de l'arrière-plan et du premier plan par des mélanges de gaussiennes - GMM) à l'intérieur du rectangle détecté par YOLO.
   - Résout le problème de segmentation via une coupe de graphe minimale (**Graph Cut / Min-Cut**) pour détacher les pixels du corps du mouton des textures du sol ou des barrières.
4. **Calcul d'Overlap Réel Pixel-à-Pixel** :
   - Calcule l'intersection exacte (opérateur logique *AND*) entre le masque binaire précis du mouton et le masque binaire de la zone d'alimentation.
5. **Classification Comportementale Multi-Seuils** :
   - **`MANGE`** : Plus de **$35\%$** des pixels réels de la silhouette du mouton sont dans la mangeoire.
   - **`APPROCHE`** : Entre **$8\%$** et **$35\%$** des pixels réels touchent la mangeoire (permet de comptabiliser l'intérêt de l'animal avant le repas).
   - **`HORS ZONE`** : Moins de **$8\%$** de chevauchement. (Utilise ensuite le mouvement local pour distinguer `ACTIF` ou `IMMOBILE`).
6. **Cinématique & Profil de Vitesse** :
   - Identifie le centroïde exact $C(x, y)$ de l'animal via ses moments géométriques.
   - Calcule la vitesse instantanée réelle entre $t-1$ et $t$ en pixels par seconde : 
     $$v(t) = \frac{\sqrt{(x_t - x_{t-1})^2 + (y_t - y_{t-1})^2}}{\Delta t}$$
   - Détermine la vitesse maximale atteinte par chaque individu.
7. **Rendus Graphiques & Exports** :
   - Génère une carte de chaleur (**Heatmap**) dynamique.
   - Permet d'exporter l'intégralité de la télémétrie comportementale et cinématique au format CSV.

```mermaid
flowchart TD
    A[Lancement de l'Analyse Batch] --> B[Lecture trame t avec pas 'step']
    B --> C[Détection YOLOv8-seg + Tracking BoT-SORT]
    C --> D[GrabCut : Modélisation GMM + Coupe Graphe]
    D --> E[Masque Pixel-Perfect de la Silhouette du Mouton]
    
    E --> F[Intersection logique avec Masque de la Mangeoire]
    F --> G{Ratio de pixels en overlap}
    
    G -->|> 35%| H1[État : MANGE]
    G -->|Entre 8% et 35%| H2[État : APPROCHE]
    G -->|< 8%| H3[Hors Zone : ACTIF / IMMOBILE via mouvement]
    
    E --> I[Calcul du Centroïde de la Silhouette]
    I --> J[Calcul de la Vitesse Instantanée : v = dist / delta_t]
    J --> K[Mise à jour des Trajectoires et Calcul de Vitesse Max]
    
    H1 & H2 & H3 & K --> L[Enregistrement de la Télémétrie dans batch_status]
    L --> M[Visualisation : Heatmap / Trajectoire Canvas]
    L --> N[Export de Données : Fichier CSV]
```

---

## 📊 4. Tableau Comparatif Synthétique des Pipelines

Le couplage de ces deux pipelines apporte au système une polyvalence exceptionnelle : le temps réel fournit une alerte immédiate en cas de problème, tandis que le mode batch fournit la rigueur statistique requise pour des analyses comportementales ou vétérinaires poussées.

| Caractéristique | ⚡ Pipeline Hybride Temps Réel | 🔬 Pipeline Batch Haute Précision |
| :--- | :--- | :--- |
| **Objectif Principal** | Monitoring continu en direct et alertes immédiates | Analyse comportementale rigoureuse, étude de trajectoire |
| **Fréquence de calcul** | ~20-30 FPS (Quasi-Temps Réel) | Échantillonné (ex. toutes les 5 frames, asynchrone) |
| **Précision Spatiale** | Rectangle englobant (Bounding Box) | Silhouette exacte au pixel près (GrabCut Min-Cut) |
| **Algorithme IA** | YOLOv8-seg + Vision Classique (MOG2, KNN, LBP) | YOLOv8-seg + GrabCut (Modèle GMM) |
| **Calcul comportemental** | Proportion de la Bounding Box sur la zone | Proportion exacte du corps de l'animal dans la zone |
| **États Comportementaux** | `MANGE`, `ACTIF`, `IMMOBILE` | `MANGE`, `APPROCHE`, `ACTIF`, `IMMOBILE` |
| **Télémétrie Cinématique** | Non disponible | Vitesse instantanée, vitesse maximale (px/s), trajectoires |
| **Visualisation avancée** | Flux vidéo avec étiquettes premium | Heatmap d'occupation, tracés interactifs par individu |
| **Sortie de données** | Interface web animée | Export CSV structuré pour analyses externes |

---

> [!TIP]
> **Pourquoi cette architecture hybride est performante ?**
> La segmentation par GrabCut est une opération lourde qui pénaliserait le flux temps réel. En la déportant dans le thread batch asynchrone et en limitant son exécution aux rectangles ciblés par YOLO à intervalles échantillonnés, **SheepWatch AI** conserve une interface web fluide tout en offrant des rapports scientifiques d'une précision millimétrique.
