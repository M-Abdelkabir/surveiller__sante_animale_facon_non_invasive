# 🐑 Enjeux et Fonctionnalités de SheepWatch AI

Ce document détaille les **enjeux majeurs** (agronomiques, vétérinaires, éthiques et économiques) de la surveillance animale non invasive, ainsi que les **fonctionnalités concrètes** développées au sein de **SheepWatch AI** pour y répondre.

---

## 🎯 1. Les Enjeux de la Surveillance Non Invasive

L'élevage moderne fait face à un triple défi : améliorer le bien-être animal, faire face à la pénurie de main-d'œuvre et optimiser la rentabilité économique. La surveillance non invasive par vision par ordinateur apporte des solutions clés à ces problématiques.

### A. L'Enjeu du Bien-Être Animal (Welfare)
* **Zéro Stress & Pas de Blessure** : Les méthodes de suivi traditionnelles nécessitent la pose de colliers connectés, de boucles auriculaires IoT ou de puces sous-cutanées. Ces manipulations génèrent du stress physique et psychologique et présentent des risques d'infections ou d'arrachage. La vision par ordinateur est **$100\%$ passive et invisible** pour l'animal.
* **Respect des comportements naturels** : L'absence d'équipements portés garantit que l'animal conserve ses mouvements naturels sans aucune gêne physique.

### B. L'Enjeu de la Santé & Détection Précoce
* **Changements comportementaux subtils** : La réduction du temps d'alimentation (anorexie), l'isolement social ou une baisse drastique d'activité (léthargie) sont les tout premiers signes cliniques de pathologies graves (cétose, mammite, piétin, troubles digestifs).
* **Alerte anticipée** : SheepWatch AI mesure en continu la durée exacte passée à la mangeoire et le niveau d'activité, permettant de repérer un animal affaibli **plusieurs jours avant** l'apparition de symptômes physiques visibles à l'œil nu.

### C. L'Enjeu Économique et de Gestion d'Élevage
* **Optimisation des coûts vétérinaires** : Détecter une maladie de manière précoce permet d'intervenir rapidement avec des traitements légers, évitant l'usage massif d'antibiotiques ou la perte de l'animal.
* **Suivi de l'efficacité alimentaire** : Identifier quels animaux s'alimentent correctement permet d'ajuster les rations globales et de détecter les comportements de domination (animaux dominants bloquant l'accès à la mangeoire).

### D. L'Enjeu de Main-d'Œuvre (Pénurie de personnel)
* **Surveillance 24h/24 automatisée** : Les exploitations s'agrandissent mais le personnel qualifié diminue. Automatiser la surveillance visuelle nocturne ou continue libère un temps précieux pour les éleveurs, qui peuvent se concentrer sur les tâches à forte valeur ajoutée.

---

## 🚀 2. Ce que fait concrètement SheepWatch AI

**SheepWatch AI** est un système logiciel de vision par ordinateur intelligent qui analyse en temps réel les flux vidéo de bergeries pour en extraire des données comportementales exploitables.

```mermaid
mindmap
  root((SheepWatch AI))
    Suivi Individuel
      ID unique persistant
      BoT-SORT
      Filtre de Kalman
    Analyse Comportementale
      MANGE
      ACTIF
      IMMOBILE
      APPROCHE
    Segmentation Pixel-Perfect
      GrabCut
      GMM
      Graph Cut
    Télémétrie Cinématique
      Centroïdes exacts
      Vitesse instantanée
      Vitesse maximale
    Visualisations & Exports
      Heatmaps de présence
      Trajectoires Canvas
      Export CSV complet
    Interface de Contrôle
      Double-ligne premium
      Dessin de zones Canvas
      Changement de source dynamique
```

### 1. Suivi Multi-Objets Persistant (Multi-Object Tracking)
* **Identification Unique** : Grâce à l'intégration du tracker **BoT-SORT**, le système attribue un identifiant unique (ex: `Mouton #5`) à chaque animal présent à l'image.
* **Persistance temporelle** : L'identifiant reste associé au même animal tout au long de son parcours dans le champ de la caméra, même s'il s'arrête, change de direction ou subit de courtes occlusions.

### 2. Classification Comportementale Automatique
Le système classe automatiquement l'état de chaque mouton à chaque seconde :
* **🌿 MANGE** : L'animal est positionné de manière stable au niveau de la mangeoire et s'alimente.
* **🚶 ACTIF** : L'animal se déplace dans la bergerie ou effectue des mouvements corporels significatifs.
* **■ IMMOBILE** : L'animal est couché, dort ou est au repos complet (absence de mouvement local).
* **🔍 APPROCHE (Mode Batch)** : L'animal s'approche de la mangeoire ou montre un intérêt sans encore manger activement (détecté grâce au pipeline haute précision).

### 3. Segmentation Haute Précision au Pixel Près
* **Élimination du décor** : À la demande, l'algorithme **GrabCut** est appliqué pour détourer la silhouette exacte du mouton. Cela permet d'exclure les pixels de fond (sol, paille, barrières) contenus dans la boîte englobante rectangulaire classique.
* **Calcul d'overlap rigoureux** : La durée de repas est calculée sur la base du nombre de pixels réels du corps de l'animal touchant la zone d'alimentation, offrant une précision scientifique.

### 4. Télémétrie Cinématique & Trajectographie (Mode Batch)
* **Tracé des trajectoires** : Enregistre les coordonnées du centroïde de chaque animal trame après trame pour reconstituer ses déplacements cartographiques.
* **Calcul des vitesses** : Mesure la vitesse instantanée et la vitesse maximale de chaque mouton en pixels par seconde. Une vitesse très faible constante peut indiquer une boiterie (problème de pattes), tandis qu'une vitesse anormalement élevée soudaine peut trahir un stress ou une attaque.
* **Cartographie thermique (Heatmap)** : Génère une carte de chaleur superposée sur l'image de la bergerie pour identifier instantanément les zones de forte occupation ou de délaissement.

### 5. Interface Utilisateur Premium & Contrôle Dynamique
* **Dashboard Interactif** : Affiche le flux vidéo annoté en temps réel avec des étiquettes élégantes à double ligne indiquant l'ID du mouton, son état et son score de confiance/mouvement.
* **Configuration Dynamique des Zones** : Permet à l'éleveur de dessiner directement sur la vidéo (via un Canvas HTML5 interactif) des polygones sur mesure pour définir les zones d'alimentation.
* **Changement de Source à la Volée** : L'utilisateur peut basculer instantanément la source d'analyse entre une caméra en direct, une vidéo pré-enregistrée (.mp4) ou un flux de caméra de ferme YouTube en direct sans redémarrer le serveur.
* **Rapports Scientifiques CSV** : Un simple clic permet de télécharger un fichier Excel/CSV compilant le profil complet de chaque animal (temps total passé à manger, temps actif, temps immobile, vitesse maximale, ratio de présence).

---

> [!IMPORTANT]
> **En résumé :**
> **SheepWatch AI** transforme une simple caméra de surveillance en un **outil de diagnostic vétérinaire et d'aide à la décision agronomique**. Il traduit un flux d'images brutes en indicateurs quantitatifs précis sur la santé, l'activité et le bien-être de chaque animal du troupeau, le tout de manière respectueuse et invisible.
