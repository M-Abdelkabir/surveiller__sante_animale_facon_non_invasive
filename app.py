import threading
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from ultralytics import YOLO
from boxmot.trackers.tracker_zoo import create_tracker
from skimage.feature import local_binary_pattern
import subprocess
import time
import logging

# Configuration des logs
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
print("\n" + "="*50)
print("DÉMARRAGE DU SYSTÈME SHEEPWATCH v3 (HYBRID DETECTION)")
print("="*50 + "\n")

# ========== CONFIGURATION HYBRIDE ==========
source = "data/Sheep Barn Cam at Farm Sanctuary powered by EXPLORE.org.mp4"
use_youtube = False
YOLO_MODEL  = 'yolov8n-seg.pt'
SHEEP_CLASS = 18
YOLO_CONF   = 0.10

# Filtrage candidats classiques
MIN_AREA   = 700
MAX_AREA   = 85000
ASPECT_MIN = 0.50
ASPECT_MAX = 2.50

# Seuils mouvement (utilisés UNIQUEMENT pour ACTIF / IMMOBILE)
MOTION_ACTIVE   = 0.07   
MOTION_IMMOBILE = 0.07   

# Chevauchement minimum bbox/zone pour valider "dans la zone"
ZONE_OVERLAP_THRESH = 0.20   

# NMS
NMS_IOU = 0.40

# --- CONFIGURATION HAUTE PRÉCISION ---
THRESH_MANGE    = 35.0  # % de surface minimum pour être "MANGE"
THRESH_APPROCHE = 8.0   # % de surface minimum pour être "APPROCHE"
GRABCUT_ITER    = 5     # nb itérations pour GrabCut

# Style Visuel
STATE_STYLE = {
    'ACTIF'   : {'color': (34, 197, 94),  'icon': '▶ ACT'},
    'MANGE'   : {'color': (0, 210, 255),  'icon': '🌿 EAT'},
    'IMMOBILE': {'color': (239, 68, 68),  'icon': '■ ---'},
}

# --- Zones d'Alimentation Manuelles ---
ZONE_1 = np.array([[0, 60], [150, 60], [150, 130], [0, 160]], np.int32).reshape((-1, 1, 2))
ZONE_2 = np.array([[310, 80], [450, 80], [460, 130], [320, 130]], np.int32).reshape((-1, 1, 2))
MANUAL_FEEDING_ZONES = [ZONE_1, ZONE_2]
zones_lock = threading.Lock()
# ===================================

# Variables globales
raw_frame = None
annotated_frame = None
frame_lock = threading.Lock()
source_lock = threading.Lock()
restart_capture = False

# Statistiques détaillées
# {id: {"first_seen": float, "last_seen": float, "state": str, "durations": {"MANGE": 0, "ACTIF": 0, "IMMOBILE": 0}}}
sheep_stats = {} 
stats_lock = threading.Lock()

# Mapping des IDs pour rester entre 1 et 40
id_mapping = {} # {internal_tid: display_id}
next_display_id = 1
mapping_lock = threading.Lock()

# État de l'analyse Batch
batch_status = {
    "running": False,
    "progress": 0,
    "total_frames": 0,
    "current_frame": 0,
    "results": {}, # {sheep_id: {"durations": {...}, "ratios": [], "trajectory": []}}
    "trajectories": {}, # {sheep_id: [[x,y], [x,y], ...]}
    "reference_frame": None # Image de fond pour la visualisation statique
}
batch_lock = threading.Lock()

def get_display_id(tid):
    global next_display_id
    with mapping_lock:
        if tid not in id_mapping:
            # On utilise un modulo pour rester < 40 si on dépasse, 
            # mais on essaie de rester linéaire au début
            display_id = ((tid - 1) % 40) + 1
            id_mapping[tid] = display_id
        return id_mapping[tid]

# BoT-SORT sans ReID (pas de poids reid chargés en Docker/CPU)
TRACKER_KWARGS = {'evolve_param_dict': {'with_reid': False}}

# Initialisation modèles
logger.info("Chargement YOLOv8...")
model = YOLO(YOLO_MODEL)
logger.info("Initialisation Tracker...")
tracker = create_tracker('botsort', None, None, 'cpu', False, **TRACKER_KWARGS)

# Background Subtractors (Warm-up will happen on the fly or we can skip for now)
mog2 = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=40, detectShadows=False)
knn  = cv2.createBackgroundSubtractorKNN(history=400, dist2Threshold=400, detectShadows=False)
mkernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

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

def preprocess(bgr):
    gray  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blat  = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blat)
    otsu_val, _ = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    canny = cv2.Canny(clahe, otsu_val * 0.5, otsu_val)
    schx = cv2.Scharr(clahe, cv2.CV_64F, 1, 0)
    schy = cv2.Scharr(clahe, cv2.CV_64F, 0, 1)
    scharr = cv2.convertScaleAbs(np.sqrt(schx**2 + schy**2))
    _, scharr_bin = cv2.threshold(scharr, 60, 255, cv2.THRESH_BINARY)
    edges = cv2.bitwise_or(canny, scharr_bin)
    return gray, blat, clahe, edges

def lbp_score(gray_roi):
    if gray_roi.size < 100: return 0.5
    try:
        lbp = local_binary_pattern(gray_roi, P=8, R=1, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0,10), density=True)
        return float(np.sum(hist**2))
    except:
        return 0.5

def validate_bbox(bgr, gray, x1, y1, x2, y2):
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0: return False, 0.0
    if not (ASPECT_MIN <= w/(h+1e-5) <= ASPECT_MAX): return False, 0.0
    roi_g = gray[y1:y2, x1:x2]
    score = lbp_score(roi_g)
    return True, round(score, 3)

def detect_classic(bgr, fg_mask):
    H, W  = bgr.shape[:2]
    gray, blat, clahe, edges = preprocess(bgr)
    candidates = []

    # Passe 1 : MOG2+KNN
    dil_size = max(15, min(35, int(H * 0.035)))
    dil_k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_size, dil_size))
    fg_big   = cv2.dilate(fg_mask, dil_k, iterations=2)
    cnts, _  = cv2.findContours(fg_big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if not (MIN_AREA <= area <= MAX_AREA): continue
        x, y, w, h = cv2.boundingRect(c)
        ok, sc = validate_bbox(bgr, gray, x, y, x+w, y+h)
        if ok: candidates.append((x, y, x+w, y+h, 'mog+knn', sc))

    # Passe 2 : Contours
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    closed  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_k, iterations=3)
    fill_k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    filled  = cv2.dilate(closed, fill_k, iterations=2)
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if not (MIN_AREA <= area <= MAX_AREA): continue
        x, y, w, h = cv2.boundingRect(c)
        ok, sc = validate_bbox(bgr, gray, x, y, x+w, y+h)
        if ok: candidates.append((x, y, x+w, y+h, 'canny+scharr', sc))

    # Passe 3 : Texture
    adapt  = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 6)
    a_k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    adapt  = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, a_k, iterations=3)
    adapt  = cv2.morphologyEx(adapt, cv2.MORPH_OPEN,  a_k, iterations=1)
    cnts, _ = cv2.findContours(adapt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if not (MIN_AREA * 1.5 <= area <= MAX_AREA): continue
        x, y, w, h = cv2.boundingRect(c)
        ok, sc = validate_bbox(bgr, gray, x, y, x+w, y+h)
        if ok: candidates.append((x, y, x+w, y+h, 'adapt-clahe', sc))

    return candidates

def segment_sheep_grabcut(img, bbox, iter_count=GRABCUT_ITER):
    """Segmentation fine par GrabCut (Modèle GMM + Graph Cut)."""
    x1, y1, x2, y2 = bbox
    h, w = img.shape[:2]
    
    # Sécurité coordonnées
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0: return np.zeros((h, w), np.uint8)

    mask = np.zeros((h, w), np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    rect = (x1, y1, bw, bh)
    
    try:
        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, iter_count, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        # Fallback si GrabCut a tout effacé
        if cv2.countNonZero(mask2) < (bw * bh * 0.05):
            mask2 = np.zeros((h, w), np.uint8)
            mask2[y1:y2, x1:x2] = 1
            
        return mask2
    except:
        # Fallback sur rectangle si erreur
        mask2 = np.zeros((h, w), np.uint8)
        mask2[y1:y2, x1:x2] = 1
        return mask2

def analyze_behavior_precise(sheep_mask, zone_mask):
    """Classification par ratio de surface réelle."""
    sheep_pixels = cv2.countNonZero(sheep_mask)
    if sheep_pixels == 0:
        return 'HORS ZONE', 0.0

    overlap = cv2.bitwise_and(sheep_mask, sheep_mask, mask=zone_mask)
    overlap_pixels = cv2.countNonZero(overlap)
    ratio = (overlap_pixels / sheep_pixels) * 100.0

    if ratio > THRESH_MANGE:
        state = 'MANGE'
    elif ratio > THRESH_APPROCHE:
        state = 'APPROCHE'
    else:
        state = 'HORS ZONE'

    return state, round(ratio, 2)

def iou(a, b):
    ix1, iy1 = max(a[0],b[0]), max(a[1],b[1])
    ix2, iy2 = min(a[2],b[2]), min(a[3],b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0: return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / (ua + 1e-6)

def soft_nms(boxes, scores, sigma=0.5, min_score=0.08):
    scores = list(scores)
    indices = list(range(len(boxes)))
    keep = []
    while indices:
        best = max(indices, key=lambda i: scores[i])
        keep.append(best)
        indices.remove(best)
        for j in list(indices):
            ov = iou(boxes[best], boxes[j])
            scores[j] *= np.exp(-(ov**2) / sigma)
            if scores[j] < min_score:
                indices.remove(j)
    return keep

def detect_yolo(bgr, conf=YOLO_CONF):
    H, W  = bgr.shape[:2]
    scale = 640 / max(H, W)
    small = cv2.resize(bgr, (int(W*scale), int(H*scale)))
    res   = model(small, classes=[SHEEP_CLASS], verbose=False, imgsz=640, conf=conf)
    out   = []
    if res[0].boxes is not None:
        for box, c in zip(res[0].boxes.xyxy.cpu().numpy(), res[0].boxes.conf.cpu().numpy()):
            x1,y1,x2,y2 = (box[:4]/scale).astype(int)
            out.append((x1, y1, x2, y2, 'yolo', float(c)))
    return out

def fuse_detections(yolo_dets, classic_dets, fg_mask):
    H, W = fg_mask.shape[:2]
    all_boxes, all_scores, all_srcs = [], [], []

    for (x1,y1,x2,y2,_,c) in yolo_dets:
        all_boxes.append((x1,y1,x2,y2))
        all_scores.append(float(c))
        all_srcs.append('yolo')

    yolo_boxes = [(x1,y1,x2,y2) for (x1,y1,x2,y2,_,c) in yolo_dets]
    base = {'mog+knn':0.68, 'canny+scharr':0.55, 'adapt-clahe':0.45}

    for (x1,y1,x2,y2,src,sc) in classic_dets:
        if any(iou((x1,y1,x2,y2), yb) > NMS_IOU for yb in yolo_boxes):
            continue
        roi = fg_mask[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
        mot = cv2.countNonZero(roi) / (roi.size + 1e-5)
        score = min(0.92, base.get(src, 0.50) + 0.12*mot + 0.10*sc)
        all_boxes.append((x1,y1,x2,y2))
        all_scores.append(score)
        all_srcs.append(src)

    if not all_boxes: return []
    kept = soft_nms(all_boxes, all_scores)
    return [
        {'x1':all_boxes[i][0],'y1':all_boxes[i][1],
         'x2':all_boxes[i][2],'y2':all_boxes[i][3],
         'source':all_srcs[i],'score':round(all_scores[i],3)}
        for i in kept
    ]

# Masque de zone global (sera initialisé à la première frame)
ZONE_MASK_GLOBAL = None

def build_zone_mask(zones, shape):
    mask = np.zeros(shape[:2], np.uint8)
    for z in zones:
        cv2.fillPoly(mask, [z], 255)
    return mask

def bbox_in_zone(x1, y1, x2, y2, zone_mask, thresh=ZONE_OVERLAP_THRESH):
    if zone_mask is None: return False
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(zone_mask.shape[1], x2), min(zone_mask.shape[0], y2)
    roi = zone_mask[y1c:y2c, x1c:x2c]
    if roi.size == 0: return False
    overlap = cv2.countNonZero(roi) / roi.size
    return overlap >= thresh

def get_youtube_stream_url(youtube_url):
    cmd = ['yt-dlp', '-g', youtube_url]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0: return None
    return result.stdout.strip().split('\n')[0]

def extract_detections(results):
    dets = []
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        cls = results[0].boxes.cls.cpu().numpy()
        for i in range(len(boxes)):
            dets.append([boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3], confs[i], cls[i]])
    return np.array(dets) if dets else np.empty((0, 6))

def capture_and_process():
    global raw_frame, restart_capture
    while True:
        with source_lock:
            curr_src = source
            curr_yt = use_youtube
        
        if curr_yt:
            url = get_youtube_stream_url(curr_src)
            cap = cv2.VideoCapture(url) if url else None
        else:
            try: s = int(curr_src)
            except: s = curr_src
            cap = cv2.VideoCapture(s)
        
        if cap is None or not cap.isOpened():
            logger.error(f"Erreur source: {curr_src}"); time.sleep(5); continue

        logger.info(f"Flux OK: {curr_src}")
        restart_capture = False
        
        while not restart_capture:
            ret, frame = cap.read()
            if not ret: break
            with frame_lock: raw_frame = frame.copy()
            time.sleep(0.01)
        cap.release()

def ai_worker():
    global annotated_frame
    while True:
        with frame_lock:
            frame = raw_frame.copy() if raw_frame is not None else None
        if frame is not None:
            processed = process_frame(frame)
            with frame_lock: annotated_frame = processed
        time.sleep(0.01)

def id_color(idx):
    rng = np.random.default_rng(idx * 2654435761 & 0xFFFFFFFF)
    h   = int(rng.integers(0, 180))
    bgr = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

def draw_zones(frame, zones, zone_mask):
    ov = frame.copy()
    ov[zone_mask > 0] = (np.array(ov[zone_mask > 0], float) * 0.5 +
                         np.array([0, 200, 200]) * 0.5).astype(np.uint8)
    frame = cv2.addWeighted(frame, 0.85, ov, 0.15, 0)
    for i, z in enumerate(zones):
        cv2.polylines(frame, [z], True, (0, 255, 255), 2)
        M = cv2.moments(z)
        if M['m00'] > 0:
            cx, cy = int(M['m10']/M['m00']), int(M['m01']/M['m00'])
            cv2.putText(frame, f'ZONE {i+1} (MANGE)', (cx-55, cy+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 2)
    return frame

def process_frame(frame):
    global ZONE_MASK_GLOBAL
    h, w = frame.shape[:2]
    
    with zones_lock:
        if ZONE_MASK_GLOBAL is None or ZONE_MASK_GLOBAL.shape[:2] != (h, w):
            ZONE_MASK_GLOBAL = build_zone_mask(MANUAL_FEEDING_ZONES, (h, w))
        current_zones = [z.copy() for z in MANUAL_FEEDING_ZONES]
        current_zone_mask = ZONE_MASK_GLOBAL.copy()

    # --- PIPELINE HYBRIDE ---
    fg_mask = get_fg_mask(frame)
    yolo_dets = detect_yolo(frame)
    classic_dets = detect_classic(frame, fg_mask)
    fused_dets = fuse_detections(yolo_dets, classic_dets, fg_mask)
    
    # Préparation pour le tracker
    # Format tracker: [x1, y1, x2, y2, score, cls_id]
    dets_for_tracker = []
    # On stocke les sources pour les récupérer après le tracking
    det_sources = {} # (x1, y1, x2, y2) -> source
    for d in fused_dets:
        dets_for_tracker.append([d['x1'], d['y1'], d['x2'], d['y2'], d['score'], 18])
        det_sources[(d['x1'], d['y1'], d['x2'], d['y2'])] = d['source']

    if len(dets_for_tracker) > 0:
        tracks = tracker.update(np.array(dets_for_tracker), frame)
    else:
        tracks = []
    
    now = time.time()
    new_stats = {}
    annotated = frame.copy()

    # Dessin des zones
    annotated = draw_zones(annotated, current_zones, current_zone_mask)
    
    for track in tracks:
        if len(track) < 7: continue
        x1, y1, x2, y2, internal_tid, conf, cls_id = track[:7].astype(int)
        tid = get_display_id(int(internal_tid))
        
        # Récupérer la source (proximité)
        src = "hybrid"
        best_iou = 0
        for (sx1, sy1, sx2, sy2), sname in det_sources.items():
            ov = iou((x1,y1,x2,y2), (sx1,sy1,sx2,sy2))
            if ov > best_iou:
                best_iou = ov
                src = sname

        # Classification
        in_zone = bbox_in_zone(x1, y1, x2, y2, current_zone_mask)
        
        # Calcul du mouvement local
        roi = fg_mask[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
        motion = cv2.countNonZero(roi) / (roi.size + 1e-5) if roi.size > 0 else 0
        
        if in_zone:
            state = "MANGE"
        elif motion > MOTION_ACTIVE:
            state = "ACTIF"
        else:
            state = "IMMOBILE"
        
        new_stats[tid] = state
        
        # --- ANNOTATION PREMIUM ---
        id_c  = id_color(tid)
        st_c  = STATE_STYLE[state]['color']
        icon  = STATE_STYLE[state]['icon']
        src_label = src[:7].upper()
        font  = cv2.FONT_HERSHEY_SIMPLEX

        # Boîte principale
        cv2.rectangle(annotated, (x1, y1), (x2, y2), id_c, 3)
        # Ligne de tête
        hy = y1 + max(1, int((y2-y1) * 0.4))
        cv2.line(annotated, (x1, hy), (x2, hy), id_c, 1)

        # Label double ligne
        l1 = f'#{tid}  {icon}'
        l2 = f'[{src_label}] m:{motion:.2f}'
        (w1,h1),_ = cv2.getTextSize(l1, font, 0.50, 2)
        (w2,h2),_ = cv2.getTextSize(l2, font, 0.40, 1)
        bw = max(w1, w2) + 10
        bh = h1 + h2 + 14

        # Fond coloré selon l'état (Bgr -> Rgb swap needed if annotated is BGR)
        # Mais OpenCV utilise BGR par défaut.
        cv2.rectangle(annotated, (x1, y1-bh), (x1+bw, y1), st_c, -1)
        cv2.rectangle(annotated, (x1, y1-bh), (x1+4,  y1), id_c, -1)
        cv2.putText(annotated, l1, (x1+7, y1-h2-8), font, 0.50, (255,255,255), 2)
        cv2.putText(annotated, l2, (x1+7, y1-3), font, 0.40, (220,220,220), 1)

        if in_zone:
            cv2.rectangle(annotated, (x1, y2+2), (x1+110, y2+20), (0,200,200), -1)
            cv2.putText(annotated, '▣ ZONE REPAS', (x1+3, y2+16), font, 0.42, (0,0,0), 1)
    
    with stats_lock:
        global sheep_stats
        for tid, state in new_stats.items():
            if tid not in sheep_stats:
                sheep_stats[tid] = {
                    "first_seen": now, 
                    "last_seen": now,
                    "state": state,
                    "durations": {"MANGE": 0, "ACTIF": 0, "IMMOBILE": 0}
                }
            dt = now - sheep_stats[tid]["last_seen"]
            if dt < 2.0:
                sheep_stats[tid]["durations"][state] += dt
            sheep_stats[tid].update({"state": state, "last_seen": now})
            
    return annotated

def batch_worker(video_src, is_yt, n_frames=50, step=5):
    """Analyse Batch Haute Précision exécutée en arrière-plan."""
    global batch_status
    logger.info(f"Démarrage Batch Analysis: {video_src} ({n_frames} frames)")
    
    with batch_lock:
        batch_status["running"] = True
        batch_status["progress"] = 0
        batch_status["total_frames"] = n_frames
        batch_status["current_frame"] = 0
        batch_status["results"] = {}

    if is_yt:
        url = get_youtube_stream_url(video_src)
        cap = cv2.VideoCapture(url) if url else None
    else:
        try: s = int(video_src)
        except: s = video_src
        cap = cv2.VideoCapture(s)

    if not cap or not cap.isOpened():
        with batch_lock: batch_status["running"] = False
        logger.error("Batch: Erreur source")
        return

    # Capture de la frame de référence (fond)
    ret, ref_bgr = cap.read()
    if ret:
        with batch_lock:
            batch_status["reference_frame"] = ref_bgr.copy()
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dt  = step / fps
    
    h_f = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w_f = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    with zones_lock:
        z_mask = build_zone_mask(MANUAL_FEEDING_ZONES, (h_f, w_f))
    
    batch_tracker = create_tracker('botsort', None, None, 'cpu', False, **TRACKER_KWARGS)
    results_acc = {} # tid -> {"durations": {"MANGE":0, "ACTIF":0, "IMMOBILE":0}, "ratios": [], "trajectory": []}

    i = 0
    # On gère le cas n_frames=0 comme continu
    loop_limit = n_frames if n_frames > 0 else 999999
    
    while i < loop_limit:
        with batch_lock:
            if not batch_status["running"]: break
            
        for _ in range(step - 1): cap.read()
        ret, frame = cap.read()
        if not ret: break
        
        scale = 640 / max(frame.shape[:2])
        small = cv2.resize(frame, (int(frame.shape[1]*scale), int(frame.shape[0]*scale)))
        y_res = model(small, classes=[SHEEP_CLASS], verbose=False, conf=YOLO_CONF)
        
        dets = extract_detections(y_res)
        if len(dets) > 0:
            tracks = batch_tracker.update(dets, frame)
            for track in tracks:
                if len(track) < 7: continue
                x1, y1, x2, y2, itid, conf, _ = track[:7].astype(int)
                tid = get_display_id(int(itid))
                
                # Centre pour trajectoire
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # GrabCut
                m_gc = segment_sheep_grabcut(frame, (x1, y1, x2, y2), iter_count=3)
                state_p, ratio = analyze_behavior_precise(m_gc, z_mask)
                
                if state_p == 'HORS ZONE':
                    roi_fg = get_fg_mask(frame)[max(0,y1):min(h_f,y2), max(0,x1):min(w_f,x2)]
                    motion = cv2.countNonZero(roi_fg) / (roi_fg.size + 1e-5) if roi_fg.size > 0 else 0
                    state = "ACTIF" if motion > MOTION_ACTIVE else "IMMOBILE"
                else:
                    state = "MANGE"

                if tid not in results_acc:
                    results_acc[tid] = {"durations": {"MANGE": 0, "ACTIF": 0, "IMMOBILE": 0}, "ratios": [], "trajectory": [], "max_speed": 0}
                
                # Calcul de vitesse
                if len(results_acc[tid]["trajectory"]) > 0:
                    prev_p = results_acc[tid]["trajectory"][-1]
                    dist = np.sqrt((cx - prev_p[0])**2 + (cy - prev_p[1])**2)
                    speed = dist / dt
                    if speed > results_acc[tid]["max_speed"]:
                        results_acc[tid]["max_speed"] = round(speed, 1)

                results_acc[tid]["durations"][state] += dt
                results_acc[tid]["ratios"].append(ratio)
                results_acc[tid]["trajectory"].append([int(cx), int(cy)])

        i += 1
        with batch_lock:
            batch_status["current_frame"] = i
            if n_frames > 0:
                batch_status["progress"] = min(100, int((i / n_frames) * 100))
            else:
                batch_status["progress"] = 99
            batch_status["results"] = results_acc

    cap.release()
    with batch_lock:
        batch_status["running"] = False
    logger.info("Batch Analysis terminée")

@app.route('/api/batch/stop', methods=['POST'])
def stop_batch():
    with batch_lock:
        batch_status["running"] = False
    return jsonify({"status": "success"})

@app.route('/api/batch/start', methods=['POST'])
def start_batch():
    data = request.json or {}
    n_frames = data.get('n_frames', 0) 
    step = data.get('step', 5)
    
    with batch_lock:
        if batch_status["running"]:
            return jsonify({"status": "error", "message": "Analyse déjà en cours"}), 400
    
    with source_lock:
        src = source
        yt = use_youtube
        
    threading.Thread(target=batch_worker, args=(src, yt, n_frames, step), daemon=True).start()
    return jsonify({"status": "success", "message": "Analyse démarrée"})

@app.route('/api/batch/status')
def get_batch_status():
    with batch_lock:
        res = batch_status["results"]
        summary = []
        for tid, data in res.items():
            durs = data["durations"]
            total = sum(durs.values())
            summary.append({
                "id": tid,
                "mange_t": round(durs["MANGE"], 1),
                "actif_t": round(durs["ACTIF"], 1),
                "immobile_t": round(durs["IMMOBILE"], 1),
                "total_t": round(total, 1),
                "avg_ratio": round(np.mean(data["ratios"]), 1) if data["ratios"] else 0,
                "max_speed": data.get("max_speed", 0),
                "trajectory": data["trajectory"][-50:] 
            })
        
        return jsonify({
            "running": batch_status["running"],
            "progress": batch_status["progress"],
            "current": batch_status["current_frame"],
            "total": batch_status["total_frames"],
            "summary": summary
        })

@app.route('/precision')
def precision_page():
    return render_template('precision.html')

@app.route('/api/batch/background')
def get_batch_background():
    with batch_lock:
        frame = batch_status["reference_frame"]
    if frame is None:
        with frame_lock:
            frame = raw_frame
    
    if frame is None: return "No frame", 404
    
    ret, jpeg = cv2.imencode('.jpg', frame)
    return Response(jpeg.tobytes(), mimetype='image/jpeg')

@app.route('/api/batch/export')
def export_batch_csv():
    import io, csv
    with batch_lock:
        res = batch_status["results"]
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['ID_Mouton', 'Temps_Manger_s', 'Temps_Actif_s', 'Temps_Immobile_s', 'Total_s', 'Ratio_Surface_Moyen_perc', 'Vitesse_Max_px_s'])
    
    for tid, data in res.items():
        durs = data["durations"]
        total = sum(durs.values())
        avg_ratio = np.mean(data["ratios"]) if data["ratios"] else 0
        writer.writerow([tid, round(durs["MANGE"], 2), round(durs["ACTIF"], 2), round(durs["IMMOBILE"], 2), round(total, 2), round(avg_ratio, 2), data.get("max_speed", 0)])
    
    output.seek(0)
    return Response(output.getvalue(), mimetype='text/csv', headers={"Content-disposition": "attachment; filename=rapport_moutons.csv"})

@app.route('/api/stats')
def get_stats():
    with stats_lock:
        data = list(sheep_stats.items())
        counts = {"ACTIF": 0, "MANGE": 0, "IMMOBILE": 0}
        details = []
        for tid, info in data:
            # On ne renvoie que les moutons vus récemment (< 10s) pour le dashboard
            if time.time() - info["last_seen"] > 10: continue
            
            counts[info["state"]] += 1
            details.append({
                "id": tid,
                "state": info["state"],
                "duration": round(time.time() - info["first_seen"], 1),
                "mange_time": round(info["durations"]["MANGE"], 1),
                "actif_time": round(info["durations"]["ACTIF"], 1),
                "immobile_time": round(info["durations"]["IMMOBILE"], 1)
            })
        return jsonify({"counts": counts, "details": details})

@app.route('/api/zones', methods=['GET', 'POST'])
def handle_zones():
    global ZONE_MASK_GLOBAL, MANUAL_FEEDING_ZONES
    if request.method == 'GET':
        with zones_lock:
            zones_data = []
            for z in MANUAL_FEEDING_ZONES:
                points = z.reshape(-1, 2).tolist()
                zones_data.append(points)
            return jsonify({"status": "success", "zones": zones_data})
    
    elif request.method == 'POST':
        data = request.json or {}
        zones_input = data.get('zones', [])
        new_zones = []
        for pts in zones_input:
            if len(pts) >= 3:
                np_pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                new_zones.append(np_pts)
        
        with zones_lock:
            MANUAL_FEEDING_ZONES = new_zones
            ZONE_MASK_GLOBAL = None
        
        return jsonify({"status": "success", "message": "Zones mises à jour"})

@app.route('/api/source', methods=['POST'])
def update_source():
    global source, use_youtube, restart_capture
    data = request.json
    new_src = data.get('source')
    if new_src:
        with source_lock:
            source = new_src
            use_youtube = "youtube.com" in source or "youtu.be" in source
            restart_capture = True
        return jsonify({"status": "success"})
    return jsonify({"status": "error"}), 400

def generate_feed(kind="raw"):
    while True:
        with frame_lock:
            frame = raw_frame if kind == "raw" else annotated_frame
        if frame is None:
            time.sleep(0.1); continue
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret: continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        time.sleep(0.033 if kind == "raw" else 0.05)

@app.route('/video_feed_raw')
def video_feed_raw():
    return Response(generate_feed('raw'), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed_annot')
def video_feed_annot():
    return Response(generate_feed('annot'), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return render_template('dashboard.html')

if __name__ == '__main__':
    from flask import request
    threading.Thread(target=capture_and_process, daemon=True).start()
    threading.Thread(target=ai_worker, daemon=True).start()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
