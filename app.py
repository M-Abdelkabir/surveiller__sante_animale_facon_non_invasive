"""SheepWatch single-site field-pilot server."""
import csv
import io
import json
import logging
import math
import os
import threading
import time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_file

from feeding import (BEHAVIORS, DEMO_ZONES, LABELS, REVIEW_SECONDS, SAMPLE_SECONDS,
                     Observations, TrackNumbers, configure, connect, normalize_zones, score_reviews)
from live import CAMERA, LiveCapture
from tracking import Tracker

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv('SHEEPWATCH_DATA', ROOT / 'data')).resolve()
STATE = Path(os.getenv('SHEEPWATCH_STATE', ROOT / 'var')).resolve()
DB = STATE / 'sheepwatch.sqlite3'
MODEL = Path(os.getenv('SHEEPWATCH_MODEL', ROOT / 'yolov8n-seg.pt')).resolve()
VIDEO_TYPES = {'.mp4', '.mov', '.mkv', '.avi', '.webm'}
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
logger = logging.getLogger(__name__)
wake = threading.Event()
inference_start = threading.Lock()
live = LiveCapture(DATA, MODEL)


def videos():
    if not DATA.is_dir():
        return []
    return sorted(p.name for p in DATA.iterdir()
                  if p.is_file() and not p.is_symlink() and p.suffix.lower() in VIDEO_TYPES)


def video_path(name):
    if name not in videos():
        abort(404, description='Vidéo locale introuvable.')
    return DATA / name


def snapshot_path(run_id, tick):
    return STATE / 'frames' / str(run_id) / f'{tick}.jpg'


def analyse(run):
    import cv2
    zones = normalize_zones(json.loads(run['zone'])) if run['zone'] else []
    tracker = Tracker(MODEL, zones)
    capture = cv2.VideoCapture(str(DATA / run['source']))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not math.isfinite(fps) or fps < 2 or total_frames <= 0:
            raise ValueError('Vidéo illisible ou cadence inférieure à 2 images par seconde.')
        start = round(run['start'] * fps)
        if start >= total_frames:
            raise ValueError('Le début demandé se trouve après la fin de la vidéo.')
        last = min(total_frames, math.ceil((run['start'] + run['duration']) * fps))
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        run_id = run['id']
        detected = track_frames = tick = 0
        target = start
        began = time.perf_counter()
        snapshot_path(run_id, 0).parent.mkdir(parents=True, exist_ok=True)
        sample_limit = math.ceil(run["duration"] / SAMPLE_SECONDS)
        for frame_idx in range(start, last):
            if tick >= sample_limit:
                break
            if not capture.grab():
                raise ValueError(f'Lecture interrompue à l’image {frame_idx}.')
            if frame_idx < target:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f'Image illisible à la position {frame_idx}.')
            height, width = frame.shape[:2]
            if width > 960:
                frame = cv2.resize(frame, (960, round(height * 960 / width)))
            has_detection, tracks = tracker.update(frame, tick)
            detected += has_detection
            track_frames += len(tracks)
            review = tick % round(REVIEW_SECONDS / SAMPLE_SECONDS) == 0
            if review:
                image = snapshot_path(run_id, tick)
                tmp = image.with_suffix('.tmp.jpg')
                if not cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    raise OSError('Impossible d’enregistrer une image de revue.')
                tmp.replace(image)
            with connect(DB) as db:
                db.execute('INSERT INTO samples VALUES (?, ?, ?)', (run_id, tick, json.dumps(tracks)))
                db.execute('UPDATE runs SET processed=?, detected=?, track_frames=?, elapsed=? WHERE id=?',
                           (tick + 1, detected, track_frames, time.perf_counter() - began, run_id))
            tick += 1
            target = max(frame_idx + 1, start + round(tick * SAMPLE_SECONDS * fps))
        with connect(DB) as db:
            db.execute("UPDATE runs SET status='done' WHERE id=?", (run_id,))
    finally:
        capture.release()


def worker():
    while True:
        wake.clear()
        with connect(DB) as db:
            db.execute('BEGIN IMMEDIATE')
            run = db.execute("SELECT * FROM runs WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
            if run:
                db.execute("UPDATE runs SET status='running' WHERE id=?", (run['id'],))
        if run is None:
            wake.wait(5)
            continue
        try:
            analyse(run)
        except Exception as exc:
            logger.exception('Analyse %s interrompue', run['id'])
            message = str(exc) if isinstance(exc, ValueError) else 'Analyse interrompue. Consultez les journaux du serveur.'
            with connect(DB) as db:
                db.execute("UPDATE runs SET status='failed', error=? WHERE id=?", (message, run['id']))


def document(db, run_id):
    row = db.execute('SELECT * FROM runs WHERE id=?', (run_id,)).fetchone()
    if row is None:
        abort(404, description='Analyse introuvable.')
    result = dict(row)
    result['zone'] = json.loads(result['zone']) if result['zone'] else None
    result['zones'] = normalize_zones(result['zone'])
    samples = [{'tick': item['tick'], 'tracks': json.loads(item['tracks'])}
               for item in db.execute('SELECT tick,tracks FROM samples WHERE run_id=? ORDER BY tick', (run_id,))]
    reviews = {(item['tick'], item['track']): item['label'] for item in db.execute(
        'SELECT tick,track,label FROM reviews WHERE run_id=?', (run_id,))}
    totals = {}
    review_samples = []
    observations = Observations(result['zones'])
    numbers = TrackNumbers()
    peak_visible = 0
    legacy = any('behavior' not in track for sample in samples for track in sample['tracks'])
    if legacy:
        result['metrics_legacy'] = True
    for sample in samples:
        tick = sample['tick']
        if legacy:
            observations.update(sample['tracks'], tick)
        if any('number' not in track for track in sample['tracks']):
            numbers.update(sample['tracks'], tick)
        peak_visible = max(peak_visible, sum(track['number'] is not None for track in sample['tracks']))
        for track in sample['tracks']:
            tid, state = track['id'], track['behavior']
            summary = totals.setdefault(tid, {'id': tid, 'number': track['number'], 'first_tick': tick,
                                              **dict.fromkeys(BEHAVIORS, 0), 'last_tick': 0})
            if summary['number'] is None:
                summary['number'] = track['number']
            summary[state] += SAMPLE_SECONDS
            summary['last_tick'] = tick
        if tick % round(REVIEW_SECONDS / SAMPLE_SECONDS) == 0:
            review_samples.append(sample)
    result['metrics'] = score_reviews(review_samples, reviews, legacy=legacy)
    for sample in review_samples:
        for track in sample['tracks']:
            track['label'] = reviews.get((sample['tick'], track['id']))
    result['samples'] = review_samples
    result['peak_visible'] = peak_visible
    result['tracks'] = sorted(totals.values(), key=lambda track: track['id'])
    result['inference_per_second'] = result['processed'] / result['elapsed'] if result['elapsed'] else None
    return result


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(409)
def api_error(error):
    return jsonify(error=error.description), error.code


@app.after_request
def headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    return response


@app.get('/')
@app.get('/live')
def index():
    if request.args.get('run'):
        return analyses()
    return render_template('live.html')


@app.get('/analyses')
@app.get('/precision')
def analyses():
    return render_template('dashboard.html')


@app.get('/healthz')
def health():
    with connect(DB) as db:
        db.execute('SELECT id FROM runs LIMIT 1').fetchone()
    ready = MODEL.is_file() and DATA.is_dir()
    return jsonify(status='ok' if ready else 'configuration requise'), 200 if ready else 503


@app.get('/api/sources')
def sources():
    return jsonify(videos())


@app.get('/media/<name>')
def media(name):
    return send_file(video_path(name), conditional=True)


def validated_zones(data):
    try:
        return normalize_zones(data.get('zones', data.get('zone')))
    except ValueError as exc:
        abort(400, description=str(exc))


def save_calibration(db, source, zones):
    db.execute('INSERT INTO calibrations VALUES (?, ?) ON CONFLICT DO UPDATE SET zones=excluded.zones',
               (source, json.dumps(zones)))


@app.get('/api/calibrations')
def calibrations():
    with connect(DB) as db:
        saved = {row['source']: json.loads(row['zones']) for row in db.execute('SELECT * FROM calibrations')}
    if 'Sheep.mp4' in videos():
        saved.setdefault('Sheep.mp4', DEMO_ZONES)
    return jsonify(saved)


@app.get('/api/live')
def live_status():
    return jsonify(live.snapshot(request.args.get('after', type=int)))


@app.post('/api/live')
def live_start():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get('source'), str):
        abort(400, description='Choisissez une caméra ou une vidéo.')
    name = data['source']
    if name != CAMERA:
        video_path(name)
    start = data.get('start', 0)
    if type(start) not in (int, float) or not 0 <= start <= 86400:
        abort(400, description='Point de départ invalide.')
    zones = validated_zones(data)
    with inference_start, connect(DB) as db:
        if analysis_busy(db):
            abort(409, description='Attendez la fin de l’analyse pour démarrer le Live.')
        session = live.start(name, zones, start)
        if not session:
            abort(409, description='Arrêtez le Live en cours avant de changer de configuration.')
        save_calibration(db, name, zones)
    return jsonify(status='starting', session=session), 202


@app.post('/api/live/frame/<session>')
def live_frame(session):
    request.max_content_length = 400_000
    if request.mimetype != 'image/jpeg':
        abort(400, description='L’image de caméra doit être un JPEG.')
    jpeg = request.get_data(cache=False)
    if not jpeg.startswith(b'\xff\xd8'):
        abort(400, description='Image de caméra invalide.')
    if not live.receive(session, jpeg):
        abort(409, description='Cette session de caméra a été arrêtée.')
    return '', 204


@app.delete('/api/live')
def live_stop():
    live.stop()
    return jsonify(status='stopping')


def analysis_busy(db):
    return db.execute("SELECT 1 FROM runs WHERE status IN ('queued','running') LIMIT 1").fetchone() is not None


@app.get('/api/runs')
def runs():
    with connect(DB) as db:
        return jsonify([dict(row) for row in db.execute('SELECT id,source,start,duration,status FROM runs ORDER BY id DESC LIMIT 50')])


@app.post('/api/runs')
def create_run():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get('source'), str):
        abort(400, description='Sélectionnez une vidéo locale.')
    name = video_path(data['source']).name
    start, duration = data.get('start', 0), data.get('duration', 30)
    zones = validated_zones(data)
    if type(start) not in (int, float) or not 0 <= start <= 86400:
        abort(400, description='Le début doit être un nombre entre 0 et 86 400 secondes.')
    if type(duration) not in (int, float) or not 5 <= duration <= 600:
        abort(400, description='Choisissez une durée entre 5 et 600 secondes.')
    with inference_start, connect(DB) as db:
        db.execute('BEGIN IMMEDIATE')
        if live.busy():
            abort(409, description='Arrêtez le Live avant de lancer une analyse sur ce serveur CPU.')
        if analysis_busy(db):
            abort(409, description='Une analyse est déjà en cours.')
        run_id = db.execute('INSERT INTO runs(source,start,duration,zone) VALUES(?,?,?,?)',
                            (name, start, duration, json.dumps(zones))).lastrowid
        save_calibration(db, name, zones)
    wake.set()
    return jsonify(id=run_id), 202


@app.get('/api/runs/<int:run_id>')
def get_run(run_id):
    with connect(DB) as db:
        db.execute('BEGIN')
        return jsonify(document(db, run_id))


@app.get('/api/runs/<int:run_id>/paths')
@app.get('/api/runs/<int:run_id>/paths/<int:track_id>')
def track_path(run_id, track_id=None):
    with connect(DB) as db:
        run = db.execute('SELECT zone FROM runs WHERE id=?', (run_id,)).fetchone()
        if run is None:
            abort(404, description='Analyse introuvable.')
        rows = db.execute('SELECT tick,tracks FROM samples WHERE run_id=? ORDER BY tick', (run_id,)).fetchall()
    observations = Observations(normalize_zones(json.loads(run['zone'])) if run['zone'] else [])
    paths = {}
    for row in rows:
        tick = row['tick']
        tracks = json.loads(row['tracks'])
        if track_id is not None:
            tracks = [track for track in tracks if track['id'] == track_id]
        if not tracks or 'behavior' not in tracks[0]:
            observations.update(tracks, tick)
        for track in tracks:
            paths.setdefault(track['id'], []).append({'tick': tick, 'point': track['point'],
                                                       'behavior': track['behavior'], 'feeder': track['feeder']})
    return jsonify(paths if track_id is None else paths.get(track_id, []))


@app.get('/api/runs/<int:run_id>/frames/<int:tick>')
def frame(run_id, tick):
    path = snapshot_path(run_id, tick)
    if not path.is_file():
        abort(404, description='Image de revue indisponible.')
    return send_file(path, mimetype='image/jpeg', max_age=3600)


@app.put('/api/runs/<int:run_id>/review/<int:tick>/<int:track_id>')
def review(run_id, tick, track_id):
    data = request.get_json(silent=True)
    label = data.get('label') if isinstance(data, dict) else None
    if not isinstance(label, str) or label not in LABELS or tick % round(REVIEW_SECONDS / SAMPLE_SECONDS):
        abort(400, description='Choisissez une observation humaine valide.')
    with connect(DB) as db:
        sample = db.execute('SELECT tracks FROM samples WHERE run_id=? AND tick=?', (run_id, tick)).fetchone()
        if sample is None or all(track['id'] != track_id for track in json.loads(sample['tracks'])):
            abort(404, description='Observation introuvable.')
        db.execute('INSERT INTO reviews VALUES(?, ?, ?, ?) ON CONFLICT DO UPDATE SET label=excluded.label',
                   (run_id, tick, track_id, label))
    return jsonify(label=label)


@app.get('/api/runs/<int:run_id>/export')
def export(run_id):
    with connect(DB) as db:
        db.execute('BEGIN')
        data = document(db, run_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['analyse', 'temps_video_s', 'piste', 'signal', 'revue_humaine', 'confiance_detection', 'comportement_estime', 'mangeoire', 'numero_affiche'])
    for sample in data['samples']:
        for track in sample['tracks']:
            writer.writerow([run_id, data['start'] + sample['tick'] * SAMPLE_SECONDS, track['id'],
                             track['state'], track['label'], track['confidence'], track['behavior'], track['feeder'], track['number']])
    return Response(output.getvalue(), mimetype='text/csv', headers={
        'Content-Disposition': f'attachment; filename="sheepwatch-{run_id}.csv"'})


def main():
    from waitress import serve

    logging.basicConfig(level=logging.INFO)
    configure(DB)
    with connect(DB) as db:
        db.execute("UPDATE runs SET status='failed', error='Serveur interrompu.' WHERE status='running'")
    threading.Thread(target=worker, name='video-analysis', daemon=True).start()
    logger.info('SheepWatch disponible sur le port %s', os.getenv('PORT', '5000'))
    serve(app, host=os.getenv('HOST', '127.0.0.1'), port=int(os.getenv('PORT', '5000')), threads=8)


if __name__ == '__main__':
    main()
