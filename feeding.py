"""Timed observations and a reviewable feeding proxy for a fixed camera."""
import json
import math
from collections import deque
import sqlite3
from contextlib import contextmanager
from pathlib import Path

LABELS = {'feeding', 'not_feeding', 'uncertain'}
BEHAVIORS = ('mange', 'actif', 'immobile', 'unknown')
DEMO_ZONES = [[.38, .22, .68, .43], [.08, .23, .28, .43]]
SAMPLE_SECONDS = 0.5
REVIEW_SECONDS = 5
MIN_DWELL = 2
MAX_VISIBLE_TRACKS = 40

SCHEMA = '''
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, start REAL NOT NULL,
    duration REAL NOT NULL, zone TEXT, status TEXT NOT NULL DEFAULT 'queued',
    processed INTEGER NOT NULL DEFAULT 0, detected INTEGER NOT NULL DEFAULT 0,
    track_frames INTEGER NOT NULL DEFAULT 0, elapsed REAL NOT NULL DEFAULT 0,
    error TEXT
);
CREATE TABLE IF NOT EXISTS samples (
    run_id INTEGER NOT NULL REFERENCES runs(id), tick INTEGER NOT NULL, tracks TEXT NOT NULL,
    PRIMARY KEY (run_id, tick)
);
CREATE TABLE IF NOT EXISTS calibrations (source TEXT PRIMARY KEY, zones TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reviews (
    run_id INTEGER NOT NULL, tick INTEGER NOT NULL, track INTEGER NOT NULL,
    label TEXT NOT NULL, PRIMARY KEY (run_id, tick, track),
    FOREIGN KEY (run_id, tick) REFERENCES samples(run_id, tick)
);
'''


@contextmanager
def connect(path):
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys = ON')
    try:
        with db:
            yield db
    finally:
        db.close()


def configure(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as db:
        db.execute('PRAGMA journal_mode = WAL')
        db.executescript(SCHEMA)


def normalize_zones(value):
    if value is None or value == []:
        return []
    if isinstance(value, list) and len(value) == 4 and all(type(x) in (int, float) for x in value):
        value = [value]
    if not isinstance(value, list) or len(value) > 2:
        raise ValueError('Vous pouvez délimiter jusqu’à deux mangeoires.')
    for zone in value:
        if (not isinstance(zone, list) or len(zone) != 4 or
                any(type(v) not in (int, float) or not 0 <= v <= 1 for v in zone) or
                zone[2] - zone[0] < .02 or zone[3] - zone[1] < .02):
            raise ValueError('Tracez un rectangle d’au moins 2 % de l’image sur chaque axe.')
    if len(value) == 2:
        a, b = value
        if max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3]):
            raise ValueError('Les deux mangeoires doivent avoir des zones distinctes.')
    return value


def foot(box):
    left, top, right, bottom = box
    return (left + right) / 2, bottom - (bottom - top) * .15


class TrackNumbers:
    """Allocate bounded display numbers while the tracker owns the historical IDs."""

    def __init__(self, limit=MAX_VISIBLE_TRACKS):
        self.limit = limit
        self.assigned = {}

    def update(self, tracks, tick):
        visible = {track['id'] for track in tracks}
        occupied = {number for number, _ in self.assigned.values()}
        available = sorted(set(range(1, self.limit + 1)) - occupied, reverse=True)
        absent = sorted(((tid, number, last) for tid, (number, last) in self.assigned.items()
                         if tid not in visible), key=lambda entry: (entry[2], entry[1]), reverse=True)
        for track in sorted(tracks, key=lambda row: (-row.get('confidence', 0), row['id'])):
            tid = track['id']
            if tid in self.assigned:
                number = self.assigned[tid][0]
            elif available:
                number = available.pop()
            elif absent:
                old_tid, number, _ = absent.pop()
                del self.assigned[old_tid]
            else:
                track['number'] = None
                continue
            self.assigned[tid] = (number, tick)
            track['number'] = number
        return tracks


class Observations:
    def __init__(self, zones):
        self.zones = zones
        self.previous = {}

    def update(self, tracks, tick, aspect=16 / 9):
        current = {}
        for track in tracks:
            box = track['box']
            x, y = foot(box)
            left, top, right, bottom = box
            track['point'] = [round(x, 5), round(y, 5)]
            track['behavior'] = 'unknown'
            track['feeder'] = None
            if left <= .005 or top <= .005 or right >= .995 or bottom >= .995:
                track.setdefault('state', 'unknown')
                continue
            tid = track['id']
            height = bottom - top
            old = self.previous.get(tid)
            history = old['history'] if old and old['tick'] == tick - 1 else deque(maxlen=4)
            moving = any(math.hypot((x - px) * aspect, y - py) >= max(.009, .16 * height)
                         for px, py in history)
            feeder = next((i for i, z in enumerate(self.zones, 1)
                           if z[0] <= x <= z[2] and z[1] <= y <= z[3]), None)
            entered = old['entered'] if history and old['feeder'] == feeder else tick
            duration = (tick - entered) * SAMPLE_SECONDS
            track['feeder'] = feeder
            track.setdefault('state', 'candidate' if feeder and duration >= MIN_DWELL else
                             'near' if feeder else 'outside' if self.zones else 'unknown')
            if moving:
                track['behavior'] = 'actif'
            elif feeder and duration >= MIN_DWELL:
                track['behavior'] = 'mange'
            elif len(history) >= 3:
                track['behavior'] = 'immobile'
            history.append((x, y))
            current[tid] = {'tick': tick, 'history': history, 'feeder': feeder, 'entered': entered}
        self.previous = current
        return tracks


def score_reviews(samples, reviews, legacy=False):
    confusion = dict(tp=0, fp=0, fn=0, tn=0)
    counts = {'reviewable': 0, 'reviewed': 0, 'uncertain': 0, 'unscored': 0}
    for sample in samples:
        for track in sample['tracks']:
            counts['reviewable'] += 1
            label = reviews.get((sample['tick'], track['id']))
            if label is None:
                continue
            counts['reviewed'] += 1
            if label == 'uncertain':
                counts['uncertain'] += 1
                continue
            if track['state'] == 'unknown' or (not legacy and track.get('behavior') == 'unknown'):
                counts['unscored'] += 1
                continue
            positive = label == 'feeding'
            flagged = (track['behavior'] == 'mange' if 'behavior' in track and not legacy
                       else track['state'] == 'candidate')
            key = ('tp' if positive else 'fp') if flagged else ('fn' if positive else 'tn')
            confusion[key] += 1
    tp, fp, fn = (confusion[k] for k in ('tp', 'fp', 'fn'))
    return {**counts, **confusion, 'scored': sum(confusion.values()),
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None}
