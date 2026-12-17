"""Shared live capture, with a paced file source for reproducible demonstrations."""
import base64
import logging
import math
import threading
import uuid
import time
from collections import Counter

from feeding import SAMPLE_SECONDS
from tracking import Tracker

CAMERA = 'camera:browser'
logger = logging.getLogger(__name__)


class LiveCapture:
    def __init__(self, data, model):
        self.data = data
        self.model = model
        self.lock = threading.Lock()
        self.thread = None
        self.cancel = None
        self.payload = {'status': 'idle'}
        self.jpeg = None
        self.input_ready = threading.Event()
        self.input_frame = None

    def start(self, source, zones, start):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return False
            cancel = self.cancel = threading.Event()
            session = uuid.uuid4().hex
            self.payload = {'status': 'starting', 'source': source, 'zones': zones, 'session': session,
                            'mode': 'camera' if source == CAMERA else 'replay'}
            self.jpeg = None
            self.input_frame = None
            self.input_ready.clear()
            self.thread = threading.Thread(target=self.run, args=(source, zones, start, cancel), daemon=True)
            self.thread.start()
            return session

    def busy(self):
        with self.lock:
            return bool(self.thread and self.thread.is_alive())

    def receive(self, session, jpeg):
        with self.lock:
            if self.payload.get("session") != session or self.payload.get("source") != CAMERA or self.payload["status"] not in ("starting", "running"):
                return False
            self.input_frame = jpeg
            self.input_ready.set()
            return True

    def stop(self):
        with self.lock:
            if self.thread and self.thread.is_alive() and self.payload['status'] in ('starting', 'running'):
                self.payload['status'] = 'stopping'
                self.cancel.set()
                self.input_ready.set()

    def snapshot(self, after=None):
        with self.lock:
            packet = dict(self.payload)
            jpeg = self.jpeg if packet.get('sequence') != after else None
        if jpeg:
            packet['image'] = base64.b64encode(jpeg).decode('ascii')
        return packet

    def run(self, source, zones, start, cancel):
        import cv2

        capture = None
        status = 'stopped'
        try:
            tracker = Tracker(self.model, zones)
            if cancel.is_set():
                return
            camera = source == CAMERA
            fps = 0
            origin = 0
            if not camera:
                capture = cv2.VideoCapture(str(self.data / source))
                if not capture.isOpened():
                    raise ValueError('Source vidéo inaccessible.')
                fps = capture.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps < 2:
                    raise ValueError('La relecture Live exige une vidéo à au moins 2 images par seconde.')
                origin = round(start * fps)
                if origin >= capture.get(cv2.CAP_PROP_FRAME_COUNT):
                    raise ValueError('Le début demandé se trouve après la fin de la vidéo.')
                capture.set(cv2.CAP_PROP_POS_FRAMES, origin)
            position = origin
            tick = 0
            began = time.monotonic()
            if camera:
                import numpy as np
            while not cancel.is_set():
                if camera:
                    if not self.input_ready.wait(8):
                        raise ValueError('Aucune image reçue de la caméra du navigateur.')
                    if cancel.is_set():
                        break
                    with self.lock:
                        raw = self.input_frame
                        self.input_ready.clear()
                    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                else:
                    target = origin + round(tick * SAMPLE_SECONDS * fps)
                    while position < target and capture.grab():
                        position += 1
                    ok, frame = capture.read()
                    if not ok:
                        status = 'ended'
                        break
                    position += 1
                height, width = frame.shape[:2]
                if width > 960:
                    frame = cv2.resize(frame, (960, round(height * 960 / width)))
                _, tracks = tracker.update(frame, tick)
                if cancel.is_set():
                    break
                ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 79])
                if not ok:
                    raise OSError('Impossible d’encoder une image Live.')
                visible = [track for track in tracks if track['number'] is not None]
                with self.lock:
                    self.jpeg = jpeg.tobytes()
                    self.payload.update(status='running', sequence=tick, tracks=visible,
                                        counts=dict(Counter(t['behavior'] for t in visible)),
                                        visible=len(visible), waiting=len(tracks) - len(visible),
                                        seconds=round(time.monotonic() - began, 1) if camera else start + tick * SAMPLE_SECONDS)
                tick += 1
                cancel.wait(max(0, began + tick * SAMPLE_SECONDS - time.monotonic()))
        except Exception as exc:
            logger.exception('Diffusion Live interrompue')
            status = 'failed'
            with self.lock:
                self.payload['error'] = str(exc) if isinstance(exc, ValueError) else 'Le Live a été interrompu.'
        finally:
            if capture is not None:
                capture.release()
            with self.lock:
                self.payload['status'] = status
