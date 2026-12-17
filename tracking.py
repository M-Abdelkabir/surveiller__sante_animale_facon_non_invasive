"""One tracker and its observation history per video or camera session."""
import os

from feeding import Observations, TrackNumbers


class Tracker:
    def __init__(self, weights, zones):
        import cv2
        import torch
        from ultralytics import YOLO

        if not weights.is_file():
            raise ValueError('Poids YOLO introuvables.')
        cv2.setNumThreads(1)
        torch.set_num_threads(int(os.getenv('SHEEPWATCH_CPU_THREADS', '4')))
        self.model = YOLO(str(weights))
        self.sheep = next((key for key, name in self.model.names.items() if name == 'sheep'), None)
        if self.sheep is None:
            raise ValueError('Le modèle doit contenir une classe sheep.')
        self.behaviors = Observations(zones)
        self.numbers = TrackNumbers()

    def update(self, frame, tick):
        boxes = self.model.track(frame, persist=True, tracker='botsort.yaml', classes=[self.sheep],
                                 conf=.20, imgsz=640, device='cpu', verbose=False)[0].boxes
        tracks = []
        if boxes is not None and boxes.id is not None:
            for tid, box, confidence in zip(boxes.id.tolist(), boxes.xyxyn.tolist(), boxes.conf.tolist()):
                tracks.append({'id': int(tid), 'box': [round(v, 5) for v in box],
                               'confidence': round(confidence, 3)})
        height, width = frame.shape[:2]
        self.behaviors.update(tracks, tick, width / height)
        self.numbers.update(tracks, tick)
        return bool(boxes is not None and len(boxes)), tracks
