from ultralytics import YOLO
import numpy as np

class Detector:
    def __init__(self, model_path='./models/yolov8n.pt', conf=0.35, iou=0.45):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou

    def detect(self, frame):
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)
        r = results[0]
        boxes = []
        for i in range(len(r.boxes)):
            b = r.boxes[i]
            cls = int(b.cls.cpu().numpy()[0])
            conf = float(b.conf.cpu().numpy()[0])
            xyxy = b.xyxy.cpu().numpy()[0]
            boxes.append({'xyxy': xyxy, 'conf': conf, 'cls': cls})
        return boxes
