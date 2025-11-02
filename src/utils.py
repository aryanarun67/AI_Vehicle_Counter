import yaml
import cv2

def load_config(path='./config.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def draw_counts(frame, counts):
    y = 30
    for k, v in counts.items():
        cv2.putText(frame, f"{k}: {v}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        y += 30
    return frame
