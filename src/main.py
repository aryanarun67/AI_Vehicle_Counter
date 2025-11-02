# main.py
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLOv8 model
model = YOLO("models/yolov8n.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30)

# Video input/output
cap = cv2.VideoCapture("videos/input.mp4")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("outputs/output.mp4", fourcc, fps, (width, height))

# Counting line
line_position = int(height * 0.6)

# Vehicle counts
vehicle_counts = {"car":0, "motorcycle":0, "truck/bus":0}

# Keep track of counted IDs
counted_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame, conf=0.45, iou=0.5)[0]

    detections = []
    for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
        cls_name = model.names[int(cls)]
        if cls_name in ["truck", "bus"]:
            cls_name = "truck/bus"
        if cls_name not in vehicle_counts:
            continue
        x1, y1, x2, y2 = map(int, box)
        detections.append(([x1, y1, x2-x1, y2-y1], 1.0, cls_name))  # [bbox, score, class_name]

    # Update DeepSORT tracker
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        bbox = track.to_ltrb()
        x1, y1, x2, y2 = map(int, bbox)
        cls_name = track.get_det_class()  # get the label

        cX = int((x1 + x2)/2)
        cY = int((y1 + y2)/2)

        # Count only when crossing line
        if track_id not in counted_ids and cY >= line_position-5 and cY <= line_position+5:
            vehicle_counts[cls_name] += 1
            counted_ids.add(track_id)

        # Draw bounding box and ID
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, f"{cls_name} ID:{track_id}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # Draw counts
    y_offset = 50
    for vehicle, count in vehicle_counts.items():
        cv2.putText(frame, f"{vehicle}: {count}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        y_offset += 40

    # Draw counting line
    cv2.line(frame, (0, line_position), (width, line_position), (255,0,0), 2)

    out.write(frame)
    cv2.imshow("Vehicle Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
