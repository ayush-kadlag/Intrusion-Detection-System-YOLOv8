
import cv2
import time
import torch
from pathlib import Path
from ultralytics import YOLO

from src.intrusion import (
    draw_restricted_zone,
    is_inside_restricted_zone,
    update_zone_status
)

from src.alerts import log_event, draw_alert


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_DIR / "output"
LOG_DIR = PROJECT_DIR / "logs"

OUTPUT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "tracked_video.mp4"
LOG_PATH = LOG_DIR / "intrusion_log.csv"

MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.50
TRACKER_CONFIG = "bytetrack.yaml"

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ==========================================
# 2. LOAD YOLO MODEL
# ==========================================

print("Loading YOLOv8 Nano model...")

model = YOLO(MODEL_NAME)

print("YOLOv8 model loaded successfully!")
print("Inference device:", DEVICE)
print("Tracking algorithm: ByteTrack")


# ==========================================
# 3. INITIALIZE WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise SystemExit("Error: Cannot access webcam!")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

camera_fps = cap.get(cv2.CAP_PROP_FPS)

if camera_fps <= 0:
    camera_fps = 30.0

print("Webcam started successfully!")
print("Resolution:", width, "x", height)
print("Camera FPS:", camera_fps)


# ==========================================
# 4. INITIALIZE VIDEO WRITER
# ==========================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    str(OUTPUT_PATH),
    fourcc,
    camera_fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise SystemExit("Error: Cannot create output video!")

print("Recording started!")
print("Press Q to stop.")


# ==========================================
# 5. ALERT DISPLAY SETTINGS
# ==========================================

alert_message = ""
alert_color = (0, 0, 255)
alert_until = 0


# ==========================================
# 6. HUMAN DETECTION AND TRACKING
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Error: Cannot capture frame!")
            break

        start_time = time.perf_counter()

        results = model.track(
            source=frame,
            persist=True,
            tracker=TRACKER_CONFIG,
            classes=[0],
            conf=CONFIDENCE_THRESHOLD,
            device=DEVICE,
            verbose=False
        )

        result = results[0]
        person_count = 0

        draw_restricted_zone(frame)

        if result.boxes is not None:

            boxes = result.boxes
            track_ids = boxes.id

            for index, box in enumerate(boxes):

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy().astype(int)
                )

                confidence = float(box.conf[0].cpu().item())

                center_x = (x1 + x2) // 2
                bottom_y = y2

                foot_point = (center_x, bottom_y)

                inside_zone = is_inside_restricted_zone(
                    foot_point
                )

                if track_ids is not None:

                    track_id = int(track_ids[index].item())
                    id_label = f"Person ID: {track_id}"

                else:

                    track_id = None
                    id_label = "Person: Unknown ID"

                person_count += 1

                # ENTRY / EXIT DETECTION
                event = None

                if track_id is not None:

                    event = update_zone_status(
                        track_id,
                        inside_zone
                    )

                # ZONE STATUS
                if inside_zone:
                    color = (0, 0, 255)
                    status = "INSIDE RESTRICTED ZONE"
                else:
                    color = (0, 255, 0)
                    status = "OUTSIDE"

                # DRAW BOUNDING BOX
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # DRAW REFERENCE POINT
                cv2.circle(
                    frame,
                    foot_point,
                    5,
                    (255, 0, 0),
                    -1
                )

                # DISPLAY ID AND CONFIDENCE
                label = f"{id_label} | {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 30, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

                # DISPLAY ZONE STATUS
                cv2.putText(
                    frame,
                    status,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                # ==================================
                # INTRUSION ALERT AND CSV LOGGING
                # ==================================

                if event is not None:

                    timestamp = log_event(
                        event,
                        track_id,
                        LOG_PATH
                    )

                    if event == "ENTRY":

                        alert_message = (
                            f"INTRUSION ALERT! Person ID: {track_id}"
                        )

                        alert_color = (0, 0, 255)

                    else:

                        alert_message = (
                            f"PERSON EXITED - ID: {track_id}"
                        )

                        alert_color = (0, 150, 0)

                    alert_until = time.monotonic() + 3

                    print(
                        f"[{timestamp}] {event} - Person ID: {track_id}"
                    )

        # ======================================
        # 7. DISPLAY ALERT BANNER
        # ======================================

        if time.monotonic() < alert_until:

            draw_alert(
                frame,
                alert_message,
                alert_color
            )

        # ======================================
        # 8. FPS AND PERSON COUNT
        # ======================================

        elapsed_time = time.perf_counter() - start_time

        fps = 1 / elapsed_time if elapsed_time > 0 else 0

        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Persons Detected: {person_count}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # ======================================
        # 9. RECORD AND DISPLAY VIDEO
        # ======================================

        out.write(frame)

        cv2.imshow(
            "Intrusion Detection System - ByteTrack",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("\nApplication stopped.")
    print("Recording saved at:", OUTPUT_PATH)
    print("Intrusion log saved at:", LOG_PATH)
