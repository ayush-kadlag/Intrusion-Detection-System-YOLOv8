
import csv
import cv2
from datetime import datetime
from pathlib import Path


def log_event(event, track_id, log_path):
    """Save an intrusion event to a CSV file."""

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    file_exists = log_path.exists() and log_path.stat().st_size > 0

    with open(log_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Timestamp", "Event", "Person_ID"])

        writer.writerow([timestamp, event, track_id])

    return timestamp


def draw_alert(frame, message, color):
    """Display an alert banner on the video."""

    height, width = frame.shape[:2]

    cv2.rectangle(
        frame,
        (10, 115),
        (min(width - 10, 620), 155),
        color,
        -1
    )

    cv2.putText(
        frame,
        message,
        (20, 143),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    return frame
