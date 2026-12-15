# Intrusion Detection System using YOLOv8 and ByteTrack

A real-time computer vision-based surveillance system that detects and tracks people through a webcam, monitors entry and exit from a restricted area, and generates intrusion alerts.

## Project Overview

This project implements a real-time Intrusion Detection System using Python, OpenCV, YOLOv8 and ByteTrack.

The system captures live video from a webcam, detects people using the YOLOv8 Nano model, and tracks them across consecutive frames using ByteTrack. A predefined polygon represents the restricted area. When a tracked person enters or exits this area, the system generates a visual alert and records the event in a CSV log.

The application also displays person IDs, detection confidence, FPS and the number of detected people while recording the processed video.

## Features

- Real-time webcam video capture.
- Human detection using YOLOv8 Nano.
- NVIDIA GPU acceleration using CUDA-enabled PyTorch when available.
- Multi-object tracking using ByteTrack.
- Persistent tracking IDs across video frames.
- Polygon-based restricted-area monitoring.
- Person position checking using the bottom-center of the bounding box.
- ENTRY and EXIT event detection.
- Eight consecutive frames required to confirm zone transitions.
- Visual intrusion alerts displayed for three seconds.
- Automatic CSV event logging with timestamps and person IDs.
- Processed video recording in MP4 format.
- Real-time FPS and person-count display.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Application development |
| YOLOv8 Nano | Human detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and visualization |
| PyTorch | Deep learning framework |
| CUDA 12.4 | NVIDIA GPU acceleration |
| NumPy | Polygon and coordinate processing |
| CSV | Event logging |

## System Architecture

1. **Video Capture:** OpenCV captures live video from the webcam.
2. **Human Detection:** YOLOv8 Nano detects people in each frame.
3. **Object Tracking:** ByteTrack associates detections across frames and assigns tracking IDs.
4. **Restricted Zone Monitoring:** The bottom-center point of each bounding box is checked against a predefined polygon.
5. **Event Detection:** The system confirms zone transitions after eight consecutive frames.
6. **Alert Generation:** ENTRY and EXIT events trigger visual alerts.
7. **Event Logging:** Event timestamps, event types and person IDs are saved in a CSV file.
8. **Video Recording:** Processed frames are displayed and saved as an MP4 video.

## Project Structure

```text
Intrusion_Detection_System/
│
├── src/
│   ├── __init__.py
│   ├── alerts.py
│   └── intrusion.py
│
├── logs/
│   └── intrusion_log.csv
│
├── output/
│   └── tracked_video.mp4
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

Generated videos and CSV logs are excluded from GitHub through `.gitignore`. The YOLO model weights are also excluded and remain locally available.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Intrusion_Detection_System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

The requirements file specifies CUDA-enabled PyTorch 2.6.0 with CUDA 12.4 support. A compatible NVIDIA driver and GPU are required for GPU acceleration.

### 5. Download YOLOv8 Nano weights

Download the pretrained `yolov8n.pt` model weights from the official Ultralytics YOLOv8 repository or documentation.

Place the downloaded file in the project root directory.

### 6. Run the application

```bash
python main.py
```

Ensure that your webcam is connected and accessible.

Press **Q** to stop the application.

## Output

The application generates the following local output:

- `output/tracked_video.mp4` – Processed video containing detection boxes, tracking IDs, restricted-zone visualization and alerts.
- `logs/intrusion_log.csv` – Event history containing timestamps, ENTRY/EXIT events and person IDs.

## Hardware and Development Environment

| Component | Specification |
|---|---|
| Operating System | Windows |
| IDE | Visual Studio Code |
| Python | 3.12.0 |
| CPU | Intel Core i7 11th Generation |
| GPU | NVIDIA GeForce RTX 2050 |
| GPU Memory | Approximately 4 GB |
| PyTorch | 2.6.0+cu124 |
| Ultralytics | 8.4.236 |
| OpenCV | 5.1.0.95 |

GPU acceleration was verified on the development system.

**Note:** The project has not been deployed or tested on NVIDIA Jetson Orin Nano hardware.

## Current Limitations

- The restricted-zone polygon coordinates are configured for a 640 × 480 camera frame.
- Eight consecutive frames are required to confirm an ENTRY or EXIT event.
- A person first detected inside the restricted area is initialized without generating an ENTRY event.
- Tracking performance can be affected by occlusion, lighting conditions and ID switches.
- FPS depends on hardware, camera resolution and processing conditions.
- The current webcam configuration uses camera index `0`.
- Jetson Orin Nano deployment has not been performed.

## Future Improvements

- Dynamic restricted-zone configuration.
- Support for multiple camera feeds.
- Improved tracking and identity consistency.
- Configurable camera resolution and detection settings.
- Deployment and performance evaluation on edge AI hardware.

## Author

Developed as a hands-on Computer Vision and Edge AI learning project using Python, YOLOv8, OpenCV and ByteTrack.