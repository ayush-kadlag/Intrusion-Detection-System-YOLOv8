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
Intrusion-Detection-System-YOLOv8/
|
|-- assets/
|   |-- inside_restricted_zone.png
|   |-- outside_restricted_zone.png
|   `-- sample_intrusion_log.csv
|
|-- src/
|   |-- __init__.py
|   |-- alerts.py
|   `-- intrusion.py
|
|-- main.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

Generated videos, CSV logs and YOLO model weights are excluded from GitHub through `.gitignore`. They are stored locally when the application is run.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ayush-kadlag/Intrusion-Detection-System-YOLOv8.git
cd Intrusion-Detection-System-YOLOv8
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
python -m pip install -r requirements.txt
```

**Note:** The requirements file specifies CUDA-enabled PyTorch 2.6.0 with CUDA 12.4 support. GPU acceleration requires a compatible NVIDIA GPU and driver. The project was tested with this configuration on an NVIDIA GeForce RTX 2050.

The supplied PyTorch installation is intended for the CUDA-enabled development setup. CPU-only systems may require a different PyTorch installation.

### 5. Obtain YOLOv8 Nano model weights

The project uses the pretrained `yolov8n.pt` model.

Obtain the weights through the official [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/) and place `yolov8n.pt` in the project root directory.

The model weights are not included in this GitHub repository.

### 6. Run the application

```bash
python main.py
```

Ensure that your webcam is connected and accessible.

Press **Q** to stop the application.

## Output

The application generates the following local output:

- `output/tracked_video.mp4` - Processed video containing detection boxes, tracking IDs, restricted-zone visualization and alerts.
- `logs/intrusion_log.csv` - Event history containing timestamps, ENTRY/EXIT events and person IDs.

Original generated videos and event logs are excluded from the
GitHub repository. Selected demonstration screenshots and an
anonymized sample CSV log are available in the `assets/` directory.

## Screenshots and Results

### Person Outside the Restricted Zone

The system detects and tracks a person outside the predefined restricted area. A green bounding box indicates the outside status.

![Person Outside Restricted Zone](assets/outside_restricted_zone.png)

### Person Inside the Restricted Zone

The system identifies a person inside the restricted area and displays a red bounding box with the corresponding zone status.

![Person Inside Restricted Zone](assets/inside_restricted_zone.png)

### Sample CSV Event Log

The system automatically records ENTRY and EXIT events along with timestamps and tracking IDs.

The following sample is adapted from actual test results, with timestamps converted to elapsed seconds for privacy.

| Elapsed Time (seconds) | Event | Person ID |
|---|---|---|
| 0 | EXIT | 1 |
| 1 | ENTRY | 1 |
| 2 | EXIT | 1 |
| 5 | ENTRY | 1 |
| 6 | EXIT | 1 |

[View Sample CSV Log](assets/sample_intrusion_log.csv)

### Observed Performance

| Parameter | Result |
|---|---|
| GPU | NVIDIA GeForce RTX 2050 |
| Detection Model | YOLOv8 Nano |
| Tracking Algorithm | ByteTrack |
| Observed FPS (Inside Screenshot) | 29.14 |
| Observed FPS (Outside Screenshot) | 48.62 |
| ENTRY/EXIT Logging | Successfully tested |
| Visual Alerts | Successfully tested |
| Video Recording | Implemented |

The FPS values are individual observations from the demonstration screenshots, not an average or formal performance benchmark.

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



## Current Limitations

- The restricted-zone polygon coordinates are configured for a 640 x 480 camera frame.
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