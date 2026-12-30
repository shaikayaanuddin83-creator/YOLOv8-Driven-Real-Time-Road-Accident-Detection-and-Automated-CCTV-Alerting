# YOLO-Based Real-Time Accident Detection and Severity Analysis with Automated CCTV Alert System

### **G. PULLAIAH COLLEGE OF ENGINEERING AND TECHNOLOGY (AUTONOMOUS)**
*(Approved by AICTE, New Delhi | NAAC Accreditation with 'A' Grade | Accredited by NBA (ECE & EEE) | Affiliated to JNTUA)*  
**Nandikotkur Road, Venkayapalli (V), Kurnool - 518452, Andhra Pradesh**  
**DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING**

---

## 📋 Academic Project Credentials

- **Project Batch No.:** C13
- **Academic Year:** 2026
- **Name of Research Domain:** Image Processing / Deep Learning & Computer Vision
- **Project Guide:** **Mrs. A. SWETHA RANI** M. Tech., (Ph.D), *Assistant Professor, Dept of ECE*
- **Project Batch Members:**
  1. **SHAIK MOHAMMED AYAANUDDIN** — `23ATA04155`
  2. **SHAIK AZHAR BAIG** — `23ATA04152`
  3. **SYED AHMED** — `23ATAO4167`
  4. **SHAIK FAROOQ** — `23ATAO4156`

---

## 📄 Base Research Paper Reference

- **Title:** *Real-time traffic accident detection using yolov8*
- **Authors:** Quang Nguyen Huy Minh, Nen Nguyen Dinh, Long Viet Ho, Cuong Phan Huu
- **Journal:** *Transportation Research Procedia*, Volume 85 (2025), Pages 68–75, Elsevier B.V.
- **Conference / Topic:** *Sustainable Development and Climate Change Adaptation in Transportation (SDCAT)*
- **DOI:** [10.1016/j.trpro.2025.03.135](https://doi.org/10.1016/j.trpro.2025.03.135)
- **Paper Contribution:** Evaluated YOLOv8 models (`nano`, `small`, `medium`) across varying hyperparameters (batch sizes 16, 32, 64; epochs 100, 300, 500) under normal and adverse weather conditions (daylight, night, rain, snow, fog). Demonstrated that **YOLOv8s** achieved superior performance with **0.792 precision** in **0.27 hours** computational time on CCTV footage.

---

## 📌 Project Abstract

Traffic accidents remain a persistent challenge for road safety, and the speed at which they're detected can make a real difference in how quickly help arrives. This project presents a real-time accident detection system that combines YOLO and OpenCV to monitor CCTV surveillance footage and flag potential accidents as they happen. Rather than relying on a single frame, the system checks multiple consecutive frames before confirming an event, which helps cut down on false alarms. When an accident is verified, the system gauges its severity, pinpoints which camera captured it, and notes the corresponding location. It then saves a snapshot of the incident and puts together an alert with the essential details — camera ID, location, timestamp, and severity level. A Flask-based web interface lets users view live detections and incoming alerts, while accident data is logged in an SQLite database for later review. Overall, the system offers a practical, low-cost software solution that can help traffic authorities keep a closer eye on road conditions and respond to accidents faster.

---

## 🏗️ System Architecture & 10-Module Block Diagram

The project strictly follows the 10-stage architecture defined in the project block diagram:

```
[1. INPUT (CCTV / Video)]
          │
          ▼
[2. PREPROCESSING USING OPENCV]
   - Video Capture ➔ Frame Extraction ➔ Image Resizing (640x640) ➔ Noise Reduction
          │
          ▼
[3. ACCIDENT DETECTION USING YOLOv8]
   - Input Frame ➔ YOLOv8 Neural Network ➔ Detected Objects (Vehicles & Collision Zones)
          │
          ▼
[4. ACCIDENT CONFIRMATION (Consecutive Frame Verification)]
   - Accident in Current Frame? ➔ Check Next N Frames (default N=6)
   - Persists in N Frames? ➔ YES: Accident Confirmed | NO: False Alarm Ignored
          │
   ┌──────┴───────────────────────────────────────────────────────┐
   ▼                               ▼                              ▼
[5. SEVERITY ANALYSIS]        [6. LOCATION ID]          [7. EVIDENCE CAPTURE]
 • Vehicles Involved Count     • Map Camera ID to Road    • Capture Accident Frame
 • Vehicle Types (Truck/Car)   • Location Name / Signal   • Save Snapshot & Clip
 • Collision Area (IoU)                                   • Store in File System
 • Duration Persistence                                           │
 ➔ LOW, MEDIUM, HIGH                                             │
   └──────────────┬───────────────────────────────────────────────┘
                  │
                  ▼
          [8. ALERT GENERATION]
           • Real-time Web Dashboard Alert & Siren
           • Automated Email Alert (SMTP) with Image
           • SMS / Emergency Broadcast Payload
                  │
                  ▼
          [9. SQLITE DATABASE]
           • Timestamp, Camera ID, Location, Severity, Forensic Paths, Status
                  │
                  ▼
          [10. WEB DASHBOARD (FLASK)]
           • Live Surveillance Video Stream
           • Current Active Alerts Feed
           • Forensic Accident History & Logs
           • Evidence Image / Clip Modal Viewer
           • Interactive Chart.js Statistics & Reports
```

---

## 📂 Project Directory Structure

```
C13 project/
│
├── app.py                      # Flask Application Server & MJPEG Streamer
├── config.py                   # Central system configuration & thresholds
├── requirements.txt            # Python dependencies
├── run.bat                     # Windows 1-click execution launcher
├── train_yolo.py               # Research Paper training & evaluation pipeline
├── README.md                   # Comprehensive project documentation
│
├── core/                       # Core Pipeline Modules (Blocks 2 - 8)
│   ├── __init__.py
│   ├── detector.py             # YOLOv8 Accident & Vehicle Detection (Block 3)
│   ├── confirmation.py         # Consecutive Frame Verification (Block 4)
│   ├── severity_analyzer.py    # Multi-Factor Severity Assessment (Block 5)
│   ├── location_manager.py     # Camera ID to Physical Location Mapper (Block 6)
│   ├── evidence_capture.py     # High-res Snapshot & Video Clip Recorder (Block 7)
│   ├── alert_manager.py        # Multi-Channel Alert Dispatcher (Block 8)
│   └── video_processor.py      # OpenCV Capture & Pipeline Orchestration (Block 2)
│
├── database/                   # SQLite Storage Layer (Block 9)
│   ├── __init__.py
│   ├── db.py                   # Schema initialization, logging & query functions
│   └── accident_system.db      # Auto-generated SQLite database
│
├── models/                     # Deep Learning Models
│   └── download_weights.py     # YOLOv8 weight setup & downloader
│
├── samples/                    # Demonstration surveillance video clips
│   ├── generate_sample_video.py# Synthetic test video generator
│   ├── sample_accident.mp4     # Multi-vehicle crash demonstration video
│   └── sample_normal.mp4       # Smooth traffic highway demonstration video
│
├── evidence/                   # Forensic Evidence Storage (Block 7)
│   ├── snapshots/              # Timestamped accident frame snapshots
│   └── clips/                  # Saved MP4 accident video clips
│
├── static/                     # Web Dashboard UI Assets (Block 10)
│   ├── css/
│   │   └── style.css           # Modern dark surveillance theme
│   ├── js/
│   │   ├── dashboard.js        # Real-time WebSocket/polling, sirens, HUD
│   │   └── charts.js           # Chart.js analytics visualizations
│   └── audio/                  # Alert sound effects
│
└── templates/                  # Modern HTML5 Dashboard Views (Block 10)
    ├── base.html               # Shared layout, navbar, siren toggle, emergency modal
    ├── index.html              # Live Surveillance Player & Real-Time Control Center
    ├── alerts.html             # Emergency Alert Queue & Dispatch Management
    ├── history.html            # Forensic Incident History & Searchable Archive
    ├── analytics.html          # Graphical Statistics, Severity Ratio & Reports
    ├── cameras.html            # CCTV Node Management & RTSP Feed Setup
    ├── settings.html           # Threshold configuration & Email alerts
    └── project_info.html       # Academic Project Credentials & Research Details
```

---

## 🚀 How to Run the Project

### Option 1: Double-Click Launcher (Windows)
Simply double click `run.bat` in the project root folder.

### Option 2: Command Line
```powershell
# Open terminal inside the project directory:
py -3.9 app.py
```
Then open your web browser and navigate to:
👉 **`http://localhost:5000`**

---

## 🌟 Key Features

1. **Dual-Backend Computer Vision Engine:**
   - Seamlessly uses **YOLOv8** (`yolov8n.pt` / `yolov8s.pt` / custom weights) via Ultralytics.
   - Includes high-performance **OpenCV Computer Vision Analyzer** as an automatic fallback to ensure smooth execution on any machine.
2. **Consecutive Frame Verification (Block 4):**
   - Eliminates false alarms caused by transient shadow occlusions, abrupt lane changes, or brief camera glitches by requiring an accident to persist across $N$ consecutive frames (configurable $3$ to $15$).
3. **Multi-Factor Severity Scoring (Block 5):**
   - Computes weighted score based on:
     - Vehicles involved count
     - Vehicle type weighting (e.g. Heavy trucks/buses receive $2.8\times$ weight)
     - Collision bounding box overlap and screen area ratio
     - Obstruction duration
   - Outputs: **`LOW`**, **`MEDIUM`**, **`HIGH`** severity levels.
4. **Automated Evidence Capture (Block 7):**
   - Saves forensic snapshots with embedded emergency telemetry banner (Date, Camera, Location, Severity).
   - Generates video clips of the collision sequence.
5. **Interactive Web Dashboard (Block 10):**
   - Live CCTV stream with real-time HUD (FPS, Camera ID, Location, Bounding Boxes).
   - Emergency floating banner with browser audio siren.
   - 1-click accident simulation testing buttons (`High`, `Medium`, `Low`).
   - Searchable accident history with CSV spreadsheet export.
   - Chart.js analytics graphs for traffic authorities.
   - Camera switcher supporting Webcams, RTSP URLs, and custom video uploads.

---

## 📊 Base Paper Experimental Results (Table 1 & Table 2 Summary)

| Model | Batch Size | Epochs | Box Precision | mAP50 | Training Time (h) |
|---|---|---|---|---|---|
| **YOLOv8n** | 16 | 500 | 0.809 | 0.674 | 1.689 |
| **YOLOv8n** | 32 | 100 | 0.689 | 0.637 | 0.232 |
| **YOLOv8s** *(Optimal)* | **32** | **100** | **0.792** | **0.612** | **0.270** |
| **YOLOv8m** | 32 | 500 | 0.834 | 0.622 | 2.080 |

*Reference: Minh et al. (2025), Transportation Research Procedia 85 (2025) 68–75.*
