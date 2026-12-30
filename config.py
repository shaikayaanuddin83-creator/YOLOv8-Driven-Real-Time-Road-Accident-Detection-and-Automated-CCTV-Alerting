"""
Configuration settings for YOLO-Based Real-Time Accident Detection
and Severity Analysis with Automated CCTV Alert System
Department of ECE, GPCET - Batch C13
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "accident_system.db"
MODELS_DIR = BASE_DIR / "models"
EVIDENCE_DIR = BASE_DIR / "evidence"
SNAPSHOTS_DIR = EVIDENCE_DIR / "snapshots"
CLIPS_DIR = EVIDENCE_DIR / "clips"
SAMPLES_DIR = BASE_DIR / "samples"
STATIC_DIR = BASE_DIR / "static"

# Ensure runtime directories exist
for directory in [DATABASE_DIR, MODELS_DIR, EVIDENCE_DIR, SNAPSHOTS_DIR, CLIPS_DIR, SAMPLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model Settings (Based on Elsevier Paper & Project Spec)
DEFAULT_MODEL_NAME = "yolov8n.pt"  # Nano for fast inference, or yolov8s.pt for high precision
MODEL_PATH = str(MODELS_DIR / DEFAULT_MODEL_NAME)
FALLBACK_MODEL_PATH = str(MODELS_DIR / "yolov8s.pt")
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

# Module 4: Consecutive Frame Verification Settings
CONSECUTIVE_FRAMES_REQUIRED = 6   # Must persist in N consecutive frames to confirm
COOLDOWN_PERIOD_SECONDS = 15.0    # Prevent duplicate alert triggers for same accident incident
CLIP_BUFFER_SECONDS = 4           # Seconds of video before and after incident for evidence clip

# Module 5: Severity Analysis Parameters
# Vehicles classification weights for severity calculation
VEHICLE_WEIGHTS = {
    'car': 1.0,
    'motorcycle': 0.8,
    'bicycle': 0.6,
    'bus': 2.5,
    'truck': 2.8,
    'vehicle': 1.2
}

# Module 6: Default CCTV Camera Directory (Kurnool City & Highway intersections)
DEFAULT_CAMERAS = [
    {
        "camera_id": "CAM-01",
        "name": "NH-44 Highway Junction (High Severity Test)",
        "location": "NH-44 Express Corridor, Kurnool",
        "source": "samples/01_High_Severity_Highway_Truck_Crash.mp4",
        "status": "ACTIVE",
        "fps": 25
    },
    {
        "camera_id": "CAM-02",
        "name": "Bellary Road Signal (Medium Severity Test)",
        "location": "Bellary Road Crossroads, Kurnool",
        "source": "samples/02_Medium_Severity_City_Intersection_Collision.mp4",
        "status": "ACTIVE",
        "fps": 25
    },
    {
        "camera_id": "CAM-03",
        "name": "Venkayapalli Main Road (Rainy Weather Test)",
        "location": "Near GPCET Campus Gate, Venkayapalli",
        "source": "samples/03_Low_Severity_Rainy_Weather_Bike_Skid.mp4",
        "status": "ACTIVE",
        "fps": 25
    },
    {
        "camera_id": "CAM-04",
        "name": "Bypass Expressway (Night & Fog Test)",
        "location": "Old Bus Stand Flyover, Kurnool",
        "source": "samples/04_Adverse_Weather_Night_Fog_Car_Crash.mp4",
        "status": "ACTIVE",
        "fps": 25
    },
    {
        "camera_id": "CAM-05",
        "name": "City Flyover (Dense Traffic False Alarm Test)",
        "location": "City Flyover Corridor, Kurnool",
        "source": "samples/05_Normal_Dense_Traffic_False_Alarm_Test.mp4",
        "status": "ACTIVE",
        "fps": 25
    }
]

# Module 8: Alert System Configuration
ALERT_CONFIG = {
    "sound_enabled": True,
    "email_enabled": False,  # Enable when SMTP credentials provided
    "smtp_server": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_user": "",
    "smtp_password": "",
    "alert_recipient_email": "traffic.control.kurnool@gmail.com",
    "emergency_helpline": "108 / 112 (Traffic Emergency)"
}

# Web Server Settings
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 5000
DEBUG_MODE = True
SECRET_KEY = "gpcet-c13-accident-detection-secret-key"
