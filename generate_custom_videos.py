"""
Custom Video Generator Suite for Traffic Accident Detection System
Creates realistic, high-quality MP4 surveillance video feeds representing
the exact experimental scenarios analyzed in the research paper & project:
1. High Severity: Multi-vehicle Highway Crash (Truck + Car + SUV)
2. Medium Severity: Urban Crossroads T-Bone Collision
3. Low Severity / Rainy Weather: Motorcycle Skid in Wet Road Conditions
4. Adverse Weather / Night-Fog: Low Visibility Headlights & Overturned Car
5. Normal Traffic: Dense Flowing Traffic (False Alarm Rejection Test)
"""

import os
import sys
import math
import random
from pathlib import Path
import numpy as np
import cv2

# Output Directories
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "custom_videos_to_upload"
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT = 854, 480
FPS = 25
DURATION_SEC = 10  # 10 seconds per video
TOTAL_FRAMES = FPS * DURATION_SEC


# -------------------------------------------------------------
# HELPER GRAPHICS & RENDERING FUNCTIONS
# -------------------------------------------------------------

def draw_cctv_hud(frame, camera_name, frame_idx, weather_tag="NORMAL"):
    """Renders authentic surveillance camera OSD watermark and timestamp."""
    h, w = frame.shape[:2]
    # Timestamp string
    sec = frame_idx // FPS
    ms = int((frame_idx % FPS) / FPS * 100)
    time_str = f"2026-10-09 14:{20 + (sec//60):02d}:{sec%60:02d}.{ms:02d}"
    
    # Top overlay
    cv2.putText(frame, f"[LIVE] {camera_name} | {weather_tag}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, time_str, (w - 280, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    
    # Blinking red REC dot
    if (frame_idx // 12) % 2 == 0:
        cv2.circle(frame, (w - 300, 25), 5, (0, 0, 255), -1)

def draw_sedan(frame, x, y, color, label="CAR", angle=0):
    """Draws a detailed car/sedan with windshield, headlights, and wheels."""
    w, h = 90, 44
    x, y = int(x), int(y)
    
    # Body
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (20, 20, 20), 2)
    
    # Cabin / Roof
    cabin_color = (max(0, color[0] - 30), max(0, color[1] - 30), max(0, color[2] - 30))
    cv2.rectangle(frame, (x + 20, y + 6), (x + w - 20, y + h - 6), cabin_color, -1)
    
    # Windshield front and rear
    cv2.rectangle(frame, (x + 16, y + 8), (x + 26, y + h - 8), (40, 50, 60), -1)
    cv2.rectangle(frame, (x + w - 26, y + 8), (x + w - 16, y + h - 8), (40, 50, 60), -1)
    
    # Headlights & Taillights
    cv2.rectangle(frame, (x + w - 4, y + 3), (x + w, y + 10), (0, 255, 255), -1)
    cv2.rectangle(frame, (x + w - 4, y + h - 10), (x + w, y + h - 3), (0, 255, 255), -1)
    cv2.rectangle(frame, (x, y + 3), (x + 4, y + 10), (0, 0, 220), -1)
    cv2.rectangle(frame, (x, y + h - 10), (x + 4, y + h - 3), (0, 0, 220), -1)

    # Label
    cv2.putText(frame, label, (x + 28, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

def draw_truck(frame, x, y, color=(50, 140, 70), label="TRUCK"):
    """Draws a heavy cargo transport truck."""
    w, h = 150, 58
    x, y = int(x), int(y)
    
    # Cargo container bed
    cv2.rectangle(frame, (x, y), (x + w - 35, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w - 35, y + h), (30, 30, 30), 2)
    # Container ribbing
    for rx in range(x + 15, x + w - 40, 20):
        cv2.line(frame, (rx, y + 2), (rx, y + h - 2), (max(0, color[0]-25), max(0, color[1]-25), max(0, color[2]-25)), 2)

    # Driver Cab (Front)
    cab_color = (200, 160, 40)
    cv2.rectangle(frame, (x + w - 35, y + 4), (x + w, y + h - 4), cab_color, -1)
    cv2.rectangle(frame, (x + w - 24, y + 8), (x + w - 10, y + h - 8), (50, 60, 70), -1)  # windshield

    # Headlights
    cv2.rectangle(frame, (x + w - 3, y + 6), (x + w, y + 14), (0, 255, 255), -1)
    cv2.rectangle(frame, (x + w - 3, y + h - 14), (x + w, y + h - 6), (0, 255, 255), -1)

    cv2.putText(frame, label, (x + 35, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

def draw_motorcycle(frame, x, y, color=(20, 20, 220), label="BIKE", skid=False):
    """Draws a motorcycle with rider helmet and wheels."""
    w, h = 55, 24
    x, y = int(x), int(y)
    if skid:
        # Tilted / fallen motorcycle
        cv2.ellipse(frame, (x + 25, y + 12), (28, 14), 35, 0, 360, color, -1)
        cv2.circle(frame, (x + 10, y + 20), 7, (20, 20, 20), -1)
        cv2.circle(frame, (x + 38, y + 8), 7, (20, 20, 20), -1)
        # Rider fallen
        cv2.circle(frame, (x + 55, y + 25), 8, (240, 180, 50), -1)  # Helmet
    else:
        # Normal upright bike
        cv2.rectangle(frame, (x + 10, y + 6), (x + 45, y + 18), color, -1)
        cv2.circle(frame, (x + 8, y + 12), 7, (20, 20, 20), -1)  # Rear tire
        cv2.circle(frame, (x + 47, y + 12), 7, (20, 20, 20), -1) # Front tire
        cv2.circle(frame, (x + 28, y + 12), 6, (240, 180, 50), -1) # Rider helmet
    
    cv2.putText(frame, label, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

def draw_smoke_and_impact(frame, cx, cy, intensity=1.0, frame_tick=0):
    """Draws realistic crash explosion/smoke puffs, shattered debris and impact ripples."""
    cx, cy = int(cx), int(cy)
    # Debris fragments
    random.seed(42 + frame_tick % 10)
    for _ in range(12):
        dx = random.randint(-40, 40)
        dy = random.randint(-30, 30)
        cv2.circle(frame, (cx + dx, cy + dy), random.randint(2, 4), (20, 20, 20), -1)

    # Smoke clouds (expanding semi-transparent gray circles)
    for i, r in enumerate([35, 25, 45, 20]):
        ox = int(math.sin(frame_tick * 0.1 + i) * 15)
        oy = int(math.cos(frame_tick * 0.1 + i) * 10) - (i * 8)
        color = (130 + i*15, 130 + i*15, 135 + i*15)
        cv2.circle(frame, (cx + ox, cy + oy), int(r * intensity), color, -1)

    # Flashing impact ring
    if frame_tick % 4 < 2:
        cv2.circle(frame, (cx, cy), 55, (0, 0, 255), 2)


# -------------------------------------------------------------
# VIDEO 1: HIGH SEVERITY HIGHWAY CRASH (Daylight, Multi-Vehicle)
# -------------------------------------------------------------
def generate_video_1_highway_high_severity():
    filename = "01_High_Severity_Highway_Truck_Crash.mp4"
    path = OUTPUT_DIR / filename
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, FPS, (WIDTH, HEIGHT))

    print(f"[GENERATING] Video 1: {filename}...")
    crash_frame = 75  # ~3 seconds in

    for f in range(TOTAL_FRAMES):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # Highway Asphalt & Shoulder Grass
        frame[:] = (42, 45, 48)
        frame[0:int(HEIGHT * 0.15)] = (35, 90, 45)       # Top grass shoulder
        frame[int(HEIGHT * 0.85):HEIGHT] = (35, 90, 45)  # Bottom grass shoulder
        
        # Guardrails
        cv2.line(frame, (0, int(HEIGHT * 0.15)), (WIDTH, int(HEIGHT * 0.15)), (180, 180, 180), 3)
        cv2.line(frame, (0, int(HEIGHT * 0.85)), (WIDTH, int(HEIGHT * 0.85)), (180, 180, 180), 3)

        # 4 Highway Lanes (Dashed yellow center + white lane lines)
        for x in range(0, WIDTH, 50):
            cv2.line(frame, (x, int(HEIGHT * 0.50)), (x + 30, int(HEIGHT * 0.50)), (0, 215, 255), 3)
            cv2.line(frame, (x, int(HEIGHT * 0.32)), (x + 25, int(HEIGHT * 0.32)), (200, 200, 200), 2)
            cv2.line(frame, (x, int(HEIGHT * 0.68)), (x + 25, int(HEIGHT * 0.68)), (200, 200, 200), 2)

        if f < crash_frame:
            # Normal movement before crash
            truck_x = (f * 5.0) - 100
            truck_y = int(HEIGHT * 0.38)

            car1_x = WIDTH - (f * 6.5)
            car1_y = int(HEIGHT * 0.40)

            car2_x = WIDTH - (f * 5.2) + 120
            car2_y = int(HEIGHT * 0.55)
        else:
            # Impact and pileup stoppage
            t = f - crash_frame
            truck_x = int(WIDTH * 0.42) + min(t, 8)
            truck_y = int(HEIGHT * 0.38)

            car1_x = int(WIDTH * 0.42) + 95 - min(t, 10)
            car1_y = int(HEIGHT * 0.40) + min(t, 6)

            car2_x = int(WIDTH * 0.42) + 140 - min(t, 12)
            car2_y = int(HEIGHT * 0.48)

            # Draw impact smoke, debris, damage
            draw_smoke_and_impact(frame, WIDTH * 0.48, HEIGHT * 0.45, intensity=1.2, frame_tick=t)

        # Draw vehicles
        draw_truck(frame, truck_x, truck_y, color=(40, 130, 60))
        draw_sedan(frame, car1_x, car1_y, color=(200, 70, 60), label="CAR 1")
        draw_sedan(frame, car2_x, car2_y, color=(60, 90, 210), label="SUV")

        draw_cctv_hud(frame, "CAM-01 [NH-44 EXPRESSWAY]", f, "DAYLIGHT")
        out.write(frame)

    out.release()
    print(f"[DONE] {filename}")


# -------------------------------------------------------------
# VIDEO 2: MEDIUM SEVERITY CITY INTERSECTION COLLISION (T-Bone)
# -------------------------------------------------------------
def generate_video_2_city_medium_severity():
    filename = "02_Medium_Severity_City_Intersection_Collision.mp4"
    path = OUTPUT_DIR / filename
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, FPS, (WIDTH, HEIGHT))

    print(f"[GENERATING] Video 2: {filename}...")
    crash_frame = 70

    for f in range(TOTAL_FRAMES):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # Background city pavements
        frame[:] = (75, 75, 75)
        
        # Horizontal Road
        cv2.rectangle(frame, (0, int(HEIGHT * 0.28)), (WIDTH, int(HEIGHT * 0.72)), (45, 48, 50), -1)
        # Vertical Road (Crossing Intersection)
        cv2.rectangle(frame, (int(WIDTH * 0.38), 0), (int(WIDTH * 0.62), HEIGHT), (45, 48, 50), -1)

        # Zebra pedestrian crossings
        for zy in range(int(HEIGHT * 0.30), int(HEIGHT * 0.70), 18):
            cv2.rectangle(frame, (int(WIDTH * 0.34), zy), (int(WIDTH * 0.37), zy + 10), (220, 220, 220), -1)
            cv2.rectangle(frame, (int(WIDTH * 0.63), zy), (int(WIDTH * 0.66), zy + 10), (220, 220, 220), -1)

        # Car 1 traveling West to East
        # Car 2 traveling North to South
        if f < crash_frame:
            c1_x = (f * 5.5) - 60
            c1_y = int(HEIGHT * 0.48)

            c2_x = int(WIDTH * 0.48)
            c2_y = (f * 4.8) - 60
        else:
            t = f - crash_frame
            c1_x = int(WIDTH * 0.46)
            c1_y = int(HEIGHT * 0.48)

            c2_x = int(WIDTH * 0.48)
            c2_y = int(HEIGHT * 0.44)

            draw_smoke_and_impact(frame, WIDTH * 0.50, HEIGHT * 0.47, intensity=0.8, frame_tick=t)

        draw_sedan(frame, c1_x, c1_y, color=(210, 190, 50), label="CAR A")
        draw_sedan(frame, c2_x, c2_y, color=(50, 130, 220), label="CAR B")

        draw_cctv_hud(frame, "CAM-02 [BELLARY RD SIGNAL]", f, "URBAN JUNCTION")
        out.write(frame)

    out.release()
    print(f"[DONE] {filename}")


# -------------------------------------------------------------
# VIDEO 3: LOW SEVERITY RAINY WEATHER BIKE SKID
# -------------------------------------------------------------
def generate_video_3_rainy_weather_bike_skid():
    filename = "03_Low_Severity_Rainy_Weather_Bike_Skid.mp4"
    path = OUTPUT_DIR / filename
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, FPS, (WIDTH, HEIGHT))

    print(f"[GENERATING] Video 3: {filename}...")
    crash_frame = 75

    for f in range(TOTAL_FRAMES):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # Wet asphalt (darker with blue tint)
        frame[:] = (35, 40, 48)
        
        # Curbs
        cv2.line(frame, (0, int(HEIGHT * 0.25)), (WIDTH, int(HEIGHT * 0.25)), (110, 110, 110), 3)
        cv2.line(frame, (0, int(HEIGHT * 0.75)), (WIDTH, int(HEIGHT * 0.75)), (110, 110, 110), 3)
        
        # Center lane lines
        for x in range(0, WIDTH, 60):
            cv2.line(frame, (x, int(HEIGHT * 0.50)), (x + 35, int(HEIGHT * 0.50)), (0, 190, 220), 2)

        # Motorcycle motion
        is_skid = f >= crash_frame
        if not is_skid:
            bike_x = (f * 6.0) - 40
            bike_y = int(HEIGHT * 0.45)
        else:
            bike_x = int(WIDTH * 0.52)
            bike_y = int(HEIGHT * 0.56)

        draw_motorcycle(frame, bike_x, bike_y, color=(220, 40, 40), skid=is_skid)

        # Draw Rain streaks (diagonal falling raindrops)
        random.seed(f * 17)
        for _ in range(120):
            rx = random.randint(0, WIDTH)
            ry = random.randint(0, HEIGHT)
            length = random.randint(10, 22)
            cv2.line(frame, (rx, ry), (rx - 4, ry + length), (180, 190, 210), 1)

        draw_cctv_hud(frame, "CAM-03 [VENKAYAPALLI MAIN]", f, "ADVERSE WEATHER: RAIN")
        out.write(frame)

    out.release()
    print(f"[DONE] {filename}")


# -------------------------------------------------------------
# VIDEO 4: NIGHT & FOG ADVERSE WEATHER CRASH
# -------------------------------------------------------------
def generate_video_4_night_fog_crash():
    filename = "04_Adverse_Weather_Night_Fog_Car_Crash.mp4"
    path = OUTPUT_DIR / filename
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, FPS, (WIDTH, HEIGHT))

    print(f"[GENERATING] Video 4: {filename}...")
    crash_frame = 70

    for f in range(TOTAL_FRAMES):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # Night dark road background
        frame[:] = (18, 18, 22)

        # Road boundaries
        cv2.line(frame, (0, int(HEIGHT * 0.25)), (WIDTH, int(HEIGHT * 0.25)), (50, 50, 55), 2)
        cv2.line(frame, (0, int(HEIGHT * 0.75)), (WIDTH, int(HEIGHT * 0.75)), (50, 50, 55), 2)

        if f < crash_frame:
            c1_x = (f * 5.0) - 80
            c1_y = int(HEIGHT * 0.45)
            c2_x = WIDTH - (f * 5.0)
            c2_y = int(HEIGHT * 0.48)
        else:
            t = f - crash_frame
            c1_x = int(WIDTH * 0.44)
            c1_y = int(HEIGHT * 0.45)
            c2_x = int(WIDTH * 0.49)
            c2_y = int(HEIGHT * 0.47)

        # Draw Headlight Light Cones onto the asphalt (Night simulation)
        # Car 1 headlights beam forward (right)
        pts1 = np.array([[c1_x + 90, c1_y + 10], [c1_x + 220, c1_y - 20], [c1_x + 220, c1_y + 60], [c1_x + 90, c1_y + 35]], np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts1], (100, 130, 140))
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        draw_sedan(frame, c1_x, c1_y, color=(180, 180, 190), label="CAR 1")
        draw_sedan(frame, c2_x, c2_y, color=(40, 50, 200), label="CAR 2")

        if f >= crash_frame:
            draw_smoke_and_impact(frame, WIDTH * 0.48, HEIGHT * 0.46, intensity=1.0, frame_tick=f - crash_frame)

        # Volumetric Fog Layer (semi-transparent gray veil)
        fog = np.full((HEIGHT, WIDTH, 3), (90, 95, 100), dtype=np.uint8)
        cv2.addWeighted(fog, 0.35, frame, 0.65, 0, frame)

        draw_cctv_hud(frame, "CAM-04 [BYPASS EXPRESSWAY]", f, "NIGHT / DENSE FOG")
        out.write(frame)

    out.release()
    print(f"[DONE] {filename}")


# -------------------------------------------------------------
# VIDEO 5: NORMAL DENSE TRAFFIC (False Alarm Filter Test)
# -------------------------------------------------------------
def generate_video_5_normal_dense_traffic():
    filename = "05_Normal_Dense_Traffic_False_Alarm_Test.mp4"
    path = OUTPUT_DIR / filename
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, FPS, (WIDTH, HEIGHT))

    print(f"[GENERATING] Video 5: {filename}...")

    for f in range(TOTAL_FRAMES):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # Clear asphalt
        frame[:] = (45, 48, 52)

        # Road boundaries
        cv2.line(frame, (0, int(HEIGHT * 0.20)), (WIDTH, int(HEIGHT * 0.20)), (130, 130, 130), 3)
        cv2.line(frame, (0, int(HEIGHT * 0.80)), (WIDTH, int(HEIGHT * 0.80)), (130, 130, 130), 3)

        # 3 Multi-lanes
        for x in range(0, WIDTH, 45):
            cv2.line(frame, (x, int(HEIGHT * 0.40)), (x + 25, int(HEIGHT * 0.40)), (210, 210, 210), 2)
            cv2.line(frame, (x, int(HEIGHT * 0.60)), (x + 25, int(HEIGHT * 0.60)), (210, 210, 210), 2)

        # Car 1 Lane 1 (Fast silver car)
        c1_x = (f * 6.0) % (WIDTH + 140) - 80
        draw_sedan(frame, c1_x, int(HEIGHT * 0.26), color=(200, 200, 210), label="CAR")

        # Heavy Truck Lane 2 (Steady truck)
        trk_x = (f * 3.5) % (WIDTH + 200) - 150
        draw_truck(frame, trk_x, int(HEIGHT * 0.44), color=(60, 140, 70), label="TRUCK")

        # Car 2 Lane 3 (Blue car)
        c2_x = (f * 4.8 + 150) % (WIDTH + 140) - 80
        draw_sedan(frame, c2_x, int(HEIGHT * 0.64), color=(50, 80, 200), label="CAR")

        # Motorcycle weaving lane 1 & 2 (Close overtaking test for false alarm filter)
        bike_x = (f * 7.5 + 80) % (WIDTH + 100) - 60
        bike_y = int(HEIGHT * 0.35 + math.sin(f * 0.08) * 15)
        draw_motorcycle(frame, bike_x, bike_y, color=(230, 150, 30), label="BIKE")

        draw_cctv_hud(frame, "CAM-05 [CITY FLYOVER]", f, "NORMAL TRAFFIC (NO CRASH)")
        out.write(frame)

    out.release()
    print(f"[DONE] {filename}")


# -------------------------------------------------------------
# MAIN RUNNER & SAMPLE REPLICATION
# -------------------------------------------------------------
def build_all_custom_videos():
    print("=" * 70)
    print("GENERATING CUSTOM VIDEO SUITE FOR DEMO & TESTING")
    print(f"Target Output Folder: {OUTPUT_DIR}")
    print("=" * 70)

    generate_video_1_highway_high_severity()
    generate_video_2_city_medium_severity()
    generate_video_3_rainy_weather_bike_skid()
    generate_video_4_night_fog_crash()
    generate_video_5_normal_dense_traffic()

    # Also copy all 5 videos into samples/ directory so the dashboard can access them
    import shutil
    for v_file in OUTPUT_DIR.glob("*.mp4"):
        shutil.copy(v_file, SAMPLES_DIR / v_file.name)
        print(f"[COPIED] {v_file.name} -> samples/{v_file.name}")

    print("=" * 70)
    print("ALL 5 CUSTOM VIDEOS GENERATED AND READY FOR TESTING!")
    print("=" * 70)

if __name__ == '__main__':
    build_all_custom_videos()
