"""
Flask Web Application & API Server
Module 10 in System Architecture: Web Dashboard & Command Center
YOLO-Based Real-Time Accident Detection and Severity Analysis with Automated CCTV Alert System
Department of ECE, GPCET - Batch C13
"""

import os
import time
import csv
import io
from pathlib import Path
from flask import (
    Flask, render_template, Response, request,
    jsonify, send_from_directory, redirect, url_for, make_response
)
from werkzeug.utils import secure_filename

import config
import database.db as db
from core.video_processor import VideoProcessor
from core.alert_manager import AlertManager
from core.location_manager import LocationManager

app = Flask(__name__)
app.config['SECRET_KEY'] = config.SECRET_KEY
app.config['UPLOAD_FOLDER'] = str(config.SAMPLES_DIR)
app.config['MAX_CONTENT_LENGTH'] = 150 * 1024 * 1024  # 150 MB max video upload

# Initialize database
db.init_db()

# Global Video Processor instance
processor = VideoProcessor(camera_id="CAM-01", source=config.DEFAULT_CAMERAS[0]['source'])

def generate_video_stream():
    """Generator function yielding multipart MJPEG frames for video streaming."""
    while True:
        try:
            frame_bytes = processor.get_jpeg_frame()
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            else:
                time.sleep(0.04)
        except Exception as e:
            time.sleep(0.05)


# -------------------- VIEW ROUTES -------------------- #

@app.route('/')
def index():
    """Live Surveillance & Real-Time Detection Dashboard."""
    cameras = db.get_all_cameras()
    stats = db.get_statistics()
    active_alerts = AlertManager.get_active_alerts()
    current_cam = LocationManager.get_camera_info(processor.camera_id)
    return render_template(
        'index.html',
        cameras=cameras,
        current_camera=current_cam,
        stats=stats,
        active_alerts=active_alerts,
        processor=processor
    )

@app.route('/alerts')
def alerts_page():
    """Real-Time Incoming Alerts & Emergency Dispatch Management."""
    filter_status = request.args.get('status', 'ALL')
    filter_severity = request.args.get('severity', 'ALL')
    accidents = db.get_recent_accidents(limit=100, status=filter_status, severity=filter_severity)
    stats = db.get_statistics()
    return render_template(
        'alerts.html',
        accidents=accidents,
        stats=stats,
        filter_status=filter_status,
        filter_severity=filter_severity
    )

@app.route('/history')
def history_page():
    """Accident History & Forensic Evidence Archive."""
    filter_severity = request.args.get('severity', 'ALL')
    filter_cam = request.args.get('camera_id', 'ALL')
    accidents = db.get_recent_accidents(limit=200, severity=filter_severity, camera_id=filter_cam)
    cameras = db.get_all_cameras()
    return render_template(
        'history.html',
        accidents=accidents,
        cameras=cameras,
        filter_severity=filter_severity,
        filter_cam=filter_cam
    )

@app.route('/analytics')
def analytics_page():
    """Statistics, Graphs & Incident Reporting."""
    stats = db.get_statistics()
    return render_template('analytics.html', stats=stats)

@app.route('/cameras')
def cameras_page():
    """CCTV Cameras Configuration & Surveillance Registry."""
    cameras = db.get_all_cameras()
    return render_template('cameras.html', cameras=cameras, active_cam_id=processor.camera_id)

@app.route('/settings')
def settings_page():
    """System Settings (Thresholds, Consecutive Frames, Email alerts)."""
    settings = db.get_all_settings()
    return render_template('settings.html', settings=settings)

@app.route('/project-info')
def project_info_page():
    """Academic Project Details, ECE Dept Credits & Base Paper Reference."""
    return render_template('project_info.html')


# -------------------- VIDEO STREAMING ROUTE -------------------- #

@app.route('/video_feed')
def video_feed():
    """MJPEG Live Video Stream route."""
    return Response(
        generate_video_stream(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# -------------------- STATIC EVIDENCE SERVING -------------------- #

@app.route('/evidence/<folder>/<filename>')
def serve_evidence(folder, filename):
    """Serve captured accident snapshots and recorded video clips."""
    folder_map = {
        'snapshots': config.SNAPSHOTS_DIR,
        'clips': config.CLIPS_DIR
    }
    target_dir = folder_map.get(folder, config.EVIDENCE_DIR)
    return send_from_directory(str(target_dir), filename)


# -------------------- API ENDPOINTS -------------------- #

@app.route('/api/status')
def api_status():
    """Live Telemetry polling endpoint for web dashboard HUD."""
    loc_info = LocationManager.get_camera_info(processor.camera_id)
    stats = db.get_statistics()
    return jsonify({
        "status": processor.current_status,
        "severity": processor.current_severity,
        "fps": processor.fps,
        "camera_id": processor.camera_id,
        "camera_name": loc_info.get('name'),
        "location": loc_info.get('location'),
        "noise_reduction": processor.noise_reduction_enabled,
        "active_alerts_count": stats.get('active_alerts', 0),
        "total_accidents": stats.get('total_accidents', 0),
        "backend": processor.detector.backend,
        "consecutive_count": processor.verifier.consecutive_count,
        "required_frames": processor.verifier.required_frames
    })

@app.route('/api/alerts/active')
def api_active_alerts():
    """Poll recent active unacknowledged alerts for audio siren & toasts."""
    return jsonify(AlertManager.get_active_alerts())

@app.route('/api/alerts/<int:accident_id>/acknowledge', methods=['POST'])
def api_acknowledge_alert(accident_id):
    """Mark accident alert as ACKNOWLEDGED."""
    db.update_accident_status(accident_id, 'ACKNOWLEDGED')
    AlertManager.clear_active_alert(accident_id)
    return jsonify({"success": True, "message": f"Accident #{accident_id} marked as Acknowledged"})

@app.route('/api/alerts/<int:accident_id>/resolve', methods=['POST'])
def api_resolve_alert(accident_id):
    """Mark accident alert as RESOLVED."""
    data = request.get_json(silent=True) or {}
    notes = data.get('notes', 'Resolved by traffic control officer')
    db.update_accident_status(accident_id, 'RESOLVED', notes=notes)
    AlertManager.clear_active_alert(accident_id)
    return jsonify({"success": True, "message": f"Accident #{accident_id} marked as Resolved"})

@app.route('/api/alerts/clear_all', methods=['POST'])
def api_clear_all_alerts():
    """Mark all currently unacknowledged NEW alerts as RESOLVED."""
    cleared = db.clear_all_active_alerts(notes="Cleared all active alerts from dashboard")
    AlertManager.clear_all_alerts()
    return jsonify({"success": True, "cleared": cleared})

@app.route('/api/camera/switch', methods=['POST'])
def api_switch_camera():
    """Switch active camera feed."""
    data = request.get_json() or {}
    cam_id = data.get('camera_id')
    source = data.get('source')
    
    if not source and cam_id:
        cam_info = LocationManager.get_camera_info(cam_id)
        source = cam_info.get('source', '0')
        
    if cam_id:
        processor.change_source(cam_id, source)
        return jsonify({"success": True, "camera_id": cam_id, "source": source})
    return jsonify({"success": False, "error": "Invalid camera data"}), 400

@app.route('/api/preprocessing/toggle_noise', methods=['POST'])
def api_toggle_noise():
    """Toggle OpenCV noise reduction filter."""
    data = request.get_json() or {}
    enabled = data.get('enabled', True)
    processor.toggle_noise_reduction(enabled)
    return jsonify({"success": True, "noise_reduction": processor.noise_reduction_enabled})

@app.route('/api/settings/update', methods=['POST'])
def api_update_settings():
    """Update system thresholds and alert preferences."""
    data = request.get_json() or {}
    for key, val in data.items():
        db.update_setting(key, str(val))
        
    # Update active processor verifier if consecutive frames updated
    if 'consecutive_frames' in data:
        try:
            req_frames = int(data['consecutive_frames'])
            processor.verifier.required_frames = req_frames
        except ValueError:
            pass
            
    if 'confidence_threshold' in data:
        try:
            conf_val = float(data['confidence_threshold'])
            processor.detector.conf_thresh = conf_val
        except ValueError:
            pass

    return jsonify({"success": True, "message": "Settings updated successfully"})

@app.route('/api/cameras/add', methods=['POST'])
def api_add_camera():
    """Add new CCTV camera stream."""
    data = request.form if request.form else request.get_json() or {}
    cam_id = data.get('camera_id', '').strip()
    name = data.get('name', '').strip()
    location = data.get('location', '').strip()
    source = data.get('source', '').strip()
    fps = int(data.get('fps', 30))

    if not cam_id or not name or not location:
        return jsonify({"success": False, "error": "Missing required fields"}), 400

    db.add_camera(cam_id, name, location, source, fps)
    return redirect(url_for('cameras_page'))

@app.route('/api/cameras/<camera_id>/delete', methods=['POST'])
def api_delete_camera(camera_id):
    """Delete CCTV camera stream."""
    db.delete_camera(camera_id)
    return redirect(url_for('cameras_page'))

@app.route('/api/upload_video', methods=['POST'])
def api_upload_video():
    """Upload custom video for real-time accident detection testing."""
    if 'video_file' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400
    file = request.files['video_file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected"}), 400

    filename = secure_filename(file.filename)
    save_path = config.SAMPLES_DIR / filename
    file.save(str(save_path))

    # Switch active processor to uploaded video
    cam_id = request.form.get('camera_id', 'CAM-UPLOAD')
    processor.change_source(cam_id, str(save_path))
    return redirect(url_for('index'))

@app.route('/api/simulate_accident', methods=['POST'])
def api_simulate_accident():
    """
    Manual simulation trigger for testing live alert notifications,
    evidence snapshot capture, database logging, and sound alarms.
    """
    loc_info = LocationManager.get_camera_info(processor.camera_id)
    severity_options = ['LOW', 'MEDIUM', 'HIGH']
    req_sev = request.args.get('severity', 'HIGH').upper()
    if req_sev not in severity_options:
        req_sev = 'HIGH'

    # Generate synthetic accident frame for evidence
    frame = processor._generate_synthetic_traffic_frame()
    # Draw simulated accident collision
    h, w = frame.shape[:2]
    import cv2
    if cv2 is not None:
        cv2.rectangle(frame, (int(w*0.4), int(h*0.4)), (int(w*0.65), int(h*0.65)), (0, 0, 255), 3)

    incident_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera_id": processor.camera_id,
        "camera_name": loc_info['name'],
        "location": loc_info['location'],
        "severity": req_sev,
        "confidence": 0.94,
        "vehicles_involved": 3 if req_sev == 'HIGH' else (2 if req_sev == 'MEDIUM' else 1),
        "vehicle_types": ['truck', 'car'] if req_sev == 'HIGH' else ['car'],
        "collision_area_ratio": 0.14 if req_sev == 'HIGH' else 0.05,
        "duration_seconds": 6.5,
        "status": "NEW",
        "notes": "Simulated accident test triggered via control panel"
    }

    # Evidence capture
    from core.evidence_capture import EvidenceCapture
    snap_path = EvidenceCapture.capture_snapshot(frame, incident_data)
    incident_data['snapshot_path'] = snap_path
    incident_data['clip_path'] = ""

    # Log to SQLite
    acc_id = db.log_accident(incident_data)
    incident_data['id'] = acc_id

    # Dispatch Alert
    AlertManager.dispatch_alert(incident_data)

    return jsonify({"success": True, "incident": incident_data})

@app.route('/api/export_history_csv')
def export_history_csv():
    """Export accident records as downloadable CSV file."""
    accidents = db.get_recent_accidents(limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Incident ID", "Timestamp", "Camera ID", "Camera Name",
        "Location", "Severity", "Confidence", "Vehicles Count",
        "Vehicle Types", "Status", "Notes"
    ])
    for a in accidents:
        writer.writerow([
            a['id'], a['timestamp'], a['camera_id'], a['camera_name'],
            a['location'], a['severity'], a['confidence'], a['vehicles_involved'],
            a['vehicle_types'], a['status'], a.get('notes', '')
        ])

    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = f"attachment; filename=gpcet_c13_accident_report_{time.strftime('%Y%m%d')}.csv"
    response.headers["Content-type"] = "text/csv"
    return response

if __name__ == '__main__':
    # Reloaded with upgraded multi-cue real-world accident detection engine
    print(f"================================================================")
    print(f"  GPCET - DEPARTMENT OF ELECTRONICS & COMMUNICATION ENGINEERING")
    print(f"  PROJECT BATCH C13: YOLO-Based Real-Time Accident Detection")
    print(f"  and Severity Analysis with Automated CCTV Alert System")
    print(f"================================================================")
    print(f"  Starting server on http://localhost:{config.SERVER_PORT}")
    app.run(host=config.SERVER_HOST, port=config.SERVER_PORT, debug=config.DEBUG_MODE, threaded=True)
