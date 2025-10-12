import os
import sqlite3
import threading
import logging
import base64
import json
from io import BytesIO
from datetime import datetime, timedelta

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# Optional / best-effort imports
try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

try:
    import pywhatkit
except Exception:  # pragma: no cover
    pywhatkit = None

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DB_FILE = "university_personnel.db"
DATASET_DIR = "face_dataset"
TRAINER_FILE = "face_trainer.yml"
HAAR_CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
ENROLL_FACE_SAMPLES = 20
SESSION_DURATION_MINUTES_DEFAULT = 60  # One hour
RECOGNITION_CONFIDENCE_THRESHOLD = 80

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Flask app
app = Flask(__name__, template_folder='.')
CORS(app)
app.secret_key = 'face-attendance-system-secret-key-2024'

# Global state
_db_conn = None
_face_detector = None
_recognizer = None

# Attendance session
attendance_session_active = False
attendance_session_end_time = None
attendance_timer_lock = threading.Lock()
attendance_timer_thread = None

# Location tracking session
location_session_active = False
location_session_end_time = None
location_session_id = None
location_session_host_label = None
location_session_host_phone = None
location_timer_lock = threading.Lock()
location_timer_thread = None

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def utcnow_str() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def parse_json(required_fields=None):
    """Robust JSON parsing that tolerates non-JSON Content-Type and form fallbacks.

    Returns (data: dict, error: str | None)
    """
    data = None
    # Primary: proper JSON content type
    if request.is_json:
        data = request.get_json(silent=True)

    # Secondary: raw body parse
    if data is None and request.data:
        try:
            data = json.loads(request.data.decode('utf-8'))
        except Exception:
            data = None

    # Tertiary: form field named 'json'
    if data is None and request.form.get('json'):
        try:
            data = json.loads(request.form.get('json', ''))
        except Exception:
            data = None

    if data is None:
        data = {}

    if required_fields:
        missing = [f for f in required_fields if f not in data or data[f] in (None, '', [])]
        if missing:
            return None, f"Missing required fields: {', '.join(missing)}"

    return data, None


def ensure_dirs():
    os.makedirs(DATASET_DIR, exist_ok=True)


def init_db():
    global _db_conn
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

    # Core tables
    cursor.execute(
        '''
        CREATE TABLE IF NOT EXISTS persons (
            sno INTEGER PRIMARY KEY AUTOINCREMENT,
            unique_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('student','lecturer')),
            bus_stop TEXT NOT NULL,
            payment TEXT NOT NULL CHECK(payment IN ('yes','no'))
        )
        '''
    )
    cursor.execute(
        '''
        CREATE TABLE IF NOT EXISTS student_details (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sno INTEGER NOT NULL,
            branch TEXT,
            year INTEGER,
            course TEXT,
            FOREIGN KEY (sno) REFERENCES persons (sno) ON DELETE CASCADE
        )
        '''
    )
    cursor.execute(
        '''
        CREATE TABLE IF NOT EXISTS lecturer_details (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sno INTEGER NOT NULL,
            department TEXT,
            designation TEXT,
            teaching_grade TEXT,
            FOREIGN KEY (sno) REFERENCES persons (sno) ON DELETE CASCADE
        )
        '''
    )
    cursor.execute(
        '''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_sno INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (person_sno) REFERENCES persons (sno) ON DELETE CASCADE
        )
        '''
    )

    # Location tracking tables
    cursor.execute(
        '''
        CREATE TABLE IF NOT EXISTS phone_tracking_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            host_label TEXT,
            host_phone TEXT,
            started_at TEXT NOT NULL,
            expected_end_at TEXT NOT NULL,
            ended_at TEXT,
            active INTEGER NOT NULL DEFAULT 1
        )
        '''
    )

    cursor.execute(
        '''
        CREATE TABLE IF NOT EXISTS phone_location_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            recorded_at TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            accuracy REAL,
            source TEXT,
            raw_payload TEXT,
            FOREIGN KEY (session_id) REFERENCES phone_tracking_sessions (id) ON DELETE CASCADE
        )
        '''
    )

    conn.commit()
    _db_conn = conn
    logging.info("Database initialized.")


def try_get_opencv_face_detector():
    if cv2 is None:
        logging.warning("OpenCV not available. Face detection disabled.")
        return None

    # Prefer builtin data path when present
    cascade_path = None
    try:
        from cv2 import data as cv2_data  # type: ignore
        maybe_path = os.path.join(cv2_data.haarcascades, HAAR_CASCADE_FILENAME)
        if os.path.exists(maybe_path):
            cascade_path = maybe_path
    except Exception:
        cascade_path = None

    if cascade_path and os.path.exists(cascade_path):
        detector = cv2.CascadeClassifier(cascade_path)
        return detector if not detector.empty() else None

    # Fallback: current directory file
    if os.path.exists(HAAR_CASCADE_FILENAME):
        detector = cv2.CascadeClassifier(HAAR_CASCADE_FILENAME)
        return detector if not detector.empty() else None

    # Last resort: download if requests is available
    if requests is not None:
        try:
            url = (
                "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
                + HAAR_CASCADE_FILENAME
            )
            logging.info("Downloading Haar cascade model…")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            with open(HAAR_CASCADE_FILENAME, 'wb') as f:
                f.write(resp.content)
            detector = cv2.CascadeClassifier(HAAR_CASCADE_FILENAME)
            return detector if not detector.empty() else None
        except Exception as e:
            logging.error("Failed to fetch Haar cascade: %s", e)
            return None

    logging.warning("requests not available and no local Haar cascade. Detector disabled.")
    return None


def load_recognizer():
    global _recognizer
    if cv2 is None or not hasattr(cv2, 'face'):
        logging.warning("cv2.face not available. Recognition disabled. Install opencv-contrib-python.")
        _recognizer = None
        return
    if os.path.exists(TRAINER_FILE):
        try:
            rec = cv2.face.LBPHFaceRecognizer_create()
            rec.read(TRAINER_FILE)
            _recognizer = rec
            logging.info("Face recognition model loaded.")
        except Exception as e:
            logging.error("Failed to load recognizer: %s", e)
            _recognizer = None
    else:
        _recognizer = None
        logging.info("Trainer file not found; enroll users first.")


def train_model_background():
    if cv2 is None or not hasattr(cv2, 'face'):
        logging.warning("cv2.face not available. Skipping training.")
        return False

    try:
        faces, ids = [], []
        if not os.path.isdir(DATASET_DIR):
            logging.warning("Dataset directory missing; skipping training.")
            if os.path.exists(TRAINER_FILE):
                try:
                    os.remove(TRAINER_FILE)
                except Exception:
                    pass
            return False

        for sno_folder in os.listdir(DATASET_DIR):
            user_path = os.path.join(DATASET_DIR, sno_folder)
            if not os.path.isdir(user_path):
                continue
            try:
                user_sno = int(sno_folder)
            except Exception:
                logging.warning("Skipping non-integer dataset folder: %s", sno_folder)
                continue

            for image_name in os.listdir(user_path):
                image_path = os.path.join(user_path, image_name)
                try:
                    img = Image.open(image_path).convert('L')
                    faces.append(np.array(img))
                    ids.append(user_sno)
                except Exception:
                    continue

        if not faces:
            logging.warning("No faces found; training skipped.")
            return False

        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.train(faces, np.array(ids))
        rec.write(TRAINER_FILE)
        logging.info("Model trained on %d unique users.", len(set(ids)))
        load_recognizer()
        return True
    except Exception as e:
        logging.error("Training error: %s", e, exc_info=True)
        return False


# -----------------------------------------------------------------------------
# Attendance session helpers
# -----------------------------------------------------------------------------

def attendance_end_callback():
    global attendance_session_active, attendance_session_end_time, attendance_timer_thread
    with attendance_timer_lock:
        attendance_session_active = False
        attendance_session_end_time = None
        attendance_timer_thread = None
        logging.info("Attendance session auto-ended.")


# -----------------------------------------------------------------------------
# Location session helpers
# -----------------------------------------------------------------------------

def location_end_callback():
    global location_session_active, location_session_end_time, location_session_id, location_timer_thread
    with location_timer_lock:
        # Mark DB row as ended
        try:
            cursor = _db_conn.cursor()
            if location_session_id:
                cursor.execute(
                    "UPDATE phone_tracking_sessions SET active=0, ended_at=? WHERE id=?",
                    (utcnow_str(), location_session_id),
                )
                _db_conn.commit()
        except Exception as e:
            logging.error("Failed to finalize location session: %s", e)

        location_session_active = False
        location_session_end_time = None
        location_session_id = None
        location_timer_thread = None
        logging.info("Location session auto-ended.")


# -----------------------------------------------------------------------------
# Dashboard helpers
# -----------------------------------------------------------------------------

def get_dashboard_stats_data():
    try:
        cursor = _db_conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM persons")
        total_enrolled = cursor.fetchone()[0]

        today = datetime.utcnow().strftime("%Y-%m-%d")
        cursor.execute(
            "SELECT COUNT(DISTINCT person_sno) FROM attendance WHERE date(timestamp) = ?",
            (today,),
        )
        today_attendance = cursor.fetchone()[0]

        return {
            'total_enrolled': total_enrolled,
            'today_attendance': today_attendance,
            'attendance_session_active': attendance_session_active,
            'location_session_active': location_session_active,
        }
    except Exception as e:
        logging.error("Dashboard stats error: %s", e)
        return {}


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------

@app.route('/')
def index():
    index_path = os.path.join(app.template_folder or '.', 'index.html')
    if os.path.exists(index_path):
        return render_template('index.html')
    return jsonify({'status': 'ok', 'service': 'Face Attendance System Backend'})


@app.route('/api/enroll', methods=['POST'])
def enroll_person():
    person_sno = -1
    user_dir = None

    data, err = parse_json()
    if err:
        return jsonify({'error': err}), 400
    if not data:
        return jsonify({'error': 'No JSON payload provided.'}), 400

    logging.info("[API /enroll] Payload keys: %s", list(data.keys()))

    required_fields = ['name', 'unique_id', 'role', 'bus_stop', 'payment']
    missing = [f for f in required_fields if f not in data or not data[f]]
    if missing:
        return jsonify({'error': f"Missing or empty fields: {', '.join(missing)}"}), 400

    images = data.get('images') or []
    if not isinstance(images, list) or not images:
        return jsonify({'error': 'No face images provided.'}), 400

    try:
        cursor = _db_conn.cursor()
        cursor.execute("SELECT sno FROM persons WHERE unique_id = ?", (data['unique_id'],))
        if cursor.fetchone():
            return jsonify({'error': f"ID '{data['unique_id']}' already exists."}), 409

        cursor.execute(
            "INSERT INTO persons (unique_id, name, role, bus_stop, payment) VALUES (?, ?, ?, ?, ?)",
            (data['unique_id'], data['name'], data['role'], data['bus_stop'], data['payment'])
        )
        person_sno = cursor.lastrowid

        if data['role'] == 'student':
            cursor.execute(
                "INSERT INTO student_details (sno, branch, year, course) VALUES (?, ?, ?, ?)",
                (person_sno, data.get('branch'), data.get('year'), data.get('course'))
            )
        else:
            cursor.execute(
                "INSERT INTO lecturer_details (sno, department, designation, teaching_grade) VALUES (?, ?, ?, ?)",
                (person_sno, data.get('department'), data.get('designation'), data.get('teaching_grade'))
            )

        user_dir = os.path.join(DATASET_DIR, str(person_sno))
        os.makedirs(user_dir, exist_ok=True)

        def decode_base64_image(s: str) -> bytes:
            if s.startswith('data:image'):
                try:
                    s = s.split(',', 1)[1]
                except Exception:
                    pass
            return base64.b64decode(s)

        saved = 0
        for i, img_data in enumerate(images):
            try:
                img_bytes = decode_base64_image(img_data)
                img = Image.open(BytesIO(img_bytes)).convert('L')
                img.save(os.path.join(user_dir, f"{i+1}.jpg"), "JPEG")
                saved += 1
            except Exception as e:
                logging.error("Failed saving image %d for sno %s: %s", i + 1, person_sno, e)
                continue

        if saved == 0:
            _db_conn.rollback()
            return jsonify({'error': 'All provided images failed to decode/save.'}), 400

        _db_conn.commit()
        logging.info("Enrolled %s (SNo %s) with %d images.", data['name'], person_sno, saved)

        # Train model asynchronously
        threading.Thread(target=train_model_background, daemon=True).start()

        return jsonify({'message': f"{data['role'].title()} '{data['name']}' enrolled. Model retraining started.", 'person_sno': person_sno}), 201
    except sqlite3.Error as db_error:
        _db_conn.rollback()
        logging.error("[API /enroll] DB error: %s", db_error)
        return jsonify({'error': 'Database error during enrollment.'}), 500
    except Exception as e:
        _db_conn.rollback()
        logging.error("[API /enroll] Error: %s", e, exc_info=True)
        # Best-effort cleanup
        try:
            if person_sno != -1 and user_dir and os.path.isdir(user_dir):
                for f in os.listdir(user_dir):
                    try:
                        os.remove(os.path.join(user_dir, f))
                    except Exception:
                        pass
                try:
                    os.rmdir(user_dir)
                except Exception:
                    pass
        except Exception:
            pass
        return jsonify({'error': 'Unexpected error during enrollment.'}), 500


@app.route('/api/session/start', methods=['POST'])
def start_attendance_session():
    global attendance_session_active, attendance_session_end_time, attendance_timer_thread

    data, _ = parse_json()
    duration_minutes = int(data.get('duration_minutes') or SESSION_DURATION_MINUTES_DEFAULT)
    if duration_minutes <= 0:
        duration_minutes = SESSION_DURATION_MINUTES_DEFAULT

    with attendance_timer_lock:
        if not attendance_session_active:
            attendance_session_active = True
            attendance_session_end_time = datetime.utcnow() + timedelta(minutes=duration_minutes)
            # Stop existing timer if any
            if attendance_timer_thread and attendance_timer_thread.is_alive():
                try:
                    attendance_timer_thread.cancel()
                except Exception:
                    pass
            attendance_timer_thread = threading.Timer(duration_minutes * 60, attendance_end_callback)
            attendance_timer_thread.daemon = True
            attendance_timer_thread.start()

            logging.info("Attendance session started for %d minutes.", duration_minutes)
            return jsonify({'message': f'Session started for {duration_minutes} minutes.', 'end_time': attendance_session_end_time.isoformat()})
        else:
            return jsonify({'message': 'Session already active.', 'end_time': attendance_session_end_time.isoformat()}), 200


@app.route('/api/session/stop', methods=['POST'])
def stop_attendance_session():
    global attendance_session_active, attendance_session_end_time, attendance_timer_thread

    with attendance_timer_lock:
        if attendance_session_active:
            if attendance_timer_thread and attendance_timer_thread.is_alive():
                try:
                    attendance_timer_thread.cancel()
                except Exception:
                    pass
            attendance_session_active = False
            attendance_session_end_time = None
            attendance_timer_thread = None
            logging.info("Attendance session stopped manually.")
            return jsonify({'message': 'Session stopped successfully.'})
        return jsonify({'message': 'No active session to stop.'}), 200


@app.route('/api/session/status', methods=['GET'])
def attendance_session_status():
    with attendance_timer_lock:
        if attendance_session_active and attendance_session_end_time:
            time_remaining = max(0, int((attendance_session_end_time - datetime.utcnow()).total_seconds()))
            return jsonify({'active': True, 'time_remaining': time_remaining, 'end_time': attendance_session_end_time.isoformat()})
        return jsonify({'active': False, 'time_remaining': 0})


@app.route('/api/mark_attendance', methods=['POST'])
def mark_attendance():
    if not attendance_session_active:
        return jsonify({'error': 'No active attendance session. Please wait for the host.'}), 403

    if _recognizer is None or _face_detector is None:
        return jsonify({'error': 'Face recognition is not available on the server.'}), 503

    data, err = parse_json(required_fields=['image'])
    if err:
        return jsonify({'error': err}), 400

    try:
        # Decode possible data URL
        image_b64 = data['image']
        if image_b64.startswith('data:image'):
            image_b64 = image_b64.split(',', 1)[1]
        img_bytes = base64.b64decode(image_b64)
        frame = np.array(Image.open(BytesIO(img_bytes)).convert('RGB'))

        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = _face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return jsonify({'error': 'No face detected. Ensure proper lighting and framing.'}), 400

        x, y, w, h = faces[0]
        face_roi = gray[y:y + h, x:x + w]
        person_sno, confidence = _recognizer.predict(face_roi)
        logging.info("Recognition SNo=%s confidence=%.2f", person_sno, confidence)

        if confidence < RECOGNITION_CONFIDENCE_THRESHOLD:
            cursor = _db_conn.cursor()
            cursor.execute("SELECT name, unique_id FROM persons WHERE sno = ?", (person_sno,))
            row = cursor.fetchone()
            if row:
                name, unique_id = row['name'], row['unique_id']
                today_str = datetime.utcnow().strftime("%Y-%m-%d")
                cursor.execute(
                    "SELECT id FROM attendance WHERE person_sno = ? AND date(timestamp) = ?",
                    (person_sno, today_str),
                )
                if cursor.fetchone():
                    return jsonify({'message': f'Welcome back, {name}! Attendance already marked for today.'})

                timestamp = utcnow_str()
                cursor.execute(
                    "INSERT INTO attendance (person_sno, timestamp) VALUES (?, ?)",
                    (person_sno, timestamp),
                )
                _db_conn.commit()
                return jsonify({'message': f'Welcome, {name}! Attendance marked successfully.'})

        return jsonify({'error': 'Face not recognized. Please try again or contact an administrator.'}), 404
    except Exception as e:
        logging.error("[API /mark_attendance] Error: %s", e, exc_info=True)
        return jsonify({'error': 'Unexpected error while marking attendance.'}), 500


# ----------------------------- Location Tracking -----------------------------

@app.route('/api/location/session/start', methods=['POST'])
def start_location_session():
    global location_session_active, location_session_end_time, location_session_id, location_session_host_label, location_session_host_phone, location_timer_thread

    data, _ = parse_json()
    duration_minutes = int(data.get('duration_minutes') or SESSION_DURATION_MINUTES_DEFAULT)
    host_label = (data.get('host_label') or '').strip() or None
    host_phone = (data.get('host_phone') or '').strip() or None

    if duration_minutes <= 0:
        duration_minutes = SESSION_DURATION_MINUTES_DEFAULT

    with location_timer_lock:
        # Close any existing active session
        if location_session_active:
            if location_timer_thread and location_timer_thread.is_alive():
                try:
                    location_timer_thread.cancel()
                except Exception:
                    pass
            # Finalize in DB
            try:
                cursor = _db_conn.cursor()
                if location_session_id:
                    cursor.execute(
                        "UPDATE phone_tracking_sessions SET active=0, ended_at=? WHERE id=?",
                        (utcnow_str(), location_session_id),
                    )
                    _db_conn.commit()
            except Exception:
                pass

        # Create new session in DB
        started_at = utcnow_str()
        expected_end = (datetime.utcnow() + timedelta(minutes=duration_minutes)).strftime("%Y-%m-%d %H:%M:%S")
        cursor = _db_conn.cursor()
        cursor.execute(
            "INSERT INTO phone_tracking_sessions (host_label, host_phone, started_at, expected_end_at, active) VALUES (?, ?, ?, ?, 1)",
            (host_label, host_phone, started_at, expected_end),
        )
        location_session_id = cursor.lastrowid
        _db_conn.commit()

        location_session_active = True
        location_session_end_time = datetime.utcnow() + timedelta(minutes=duration_minutes)
        location_session_host_label = host_label
        location_session_host_phone = host_phone

        location_timer_thread = threading.Timer(duration_minutes * 60, location_end_callback)
        location_timer_thread.daemon = True
        location_timer_thread.start()

        logging.info("Location session started for %d minutes (id=%s).", duration_minutes, location_session_id)
        return jsonify({
            'message': f'Location session started for {duration_minutes} minutes.',
            'session_id': location_session_id,
            'end_time': location_session_end_time.isoformat(),
            'host_phone': host_phone,
            'host_label': host_label,
        })


@app.route('/api/location/session/stop', methods=['POST'])
def stop_location_session():
    global location_session_active, location_session_end_time, location_session_id, location_timer_thread

    with location_timer_lock:
        if location_session_active:
            if location_timer_thread and location_timer_thread.is_alive():
                try:
                    location_timer_thread.cancel()
                except Exception:
                    pass
            try:
                cursor = _db_conn.cursor()
                if location_session_id:
                    cursor.execute(
                        "UPDATE phone_tracking_sessions SET active=0, ended_at=? WHERE id=?",
                        (utcnow_str(), location_session_id),
                    )
                    _db_conn.commit()
            except Exception as e:
                logging.error("Error finalizing session: %s", e)

            location_session_active = False
            location_session_end_time = None
            location_session_id = None
            location_timer_thread = None
            return jsonify({'message': 'Location session stopped.'})
        return jsonify({'message': 'No active location session to stop.'}), 200


@app.route('/api/location/session/status', methods=['GET'])
def location_session_status():
    with location_timer_lock:
        if location_session_active and location_session_end_time:
            time_remaining = max(0, int((location_session_end_time - datetime.utcnow()).total_seconds()))
            return jsonify({
                'active': True,
                'time_remaining': time_remaining,
                'end_time': location_session_end_time.isoformat(),
                'session_id': location_session_id,
                'host_phone': location_session_host_phone,
                'host_label': location_session_host_label,
            })
        return jsonify({'active': False, 'time_remaining': 0})


@app.route('/api/location/update', methods=['POST'])
def location_update():
    if not location_session_active or not location_session_id:
        return jsonify({'error': 'No active location session.'}), 403

    data, err = parse_json()
    if err:
        return jsonify({'error': err}), 400

    # Accept multiple field names for convenience
    lat = data.get('lat') if data.get('lat') is not None else data.get('latitude')
    lng = data.get('lng') if data.get('lng') is not None else data.get('longitude')
    acc = data.get('accuracy')
    source = data.get('source')
    recorded_at = data.get('timestamp') or utcnow_str()

    try:
        lat = float(lat)
        lng = float(lng)
    except Exception:
        return jsonify({'error': 'latitude/longitude must be numeric.'}), 400

    try:
        cursor = _db_conn.cursor()
        cursor.execute(
            "INSERT INTO phone_location_points (session_id, recorded_at, latitude, longitude, accuracy, source, raw_payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                location_session_id,
                recorded_at,
                lat,
                lng,
                float(acc) if acc is not None else None,
                source,
                json.dumps(data)[:2000],  # avoid bloating DB
            ),
        )
        _db_conn.commit()
        return jsonify({'message': 'Location recorded.'})
    except Exception as e:
        logging.error("Failed to insert location: %s", e)
        return jsonify({'error': 'Failed to record location.'}), 500


@app.route('/api/location/latest', methods=['GET'])
def location_latest():
    if not location_session_active or not location_session_id:
        return jsonify({'error': 'No active location session.'}), 403

    try:
        cursor = _db_conn.cursor()
        cursor.execute(
            "SELECT * FROM phone_location_points WHERE session_id=? ORDER BY recorded_at DESC, id DESC LIMIT 1",
            (location_session_id,),
        )
        row = cursor.fetchone()
        if not row:
            return jsonify({'message': 'No location points yet.'}), 200
        return jsonify(dict(row))
    except Exception as e:
        logging.error("Failed to fetch latest location: %s", e)
        return jsonify({'error': 'Failed to fetch latest location.'}), 500


@app.route('/api/attendance/records', methods=['GET'])
def get_attendance_records():
    try:
        cursor = _db_conn.cursor()
        cursor.execute(
            """
            SELECT p.unique_id, p.name, p.role, a.timestamp
            FROM attendance a
            JOIN persons p ON a.person_sno = p.sno
            ORDER BY a.timestamp DESC
            """
        )
        records = [dict(row) for row in cursor.fetchall()]
        return jsonify(records)
    except Exception as e:
        logging.error("[API /attendance/records] Error: %s", e)
        return jsonify({'error': 'Failed to retrieve attendance records.'}), 500


@app.route('/api/personnel', methods=['GET'])
def get_personnel():
    try:
        cursor = _db_conn.cursor()
        cursor.execute(
            """
            SELECT p.*, s.branch, s.year, s.course
            FROM persons p
            LEFT JOIN student_details s ON p.sno = s.sno
            WHERE p.role = 'student'
            ORDER BY p.name
            """
        )
        students = [dict(row) for row in cursor.fetchall()]

        cursor.execute(
            """
            SELECT p.*, l.department, l.designation, l.teaching_grade
            FROM persons p
            LEFT JOIN lecturer_details l ON p.sno = l.sno
            WHERE p.role = 'lecturer'
            ORDER BY p.name
            """
        )
        lecturers = [dict(row) for row in cursor.fetchall()]

        return jsonify({'students': students, 'lecturers': lecturers})
    except Exception as e:
        logging.error("[API /personnel] Error: %s", e)
        return jsonify({'error': 'Failed to retrieve personnel list.'}), 500


@app.route('/api/dashboard/stats', methods=['GET'])
def api_get_dashboard_stats():
    try:
        stats = get_dashboard_stats_data()
        return jsonify(stats)
    except Exception as e:
        logging.error("[API /dashboard/stats] Error: %s", e)
        return jsonify({'error': 'Failed to retrieve dashboard stats.'}), 500


@app.route('/api/send_whatsapp', methods=['POST'])
def send_whatsapp():
    if not pywhatkit:
        return jsonify({'error': 'WhatsApp library is not available on the server.'}), 501

    data, err = parse_json(required_fields=['unique_id', 'phone'])
    if err:
        return jsonify({'error': err}), 400

    try:
        cursor = _db_conn.cursor()
        cursor.execute(
            """
            SELECT p.*, s.course, s.year, s.branch, l.department, l.designation
            FROM persons p
            LEFT JOIN student_details s ON p.sno = s.sno
            LEFT JOIN lecturer_details l ON p.sno = l.sno
            WHERE p.unique_id = ?
            """,
            (data['unique_id'],),
        )
        person = cursor.fetchone()
        if not person:
            return jsonify({'error': f"No person found with ID '{data['unique_id']}'."}), 404

        if person['role'] == 'student':
            message = (
                f"--- Student Details ---\n"
                f"Name: {person['name']}\n"
                f"Roll No: {person['unique_id']}\n"
                f"Course: {person['course'] or 'N/A'} - Year {person['year'] or 'N/A'}\n"
                f"Branch: {person['branch'] or 'N/A'}\n"
                f"Bus Stop: {person['bus_stop']}\n"
                f"Fee Payment: {person['payment'].title()}"
            )
        else:
            message = (
                f"--- Lecturer Details ---\n"
                f"Name: {person['name']}\n"
                f"Employee ID: {person['unique_id']}\n"
                f"Department: {person['department'] or 'N/A'}\n"
                f"Designation: {person['designation'] or 'N/A'}\n"
                f"Bus Stop: {person['bus_stop']}\n"
                f"Fee Payment: {person['payment'].title()}"
            )

        # Note: pywhatkit opens a browser/tab and may not work on headless servers.
        pywhatkit.sendwhatmsg_instantly(data['phone'], message, wait_time=15, tab_close=True)
        return jsonify({'message': 'WhatsApp message sent successfully!'})
    except Exception as e:
        logging.error("[API /send_whatsapp] Error: %s", e)
        return jsonify({'error': 'Could not send WhatsApp message.'}), 500


@app.route('/api/sql', methods=['POST'])
def execute_sql():
    data, err = parse_json(required_fields=['command'])
    if err:
        return jsonify({'type': 'error', 'error': err}), 400

    command = (data.get('command') or '').strip()
    if not command:
        return jsonify({'type': 'error', 'error': 'SQL command cannot be empty.'}), 400

    # Basic guard against multiple statements (extremely naive; for demo only)
    if ';' in command.strip().rstrip(';'):
        return jsonify({'type': 'error', 'error': 'Multiple SQL statements are not allowed.'}), 400

    try:
        logging.info("Executing SQL: %s", command)
        cursor = _db_conn.cursor()
        cursor.execute(command)
        if command.lower().startswith('select'):
            rows = cursor.fetchall()
            result = [dict(r) for r in rows]
            return jsonify({'type': 'data', 'result': result})
        else:
            _db_conn.commit()
            return jsonify({'type': 'message', 'message': f'Command executed successfully. {cursor.rowcount} rows affected.'})
    except sqlite3.Error as e:
        _db_conn.rollback()
        logging.error("/api/sql SQLite error: %s", e)
        return jsonify({'type': 'error', 'error': f'SQL Error: {str(e)}'}), 400
    except Exception as e:
        logging.error("/api/sql error: %s", e)
        return jsonify({'type': 'error', 'error': f'Unexpected error: {str(e)}'}), 500


# -----------------------------------------------------------------------------
# App startup
# -----------------------------------------------------------------------------

def startup():
    global _db_conn, _face_detector
    ensure_dirs()
    init_db()
    _face_detector = try_get_opencv_face_detector()
    load_recognizer()


if __name__ == '__main__':
    try:
        startup()
        logging.info("=" * 60)
        logging.info("Face Recognition Attendance System Started")
        logging.info("Open your browser: http://127.0.0.1:5000")
        logging.info("=" * 60)
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    except Exception as e:
        logging.critical("Failed to start the application: %s", e, exc_info=True)
    finally:
        try:
            if _db_conn:
                _db_conn.close()
                logging.info("Database connection closed.")
        except Exception:
            pass
