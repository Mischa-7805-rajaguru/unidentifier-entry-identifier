"""
Unauthorized Entry Identifier
==============================
Real-time webcam security system using OpenCV face detection + LBPH recognition.
No dlib or face_recognition required — works with standard OpenCV.

Requirements:
    pip install opencv-python numpy pillow

Usage:
    # Register an authorized person (takes 30 photos via webcam)
    python unauthorized_entry.py --register --name "John"

    # Register from an existing image file
    python unauthorized_entry.py --register --name "John" --image john.jpg

    # Start live monitoring
    python unauthorized_entry.py --monitor

    # List all registered people
    python unauthorized_entry.py --list

    # Remove a person
    python unauthorized_entry.py --remove --name "John"

    # Adjust sensitivity (higher = stricter, lower = more lenient)
    python unauthorized_entry.py --monitor --threshold 80

    # Use a specific camera index (0=default, 1=external)
    python unauthorized_entry.py --monitor --camera 1
"""

import os
import sys
import cv2
import json
import time
import argparse
import logging
import threading
from pathlib import Path
from datetime import datetime

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("[ERROR] Pillow not found. Run: pip install pillow")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
# CONFIG & PATHS
# ─────────────────────────────────────────────────────────────

BASE_DIR      = Path("security_system")
FACES_DIR     = BASE_DIR / "registered_faces"
MODEL_PATH    = BASE_DIR / "face_model.xml"
LABELS_PATH   = BASE_DIR / "labels.json"
LOG_PATH      = BASE_DIR / "access_log.json"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"

for d in [BASE_DIR, FACES_DIR, SNAPSHOTS_DIR]:
    d.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(BASE_DIR / "system.log"),
    ],
)
log = logging.getLogger("security")

# OpenCV Haar cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    log.error("Failed to load Haar cascade. Check your OpenCV installation.")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
# FACE DATABASE  (LBPH recognizer)
# ─────────────────────────────────────────────────────────────

class FaceDatabase:
    """
    Stores face images on disk and trains an LBPH recognizer.
    label_map: {int_label: name}
    """

    def __init__(self):
        self.label_map: dict[int, str] = {}
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self._load_labels()
        self._train_if_needed()

    # ── persistence ──────────────────────────────────────────

    def _load_labels(self):
        if LABELS_PATH.exists():
            with open(LABELS_PATH) as f:
                raw = json.load(f)
            self.label_map = {int(k): v for k, v in raw.items()}

    def _save_labels(self):
        with open(LABELS_PATH, "w") as f:
            json.dump(self.label_map, f, indent=2)

    def _next_label(self) -> int:
        return max(self.label_map.keys(), default=-1) + 1

    def _label_for(self, name: str) -> int:
        for lbl, n in self.label_map.items():
            if n == name:
                return lbl
        lbl = self._next_label()
        self.label_map[lbl] = name
        self._save_labels()
        return lbl

    # ── training ─────────────────────────────────────────────

    def _train_if_needed(self):
        # If model already saved, just load it — no retraining needed
        if MODEL_PATH.exists():
            self.recognizer.read(str(MODEL_PATH))
            total = sum(len(list((FACES_DIR / n).glob("*.jpg")))
                        for n in self.label_map.values()
                        if (FACES_DIR / n).exists())
            log.info(f"Loaded face model instantly "
                     f"({len(self.label_map)} person(s), {total} samples).")
            return
        # First-time: train from scratch
        faces, labels = self._collect_training_data()
        if faces:
            self.recognizer.train(faces, np.array(labels))
            self.recognizer.save(str(MODEL_PATH))
            log.info(f"Model trained on {len(faces)} face samples "
                     f"for {len(self.label_map)} person(s).")
        else:
            log.info("No registered faces yet — model not trained.")

    def _collect_training_data(self):
        faces, labels = [], []
        for person_dir in FACES_DIR.iterdir():
            if not person_dir.is_dir():
                continue
            name  = person_dir.name
            label = self._label_for(name)
            for img_path in person_dir.glob("*.jpg"):
                img  = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(img)
                    labels.append(label)
        return faces, labels

    def retrain(self):
        """Retrain after new faces added."""
        faces, labels = self._collect_training_data()
        if faces:
            self.recognizer.train(faces, np.array(labels))
            self.recognizer.save(str(MODEL_PATH))
            log.info(f"Model retrained: {len(faces)} samples, "
                     f"{len(self.label_map)} person(s).")
            return True
        log.warning("No face data found — model not trained.")
        return False

    # ── registration ─────────────────────────────────────────

    def register_from_image(self, name: str, image_path: str) -> bool:
        path = Path(image_path)
        if not path.exists():
            log.error(f"Image not found: {path}")
            return False

        img  = cv2.imread(str(path))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rects = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        if len(rects) == 0:
            log.error(f"No face detected in: {path.name}")
            return False

        x, y, w, h = rects[0]
        face_img   = cv2.resize(gray[y:y+h, x:x+w], (200, 200))

        person_dir = FACES_DIR / name
        person_dir.mkdir(exist_ok=True)
        ts         = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        save_path  = person_dir / f"{ts}.jpg"
        cv2.imwrite(str(save_path), face_img)

        self._label_for(name)   # ensure label exists
        self.retrain()
        log.info(f"Registered '{name}' from image.")
        return True

    def register_from_webcam(self, name: str, camera_index: int = 0,
                             n_samples: int = 30) -> bool:
        """Capture n_samples face photos from the webcam."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            log.error(f"Cannot open camera {camera_index}")
            return False

        person_dir = FACES_DIR / name
        person_dir.mkdir(exist_ok=True)
        self._label_for(name)

        count   = 0
        log.info(f"Capturing {n_samples} samples for '{name}'. "
                 "Look at the camera. Press Q to cancel.")

        while count < n_samples:
            ret, frame = cap.read()
            if not ret:
                break

            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            for (x, y, w, h) in rects:
                face_img  = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                ts        = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                cv2.imwrite(str(person_dir / f"{ts}.jpg"), face_img)
                count += 1
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 200, 0), 2)

            # Progress bar
            pct  = int(count / n_samples * 100)
            bar  = "#" * (pct // 5) + "-" * (20 - pct // 5)
            cv2.putText(frame,
                        f"Capturing '{name}': [{bar}] {count}/{n_samples}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 200, 0), 2)
            cv2.putText(frame, "Press Q to cancel",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (100, 100, 255), 1)
            cv2.imshow("Register Face", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                log.warning("Registration cancelled.")
                cap.release()
                cv2.destroyAllWindows()
                return False

        cap.release()
        cv2.destroyAllWindows()

        if count < 5:
            log.error(f"Too few samples captured ({count}). Try again.")
            return False

        self.retrain()
        log.info(f"Registered '{name}' with {count} samples.")
        return True

    # ── recognition ──────────────────────────────────────────

    def predict(self, face_gray: np.ndarray,
                threshold: float = 80.0) -> tuple[str, bool, float]:
        """
        Returns (name, authorized, confidence_pct).
        LBPH distance: lower = better match.
        """
        if not self.label_map:
            return "UNKNOWN", False, 0.0

        try:
            label, distance = self.recognizer.predict(face_gray)
        except cv2.error:
            return "UNKNOWN", False, 0.0

        # Convert distance to 0-100 confidence (lower distance = higher confidence)
        confidence = max(0.0, 100.0 - distance)

        if distance < threshold:
            name = self.label_map.get(label, "UNKNOWN")
            return name, True, confidence
        return "UNAUTHORIZED", False, confidence

    # ── management ───────────────────────────────────────────

    def remove(self, name: str) -> bool:
        person_dir = FACES_DIR / name
        if not person_dir.exists():
            log.warning(f"'{name}' not found.")
            return False

        import shutil
        shutil.rmtree(person_dir)

        # Remove from label map
        self.label_map = {k: v for k, v in self.label_map.items()
                          if v != name}
        self._save_labels()
        self.retrain()
        log.info(f"Removed '{name}'.")
        return True

    def list_people(self) -> list[str]:
        return list(self.label_map.values())

    def is_empty(self) -> bool:
        return len(self.label_map) == 0

    def photo_count(self, name: str) -> int:
        d = FACES_DIR / name
        return len(list(d.glob("*.jpg"))) if d.exists() else 0


# ─────────────────────────────────────────────────────────────
# ACCESS LOG
# ─────────────────────────────────────────────────────────────

class AccessLog:
    def __init__(self):
        self.entries: list[dict] = []
        if LOG_PATH.exists():
            with open(LOG_PATH) as f:
                self.entries = json.load(f)

    def _save(self):
        with open(LOG_PATH, "w") as f:
            json.dump(self.entries, f, indent=2)

    def record(self, name: str, status: str,
               confidence: float = 0.0, snapshot: str = "") -> dict:
        entry = {
            "timestamp":  datetime.now().isoformat(),
            "name":       name,
            "status":     status,
            "confidence": round(confidence, 1),
            "snapshot":   snapshot,
        }
        self.entries.append(entry)
        self._save()
        return entry

    def summary(self) -> dict:
        total        = len(self.entries)
        authorized   = sum(1 for e in self.entries if e["status"] == "authorized")
        unauthorized = total - authorized
        return {
            "total_events":        total,
            "authorized_entries":  authorized,
            "unauthorized_alerts": unauthorized,
        }


# ─────────────────────────────────────────────────────────────
# ALERT SYSTEM
# ─────────────────────────────────────────────────────────────

class AlertSystem:
    def __init__(self, cooldown: float = 5.0):
        self._last_time   = 0.0
        self._cooldown    = cooldown
        self._active      = False

    def trigger(self, name: str = "UNKNOWN"):
        now = time.time()
        if now - self._last_time < self._cooldown:
            return
        self._last_time = now
        self._active    = True
        log.warning(f"ALERT: Unauthorized access — {name}")
        threading.Thread(target=self._beep, daemon=True).start()

    def clear(self):
        self._active = False

    def is_active(self) -> bool:
        return self._active

    @staticmethod
    def _beep():
        try:
            import winsound
            for _ in range(3):
                winsound.Beep(1000, 300)
                time.sleep(0.1)
            return
        except Exception:
            pass
        try:
            print("\a\a\a", end="", flush=True)
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────
# SNAPSHOT
# ─────────────────────────────────────────────────────────────

def save_snapshot(frame: np.ndarray, label: str) -> str:
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    clean = "".join(c if c.isalnum() else "_" for c in label)
    path  = SNAPSHOTS_DIR / f"{clean}_{ts}.png"
    cv2.imwrite(str(path), frame)
    return str(path)


# ─────────────────────────────────────────────────────────────
# DRAWING HELPERS
# ─────────────────────────────────────────────────────────────

def draw_box(frame, x, y, w, h, label: str,
             authorized: bool, confidence: float):
    color = (0, 200, 0) if authorized else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    cv2.rectangle(frame, (x, y+h-30), (x+w, y+h), color, cv2.FILLED)
    text = f"{label}  {confidence:.0f}%"
    cv2.putText(frame, text, (x+5, y+h-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def draw_hud(frame, alert_active: bool, fps: float,
             auth_count: int, unauth_count: int):
    h, w = frame.shape[:2]

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 44), (20, 20, 20), cv2.FILLED)

    if alert_active:
        status_color = (0, 0, 255)
        status_text  = "  !! UNAUTHORIZED DETECTED !!"
    else:
        status_color = (0, 200, 0)
        status_text  = "  MONITORING"

    cv2.putText(frame, status_text, (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

    info = f"FPS:{fps:.0f}  Auth:{auth_count}  Alerts:{unauth_count}"
    cv2.putText(frame, info, (w - 270, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts, (8, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    cv2.putText(frame, "Q=quit  S=snapshot  L=log", (w-235, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)


# ─────────────────────────────────────────────────────────────
# MONITOR
# ─────────────────────────────────────────────────────────────

class SecurityMonitor:
    def __init__(self,
                 camera_index: int  = 0,
                 threshold: float   = 80.0,
                 process_every: int = 2,
                 snap_unauthorized: bool = True,
                 snap_authorized:   bool = False):

        self.camera_index    = camera_index
        self.threshold       = threshold
        self.process_every   = process_every
        self.snap_unauth     = snap_unauthorized
        self.snap_auth       = snap_authorized

        self.db    = FaceDatabase()
        self.alog  = AccessLog()
        self.alert = AlertSystem()

        self._frame_n    = 0
        self._fps        = 0.0
        self._fps_frames = 0
        self._fps_time   = time.time()

        self._session_auth   = 0
        self._session_unauth = 0

        self._last_logged: dict[str, float] = {}
        self._log_cooldown = 8.0

        # last recognition results (reused across skipped frames)
        self._last_faces: list[tuple] = []   # (x,y,w,h, name, auth, conf)

    def run(self):
        if self.db.is_empty():
            log.warning("No authorized faces registered — "
                        "ALL detected faces will trigger alerts.")

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            log.error(f"Cannot open camera {self.camera_index}")
            sys.exit(1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        log.info("Security monitor started. Press Q to quit.")

        consecutive_failures = 0
        MAX_FAILURES = 30  # ~1 second of bad frames before reconnect

        while True:
            ret, frame = cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= MAX_FAILURES:
                    log.warning("Camera lost — reconnecting...")
                    cap.release()
                    time.sleep(1.0)
                    cap = cv2.VideoCapture(self.camera_index)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    consecutive_failures = 0
                continue  # never break — always keep running

            consecutive_failures = 0
            self._frame_n    += 1
            self._fps_frames += 1

            now = time.time()
            if now - self._fps_time >= 1.0:
                self._fps        = self._fps_frames / (now - self._fps_time)
                self._fps_frames = 0
                self._fps_time   = now

            if self._frame_n % self.process_every == 0:
                self._last_faces = self._process(frame)

            alert_this = False
            for (x, y, w, h, name, auth, conf) in self._last_faces:
                draw_box(frame, x, y, w, h, name, auth, conf)
                if not auth:
                    alert_this = True

            if not alert_this:
                self.alert.clear()

            draw_hud(frame, self.alert.is_active(), self._fps,
                     self._session_auth, self._session_unauth)

            cv2.imshow("Security Monitor — Unauthorized Entry Detector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                p = save_snapshot(frame, "manual")
                log.info(f"Manual snapshot: {p}")
            elif key == ord("l"):
                log.info(f"Log summary: {self.alog.summary()}")

        cap.release()
        cv2.destroyAllWindows()
        log.info(f"Monitor stopped. {self.alog.summary()}")

    def _process(self, frame: np.ndarray) -> list:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        results = []
        for (x, y, w, h) in rects:
            face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            name, auth, conf = self.db.predict(face_img, self.threshold)
            results.append((x, y, w, h, name, auth, conf))
            self._handle(name, auth, conf, frame)

        return results

    def _handle(self, name: str, auth: bool,
                confidence: float, frame: np.ndarray):
        now = time.time()
        if now - self._last_logged.get(name, 0) < self._log_cooldown:
            return
        self._last_logged[name] = now

        snap = ""
        if auth:
            self._session_auth += 1
            if self.snap_auth:
                snap = save_snapshot(frame, name)
            self.alog.record(name, "authorized", confidence, snap)
            log.info(f"AUTHORIZED: {name}  ({confidence:.1f}%)")
        else:
            self._session_unauth += 1
            self.alert.trigger(name)
            if self.snap_unauth:
                snap = save_snapshot(frame, "unauthorized")
            self.alog.record(name, "unauthorized", confidence, snap)
            log.warning(f"UNAUTHORIZED: {name}  ({confidence:.1f}%)"
                        + (f"  [{snap}]" if snap else ""))


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Unauthorized Entry Identifier — OpenCV Face Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--monitor",  action="store_true",
                      help="Start live webcam monitoring.")
    mode.add_argument("--register", action="store_true",
                      help="Register an authorized person.")
    mode.add_argument("--remove",   action="store_true",
                      help="Remove a person from the database.")
    mode.add_argument("--list",     action="store_true",
                      help="List all registered people.")
    mode.add_argument("--log",      action="store_true",
                      help="Show access log summary.")

    parser.add_argument("--name",   metavar="NAME",
                        help="Person name (--register / --remove).")
    parser.add_argument("--image",  metavar="FILE",
                        help="Image file to register from (optional).")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0).")
    parser.add_argument("--threshold", type=float, default=80.0,
                        help="Recognition threshold (default: 80). "
                             "Lower = stricter.")
    parser.add_argument("--skip",   type=int, default=2,
                        help="Process every N-th frame (default: 2).")
    parser.add_argument("--no-snapshot", action="store_true",
                        help="Disable snapshots of unauthorized faces.")
    parser.add_argument("--samples", type=int, default=30,
                        help="Webcam samples to capture during registration "
                             "(default: 30).")

    args = parser.parse_args()

    # ── register ─────────────────────────────────────────────
    if args.register:
        if not args.name:
            parser.error("--register requires --name")
        db = FaceDatabase()
        if args.image:
            ok = db.register_from_image(args.name, args.image)
        else:
            ok = db.register_from_webcam(args.name, args.camera, args.samples)
        print(f"{'Successfully registered' if ok else 'Failed to register'} "
              f"'{args.name}'.")
        if not ok:
            sys.exit(1)

    # ── remove ───────────────────────────────────────────────
    elif args.remove:
        if not args.name:
            parser.error("--remove requires --name")
        FaceDatabase().remove(args.name)

    # ── list ─────────────────────────────────────────────────
    elif args.list:
        db = FaceDatabase()
        people = db.list_people()
        if people:
            print(f"\nAuthorized people ({len(people)}):")
            for name in people:
                n = db.photo_count(name)
                print(f"  {name}  ({n} photo{'s' if n != 1 else ''})")
        else:
            print("No authorized people registered yet.")

    # ── log ──────────────────────────────────────────────────
    elif args.log:
        alog = AccessLog()
        print("\nAccess Log Summary:")
        for k, v in alog.summary().items():
            print(f"  {k}: {v}")
        if alog.entries:
            print("\nLast 5 events:")
            for e in alog.entries[-5:]:
                print(f"  {e['timestamp']}  [{e['status'].upper():>12}]  {e['name']}")

    # ── monitor ──────────────────────────────────────────────
    elif args.monitor:
        SecurityMonitor(
            camera_index  = args.camera,
            threshold     = args.threshold,
            process_every = args.skip,
            snap_unauthorized = not args.no_snapshot,
        ).run()


if __name__ == "__main__":
    main()
