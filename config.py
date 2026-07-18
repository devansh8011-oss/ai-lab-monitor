"""
Shared settings for the AI Lab Tracker (used by both enroll.py and track.py).
Edit values here so both files stay in sync.
"""
import os
import cv2

# --- Focus detection: Groq API (free tier, no credit card) ---
# The API key is read from the GROQ_API_KEY environment variable.
# Each user creates their OWN free key at https://console.groq.com and sets it:
#     Windows (PowerShell):  setx GROQ_API_KEY "your_key_here"   (reopen terminal)
#     macOS / Linux:         export GROQ_API_KEY="your_key_here"
# See the README "Getting Started" section for full step-by-step instructions.
# (A local secrets.py file is also supported as a fallback — see README.)
def _load_groq_key():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        import secrets as _s          # optional local secrets.py (git-ignored)
        return getattr(_s, "GROQ_API_KEY", "").strip()
    except Exception:
        return ""

GROQ_API_KEY = _load_groq_key()
GROQ_MODEL   = "qwen/qwen3.6-27b"   # current vision-capable model (image + text).
                                    # If this ever 404s, check console.groq.com/docs/vision.

# --- Camera ---
CAMERA_SOURCE  = 0        # 0 = laptop webcam. Later: "rtsp://user:pass@ip:554/stream1"

# --- Recognition / performance ---
DETECT_EVERY_N_FRAMES = 3     # detect every Nth frame (higher = smoother/faster)
RECOG_THRESHOLD       = 75.0  # LBPH distance; lower = stricter match
FACE_MIN_SIZE         = (90, 90)

# --- Attendance timing ---
ABSENCE_TIMEOUT_SEC   = 300.0  # 5 minutes: student must be unseen this long before "exit"
                               # (so washroom / short breaks don't log them out)

# --- Focus sampling ---
FOCUS_INTERVAL_SEC    = 12.0   # how often to sample each present student

# --- YOLO person detection ---
YOLO_MODEL      = "yolov8s.pt"  # auto-downloads on first run. "yolov8n.pt" = faster/lighter.
YOLO_CONF       = 0.40          # min confidence to count a person detection
YOLO_EVERY_N    = 2            # run YOLO every Nth frame (higher = faster, less smooth)

# --- Paths (all next to these scripts) ---
BASE        = os.path.dirname(os.path.abspath(__file__))
PHOTO_ROOT  = os.path.join(BASE, "enroll_photos")   # enroll_photos/<name>/*.png
MODEL_PATH  = os.path.join(BASE, "faces_model.yml")
LABELS_PATH = os.path.join(BASE, "faces_labels.json")
ATT_LOG     = os.path.join(BASE, "attendance.csv")
FOCUS_LOG   = os.path.join(BASE, "focus.csv")

# Cascade ships inside OpenCV — no separate file needed.
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(gray):
    return CASCADE.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=FACE_MIN_SIZE
    )
