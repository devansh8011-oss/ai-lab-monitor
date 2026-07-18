"""
LIVE LAB TRACKER  (YOLO person-detection version)
=================================================
Detection pipeline:
  1. YOLOv8 detects PEOPLE in the frame (robust: catches a student even when the
     face is turned away or lighting is poor). This drives presence + the box.
  2. Inside each person-box we run FACE RECOGNITION to answer WHO it is.
  3. Identity sticks to a person:
       - if a face is recognized inside the box -> confirm/refresh identity
       - if no face this frame -> keep identity by matching the box to where that
         student was last frame (highest overlap).
  4. When a person leaves, YOLO simply stops returning a box there -> no more
     "empty chair still labelled" problem.
  5. Gemini reads the whole person-box (body + desk) -> catches phone / posture /
     talking to a neighbour. Each box shows  Name - FOCUSED / DISTRACTED.

A student is logged OUT after ABSENCE_TIMEOUT_SEC (5 min) with no detection,
so washroom / short breaks don't remove them.

RUN:
    pip install ultralytics opencv-contrib-python numpy google-generativeai
    python track.py           (press Q to quit)
"""

import csv
import json
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import config


# --- focus smoothing (reduces random flip-flopping of the label) ---
FOCUS_MIN_CONFIDENCE = 0.55   # ignore readings the model isn't at least this sure about
FOCUS_FLIP_READINGS  = 2      # need this many agreeing reads to CHANGE the shown label


# ---------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------
def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix, iy = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix), max(0, iy2 - iy)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def clamp_box(x, y, w, h, shape):
    H, W = shape[:2]
    x = max(0, x); y = max(0, y)
    w = min(W - x, w); h = min(H - y, h)
    return x, y, w, h


# ---------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------
def _ensure(path, header):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)


def log_entry(name, entry_dt):
    _ensure(config.ATT_LOG, ["name", "date", "entry_time", "exit_time", "duration_seconds"])
    with open(config.ATT_LOG, "a", newline="") as f:
        csv.writer(f).writerow([name, entry_dt.strftime("%Y-%m-%d"),
                                entry_dt.strftime("%H:%M:%S"), "", ""])


def log_exit(name, entry_dt, exit_dt):
    if not os.path.exists(config.ATT_LOG):
        return
    entry_str = entry_dt.strftime("%H:%M:%S")
    dur = int((exit_dt - entry_dt).total_seconds())
    with open(config.ATT_LOG, newline="") as f:
        rows = list(csv.reader(f))
    for r in rows[1:]:
        if len(r) >= 5 and r[0] == name and r[2] == entry_str and r[3] == "":
            r[3] = exit_dt.strftime("%H:%M:%S")
            r[4] = str(dur)
            break
    with open(config.ATT_LOG, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def log_focus(name, sample):
    _ensure(config.FOCUS_LOG, ["name", "timestamp", "state", "confidence", "reason"])
    with open(config.FOCUS_LOG, "a", newline="") as f:
        csv.writer(f).writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                sample["state"], f"{sample['confidence']:.2f}",
                                sample["reason"]])


# ---------------------------------------------------------------
# Gemini focus detection (background thread)
# ---------------------------------------------------------------
class FocusWorker:
    PROMPT = (
        "You are analysing ONE still frame from a school computer-lab camera. "
        "It shows a student at their workstation (upper body + desk). Decide whether "
        "the student is FOCUSED on their work or DISTRACTED.\n\n"
        "Mark DISTRACTED only if you can CLEARLY see at least one of these:\n"
        "  - a phone or non-work device in their hands or up near their face\n"
        "  - head/body clearly turned toward another person and appearing to talk\n"
        "  - leaning back or away from the desk, doing nothing work-related\n"
        "  - clearly looking away from the screen/desk for no work reason\n\n"
        "Mark FOCUSED for everything else, including: looking at the screen, reading, "
        "typing, writing, looking down at the keyboard or paper, or briefly pausing to "
        "think. A single still frame of someone thinking looks similar to distraction, "
        "so when it is genuinely unclear, choose FOCUSED.\n\n"
        "Base your answer ONLY on what is visible in this frame. Do not guess.\n"
        "Return a JSON object with exactly these keys:\n"
        '  "state": "focused" or "distracted"\n'
        '  "confidence": a number 0.0-1.0 (how sure you are)\n'
        '  "reason": a short phrase naming the visible cue you used'
    )

    def __init__(self, on_result=None):
        self.client = None
        self.enabled = False
        self.lock = threading.Lock()
        self.busy_for = set()
        self.on_result = on_result

        if not config.GROQ_API_KEY or config.GROQ_API_KEY.startswith("PASTE_"):
            print("=" * 60)
            print("[focus] NO Groq API key found -> focus detection is OFF.")
            print("        Boxes show 'checking...' and never FOCUSED/DISTRACTED.")
            print("        Get a free key at https://console.groq.com (no card), then")
            print("        either set env var GROQ_API_KEY, or create secrets.py with:")
            print('            GROQ_API_KEY = "your_key_here"')
            print("=" * 60)
            return

        try:
            from groq import Groq
        except ImportError:
            print("=" * 60)
            print("[focus] 'groq' package NOT installed -> focus OFF.")
            print("        Run: pip install groq")
            print("=" * 60)
            return

        try:
            self.client = Groq(api_key=config.GROQ_API_KEY)
            # --- self-test: one tiny image so problems show NOW, not silently ---
            test_img = np.full((64, 64, 3), 127, np.uint8)
            self._call(
                [{"type": "text", "text": "Reply OK."},
                 {"type": "image_url", "image_url": {"url": self._data_url(test_img)}}],
                max_tokens=5,
            )
            self.enabled = True
            print(f"[focus] Groq ready and tested OK ({config.GROQ_MODEL}).")
        except Exception as e:
            print("=" * 60)
            print(f"[focus] Groq test call FAILED -> focus OFF. Reason:\n  {e}")
            print("        Checklist:")
            print("        1. Is the API key correct? (from console.groq.com)")
            print("        2. pip install groq  done?")
            print("        3. If it mentions the model, the vision model name may have")
            print("           changed — check console.groq.com/docs/vision.")
            print("=" * 60)

    @staticmethod
    def _data_url(image_bgr):
        """Encode a BGR frame as a base64 JPEG data URL for the Groq vision API."""
        import base64
        # Shrink before sending: a focused/distracted call needs no more than ~512px.
        # Smaller image = faster upload AND faster model processing.
        h, w = image_bgr.shape[:2]
        max_side = 512
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def _call(self, content, max_tokens):
        """Call Groq; retry without extras if the model rejects them."""
        base = dict(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=0.2,
        )
        # Prefer JSON mode (guarantees valid JSON) + no thinking (faster, cleaner).
        try:
            return self.client.chat.completions.create(
                reasoning_effort="none",
                response_format={"type": "json_object"},
                **base,
            )
        except Exception:
            pass
        # Fallback 1: drop JSON mode, keep no-thinking.
        try:
            return self.client.chat.completions.create(reasoning_effort="none", **base)
        except Exception:
            pass
        # Fallback 2: plainest possible call.
        return self.client.chat.completions.create(**base)

    def submit(self, name, image_bgr):
        if not self.enabled:
            return
        with self.lock:
            if name in self.busy_for:
                return
            self.busy_for.add(name)
        threading.Thread(target=self._work, args=(name, image_bgr), daemon=True).start()

    def _work(self, name, image_bgr):
        try:
            t0 = time.time()
            resp = self._call(
                [{"type": "text", "text": self.PROMPT},
                 {"type": "image_url", "image_url": {"url": self._data_url(image_bgr)}}],
                max_tokens=60,
            )
            elapsed = time.time() - t0
            text = (resp.choices[0].message.content or "").replace("```json", "").replace("```", "").strip()
            # Models sometimes wrap the JSON in extra words — grab the {...} part.
            if not text.startswith("{"):
                s, e = text.find("{"), text.rfind("}")
                if s != -1 and e != -1 and e > s:
                    text = text[s:e + 1]
            data = json.loads(text)
            state = str(data.get("state", "")).lower()
            if state not in ("focused", "distracted"):
                return
            sample = {"state": state,
                      "confidence": float(data.get("confidence", 0.0)),
                      "reason": str(data.get("reason", ""))[:80]}
            log_focus(name, sample)
            if self.on_result:
                self.on_result(name, sample)
            print(f"[FOCUS] {name}: {state.upper()} "
                  f"({sample['confidence']:.2f}) {sample['reason']}  [{elapsed:.1f}s]")
        except Exception as e:
            print(f"[focus] error for {name}: {e}")
        finally:
            with self.lock:
                self.busy_for.discard(name)


# ---------------------------------------------------------------
# per-student state
# ---------------------------------------------------------------
class Student:
    def __init__(self, name, entry_dt, box, now):
        self.name = name
        self.entry = entry_dt
        self.box = box               # (x,y,w,h) person box
        self.last_seen = now         # last frame YOLO matched a box to this student
        self.last_focus_ts = 0.0
        self.focus_state = None      # smoothed label shown on screen
        self.pending_state = None    # a candidate label waiting for a 2nd agreeing read
        self.pending_count = 0


# ---------------------------------------------------------------
# YOLO person detection
# ---------------------------------------------------------------
def person_boxes(model, frame):
    """Return list of (x, y, w, h) person boxes above the confidence threshold."""
    res = model(frame, verbose=False)[0]
    out = []
    for b in res.boxes:
        if int(b.cls[0]) == 0 and float(b.conf[0]) >= config.YOLO_CONF:  # class 0 = person
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0]]
            out.append((x1, y1, x2 - x1, y2 - y1))
    return out


def recognize_face_in(frame_gray, box, recognizer, labels):
    """Detect+recognize a face inside a person box. Returns name or None."""
    x, y, w, h = box
    roi = frame_gray[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    faces = config.detect_faces(roi)
    if len(faces) == 0:
        return None
    (fx, fy, fw, fh) = max(faces, key=lambda f: f[2] * f[3])
    face = cv2.resize(roi[fy:fy + fh, fx:fx + fw], (200, 200))
    lid, dist = recognizer.predict(face)
    if dist <= config.RECOG_THRESHOLD:
        return labels.get(lid)
    return None


# ---------------------------------------------------------------
# main
# ---------------------------------------------------------------
def main():
    if not os.path.exists(config.MODEL_PATH):
        sys.exit("No enrolled students yet. Run enroll.py first.")
    if config.CASCADE.empty():
        sys.exit("Could not load face detector.")

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Ultralytics not installed. Run: pip install ultralytics")

    print("Loading YOLO model (first run downloads it)...")
    yolo = YOLO(config.YOLO_MODEL)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(config.MODEL_PATH)
    with open(config.LABELS_PATH) as f:
        labels = {int(k): v for k, v in json.load(f).items()}

    students = {}

    def on_focus(name, sample):
        st = students.get(name)
        if not st:
            return
        state = sample["state"]
        conf = sample.get("confidence", 0.0)

        # Confidence gate: ignore shaky readings entirely.
        if conf < FOCUS_MIN_CONFIDENCE:
            return

        # First ever reading: accept it so the box isn't stuck on "checking".
        if st.focus_state is None:
            st.focus_state = state
            st.pending_state = state
            st.pending_count = 1
            return

        # Same as what's shown -> reinforce, clear any pending flip.
        if state == st.focus_state:
            st.pending_state = state
            st.pending_count = 1
            return

        # Different from shown -> require FOCUS_FLIP_READINGS agreeing reads to flip.
        if state == st.pending_state:
            st.pending_count += 1
        else:
            st.pending_state = state
            st.pending_count = 1
        if st.pending_count >= FOCUS_FLIP_READINGS:
            st.focus_state = state

    focus = FocusWorker(on_result=on_focus)

    cap = cv2.VideoCapture(config.CAMERA_SOURCE)
    if not cap.isOpened():
        sys.exit("Cannot open camera.")

    frame_no = 0
    last_boxes = []   # cached person boxes between YOLO frames (for smooth drawing)
    mins = int(config.ABSENCE_TIMEOUT_SEC // 60)
    print(f"Tracking with YOLO. Logout after {mins} min unseen. Press Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        now = time.time()

        # ---- run YOLO every Nth frame ----
        if frame_no % config.YOLO_EVERY_N == 0:
            boxes = person_boxes(yolo, frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # who does each person-box belong to?
            assigned = []  # (box, name_or_None)
            for box in boxes:
                name = recognize_face_in(gray, box, recognizer, labels)
                if name is None:
                    # no face this frame -> inherit identity from best-overlapping student
                    best, best_iou = None, 0.3
                    for sname, st in students.items():
                        ov = iou(box, st.box)
                        if ov > best_iou:
                            best, best_iou = sname, ov
                    name = best
                assigned.append((box, name))

            # update / create students from assignments
            for box, name in assigned:
                if name is None:
                    continue
                box = clamp_box(*box, frame.shape)
                if name in students:
                    st = students[name]
                    st.box = box
                    st.last_seen = now
                else:
                    edt = datetime.now()
                    students[name] = Student(name, edt, box, now)
                    log_entry(name, edt)
                    print(f"[ENTRY] {name} at {edt.strftime('%H:%M:%S')}")

            last_boxes = assigned

        # ---- focus sampling on the person box ----
        if focus.enabled:
            for st in students.values():
                if now - st.last_seen > 2.0:      # only sample if recently seen
                    continue
                if now - st.last_focus_ts >= config.FOCUS_INTERVAL_SEC:
                    st.last_focus_ts = now
                    x, y, w, h = st.box
                    crop = frame[y:y + h, x:x + w].copy()
                    if crop.size > 0:
                        focus.submit(st.name, crop)

        # ---- draw only students seen very recently (YOLO stops -> box disappears) ----
        visible = 0
        for st in students.values():
            if now - st.last_seen > 1.5:
                continue
            visible += 1
            x, y, w, h = st.box
            if st.focus_state == "focused":
                color, tag = (0, 200, 0), "FOCUSED"
            elif st.focus_state == "distracted":
                color, tag = (0, 140, 255), "DISTRACTED"
            else:
                color, tag = (200, 200, 0), "checking..."
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            ytxt = y - 10 if y - 10 > 10 else y + 20
            cv2.putText(frame, f"{st.name} - {tag}", (x, ytxt),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ---- logout after 5 min with no detection ----
        for name in [n for n, s in students.items()
                     if now - s.last_seen > config.ABSENCE_TIMEOUT_SEC]:
            st = students.pop(name)
            xdt = datetime.now()
            log_exit(name, st.entry, xdt)
            print(f"[EXIT]  {name} at {xdt.strftime('%H:%M:%S')} "
                  f"({int((xdt - st.entry).total_seconds())}s)")

        cv2.putText(frame, f"Visible: {visible}   Present(incl. away): {len(students)}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("AI Lab Tracker (YOLO) - press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    for name, st in list(students.items()):
        log_exit(name, st.entry, datetime.now())
    cap.release()
    cv2.destroyAllWindows()
    print("Stopped. See attendance.csv and focus.csv")


if __name__ == "__main__":
    main()
