"""
ENROLL / MANAGE STUDENTS  -  everything happens with the camera open.
No terminal typing needed beyond starting it.

RUN:
    python enroll.py

ON-SCREEN CONTROLS
------------------
  N  : new student  -> type the name (shows on screen), press ENTER to confirm
  SPACE : capture a face photo (1-2 is enough) for the current student
  S  : save & train (finish the current student)
  R  : remove a student -> type their exact name, ENTER to delete them
  Q  : quit

The model is retrained automatically after you add or remove someone.
"""

import json
import os
import shutil
import sys

import cv2
import numpy as np

import config


# ---------------------------------------------------------------
# model / label helpers
# ---------------------------------------------------------------
def load_labels():
    if os.path.exists(config.LABELS_PATH):
        with open(config.LABELS_PATH) as f:
            return {int(k): v for k, v in json.load(f).items()}
    return {}


def retrain():
    """Rebuild the LBPH model from every photo in enroll_photos/."""
    faces, ids, labels = [], [], {}
    next_id = 0

    if not os.path.isdir(config.PHOTO_ROOT):
        # nothing enrolled — remove stale model files
        for p in (config.MODEL_PATH, config.LABELS_PATH):
            if os.path.exists(p):
                os.remove(p)
        return 0

    for person in sorted(os.listdir(config.PHOTO_ROOT)):
        pdir = os.path.join(config.PHOTO_ROOT, person)
        if not os.path.isdir(pdir):
            continue
        imgs = [f for f in os.listdir(pdir) if f.lower().endswith(".png")]
        if not imgs:
            continue
        labels[next_id] = person
        for fn in imgs:
            img = cv2.imread(os.path.join(pdir, fn), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(cv2.resize(img, (200, 200)))
                ids.append(next_id)
        next_id += 1

    if not faces:
        for p in (config.MODEL_PATH, config.LABELS_PATH):
            if os.path.exists(p):
                os.remove(p)
        return 0

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.write(config.MODEL_PATH)
    with open(config.LABELS_PATH, "w") as f:
        json.dump(labels, f, indent=2)
    return len(labels)


def save_samples(name, samples):
    pdir = os.path.join(config.PHOTO_ROOT, name)
    os.makedirs(pdir, exist_ok=True)
    start = len([f for f in os.listdir(pdir) if f.endswith(".png")])
    for i, s in enumerate(samples):
        cv2.imwrite(os.path.join(pdir, f"{start + i:03d}.png"), s)


def remove_student(name):
    pdir = os.path.join(config.PHOTO_ROOT, name)
    if os.path.isdir(pdir):
        shutil.rmtree(pdir)
        return True
    return False


# ---------------------------------------------------------------
# tiny on-screen text input (typed via the OpenCV window)
# ---------------------------------------------------------------
def type_text_overlay(cap, prompt):
    """
    Show the live camera with a prompt and let the user type a string.
    ENTER confirms, ESC cancels, BACKSPACE deletes. Returns the string or None.
    """
    text = ""
    while True:
        ok, frame = cap.read()
        if not ok:
            return None
        h = frame.shape[0]
        # dark strip for readability
        cv2.rectangle(frame, (0, h - 80), (frame.shape[1], h), (0, 0, 0), -1)
        cv2.putText(frame, prompt, (10, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, text + "_", (10, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (13, 10):          # ENTER
            return text.strip()
        if key == 27:                # ESC
            return None
        if key in (8, 127):          # BACKSPACE
            text = text[:-1]
        elif 32 <= key <= 126:       # printable chars
            text += chr(key)


WINDOW = "Enroll / Manage - N:new  SPACE:capture  S:save  R:remove  Q:quit"


def main():
    if config.CASCADE.empty():
        sys.exit("Could not load face detector.")

    cap = cv2.VideoCapture(config.CAMERA_SOURCE)
    if not cap.isOpened():
        sys.exit("Cannot open camera.")

    current_name = None
    samples = []
    status = "Press N to add a student, R to remove one."

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = config.detect_faces(gray)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # header info
        who = current_name if current_name else "(none)"
        cv2.putText(frame, f"Current: {who}  captured:{len(samples)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, status, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            break

        elif key in (ord("n"), ord("N")):
            name = type_text_overlay(cap, "Type student name, ENTER to confirm:")
            if name:
                current_name = name
                samples = []
                status = f"Now capturing '{name}'. Press SPACE 1-2 times, then S to save."
            else:
                status = "Cancelled."

        elif key == 32:  # SPACE = capture
            if not current_name:
                status = "Press N first to name the student."
            elif len(faces) == 0:
                status = "No face detected - look at the camera."
            else:
                (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
                crop = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
                samples.append(crop)
                status = f"Captured {len(samples)} for {current_name}. S to save."

        elif key in (ord("s"), ord("S")):
            if current_name and samples:
                save_samples(current_name, samples)
                n = retrain()
                status = f"Saved '{current_name}'. Model has {n} student(s)."
                current_name, samples = None, []
            else:
                status = "Nothing to save - add a name (N) and capture (SPACE) first."

        elif key in (ord("r"), ord("R")):
            name = type_text_overlay(cap, "Type EXACT name to REMOVE, ENTER:")
            if name:
                if remove_student(name):
                    n = retrain()
                    status = f"Removed '{name}'. Model has {n} student(s)."
                else:
                    status = f"No student named '{name}' found."
            else:
                status = "Remove cancelled."

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
