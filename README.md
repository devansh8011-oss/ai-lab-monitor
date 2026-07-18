# AI Lab Monitoring System

An AI system for school computer labs that automatically logs **who enters and
leaves**, **how long each student stays**, and gives an approximate read on
whether each student is **focused or distracted** — all saved as simple CSV
records the school can review.

Built by **Devansh Grover**.

> **Status: prototype.** This runs end-to-end and is meant for demonstration and
> controlled testing, not unattended production use in a school yet. See
> [Responsible use](#responsible-use) before deploying with real students.

---

## What it does

- **Attendance by face** — recognises enrolled students; no manual roll-call.
- **Entry / exit + time logging** — records when each student arrives, leaves,
  and how long they stayed. A student is only marked "left" after 5 minutes
  unseen, so short breaks (e.g. washroom) don't log them out.
- **Focus insight** — periodically checks whether a student appears to be
  working or distracted (phone, chatting, looking away) and shows it live on
  screen, plus logs it.
- **Simple reports** — everything is written to `attendance.csv` and
  `focus.csv`, easy to open in Excel.

## How it works (in plain terms)

1. **YOLOv8** detects people in the camera frame (robust even when a face is
   turned away).
2. **Face recognition** (OpenCV LBPH) identifies *who* each detected person is.
3. Each student's presence is tracked; entry/exit is logged.
4. Every ~12 seconds per student, the cropped view (body + desk) is sent to a
   **vision AI model (Groq)** which returns focused / distracted.
5. Labels are smoothed so they don't flip-flop, and everything is saved to CSV.

## Built with

- **Python**
- **OpenCV** (`opencv-contrib-python`) — camera, face detection & recognition
- **Ultralytics YOLOv8** — person detection
- **Groq API** — vision model for focus detection (free tier, no credit card)
- **NumPy**

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/ai-lab-monitor.git
cd ai-lab-monitor
pip install -r requirements.txt
```

### 2. Add your Groq API key (kept private)

Get a free key (no credit card) at <https://console.groq.com>.

Then either set an environment variable:

```bash
# macOS / Linux
export GROQ_API_KEY="your_key_here"
# Windows (PowerShell)
setx GROQ_API_KEY "your_key_here"
```

**or** copy the example secrets file and paste your key into it:

```bash
cp secrets.py.example secrets.py
# then edit secrets.py and put your key in
```

`secrets.py` is git-ignored, so your key never gets committed.

> Attendance works even without a key — only the focus feature needs it.

### 3. Enroll students

```bash
python enroll.py
```

Everything happens in the camera window:

| Key | Action |
|-----|--------|
| **N** | New student — type their name, press ENTER |
| **SPACE** | Capture a face photo (1–2 is enough) |
| **S** | Save & train |
| **R** | Remove a student — type their name, ENTER |
| **Q** | Quit |

### 4. Run the tracker

```bash
python track.py
```

Recognised students get a box showing their name and `FOCUSED` / `DISTRACTED`.
Press **Q** to quit. Results are written to `attendance.csv` and `focus.csv`.

*(First run downloads the YOLO model, ~22 MB.)*

---

## Output files

**attendance.csv** — `name, date, entry_time, exit_time, duration_seconds`

**focus.csv** — `name, timestamp, state, confidence, reason`

## Tuning

All in `config.py` unless noted:

| Setting | Meaning |
|---|---|
| `CAMERA_SOURCE` | `0` = laptop webcam. For school cameras use an RTSP URL. |
| `ABSENCE_TIMEOUT_SEC` | Seconds unseen before a student is logged out (default 300 = 5 min). |
| `FOCUS_INTERVAL_SEC` | How often each student is checked for focus (default 12). |
| `RECOG_THRESHOLD` | Face-match strictness (lower = stricter). |
| `YOLO_MODEL` | `yolov8s.pt` (accurate) or `yolov8n.pt` (faster). |
| `FOCUS_FLIP_READINGS` *(track.py)* | Agreeing readings needed to change the on-screen label. `1` = instant, `2` = steadier. |
| `FOCUS_MIN_CONFIDENCE` *(track.py)* | Ignore focus readings below this confidence. |

## Moving to the school's cameras

In `config.py`, change the camera source to the camera's RTSP stream:

```python
CAMERA_SOURCE = "rtsp://user:pass@CAMERA_IP:554/stream1"
```

Everything else stays the same.

---

## Responsible use

This system uses **face recognition on students (minors)** and records an
AI-generated "focus" signal. Before using it with real students:

- Get **parental / school consent**.
- Store the face data and CSV logs **securely**, with a clear **retention
  policy** and access limited to authorised staff.
- Treat the focus label as an **approximate signal to help teachers**, not a
  definitive judgement on any student — the AI can be wrong (e.g. a student
  thinking with their eyes off-screen may read as "distracted").

## Roadmap / future ideas

- **Smart inventory tracking** — detect when a component/tool is taken from the
  lab and whether it's returned when not used, to reduce lost equipment.
- Multi-frame focus judgement (pattern over a few seconds, not one snapshot).
- Daily per-student summary report (time in lab + focus split).

## License

MIT — see [LICENSE](LICENSE).
