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

## Getting Started

Follow these steps in order. It takes about 5–10 minutes the first time.

### Step 1 — Install Python

You need **Python 3.9 or newer**. Check by running:

```bash
python --version
```

If it's missing, install it from <https://www.python.org/downloads/>.
(On Windows, tick **"Add Python to PATH"** during install.)

### Step 2 — Download this project

```bash
git clone https://github.com/<your-username>/ai-lab-monitor.git
cd ai-lab-monitor
```

(Or download the ZIP from GitHub and unzip it, then `cd` into the folder.)

### Step 3 — Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 4 — Get your own free Groq API key

The focus-detection feature uses Groq's free vision AI. **Each user creates their
own key** — it's free and needs no credit card.

1. Go to <https://console.groq.com> and sign up (email only).
2. Open the **API Keys** section and click **Create API Key**.
3. Copy the key (it looks like `gsk_...`). Keep it private — treat it like a
   password.

### Step 5 — Set your key as an environment variable

The program reads your key from an environment variable called `GROQ_API_KEY`.
Set it using the command for your system:

**Windows (PowerShell):**
```powershell
setx GROQ_API_KEY "gsk_your_key_here"
```
Then **close and reopen** your terminal (setx only applies to new terminals).

**macOS / Linux:**
```bash
export GROQ_API_KEY="gsk_your_key_here"
```
To make it permanent, add that same line to the end of your `~/.bashrc` or
`~/.zshrc` file.

To confirm it's set, run `echo %GROQ_API_KEY%` (Windows) or
`echo $GROQ_API_KEY` (macOS/Linux) — you should see your key printed.

> **Prefer not to use an environment variable?** You can instead copy
> `secrets.py.example` to `secrets.py` and paste your key inside. That file is
> git-ignored so it stays private.
>
> Attendance still works without any key — only the focus feature needs it.

### Step 6 — Enroll the students

```bash
python enroll.py
```

A camera window opens. Everything is done with the keyboard:

| Key | Action |
|-----|--------|
| **N** | New student — type their name, then press **ENTER** |
| **SPACE** | Capture a face photo (1–2 photos each is enough) |
| **S** | Save & train |
| **R** | Remove a student — type their name, press **ENTER** |
| **Q** | Quit |

### Step 7 — Run the system

```bash
python track.py
```

Each recognised student gets a box on screen showing their name and
`FOCUSED` / `DISTRACTED`. Press **Q** to quit.

The first run downloads the YOLO detection model (~22 MB) automatically.

When you start it, check the terminal says
`[focus] Groq ready and tested OK` — that means your key is working. If not, the
terminal prints exactly what to fix.

Results are saved next to the scripts as **`attendance.csv`** and
**`focus.csv`**.

---

## What it does

- **Attendance by face** — recognises enrolled students; no manual roll-call.
- **Entry / exit + time logging** — records arrival, departure, and time stayed.
  A student is only marked "left" after 5 minutes unseen, so short breaks
  (washroom, etc.) don't log them out.
- **Focus insight** — periodically checks if a student appears to be working or
  distracted (phone, chatting, looking away); shows it live and logs it.
- **Simple reports** — everything written to CSV, easy to open in Excel.

## How it works

1. **YOLOv8** detects people in the frame (works even when a face is turned away).
2. **Face recognition** (OpenCV LBPH) identifies *who* each person is.
3. Presence is tracked; entry/exit is logged.
4. Every ~12 seconds per student, the cropped view (body + desk) is sent to a
   **Groq vision model** which returns focused / distracted.
5. Labels are smoothed to avoid flip-flopping, and saved to CSV.

## Built with

Python · OpenCV (`opencv-contrib-python`) · Ultralytics YOLOv8 · Groq API · NumPy

## Output files

**attendance.csv** — `name, date, entry_time, exit_time, duration_seconds`
**focus.csv** — `name, timestamp, state, confidence, reason`

## Tuning (config.py)

| Setting | Meaning |
|---|---|
| `CAMERA_SOURCE` | `0` = laptop webcam. For school cameras use an RTSP URL. |
| `ABSENCE_TIMEOUT_SEC` | Seconds unseen before logout (default 300 = 5 min). |
| `FOCUS_INTERVAL_SEC` | How often each student is checked (default 12). |
| `RECOG_THRESHOLD` | Face-match strictness (lower = stricter). |
| `YOLO_MODEL` | `yolov8s.pt` (accurate) or `yolov8n.pt` (faster). |
| `FOCUS_FLIP_READINGS` *(track.py)* | Readings needed to change the label. `1` = instant, `2` = steadier. |
| `FOCUS_MIN_CONFIDENCE` *(track.py)* | Ignore focus readings below this confidence. |

## Moving to the school's cameras

In `config.py`, set the camera to the camera's RTSP stream:

```python
CAMERA_SOURCE = "rtsp://user:pass@CAMERA_IP:554/stream1"
```

Everything else stays the same.

## Troubleshooting

- **`[focus] NO Groq API key found`** — your key isn't set. Redo Step 5 and
  reopen the terminal.
- **Known student shows as "Unknown"** — raise `RECOG_THRESHOLD` in `config.py`,
  or re-enroll with clearer photos.
- **Video feels laggy** — set `YOLO_MODEL = "yolov8n.pt"` in `config.py`.
- **`No module named cv2` / `ultralytics`** — rerun `pip install -r requirements.txt`.

## Responsible use

This system uses **face recognition on students (minors)** and records an
AI-generated "focus" signal. Before using it with real students:

- Get **parental / school consent**.
- Store face data and CSV logs **securely**, with a clear **retention policy**
  and access limited to authorised staff.
- Treat the focus label as an **approximate signal to help teachers**, not a
  definitive judgement — the AI can be wrong (e.g. a student thinking with eyes
  off-screen may read as "distracted").

## Roadmap / future ideas

- **Smart inventory tracking** — detect when a component/tool is taken and
  whether it's returned when unused, to reduce lost equipment.
- Multi-frame focus judgement (pattern over seconds, not one snapshot).
- Daily per-student summary report (time in lab + focus split).

## License

MIT — see [LICENSE](LICENSE).
