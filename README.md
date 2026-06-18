# Face Recognition Based Attendance System
### Setup & Usage Guide

---

## Overview

This system uses a webcam and face recognition (via OpenCV + dlib) to automatically mark attendance. It captures face images, extracts facial features, and matches them in real time. Attendance records are stored in a local database and viewable through a web interface.

---

## Requirements

### Software
- Python 3.8 or higher
- pip (Python package installer)
- A working webcam
- Internet connection (for first-time setup only)

### Python Packages
Install all required packages by running:
```
pip install -r requirements.txt
pip install face_recognition
```

> ⚠️ **Note:** If you get errors during install, make sure your Python version is 3.8+. Some packages (like dlib) may require Microsoft C++ Build Tools on Windows.

---

## Folder Structure

| File / Folder | Description |
|---|---|
| `get_faces_from_camera_tkinter.py` | Step 1 — Captures face photos from webcam |
| `features_extraction_to_csv.py` | Step 2 — Converts photos to feature data (CSV) |
| `attendance_taker.py` | Step 3 — Runs live attendance detection |
| `app.py` | Step 4 — Flask web app to view attendance records |
| `deepface_stub.py` | Helper module for DeepFace library |
| `flask_stub.py` | Helper module for Flask library |
| `requirements.txt` | List of Python packages to install |
| `data/data_dlib/` | dlib model files (required — must be present before running) |
| `data/data_faces_from_camera/` | Where captured face photos are saved |
| `templates/` | HTML templates for the web interface |
| `attendance.db` | SQLite database — auto-created when attendance is taken |

---

## Step-by-Step Setup

### Step 0 — Verify dlib Models Are Present

Before anything else, make sure the `data/data_dlib/` folder contains these two files:
- `dlib_face_recognition_resnet_model_v1.dat`
- `shape_predictor_68_face_landmarks.dat`

If missing, download them from:
```
https://drive.google.com/drive/folders/12It2jeNQOxwStBxtagL1vvIJokoz-DL4
```

> ⚠️ **Note:** Without these files, the system will not work.

---

### Step 1 — Collect Face Data

Open CMD in the project folder and run:
```
python get_faces_from_camera_tkinter.py
```

A window will open with your webcam feed. Follow the steps in the UI:
1. **Step 2 in UI:** Type the person's name in the Name field → click **Input**
2. **Step 3 in UI:** Click **Save current face** repeatedly to capture photos

**Tips:**
- Make sure the face is clearly visible and well-lit (light should face you, not behind you)
- Capture at least 20–30 photos per person for better accuracy
- Try slight head movements (left, right, tilt) for better coverage
- Check that **"Faces in current frame"** shows `1` before saving — if it shows `0`, the face is not detected yet

---

### Step 2 — Extract Face Features

After collecting face photos, run:
```
python features_extraction_to_csv.py
```

This converts the photos into numerical facial feature data and saves it as a CSV file used for recognition.

> ⚠️ **Note:** Re-run this script every time you add new faces to the dataset.

---

### Step 3 — Take Attendance

Run the attendance taker:
```
python attendance_taker.py
```

The system will:
- Activate your webcam and detect faces in real time
- Match detected faces against the registered database
- Record the name and timestamp of each recognized person
- Display a live feed with bounding boxes and name labels

---

### Step 4 — View Attendance Records

Run the Flask web app:
```
python app.py
```

Then open your browser and go to:
```
http://127.0.0.1:5000
```

---

## Troubleshooting

| Problem | Likely Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: face_recognition` | Package not installed | Run: `pip install face_recognition` |
| `ModuleNotFoundError` for other packages | Packages not installed | Run: `pip install -r requirements.txt` |
| dlib install fails | Missing C++ build tools | Install Microsoft C++ Build Tools |
| `data/data_dlib` files missing | Models not downloaded | Download from the Google Drive link in Step 0 |
| Camera not opening | Webcam not detected | Check webcam connection; try changing camera index in script |
| "Faces in current frame" shows 0 | Poor lighting or face not visible | Improve lighting; face the light source directly |
| Face not recognized | Insufficient training data | Re-run Steps 1 & 2 with more photos and better lighting |
| `attendance.db` not found | attendance_taker not run yet | Run Step 3 at least once to create the database |

---

## Additional Notes

- This system runs entirely offline — no internet connection is needed after setup.
- The attendance database (`attendance.db`) is a local SQLite file. Do not delete it unless you want to reset all records.
- To add new people to the system, repeat Steps 1 and 2 only — you do not need to restart from scratch.
- For best recognition accuracy, re-capture photos if lighting conditions change significantly.
- Always run scripts from the **root project folder** (`Face-Recognition-Based-Attendance-System-main`), not from the nested subfolder.

---

*Original project by Arijit1080 — github.com/Arijit1080/Face-Recognition-Based-Attendance-System*