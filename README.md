# NHA-5-177: Real-Time Driver Monitoring

A webcam dashboard that watches a driver and warns about drowsiness, looking away and distraction (phone use, turning). When a session ends it saves a log, a PDF report and a driver rating.

> Experimental. Not a validated safety device. Test only while parked.

---

## How to start the app

### Requirements

- Python **3.12** (developed and tested on 3.12.10)
- A webcam, facing the driver at **eye level**
- Good, even lighting (the app warns when the image is too dark or too bright)

### Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- On a Linux server (for example Streamlit Cloud) the apt packages in `packages.txt` are also needed: `sudo xargs apt install -y < packages.txt`. Windows and macOS do not need them.
- `scikit-learn` must stay at the pinned version, because the saved models were created with it.
- `models/` must contain these three files:
  - `face_landmarker.task`
  - `sleepy_state_model_v1.pkl`
  - `distraction_baseline_v1.pt`

  `.pt` files are git-ignored, so add the YOLO weights with `git add -f models/distraction_baseline_v1.pt` before pushing or deploying.

### Run

```bash
streamlit run streamlit_app.py
```

Open the address shown (default http://localhost:8501) and allow camera access in the browser.

### First use

1. Type a **driver ID** in the sidebar (used in the report and file names). Optionally pick the driver's **KSS** (1 = very alert, 9 = very sleepy) before the drive.
2. Press **START**. **Face check**: keep your face centred and visible for 2 s.
3. **Calibration**: about 30 s of normal posture with eyes open. This sets your personal eye-open baseline, frontal head pose and resting `p(drowsy)`. It can be restarted from the sidebar.
4. **Monitoring**: alerts, gauges and charts appear. The `p(drowsy)` gauge stays empty for roughly the first minute while its 60 s window fills.
5. Press **STOP**. The session report appears under the video and is also saved (see below).

### Frame rate

The camera is asked for 15 fps. Eye-closure timing is computed from real frame timestamps, so no frame rate is assumed. If the processed rate falls below **12 fps** (slow computer, other apps, YOLO on a weak CPU), `p(drowsy)` is paused and a warning is shown, because blink timing would no longer be comparable with the training data. The rule-based alerts keep running. If this happens, turn off the behaviour model in the sidebar or close other programs. The achieved fps is shown under the status panel and stored in every log row.

---

## Alert levels

Levels and alerts are unchanged. Only the **caution** levels depend on the driver.

| Level | Colour | Trigger |
|---|---|---|
| OK | green | nothing below is active |
| Caution | orange | `p(drowsy)` >= driver baseline + delta (default delta 0.25) |
| Elevated risk | orange | `p(drowsy)` >= driver baseline + 1.6 x delta |
| Warning | orange | looking away (left/right 1.0 s, down 0.8 s, up 1.5 s) or yawning (MAR > 0.50 for 2.5 s) |
| **Alert** | red + beep | microsleep (eyes closed 1.5 s), eyes off road (left/right 2.0 s, down 1.5 s, up 2.5 s), distracted (phone 1.5 s, turning 2.5 s, confidence >= 0.70), driver not visible (3 s), or PERCLOS >= 15% over 60 s held 3 s |

`p(drowsy)` only raises the orange caution levels. Red alerts come only from the rule-based timers.

### Threshold calibration with our own driver data

The baseline `p(drowsy)` is measured in each driver's own 30 s calibration, and the caution level is that baseline plus a delta. The delta (0.25), the `p(drowsy)` offsets, the PERCLOS alert level (15%) and the timer lengths are **starting values**. The plan is to record sessions from our own drivers (the report CSVs below, with the KSS entered before each drive), and fit these thresholds on that data from a chosen false-alarm budget, for example "at most N alerts per hour for an alert driver". Until then they are not validated.

---

## Session report (saved when you press STOP)

Each session writes a folder `sessions/<timestamp>_<driver>/` (git-ignored), and the same files are offered as downloads in the app:

| File | Content |
|---|---|
| `session_log.csv` | 5 Hz log: time, relative eye openness, blink score, MAR, yaw/pitch, PERCLOS, `p(drowsy)`, face found, brightness, fps, and one probability column per behaviour class |
| `session_events.csv` | every caution, warning and alert with its time, `p(drowsy)` and PERCLOS |
| `session_report.pdf` | rating, drowsiness and attention tables, timelines of `p(drowsy)`, PERCLOS and eye openness with the events marked, where the driver looked, behaviour shares |
| `session_summary.json` | all summary numbers, score and settings, for later analysis |

**Driver rating.** A simple score from 0 to 100 defined by the team: it starts at 100 and loses points for the share of time with raised `p(drowsy)` (drowsiness score) and for microsleeps, yawns, drowsy alerts, looking away, phone use and driver-not-visible events per hour (attention score). The overall score is the average of the two, graded A (90+), B (75+), C (60+), D. Rates use at least 10 minutes of duration, and shorter sessions are marked "indicative". The weights are in `session_report.py` (`SCORE_WEIGHTS`) and are **not validated**.

The log is 5 Hz, so it records eye closures of 0.4 s or longer, not every ordinary blink.

The same report can be built during a drive from the **Session** tab. It needs `reportlab` and `matplotlib` for the PDF. Without them the CSV files are still saved.

---

## Model architecture

### Live pipeline

```
Camera frame (480x360 @ ~15 fps)
   |
   +--> brightness normalisation (gamma + contrast equalisation)
   |
   +--> MediaPipe FaceLandmarker ---> EAR, MAR, blink score, head pose (yaw, pitch in degrees)
   |         |
   |         +--> rule engine: microsleep, yawn, looking away, PERCLOS, driver not visible --> alerts
   |         |
   |         +--> 60 s window of eye features (7) --> Logistic Regression --> p(drowsy) --> caution
   |
   +--> every 5th frame --> YOLOv8n-cls (separate thread) --> class + confidence
   |         |
   |         +--> distraction timer (confidence >= 0.70, held 1.5 s or 2.5 s) --> red alert
   |
   +--> 5 Hz log --> end of session --> CSV, PDF report, rating
```

### 1. Face landmarks and rules

- Detector: `face_landmarker.task` (MediaPipe FaceLandmarker), which also returns blink scores and a head-pose matrix.
- `EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)`, averaged over both eyes.
- `MAR = |lip_top(13) - lip_bottom(14)| / |lip_left(78) - lip_right(308)|`.
- Head direction: yaw and pitch in degrees from the pose matrix, relative to the pose recorded during calibration (limit 30 degrees).
- Personal calibration (about 30 s): the 90th percentile of EAR is the open-eye baseline and the 3rd percentile is the blink trough. The closed-eye threshold is relative to the baseline and limited to 0.20 to 0.35 (default 0.30).

### 2. Drowsiness classifier (`sleepy_state_model_v1.pkl`)

- Trained on the DROZY dataset to separate sleepy sessions (the driver's KSS rating is 7 or more) from rested ones. DROZY is small (14 subjects, up to 3 tests each, 35 usable sessions in our analysis), so the model is a first version and its output is used only as a soft caution.
- Saved as a joblib dictionary: `model` (scikit-learn `Pipeline`: `SimpleImputer` -> `StandardScaler` -> `LogisticRegression`, C = 0.1) and `features` (the 7 feature names).
- Input: 7 eye features from the last 60 s of valid frames: `perclos`, `ear_mean`, `ear_std`, `blink_rate`, `mean_blink_dur`, `max_blink_dur`, `micro_frac` (share of time in closures of 500 ms or more).
- EAR is divided by a personal baseline, the 90th percentile of EAR during calibration. A frame counts as closed when relative EAR is below 0.30. Blink statistics use real timestamps, and a gap longer than 0.3 s (face lost or looking away) breaks a closure so it cannot bridge the gap.
- The window needs a 50 s span and at least 60% valid coverage. `p(drowsy)` is recomputed every 5 s, and only when the processed frame rate is at least 12 fps.
- Output: `predict_proba`, the probability that the last minute looks like a sleepy session. Its caution level is the driver's calibrated baseline plus a delta (see above).

### 3. Behaviour classifier (`distraction_baseline_v1.pt`)

- Ultralytics **YOLOv8n-cls**, fine-tuned from the pretrained `yolov8n-cls.pt` (ImageNet backbone: convolution stem, C2f blocks and a `Classify` head).
- 5 output classes (index order): `other_activities`, `safe_driving`, `talking_phone`, `texting_phone`, `turning`.
- Training: 30 epochs, image size 224, batch 32, AdamW, early stopping with patience 10, on 7,276 images from the Dhaka multi-class driver-behaviour set.
- Dhaka has no driver IDs, so the train/validation split cannot be made by driver. Images of the same driver can appear on both sides, and the reported 95.8% accuracy is probably optimistic. It has not been tested on front-webcam clips of new drivers.
- The StateFarm dataset was considered but not used: it is filmed from the side, and our camera is in front of the driver, so it cannot be used.
- Runs on every 5th frame in its own thread; the latest class and confidence are held until the next prediction. Only `talking_phone`, `texting_phone` and `turning` can raise an alarm, and only when held above 0.70 confidence for 1.5 s (phone) or 2.5 s (turning).