# NHA-5-177: Real-Time Driver Monitoring

A webcam dashboard that watches a driver and warns about drowsiness, looking away and distraction (phone use, turning).

> Experimental. Not a validated safety device. Test only while parked.

---

## How to start the app

### Requirements

- Python **3.11**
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
# or
python main.py
```

Open the address shown (default http://localhost:8501) and allow camera access in the browser.

### First use

1. **Face check**: keep your face centred and visible for 2 s.
2. **Calibration**: about 30 s of normal posture with eyes open. This sets your personal eye-open baseline and frontal head pose. It can be restarted from the sidebar.
3. **Monitoring**: alerts, gauges and charts appear. The `p(drowsy)` gauge stays empty for roughly the first minute while its 60 s window fills.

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
             |
             +--> distraction timer (confidence >= 0.70, held 1.5 s or 2.5 s) --> red alert
```

### 1. Face landmarks and rules

- Detector: `face_landmarker.task` (MediaPipe FaceLandmarker), which also returns blink scores and a head-pose matrix.
- `EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)`, averaged over both eyes.
- `MAR = |lip_top(13) - lip_bottom(14)| / |lip_left(78) - lip_right(308)|`.
- Head direction: yaw and pitch in degrees from the pose matrix, relative to the pose recorded during calibration.
- Personal calibration (about 30 s): the 90th percentile of EAR is the open-eye baseline and the 3rd percentile is the blink trough. The closed-eye threshold is relative to the baseline and limited to 0.20 to 0.35 (default 0.30).
- Rules produce the red alerts: microsleep (eyes closed 1.5 s), eyes off road (looking left or right 2.0 s, down 1.5 s, up 2.5 s), driver not visible (3 s), and PERCLOS of at least 15% over 60 s.

### 2. Drowsiness classifier (`sleepy_state_model_v1.pkl`)

- Trained on the DROZY dataset to separate sleepy sessions (the driver's KSS rating is 7 or more) from rested ones.
- Saved as a joblib dictionary: `model` (scikit-learn `Pipeline`: `SimpleImputer` -> `StandardScaler` -> `LogisticRegression`, C = 0.1) and `features` (the 7 feature names).
- Input: 7 eye features from the last 60 s of valid frames: `perclos`, `ear_mean`, `ear_std`, `blink_rate`, `mean_blink_dur`, `max_blink_dur`, `micro_frac` (share of time in closures of 500 ms or more).
- EAR is divided by a personal baseline, the 90th percentile of EAR during calibration. A frame counts as closed when relative EAR is below 0.30. Blink statistics use real timestamps, and a gap longer than 0.3 s (face lost or looking away) breaks a closure so it cannot bridge the gap.
- The window needs a 50 s span and at least 60% valid coverage. `p(drowsy)` is recomputed every 5 s.
- Output: `predict_proba`, the probability that the last minute looks like a sleepy session. It only raises a caution level (default 0.50, elevated risk at 0.70) and never triggers a red alarm.

### 3. Behaviour classifier (`distraction_baseline_v1.pt`)

- Ultralytics **YOLOv8n-cls**, fine-tuned from the pretrained `yolov8n-cls.pt` (ImageNet backbone: convolution stem, C2f blocks and a `Classify` head).
- 5 output classes (index order): `other_activities`, `safe_driving`, `talking_phone`, `texting_phone`, `turning`.
- Training: 30 epochs, image size 224, batch 32, AdamW, early stopping with patience 10, on 7,276 images from the Dhaka multi-class driver-behaviour set.
- Runs on every 5th frame in its own thread; the latest class and confidence are held until the next prediction. Only `talking_phone`, `texting_phone` and `turning` can raise an alarm, and only when held above 0.70 confidence for 1.5 s (phone) or 2.5 s (turning).
