"""Live driver monitor: eye closure + yawn + head direction + phone/behaviour (YOLO) + p(drowsy).

Run from the project root or the demo folder:   python demo/live_eye_alarm.py
Needs: mediapipe, opencv-python, numpy, pandas, joblib, scikit-learn, ultralytics (+ torch).
Model files are searched in the demo folder first, then in ../models:
  face_landmarker.task, best_rt_regressor_10s.pkl, distraction_baseline_v1.pt (or best.pt)

Keys:  q = quit | r = redo face check + calibration | t = YOLO self-test (checks the phone model)

EXPERIMENTAL demo, NOT a validated safety device. Test only while PARKED.
"""
import os, sys, time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import joblib
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    import winsound
except ImportError:
    winsound = None

# ------------------------------- files -------------------------------
HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE.parent / "models"


def find_file(*names):
    """First existing file among `names`, looking next to this script, then in ../models."""
    for folder in (HERE, MODELS_DIR):
        for n in names:
            p = folder / n
            if p.exists():
                return p
    return None


FACE_MODEL_PATH = find_file("face_landmarker.task")
ML_MODEL_PATH = find_file("best_rt_regressor_10s.pkl")
YOLO_PATH = find_file("distraction_baseline_v1.pt", "best.pt")

# ------------------------------- settings -------------------------------
CAM_INDEX = 0
CAM_W, CAM_H = 1280, 720

# face check
FACE_STABLE_S = 2.0
MIN_FACE_W, MAX_FACE_W = 0.12, 0.60
CENTER_TOL = 0.30

# calibration
CALIB_S = 30.0
CALIB_SKIP_S = 1.0
CALIB_TIMEOUT_S = 90.0

# personal closed-eye threshold: closed if EAR < closed_rel * baseline
CLOSED_REL_MIN, CLOSED_REL_MAX, CLOSED_REL_DEFAULT = 0.20, 0.35, 0.30
BLINK_FRACTION = 0.15

# head orientation
PITCH_CONFIRM_DEG = 15.0
AWAY_YAW_DEG = 30.0
AWAY_PITCH_DEG = 30.0
NOT_VISIBLE_ALERT_S = 3.0

# Looking away: seconds before a WARNING (orange, no beep) and an ALERT (red + beep).
# A quick mirror check stays under the warning time and triggers nothing.
# Down is shorter because looking down usually means a phone or the lap.
AWAY_WARN_S = {"left": 1.0, "right": 1.0, "down": 0.8, "up": 1.5}
AWAY_ALERT_S = {"left": 2.0, "right": 2.0, "down": 1.5, "up": 2.5}
# If the on-screen "look:" label says RIGHT when you look left (or DOWN when you look up),
# flip the matching flag below.
YAW_POSITIVE_IS_RIGHT = True
PITCH_POSITIVE_IS_DOWN = True

# eye-closure & yawn rules
PERCLOS_WIN_S = 60.0
PERCLOS_ALERT = 0.15
PERCLOS_HOLD_S = 3.0
PERCLOS_MIN_DATA_S = 30.0
RECOVER_S = 3.0
MICROSLEEP_S = 1.5
NO_FACE_WARN_S = 1.0
BEEP_EVERY_S = 2.0

YAWN_MAR_THRESH = 0.50
YAWN_TIME_S = 2.5

# distraction (YOLO behaviour classifier)
YOLO_EVERY_N = 5                  # run YOLO on every Nth frame
YOLO_CONF = 0.70                  # minimum confidence to count a prediction
# seconds a behaviour must persist before the alert (per class)
DISTRACT_ALERT_S = {"talking_phone": 1.5, "texting_phone": 1.5, "turning": 2.5}
DISTRACT_CLASSES = set(DISTRACT_ALERT_S)

# YOLO self-test (key t): the driver does each behaviour and we count what the model says
SELFTEST_STEPS = [
    ("safe_driving", "Sit normally, eyes on the road"),
    ("talking_phone", "Hold a phone to your ear, like a call"),
    ("texting_phone", "Hold a phone in your hand or lap and look at it"),
    ("turning", "Turn your head to the side, like checking the back seat"),
]
SELFTEST_PREP_S = 4.0
SELFTEST_REC_S = 6.0
SELFTEST_PASS_FRAC = 0.5          # behaviour must be named in at least 50% of frames

# p(drowsy) probability thresholds
P_DROWSY_CAUTION = 0.35      # 35% probability triggers caution status
P_DROWSY_HIGH = 0.65         # 65% probability triggers elevated risk

# live ML window (time based, so it does not depend on the camera fps)
ML_WINDOW_S = 10.0
ML_MIN_SPAN_S = 8.0
ML_MIN_FRAMES = 50

# lighting
LUMA_DARK, LUMA_BRIGHT = 45, 215
LUMA_CHANGE_FRAC = 0.40
# -------------------------------------------------------------------------

R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_INNER = [13, 14, 78, 308]

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, ORANGE, YELLOW, WHITE = (0, 255, 0), (0, 0, 255), (0, 165, 255), (0, 255, 255), (255, 255, 255)
GREY = (180, 180, 180)
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def ear_from_pts(p):
    v = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return v / (2 * h + 1e-9)


def mar_from_pts(p):
    v = np.linalg.norm(p[0] - p[1])
    h = np.linalg.norm(p[2] - p[3])
    return v / (h + 1e-9)


def extract_live_blink_dynamics(eye_closed_list, fps=15.0):
    arr = np.array(eye_closed_list)
    is_closed = (arr == 1.0)
    runs, cur = [], 0
    for v in is_closed:
        if v:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)

    n_blinks = len(runs)
    win_s = len(arr) / fps
    blink_rate = (n_blinks / win_s) * 60.0 if win_s > 0 else 0.0
    mean_dur = (np.mean(runs) / fps) if n_blinks > 0 else 0.0
    max_dur = (np.max(runs) / fps) if n_blinks > 0 else 0.0
    return blink_rate, mean_dur, max_dur


def rt_to_p_drowsy(pred_rt_ms, lapse_thresh=500.0, scale=75.0):
    """Maps estimated reaction time (ms) to p(drowsy) via sigmoid centered at 500ms."""
    if np.isnan(pred_rt_ms):
        return np.nan
    return 1.0 / (1.0 + np.exp(-(pred_rt_ms - lapse_thresh) / scale))


def to_rotation(M):
    U, _, Vt = np.linalg.svd(np.asarray(M)[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def euler_deg(R):
    sy = np.hypot(R[0, 0], R[1, 0])
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], sy))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def enhance(frame, luma):
    x = min(max(luma / 255.0, 0.02), 0.98)
    gamma = float(np.clip(np.log(0.5) / np.log(x), 0.4, 2.5))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe.apply(cv2.LUT(lab[..., 0], lut))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def make_landmarker():
    if FACE_MODEL_PATH is None:
        sys.exit(f"Missing model file face_landmarker.task (looked in {HERE} and {MODELS_DIR})")
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(opts)


def load_yolo():
    """Returns (model, device, class_names). (None, None, []) if the file or library is missing."""
    if YOLO_PATH is None:
        print(f"Behaviour model not found (distraction_baseline_v1.pt / best.pt in {HERE} or {MODELS_DIR}).")
        print("Running without distraction (phone) detection.")
        return None, None, []
    try:
        import torch
        from ultralytics import YOLO
        model = YOLO(str(YOLO_PATH))
        if getattr(model, "task", "classify") != "classify":
            print(f"WARNING: {YOLO_PATH.name} is a '{model.task}' model, this script needs a classifier.")
            return None, None, []
        device = 0 if torch.cuda.is_available() else "cpu"
        names = [model.names[i] for i in sorted(model.names)]
        print(f"Loaded behaviour model {YOLO_PATH} on device: {device}")
        print("  model classes:", names)
        missing = [c for c in DISTRACT_CLASSES if c not in names]
        if missing:
            print("  WARNING: alert classes not in this model, they will never fire:", missing)
        return model, device, names
    except Exception as e:
        print(f"Failed to load YOLO model: {e}")
        return None, None, []


def run_yolo(model, device, frame):
    """Class probabilities for one raw BGR frame, plus the time it took in ms."""
    t0 = time.time()
    r = model.predict(frame, imgsz=224, device=device, verbose=False)[0]
    probs = r.probs.data.cpu().numpy()
    return probs, (time.time() - t0) * 1000.0


class Sensor:
    def __init__(self, cap, landmarker):
        self.cap, self.lm = cap, landmarker
        self.t0 = time.time()
        self.last_ts = -1
        self.luma_ema = None
        self.last_box = None
        self.last_seen = None
        self.ear_hist = deque(maxlen=3)

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None, None
        now = time.time()
        H, W = frame.shape[:2]
        luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        self.luma_ema = luma if self.luma_ema is None else 0.9 * self.luma_ema + 0.1 * luma
        enh = enhance(frame, self.luma_ema)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(enh, cv2.COLOR_BGR2RGB))
        ts = max(int((now - self.t0) * 1000), self.last_ts + 1)
        self.last_ts = ts
        res = self.lm.detect_for_video(img, ts)
        m = dict(found=False, now=now, W=W, H=H, luma=self.luma_ema, ear=np.nan, mar=np.nan, blink=np.nan,
                 R=None, box=None, eye_pts=None, mouth_pts=None, face_w=np.nan)
        if res.face_landmarks:
            pts = np.array([[l.x * W, l.y * H] for l in res.face_landmarks[0]])
            x1, y1 = pts.min(axis=0); x2, y2 = pts.max(axis=0)
            ear = (ear_from_pts(pts[L_EYE]) + ear_from_pts(pts[R_EYE])) / 2
            mar = mar_from_pts(pts[MOUTH_INNER])
            self.ear_hist.append(ear)
            m.update(found=True, box=(int(x1), int(y1), int(x2), int(y2)), face_w=(x2 - x1) / W,
                     ear=float(np.median(self.ear_hist)), mar=mar,
                     eye_pts=pts[L_EYE + R_EYE].astype(int),
                     mouth_pts=pts[MOUTH_INNER].astype(int))
            if res.face_blendshapes:
                sc = {c.category_name: c.score for c in res.face_blendshapes[0]}
                m["blink"] = (sc.get("eyeBlinkLeft", np.nan) + sc.get("eyeBlinkRight", np.nan)) / 2
            if res.facial_transformation_matrixes:
                m["R"] = to_rotation(res.facial_transformation_matrixes[0])
            self.last_box, self.last_seen = m["box"], now
        else:
            self.ear_hist.clear()
        return frame, m


def put(frame, text, y, color=WHITE, scale=0.7):
    cv2.putText(frame, text, (12, y), FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (12, y), FONT, scale, color, 2, cv2.LINE_AA)


def put_at(frame, text, x, y, color=WHITE, scale=0.5):
    cv2.putText(frame, text, (x, y), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def draw_models_panel(frame, chips, names, probs, ms):
    """Top-right panel: which models are running, and the live YOLO class probabilities."""
    H, W = frame.shape[:2]
    rows = len(chips) + ((1 + len(names)) if probs is not None else 0)
    pw, ph = 340, 20 + 22 * rows
    x0, y0 = W - pw - 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    x, y = x0 + 10, y0 + 24
    tags = {"on": ("[ ON ]", GREEN), "warm": ("[WARM]", YELLOW), "off": ("[ OFF]", RED)}
    for label, state in chips:
        tag, col = tags[state]
        put_at(frame, f"{tag} {label}", x, y, col, 0.5)
        y += 22
    if probs is not None:
        put_at(frame, f"behavior probabilities  (YOLO {ms:.0f} ms)", x, y, YELLOW, 0.5)
        y += 22
        top = int(np.argmax(probs))
        for i, n in enumerate(names):
            bar_w = int(120 * float(probs[i]))
            col = ORANGE if n in DISTRACT_CLASSES else GREEN
            put_at(frame, n[:16], x, y, WHITE if i == top else GREY, 0.45)
            cv2.rectangle(frame, (x + 140, y - 11), (x + 140 + bar_w, y - 2), col, -1)
            put_at(frame, f"{float(probs[i]) * 100:.0f}%", x + 268, y, WHITE if i == top else GREY, 0.45)
            y += 22


def draw_box(frame, sensor, m, color, label=""):
    if m["found"]:
        x1, y1, x2, y2 = m["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if label:
            cv2.putText(frame, label, (x1, max(y1 - 8, 14)), FONT, 0.6, color, 2, cv2.LINE_AA)
    elif sensor.last_box is not None:
        x1, y1, x2, y2 = sensor.last_box
        lost = m["now"] - sensor.last_seen
        cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 2)
        cv2.putText(frame, f"FACE LOST {lost:.1f}s", (x1, max(y1 - 8, 14)),
                    FONT, 0.7, RED, 2, cv2.LINE_AA)


def lighting_msg(luma, luma_base=None):
    if luma < LUMA_DARK:
        return "TOO DARK - add light on your face", RED
    if luma > LUMA_BRIGHT:
        return "TOO BRIGHT - avoid glare / sun behind you", RED
    if luma_base and abs(luma - luma_base) / luma_base > LUMA_CHANGE_FRAC:
        return "Lighting changed since calibration - press r (parked)", ORANGE
    return None, None


def run_yolo_selftest(cap, yolo, device, names):
    """Guided check: the driver performs each behaviour, we count what the model names.
    Returns a list of result dicts, or None if cancelled (q) or the camera failed."""
    rows = []
    total = len(SELFTEST_STEPS)
    for i, (expected, instruction) in enumerate(SELFTEST_STEPS, 1):
        counts = {n: 0 for n in names}
        n_pred, frame_i, probs = 0, 0, None
        t_start = time.time()
        while True:
            ok, frame = cap.read()
            el = time.time() - t_start
            if not ok:
                if el > 30:
                    return None
                continue
            if el >= SELFTEST_PREP_S + SELFTEST_REC_S:
                break
            recording = el >= SELFTEST_PREP_S
            frame_i += 1
            if frame_i % 2 == 0:
                probs, _ = run_yolo(yolo, device, frame)      # raw frame, before any drawing
                if recording:
                    counts[names[int(np.argmax(probs))]] += 1
                    n_pred += 1
            if recording:
                head, hcol = f"RECORDING {SELFTEST_PREP_S + SELFTEST_REC_S - el:.1f}s", RED
            else:
                head, hcol = f"GET READY {SELFTEST_PREP_S - el:.1f}s", YELLOW
            put(frame, f"SELF-TEST {i}/{total}: {instruction}", 30, YELLOW, 0.7)
            put(frame, head, 62, hcol, 0.8)
            if probs is not None:
                top = int(np.argmax(probs))
                put(frame, f"model says: {names[top]} ({float(probs[top]):.2f})", 94, WHITE, 0.7)
                draw_models_panel(frame, [("Behavior model (YOLO)", "on")], names, probs, 0.0)
            cv2.imshow("eye alarm", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None
        frac = {n: (counts[n] / n_pred if n_pred else 0.0) for n in names}
        rows.append(dict(expected=expected, n_frames=n_pred, frac=frac,
                         passed=frac.get(expected, 0.0) >= SELFTEST_PASS_FRAC))
    return rows


def show_selftest_results(rows, names):
    canvas = np.zeros((720, 1280, 3), np.uint8)
    put(canvas, "YOLO SELF-TEST RESULT  (press any key to go back)", 40, YELLOW, 0.9)
    y = 95
    print("\nYOLO SELF-TEST")
    for r in rows:
        got = r["frac"].get(r["expected"], 0.0)
        others = sorted(((f, n) for n, f in r["frac"].items() if n != r["expected"]), reverse=True)
        confused = ""
        if not r["passed"] and others and others[0][0] > 0:
            confused = f"  | mostly called {others[0][1]} ({others[0][0] * 100:.0f}%)"
        txt = (f"{r['expected']:14s} named in {got * 100:3.0f}% of {r['n_frames']:3d} frames  ->  "
               f"{'PASS' if r['passed'] else 'FAIL'}{confused}")
        print("  " + txt)
        put(canvas, txt, y, GREEN if r["passed"] else RED, 0.65)
        y += 42
    phones = [r for r in rows if r["expected"] in ("talking_phone", "texting_phone")]
    ok = bool(phones) and all(r["passed"] for r in phones)
    verdict = ("Phone detection WORKS in this setup" if ok
               else "Phone detection is NOT reliable in this setup (see FAIL rows)")
    print("  " + verdict)
    put(canvas, verdict, y + 25, GREEN if ok else ORANGE, 0.9)
    out = HERE / "yolo_selftest.csv"
    pd.DataFrame([{"expected": r["expected"], "n_frames": r["n_frames"], "passed": r["passed"],
                   **{f"frac_{n}": r["frac"][n] for n in names}} for r in rows]).to_csv(out, index=False)
    print("  saved", out)
    cv2.imshow("eye alarm", canvas)
    while cv2.waitKey(50) == -1:
        pass


def wait_for_face(sensor):
    stable_since = None
    while True:
        frame, m = sensor.read()
        if frame is None:
            continue
        msg, ok = "Looking for your face...", False
        if m["found"]:
            cx = (m["box"][0] + m["box"][2]) / 2 / m["W"]
            if m["face_w"] < MIN_FACE_W:
                msg = "Move camera closer / face bigger in frame"
            elif m["face_w"] > MAX_FACE_W:
                msg = "Camera too close"
            elif abs(cx - 0.5) > CENTER_TOL:
                msg = "Center your face in the frame"
            else:
                ok, msg = True, "Face OK - sit in your driving position, look at the road"
        stable_since = (stable_since or m["now"]) if ok else None
        held = (m["now"] - stable_since) if stable_since else 0.0
        draw_box(frame, sensor, m, GREEN if ok else YELLOW)
        put(frame, "STEP 1/2: FACE CHECK", 30, YELLOW, 0.8)
        put(frame, f"{msg}  ({held:.1f}/{FACE_STABLE_S:.0f}s)", 62, GREEN if ok else ORANGE, 0.6)
        lm, lc = lighting_msg(m["luma"])
        if lm:
            put(frame, lm, 94, lc, 0.6)
        cv2.imshow("eye alarm", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False
        if held >= FACE_STABLE_S:
            return True


def calibrate(sensor):
    ears, blinks, widths, lumas, rots = [], [], [], [], []
    valid_t, prev_t, start = 0.0, None, time.time()
    while valid_t < CALIB_S:
        frame, m = sensor.read()
        if frame is None:
            continue
        now = m["now"]
        if now - start > CALIB_TIMEOUT_S:
            print("Calibration timed out. Check lighting and position.")
            return "retry"
        dt = min(now - prev_t, 0.2) if prev_t else 0.0
        prev_t = now
        if m["found"] and m["R"] is not None and now - start > CALIB_SKIP_S:
            valid_t += dt
            ears.append(m["ear"]); blinks.append(m["blink"])
            widths.append(m["face_w"]); lumas.append(m["luma"]); rots.append(m["R"])
        draw_box(frame, sensor, m, GREEN, "calibrating")
        put(frame, "STEP 2/2: CALIBRATION - look at the road ahead, eyes open, blink normally", 30, YELLOW, 0.6)
        put(frame, f"progress {min(valid_t / CALIB_S, 1) * 100:3.0f}%", 62)
        lm, lc = lighting_msg(m["luma"])
        if lm:
            put(frame, lm, 94, lc, 0.6)
        cv2.imshow("eye alarm", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return None

    ears = np.array(ears)
    base = float(np.percentile(ears, 90))
    trough = float(np.percentile(ears, 3))
    spread = base - trough
    if spread < 0.25 * base:
        closed_rel, note = CLOSED_REL_DEFAULT, "few blinks seen, using default threshold"
    else:
        closed_rel = float(np.clip((trough + BLINK_FRACTION * spread) / base, CLOSED_REL_MIN, CLOSED_REL_MAX))
        note = "threshold set from your blink depth"
    blinks = np.array(blinks, dtype=float)
    blinks = blinks[~np.isnan(blinks)]
    blink_confirm = float(np.clip((np.percentile(blinks, 95) if len(blinks) else 0.3) + 0.25, 0.40, 0.70))
    R_base = to_rotation(np.mean(rots, axis=0))
    prof = dict(base_ear=base, trough=trough, closed_rel=closed_rel, blink_confirm=blink_confirm,
                R_base=R_base, face_w=float(np.median(widths)), luma=float(np.median(lumas)))
    print("PERSONAL PROFILE:")
    for k, v in prof.items():
        if k != "R_base":
            print(f"  {k:14s} {v:.3f}")
    print("  note:", note)
    return prof


def setup(sensor):
    while True:
        if not wait_for_face(sensor):
            return None
        prof = calibrate(sensor)
        if prof is None:
            return None
        if prof != "retry":
            return prof


def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        sys.exit("Cannot open the webcam. Check CAM_INDEX and close other apps using the camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    print("Camera resolution:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    landmarker = make_landmarker()
    sensor = Sensor(cap, landmarker)

    ml_regressor = None
    if ML_MODEL_PATH is not None:
        try:
            ml_regressor = joblib.load(ML_MODEL_PATH)
            print(f"Loaded drowsiness regressor: {ML_MODEL_PATH}")
        except Exception as e:
            print(f"Failed to load ML model: {e}")
    else:
        print(f"best_rt_regressor_10s.pkl not found in {HERE} or {MODELS_DIR}. Running rule-based alarms only.")

    yolo, yolo_dev, yolo_names = load_yolo()
    n_cls = len(yolo_names)

    prof = setup(sensor)
    if prof is None:
        return

    samples_60s = deque()
    buffer_10s = deque()          # time-based window of valid frames

    closed_since = perclos_high_since = no_face_since = away_since = open_since = yawn_high_since = None
    distract_since = distract_cls = None
    drowsy_latched = False
    last_beep = 0.0
    frame_i = 0
    last_frame_t, fps = None, 0.0
    beh_cls, beh_conf = "safe_driving", 0.0
    beh_probs, beh_ms = None, 0.0
    beh_counts = {n: 0 for n in yolo_names}
    log = []

    while True:
        frame, m = sensor.read()
        if frame is None:
            continue
        now = m["now"]
        if last_frame_t is not None and now > last_frame_t:
            inst = 1.0 / (now - last_frame_t)
            fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst
        last_frame_t = now
        state, color, rel, valid, away = "OK", GREEN, np.nan, False, False
        dyaw = dpitch = np.nan
        away_dir = None

        # ---- behaviour (distraction) model, every Nth frame, on the raw frame ----
        frame_i += 1
        if yolo is not None and frame_i % YOLO_EVERY_N == 0:
            try:
                beh_probs, beh_ms = run_yolo(yolo, yolo_dev, frame)
                top = int(np.argmax(beh_probs))
                beh_cls, beh_conf = yolo_names[top], float(beh_probs[top])
                beh_counts[beh_cls] += 1
            except Exception as e:
                print(f"YOLO inference failed, disabling it: {e}")
                yolo, beh_probs = None, None
                beh_cls, beh_conf = "safe_driving", 0.0
        is_distract = (beh_cls in DISTRACT_CLASSES) and (beh_conf >= YOLO_CONF)
        if not is_distract:
            distract_since = distract_cls = None
        elif beh_cls != distract_cls:          # new behaviour: restart its own timer
            distract_cls, distract_since = beh_cls, now

        if not m["found"]:
            closed_since = away_since = yawn_high_since = None
            no_face_since = no_face_since or now
            if now - no_face_since >= NO_FACE_WARN_S:
                state, color = "FACE LOST (not counted)", RED
        else:
            no_face_since = None
            rel = m["ear"] / prof["base_ear"]
            if m["R"] is not None:
                dyaw, dpitch, _ = euler_deg(prof["R_base"].T @ m["R"])
                yaw_r, pitch_r = abs(dyaw) / AWAY_YAW_DEG, abs(dpitch) / AWAY_PITCH_DEG
                away = yaw_r > 1.0 or pitch_r > 1.0
                if away:
                    if yaw_r >= pitch_r:
                        away_dir = "right" if (dyaw > 0) == YAW_POSITIVE_IS_RIGHT else "left"
                    else:
                        away_dir = "down" if (dpitch > 0) == PITCH_POSITIVE_IS_DOWN else "up"
            if away:
                state, color = f"LOOKING {away_dir.upper()} (eyes not counted)", ORANGE
                closed_since = yawn_high_since = None
                away_since = away_since or now
            else:
                away_since = None
                valid = True

        pitched = valid and not np.isnan(dpitch) and abs(dpitch) > PITCH_CONFIRM_DEG
        closed = valid and rel < prof["closed_rel"]
        if closed and pitched:
            closed = bool(m["blink"] >= prof["blink_confirm"])

        if valid:
            samples_60s.append((now, closed))
            buffer_10s.append({
                't': now,
                'ear_rel': rel,
                'eye_closed': float(closed),
                'mar': m['mar']
            })
            closed_since = (closed_since or now) if closed else None

            if m["mar"] > YAWN_MAR_THRESH:
                yawn_high_since = yawn_high_since or now
            else:
                yawn_high_since = None

        open_since = (open_since or now) if (valid and not closed) else None

        while samples_60s and now - samples_60s[0][0] > PERCLOS_WIN_S:
            samples_60s.popleft()
        while buffer_10s and now - buffer_10s[0]['t'] > ML_WINDOW_S:
            buffer_10s.popleft()

        if drowsy_latched and open_since is not None and now - open_since >= RECOVER_S:
            drowsy_latched = False
            samples_60s.clear()
            perclos_high_since = None

        closed_t = total_t = 0.0
        prev = None
        for t, c in samples_60s:
            if prev is not None:
                dt = min(t - prev[0], 0.2)
                total_t += dt
                closed_t += dt if prev[1] else 0.0
            prev = (t, c)
        perclos = closed_t / total_t if total_t > 0 else 0.0

        # Live ML Inference & Probability Mapping
        pred_rt_ms = np.nan
        p_drowsy = np.nan
        if ml_regressor is not None and len(buffer_10s) >= ML_MIN_FRAMES:
            span = buffer_10s[-1]['t'] - buffer_10s[0]['t']
            if span >= ML_MIN_SPAN_S:
                live_fps = (len(buffer_10s) - 1) / span
                buf_df = pd.DataFrame(list(buffer_10s))
                blink_rate, mean_blink_dur, max_blink_dur = extract_live_blink_dynamics(
                    buf_df['eye_closed'], fps=live_fps)

                live_feats = pd.DataFrame([{
                    'perclos': buf_df['eye_closed'].mean(),
                    'ear_mean': buf_df['ear_rel'].mean(),
                    'ear_std': buf_df['ear_rel'].std(),
                    'blink_rate': blink_rate,
                    'mean_blink_dur': mean_blink_dur,
                    'max_blink_dur': max_blink_dur
                }])

                pred_log_rt = ml_regressor.predict(live_feats)[0]
                pred_rt_ms = np.exp(pred_log_rt)
                p_drowsy = rt_to_p_drowsy(pred_rt_ms)

        # Alarm Evaluations
        alert = None
        yawn_alert = (yawn_high_since is not None) and ((now - yawn_high_since) >= YAWN_TIME_S)

        if closed_since is not None and now - closed_since >= MICROSLEEP_S:
            alert = "MICROSLEEP: eyes closed"
        elif away_since is not None and now - away_since >= AWAY_ALERT_S[away_dir]:
            alert = f"EYES OFF ROAD: {away_dir.upper()} {now - away_since:.1f}s"
        elif distract_since is not None and now - distract_since >= DISTRACT_ALERT_S[distract_cls]:
            alert = f"DISTRACTED: {distract_cls}"
        elif no_face_since is not None and now - no_face_since >= NOT_VISIBLE_ALERT_S:
            alert = "DRIVER NOT VISIBLE"

        perclos_hot = total_t >= PERCLOS_MIN_DATA_S and perclos >= PERCLOS_ALERT
        if perclos_hot:
            perclos_high_since = perclos_high_since or now
            if now - perclos_high_since >= PERCLOS_HOLD_S:
                drowsy_latched = True
        else:
            perclos_high_since = None

        if alert is None and drowsy_latched:
            alert = "DROWSY: high eye-closure"

        # Multi-Stage Warning Hierarchy using p(drowsy)
        if alert:
            state, color = alert, RED
            if now - last_beep > BEEP_EVERY_S:
                last_beep = now
                winsound.Beep(1200, 300) if winsound else print("\a", end="", flush=True)
        elif away_since is not None and now - away_since >= AWAY_WARN_S[away_dir]:
            state, color = f"WARNING: looking {away_dir} {now - away_since:.1f}s", ORANGE
        elif yawn_alert:
            state, color = f"WARNING: YAWNING DETECTED (MAR {m['mar']:.2f})", ORANGE
        elif not np.isnan(p_drowsy) and p_drowsy >= P_DROWSY_CAUTION:
            state, color = f"CAUTION: High Risk | p(drowsy) = {p_drowsy*100:.0f}%", ORANGE
        else:
            p_str = f"{p_drowsy*100:.0f}%" if not np.isnan(p_drowsy) else "Calibrating..."
            state, color = f"OK | p(drowsy) = {p_str}", GREEN

        draw_box(frame, sensor, m, RED if alert else (ORANGE if color == ORANGE else GREEN), "face")
        if m["found"]:
            for (x, y) in m["eye_pts"]:
                cv2.circle(frame, (int(x), int(y)), 2, RED if closed else GREEN, -1)
            for (x, y) in m["mouth_pts"]:
                cv2.circle(frame, (int(x), int(y)), 2, ORANGE if yawn_alert else YELLOW, -1)

        away_txt = f"{away_dir} {now - away_since:.1f}s" if away_since is not None else "ahead"
        put(frame, f"state: {state}", 30, color, 0.75)
        put(frame, (f"rel {rel:.2f} (closed < {prof['closed_rel']:.2f})  MAR {m['mar']:.2f}  "
                    f"yaw {dyaw:+.0f}  pitch {dpitch:+.0f}  look: {away_txt}") if m["found"] else "no face", 62, WHITE, 0.6)

        p_disp = f"{p_drowsy*100:.1f}%" if not np.isnan(p_drowsy) else "N/A"
        put(frame, f"PERCLOS {perclos:.3f} | p(drowsy): {p_disp}  (Est. RT: {pred_rt_ms:.0f} ms)" if not np.isnan(pred_rt_ms) else f"PERCLOS {perclos:.3f}", 94, WHITE, 0.6)

        lm, lc = lighting_msg(m["luma"], prof["luma"])
        if lm:
            put(frame, lm, 126, lc, 0.6)

        if yolo is not None:
            put(frame, f"behavior: {beh_cls} ({beh_conf:.2f})", 158, ORANGE if is_distract else WHITE, 0.6)

        # ---- on-screen proof that each model is running ----
        chips = [
            ("Face model (MediaPipe)", "on" if m["found"] else "warm"),
            ("Drowsy model (Ridge)", "off" if ml_regressor is None else ("on" if not np.isnan(p_drowsy) else "warm")),
            ("Behavior model (YOLO)", "on" if yolo is not None else "off"),
        ]
        draw_models_panel(frame, chips, yolo_names, beh_probs if yolo is not None else None, beh_ms)
        put(frame, f"fps {fps:.0f}", frame.shape[0] - 40, GREY, 0.5)

        put(frame, "q quit | r recalibrate (parked) | t YOLO self-test (parked)", frame.shape[0] - 12, (200, 200, 200), 0.55)
        cv2.imshow("eye alarm", frame)
        extra = tuple(float(p) for p in beh_probs) if (beh_probs is not None and len(beh_probs) == n_cls) else (np.nan,) * n_cls
        log.append((now - sensor.t0, rel, m["blink"], m["mar"], dyaw, dpitch, perclos, pred_rt_ms, p_drowsy,
                    int(m["found"]), m["luma"]) + extra)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            prof = setup(sensor)
            if prof is None:
                break
            samples_60s.clear()
            buffer_10s.clear()
            drowsy_latched = False
            beh_cls, beh_conf, beh_probs = "safe_driving", 0.0, None
            closed_since = perclos_high_since = no_face_since = away_since = open_since = yawn_high_since = None
            distract_since = distract_cls = None
        if k == ord("t") and yolo is not None:
            rows = run_yolo_selftest(cap, yolo, yolo_dev, yolo_names)
            if rows is not None:
                show_selftest_results(rows, yolo_names)
            samples_60s.clear()
            buffer_10s.clear()
            drowsy_latched = False
            beh_cls, beh_conf, beh_probs = "safe_driving", 0.0, None
            closed_since = perclos_high_since = no_face_since = away_since = open_since = yawn_high_since = None
            distract_since = distract_cls = None
            last_frame_t = None

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()

    if yolo_names:
        total = sum(beh_counts.values())
        print("\nBehaviour model: what it said during this session (", total, "predictions )")
        for n in yolo_names:
            print(f"  {n:18s} {beh_counts[n]:5d}  ({100 * beh_counts[n] / total if total else 0:.0f}%)")

    arr = np.array(log, dtype=float)
    out = HERE / "live_session_log.csv"
    header = "t_s,ear_rel,blink,mar,dyaw,dpitch,perclos,pred_rt_ms,p_drowsy,face_found,luma"
    if n_cls:
        header += "," + ",".join("p_" + n for n in yolo_names)
    np.savetxt(out, arr, delimiter=",", header=header, comments="")
    print("Session log saved to", out)


if __name__ == "__main__":
    main()