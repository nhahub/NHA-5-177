"""
Driver monitor dashboard (Streamlit port of demo/live_eye_alarm.py: eyes, yawn, head direction, phone, p(drowsy)).

Drowsiness part: ONLY the DROZY sleepy-state model (models/sleepy_state_model_v1.pkl: logistic regression on 7 eye
features of the last 60 s, label "session KSS >= 7"). p(drowsy) here means "the last minute looks like a sleepy
session". Calibrated: baseline p(drowsy) is sampled during calibration, and alert levels are dynamically calculated
via delta offset (p_drowsy_base + p_delta) to maintain strict per-driver false alarm budgets.

Run locally:   streamlit run streamlit_app.py
Deploy:        Streamlit Community Cloud -> main file = streamlit_app.py

EXPERIMENTAL demo, NOT a validated safety device.
"""
import html
import io
import queue
import threading
import time
import wave
from collections import deque
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

try:  # end-of-session report (CSV log, PDF, rating)
    from session_report import build_report, save_report
except Exception as e:  # pragma: no cover
    build_report = save_report = None
    print(f"[WARN] session_report module failed to load: {e}")

# ------------------------------- files ---------------------------------------
ROOT = Path(__file__).resolve().parent
SEARCH_DIRS = [ROOT / "models", ROOT / "demo", ROOT, ROOT.parent / "models"]


def find_file(*names):
    """First existing file among `names`, searched in models/, demo/ and the repo root."""
    for folder in SEARCH_DIRS:
        for n in names:
            p = folder / n
            if p.exists():
                return p
    return None


FACE_MODEL_PATH = find_file("face_landmarker.task")
DROWSY_MODEL_PATH = find_file("sleepy_state_model_v1.pkl")
YOLO_PATH = find_file("distraction_baseline_v1.pt", "best.pt")

# ------------------------------- settings -------------------------------------
FACE_STABLE_S = 2.0
MIN_FACE_W, MAX_FACE_W = 0.12, 0.60
CENTER_TOL = 0.30

CALIB_SKIP_S = 1.0
CALIB_TIMEOUT_S = 90.0
CLOSED_REL_MIN, CLOSED_REL_MAX, CLOSED_REL_DEFAULT = 0.20, 0.35, 0.30
BLINK_FRACTION = 0.15

PITCH_CONFIRM_DEG = 15.0
AWAY_YAW_DEG = 30.0
AWAY_PITCH_DEG = 30.0
NOT_VISIBLE_ALERT_S = 3.0

# looking away: seconds before a WARNING (orange) and an ALERT (red + beep), per direction
AWAY_WARN_S = {"left": 1.0, "right": 1.0, "down": 0.8, "up": 1.5}
AWAY_ALERT_S = {"left": 2.0, "right": 2.0, "down": 1.5, "up": 2.5}
YAW_POSITIVE_IS_RIGHT = True
PITCH_POSITIVE_IS_DOWN = True

# distraction classifier (YOLO)
YOLO_EVERY_N = 5
DISTRACT_ALERT_S = {"talking_phone": 1.5, "texting_phone": 1.5, "turning": 2.5}
DISTRACT_CLASSES = set(DISTRACT_ALERT_S)

PERCLOS_WIN_S = 60.0
PERCLOS_HOLD_S = 3.0
PERCLOS_MIN_DATA_S = 30.0
RECOVER_S = 3.0
BEEP_EVERY_S = 2.0

# Dynamic Calibration Default Offset:
# Threshold = p_drowsy_base + p_delta (default +0.25 offset over driver's rested baseline)
DEFAULT_P_DELTA = 0.25
DROWSY_NOTE = (
    "p(drowsy) threshold is dynamically calibrated per driver: Threshold = Baseline_p + delta. "
    "Soft caution only; red alerts come from the rule-based timers."
)

LUMA_DARK, LUMA_BRIGHT = 45, 215
LUMA_CHANGE_FRAC = 0.40

ML_WINDOW_S = 60.0       # the model was trained on 60 s windows
ML_MIN_SPAN_S = 50.0     # valid samples must span at least this much of the window
ML_MIN_COVER = 0.6       # share of the window with valid samples
ML_EVERY_S = 5.0         # how often p(drowsy) is recomputed
ML_GAP_S = 0.3           # a gap longer than this breaks a closure run
UI_STATUS_EVERY_S = 1.0  # status panel refresh
UI_DETAILS_EVERY_S = 2.0  # charts / events refresh
CAM_W, CAM_H, CAM_FPS = 480, 360, 15   # keep fps >= 15
HIST_MAX = 600           # 5 Hz * 120 s for live charts
LOG_MAX = 12000          # ~40 min session log

MIN_FPS_FOR_ML = 12.0     # below this the 60 s eye features are not comparable with the training data
SESSIONS_DIR = ROOT / "sessions"

DEFAULT_CFG = dict(
    driver_id="", kss=None,
    calib_s=30.0, microsleep_s=1.5, perclos_alert=0.15,
    yawn_mar=0.50, yawn_time_s=2.5, p_delta=DEFAULT_P_DELTA,
    yolo_conf=0.70, use_yolo=True,
)

R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_INNER = [13, 14, 78, 308]

GREEN, RED, ORANGE, YELLOW, WHITE = (0, 255, 0), (0, 0, 255), (0, 165, 255), (0, 255, 255), (255, 255, 255)
LOG_COLS = ["t_s", "ear_rel", "blink", "mar", "dyaw", "dpitch", "perclos",
            "p_drowsy", "face_found", "luma", "fps"]


# ------------------------------- pure helpers ---------------------------------
def ear_from_pts(p):
    v = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return v / (2 * h + 1e-9)


def mar_from_pts(p):
    v = np.linalg.norm(p[0] - p[1])
    h = np.linalg.norm(p[2] - p[3])
    return v / (h + 1e-9)


def blink_stats(t_ms, closed):
    dt = float(np.median(np.diff(t_ms))) if len(t_ms) > 1 else 67.0
    runs, start = [], None
    for i, v in enumerate(closed == 1.0):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append(t_ms[i - 1] - t_ms[start] + dt)
            start = None
    if start is not None:
        runs.append(t_ms[-1] - t_ms[start] + dt)
    valid_ms = np.isfinite(closed).sum() * dt
    n = len(runs)
    rate = n / (valid_ms / 60000.0) if valid_ms > 0 else 0.0
    micro = sum(r for r in runs if r >= 500) / valid_ms if valid_ms > 0 else 0.0
    return rate, (np.mean(runs) / 1000 if n else 0.0), (np.max(runs) / 1000 if n else 0.0), micro


def sleepy_features(t_ms, ear, base):
    ear_rel = ear / base
    ok = np.isfinite(ear_rel)
    closed = np.where(ok, (ear_rel < CLOSED_REL_DEFAULT).astype(float), np.nan)
    rate, mean_d, max_d, micro = blink_stats(t_ms, closed)
    return {
        "perclos": float(np.nanmean(closed)),
        "ear_mean": float(np.nanmean(ear_rel)),
        "ear_std": float(ear_rel[ok].std(ddof=1)) if ok.sum() > 1 else 0.0,
        "blink_rate": rate,
        "mean_blink_dur": mean_d,
        "max_blink_dur": max_d,
        "micro_frac": micro,
    }


def drowsy_window_p(bundle, buf, base, min_span=ML_MIN_SPAN_S):
    if len(buf) < 2:
        return np.nan, 0.0
    t = np.array([b["t"] for b in buf])
    e = np.array([b["ear"] for b in buf], dtype=float)
    cover = float(np.minimum(np.diff(t), ML_GAP_S).sum() / ML_WINDOW_S)
    if t[-1] - t[0] < min_span or cover < (min_span / ML_WINDOW_S * 0.5):
        return np.nan, cover
    gaps = np.where(np.diff(t) > ML_GAP_S)[0]
    if len(gaps):
        t = np.insert(t, gaps + 1, (t[gaps] + t[gaps + 1]) / 2)
        e = np.insert(e, gaps + 1, np.nan)
    f = sleepy_features(t * 1000.0, e, base)
    X = pd.DataFrame([f])[list(bundle["features"])]
    return float(bundle["model"].predict_proba(X)[0, 1]), cover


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


def lighting_msg(luma, luma_base=None):
    if luma < LUMA_DARK:
        return "Too dark - add light on your face", RED
    if luma > LUMA_BRIGHT:
        return "Too bright - avoid glare / sun behind you", RED
    if luma_base and abs(luma - luma_base) / luma_base > LUMA_CHANGE_FRAC:
        return "Lighting changed since calibration - redo calibration", ORANGE
    return None, None


def build_profile(cal, drowsy_model=None):
    ears = np.array(cal.ears)
    base = float(np.percentile(ears, 90))
    trough = float(np.percentile(ears, 3))
    spread = base - trough
    if spread < 0.25 * base:
        closed_rel, note = CLOSED_REL_DEFAULT, "few blinks seen, using default threshold"
    else:
        closed_rel = float(np.clip((trough + BLINK_FRACTION * spread) / base, CLOSED_REL_MIN, CLOSED_REL_MAX))
        note = "threshold set from your blink depth"
    blinks = np.array(cal.blinks, dtype=float)
    blinks = blinks[~np.isnan(blinks)]
    blink_confirm = float(np.clip((np.percentile(blinks, 95) if len(blinks) else 0.3) + 0.25, 0.40, 0.70))
    sleepy_base = max(float(np.quantile(cal.ears_raw, 0.9)), 1e-3)

    p_drowsy_base = 0.20  # Fallback resting baseline probability
    if drowsy_model is not None and len(cal.buf_ml) > 10:
        t_span = cal.buf_ml[-1]["t"] - cal.buf_ml[0]["t"]
        if t_span >= 20.0:
            p_val, _ = drowsy_window_p(drowsy_model, list(cal.buf_ml), sleepy_base, min_span=15.0)
            if not np.isnan(p_val):
                p_drowsy_base = float(np.clip(p_val, 0.05, 0.40))

    prof = dict(
        base_ear=base, trough=trough, closed_rel=closed_rel, blink_confirm=blink_confirm,
        sleepy_base=sleepy_base, p_drowsy_base=p_drowsy_base,
        R_base=to_rotation(np.mean(cal.rots, axis=0)),
        face_w=float(np.median(cal.widths)), luma=float(np.median(cal.lumas))
    )
    return prof, note


def put(frame, text, y, color=WHITE, scale=0.6):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def make_landmarker():
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True
    )
    return vision.FaceLandmarker.create_from_options(opts)


@lru_cache(maxsize=1)
def load_drowsy_model():
    if DROWSY_MODEL_PATH is None:
        return None
    try:
        b = joblib.load(DROWSY_MODEL_PATH)
        assert hasattr(b["model"], "predict_proba") and list(b["features"])
        return b
    except Exception:
        return None


@lru_cache(maxsize=1)
def load_yolo():
    if YOLO_PATH is None:
        return None, None, []
    try:
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(1)
        model = YOLO(str(YOLO_PATH))
        if getattr(model, "task", "classify") != "classify":
            return None, None, []
        device = 0 if torch.cuda.is_available() else "cpu"
        return model, device, [model.names[i] for i in sorted(model.names)]
    except Exception:
        return None, None, []


def run_yolo(model, device, frame):
    t0 = time.time()
    r = model.predict(frame, imgsz=224, device=device, verbose=False)[0]
    return r.probs.data.cpu().numpy(), (time.time() - t0) * 1000.0


# ------------------------------- per-frame state machine ---------------------
class DriverMonitor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.cfg = dict(DEFAULT_CFG)
        self.lm = make_landmarker()
        self.drowsy = load_drowsy_model()
        self.yolo, self.yolo_dev, self.yolo_names = load_yolo()
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.t0 = time.time()
        self.last_ts = -1
        self.luma_ema = None
        self.last_box = None
        self.last_seen = None
        self.ear_hist = deque(maxlen=2)
        self.fps, self._last_frame_t = 0.0, None
        self.recalibrate_flag = False
        self.error = None
        self.snapshot = {"phase": "starting"}
        self.history = deque(maxlen=HIST_MAX)
        self.log = deque(maxlen=LOG_MAX)
        self.events = deque(maxlen=300)
        self.counts = dict(microsleep=0, away=0, distracted=0, not_visible=0, drowsy=0, yawn=0, caution=0)
        self.prof, self.prof_note, self.session_start = None, "", time.time()
        self.notice = ""
        self.report, self.report_state = None, ""
        self.ms_sensor = self.ms_step = 0.0
        self._alive = True
        self._yolo_q_in = queue.Queue(maxsize=1)
        self._yolo_q_out = queue.Queue(maxsize=1)
        if self.yolo is not None:
            threading.Thread(target=self._yolo_loop, daemon=True).start()
        self._start_face_check()

    def _yolo_loop(self):
        while self._alive:
            try:
                img = self._yolo_q_in.get(timeout=0.5)
                res = run_yolo(self.yolo, self.yolo_dev, img)
                if self._yolo_q_out.full():
                    try:
                        self._yolo_q_out.get_nowait()
                    except queue.Empty:
                        pass
                self._yolo_q_out.put(res)
            except queue.Empty:
                continue
            except Exception as e:
                if self._yolo_q_out.full():
                    try:
                        self._yolo_q_out.get_nowait()
                    except queue.Empty:
                        pass
                self._yolo_q_out.put(e)

    def read_state(self, with_log=False):
        with self.lock:
            return (
                dict(self.snapshot), list(self.history), list(self.events),
                dict(self.counts), list(self.log) if with_log else [], self.error
            )

    def _publish(self, snap):
        snap["fps"] = self.fps
        snap["ml_loaded"] = self.drowsy is not None
        snap["yolo_names"] = self.yolo_names
        snap["ms_sensor"], snap["ms_step"] = self.ms_sensor, self.ms_step
        with self.lock:
            self.snapshot = snap

    def _start_face_check(self):
        self.phase = "face_check"
        self.fc = SimpleNamespace(stable_since=None)

    def _start_calibration(self, now):
        self.phase = "calibrating"
        self.cal = SimpleNamespace(
            ears=[], ears_raw=[], blinks=[], widths=[], lumas=[], rots=[],
            buf_ml=deque(), valid_t=0.0, prev_t=None, start=now
        )

    def _start_monitoring(self, prof, note, now):
        self.phase, self.prof, self.prof_note, self.session_start = "monitoring", prof, note, now
        self.history.clear()
        self.log.clear()
        self.events.clear()
        self.counts = {k: 0 for k in self.counts}
        self.s = SimpleNamespace(
            samples_60s=deque(), buffer_ml=deque(),
            frame_i=0, beh_cls="safe_driving", beh_conf=0.0, beh_probs=None, beh_ms=0.0,
            distract_since=None, distract_cls=None, yolo_failed=False,
            closed_since=None, perclos_high_since=None, no_face_since=None, away_since=None,
            open_since=None, yawn_high_since=None, drowsy_latched=False, last_key=None,
            p_drowsy=np.nan, last_ml_t=0.0, last_hist_t=0.0,
            beep_id=0, last_beep=0.0
        )

    def _analyze(self, frame, now):
        H, W = frame.shape[:2]
        luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        self.luma_ema = luma if self.luma_ema is None else 0.9 * self.luma_ema + 0.1 * luma
        x = min(max(self.luma_ema / 255.0, 0.02), 0.98)
        gamma = float(np.clip(np.log(0.5) / np.log(x), 0.4, 2.5))
        lut = (((np.arange(256) / 255.0) ** gamma) * 255).astype(np.uint8)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[..., 0] = self.clahe.apply(cv2.LUT(lab[..., 0], lut))
        enh = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(enh, cv2.COLOR_BGR2RGB))
        ts = max(int((now - self.t0) * 1000), self.last_ts + 1)
        self.last_ts = ts
        res = self.lm.detect_for_video(img, ts)
        m = dict(
            found=False, now=now, W=W, H=H, luma=self.luma_ema, ear=np.nan, mar=np.nan,
            blink=np.nan, R=None, box=None, eye_pts=None, mouth_pts=None, face_w=np.nan,
            ear_raw=np.nan
        )
        if res.face_landmarks:
            pts = np.array([[l.x * W, l.y * H] for l in res.face_landmarks[0]])
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            ear = (ear_from_pts(pts[L_EYE]) + ear_from_pts(pts[R_EYE])) / 2
            self.ear_hist.append(ear)
            m.update(
                found=True, box=(int(x1), int(y1), int(x2), int(y2)), face_w=(x2 - x1) / W,
                ear=float(np.median(self.ear_hist)), mar=mar_from_pts(pts[MOUTH_INNER]),
                eye_pts=pts[L_EYE + R_EYE].astype(int), mouth_pts=pts[MOUTH_INNER].astype(int)
            )
            if res.face_blendshapes:
                sc = {c.category_name: c.score for c in res.face_blendshapes[0]}
                m["blink"] = (sc.get("eyeBlinkLeft", np.nan) + sc.get("eyeBlinkRight", np.nan)) / 2
            if res.facial_transformation_matrixes:
                m["R"] = to_rotation(res.facial_transformation_matrixes[0])
            m["ear_raw"] = float(ear)
            self.last_box, self.last_seen = m["box"], now
        else:
            self.ear_hist.clear()
        return m

    def _draw_box(self, frame, m, color, label=""):
        if m["found"]:
            x1, y1, x2, y2 = m["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            if label:
                cv2.putText(frame, label, (x1, max(y1 - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        elif self.last_box is not None:
            x1, y1, x2, y2 = self.last_box
            lost = m["now"] - self.last_seen
            cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 2)
            cv2.putText(
                frame, f"FACE LOST {lost:.1f}s", (x1, max(y1 - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA
            )

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        try:
            self._process(img)
            self.error = None
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _process(self, img):
        now = time.time()
        if self._last_frame_t:
            inst = 1.0 / max(now - self._last_frame_t, 1e-3)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self._last_frame_t = now
        t0 = time.perf_counter()
        m = self._analyze(img, now)
        self.ms_sensor = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        if self.recalibrate_flag:
            self.recalibrate_flag = False
            self.notice = ""
            self._start_face_check()
        if self.phase == "face_check":
            self._step_face_check(img, m)
        elif self.phase == "calibrating":
            self._step_calibrate(img, m)
        else:
            self._step_monitor(img, m)
        self.ms_step = (time.perf_counter() - t1) * 1000

    def _step_face_check(self, img, m):
        now = m["now"]
        msg, ok = "Looking for your face...", False
        if m["found"]:
            cx = (m["box"][0] + m["box"][2]) / 2 / m["W"]
            if m["face_w"] < MIN_FACE_W:
                msg = "Move closer - your face is too small in the frame"
            elif m["face_w"] > MAX_FACE_W:
                msg = "Move back - the camera is too close"
            elif abs(cx - 0.5) > CENTER_TOL:
                msg = "Center your face in the frame"
            else:
                ok, msg = True, "Face OK - sit in your driving position, look at the road"
        self.fc.stable_since = (self.fc.stable_since or now) if ok else None
        held = (now - self.fc.stable_since) if self.fc.stable_since else 0.0
        self._draw_box(img, m, GREEN if ok else YELLOW)
        put(img, "STEP 1/2: FACE CHECK", 26, YELLOW, 0.6)
        put(img, f"{msg} ({held:.1f}/{FACE_STABLE_S:.0f}s)", 52, GREEN if ok else ORANGE, 0.5)
        lm, lc = lighting_msg(m["luma"])
        if lm:
            put(img, lm, 78, lc, 0.5)
        self._publish(dict(
            phase="face_check", message=msg, ok=ok, notice=self.notice,
            progress=min(held / FACE_STABLE_S, 1.0), lighting=lm, luma=m["luma"], found=m["found"]
        ))
        if held >= FACE_STABLE_S:
            self._start_calibration(now)

    def _step_calibrate(self, img, m):
        cal, c, now = self.cal, self.cfg, m["now"]
        if now - cal.start > CALIB_TIMEOUT_S:
            self.notice = "Calibration timed out. Check lighting and position, then it restarts."
            self._start_face_check()
            return
        dt = min(now - cal.prev_t, 0.2) if cal.prev_t else 0.0
        cal.prev_t = now
        if m["found"] and m["R"] is not None and now - cal.start > CALIB_SKIP_S:
            cal.valid_t += dt
            cal.ears.append(m["ear"])
            cal.ears_raw.append(m["ear_raw"])
            cal.blinks.append(m["blink"])
            cal.widths.append(m["face_w"])
            cal.lumas.append(m["luma"])
            cal.rots.append(m["R"])
            cal.buf_ml.append({"t": now, "ear": m["ear_raw"]})
        prog = min(cal.valid_t / c["calib_s"], 1.0)
        self._draw_box(img, m, GREEN, "calibrating")
        put(img, "STEP 2/2: CALIBRATION", 26, YELLOW, 0.6)
        put(img, f"Look at the road, eyes open, blink normally  {prog * 100:3.0f}%", 52, WHITE, 0.5)
        lm, lc = lighting_msg(m["luma"])
        if lm:
            put(img, lm, 78, lc, 0.5)
        self._publish(dict(
            phase="calibrating", progress=prog, lighting=lm, luma=m["luma"],
            found=m["found"], notice=""
        ))
        if cal.valid_t >= c["calib_s"]:
            prof, note = build_profile(cal, self.drowsy)
            self._start_monitoring(prof, note, now)

    def _step_monitor(self, img, m):
        s, c, prof, now = self.s, self.cfg, self.prof, m["now"]
        rel, valid, away = np.nan, False, False
        dyaw = dpitch = np.nan
        away_dir = None

        use_yolo = self.yolo is not None and c.get("use_yolo", True) and not s.yolo_failed
        s.frame_i += 1
        if use_yolo and s.frame_i % YOLO_EVERY_N == 0:
            if not self._yolo_q_in.full():
                self._yolo_q_in.put(img.copy())

        try:
            out = self._yolo_q_out.get_nowait()
        except queue.Empty:
            out = None

        if use_yolo and isinstance(out, Exception):
            s.yolo_failed = True
            s.beh_cls, s.beh_conf, s.beh_probs = "safe_driving", 0.0, None
            self.error = f"YOLO disabled: {out}"
        elif use_yolo and out is not None:
            s.beh_probs, s.beh_ms = out
            top = int(np.argmax(s.beh_probs))
            s.beh_cls, s.beh_conf = self.yolo_names[top], float(s.beh_probs[top])

        if not use_yolo:
            s.beh_cls, s.beh_conf, s.beh_probs = "safe_driving", 0.0, None

        is_distract = use_yolo and (s.beh_cls in DISTRACT_CLASSES) and (s.beh_conf >= c["yolo_conf"])
        if not is_distract:
            s.distract_since = s.distract_cls = None
        elif s.beh_cls != s.distract_cls:
            s.distract_cls, s.distract_since = s.beh_cls, now

        if not m["found"]:
            s.closed_since = s.away_since = s.yawn_high_since = None
            s.no_face_since = s.no_face_since or now
        else:
            s.no_face_since = None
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
                s.closed_since = s.yawn_high_since = None
                s.away_since = s.away_since or now
            else:
                s.away_since = None
                valid = True

        pitched = valid and not np.isnan(dpitch) and abs(dpitch) > PITCH_CONFIRM_DEG
        closed = bool(valid and rel < prof["closed_rel"])
        if closed and pitched:
            closed = bool(m["blink"] >= prof["blink_confirm"])

        if valid:
            s.samples_60s.append((now, closed))
            s.buffer_ml.append({"t": now, "ear": m["ear_raw"]})
            s.closed_since = (s.closed_since or now) if closed else None
            if m["mar"] > c["yawn_mar"]:
                s.yawn_high_since = s.yawn_high_since or now
            else:
                s.yawn_high_since = None

        s.open_since = (s.open_since or now) if (valid and not closed) else None
        while s.samples_60s and now - s.samples_60s[0][0] > PERCLOS_WIN_S:
            s.samples_60s.popleft()
        while s.buffer_ml and now - s.buffer_ml[0]["t"] > ML_WINDOW_S:
            s.buffer_ml.popleft()

        if s.drowsy_latched and s.open_since is not None and now - s.open_since >= RECOVER_S:
            s.drowsy_latched = False
            s.samples_60s.clear()
            s.perclos_high_since = None

        closed_t = total_t = 0.0
        prev = None
        for t, cl in s.samples_60s:
            if prev is not None:
                dt = min(t - prev[0], 0.2)
                total_t += dt
                closed_t += dt if prev[1] else 0.0
            prev = (t, cl)
        perclos = closed_t / total_t if total_t > 0 else 0.0

        ml_span = (s.buffer_ml[-1]["t"] - s.buffer_ml[0]["t"]) if len(s.buffer_ml) > 1 else 0.0
        low_fps = self.fps < MIN_FPS_FOR_ML
        if self.drowsy is not None and now - s.last_ml_t >= ML_EVERY_S:
            s.last_ml_t = now
            if low_fps:
                s.p_drowsy = np.nan
            else:
                s.p_drowsy, _ = drowsy_window_p(self.drowsy, list(s.buffer_ml), prof["sleepy_base"])
        p_drowsy = s.p_drowsy

        p_caution_dynamic = float(np.clip(prof["p_drowsy_base"] + c["p_delta"], 0.10, 0.95))
        p_high_dynamic = float(np.clip(prof["p_drowsy_base"] + (c["p_delta"] * 1.6), 0.20, 0.98))

        alert, alert_key = None, None
        yawn_alert = s.yawn_high_since is not None and (now - s.yawn_high_since) >= c["yawn_time_s"]
        away_s = (now - s.away_since) if s.away_since is not None else 0.0
        if s.closed_since is not None and now - s.closed_since >= c["microsleep_s"]:
            alert = alert_key = "MICROSLEEP: eyes closed"
        elif s.away_since is not None and away_s >= AWAY_ALERT_S[away_dir]:
            alert, alert_key = f"EYES OFF ROAD: {away_dir.upper()} {away_s:.1f}s", f"EYES OFF ROAD: {away_dir.upper()}"
        elif s.distract_since is not None and now - s.distract_since >= DISTRACT_ALERT_S[s.distract_cls]:
            alert = alert_key = f"DISTRACTED: {s.distract_cls}"
        elif s.no_face_since is not None and now - s.no_face_since >= NOT_VISIBLE_ALERT_S:
            alert = alert_key = "DRIVER NOT VISIBLE"

        perclos_hot = total_t >= PERCLOS_MIN_DATA_S and perclos >= c["perclos_alert"]
        if perclos_hot:
            s.perclos_high_since = s.perclos_high_since or now
            if now - s.perclos_high_since >= PERCLOS_HOLD_S:
                s.drowsy_latched = True
        else:
            s.perclos_high_since = None
        if alert is None and s.drowsy_latched:
            alert = alert_key = "DROWSY: high eye-closure"

        has_p = not np.isnan(p_drowsy)
        caution = has_p and p_drowsy >= p_caution_dynamic
        away_warn = s.away_since is not None and away_s >= AWAY_WARN_S[away_dir]
        if alert:
            state, level, color = alert, "alert", RED
            if now - s.last_beep > BEEP_EVERY_S:
                s.last_beep = now
                s.beep_id += 1
        elif away_warn:
            state, level, color = f"WARNING: looking {away_dir} {away_s:.1f}s", "warn", ORANGE
        elif yawn_alert:
            state, level, color = f"WARNING: yawning detected (MAR {m['mar']:.2f})", "warn", ORANGE
        elif caution:
            tag = "ELEVATED RISK" if p_drowsy >= p_high_dynamic else "CAUTION"
            state, level, color = f"{tag} | calibrated p(drowsy) = {p_drowsy * 100:.0f}%", "warn", ORANGE
        else:
            p_str = f"{p_drowsy * 100:.0f}%" if has_p else "collecting data..."
            state, level, color = f"OK | calibrated p(drowsy) = {p_str}", "ok", GREEN

        key = alert_key or (f"LOOKING {away_dir.upper()}" if away_warn else
                            ("YAWNING" if yawn_alert else ("CAUTION" if caution else None)))
        if key != s.last_key:
            if key:
                cat = ("microsleep" if key.startswith("MICRO") else "away" if key.startswith("EYES")
                       else "distracted" if key.startswith("DISTRACTED") else "not_visible" if key.startswith("DRIVER")
                       else "drowsy" if key.startswith("DROWSY") else "yawn" if key == "YAWNING"
                       else "caution" if key == "CAUTION" else None)
                if cat:
                    self.counts[cat] += 1
                self.events.append(dict(
                    t_s=round(now - self.session_start, 1), time=time.strftime("%H:%M:%S"), event=key,
                    p_drowsy=None if not has_p else round(p_drowsy, 3), perclos=round(perclos, 3)
                ))
            s.last_key = key

        self._draw_box(img, m, RED if alert else (ORANGE if level == "warn" else GREEN), "face")
        if m["found"]:
            for (x, y) in m["eye_pts"]:
                cv2.circle(img, (int(x), int(y)), 2, RED if closed else GREEN, -1)
            for (x, y) in m["mouth_pts"]:
                cv2.circle(img, (int(x), int(y)), 2, ORANGE if yawn_alert else YELLOW, -1)
        put(img, state, 26, color, 0.6)
        row = 52
        lm, lc = lighting_msg(m["luma"], prof["luma"])
        if lm:
            put(img, lm, row, lc, 0.5)
            row += 24
        if use_yolo:
            put(img, f"behavior: {s.beh_cls} ({s.beh_conf:.2f})", row, ORANGE if is_distract else WHITE, 0.5)

        if now - s.last_hist_t >= 0.2:
            s.last_hist_t = now
            self.history.append((now, rel, perclos, p_drowsy, m["mar"]))
            n_cls = len(self.yolo_names)
            extra = (tuple(float(v) for v in s.beh_probs) if (s.beh_probs is not None and len(s.beh_probs) == n_cls)
                     else (np.nan,) * n_cls)
            self.log.append((now - self.session_start, rel, m["blink"], m["mar"], dyaw, dpitch,
                             perclos, p_drowsy, int(m["found"]), m["luma"], self.fps) + extra)

        self._publish(dict(
            phase="monitoring", level=level, state=state, alert=alert, rel=rel, mar=m["mar"],
            dyaw=dyaw, dpitch=dpitch, perclos=perclos, perclos_data_s=total_t,
            p_drowsy=p_drowsy, found=m["found"], closed=closed, away=away, luma=m["luma"],
            look=(f"{away_dir} {away_s:.1f}s" if s.away_since is not None else "ahead"),
            lighting=lm, ml_progress=min(ml_span / ML_MIN_SPAN_S, 1.0),
            closed_rel=prof["closed_rel"], beep_id=s.beep_id, last_beep=s.last_beep,
            yolo_on=use_yolo, beh_cls=s.beh_cls, beh_conf=s.beh_conf, is_distract=bool(is_distract),
            beh_probs=None if s.beh_probs is None else [float(v) for v in s.beh_probs], beh_ms=s.beh_ms,
            profile={k: v for k, v in prof.items() if k != "R_base"}, profile_note=self.prof_note,
            p_caution_dynamic=p_caution_dynamic, p_high_dynamic=p_high_dynamic,
            low_fps=bool(low_fps), notice=""
        ))

    def make_report(self, save=False):
        """Build the session report (CSV log, PDF, rating). Returns the report dict, or None if there is too little data."""
        if build_report is None or self.prof is None or self.phase != "monitoring":
            return None
        with self.lock:
            snap = dict(self.snapshot)
        for _ in range(3):
            try:
                log, events, counts = list(self.log), list(self.events), dict(self.counts)
                break
            except RuntimeError:
                time.sleep(0.05)
        else:
            return None
        if len(log) < 25:
            return None
        c, prof = self.cfg, self.prof
        meta = dict(
            driver_id=c.get("driver_id"), kss=c.get("kss"),
            started_at=time.strftime("%Y-%m-%d %H:%M", time.localtime(self.session_start)),
            cfg={k: v for k, v in c.items() if k not in ("driver_id", "kss")},
            p_caution=snap.get("p_caution_dynamic"), p_high=snap.get("p_high_dynamic"),
            closed_rel=prof["closed_rel"], base_ear=prof["base_ear"],
            away_yaw_deg=AWAY_YAW_DEG, away_pitch_deg=AWAY_PITCH_DEG,
            yaw_positive_is_right=YAW_POSITIVE_IS_RIGHT, pitch_positive_is_down=PITCH_POSITIVE_IS_DOWN
        )
        rep = build_report(log, LOG_COLS + ["p_" + n for n in self.yolo_names], events, counts, meta)
        if save:
            try:
                rep["saved_to"] = str(save_report(rep, SESSIONS_DIR))
            except Exception as e:
                rep["saved_to"] = None
                rep["save_error"] = f"{type(e).__name__}: {e}"
        return rep

    def finish_session(self):
        """Called when the stream stops: build and auto-save the report once."""
        with self.lock:
            if self.report_state != "":
                return
            self.report_state = "building"
        try:
            self.report = self.make_report(save=True)
        except Exception as e:
            self.report = None
            self.error = f"Report failed: {type(e).__name__}: {e}"
        self.report_state = "done"

    def on_ended(self):
        self.finish_session()
        self._alive = False
        try:
            self.lm.close()
        except Exception:
            pass


# ------------------------------- UI helpers -----------------------------------
PALETTE = dict(ok="#1f8a4c", warn="#c97a12", alert="#c7362f", setup="#3b5ba9", idle="#5b6472")


def banner(title, sub, color):
    st.markdown(
        f"<div style='background:{color};color:#fff;padding:14px 18px;border-radius:8px'>"
        f"<div style='font-size:1.25rem;font-weight:700;line-height:1.3'>{html.escape(title)}</div>"
        f"<div style='opacity:.92;font-size:.9rem;margin-top:2px'>{html.escape(sub)}</div></div>",
        unsafe_allow_html=True
    )


def fmt(v, spec, none="-"):
    return none if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def gauge(p, caution_thresh, high_thresh):
    ready = p is not None and not np.isnan(p)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=(p * 100) if ready else 0,
        number={"suffix": "%", "valueformat": ".0f"},
        title={"text": "p(drowsy), calibrated baseline" if ready else "p(drowsy) - collecting data"},
        gauge={
            "axis": {"range": [0, 100]}, "bar": {"color": "rgba(100,116,139,0.95)", "thickness": 0.28},
            "steps": [
                {"range": [0, caution_thresh * 100], "color": "rgba(31,138,76,0.35)"},
                {"range": [caution_thresh * 100, high_thresh * 100], "color": "rgba(201,122,18,0.40)"},
                {"range": [high_thresh * 100, 100], "color": "rgba(199,54,47,0.45)"}
            ]
        }
    ))
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def beh_bars(names, probs):
    colors = ["#c97a12" if n in DISTRACT_CLASSES else "#1f8a4c" for n in names]
    fig = go.Figure(go.Bar(x=probs, y=names, orientation="h", marker_color=colors))
    fig.update_layout(
        height=max(120, 34 * len(names) + 50), margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text="Behaviour model probabilities", font=dict(size=14)),
        xaxis=dict(range=[0, 1]), yaxis=dict(autorange="reversed"), showlegend=False
    )
    return fig


def trend(df, col, title, thr=None, thr2=None, yrange=None):
    fig = go.Figure(go.Scatter(x=df["ago"], y=df[col], mode="lines", line=dict(width=2), connectgaps=False))
    for t, dash in ((thr, "dash"), (thr2, "dot")):
        if t is not None:
            fig.add_hline(y=t, line_dash=dash, line_color="#c7362f", opacity=0.7)
    fig.update_layout(
        height=220, margin=dict(l=10, r=10, t=36, b=10), title=dict(text=title, font=dict(size=14)),
        xaxis_title="seconds ago", yaxis=dict(range=yrange), showlegend=False
    )
    return fig


@st.cache_data
def beep_wav(freq=1200, ms=300, rate=22050):
    t = np.arange(int(rate * ms / 1000)) / rate
    pcm = (np.sin(2 * np.pi * freq * t) * 0.6 * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def rtc_config():
    servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        t = st.secrets["turn"]
        servers.append({"urls": [t["url"]], "username": t["username"], "credential": t["credential"]})
    except Exception:
        pass
    return {"iceServers": servers}


def render_report(rep, key, empty_msg):
    if not rep:
        st.caption(empty_msg)
        return
    sm, sc = rep["summary"], rep["score"]
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Rating", f"{sc['overall']:.0f}/100  ({sc['grade']})", help=sc["label"])
    r2.metric("Drowsiness score", f"{sc['drowsiness']:.0f}")
    r3.metric("Attention score", f"{sc['attention']:.0f}")
    r4.metric("Duration", f"{sm['duration_min']:.1f} min")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Mean p(drowsy)", fmt(sm["p_mean"] * 100, ".0f") + " %")
    q2.metric("Max PERCLOS", fmt(sm["perclos_max"] * 100, ".1f") + " %")
    q3.metric("Alerts per hour", f"{sm['alerts_per_hour']:.1f}")
    q4.metric("Face visible", f"{sm['face_visible'] * 100:.0f} %")
    if sc.get("note"):
        st.caption(sc["note"])
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Session log (CSV)", rep["csv"], file_name=f"{rep['name']}_session_log.csv",
        mime="text/csv", key=f"dl_csv_{key}"
    )
    if rep.get("pdf"):
        d2.download_button(
            "Report (PDF)", rep["pdf"], file_name=f"{rep['name']}_report.pdf",
            mime="application/pdf", key=f"dl_pdf_{key}"
        )
    else:
        d2.caption(f"PDF not available: {rep.get('pdf_error')}. Install reportlab and matplotlib.")
    d3.download_button(
        "Events (CSV)", rep["events_csv"], file_name=f"{rep['name']}_events.csv",
        mime="text/csv", key=f"dl_ev_{key}"
    )
    if rep.get("saved_to"):
        st.caption(f"Also saved on the server in `{rep['saved_to']}`.")
    elif rep.get("save_error"):
        st.caption(f"Could not save a copy on the server: {rep['save_error']}")
    st.caption("The rating is a simple, unvalidated score defined by the team. Logged at 5 Hz.")


# ------------------------------- page -----------------------------------------
st.set_page_config(page_title="Driver Drowsiness Monitor", page_icon="👁", layout="wide")
st.markdown("<style>div[data-testid='stAudio']{height:0;overflow:hidden;margin:0}</style>", unsafe_allow_html=True)

if FACE_MODEL_PATH is None:
    st.error("`face_landmarker.task` was not found. Put it in `models/` (or `demo/`) and commit it to the repo.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    cfg = dict(
        calib_s=float(st.slider("Calibration length (s)", 10, 60, int(DEFAULT_CFG["calib_s"]), 5)),
        microsleep_s=st.slider("Microsleep alarm after (s of closed eyes)", 0.5, 4.0, DEFAULT_CFG["microsleep_s"], 0.1),
        perclos_alert=st.slider("PERCLOS alarm level", 0.05, 0.40, DEFAULT_CFG["perclos_alert"], 0.01),
        yawn_mar=st.slider("Yawn threshold (MAR)", 0.3, 0.9, DEFAULT_CFG["yawn_mar"], 0.05),
        yawn_time_s=st.slider("Yawn duration (s)", 1.0, 5.0, DEFAULT_CFG["yawn_time_s"], 0.5),
        p_delta=st.slider(
            "Calibrated p(drowsy) delta offset", 0.10, 0.50, DEFAULT_CFG["p_delta"], 0.05,
            help="Offset added to driver's baseline score: Threshold = Baseline_p + Delta"
        ),
        yolo_conf=st.slider("Phone / behaviour confidence", 0.30, 0.95, DEFAULT_CFG["yolo_conf"], 0.05),
    )
    st.text_input("Driver ID / name (for the report)", key="driver_id")
    st.selectbox(
        "Sleepiness before the drive (KSS 1-9, optional)", ["-"] + list(range(1, 10)), key="kss",
        help="Karolinska scale: 1 very alert ... 9 very sleepy. Saved with log so thresholds can be fitted later."
    )
    _yolo_ok = load_yolo()[0] is not None
    cfg["driver_id"] = st.session_state.get("driver_id", "").strip()
    cfg["kss"] = None if st.session_state.get("kss", "-") == "-" else int(st.session_state["kss"])
    cfg["use_yolo"] = st.checkbox(
        "Phone / behaviour model (YOLO)", value=_yolo_ok, disabled=not _yolo_ok,
        help="Runs on every 5th frame. Turn off if the app is slow."
    )
    st.checkbox("Play alarm sound in the browser", value=True, key="sound_on")
    recal = st.button("Redo face check and calibration")
    st.divider()
    st.caption(f"Face model: `{FACE_MODEL_PATH.name}`")
    st.caption(
        "Drowsiness model (DROZY sleepy-state): " +
        ("`sleepy_state_model_v1.pkl`" if load_drowsy_model() is not None else "not found - rule-based alarms only")
    )
    st.caption("Behaviour model: " + (f"`{YOLO_PATH.name}`" if _yolo_ok else "not found / not loadable - phone detection off"))
    st.caption("Experimental demo, not a validated safety device.")

st.title("Driver drowsiness monitor")
st.caption("Eye closure, yawning, head pose and a learned p(drowsy) from your browser webcam. "
           "Press START, allow the camera, then follow the two setup steps.")

col_video, col_status = st.columns([3, 2], gap="large")

with col_video:
    ctx = webrtc_streamer(
        key="driver-monitor",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=DriverMonitor,
        media_stream_constraints={"video": {"width": {"ideal": CAM_W}, "height": {"ideal": CAM_H},
                                            "frameRate": {"ideal": CAM_FPS}}, "audio": False},
        rtc_configuration=rtc_config(),
        async_processing=True,
    )

proc = ctx.video_processor if ctx.state.playing else None
if proc is not None:
    st.session_state["proc_ref"] = proc
if proc is not None:
    proc.cfg.update(cfg)
    if recal:
        proc.recalibrate_flag = True


@st.fragment(run_every=UI_STATUS_EVERY_S)
def status_panel(proc, cfg):
    if proc is None:
        banner("Camera is off", "Press START under the video to begin.", PALETTE["idle"])
        return
    snap, _, _, counts, _, err = proc.read_state()
    phase = snap.get("phase", "starting")
    if err:
        st.error(f"Processing error: {err}")

    if phase in ("starting", "face_check"):
        if phase == "starting":
            banner("Starting", "Waiting for the first frames...", PALETTE["setup"])
        else:
            banner("Step 1 of 2: face check", snap["message"], PALETTE["setup"])
            st.progress(snap["progress"], text="Hold still in your driving position")
        if snap.get("notice"):
            st.warning(snap["notice"])
    elif phase == "calibrating":
        banner("Step 2 of 2: calibration", "Look at the road ahead, eyes open, blink normally.", PALETTE["setup"])
        st.progress(snap["progress"], text=f"{snap['progress'] * 100:.0f}% of {cfg['calib_s']:.0f} s")
    else:
        p_caution_dynamic = snap.get("p_caution_dynamic", 0.50)
        p_high_dynamic = snap.get("p_high_dynamic", 0.70)
        banner(snap["state"], "Alarm active" if snap["alert"] else "Monitoring", PALETTE[snap["level"]])
        if snap.get("low_fps"):
            st.warning(
                f"Only {snap['fps']:.0f} fps processed (need {MIN_FPS_FOR_ML:.0f}+). p(drowsy) is paused because "
                "blink timing would be wrong. Turn off the behaviour model or close other apps."
            )
        st.plotly_chart(gauge(snap["p_drowsy"], p_caution_dynamic, p_high_dynamic), key="gauge")
        st.caption(DROWSY_NOTE)
        if not snap["ml_loaded"]:
            st.info("sleepy_state_model_v1.pkl not found: showing rule-based alarms only.")
        elif snap["ml_progress"] < 1:
            st.progress(snap["ml_progress"], text="Filling the 60 s window for the p(drowsy) estimate (about one minute)")
        a, b, c = st.columns(3)
        a.metric("PERCLOS", fmt(snap["perclos"] * 100, ".1f") + " %")
        b.metric("Eye openness", fmt(snap["rel"], ".2f"), help=f"closed below {snap['closed_rel']:.2f}")
        c.metric("Mouth (MAR)", fmt(snap["mar"], ".2f"))
        d, e, f = st.columns(3)
        d.metric("Yaw", fmt(snap["dyaw"], "+.0f") + " deg")
        e.metric("Pitch", fmt(snap["dpitch"], "+.0f") + " deg")
        f.metric("p(drowsy) window", fmt(snap["ml_progress"] * 100, ".0f") + " % full")
        g, h = st.columns(2)
        g.metric("Looking", snap["look"])
        h.metric("Behaviour", f"{snap['beh_cls']} ({snap['beh_conf']:.2f})" if snap["yolo_on"] else "off")
        if snap["yolo_on"] and snap["beh_probs"] is not None and len(snap["beh_probs"]) == len(snap["yolo_names"]):
            st.plotly_chart(beh_bars(snap["yolo_names"], snap["beh_probs"]), key="beh")
        if snap["perclos_data_s"] < PERCLOS_MIN_DATA_S:
            st.caption(f"PERCLOS alarm warms up: {snap['perclos_data_s']:.0f} / {PERCLOS_MIN_DATA_S:.0f} s of data.")

    if snap.get("lighting"):
        st.warning(snap["lighting"])
    st.caption(
        f"{snap.get('fps', 0):.0f} fps processed | sensor {snap.get('ms_sensor', 0):.0f} ms, "
        f"rest {snap.get('ms_step', 0):.0f} ms per frame" + (f" | brightness {snap['luma']:.0f}" if "luma" in snap else "")
    )

    if (st.session_state.get("sound_on") and snap.get("alert")
            and time.time() - snap.get("last_beep", 0) < 1.2):
        st.audio(beep_wav(), format="audio/wav", autoplay=True)


with col_status:
    status_panel(proc, cfg)


@st.fragment(run_every=UI_DETAILS_EVERY_S)
def details(proc, cfg):
    if proc is None:
        return
    snap, hist, events, counts, log, _ = proc.read_state()
    if snap.get("phase") != "monitoring":
        st.info("Charts and the event log appear once calibration is finished.")
        return
    tab_trend, tab_events, tab_session, tab_cal = st.tabs(["Live trends", "Events", "Session", "Calibration"])

    with tab_trend:
        if len(hist) < 3:
            st.caption("Collecting data...")
        else:
            now = time.time()
            df = pd.DataFrame(hist, columns=["t", "rel", "perclos", "p", "mar"])
            df["ago"] = df["t"] - now
            r1, r2 = st.columns(2)
            r1.plotly_chart(trend(df, "rel", "Eye openness (relative to your baseline)", snap["closed_rel"]), key="c_rel")
            r2.plotly_chart(trend(df, "perclos", "PERCLOS (60 s window)", cfg["perclos_alert"], yrange=[0, 1]), key="c_perclos")
            r3, r4 = st.columns(2)
            p_caution_dynamic = snap.get("p_caution_dynamic", 0.50)
            p_high_dynamic = snap.get("p_high_dynamic", 0.70)
            r3.plotly_chart(trend(df, "p", "p(drowsy) [Dynamic Threshold]", p_caution_dynamic, p_high_dynamic, yrange=[0, 1]), key="c_p")
            r4.plotly_chart(trend(df, "mar", "Mouth opening (MAR)", cfg["yawn_mar"]), key="c_mar")

    with tab_events:
        k = st.columns(7)
        for col, (label, key) in zip(k, [("Microsleep", "microsleep"), ("Drowsy", "drowsy"), ("Eyes off road", "away"),
                                         ("Distracted", "distracted"), ("Not visible", "not_visible"),
                                         ("Yawns", "yawn"), ("Caution", "caution")]):
            col.metric(label, counts[key])
        if events:
            st.dataframe(pd.DataFrame(events[::-1]), hide_index=True)
        else:
            st.caption("No events yet.")

    with tab_session:
        if st.button("Build report for the session so far", key="build_csv"):
            st.session_state["live_report"] = proc.make_report(save=False)
        render_report(
            st.session_state.get("live_report"), "live",
            "Press the button to build the log, rating and PDF of the session so far. "
            "The final report is built automatically when you press STOP."
        )

    with tab_cal:
        p = snap["profile"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseline EAR (open eyes)", fmt(p["base_ear"], ".3f"))
        c2.metric("Closed-eye threshold", fmt(p["closed_rel"], ".2f"))
        c3.metric("Blink confirm score", fmt(p["blink_confirm"], ".2f"))
        c4.metric(
            "Baseline p(drowsy)", fmt(p["p_drowsy_base"] * 100, ".0f") + " %",
            help="Resting baseline score computed during your setup calibration"
        )
        st.caption(
            f"Note: {snap['profile_note']}. Face width {p['face_w'] * 100:.0f}% of frame, "
            f"calibration brightness {p['luma']:.0f}."
        )


details(proc, cfg)


@st.fragment(run_every=2.0)
def final_report():
    """After STOP: show the report that on_ended built (builds it here if the callback did not run)."""
    ref = st.session_state.get("proc_ref")
    if ref is None or ctx.state.playing:
        return
    if ref.report_state == "":
        with st.spinner("Building the session report..."):
            ref.finish_session()
    if ref.report_state == "building":
        st.info("Building the session report...")
        return
    st.subheader("Session report")
    if ref.report is None:
        st.info("No report: the session was too short (under about 5 s of monitoring) or never got past calibration.")
        return
    render_report(ref.report, "final", "")


final_report()
