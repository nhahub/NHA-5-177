"""Driver monitor dashboard (Streamlit port of demo/live_eye_alarm.py: eyes, yawn, head direction, phone, p(drowsy)).

Run locally:   streamlit run streamlit_app.py
Deploy:        Streamlit Community Cloud -> main file = streamlit_app.py

The webcam is captured in the *browser* (streamlit-webrtc), so it works on a
deployed server. The blocking loops of the original demo (face check ->
calibration -> monitoring) are re-written as a per-frame state machine.

EXPERIMENTAL demo, NOT a validated safety device.

Speed changes vs the first version: YOLO runs in its own thread (never blocks the video),
torch uses 1 thread, the gamma table is vectorised, the camera asks for 480x360 @15 fps,
and the dashboard no longer rebuilds the whole session log / CSV every second.
"""
import html
import io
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
ML_MODEL_PATH = find_file("best_rt_regressor_10s.pkl")
YOLO_PATH = find_file("distraction_baseline_v1.pt", "best.pt")

# ------------------------------- settings (same values as the demo) ----------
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
# the camera image is not mirrored here; flip a flag if LEFT/RIGHT or UP/DOWN come out reversed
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

P_DROWSY_HIGH = 0.65
DROZY_NOTE = ("The p(drowsy) gauge comes from the DROZY lapse model, a documented negative result "
              "(AUC about 0.57 vs 0.60 for a time-in-test baseline). It is a soft caution only. "
              "Red alerts come from the rule-based timers.")
LUMA_DARK, LUMA_BRIGHT = 45, 215
LUMA_CHANGE_FRAC = 0.40

ML_WINDOW_S = 10.0       # live ML window is time based, so it does not depend on the stream fps
ML_MIN_SPAN_S = 8.0
ML_MIN_FRAMES = 50
UI_STATUS_EVERY_S = 1.0     # status panel refresh (was 0.5)
UI_DETAILS_EVERY_S = 2.0    # charts / events refresh (was 1.0)
CAM_W, CAM_H, CAM_FPS = 480, 360, 15   # keep fps >= 15: blink features depend on it
HIST_MAX = 600           # 5 Hz * 120 s for the live charts
LOG_MAX = 12000          # ~40 min of the 5 Hz session log

# values the sidebar can change at run time
DEFAULT_CFG = dict(
    calib_s=30.0, microsleep_s=1.5, perclos_alert=0.15,
    yawn_mar=0.50, yawn_time_s=2.5, p_caution=0.35,
    yolo_conf=0.70, use_yolo=True,
)

R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_INNER = [13, 14, 78, 308]

GREEN, RED, ORANGE, YELLOW, WHITE = (0, 255, 0), (0, 0, 255), (0, 165, 255), (0, 255, 255), (255, 255, 255)
LOG_COLS = ["t_s", "ear_rel", "blink", "mar", "dyaw", "dpitch", "perclos",
            "pred_rt_ms", "p_drowsy", "face_found", "luma"]


# ------------------------------- pure helpers (unchanged logic) --------------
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
    is_closed = arr == 1.0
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


def lighting_msg(luma, luma_base=None):
    if luma < LUMA_DARK:
        return "Too dark - add light on your face", RED
    if luma > LUMA_BRIGHT:
        return "Too bright - avoid glare / sun behind you", RED
    if luma_base and abs(luma - luma_base) / luma_base > LUMA_CHANGE_FRAC:
        return "Lighting changed since calibration - redo calibration", ORANGE
    return None, None


def build_profile(cal):
    ears = np.array(cal.ears)
    base = float(np.percentile(ears, 90))
    trough = float(np.percentile(ears, 3))
    spread = base - trough
    if spread < 0.25 * base:
        closed_rel, note = CLOSED_REL_DEFAULT, "few blinks seen, using the default threshold"
    else:
        closed_rel = float(np.clip((trough + BLINK_FRACTION * spread) / base, CLOSED_REL_MIN, CLOSED_REL_MAX))
        note = "threshold set from your blink depth"
    blinks = np.array(cal.blinks, dtype=float)
    blinks = blinks[~np.isnan(blinks)]
    blink_confirm = float(np.clip((np.percentile(blinks, 95) if len(blinks) else 0.3) + 0.25, 0.40, 0.70))
    prof = dict(base_ear=base, trough=trough, closed_rel=closed_rel, blink_confirm=blink_confirm,
                R_base=to_rotation(np.mean(cal.rots, axis=0)),
                face_w=float(np.median(cal.widths)), luma=float(np.median(cal.lumas)))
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
        output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(opts)


@lru_cache(maxsize=1)
def load_ml_model():
    if ML_MODEL_PATH is None:
        return None
    try:
        return joblib.load(ML_MODEL_PATH)
    except Exception:
        return None


@lru_cache(maxsize=1)
def load_yolo():
    """(model, device, class_names); (None, None, []) if the file or library is missing."""
    if YOLO_PATH is None:
        return None, None, []
    try:
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(1)   # avoid fighting MediaPipe / Streamlit for the CPU
        model = YOLO(str(YOLO_PATH))
        if getattr(model, "task", "classify") != "classify":
            return None, None, []
        device = 0 if torch.cuda.is_available() else "cpu"
        return model, device, [model.names[i] for i in sorted(model.names)]
    except Exception:
        return None, None, []


_YOLO_LOCK = threading.Lock()


def run_yolo(model, device, frame):
    t0 = time.time()
    with _YOLO_LOCK:
        r = model.predict(frame, imgsz=224, device=device, verbose=False)[0]
    return r.probs.data.cpu().numpy(), (time.time() - t0) * 1000.0


# ------------------------------- the per-frame state machine -----------------
class DriverMonitor(VideoProcessorBase):
    """Runs in streamlit-webrtc's worker thread. The dashboard only reads `read_state()`."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cfg = dict(DEFAULT_CFG)
        self.lm = make_landmarker()
        self.ml = load_ml_model()
        self.yolo, self.yolo_dev, self.yolo_names = load_yolo()
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.t0 = time.time()
        self.last_ts = -1
        self.luma_ema = None
        self.last_box = None
        self.last_seen = None
        self.ear_hist = deque(maxlen=3)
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
        self.ms_sensor = self.ms_step = 0.0
        # YOLO worker: the video thread drops the latest frame here and never waits for the result
        self._alive = True
        self._yolo_in, self._yolo_out = None, None
        self._yolo_evt = threading.Event()
        if self.yolo is not None:
            threading.Thread(target=self._yolo_loop, daemon=True).start()
        self._start_face_check()

    def _yolo_loop(self):
        while self._alive:
            self._yolo_evt.wait(0.5)
            self._yolo_evt.clear()
            img, self._yolo_in = self._yolo_in, None
            if img is None:
                continue
            try:
                self._yolo_out = run_yolo(self.yolo, self.yolo_dev, img)
            except Exception as e:
                self._yolo_out = e

    # ---- thread-safe read for the UI
    def read_state(self, with_log=False):
        """The log (up to 12000 rows) is only copied when asked for."""
        with self.lock:
            return (dict(self.snapshot), list(self.history), list(self.events),
                    dict(self.counts), list(self.log) if with_log else [], self.error)

    def _publish(self, snap):
        snap["fps"] = self.fps
        snap["ml_loaded"] = self.ml is not None
        snap["yolo_names"] = self.yolo_names
        snap["ms_sensor"], snap["ms_step"] = self.ms_sensor, self.ms_step
        with self.lock:
            self.snapshot = snap

    # ---- phases
    def _start_face_check(self):
        self.phase = "face_check"
        self.fc = SimpleNamespace(stable_since=None)

    def _start_calibration(self, now):
        self.phase = "calibrating"
        self.cal = SimpleNamespace(ears=[], blinks=[], widths=[], lumas=[], rots=[],
                                   valid_t=0.0, prev_t=None, start=now)

    def _start_monitoring(self, prof, note, now):
        self.phase, self.prof, self.prof_note, self.session_start = "monitoring", prof, note, now
        self.history.clear()
        self.s = SimpleNamespace(
            samples_60s=deque(), buffer_10s=deque(),
            frame_i=0, beh_cls="safe_driving", beh_conf=0.0, beh_probs=None, beh_ms=0.0,
            distract_since=None, distract_cls=None, yolo_failed=False,
            closed_since=None, perclos_high_since=None, no_face_since=None, away_since=None,
            open_since=None, yawn_high_since=None, drowsy_latched=False, last_key=None,
            pred_rt=np.nan, p_drowsy=np.nan, last_ml_t=0.0, last_hist_t=0.0,
            beep_id=0, last_beep=0.0)

    # ---- sensor (was Sensor.read in the demo)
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
        m = dict(found=False, now=now, W=W, H=H, luma=self.luma_ema, ear=np.nan, mar=np.nan,
                 blink=np.nan, R=None, box=None, eye_pts=None, mouth_pts=None, face_w=np.nan)
        if res.face_landmarks:
            pts = np.array([[l.x * W, l.y * H] for l in res.face_landmarks[0]])
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            ear = (ear_from_pts(pts[L_EYE]) + ear_from_pts(pts[R_EYE])) / 2
            self.ear_hist.append(ear)
            m.update(found=True, box=(int(x1), int(y1), int(x2), int(y2)), face_w=(x2 - x1) / W,
                     ear=float(np.median(self.ear_hist)), mar=mar_from_pts(pts[MOUTH_INNER]),
                     eye_pts=pts[L_EYE + R_EYE].astype(int), mouth_pts=pts[MOUTH_INNER].astype(int))
            if res.face_blendshapes:
                sc = {c.category_name: c.score for c in res.face_blendshapes[0]}
                m["blink"] = (sc.get("eyeBlinkLeft", np.nan) + sc.get("eyeBlinkRight", np.nan)) / 2
            if res.facial_transformation_matrixes:
                m["R"] = to_rotation(res.facial_transformation_matrixes[0])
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
            cv2.putText(frame, f"FACE LOST {lost:.1f}s", (x1, max(y1 - 8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)

    # ---- entry point called by streamlit-webrtc for every frame
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        try:
            self._process(img)
            self.error = None
        except Exception as e:  # keep the stream alive, show the error in the dashboard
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

    # ---- step 1: face check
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
        self._publish(dict(phase="face_check", message=msg, ok=ok, notice=self.notice,
                           progress=min(held / FACE_STABLE_S, 1.0), lighting=lm, luma=m["luma"], found=m["found"]))
        if held >= FACE_STABLE_S:
            self._start_calibration(now)

    # ---- step 2: calibration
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
            cal.blinks.append(m["blink"])
            cal.widths.append(m["face_w"])
            cal.lumas.append(m["luma"])
            cal.rots.append(m["R"])
        prog = min(cal.valid_t / c["calib_s"], 1.0)
        self._draw_box(img, m, GREEN, "calibrating")
        put(img, "STEP 2/2: CALIBRATION", 26, YELLOW, 0.6)
        put(img, f"Look at the road, eyes open, blink normally  {prog * 100:3.0f}%", 52, WHITE, 0.5)
        lm, lc = lighting_msg(m["luma"])
        if lm:
            put(img, lm, 78, lc, 0.5)
        self._publish(dict(phase="calibrating", progress=prog, lighting=lm, luma=m["luma"],
                           found=m["found"], notice=""))
        if cal.valid_t >= c["calib_s"]:
            prof, note = build_profile(cal)
            self._start_monitoring(prof, note, now)

    # ---- monitoring (same rules as the project's demo/live_eye_alarm.py main loop)
    def _step_monitor(self, img, m):
        s, c, prof, now = self.s, self.cfg, self.prof, m["now"]
        rel, valid, away = np.nan, False, False
        dyaw = dpitch = np.nan
        away_dir = None

        # behaviour (distraction) classifier: the frame is handed to the YOLO thread every Nth frame
        # (copy, because this frame gets drawn on below); the last finished result is picked up here
        use_yolo = self.yolo is not None and c.get("use_yolo", True) and not s.yolo_failed
        s.frame_i += 1
        if use_yolo and s.frame_i % YOLO_EVERY_N == 0 and self._yolo_in is None:
            self._yolo_in = img.copy()
            self._yolo_evt.set()
        out, self._yolo_out = self._yolo_out, None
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
            s.buffer_10s.append({"t": now, "ear_rel": rel, "eye_closed": float(closed), "mar": m["mar"]})
            s.closed_since = (s.closed_since or now) if closed else None
            if m["mar"] > c["yawn_mar"]:
                s.yawn_high_since = s.yawn_high_since or now
            else:
                s.yawn_high_since = None

        s.open_since = (s.open_since or now) if (valid and not closed) else None
        while s.samples_60s and now - s.samples_60s[0][0] > PERCLOS_WIN_S:
            s.samples_60s.popleft()
        while s.buffer_10s and now - s.buffer_10s[0]["t"] > ML_WINDOW_S:
            s.buffer_10s.popleft()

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

        # ML reaction-time regressor -> p(drowsy), refreshed 5x per second
        ml_span = (s.buffer_10s[-1]["t"] - s.buffer_10s[0]["t"]) if len(s.buffer_10s) > 1 else 0.0
        if len(s.buffer_10s) < ML_MIN_FRAMES or ml_span < ML_MIN_SPAN_S:
            s.pred_rt = s.p_drowsy = np.nan            # window too short or emptied (look-away, face lost)
        elif self.ml is not None and now - s.last_ml_t >= 0.2:
            s.last_ml_t = now
            live_fps = (len(s.buffer_10s) - 1) / ml_span
            buf = pd.DataFrame(list(s.buffer_10s))
            br, mbd, xbd = extract_live_blink_dynamics(buf["eye_closed"], fps=live_fps)
            feats = pd.DataFrame([{"perclos": buf["eye_closed"].mean(), "ear_mean": buf["ear_rel"].mean(),
                                   "ear_std": buf["ear_rel"].std(), "blink_rate": br,
                                   "mean_blink_dur": mbd, "max_blink_dur": xbd}])
            s.pred_rt = float(np.exp(self.ml.predict(feats)[0]))
            s.p_drowsy = float(rt_to_p_drowsy(s.pred_rt))
        p_drowsy, pred_rt = s.p_drowsy, s.pred_rt

        # alarms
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
        caution = has_p and p_drowsy >= c["p_caution"]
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
            tag = "ELEVATED RISK" if p_drowsy >= P_DROWSY_HIGH else "CAUTION"
            state, level, color = f"{tag} | experimental p(drowsy) = {p_drowsy * 100:.0f}%", "warn", ORANGE
        else:
            p_str = f"{p_drowsy * 100:.0f}%" if has_p else "collecting data..."
            state, level, color = f"OK | experimental p(drowsy) = {p_str}", "ok", GREEN

        # event log (one entry each time the active condition changes)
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
                self.events.append(dict(time=time.strftime("%H:%M:%S"), event=key,
                                        p_drowsy=None if not has_p else round(p_drowsy, 3),
                                        perclos=round(perclos, 3)))
            s.last_key = key

        # overlay (kept short - the dashboard shows the details)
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
                             perclos, pred_rt, p_drowsy, int(m["found"]), m["luma"]) + extra)

        self._publish(dict(
            phase="monitoring", level=level, state=state, alert=alert, rel=rel, mar=m["mar"],
            dyaw=dyaw, dpitch=dpitch, perclos=perclos, perclos_data_s=total_t, pred_rt=pred_rt,
            p_drowsy=p_drowsy, found=m["found"], closed=closed, away=away, luma=m["luma"],
            look=(f"{away_dir} {away_s:.1f}s" if s.away_since is not None else "ahead"),
            lighting=lm, ml_progress=min(ml_span / ML_MIN_SPAN_S, 1.0) if len(s.buffer_10s) >= ML_MIN_FRAMES else
            min(len(s.buffer_10s) / ML_MIN_FRAMES, 1.0) * min(ml_span / ML_MIN_SPAN_S, 1.0),
            closed_rel=prof["closed_rel"], beep_id=s.beep_id, last_beep=s.last_beep,
            yolo_on=use_yolo, beh_cls=s.beh_cls, beh_conf=s.beh_conf, is_distract=bool(is_distract),
            beh_probs=None if s.beh_probs is None else [float(v) for v in s.beh_probs], beh_ms=s.beh_ms,
            profile={k: v for k, v in prof.items() if k != "R_base"}, profile_note=self.prof_note,
            notice=""))

    def on_ended(self):
        self._alive = False
        self._yolo_evt.set()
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
        unsafe_allow_html=True)


def fmt(v, spec, none="-"):
    return none if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def gauge(p, caution, high):
    ready = p is not None and not np.isnan(p)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=(p * 100) if ready else 0,
        number={"suffix": "%", "valueformat": ".0f"},
        title={"text": "p(drowsy), experimental" if ready else "p(drowsy), experimental - collecting data"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "rgba(100,116,139,0.95)", "thickness": 0.28},
               "steps": [{"range": [0, caution * 100], "color": "rgba(31,138,76,0.35)"},
                         {"range": [caution * 100, high * 100], "color": "rgba(201,122,18,0.40)"},
                         {"range": [high * 100, 100], "color": "rgba(199,54,47,0.45)"}]}))
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def beh_bars(names, probs):
    colors = ["#c97a12" if n in DISTRACT_CLASSES else "#1f8a4c" for n in names]
    fig = go.Figure(go.Bar(x=probs, y=names, orientation="h", marker_color=colors))
    fig.update_layout(height=max(120, 34 * len(names) + 50), margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text="Behaviour model probabilities", font=dict(size=14)),
                      xaxis=dict(range=[0, 1]), yaxis=dict(autorange="reversed"), showlegend=False)
    return fig


def trend(df, col, title, thr=None, thr2=None, yrange=None):
    fig = go.Figure(go.Scatter(x=df["ago"], y=df[col], mode="lines", line=dict(width=2), connectgaps=False))
    for t, dash in ((thr, "dash"), (thr2, "dot")):
        if t is not None:
            fig.add_hline(y=t, line_dash=dash, line_color="#c7362f", opacity=0.7)
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=36, b=10), title=dict(text=title, font=dict(size=14)),
                      xaxis_title="seconds ago", yaxis=dict(range=yrange), showlegend=False)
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
    try:  # optional TURN server (needed on strict networks): put [turn] url/username/credential in secrets
        t = st.secrets["turn"]
        servers.append({"urls": [t["url"]], "username": t["username"], "credential": t["credential"]})
    except Exception:
        pass
    return {"iceServers": servers}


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
        p_caution=st.slider("p(drowsy) caution level", 0.10, 0.90, DEFAULT_CFG["p_caution"], 0.05),
        yolo_conf=st.slider("Phone / behaviour confidence", 0.30, 0.95, DEFAULT_CFG["yolo_conf"], 0.05),
    )
    _yolo_ok = load_yolo()[0] is not None
    cfg["use_yolo"] = st.checkbox("Phone / behaviour model (YOLO)", value=_yolo_ok, disabled=not _yolo_ok,
                                  help="Runs on every 5th frame. Turn off if the app is slow.")
    st.checkbox("Play alarm sound in the browser", value=True, key="sound_on")
    recal = st.button("Redo face check and calibration")
    st.divider()
    st.caption(f"Face model: `{FACE_MODEL_PATH.name}`")
    st.caption("ML regressor: " + ("loaded" if load_ml_model() is not None else "not found - rule-based alarms only"))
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
        banner(snap["state"], "Alarm active" if snap["alert"] else "Monitoring", PALETTE[snap["level"]])
        st.plotly_chart(gauge(snap["p_drowsy"], cfg["p_caution"], P_DROWSY_HIGH), key="gauge")
        st.caption(DROZY_NOTE)
        if not snap["ml_loaded"]:
            st.info("ML model not found: showing rule-based alarms only.")
        elif snap["ml_progress"] < 1:
            st.progress(snap["ml_progress"], text="Filling the 10 s window for the ML estimate")
        a, b, c = st.columns(3)
        a.metric("PERCLOS", fmt(snap["perclos"] * 100, ".1f") + " %")
        b.metric("Eye openness", fmt(snap["rel"], ".2f"), help=f"closed below {snap['closed_rel']:.2f}")
        c.metric("Mouth (MAR)", fmt(snap["mar"], ".2f"))
        d, e, f = st.columns(3)
        d.metric("Yaw", fmt(snap["dyaw"], "+.0f") + " deg")
        e.metric("Pitch", fmt(snap["dpitch"], "+.0f") + " deg")
        f.metric("Est. reaction time", fmt(snap["pred_rt"], ".0f") + " ms")
        g, h = st.columns(2)
        g.metric("Looking", snap["look"])
        h.metric("Behaviour", f"{snap['beh_cls']} ({snap['beh_conf']:.2f})" if snap["yolo_on"] else "off")
        if snap["yolo_on"] and snap["beh_probs"] is not None and len(snap["beh_probs"]) == len(snap["yolo_names"]):
            st.plotly_chart(beh_bars(snap["yolo_names"], snap["beh_probs"]), key="beh")
        if snap["perclos_data_s"] < PERCLOS_MIN_DATA_S:
            st.caption(f"PERCLOS alarm warms up: {snap['perclos_data_s']:.0f} / {PERCLOS_MIN_DATA_S:.0f} s of data.")

    if snap.get("lighting"):
        st.warning(snap["lighting"])
    st.caption(f"{snap.get('fps', 0):.0f} fps processed | sensor {snap.get('ms_sensor', 0):.0f} ms, "
               f"rest {snap.get('ms_step', 0):.0f} ms per frame" + (f" | brightness {snap['luma']:.0f}" if "luma" in snap else ""))

    # browser alarm: audio element exists for ~1 s after each beep so autoplay fires once per beep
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
            r3.plotly_chart(trend(df, "p", "p(drowsy)", cfg["p_caution"], P_DROWSY_HIGH, yrange=[0, 1]), key="c_p")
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
        # built only on click: a DataFrame + CSV of up to 12000 rows every refresh made the app slower over time
        if st.button("Build session summary and CSV", key="build_csv"):
            _, _, _, _, log, _ = proc.read_state(with_log=True)
            if log:
                ldf = pd.DataFrame(log, columns=LOG_COLS + ["p_" + n for n in snap["yolo_names"]])
                st.session_state["session_summary"] = dict(
                    duration=ldf["t_s"].iloc[-1] / 60, mean_p=ldf["p_drowsy"].mean(),
                    max_perclos=ldf["perclos"].max(), face=ldf["face_found"].mean(),
                    csv=ldf.to_csv(index=False).encode())
            else:
                st.session_state.pop("session_summary", None)
        ss = st.session_state.get("session_summary")
        if ss:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Duration", f"{ss['duration']:.1f} min")
            s2.metric("Mean p(drowsy)", fmt(ss["mean_p"] * 100, ".0f") + " %")
            s3.metric("Max PERCLOS", fmt(ss["max_perclos"] * 100, ".1f") + " %")
            s4.metric("Face visible", f"{ss['face'] * 100:.0f} %")
            st.download_button("Download session log (CSV)", ss["csv"],
                               file_name="live_session_log.csv", mime="text/csv")
            st.caption("Snapshot from the moment you pressed the button. Logged at 5 Hz, same columns as the demo's "
                       "`live_session_log.csv` (plus one p_<class> column per behaviour).")
        else:
            st.caption("Press the button to build a summary and CSV of the session so far.")

    with tab_cal:
        p = snap["profile"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Baseline EAR (open eyes)", fmt(p["base_ear"], ".3f"))
        c2.metric("Closed-eye threshold", fmt(p["closed_rel"], ".2f"), help="eyes count as closed below this fraction of baseline")
        c3.metric("Blink confirm score", fmt(p["blink_confirm"], ".2f"))
        st.caption(f"Note: {snap['profile_note']}. Face width {p['face_w'] * 100:.0f}% of frame, "
                   f"calibration brightness {p['luma']:.0f}.")


details(proc, cfg)