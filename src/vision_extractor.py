"""Per-frame vision features: EAR, MAR, pitch, yaw (all NaN when no face)."""
import numpy as np
import cv2

R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
_FACE_MESH = None


def _get_mesh():
    global _FACE_MESH
    if _FACE_MESH is None:
        import mediapipe as mp
        _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1,
            refine_landmarks=False, min_detection_confidence=0.5)
    return _FACE_MESH


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def eye_aspect_ratio(p, ids):
    p1, p2, p3, p4, p5, p6 = (p[i] for i in ids)
    return (_d(p2, p6) + _d(p3, p5)) / (2.0 * _d(p1, p4))


def mouth_aspect_ratio(p):
    return _d(p[13], p[14]) / _d(p[78], p[308])


def features_from_landmarks(p):
    """p: (468, 2) normalized landmarks -> [EAR, MAR, pitch, yaw].
    pitch/yaw are geometric proxies (ratios), not degrees."""
    ear = (eye_aspect_ratio(p, R_EYE) + eye_aspect_ratio(p, L_EYE)) / 2
    mar = mouth_aspect_ratio(p)
    w = _d(p[234], p[454])
    h = _d(p[10], p[152])
    yaw = (p[1][0] - (p[234][0] + p[454][0]) / 2) / w
    pitch = (p[1][1] - (p[10][1] + p[152][1]) / 2) / h
    return [float(ear), float(mar), float(pitch), float(yaw)]


def extract(img_bgr):
    """One BGR frame -> [EAR, MAR, pitch, yaw], or 4 NaN if no face / any failure."""
    nan = [np.nan] * 4
    if img_bgr is None:
        return nan
    try:
        res = _get_mesh().process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return nan
        lm = res.multi_face_landmarks[0].landmark
        p = np.array([[l.x, l.y] for l in lm])
        return features_from_landmarks(p)
    except Exception:
        return nan