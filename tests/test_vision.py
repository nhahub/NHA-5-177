import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.vision_extractor import (extract, features_from_landmarks,
                                  eye_aspect_ratio, mouth_aspect_ratio, R_EYE)


def _blank_points():
    return np.zeros((468, 2))


def test_known_ear():
    p = _blank_points()
    p[33], p[133] = (0, 0), (4, 0)          # eye corners: width 4
    p[160], p[144] = (1, 1), (1, -1)        # vertical pair 1: 2
    p[158], p[153] = (3, 1), (3, -1)        # vertical pair 2: 2
    assert abs(eye_aspect_ratio(p, R_EYE) - 0.5) < 1e-9   # (2+2)/(2*4)


def test_known_mar():
    p = _blank_points()
    p[13], p[14] = (0, 1), (0, -1)          # opening: 2
    p[78], p[308] = (-2, 0), (2, 0)         # width: 4
    assert abs(mouth_aspect_ratio(p) - 0.5) < 1e-9


def test_blank_image_is_nan():
    out = extract(np.zeros((480, 640, 3), dtype=np.uint8))
    assert len(out) == 4 and all(np.isnan(out))


def test_none_image_is_nan():
    assert all(np.isnan(extract(None)))