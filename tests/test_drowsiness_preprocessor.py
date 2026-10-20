import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.drowsiness_preprocessor import window_features

N = 20
Z = np.zeros(N)
FR = np.arange(N)


def test_perclos_half():
    ear = np.array([0.5] * 10 + [1.0] * 10)
    f = window_features(FR, ear, Z, Z, Z)
    assert abs(f["perclos"] - 0.5) < 1e-9


def test_no_face_fraction():
    ear = np.array([0.5] * 10 + [1.0] * 10)
    ear[:6] = np.nan
    f = window_features(FR, ear, Z, Z, Z)
    assert abs(f["no_face_fraction"] - 0.3) < 1e-9


def test_all_nan_returns_none():
    assert window_features(FR, np.full(N, np.nan), Z, Z, Z) is None


def test_too_few_valid_returns_none():
    ear = np.full(N, np.nan)
    ear[:9] = 1.0
    assert window_features(FR, ear, Z, Z, Z, min_valid=10) is None