"""Window-level features for the drowsiness model."""
import numpy as np


def add_baseline(df, group_cols=("subject", "scenario")):
    """Divide EAR/MAR by the per-group median, subtract the median from pitch/yaw.
    Needs columns EAR, MAR, pitch, yaw. Returns a copy with EARn, MARn, pitchn, yawn_."""
    out = df.copy()
    g = out.groupby(list(group_cols))
    out["EARn"] = out["EAR"] / g["EAR"].transform("median")
    out["MARn"] = out["MAR"] / g["MAR"].transform("median")
    out["pitchn"] = out["pitch"] - g["pitch"].transform("median")
    out["yawn_"] = out["yaw"] - g["yaw"].transform("median")
    return out


def run_lengths(mask, frames):
    """Lengths (in frame numbers) of consecutive True runs."""
    runs, start, prev = [], None, None
    for m, f in zip(mask, frames):
        if m:
            if start is None:
                start = f
            prev = f
        elif start is not None:
            runs.append(prev - start + 1)
            start = None
    if start is not None:
        runs.append(prev - start + 1)
    return runs


def window_features(frames, ear, mar, pitch, yaw,
                    closed_thr=0.80, mar_thr=4.0, min_valid=10):
    """One window of normalized signals -> dict of features, or None if too few valid frames."""
    frames, ear, mar, pitch, yaw = (np.asarray(a, dtype=float) for a in (frames, ear, mar, pitch, yaw))
    valid = ~np.isnan(ear)
    if valid.sum() < min_valid:
        return None
    closed = (ear < closed_thr) & valid
    yawn = (mar > mar_thr) & ~np.isnan(mar)
    cr = run_lengths(closed, frames)
    yr = run_lengths(yawn, frames)
    return {
        "perclos": closed.sum() / valid.sum(),
        "ear_mean": np.nanmean(ear), "ear_std": np.nanstd(ear), "ear_min": np.nanmin(ear),
        "longest_closure": max(cr) if cr else 0,
        "blink_count": len(cr),
        "longest_mar_run": max(yr) if yr else 0,
        "mar_mean": np.nanmean(mar),
        "pitch_mean": np.nanmean(pitch), "pitch_std": np.nanstd(pitch),
        "yaw_mean": np.nanmean(yaw), "yaw_std": np.nanstd(yaw),
        "no_face_fraction": 1 - valid.mean(),
    }