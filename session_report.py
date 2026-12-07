"""End-of-session report for the driver monitor: CSV log, driver rating and a PDF summary.

Pure Python (pandas, numpy; matplotlib and reportlab only for the PDF), so it can be tested without a camera.

    rep = build_report(log_rows, log_cols, events, counts, meta)
    rep["csv"], rep["events_csv"], rep["pdf"], rep["json"]      # bytes
    save_report(rep, Path("sessions"))                          # writes a folder with these files

The rating is a simple, transparent score defined by the team (see SCORE_WEIGHTS). It is NOT validated:
the weights are starting values, to be tuned later with data from the team's own drivers.
"""
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---- starting values for the rating (points lost per unit). Tune with real driver data later. ----
SCORE_WEIGHTS = dict(
    caution_share=40.0,        # points lost if p(drowsy) were above the caution level for 100% of the session
    microsleep_per_hour=5.0,   # per microsleep alert per hour
    drowsy_alert_per_hour=4.0, # per PERCLOS ("high eye-closure") alert per hour
    yawn_per_hour=1.0,         # per yawn per hour (capped at YAWN_CAP points)
    distracted_per_hour=5.0,   # per phone / turning alert per hour
    away_per_hour=3.0,         # per eyes-off-road alert per hour
    not_visible_per_hour=3.0,  # per driver-not-visible alert per hour
)
YAWN_CAP = 10.0
MIN_HOURS = 10.0 / 60.0        # rates use at least 10 minutes, so a very short session does not give extreme numbers
GRADES = [(90, "A", "Excellent"), (75, "B", "Good"), (60, "C", "Needs attention"), (0, "D", "Poor")]
RED_ALERTS = ("microsleep", "drowsy", "away", "distracted", "not_visible")
PHONE_CLASSES = ("talking_phone", "texting_phone")


def _share(mask, dt):
    tot = float(dt.sum())
    return float((mask * dt).sum() / tot) if tot > 0 else float("nan")


def _row_dt(t):
    """Seconds each log row stands for (capped, so a pause in the log does not count as monitored time)."""
    d = np.diff(t, append=t[-1] + (np.median(np.diff(t)) if len(t) > 1 else 0.2))
    return np.clip(d, 0, 1.0)


def summarize(log, events, counts, meta):
    """log: DataFrame with the app's log columns. Returns a flat dict of session numbers."""
    log = log.copy()
    t = log["t_s"].to_numpy(float)
    dt = _row_dt(t)
    dur_s = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    cfg = meta.get("cfg", {})
    p_caution = float(meta.get("p_caution", cfg.get("p_caution", 0.50))); p_high = float(meta.get("p_high", 0.70))
    perclos_alert = float(cfg.get("perclos_alert", 0.15)); closed_rel = float(meta.get("closed_rel", 0.30))
    found = log["face_found"].to_numpy(float) > 0

    out = dict(duration_s=dur_s, duration_min=dur_s / 60.0, rows=int(len(log)),
               face_visible=float(found.mean()) if len(log) else float("nan"),
               fps_mean=float(log["fps"].mean()) if "fps" in log and log["fps"].notna().any() else float("nan"))

    # ---- drowsiness ----
    p = log["p_drowsy"].to_numpy(float); ok = np.isfinite(p)
    out["p_available_share"] = float(ok.mean()) if len(p) else float("nan")
    if ok.any():
        out.update(p_mean=float(np.nanmean(p)), p_max=float(np.nanmax(p)),
                   p_peak_time_s=float(t[np.nanargmax(p)]),
                   caution_share=_share((p >= p_caution) & ok, dt * ok),
                   high_share=_share((p >= p_high) & ok, dt * ok))
        thirds = np.array_split(np.where(ok)[0], 3)
        if len(thirds[0]) >= 15 and len(thirds[-1]) >= 15 and dur_s >= 180:
            d = float(np.nanmean(p[thirds[-1]]) - np.nanmean(p[thirds[0]]))
            out["p_trend"] = "rising" if d > 0.10 else "falling" if d < -0.10 else "stable"
            out["p_trend_delta"] = d
        else:
            out["p_trend"] = "too short to tell"
    else:
        out.update(p_mean=float("nan"), p_max=float("nan"), p_peak_time_s=float("nan"),
                   caution_share=0.0, high_share=0.0, p_trend="no estimate (window never filled or fps too low)")
    perc = log["perclos"].to_numpy(float)
    out.update(perclos_mean=float(np.nanmean(perc)), perclos_max=float(np.nanmax(perc)),
               perclos_over_alert_share=_share(perc >= perclos_alert, dt))
    rel = log["ear_rel"].to_numpy(float)
    closed = np.isfinite(rel) & (rel < closed_rel)
    out["eyes_closed_share"] = _share(closed, dt)
    out["eye_openness_mean"] = float(np.nanmean(rel)) if np.isfinite(rel).any() else float("nan")
    # closures of two or more consecutive rows (>= 0.4 s). The log is 5 Hz, so ordinary blinks are not counted here.
    runs, cur = [], 0
    for c, d in zip(closed, dt):
        if c:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
    long_runs = [r for r in runs if r >= 2]
    out["long_closures"] = len(long_runs)
    out["longest_closure_s"] = float(max(runs) * step) if runs else 0.0

    # ---- attention ----
    dyaw = log["dyaw"].to_numpy(float); dpitch = log["dpitch"].to_numpy(float)
    ay, ap = float(meta.get("away_yaw_deg", 30.0)), float(meta.get("away_pitch_deg", 30.0))
    yr, pr = np.abs(dyaw) / ay, np.abs(dpitch) / ap
    away = np.isfinite(yr) & ((yr > 1) | (pr > 1))
    out["looking_away_share"] = _share(away, dt)
    yaw_pos_right, pitch_pos_down = bool(meta.get("yaw_positive_is_right", True)), bool(meta.get("pitch_positive_is_down", True))
    direction = np.where(~away, "ahead", np.where(yr >= pr, np.where((dyaw > 0) == yaw_pos_right, "right", "left"),
                                                   np.where((dpitch > 0) == pitch_pos_down, "down", "up")))
    out["direction_share"] = {d: _share(direction == d, dt) for d in ("left", "right", "up", "down")}
    out["not_visible_share"] = _share(~found, dt)

    pcols = [c for c in log.columns if c.startswith("p_") and c != "p_drowsy"]
    out["behaviour_share"] = {}
    if pcols:
        probs = log[pcols].to_numpy(float)
        have = np.isfinite(probs).all(axis=1)
        if have.any():
            top = np.nanargmax(np.where(np.isfinite(probs), probs, -1), axis=1)
            conf = probs[np.arange(len(probs)), top]
            conf_min = float(cfg.get("yolo_conf", 0.70))
            names = [c[2:] for c in pcols]
            for i, n in enumerate(names):
                out["behaviour_share"][n] = _share(have & (top == i) & (conf >= conf_min), dt)
            out["behaviour_available_share"] = float(have.mean())
    out["phone_share"] = float(sum(out["behaviour_share"].get(c, 0.0) or 0.0 for c in PHONE_CLASSES))

    # ---- alerts ----
    out["counts"] = {k: int(counts.get(k, 0)) for k in ("microsleep", "drowsy", "away", "distracted", "not_visible", "yawn", "caution")}
    hours = max(dur_s / 3600.0, MIN_HOURS)
    out["alerts_total"] = int(sum(out["counts"][k] for k in RED_ALERTS))
    out["alerts_per_hour"] = out["alerts_total"] / hours
    out["rate_hours_used"] = hours
    out["short_session"] = dur_s < 600
    return out


def rate(summary):
    """Transparent 0-100 rating from the summary. Two sub-scores averaged. NOT validated."""
    w, c, h = SCORE_WEIGHTS, summary["counts"], summary["rate_hours_used"]
    cs = summary.get("caution_share", 0.0)
    cs = 0.0 if cs is None or not np.isfinite(cs) else cs
    drowsiness = (100.0 - w["caution_share"] * cs - w["microsleep_per_hour"] * c["microsleep"] / h
                  - w["drowsy_alert_per_hour"] * c["drowsy"] / h - min(YAWN_CAP, w["yawn_per_hour"] * c["yawn"] / h))
    attention = (100.0 - w["distracted_per_hour"] * c["distracted"] / h - w["away_per_hour"] * c["away"] / h
                 - w["not_visible_per_hour"] * c["not_visible"] / h)
    drowsiness, attention = float(np.clip(drowsiness, 0, 100)), float(np.clip(attention, 0, 100))
    overall = 0.5 * drowsiness + 0.5 * attention
    letter, label = next((g, l) for lim, g, l in GRADES if overall >= lim)
    return dict(overall=round(overall, 1), drowsiness=round(drowsiness, 1), attention=round(attention, 1),
                grade=letter, label=label, weights=dict(SCORE_WEIGHTS),
                note=("Session shorter than 10 minutes: the rating is only indicative." if summary["short_session"] else ""))


def _clean_name(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "", str(s).strip().replace(" ", "_"))[:30] or "driver"


# ----------------------------------------------------------------------------- PDF
def _plots(log, events, summary, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = meta.get("cfg", {})
    t = log["t_s"].to_numpy(float) / 60.0
    ev_t = [(e["t_s"] / 60.0, e["event"]) for e in events if isinstance(e.get("t_s"), (int, float))]
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
    ax[0].plot(t, log["p_drowsy"], color="#2A8C82", lw=1.4)
    ax[0].axhline(float(meta.get("p_caution", cfg.get("p_caution", 0.5))), color="#D98A1E", ls="--", lw=1, label="caution level")
    ax[0].axhline(float(meta.get("p_high", 0.7)), color="#C7362F", ls=":", lw=1, label="elevated level")
    ax[0].set_ylim(0, 1); ax[0].set_ylabel("p(drowsy)"); ax[0].legend(loc="upper left", fontsize=7, frameon=False)
    ax[0].set_title("p(drowsy): how much the last minute looks like a sleepy session (experimental)", fontsize=9)
    ax[1].plot(t, log["perclos"], color="#1F3A5F", lw=1.4)
    ax[1].axhline(float(cfg.get("perclos_alert", 0.15)), color="#C7362F", ls="--", lw=1, label="PERCLOS alert level")
    ax[1].set_ylim(0, max(0.4, float(np.nanmax(log["perclos"])) * 1.1)); ax[1].set_ylabel("PERCLOS (60 s)")
    ax[1].legend(loc="upper left", fontsize=7, frameon=False)
    ax[2].plot(t, log["ear_rel"], color="#5B6472", lw=0.8)
    ax[2].axhline(float(meta.get("closed_rel", 0.30)), color="#C7362F", ls="--", lw=1, label="closed-eye level")
    ax[2].set_ylabel("eye openness"); ax[2].set_xlabel("minutes since monitoring started")
    ax[2].legend(loc="lower left", fontsize=7, frameon=False)
    for a in ax:
        for x, _ in ev_t:
            a.axvline(x, color="#C7362F", alpha=0.18, lw=1)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    b1 = io.BytesIO(); fig.savefig(b1, format="png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ds = {"ahead": 1 - (summary["looking_away_share"] or 0) - (summary["not_visible_share"] or 0)}
    ds.update(summary["direction_share"]); ds["face not visible"] = summary["not_visible_share"]
    ds = {k: max(0.0, float(v or 0)) * 100 for k, v in ds.items()}
    ax[0].barh(list(ds), list(ds.values()), color="#2A8C82"); ax[0].invert_yaxis()
    ax[0].set_xlabel("% of time"); ax[0].set_title("Where the driver looked", fontsize=9)
    bs = {k: float(v or 0) * 100 for k, v in summary["behaviour_share"].items()}
    if bs:
        cols = ["#D98A1E" if k in ("talking_phone", "texting_phone", "turning") else "#2A8C82" for k in bs]
        ax[1].barh(list(bs), list(bs.values()), color=cols); ax[1].invert_yaxis()
        ax[1].set_title("Behaviour model (confident predictions)", fontsize=9)
    else:
        ax[1].text(0.5, 0.5, "behaviour model off", ha="center", va="center"); ax[1].axis("off")
    ax[1].set_xlabel("% of time")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    b2 = io.BytesIO(); fig.savefig(b2, format="png", dpi=170); plt.close(fig)
    return b1.getvalue(), b2.getvalue()


def _f(v, spec=".2f", none="-"):
    return none if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def make_pdf(summary, score, log, events, meta):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    NAVY, TEAL, ZEBRA = colors.HexColor("#1F3A5F"), colors.HexColor("#2A8C82"), colors.HexColor("#EEF2F7")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12.5)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=17, textColor=NAVY, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=11, textColor=TEAL, spaceBefore=8, spaceAfter=3)

    def table(rows, widths, header=True):
        t = Table(rows, colWidths=widths)
        st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
              ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, ZEBRA])]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                   ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5)]
        t.setStyle(TableStyle(st)); return t

    cfg, c = meta.get("cfg", {}), summary["counts"]
    story = [Paragraph("Driver session report", h1),
             Paragraph("Experimental driver-monitoring demo. Not a validated safety device.", small), Spacer(1, 4)]
    story.append(table([
        ["Driver", meta.get("driver_id") or "-", "Started", meta.get("started_at", "-")],
        ["Duration", f"{summary['duration_min']:.1f} min", "Average fps", _f(summary["fps_mean"], ".1f")],
        ["Face visible", f"{_f(summary['face_visible'] * 100, '.0f')} %", "Self-rated sleepiness (KSS)", str(meta.get("kss") or "-")],
        ["Baseline EAR", _f(meta.get("base_ear"), ".3f"), "Closed-eye level", _f(meta.get("closed_rel"), ".2f") + " of baseline"],
    ], [38 * mm, 40 * mm, 48 * mm, 48 * mm], header=False))

    big = ParagraphStyle("big", parent=body, fontName="Helvetica-Bold", fontSize=26, textColor=NAVY, leading=30)
    story += [Paragraph("Driver rating", h2),
              table([[Paragraph(f"{score['overall']:.0f} / 100", big), Paragraph(f"Grade {score['grade']}: {score['label']}", h2),
                      f"Drowsiness {score['drowsiness']:.0f}\nAttention {score['attention']:.0f}"]], [45 * mm, 70 * mm, 55 * mm], header=False),
              Paragraph("The rating is a simple score defined by the team: 100 minus points for time with a raised p(drowsy), and for "
                        "alerts per hour (microsleep, PERCLOS, yawns, phone or turning, looking away, face not visible); the final score is the "
                        "average of a drowsiness part and an attention part. The weights are starting values and have not been validated. "
                        + score["note"], small)]

    story += [Paragraph("Drowsiness", h2), table([
        ["Measure", "Value"],
        ["p(drowsy), mean / max", f"{_f(summary['p_mean'])} / {_f(summary['p_max'])}"],
        ["Time with p(drowsy) at or above the caution level", f"{_f((summary['caution_share'] or 0) * 100, '.0f')} %"],
        ["Time at or above the elevated level", f"{_f((summary['high_share'] or 0) * 100, '.0f')} %"],
        ["Trend over the session", summary["p_trend"]],
        ["PERCLOS, mean / max", f"{_f(summary['perclos_mean'] * 100, '.1f')} % / {_f(summary['perclos_max'] * 100, '.1f')} %"],
        ["Time with PERCLOS above the alert level", f"{_f((summary['perclos_over_alert_share'] or 0) * 100, '.0f')} %"],
        ["Share of time eyes were closed", f"{_f((summary['eyes_closed_share'] or 0) * 100, '.1f')} %"],
        ["Eye closures of 0.4 s or longer (longest)", f"{summary['long_closures']} ({summary['longest_closure_s']:.1f} s)"],
        ["Microsleep alerts / PERCLOS alerts / yawns", f"{c['microsleep']} / {c['drowsy']} / {c['yawn']}"],
    ], [110 * mm, 60 * mm])]
    if summary["p_available_share"] < 0.5:
        story.append(Paragraph("p(drowsy) was available for less than half of the session (the 60 s window needs time to fill, "
                               "and it pauses when the processed frame rate is too low).", small))
    p1, p2 = _plots(log, events, summary, meta)
    story += [Spacer(1, 4), Image(io.BytesIO(p1), width=170 * mm, height=170 * mm * 6.4 / 7.2), PageBreak()]

    story += [Paragraph("Attention", h2), table([
        ["Measure", "Value"],
        ["Time looking away from the road", f"{_f((summary['looking_away_share'] or 0) * 100, '.0f')} %"],
        ["Time on the phone (talking or texting)", f"{_f(summary['phone_share'] * 100, '.0f')} %"],
        ["Time the face was not visible", f"{_f((summary['not_visible_share'] or 0) * 100, '.0f')} %"],
        ["Alerts: eyes off road / distracted / not visible", f"{c['away']} / {c['distracted']} / {c['not_visible']}"],
    ], [110 * mm, 60 * mm]), Spacer(1, 4), Image(io.BytesIO(p2), width=170 * mm, height=170 * mm * 2.5 / 7.2)]

    story += [Paragraph("Alerts", h2), table([
        ["Alert type", "Count", "Per hour"],
        *[[n, str(c[k]), _f(c[k] / summary["rate_hours_used"], ".1f")] for n, k in
          [("Microsleep (eyes closed)", "microsleep"), ("Drowsy (PERCLOS)", "drowsy"), ("Eyes off road", "away"),
           ("Distracted (phone, turning)", "distracted"), ("Driver not visible", "not_visible")]],
        ["Total red alerts", str(summary["alerts_total"]), _f(summary["alerts_per_hour"], ".1f")],
    ], [110 * mm, 30 * mm, 30 * mm]),
        Paragraph("For a driver who was alert the whole time, every red alert is a false alarm, so the total per hour is the false-alarm "
                  "rate of the current alert levels. Rates use at least 10 minutes of monitoring.", small)]

    if events:
        rows = [["Time", "Event", "p(drowsy)", "PERCLOS"]] + [
            [e.get("time", ""), str(e.get("event", ""))[:46], _f(e.get("p_drowsy")), _f(e.get("perclos"))] for e in events[:30]]
        story += [Paragraph("Events" + (" (first 30)" if len(events) > 30 else ""), h2), table(rows, [28 * mm, 82 * mm, 30 * mm, 30 * mm])]

    story += [Paragraph("How to read this report", h2), Paragraph(
        "p(drowsy) comes from a logistic-regression model trained on the DROZY dataset (14 drivers) to tell sleepy sessions from rested "
        "ones. It is exploratory, scores do not transfer well between drivers, and its levels are placeholders to be calibrated with "
        "this team's own driver data. The red alerts come from fixed rules, not from that model. The log is written at 5 Hz, so ordinary "
        "blinks are not counted, only closures of 0.4 s or longer.", small)]

    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(18 * mm, 10 * mm, "Driver monitor - session report (experimental)")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}"); canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                      title="Driver session report").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ----------------------------------------------------------------------------- public API
def build_report(log_rows, log_cols, events, counts, meta):
    """Everything the app needs at the end of a session. Never raises for a missing PDF library: see rep['pdf_error']."""
    log = pd.DataFrame(log_rows, columns=log_cols)
    ev = [dict(e) for e in events]
    summary = summarize(log, ev, counts, meta)
    score = rate(summary)
    name = time.strftime("%Y%m%d_%H%M%S") + "_" + _clean_name(meta.get("driver_id"))
    rep = dict(name=name, summary=summary, score=score, log=log,
               csv=log.to_csv(index=False).encode(),
               events_csv=pd.DataFrame(ev).to_csv(index=False).encode(), pdf=None, pdf_error=None)
    try:
        rep["pdf"] = make_pdf(summary, score, log, ev, meta)
    except Exception as e:  # missing reportlab / matplotlib, or a plotting problem
        rep["pdf_error"] = f"{type(e).__name__}: {e}"
    meta_out = {k: v for k, v in meta.items() if k not in ("cfg",)}
    rep["json"] = json.dumps(dict(meta=meta_out, cfg=meta.get("cfg", {}), summary=summary, score=score), indent=2,
                             default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o)).encode()
    return rep


def save_report(rep, folder):
    """Writes session_log.csv, session_events.csv, session_summary.json and session_report.pdf into folder/<name>/."""
    d = Path(folder) / rep["name"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "session_log.csv").write_bytes(rep["csv"])
    (d / "session_events.csv").write_bytes(rep["events_csv"])
    (d / "session_summary.json").write_bytes(rep["json"])
    if rep.get("pdf"):
        (d / "session_report.pdf").write_bytes(rep["pdf"])
    return d