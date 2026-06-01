"""Deadlift (experimental) and constant/helper consistency."""
import numpy as np
import pytest

from core.pose_extractor import Keypoints
from core.risk_scorer import score_movement, VALGUS_RATIO_CUTOFF, _view_label
from core.phase_detector import deadlift_segments, detect_deadlift_reps

J = Keypoints.JOINTS


def _deadlift_seq(n=200, period=40, sh_phase=0.0):
    """Cyclic hip/shoulder signal; sh_phase>0 lags the shoulders (rolling)."""
    t = np.arange(n)
    hip = 0.6 + 0.2 * np.cos(2 * np.pi * t / period)
    sh = 0.4 + 0.2 * np.cos(2 * np.pi * t / period + sh_phase)
    kps = [Keypoints(np.zeros((33, 3)), np.ones(33), timestamp_ms=i * 33) for i in range(n)]
    mets = [{"view": "frontal", "frontality": 1.0,
             "hip_center_y": float(hip[i]), "shoulder_center_y": float(sh[i]),
             "bar_tilt": 0.04} for i in range(n)]
    return kps, mets


def test_deadlift_segments_match_reps():
    # deadlift_segments and detect_deadlift_reps must agree (no diverging duplication)
    kps, mets = _deadlift_seq()
    segs = deadlift_segments(mets)
    reps = detect_deadlift_reps(kps, mets)
    assert len(segs) == len(reps)
    assert [(s, lo) for s, lo in segs] == [(r.setup_idx, r.lockout_idx) for r in reps]


def test_deadlift_scorer_runs_and_declares_rounding_unknown():
    _, mets = _deadlift_seq()
    rep = score_movement("deadlift", mets)
    labels = {f.label for f in rep.findings}
    assert "Schiena neutra (rounding)" in labels
    rounding = [f for f in rep.findings if f.label == "Schiena neutra (rounding)"][0]
    assert rounding.severity == "unknown"   # never assessed from the front


def test_deadlift_level_bar_not_flagged():
    _, mets = _deadlift_seq()
    rep = score_movement("deadlift", mets)
    tilt = [f for f in rep.findings if f.label == "Livellamento barra"][0]
    assert tilt.score == 0   # bar_tilt 0.04 < threshold


# ---------- coerenza costanti/helper ----------
def test_view_label_mapping():
    assert _view_label("frontal") == "frontale"
    assert _view_label("sagittal") == "laterale"
    assert _view_label("unknown") == "n/d"
    assert _view_label("qualcosa") == "qualcosa"   # fallback doesn't blow up


def test_valgus_cutoff_used_consistently():
    # just below the cutoff -> flagged; just above -> ok. Same threshold for squat and running.
    below = VALGUS_RATIO_CUTOFF - 0.05
    above = VALGUS_RATIO_CUTOFF + 0.05
    for sport, extra in [("squat", {"knee_flexion": 90}),
                         ("running", {"trunk_lean": 8, "knee_angle_left": 150,
                                      "knee_angle_right": 150})]:
        m_bad = [{"view": "frontal", "frontality": 0.95, "knee_valgus_ratio": below, **extra}
                 for _ in range(20)]
        m_ok = [{"view": "frontal", "frontality": 0.95, "knee_valgus_ratio": above, **extra}
                for _ in range(20)]
        label = "Valgismo ginocchio" if sport == "squat" else "Valgismo dinamico"
        bad = [f for f in score_movement(sport, m_bad).findings if f.label == label][0]
        ok = [f for f in score_movement(sport, m_ok).findings if f.label == label][0]
        assert bad.score > 0 and ok.score == 0
