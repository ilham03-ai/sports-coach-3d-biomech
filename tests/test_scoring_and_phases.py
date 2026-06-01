"""Scoring, phase detection, stereo and PDF (no MediaPipe). Labels reference Italian output."""
import os
import numpy as np
import pytest

from core.risk_scorer import score_movement
from core.pose_extractor import Keypoints

J = Keypoints.JOINTS


# ---------- Squat scoring ----------
def test_squat_valgus_flagged_from_ratio():
    m = [{"view": "frontal", "frontality": 0.95, "knee_flexion": 90,
          "knee_angle_left": 90, "knee_angle_right": 91,
          "knee_valgus_ratio": 0.7, "knee_asymmetry": 5} for _ in range(4)]
    rep = score_movement("squat", m)
    valg = [f for f in rep.findings if f.label == "Valgismo ginocchio"][0]
    assert valg.severity in ("warning", "danger") and valg.score > 0


def test_squat_deep_is_not_penalized():
    m = [{"view": "frontal", "frontality": 0.95, "knee_flexion": 50,
          "knee_angle_left": 50, "knee_angle_right": 50,
          "knee_valgus_ratio": 1.05, "knee_asymmetry": 3} for _ in range(4)]
    rep = score_movement("squat", m)
    depth = [f for f in rep.findings if f.label == "Profondità squat"][0]
    assert depth.score == 0


def test_squat_unassessable_when_not_frontal():
    m = [{"view": "sagittal", "frontality": 0.3, "knee_flexion": 90,
          "knee_angle_left": 90, "knee_angle_right": 90} for _ in range(4)]
    rep = score_movement("squat", m)
    valg = [f for f in rep.findings if f.label == "Valgismo ginocchio"][0]
    assert valg.severity == "unknown"


# ---------- regression for bug #1: running dynamic valgus is produced ----------
def test_running_dynamic_valgus_is_produced():
    m = [{"view": "frontal", "frontality": 0.95, "trunk_lean": 8,
          "knee_angle_left": 150, "knee_angle_right": 150,
          "knee_valgus_ratio": 0.7} for _ in range(20)]
    rep = score_movement("running", m)
    labels = [f.label for f in rep.findings]
    assert "Valgismo dinamico" in labels
    valg = [f for f in rep.findings if f.label == "Valgismo dinamico"][0]
    # ratio 0.7 < 0.9 -> must be flagged, not silently skipped
    assert valg.severity in ("warning", "danger") and valg.score > 0


def test_running_valgus_unknown_when_no_ratio():
    m = [{"view": "frontal", "frontality": 0.95, "trunk_lean": 8,
          "knee_angle_left": 150, "knee_angle_right": 150} for _ in range(20)]
    rep = score_movement("running", m)
    valg = [f for f in rep.findings if f.label == "Valgismo dinamico"][0]
    assert valg.severity == "unknown"


def test_overall_excludes_unknown():
    m = [{"view": "frontal", "frontality": 0.95, "knee_flexion": 50,
          "knee_angle_left": 50, "knee_angle_right": 50,
          "knee_valgus_ratio": 1.05, "knee_asymmetry": 3} for _ in range(4)]
    rep = score_movement("squat", m)
    # trunk lean is 'unknown' from the front and must not skew the mean
    scored = [f.score for f in rep.findings if f.severity != "unknown"]
    assert rep.overall_score == pytest.approx(np.mean(scored))


# ---------- Phase detection ----------
def _kp_seq(ts_ms):
    return [Keypoints(np.zeros((33, 3)), np.ones(33), timestamp_ms=t) for t in ts_ms]


def test_detect_squat_reps_counts_correctly():
    from core.phase_detector import detect_squat_reps
    fps, reps_n, per = 30, 5, 45
    n = reps_n * per
    knee = 175 - 42.5 * (1 - np.cos(2 * np.pi * np.arange(n) / per))
    ts = np.arange(n) / fps * 1000
    kps = _kp_seq(ts)
    mets = [{"knee_flexion": float(knee[i])} for i in range(n)]
    reps = detect_squat_reps(kps, mets)
    assert len(reps) == reps_n


def test_detect_gait_events_and_cadence():
    from core.phase_detector import detect_gait_events, estimate_cadence
    n, per = 90, 12
    kps = []
    ts = np.arange(n) / 30 * 1000
    yL = 0.8 + 0.1 * np.cos(2 * np.pi * np.arange(n) / per)
    yR = 0.8 + 0.1 * np.cos(2 * np.pi * np.arange(n) / per + np.pi)
    for i in range(n):
        img = np.zeros((33, 2), np.float32)
        img[J["left_ankle"]] = [0.4, yL[i]]
        img[J["right_ankle"]] = [0.6, yR[i]]
        kps.append(Keypoints(np.zeros((33, 3)), np.ones(33), timestamp_ms=ts[i],
                             image_landmarks=img))
    ev = detect_gait_events(kps)
    assert len(ev) >= 6
    assert estimate_cadence(ev) is not None and estimate_cadence(ev) > 0


# ---------- Triangolazione stereo ----------
def test_triangulation_recovers_3d():
    from core.stereo_calibration import StereoCalibration
    from core.triangulation import triangulate_points
    np.random.seed(0)
    W, H = 1280, 720
    K = np.array([[900, 0, 640], [0, 900, 360], [0, 0, 1]], float)
    ang = np.radians(-8)
    R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    calib = StereoCalibration(K, np.zeros(5), K, np.zeros(5), R,
                              np.array([[-300.0], [0], [0]]), (W, H))
    pts = np.random.uniform([-400, -600, 1800], [400, 600, 2200], (33, 3))

    def proj(P, X):
        h = np.hstack([X, np.ones((len(X), 1))]); p = (P @ h.T).T
        return p[:, :2] / p[:, 2:3]
    rec = triangulate_points(proj(calib.P1, pts), proj(calib.P2, pts), calib, undistort=False)
    assert np.max(np.linalg.norm(rec - pts, axis=1)) < 1e-2


# ---------- Auto-sync stereo ----------
@pytest.mark.parametrize("true_off", [0, 7, -12, 20])
def test_sync_offset_recovery(true_off):
    from core.stereo_sync import find_offset
    n = 200
    base = np.zeros(n); base[10] = 5
    for k in range(5):
        base[40 + k * 30:40 + k * 30 + 15] += np.sin(np.linspace(0, np.pi, 15)) * 2

    def norm(s): return (s - s.mean()) / s.std()
    left = norm(base)
    right = norm(np.roll(base, true_off))
    off, _ = find_offset(left, right, max_lag=60)
    assert off == true_off


# ---------- Report PDF ----------
def test_pdf_report_generated(tmp_path):
    from core.report_pdf import generate_pdf_report
    m = [{"view": "frontal", "frontality": 0.95, "knee_flexion": 88,
          "knee_angle_left": 88, "knee_angle_right": 89,
          "knee_valgus_ratio": 0.78, "knee_asymmetry": 10} for _ in range(4)]
    rep = score_movement("squat", m)
    out = tmp_path / "r.pdf"
    generate_pdf_report(str(out), "squat", rep)
    assert out.exists() and out.stat().st_size > 1000
