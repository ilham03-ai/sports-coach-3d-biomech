"""Pure biomechanics metrics (no MediaPipe). Test names/labels reference Italian output."""
import numpy as np
import pytest

from core.biomechanics import (
    angle_3d, knee_valgus_ratio, asymmetry_index, trunk_lean_angle,
    detect_view, BiomechanicsAnalyzer,
)
from core.pose_extractor import Keypoints

J = Keypoints.JOINTS


def _blank(visible=1.0):
    lm = np.zeros((33, 3), dtype=np.float32)
    vis = np.full(33, visible, dtype=np.float32)
    return lm, vis


def _kp_with_knee(angle_deg, side="left", ts=0.0, visible=1.0, img=None):
    """Costruisce un Keypoints con un angolo di ginocchio noto (vertice = ginocchio)."""
    lm, vis = _blank(visible)
    th = np.radians(angle_deg)
    knee = np.array([0, 0, 0], float)
    hip = np.array([0, 1, 0], float)              # ramo verticale
    ankle = np.array([np.sin(th), np.cos(th), 0], float)  # angolo th dal ramo hip
    lm[J[f"{side}_hip"]] = hip
    lm[J[f"{side}_knee"]] = knee
    lm[J[f"{side}_ankle"]] = ankle
    return Keypoints(landmarks=lm, visibility=vis, timestamp_ms=ts, image_landmarks=img)


# ---------- angle_3d ----------
@pytest.mark.parametrize("expected", [30, 60, 90, 120, 170])
def test_angle_3d_recovers_known_angle(expected):
    th = np.radians(expected)
    a = np.array([0, 1, 0.0])
    b = np.array([0, 0, 0.0])
    c = np.array([np.sin(th), np.cos(th), 0.0])
    assert angle_3d(a, b, c) == pytest.approx(expected, abs=1e-3)


# ---------- knee_valgus_ratio ----------
def test_valgus_ratio_knees_out_is_high():
    # knees wider than ankles -> ratio > 1 (good)
    lk, rk = np.array([-0.3, 0, 0]), np.array([0.3, 0, 0])
    la, ra = np.array([-0.2, -1, 0]), np.array([0.2, -1, 0])
    assert knee_valgus_ratio(lk, rk, la, ra) > 1.0


def test_valgus_ratio_knees_in_is_low():
    # ginocchia che cedono dentro -> ratio < 1 (valgismo)
    lk, rk = np.array([-0.1, 0, 0]), np.array([0.1, 0, 0])
    la, ra = np.array([-0.3, -1, 0]), np.array([0.3, -1, 0])
    assert knee_valgus_ratio(lk, rk, la, ra) < 1.0


def test_valgus_ratio_independent_of_depth():
    # changing vertical position (depth) must not change the ratio
    lk, rk = np.array([-0.25, 0, 0]), np.array([0.25, 0, 0])
    la, ra = np.array([-0.25, -1, 0]), np.array([0.25, -1, 0])
    r1 = knee_valgus_ratio(lk, rk, la, ra)
    la2, ra2 = np.array([-0.25, -2, 0]), np.array([0.25, -2, 0])
    r2 = knee_valgus_ratio(lk, rk, la2, ra2)
    assert r1 == pytest.approx(r2)


# ---------- asymmetry ----------
def test_asymmetry_zero_when_equal():
    assert asymmetry_index(90, 90) == pytest.approx(0)


def test_asymmetry_positive_when_different():
    assert asymmetry_index(80, 100) > 15


# ---------- trunk lean ----------
def test_trunk_lean_vertical_is_zero():
    sh = np.array([0, 0, 0.0]); hip = np.array([0, 1, 0.0])  # shoulder sopra hip
    assert trunk_lean_angle(sh, hip) == pytest.approx(0, abs=0.05)


def test_trunk_lean_45deg():
    sh = np.array([1, -1, 0.0]); hip = np.array([0, 0, 0.0])
    assert trunk_lean_angle(sh, hip) == pytest.approx(45, abs=0.05)


# ---------- detect_view ----------
def _kp_frontal():
    lm, vis = _blank()
    img = np.zeros((33, 2), np.float32)
    # wide shoulders in image, vertical torso -> frontal
    img[J["left_shoulder"]] = [0.3, 0.3]; img[J["right_shoulder"]] = [0.7, 0.3]
    img[J["left_hip"]] = [0.4, 0.7]; img[J["right_hip"]] = [0.6, 0.7]
    lm[J["left_shoulder"]] = [-0.2, 0.3, 0]; lm[J["right_shoulder"]] = [0.2, 0.3, 0]
    lm[J["left_hip"]] = [-0.1, -0.3, 0]; lm[J["right_hip"]] = [0.1, -0.3, 0]
    return Keypoints(lm, vis, image_landmarks=img)


def _kp_sagittal():
    lm, vis = _blank()
    img = np.zeros((33, 2), np.float32)
    # shoulders nearly overlapping in image (profile) but wide in 3D
    img[J["left_shoulder"]] = [0.49, 0.3]; img[J["right_shoulder"]] = [0.51, 0.3]
    img[J["left_hip"]] = [0.49, 0.7]; img[J["right_hip"]] = [0.51, 0.7]
    lm[J["left_shoulder"]] = [-0.2, 0.3, 0]; lm[J["right_shoulder"]] = [0.2, 0.3, 0]
    lm[J["left_hip"]] = [-0.1, -0.3, 0]; lm[J["right_hip"]] = [0.1, -0.3, 0]
    return Keypoints(lm, vis, image_landmarks=img)


def test_detect_view_frontal():
    view, fr = detect_view(_kp_frontal())
    assert view == "frontal" and fr > 0.8


def test_detect_view_sagittal():
    view, fr = detect_view(_kp_sagittal())
    assert view == "sagittal" and fr < 0.5


# ---------- regression for bug #3: angular-velocity alignment ----------
def test_angular_velocity_alignment_with_missing_frame():
    """An occluded leg in one frame must not shift the velocities on later frames."""
    bio = BiomechanicsAnalyzer()
    # frames 0,2,3 have the left knee; frame 1 is occluded (low visibility)
    kps = [
        _kp_with_knee(100, ts=0),
        _kp_with_knee(110, ts=100, visible=0.0),   # occluded -> no knee_angle_left
        _kp_with_knee(120, ts=200),
        _kp_with_knee(150, ts=300),
    ]
    mets = bio.analyze_sequence(kps)
    assert "knee_angle_left" not in mets[1]        # occluded: no angle, no velocity
    assert "knee_angle_left_vel" not in mets[0]    # first valid frame: no derivative
    # 0->2 (100->120 in 0.2s = 100 deg/s) attached to frame 2
    assert mets[2]["knee_angle_left_vel"] == pytest.approx(100.0, abs=1.0)
    # 2->3 (120->150 in 0.1s = 300 deg/s) attached to frame 3
    assert mets[3]["knee_angle_left_vel"] == pytest.approx(300.0, abs=1.0)
