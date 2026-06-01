"""
Angles, symmetry and angular velocity from keypoint sequences. Angles in degrees,
velocities in deg/s.
"""
import numpy as np
from typing import List, Optional
from .pose_extractor import Keypoints


def angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC at vertex b, in degrees."""
    ba, bc = a - b, c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def knee_valgus_ratio(left_knee, right_knee, left_ankle, right_ankle) -> float:
    """
    Knee-width / ankle-width in the frontal plane (x axis). A depth-independent proxy for
    valgus: ~1.0 aligned, >1.0 knees-out (fine), <1.0 caving inward. Unlike the
    hip-knee-ankle angle it doesn't close up with flexion — see DECISIONS.md.
    """
    knee_width = abs(left_knee[0] - right_knee[0])
    ankle_width = abs(left_ankle[0] - right_ankle[0])
    return float(knee_width / (ankle_width + 1e-6))


def trunk_lean_angle(shoulder_mid: np.ndarray, hip_mid: np.ndarray) -> float:
    """Trunk tilt from vertical, in degrees."""
    vec = shoulder_mid - hip_mid
    cos_a = np.dot(vec, [0.0, -1.0, 0.0]) / (np.linalg.norm(vec) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def asymmetry_index(left: float, right: float) -> float:
    """L/R percentage difference vs the mean, 0-100 (~15% is the practical cutoff)."""
    mean = (abs(left) + abs(right)) / 2.0 + 1e-8
    return abs(left - right) / mean * 100


def angular_velocity(angles: List[float], timestamps_ms: List[float]) -> List[float]:
    """Numerical derivative of the angle series (deg/s); returns len(angles)-1 values."""
    if len(angles) < 2:
        return [0.0]
    dt = np.diff(timestamps_ms) / 1000.0
    return list(np.diff(angles) / (dt + 1e-8))


# frontality thresholds (≈ cosine of torso yaw)
FRONTAL_THRESHOLD = 0.80    # >= → front view (yaw < ~37°): coronal plane visible
SAGITTAL_THRESHOLD = 0.50   # <= → side view (yaw > 60°): sagittal plane visible

# Min visibility to emit BILATERAL metrics (valgus, asymmetry). Below this at least one leg
# is poorly tracked and would yield fake values — see DECISIONS.md.
BILATERAL_VIS_THRESHOLD = 0.85


def detect_view(kp: Keypoints):
    """
    Athlete/camera orientation. Compares projected shoulder width to the real 3D width,
    both normalized by torso height: the ratio is ≈ cos(yaw) (~1 front, ~0 profile).
    Returns (view, frontality), view in {frontal, sagittal, oblique, unknown}.
    """
    if kp.image_landmarks is None:
        return "unknown", 0.0
    L, W, J = kp.image_landmarks, kp.landmarks, Keypoints.JOINTS

    img_sh = abs(L[J["left_shoulder"]][0] - L[J["right_shoulder"]][0])
    sh_mid = (L[J["left_shoulder"]] + L[J["right_shoulder"]]) / 2
    hip_mid = (L[J["left_hip"]] + L[J["right_hip"]]) / 2
    img_torso = abs(sh_mid[1] - hip_mid[1]) + 1e-6

    w_sh = np.linalg.norm(W[J["left_shoulder"]] - W[J["right_shoulder"]])
    w_torso = (np.linalg.norm(W[J["left_shoulder"]] - W[J["left_hip"]])
               + np.linalg.norm(W[J["right_shoulder"]] - W[J["right_hip"]])) / 2 + 1e-6

    frontality = float(min((img_sh / img_torso) / (w_sh / w_torso), 1.0))

    if frontality >= FRONTAL_THRESHOLD:
        view = "frontal"
    elif frontality <= SAGITTAL_THRESHOLD:
        view = "sagittal"
    else:
        view = "oblique"
    return view, frontality


class BiomechanicsAnalyzer:
    def analyze_frame(self, kp: Keypoints) -> dict:
        metrics = {}

        view, frontality = detect_view(kp)
        metrics["view"] = view
        metrics["frontality"] = frontality

        if all(kp.is_visible(j) for j in ["left_hip", "left_knee", "left_ankle"]):
            metrics["knee_angle_left"] = angle_3d(
                kp.get("left_hip"), kp.get("left_knee"), kp.get("left_ankle"))
        if all(kp.is_visible(j) for j in ["right_hip", "right_knee", "right_ankle"]):
            metrics["knee_angle_right"] = angle_3d(
                kp.get("right_hip"), kp.get("right_knee"), kp.get("right_ankle"))

        # "robust" flexion: prefer the better-seen leg; an occluded one gives wrong numbers
        J = Keypoints.JOINTS
        vis_l, vis_r = kp.visibility[J["left_knee"]], kp.visibility[J["right_knee"]]
        if "knee_angle_left" in metrics and "knee_angle_right" in metrics:
            if abs(vis_l - vis_r) > 0.1:
                metrics["knee_flexion"] = (metrics["knee_angle_left"] if vis_l > vis_r
                                           else metrics["knee_angle_right"])
            else:
                metrics["knee_flexion"] = (metrics["knee_angle_left"] + metrics["knee_angle_right"]) / 2
        elif "knee_angle_left" in metrics:
            metrics["knee_flexion"] = metrics["knee_angle_left"]
        elif "knee_angle_right" in metrics:
            metrics["knee_flexion"] = metrics["knee_angle_right"]

        if all(kp.is_visible(j) for j in ["left_shoulder", "left_hip", "left_knee"]):
            metrics["hip_angle_left"] = angle_3d(
                kp.get("left_shoulder"), kp.get("left_hip"), kp.get("left_knee"))
        if all(kp.is_visible(j) for j in ["right_shoulder", "right_hip", "right_knee"]):
            metrics["hip_angle_right"] = angle_3d(
                kp.get("right_shoulder"), kp.get("right_hip"), kp.get("right_knee"))

        if all(kp.is_visible(j) for j in ["left_knee", "left_ankle", "left_foot_index"]):
            metrics["ankle_angle_left"] = angle_3d(
                kp.get("left_knee"), kp.get("left_ankle"), kp.get("left_foot_index"))
        if all(kp.is_visible(j) for j in ["right_knee", "right_ankle", "right_foot_index"]):
            metrics["ankle_angle_right"] = angle_3d(
                kp.get("right_knee"), kp.get("right_ankle"), kp.get("right_foot_index"))

        if all(kp.is_visible(j) for j in ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]):
            sh_mid = (kp.get("left_shoulder") + kp.get("right_shoulder")) / 2
            hip_mid = (kp.get("left_hip") + kp.get("right_hip")) / 2
            metrics["trunk_lean"] = trunk_lean_angle(sh_mid, hip_mid)

        # vertical signals for the deadlift (consumed by DeadliftRiskScorer)
        if kp.image_landmarks is not None:
            Li = kp.image_landmarks
            metrics["hip_center_y"] = float((Li[J["left_hip"]][1] + Li[J["right_hip"]][1]) / 2)
            metrics["shoulder_center_y"] = float((Li[J["left_shoulder"]][1] + Li[J["right_shoulder"]][1]) / 2)
            if all(kp.is_visible(j, 0.7) for j in ["left_wrist", "right_wrist"]):
                sw = abs(Li[J["left_shoulder"]][0] - Li[J["right_shoulder"]][0]) + 1e-6
                metrics["bar_tilt"] = float(abs(Li[J["left_wrist"]][1] - Li[J["right_wrist"]][1]) / sw)

        # bilateral metrics only when every landmark involved is well seen
        v = BILATERAL_VIS_THRESHOLD
        if all(kp.is_visible(j, v) for j in ["left_knee", "right_knee", "left_ankle", "right_ankle"]):
            metrics["knee_valgus_ratio"] = knee_valgus_ratio(
                kp.get("left_knee"), kp.get("right_knee"),
                kp.get("left_ankle"), kp.get("right_ankle"))
        if (all(kp.is_visible(j, v) for j in ["left_hip", "left_knee", "left_ankle",
                                              "right_hip", "right_knee", "right_ankle"])
                and "knee_angle_left" in metrics and "knee_angle_right" in metrics):
            metrics["knee_asymmetry"] = asymmetry_index(
                metrics["knee_angle_left"], metrics["knee_angle_right"])

        return metrics

    def analyze_sequence(self, keypoints_seq: List[Keypoints]) -> List[dict]:
        all_metrics = [self.analyze_frame(kp) for kp in keypoints_seq]

        # angular velocity keyed by original frame index: skip occluded frames, derive
        # between consecutive valid ones, attach the result to the second of the pair.
        timestamps = [kp.timestamp_ms for kp in keypoints_seq]
        for joint in ["knee_angle_left", "knee_angle_right", "hip_angle_left", "hip_angle_right"]:
            valid_idx = [i for i, m in enumerate(all_metrics) if joint in m]
            if len(valid_idx) >= 2:
                a_vals = [all_metrics[i][joint] for i in valid_idx]
                t_vals = [timestamps[i] for i in valid_idx]
                for k, v in enumerate(angular_velocity(a_vals, t_vals)):
                    all_metrics[valid_idx[k + 1]][f"{joint}_vel"] = v

        return all_metrics
