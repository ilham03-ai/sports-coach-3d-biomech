"""Frame overlays: skeleton, metrics, risk badge. Rendered text stays Italian."""
import cv2
import numpy as np
from typing import Optional
from core.pose_extractor import Keypoints
from core.risk_scorer import RiskReport

_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_foot_index"), ("right_ankle", "right_foot_index"),
]


def _to_px(point_norm: np.ndarray, h: int, w: int):
    """Normalized 0-1 image coords → pixels."""
    x = int(np.clip(point_norm[0], 0, 1) * w)
    y = int(np.clip(point_norm[1], 0, 1) * h)
    return x, y


def draw_skeleton(frame: np.ndarray, kp: Keypoints) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()
    joints = Keypoints.JOINTS

    if kp.image_landmarks is None:
        return out  # no image coords → can't place the skeleton

    for a, b in _CONNECTIONS:
        if kp.is_visible(a) and kp.is_visible(b):
            pa = _to_px(kp.image_landmarks[joints[a]], h, w)
            pb = _to_px(kp.image_landmarks[joints[b]], h, w)
            cv2.line(out, pa, pb, (0, 200, 255), 2)

    for name, idx in joints.items():
        if kp.visibility[idx] >= 0.5:
            p = _to_px(kp.image_landmarks[idx], h, w)
            cv2.circle(out, p, 5, (255, 255, 0), -1)

    return out


def draw_metrics(frame: np.ndarray, metrics: dict) -> np.ndarray:
    out = frame.copy()
    y = 85
    view = metrics.get("view", "unknown")
    # only show a metric in the view where it's reliable
    coronal = {"knee_valgus_ratio", "knee_asymmetry"}
    sagittal = {"trunk_lean"}

    keys_to_show = ["knee_flexion", "trunk_lean", "knee_valgus_ratio", "knee_asymmetry"]
    for k in keys_to_show:
        if k not in metrics:
            continue
        if k in coronal and view != "frontal":
            continue
        if k in sagittal and view not in ("sagittal", "oblique"):
            continue
        text = f"{k.replace('_', ' ')}: {metrics[k]:.1f}"
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        y += 22
    return out


def draw_risk_badge(frame: np.ndarray, report: RiskReport) -> np.ndarray:
    out = frame.copy()
    colors = {"BASSO": (0, 200, 0), "MODERATO": (0, 165, 255), "ALTO": (0, 0, 220)}
    color = colors.get(report.level, (128, 128, 128))
    label = f"RISCHIO {report.level}  {report.overall_score:.0f}/100"
    view_label = {"frontal": "vista frontale", "sagittal": "vista laterale",
                  "oblique": "vista obliqua", "unknown": "vista n/d"}.get(report.view, "")
    cv2.rectangle(out, (0, 0), (360, 62), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(out, f"{view_label} ({report.frontality:.2f})", (8, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return out
