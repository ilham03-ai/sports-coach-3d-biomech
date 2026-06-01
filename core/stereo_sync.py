"""
Auto-sync for two stereo videos that don't start at the same instant.

Two phones never start together. The frame offset is estimated by correlating a motion
signal common to both views (vertical hip speed); a sharp spike (a jump or a clap at the
start) locks it in nicely.
"""
import numpy as np
import cv2
from typing import List, Tuple
from .pose_extractor import PoseExtractor, Keypoints


def motion_signal(keypoints_seq: List[Keypoints]) -> np.ndarray:
    """|Vertical speed| of the hip center — a view-robust motion signal. Image coords if
    available, else world."""
    J = Keypoints.JOINTS
    ys = []
    for kp in keypoints_seq:
        src = kp.image_landmarks if kp.image_landmarks is not None else kp.landmarks
        ys.append((src[J["left_hip"]][1] + src[J["right_hip"]][1]) / 2)
    ys = np.asarray(ys, dtype=float)
    vel = np.abs(np.diff(ys, prepend=ys[0]))
    if vel.std() > 1e-9:   # normalize so correlation ignores scale/view
        vel = (vel - vel.mean()) / vel.std()
    return vel


def find_offset(sig_left: np.ndarray, sig_right: np.ndarray,
                max_lag: int = 90) -> Tuple[int, float]:
    """
    Offset such that left[k] matches right[k + offset]. Positive = the right camera started
    later (its events arrive afterwards). Returns (offset, normalized correlation).
    """
    best_lag, best_corr = 0, -np.inf
    n = min(len(sig_left), len(sig_right))
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = sig_left[:n - lag], sig_right[lag:n]
        else:
            a, b = sig_left[-lag:n], sig_right[:n + lag]
        if len(a) < 5:
            continue
        c = float(np.dot(a, b) / len(a))   # signals are pre-normalized
        if c > best_corr:
            best_corr, best_lag = c, lag
    return best_lag, best_corr


def align_sequences(seq_left: list, seq_right: list, offset: int) -> Tuple[list, list]:
    """Trim both sequences to their overlap given find_offset's offset (left[k] ↔ right[k+offset])."""
    if offset >= 0:
        r = seq_right[offset:]
        l = seq_left[:len(r)]
    else:
        l = seq_left[-offset:]
        r = seq_right[:len(l)]
    n = min(len(l), len(r))
    return l[:n], r[:n]


def estimate_video_offset(left_path: str, right_path: str, model_path: str = None,
                          max_lag: int = 90, fps_sample: int = 30) -> Tuple[int, float]:
    """Frame offset between two videos, by running pose on both. Handy to pre-align."""
    kwargs = {"running_mode": "video"}
    if model_path:
        kwargs["model_path"] = model_path
    ex = PoseExtractor(**kwargs)
    _, kp_l = ex.extract_video(left_path, fps_sample)
    ex.close()
    ex = PoseExtractor(**kwargs)
    _, kp_r = ex.extract_video(right_path, fps_sample)
    ex.close()
    return find_offset(motion_signal(kp_l), motion_signal(kp_r), max_lag)
