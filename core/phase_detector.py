"""
Phase detection on the metric time-series.

- Squat: segment reps, find the "bottom" (max flexion) as a local minimum of the knee angle.
- Running: foot-strikes as local minima of ankle height, per side.

Since it works on 1D signals, it's testable with synthetic ones.
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from scipy.signal import find_peaks
from .pose_extractor import Keypoints


@dataclass
class SquatRep:
    start_idx: int
    bottom_idx: int
    end_idx: int
    bottom_time_ms: float
    bottom_knee_angle: float
    rom: float            # range of motion (deg) for this rep


@dataclass
class GaitEvent:
    idx: int
    time_ms: float
    side: str            # left | right
    kind: str            # foot_strike | toe_off


def _knee_signal(metrics_seq: List[dict]) -> np.ndarray:
    return np.array([
        m.get("knee_flexion",
              min(m.get("knee_angle_left", 180.0), m.get("knee_angle_right", 180.0)))
        for m in metrics_seq
    ], dtype=float)


def detect_squat_reps(keypoints_seq: List[Keypoints], metrics_seq: List[dict],
                      min_rom: float = 25.0, min_separation_frames: int = 10) -> List[SquatRep]:
    """
    One rep = descent to a knee-angle minimum and back up. min_rom is the smallest range
    of motion (deg) that counts as a real rep — it filters out noise.
    """
    knee = _knee_signal(metrics_seq)
    ts = np.array([kp.timestamp_ms for kp in keypoints_seq], dtype=float)
    if len(knee) < 3:
        return []

    # bottoms are knee minima = peaks of -knee with prominence ≥ min_rom
    bottoms, props = find_peaks(-knee, prominence=min_rom, distance=min_separation_frames)

    reps: List[SquatRep] = []
    for k, b in enumerate(bottoms):
        # rep edges: the local max (extension) between adjacent bottoms
        left = bottoms[k - 1] if k > 0 else 0
        right = bottoms[k + 1] if k + 1 < len(bottoms) else len(knee) - 1
        start = left + int(np.argmax(knee[left:b + 1])) if b > left else left
        end = b + int(np.argmax(knee[b:right + 1])) if right > b else right
        rom = float(max(knee[start], knee[end]) - knee[b])
        reps.append(SquatRep(
            start_idx=start, bottom_idx=int(b), end_idx=end,
            bottom_time_ms=float(ts[b]), bottom_knee_angle=float(knee[b]), rom=rom,
        ))
    return reps


@dataclass
class DeadliftRep:
    setup_idx: int          # bottom: hips lowest (max image y)
    lockout_idx: int        # top: standing (min image y)
    setup_time_ms: float
    lockout_time_ms: float


def deadlift_segments(metrics_seq: List[dict], min_separation_frames: int = 10):
    """
    Segment pulls into (setup_idx, lockout_idx) pairs from the hip-center height alone.
    Prominence is a fraction of the real signal range (not the std), so micro-oscillations
    aren't counted as reps. Shared by detect_deadlift_reps and DeadliftRiskScorer.
    """
    hip_y = np.array([m.get("hip_center_y", np.nan) for m in metrics_seq], dtype=float)
    if np.isnan(hip_y).all() or len(hip_y) < 3:
        return []
    hip_y = np.nan_to_num(hip_y, nan=np.nanmedian(hip_y))
    rng = float(np.percentile(hip_y, 95) - np.percentile(hip_y, 5))
    prom = max(rng * 0.4, 1e-6)

    setups, _ = find_peaks(hip_y, prominence=prom, distance=min_separation_frames)    # bottom (max y)
    lockouts, _ = find_peaks(-hip_y, prominence=prom, distance=min_separation_frames)  # top (min y)
    # pair each setup with the first lockout after it

    segments = []
    for s in setups:
        after = lockouts[lockouts > s]
        if len(after):
            segments.append((int(s), int(after[0])))
    return segments


def detect_deadlift_reps(keypoints_seq: List[Keypoints], metrics_seq: List[dict],
                         min_separation_frames: int = 10) -> List[DeadliftRep]:
    """deadlift_segments with keypoint timestamps attached."""
    ts = [kp.timestamp_ms for kp in keypoints_seq]
    return [DeadliftRep(s, lo, float(ts[s]), float(ts[lo]))
            for s, lo in deadlift_segments(metrics_seq, min_separation_frames)]


def detect_gait_events(keypoints_seq: List[Keypoints],
                       min_separation_frames: int = 8) -> List[GaitEvent]:
    """
    Foot-strike ≈ ankle at its lowest. Image y grows downward, so contact = a MAXIMUM of y.
    """
    events: List[GaitEvent] = []
    ts = np.array([kp.timestamp_ms for kp in keypoints_seq], dtype=float)

    for side in ("left", "right"):
        idx = Keypoints.JOINTS[f"{side}_ankle"]
        y = np.array([
            kp.image_landmarks[idx][1] if kp.image_landmarks is not None
            else kp.landmarks[idx][1]
            for kp in keypoints_seq
        ], dtype=float)
        strikes, _ = find_peaks(y, distance=min_separation_frames,
                                prominence=(np.std(y) * 0.3 if np.std(y) > 0 else None))
        for s in strikes:
            events.append(GaitEvent(idx=int(s), time_ms=float(ts[s]),
                                    side=side, kind="foot_strike"))

    events.sort(key=lambda e: e.time_ms)
    return events


def estimate_cadence(events: List[GaitEvent]) -> Optional[float]:
    """Steps per minute from consecutive foot-strikes (both feet)."""
    strikes = sorted(e.time_ms for e in events if e.kind == "foot_strike")
    if len(strikes) < 2:
        return None
    mean_step = float(np.mean(np.diff(strikes) / 1000.0))
    return 60.0 / mean_step if mean_step > 0 else None


def key_frames(keypoints_seq: List[Keypoints], metrics_seq: List[dict], sport: str) -> List[int]:
    """Key-frame indices to analyze for the given sport."""
    if sport == "squat":
        return [r.bottom_idx for r in detect_squat_reps(keypoints_seq, metrics_seq)]
    if sport == "running":
        return [e.idx for e in detect_gait_events(keypoints_seq)]
    return list(range(len(keypoints_seq)))
