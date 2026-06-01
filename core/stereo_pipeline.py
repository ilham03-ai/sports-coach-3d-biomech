"""
Full stereo pipeline: two videos → a sequence of metric-3D Keypoints.

Two PoseExtractors (one per view) + calibrated triangulation, replacing the monocular depth
guess with a geometric measurement.
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from .pose_extractor import PoseExtractor, Keypoints
from .stereo_calibration import StereoCalibration
from .triangulation import triangulate_keypoints
from .stereo_sync import motion_signal, find_offset, align_sequences


class StereoPoseExtractor:
    def __init__(self, calib: StereoCalibration, model_path: Optional[str] = None,
                 running_mode: str = "video"):
        kwargs = {"running_mode": running_mode}
        if model_path:
            kwargs["model_path"] = model_path
        self.left = PoseExtractor(**kwargs)
        self.right = PoseExtractor(**kwargs)
        self.calib = calib
        self.last_sync = (0, 0.0)   # (frame offset, correlation) from the last extract

    def extract_pair(self, frame_left, frame_right, timestamp_ms: float = 0.0) -> Optional[Keypoints]:
        kp_l = self.left.extract(frame_left, timestamp_ms)
        kp_r = self.right.extract(frame_right, timestamp_ms)
        if kp_l is None or kp_r is None:
            return None
        return triangulate_keypoints(kp_l, kp_r, self.calib)

    def _extract_single(self, extractor: PoseExtractor, path: str, fps_sample: int):
        """Extract (sampled frames, monocular keypoints) from one video."""
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, int(fps / fps_sample))
        frames, kps = [], []
        idx, last_ts = 0, -1
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if idx % step == 0:
                ts = int((idx / fps) * 1000)
                if ts <= last_ts:
                    ts = last_ts + 1
                last_ts = ts
                kp = extractor.extract(f, ts)
                if kp:
                    frames.append(f)
                    kps.append(kp)
            idx += 1
        cap.release()
        return frames, kps

    def extract_videos(self, left_path: str, right_path: str, fps_sample: int = 30,
                       auto_sync: bool = True) -> Tuple[list, List[Keypoints]]:
        """
        Run pose on both videos, optionally auto-sync, then triangulate the aligned pairs.
        Returns (left frames, 3D keypoints).
        """
        frames_l, kps_l = self._extract_single(self.left, left_path, fps_sample)
        frames_r, kps_r = self._extract_single(self.right, right_path, fps_sample)

        if auto_sync and len(kps_l) > 5 and len(kps_r) > 5:
            offset, corr = find_offset(motion_signal(kps_l), motion_signal(kps_r))
            self.last_sync = (offset, corr)
            # same offset applied to both keypoints and frames
            kps_l, kps_r = align_sequences(kps_l, kps_r, offset)
            frames_l, frames_r = align_sequences(frames_l, frames_r, offset)
        else:
            self.last_sync = (0, 0.0)

        out_frames, kp_seq = [], []
        for fl, kp_l, kp_r in zip(frames_l, kps_l, kps_r):
            kp3d = triangulate_keypoints(kp_l, kp_r, self.calib)
            if kp3d:
                kp_seq.append(kp3d)
                out_frames.append(fl)
        return out_frames, kp_seq

    def close(self):
        self.left.close()
        self.right.close()
