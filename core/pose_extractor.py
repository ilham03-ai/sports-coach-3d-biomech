"""
Pose extraction from a frame or video, via the MediaPipe Tasks API (PoseLandmarker, 33
landmarks) with 3D world landmarks. Needs a .task model in models/ (lite | full | heavy)
from https://storage.googleapis.com/mediapipe-models/pose_landmarker/...

mediapipe is imported lazily inside PoseExtractor.__init__, not at module level, so the
rest of the core and the whole test suite stay importable where MediaPipe is broken or
missing (e.g. an unloadable native TensorFlow).
"""
import os
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional

_DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "pose_landmarker_full.task"
)


@dataclass
class Keypoints:
    landmarks: np.ndarray          # (33, 3) world coords in metres — used for angles
    visibility: np.ndarray         # (33,)  per-landmark presence/visibility
    timestamp_ms: float = 0.0
    image_landmarks: Optional[np.ndarray] = None  # (33, 2) normalized 0-1 — used for overlay

    # MediaPipe Pose indices we care about
    JOINTS = {
        "nose": 0,
        "left_shoulder": 11, "right_shoulder": 12,
        "left_elbow": 13,    "right_elbow": 14,
        "left_wrist": 15,    "right_wrist": 16,
        "left_hip": 23,      "right_hip": 24,
        "left_knee": 25,     "right_knee": 26,
        "left_ankle": 27,    "right_ankle": 28,
        "left_heel": 29,     "right_heel": 30,
        "left_foot_index": 31, "right_foot_index": 32,
    }

    def get(self, joint_name: str) -> np.ndarray:
        return self.landmarks[self.JOINTS[joint_name]]

    def is_visible(self, joint_name: str, threshold: float = 0.5) -> bool:
        return self.visibility[self.JOINTS[joint_name]] >= threshold


class PoseExtractor:
    """
    running_mode:
        "video"  -> detect_for_video (timestamps must increase)
        "image"  -> detect (independent frames)
    """
    def __init__(self, model_path: str = _DEFAULT_MODEL, running_mode: str = "video",
                 min_confidence: float = 0.5):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Modello non trovato: {model_path}\n"
                "Scaricalo con:\n"
                "  curl -L -o models/pose_landmarker_full.task \\\n"
                "    https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
            )

        # lazy import (see module docstring)
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp  # extract() needs it for mp.Image

        self._mode = running_mode
        rm = vision.RunningMode.VIDEO if running_mode == "video" else vision.RunningMode.IMAGE
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=rm,
            num_poses=1,
            min_pose_detection_confidence=min_confidence,
            min_pose_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
            output_segmentation_masks=False,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def _to_keypoints(self, result, timestamp_ms: float) -> Optional[Keypoints]:
        if not result.pose_world_landmarks:
            return None
        world = result.pose_world_landmarks[0]
        landmarks = np.array([[p.x, p.y, p.z] for p in world], dtype=np.float32)
        # visibility and image coords come from pose_landmarks (normalized), index-aligned
        if result.pose_landmarks:
            img_lm = result.pose_landmarks[0]
            vis = np.array([p.visibility for p in img_lm], dtype=np.float32)
            image_landmarks = np.array([[p.x, p.y] for p in img_lm], dtype=np.float32)
        else:
            vis = np.ones(len(world), dtype=np.float32)
            image_landmarks = None
        return Keypoints(landmarks=landmarks, visibility=vis, timestamp_ms=timestamp_ms,
                         image_landmarks=image_landmarks)

    def extract(self, frame_bgr: np.ndarray, timestamp_ms: float = 0.0) -> Optional[Keypoints]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        if self._mode == "video":
            result = self.landmarker.detect_for_video(mp_image, int(timestamp_ms))
        else:
            result = self.landmarker.detect(mp_image)
        return self._to_keypoints(result, timestamp_ms)

    def extract_video(self, video_path: str, fps_sample: int = 30):
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, int(video_fps / fps_sample))
        frames, keypoints_seq = [], []
        frame_idx = 0
        last_ts = -1

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                ts = int((frame_idx / video_fps) * 1000)
                # detect_for_video wants strictly increasing timestamps
                if ts <= last_ts:
                    ts = last_ts + 1
                last_ts = ts
                kp = self.extract(frame, timestamp_ms=ts)
                if kp:
                    keypoints_seq.append(kp)
                    frames.append(frame)
            frame_idx += 1

        cap.release()
        return frames, keypoints_seq

    def close(self):
        self.landmarker.close()
