"""
Stereo calibration for two cheap cameras (phones/webcams).

1. Film a checkerboard from both cameras, synced.
2. calibrate_stereo(...) estimates each camera's intrinsics + the relative pose R,T.
3. Save with StereoCalibration.save(), reload with .load().

The resulting P1, P2 projection matrices feed triangulation.triangulate_points().
"""
import os
import json
import glob
import numpy as np
import cv2
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional


@dataclass
class StereoCalibration:
    K1: np.ndarray          # (3,3) left intrinsics
    D1: np.ndarray          # (5,)  left distortion
    K2: np.ndarray          # (3,3) right intrinsics
    D2: np.ndarray          # (5,)  right distortion
    R: np.ndarray           # (3,3) right rotation relative to left
    T: np.ndarray           # (3,1) translation, in checkerboard units (e.g. mm)
    image_size: Tuple[int, int]  # (w, h)
    rms: float = 0.0        # RMS reprojection error

    @property
    def P1(self) -> np.ndarray:
        """Left 3x4 projection matrix (world origin = left camera)."""
        return self.K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])

    @property
    def P2(self) -> np.ndarray:
        """Right 3x4 projection matrix."""
        return self.K2 @ np.hstack([self.R, self.T.reshape(3, 1)])

    def save(self, path: str):
        d = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
             for k, v in asdict(self).items()}
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    @staticmethod
    def load(path: str) -> "StereoCalibration":
        with open(path) as f:
            d = json.load(f)
        return StereoCalibration(
            K1=np.array(d["K1"]), D1=np.array(d["D1"]),
            K2=np.array(d["K2"]), D2=np.array(d["D2"]),
            R=np.array(d["R"]), T=np.array(d["T"]),
            image_size=tuple(d["image_size"]), rms=d.get("rms", 0.0),
        )


def _find_corners(images: List[np.ndarray], pattern_size: Tuple[int, int]):
    """Find checkerboard corners per image; returns valid indices and image points."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    img_points, valid_idx = [], []
    for i, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            img_points.append(corners)
            valid_idx.append(i)
    return valid_idx, img_points


def _object_points(pattern_size: Tuple[int, int], square_size: float) -> np.ndarray:
    """3D corner coords on the board plane (z=0)."""
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    return objp * square_size


def calibrate_stereo(left_images: List[np.ndarray], right_images: List[np.ndarray],
                     pattern_size: Tuple[int, int] = (9, 6),
                     square_size: float = 25.0) -> StereoCalibration:
    """
    Calibrate the stereo pair from synced checkerboard images.

    pattern_size: (cols, rows) of INNER corners.
    square_size:  square side in real units (e.g. mm); T comes out in those units.
    """
    assert len(left_images) == len(right_images), "Numero di frame sx/dx diverso"
    h, w = left_images[0].shape[:2]
    image_size = (w, h)

    idx_l, pts_l = _find_corners(left_images, pattern_size)
    idx_r, pts_r = _find_corners(right_images, pattern_size)
    common = sorted(set(idx_l) & set(idx_r))
    if len(common) < 5:
        raise RuntimeError(
            f"Scacchiera rilevata in sole {len(common)} coppie (servono ≥ 5). "
            "Migliorare illuminazione/inquadratura."
        )  # message stays Italian: it's user-facing CLI output

    map_l = {i: p for i, p in zip(idx_l, pts_l)}
    map_r = {i: p for i, p in zip(idx_r, pts_r)}
    objp = _object_points(pattern_size, square_size)
    obj_points = [objp for _ in common]
    img_points_l = [map_l[i] for i in common]
    img_points_r = [map_r[i] for i in common]

    # per-camera intrinsics first
    _, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_points_l, image_size, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_points_r, image_size, None, None)

    # then stereo: fix intrinsics, solve for R, T
    flags = cv2.CALIB_FIX_INTRINSIC
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj_points, img_points_l, img_points_r,
        K1, D1, K2, D2, image_size, criteria=criteria, flags=flags,
    )

    return StereoCalibration(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
                             image_size=image_size, rms=float(rms))


def calibrate_from_folders(left_dir: str, right_dir: str,
                           pattern_size: Tuple[int, int] = (9, 6),
                           square_size: float = 25.0,
                           ext: str = "jpg") -> StereoCalibration:
    """Load ordered pairs from two folders (matching filenames) and calibrate."""
    left = sorted(glob.glob(os.path.join(left_dir, f"*.{ext}")))
    right = sorted(glob.glob(os.path.join(right_dir, f"*.{ext}")))
    li = [cv2.imread(p) for p in left]
    ri = [cv2.imread(p) for p in right]
    return calibrate_stereo(li, ri, pattern_size, square_size)
