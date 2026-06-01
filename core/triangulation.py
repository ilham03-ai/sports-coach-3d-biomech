"""
Stereo triangulation: 2D keypoints from two synced views → metric 3D.

Unlike MediaPipe's monocular guess, depth here is measured geometrically, so it's correct
in the calibration units (e.g. mm) and covers the coronal and sagittal planes at once.
"""
import numpy as np
import cv2
from typing import Optional
from .pose_extractor import Keypoints
from .stereo_calibration import StereoCalibration


def _denormalize(image_landmarks: np.ndarray, image_size) -> np.ndarray:
    """Normalized 0-1 coords → pixels (N,2)."""
    w, h = image_size
    pts = image_landmarks.copy().astype(np.float64)
    pts[:, 0] *= w
    pts[:, 1] *= h
    return pts


def triangulate_points(pts_left: np.ndarray, pts_right: np.ndarray,
                       calib: StereoCalibration, undistort: bool = True) -> np.ndarray:
    """pts in PIXELS (N,2); returns (N,3) in the left camera frame, in calib.T units."""
    pts_l = pts_left.reshape(-1, 1, 2).astype(np.float64)
    pts_r = pts_right.reshape(-1, 1, 2).astype(np.float64)

    if undistort:
        # undistort and map back to pixels with the same K (so P = K[I|0] / K[R|T] holds)
        pts_l = cv2.undistortPoints(pts_l, calib.K1, calib.D1, P=calib.K1)
        pts_r = cv2.undistortPoints(pts_r, calib.K2, calib.D2, P=calib.K2)

    pts_l = pts_l.reshape(-1, 2).T  # (2,N)
    pts_r = pts_r.reshape(-1, 2).T
    hom = cv2.triangulatePoints(calib.P1, calib.P2, pts_l, pts_r)  # (4,N)
    return (hom[:3] / hom[3]).T.astype(np.float32)


def triangulate_keypoints(kp_left: Keypoints, kp_right: Keypoints,
                          calib: StereoCalibration,
                          min_visibility: float = 0.3) -> Optional[Keypoints]:
    """
    Merge two monocular Keypoints (same frame, two cameras) into one metric-3D Keypoints.
    landmarks = triangulated 3D; visibility = min of the two views.
    """
    if kp_left.image_landmarks is None or kp_right.image_landmarks is None:
        return None

    pts_l = _denormalize(kp_left.image_landmarks, calib.image_size)
    pts_r = _denormalize(kp_right.image_landmarks, calib.image_size)
    pts_3d = triangulate_points(pts_l, pts_r, calib)

    visibility = np.minimum(kp_left.visibility, kp_right.visibility)
    visibility[visibility < min_visibility] = 0.0  # poorly seen in either view → unreliable

    return Keypoints(
        landmarks=pts_3d,
        visibility=visibility,
        timestamp_ms=kp_left.timestamp_ms,
        image_landmarks=kp_left.image_landmarks,  # overlay on the left view
    )


def reprojection_error(pts_3d: np.ndarray, pts_left: np.ndarray, pts_right: np.ndarray,
                       calib: StereoCalibration) -> float:
    """Mean reprojection error in pixels — a 3D-quality diagnostic."""
    n = pts_3d.shape[0]
    hom = np.hstack([pts_3d, np.ones((n, 1))])  # (N,4)
    err = 0.0
    for P, pts2d in [(calib.P1, pts_left), (calib.P2, pts_right)]:
        proj = (P @ hom.T).T          # (N,3)
        proj = proj[:, :2] / proj[:, 2:3]
        err += np.linalg.norm(proj - pts2d, axis=1).mean()
    return float(err / 2)
