"""
Synthetic scene generator for testing and benchmarking.

Produces:
  - Ground-truth camera poses along a circular / figure-8 trajectory
  - 3D world points on a surrounding cylinder
  - Projected 2D observations with optional Gaussian noise
  - Synthetic 'images' (blank with Gaussian blobs for feature detection)
"""
from __future__ import annotations
import numpy as np
import cv2
from typing import List, Tuple

from ..odometry.pose_estimator import pose_matrix


def generate_circular_trajectory(n_frames: int = 100,
                                   radius: float = 5.0,
                                   height_amp: float = 0.3,
                                   focal: float = 800.0,
                                   W: int = 640,
                                   H: int = 480) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Generate camera poses along a horizontal circle looking inward.

    Returns (K, list_of_4x4_camera-to-world_poses).
    """
    K = np.array([[focal,  0,   W/2],
                  [0,    focal, H/2],
                  [0,      0,    1 ]], dtype=np.float64)
    poses = []
    for i in range(n_frames):
        angle   = 2 * np.pi * i / n_frames
        cam_pos = np.array([
            radius * np.cos(angle),
            height_amp * np.sin(2 * angle),
            radius * np.sin(angle),
        ])
        # Look toward origin
        forward = -cam_pos / (np.linalg.norm(cam_pos) + 1e-8)
        world_up = np.array([0.0, 1.0, 0.0])
        right    = np.cross(forward, world_up)
        right   /= np.linalg.norm(right) + 1e-8
        up       = np.cross(right, forward)
        # Camera-to-world rotation: columns are right, up, -forward
        R_cw    = np.stack([right, up, -forward], axis=1)
        T       = np.eye(4)
        T[:3, :3] = R_cw
        T[:3,  3] = cam_pos
        poses.append(T)
    return K, poses


def generate_scene_points(n_points: int = 300,
                            scene_radius: float = 3.0,
                            seed: int = 0) -> np.ndarray:
    """Generate random 3D points on a cylinder of given radius."""
    rng    = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, n_points)
    radii  = rng.uniform(scene_radius * 0.7, scene_radius * 1.3, n_points)
    pts    = np.stack([
        radii * np.cos(angles),
        rng.uniform(-1.0, 1.0, n_points),
        radii * np.sin(angles),
    ], axis=1)
    return pts.astype(np.float64)


def project_points_to_frame(K: np.ndarray, T_cw: np.ndarray,
                              pts3d: np.ndarray,
                              W: int = 640, H: int = 480,
                              noise: float = 0.5,
                              rng=None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Project 3D points into a frame, filter by visibility.

    Returns:
      pts2d_vis: (M, 2) visible projected points (with noise)
      pts3d_vis: (M, 3) corresponding 3D points
    """
    if rng is None:
        rng = np.random.default_rng()

    R_wc = T_cw[:3, :3].T                    # world-to-camera rotation
    t_wc = -(R_wc @ T_cw[:3, 3])             # world-to-camera translation

    pts_cam = (R_wc @ pts3d.T + t_wc.reshape(3, 1)).T   # (N, 3)
    in_front = pts_cam[:, 2] > 0.1
    pts_cam  = pts_cam[in_front]
    pts_src  = pts3d[in_front]

    z    = pts_cam[:, 2]
    x_px = K[0, 0] * pts_cam[:, 0] / z + K[0, 2]
    y_px = K[1, 1] * pts_cam[:, 1] / z + K[1, 2]

    in_image = (x_px >= 0) & (x_px < W) & (y_px >= 0) & (y_px < H)
    x_px     = x_px[in_image]
    y_px     = y_px[in_image]
    pts_src  = pts_src[in_image]

    if noise > 0:
        x_px += rng.normal(0, noise, len(x_px))
        y_px += rng.normal(0, noise, len(y_px))

    return np.stack([x_px, y_px], axis=1).astype(np.float32), pts_src


def render_synthetic_image(pts2d: np.ndarray,
                             W: int = 640, H: int = 480,
                             blob_size: int = 5) -> np.ndarray:
    """
    Render a synthetic grayscale image from projected 2D points.
    Used to feed into real feature detectors for integration tests.
    """
    img = np.zeros((H, W), dtype=np.uint8)
    for x, y in pts2d:
        cx, cy = int(round(x)), int(round(y))
        if 0 <= cx < W and 0 <= cy < H:
            cv2.circle(img, (cx, cy), blob_size, 255, -1)
    # Add slight Gaussian blur to make blobs look natural
    img = cv2.GaussianBlur(img, (7, 7), 2)
    return img


def add_pose_noise(poses: List[np.ndarray],
                    rot_std_deg: float = 0.5,
                    trans_std: float = 0.01,
                    seed: int = 42) -> List[np.ndarray]:
    """Add small random perturbations to a list of ground-truth poses."""
    rng    = np.random.default_rng(seed)
    noisy  = []
    for T in poses:
        rvec_n = rng.normal(0, np.radians(rot_std_deg), 3)
        tvec_n = rng.normal(0, trans_std, 3)
        dR, _  = cv2.Rodrigues(rvec_n)
        T_n    = T.copy()
        T_n[:3, :3] = dR @ T[:3, :3]
        T_n[:3,  3] = T[:3, 3] + tvec_n
        noisy.append(T_n)
    return noisy
