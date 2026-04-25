"""
Camera pose estimation from 2D-2D and 2D-3D correspondences.

EssentialPoseEstimator  — monocular VO via essential matrix (2D-2D)
PnPPoseEstimator        — pose from 2D-3D correspondences (requires map points)
"""
from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class PoseEstimate:
    R:        np.ndarray     # 3×3 rotation
    t:        np.ndarray     # 3-vector (unit for essential, metric for PnP)
    inliers:  np.ndarray     # boolean mask of RANSAC inliers
    method:   str            # 'essential' | 'pnp' | 'homography'
    n_inliers: int = 0

    @property
    def T(self) -> np.ndarray:
        """4×4 homogeneous transform."""
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3,  3] = self.t
        return T

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / max(len(self.inliers), 1)


class EssentialPoseEstimator:
    """
    Estimates relative camera motion between two frames via the essential matrix.

    The translation is recovered up to scale (monocular ambiguity).
    All four R,t hypotheses are tested; the one satisfying cheirality
    (most points in front of both cameras) is selected.
    """

    def __init__(self, ransac_threshold: float = 1.0,
                 confidence: float = 0.999,
                 min_inliers: int = 8):
        self.threshold   = ransac_threshold
        self.confidence  = confidence
        self.min_inliers = min_inliers

    def estimate(self, pts1: np.ndarray, pts2: np.ndarray,
                  K: np.ndarray) -> Optional[PoseEstimate]:
        """
        Estimate R, t from two sets of matched 2D points.

        Returns None if estimation fails or has too few inliers.
        t is a unit vector (scale unknown for monocular).
        """
        if len(pts1) < self.min_inliers:
            return None

        E, mask = cv2.findEssentialMat(
            pts1.astype(np.float64),
            pts2.astype(np.float64),
            K,
            method    = cv2.RANSAC,
            prob      = self.confidence,
            threshold = self.threshold,
        )
        if E is None or E.shape != (3, 3):
            return None

        n_in, R, t, cheirality_mask = cv2.recoverPose(
            E,
            pts1.astype(np.float64),
            pts2.astype(np.float64),
            K,
            mask = mask,
        )
        inliers = (mask.ravel() > 0) & (cheirality_mask.ravel() > 0)
        if n_in < self.min_inliers:
            return None

        return PoseEstimate(R, t.ravel(), inliers, 'essential', int(n_in))


class PnPPoseEstimator:
    """
    Estimates camera pose from 2D-3D correspondences (PnP RANSAC).
    Returns metric-scale pose.
    """

    def __init__(self, ransac_threshold: float = 4.0,
                 confidence: float = 0.999,
                 min_inliers: int = 6,
                 iterations: int = 1000):
        self.threshold   = ransac_threshold
        self.confidence  = confidence
        self.min_inliers = min_inliers
        self.iterations  = iterations

    def estimate(self, pts2d: np.ndarray, pts3d: np.ndarray,
                  K: np.ndarray) -> Optional[PoseEstimate]:
        """Estimate pose from 2D-3D point correspondences."""
        if len(pts2d) < self.min_inliers:
            return None

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d.astype(np.float64),
            pts2d.astype(np.float64),
            K, None,
            reprojectionError = self.threshold,
            confidence        = self.confidence,
            iterationsCount   = self.iterations,
        )
        if not ok or inliers is None:
            return None

        R, _ = cv2.Rodrigues(rvec)
        mask  = np.zeros(len(pts2d), dtype=bool)
        mask[inliers.ravel()] = True

        return PoseEstimate(R, tvec.ravel(), mask, 'pnp', int(inliers.shape[0]))


# ── Homography fallback (near-planar scenes) ─────────────────────────────

def estimate_from_homography(pts1: np.ndarray, pts2: np.ndarray,
                              K: np.ndarray,
                              ransac_threshold: float = 2.0
                              ) -> Optional[PoseEstimate]:
    """Fallback for planar scenes: decompose homography into R, t."""
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, ransac_threshold)
    if H is None:
        return None
    _, Rs, Ts, _ = cv2.decomposeHomographyMat(H, K)
    # Pick the decomposition with most points in front
    best_R, best_t, best_n = None, None, -1
    K_inv = np.linalg.inv(K)
    for R, t in zip(Rs, Ts):
        pts_cam = R @ (K_inv @ np.hstack([pts1, np.ones((len(pts1), 1))]).T)
        n_front = int((pts_cam[2] > 0).sum())
        if n_front > best_n:
            best_n, best_R, best_t = n_front, R, t.ravel()
    inliers = mask.ravel().astype(bool)
    return PoseEstimate(best_R, best_t, inliers, 'homography', int(inliers.sum()))


# ── Pose math helpers ─────────────────────────────────────────────────────

def pose_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4×4 homogeneous transform from R and t."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = t
    return T


def invert_pose(T: np.ndarray) -> np.ndarray:
    """Invert a 4×4 rigid-body transform."""
    R = T[:3, :3]
    t = T[:3,  3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3,  3] = -(R.T @ t)
    return T_inv


def compose_poses(*Ts) -> np.ndarray:
    """Chain multiple 4×4 transforms left-to-right."""
    result = np.eye(4)
    for T in Ts:
        result = result @ T
    return result
