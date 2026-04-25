"""
Trajectory evaluation metrics: ATE, RPE, drift per meter.

References:
  Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012
  Geiger et al., "Are we ready for Autonomous Driving?" CVPR 2012 (KITTI)
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from .trajectory import Trajectory, align_trajectories, umeyama_alignment
from ..odometry.pose_estimator import invert_pose


# ── Absolute Trajectory Error ────────────────────────────────────────────

@dataclass
class ATEResult:
    rmse:   float     # root-mean-squared position error (metres)
    mean:   float
    median: float
    std:    float
    max:    float
    errors: np.ndarray   # per-frame position errors

    def __str__(self):
        return (f"ATE  RMSE={self.rmse:.4f}m  mean={self.mean:.4f}m  "
                f"median={self.median:.4f}m  max={self.max:.4f}m")


def compute_ate(est: Trajectory, gt: Trajectory,
                with_scale: bool = True) -> ATEResult:
    """
    Absolute Trajectory Error with Umeyama alignment.

    Aligns the estimated trajectory to the ground truth (SE3 + optional scale),
    then computes per-frame Euclidean position errors.
    """
    n = min(len(est), len(gt))
    if n < 2:
        nan = float('nan')
        return ATEResult(nan, nan, nan, nan, nan, np.array([nan]))

    aligned = align_trajectories(est, gt, with_scale)
    p_est   = aligned.positions()
    p_gt    = gt.positions()[:n]

    errors  = np.linalg.norm(p_est - p_gt, axis=1)
    return ATEResult(
        rmse   = float(np.sqrt(np.mean(errors ** 2))),
        mean   = float(errors.mean()),
        median = float(np.median(errors)),
        std    = float(errors.std()),
        max    = float(errors.max()),
        errors = errors,
    )


# ── Relative Pose Error ───────────────────────────────────────────────────

@dataclass
class RPEResult:
    trans_rmse:   float    # translation RMSE (metres / frame-pair)
    rot_rmse_deg: float    # rotation RMSE (degrees / frame-pair)
    trans_errors: np.ndarray
    rot_errors:   np.ndarray
    delta:        int

    def __str__(self):
        return (f"RPE (Δ={self.delta})  "
                f"trans={self.trans_rmse:.4f}m/fr  "
                f"rot={self.rot_rmse_deg:.4f}°/fr")


def compute_rpe(est: Trajectory, gt: Trajectory,
                delta: int = 1) -> RPEResult:
    """
    Relative Pose Error over sub-sequences of length `delta` frames.

    Error = F_i = (Q_delta)^{-1} @ P_delta
    where Q = relative GT pose, P = relative estimated pose.
    """
    n = min(len(est), len(gt))
    trans_errs, rot_errs = [], []

    for i in range(0, n - delta, delta):
        T_est_i  = est.poses[i].matrix
        T_est_j  = est.poses[i + delta].matrix
        T_gt_i   = gt.poses[i].matrix
        T_gt_j   = gt.poses[i + delta].matrix

        Q_delta  = invert_pose(T_gt_i) @ T_gt_j
        P_delta  = invert_pose(T_est_i) @ T_est_j
        F_i      = invert_pose(Q_delta) @ P_delta

        trans_errs.append(np.linalg.norm(F_i[:3, 3]))
        cos_theta = (np.trace(F_i[:3, :3]) - 1.0) / 2.0
        rot_errs.append(float(np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))))

    trans_errs = np.array(trans_errs)
    rot_errs   = np.array(rot_errs)

    return RPEResult(
        trans_rmse   = float(np.sqrt(np.mean(trans_errs ** 2))),
        rot_rmse_deg = float(np.sqrt(np.mean(rot_errs ** 2))),
        trans_errors = trans_errs,
        rot_errors   = rot_errs,
        delta        = delta,
    )


# ── Drift per metre ──────────────────────────────────────────────────────

def drift_per_metre(est: Trajectory, gt: Trajectory) -> dict:
    """
    Compute translational and rotational drift normalised by path length.

    drift_t = ATE_RMSE / path_length_GT   (dimensionless %)
    drift_r = RPE_rot_RMSE / path_length_GT  (°/m)
    """
    n   = min(len(est), len(gt))
    L   = gt.path_length()
    if L < 1e-6:
        return {'drift_t_pct': float('nan'), 'drift_r_deg_per_m': float('nan')}

    ate_res = compute_ate(est, gt)
    rpe_res = compute_rpe(est, gt, delta=1)

    return {
        'path_length_m':    round(L, 4),
        'ate_rmse_m':       round(ate_res.rmse, 5),
        'rpe_trans_m':      round(rpe_res.trans_rmse, 5),
        'rpe_rot_deg':      round(rpe_res.rot_rmse_deg, 5),
        'drift_t_pct':      round(100.0 * ate_res.rmse / L, 4),
        'drift_r_deg_m':    round(rpe_res.rot_rmse_deg / L, 5),
    }


# ── Feature tracking statistics ──────────────────────────────────────────

def tracking_statistics(vo_frames) -> dict:
    """Summarise tracking quality across all VO frames."""
    if not vo_frames:
        return {}
    n_tracked   = [f.n_tracked    for f in vo_frames]
    n_inliers   = [f.n_inliers    for f in vo_frames]
    inlier_rats = [f.inlier_ratio for f in vo_frames]
    latencies   = [f.elapsed_ms   for f in vo_frames]
    return {
        'mean_tracked':      round(float(np.mean(n_tracked)), 1),
        'mean_inliers':      round(float(np.mean(n_inliers)), 1),
        'mean_inlier_ratio': round(float(np.mean(inlier_rats)), 3),
        'min_tracked':       int(np.min(n_tracked)),
        'mean_latency_ms':   round(float(np.mean(latencies)), 2),
        'p99_latency_ms':    round(float(np.percentile(latencies, 99)), 2),
    }
