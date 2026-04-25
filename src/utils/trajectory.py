"""
Trajectory representation, I/O (TUM / KITTI formats), and alignment.
"""
from __future__ import annotations
import os
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2


@dataclass
class Pose:
    timestamp: float
    matrix:    np.ndarray    # 4×4 camera-to-world transform

    @property
    def position(self) -> np.ndarray:
        return self.matrix[:3, 3]

    @property
    def R(self) -> np.ndarray:
        return self.matrix[:3, :3]

    def to_quat(self) -> np.ndarray:
        """Return (qx, qy, qz, qw) from rotation matrix."""
        R    = self.R
        trace = R[0,0] + R[1,1] + R[2,2]
        if trace > 0:
            s  = 0.5 / np.sqrt(trace + 1.0)
            qw = 0.25 / s
            qx = (R[2,1] - R[1,2]) * s
            qy = (R[0,2] - R[2,0]) * s
            qz = (R[1,0] - R[0,1]) * s
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s  = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
            qw = (R[2,1] - R[1,2]) / s
            qx = 0.25 * s
            qy = (R[0,1] + R[1,0]) / s
            qz = (R[0,2] + R[2,0]) / s
        elif R[1,1] > R[2,2]:
            s  = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
            qw = (R[0,2] - R[2,0]) / s
            qx = (R[0,1] + R[1,0]) / s
            qy = 0.25 * s
            qz = (R[1,2] + R[2,1]) / s
        else:
            s  = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
            qw = (R[1,0] - R[0,1]) / s
            qx = (R[0,2] + R[2,0]) / s
            qy = (R[1,2] + R[2,1]) / s
            qz = 0.25 * s
        return np.array([qx, qy, qz, qw])


class Trajectory:
    """
    A sequence of timestamped camera poses.
    Supports TUM, KITTI, and raw matrix format I/O.
    """

    def __init__(self, poses: List[Pose] = None):
        self.poses: List[Pose] = poses or []

    @classmethod
    def from_matrices(cls, matrices: List[np.ndarray],
                       timestamps: List[float] = None) -> 'Trajectory':
        if timestamps is None:
            timestamps = list(range(len(matrices)))
        return cls([Pose(t, M.copy()) for t, M in zip(timestamps, matrices)])

    def positions(self) -> np.ndarray:
        """(N, 3) array of camera positions."""
        if not self.poses:
            return np.zeros((0, 3))
        return np.array([p.position for p in self.poses])

    def path_length(self) -> float:
        """Total Euclidean distance travelled."""
        pos = self.positions()
        if len(pos) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))

    def __len__(self):
        return len(self.poses)

    def __getitem__(self, idx):
        return self.poses[idx]

    # ── I/O ──────────────────────────────────────────────────────────────

    def save_tum(self, path: str):
        """TUM format: timestamp tx ty tz qx qy qz qw"""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            f.write('# timestamp tx ty tz qx qy qz qw\n')
            for p in self.poses:
                t  = p.position
                q  = p.to_quat()
                f.write(f'{p.timestamp:.6f} '
                        f'{t[0]:.6f} {t[1]:.6f} {t[2]:.6f} '
                        f'{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n')

    @classmethod
    def load_tum(cls, path: str) -> 'Trajectory':
        poses = []
        with open(path) as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                v  = list(map(float, line.split()))
                ts = v[0]
                tx, ty, tz    = v[1], v[2], v[3]
                qx, qy, qz, qw = v[4], v[5], v[6], v[7]
                R  = _quat_to_R(qx, qy, qz, qw)
                T  = np.eye(4)
                T[:3, :3] = R
                T[:3,  3] = [tx, ty, tz]
                poses.append(Pose(ts, T))
        return cls(poses)

    def save_kitti(self, path: str):
        """KITTI format: 12 values of the 3×4 pose matrix per line."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            for p in self.poses:
                row = p.matrix[:3, :].ravel()
                f.write(' '.join(f'{v:.6e}' for v in row) + '\n')

    @classmethod
    def load_kitti(cls, path: str) -> 'Trajectory':
        poses = []
        with open(path) as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                v   = list(map(float, line.split()))
                T   = np.eye(4)
                T[:3, :] = np.array(v).reshape(3, 4)
                poses.append(Pose(float(i), T))
        return cls(poses)


# ── Trajectory alignment (Umeyama) ───────────────────────────────────────

def umeyama_alignment(src: np.ndarray, dst: np.ndarray,
                       with_scale: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Align src (N, 3) to dst (N, 3) using Umeyama's closed-form method.

    Returns (R, t, s) such that  s * R @ src.T + t[:,None] ≈ dst.T
    """
    assert src.shape == dst.shape
    n = len(src)
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)

    src_c   = src - mu_src
    dst_c   = dst - mu_dst
    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))

    Sigma = (dst_c.T @ src_c) / n
    U, S, Vt = np.linalg.svd(Sigma)
    d    = np.sign(np.linalg.det(U @ Vt))
    D    = np.diag([1.0] * (len(S) - 1) + [d])
    R    = U @ D @ Vt
    s    = float(np.sum(S * np.diag(D)) / var_src) if with_scale else 1.0
    t    = mu_dst - s * R @ mu_src
    return R, t, s


def align_trajectories(est: Trajectory, gt: Trajectory,
                        with_scale: bool = True) -> Trajectory:
    """
    Return a new trajectory where est has been Umeyama-aligned to gt.
    Assumes est and gt have the same length and timestamps correspond.
    """
    n   = min(len(est), len(gt))
    p_e = est.positions()[:n]
    p_g = gt.positions()[:n]

    R, t, s = umeyama_alignment(p_e, p_g, with_scale)

    aligned_poses = []
    for pose in est.poses[:n]:
        new_pos = s * R @ pose.position + t
        new_R   = R @ pose.R
        T = np.eye(4)
        T[:3, :3] = new_R
        T[:3,  3] = new_pos
        aligned_poses.append(Pose(pose.timestamp, T))
    return Trajectory(aligned_poses)


# ── Helpers ───────────────────────────────────────────────────────────────

def _quat_to_R(qx, qy, qz, qw) -> np.ndarray:
    n  = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz),   2*(qx*qz+qw*qy)],
        [2*(qx*qy+qw*qz),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
        [2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx),   1-2*(qx*qx+qy*qy)],
    ])
