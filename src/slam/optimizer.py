"""
Pose graph optimisation for drift correction.

Represents the trajectory as a graph:
  - Nodes:  camera poses (SE3, parameterised as rvec + tvec)
  - Edges:  odometry constraints (consecutive frames) + loop closure constraints

Minimises the sum of squared pose residuals using scipy L-BFGS-B.
This is a simplified alternative to g2o / GTSAM.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class PoseEdge:
    i:        int             # source node index
    j:        int             # target node index
    T_ij:     np.ndarray      # 4×4 relative transform from i to j
    weight:   float = 1.0     # higher = more trusted constraint
    is_loop:  bool  = False


@dataclass
class PGOResult:
    poses:        List[np.ndarray]   # optimised 4×4 poses
    cost_before:  float
    cost_after:   float
    n_iterations: int
    success:      bool


def optimise_pose_graph(initial_poses: List[np.ndarray],
                         edges: List[PoseEdge],
                         fix_first: bool = True,
                         max_iter:  int  = 200) -> PGOResult:
    """
    Optimise a pose graph by minimising the sum of squared pose residuals.

    initial_poses : list of (4×4) camera-to-world transforms
    edges         : odometry + loop-closure constraints
    """
    n = len(initial_poses)
    if n < 2 or not edges:
        return PGOResult(initial_poses, 0.0, 0.0, 0, False)

    # Pack poses as (n × 6) parameter vector [rvec | tvec]
    x0 = _pack_poses(initial_poses)
    cost0 = _pose_graph_cost(x0, edges, n)

    def objective(x):
        return _pose_graph_cost(x, edges, n)

    bounds = None
    if fix_first:
        # Fix first pose by excluding from optimisation
        x0_free = x0[6:].copy()
        first_pose_params = x0[:6].copy()

        def objective_free(x_free):
            x_full = np.concatenate([first_pose_params, x_free])
            return _pose_graph_cost(x_full, edges, n)

        result = minimize(objective_free, x0_free, method='L-BFGS-B',
                          options={'maxiter': max_iter, 'ftol': 1e-9})
        x_opt  = np.concatenate([first_pose_params, result.x])
    else:
        result = minimize(objective, x0, method='L-BFGS-B',
                          options={'maxiter': max_iter, 'ftol': 1e-9})
        x_opt  = result.x

    cost1 = _pose_graph_cost(x_opt, edges, n)
    poses = _unpack_poses(x_opt, n)

    return PGOResult(poses, cost0, cost1, result.nit, result.success)


def build_odometry_edges(poses: List[np.ndarray],
                          weight: float = 1.0) -> List[PoseEdge]:
    """Create sequential odometry edges from a trajectory."""
    from ..odometry.pose_estimator import invert_pose
    edges = []
    for i in range(len(poses) - 1):
        T_i_inv = invert_pose(poses[i])
        T_ij    = T_i_inv @ poses[i + 1]
        edges.append(PoseEdge(i, i + 1, T_ij, weight, is_loop=False))
    return edges


# ── Internal helpers ──────────────────────────────────────────────────────

def _pack_poses(poses: List[np.ndarray]) -> np.ndarray:
    params = np.zeros(len(poses) * 6)
    for i, T in enumerate(poses):
        R      = T[:3, :3]
        t      = T[:3,  3]
        rvec, _ = cv2.Rodrigues(R.astype(np.float64))
        params[i*6:i*6+3] = rvec.ravel()
        params[i*6+3:i*6+6] = t
    return params


def _unpack_poses(params: np.ndarray, n: int) -> List[np.ndarray]:
    poses = []
    for i in range(n):
        rvec = params[i*6:i*6+3]
        tvec = params[i*6+3:i*6+6]
        R, _ = cv2.Rodrigues(rvec.astype(np.float64))
        T    = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = tvec
        poses.append(T)
    return poses


def _pose_graph_cost(params: np.ndarray,
                      edges:  List[PoseEdge],
                      n:      int) -> float:
    poses = _unpack_poses(params, n)
    cost  = 0.0
    from ..odometry.pose_estimator import invert_pose
    for edge in edges:
        T_i = poses[edge.i]
        T_j = poses[edge.j]
        T_ij_est = invert_pose(T_i) @ T_j
        T_err    = invert_pose(edge.T_ij) @ T_ij_est
        # Rotation error via trace
        cos_theta = (np.trace(T_err[:3, :3]) - 1.0) / 2.0
        theta     = np.arccos(np.clip(cos_theta, -1.0, 1.0))
        t_err     = np.linalg.norm(T_err[:3, 3])
        cost     += edge.weight * (theta ** 2 + t_err ** 2)
    return cost
