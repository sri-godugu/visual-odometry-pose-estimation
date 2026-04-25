"""Tests for ATE, RPE, drift metrics, and Umeyama alignment."""
import numpy as np
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils.trajectory import Trajectory, umeyama_alignment, align_trajectories, Pose
from src.utils.metrics import compute_ate, compute_rpe, drift_per_metre


def _circular_traj(n=50, r=5.0, noise=0.0, seed=0) -> Trajectory:
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        angle = 2 * np.pi * i / n
        pos   = np.array([r * np.cos(angle), 0.0, r * np.sin(angle)])
        if noise > 0:
            pos += rng.normal(0, noise, 3)
        T = np.eye(4)
        T[:3, 3] = pos
        poses.append(Pose(float(i), T))
    return Trajectory(poses)


class TestUmeyamaAlignment:
    def test_identity_alignment(self):
        pts = np.random.default_rng(0).uniform(-5, 5, (30, 3))
        R, t, s = umeyama_alignment(pts, pts, with_scale=True)
        np.testing.assert_allclose(s, 1.0, atol=1e-6)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(t, np.zeros(3), atol=1e-6)

    def test_pure_translation(self):
        rng = np.random.default_rng(1)
        src = rng.uniform(-3, 3, (20, 3))
        offset = np.array([1.0, -2.0, 3.0])
        dst = src + offset
        R, t, s = umeyama_alignment(src, dst, with_scale=False)
        np.testing.assert_allclose(s, 1.0, atol=1e-9)
        aligned = (s * R @ src.T + t[:, None]).T
        np.testing.assert_allclose(aligned, dst, atol=1e-6)

    def test_pure_scale(self):
        rng = np.random.default_rng(2)
        src = rng.uniform(-1, 1, (25, 3))
        scale = 3.0
        dst   = scale * src
        R, t, s = umeyama_alignment(src, dst, with_scale=True)
        np.testing.assert_allclose(s, scale, atol=1e-5)

    def test_rotation_recovery(self):
        import cv2
        rng  = np.random.default_rng(3)
        src  = rng.uniform(-3, 3, (40, 3))
        Rgt, _ = cv2.Rodrigues(np.array([0.2, 0.4, 0.1]))
        dst  = (Rgt @ src.T).T
        R, t, s = umeyama_alignment(src, dst, with_scale=False)
        np.testing.assert_allclose(s, 1.0, atol=1e-6)
        aligned = (s * R @ src.T + t[:, None]).T
        np.testing.assert_allclose(aligned, dst, atol=1e-5)


class TestATE:
    def test_perfect_estimate_zero_ate(self):
        gt  = _circular_traj(n=40, r=5.0)
        est = _circular_traj(n=40, r=5.0)
        res = compute_ate(est, gt, with_scale=True)
        assert res.rmse < 1e-5

    def test_noisy_estimate_nonzero_ate(self):
        gt  = _circular_traj(n=40, r=5.0)
        est = _circular_traj(n=40, r=5.0, noise=0.5)
        res = compute_ate(est, gt, with_scale=True)
        assert res.rmse > 0.0

    def test_ate_result_fields(self):
        gt  = _circular_traj(n=30)
        est = _circular_traj(n=30, noise=0.2)
        res = compute_ate(est, gt)
        assert res.rmse >= 0
        assert res.mean >= 0
        assert res.median >= 0
        assert res.max  >= res.mean
        assert len(res.errors) == 30

    def test_too_short_returns_nan(self):
        gt  = Trajectory([Pose(0.0, np.eye(4))])
        est = Trajectory([Pose(0.0, np.eye(4))])
        res = compute_ate(est, gt)
        import math
        assert math.isnan(res.rmse)


class TestRPE:
    def test_perfect_estimate_zero_rpe(self):
        gt  = _circular_traj(n=40)
        est = _circular_traj(n=40)
        res = compute_rpe(est, gt, delta=1)
        assert res.trans_rmse < 1e-5
        assert res.rot_rmse_deg < 1e-5

    def test_rpe_delta_gt_1(self):
        gt  = _circular_traj(n=40)
        est = _circular_traj(n=40, noise=0.1)
        res = compute_rpe(est, gt, delta=5)
        assert res.delta == 5
        assert len(res.trans_errors) > 0

    def test_rpe_fields(self):
        gt  = _circular_traj(n=30)
        est = _circular_traj(n=30, noise=0.2)
        res = compute_rpe(est, gt)
        assert res.trans_rmse >= 0
        assert res.rot_rmse_deg >= 0
        assert len(res.trans_errors) == len(res.rot_errors)


class TestDriftPerMetre:
    def test_returns_dict_with_expected_keys(self):
        gt   = _circular_traj(n=50, r=5.0)
        est  = _circular_traj(n=50, r=5.0, noise=0.1)
        d    = drift_per_metre(est, gt)
        for k in ('path_length_m', 'ate_rmse_m', 'rpe_trans_m',
                  'rpe_rot_deg', 'drift_t_pct', 'drift_r_deg_m'):
            assert k in d

    def test_drift_positive(self):
        gt   = _circular_traj(n=50, r=5.0)
        est  = _circular_traj(n=50, r=5.0, noise=0.3)
        d    = drift_per_metre(est, gt)
        assert d['drift_t_pct'] >= 0
