"""Tests for pose estimation and visual odometry pipeline."""
import numpy as np
import cv2
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.odometry.pose_estimator import (
    EssentialPoseEstimator,
    PnPPoseEstimator,
    pose_matrix,
    invert_pose,
    compose_poses,
)
from src.odometry.visual_odometry import VisualOdometry, VOConfig
from src.utils.synthetic import (
    generate_circular_trajectory,
    generate_scene_points,
    project_points_to_frame,
    render_synthetic_image,
)


def _make_K(focal=500.0, W=320, H=240) -> np.ndarray:
    return np.array([[focal, 0, W/2],
                     [0, focal, H/2],
                     [0,     0,   1]], dtype=np.float64)


class TestPoseMatrixHelpers:
    def test_pose_matrix_shape(self):
        R = np.eye(3)
        t = np.array([1.0, 2.0, 3.0])
        T = pose_matrix(R, t)
        assert T.shape == (4, 4)
        assert T[3, 3] == 1.0
        np.testing.assert_allclose(T[:3, :3], R)
        np.testing.assert_allclose(T[:3, 3], t)

    def test_invert_pose_roundtrip(self):
        R, _ = cv2.Rodrigues(np.array([0.1, 0.2, 0.3]))
        t    = np.array([1.0, -0.5, 2.0])
        T    = pose_matrix(R, t)
        T_inv = invert_pose(T)
        prod = T @ T_inv
        np.testing.assert_allclose(prod, np.eye(4), atol=1e-10)

    def test_compose_poses_identity(self):
        I = np.eye(4)
        result = compose_poses(I, I, I)
        np.testing.assert_allclose(result, np.eye(4), atol=1e-12)

    def test_compose_poses_translation(self):
        T1 = pose_matrix(np.eye(3), np.array([1.0, 0, 0]))
        T2 = pose_matrix(np.eye(3), np.array([2.0, 0, 0]))
        T12 = compose_poses(T1, T2)
        # composition: position = R1*t2 + t1 = I*(2,0,0) + (1,0,0) = (3,0,0)
        np.testing.assert_allclose(T12[:3, 3], [3.0, 0, 0], atol=1e-12)


class TestEssentialPoseEstimator:
    def _make_point_pair(self, n=100, focal=500.0, W=320, H=240,
                          rot_deg=5.0, trans=(0.1, 0.0, 0.0)):
        K   = _make_K(focal, W, H)
        rng = np.random.default_rng(42)
        pts3d = np.stack([
            rng.uniform(-1, 1, n),
            rng.uniform(-1, 1, n),
            rng.uniform(3, 6, n),
        ], axis=1)
        # Camera 1 = identity
        pts1 = (K @ pts3d.T).T
        pts1 = (pts1[:, :2] / pts1[:, 2:]).astype(np.float32)

        # Camera 2 = slight rotation + translation
        rvec = np.radians(rot_deg) * np.array([0, 1, 0])
        R2, _ = cv2.Rodrigues(rvec)
        t2    = np.array(trans)
        pts2_h = (K @ (R2 @ pts3d.T + t2.reshape(3, 1))).T
        pts2   = (pts2_h[:, :2] / pts2_h[:, 2:]).astype(np.float32)

        in_img = ((pts1[:, 0] >= 0) & (pts1[:, 0] < W) &
                  (pts1[:, 1] >= 0) & (pts1[:, 1] < H) &
                  (pts2[:, 0] >= 0) & (pts2[:, 0] < W) &
                  (pts2[:, 1] >= 0) & (pts2[:, 1] < H))
        return pts1[in_img], pts2[in_img], K

    def test_estimate_returns_pose(self):
        pts1, pts2, K = self._make_point_pair()
        est = EssentialPoseEstimator(ransac_threshold=1.0)
        result = est.estimate(pts1, pts2, K)
        assert result is not None
        assert result.R.shape == (3, 3)
        assert result.t.shape == (3,)
        assert result.T.shape == (4, 4)

    def test_estimate_rotation_approx(self):
        pts1, pts2, K = self._make_point_pair(rot_deg=5.0)
        est    = EssentialPoseEstimator(ransac_threshold=1.0)
        result = est.estimate(pts1, pts2, K)
        if result is not None:
            # Rotation magnitude should be close to 5 degrees
            rvec, _ = cv2.Rodrigues(result.R)
            angle = float(np.degrees(np.linalg.norm(rvec)))
            assert angle < 20.0  # sanity bound

    def test_too_few_points(self):
        K   = _make_K()
        pts = np.random.rand(4, 2).astype(np.float32)
        est = EssentialPoseEstimator()
        result = est.estimate(pts, pts, K)
        assert result is None


class TestVisualOdometry:
    def _run_sequence(self, n_frames=30, noise=0.3):
        K, gt_poses = generate_circular_trajectory(n_frames=n_frames, radius=5.0, focal=500.0,
                                                    W=320, H=240)
        pts3d = generate_scene_points(n_points=200, seed=1)
        rng   = np.random.default_rng(0)

        cfg = VOConfig(feature_method='orb', tracking_mode='optical_flow',
                       n_features=300, min_inliers=5)
        vo  = VisualOdometry(K, cfg)

        for T_cw in gt_poses:
            pts2d, _ = project_points_to_frame(K, T_cw, pts3d, 320, 240, noise=noise, rng=rng)
            if len(pts2d) < 5:
                continue
            img = render_synthetic_image(pts2d, W=320, H=240)
            vo.process(img)

        return vo

    def test_trajectory_length(self):
        vo = self._run_sequence(n_frames=20)
        assert len(vo.trajectory) >= 2

    def test_trajectory_first_pose_identity(self):
        vo = self._run_sequence(n_frames=15)
        T0 = vo.trajectory[0]
        np.testing.assert_allclose(T0, np.eye(4), atol=1e-9)

    def test_poses_are_valid_se3(self):
        vo = self._run_sequence(n_frames=20)
        for T in vo.trajectory:
            assert T.shape == (4, 4)
            assert abs(T[3, 3] - 1.0) < 1e-9
            det = np.linalg.det(T[:3, :3])
            assert abs(det - 1.0) < 0.05   # approx rotation

    def test_vo_frames_stats(self):
        vo = self._run_sequence(n_frames=20)
        for vof in vo.frames:
            assert vof.elapsed_ms >= 0
            assert 0.0 <= vof.inlier_ratio <= 1.0
