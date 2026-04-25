"""
Frame-to-frame visual odometry pipeline.

Processes a sequence of images and produces a camera trajectory.

Pipeline per frame:
  1. Extract ORB features (or use optical flow to track from previous)
  2. Match / track features against previous frame
  3. RANSAC essential matrix → relative R, t
  4. Scale recovery (ground-truth first-frame scale or unit scale)
  5. Compose incremental pose into global trajectory
  6. Decide whether to insert a keyframe
"""
from __future__ import annotations
import time
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Dict

from ..features.extractor import FeatureExtractor, Frame
from ..features.tracker import FeatureTracker, TrackResult
from .pose_estimator import (EssentialPoseEstimator, PoseEstimate,
                               pose_matrix, invert_pose)
from .keyframe import KeyframeSelector, KeyframeDatabase, Keyframe


@dataclass
class VOConfig:
    feature_method:    str   = 'orb'
    tracking_mode:     str   = 'optical_flow'   # 'optical_flow' | 'matching'
    n_features:        int   = 2000
    ransac_threshold:  float = 1.0
    min_inliers:       int   = 8
    max_kf_frames:     int   = 20
    min_tracked_ratio: float = 0.5
    scale_method:      str   = 'unit'    # 'unit' | 'gt_first'


@dataclass
class VOFrame:
    frame_id:     int
    timestamp:    float
    pose:         np.ndarray    # 4×4 camera-to-world
    n_tracked:    int
    n_inliers:    int
    inlier_ratio: float
    elapsed_ms:   float


class VisualOdometry:
    """
    Monocular feature-based visual odometry.

    Usage:
        vo = VisualOdometry(K, config)
        for img, ts in sequence:
            vo_frame = vo.process(img, ts)
        trajectory = vo.trajectory   # list of 4×4 matrices
    """

    def __init__(self, K: np.ndarray, config: VOConfig = None):
        self.K      = K.astype(np.float64)
        self.cfg    = config or VOConfig()

        self._extractor = FeatureExtractor(self.cfg.feature_method,
                                            self.cfg.n_features)
        self._tracker   = FeatureTracker(
            mode              = self.cfg.tracking_mode,
            extractor         = self._extractor,
            max_corners       = self.cfg.n_features,
        )
        self._pose_est  = EssentialPoseEstimator(
            ransac_threshold = self.cfg.ransac_threshold,
            min_inliers      = self.cfg.min_inliers,
        )
        self._kf_sel    = KeyframeSelector(self.cfg.max_kf_frames,
                                            self.cfg.min_tracked_ratio)
        self.kf_db      = KeyframeDatabase()

        # State
        self._pose:        np.ndarray  = np.eye(4)    # current camera-to-world pose
        self._prev_frame:  Optional[Frame] = None
        self._frame_count: int         = 0
        self._kf_count:    int         = 0

        # Output
        self.trajectory:   List[np.ndarray]  = []    # per-frame 4×4 poses
        self.vo_frames:    List[VOFrame]     = []
        self._tracked_pts: np.ndarray        = np.zeros((0, 2), np.float32)

    def process(self, image: np.ndarray, timestamp: float = None) -> VOFrame:
        """Process one image and update the pose estimate."""
        if timestamp is None:
            timestamp = float(self._frame_count)

        t0    = time.perf_counter()
        frame = self._extractor.extract(image, self._frame_count, timestamp)

        if self._prev_frame is None:
            self._init(frame)
            vo_frame = VOFrame(self._frame_count, timestamp,
                                self._pose.copy(), 0, 0, 1.0,
                                (time.perf_counter() - t0) * 1000)
            self.trajectory.append(self._pose.copy())
            self.vo_frames.append(vo_frame)
            self._frame_count += 1
            return vo_frame

        # ── Track features ────────────────────────────────────────────────
        # Inject previously tracked points for optical flow mode
        if self.cfg.tracking_mode == 'optical_flow' and len(self._tracked_pts) > 0:
            import copy
            prev = copy.copy(self._prev_frame)
            # Replace keypoints with currently tracked corners
            prev.keypoints = [cv2.KeyPoint(x=float(p[0]), y=float(p[1]),
                                            size=7.0)
                               for p in self._tracked_pts]
        else:
            prev = self._prev_frame

        track_res = self._tracker.track(prev, frame)

        # Reinitialise if tracking fails
        if self._tracker.needs_reinit(track_res):
            self._reinit(frame)
            vo_frame = VOFrame(self._frame_count, timestamp,
                                self._pose.copy(), 0, 0, 0.0,
                                (time.perf_counter() - t0) * 1000)
            self.trajectory.append(self._pose.copy())
            self.vo_frames.append(vo_frame)
            self._frame_count += 1
            return vo_frame

        # ── Estimate relative pose ────────────────────────────────────────
        estimate = self._pose_est.estimate(track_res.pts1, track_res.pts2, self.K)

        if estimate is not None:
            T_rel = self._build_T_rel(estimate)
            self._pose = self._pose @ T_rel

        n_in    = estimate.n_inliers if estimate else 0
        in_rat  = estimate.inlier_ratio if estimate else 0.0

        # Update tracked points for next iteration
        if estimate is not None and track_res.pts2 is not None:
            self._tracked_pts = track_res.pts2[estimate.inliers]
        else:
            self._tracked_pts = track_res.pts2

        # ── Keyframe decision ─────────────────────────────────────────────
        n_prev = len(self._tracked_pts)
        if self._kf_sel.should_insert(frame, self._pose,
                                       track_res.n_tracked, n_prev):
            kf = self._kf_sel.register(frame, self._pose,
                                        self._kf_count, track_res.n_tracked)
            self.kf_db.add(kf)
            self._kf_count += 1

        self._prev_frame = frame
        self.trajectory.append(self._pose.copy())

        vo_frame = VOFrame(
            self._frame_count, timestamp, self._pose.copy(),
            track_res.n_tracked, n_in, in_rat,
            (time.perf_counter() - t0) * 1000,
        )
        self.vo_frames.append(vo_frame)
        self._frame_count += 1
        return vo_frame

    def process_sequence(self, images, timestamps=None):
        """Process a list of images. Returns list of VOFrame."""
        if timestamps is None:
            timestamps = list(range(len(images)))
        results = []
        for img, ts in zip(images, timestamps):
            results.append(self.process(img, float(ts)))
        return results

    @property
    def current_pose(self) -> np.ndarray:
        return self._pose.copy()

    @property
    def n_keyframes(self) -> int:
        return self.kf_db.count

    # ── Internal ─────────────────────────────────────────────────────────

    def _init(self, frame: Frame):
        self._prev_frame  = frame
        self._tracked_pts = frame.pts.copy() if len(frame.pts) > 0 else np.zeros((0,2), np.float32)
        kf = self._kf_sel.register(frame, self._pose, self._kf_count, 0)
        self.kf_db.add(kf)
        self._kf_count += 1

    def _reinit(self, frame: Frame):
        self._prev_frame  = frame
        self._tracked_pts = frame.pts.copy() if len(frame.pts) > 0 else np.zeros((0,2), np.float32)

    def _build_T_rel(self, estimate: PoseEstimate) -> np.ndarray:
        """
        Build 4×4 relative transform.
        For monocular VO the translation is unit-scale.
        """
        T = np.eye(4)
        T[:3, :3] = estimate.R
        T[:3,  3] = estimate.t
        return T

    def reset(self):
        self._pose        = np.eye(4)
        self._prev_frame  = None
        self._frame_count = 0
        self._kf_count    = 0
        self.trajectory   = []
        self.vo_frames    = []
        self._tracked_pts = np.zeros((0, 2), np.float32)
        self._kf_sel.reset()
