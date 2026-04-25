"""
Feature tracking between consecutive frames.

Two modes:
  'optical_flow'  — Lucas-Kanade pyramid (fast, good for small motion)
  'matching'      — ORB/SIFT descriptor match + ratio test (handles larger motion)
"""
from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Tuple

from .extractor import Frame, FeatureExtractor


@dataclass
class TrackResult:
    pts1:      np.ndarray    # (N, 2) matched points in frame 1
    pts2:      np.ndarray    # (N, 2) matched points in frame 2
    n_tracked: int

    @property
    def is_valid(self) -> bool:
        return self.n_tracked >= 8


class FeatureTracker:
    """
    Tracks features from one frame to the next.

    Optical-flow mode uses KLT tracking — stable for small inter-frame motion.
    Matching mode extracts and matches ORB descriptors — handles larger baseline.
    """

    def __init__(self, mode: str = 'optical_flow',
                 extractor: FeatureExtractor = None,
                 ratio_threshold: float = 0.75,
                 max_corners: int = 2000,
                 min_tracked: int = 50):
        self.mode            = mode
        self.extractor       = extractor or FeatureExtractor('orb')
        self.ratio_threshold = ratio_threshold
        self.max_corners     = max_corners
        self.min_tracked     = min_tracked

        # LK optical flow params
        self._lk_params = dict(
            winSize    = (21, 21),
            maxLevel   = 3,
            criteria   = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self._feature_params = dict(
            maxCorners   = max_corners,
            qualityLevel = 0.01,
            minDistance  = 10,
            blockSize    = 7,
        )

    def track(self, frame1: Frame, frame2: Frame) -> TrackResult:
        if self.mode == 'optical_flow':
            return self._track_optical_flow(frame1, frame2)
        return self._track_matching(frame1, frame2)

    def needs_reinit(self, result: TrackResult) -> bool:
        return result.n_tracked < self.min_tracked

    # ── Optical flow ──────────────────────────────────────────────────────

    def _track_optical_flow(self, frame1: Frame, frame2: Frame) -> TrackResult:
        pts1 = frame1.pts
        if len(pts1) == 0:
            pts1 = self._detect_corners(frame1.image)

        if len(pts1) == 0:
            return TrackResult(
                np.zeros((0, 2), np.float32),
                np.zeros((0, 2), np.float32), 0
            )

        pts2, status, _ = cv2.calcOpticalFlowPyrLK(
            frame1.image, frame2.image,
            pts1.reshape(-1, 1, 2).astype(np.float32),
            None, **self._lk_params
        )

        if status is None:
            return TrackResult(np.zeros((0, 2), np.float32),
                               np.zeros((0, 2), np.float32), 0)

        mask     = status.ravel() == 1
        pts1_ok  = pts1[mask]
        pts2_ok  = pts2.reshape(-1, 2)[mask]

        # Forward-backward check for robustness
        pts1_back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            frame2.image, frame1.image,
            pts2_ok.reshape(-1, 1, 2), None, **self._lk_params
        )
        if status_back is not None:
            fb_err   = np.linalg.norm(pts1_back.reshape(-1, 2) - pts1_ok, axis=1)
            fb_mask  = (status_back.ravel() == 1) & (fb_err < 1.0)
            pts1_ok  = pts1_ok[fb_mask]
            pts2_ok  = pts2_ok[fb_mask]

        return TrackResult(pts1_ok, pts2_ok, len(pts1_ok))

    def _detect_corners(self, image: np.ndarray) -> np.ndarray:
        corners = cv2.goodFeaturesToTrack(image, **self._feature_params)
        if corners is None:
            return np.zeros((0, 2), np.float32)
        return corners.reshape(-1, 2)

    # ── Descriptor matching ───────────────────────────────────────────────

    def _track_matching(self, frame1: Frame, frame2: Frame) -> TrackResult:
        if frame1.n_features == 0 or frame2.n_features == 0:
            return TrackResult(np.zeros((0, 2), np.float32),
                               np.zeros((0, 2), np.float32), 0)

        is_binary = self.extractor.method in ('orb', 'brisk')
        norm = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
        bf   = cv2.BFMatcher(norm, crossCheck=False)

        d1 = frame1.descriptors.astype(np.uint8 if is_binary else np.float32)
        d2 = frame2.descriptors.astype(np.uint8 if is_binary else np.float32)

        pairs = bf.knnMatch(d1, d2, k=2)
        good  = []
        for pair in pairs:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.ratio_threshold * n.distance:
                    good.append(m)

        if not good:
            return TrackResult(np.zeros((0, 2), np.float32),
                               np.zeros((0, 2), np.float32), 0)

        pts1 = frame1.pts[[m.queryIdx for m in good]]
        pts2 = frame2.pts[[m.trainIdx for m in good]]
        return TrackResult(pts1, pts2, len(good))
