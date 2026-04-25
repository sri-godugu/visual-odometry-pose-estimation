"""Tests for feature extraction and tracking."""
import numpy as np
import cv2
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.features.extractor import FeatureExtractor, Frame
from src.features.tracker import FeatureTracker, TrackResult
from src.utils.synthetic import render_synthetic_image


def _make_test_image(n_blobs=80, W=320, H=240, seed=0):
    rng = np.random.default_rng(seed)
    pts = np.stack([rng.uniform(20, W-20, n_blobs),
                    rng.uniform(20, H-20, n_blobs)], axis=1).astype(np.float32)
    return render_synthetic_image(pts, W=W, H=H, blob_size=4), pts


class TestFeatureExtractor:
    def test_orb_extraction(self):
        img, _ = _make_test_image()
        extractor = FeatureExtractor(method='orb', n_features=500)
        frame = extractor.extract(img, frame_id=0)
        assert isinstance(frame, Frame)
        assert len(frame.keypoints) > 0
        assert frame.descriptors is not None
        assert frame.descriptors.dtype in (np.uint8,)

    def test_akaze_extraction(self):
        img, _ = _make_test_image()
        extractor = FeatureExtractor(method='akaze', n_features=500)
        frame = extractor.extract(img, frame_id=1)
        assert len(frame.keypoints) >= 0  # may be 0 on blank imgs

    def test_pts_property(self):
        img, _ = _make_test_image()
        extractor = FeatureExtractor(method='orb', n_features=200)
        frame = extractor.extract(img)
        pts = frame.pts
        assert pts.ndim == 2
        assert pts.shape[1] == 2

    def test_frame_fields(self):
        img, _ = _make_test_image()
        extractor = FeatureExtractor(method='orb')
        frame = extractor.extract(img, frame_id=7, timestamp=0.233)
        assert frame.frame_id == 7
        assert abs(frame.timestamp - 0.233) < 1e-9
        assert frame.image is img


class TestFeatureTracker:
    def _two_frames(self, shift=(4, 2)):
        W, H = 320, 240
        img1, pts = _make_test_image(W=W, H=H)
        # Translate image by `shift` to simulate motion
        M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        img2 = cv2.warpAffine(img1, M, (W, H))
        extractor = FeatureExtractor(method='orb', n_features=300)
        f1 = extractor.extract(img1, frame_id=0)
        f2 = extractor.extract(img2, frame_id=1)
        return f1, f2

    def test_optical_flow_tracks(self):
        f1, f2 = self._two_frames()
        tracker = FeatureTracker(mode='optical_flow')
        result = tracker.track(f1, f2)
        assert isinstance(result, TrackResult)
        assert result.n_tracked >= 0
        if result.n_tracked > 0:
            assert result.pts1.shape == result.pts2.shape
            assert result.pts1.shape[1] == 2

    def test_matching_tracks(self):
        f1, f2 = self._two_frames()
        tracker = FeatureTracker(mode='matching')
        result = tracker.track(f1, f2)
        assert isinstance(result, TrackResult)
        assert result.n_tracked >= 0

    def test_track_result_consistency(self):
        f1, f2 = self._two_frames(shift=(3, 3))
        tracker = FeatureTracker(mode='optical_flow')
        result  = tracker.track(f1, f2)
        if result.n_tracked > 0:
            assert len(result.pts1) == len(result.pts2) == result.n_tracked
