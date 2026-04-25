"""ORB/SIFT/AKAZE feature extraction. Returns Frame objects consumed by the tracker."""
from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Frame:
    frame_id:    int
    timestamp:   float
    image:       np.ndarray          # grayscale uint8
    keypoints:   list                # list of cv2.KeyPoint
    descriptors: np.ndarray          # (N, D) uint8 (ORB) or float32 (SIFT)

    @property
    def pts(self) -> np.ndarray:
        """(N, 2) float32 array of keypoint pixel coordinates."""
        if not self.keypoints:
            return np.zeros((0, 2), dtype=np.float32)
        return np.array([kp.pt for kp in self.keypoints], dtype=np.float32)

    @property
    def n_features(self) -> int:
        return len(self.keypoints)


class FeatureExtractor:
    """
    Detects and describes local features in a grayscale image.

    method: 'orb'   — fast binary descriptors (default for VO)
            'sift'  — accurate float descriptors
            'akaze' — KAZE at multiple scales, patent-free
    """

    def __init__(self, method: str = 'orb', n_features: int = 2000):
        self.method     = method.lower()
        self.n_features = n_features
        self._detector  = self._build()

    def _build(self):
        if self.method == 'orb':
            return cv2.ORB_create(
                nfeatures    = self.n_features,
                scaleFactor  = 1.2,
                nlevels      = 8,
                edgeThreshold= 19,
                scoreType    = cv2.ORB_HARRIS_SCORE,
            )
        if self.method == 'sift':
            try:
                return cv2.SIFT_create(nfeatures=self.n_features)
            except AttributeError:
                return cv2.xfeatures2d.SIFT_create(nfeatures=self.n_features)
        if self.method == 'akaze':
            return cv2.AKAZE_create()
        raise ValueError(f"Unknown method '{self.method}'. Choose orb/sift/akaze")

    def extract(self, image: np.ndarray, frame_id: int = 0,
                 timestamp: float = 0.0) -> Frame:
        gray = _to_gray(image)
        kps, desc = self._detector.detectAndCompute(gray, None)
        if desc is None:
            desc = np.zeros((0, 32 if self.method == 'orb' else 128),
                            dtype=np.uint8 if self.method == 'orb' else np.float32)
        return Frame(frame_id, timestamp, gray, list(kps), desc)

    def extract_batch(self, images: List[np.ndarray]) -> List[Frame]:
        return [self.extract(img, i, float(i)) for i, img in enumerate(images)]


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
