"""Keyframe selection policies for visual odometry."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from ..features.extractor import Frame


@dataclass
class Keyframe:
    frame:         Frame
    pose:          np.ndarray    # 4×4 world-to-camera transform at this keyframe
    keyframe_id:   int
    n_tracked:     int = 0       # how many features were tracked into this frame


class KeyframeSelector:
    """
    Decides when to insert a new keyframe.

    Criteria (any satisfied → insert):
      - max_frames_since_kf: always insert every N frames
      - min_tracked_ratio:   insert when tracking drops below this fraction
      - min_translation:     insert when camera has moved enough (normalised units)
    """

    def __init__(self,
                 max_frames_since_kf: int   = 20,
                 min_tracked_ratio:   float = 0.5,
                 min_translation:     float = 0.1):
        self.max_frames     = max_frames_since_kf
        self.min_ratio      = min_tracked_ratio
        self.min_trans      = min_translation
        self._frames_since  = 0
        self._last_kf_pose  = None

    def should_insert(self, frame: Frame, pose: np.ndarray,
                       n_tracked: int, n_prev_features: int) -> bool:
        self._frames_since += 1

        if self._last_kf_pose is None:
            return True

        # Frequency criterion
        if self._frames_since >= self.max_frames:
            return True

        # Tracking quality criterion
        ratio = n_tracked / max(n_prev_features, 1)
        if ratio < self.min_ratio:
            return True

        # Parallax / translation criterion
        t_curr = pose[:3, 3]
        t_last = self._last_kf_pose[:3, 3]
        if np.linalg.norm(t_curr - t_last) > self.min_trans:
            return True

        return False

    def register(self, frame: Frame, pose: np.ndarray, keyframe_id: int,
                  n_tracked: int = 0) -> Keyframe:
        kf = Keyframe(frame, pose.copy(), keyframe_id, n_tracked)
        self._last_kf_pose  = pose.copy()
        self._frames_since  = 0
        return kf

    def reset(self):
        self._frames_since = 0
        self._last_kf_pose = None


class KeyframeDatabase:
    """Stores keyframes and supports retrieval by ID or appearance similarity."""

    def __init__(self):
        self._kfs:   List[Keyframe] = []
        self._index: dict = {}

    def add(self, kf: Keyframe):
        self._kfs.append(kf)
        self._index[kf.keyframe_id] = kf

    def get(self, keyframe_id: int) -> Optional[Keyframe]:
        return self._index.get(keyframe_id)

    def all(self) -> List[Keyframe]:
        return list(self._kfs)

    @property
    def count(self) -> int:
        return len(self._kfs)

    def positions(self) -> np.ndarray:
        if not self._kfs:
            return np.zeros((0, 3))
        return np.array([kf.pose[:3, 3] for kf in self._kfs])
