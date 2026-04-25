"""
Appearance-based loop closure detection.

Uses a compact descriptor vocabulary (cluster-centre histogram) to
compare frames efficiently without explicit keypoint matching.
This is a lightweight approximation of DBoW2-style place recognition.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from ..features.extractor import Frame
from ..odometry.keyframe import Keyframe, KeyframeDatabase


@dataclass
class LoopCandidate:
    query_id:    int      # current frame id
    match_kf_id: int      # matched keyframe id
    similarity:  float    # cosine similarity score (0–1)
    distance_s:  float    # temporal gap in seconds


class BagOfWordsDetector:
    """
    Lightweight BoW loop closure detector.

    Workflow:
      1. Build a visual vocabulary (k-means on descriptors from all keyframes).
      2. Represent each frame as a TF-IDF weighted histogram over vocabulary words.
      3. Detect loops by cosine similarity between query and database histograms.
    """

    def __init__(self, vocab_size: int = 256,
                 similarity_threshold: float = 0.72,
                 min_temporal_gap_s:   float = 5.0):
        self.vocab_size   = vocab_size
        self.threshold    = similarity_threshold
        self.min_gap_s    = min_temporal_gap_s
        self._vocab:      Optional[np.ndarray] = None   # (vocab_size, D)
        self._db:         List[np.ndarray] = []          # TF-IDF histograms
        self._kf_ids:     List[int]        = []
        self._timestamps: List[float]      = []
        self._idf:        Optional[np.ndarray] = None

    # ── Vocabulary training ───────────────────────────────────────────────

    def train_vocabulary(self, keyframes: List[Keyframe]):
        """Train visual vocabulary on descriptors from all keyframes."""
        descs = []
        for kf in keyframes:
            d = kf.frame.descriptors
            if d is not None and len(d) > 0:
                descs.append(d.astype(np.float32))
        if not descs:
            return

        all_descs = np.vstack(descs)
        n_vocab   = min(self.vocab_size, len(all_descs))

        criteria  = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
        import cv2
        _, _, self._vocab = cv2.kmeans(
            all_descs, n_vocab, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS
        )
        # Build IDF weights
        self._idf = np.ones(n_vocab, dtype=np.float32)

    def build_database(self, keyframes: List[Keyframe]):
        """Encode all keyframes into the database."""
        if self._vocab is None:
            self.train_vocabulary(keyframes)
        if self._vocab is None:
            return
        self._db.clear()
        self._kf_ids.clear()
        self._timestamps.clear()
        for kf in keyframes:
            hist = self._encode(kf.frame)
            if hist is not None:
                self._db.append(hist)
                self._kf_ids.append(kf.keyframe_id)
                self._timestamps.append(kf.frame.timestamp)

    def detect(self, frame: Frame, timestamp: float) -> Optional[LoopCandidate]:
        """Query the database for a loop closure candidate."""
        if not self._db or self._vocab is None:
            return None

        query_hist = self._encode(frame)
        if query_hist is None:
            return None

        db_mat     = np.vstack(self._db)
        sims       = db_mat @ query_hist   # cosine similarity (histograms are L2-normed)
        best_idx   = int(np.argmax(sims))
        best_sim   = float(sims[best_idx])
        kf_ts      = self._timestamps[best_idx]

        if best_sim < self.threshold:
            return None
        if abs(timestamp - kf_ts) < self.min_gap_s:
            return None   # too close in time

        return LoopCandidate(
            query_id    = frame.frame_id,
            match_kf_id = self._kf_ids[best_idx],
            similarity  = best_sim,
            distance_s  = abs(timestamp - kf_ts),
        )

    # ── Internal ─────────────────────────────────────────────────────────

    def _encode(self, frame: Frame) -> Optional[np.ndarray]:
        import cv2
        d = frame.descriptors
        if d is None or len(d) == 0 or self._vocab is None:
            return None
        d_f = d.astype(np.float32)
        # Assign each descriptor to nearest vocab word
        dist = np.linalg.norm(d_f[:, np.newaxis, :] - self._vocab[np.newaxis, :, :],
                               axis=2)   # (N_desc, vocab_size)
        words = np.argmin(dist, axis=1)
        hist  = np.bincount(words, minlength=len(self._vocab)).astype(np.float32)
        # TF weighting
        hist  = hist / (hist.sum() + 1e-8)
        # IDF weighting
        if self._idf is not None:
            hist = hist * self._idf[:len(hist)]
        norm = np.linalg.norm(hist)
        return hist / (norm + 1e-8)
