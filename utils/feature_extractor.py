"""
utils/feature_extractor.py
--------------------------
Feature extraction: HOG descriptors + optical-flow / frame differencing.
Used for classical ML baseline alongside the deep autoencoder.
Author: Mohan V
"""

import cv2
import numpy as np
from skimage.feature import hog


class FeatureExtractor:
    """
    Extracts hand-crafted visual features from video frames.
    Two strategies:
      1. HOG (Histogram of Oriented Gradients) — shape / texture patterns.
      2. Frame Differencing               — motion magnitude between frames.
    """

    def __init__(self, frame_size=(64, 64)):
        self.frame_size = frame_size
        self._prev_frame_gray = None   # kept for frame-differencing

    # ------------------------------------------------------------------
    # HOG Features
    # ------------------------------------------------------------------

    def hog_features(self, frame_gray: np.ndarray) -> np.ndarray:
        """
        Compute HOG descriptor for a single grayscale frame.

        Args:
            frame_gray: Grayscale uint8 array (H, W).

        Returns:
            1-D float32 feature vector.
        """
        resized = cv2.resize(frame_gray, self.frame_size)
        features = hog(
            resized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=False,
            feature_vector=True,
        )
        return features.astype(np.float32)

    # ------------------------------------------------------------------
    # Frame Differencing (Motion Detection)
    # ------------------------------------------------------------------

    def motion_score(self, frame_gray: np.ndarray) -> float:
        """
        Compute mean absolute difference between current and previous frame.
        A high score indicates significant motion (potential anomaly trigger).

        Args:
            frame_gray: Current grayscale uint8 frame.

        Returns:
            Float motion magnitude in [0, 255].
        """
        if self._prev_frame_gray is None:
            self._prev_frame_gray = frame_gray
            return 0.0

        diff = cv2.absdiff(frame_gray, self._prev_frame_gray)
        score = float(np.mean(diff))
        self._prev_frame_gray = frame_gray
        return score

    # ------------------------------------------------------------------
    # Combined Feature Vector
    # ------------------------------------------------------------------

    def extract(self, frame_gray: np.ndarray) -> np.ndarray:
        """
        Concatenate HOG + normalised motion score into one feature vector.

        Args:
            frame_gray: Grayscale uint8 frame.

        Returns:
            1-D float32 feature vector.
        """
        hog_feat   = self.hog_features(frame_gray)
        motion     = self.motion_score(frame_gray)
        motion_vec = np.array([motion / 255.0], dtype=np.float32)
        return np.concatenate([hog_feat, motion_vec])

    def reset(self):
        """Clear stored previous frame (call between videos)."""
        self._prev_frame_gray = None
