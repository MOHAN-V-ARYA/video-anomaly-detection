"""
utils/video_processor.py
------------------------
Handles all video I/O and frame preprocessing using OpenCV.
Author: Mohan V
"""

import cv2
import numpy as np


class VideoProcessor:
    """
    Extracts and preprocesses frames from a video file or webcam stream.
    Uses OpenCV for all video operations.
    """

    def __init__(self, frame_size=(64, 64), grayscale=True):
        """
        Args:
            frame_size (tuple): Target (width, height) to resize each frame.
            grayscale  (bool):  Convert frames to grayscale if True.
        """
        self.frame_size = frame_size
        self.grayscale = grayscale

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_frames(self, video_path: str, skip_frames: int = 2):
        """
        Generator — yields preprocessed frames one at a time.

        Args:
            video_path  (str): Path to video file.
            skip_frames (int): Process every Nth frame (reduces redundancy).

        Yields:
            tuple: (original_frame, preprocessed_frame, frame_index)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % skip_frames == 0:
                processed = self._preprocess(frame)
                yield frame, processed, frame_idx

            frame_idx += 1

        cap.release()

    def read_webcam(self, camera_id: int = 0, skip_frames: int = 2):
        """
        Generator — yields live preprocessed frames from webcam.

        Args:
            camera_id   (int): Webcam device index (0 = default).
            skip_frames (int): Process every Nth frame.

        Yields:
            tuple: (original_frame, preprocessed_frame, frame_index)
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise RuntimeError("Cannot open webcam.")

        frame_idx = 0
        print("[INFO] Webcam stream started. Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % skip_frames == 0:
                processed = self._preprocess(frame)
                yield frame, processed, frame_idx

            frame_idx += 1

        cap.release()

    def get_video_info(self, video_path: str) -> dict:
        """Returns metadata about a video file."""
        cap = cv2.VideoCapture(video_path)
        info = {
            "fps":         cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width":       int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height":      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        cap.release()
        return info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize → optional grayscale → normalize to [0, 1].
        Returns float32 array shaped (H, W, 1) or (H, W, 3).
        """
        resized = cv2.resize(frame, self.frame_size)

        if self.grayscale:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            resized = resized[..., np.newaxis]          # (H, W, 1)

        normalized = resized.astype(np.float32) / 255.0
        return normalized

    @staticmethod
    def draw_anomaly_overlay(frame: np.ndarray, score: float,
                             threshold: float, frame_idx: int) -> np.ndarray:
        """
        Draw a RED border + score text on frames flagged as anomalies,
        GREEN border on normal frames.

        Args:
            frame     : Original BGR frame.
            score     : Reconstruction error for this frame.
            threshold : Decision boundary.
            frame_idx : Current frame number.

        Returns:
            Annotated BGR frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        is_anomaly = score > threshold

        color = (0, 0, 255) if is_anomaly else (0, 200, 0)   # Red / Green
        label = f"ANOMALY  score={score:.4f}" if is_anomaly \
                else f"Normal   score={score:.4f}"

        # Thick border
        cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), color, thickness=6)

        # Label background
        cv2.rectangle(annotated, (0, 0), (w, 30), color, thickness=-1)
        cv2.putText(annotated, label, (5, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Frame counter
        cv2.putText(annotated, f"Frame: {frame_idx}", (5, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return annotated
