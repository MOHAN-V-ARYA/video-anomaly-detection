"""
utils/anomaly_scorer.py
-----------------------
Converts autoencoder reconstruction error into an anomaly score and
decides whether a frame is anomalous using an adaptive threshold.
Also logs results to a Pandas DataFrame / CSV file.
Author: Mohan V
"""

import numpy as np
import pandas as pd
from datetime import datetime


class AnomalyScorer:
    """
    Computes reconstruction-error–based anomaly scores and maintains a
    rolling log of detections using Pandas.
    """

    def __init__(self, threshold: float = None, window_size: int = 200):
        """
        Args:
            threshold   : Fixed anomaly threshold. If None, computed
                          adaptively from a rolling mean + 2×std.
            window_size : Number of recent scores used for adaptive threshold.
        """
        self.fixed_threshold = threshold
        self.window_size     = window_size
        self._score_history  = []           # rolling score buffer
        self._log_rows       = []           # list of dicts for Pandas log

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def compute_score(self, original: np.ndarray,
                      reconstructed: np.ndarray) -> float:
        """
        Mean Squared Error between original and reconstructed frame.
        Higher MSE → the frame deviates from learned normal patterns.

        Args:
            original     : Preprocessed frame fed to the autoencoder.
            reconstructed: Autoencoder output.

        Returns:
            Float MSE score.
        """
        mse = float(np.mean((original - reconstructed) ** 2))
        self._score_history.append(mse)
        # Keep only the last `window_size` scores
        if len(self._score_history) > self.window_size:
            self._score_history.pop(0)
        return mse

    def get_threshold(self) -> float:
        """
        Return threshold: fixed value or adaptive (mean + 2×std) from history.
        Falls back to 0.02 if history too small.
        """
        if self.fixed_threshold is not None:
            return self.fixed_threshold

        if len(self._score_history) < 30:
            return 0.02   # sensible default until we have enough history

        arr = np.array(self._score_history)
        return float(arr.mean() + 2 * arr.std())

    def is_anomaly(self, score: float) -> bool:
        return score > self.get_threshold()

    # ------------------------------------------------------------------
    # Logging (Pandas)
    # ------------------------------------------------------------------

    def log(self, frame_idx: int, score: float, is_anomaly: bool,
            video_source: str = ""):
        """Append one detection record to the in-memory log."""
        self._log_rows.append({
            "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "video_source": video_source,
            "frame_index":  frame_idx,
            "anomaly_score": round(score, 6),
            "threshold":    round(self.get_threshold(), 6),
            "is_anomaly":   is_anomaly,
        })

    def get_log_df(self) -> pd.DataFrame:
        """Return the full detection log as a Pandas DataFrame."""
        return pd.DataFrame(self._log_rows)

    def save_log(self, path: str = "outputs/anomaly_log.csv"):
        """Save detection log to CSV using Pandas."""
        df = self.get_log_df()
        df.to_csv(path, index=False)
        print(f"[LOG] Anomaly log saved → {path}  ({len(df)} records)")
        return df

    def print_summary(self):
        """Print a statistical summary of the current run."""
        df = self.get_log_df()
        if df.empty:
            print("[INFO] No frames logged yet.")
            return

        total      = len(df)
        anomalies  = df["is_anomaly"].sum()
        print("\n" + "=" * 50)
        print("       ANOMALY DETECTION SUMMARY")
        print("=" * 50)
        print(f"  Total frames processed : {total}")
        print(f"  Anomalous frames       : {anomalies}  ({100*anomalies/total:.1f}%)")
        print(f"  Normal frames          : {total - anomalies}")
        print(f"  Mean anomaly score     : {df['anomaly_score'].mean():.6f}")
        print(f"  Max  anomaly score     : {df['anomaly_score'].max():.6f}")
        print(f"  Final threshold used   : {self.get_threshold():.6f}")
        print("=" * 50 + "\n")
