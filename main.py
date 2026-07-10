"""
main.py
-------
Run Video Behavior Profiling & Anomaly Detection on a video file or webcam.

Usage:
    python main.py --video data/test_video.mp4
    python main.py --source webcam
    python main.py --video data/test_video.mp4 --threshold 0.015 --show

Author: Mohan V
"""

import argparse
import os
import cv2
import numpy as np
from tqdm import tqdm

from utils.video_processor  import VideoProcessor
from utils.feature_extractor import FeatureExtractor
from utils.anomaly_scorer   import AnomalyScorer
from models.autoencoder     import ConvAutoencoder


# ──────────────────────────────────────────────────────────────────────────────
# Argument Parsing
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Video Behavior Profiling for Anomaly Detection"
    )
    p.add_argument("--video",       type=str,   default=None,
                   help="Path to test video (leave empty for webcam)")
    p.add_argument("--source",      type=str,   default="video",
                   choices=["video", "webcam"],
                   help="Input source: 'video' or 'webcam' (default: video)")
    p.add_argument("--model_path",  type=str,
                   default="models/saved_model/autoencoder.h5",
                   help="Path to trained .h5 model file")
    p.add_argument("--threshold",   type=float, default=None,
                   help="Fixed anomaly threshold (default: adaptive)")
    p.add_argument("--frame_size",  type=int,   default=64,
                   help="Frame resize dimension (default: 64)")
    p.add_argument("--skip",        type=int,   default=2,
                   help="Process every Nth frame (default: 2)")
    p.add_argument("--show",        action="store_true",
                   help="Display annotated video window in real time")
    p.add_argument("--output_csv",  type=str,
                   default="outputs/anomaly_log.csv",
                   help="Path for the output anomaly log CSV")
    return p.parse_args()

    
# ──────────────────────────────────────────────────────────────────────────────
# Core Detection Loop
# ──────────────────────────────────────────────────────────────────────────────

def run_detection(args):
    os.makedirs("outputs", exist_ok=True)

    # ── Load model ─────────────────────────────────────────────────────────────
    print(f"\n[INIT] Loading model from: {args.model_path}")
    autoencoder = ConvAutoencoder(
        input_shape=(args.frame_size, args.frame_size, 1)
    )
    autoencoder.load(args.model_path)

    # ── Initialise helpers ─────────────────────────────────────────────────────
    processor  = VideoProcessor(
        frame_size=(args.frame_size, args.frame_size),
        grayscale=True
    )
    extractor  = FeatureExtractor(frame_size=(args.frame_size, args.frame_size))
    scorer     = AnomalyScorer(threshold=args.threshold)

    source_label = args.video if args.video else "webcam"
    print(f"[INIT] Source: {source_label}")
    print(f"[INIT] Adaptive threshold: {'YES' if args.threshold is None else 'NO'}")
    print(f"[INIT] Display window:     {'YES' if args.show else 'NO'}\n")

    # ── Frame generator ────────────────────────────────────────────────────────
    if args.source == "webcam" or args.video is None:
        frame_gen = processor.read_webcam(skip_frames=args.skip)
    else:
        frame_gen = processor.extract_frames(args.video, skip_frames=args.skip)

    # ── Main loop ──────────────────────────────────────────────────────────────
    try:
        for orig_frame, processed_frame, frame_idx in frame_gen:

            # 1. Reconstruct via autoencoder
            reconstructed = autoencoder.reconstruct(processed_frame)

            # 2. Compute MSE anomaly score
            score     = scorer.compute_score(processed_frame, reconstructed)
            threshold = scorer.get_threshold()
            anomaly   = scorer.is_anomaly(score)

            # 3. Also compute motion score (feature engineering)
            gray_u8   = (processed_frame[..., 0] * 255).astype(np.uint8)
            motion    = extractor.motion_score(gray_u8)

            # 4. Log result
            scorer.log(frame_idx, score, anomaly, source_label)

            # 5. Console output every 30 frames
            if frame_idx % 30 == 0:
                status = "⚠ ANOMALY" if anomaly else "✓ Normal "
                print(f"  Frame {frame_idx:>6} | {status} | "
                      f"score={score:.5f} | thresh={threshold:.5f} | "
                      f"motion={motion:.2f}")

            # 6. Optional live display
            if args.show:
                annotated = VideoProcessor.draw_anomaly_overlay(
                    orig_frame, score, threshold, frame_idx
                )
                cv2.imshow("Video Anomaly Detection — Mohan V", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\n[INFO] 'q' pressed — stopping.")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cv2.destroyAllWindows()

    # ── Save results ───────────────────────────────────────────────────────────
    scorer.print_summary()
    df = scorer.save_log(args.output_csv)

    # Quick anomaly highlight dump (first 5 anomaly frames info)
    anomalies = df[df["is_anomaly"] == True]
    if not anomalies.empty:
        print("Top anomalous frames:")
        print(anomalies.nlargest(5, "anomaly_score")[
            ["frame_index", "anomaly_score", "threshold"]
        ].to_string(index=False))


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    if args.source == "video" and args.video is None:
        print("[ERROR] Please provide --video <path> or use --source webcam")
        exit(1)

    run_detection(args)
