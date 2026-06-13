"""
train.py
--------
Train the Convolutional Autoencoder on normal video footage.

Usage:
    python train.py --video data/normal_video.mp4
    python train.py --video data/normal_video.mp4 --epochs 50 --skip 3

Author: Mohan V
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils.video_processor import VideoProcessor
from models.autoencoder import ConvAutoencoder


# ──────────────────────────────────────────────────────────────────────────────
# Argument Parsing
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Train Autoencoder on normal video frames."
    )
    p.add_argument("--video",      type=str,   required=True,
                   help="Path to normal video file (e.g. data/normal.mp4)")
    p.add_argument("--epochs",     type=int,   default=30,
                   help="Training epochs (default: 30)")
    p.add_argument("--batch_size", type=int,   default=32,
                   help="Batch size (default: 32)")
    p.add_argument("--skip",       type=int,   default=2,
                   help="Process every Nth frame (default: 2)")
    p.add_argument("--frame_size", type=int,   default=64,
                   help="Resize frames to N×N pixels (default: 64)")
    p.add_argument("--save_path",  type=str,
                   default="models/saved_model/autoencoder.h5",
                   help="Where to save the trained model")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # 1. Extract and preprocess frames ─────────────────────────────────────────
    print(f"\n[STEP 1] Extracting frames from: {args.video}")
    processor = VideoProcessor(
        frame_size=(args.frame_size, args.frame_size),
        grayscale=True
    )

    info = processor.get_video_info(args.video)
    print(f"         Video info: {info}")

    frames = []
    for _, processed_frame, idx in tqdm(
        processor.extract_frames(args.video, skip_frames=args.skip),
        desc="Extracting"
    ):
        frames.append(processed_frame)

    if not frames:
        raise RuntimeError("No frames extracted. Check the video path.")

    frames_np = np.array(frames, dtype=np.float32)   # (N, H, W, 1)
    print(f"         Collected {len(frames_np)} frames  shape={frames_np.shape}")

    # 2. Build model ────────────────────────────────────────────────────────────
    print("\n[STEP 2] Building Convolutional Autoencoder …")
    model = ConvAutoencoder(
        input_shape=(args.frame_size, args.frame_size, 1),
        latent_dim=32
    )
    model.summary()

    # 3. Train ─────────────────────────────────────────────────────────────────
    print(f"\n[STEP 3] Training for {args.epochs} epochs …")
    history = model.train(
        frames_np,
        epochs=args.epochs,
        batch_size=args.batch_size
    )

    # 4. Save model ────────────────────────────────────────────────────────────
    print(f"\n[STEP 4] Saving model → {args.save_path}")
    model.save(args.save_path)

    # 5. Plot training curves ──────────────────────────────────────────────────
    print("\n[STEP 5] Plotting training loss …")
    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["loss"],     label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Autoencoder Training Loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    loss_plot = "outputs/training_loss.png"
    plt.savefig(loss_plot)
    plt.close()
    print(f"         Loss curve saved → {loss_plot}")

    print("\n✅  Training complete!")


if __name__ == "__main__":
    main()
