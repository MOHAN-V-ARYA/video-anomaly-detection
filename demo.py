"""
demo.py
-------
Self-contained demo — works WITHOUT a real video file.
Generates synthetic normal/anomaly frames, trains the autoencoder,
and runs the full detection pipeline.

Run:
    python demo.py

Author: Mohan V
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

print("=" * 60)
print("  Video Behavior Profiling — Anomaly Detection  DEMO")
print("  Author: Mohan V | MCA, Amrita Vishwa Vidyapeetham")
print("=" * 60)
print(f"TensorFlow : {tf.__version__}")
print(f"NumPy      : {np.__version__}")
print(f"Pandas     : {pd.__version__}\n")

os.makedirs("outputs", exist_ok=True)
os.makedirs("models/saved_model", exist_ok=True)

FRAME_SIZE = 64
N_NORMAL   = 600
N_TEST     = 200

# ── 1. Synthetic Data ──────────────────────────────────────────────────────────
print("[1/5] Generating synthetic frames …")
np.random.seed(42)

# Normal: smooth, low-variance frames (background, regular motion)
normal_frames = np.random.normal(
    loc=0.5, scale=0.05, size=(N_NORMAL, FRAME_SIZE, FRAME_SIZE, 1)
).clip(0, 1).astype(np.float32)

# Test set: 80% normal + 20% anomalous (high-intensity blobs)
test_frames = np.random.normal(
    loc=0.5, scale=0.05, size=(N_TEST, FRAME_SIZE, FRAME_SIZE, 1)
).clip(0, 1).astype(np.float32)

# Inject anomalies into last 40 frames
anomaly_ground_truth = np.zeros(N_TEST, dtype=bool)
for i in range(160, 200):
    # Random bright rectangle (simulates sudden appearance / fight / fire)
    r1, c1 = np.random.randint(5, 30, 2)
    r2, c2 = r1 + np.random.randint(10, 30), c1 + np.random.randint(10, 30)
    test_frames[i, r1:r2, c1:c2, 0] = np.random.uniform(0.85, 1.0)
    anomaly_ground_truth[i] = True

print(f"   Normal frames : {N_NORMAL}")
print(f"   Test frames   : {N_TEST}  ({anomaly_ground_truth.sum()} anomalies injected)\n")

# ── 2. Build Autoencoder ───────────────────────────────────────────────────────
print("[2/5] Building Convolutional Autoencoder (TensorFlow/Keras) …")

def build_autoencoder(input_shape=(64, 64, 1), latent_dim=32):
    inp = keras.Input(shape=input_shape)
    x = keras.layers.Conv2D(32, (3,3), activation="relu", padding="same")(inp)
    x = keras.layers.MaxPooling2D((2,2), padding="same")(x)
    x = keras.layers.Conv2D(64, (3,3), activation="relu", padding="same")(x)
    x = keras.layers.MaxPooling2D((2,2), padding="same")(x)
    x = keras.layers.Conv2D(latent_dim, (3,3), activation="relu", padding="same")(x)
    encoded = keras.layers.MaxPooling2D((2,2), padding="same")(x)
    x = keras.layers.Conv2DTranspose(latent_dim, (3,3), activation="relu", padding="same")(encoded)
    x = keras.layers.UpSampling2D((2,2))(x)
    x = keras.layers.Conv2DTranspose(64, (3,3), activation="relu", padding="same")(x)
    x = keras.layers.UpSampling2D((2,2))(x)
    x = keras.layers.Conv2DTranspose(32, (3,3), activation="relu", padding="same")(x)
    x = keras.layers.UpSampling2D((2,2))(x)
    decoded = keras.layers.Conv2DTranspose(
        input_shape[-1], (3,3), activation="sigmoid", padding="same")(x)
    model = keras.Model(inp, decoded, name="ConvAutoencoder")
    model.compile(optimizer="adam", loss="mse")
    return model

autoencoder = build_autoencoder()
autoencoder.summary()

# ── 3. Train ───────────────────────────────────────────────────────────────────
print("\n[3/5] Training on normal frames …")
history = autoencoder.fit(
    normal_frames, normal_frames,
    epochs=20,
    batch_size=32,
    shuffle=True,
    validation_split=0.1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ],
    verbose=1,
)
autoencoder.save("models/saved_model/autoencoder.h5")
print("   Model saved → models/saved_model/autoencoder.h5")

# ── 4. Anomaly Detection ───────────────────────────────────────────────────────
print("\n[4/5] Running anomaly detection on test frames …")
recons = autoencoder.predict(test_frames, verbose=0)
mse_scores = np.mean((test_frames - recons) ** 2, axis=(1, 2, 3))

threshold = mse_scores[:160].mean() + 2 * mse_scores[:160].std()
predictions = mse_scores > threshold

print(f"   Adaptive threshold : {threshold:.6f}")
print(f"   Detected anomalies : {predictions.sum()} / {N_TEST}")

# Accuracy vs ground truth
correct = (predictions == anomaly_ground_truth).sum()
print(f"   Accuracy vs GT     : {100*correct/N_TEST:.1f}%")

# ── 5. Save Results & Plots ────────────────────────────────────────────────────
print("\n[5/5] Saving outputs …")

# Pandas log
df = pd.DataFrame({
    "frame_index"    : range(N_TEST),
    "anomaly_score"  : np.round(mse_scores, 6),
    "threshold"      : round(threshold, 6),
    "is_anomaly"     : predictions,
    "ground_truth"   : anomaly_ground_truth,
})
df.to_csv("outputs/anomaly_log.csv", index=False)
print("   Log → outputs/anomaly_log.csv")

# Plot 1: Training loss
plt.figure(figsize=(10, 4))
plt.plot(history.history["loss"],     label="Train Loss")
plt.plot(history.history["val_loss"], label="Val   Loss")
plt.title("Autoencoder Training Loss"); plt.xlabel("Epoch"); plt.ylabel("MSE")
plt.legend(); plt.tight_layout()
plt.savefig("outputs/training_loss.png"); plt.close()

# Plot 2: Anomaly scores
plt.figure(figsize=(14, 4))
plt.plot(mse_scores, linewidth=0.8, label="MSE Score")
plt.axhline(threshold, color="red", linestyle="--",
            label=f"Threshold ({threshold:.5f})")
plt.fill_between(range(N_TEST), mse_scores, threshold,
                 where=mse_scores > threshold, alpha=0.3, color="red", label="Anomaly")
plt.title("Reconstruction Error per Frame — Anomaly Detection")
plt.xlabel("Frame Index"); plt.ylabel("MSE"); plt.legend()
plt.tight_layout()
plt.savefig("outputs/anomaly_scores.png"); plt.close()

# Plot 3: Reconstruction comparison
fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for col, idx in enumerate(range(160, 164)):
    axes[0, col].imshow(test_frames[idx, ..., 0], cmap="gray")
    axes[0, col].set_title(f"Anomaly F{idx}", color="red", fontsize=9)
    axes[1, col].imshow(recons[idx, ..., 0], cmap="gray")
    axes[1, col].set_title("Reconstructed", fontsize=9)
    diff = np.abs(test_frames[idx, ..., 0] - recons[idx, ..., 0])
    axes[2, col].imshow(diff, cmap="hot")
    axes[2, col].set_title(f"Error {mse_scores[idx]:.5f}", fontsize=9)
for ax in axes.flatten():
    ax.axis("off")
plt.suptitle("Anomaly Frames: Original | Reconstructed | Error Heatmap", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/reconstruction_viz.png"); plt.close()

print("   Plots → outputs/training_loss.png")
print("   Plots → outputs/anomaly_scores.png")
print("   Plots → outputs/reconstruction_viz.png")

print("\n" + "=" * 60)
print("  ✅  DEMO COMPLETE — All outputs saved to outputs/")
print("  Technologies used: Python · OpenCV · TensorFlow · NumPy · Pandas")
print("  Author: Mohan V | MCA, Amrita Vishwa Vidyapeetham, Mysore")
print("=" * 60)
