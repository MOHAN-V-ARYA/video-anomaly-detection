"""
models/autoencoder.py
---------------------
Convolutional Autoencoder built with TensorFlow / Keras.

Principle:
  - Trained ONLY on normal video frames.
  - Learns to reconstruct normal patterns with low error.
  - Abnormal frames → high reconstruction error → flagged as anomaly.

Author: Mohan V
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class ConvAutoencoder:
    """
    Convolutional Autoencoder for unsupervised anomaly detection.

    Architecture:
      Encoder: Conv2D → MaxPool (×3) → compressed latent representation
      Decoder: Conv2DTranspose → UpSampling (×3) → reconstructed frame
    """

    def __init__(self, input_shape=(64, 64, 1), latent_dim=32):
        """
        Args:
            input_shape (tuple): (H, W, C) — must match preprocessed frames.
            latent_dim  (int):   Size of the compressed bottleneck.
        """
        self.input_shape_cfg = input_shape
        self.latent_dim      = latent_dim
        self.model           = self._build_model()

    # ------------------------------------------------------------------
    # Model Architecture
    # ------------------------------------------------------------------

    def _build_model(self) -> keras.Model:
        inp = keras.Input(shape=self.input_shape_cfg, name="input_frame")

        # ── Encoder ────────────────────────────────────────────────────
        x = layers.Conv2D(32, (3, 3), activation="relu",
                          padding="same", name="enc_conv1")(inp)
        x = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool1")(x)

        x = layers.Conv2D(64, (3, 3), activation="relu",
                          padding="same", name="enc_conv2")(x)
        x = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool2")(x)

        x = layers.Conv2D(self.latent_dim, (3, 3), activation="relu",
                          padding="same", name="latent")(x)
        encoded = layers.MaxPooling2D((2, 2), padding="same",
                                      name="enc_pool3")(x)

        # ── Decoder ────────────────────────────────────────────────────
        x = layers.Conv2DTranspose(self.latent_dim, (3, 3), activation="relu",
                                   padding="same", name="dec_conv1")(encoded)
        x = layers.UpSampling2D((2, 2), name="dec_up1")(x)

        x = layers.Conv2DTranspose(64, (3, 3), activation="relu",
                                   padding="same", name="dec_conv2")(x)
        x = layers.UpSampling2D((2, 2), name="dec_up2")(x)

        x = layers.Conv2DTranspose(32, (3, 3), activation="relu",
                                   padding="same", name="dec_conv3")(x)
        x = layers.UpSampling2D((2, 2), name="dec_up3")(x)

        # Final reconstruction — sigmoid squeezes output to [0, 1]
        decoded = layers.Conv2DTranspose(
            self.input_shape_cfg[-1], (3, 3),
            activation="sigmoid", padding="same", name="output_frame"
        )(x)

        model = keras.Model(inp, decoded, name="ConvAutoencoder")
        model.compile(optimizer="adam", loss="mse")
        return model

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, frames: np.ndarray, epochs: int = 30,
              batch_size: int = 32, validation_split: float = 0.1):
        """
        Train the autoencoder on normal frames.

        Args:
            frames           : Float32 array shaped (N, H, W, C), values in [0,1].
            epochs           : Number of training epochs.
            batch_size       : Mini-batch size.
            validation_split : Fraction of data used for validation.

        Returns:
            Keras History object (loss curves).
        """
        print(f"[TRAIN] Training on {len(frames)} normal frames …")
        history = self.model.fit(
            frames, frames,                        # input = target (autoencoder)
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            validation_split=validation_split,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=3, verbose=1
                ),
            ],
            verbose=1,
        )
        return history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def reconstruct(self, frame: np.ndarray) -> np.ndarray:
        """
        Reconstruct a single preprocessed frame.

        Args:
            frame: Float32 array shaped (H, W, C).

        Returns:
            Reconstructed frame, same shape.
        """
        batch   = np.expand_dims(frame, axis=0)          # (1, H, W, C)
        recon   = self.model.predict(batch, verbose=0)   # (1, H, W, C)
        return recon[0]

    def reconstruct_batch(self, frames: np.ndarray) -> np.ndarray:
        """Reconstruct a batch of frames. Input/output shape: (N, H, W, C)."""
        return self.model.predict(frames, verbose=0)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "models/saved_model/autoencoder.h5"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"[MODEL] Saved → {path}")

    def load(self, path: str = "models/saved_model/autoencoder.h5"):
        self.model = keras.models.load_model(path)
        print(f"[MODEL] Loaded ← {path}")

    def summary(self):
        self.model.summary()
