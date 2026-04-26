"""
train.py
--------
Trains the stacked LSTM model on the prepared sequences.
Saves best model weights and training curves.

Run after prepare_data.py:
    python train.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for all systems
import matplotlib.pyplot as plt
import tensorflow as tf
import config
from model import build_model


def plot_training(history):
    os.makedirs(config.PLOT_DIR, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    ax1.plot(history.history["loss"],     label="Train Loss", color="steelblue")
    ax1.plot(history.history["val_loss"], label="Val Loss",   color="coral")
    ax1.set_title("LSTM Training Loss (MSE)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history["mae"],     label="Train MAE", color="steelblue")
    ax2.plot(history.history["val_mae"], label="Val MAE",   color="coral")
    ax2.set_title("LSTM Training MAE")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE (normalized)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = config.PLOT_DIR + "training_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 Training curves saved: {path}")


def main():
    print("=" * 55)
    print("  GridSense — LSTM Training")
    print("=" * 55)

    # ---- Load sequences ----
    seq_path = "data/sequences.npz"
    if not os.path.exists(seq_path):
        print("[ERROR] Run prepare_data.py first!")
        exit(1)

    data    = np.load(seq_path)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val   = data["X_val"]
    y_val   = data["y_val"]
    X_test  = data["X_test"]
    y_test  = data["y_test"]

    print(f"\n   Train  : {X_train.shape}")
    print(f"   Val    : {X_val.shape}")
    print(f"   Test   : {X_test.shape}")

    # ---- Build model ----
    input_shape = X_train.shape[1:]   # (seq_len, features)
    model = build_model(input_shape)
    model.summary()

    # ---- Callbacks ----
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=config.MODEL_PATH,
            monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, verbose=1, min_lr=1e-6
        )
    ]

    # ---- Train ----
    print(f"\n🚀 Training for up to {config.EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # ---- Evaluate on test set ----
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n📊 Test Results:")
    print(f"   MSE  : {test_loss:.6f}")
    print(f"   MAE  : {test_mae:.6f}  (normalized scale 0–1)")

    plot_training(history)

    print(f"\n✅ Model saved: {config.MODEL_PATH}")
    print("   Next → python visualize.py")


if __name__ == "__main__":
    main()
