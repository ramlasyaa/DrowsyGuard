"""
train.py
--------
Trains the eye state CNN on the prepared dataset.
Saves the best model and plots training curves.

Run after prepare_data.py:
    python train.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import tensorflow as tf

import config
from model import build_eye_model


def plot_curves(history):
    os.makedirs("results", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["accuracy"],     label="Train", color="steelblue")
    ax1.plot(history.history["val_accuracy"], label="Val",   color="coral")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history["loss"],     label="Train", color="steelblue")
    ax2.plot(history.history["val_loss"], label="Val",   color="coral")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.PLOT_PATH, dpi=150)
    plt.close()
    print(f"📊 Saved: {config.PLOT_PATH}")


def main():
    print("=" * 50)
    print("  DrowsyGuard — Training")
    print("=" * 50)

    # Load data
    if not os.path.exists(config.FEATURES_PATH):
        print("[ERROR] Run prepare_data.py first!")
        exit(1)

    data = np.load(config.FEATURES_PATH)
    X, y = data["X"], data["y"]
    X, y = shuffle(X, y, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n   Train: {len(X_train)} | Test: {len(X_test)}")

    # Build model
    model = build_eye_model()
    model.summary()

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=config.MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=1
        )
    ]

    # Train
    print(f"\n🚀 Training for up to {config.EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        validation_split=config.VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1
    )

    # Final evaluation
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n   Test Loss     : {loss:.4f}")
    print(f"   Test Accuracy : {acc * 100:.2f}%")

    plot_curves(history)
    print(f"\n✅ Done! Model saved to: {config.MODEL_PATH}")
    print("   Next: python evaluate.py  OR  python detect.py")


if __name__ == "__main__":
    main()
