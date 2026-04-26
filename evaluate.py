"""
evaluate.py
-----------
Loads the trained model and plots the confusion matrix.

Run after training:
    python evaluate.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import shuffle
import tensorflow as tf

import config


def plot_confusion_matrix(cm):
    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Open", "Closed"],
        yticklabels=["Open", "Closed"],
        linewidths=0.5
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("DrowsyGuard — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(config.CM_PATH, dpi=150)
    plt.close()
    print(f"📊 Saved: {config.CM_PATH}")


def main():
    print("=" * 50)
    print("  DrowsyGuard — Evaluation")
    print("=" * 50)

    # Load test data
    data = np.load(config.FEATURES_PATH)
    X, y = data["X"], data["y"]
    X, y = shuffle(X, y, random_state=42)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Load model
    if not os.path.exists(config.MODEL_PATH):
        print("[ERROR] Run train.py first!")
        exit(1)

    model = tf.keras.models.load_model(config.MODEL_PATH)
    print(f"✅ Model loaded: {config.MODEL_PATH}")

    # Predict
    y_prob = model.predict(X_test).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    # Report
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Open", "Closed"]))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm)


if __name__ == "__main__":
    main()
