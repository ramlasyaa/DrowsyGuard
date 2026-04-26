"""
prepare_data.py
---------------
Reads eye images from data/open/ and data/closed/ folders,
resizes them to (64x64), converts to grayscale, and saves as .npz

Run this FIRST before training:
    python prepare_data.py
"""

import os
import numpy as np
import cv2
from tqdm import tqdm
import config


def load_images_from_folder(folder, label):
    """
    Load all images from a folder, resize and normalize them.

    Args:
        folder : path to image folder (e.g., 'data/open')
        label  : 0 for OPEN, 1 for CLOSED

    Returns:
        images : list of numpy arrays (64, 64, 1)
        labels : list of integers
    """
    images = []
    labels = []

    supported = (".jpg", ".jpeg", ".png", ".bmp")
    files = [f for f in os.listdir(folder) if f.lower().endswith(supported)]

    print(f"\n📂 Loading from: {folder}  ({len(files)} files)")

    for filename in tqdm(files):
        path = os.path.join(folder, filename)

        # Load as grayscale
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # Resize to target size
        img = cv2.resize(img, config.IMG_SIZE)

        # Normalize pixel values to [0, 1]
        img = img / 255.0

        # Add channel dimension: (64, 64) → (64, 64, 1)
        img = np.expand_dims(img, axis=-1)

        images.append(img)
        labels.append(label)

    return images, labels


def main():
    print("=" * 50)
    print("  DrowsyGuard — Data Preparation")
    print("=" * 50)

    open_imgs,   open_labels   = load_images_from_folder(
        config.OPEN_EYE_DIR,   label=config.LABEL_OPEN
    )
    closed_imgs, closed_labels = load_images_from_folder(
        config.CLOSED_EYE_DIR, label=config.LABEL_CLOSED
    )

    all_images = open_imgs   + closed_imgs
    all_labels = open_labels + closed_labels

    X = np.array(all_images)
    y = np.array(all_labels)

    print(f"\n✅ Dataset ready!")
    print(f"   Total samples : {len(X)}")
    print(f"   Open eyes     : {np.sum(y == 0)}")
    print(f"   Closed eyes   : {np.sum(y == 1)}")
    print(f"   Image shape   : {X[0].shape}")

    os.makedirs("data", exist_ok=True)
    np.savez(config.FEATURES_PATH, X=X, y=y)
    print(f"\n💾 Saved to: {config.FEATURES_PATH}")


if __name__ == "__main__":
    main()
