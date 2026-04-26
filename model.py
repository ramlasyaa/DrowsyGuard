"""
model.py
--------
Defines a small CNN to classify eye images as OPEN or CLOSED.

Why CNN for this?
- Eyes have clear visual features: open eyes show the iris,
  closed eyes are just skin/eyelashes.
- A CNN learns these patterns automatically from pixel data.

Input  : (64, 64, 1) grayscale eye crop
Output : probability of eye being CLOSED (sigmoid)
"""

from tensorflow.keras import layers, models
import config


def build_eye_model():
    """
    Build a compact CNN for eye state classification.
    Kept simple on purpose — this task doesn't need a huge model.
    """

    model = models.Sequential(name="DrowsyGuard_EyeCNN")

    # --- Block 1: Detect basic edges and shapes ---
    model.add(layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu",
        input_shape=(config.IMG_SIZE[0], config.IMG_SIZE[1], 1)
    ))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # --- Block 2: Detect higher-level eye features ---
    model.add(layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        activation="relu"
    ))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # --- Block 3: Even higher-level patterns ---
    model.add(layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        activation="relu"
    ))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # --- Flatten and classify ---
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(1, activation="sigmoid"))
    # sigmoid → output between 0 (OPEN) and 1 (CLOSED)

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_eye_model()
    model.summary()
