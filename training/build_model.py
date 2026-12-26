"""Custom Convolutional Neural Network for 75-class symbol recognition.

No pretrained network or external recognition API is used. The architecture is
a compact VGG-style CNN with batch normalisation, max pooling and dropout,
plus mild, identity-preserving augmentation layers that are active only during
training (RandomRotation/RandomTranslation/RandomZoom).

IMPORTANT: Horizontal/vertical flips and 90-degree rotations are deliberately
NOT used because they change the identity of mathematical symbols (< vs >,
+ vs - etc.).
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

INPUT_SIZE = 32
NUM_CLASSES = 75


def build_model(num_classes: int = NUM_CLASSES, augmentation: bool = True) -> keras.Model:
    """Create and return the uncompiled CNN.

    Args:
        num_classes: must be 75 for this project.
        augmentation: include in-model geometric augmentation layers.
    """
    if num_classes != NUM_CLASSES:
        raise ValueError(f"This project is configured for {NUM_CLASSES} classes, got {num_classes}.")

    inputs = keras.Input(shape=(INPUT_SIZE, INPUT_SIZE, 1), name="symbol_image")
    x = inputs

    if augmentation:
        # Small rotations/shifts/zoom emulate handwriting variation without
        # turning one mathematical symbol into another.
        x = layers.RandomRotation(factor=0.06, fill_value=0.0, name="small_rotation")(x)
        x = layers.RandomTranslation(height_factor=0.08, width_factor=0.08,
                                     fill_value=0.0, name="small_shift")(x)
        x = layers.RandomZoom(height_factor=0.10, width_factor=0.10,
                              fill_value=0.0, name="slight_scale")(x)

    # Block 1: low-level strokes and edges (32x32 -> 16x16)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv1_a")(x)
    x = layers.BatchNormalization(name="bn1_a")(x)
    x = layers.Activation("relu", name="relu1_a")(x)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv1_b")(x)
    x = layers.BatchNormalization(name="bn1_b")(x)
    x = layers.Activation("relu", name="relu1_b")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)
    x = layers.Dropout(0.15, name="drop1")(x)

    # Block 2: stroke combinations (16x16 -> 8x8)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv2_a")(x)
    x = layers.BatchNormalization(name="bn2_a")(x)
    x = layers.Activation("relu", name="relu2_a")(x)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv2_b")(x)
    x = layers.BatchNormalization(name="bn2_b")(x)
    x = layers.Activation("relu", name="relu2_b")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)
    x = layers.Dropout(0.25, name="drop2")(x)

    # Block 3: high-level symbol structure (8x8 -> 4x4)
    x = layers.Conv2D(128, 3, padding="same", use_bias=False, name="conv3_a")(x)
    x = layers.BatchNormalization(name="bn3_a")(x)
    x = layers.Activation("relu", name="relu3_a")(x)
    x = layers.Conv2D(128, 3, padding="same", use_bias=False, name="conv3_b")(x)
    x = layers.BatchNormalization(name="bn3_b")(x)
    x = layers.Activation("relu", name="relu3_b")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)
    x = layers.Dropout(0.30, name="drop3")(x)

    # Classification head
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, use_bias=False, name="dense_256")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu", name="relu_dense")(x)
    x = layers.Dropout(0.45, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="symbol_probabilities")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="mathsymbol_cnn")


def compile_model(model: keras.Model, learning_rate: float = 0.001) -> keras.Model:
    """Compile with Adam, categorical cross-entropy and accuracy metric."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.02),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    return model


if __name__ == "__main__":
    demo = compile_model(build_model())
    demo.summary()
