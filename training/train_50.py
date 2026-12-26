"""Train approved 50-class MathSymbolAI model.

- Uses prepared arrays in dataset/processed_50 (MNIST digits + HASYv1 symbols).
- Validation/test are NEVER used for training, augmentation, balancing, or fitting.
- Augmentation is conservative and identity-preserving (no flips, no 90-degree rotations).
- Priority classes (+,-,<,>) get higher class weight / balanced oversampling from TRAIN split only.
  Oversampling uses random on-the-fly augmented views of existing training samples;
  this does NOT create new independent training samples.

Saves:
  models/model_50.keras
  evaluation/history_50.json
  evaluation/graphs_50/accuracy_50.png
  evaluation/graphs_50/loss_50.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
BATCH = 32
EPOCHS = 30
LR = 1e-3
PRIORITY_INDICES = {10, 11, 17, 18}  # + - < >

root = Path(__file__).resolve().parents[1]
proc = root / "dataset" / "processed_50"
models = root / "models"
eval_dir = root / "evaluation"
graphs = eval_dir / "graphs_50"
models.mkdir(exist_ok=True)
graphs.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)

X_train = np.load(proc / "X_train.npy")
y_train = np.load(proc / "y_train.npy")
X_val = np.load(proc / "X_val.npy")
y_val = np.load(proc / "y_val.npy")
# DO NOT load test for training.

print("train", X_train.shape, y_train.shape)
print("val", X_val.shape, y_val.shape)
print("classes", len(np.unique(y_train)))

num_classes = 50

# Class weights from TRAIN only.
counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
weights = counts.sum() / (np.maximum(counts, 1.0) * num_classes)
# Boost priority classes modestly (still based on train-only distribution).
for i in PRIORITY_INDICES:
    weights[i] = max(weights[i], 3.0)
weights = np.clip(weights, 0.5, 6.0)
class_weight = {i: float(weights[i]) for i in range(num_classes)}
print("priority weights:", {i: class_weight[i] for i in sorted(PRIORITY_INDICES)})
print("min/max weight", min(class_weight.values()), max(class_weight.values()))

# Conservative augmentation (identity-preserving). No flips. No 90-degree rotations.
augmentation = keras.Sequential([
    layers.RandomRotation(0.035, fill_mode="constant", fill_value=0.0),
    layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
    layers.RandomZoom(0.08, 0.08, fill_mode="constant", fill_value=0.0),
], name="aug")


def make_ds(X, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.int64)))
    if training:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)
    if training:
        ds = ds.map(lambda x, yy: (augmentation(x, training=True), yy), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# Balanced oversampling for training only: sample classes roughly equally.
# Uses existing training samples and applies random augmentation on-the-fly.
# This does NOT create new independent training samples.
per_class = {i: np.where(y_train == i)[0] for i in range(num_classes)}
max_count = max(len(v) for v in per_class.values())
target_per_class = min(max_count, 1200)
rng = np.random.default_rng(SEED)
balanced_idx = []
for i in range(num_classes):
    idxs = per_class[i]
    if len(idxs) == 0:
        continue
    n = target_per_class
    reps = rng.choice(idxs, size=n, replace=(len(idxs) < n))
    balanced_idx.append(reps)
balanced_idx = np.concatenate(balanced_idx)
rng.shuffle(balanced_idx)
X_train_bal = X_train[balanced_idx]
y_train_bal = y_train[balanced_idx]
print("balanced train", X_train_bal.shape, "from", X_train.shape)
print("balanced counts (priority):", {i: int(np.sum(y_train_bal == i)) for i in sorted(PRIORITY_INDICES)})

train_ds = make_ds(X_train_bal, y_train_bal, training=True)
val_ds = make_ds(X_val, y_val, training=False)


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    return x


inputs = keras.Input(shape=(32, 32, 1))
x = conv_block(inputs, 32)
x = layers.Dropout(0.25)(x)
x = conv_block(x, 64)
x = layers.Dropout(0.25)(x)
x = conv_block(x, 128)
x = layers.Dropout(0.30)(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, use_bias=False)(x)
x = layers.BatchNormalization()(x)
x = layers.ReLU()(x)
x = layers.Dropout(0.40)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs, name="mathsymbol_50")
model.compile(
    optimizer=keras.optimizers.Adam(LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

callbacks = [
    keras.callbacks.ModelCheckpoint(str(models / "model_50.keras"), monitor="val_accuracy", save_best_only=True, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    keras.callbacks.CSVLogger(str(eval_dir / "training_log_50.csv")),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight,  # from train only
    callbacks=callbacks,
    verbose=2,
)

hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
(eval_dir / "history_50.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")

plt.figure(figsize=(7, 4))
plt.plot(hist["accuracy"], label="train acc")
plt.plot(hist["val_accuracy"], label="val acc")
plt.legend(); plt.title("Accuracy (50-class)"); plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.tight_layout(); plt.savefig(graphs / "accuracy_50.png", dpi=150); plt.close()

plt.figure(figsize=(7, 4))
plt.plot(hist["loss"], label="train loss")
plt.plot(hist["val_loss"], label="val loss")
plt.legend(); plt.title("Loss (50-class)"); plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.tight_layout(); plt.savefig(graphs / "loss_50.png", dpi=150); plt.close()

val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"VAL_ACC={val_acc:.4f} VAL_LOSS={val_loss:.4f}")
print("SAVED model_50.keras")
