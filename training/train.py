"""Train the custom 75-class CNN on preprocessed HASYv1 data.

Features:
  * Group-aware train/validation/test splitting to avoid writer leakage.
  * Class weighting to reduce the effect of class imbalance.
  * Identity-preserving augmentation (inside build_model.py).
  * Early stopping, best-model checkpointing and learning-rate reduction.
  * Training history + accuracy/loss graphs saved in evaluation/.

Run after preprocessing/preprocess.py:
    python training/train.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from tensorflow import keras

from build_model import NUM_CLASSES, build_model, compile_model
from plots import plot_training_history, save_history_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
GRAPHS_DIR = EVALUATION_DIR / "graphs"


def create_grouped_splits(y: np.ndarray, groups: np.ndarray, random_state: int = 42):
    """Return disjoint (train, val, test) index arrays using group IDs.

    StratifiedGroupKFold keeps every group (explicit user_id when available,
    otherwise a deterministic consecutive-image block) entirely inside one
    split while roughly preserving the class distribution. If there are too
    few distinct groups, we fall back to a stratified random split and warn.
    """
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 10:
        outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=random_state)
        train_val_idx, test_idx = next(outer.split(np.zeros(len(y)), y, groups))
        inner = StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=random_state + 1)
        train_rel, val_rel = next(
            inner.split(np.zeros(len(train_val_idx)), y[train_val_idx], groups[train_val_idx])
        )
        train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]
        strategy = "StratifiedGroupKFold (writer-group disjoint)"
    else:
        print("WARNING: Not enough distinct user groups; using stratified random split.")
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
        train_val_idx, test_idx = next(splitter.split(np.zeros(len(y)), y))
        splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=random_state)
        train_rel, val_rel = next(splitter2.split(np.zeros(len(train_val_idx)), y[train_val_idx]))
        train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]
        strategy = "StratifiedShuffleSplit (fallback)"

    # Verify there is no group overlap between splits.
    overlap_tv = set(groups[train_idx]) & set(groups[val_idx])
    overlap_tt = set(groups[train_idx]) & set(groups[test_idx])
    overlap_vt = set(groups[val_idx]) & set(groups[test_idx])
    print(f"Split strategy: {strategy}")
    print(f"  train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(f"  group overlaps: train/val={len(overlap_tv)}, "
          f"train/test={len(overlap_tt)}, val/test={len(overlap_vt)}")
    return train_idx, val_idx, test_idx, strategy


def compute_class_weights(y_train: np.ndarray, num_classes: int = NUM_CLASSES) -> dict[int, float]:
    """Inverse-frequency weights, capped to avoid extreme outlier classes."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    weights = len(y_train) / (num_classes * np.maximum(counts, 1.0))
    weights = np.clip(weights, 0.25, 5.0)
    weights /= weights.mean()
    return {index: float(weight) for index, weight in enumerate(weights)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MathSymbol AI CNN.")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum number of epochs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    keras.utils.set_random_seed(args.seed)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X = np.load(PROCESSED_DIR / "X_source.npy")
    y = np.load(PROCESSED_DIR / "y_source.npy")
    groups = np.load(PROCESSED_DIR / "groups_source.npy", allow_pickle=True)
    with open(MODELS_DIR / "class_mapping.json", "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    if mapping["num_classes"] != NUM_CLASSES:
        raise SystemExit("class_mapping.json does not declare exactly 75 classes.")

    print(f"Loaded X={X.shape}, y={y.shape}, groups={len(np.unique(groups))}")
    train_idx, val_idx, test_idx, strategy = create_grouped_splits(y, groups, args.seed)
    np.savez_compressed(
        PROCESSED_DIR / "split_indices.npz",
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
    )

    y_train_cat = keras.utils.to_categorical(y[train_idx], num_classes=NUM_CLASSES)
    y_val_cat = keras.utils.to_categorical(y[val_idx], num_classes=NUM_CLASSES)
    class_weights = compute_class_weights(y[train_idx])

    model = compile_model(build_model(num_classes=NUM_CLASSES), learning_rate=args.learning_rate)
    model.summary()
    print(f"Class weight range: {min(class_weights.values()):.2f} .. {max(class_weights.values()):.2f}")

    checkpoint_path = MODELS_DIR / "best_model.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=8,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path), monitor="val_accuracy", mode="max",
            save_best_only=True, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1,
        ),
    ]

    history = model.fit(
        X[train_idx], y_train_cat,
        validation_data=(X[val_idx], y_val_cat),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # The callback writes the best epoch; ensure a model always exists.
    if not checkpoint_path.is_file():
        model.save(str(checkpoint_path))

    save_history_json(history, EVALUATION_DIR / "history.json")
    plot_training_history(history, GRAPHS_DIR)
    split_info = {
        "strategy": strategy,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "unique_groups": int(len(np.unique(groups))),
        "epochs_run": len(history.history["accuracy"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "best_val_loss": float(min(history.history["val_loss"])),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
    }
    with open(EVALUATION_DIR / "split_info.json", "w", encoding="utf-8") as handle:
        json.dump(split_info, handle, indent=2)

    print(f"\nTraining finished. Best validation accuracy: {split_info['best_val_accuracy']:.4f}")
    print(f"Best model saved to: {checkpoint_path}")
    print("Next step: python training/evaluate.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
