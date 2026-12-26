"""Evaluate the saved CNN on the held-out HASYv1 test split.

Generates:
  - evaluation/confusion_matrix.png
  - evaluation/confusion_matrix_normalized.png
  - evaluation/classification_report.txt
  - evaluation/metrics.json

Run after training/train.py:
    python training/evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras

from plots import plot_confusion_matrices

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"


def main() -> None:
    model_path = MODELS_DIR / "best_model.keras"
    if not model_path.is_file():
        raise SystemExit(f"Trained model not found: {model_path}. Run training/train.py first.")

    X = np.load(PROCESSED_DIR / "X_source.npy")
    y = np.load(PROCESSED_DIR / "y_source.npy")
    splits = np.load(PROCESSED_DIR / "split_indices.npz")
    test_idx = splits["test_idx"]
    with open(MODELS_DIR / "class_mapping.json", "r", encoding="utf-8") as handle:
        mapping = json.load(handle)

    display_labels = [f"{i}:{c['symbol'] or c['latex']}" for i, c in enumerate(mapping["classes"])]
    model = keras.models.load_model(str(model_path))
    probabilities = model.predict(X[test_idx], batch_size=128, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = y[test_idx]

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    report_text = classification_report(
        y_true, y_pred, labels=list(range(75)), target_names=display_labels,
        zero_division=0, digits=4,
    )
    header = (
        "MathSymbol AI - HASYv1 (75 selected mathematical symbol classes)\n"
        f"Held-out test samples: {len(y_true)}\n"
        f"Final test accuracy: {accuracy * 100:.2f}%\n\n"
    )
    (EVALUATION_DIR / "classification_report.txt").write_text(
        header + report_text, encoding="utf-8"
    )

    cm = plot_confusion_matrices(y_true, y_pred, display_labels, EVALUATION_DIR)

    # Find the most frequently confused class pairs for error analysis.
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)
    confused_pairs = []
    for flat_index in np.argsort(off_diagonal.ravel())[::-1][:10]:
        true_id, pred_id = divmod(int(flat_index), 75)
        count = int(off_diagonal[true_id, pred_id])
        if count == 0:
            break
        confused_pairs.append({
            "true_symbol": mapping["classes"][true_id]["symbol"],
            "predicted_symbol": mapping["classes"][pred_id]["symbol"],
            "true_index": true_id,
            "predicted_index": pred_id,
            "count": count,
        })

    metrics = {
        "test_samples": int(len(y_true)),
        "final_test_accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "most_confused_pairs": confused_pairs,
        "model_file": str(model_path.relative_to(PROJECT_ROOT)),
    }
    with open(EVALUATION_DIR / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)

    print("\n=== Final Evaluation ===")
    print(f"Test samples          : {len(y_true)}")
    print(f"Final test accuracy   : {accuracy * 100:.2f}%")
    print(f"Macro precision       : {macro_precision:.4f}")
    print(f"Macro recall          : {macro_recall:.4f}")
    print(f"Macro F1-score        : {macro_f1:.4f}")
    print(f"Weighted F1-score     : {weighted_f1:.4f}")
    print(f"Saved {EVALUATION_DIR / 'classification_report.txt'}")
    print(f"Saved {EVALUATION_DIR / 'confusion_matrix.png'}")
    print(f"Saved {EVALUATION_DIR / 'metrics.json'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
