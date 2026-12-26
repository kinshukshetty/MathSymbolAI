"""Evaluation and training visualisations.

Generates:
  - evaluation/graphs/training_accuracy.png
  - evaluation/graphs/validation_accuracy.png
  - evaluation/graphs/training_loss.png
  - evaluation/graphs/validation_loss.png
  - evaluation/graphs/accuracy_combined.png
  - evaluation/graphs/loss_combined.png
  - evaluation/confusion_matrix.png
  - evaluation/confusion_matrix_normalized.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
GRAPHS_DIR = EVALUATION_DIR / "graphs"


def _save_line(values: list[float], title: str, ylabel: str, color: str, path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, len(values) + 1), values, color=color, linewidth=2)
    plt.title(title, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_training_history(history: dict | object, output_dir: Path = GRAPHS_DIR) -> None:
    """Save individual train/validation graphs and combined comparison graphs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = history.history if hasattr(history, "history") else history
    acc = [float(v) for v in data.get("accuracy", [])]
    val_acc = [float(v) for v in data.get("val_accuracy", [])]
    loss = [float(v) for v in data.get("loss", [])]
    val_loss = [float(v) for v in data.get("val_loss", [])]

    if acc:
        _save_line(acc, "Training Accuracy", "Accuracy", "#2563eb",
                   output_dir / "training_accuracy.png")
    if val_acc:
        _save_line(val_acc, "Validation Accuracy", "Accuracy", "#7c3aed",
                   output_dir / "validation_accuracy.png")
    if loss:
        _save_line(loss, "Training Loss", "Categorical cross-entropy", "#059669",
                   output_dir / "training_loss.png")
    if val_loss:
        _save_line(val_loss, "Validation Loss", "Categorical cross-entropy", "#dc2626",
                   output_dir / "validation_loss.png")

    epochs = range(1, max(len(acc), len(val_acc)) + 1)
    if acc and val_acc:
        plt.figure(figsize=(9, 5))
        plt.plot(epochs[:len(acc)], acc, label="Training accuracy", color="#2563eb", linewidth=2)
        plt.plot(epochs[:len(val_acc)], val_acc, label="Validation accuracy", color="#7c3aed", linewidth=2)
        plt.title("Model Accuracy: Training vs Validation", fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(alpha=0.3, linestyle="--")
        plt.tight_layout()
        plt.savefig(output_dir / "accuracy_combined.png", dpi=150)
        plt.close()

    if loss and val_loss:
        plt.figure(figsize=(9, 5))
        plt.plot(epochs[:len(loss)], loss, label="Training loss", color="#059669", linewidth=2)
        plt.plot(epochs[:len(val_loss)], val_loss, label="Validation loss", color="#dc2626", linewidth=2)
        plt.title("Model Loss: Training vs Validation", fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(alpha=0.3, linestyle="--")
        plt.tight_layout()
        plt.savefig(output_dir / "loss_combined.png", dpi=150)
        plt.close()


def plot_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_labels: list[str],
    output_dir: Path = EVALUATION_DIR,
) -> np.ndarray:
    """Save raw-count and row-normalised confusion matrices; return the raw matrix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_labels))))

    for normalised, filename, title in (
        (False, "confusion_matrix.png", "Confusion Matrix (Test Set)"),
        (True, "confusion_matrix_normalized.png", "Normalised Confusion Matrix (Test Set)"),
    ):
        values = cm.astype(float)
        if normalised:
            row_sums = values.sum(axis=1, keepdims=True)
            values = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums != 0)
        fmt = ".2f" if normalised else "d"
        plt.figure(figsize=(18, 15))
        sns.heatmap(
            values,
            cmap="Blues",
            xticklabels=class_labels,
            yticklabels=class_labels,
            fmt=fmt,
            linewidths=0,
            annot=False,
            cbar_kws={"label": "Recall" if normalised else "Number of images"},
        )
        plt.title(title, fontsize=15, fontweight="bold", pad=12)
        plt.xlabel("Predicted class", fontsize=11)
        plt.ylabel("True class", fontsize=11)
        plt.xticks(rotation=90, fontsize=7)
        plt.yticks(rotation=0, fontsize=7)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=130)
        plt.close()
    return cm


def save_history_json(history: dict | object, path: Path) -> None:
    """Persist raw training metrics for later inspection."""
    data = history.history if hasattr(history, "history") else history
    converted = {key: [float(v) for v in values] for key, values in data.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(converted, handle, indent=2)
