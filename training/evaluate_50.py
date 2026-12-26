"""Evaluate trained 50-class model on the independent test split ONLY.

Outputs:
  evaluation/metrics_50.json
  evaluation/classification_report_50.txt
  evaluation/confusion_matrix_50.png
  evaluation/confusion_matrix_50_normalized.png
  evaluation/priority_symbols_50.csv
  evaluation/per_class_50.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

root = Path(__file__).resolve().parents[1]
proc = root / "dataset" / "processed_50"
models = root / "models"
eval_dir = root / "evaluation"
eval_dir.mkdir(exist_ok=True)

mapping = json.loads((models / "class_mapping_50.json").read_text(encoding="utf-8"))
classes = mapping["classes"]
labels = [c["symbol"] for c in classes]

X_test = np.load(proc / "X_test.npy")
y_test = np.load(proc / "y_test.npy")
print("test", X_test.shape, y_test.shape)

model = tf.keras.models.load_model(models / "model_50.keras")
probs = model.predict(X_test, batch_size=64, verbose=1)
y_pred = np.argmax(probs, axis=1)

acc = float(accuracy_score(y_test, y_pred))
prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)

cm = confusion_matrix(y_test, y_pred, labels=list(range(50)))
cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

rows = []
for i in range(50):
    support = int(cm[i].sum())
    correct = int(cm[i, i])
    p, r, f1, _ = precision_recall_fscore_support(y_test == i, y_pred == i, average="binary", zero_division=0)
    row = cm[i].copy()
    row[i] = 0
    wrong_idx = np.argsort(row)[::-1][:3]
    wrong = []
    for j in wrong_idx:
        if row[j] > 0:
            wrong.append({"pred_index": int(j), "pred_symbol": classes[j]["symbol"], "pred_name": classes[j]["name"], "count": int(row[j])})
    rows.append({
        "index": i,
        "symbol": classes[i]["symbol"],
        "name": classes[i]["name"],
        "latex": classes[i]["latex"],
        "source": classes[i]["source"],
        "category": classes[i]["category"],
        "support": support,
        "correct": correct,
        "accuracy": float(correct / support) if support else None,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "most_frequent_wrong": wrong,
    })

with open(eval_dir / "per_class_50.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["index", "symbol", "name", "latex", "source", "category", "support", "correct", "accuracy", "precision", "recall", "f1", "most_frequent_wrong"])
    w.writeheader()
    for r in rows:
        rr = r.copy()
        rr["most_frequent_wrong"] = json.dumps(r["most_frequent_wrong"], ensure_ascii=False)
        w.writerow(rr)

priority = [10, 11, 17, 18]
priority_rows = [rows[i] for i in priority]
with open(eval_dir / "priority_symbols_50.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["index", "symbol", "name", "latex", "support", "correct", "accuracy", "precision", "recall", "f1", "most_frequent_wrong"])
    w.writeheader()
    for r in priority_rows:
        rr = {k: r[k] for k in w.fieldnames}
        rr["most_frequent_wrong"] = json.dumps(r["most_frequent_wrong"], ensure_ascii=False)
        w.writerow(rr)


def group_metrics(indices):
    mask = np.isin(y_test, indices)
    yt = y_test[mask]
    yp = y_pred[mask]
    if len(yt) == 0:
        return None
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    return {
        "samples": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "weighted_precision": float(pw),
        "weighted_recall": float(rw),
        "weighted_f1": float(fw),
    }


digit_idx = list(range(10))
math_idx = list(range(10, 50))

report = classification_report(y_test, y_pred, target_names=[f"{c['index']}:{c['symbol']}" for c in classes], digits=4, zero_division=0)
(eval_dir / "classification_report_50.txt").write_text(report, encoding="utf-8")

fig, ax = plt.subplots(figsize=(16, 14))
im = ax.imshow(cm, cmap="Blues")
ax.set_title("Confusion Matrix (50-class, counts)")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_xticks(range(50)); ax.set_yticks(range(50))
ax.set_xticklabels(labels, rotation=90, fontsize=6)
ax.set_yticklabels(labels, fontsize=6)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout(); plt.savefig(eval_dir / "confusion_matrix_50.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(16, 14))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_title("Confusion Matrix (50-class, normalized)")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_xticks(range(50)); ax.set_yticks(range(50))
ax.set_xticklabels(labels, rotation=90, fontsize=6)
ax.set_yticklabels(labels, fontsize=6)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout(); plt.savefig(eval_dir / "confusion_matrix_50_normalized.png", dpi=160); plt.close()

metrics = {
    "model": "models/model_50.keras",
    "mapping": "models/class_mapping_50.json",
    "test_samples": int(len(y_test)),
    "overall_accuracy": acc,
    "macro_precision": float(prec_macro),
    "macro_recall": float(rec_macro),
    "macro_f1": float(f1_macro),
    "weighted_precision": float(prec_w),
    "weighted_recall": float(rec_w),
    "weighted_f1": float(f1_w),
    "digit_metrics": group_metrics(digit_idx),
    "math_symbol_metrics": group_metrics(math_idx),
    "priority_indices": priority,
    "priority_symbols": priority_rows,
    "per_class": rows,
    "notes": [
        "Evaluated on independent test split only.",
        "No test/validation samples were used for training, augmentation, class balancing, or model fitting.",
        "Augmentation during training used random on-the-fly views of existing training samples only; this does not create new independent training samples.",
    ],
}
(eval_dir / "metrics_50.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

print(json.dumps({"overall_accuracy": acc, "macro_f1": f1_macro, "weighted_f1": f1_w, "digits": metrics["digit_metrics"], "math": metrics["math_symbol_metrics"]}, indent=2))
print("PRIORITY")
for r in priority_rows:
    print(r["symbol"], "acc", r["accuracy"], "prec", r["precision"], "rec", r["recall"], "f1", r["f1"], "support", r["support"], "wrong", r["most_frequent_wrong"])
