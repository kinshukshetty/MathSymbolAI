"""Analyse HASYv1 symbol metadata and label counts.

Produces:
  - dataset/processed/symbol_metadata.csv  (merged sym.txt + verified counts)
  - dataset/processed/dataset_analysis.json
  - evaluation/graphs/class_distribution_all.png

Run after extract_dataset.py:
    python preprocessing/analyse_dataset.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Safe on headless machines / servers.
import matplotlib.pyplot as plt
import pandas as pd

from extract_dataset import PROCESSED_DIR, PROJECT_ROOT, read_symbol_metadata

GRAPHS_DIR = PROJECT_ROOT / "evaluation" / "graphs"
VERIFIED_LABELS = PROCESSED_DIR / "verified_labels.csv"


def find_symbol_metadata() -> Path | None:
    """Locate sym.txt in the extracted archive or the supplementary download."""
    search_roots = [PROJECT_ROOT / "dataset" / "extracted", PROCESSED_DIR]
    for root in search_roots:
        candidates = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.name.lower() in {"sym.txt", "symbols.txt", "symbols.csv"}
        )
        if candidates:
            return candidates[0]
    return None


def load_symbol_table() -> pd.DataFrame:
    """Merge symbol metadata (LaTeX, name) with verified image counts."""
    if not VERIFIED_LABELS.is_file():
        raise SystemExit(
            "Missing dataset/processed/verified_labels.csv. "
            "Run `python preprocessing/extract_dataset.py` first."
        )
    labels = pd.read_csv(VERIFIED_LABELS)
    actual_counts = Counter(labels["symbol_id"].tolist())
    # The label CSVs carry exact per-symbol LaTeX strings.
    latex_from_csv = (
        labels.dropna(subset=["latex"])
        .groupby("symbol_id")["latex"]
        .agg(lambda values: next((v for v in values if str(v).strip()), ""))
        .to_dict()
    )

    sym_path = find_symbol_metadata()
    metadata = read_symbol_metadata(sym_path)
    if not metadata:
        # Offline fallback: build a minimal table using the CSV LaTeX column.
        for symbol_id, latex in latex_from_csv.items():
            metadata[int(symbol_id)] = {
                "symbol_id": int(symbol_id),
                "latex": str(latex),
                "name": "",
                "metadata_count": actual_counts.get(int(symbol_id), 0),
            }

    rows = []
    for symbol_id, info in sorted(metadata.items()):
        latex = str(latex_from_csv.get(symbol_id, info["latex"]) or info["latex"]).strip()
        rows.append({
            "symbol_id": symbol_id,
            "latex": latex,
            "name": info["name"],
            "metadata_count": info["metadata_count"],
            "actual_count": int(actual_counts.get(symbol_id, 0)),
        })
    table = pd.DataFrame(rows)
    extra_ids = sorted(set(actual_counts) - set(metadata))
    for symbol_id in extra_ids:
        table.loc[len(table)] = {
            "symbol_id": symbol_id,
            "latex": str(latex_from_csv.get(symbol_id, "")),
            "name": f"unknown_{symbol_id}",
            "metadata_count": None,
            "actual_count": int(actual_counts[symbol_id]),
        }
    return table.sort_values("actual_count", ascending=False).reset_index(drop=True)


def plot_class_distribution(table: pd.DataFrame, output_path: Path, highlight_ids: set[int] | None = None) -> None:
    """Plot the per-class sample distribution (top 100 by count)."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    top = table.head(100).copy()
    labels = top.apply(lambda r: f"{int(r['symbol_id'])}: {r['latex'] or r['name']}", axis=1)
    colors = [
        ("#2563eb" if (highlight_ids is None or int(symbol_id) in highlight_ids) else "#94a3b8")
        for symbol_id in top["symbol_id"]
    ]

    plt.figure(figsize=(14, 8))
    plt.barh(range(len(top)), top["actual_count"], color=colors, edgecolor="none")
    plt.yticks(range(len(top)), labels, fontsize=8)
    plt.gca().invert_yaxis()
    plt.xlabel("Number of verified training images")
    plt.title("HASYv1 Class Distribution (Top 100 Classes)", fontweight="bold")
    plt.grid(axis="x", alpha=0.25, linestyle="--")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    table = load_symbol_table()
    table.to_csv(PROCESSED_DIR / "symbol_metadata.csv", index=False)

    summary = {
        "total_symbol_classes": int(len(table)),
        "total_verified_images": int(table["actual_count"].sum()),
        "classes_with_images": int((table["actual_count"] > 0).sum()),
        "max_class_count": int(table["actual_count"].max()),
        "min_nonzero_class_count": int(table.loc[table["actual_count"] > 0, "actual_count"].min()),
        "median_class_count": float(table.loc[table["actual_count"] > 0, "actual_count"].median()),
        "top_15_classes": [
            {
                "symbol_id": int(row.symbol_id),
                "latex": row.latex,
                "name": row.name,
                "count": int(row.actual_count),
            }
            for row in table.head(15).itertuples(index=False)
        ],
    }
    with open(PROCESSED_DIR / "dataset_analysis.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    chart_path = GRAPHS_DIR / "class_distribution_all.png"
    plot_class_distribution(table, chart_path)
    print(f"Analysed {summary['total_symbol_classes']} classes and "
          f"{summary['total_verified_images']} verified images.")
    print(f"Saved {PROCESSED_DIR / 'symbol_metadata.csv'}")
    print(f"Saved {chart_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
