"""Read-only regression/safety check for conservative 8-vs-delta correction.

Uses existing real canvas captures (intended=8) and existing processed test data
(genuine delta / digit 8) as real evidence. Does NOT modify datasets, model,
mapping, preprocessing, or evaluation artifacts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from predictor import SymbolPredictor  # noqa: E402


def load_real_canvas_8_captures():
    cap_root = ROOT / "evaluation" / "debug_captures"
    caps = []
    for d in sorted(cap_root.glob("*_canvas")):
        meta_path = d / "meta.json"
        bin_path = d / "original_input.bin"
        if not meta_path.exists() or not bin_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if str(meta.get("intended_label", "")).strip() != "8":
            continue
        caps.append((d, meta))
    return caps


def main() -> int:
    predictor = SymbolPredictor.load()
    caps = load_real_canvas_8_captures()

    print("=== REAL CANVAS CAPTURES (intended=8) end-to-end ===")
    corrected = 0
    missed = 0
    for d, meta in caps:
        result = predictor.predict_bytes((d / "original_input.bin").read_bytes())
        shown = result["prediction"]["symbol"]
        orig = result["original_prediction"]["symbol"]
        corr = result.get("correction", {})
        is_corrected = bool(corr.get("applied"))
        is_missed = (str(meta.get("intended_label")) == "8" and shown != "8")
        if is_corrected:
            corrected += 1
        if is_missed:
            missed += 1
        row = {
            "capture": d.name,
            "intended": meta.get("intended_label"),
            "original_top1": orig,
            "original_top1_conf": result["original_prediction"]["confidence"],
            "shown_top1": shown,
            "shown_top1_conf": result["prediction"]["confidence"],
            "corrected": is_corrected,
            "reason": corr.get("reason"),
            "features": corr.get("features"),
            "original_top3": [(a["symbol"], a["confidence"]) for a in result["original_alternatives"]],
        }
        print(json.dumps(row, ensure_ascii=False))

    print(f"REAL_CANVAS_8_SUMMARY total={len(caps)} corrected_to_8={corrected} missed_8={missed}")

    # Genuine delta examples from existing processed test split (real preprocessed tensors).
    data_dir = ROOT / "dataset" / "processed_50"
    X = np.load(data_dir / "X_test.npy")
    y = np.load(data_dir / "y_test.npy")
    model = predictor.model

    delta_total = int((y == 34).sum())
    delta_pred_as_delta = 0
    false_corrections_delta = 0
    for idx in np.where(y == 34)[0]:
        pre = X[idx]
        probs = model.predict(pre[np.newaxis, ...], verbose=0)[0]
        probs = probs / probs.sum()
        top = [int(i) for i in np.argsort(probs)[::-1][:3]]
        corr = predictor._maybe_correct_8_vs_delta(pre, probs, top)
        if top[0] == 34:
            delta_pred_as_delta += 1
            if corr.get("applied"):
                false_corrections_delta += 1
                print("FALSE_CORRECTION_GENUINE_DELTA", json.dumps({"idx": int(idx), "top3": top, "corr": corr}, ensure_ascii=False))

    # Safety: any non-delta test sample predicted as delta that would be corrected.
    non_delta_pred_as_delta = 0
    false_corrections_non_delta = 0
    for idx in range(len(y)):
        if int(y[idx]) == 34:
            continue
        pre = X[idx]
        probs = model.predict(pre[np.newaxis, ...], verbose=0)[0]
        probs = probs / probs.sum()
        top = [int(i) for i in np.argsort(probs)[::-1][:3]]
        if top[0] == 34:
            non_delta_pred_as_delta += 1
            corr = predictor._maybe_correct_8_vs_delta(pre, probs, top)
            if corr.get("applied"):
                false_corrections_non_delta += 1
                print("FALSE_CORRECTION_NON_DELTA_PRED_DELTA", json.dumps({"idx": int(idx), "true": int(y[idx]), "top3": top, "corr": corr}, ensure_ascii=False))

    # Missed 8s in MNIST 8 test split (if any predicted as delta but not corrected)
    eight_total = int((y == 8).sum())
    eight_pred_as_delta = 0
    eight_corrected = 0
    eight_missed = 0
    for idx in np.where(y == 8)[0]:
        pre = X[idx]
        probs = model.predict(pre[np.newaxis, ...], verbose=0)[0]
        probs = probs / probs.sum()
        top = [int(i) for i in np.argsort(probs)[::-1][:3]]
        if top[0] == 34:
            eight_pred_as_delta += 1
            corr = predictor._maybe_correct_8_vs_delta(pre, probs, top)
            if corr.get("applied"):
                eight_corrected += 1
            else:
                eight_missed += 1

    print(
        "GENUINE_DELTA_TEST_SUMMARY "
        f"total={delta_total} predicted_as_delta={delta_pred_as_delta} false_corrections={false_corrections_delta}"
    )
    print(
        "NON_DELTA_PREDICTED_AS_DELTA_SUMMARY "
        f"total={non_delta_pred_as_delta} false_corrections={false_corrections_non_delta}"
    )
    print(
        "MNIST8_TEST_SUMMARY "
        f"total={eight_total} predicted_as_delta={eight_pred_as_delta} corrected={eight_corrected} missed_8={eight_missed}"
    )

    # Safety assertion for this conservative guard.
    if false_corrections_delta != 0 or false_corrections_non_delta != 0:
        print("RESULT=FAIL (false corrections detected)")
        return 1
    print("RESULT=PASS (no false corrections detected on tested real data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
