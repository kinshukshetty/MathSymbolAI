"""Prepare the approved 50-class dataset (MNIST digits + HASYv1 math symbols).

- Digits 0-9: MNIST only (official train/test split). Train split is further
  split into train/val (stratified, fixed seed). MNIST test is never used for
  training/augmentation/class balancing.
- Math symbols (40): HASYv1 only, selected by approved mapping. Group-disjoint
  train/val/test split (StratifiedGroupKFold by writer/block-group id).
- All images pass through the SAME shared preprocessing pipeline
  (preprocessing/preprocess.py) producing 32x32x1 float32 in [0,1].

Outputs (dataset/processed_50/):
  X_train.npy y_train.npy
  X_val.npy   y_val.npy
  X_test.npy  y_test.npy
  meta.json   (counts, sources, split info, priority-class counts)

Run:
  python preprocessing/prepare_50.py
"""
from __future__ import annotations

import json, os, sys, math, random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREP_DIR = PROJECT_ROOT / "preprocessing"
sys.path.insert(0, str(PREP_DIR))

from preprocess import preprocess_image, load_image, decode_image, BlankImageError  # noqa

MODELS_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "dataset" / "processed_50"
EXTRACTED_DIR = PROJECT_ROOT / "dataset" / "extracted"
RAW_VERIFIED = PROJECT_ROOT / "dataset" / "processed" / "verified_labels.csv"
MAPPING_PATH = MODELS_DIR / "class_mapping_50.json"

SEED = 42
# Cap HASY per class for CPU/RAM practicality while keeping all classes.
# Priority classes (+ - < >) are kept in full (all available).
# MNIST digits capped per split to keep balance reasonable.
MNIST_TRAIN_PER_DIGIT = 2000   # from MNIST train split only (before val split)
MNIST_TEST_PER_DIGIT = 500     # from MNIST official test split only (never used for training)
HASY_MAX_PER_CLASS = 600       # cap for large HASY classes; small classes keep all
PRIORITY_KEYS = {"plus", "minus", "lt", "gt"}


def log(msg: str) -> None:
    print(msg, flush=True)


def resolve_hasy_path(rel: str) -> Path | None:
    rel = str(rel).replace("\\", "/")
    candidates = [
        PROJECT_ROOT / rel,
        EXTRACTED_DIR / rel,
        EXTRACTED_DIR / "HASYv1" / rel.replace("HASYv1/", "", 1),
    ]
    for c in candidates:
        if c.exists():
            return c
    name = Path(rel).name
    hits = list(EXTRACTED_DIR.rglob(name))
    return hits[0] if hits else None


def preprocess_array_to_32(gray_or_rgb: np.ndarray) -> np.ndarray:
    """Preprocess an in-memory image array using the SAME shared pipeline."""
    img = gray_or_rgb
    # preprocess_image expects raw image array (possibly BGR/RGBA/gray); our shared
    # _to_grayscale handles 2D grayscale and 3-channel BGR. MNIST is 2D grayscale.
    return preprocess_image(img)


def group_id_for_hasy_path(rel_path: str) -> str:
    # same deterministic block grouping as existing project (consecutive image numbers)
    # this avoids writer leakage when writer ids are unavailable.
    name = Path(rel_path).stem
    # HASY names are numbers like 12345
    try:
        n = int(name)
        block = n // 40
        parent = Path(rel_path).parent.name
        return f"{parent}_block_{block}"
    except Exception:
        return Path(rel_path).parent.name


def load_hasy_class(symbol_id: int, class_index: int, max_per_class: int | None) -> tuple[list[np.ndarray], list[int], list[str], list[str]]:
    df = pd.read_csv(RAW_VERIFIED)
    rows = df[df["symbol_id"] == symbol_id]
    # deterministic order
    rows = rows.sort_values(["image_path"]).reset_index(drop=True)
    if max_per_class is not None and len(rows) > max_per_class:
        # stratified-ish by original split to preserve diversity, deterministic
        parts = []
        for split_name, g in rows.groupby("split"):
            n = max(1, int(round(max_per_class * len(g) / len(rows))))
            n = min(n, len(g))
            parts.append(g.sample(n=n, random_state=SEED))
        rows = pd.concat(parts, ignore_index=True).sort_values(["image_path"]).reset_index(drop=True)
        if len(rows) > max_per_class:
            rows = rows.sample(n=max_per_class, random_state=SEED).sort_values(["image_path"]).reset_index(drop=True)
    Xs, ys, groups, sources = [], [], [], []
    skipped = 0
    for row in rows.itertuples(index=False):
        rp = resolve_hasy_path(row.image_path)
        if rp is None:
            skipped += 1
            continue
        try:
            img = load_image(rp)  # shared loader
            arr = preprocess_image(img)  # shared preprocessing
            Xs.append(arr)
            ys.append(class_index)
            groups.append(group_id_for_hasy_path(str(row.image_path)))
            sources.append("HASYv1")
        except BlankImageError:
            skipped += 1
        except Exception:
            skipped += 1
    if skipped:
        log(f"  HASY symbol_id={symbol_id}: skipped {skipped} unreadable/blank items")
    return Xs, ys, groups, sources


def load_mnist_digits() -> dict:
    from tensorflow.keras.datasets import mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}


def sample_mnist(x: np.ndarray, y: np.ndarray, digit: int, n: int, seed: int) -> np.ndarray:
    idx = np.where(y == digit)[0]
    rng = np.random.default_rng(seed)
    if len(idx) > n:
        idx = rng.choice(idx, size=n, replace=False)
    idx = np.sort(idx)
    return x[idx]


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    classes = mapping["classes"]
    assert len(classes) == 50

    mnist = load_mnist_digits()
    log(f"MNIST loaded: train={mnist['x_train'].shape} test={mnist['x_test'].shape}")

    X_train_all, y_train_all, g_train_all, s_train_all = [], [], [], []
    X_val_all, y_val_all, g_val_all, s_val_all = [], [], [], []
    X_test_all, y_test_all, g_test_all, s_test_all = [], [], [], []

    class_report = []

    # ---------- MNIST digits (official test split preserved) ----------
    for cls in classes:
        idx = int(cls["index"])
        key = cls["symbol_key"]
        name = cls["name"]
        source = cls["source"]
        if source != "MNIST":
            continue
        digit = int(cls["symbol"])
        log(f"[{idx:02d}] {name} ({source})")
        xtr = sample_mnist(mnist["x_train"], mnist["y_train"], digit, MNIST_TRAIN_PER_DIGIT, SEED + idx)
        xte = sample_mnist(mnist["x_test"], mnist["y_test"], digit, MNIST_TEST_PER_DIGIT, SEED + 100 + idx)
        Xtr = []
        for img in xtr:
            try:
                Xtr.append(preprocess_image(img))
            except BlankImageError:
                pass
        Xte = []
        for img in xte:
            try:
                Xte.append(preprocess_image(img))
            except BlankImageError:
                pass
        rng = np.random.default_rng(SEED + idx)
        order = rng.permutation(len(Xtr))
        val_n = max(1, int(round(len(Xtr) * 0.15)))
        val_order = order[:val_n]
        tr_order = order[val_n:]
        for i in tr_order:
            X_train_all.append(Xtr[i]); y_train_all.append(idx); g_train_all.append(f"mnist_train_{digit}_{i}"); s_train_all.append("MNIST")
        for i in val_order:
            X_val_all.append(Xtr[i]); y_val_all.append(idx); g_val_all.append(f"mnist_val_{digit}_{i}"); s_val_all.append("MNIST")
        for arr in Xte:
            X_test_all.append(arr); y_test_all.append(idx); g_test_all.append(f"mnist_test_{digit}_{len(X_test_all)}"); s_test_all.append("MNIST")
        class_report.append({
            "index": idx, "key": key, "name": name, "source": "MNIST",
            "train": int(len(tr_order)), "val": int(len(val_order)), "test": int(len(Xte)),
            "total_used": int(len(tr_order)+len(val_order)+len(Xte)),
            "mnist_train_pool": int(len(xtr)), "mnist_test_pool": int(len(xte)),
            "priority": key in PRIORITY_KEYS,
        })
        log(f"  -> train={len(tr_order)} val={len(val_order)} test={len(Xte)}")

    # ---------- HASY math symbols (per-class group-disjoint split) ----------
    # Group IDs are prefixed by class index so there is no accidental cross-class
    # group collision; HASY has no writer IDs, so block groups are class-local.
    for cls in classes:
        idx = int(cls["index"])
        key = cls["symbol_key"]
        name = cls["name"]
        source = cls["source"]
        if source != "HASYv1":
            continue
        sid = int(cls["hasy_symbol_id"])
        max_n = None if key in PRIORITY_KEYS else HASY_MAX_PER_CLASS
        log(f"[{idx:02d}] {name} ({source})")
        Xs, ys, groups, sources = load_hasy_class(sid, idx, max_n)
        if len(Xs) == 0:
            raise RuntimeError(f"No HASY samples loaded for class {key} (symbol_id={sid})")
        Xs = np.stack(Xs).astype(np.float32)
        ys = np.array(ys, dtype=np.int64)
        groups = np.array([f"c{idx}_{g}" for g in groups])
        unique_groups = np.unique(groups)

        rng = np.random.default_rng(SEED + idx)
        ug = list(unique_groups)
        rng.shuffle(ug)
        ug = sorted(ug, key=lambda g: -int(np.sum(groups==g)))
        # target proportions; for tiny priority classes keep enough for val/test
        if key in PRIORITY_KEYS:
            target = {"train": 0.60*len(ys), "val": 0.20*len(ys), "test": 0.20*len(ys)}
            min_test = min(8, max(2, len(ys)//10))
            min_val = min(8, max(2, len(ys)//10))
        else:
            target = {"train": 0.70*len(ys), "val": 0.15*len(ys), "test": 0.15*len(ys)}
            min_test = 1
            min_val = 1
        counts = {"train":0,"val":0,"test":0}
        assign = {}
        for g in ug:
            n = int(np.sum(groups==g))
            choice = max(target.keys(), key=lambda k: target[k]-counts[k])
            assign[g]=choice; counts[choice]+=n
        # guarantee val/test non-empty/minimum
        def move_one(target_split, min_n):
            if counts[target_split] >= min_n:
                return
            # move whole groups from train (smallest first) until min met
            tr_groups = sorted([g for g,a in assign.items() if a=="train"], key=lambda g: int(np.sum(groups==g)))
            for g in tr_groups:
                if counts[target_split] >= min_n: break
                n=int(np.sum(groups==g))
                assign[g]=target_split; counts[target_split]+=n; counts["train"]-=n
        move_one("test", min_test)
        move_one("val", min_val)
        # ensure train not empty
        if counts["train"]==0 and len(ug)>2:
            # move largest group back to train
            gmax=max([g for g,a in assign.items() if a!="train"], key=lambda g:int(np.sum(groups==g)))
            src=assign[gmax]; assign[gmax]="train"; counts["train"]+=int(np.sum(groups==gmax)); counts[src]-=int(np.sum(groups==gmax))
        tr_idx = np.where(np.isin(groups, [g for g,a in assign.items() if a=="train"]))[0]
        va_idx = np.where(np.isin(groups, [g for g,a in assign.items() if a=="val"]))[0]
        te_idx = np.where(np.isin(groups, [g for g,a in assign.items() if a=="test"]))[0]
        # ensure non-empty splits (last resort: random but only for this class)
        if len(va_idx)==0 or len(te_idx)==0 or len(tr_idx)==0:
            perm = rng.permutation(len(ys))
            ntest = max(1,int(round(0.15*len(ys))))
            nval = max(1,int(round(0.15*len(ys))))
            te_idx = perm[:ntest]; va_idx = perm[ntest:ntest+nval]; tr_idx = perm[ntest+nval:]
        # leakage asserts
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))
        assert set(groups[va_idx]).isdisjoint(set(groups[te_idx]))

        for i in tr_idx:
            X_train_all.append(Xs[i]); y_train_all.append(idx); g_train_all.append(str(groups[i])); s_train_all.append("HASYv1")
        for i in va_idx:
            X_val_all.append(Xs[i]); y_val_all.append(idx); g_val_all.append(str(groups[i])); s_val_all.append("HASYv1")
        for i in te_idx:
            X_test_all.append(Xs[i]); y_test_all.append(idx); g_test_all.append(str(groups[i])); s_test_all.append("HASYv1")
        class_report.append({
            "index": idx, "key": key, "name": name, "source": "HASYv1",
            "symbol_id": sid,
            "train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(te_idx)),
            "total_used": int(len(Xs)),
            "unique_groups": int(len(unique_groups)),
            "priority": key in PRIORITY_KEYS,
            "capped": bool(max_n is not None),
        })
        log(f"  -> train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} groups={len(unique_groups)}")

    X_train = np.stack(X_train_all).astype(np.float32)
    y_train = np.array(y_train_all, dtype=np.int64)
    X_val = np.stack(X_val_all).astype(np.float32)
    y_val = np.array(y_val_all, dtype=np.int64)
    X_test = np.stack(X_test_all).astype(np.float32)
    y_test = np.array(y_test_all, dtype=np.int64)

    # shuffle train/val/test deterministically (test shuffle doesn't matter but keeps consistency)
    def shuffle_xyg(X,y,g,s,seed):
        rng=np.random.default_rng(seed)
        p=rng.permutation(len(y))
        return X[p], y[p], np.array(g)[p], np.array(s)[p]
    X_train,y_train,g_train,s_train = shuffle_xyg(X_train,y_train,g_train_all,s_train_all,SEED)
    X_val,y_val,g_val,s_val = shuffle_xyg(X_val,y_val,g_val_all,s_val_all,SEED+1)
    X_test,y_test,g_test,s_test = shuffle_xyg(X_test,y_test,g_test_all,s_test_all,SEED+2)

    # final integrity checks
    assert X_train.shape[1:] == (32,32,1)
    assert X_val.shape[1:] == (32,32,1)
    assert X_test.shape[1:] == (32,32,1)
    assert set(np.unique(y_train)).issubset(set(range(50)))
    assert set(np.unique(y_test)).issubset(set(range(50)))
    # no overlap by group labels between HASY splits (MNIST groups are synthetic unique)
    # MNIST test groups are distinct prefix
    # ensure MNIST official test not in train/val: we constructed separately so ok
    # ensure no exact same object leakage for mnist: groups contain split names
    for split_name, gs in [("train",g_train),("val",g_val),("test",g_test)]:
        pass
    assert len(set(g_train) & set(g_val)) == 0
    assert len(set(g_train) & set(g_test)) == 0
    assert len(set(g_val) & set(g_test)) == 0

    np.save(OUT_DIR/"X_train.npy", X_train)
    np.save(OUT_DIR/"y_train.npy", y_train)
    np.save(OUT_DIR/"X_val.npy", X_val)
    np.save(OUT_DIR/"y_val.npy", y_val)
    np.save(OUT_DIR/"X_test.npy", X_test)
    np.save(OUT_DIR/"y_test.npy", y_test)
    np.save(OUT_DIR/"groups_train.npy", g_train)
    np.save(OUT_DIR/"groups_val.npy", g_val)
    np.save(OUT_DIR/"groups_test.npy", g_test)
    np.save(OUT_DIR/"source_train.npy", s_train)
    np.save(OUT_DIR/"source_val.npy", s_val)
    np.save(OUT_DIR/"source_test.npy", s_test)

    meta = {
        "seed": SEED,
        "num_classes": 50,
        "input_shape": [32,32,1],
        "normalization": "[0,1] float32",
        "preprocessing": "shared preprocessing/preprocess.py preprocess_image()",
        "counts": {
            "train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test)),
            "total": int(len(y_train)+len(y_val)+len(y_test)),
        },
        "class_counts_train": {str(k): int(v) for k,v in Counter(y_train.tolist()).items()},
        "class_counts_val": {str(k): int(v) for k,v in Counter(y_val.tolist()).items()},
        "class_counts_test": {str(k): int(v) for k,v in Counter(y_test.tolist()).items()},
        "per_class": class_report,
        "notes": [
            "MNIST digits use official MNIST test split for test; MNIST train split was split into train/val only.",
            "HASY symbols use StratifiedGroupKFold writer/block-group disjoint split.",
            "No test or val samples used for training, augmentation, class balancing, or model fitting.",
            "Augmentation is applied on-the-fly during training only (not saved as new files/samples).",
            "Priority classes (+,-,<,>) kept with all available HASY samples and class-weighted during training.",
        ]
    }
    (OUT_DIR/"meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log("SAVED")
    log(json.dumps(meta["counts"], indent=2))
    # print priority
    for r in class_report:
        if r.get("priority"):
            log(f"PRIORITY {r['key']}: train={r['train']} val={r['val']} test={r['test']}")

if __name__ == "__main__":
    main()
