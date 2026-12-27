"""Shared image preprocessing for HASYv1 training AND website predictions.

Every input (a HASY PNG, a drawn canvas, a webcam frame or an uploaded file)
passes through the exact same `preprocess_image()` function. This is essential:
training/inference mismatch is one of the most common causes of poor CNN results.

Pipeline (32x32 model input):
  1. Load the image and convert to grayscale.
  2. Standardise polarity so the handwritten ink is always bright on a dark
     background, regardless of whether the source had black-on-white ink.
  3. Estimate and subtract the local background level to reduce uneven lighting.
  4. Remove tiny isolated sensor specks WITHOUT morphological erosion (erosion
     would erase thin strokes, minus signs and decimal-like marks).
  5. Find the tight bounding box of the symbol and crop around it, keeping a
     small safety margin so anti-aliased edges are not clipped.
  6. Resize while preserving aspect ratio (never stretch the symbol).
  7. Pad with zeros and centre the symbol inside a 32x32 canvas.
  8. Normalise pixel values to [0, 1] and return shape (32, 32, 1).

Run to build the training arrays and visual examples:
    python preprocessing/preprocess.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
EXTRACTED_DIR = PROJECT_ROOT / "dataset" / "extracted"
MODELS_DIR = PROJECT_ROOT / "models"
GRAPHS_DIR = PROJECT_ROOT / "evaluation" / "graphs"

INPUT_SIZE = 32          # HASYv1 native resolution and CNN input size
CONTENT_SIZE = 28        # Maximum width/height of the fitted symbol
MAX_UPSCALE = 3.0        # Prevent tiny dots from becoming oversized blobs
MIN_INK_PIXELS = 2       # Minimum ink pixels to accept as a real mark
MAX_INK_RATIO = 0.92     # Reject solid black / covered-lens frames


class BlankImageError(ValueError):
    """Raised when an image contains no usable handwritten symbol."""


def _apply_exif_orientation_pil(data: bytes) -> bytes:
    """Respect phone-camera EXIF orientation without changing color semantics."""
    try:
        with Image.open(io.BytesIO(data)) as pil:
            transposed = ImageOps.exif_transpose(pil)
            if transposed is pil:
                return data
            out = io.BytesIO()
            fmt = (pil.format or "PNG").upper()
            if fmt == "JPG":
                fmt = "JPEG"
            save_kwargs = {}
            if fmt == "JPEG":
                # JPEG cannot store alpha/palette in the same way.
                if transposed.mode in ("RGBA", "LA") or (transposed.mode == "P" and "transparency" in transposed.info):
                    bg = Image.new("RGBA", transposed.size, (255, 255, 255, 255))
                    bg.paste(transposed.convert("RGBA"), mask=transposed.convert("RGBA").split()[-1])
                    transposed = bg.convert("RGB")
                else:
                    transposed = transposed.convert("RGB")
                save_kwargs["quality"] = 95
            transposed.save(out, format=fmt, **save_kwargs)
            return out.getvalue()
    except Exception:
        return data


def decode_image(data: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV-compatible array.

    - Applies EXIF orientation (common for phone webcam/photos).
    - Preserves alpha so transparent canvas PNGs composite onto white.
    - Returns arrays in OpenCV channel convention (BGRA/BGR/gray) so the
      downstream grayscale/polarity pipeline stays identical to training.
    """
    if not data:
        raise BlankImageError("Empty image data.")
    data = _apply_exif_orientation_pil(data)
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise BlankImageError("The uploaded file is not a readable image.")
    return image


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk using the same decode rules as web inputs."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except Exception:
        raise BlankImageError(f"Could not read image: {path}")
    return decode_image(data)


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGRA/BGR/gray images to 8-bit grayscale.

    OpenCV decoders return BGR/BGRA channel order; that is the convention used
    here (including for 3-channel images). Alpha is composited onto white so a
    transparent canvas behaves like white paper.
    """
    if image is None or image.size == 0:
        raise BlankImageError("Image is empty.")
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 4:
        # Composite transparent pixels onto white (OpenCV BGRA order).
        alpha = image[:, :, 3].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        gray_float = 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
        gray_float = gray_float * alpha + 255.0 * (1.0 - alpha)
        gray = np.clip(gray_float, 0, 255).astype(np.uint8)
    elif image.shape[2] == 3:
        # OpenCV imdecode returns BGR.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.shape[2] == 2:
        alpha = image[:, :, 1].astype(np.float32) / 255.0
        gray_float = image[:, :, 0].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        gray = np.clip(gray_float, 0, 255).astype(np.uint8)
    else:
        raise BlankImageError("Unsupported image channel layout.")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _standardise_polarity(gray: np.ndarray) -> np.ndarray:
    """Make the ink bright (high values) and background dark (low values).

    HASYv1 images are typically black ink on a light background, while some
    uploads or webcam frames may be inverted. We inspect the image border to
    decide which side is the paper/background, then invert when necessary.
    """
    # Contrast stretch first so faint pencil strokes become usable.
    min_val, max_val = int(gray.min()), int(gray.max())
    if max_val - min_val < 8:
        # Nearly uniform image -> nothing written on it.
        raise BlankImageError("Image is blank or has no visible contrast.")
    stretched = ((gray.astype(np.float32) - min_val) * (255.0 / (max_val - min_val)))
    stretched = np.clip(stretched, 0, 255).astype(np.uint8)

    border_thickness = max(1, int(0.08 * min(stretched.shape)))
    top = stretched[:border_thickness, :].ravel()
    bottom = stretched[-border_thickness:, :].ravel()
    left = stretched[:, :border_thickness].ravel()
    right = stretched[:, -border_thickness:].ravel()
    border = np.concatenate([top, bottom, left, right])
    background_level = float(np.median(border))

    # Light paper -> invert so ink becomes bright. Dark background -> keep as is.
    ink_image = (255 - stretched) if background_level >= 128 else stretched

    # Subtract the residual background so lighting gradients disappear.
    ink_border = np.concatenate([
        ink_image[:border_thickness, :].ravel(),
        ink_image[-border_thickness:, :].ravel(),
        ink_image[:, :border_thickness].ravel(),
        ink_image[:, -border_thickness:].ravel(),
    ])
    ink_background = float(np.median(ink_border))
    ink_float = np.clip(ink_image.astype(np.float32) - ink_background, 0, 255)

    # Boost faint ink using a robust high percentile (ignores isolated noise).
    p99 = float(np.percentile(ink_float, 99.5))
    if p99 > 20:
        ink_float = np.clip(ink_float * (255.0 / p99), 0, 255)
    return ink_float.astype(np.uint8)


def _ink_mask(ink: np.ndarray) -> np.ndarray:
    """Segment bright ink from the background while preserving thin strokes.

    Otsu's threshold alone can lose a faint, very thin line, so we combine it
    with a conservative absolute threshold. Tiny isolated specks are removed
    with connected-component areas (no erosion, which would destroy 1-px lines).
    """
    blurred = cv2.GaussianBlur(ink, (3, 3), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    weak_ink = (blurred > 22).astype(np.uint8) * 255
    mask = np.maximum(otsu, weak_ink).astype(np.uint8)

    ink_pixels = int((mask > 0).sum())
    if ink_pixels < MIN_INK_PIXELS:
        return mask

    # Remove isolated 1-pixel noise only when there is enough real ink.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    min_area = 2 if ink_pixels > 15 else 1
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            cleaned[labels == label] = 255
    return cleaned if (cleaned > 0).any() else mask


def _crop_and_fit(ink: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Crop the symbol, keep aspect ratio, pad and centre in 32x32."""
    ys, xs = np.where(mask > 0)
    if len(xs) < MIN_INK_PIXELS:
        raise BlankImageError("No handwritten symbol detected (blank image).")

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    ink_count = len(xs)
    if ink_count > MAX_INK_RATIO * ink.size:
        raise BlankImageError("Image is a solid block rather than a handwritten symbol.")

    # A 1x1 bright pixel with no neighbours is sensor noise, not a symbol.
    if (x_max - x_min + 1) == 1 and (y_max - y_min + 1) == 1:
        raise BlankImageError("Only a single isolated pixel was found.")

    # Add a small safety margin so anti-aliased stroke edges are not cut off.
    margin = 2
    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)
    x_max = min(ink.shape[1] - 1, x_max + margin)
    y_max = min(ink.shape[0] - 1, y_max + margin)

    crop = ink[y_min:y_max + 1, x_min:x_max + 1]
    crop_h, crop_w = crop.shape

    # Scale uniformly: INTER_AREA when shrinking, INTER_CUBIC when enlarging.
    scale = min(CONTENT_SIZE / max(crop_h, crop_w), MAX_UPSCALE)
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interpolation)

    # Pad with zeros and centre the resized symbol on a 32x32 canvas.
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    y_offset = (INPUT_SIZE - new_h) // 2
    x_offset = (INPUT_SIZE - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized.astype(np.float32)

    return np.clip(canvas / 255.0, 0.0, 1.0)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Run the complete shared preprocessing pipeline on one image.

    Args:
        image: OpenCV BGR/BGRA array, RGB array, grayscale array, or None.

    Returns:
        float32 array of shape (32, 32, 1) with values in [0, 1].

    Raises:
        BlankImageError: if the image is unreadable, blank, or contains no
            identifiable symbol. Flask converts this into an HTTP 400 response.
    """
    gray = _to_grayscale(image)
    ink = _standardise_polarity(gray)
    mask = _ink_mask(ink)
    normalised = _crop_and_fit(ink, mask)
    return normalised[:, :, np.newaxis].astype(np.float32)


def preprocess_to_batch(image: np.ndarray) -> np.ndarray:
    """Return a batch of one image ready for model.predict()."""
    return preprocess_image(image)[np.newaxis, ...]


def _dataset_roots() -> list[Path]:
    """Return candidate base folders that relative CSV paths may start from."""
    roots = []
    for csv_path in sorted(EXTRACTED_DIR.rglob("*labels.csv")):
        if csv_path.parent not in roots:
            roots.append(csv_path.parent)
    if EXTRACTED_DIR not in roots:
        roots.append(EXTRACTED_DIR)
    return roots


_DATASET_ROOTS: list[Path] | None = None
_IMAGE_INDEX: dict[str, Path] | None = None


def resolve_extracted_image(relative_path: str) -> Path | None:
    """Find an extracted HASY image quickly, regardless of archive folder layout.

    First tries the detected dataset roots directly (O(1)), then builds a
    filename->path index once as a fallback for unusual CSV path formats.
    """
    global _DATASET_ROOTS, _IMAGE_INDEX
    if _DATASET_ROOTS is None:
        _DATASET_ROOTS = _dataset_roots()
    normalised = str(relative_path).replace("\\", "/")
    filename = Path(normalised).name
    for root in _DATASET_ROOTS:
        candidate = root / normalised
        if candidate.is_file():
            return candidate
        candidate_by_name = root / filename
        if candidate_by_name.is_file():
            return candidate_by_name
    if _IMAGE_INDEX is None:
        _IMAGE_INDEX = {}
        for path in EXTRACTED_DIR.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                _IMAGE_INDEX.setdefault(path.name, path)
    return _IMAGE_INDEX.get(filename)


def prepare_dataset(limit_per_class: int | None = None, max_per_class: int | None = None) -> dict:
    """Preprocess verified images of the 75 selected classes and save arrays.

    Args:
        limit_per_class: optional small cap for quick smoke tests.
        max_per_class: optional upper cap per class to reduce imbalance and
            training time; sampling is deterministic (seed 42).

    Saves:
      dataset/processed/X_source.npy        (N, 32, 32, 1) float32
      dataset/processed/y_source.npy        (N,) int32 class index 0..74
      dataset/processed/groups_source.npy   (N,) group/block ID
      dataset/processed/paths_source.npy    (N,) image paths
    """
    import pandas as pd

    labels_csv = PROCESSED_DIR / "verified_labels.csv"
    selected_csv = PROCESSED_DIR / "selected_classes.csv"
    for required in (labels_csv, selected_csv):
        if not required.is_file():
            raise SystemExit(f"Missing {required}. Run the earlier pipeline steps first.")

    labels = pd.read_csv(labels_csv)
    selected = pd.read_csv(selected_csv)
    if len(selected) != 75:
        raise SystemExit(f"Expected 75 selected classes, found {len(selected)}.")

    symbol_to_index = {
        int(row.symbol_id): int(row.index) for row in selected.itertuples(index=False)
    }
    labels = labels[labels["symbol_id"].isin(symbol_to_index)].copy()
    if "user_id" not in labels.columns:
        # The official HASYv1 label CSVs do not publish writer IDs. To reduce
        # leakage from adjacent / near-duplicate strokes, we derive a stable
        # group ID from blocks of consecutive image numbers instead. If a CSV
        # does provide user_id, that column is used directly.
        labels["user_id"] = labels["image_path"].map(_derive_writer_group)

    cap = limit_per_class or max_per_class
    if cap:
        # Sample deterministically within each class without dropping the
        # grouping column (pandas 3.x excludes group keys from apply results).
        chosen_indices = [
            part.sample(n=min(len(part), cap), random_state=42).index
            for _, part in labels.groupby("symbol_id", sort=False)
        ]
        flat_indices = np.concatenate([np.asarray(part) for part in chosen_indices])
        labels = labels.loc[flat_indices].reset_index(drop=True)

    tasks = [
        (str(row.image_path), int(symbol_to_index[int(row.symbol_id)]), str(row.user_id))
        for row in labels.itertuples(index=False)
    ]

    def process_one(task: tuple[str, int, str]):
        relative_path, target, group = task
        image_path = resolve_extracted_image(relative_path)
        if image_path is None:
            return relative_path, target, group, None, "missing"
        try:
            tensor = preprocess_image(load_image(image_path))
        except BlankImageError as error:
            return relative_path, target, group, None, str(error)
        return relative_path, target, group, tensor, None

    images, targets, groups, paths = [], [], [], []
    skipped = []
    workers = min(8, max(2, (os.cpu_count() or 4)))
    print(f"Preprocessing {len(tasks)} images with {workers} workers ...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done_count, (relative_path, target, group, tensor, error) in enumerate(
            pool.map(process_one, tasks, chunksize=64), start=1
        ):
            if done_count % 25000 == 0:
                print(f"  preprocessed {done_count} / {len(tasks)} images ...", flush=True)
            if tensor is None:
                skipped.append((relative_path, error or "error"))
                continue
            images.append(tensor)
            targets.append(target)
            groups.append(group)
            paths.append(relative_path)

    if not images:
        raise SystemExit("No images could be preprocessed; check dataset extraction.")

    X = np.stack(images, axis=0).astype(np.float32)
    y = np.array(targets, dtype=np.int32)
    groups_arr = np.array(groups)
    paths_arr = np.array(paths)

    np.save(PROCESSED_DIR / "X_source.npy", X)
    np.save(PROCESSED_DIR / "y_source.npy", y)
    np.save(PROCESSED_DIR / "groups_source.npy", groups_arr)
    np.save(PROCESSED_DIR / "paths_source.npy", paths_arr)

    report = {
        "input_size": INPUT_SIZE,
        "num_classes": 75,
        "num_samples": int(len(y)),
        "classes_present": int(len(np.unique(y))),
        "skipped_count": len(skipped),
        "skipped_examples": skipped[:20],
        "user_groups": int(len(np.unique(groups_arr))),
        "x_shape": list(X.shape),
        "min_class_count": int(np.bincount(y, minlength=75).min()),
        "max_class_count": int(np.bincount(y, minlength=75).max()),
    }
    with open(PROCESSED_DIR / "preprocessing_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def _derive_writer_group(relative_path: str) -> str:
    """Derive a stable image-block group from HASY image file names.

    HASY image names are sequential integers such as 'hasy-train/12345.png'.
    Because no writer ID is published in the archive, consecutive blocks of
    40 image numbers are treated as one group so neighbouring / near-duplicate
    samples never land in different train/val/test splits.
    """
    stem = Path(relative_path).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        return "group_unknown"
    block = int(digits) // 40
    return f"block_{block:04d}"


def make_visual_examples(max_per_class: int = 1) -> None:
    """Create before/after preprocessing examples and a 75-class sample grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    selected = pd.read_csv(PROCESSED_DIR / "selected_classes.csv")
    labels = pd.read_csv(PROCESSED_DIR / "verified_labels.csv")
    selected_ids = set(selected["symbol_id"].tolist())

    # Pick one or two valid (non-blank) examples per selected class.
    chosen = []
    for symbol_id in selected["symbol_id"]:
        found = 0
        matches = labels[labels["symbol_id"] == symbol_id]
        for row in matches.itertuples(index=False):
            if found >= max_per_class:
                break
            path = resolve_extracted_image(str(row.image_path))
            if path is None:
                continue
            try:
                raw = load_image(path)
                processed = preprocess_image(raw)
            except BlankImageError:
                continue
            chosen.append((int(symbol_id), path.name, raw, processed))
            found += 1

    # --- Before / after grid (10 examples, 2 rows x 5 pairs) ---
    examples = chosen[::max(1, len(chosen) // 10)][:10]
    if examples:
        fig, axes = plt.subplots(4, 5, figsize=(11, 9))
        for idx, (symbol_id, filename, raw, processed) in enumerate(examples):
            row = (idx // 5) * 2
            col = idx % 5
            gray_raw = _to_grayscale(raw)
            axes[row, col].imshow(gray_raw, cmap="gray", vmin=0, vmax=255)
            axes[row, col].set_title(f"Before: id {symbol_id}", fontsize=9)
            axes[row, col].axis("off")
            axes[row + 1, col].imshow(processed[:, :, 0], cmap="gray", vmin=0, vmax=1)
            axes[row + 1, col].set_title("After (32x32)", fontsize=9)
            axes[row + 1, col].axis("off")
        for idx in range(len(examples), 10):
            row, col = (idx // 5) * 2, idx % 5
            axes[row, col].axis("off")
            axes[row + 1, col].axis("off")
        fig.suptitle("Preprocessing: Before and After", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(GRAPHS_DIR / "preprocessing_examples.png", dpi=150)
        plt.close(fig)

    # --- Sample grid covering all 75 selected classes (15 cols x 5 rows) ---
    by_symbol = {}
    for symbol_id, _, _, processed in chosen:
        by_symbol.setdefault(symbol_id, processed)
    display_lookup = {
        int(row.symbol_id): row.display_symbol
        for row in selected.itertuples(index=False)
    }
    fig, axes = plt.subplots(5, 15, figsize=(15, 5.6))
    for idx, row in enumerate(selected.itertuples(index=False)):
        ax = axes.flat[idx]
        symbol_id = int(row.symbol_id)
        tensor = by_symbol.get(symbol_id)
        if tensor is not None:
            ax.imshow(tensor[:, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(str(display_lookup.get(symbol_id, "?")), fontsize=12, pad=1)
        ax.axis("off")
    fig.suptitle("Sample Images from the 75 Selected Mathematical Symbol Classes",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(GRAPHS_DIR / "selected_classes_grid.png", dpi=150)
    plt.close(fig)
    print(f"Saved visual examples using {len(chosen)} images "
          f"({len(by_symbol)} distinct classes).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess HASYv1 into CNN-ready arrays.")
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="Optional small cap for quick smoke tests")
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Optional balanced cap per class (e.g. 1000) to reduce imbalance/runtime")
    args = parser.parse_args()

    report = prepare_dataset(limit_per_class=args.limit_per_class, max_per_class=args.max_per_class)
    print("Preprocessing complete:")
    print(json.dumps(report, indent=2))
    make_visual_examples(max_per_class=1)
    print(f"Saved charts in {GRAPHS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
