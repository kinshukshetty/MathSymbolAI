"""Download, extract, inspect and verify the official HASYv1 dataset.

HASYv1 (Handwritten Symbol database, version 1) is published on Zenodo:
    https://zenodo.org/records/250239

The archive contains:
    HASYv1/hasy-train-labels.csv   (path,symbol_id,latex)
    HASYv1/hasy-test-labels.csv    (path,symbol_id,latex)
    HASYv1/hasy-train/*.png
    HASYv1/hasy-test/*.png
    HASYv1/README.txt, HASYv1/hasy_tools.py

The supplementary symbol table `symbols.csv` (symbol_id, latex, train/test
counts) is hosted in the HASY GitHub repository and fetched automatically when
the archive does not include a metadata table. A manually supplied `sym.txt`
is also supported via --sym-txt.

This script does NOT assume a fixed folder layout. Instead it:
  1. Checks whether the archive already exists in dataset/raw (or uses --archive).
  2. Downloads the archive from Zenodo when needed (or uses --url).
  3. Safely extracts .tar / .tar.bz2 / .tar.gz / .tgz / .zip archives.
  4. Auto-detects the dataset root, image folders, ALL label CSV files and
     symbol metadata (sym.txt from the archive, GitHub, or --sym-txt).
  5. Verifies every image path and label in the metadata CSVs.
  6. Writes a cleaned label table and a machine-readable statistics report.
  7. Prints a readable summary to the console.

Run from the project root:
    python preprocessing/extract_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
import shutil
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
EXTRACTED_DIR = PROJECT_ROOT / "dataset" / "extracted"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

ZENODO_RECORD_ID = "250239"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
ZENODO_FILES_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/HASYv1.tar.bz2"
SYMBOLS_CSV_URL = "https://raw.githubusercontent.com/MartinThoma/HASY/master/hasy/data/symbols.csv"
ARCHIVE_EXTENSIONS = (".tar", ".tar.bz2", ".tbz2", ".tar.gz", ".tgz", ".zip")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def log(message: str) -> None:
    """Print a timestamp-free, readable progress line."""
    print(message, flush=True)


def discover_zenodo_archives() -> list[tuple[str, str]]:
    """Ask the Zenodo API for the files attached to the HASYv1 record."""
    try:
        response = requests.get(ZENODO_API_URL, timeout=30)
        response.raise_for_status()
        files = []
        for entry in response.json().get("files", []):
            key = entry.get("key", "")
            url = entry.get("links", {}).get("self") or entry.get("links", {}).get("canonical")
            if key.lower().endswith(ARCHIVE_EXTENSIONS) and url:
                files.append((key, url))
        if files:
            return files
    except (requests.RequestException, ValueError) as error:
        log(f"  Zenodo API lookup failed ({error}); using known file URL.")
    return [("HASYv1.tar.bz2", ZENODO_FILES_URL)]


def download_dataset(url: str | None = None, force: bool = False) -> Path:
    """Return the path to the HASYv1 archive, downloading it only if missing."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    chosen = []
    if url:
        name = url.split("?")[0].rstrip("/").split("/")[-1]
        if not name.lower().endswith(ARCHIVE_EXTENSIONS):
            name += ".tar.bz2"
        chosen = [(name, url)]
    else:
        chosen = discover_zenodo_archives()

    if not force:
        for name, _ in chosen:
            existing = RAW_DIR / name
            if existing.is_file() and existing.stat().st_size > 1_000_000:
                log(f"Found existing archive: {existing} ({existing.stat().st_size / 1e6:.1f} MB)")
                return existing
        for existing in sorted(RAW_DIR.iterdir()):
            if existing.is_file() and existing.name.lower().endswith(ARCHIVE_EXTENSIONS):
                if existing.stat().st_size > 1_000_000:
                    log(f"Found existing local archive: {existing}")
                    return existing

    name, download_url = chosen[0]
    destination = RAW_DIR / name
    log(f"Downloading HASYv1 from {download_url}")
    log(f"  Saving to {destination}")
    with requests.get(download_url, stream=True, timeout=120) as response:
        response.raise_for_status()
        written = 0
        with open(destination, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 512):
                if chunk:
                    handle.write(chunk)
                    written += len(chunk)
        log(f"  Download complete: {written / 1e6:.1f} MB")
    return destination


def _is_within_directory(directory: Path, target: Path) -> bool:
    """Prevent archive entries from escaping the extraction directory."""
    try:
        target.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _looks_extracted(target_dir: Path) -> bool:
    """Check for label CSVs AND image folders, regardless of archive layout."""
    has_csv = any(
        p.is_file() and "label" in p.name.lower() and p.suffix.lower() == ".csv"
        for p in target_dir.rglob("*.csv")
    )
    if not has_csv:
        return False
    return any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        for p in target_dir.rglob("*")
    )


def extract_archive(archive_path: Path, target_dir: Path, force: bool = False) -> Path:
    """Safely extract a .tar* or .zip archive into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if not force and _looks_extracted(target_dir):
        log("Dataset already appears to be extracted; skipping extraction.")
        return target_dir

    log(f"Extracting {archive_path.name} into {target_dir} ...")
    lower_name = archive_path.name.lower()
    try:
        if lower_name.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for member in zf.infolist():
                    if not _is_within_directory(target_dir, target_dir / member.filename):
                        raise RuntimeError(f"Unsafe path in archive: {member.filename}")
                zf.extractall(target_dir)
        elif lower_name.endswith(ARCHIVE_EXTENSIONS):
            with tarfile.open(archive_path, "r:*") as tf:
                for member in tf.getmembers():
                    if not _is_within_directory(target_dir, target_dir / member.name):
                        raise RuntimeError(f"Unsafe path in archive: {member.name}")
                tf.extractall(target_dir, filter="data")
        else:
            raise ValueError(f"Unsupported archive format: {archive_path}")
    except (tarfile.TarError, zipfile.BadZipFile, OSError, RuntimeError) as error:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise RuntimeError(f"Could not extract {archive_path}: {error}") from error
    log("  Extraction complete.")
    return target_dir


def detect_dataset_layout(root: Path) -> dict:
    """Discover image folders, label CSV files, dataset root and symbol metadata."""
    csv_files = sorted(root.rglob("*.csv"))
    sym_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.name.lower() in {"sym.txt", "symbols.txt", "symbols.csv"}
    )

    label_csvs = []
    for candidate in csv_files:
        try:
            header = pd.read_csv(candidate, nrows=0, sep=None, engine="python").columns
        except Exception:
            continue
        lowered = {str(col).strip().lower() for col in header}
        if any(key in lowered for key in {"symbol_id", "class_id", "label", "symbol"}):
            label_csvs.append(candidate)

    # The dataset root is the nearest common ancestor of all label CSVs.
    # For the official archive this is dataset/extracted/HASYv1, which is where
    # relative paths such as 'hasy-train/0.png' start.
    if label_csvs:
        dataset_root = Path(os.path.commonpath([str(p.parent) for p in label_csvs]))
    else:
        dataset_root = root

    counts_by_dir: Counter[Path] = Counter()
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            counts_by_dir[path.parent] += 1

    return {
        "root": root,
        "dataset_root": dataset_root,
        "csv_files": csv_files,
        "label_csvs": label_csvs,
        "symbol_metadata": sym_files[0] if sym_files else None,
        "image_dirs": counts_by_dir.most_common(10),
        "total_images": sum(counts_by_dir.values()),
    }


def obtain_symbol_metadata(layout: dict, supplied_path: Path | None = None) -> Path | None:
    """Return symbol metadata from archive / user / GitHub, or None if offline."""
    if supplied_path:
        if not supplied_path.is_file():
            raise SystemExit(f"Supplied symbol metadata file not found: {supplied_path}")
        return supplied_path
    if layout["symbol_metadata"]:
        return layout["symbol_metadata"]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    local_copy = PROCESSED_DIR / "symbols.csv"
    if local_copy.is_file() and local_copy.stat().st_size > 1000:
        log("Using previously downloaded supplementary symbols.csv.")
        return local_copy
    try:
        log("Archive has no symbol metadata; downloading symbols.csv from HASY GitHub ...")
        response = requests.get(SYMBOLS_CSV_URL, timeout=30)
        response.raise_for_status()
        local_copy.write_bytes(response.content)
        log(f"  Saved {local_copy}")
        return local_copy
    except requests.RequestException as error:
        log(f"  Could not fetch symbols.csv ({error}); LaTeX will come from the label CSVs.")
        return None


def read_label_csvs(csv_paths: list[Path]) -> pd.DataFrame:
    """Read and combine all label CSVs, keeping path, symbol_id, latex and split."""
    frames = []
    for csv_path in csv_paths:
        dataframe = pd.read_csv(csv_path, sep=None, engine="python", quotechar="'")
        dataframe.columns = [str(col).strip() for col in dataframe.columns]
        lowered = {col.lower(): col for col in dataframe.columns}

        def find_column(candidates: tuple[str, ...]) -> str | None:
            for name in candidates:
                if name in lowered:
                    return lowered[name]
            for col in dataframe.columns:
                if any(name in col.lower() for name in candidates):
                    return col
            return None

        path_col = find_column(("path", "file", "filename", "image"))
        symbol_col = find_column(("symbol_id", "class_id", "label", "symbol"))
        latex_col = find_column(("latex", "symbol_latex"))
        user_col = find_column(("user_id", "writer_id", "user", "writer"))
        if path_col is None or symbol_col is None:
            log(f"  Skipping {csv_path.name}: missing path/symbol columns")
            continue

        selected = [path_col, symbol_col]
        rename = {path_col: "image_path", symbol_col: "symbol_id"}
        if latex_col:
            selected.append(latex_col)
            rename[latex_col] = "latex"
        if user_col:
            selected.append(user_col)
            rename[user_col] = "user_id"
        part = dataframe[selected].rename(columns=rename).copy()
        part["symbol_id"] = pd.to_numeric(part["symbol_id"], errors="coerce")
        part = part.dropna(subset=["image_path", "symbol_id"])
        part["symbol_id"] = part["symbol_id"].astype(int)
        part["image_path"] = part["image_path"].astype(str).str.strip().replace("\\", "/", regex=False)
        if "latex" not in part.columns:
            part["latex"] = ""
        part["latex"] = part["latex"].fillna("").astype(str).str.strip()
        # Record the original HASY split (train/test) for provenance.
        name_lower = csv_path.name.lower()
        part["split"] = "test" if "test" in name_lower else ("train" if "train" in name_lower else "unknown")
        frames.append(part)
        log(f"  Read {csv_path.name}: {len(part)} rows")

    if not frames:
        raise SystemExit("No usable label CSV found in the extracted dataset.")
    return pd.concat(frames, ignore_index=True)


def read_symbol_metadata(sym_path: Path | None) -> dict[int, dict]:
    """Parse HASY's sym.txt or supplementary symbols.csv into a symbol_id dict."""
    if sym_path is None:
        return {}
    if sym_path.suffix.lower() == ".csv":
        frame = pd.read_csv(sym_path)
        metadata: dict[int, dict] = {}
        for row in frame.itertuples(index=False):
            record = row._asdict()
            try:
                symbol_id = int(record["symbol_id"])
            except (KeyError, TypeError, ValueError):
                continue
            latex = str(record.get("latex", "") or "").strip()
            name = latex.lstrip("\\").split("{")[0] if latex else ""
            metadata[symbol_id] = {
                "symbol_id": symbol_id,
                "latex": latex,
                "name": name,
                "metadata_count": None,
            }
        return metadata

    metadata = {}
    with open(sym_path, "r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                symbol_id = int(parts[0])
            except ValueError:
                continue
            count = None
            if len(parts) >= 4 and parts[-1].isdigit():
                count = int(parts[-1])
                middle = parts[1:-1]
            else:
                middle = parts[1:]
            name = middle[-1] if middle else ""
            latex = " ".join(middle[:-1]) if len(middle) > 1 else ""
            metadata[symbol_id] = {
                "symbol_id": symbol_id,
                "latex": latex,
                "name": name,
                "metadata_count": count,
                "source_line": line_number,
            }
    return metadata


def resolve_image_path(relative_path: str, csv_path: Path, layout: dict) -> Path | None:
    """Try several sensible base folders to locate an image named in the CSV."""
    candidates = [
        layout["dataset_root"] / relative_path,
        layout["root"] / relative_path,
        csv_path.parent / relative_path,
        layout["dataset_root"] / Path(relative_path).name,
    ]
    for image_dir, _ in layout["image_dirs"]:
        candidates.append(image_dir / Path(relative_path).name)
        candidates.append(image_dir.parent / relative_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _verify_single(task: tuple) -> tuple:
    """Decode one image and return (status, relative_path, record, size_key)."""
    raw_path, resolved, symbol_id, latex, split, user_id, root_str = task
    if resolved is None:
        return "missing", raw_path, None, None
    image = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
    if image is None:
        return "corrupted", raw_path, None, None
    if image.size == 0:
        return "unreadable", raw_path, None, None

    height, width = image.shape[:2]
    size_key = f"{width}x{height}"
    relative_to_root = os.path.relpath(str(resolved), root_str).replace("\\", "/")
    record = {
        "image_path": relative_to_root,
        "symbol_id": int(symbol_id),
        "latex": str(latex),
        "split": str(split),
    }
    if user_id is not None:
        record["user_id"] = user_id
    return "ok", raw_path, record, size_key


def verify_images(
    labels: pd.DataFrame, layout: dict, workers: int = 8
) -> tuple[pd.DataFrame, dict]:
    """Check that every image exists, can be decoded, and record its dimensions.

    Decoding 168k small PNG files is I/O-bound on Windows, so image reads are
    spread across a thread pool while results are aggregated in order.
    """
    verified_rows = []
    missing, corrupted, unreadable, unusual_sizes = [], [], [], []
    width_height_counts: Counter[str] = Counter()
    root_str = str(layout["root"])
    has_user = "user_id" in labels.columns
    path_cache: dict[str, Path | None] = {}
    csv_by_split = {
        "train": layout["dataset_root"] / "hasy-train-labels.csv",
        "test": layout["dataset_root"] / "hasy-test-labels.csv",
    }

    tasks = []
    for row in labels.itertuples(index=False):
        raw_path = str(row.image_path)
        if raw_path not in path_cache:
            csv_path = csv_by_split.get(str(row.split), layout["dataset_root"] / "labels.csv")
            path_cache[raw_path] = resolve_image_path(raw_path, csv_path, layout)
        tasks.append((
            raw_path,
            path_cache[raw_path],
            int(row.symbol_id),
            str(row.latex),
            str(row.split),
            row.user_id if has_user else None,
            root_str,
        ))

    log(f"Verifying {len(tasks)} images with {workers} I/O workers ...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done_count, (status, raw_path, record, size_key) in enumerate(
            pool.map(_verify_single, tasks, chunksize=64), start=1
        ):
            if done_count % 25000 == 0:
                log(f"  checked {done_count} / {len(tasks)} images ...")
            if status == "ok":
                verified_rows.append(record)
                width_height_counts[size_key] += 1
                if size_key != "32x32":
                    unusual_sizes.append({"path": raw_path, "size": size_key})
            elif status == "missing":
                missing.append(raw_path)
            elif status == "corrupted":
                corrupted.append(raw_path)
            else:
                unreadable.append(raw_path)

    verified = pd.DataFrame(verified_rows)
    stats = {
        "csv_rows": int(len(labels)),
        "verified_images": int(len(verified)),
        "missing": missing[:50],
        "missing_count": len(missing),
        "corrupted": corrupted[:50],
        "corrupted_count": len(corrupted),
        "unreadable": unreadable[:50],
        "unreadable_count": len(unreadable),
        "unusual_sizes_count": len(unusual_sizes),
        "unusual_sizes_sample": unusual_sizes[:20],
        "image_dimensions": dict(width_height_counts.most_common(10)),
        "original_splits": dict(verified["split"].value_counts().to_dict()) if not verified.empty else {},
    }
    return verified, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, extract and verify HASYv1.")
    parser.add_argument("--archive", type=Path, help="Path to a manually supplied HASYv1 archive")
    parser.add_argument("--url", type=str, help="Custom download URL for the archive")
    parser.add_argument("--sym-txt", type=Path, help="Path to a manually supplied sym.txt")
    parser.add_argument("--force-download", action="store_true", help="Download even if present")
    parser.add_argument("--force-extract", action="store_true", help="Extract even if already extracted")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log("=== HASYv1 dataset preparation ===")

    if args.archive:
        archive_path = Path(args.archive).resolve()
        if not archive_path.is_file():
            raise SystemExit(f"Supplied archive does not exist: {archive_path}")
        log(f"Using supplied archive: {archive_path}")
    else:
        archive_path = download_dataset(args.url, force=args.force_download)

    extract_archive(archive_path, EXTRACTED_DIR, force=args.force_extract)

    layout = detect_dataset_layout(EXTRACTED_DIR)
    log(f"Detected {layout['total_images']} image files in {len(layout['image_dirs'])} folder(s).")
    for folder, count in layout["image_dirs"][:5]:
        log(f"  {folder.relative_to(layout['root'])}: {count} images")
    log(f"Dataset root for relative CSV paths: {layout['dataset_root']}")
    log(f"Label CSVs found: {[p.name for p in layout['label_csvs']]}")

    if not layout["label_csvs"]:
        raise SystemExit("No label CSV with symbol_id/label column found in the extracted dataset.")

    sym_path = obtain_symbol_metadata(layout, args.sym_txt)
    labels = read_label_csvs(layout["label_csvs"])
    metadata = read_symbol_metadata(sym_path)
    log(f"Symbol metadata entries: {len(metadata)} "
        f"({sym_path.name if sym_path else 'CSV LaTeX only'})")

    verified, stats = verify_images(labels, layout)
    output_csv = PROCESSED_DIR / "verified_labels.csv"
    verified.to_csv(output_csv, index=False)

    symbol_counts = Counter(verified["symbol_id"].tolist()) if not verified.empty else Counter()
    stats["unique_symbol_ids"] = len(symbol_counts)
    stats["user_grouping_available"] = "user_id" in verified.columns
    stats["label_csvs"] = [p.name for p in layout["label_csvs"]]
    stats["symbol_metadata_file"] = sym_path.name if sym_path else None
    stats["top_symbol_ids"] = [
        {"symbol_id": int(symbol_id), "count": int(count)}
        for symbol_id, count in symbol_counts.most_common(10)
    ]
    stats["archive_file"] = archive_path.name

    stats_path = PROCESSED_DIR / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)

    log(f"Verified {stats['verified_images']} / {stats['csv_rows']} label rows.")
    log(f"  Missing: {stats['missing_count']}, corrupted: {stats['corrupted_count']}, "
        f"unreadable: {stats['unreadable_count']}, unusual sizes: {stats['unusual_sizes_count']}")
    log(f"  Image dimensions: {stats['image_dimensions']}")
    log(f"  Unique symbol IDs: {stats['unique_symbol_ids']}")
    log(f"Saved cleaned labels: {output_csv}")
    log(f"Saved statistics report: {stats_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"ERROR: {error}")
        sys.exit(1)
