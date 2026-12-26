# MathSymbol AI

**Transform handwritten mathematics into recognised symbols.**

MathSymbol AI is a complete full-stack machine-learning web application that recognises individual handwritten mathematical symbols using a **custom Convolutional Neural Network (CNN)** trained from scratch on the **HASYv1** dataset. Users can draw a symbol on a canvas, capture it with a webcam, or upload an image; the Flask backend applies the exact same preprocessing used during training and returns the recognised symbol, its LaTeX representation, and top-3 model confidence scores.

---

## 1. Project introduction

Recognising handwritten mathematical notation is difficult because handwriting varies widely between people and many symbols differ only by small stroke details (`-` vs `–`, `<` vs `≤`, `(` vs `[`). This project addresses the isolated-symbol case:

- A complete, automated HASYv1 acquisition, extraction and verification pipeline.
- Metadata-driven selection of **exactly 75 mathematical symbol classes** (excluding ordinary letters, digits and unrelated characters).
- One shared, documented 32×32 preprocessing pipeline used by training **and** all three website input methods.
- A custom CNN (no pretrained model, no external vision API).
- Group-aware splitting, class-imbalance handling, augmentation and checkpointed training.
- Quantitative evaluation (accuracy, precision, recall, F1, confusion matrix, graphs).
- A polished vanilla HTML/CSS/JS frontend served by Flask, with canvas, webcam and upload input.

---

## 2. Technologies used

| Layer | Technologies |
|---|---|
| Frontend | HTML5, CSS3, Vanilla JavaScript (Canvas API, MediaDevices API, Fetch API) |
| Backend | Python 3, Flask, Werkzeug |
| Machine learning | TensorFlow / Keras (custom CNN), NumPy, Pandas, OpenCV, Scikit-learn |
| Visualisation | Matplotlib, Seaborn |

No React, Angular, Vue, Node.js, pretrained vision networks or external recognition APIs are used.

---

## 3. Dataset source and citation

**HASYv1 – Handwritten Symbol database, version 1**
Philipp Scherer, 2017. Official record: <https://zenodo.org/records/250239>

> Scherer, P. (2017). *HASYv1 – Handwritten Symbol database*. Zenodo.
> <https://doi.org/10.5281/zenodo.259822>

The archive (`HASYv1.tar.bz2`, ~29 MB) contains 168,233 32×32 handwritten symbol images in `hasy-train/` and `hasy-test/`, plus `hasy-train-labels.csv` and `hasy-test-labels.csv` with columns `path,symbol_id,latex`. The supplementary `symbols.csv` (symbol ID, LaTeX and train/test counts) is hosted in the [HASY GitHub repository](https://github.com/MartinThoma/HASY) and downloaded automatically by the extraction script.

---

## 4. Dataset download and extraction

`preprocessing/extract_dataset.py` performs the entire acquisition step:

1. Queries the Zenodo API (`/api/records/250239`) to discover the current archive file, with a known direct-URL fallback.
2. Skips downloading when a valid archive already exists in `dataset/raw/`.
3. Safely extracts `.tar`, `.tar.bz2`, `.tar.gz`, `.tgz` or `.zip` archives (with path-traversal protection) into `dataset/extracted/`.
4. **Auto-detects** the dataset root, image folders, all label CSVs and symbol metadata instead of assuming a fixed layout (downloads the supplementary `symbols.csv` if needed; `--sym-txt` supports a manual metadata file).
5. Verifies every CSV row: resolves the image path, decodes it with OpenCV and records missing, corrupted or unreadable files and unusual dimensions.
6. Writes `dataset/processed/verified_labels.csv` and `dataset/processed/dataset_stats.json`.

To use a manually downloaded archive instead:

```powershell
python preprocessing/extract_dataset.py --archive "C:\path\to\HASYv1.tar.bz2"
```

---

## 5. How the 75 classes are selected

`preprocessing/analyse_dataset.py` merges the supplementary symbol table with the verified image counts, saves `dataset/processed/symbol_metadata.csv` and produces an all-class distribution chart in `evaluation/graphs/class_distribution_all.png`.

`preprocessing/select_classes.py` then applies documented mathematical-symbol rules to the metadata:

- **Excluded:** single Latin letters (`a`, `A`, `x`, …), digits (`0`–`9`), plain alphabetic words that are not math functions or Greek names, and unrelated characters (`@`, `#`, `?`, …).
- **Eligible:** Greek letters and capitals; LaTeX/Unicode operators (`∑`, `∫`, `√`, `∂`, `±`, `×`, `÷`, `∞`, …); relations (`≤`, `≥`, `≠`, `≈`, `∈`, `⊂`, `∝`, …); logic and quantifiers (`∀`, `∃`, `¬`, `∧`, `∨`); arrows (`→`, `⇒`, `↦`, …); delimiters (`⟨`, `⌊`, `⌈`, …); math functions (`sin`, `cos`, `log`, `lim`, …); and mathematical operator characters (Unicode `Sm` category plus standard ASCII math marks).
- The **75 most frequently represented eligible classes** are selected (deterministic tie-break by symbol ID). If fewer than 75 exist, the script stops with an explicit error rather than substituting unrelated symbols.

Outputs:
- `dataset/processed/selected_classes.csv` — selected symbol IDs, LaTeX, names, categories and sample counts.
- `models/class_mapping.json` — permanent 0–74 index ↔ HASY symbol mapping used by **both** training and Flask inference.
- `evaluation/graphs/class_distribution_selected.png` — class-distribution chart with selected classes highlighted.

---

## 6. Image preprocessing methodology

`preprocessing/preprocess.py` defines `preprocess_image()`, the single function used for every training image and every website input:

1. **Load and grayscale** — BGR/BGRA/RGB/grayscale → luminance; transparent canvas pixels are composited onto white.
2. **Polarity standardisation** — contrast stretch, border-median background detection, and inversion when needed so the handwritten ink is always bright on a dark background.
3. **Background subtraction** — removes uneven lighting (important for webcam photos).
4. **Ink segmentation** — combines Otsu's threshold with a conservative absolute threshold and removes only 1-pixel isolated specks. **No morphological erosion** is used, so thin strokes, minus signs and decimal-like dots survive.
5. **Crop** — tight bounding box of the ink plus a 2-pixel safety margin. Images with fewer than 2 ink pixels, only a single isolated pixel, or a solid filled block raise `BlankImageError`.
6. **Aspect-ratio-preserving resize** — uniform scale to fit within 28×28 (upscale capped at 3×), using `INTER_AREA` when shrinking and `INTER_CUBIC` when enlarging; symbols are never stretched.
7. **Pad and centre** — paste into a zero-filled 32×32 canvas with centred offsets.
8. **Normalise** — divide by 255 → `float32` values in `[0, 1]`, shape `(32, 32, 1)`.

The CLI also builds `evaluation/graphs/preprocessing_examples.png` (before/after examples) and `evaluation/graphs/selected_classes_grid.png` (one sample image from each of the 75 classes).

---

## 7. CNN architecture

Defined in `training/build_model.py`:

```
Input (32, 32, 1)
  ├─ Augmentation (training only): RandomRotation ±~3.4°, RandomTranslation ±8%, RandomZoom ±10%
  ├─ Conv2D(32, 3×3, same) → BatchNorm → ReLU
  ├─ Conv2D(32, 3×3, same) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(0.15)
  ├─ Conv2D(64, 3×3, same) → BatchNorm → ReLU
  ├─ Conv2D(64, 3×3, same) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(0.25)
  ├─ Conv2D(128, 3×3, same) → BatchNorm → ReLU
  ├─ Conv2D(128, 3×3, same) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(0.30)
  ├─ Flatten → Dense(256) → BatchNorm → ReLU → Dropout(0.45)
  └─ Dense(75, softmax)
```

Compiled with **Adam** (`lr = 0.001`), categorical cross-entropy with mild label smoothing (0.02) and accuracy metric. Flips and large rotations are intentionally omitted because they can transform one mathematical symbol into another.

---

## 8. Model training procedure

`training/train.py`:

1. Loads `X_source.npy`, `y_source.npy`, `groups_source.npy` and `models/class_mapping.json`.
2. Creates **group-disjoint** train/validation/test splits with `StratifiedGroupKFold`. Official HASYv1 label CSVs do not publish writer IDs, so when `user_id` is absent, stable blocks of 40 consecutive image numbers are used as groups to prevent adjacent/near-duplicate leakage; if a CSV supplies `user_id`, that column is used directly. Falls back to `StratifiedShuffleSplit` with a warning if too few groups exist. Split indices are saved to `dataset/processed/split_indices.npz` so evaluation reuses the identical test set.
3. Computes capped inverse-frequency class weights to address class imbalance.
4. Trains with `EarlyStopping(val_accuracy, patience=8, restore_best_weights=True)`, `ModelCheckpoint(models/best_model.keras, save_best_only=True)` and `ReduceLROnPlateau(val_loss, factor=0.5, patience=4)`.
5. Saves `evaluation/history.json`, `evaluation/split_info.json` and training/validation accuracy and loss graphs in `evaluation/graphs/`.

Optional flags: `--epochs 40`, `--batch-size 64`, `--learning-rate 0.001`, `--seed 42`. On a CPU-only machine, `--batch-size 128` with `--max-per-class 600` during preprocessing keeps a full training run practical while preserving all 75 classes.

---

## 9. Model evaluation

`training/evaluate.py` loads the saved `models/best_model.keras`, predicts on the untouched test split and saves:

- `evaluation/metrics.json` — final test accuracy, macro/weighted precision, recall, F1 and top confused pairs.
- `evaluation/classification_report.txt` — full per-class report.
- `evaluation/confusion_matrix.png` and `evaluation/confusion_matrix_normalized.png`.

The exact measured accuracy for your run is written to `evaluation/metrics.json`; no accuracy figure is hard-coded or claimed before training completes.

### Measured results for the included run

Training used the balanced `--max-per-class 600` dataset (43,883 preprocessed images across all 75 classes; 35,039 train / 4,412 validation / 4,432 test, writer-group disjoint) with `--epochs 40 --batch-size 128` and early stopping at epoch 14 (best epoch 6).

| Metric | Value |
|---|---|
| Best validation accuracy | 90.84% |
| **Final held-out test accuracy** | **91.25%** (4,432 samples) |
| Macro precision / recall / F1 | 0.9118 / 0.9110 / 0.9061 |
| Weighted F1 | 0.9099 |

These figures were measured from `evaluation/split_info.json` and `evaluation/metrics.json` after a real training run; re-running with different caps, seeds or hardware will produce different numbers.

---

## 10. Flask backend functionality

`backend/app.py`, `backend/predictor.py`, `backend/config.py`:

| Endpoint | Description |
|---|---|
| `GET /` | Serves `frontend/index.html` |
| `GET /api/health` | Reports whether the backend and trained model loaded (`200` / `503`) |
| `GET /api/classes` | Returns the 75 recognised symbols and their metadata |
| `POST /api/predict` | Accepts `multipart/form-data` (`image`), a base64 data URL (`{"image": ...}`) or raw image bytes; validates type/size, preprocesses, runs the CNN, returns top-3 confidence scores |

- The model and mapping are loaded **once at startup** (`SymbolPredictor.load()`), never on each request and never retrained.
- Inference is isolated from route logic in `backend/predictor.py`.
- Uploads are limited to 8 MB and PNG/JPG/JPEG; blank, corrupted or invalid images return HTTP `400` with a structured JSON error; oversized uploads return `413`; missing model returns `503`.
- Low-confidence predictions (top score < 25% or top-2 margin < 8%) are flagged with `uncertain: true` and a UI warning. Results are always labelled as **model confidence**, not guaranteed correctness.

---

## 11. Frontend functionality

`frontend/index.html`, `frontend/css/style.css`, and five vanilla JS modules:

- **Homepage:** application title, tagline, model status badge, Start Recognising CTA, feature highlights, CNN explanation and HASYv1 section with citation.
- **Canvas drawing (`js/canvas.js`):** pointer events support mouse and touch, adjustable brush width, pen/eraser, undo last stroke, clear, live drawing preview and PNG export.
- **Webcam (`js/webcam.js`):** `getUserMedia` live preview, capture, retake, stop camera, graceful handling of denied permission / missing camera / insecure context.
- **Image upload (`js/upload.js`):** drag-and-drop and browse, PNG/JPG/JPEG + 8 MB validation, preview, replace/remove.
- **Prediction UI (`js/prediction.js`):** sends the active input to `/api/predict`, shows the large predicted symbol, symbol name, LaTeX, model confidence bar, uncertainty notice, top-3 alternatives with confidence bars, error messages and Try Again.
- **Shared UI (`js/main.js`):** light/dark theme (persisted in `localStorage`), responsive navigation, tab switching (stops webcam on tab change) and startup health check.

---

## 12. Complete installation instructions

### Step 1: Create and activate the Python environment

Open **Windows PowerShell** in the `MathSymbolAI` folder:

```powershell
cd "E:\Skill lab\MathSymbolAI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow local scripts once:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

> On this machine `python` may not be on PATH; use `py -3 -m venv .venv` or the full interpreter path instead. Once the virtual environment is activated, `python` and `pip` resolve to the environment.

### Step 2: Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 13. Exact commands to execute each stage (Windows PowerShell)

Run all commands from the `MathSymbolAI` project root with the virtual environment activated.

```powershell
# Step 1: Create and activate the Python environment
cd "E:\Skill lab\MathSymbolAI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Step 2: Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Step 3: Download and extract HASYv1 (skips download if archive exists)
python preprocessing\extract_dataset.py

# Step 4: Analyse the dataset and select 75 mathematical symbol classes
python preprocessing\analyse_dataset.py
python preprocessing\select_classes.py

# Step 5: Preprocess the dataset (shared 32x32 pipeline + charts)
# Balanced 600-images-per-class cap (~44k images) — the exact command used for the
# measured model below; omit --max-per-class to train on all 97,451 valid images.
python preprocessing\preprocess.py --max-per-class 600

# Step 6: Train the CNN (saves models\best_model.keras)
python training\train.py --epochs 40 --batch-size 128

# Step 7: Evaluate and save the model metrics
python training\evaluate.py

# Step 8: Start the Flask application (loads the saved model once)
python backend\app.py

# Step 9: Open the website in your browser
# Visit http://127.0.0.1:5000
```

Keep the Flask process running while using the website, and press `Ctrl+C` in PowerShell to stop it.

**Optional quick smoke test** before full training (fewer images per class, 3 epochs — do not use for final accuracy):

```powershell
python preprocessing\preprocess.py --limit-per-class 20
python training\train.py --epochs 3
```

Delete `dataset\processed\X_source.npy`, `y_source.npy`, `groups_source.npy`, `paths_source.npy` and `dataset\processed\split_indices.npz` before running the real full pipeline again.

**Use a manually supplied HASYv1 archive:**

```powershell
python preprocessing\extract_dataset.py --archive "C:\Downloads\HASYv1.tar.bz2"
```

---

## 14. Troubleshooting common errors

| Problem | Cause | Fix |
|---|---|---|
| `python` not found | Windows Store alias shadows Python | Use `py -3` or the full path to `python.exe`, or install Python 3.11+ and add it to PATH |
| `Set-ExecutionPolicy` error activating `.venv` | PowerShell script policy | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again |
| TensorFlow / DLL import error | Missing Visual C++ runtime or incompatible Python version | Install the [Microsoft VC++ redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) and use Python 3.11–3.13 |
| Zenodo download is slow or fails | Network/CDN issue | Download `HASYv1.tar.bz2` manually from <https://zenodo.org/records/250239> and run `extract_dataset.py --archive <path>` |
| `No label CSV with symbol_id/label column found` | Archive extracted into a nested folder or wrong archive | Inspect `dataset\extracted`, or pass `--force-extract`; extraction auto-detects nested CSVs |
| `Only N eligible mathematical symbol classes were found` | Metadata parse or selection rule mismatch | Inspect `dataset\processed\symbol_metadata.csv` and `evaluation\graphs\class_distribution_all.png`; adjust the whitelists in `select_classes.py` |
| `Trained model not found at models\best_model.keras` | Flask started before training | Run `preprocessing\preprocess.py`, `training\train.py` and `training\evaluate.py` first; `/api/health` will report the exact error |
| Camera does not start | Permission denied, no camera, or HTTP on a non-localhost host | Allow camera access; use `http://localhost:5000` (HTTPS or localhost is required for MediaDevices); or use Canvas / Upload |
| `Image is blank or has no visible contrast` | Blank canvas, covered lens or uniform image | Draw a darker/larger symbol or choose a clearer photo |
| Upload returns 413 / 400 | File > 8 MB, wrong format, or corrupted image | Use PNG/JPG/JPEG under 8 MB containing a visible symbol |
| Low confidence on real handwriting | HASYv1 symbols are centred 32×32 ink images | Draw one symbol at a time, centred, with a dark stroke on a plain light background |


## Deployment (Render)

### Recommended settings
- Runtime: Python (use `runtime.txt`, Python 3.11 recommended)
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn backend.app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120`

### Notes
- The app listens on `0.0.0.0` and uses `PORT` (see `backend/app.py`).
- Model is loaded once at startup (`backend/app.py` / `backend/predictor.py`).
- Keep `models/model_50.keras` and `models/class_mapping_50.json` in the repo (required for inference).
- Do not commit datasets, virtual environments, debug captures, or backup model artifacts (see `.gitignore`).
- TensorFlow CPU inference + model loading can require substantial RAM on small Render instances; if startup fails with OOM, upgrade instance size or use a smaller model artifact.
