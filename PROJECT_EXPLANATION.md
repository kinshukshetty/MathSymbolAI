# MathSymbol AI — Project Explanation (Beginner-Friendly)

This document explains how the **current** MathSymbol AI project works, based on the actual files in this repository.  
It is written for a college team project presentation/viva.

> **Important note (current project state):** The active app uses a **50-class model** (`10 digits + 40 math symbols`) with `models/model_50.tflite` and `models/class_mapping_50.json`. Some older 75-class/HASY-era files and a few frontend/README text lines still exist in the project for reference/history. This document clearly separates what is active now vs. older/training/reference material.

---

## 0. Big Picture (What this project does)

MathSymbol AI lets a user draw/upload/capture one handwritten math symbol, sends that image to a Flask backend, preprocesses it the same way as training, runs a CNN model, and shows:
- predicted symbol
- symbol name
- LaTeX form
- confidence score (model score, not guaranteed correctness)
- top-3 predictions
- a special correction note in some `δ` (delta) vs `8` cases

---

## 1. Frontend (What the user sees and clicks)

### What the frontend does
The frontend is a simple web page (no React/Vue). It gives the user 3 input methods:
- **Canvas Drawing** (mouse/touch)
- **Webcam** capture
- **Image Upload** (PNG/JPG/JPEG)

After the user clicks **Recognise Symbol**, the frontend sends the image to the backend API (`/api/predict`) and displays the result.

### How HTML, CSS, and JavaScript are used
- **HTML** (`frontend/index.html`) creates the page structure: header, hero section, tabs, canvas/webcam/upload panels, result area, and footer.
- **CSS** (`frontend/css/style.css`) controls layout, colors, dark/light theme styling, responsive/mobile layout, buttons, cards, and result display.
- **JavaScript** (files in `frontend/js/`) adds behavior:
  - tab switching and theme toggle
  - drawing on canvas
  - webcam start/capture/stop
  - upload drag-drop/validation
  - sending image to backend
  - showing prediction result/errors

### How users draw, upload, or capture symbols
- **Draw:** `canvas.js` tracks pointer/mouse/touch events on `<canvas>`, stores strokes, supports pen/eraser/undo/clear, and exports a PNG blob.
- **Webcam:** `webcam.js` uses `navigator.mediaDevices.getUserMedia()` to start camera, captures a frame to a hidden canvas, and creates an image blob.
- **Upload:** `upload.js` accepts a selected or dropped file, checks type/size (PNG/JPG/JPEG, max 8 MB), shows preview, and keeps the file/blob for prediction.

### How prediction is displayed
`prediction.js` sends a `FormData` request with the image to `/api/predict`. Then it:
- shows the predicted symbol, name, LaTeX
- shows a confidence bar (percentage)
- shows top-3 alternatives
- shows an "uncertain" warning if backend marks prediction uncertain
- shows a special **"Correction applied"** badge/message when the backend corrects a `δ -> 8` case (and it shows original CNN top-3/original confidence info)
- shows friendly error messages for blank/invalid/server errors

### Frontend files (actual) and responsibilities
- `frontend/index.html` — Main webpage structure (sections, tabs, buttons, result panel, debug capture panel).
- `frontend/css/style.css` — All visual styling and responsive design (desktop/mobile), including canvas/touch behavior.
- `frontend/js/main.js` — Shared UI setup: theme toggle, nav/tabs, backend health check (`/api/health`), toast messages.
- `frontend/js/canvas.js` — Drawing logic (pen/eraser/brush/undo/clear), canvas preview, exports drawing as PNG blob.
- `frontend/js/webcam.js` — Camera logic (start/capture/retake/stop), permission/error handling, captured image blob.
- `frontend/js/upload.js` — Upload/drag-drop validation and preview, selected image blob handling.
- `frontend/js/prediction.js` — Calls `/api/predict`, renders result/top-3/errors, handles correction display; also can save debug capture via `/api/debug/capture`.

---

## 2. Data Collection and Processing (How data was prepared)

### Where the dataset comes from
The project uses dataset/preprocessing scripts for **HASYv1** and also includes a 50-class preparation flow that uses:
- **MNIST** for digits (`0-9`) (official MNIST train/test split is used in the 50-class preparation logic)
- **HASYv1** for math symbols (symbol images/metadata)

Evidence in code/files:
- `preprocessing/extract_dataset.py` downloads/extracts/verifies HASYv1 (Zenodo record 250239).
- `preprocessing/prepare_50.py` builds the approved 50-class source dataset using **MNIST digits + HASY symbols**.
- `models/class_mapping_50.json` notes: “Digits 0-9 use MNIST only. Math symbols use HASYv1 only.”

### What kind of images the datasets contain
- **HASYv1**: handwritten math symbol images (32x32 style symbol images) with metadata like symbol id/latex.
- **MNIST**: handwritten digit images (`0-9`) (standard digit dataset). In `prepare_50.py`, MNIST images are loaded and converted to the same preprocessing format.

### How images are cleaned and preprocessed
The project uses a **shared preprocessing pipeline** in `preprocessing/preprocess.py` (`preprocess_image()` and helpers). The same idea is used for training data preparation and for backend prediction inputs.

Main steps (actual code logic):
1. **Decode/load image** (supports file path or raw bytes; handles common formats; uses EXIF orientation handling for photos).
2. **Convert to grayscale** (including handling RGBA/background compositing when needed).
3. **Standardize polarity** so ink is bright on dark background (handles white-on-black / black-on-white cases).
4. **Background subtraction / cleanup** to reduce uneven lighting/noise (useful for webcam/photos).
5. **Ink mask / thresholding** and remove tiny specks (without aggressive erosion that would damage thin strokes).
6. **Crop around symbol** using bounding box (with small margin).
7. **Resize while preserving aspect ratio** (no stretching), then **center** on a fixed-size canvas.
8. **Pad** to final square canvas and **normalize pixel values** to `[0, 1]`.
9. Return model-ready tensor shape **`(32, 32, 1)`** (`float32`).

### How data is divided into train/validation/test
There are dataset split scripts/pipelines in the project (both older 75-class and 50-class flow exist):

- **50-class preparation (`preprocessing/prepare_50.py`)**:
  - Uses MNIST official split for digits (train/test comes from MNIST; train part is then split into train/val).
  - Uses stratified group split for HASY symbol classes (group-disjoint logic to reduce leakage).
  - Creates `X_train/y_train`, `X_val/y_val`, `X_test/y_test` and source arrays under `dataset/processed_50/`.
  - Saves split metadata (`split_manifest_50.json`).

- **Older/general training script (`training/train.py`)**:
  - Uses `StratifiedGroupKFold` (group-disjoint split) and saves split indices.
  - Notes in code/README mention group blocks/writer-group logic to reduce near-duplicate leakage.

### Data collection/processing files (actual) and what they do
- `preprocessing/extract_dataset.py` — Downloads/extracts/verifies HASYv1 archive and CSV/image files; creates verified labels/stats.
- `preprocessing/analyse_dataset.py` — Analyzes HASY metadata/counts and generates metadata summaries/plots.
- `preprocessing/select_classes.py` — Selects eligible math symbol classes (75-class selection flow) and writes selected class/mapping files.
- `preprocessing/prepare_50.py` — Builds the **approved 50-class** dataset (MNIST digits + HASY symbols), performs splits, saves processed arrays/manifests in `dataset/processed_50/`.
- `preprocessing/preprocess.py` — **Shared preprocessing core** (decode, grayscale, polarity normalization, crop/resize/center/pad/normalize). Also contains dataset preprocessing/visualization utilities.
- `models/class_mapping_50.json` — Final approved 50-class mapping (index, symbol, name, LaTeX, source/category metadata).
- `models/class_mapping.json` — Older 75-class mapping (reference/legacy).
- `dataset/processed_50/` — Processed 50-class arrays/manifests used by 50-class training/evaluation (folder exists in project).
- `dataset/processed/` — Older processed dataset artifacts (folder exists in project).

---

## 3. Model Training (How the AI model was trained)

### What is a CNN (simple explanation)
A **CNN (Convolutional Neural Network)** is a type of neural network that is good at understanding images.
It learns small visual patterns first (like edges/curves), then combines them into bigger patterns (like parts of symbols), and finally decides which class the image belongs to.

### Why we chose a CNN for handwritten symbol recognition
- Handwritten symbols are images/patterns.
- CNNs work well for image classification.
- This project needs to recognize visual differences between similar symbols (for example `+`, `-`, `×`, `÷`, `<`, `>`, `δ`, `8`).
- A custom CNN can be trained specifically for this symbol set.

### Basic structure of our model (actual project code)
There are two model-building/training scripts in the repo:
- `training/build_model.py` (75-class, older/general script)
- `training/train_50.py` (50-class active training script)

The **50-class training script (`training/train_50.py`)** builds a CNN with:
- **Input:** `32x32x1` grayscale image
- **Convolution blocks** (`Conv2D`) to detect visual features
- **Batch Normalization + ReLU** to stabilize and speed up learning
- **MaxPooling** to reduce size and keep important features
- **Dropout** to reduce overfitting
- **GlobalAveragePooling / Dense layers** for classification
- **Output layer:** `Dense(50, softmax)` for 50 symbol classes

It also uses **conservative augmentation** during training (small rotation/translation/zoom) and **no flips / no 90-degree rotations** (because that can change symbol meaning).

### How training, validation, and testing work
- **Training set:** model learns from these images.
- **Validation set:** checked during training to monitor performance and tune training behavior (e.g., early stopping / best checkpoint).
- **Test set:** final independent evaluation after training (not used for training).

In `training/train_50.py`:
- loads `X_train/y_train` and `X_val/y_val` from `dataset/processed_50/`
- does **not** load test data for training
- uses class weights / balancing based on training data only
- trains with callbacks like `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`
- saves training history and plots

In `training/evaluate_50.py`:
- loads `models/model_50.keras` and `dataset/processed_50/X_test.npy/y_test.npy`
- predicts on test set
- saves metrics/report/confusion matrix/per-class CSV

### How the trained model is saved
- 50-class trained Keras model: `models/model_50.keras`
- 75-class older model: `models/best_model.keras` (legacy/reference)

The production app now uses a converted LiteRT file for inference:
- `models/model_50.tflite` (active production inference model)

### How the 50 symbol classes are represented and mapped
`models/class_mapping_50.json` stores the class mapping used by the model/app.
Each class has:
- `index` (0 to 49) — model output position
- `symbol` (e.g., `8`, `δ`, `+`)
- `name` (human-readable name)
- `latex` (LaTeX representation)
- source/category metadata

This mapping is loaded by the backend and used to convert model output probabilities into readable predictions.

### Training/model/evaluation files (actual) and purpose
- `training/build_model.py` — Builds/compiles a custom CNN (75-class architecture script).
- `training/train.py` — Older 75-class training pipeline (group split, class weights, callbacks, saves history/model).
- `training/train_50.py` — **50-class training script** (MNIST+HASY prepared data, augmentation, balancing/class weights, saves `model_50.keras` and history/plots).
- `training/evaluate.py` — Evaluates older 75-class model on test split and saves reports/metrics/confusion matrices.
- `training/evaluate_50.py` — Evaluates 50-class model and saves metrics/report/confusion matrix/per-class and priority-symbol results.
- `training/plots.py` — Plot helper(s) used by training/evaluation scripts.
- `models/model_50.keras` — Trained 50-class Keras source model (kept for reference/rollback/conversion source).
- `models/model_50.tflite` — Converted 50-class LiteRT/TFLite model used by production backend.
- `models/class_mapping_50.json` — Active 50-class index-to-symbol mapping.
- `models/best_model.keras` — Older 75-class trained model (legacy/reference).
- `models/class_mapping.json` — Older 75-class mapping (legacy/reference).
- `evaluation/metrics_50.json` — 50-class evaluation metrics summary.
- `evaluation/classification_report_50.txt` — 50-class classification report.
- `evaluation/confusion_matrix_50.png` — 50-class confusion matrix (counts).
- `evaluation/confusion_matrix_50_normalized.png` — 50-class confusion matrix (normalized).
- `evaluation/history_50.json` — 50-class training history.
- `evaluation/training_log_50.csv` — 50-class training log.

---

## 4. Backend (How prediction requests are handled)

### Why we use Flask
Flask is a lightweight Python web framework. It is simple and good for this project because we only need:
- serve frontend files
- provide a few API endpoints
- load the model once
- accept image uploads and return JSON predictions

### How the backend receives images from the frontend
`backend/app.py` creates the Flask app and exposes endpoints:
- `GET /` serves `frontend/index.html`
- `GET /api/health` returns model/backend status
- `GET /api/classes` returns class mapping/classes
- `POST /api/predict` accepts image input and returns prediction JSON
- `POST /api/debug/capture` saves debug capture artifacts (diagnostic endpoint)

For `/api/predict`, the backend accepts image data as:
- multipart form-data (`image` file) — used by frontend
- JSON/base64 data URL
- raw image bytes

It also checks file type/size limits (PNG/JPG/JPEG, max size configured in backend config).

### How the image is preprocessed before prediction
`backend/predictor.py` calls preprocessing functions from `preprocessing/preprocess.py`:
- `decode_image(...)`
- `preprocess_to_batch(...)` (which uses the same preprocessing pipeline)

This keeps training and prediction preprocessing consistent (very important for CNN accuracy).

### How the trained model produces prediction and confidence
`backend/predictor.py` (`SymbolPredictor`) does this:
1. Load model once at startup (`load()`), not on every request.
2. Load class mapping (`class_mapping_50.json`) and validate compatibility (50 outputs vs 50 classes).
3. Preprocess input image into `(1, 32, 32, 1)`.
4. Run inference using LiteRT interpreter (`predict()` on adapter).
5. Read output probabilities (50 values).
6. Pick top class (highest probability) and convert to percentage confidence.

### How top-3 alternatives are generated
The predictor sorts probabilities in descending order and takes the top 3 indices.
It returns them as `alternatives` with symbol/name/latex/confidence.

### How the special 8-versus-δ correction logic works (still present)
Yes, it is still present in `backend/predictor.py`.

What it does (simple version):
- The model sometimes confuses handwritten **`8`** with **Greek delta `δ`**.
- After normal prediction, a conservative guard checks only this risky case.
- It may correct `δ -> 8` **only when strong shape evidence supports `8`** and `8` is also plausible.
- If evidence is weak/ambiguous, it **does not force correction** (abstains).

Important safety/traceability behavior:
- original prediction is kept (`original_prediction`, `original_alternatives`)
- correction metadata is returned (`correction`)
- final shown prediction may be corrected
- probabilities are not redistributed/faked

The frontend displays a "Correction applied" badge and explanation when this happens.

### How the backend sends the result back to frontend
Flask returns JSON from `/api/predict`, for example including:
- `success`
- `prediction` (final prediction)
- `alternatives` (top-3)
- `original_prediction`
- `original_alternatives`
- `correction`
- `uncertain`, `warning`, `confidence_note`

The frontend JavaScript reads this JSON and updates the result UI.

### Backend/supporting files (actual) and purpose
- `backend/app.py` — Flask app, routes (`/`, `/api/health`, `/api/classes`, `/api/predict`, `/api/debug/capture`), request validation, JSON responses.
- `backend/predictor.py` — Model loading and inference logic (LiteRT interpreter), preprocessing call, top-3 prediction, 8-vs-δ correction guard.
- `backend/config.py` — Paths/settings (model path, mapping path, upload limits, thresholds, frontend path).
- `preprocessing/preprocess.py` — Shared preprocessing used by backend inference (and dataset utilities).
- `models/model_50.tflite` — Active production model used by backend.
- `models/class_mapping_50.json` — Active class labels/mapping used by backend.
- `backend/*_backup.py` — Backup copies of backend files (reference/rollback; not used by Flask app).

---

## 5. Deployment-Compatible Changes (Render / low-memory hosting)

### Why the original TensorFlow/Keras runtime was problematic
The original production path used TensorFlow/Keras runtime for inference. Full TensorFlow can be heavy for small/free hosting environments (large install, more RAM usage, slower startup). On Render free-tier style limits (512 MB), this can cause memory pressure or OOM problems.

### Why we converted `.keras` to `.tflite`
We converted the trained Keras model to a TensorFlow Lite / LiteRT model (`.tflite`) so the app can run inference with a lighter runtime.

- Source (kept): `models/model_50.keras`
- Production model (active): `models/model_50.tflite`

This keeps the trained model knowledge but uses a lighter inference format/runtime.

### How LiteRT is used for inference (without importing full TensorFlow in production)
In `backend/predictor.py`:
- the code tries to load `ai_edge_litert.interpreter.Interpreter` first
- falls back to `tflite_runtime` only if needed
- only then tries TensorFlow Lite fallback if needed

This means production inference is designed to run with **LiteRT** and not require importing full TensorFlow in normal production.

### Purpose of `requirements.txt` and `requirements-dev.txt`
- `requirements.txt` — **Production/runtime dependencies** (Flask, gunicorn, ai-edge-litert, numpy, opencv, Pillow). No full TensorFlow.
- `requirements-dev.txt` — **Development/training/evaluation dependencies** (includes TensorFlow, matplotlib, pandas, scikit-learn, seaborn, etc.).

### Purpose of Gunicorn, Procfile, runtime.txt, `.python-version`
- `Procfile` — Tells Render/start command how to run the app with Gunicorn:
  - `web: gunicorn backend.app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120`
- `runtime.txt` — Pins Python version for deployment (`python-3.11.11`).
- `.python-version` — Also pins Python version (`3.11.11`) for platforms/tools that read it.
- **Gunicorn** — Production WSGI server for Flask (better than Flask dev server for deployment).

### Other actual deployment-related changes present
- `backend/app.py` already supports `PORT` environment variable and binds `0.0.0.0` for hosting.
- `backend/config.py` points to `model_50.tflite` for production.
- `preprocessing/preprocess.py` imports `pandas` only inside dataset-prep/visualization functions (so production inference/import does not require pandas).
- `.gitignore` excludes local datasets, caches, debug captures, backups, venvs, etc. (deployment/repo hygiene).

### Difference between original training environment and lighter production inference environment
- **Training environment (dev/heavier):**
  - Uses Keras/TensorFlow training scripts (`training/train_50.py` etc.)
  - May use pandas/matplotlib/sklearn/seaborn
  - Produces/saves/evaluates `.keras` model and reports

- **Production inference environment (lighter):**
  - Uses Flask + LiteRT (`.tflite`) for prediction only
  - No training, no dataset generation, no TensorFlow required in normal runtime path
  - Loads model once and serves predictions through API

---

## 6. Complete Working Flow (User draws symbol -> final prediction)

1. User opens the website (`frontend/index.html` served by Flask).
2. User chooses one input method: Draw / Webcam / Upload.
3. Frontend JavaScript collects the image (canvas PNG, webcam capture, or uploaded file).
4. User clicks **Recognise Symbol**.
5. `frontend/js/prediction.js` sends the image to `POST /api/predict` as form-data.
6. `backend/app.py` receives the request, validates image type/size, and passes bytes to predictor.
7. `backend/predictor.py` decodes and preprocesses the image using `preprocessing/preprocess.py` (same style pipeline, 32x32 normalized input).
8. LiteRT interpreter runs the `model_50.tflite` model and outputs 50 class probabilities.
9. Predictor selects top-3 classes and builds readable labels using `models/class_mapping_50.json`.
10. Predictor applies conservative 8-vs-δ correction rule only when needed (otherwise keeps original result).
11. Backend returns JSON result (final prediction, original prediction, top-3, correction info, warning/uncertainty).
12. Frontend displays the symbol, name, LaTeX, confidence, top-3 alternatives, and correction/uncertainty messages to the user.

---

## Quick file map (most important ones)

### Frontend (UI)
- `frontend/index.html`, `frontend/css/style.css`, `frontend/js/main.js`, `frontend/js/canvas.js`, `frontend/js/webcam.js`, `frontend/js/upload.js`, `frontend/js/prediction.js`

### Backend (prediction API)
- `backend/app.py`, `backend/predictor.py`, `backend/config.py`

### Shared preprocessing / dataset prep
- `preprocessing/preprocess.py`, `preprocessing/prepare_50.py`, `preprocessing/extract_dataset.py`, `preprocessing/analyse_dataset.py`, `preprocessing/select_classes.py`

### Training / evaluation
- `training/train_50.py`, `training/evaluate_50.py`, `training/build_model.py`, `training/train.py`, `training/evaluate.py`

### Model/mapping (active)
- `models/model_50.tflite`, `models/model_50.keras`, `models/class_mapping_50.json`

### Deployment
- `requirements.txt`, `requirements-dev.txt`, `Procfile`, `runtime.txt`, `.python-version`, `.gitignore`

---

## Notes / small things to mention in viva (honest and useful)
- The project contains both **older 75-class/HASY-only** materials and the **active 50-class MNIST+HASY** implementation. The running backend is configured for the 50-class files.
- Some static frontend text still mentions “75”/HASY in places, but the health check and active model/mapping are 50-class.
- The backend includes a debug capture endpoint for investigation (`/api/debug/capture`), which is useful for debugging real input issues without changing training.
- Confidence is a model score, not a guarantee that the prediction is correct.
