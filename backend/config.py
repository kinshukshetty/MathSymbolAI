"""Central paths and limits shared by the Flask backend."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODELS_DIR = PROJECT_ROOT / "models"
# Active production model (50-class LiteRT/TFLite, converted from model_50.keras).
# Original trained Keras model is preserved as:
#   models/model_50.keras (active 50-class source model)
#   models/best_model.keras + models/class_mapping.json (original 75-class)
# and also backed up under models/backup_75/ and evaluation/backup_75/.
MODEL_PATH = MODELS_DIR / "model_50.tflite"
KERAS_MODEL_PATH = MODELS_DIR / "model_50.keras"  # preserved reference/rollback source
CLASS_MAPPING_PATH = MODELS_DIR / "class_mapping_50.json"

# Upload validation: 8 MB is generous for a phone photo but blocks abuse.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg"}

# Confidence below this (or a very narrow top-2 margin) triggers an "uncertain"
# hint in the UI. It is NOT a claimed correctness probability.
CONFIDENCE_THRESHOLD = 0.25
TOP2_MARGIN_THRESHOLD = 0.08
TOP_K = 3
