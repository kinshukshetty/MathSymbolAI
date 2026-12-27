"""Isolated model loading and inference logic (no Flask code here).

The trained Keras model and class mapping are loaded ONCE when the application
starts. Every prediction reuses the exact same preprocessing function as the
training pipeline (preprocessing/preprocess.py).
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import threading

def _load_interpreter(model_path: Path):
    """Load a TFLite/LiteRT interpreter without importing full TensorFlow when possible."""
    errors = []
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path)), 'ai_edge_litert'
    except Exception as e:
        errors.append(f'ai_edge_litert: {e}')
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path)), 'tflite_runtime'
    except Exception as e:
        errors.append(f'tflite_runtime: {e}')
    try:
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path)), 'tensorflow.lite (fallback)'
    except Exception as e:
        errors.append(f'tensorflow.lite: {e}')
    raise ModelNotLoadedError('No LiteRT/TFLite interpreter available. ' + ' | '.join(errors))


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING_DIR = PROJECT_ROOT / "preprocessing"
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))

from preprocess import BlankImageError, decode_image, preprocess_to_batch  # noqa: E402

from config import (  # noqa: E402
    CLASS_MAPPING_PATH,
    CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    TOP2_MARGIN_THRESHOLD,
    TOP_K,
)

# Conservative post-prediction guard for a known real-canvas confusion:
# handwritten digit "8" is sometimes predicted as Greek delta (δ).
# Correction is applied ONLY with strong evidence; otherwise abstain.
DELTA_INDEX = 34
EIGHT_INDEX = 8
EIGHT_DELTA_MIN_RATIO = 0.95      # top-half / bottom-half ink mass
EIGHT_DELTA_MIN_TOP3BOT3 = 0.90   # top-third / bottom-third ink mass
EIGHT_DELTA_MIN_FILL = 0.25       # bbox fill ratio (rejects empty/degenerate)


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is attempted without a trained model."""


class _TFLiteModelAdapter:
    """Small adapter exposing a Keras-like predict() for the LiteRT/TFLite interpreter."""

    def __init__(self, interpreter, input_details: list[dict], output_details: list[dict], lock: threading.Lock):
        self.interpreter = interpreter
        self.input_details = input_details
        self.output_details = output_details
        self.lock = lock
        self.input_index = int(input_details[0]["index"])
        self.output_index = int(output_details[0]["index"])
        self.input_shape = tuple(int(x) for x in input_details[0]["shape"])
        self.output_shape = tuple(int(x) for x in output_details[0]["shape"])

    def predict(self, x: np.ndarray, batch_size: int = 1, verbose: int = 0) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 4:
            raise ValueError(f"Expected 4D input (N,H,W,C), got shape {arr.shape}")
        outputs = []
        with self.lock:
            for i in range(arr.shape[0]):
                sample = arr[i:i+1].astype(np.float32)
                # Resize only when needed (keeps expected fixed shape for normal case).
                expected = tuple(int(v) for v in self.input_details[0]["shape"])
                if tuple(sample.shape) != expected:
                    self.interpreter.resize_tensor_input(self.input_index, list(sample.shape))
                    self.interpreter.allocate_tensors()
                    # refresh details after resize
                    self.input_details = self.interpreter.get_input_details()
                    self.output_details = self.interpreter.get_output_details()
                    self.input_index = int(self.input_details[0]["index"])
                    self.output_index = int(self.output_details[0]["index"])
                self.interpreter.set_tensor(self.input_index, sample)
                self.interpreter.invoke()
                out = np.asarray(self.interpreter.get_tensor(self.output_index))
                outputs.append(out[0] if out.ndim > 1 else out)
        return np.asarray(outputs, dtype=np.float32)


class SymbolPredictor:
    """Thin wrapper around the saved LiteRT/TFLite model and its permanent class mapping."""

    def __init__(self, model: _TFLiteModelAdapter, mapping: dict, *, model_path: Path, backend_name: str = "litert") -> None:
        self.model = model  # adapter with predict(); keeps compatibility with existing tests/scripts
        self.interpreter = model.interpreter
        self.mapping = mapping
        self.classes: list[dict] = mapping["classes"]
        self.num_classes = int(mapping["num_classes"])
        self.model_path = Path(model_path)
        self.backend_name = backend_name

    @classmethod
    def load(cls, model_path: Path = MODEL_PATH, mapping_path: Path = CLASS_MAPPING_PATH):
        """Load the saved .tflite model and class_mapping.json exactly once."""
        if not model_path.is_file():
            raise ModelNotLoadedError(
                f"Trained model not found at {model_path}. "
                "Run the conversion/training pipeline before starting Flask."
            )
        if not mapping_path.is_file():
            raise ModelNotLoadedError(
                f"Class mapping not found at {mapping_path}. "
                "Run preprocessing/select_classes.py first."
            )
        with open(mapping_path, "r", encoding="utf-8") as handle:
            mapping = json.load(handle)

        classes = mapping.get("classes", [])
        num_classes = int(mapping.get("num_classes", len(classes)))
        if num_classes != len(classes) or num_classes <= 0:
            raise ModelNotLoadedError(
                "Class mapping is invalid: num_classes does not match classes list."
            )

        interpreter, backend_name = _load_interpreter(model_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        if not input_details or not output_details:
            raise ModelNotLoadedError("LiteRT model has missing input/output tensor details.")

        in_shape = tuple(int(v) for v in input_details[0].get("shape", []))
        out_shape = tuple(int(v) for v in output_details[0].get("shape", []))
        # Validate expected model contract.
        if len(in_shape) != 4 or in_shape[1:] != (32, 32, 1):
            raise ModelNotLoadedError(f"Unexpected LiteRT input shape {in_shape}; expected (*, 32, 32, 1).")
        if len(out_shape) != 2 or int(out_shape[-1]) != num_classes:
            raise ModelNotLoadedError(
                f"Model/mapping mismatch: LiteRT outputs {out_shape[-1] if out_shape else '?'} classes but mapping defines {num_classes}. "
                "Refusing to start with an incompatible pair."
            )
        adapter = _TFLiteModelAdapter(interpreter, input_details, output_details, threading.Lock())
        return cls(adapter, mapping, model_path=model_path, backend_name=backend_name)

    @staticmethod
    def extract_image_bytes(raw_body: str | bytes) -> bytes:
        """Accept raw image bytes or a base64 data URL from the browser."""
        if isinstance(raw_body, bytes):
            return raw_body
        if not isinstance(raw_body, str):
            raise BlankImageError("Unsupported image payload.")
        match = re.match(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.*)$", raw_body.strip(), re.S)
        encoded = match.group(1) if match else raw_body.strip()
        try:
            return base64.b64decode(encoded, validate=True)
        except (ValueError, base64.binascii.Error) as error:
            raise BlankImageError("Invalid base64 image data.") from error

    def _class_summary(self, index: int, confidence: float) -> dict:
        entry = self.classes[int(index)]
        return {
            "index": int(index),
            "symbol": entry.get("symbol", ""),
            "latex": entry.get("latex", ""),
            "name": entry.get("name", ""),
            "confidence": round(float(confidence) * 100.0, 2),
        }

    @staticmethod
    def _shape_features(preprocessed: np.ndarray) -> dict:
        """Compute simple shape cues from the 32x32 preprocessed image (debug/guard only)."""
        img = np.asarray(preprocessed, dtype=np.float32)
        if img.ndim == 3:
            img = img[:, :, 0]
        mask = img > 0.05
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return {"ink_pixels": 0, "ratio": 0.0, "top3bot3": 0.0, "fill": 0.0, "aspect": 0.0}
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        h = max(1, y1 - y0 + 1)
        w = max(1, x1 - x0 + 1)
        mid = int((y0 + y1) / 2)
        top_mass = float(img[: mid + 1].sum())
        bot_mass = float(img[mid + 1 :].sum())
        third = max(1, int(h / 3))
        top3_mass = float(img[y0 : y0 + third].sum())
        bot3_mass = float(img[max(y0, y1 - third + 1) : y1 + 1].sum())
        return {
            "ink_pixels": int(len(ys)),
            "ratio": float(top_mass / (bot_mass + 1e-9)),
            "top3bot3": float(top3_mass / (bot3_mass + 1e-9)),
            "fill": float(len(ys) / (h * w)),
            "aspect": float(w / h),
        }

    @classmethod
    def _maybe_correct_8_vs_delta(cls, preprocessed: np.ndarray, probabilities: np.ndarray, ranked_indices: list[int]) -> dict:
        """Conservative post-prediction correction for handwritten 8 misread as delta.

        Returns debug metadata. Never modifies model weights/mapping/preprocessing.
        Correction is only applied when delta is top-1, 8 is also plausible (top-3),
        and shape cues support an "8-like" balanced two-lobed form over a delta-like
        top-heavy form. Otherwise abstains.
        """
        info = {
            "applied": False,
            "rule": "8_vs_delta_conservative_v1",
            "reason": "not_applicable",
            "original_top1_index": int(ranked_indices[0]) if ranked_indices else None,
        }
        if not ranked_indices or int(ranked_indices[0]) != DELTA_INDEX:
            return info

        top3 = [int(i) for i in ranked_indices[:3]]
        has_eight = EIGHT_INDEX in top3
        features = cls._shape_features(preprocessed)
        info["features"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in features.items()}
        info["eight_in_top3"] = has_eight
        info["delta_prob"] = float(probabilities[DELTA_INDEX])
        info["eight_prob"] = float(probabilities[EIGHT_INDEX])

        if not has_eight:
            info["reason"] = "abstain_eight_not_in_top3"
            return info

        ratio_ok = features["ratio"] >= EIGHT_DELTA_MIN_RATIO
        top3_ok = features["top3bot3"] >= EIGHT_DELTA_MIN_TOP3BOT3
        fill_ok = features["fill"] >= EIGHT_DELTA_MIN_FILL
        info["checks"] = {
            "ratio_ge_min": ratio_ok,
            "top3bot3_ge_min": top3_ok,
            "fill_ge_min": fill_ok,
            "min_ratio": EIGHT_DELTA_MIN_RATIO,
            "min_top3bot3": EIGHT_DELTA_MIN_TOP3BOT3,
            "min_fill": EIGHT_DELTA_MIN_FILL,
        }

        if ratio_ok and top3_ok and fill_ok:
            info["applied"] = True
            info["reason"] = "delta_top1_but_shape_supports_8_and_8_in_top3"
            return info

        info["reason"] = "abstain_shape_not_strongly_8_like"
        return info

    def predict_bytes(self, image_bytes: bytes) -> dict:
        """Decode, preprocess and classify one image; return structured results."""
        image = decode_image(image_bytes)
        tensor = preprocess_to_batch(image)
        probabilities = self.model.predict(tensor, batch_size=1, verbose=0)[0]
        probabilities = np.asarray(probabilities, dtype=np.float64)

        # Normalise defensively in case of numerical drift, then take top 3.
        total = float(probabilities.sum())
        if total > 0:
            probabilities /= total
        top_k = min(TOP_K, len(probabilities))
        top_indices = [int(i) for i in np.argsort(probabilities)[::-1][:top_k]]

        alternatives = [
            self._class_summary(int(index), probabilities[int(index)])
            for index in top_indices
        ]
        original_prediction = dict(alternatives[0])
        original_alternatives = [dict(a) for a in alternatives]

        best = float(probabilities[int(top_indices[0])])
        second = float(probabilities[int(top_indices[1])]) if len(top_indices) > 1 else 0.0
        uncertain = bool(best < CONFIDENCE_THRESHOLD or (best - second) < TOP2_MARGIN_THRESHOLD)

        # Conservative post-prediction correction (debuggable, reversible).
        correction = self._maybe_correct_8_vs_delta(tensor[0], probabilities, top_indices)
        final_prediction = dict(original_prediction)
        final_alternatives = [dict(a) for a in original_alternatives]
        warning = (
            f"Low confidence: the symbol may be unclear or outside the {self.num_classes}-class scope. "
            "Try drawing it larger and more clearly."
            if uncertain else None
        )
        if correction.get("applied") and EIGHT_INDEX < len(probabilities):
            final_prediction = self._class_summary(EIGHT_INDEX, probabilities[EIGHT_INDEX])
            final_prediction["corrected_from"] = "delta_heuristic_8_shape"
            # Keep original top-3 visible; also expose 8 as final prediction.
            warning = (
                (warning + " " if warning else "")
                + "Post-prediction correction applied: delta-like output was corrected to 8 based on shape evidence; original prediction retained in debug fields."
            )

        return {
            "success": True,
            "prediction": final_prediction,
            "alternatives": final_alternatives,
            "original_prediction": original_prediction,
            "original_alternatives": original_alternatives,
            "correction": correction,
            "uncertain": uncertain,
            "confidence_note": (
                "Model confidence is a measure of the network's output score, "
                "not a guaranteed probability of correctness."
            ),
            "warning": warning,
        }
