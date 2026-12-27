"""Flask application for MathSymbol AI.

Endpoints:
    GET  /              Serve the frontend
    GET  /api/health    Backend + model availability
    GET  /api/classes   The 75 recognised mathematical symbols
    POST /api/predict   Accept an image and return top-3 CNN predictions

Model loading happens once at startup in create_app(); routes never retrain or
reload the model. Inference lives in backend/predictor.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import (  # noqa: E402
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    FRONTEND_DIR,
    MAX_UPLOAD_BYTES,
    MODEL_PATH,
    CLASS_MAPPING_PATH,
)
from predictor import ModelNotLoadedError, SymbolPredictor  # noqa: E402

PREPROCESSING_DIR = FRONTEND_DIR.parent / "preprocessing"
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))
from preprocess import BlankImageError  # noqa: E402


def create_app() -> Flask:
    """Build the Flask app and load the trained model once at startup."""
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + (512 * 1024)

    predictor = None
    load_error = None
    try:
        predictor = SymbolPredictor.load(model_path=MODEL_PATH, mapping_path=CLASS_MAPPING_PATH)
        backend = getattr(predictor, 'backend_name', 'unknown')
        print(f"MathSymbol AI: loaded model ({backend}) with {predictor.num_classes} classes from {MODEL_PATH.name}.")
    except Exception as error:  # Keep Flask alive so /api/health can report it.
        load_error = str(error)
        print(f"MathSymbol AI: model load failed -> {load_error}", file=sys.stderr)

    app.extensions["predictor"] = predictor
    app.extensions["model_load_error"] = load_error

    # ------------------------------------------------------------------
    # Frontend static files
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.route("/css/<path:filename>")
    def serve_css(filename: str):
        return send_from_directory(FRONTEND_DIR / "css", filename)

    @app.route("/js/<path:filename>")
    def serve_js(filename: str):
        return send_from_directory(FRONTEND_DIR / "js", filename)

    @app.route("/assets/<path:filename>")
    def serve_assets(filename: str):
        return send_from_directory(FRONTEND_DIR / "assets", filename)

    # ------------------------------------------------------------------
    # API endpoints
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def health():
        if predictor is None:
            return jsonify({
                "status": "unavailable",
                "model_loaded": False,
                "num_classes": 0,
                "error": load_error,
            }), 503
        return jsonify({
            "status": "ok",
            "model_loaded": True,
            "num_classes": predictor.num_classes,
            "message": "Backend and trained CNN are ready.",
        }), 200

    @app.route("/api/classes", methods=["GET"])
    def classes():
        if predictor is None:
            return jsonify({
                "success": False,
                "error": load_error or "Trained model is not available.",
            }), 503
        return jsonify({
            "success": True,
            "num_classes": predictor.num_classes,
            "classes": predictor.classes,
        }), 200

    def _extract_payload():
        """Return image bytes from multipart upload, JSON data URL, or raw body."""
        if "image" in request.files:
            uploaded = request.files["image"]
            filename = uploaded.filename or ""
            extension = Path(filename).suffix.lower().lstrip(".")
            if extension and extension not in ALLOWED_EXTENSIONS:
                raise BlankImageError("Only PNG, JPG and JPEG images are supported.")
            mime = (uploaded.mimetype or "").lower()
            if mime and mime not in ALLOWED_MIME_TYPES and not mime.startswith("image/"):
                raise BlankImageError("Uploaded file is not a supported image type.")
            raw = uploaded.read(MAX_UPLOAD_BYTES + 1)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise RequestEntityTooLarge("Image exceeds the 8 MB upload limit.")
            return raw

        if request.is_json:
            payload = request.get_json(silent=True) or {}
            data_url = payload.get("image")
            if not isinstance(data_url, str) or not data_url.strip():
                raise BlankImageError("No image provided in the JSON request.")
            raw = SymbolPredictor.extract_image_bytes(data_url)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise RequestEntityTooLarge("Image exceeds the 8 MB upload limit.")
            return raw

        content_type = (request.content_type or "").lower()
        if content_type.startswith("image/"):
            raw = request.get_data(cache=False)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise RequestEntityTooLarge("Image exceeds the 8 MB upload limit.")
            return raw

        raise BlankImageError("Send an image as form-data ('image'), a base64 data URL, or raw image bytes.")

    @app.route("/api/predict", methods=["POST"])
    def predict():
        if predictor is None:
            return jsonify({
                "success": False,
                "error": load_error or "Trained model is not available.",
            }), 503
        try:
            image_bytes = _extract_payload()
            if not image_bytes:
                return jsonify({"success": False, "error": "Empty image file."}), 400
            result = predictor.predict_bytes(image_bytes)
            return jsonify(result), 200
        except RequestEntityTooLarge:
            return jsonify({"success": False, "error": "Image is too large (maximum 8 MB)."}), 413
        except BlankImageError as error:
            return jsonify({"success": False, "error": str(error)}), 400
        except ModelNotLoadedError as error:
            return jsonify({"success": False, "error": str(error)}), 503
        except Exception as error:
            app.logger.exception("Prediction failed")
            return jsonify({
                "success": False,
                "error": "The model could not process this image. Please try another one.",
                "detail": str(error),
            }), 500

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_error):
        return jsonify({"success": False, "error": "Upload exceeds the maximum size limit."}), 413

    @app.route("/api/debug/capture", methods=["POST"])
    def debug_capture():
        """Save a diagnostic capture (original + preprocessed + prediction). Read-only/debug only.

        Does NOT retrain, does NOT modify model/mapping, and does NOT change prediction logic.
        Uses the same decode/preprocess functions as /api/predict.
        """
        try:
            image_bytes = _extract_payload()
            if not image_bytes:
                return jsonify({"success": False, "error": "Empty image file."}), 400

            source = str(request.form.get("source", "unknown")).strip().lower() or "unknown"
            intended_label = str(request.form.get("intended_label", "")).strip()
            prediction_json_raw = request.form.get("prediction_json", "")
            prediction_payload = None
            if prediction_json_raw:
                try:
                    import json as _json
                    prediction_payload = _json.loads(prediction_json_raw)
                except Exception:
                    prediction_payload = {"raw": prediction_json_raw}

            # Preprocess using the SAME existing functions (no logic changes).
            from preprocess import decode_image, preprocess_image
            image = decode_image(image_bytes)
            pre = preprocess_image(image)  # (32,32,1) float32 [0,1]

            # Build diagnostic artifacts.
            import base64
            import io
            import json as _json
            from datetime import datetime, timezone

            import numpy as np
            from PIL import Image, ImageDraw, ImageFont

            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            safe_source = "".join(ch for ch in source if ch.isalnum() or ch in ("-", "_"))[:20] or "unknown"
            out_dir = (FRONTEND_DIR.parent / "evaluation" / "debug_captures" / f"{ts}_{safe_source}")
            out_dir.mkdir(parents=True, exist_ok=False)

            # 1) Original image bytes (exact as received).
            original_path = out_dir / "original.png"
            raw_path = out_dir / "original_input.bin"
            raw_path.write_bytes(image_bytes)
            try:
                orig_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
            except Exception:
                arr = image
                if arr.ndim == 2:
                    orig_img = Image.fromarray(arr.astype("uint8"), mode="L").convert("RGBA")
                elif arr.shape[2] == 4:
                    orig_img = Image.fromarray(arr[:, :, [2, 1, 0, 3]].astype("uint8"), mode="RGBA")
                else:
                    orig_img = Image.fromarray(arr[:, :, ::-1].astype("uint8"), mode="RGB").convert("RGBA")
            orig_img.save(original_path)

            # 2) Preprocessed 32x32 (actual model input).
            pre_u8 = (np.clip(pre[:, :, 0], 0, 1) * 255).astype("uint8")
            pre_img = Image.fromarray(pre_u8, mode="L")
            pre_path = out_dir / "preprocessed_32x32.png"
            pre_img.save(pre_path)
            np.save(out_dir / "preprocessed_32x32.npy", pre.astype(np.float32))

            # 3) Comparison image (side-by-side).
            left = orig_img.convert("RGB").resize((280, 280), Image.Resampling.LANCZOS)
            middle = pre_img.resize((280, 280), Image.Resampling.NEAREST).convert("RGB")
            panel_w = 460
            canvas = Image.new("RGB", (280 + 280 + panel_w, 280), (255, 255, 255))
            canvas.paste(left, (0, 0))
            canvas.paste(middle, (280, 0))
            draw = ImageDraw.Draw(canvas)
            try:
                font = ImageFont.load_default()
            except Exception:
                font = None
            draw.text((10, 260), "Original (exact input)", fill=(20, 20, 20), font=font)
            draw.text((290, 260), "Preprocessed 32x32 (model input)", fill=(20, 20, 20), font=font)

            lines = ["Top-3 predictions:"]
            alts = (prediction_payload or {}).get("alternatives") if isinstance(prediction_payload, dict) else None
            pred = (prediction_payload or {}).get("prediction") if isinstance(prediction_payload, dict) else None
            if isinstance(alts, list) and alts:
                for i, a in enumerate(alts[:3], start=1):
                    sym = a.get("symbol", "?")
                    name = a.get("name", "")
                    conf = a.get("confidence", "")
                    lines.append(f"{i}. {sym}  {name}  ({conf}%)")
            elif isinstance(pred, dict):
                lines.append(f"1. {pred.get('symbol','?')}  {pred.get('name','')}  ({pred.get('confidence','')}%)")
            else:
                lines.append("(prediction payload not provided)")
            if intended_label:
                lines.append("")
                lines.append(f"Intended label: {intended_label}")
            lines.append("")
            lines.append(f"Source: {source}")
            lines.append(f"Saved: {out_dir.name}")

            y = 12
            for line in lines:
                draw.text((570, y), str(line), fill=(20, 20, 20), font=font)
                y += 18

            comparison_path = out_dir / "comparison.png"
            canvas.save(comparison_path)

            # 4) Metadata
            meta = {
                "timestamp_utc": ts,
                "source": source,
                "intended_label": intended_label,
                "files": {
                    "original_png": str(original_path),
                    "original_input_bytes": str(raw_path),
                    "preprocessed_32x32_png": str(pre_path),
                    "preprocessed_32x32_npy": str(out_dir / "preprocessed_32x32.npy"),
                    "comparison_png": str(comparison_path),
                },
                "prediction": prediction_payload,
                "note": "Diagnostic capture only. Not used for training/validation/test.",
            }
            (out_dir / "meta.json").write_text(_json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            # Return comparison for immediate UI display.
            buf = io.BytesIO()
            canvas.save(buf, format="PNG")
            comparison_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            return jsonify({
                "success": True,
                "message": "Debug capture saved.",
                "capture_dir": str(out_dir),
                "comparison_png_base64": comparison_b64,
                "files": meta["files"],
            }), 200
        except RequestEntityTooLarge:
            return jsonify({"success": False, "error": "Image is too large (maximum 8 MB)."}), 413
        except BlankImageError as error:
            return jsonify({"success": False, "error": str(error)}), 400
        except Exception as error:
            app.logger.exception("Debug capture failed")
            return jsonify({"success": False, "error": "Could not save debug capture.", "detail": str(error)}), 500

    @app.errorhandler(404)
    def handle_not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "API endpoint not found."}), 404
        return send_from_directory(FRONTEND_DIR, "index.html"), 404

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
