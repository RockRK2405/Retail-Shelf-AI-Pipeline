"""Detection microservice.

Exposes the detection block over HTTP so it can be scaled (and given GPUs)
independently of the rest of the pipeline.

    GET  /health   -> readiness plus the loaded model name
    POST /detect   -> {"image_b64": "...", "confidence": 0.25} -> DetectionResult
"""
from __future__ import annotations

from typing import Any

from flask import Flask, Response, jsonify, request

from app.common.config import get_settings
from app.common.errors import InvalidImageError
from app.common.logging import configure_logging, get_logger
from app.common.service import (
    install_error_handlers,
    install_request_context,
    register_health,
)
from app.common.utils import decode_image_b64, parse_float_param
from app.detector.detector import get_detector

logger = get_logger(__name__)

SERVICE_NAME = "detector"


def create_app() -> Flask:
    settings = get_settings()
    configure_logging(SERVICE_NAME, settings.log_level, settings.log_json)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_image_bytes * 3  # base64 overhead

    install_request_context(app, SERVICE_NAME)
    install_error_handlers(app, settings)

    # Load the model at import time, not per request.
    detector = get_detector(settings)
    detector.warmup()

    register_health(
        app,
        SERVICE_NAME,
        lambda: {
            "backend": detector.name,
            "model": getattr(detector, "weights", "unknown").split("/")[-1],
            "device": settings.device,
        },
    )

    @app.post("/detect")
    def detect() -> Response:
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        if "image_b64" not in payload:
            raise InvalidImageError("Request body must contain 'image_b64'.")

        confidence = parse_float_param(
            payload.get("confidence"), "confidence", low=0.01, high=0.99
        )

        image = decode_image_b64(payload["image_b64"])
        result = detector.detect(image, confidence=confidence)

        logger.info(
            "detection complete",
            extra={
                "detections": len(result.detections),
                "inference_ms": round(result.inference_ms, 2),
                "image_w": image.shape[1],
                "image_h": image.shape[0],
            },
        )
        return jsonify({"status": "success", **result.to_dict()})

    return app


app = create_app() if __name__ != "__main__" else None


if __name__ == "__main__":
    settings = get_settings()
    create_app().run(host="0.0.0.0", port=8001, debug=False, threaded=True)
