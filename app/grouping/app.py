"""Product-grouping microservice.

    GET  /health  -> readiness plus which feature extractors came up
    POST /group   -> {"image_b64": "...", "detections": [...], "threshold": 0.72}
                     -> GroupingResult
"""
from __future__ import annotations

from typing import Any

from flask import Flask, Response, jsonify, request

from app.common.config import get_settings
from app.common.errors import InvalidImageError, InvalidParameterError
from app.common.logging import configure_logging, get_logger
from app.common.service import (
    install_error_handlers,
    install_request_context,
    register_health,
)
from app.common.utils import decode_image_b64, parse_float_param
from app.detector.schemas import Detection
from app.grouping.embeddings import get_embedder
from app.grouping.grouper import get_grouper
from app.grouping.ocr import get_ocr_engine

logger = get_logger(__name__)

SERVICE_NAME = "grouping"


def create_app() -> Flask:
    settings = get_settings()
    configure_logging(SERVICE_NAME, settings.log_level, settings.log_json)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_image_bytes * 3

    install_request_context(app, SERVICE_NAME)
    install_error_handlers(app, settings)

    # Warm the models once at startup.
    embedder = get_embedder(settings)
    ocr = get_ocr_engine(settings)
    grouper = get_grouper(settings)

    register_health(
        app,
        SERVICE_NAME,
        lambda: {
            "embedding_model": settings.embedding_weights,
            "embedding_available": embedder.available,
            "ocr_engine": ocr.engine_name,
            "ocr_available": ocr.available,
            "threshold": settings.grouping_threshold,
        },
    )

    @app.post("/group")
    def group() -> Response:
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        if "image_b64" not in payload:
            raise InvalidImageError("Request body must contain 'image_b64'.")

        raw_detections = payload.get("detections")
        if not isinstance(raw_detections, list):
            raise InvalidParameterError("Field 'detections' must be a list.")

        try:
            detections = [Detection.from_dict(d) for d in raw_detections]
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidParameterError(
                "Each detection needs 'detection_id' and a 'bbox' of x1/y1/x2/y2."
            ) from exc

        threshold = parse_float_param(
            payload.get("threshold"), "threshold", low=0.05, high=0.99
        )

        image = decode_image_b64(payload["image_b64"])
        result = grouper.group(image, detections, threshold=threshold)

        logger.info(
            "grouping complete",
            extra={
                "detections": len(detections),
                "groups": len(result.groups),
                "grouping_ms": round(result.grouping_ms, 2),
                "ocr_used": result.ocr_used,
            },
        )
        return jsonify({"status": "success", **result.to_dict()})

    return app


app = create_app() if __name__ != "__main__" else None


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=8002, debug=False, threaded=True)
