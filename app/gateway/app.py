"""Gateway application factory -- the public entry point of the pipeline.

Run it directly for development::

    python -m app.gateway.app

or under Gunicorn for a production-style server::

    gunicorn -w 2 -k gthread -t 180 -b 0.0.0.0:8000 "app.gateway.app:create_app()"
"""
from __future__ import annotations

import os
from pathlib import Path

from flask import Flask

from app.common.config import BASE_DIR, Settings, get_settings
from app.common.logging import configure_logging, get_logger
from app.common.service import install_error_handlers, install_request_context
from app.gateway.pipeline import build_clients
from app.gateway.routes import SERVICE_NAME, bp

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> Flask:
    """Build the gateway Flask app with its models already loaded.

    Model loading happens here, once per worker process, so no request ever
    pays the cost of constructing a model.
    """
    settings = settings or get_settings()
    configure_logging("gateway", settings.log_level, settings.log_json)

    app = Flask(__name__, static_folder=None)
    app.config["SETTINGS"] = settings
    app.config["WEB_DIR"] = str(BASE_DIR / "web")
    app.config["MAX_CONTENT_LENGTH"] = settings.max_image_bytes
    app.config["JSON_SORT_KEYS"] = False

    install_request_context(app, "gateway")
    install_error_handlers(app, settings)

    detection_client, grouping_client = build_clients(settings)
    app.config["DETECTION_CLIENT"] = detection_client
    app.config["GROUPING_CLIENT"] = grouping_client

    app.register_blueprint(bp)

    logger.info(
        "%s ready",
        SERVICE_NAME,
        extra={
            "pipeline_mode": settings.pipeline_mode,
            "device": settings.device,
            "detector": Path(settings.detector_weights).name,
        },
    )
    return app


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    create_app().run(host="0.0.0.0", port=port, debug=False, threaded=True)
