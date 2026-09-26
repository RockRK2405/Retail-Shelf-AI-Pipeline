"""Flask building blocks shared by the gateway, detector and grouping services."""
from __future__ import annotations

import time
from typing import Any, Callable

from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.common.config import Settings
from app.common.errors import ImageTooLargeError, NotFoundError, PipelineError
from app.common.logging import get_logger, get_request_id, set_request_id
from app.common.utils import new_request_id

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


def error_response(error: PipelineError, request_id: str | None = None) -> Response:
    """Render a :class:`PipelineError` as the documented JSON error envelope."""
    payload = {
        "status": "error",
        "request_id": request_id or get_request_id(),
        "error": error.to_dict(),
    }
    response = jsonify(payload)
    response.status_code = error.http_status
    return response


def install_request_context(app: Flask, service_name: str) -> None:
    """Attach a request id to every request and log its outcome.

    The id is taken from the ``X-Request-ID`` header when a caller supplies one
    -- that is how a single prediction stays traceable as it hops from the
    gateway to the detector and grouping services -- and generated otherwise.
    """

    @app.before_request
    def _begin() -> None:
        incoming = request.headers.get(REQUEST_ID_HEADER, "").strip()
        # Only accept a well-formed id; never echo arbitrary client input.
        request_id = incoming if incoming.isalnum() and len(incoming) <= 64 else new_request_id()
        set_request_id(request_id)
        g.request_id = request_id
        g.started_at = time.perf_counter()

    @app.after_request
    def _finish(response: Response) -> Response:
        response.headers[REQUEST_ID_HEADER] = getattr(g, "request_id", get_request_id())
        started = getattr(g, "started_at", None)
        if started is not None and request.path not in {"/health", "/favicon.ico"}:
            logger.info(
                "request complete",
                extra={
                    "method": request.method,
                    "path": request.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
        return response


def install_error_handlers(app: Flask, settings: Settings) -> None:
    """Map every exception class onto a clean JSON error envelope.

    Stack traces are logged server-side and never returned to a client unless
    ``DEBUG_ERRORS`` is explicitly switched on.
    """

    @app.errorhandler(PipelineError)
    def _pipeline(error: PipelineError) -> Response:
        log = logger.warning if error.http_status < 500 else logger.error
        log(
            "pipeline error: %s",
            error.message,
            extra={"error_code": error.code},
            exc_info=error.http_status >= 500,
        )
        return error_response(error)

    @app.errorhandler(RequestEntityTooLarge)
    def _too_large(_: RequestEntityTooLarge) -> Response:
        return error_response(
            ImageTooLargeError(
                f"Upload exceeds the {settings.max_image_size_mb:.0f} MB limit."
            )
        )

    @app.errorhandler(404)
    def _not_found(_: Any) -> Response:
        return error_response(NotFoundError("The requested resource does not exist."))

    @app.errorhandler(HTTPException)
    def _http(error: HTTPException) -> Response:
        wrapped = PipelineError(error.description or "Request could not be processed.")
        wrapped.code = (error.name or "HTTP_ERROR").upper().replace(" ", "_")
        wrapped.http_status = error.code or 500
        return error_response(wrapped)

    @app.errorhandler(Exception)
    def _unhandled(error: Exception) -> Response:
        logger.exception("unhandled exception")
        message = (
            f"{type(error).__name__}: {error}"
            if settings.debug_errors
            else "An unexpected internal error occurred. See server logs for details."
        )
        return error_response(PipelineError(message))


def health_payload(service: str, **extra: Any) -> dict[str, Any]:
    """Standard health-check body."""
    payload: dict[str, Any] = {"status": "ok", "service": service}
    payload.update(extra)
    return payload


def register_health(app: Flask, service: str, details: Callable[[], dict[str, Any]] | None = None) -> None:
    """Register ``GET /health`` on a service."""

    @app.get("/health")
    def _health() -> Response:
        extra = details() if details is not None else {}
        return jsonify(health_payload(service, **extra))
