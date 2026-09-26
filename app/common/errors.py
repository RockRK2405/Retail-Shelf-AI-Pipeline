"""Typed application errors that map cleanly onto JSON error responses."""
from __future__ import annotations

from typing import Any


class PipelineError(Exception):
    """Base class for every error the pipeline reports to a client.

    ``code`` is a stable, machine-readable identifier; ``message`` is safe to
    show to a client (it never contains stack traces or server paths).
    """

    code: str = "INTERNAL_ERROR"
    http_status: int = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            body["details"] = self.details
        return body


class MissingImageError(PipelineError):
    code = "MISSING_IMAGE"
    http_status = 400


class InvalidImageError(PipelineError):
    code = "INVALID_IMAGE"
    http_status = 400


class ImageTooLargeError(PipelineError):
    code = "IMAGE_TOO_LARGE"
    http_status = 413


class InvalidParameterError(PipelineError):
    code = "INVALID_PARAMETER"
    http_status = 400


class ModelLoadError(PipelineError):
    code = "MODEL_LOAD_FAILED"
    http_status = 503


class DetectionError(PipelineError):
    code = "DETECTION_FAILED"
    http_status = 500


class GroupingError(PipelineError):
    code = "GROUPING_FAILED"
    http_status = 500


class VisualizationError(PipelineError):
    code = "VISUALIZATION_FAILED"
    http_status = 500


class ServiceUnavailableError(PipelineError):
    code = "SERVICE_UNAVAILABLE"
    http_status = 503


class ServiceTimeoutError(PipelineError):
    code = "SERVICE_TIMEOUT"
    http_status = 504


class NotFoundError(PipelineError):
    code = "NOT_FOUND"
    http_status = 404
