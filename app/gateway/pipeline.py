"""Pipeline orchestration.

The gateway talks to the detection and grouping blocks through the two small
interfaces below. Which implementation is used is decided by ``PIPELINE_MODE``:

``inproc``
    Both blocks run inside the gateway process. No serialisation, no network
    hop -- the lowest-latency option and the simplest thing to run locally.

``http``
    Both blocks are separate services reached over HTTP. Each can then be
    scaled, deployed and given hardware independently. This is the topology the
    assignment's block diagram describes.

The stage code is identical in both cases; only transport changes.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

from app.common.config import Settings
from app.common.errors import (
    DetectionError,
    GroupingError,
    PipelineError,
    ServiceTimeoutError,
    ServiceUnavailableError,
)
from app.common.logging import get_logger, get_request_id
from app.common.utils import encode_image_b64
from app.detector.schemas import Detection, DetectionResult
from app.grouping.schemas import GroupingResult

logger = get_logger(__name__)


# --------------------------------------------------------------------------
# Interfaces
# --------------------------------------------------------------------------
class DetectionClient(ABC):
    """How the gateway reaches the detection block."""

    mode: str = "unknown"

    @abstractmethod
    def detect(self, image: np.ndarray, confidence: float | None) -> DetectionResult: ...

    def health(self) -> dict[str, Any]:  # pragma: no cover - trivial default
        return {"status": "ok", "mode": self.mode}


class GroupingClient(ABC):
    """How the gateway reaches the grouping block."""

    mode: str = "unknown"

    @abstractmethod
    def group(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        threshold: float | None,
    ) -> GroupingResult: ...

    def health(self) -> dict[str, Any]:  # pragma: no cover - trivial default
        return {"status": "ok", "mode": self.mode}


# --------------------------------------------------------------------------
# In-process implementations
# --------------------------------------------------------------------------
class InProcessDetectionClient(DetectionClient):
    mode = "inproc"

    def __init__(self, settings: Settings) -> None:
        from app.detector.detector import get_detector

        self._detector = get_detector(settings)

    def detect(self, image: np.ndarray, confidence: float | None) -> DetectionResult:
        return self._detector.detect(image, confidence=confidence)

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "mode": self.mode, "backend": self._detector.name}


class InProcessGroupingClient(GroupingClient):
    mode = "inproc"

    def __init__(self, settings: Settings) -> None:
        from app.grouping.grouper import get_grouper

        self._grouper = get_grouper(settings)

    def group(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        threshold: float | None,
    ) -> GroupingResult:
        return self._grouper.group(image, detections, threshold=threshold)


# --------------------------------------------------------------------------
# HTTP implementations
# --------------------------------------------------------------------------
class _HttpClientBase:
    """Shared HTTP plumbing: connection pooling, request-id propagation."""

    def __init__(self, base_url: str, timeout: float) -> None:
        import requests
        from requests.adapters import HTTPAdapter

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        # A pooled session avoids a fresh TCP + TLS handshake per request.
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=32, max_retries=0)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

    def _post(self, path: str, payload: dict[str, Any], service: str) -> dict[str, Any]:
        import requests

        url = f"{self.base_url}{path}"
        try:
            response = self._session.post(
                url,
                json=payload,
                timeout=self.timeout,
                headers={"X-Request-ID": get_request_id()},
            )
        except requests.Timeout as exc:
            raise ServiceTimeoutError(
                f"The {service} service did not respond within {self.timeout:.0f}s."
            ) from exc
        except requests.RequestException as exc:
            raise ServiceUnavailableError(
                f"The {service} service at {self.base_url} is unreachable."
            ) from exc

        if response.status_code >= 400:
            body = _safe_json(response)
            detail = (body.get("error") or {}).get("message", response.reason)
            raise ServiceUnavailableError(
                f"The {service} service returned {response.status_code}: {detail}"
            )
        return _safe_json(response)

    def _get(self, path: str) -> dict[str, Any]:
        import requests

        try:
            response = self._session.get(f"{self.base_url}{path}", timeout=5.0)
            return _safe_json(response)
        except requests.RequestException as exc:
            return {"status": "unreachable", "detail": str(exc)[:200]}


def _safe_json(response: Any) -> dict[str, Any]:
    try:
        data = response.json()
        return data if isinstance(data, dict) else {"data": data}
    except ValueError:
        return {}


class HttpDetectionClient(_HttpClientBase, DetectionClient):
    mode = "http"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings.detector_url, settings.service_timeout_s)

    def detect(self, image: np.ndarray, confidence: float | None) -> DetectionResult:
        payload: dict[str, Any] = {"image_b64": encode_image_b64(image)}
        if confidence is not None:
            payload["confidence"] = confidence
        try:
            body = self._post("/detect", payload, "detection")
        except PipelineError:
            raise
        except Exception as exc:
            raise DetectionError("The detection service failed.") from exc
        return DetectionResult.from_dict(body)

    def health(self) -> dict[str, Any]:
        return {"mode": self.mode, "url": self.base_url, **self._get("/health")}


class HttpGroupingClient(_HttpClientBase, GroupingClient):
    mode = "http"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings.grouping_url, settings.service_timeout_s)

    def group(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        threshold: float | None,
    ) -> GroupingResult:
        payload: dict[str, Any] = {
            "image_b64": encode_image_b64(image),
            "detections": [d.to_dict() for d in detections],
        }
        if threshold is not None:
            payload["threshold"] = threshold
        try:
            body = self._post("/group", payload, "grouping")
        except PipelineError:
            raise
        except Exception as exc:
            raise GroupingError("The grouping service failed.") from exc
        return GroupingResult.from_dict(body)

    def health(self) -> dict[str, Any]:
        return {"mode": self.mode, "url": self.base_url, **self._get("/health")}


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------
def build_clients(settings: Settings) -> tuple[DetectionClient, GroupingClient]:
    """Construct the pipeline clients for the configured topology."""
    if settings.pipeline_mode == "http":
        logger.info(
            "pipeline in HTTP (microservice) mode",
            extra={"detector_url": settings.detector_url, "grouping_url": settings.grouping_url},
        )
        return HttpDetectionClient(settings), HttpGroupingClient(settings)

    t0 = time.perf_counter()
    clients = (InProcessDetectionClient(settings), InProcessGroupingClient(settings))
    logger.info(
        "pipeline in in-process mode",
        extra={"startup_ms": round((time.perf_counter() - t0) * 1000, 1)},
    )
    return clients
