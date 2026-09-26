"""Product detection.

The public contract is :class:`ProductDetector`. Swapping in a different model
-- a SKU-110K fine-tune, a hosted model server, an ONNX graph -- means adding
one subclass and changing ``DETECTOR_BACKEND``; nothing downstream changes.

Every backend loads its weights **once**, at construction time, and is then
reused for the lifetime of the process.
"""
from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from app.common.config import Settings, get_settings
from app.common.errors import DetectionError, ModelLoadError
from app.common.logging import get_logger
from app.detector.postprocess import (
    filter_by_area,
    sort_reading_order,
    suppress_contained,
)
from app.detector.schemas import BBox, Detection, DetectionResult

logger = get_logger(__name__)


class ProductDetector(ABC):
    """Interface every detection backend implements."""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        image: np.ndarray,
        *,
        confidence: float | None = None,
    ) -> DetectionResult:
        """Detect product facings in a BGR image.

        Returns boxes in the coordinate space of the image passed in. An image
        with no products yields an empty list, never an error.
        """

    def warmup(self) -> None:  # pragma: no cover - optional hook
        """Run one throwaway inference so the first real request is not slow."""


def _resolve_weights(weights: str, settings: Settings) -> str:
    """Find weights on disk, else hand the name to Ultralytics to fetch.

    Ultralytics resolves a bare name like ``yolo11n.pt`` against its release
    assets on GitHub and caches the download, so no path is ever hardcoded.
    """
    candidate = Path(weights)
    if candidate.is_file():
        return str(candidate.resolve())
    local = settings.model_dir / weights
    if local.is_file():
        return str(local.resolve())
    return weights


class UltralyticsDetector(ProductDetector):
    """Class-agnostic product detector built on an Ultralytics model.

    Two model families are supported and behave identically from the outside:

    ``yoloe``
        A prompt-free open-vocabulary model (YOLOE). It proposes objects from a
        very large vocabulary, which on a shelf photo means it finds the
        individual packs rather than only the handful of COCO categories.
        This is the default.

    ``yolo``
        A standard YOLO detector (COCO weights, or a retail fine-tune you
        supply). Useful when you have SKU-110K weights to drop in.

    In both cases the predicted *class* is discarded: the assignment needs
    product boxes, and a COCO/open-vocabulary label on a diaper pack is not
    meaningful. Every detection is reported as ``class_name="product"``.
    """

    def __init__(self, settings: Settings | None = None, *, family: str = "yoloe") -> None:
        self.settings = settings or get_settings()
        self.family = family
        self.name = f"ultralytics-{family}"
        self._lock = threading.Lock()  # Ultralytics predictors are not thread-safe
        self.weights = _resolve_weights(self.settings.detector_weights, self.settings)
        self._model = self._load()

    def _load(self) -> Any:
        os.environ.setdefault("YOLO_VERBOSE", "False")
        try:
            import torch
            from ultralytics import YOLO, YOLOE

            if self.settings.torch_threads > 0:
                torch.set_num_threads(self.settings.torch_threads)

            loader = YOLOE if self.family == "yoloe" else YOLO
            t0 = time.perf_counter()
            model = loader(self.weights)
            model.to(self.settings.device)
            logger.info(
                "detector model loaded",
                extra={
                    "weights": Path(self.weights).name,
                    "family": self.family,
                    "device": self.settings.device,
                    "load_ms": round((time.perf_counter() - t0) * 1000, 1),
                },
            )
            return model
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load detection weights '{Path(self.weights).name}'. "
                "Check DETECTOR_WEIGHTS and that the file is present in models/."
            ) from exc

    def warmup(self) -> None:
        try:
            self.detect(np.zeros((640, 640, 3), dtype=np.uint8))
        except Exception:  # pragma: no cover - warmup must never break startup
            logger.warning("detector warmup failed", exc_info=True)

    def detect(
        self, image: np.ndarray, *, confidence: float | None = None
    ) -> DetectionResult:
        cfg = self.settings
        conf = cfg.detection_confidence if confidence is None else float(confidence)
        height, width = image.shape[:2]

        t0 = time.perf_counter()
        try:
            with self._lock:
                result = self._model.predict(
                    image,
                    imgsz=cfg.detection_imgsz,
                    conf=conf,
                    iou=cfg.detection_iou,
                    max_det=cfg.detection_max_det,
                    agnostic_nms=True,
                    device=cfg.device,
                    verbose=False,
                )[0]
        except Exception as exc:
            raise DetectionError("The detection model failed to run on this image.") from exc
        inference_ms = (time.perf_counter() - t0) * 1000.0

        boxes_t = getattr(result, "boxes", None)
        if boxes_t is None or len(boxes_t) == 0:
            return DetectionResult(
                detections=[],
                model=Path(self.weights).name,
                backend=self.name,
                inference_ms=inference_ms,
            )

        boxes = boxes_t.xyxy.cpu().numpy().astype(np.float32)
        scores = boxes_t.conf.cpu().numpy().astype(np.float32)

        boxes, scores = filter_by_area(
            boxes,
            scores,
            image_area=float(width * height),
            min_frac=cfg.detection_min_box_frac,
            max_frac=_max_box_frac(),
        )
        boxes, scores = suppress_contained(boxes, scores, ioa_threshold=_containment_ioa())
        boxes, scores = sort_reading_order(boxes, scores)

        detections: list[Detection] = []
        for index, (box, score) in enumerate(zip(boxes, scores), start=1):
            x1 = int(max(0, min(round(float(box[0])), width - 1)))
            y1 = int(max(0, min(round(float(box[1])), height - 1)))
            x2 = int(max(x1 + 1, min(round(float(box[2])), width)))
            y2 = int(max(y1 + 1, min(round(float(box[3])), height)))
            detections.append(
                Detection(
                    detection_id=f"det_{index:03d}",
                    bbox=BBox(x1, y1, x2, y2),
                    confidence=float(score),
                )
            )

        return DetectionResult(
            detections=detections,
            model=Path(self.weights).name,
            backend=self.name,
            inference_ms=inference_ms,
        )


def _max_box_frac() -> float:
    try:
        return float(os.getenv("DETECTION_MAX_BOX_FRAC", "0.12"))
    except ValueError:
        return 0.12


def _containment_ioa() -> float:
    try:
        return float(os.getenv("DETECTION_CONTAINMENT_IOA", "0.70"))
    except ValueError:
        return 0.70


_BACKENDS: dict[str, Any] = {
    "yoloe": lambda s: UltralyticsDetector(s, family="yoloe"),
    "yolo": lambda s: UltralyticsDetector(s, family="yolo"),
}

_instance: ProductDetector | None = None
_instance_lock = threading.Lock()


def get_detector(settings: Settings | None = None) -> ProductDetector:
    """Return the process-wide detector, constructing it on first use.

    This is what guarantees the model is loaded once per process rather than
    once per request.
    """
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                cfg = settings or get_settings()
                factory = _BACKENDS.get(cfg.detector_backend)
                if factory is None:
                    raise ModelLoadError(
                        f"Unknown DETECTOR_BACKEND '{cfg.detector_backend}'. "
                        f"Available: {', '.join(sorted(_BACKENDS))}."
                    )
                _instance = factory(cfg)
    return _instance


def reset_detector() -> None:
    """Testing hook."""
    global _instance
    _instance = None
