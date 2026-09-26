"""Appearance features for product crops.

Two complementary descriptors are computed per crop and fused later:

``cnn``
    A 256-d penultimate-layer embedding from an ImageNet-pretrained
    classification CNN. Captures shape, layout and texture of the packaging.

``colour``
    An HS histogram in HSV space. Packaging colour is one of the strongest
    brand signals on a shelf (GOO.N blue, Bournvita orange, Merries white/pink)
    and it survives the blur and glare that defeat the CNN on small crops.

Both are computed in batches and the model is loaded once per process.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.common.config import Settings, get_settings
from app.common.errors import ModelLoadError
from app.common.logging import get_logger

logger = get_logger(__name__)

CROP_SIZE = 128
_COLOR_H_BINS = 12
_COLOR_S_BINS = 4
_COLOR_V_BINS = 4


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    return matrix / norms


def colour_histogram(crop: np.ndarray) -> np.ndarray:
    """HSV colour signature of one crop.

    The centre of the crop is weighted more heavily than the border, because
    box edges usually include a sliver of the neighbouring pack or the shelf.
    """
    if crop.size == 0:
        return np.zeros(_COLOR_H_BINS * _COLOR_S_BINS + _COLOR_V_BINS, dtype=np.float32)

    resized = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.rectangle(mask, (8, 8), (56, 56), 255, -1)

    hs = cv2.calcHist([hsv], [0, 1], mask, [_COLOR_H_BINS, _COLOR_S_BINS], [0, 180, 0, 256])
    value = cv2.calcHist([hsv], [2], mask, [_COLOR_V_BINS], [0, 256])

    feature = np.concatenate([hs.flatten(), value.flatten()]).astype(np.float32)
    total = feature.sum()
    if total > 0:
        feature /= total
    # Square root turns the histogram into a Hellinger-style feature, so a
    # plain dot product behaves like the Bhattacharyya coefficient.
    return np.sqrt(feature)


class CropEmbedder:
    """Batched CNN + colour feature extractor. Loads its model once."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.weights = self._resolve(self.settings.embedding_weights)
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._dim = 0
        self.available = False
        self._load()

    def _resolve(self, weights: str) -> str:
        candidate = Path(weights)
        if candidate.is_file():
            return str(candidate.resolve())
        local = self.settings.model_dir / weights
        if local.is_file():
            return str(local.resolve())
        return weights

    def _load(self) -> None:
        try:
            import torch
            from ultralytics import YOLO

            if self.settings.torch_threads > 0:
                torch.set_num_threads(self.settings.torch_threads)

            t0 = time.perf_counter()
            self._model = YOLO(self.weights)
            self._model.to(self.settings.device)
            self.available = True
            logger.info(
                "embedding model loaded",
                extra={
                    "weights": Path(self.weights).name,
                    "load_ms": round((time.perf_counter() - t0) * 1000, 1),
                },
            )
        except Exception as exc:
            # Grouping degrades to colour-only rather than failing outright.
            self.available = False
            logger.warning(
                "embedding model unavailable, falling back to colour-only features: %s",
                exc,
            )

    def embed_crops(self, crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(cnn_features, colour_features)``, both L2-normalised.

        ``cnn_features`` has zero columns when the CNN could not be loaded, and
        callers handle that by relying on colour and OCR alone.
        """
        if not crops:
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

        colours = np.stack([colour_histogram(c) for c in crops]).astype(np.float32)
        colours = _l2_normalise(colours)

        if not self.available or self._model is None:
            return np.zeros((len(crops), 0), dtype=np.float32), colours

        prepared = [
            cv2.resize(c, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
            if c.size
            else np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
            for c in crops
        ]

        vectors: list[np.ndarray] = []
        batch_size = max(1, self.settings.embedding_batch_size)
        try:
            with self._lock:
                for start in range(0, len(prepared), batch_size):
                    batch = prepared[start : start + batch_size]
                    output = self._model.embed(
                        batch,
                        imgsz=CROP_SIZE,
                        device=self.settings.device,
                        verbose=False,
                    )
                    for tensor in output:
                        vectors.append(tensor.detach().cpu().numpy().astype(np.float32))
        except Exception:
            logger.warning("embedding inference failed; using colour only", exc_info=True)
            return np.zeros((len(crops), 0), dtype=np.float32), colours

        features = np.stack(vectors).astype(np.float32)
        self._dim = features.shape[1]

        # ImageNet features for shelf crops are packed into a narrow cone --
        # raw cosine similarity between two unrelated packs is often >0.9.
        # Centring on this image's own mean spreads the distribution out and
        # makes the similarity threshold meaningful.
        if len(features) > 2:
            features = features - features.mean(axis=0, keepdims=True)

        return _l2_normalise(features), colours

    @property
    def dim(self) -> int:
        return self._dim


_embedder: CropEmbedder | None = None
_embedder_lock = threading.Lock()


def get_embedder(settings: Settings | None = None) -> CropEmbedder:
    """Process-wide embedder singleton."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _embedder = CropEmbedder(settings)
    return _embedder


def reset_embedder() -> None:
    """Testing hook."""
    global _embedder
    _embedder = None
