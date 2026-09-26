"""Shared fixtures.

The tests are split into two groups:

* Fast unit/API tests that stub the two model-backed blocks. They run in a
  couple of seconds on any machine and need no weights.
* Integration tests marked ``@pytest.mark.integration`` that load the real
  models. They are skipped automatically unless ``RUN_INTEGRATION=1``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.common.config import reset_settings_cache  # noqa: E402
from app.detector.schemas import BBox, Detection, DetectionResult  # noqa: E402
from app.grouping.schemas import GroupingResult, ProductGroup  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "integration: loads real models; needs RUN_INTEGRATION=1"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.getenv("RUN_INTEGRATION") == "1":
        return
    skip = pytest.mark.skip(reason="set RUN_INTEGRATION=1 to run model-backed tests")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
@pytest.fixture
def shelf_image() -> np.ndarray:
    """A synthetic 'shelf': two red packs, two blue packs, one green pack."""
    image = np.full((400, 600, 3), 225, dtype=np.uint8)
    colors = [(40, 40, 200), (40, 40, 200), (200, 60, 40), (200, 60, 40), (60, 170, 60)]
    for index, color in enumerate(colors):
        x = 20 + index * 115
        cv2.rectangle(image, (x, 80), (x + 95, 320), color, -1)
    return image


@pytest.fixture
def jpeg_bytes(shelf_image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", shelf_image)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def png_bytes(shelf_image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", shelf_image)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def sample_detections() -> list[Detection]:
    return [
        Detection(f"det_{i + 1:03d}", BBox(20 + i * 115, 80, 115 + i * 115, 320), 0.9 - i * 0.05)
        for i in range(5)
    ]


# --------------------------------------------------------------------------
# Stub pipeline blocks
# --------------------------------------------------------------------------
class StubDetectionClient:
    """Deterministic detector: five boxes, no model, no weights."""

    mode = "stub"

    def __init__(self, detections: list[Detection] | None = None) -> None:
        self._detections = detections
        self.calls = 0

    def detect(self, image: np.ndarray, confidence: float | None) -> DetectionResult:
        self.calls += 1
        detections = self._detections
        if detections is None:
            height, width = image.shape[:2]
            step = max(1, width // 5)
            detections = [
                Detection(
                    f"det_{i + 1:03d}",
                    BBox(i * step, 0, min((i + 1) * step, width), height),
                    0.9 - i * 0.05,
                )
                for i in range(5)
            ]
        return DetectionResult(detections, model="stub.pt", backend="stub", inference_ms=1.0)

    def health(self) -> dict[str, str]:
        return {"status": "ok", "mode": self.mode}


class StubGroupingClient:
    """Deterministic grouper: pairs consecutive detections."""

    mode = "stub"

    def __init__(self) -> None:
        self.calls = 0

    def group(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        threshold: float | None,
    ) -> GroupingResult:
        self.calls += 1
        groups: list[ProductGroup] = []
        assignments: dict[str, str] = {}
        labels: dict[str, str] = {}

        for index in range(0, len(detections), 2):
            chunk = detections[index : index + 2]
            group_id = f"group_{index // 2 + 1:03d}"
            groups.append(
                ProductGroup(
                    group_id=group_id,
                    detection_ids=[d.detection_id for d in chunk],
                    label=group_id,
                    cohesion=0.9,
                )
            )
            for detection in chunk:
                assignments[detection.detection_id] = group_id
                labels[detection.detection_id] = group_id

        return GroupingResult(
            groups=groups,
            assignments=assignments,
            labels=labels,
            ocr_used=False,
            embedding_used=True,
            threshold=threshold or 0.72,
            grouping_ms=1.0,
        )

    def health(self) -> dict[str, str]:
        return {"status": "ok", "mode": self.mode}


@pytest.fixture
def stub_clients() -> tuple[StubDetectionClient, StubGroupingClient]:
    return StubDetectionClient(), StubGroupingClient()


@pytest.fixture
def app(tmp_path: Path, stub_clients, monkeypatch: pytest.MonkeyPatch):
    """Gateway app wired to the stub blocks and a temporary output directory."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    reset_settings_cache()

    from app.common.config import get_settings
    from app.gateway.app import create_app

    settings = get_settings()
    flask_app = create_app.__wrapped__(settings) if hasattr(create_app, "__wrapped__") else None

    # Build the app but swap in the stubs instead of loading real models.
    import app.gateway.app as gateway_module

    monkeypatch.setattr(gateway_module, "build_clients", lambda _s: stub_clients)
    flask_app = gateway_module.create_app(settings)
    flask_app.config["TESTING"] = True
    yield flask_app
    reset_settings_cache()


@pytest.fixture
def client(app):
    return app.test_client()
