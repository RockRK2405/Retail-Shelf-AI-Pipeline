"""Data contracts for the detection block."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BBox:
    """Axis-aligned box in *original image* pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, int]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BBox":
        return cls(int(data["x1"]), int(data["y1"]), int(data["x2"]), int(data["y2"]))


@dataclass
class Detection:
    """One detected product."""

    detection_id: str
    bbox: BBox
    confidence: float
    class_id: int = 0
    class_name: str = "product"

    def to_dict(self) -> dict[str, Any]:
        return {
            "detection_id": self.detection_id,
            "bbox": self.bbox.to_dict(),
            "confidence": round(float(self.confidence), 4),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Detection":
        return cls(
            detection_id=str(data["detection_id"]),
            bbox=BBox.from_dict(data["bbox"]),
            confidence=float(data.get("confidence", 0.0)),
            class_id=int(data.get("class_id", 0)),
            class_name=str(data.get("class_name", "product")),
        )


@dataclass
class DetectionResult:
    """Full output of the detection block."""

    detections: list[Detection] = field(default_factory=list)
    model: str = ""
    backend: str = ""
    inference_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "detections": [d.to_dict() for d in self.detections],
            "count": len(self.detections),
            "model": self.model,
            "backend": self.backend,
            "inference_ms": round(self.inference_ms, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectionResult":
        return cls(
            detections=[Detection.from_dict(d) for d in data.get("detections", [])],
            model=str(data.get("model", "")),
            backend=str(data.get("backend", "")),
            inference_ms=float(data.get("inference_ms", 0.0)),
        )
