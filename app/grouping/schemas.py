"""Data contracts for the product-grouping block."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProductGroup:
    """A set of detections judged to be the same product/brand."""

    group_id: str
    detection_ids: list[str] = field(default_factory=list)
    label: str = ""
    label_source: str = "cluster"  # "cluster" when synthetic, "ocr" when text-backed
    label_confidence: float = 0.0
    cohesion: float = 0.0  # mean intra-group similarity, 0..1

    @property
    def member_count(self) -> int:
        return len(self.detection_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "label": self.label or self.group_id,
            "label_source": self.label_source,
            "label_confidence": round(float(self.label_confidence), 3),
            "member_count": len(self.detection_ids),
            "detection_ids": list(self.detection_ids),
            "cohesion": round(float(self.cohesion), 3),
        }


@dataclass
class GroupingResult:
    """Full output of the grouping block."""

    groups: list[ProductGroup] = field(default_factory=list)
    assignments: dict[str, str] = field(default_factory=dict)  # detection_id -> group_id
    labels: dict[str, str] = field(default_factory=dict)       # detection_id -> label
    ocr_used: bool = False
    embedding_used: bool = False
    threshold: float = 0.0
    grouping_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "groups": [g.to_dict() for g in self.groups],
            "assignments": dict(self.assignments),
            "group_count": len(self.groups),
            "ocr_used": self.ocr_used,
            "embedding_used": self.embedding_used,
            "threshold": round(float(self.threshold), 3),
            "grouping_ms": round(self.grouping_ms, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GroupingResult":
        groups = [
            ProductGroup(
                group_id=str(g["group_id"]),
                detection_ids=list(g.get("detection_ids", [])),
                label=str(g.get("label", "")),
                label_source=str(g.get("label_source", "cluster")),
                label_confidence=float(g.get("label_confidence", 0.0)),
                cohesion=float(g.get("cohesion", 0.0)),
            )
            for g in data.get("groups", [])
        ]
        labels = {}
        for group in groups:
            for detection_id in group.detection_ids:
                labels[detection_id] = group.label or group.group_id
        return cls(
            groups=groups,
            assignments=dict(data.get("assignments", {})),
            labels=labels,
            ocr_used=bool(data.get("ocr_used", False)),
            embedding_used=bool(data.get("embedding_used", False)),
            threshold=float(data.get("threshold", 0.0)),
            grouping_ms=float(data.get("grouping_ms", 0.0)),
        )
