"""The public response contract returned by ``POST /predict``."""
from __future__ import annotations

from typing import Any, Sequence

from app.detector.schemas import Detection, DetectionResult
from app.grouping.schemas import GroupingResult


def build_predict_response(
    *,
    request_id: str,
    detection: DetectionResult,
    grouping: GroupingResult,
    original_size: tuple[int, int],
    processed_size: tuple[int, int],
    timings: dict[str, float],
    visualization_url: str | None,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the final JSON body.

    Every bounding box is in **original image pixel coordinates**, regardless of
    any internal downscaling, so a client can draw them on the file it uploaded.
    No server filesystem path is ever included -- the visualisation is exposed
    as a URL served by this application.
    """
    detections: list[dict[str, Any]] = []
    for det in detection.detections:
        group_id = grouping.assignments.get(det.detection_id, "group_unassigned")
        detections.append(
            {
                "detection_id": det.detection_id,
                "bbox": det.bbox.to_dict(),
                "confidence": round(float(det.confidence), 4),
                "class_name": det.class_name,
                "group_id": group_id,
                "label": grouping.labels.get(det.detection_id, group_id),
            }
        )

    return {
        "status": "success",
        "request_id": request_id,
        "processing_time_ms": timings.get("total_ms", 0.0),
        "timings_ms": timings,
        "image": {
            "width": original_size[0],
            "height": original_size[1],
            "processed_width": processed_size[0],
            "processed_height": processed_size[1],
        },
        "parameters": parameters,
        "summary": {
            "detection_count": len(detections),
            "group_count": len(grouping.groups),
            "largest_group_size": max(
                (g.member_count for g in _as_groups(grouping)), default=0
            ),
            "ocr_used": grouping.ocr_used,
            "embedding_used": grouping.embedding_used,
        },
        "detections": detections,
        "groups": [g.to_dict() for g in grouping.groups],
        "models": {
            "detector": detection.model,
            "detector_backend": detection.backend,
        },
        "visualization": {
            "available": visualization_url is not None,
            "url": visualization_url,
        },
    }


class _G:
    member_count: int


def _as_groups(grouping: GroupingResult) -> Sequence[Any]:
    return grouping.groups
