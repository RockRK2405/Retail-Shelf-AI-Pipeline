"""Colour-coded group visualisation.

Every group gets its own colour, derived deterministically from the group id,
so the same group is drawn in the same colour on every run and the palette
scales to any number of groups without a hardcoded list.
"""
from __future__ import annotations

import colorsys
import hashlib
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from app.common.errors import VisualizationError
from app.common.logging import get_logger
from app.detector.schemas import Detection
from app.grouping.schemas import GroupingResult

logger = get_logger(__name__)

# Golden-ratio hue stepping spreads N colours evenly around the wheel for any N.
_GOLDEN_RATIO_CONJUGATE = 0.618033988749895

# Maximum number of groups listed in the on-image legend.
_LEGEND_ROWS = 8


def color_for_group(group_id: str, index: int | None = None) -> tuple[int, int, int]:
    """Deterministic, well-separated BGR colour for a group id.

    When ``index`` is given (the group's rank in the result) hues are walked by
    the golden ratio, which keeps adjacent groups visually distinct. Otherwise
    the hue is hashed from the id so the colour is stable in isolation.
    """
    if index is None:
        digest = hashlib.md5(group_id.encode("utf-8")).digest()
        hue = digest[0] / 255.0
    else:
        hue = (index * _GOLDEN_RATIO_CONJUGATE) % 1.0

    # Alternate saturation/value slightly so neighbouring hues differ in more
    # than one channel -- helps with colour-vision deficiency.
    saturation = 0.95 if (index or 0) % 2 == 0 else 0.72
    value = 1.0 if (index or 0) % 3 != 2 else 0.80

    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    return int(b * 255), int(g * 255), int(r * 255)


def build_palette(group_ids: Sequence[str]) -> dict[str, tuple[int, int, int]]:
    """Map every group id to its colour, in result order."""
    return {gid: color_for_group(gid, i) for i, gid in enumerate(group_ids)}


def _draw_label(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float,
    thickness: int,
) -> None:
    """Draw text on a filled chip so it stays readable over busy packaging."""
    x, y = origin
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    pad = max(2, int(3 * scale))

    top = y - th - 2 * pad
    if top < 0:  # flip below the box when there is no room above
        top = y
    bottom = top + th + 2 * pad

    height, width = canvas.shape[:2]
    left = max(0, min(x, width - tw - 2 * pad))
    right = min(width, left + tw + 2 * pad)
    bottom = min(height, bottom)

    cv2.rectangle(canvas, (left, top), (right, bottom), color, -1)
    # Pick black or white text by the chip's perceived luminance.
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (0, 0, 0) if luminance > 140 else (255, 255, 255)
    cv2.putText(
        canvas,
        text,
        (left + pad, bottom - pad - baseline // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def render(
    image: np.ndarray,
    detections: Sequence[Detection],
    grouping: GroupingResult,
    *,
    show_confidence: bool = True,
    show_legend: bool = True,
) -> np.ndarray:
    """Draw colour-coded group boxes over a copy of the original image.

    The input image is never modified.
    """
    if image is None or image.size == 0:
        raise VisualizationError("Cannot render a visualisation for an empty image.")

    canvas = image.copy()
    height, width = canvas.shape[:2]

    # Scale line and font with image size so output looks the same at any resolution.
    base = max(height, width)
    thickness = max(2, int(round(base / 600)))
    font_scale = max(0.38, min(0.75, base / 2200))
    font_thickness = max(1, int(round(font_scale * 2)))

    palette = build_palette([g.group_id for g in grouping.groups])

    for detection in detections:
        group_id = grouping.assignments.get(detection.detection_id, "group_unassigned")
        color = palette.get(group_id, (128, 128, 128))
        box = detection.bbox

        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color, thickness)

        label = grouping.labels.get(detection.detection_id) or group_id
        caption = _short_label(label)
        if show_confidence:
            caption = f"{caption} {detection.confidence:.2f}"
        _draw_label(canvas, caption, (box.x1, box.y1), color, font_scale, font_thickness)

    if show_legend and grouping.groups:
        _draw_legend(canvas, grouping, palette, font_scale, font_thickness)

    return canvas


def _short_label(label: str) -> str:
    """``group_001`` -> ``G1``; a real OCR brand name is kept as-is."""
    if label.startswith("group_"):
        try:
            return f"G{int(label.split('_')[1])}"
        except (IndexError, ValueError):
            return label
    return label[:14]


def _draw_legend(
    canvas: np.ndarray,
    grouping: GroupingResult,
    palette: dict[str, tuple[int, int, int]],
    font_scale: float,
    font_thickness: int,
) -> None:
    """Draw a translucent legend of the largest groups in the top-left corner."""
    height, width = canvas.shape[:2]
    # Only the largest groups are listed. A legend that covers a third of the
    # shelf defeats the point of the visualisation.
    shown = [g for g in grouping.groups if g.member_count > 1][:_LEGEND_ROWS]
    if not shown:
        shown = grouping.groups[:_LEGEND_ROWS]

    legend_scale = font_scale * 0.78
    row_height = max(14, int(round(20 * max(legend_scale, 0.34) / 0.34)))
    swatch = max(8, row_height - 8)
    box_width = min(int(width * 0.26), 230)
    box_height = row_height * (len(shown) + 1) + 8
    margin = 8

    overlay = canvas.copy()
    cv2.rectangle(
        overlay,
        (margin, margin),
        (margin + box_width, margin + box_height),
        (20, 20, 20),
        -1,
    )
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

    cv2.putText(
        canvas,
        f"{len(grouping.groups)} groups / {sum(g.member_count for g in grouping.groups)} items",
        (margin + 7, margin + row_height - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        legend_scale * 0.92,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    for row, group in enumerate(shown, start=1):
        y = margin + row * row_height
        color = palette.get(group.group_id, (128, 128, 128))
        cv2.rectangle(canvas, (margin + 7, y + 3), (margin + 7 + swatch, y + swatch + 1), color, -1)
        text = f"{_short_label(group.label)} x{group.member_count}"
        cv2.putText(
            canvas,
            text[:20],
            (margin + 12 + swatch, y + swatch),
            cv2.FONT_HERSHEY_SIMPLEX,
            legend_scale * 0.88,
            (238, 238, 238),
            1,
            cv2.LINE_AA,
        )


def save(image: np.ndarray, path: Path, *, quality: int = 88) -> Path:
    """Write a visualisation to disk, creating the directory if needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise VisualizationError("Visualisation could not be written to disk.")
        return path
    except VisualizationError:
        raise
    except Exception as exc:
        raise VisualizationError("Visualisation could not be written to disk.") from exc
