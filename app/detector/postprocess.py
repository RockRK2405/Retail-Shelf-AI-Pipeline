"""Retail-shelf post-processing for a class-agnostic object detector.

An open-vocabulary detector run on a shelf photo returns three kinds of box
that are *not* products, and this module removes them:

1. **Scene boxes** -- one huge box for the shelf, the aisle or the whole image.
2. **Part boxes** -- sub-regions of a pack that are themselves recognisable
   objects. On a diaper shelf the detector happily boxes the *baby's face*
   printed on the packaging.
3. **Speck boxes** -- price tags, barcodes and other tiny artefacts.

The result is one box per physical product facing, which is what the grouping
stage expects.
"""
from __future__ import annotations

import numpy as np


def filter_by_area(
    boxes: np.ndarray,
    scores: np.ndarray,
    image_area: float,
    *,
    min_frac: float,
    max_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop speck boxes and whole-scene boxes by relative area."""
    if boxes.size == 0:
        return boxes, scores
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    frac = areas / max(image_area, 1.0)
    keep = (frac >= min_frac) & (frac <= max_frac)
    return boxes[keep], scores[keep]


def suppress_contained(
    boxes: np.ndarray, scores: np.ndarray, *, ioa_threshold: float = 0.70
) -> tuple[np.ndarray, np.ndarray]:
    """Remove boxes that sit (mostly) inside a larger kept box.

    Uses *intersection over the smaller box's area* (IoA) rather than IoU:
    a face printed on a pack has a tiny IoU with the pack but an IoA close to
    1.0, so IoU-based NMS never removes it while this does.

    Boxes are visited largest-first, so the outer product box is the one kept.
    """
    if len(boxes) <= 1:
        return boxes, scores

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    kept: list[int] = []

    for i in order:
        contained = False
        for j in kept:
            x1 = max(boxes[i, 0], boxes[j, 0])
            y1 = max(boxes[i, 1], boxes[j, 1])
            x2 = min(boxes[i, 2], boxes[j, 2])
            y2 = min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if areas[i] > 0 and (inter / areas[i]) > ioa_threshold:
                contained = True
                break
        if not contained:
            kept.append(int(i))

    idx = np.array(sorted(kept), dtype=int)
    return boxes[idx], scores[idx]


def sort_reading_order(
    boxes: np.ndarray, scores: np.ndarray, *, row_tolerance: float = 0.6
) -> tuple[np.ndarray, np.ndarray]:
    """Order boxes shelf-row by shelf-row, left to right.

    Detection ids are assigned from this order, which makes them stable and
    human-readable: ``det_001`` is the top-left facing on the shelf.
    """
    if len(boxes) <= 1:
        return boxes, scores

    heights = boxes[:, 3] - boxes[:, 1]
    band = max(float(np.median(heights)) * row_tolerance, 1.0)
    centres_y = (boxes[:, 1] + boxes[:, 3]) / 2.0

    # Greedy row assignment over vertically sorted boxes.
    order_y = np.argsort(centres_y)
    row_of = np.zeros(len(boxes), dtype=int)
    row_index = 0
    row_anchor = centres_y[order_y[0]]
    for pos in order_y:
        if centres_y[pos] - row_anchor > band:
            row_index += 1
            row_anchor = centres_y[pos]
        row_of[pos] = row_index

    final = sorted(
        range(len(boxes)), key=lambda i: (row_of[i], boxes[i, 0])
    )
    idx = np.array(final, dtype=int)
    return boxes[idx], scores[idx]
