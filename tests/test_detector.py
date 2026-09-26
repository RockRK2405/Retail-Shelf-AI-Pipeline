"""Detector contracts and the retail post-processing rules."""
from __future__ import annotations

import numpy as np
import pytest

from app.detector.postprocess import (
    filter_by_area,
    sort_reading_order,
    suppress_contained,
)
from app.detector.schemas import BBox, Detection, DetectionResult


# ------------------------------------------------------------------ schema
def test_detection_round_trips_through_json():
    original = Detection("det_001", BBox(10, 20, 110, 220), 0.87)
    restored = Detection.from_dict(original.to_dict())

    assert restored.detection_id == "det_001"
    assert restored.bbox.to_dict() == {"x1": 10, "y1": 20, "x2": 110, "y2": 220}
    assert restored.confidence == pytest.approx(0.87)
    assert restored.class_name == "product"


def test_detection_result_round_trips():
    result = DetectionResult(
        [Detection("det_001", BBox(0, 0, 10, 10), 0.5)], model="m.pt", backend="b", inference_ms=12.5
    )
    restored = DetectionResult.from_dict(result.to_dict())

    assert len(restored.detections) == 1
    assert restored.model == "m.pt"
    assert restored.inference_ms == pytest.approx(12.5)


def test_bbox_geometry():
    box = BBox(10, 20, 110, 220)
    assert (box.width, box.height, box.area) == (100, 200, 20000)


def test_empty_result_serialises_cleanly():
    body = DetectionResult().to_dict()
    assert body["detections"] == []
    assert body["count"] == 0


# ---------------------------------------------------------- area filtering
def test_scene_and_speck_boxes_are_dropped():
    boxes = np.array(
        [
            [0, 0, 1000, 1000],   # whole scene -> dropped
            [10, 10, 110, 310],   # product     -> kept
            [500, 500, 503, 503], # speck       -> dropped
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)

    kept, kept_scores = filter_by_area(
        boxes, scores, image_area=1_000_000, min_frac=0.0008, max_frac=0.12
    )
    assert len(kept) == 1
    assert kept[0].tolist() == [10, 10, 110, 310]
    assert kept_scores[0] == pytest.approx(0.8)


def test_area_filter_handles_no_boxes():
    empty = np.zeros((0, 4), dtype=np.float32)
    kept, scores = filter_by_area(
        empty, np.zeros(0, dtype=np.float32), image_area=1000, min_frac=0.1, max_frac=0.9
    )
    assert len(kept) == 0


# ---------------------------------------------------- containment (the key)
def test_a_face_printed_on_a_pack_is_suppressed():
    """The rule that makes an open-vocabulary detector usable on a shelf.

    The inner box has a tiny IoU with the pack, so ordinary NMS keeps it. It is
    95% *contained* in the pack, so containment suppression removes it.
    """
    pack = [0, 0, 200, 400]
    printed_face = [60, 60, 140, 150]
    boxes = np.array([pack, printed_face], dtype=np.float32)
    scores = np.array([0.6, 0.9], dtype=np.float32)

    kept, _ = suppress_contained(boxes, scores, ioa_threshold=0.70)
    assert len(kept) == 1
    assert kept[0].tolist() == pack  # the outer product box survives


def test_neighbouring_products_are_both_kept():
    boxes = np.array([[0, 0, 100, 300], [110, 0, 210, 300]], dtype=np.float32)
    scores = np.array([0.9, 0.9], dtype=np.float32)

    kept, _ = suppress_contained(boxes, scores)
    assert len(kept) == 2


def test_slightly_overlapping_products_are_both_kept():
    boxes = np.array([[0, 0, 100, 300], [80, 0, 180, 300]], dtype=np.float32)
    kept, _ = suppress_contained(boxes, np.array([0.9, 0.9], dtype=np.float32))
    assert len(kept) == 2


def test_suppression_is_a_no_op_for_a_single_box():
    boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
    kept, _ = suppress_contained(boxes, np.array([0.9], dtype=np.float32))
    assert len(kept) == 1


# ------------------------------------------------------------ reading order
def test_boxes_are_ordered_shelf_row_then_left_to_right():
    boxes = np.array(
        [
            [300, 10, 400, 110],   # row 0, right
            [10, 200, 110, 300],   # row 1, left
            [10, 10, 110, 110],    # row 0, left
            [300, 200, 400, 300],  # row 1, right
        ],
        dtype=np.float32,
    )
    scores = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)

    ordered, ordered_scores = sort_reading_order(boxes, scores)
    assert [b[0] for b in ordered] == [10, 300, 10, 300]
    assert [b[1] for b in ordered] == [10, 10, 200, 200]
    # Scores must travel with their boxes.
    assert ordered_scores.tolist() == pytest.approx([0.3, 0.1, 0.2, 0.4])


def test_reading_order_is_deterministic():
    boxes = np.array([[50, 50, 150, 150], [10, 10, 110, 110]], dtype=np.float32)
    scores = np.array([0.5, 0.6], dtype=np.float32)

    first, _ = sort_reading_order(boxes.copy(), scores.copy())
    second, _ = sort_reading_order(boxes.copy(), scores.copy())
    assert first.tolist() == second.tolist()


# ------------------------------------------------------------- integration
@pytest.mark.integration
def test_real_detector_finds_products_on_a_sample_shelf():
    """Loads the real weights. Needs RUN_INTEGRATION=1."""
    from pathlib import Path

    import cv2

    from app.common.config import get_settings
    from app.common.utils import resize_to_max_dim
    from app.detector.detector import get_detector

    sample = Path(__file__).resolve().parents[1] / "sample_data" / "input"
    images = sorted(sample.glob("*.jpg"))
    if not images:
        pytest.skip("no sample images available")

    settings = get_settings()
    detector = get_detector(settings)
    image, _ = resize_to_max_dim(cv2.imread(str(images[0])), settings.max_image_dim)

    result = detector.detect(image)

    assert len(result.detections) >= 10, "a retail shelf should yield many products"
    assert all(d.class_name == "product" for d in result.detections)
    assert all(d.bbox.area > 0 for d in result.detections)

    ids = [d.detection_id for d in result.detections]
    assert len(ids) == len(set(ids)), "detection ids must be unique"


@pytest.mark.integration
def test_real_detector_returns_empty_for_a_blank_image():
    from app.common.config import get_settings
    from app.detector.detector import get_detector

    detector = get_detector(get_settings())
    blank = np.full((640, 640, 3), 255, dtype=np.uint8)

    result = detector.detect(blank, confidence=0.5)
    assert isinstance(result.detections, list)  # empty is fine, a crash is not
