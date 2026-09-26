"""Visualisation: colour assignment, rendering and file output."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.common.errors import VisualizationError
from app.detector.schemas import BBox, Detection
from app.grouping.schemas import GroupingResult, ProductGroup
from app.visualization import renderer


@pytest.fixture
def grouping(sample_detections) -> GroupingResult:
    groups = [
        ProductGroup("group_001", ["det_001", "det_002"], label="MERRIES", label_source="ocr"),
        ProductGroup("group_002", ["det_003", "det_004"], label="group_002"),
        ProductGroup("group_003", ["det_005"], label="group_003"),
    ]
    assignments, labels = {}, {}
    for group in groups:
        for detection_id in group.detection_ids:
            assignments[detection_id] = group.group_id
            labels[detection_id] = group.label
    return GroupingResult(groups=groups, assignments=assignments, labels=labels)


# ------------------------------------------------------------------ colour
def test_colour_is_deterministic_for_a_group():
    assert renderer.color_for_group("group_001", 0) == renderer.color_for_group("group_001", 0)
    assert renderer.color_for_group("group_007") == renderer.color_for_group("group_007")


def test_different_groups_get_different_colours():
    palette = renderer.build_palette([f"group_{i:03d}" for i in range(12)])
    assert len(set(palette.values())) >= 10, "colours must be well separated"


def test_palette_is_not_limited_to_a_fixed_number_of_groups():
    palette = renderer.build_palette([f"group_{i:03d}" for i in range(80)])
    assert len(palette) == 80
    assert all(len(c) == 3 and all(0 <= v <= 255 for v in c) for c in palette.values())


def test_adjacent_groups_are_visually_distinct():
    first = renderer.color_for_group("group_001", 0)
    second = renderer.color_for_group("group_002", 1)
    assert sum(abs(a - b) for a, b in zip(first, second)) > 60


# ----------------------------------------------------------------- render
def test_render_preserves_the_original_image(shelf_image, sample_detections, grouping):
    before = shelf_image.copy()
    renderer.render(shelf_image, sample_detections, grouping)
    assert np.array_equal(shelf_image, before), "the input image must not be mutated"


def test_render_returns_a_same_sized_canvas(shelf_image, sample_detections, grouping):
    canvas = renderer.render(shelf_image, sample_detections, grouping)
    assert canvas.shape == shelf_image.shape
    assert canvas.dtype == np.uint8


def test_render_actually_draws_something(shelf_image, sample_detections, grouping):
    canvas = renderer.render(shelf_image, sample_detections, grouping)
    assert not np.array_equal(canvas, shelf_image)


def test_boxes_of_one_group_share_a_colour(shelf_image, grouping):
    """Two detections in the same group must be drawn in the same colour."""
    detections = [
        Detection("det_001", BBox(10, 10, 110, 210), 0.9),
        Detection("det_002", BBox(200, 10, 300, 210), 0.9),
    ]
    canvas = renderer.render(shelf_image, detections, grouping, show_legend=False)

    expected = renderer.color_for_group("group_001", 0)
    first_edge = canvas[110, 10]
    second_edge = canvas[110, 200]
    assert tuple(int(v) for v in first_edge) == expected
    assert tuple(int(v) for v in second_edge) == expected


def test_render_handles_zero_detections(shelf_image):
    canvas = renderer.render(shelf_image, [], GroupingResult())
    assert canvas.shape == shelf_image.shape


def test_render_handles_a_box_on_the_image_edge(shelf_image, grouping):
    """A label drawn at y=0 must flip below the box instead of off-canvas."""
    detections = [Detection("det_001", BBox(0, 0, 100, 100), 0.9)]
    canvas = renderer.render(shelf_image, detections, grouping)
    assert canvas.shape == shelf_image.shape


def test_render_rejects_an_empty_image():
    with pytest.raises(VisualizationError):
        renderer.render(np.zeros((0, 0, 3), dtype=np.uint8), [], GroupingResult())


def test_unassigned_detection_does_not_crash_rendering(shelf_image):
    detections = [Detection("det_999", BBox(10, 10, 100, 100), 0.5)]
    canvas = renderer.render(shelf_image, detections, GroupingResult())
    assert canvas.shape == shelf_image.shape


# ------------------------------------------------------------------- save
def test_save_writes_a_readable_jpeg(tmp_path: Path, shelf_image, sample_detections, grouping):
    canvas = renderer.render(shelf_image, sample_detections, grouping)
    out = tmp_path / "nested" / "viz.jpg"

    saved = renderer.save(canvas, out)

    assert saved.is_file() and saved.stat().st_size > 0
    reloaded = cv2.imread(str(saved))
    assert reloaded is not None
    assert reloaded.shape == shelf_image.shape


def test_short_label_formatting():
    assert renderer._short_label("group_001") == "G1"
    assert renderer._short_label("group_012") == "G12"
    assert renderer._short_label("MERRIES") == "MERRIES"
