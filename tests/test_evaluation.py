"""The SKU-110K metric implementation.

These guard the evaluation harness itself. A wrong AP implementation would
silently produce a plausible-looking number, which is worse than no number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_sku110k import (  # noqa: E402
    average_precision,
    iou_matrix,
    match_image,
)


def box(x: float, y: float, w: float = 10, h: float = 10) -> list[float]:
    return [x, y, x + w, y + h]


# ------------------------------------------------------------------- IoU
def test_identical_boxes_have_iou_one():
    a = np.array([box(0, 0)], dtype=np.float32)
    assert iou_matrix(a, a)[0, 0] == pytest.approx(1.0)


def test_half_overlapping_boxes():
    a = np.array([box(0, 0, 10, 10)], dtype=np.float32)
    b = np.array([box(5, 0, 10, 10)], dtype=np.float32)
    # intersection 50, union 150
    assert iou_matrix(a, b)[0, 0] == pytest.approx(1 / 3, abs=1e-5)


def test_disjoint_boxes_have_iou_zero():
    a = np.array([box(0, 0)], dtype=np.float32)
    b = np.array([box(100, 100)], dtype=np.float32)
    assert iou_matrix(a, b)[0, 0] == 0.0


def test_iou_handles_empty_inputs():
    empty = np.zeros((0, 4), dtype=np.float32)
    assert iou_matrix(empty, np.array([box(0, 0)], dtype=np.float32)).shape == (0, 1)


# -------------------------------------------------------------- matching
def test_perfect_predictions_give_ap_one():
    gt = np.array([box(i * 20, 0) for i in range(5)], dtype=np.float32)
    scores = np.linspace(0.9, 0.5, 5).astype(np.float32)
    tp, n_gt = match_image(gt.copy(), scores, gt, 0.5)

    assert tp.sum() == 5 and n_gt == 5
    assert average_precision(tp, np.sort(scores)[::-1], n_gt) == pytest.approx(1.0)


def test_duplicate_predictions_are_not_double_counted():
    """Three predictions on one object must yield one TP and two FPs."""
    gt = np.array([box(0, 0)], dtype=np.float32)
    pred = np.array([box(0, 0)] * 3, dtype=np.float32)
    tp, _ = match_image(pred, np.array([0.9, 0.8, 0.7], dtype=np.float32), gt, 0.5)
    assert tp.sum() == 1


def test_all_false_positives_give_ap_zero():
    gt = np.array([box(0, 0)], dtype=np.float32)
    pred = np.array([box(500, 500), box(600, 600)], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    tp, n_gt = match_image(pred, scores, gt, 0.5)

    assert tp.sum() == 0
    assert average_precision(tp, scores, n_gt) == 0.0


def test_matching_respects_the_iou_threshold():
    gt = np.array([box(0, 0, 10, 10)], dtype=np.float32)
    shifted = np.array([box(5, 0, 10, 10)], dtype=np.float32)  # IoU = 1/3
    score = np.array([0.9], dtype=np.float32)

    assert match_image(shifted, score, gt, 0.25)[0][0]
    assert not match_image(shifted, score, gt, 0.50)[0][0]


def test_missed_objects_reduce_recall_and_ap():
    gt = np.array([box(i * 20, 0) for i in range(5)], dtype=np.float32)
    pred = gt[:2].copy()
    scores = np.array([0.9, 0.8], dtype=np.float32)
    tp, n_gt = match_image(pred, scores, gt, 0.5)

    assert tp.sum() == 2 and n_gt == 5
    assert 0.0 < average_precision(tp, scores, n_gt) < 1.0


# ------------------------------------------------------------------- AP
def test_ap_is_nan_without_ground_truth():
    assert np.isnan(average_precision(np.zeros(0, dtype=bool), np.zeros(0), 0))


def test_ap_is_zero_when_nothing_is_predicted():
    assert average_precision(np.zeros(0, dtype=bool), np.zeros(0), 10) == 0.0


def test_higher_scored_true_positives_raise_ap():
    """Ranking matters: TPs ahead of FPs must score better than the reverse."""
    good = average_precision(
        np.array([True, True, False, False]),
        np.array([0.9, 0.8, 0.7, 0.6]), 2,
    )
    bad = average_precision(
        np.array([False, False, True, True]),
        np.array([0.9, 0.8, 0.7, 0.6]), 2,
    )
    assert good > bad
