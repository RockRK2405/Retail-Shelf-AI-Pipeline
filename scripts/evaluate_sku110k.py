#!/usr/bin/env python3
"""Evaluate the detector against SKU-110K ground truth.

SKU-110K [Goldman et al., CVPR 2019] is the canonical densely-packed retail
benchmark: ~11.7k shelf images, single class ("object"), averaging ~147
annotated facings per image. Because it is single-class it measures the
**detection** stage only -- it carries no brand or SKU identity, so it cannot
score the grouping stage.

This computes standard COCO-style metrics from scratch (no pycocotools
dependency): AP at a range of IoU thresholds, plus precision/recall/F1 at a
fixed operating point.

    python scripts/evaluate_sku110k.py --data /tmp/sku/SKU110K_fixed --limit 200

Nothing here is tuned on SKU-110K. The detector runs with the same parameters
committed in the repository, which were selected on unrelated shelf photos.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------
def load_annotations(
    csv_path: Path, limit: int | None, seed: int, available: set[str] | None = None
) -> dict[str, np.ndarray]:
    """Parse the SKU-110K annotation CSV into {image_name: (N,4) xyxy}.

    ``available`` restricts parsing to images present on disk *before* sampling,
    so ``limit`` yields exactly that many evaluable images.
    """
    boxes: dict[str, list[list[float]]] = defaultdict(list)
    with csv_path.open(newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 8:
                continue
            name = row[0]
            if available is not None and name not in available:
                continue
            x1, y1, x2, y2 = map(float, row[1:5])
            boxes[name].append([x1, y1, x2, y2])

    names = sorted(boxes)
    if limit is not None and limit < len(names):
        # Deterministic sample so the reported number is reproducible.
        rng = np.random.default_rng(seed)
        names = sorted(rng.choice(names, size=limit, replace=False).tolist())

    return {n: np.asarray(boxes[n], dtype=np.float32) for n in names}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)

    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def match_image(
    pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, iou_threshold: float
) -> tuple[np.ndarray, int]:
    """Greedy highest-score-first matching, one GT per prediction.

    Returns a boolean TP flag per prediction (ordered by descending score) and
    the ground-truth count. This is the standard COCO matching rule.
    """
    order = np.argsort(-scores)
    pred = pred[order]
    tp = np.zeros(len(pred), dtype=bool)
    if len(gt) == 0 or len(pred) == 0:
        return tp, len(gt)

    ious = iou_matrix(pred, gt)
    taken = np.zeros(len(gt), dtype=bool)
    for i in range(len(pred)):
        candidates = np.where(~taken, ious[i], -1.0)
        best = int(np.argmax(candidates))
        if candidates[best] >= iou_threshold:
            tp[i] = True
            taken[best] = True
    return tp, len(gt)


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """101-point interpolated AP (COCO convention)."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0

    order = np.argsort(-scores)
    tp = tp[order].astype(np.float64)
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1.0 - tp)

    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Make precision monotonically decreasing, then sample at 101 recalls.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    sampled = np.interp(grid, recall, precision, left=precision[0], right=0.0)
    return float(sampled.mean())


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="SKU110K_fixed root")
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--limit", type=int, default=200, help="images to evaluate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "sku110k_eval.json")
    parser.add_argument(
        "--raw", action="store_true",
        help="bypass the retail post-processing, to isolate its contribution",
    )
    args = parser.parse_args()

    import cv2

    from app.common.config import get_settings
    from app.common.logging import configure_logging
    from app.common.utils import resize_to_max_dim

    settings = get_settings()
    configure_logging("eval", "ERROR", False)

    annotations = args.data / "annotations" / f"annotations_{args.split}.csv"
    images_dir = args.data / "images"
    if not annotations.is_file():
        print(f"Annotations not found: {annotations}", file=sys.stderr)
        return 1

    print(f"Loading {annotations.name} ...")
    on_disk = {p.name for p in images_dir.glob("*.jpg")}
    gt_all = load_annotations(annotations, args.limit, args.seed, available=on_disk)
    if not gt_all:
        print("No annotated images found on disk.", file=sys.stderr)
        return 1

    print(f"Evaluating {len(gt_all)} {args.split} images "
          f"({sum(len(v) for v in gt_all.values()):,} ground-truth facings)\n")

    if args.raw:
        from app.detector.detector import UltralyticsDetector
        detector = UltralyticsDetector(settings, family=settings.detector_backend)
    else:
        from app.detector.detector import get_detector
        detector = get_detector(settings)

    iou_grid = np.round(np.arange(0.50, 0.96, 0.05), 2)
    per_iou: dict[float, dict[str, list]] = {
        t: {"tp": [], "scores": [], "n_gt": 0} for t in iou_grid
    }
    latencies: list[float] = []
    n_pred_total = 0

    for index, (name, gt) in enumerate(sorted(gt_all.items()), start=1):
        image = cv2.imread(str(images_dir / name))
        if image is None:
            continue
        original_h, original_w = image.shape[:2]
        working, scale = resize_to_max_dim(image, settings.max_image_dim)

        start = time.perf_counter()
        if args.raw:
            result = _detect_raw(detector, working, args.confidence, settings)
        else:
            result = detector.detect(working, confidence=args.confidence)
        latencies.append((time.perf_counter() - start) * 1000)

        if args.raw:
            pred, scores = result
        else:
            pred = np.array(
                [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in result.detections],
                dtype=np.float32,
            ).reshape(-1, 4)
            scores = np.array([d.confidence for d in result.detections], dtype=np.float32)

        # Predictions are in the working frame; ground truth is in original pixels.
        if scale != 1.0 and len(pred):
            pred = pred / scale
        n_pred_total += len(pred)

        for threshold in iou_grid:
            tp, n_gt = match_image(pred, scores, gt, float(threshold))
            per_iou[threshold]["tp"].append(tp)
            per_iou[threshold]["scores"].append(scores[np.argsort(-scores)])
            per_iou[threshold]["n_gt"] += n_gt

        if index % 25 == 0 or index == len(gt_all):
            print(f"  {index}/{len(gt_all)} images  "
                  f"({np.mean(latencies):.0f} ms/img)")

    # ---- aggregate ----
    aps: dict[str, float] = {}
    for threshold in iou_grid:
        bucket = per_iou[threshold]
        tp = np.concatenate(bucket["tp"]) if bucket["tp"] else np.zeros(0, dtype=bool)
        scores = np.concatenate(bucket["scores"]) if bucket["scores"] else np.zeros(0)
        aps[f"AP@{threshold:.2f}"] = average_precision(tp, scores, bucket["n_gt"])

    # Precision / recall / F1 at IoU 0.50 across every prediction kept.
    bucket = per_iou[0.50]
    tp_all = np.concatenate(bucket["tp"])
    n_gt = bucket["n_gt"]
    tp_count = int(tp_all.sum())
    precision = tp_count / max(len(tp_all), 1)
    recall = tp_count / max(n_gt, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    report = {
        "dataset": "SKU-110K",
        "split": args.split,
        "images": len(gt_all),
        "ground_truth_boxes": int(n_gt),
        "predicted_boxes": int(n_pred_total),
        "post_processing": "disabled (raw detector)" if args.raw else "enabled",
        "confidence_threshold": args.confidence or settings.detection_confidence,
        "detector": Path(settings.detector_weights).name,
        "mAP@0.50": aps["AP@0.50"],
        "mAP@0.75": aps["AP@0.75"],
        "mAP@0.50:0.95": float(np.nanmean(list(aps.values()))),
        "precision@0.50": precision,
        "recall@0.50": recall,
        "f1@0.50": f1,
        "per_iou_ap": aps,
        "mean_latency_ms": float(np.mean(latencies)),
        "device": settings.device,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    print(f"\n{'=' * 58}")
    print(f"  SKU-110K {args.split} — {len(gt_all)} images, "
          f"{n_gt:,} GT boxes, post-proc {'OFF' if args.raw else 'ON'}")
    print(f"{'=' * 58}")
    print(f"  mAP@0.50       {report['mAP@0.50']:.4f}")
    print(f"  mAP@0.75       {report['mAP@0.75']:.4f}")
    print(f"  mAP@0.50:0.95  {report['mAP@0.50:0.95']:.4f}")
    print(f"  precision@0.50 {precision:.4f}")
    print(f"  recall@0.50    {recall:.4f}")
    print(f"  F1@0.50        {f1:.4f}")
    print(f"  predictions    {n_pred_total:,} vs {n_gt:,} ground truth")
    print(f"  latency        {report['mean_latency_ms']:.0f} ms/image ({settings.device})")
    print(f"\n  written to {args.out}")
    return 0


def _detect_raw(detector, image, confidence, settings):
    """Run the model with NO retail post-processing, to isolate its effect."""
    conf = settings.detection_confidence if confidence is None else confidence
    result = detector._model.predict(
        image, imgsz=settings.detection_imgsz, conf=conf,
        iou=settings.detection_iou, max_det=settings.detection_max_det,
        agnostic_nms=True, device=settings.device, verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return (
        result.boxes.xyxy.cpu().numpy().astype(np.float32),
        result.boxes.conf.cpu().numpy().astype(np.float32),
    )


if __name__ == "__main__":
    raise SystemExit(main())
