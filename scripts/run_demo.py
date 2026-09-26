#!/usr/bin/env python3
"""Run the pipeline over every image in ``sample_data/input`` and save results.

Two modes:

* default -- import the pipeline directly (no server needed)
* ``--api URL`` -- drive a running gateway over HTTP, exercising the real API

Outputs land in ``sample_data/output``: one annotated JPEG and one JSON file
per input, plus ``summary.json`` with the timing table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(input_dir: Path) -> list[Path]:
    return sorted(p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def run_local(images: list[Path], output_dir: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run the pipeline in-process."""
    import cv2

    from app.common.config import get_settings
    from app.common.logging import Timings, configure_logging
    from app.common.utils import decode_image, resize_to_max_dim
    from app.detector.detector import get_detector
    from app.gateway.schemas import build_predict_response
    from app.grouping.grouper import get_grouper
    from app.visualization import renderer

    settings = get_settings()
    configure_logging("demo", settings.log_level, settings.log_json)

    print("Loading models (once) ...")
    t0 = time.perf_counter()
    detector = get_detector(settings)
    grouper = get_grouper(settings)
    print(f"Models ready in {time.perf_counter() - t0:.1f}s\n")

    rows: list[dict[str, Any]] = []
    for path in images:
        timings = Timings()
        with timings.stage("preprocess_ms"):
            original = decode_image(path.read_bytes())
            working, scale = resize_to_max_dim(original, settings.max_image_dim)

        with timings.stage("detection_ms"):
            detection = detector.detect(working, confidence=args.confidence)

        with timings.stage("grouping_ms"):
            grouping = grouper.group(working, detection.detections, threshold=args.threshold)

        with timings.stage("visualization_ms"):
            canvas = renderer.render(working, detection.detections, grouping)
            out_image = output_dir / f"{path.stem}_visualization.jpg"
            renderer.save(canvas, out_image)

        body = build_predict_response(
            request_id=path.stem,
            detection=detection,
            grouping=grouping,
            original_size=(original.shape[1], original.shape[0]),
            processed_size=(working.shape[1], working.shape[0]),
            timings=timings.as_dict(),
            visualization_url=f"/outputs/{out_image.name}",
            parameters={
                "confidence_threshold": args.confidence or settings.detection_confidence,
                "group_threshold": args.threshold or settings.grouping_threshold,
            },
        )
        (output_dir / f"{path.stem}_result.json").write_text(json.dumps(body, indent=2))
        rows.append(_row(path, body))
        _print_row(rows[-1], grouping)

    return rows


def run_api(images: list[Path], output_dir: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Drive a running gateway through its public HTTP API."""
    import requests

    base = args.api.rstrip("/")
    health = requests.get(f"{base}/health", timeout=10)
    health.raise_for_status()
    print(f"Gateway healthy: {health.json()}\n")

    rows: list[dict[str, Any]] = []
    for path in images:
        data: dict[str, str] = {}
        if args.confidence is not None:
            data["confidence_threshold"] = str(args.confidence)
        if args.threshold is not None:
            data["group_threshold"] = str(args.threshold)

        with path.open("rb") as handle:
            response = requests.post(
                f"{base}/predict",
                files={"image": (path.name, handle, "image/jpeg")},
                data=data,
                timeout=300,
            )
        response.raise_for_status()
        body = response.json()

        (output_dir / f"{path.stem}_result.json").write_text(json.dumps(body, indent=2))

        url = (body.get("visualization") or {}).get("url")
        if url:
            image_response = requests.get(f"{base}{url}", timeout=60)
            if image_response.ok:
                (output_dir / f"{path.stem}_visualization.jpg").write_bytes(image_response.content)

        rows.append(_row(path, body))
        _print_row(rows[-1], None)

    return rows


def _row(path: Path, body: dict[str, Any]) -> dict[str, Any]:
    summary = body.get("summary", {})
    timings = body.get("timings_ms", {})
    return {
        "image": path.name,
        "detections": summary.get("detection_count", 0),
        "groups": summary.get("group_count", 0),
        "ocr_used": summary.get("ocr_used", False),
        "detection_ms": timings.get("detection_ms", 0.0),
        "grouping_ms": timings.get("grouping_ms", 0.0),
        "visualization_ms": timings.get("visualization_ms", 0.0),
        "total_ms": body.get("processing_time_ms", 0.0),
    }


def _print_row(row: dict[str, Any], grouping: Any) -> None:
    named = ""
    if grouping is not None:
        brands = [g.label for g in grouping.groups if g.label_source == "ocr"]
        if brands:
            named = "  brands: " + ", ".join(brands[:5])
    print(
        f"{row['image']:<14} {row['detections']:>4} products  "
        f"{row['groups']:>3} groups  "
        f"det {row['detection_ms']:>7.0f}ms  grp {row['grouping_ms']:>7.0f}ms  "
        f"total {row['total_ms']:>7.0f}ms{named}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "sample_data" / "input")
    parser.add_argument("--output", type=Path, default=ROOT / "sample_data" / "output")
    parser.add_argument("--api", type=str, default=None, help="Gateway base URL, e.g. http://localhost:8000")
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    if not args.input.is_dir():
        print(f"Input directory not found: {args.input}", file=sys.stderr)
        return 1

    images = find_images(args.input)
    if not images:
        print(
            f"No images found in {args.input}.\n"
            "Drop retail shelf photos (.jpg/.png) in there and run this again.",
            file=sys.stderr,
        )
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(images)} image(s) via {'API ' + args.api if args.api else 'in-process pipeline'}\n")

    rows = run_api(images, args.output, args) if args.api else run_local(images, args.output, args)

    total = sum(r["total_ms"] for r in rows)
    summary = {
        "images": len(rows),
        "mean_total_ms": round(total / max(len(rows), 1), 1),
        "mean_detections": round(sum(r["detections"] for r in rows) / max(len(rows), 1), 1),
        "results": rows,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nMean end-to-end latency: {summary['mean_total_ms']:.0f} ms")
    print(f"Outputs written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
