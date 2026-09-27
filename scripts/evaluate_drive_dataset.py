#!/usr/bin/env python3
"""Stream a dataset from Google Drive and evaluate it one image at a time.

Designed for a Drive folder shared as "anyone with the link". Images are pulled
**one at a time**, run through the pipeline, written out, and deleted before the
next is fetched, so peak disk stays at one image regardless of dataset size.

The run is resumable: a JSONL manifest is appended after every image, and
re-running skips whatever is already recorded.

Three source backends
---------------------
``api``    Google Drive REST API on www.googleapis.com. Needs a free API key
           (no OAuth; the folder just has to be link-shared). This is the only
           backend that works from a network that blocks drive.google.com.
``gdown``  The `gdown` package against drive.google.com. Needs no API key, but
           needs drive.google.com to be reachable. Typical on a laptop.
``local``  A directory already on disk. Always works; useful for a dry run.

Examples
--------
    # From a link-shared Drive folder, using an API key
    python scripts/evaluate_drive_dataset.py \\
        --source "https://drive.google.com/drive/folders/<ID>?usp=sharing" \\
        --backend api --api-key "$GOOGLE_API_KEY"

    # Same folder on a laptop, no key needed
    pip install gdown
    python scripts/evaluate_drive_dataset.py --source "<folder link>" --backend gdown

    # Drive the running Flask server instead of importing the pipeline
    python scripts/evaluate_drive_dataset.py --source ... --backend api \\
        --api-key KEY --predict-url http://localhost:8000

    # Dry run on a local folder
    python scripts/evaluate_drive_dataset.py --source sample_data/input --backend local
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Anything that looks like a credential, so it never reaches a manifest, a log
# or a summary. Drive errors quote the full request URL, which carries the API
# key as a query parameter -- without this, a single 403 writes the key to disk.
_SECRET_PATTERNS = [
    re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z_-]{10,}"),
    re.compile(r"([?&]access_token=)[^&\s\"']+", re.IGNORECASE),
]


def redact(text: str) -> str:
    """Strip credentials out of a string before it is persisted."""
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(
            lambda m: (m.group(1) + "REDACTED") if m.groups() else "AIza...REDACTED",
            text,
        )
    return text
IMAGE_MIMETYPES = {
    "image/jpeg", "image/png", "image/bmp", "image/webp", "image/jpg",
}
FOLDER_MIMETYPE = "application/vnd.google-apps.folder"
DRIVE_API = "https://www.googleapis.com/drive/v3"


# --------------------------------------------------------------------------
# Source records
# --------------------------------------------------------------------------
@dataclass
class RemoteImage:
    """One image to evaluate, wherever it lives."""

    name: str
    identifier: str          # Drive file id, or a local path
    size: int | None = None
    annotation: str | None = None   # id/path of a matching annotation file


# --------------------------------------------------------------------------
# Link parsing
# --------------------------------------------------------------------------
def parse_drive_id(source: str) -> tuple[str, str]:
    """Extract an id from a Drive URL. Returns ``(kind, id)``.

    Handles the folder, file and open?id= URL shapes, and a bare id.
    """
    patterns = [
        ("folder", r"/folders/([A-Za-z0-9_-]{10,})"),
        ("file", r"/file/d/([A-Za-z0-9_-]{10,})"),
        ("file", r"[?&]id=([A-Za-z0-9_-]{10,})"),
    ]
    for kind, pattern in patterns:
        match = re.search(pattern, source)
        if match:
            return kind, match.group(1)

    if re.fullmatch(r"[A-Za-z0-9_-]{10,}", source.strip()):
        return "folder", source.strip()  # assume a folder id

    raise ValueError(
        f"Could not find a Drive id in {source!r}. Pass a folder link like "
        "https://drive.google.com/drive/folders/<ID>, a file link, or a bare id."
    )


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class LocalBackend:
    """A directory already on disk."""

    name = "local"

    def __init__(self, source: str, **_: object) -> None:
        self.root = Path(source).expanduser().resolve()
        if not self.root.is_dir():
            raise SystemExit(f"Not a directory: {self.root}")

    def list_images(self) -> list[RemoteImage]:
        images = [
            RemoteImage(p.name, str(p), p.stat().st_size)
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
        jsons = {p.name: str(p) for p in self.root.rglob("*.json")}
        for image in images:
            for candidate in (f"{image.name}.json", f"{Path(image.name).stem}.json"):
                if candidate in jsons:
                    image.annotation = jsons[candidate]
                    break
        return images

    def fetch_json(self, path: str) -> dict:
        return json.loads(Path(path).read_text())

    def fetch(self, image: RemoteImage, dest: Path) -> Path:
        shutil.copy(image.identifier, dest)
        return dest


class DriveApiBackend:
    """Google Drive REST API. Works wherever www.googleapis.com is reachable."""

    name = "api"

    def __init__(self, source: str, api_key: str | None = None, **_: object) -> None:
        if not api_key:
            raise SystemExit(
                "--backend api needs --api-key.\n"
                "Create one free at https://console.cloud.google.com/apis/credentials\n"
                "  (enable the Drive API, create an API key, restrict it to Drive)\n"
                "The folder only needs to be shared 'anyone with the link'."
            )
        import requests

        self.key = api_key
        self.kind, self.id = parse_drive_id(source)
        self.session = requests.Session()

    def _get(self, path: str, **params: object) -> dict:
        params.update(key=self.key, supportsAllDrives="true")
        response = self.session.get(f"{DRIVE_API}/{path}", params=params, timeout=60)
        if response.status_code == 403:
            raise SystemExit(
                "Drive API returned 403. Usual causes: the API key is not enabled "
                "for the Drive API, or the folder is not link-shared."
            )
        if response.status_code == 404:
            raise SystemExit(
                f"Drive API returned 404 for id {self.id}. Check the link and that "
                "sharing is set to 'anyone with the link'."
            )
        response.raise_for_status()
        return response.json()

    def _children(self, folder_id: str) -> list[dict]:
        """Every direct child of a folder, following pagination."""
        out: list[dict] = []
        page_token: str | None = None
        while True:
            params = {
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "nextPageToken, files(id, name, mimeType, size)",
                "pageSize": 1000,
                "includeItemsFromAllDrives": "true",
                "orderBy": "name",
            }
            if page_token:
                params["pageToken"] = page_token
            body = self._get("files", **params)
            out.extend(body.get("files", []))
            page_token = body.get("nextPageToken")
            if not page_token:
                return out

    def list_images(self) -> list[RemoteImage]:
        if self.kind == "file":
            meta = self._get(f"files/{self.id}", fields="id,name,mimeType,size")
            return [RemoteImage(meta["name"], meta["id"], _int(meta.get("size")))]

        # Walk the whole tree. Datasets are routinely laid out as
        # <root>/<dataset>/images and <root>/<dataset>/annotations, so a
        # non-recursive listing finds nothing at all.
        images: list[RemoteImage] = []
        annotations: dict[str, str] = {}
        queue = [self.id]
        seen: set[str] = set()

        while queue:
            folder = queue.pop()
            if folder in seen:
                continue
            seen.add(folder)

            for f in self._children(folder):
                mime, name = f.get("mimeType", ""), f["name"]
                if mime == FOLDER_MIMETYPE:
                    queue.append(f["id"])
                elif mime in IMAGE_MIMETYPES or Path(name).suffix.lower() in IMAGE_SUFFIXES:
                    images.append(RemoteImage(name, f["id"], _int(f.get("size"))))
                elif name.lower().endswith(".json"):
                    annotations[name] = f["id"]

        # Pair "001.jpg" with "001.jpg.json" or "001.json".
        for image in images:
            for candidate in (f"{image.name}.json", f"{Path(image.name).stem}.json"):
                if candidate in annotations:
                    image.annotation = annotations[candidate]
                    break

        if annotations:
            paired = sum(1 for i in images if i.annotation)
            print(f"  found {len(annotations)} JSON file(s); "
                  f"{paired}/{len(images)} image(s) have a matching annotation")
        return sorted(images, key=lambda i: i.name)

    def fetch_json(self, file_id: str) -> dict:
        response = self.session.get(
            f"{DRIVE_API}/files/{file_id}",
            params={"alt": "media", "key": self.key, "supportsAllDrives": "true"},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    def fetch(self, image: RemoteImage, dest: Path) -> Path:
        response = self.session.get(
            f"{DRIVE_API}/files/{image.identifier}",
            params={"alt": "media", "key": self.key, "supportsAllDrives": "true"},
            timeout=300,
            stream=True,
        )
        response.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)
        return dest


class GdownBackend:
    """drive.google.com via the `gdown` package. No API key required."""

    name = "gdown"

    def __init__(self, source: str, **_: object) -> None:
        try:
            import gdown  # noqa: F401
        except ImportError:
            raise SystemExit("--backend gdown needs: pip install gdown")
        self.source = source
        self.kind, self.id = parse_drive_id(source)
        self._staged: Path | None = None

    def list_images(self) -> list[RemoteImage]:
        import gdown

        if self.kind == "file":
            return [RemoteImage(f"{self.id}.jpg", self.id)]

        # gdown has no listing API, so mirror the folder once into a temp dir
        # and treat it as local from then on.
        self._staged = Path(tempfile.mkdtemp(prefix="drive_folder_"))
        print("  gdown: mirroring folder (one-off; the API backend streams instead)")
        gdown.download_folder(
            id=self.id, output=str(self._staged), quiet=False, use_cookies=False
        )
        return [
            RemoteImage(p.name, str(p), p.stat().st_size)
            for p in sorted(self._staged.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]

    def fetch(self, image: RemoteImage, dest: Path) -> Path:
        import gdown

        if Path(image.identifier).is_file():
            shutil.copy(image.identifier, dest)
            return dest
        gdown.download(id=image.identifier, output=str(dest), quiet=True)
        return dest

    def cleanup(self) -> None:
        if self._staged and self._staged.exists():
            shutil.rmtree(self._staged, ignore_errors=True)


BACKENDS = {"local": LocalBackend, "api": DriveApiBackend, "gdown": GdownBackend}


def _int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# Ground truth (Supervisely format)
# --------------------------------------------------------------------------
def parse_supervisely(payload: dict) -> dict[str, "np.ndarray"]:
    """Extract {classTitle: (N,4) xyxy} from a Supervisely annotation.

    Supervisely stores a rectangle as ``points.exterior = [[x1,y1],[x2,y2]]``.
    Only rectangles are read; polygons and bitmaps are ignored.
    """
    import numpy as np

    by_class: dict[str, list[list[float]]] = {}
    for obj in payload.get("objects", []):
        if obj.get("geometryType") not in (None, "rectangle"):
            continue
        exterior = (obj.get("points") or {}).get("exterior") or []
        if len(exterior) != 2:
            continue
        (x1, y1), (x2, y2) = exterior[0], exterior[1]
        title = obj.get("classTitle", "object")
        by_class.setdefault(title, []).append(
            [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        )
    return {k: np.asarray(v, dtype=np.float32) for k, v in by_class.items()}


def score_against_truth(
    predictions: "np.ndarray",
    scores: "np.ndarray",
    truth: dict[str, "np.ndarray"],
    product_class: str,
    iou_threshold: float = 0.5,
) -> dict:
    """Score one image: TP/FP/FN against the product class.

    Also reports how many of the *unmatched* predictions land on a non-product
    annotated class (typically ``Price``). Those are informative false
    positives: the detector found a real shelf object that simply is not a
    product, which is a different failure from hallucinating a box.
    """
    import numpy as np

    from evaluate_sku110k import iou_matrix, match_image

    gt = truth.get(product_class, np.zeros((0, 4), dtype=np.float32))
    tp_flags, n_gt = match_image(predictions, scores, gt, iou_threshold)

    tp = int(tp_flags.sum())
    fp = int(len(tp_flags) - tp)
    fn = int(n_gt - tp)

    # Which false positives are actually annotated as something else?
    on_other: dict[str, int] = {}
    if fp:
        order = np.argsort(-scores)
        unmatched = predictions[order][~tp_flags]
        for title, boxes in truth.items():
            if title == product_class or len(boxes) == 0 or len(unmatched) == 0:
                continue
            best = iou_matrix(unmatched, boxes).max(axis=1)
            hits = int((best >= iou_threshold).sum())
            if hits:
                on_other[title] = hits

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "gt_boxes": int(n_gt),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "fp_on_other_classes": on_other,
        "gt_class_counts": {k: int(len(v)) for k, v in truth.items()},
    }


# --------------------------------------------------------------------------
# Runners
# --------------------------------------------------------------------------
class InProcessRunner:
    """Import the pipeline directly. Lowest latency, no server needed."""

    def __init__(self, confidence: float | None, threshold: float | None) -> None:
        from app.common.config import get_settings
        from app.common.logging import configure_logging

        self.settings = get_settings()
        configure_logging("drive-eval", "ERROR", False)

        from app.detector.detector import get_detector
        from app.grouping.grouper import get_grouper

        print("  loading models (once) ...")
        started = time.perf_counter()
        self.detector = get_detector(self.settings)
        self.grouper = get_grouper(self.settings)
        print(f"  models ready in {time.perf_counter() - started:.1f}s\n")

        self.confidence = confidence
        self.threshold = threshold

    def run(self, image_path: Path, request_id: str, output_dir: Path) -> dict:
        import cv2

        from app.common.logging import Timings
        from app.common.utils import decode_image, resize_to_max_dim
        from app.gateway.schemas import build_predict_response
        from app.visualization import renderer

        timings = Timings()
        with timings.stage("preprocess_ms"):
            original = decode_image(image_path.read_bytes())
            working, _ = resize_to_max_dim(original, self.settings.max_image_dim)

        with timings.stage("detection_ms"):
            detection = self.detector.detect(working, confidence=self.confidence)
        with timings.stage("grouping_ms"):
            grouping = self.grouper.group(
                working, detection.detections, threshold=self.threshold
            )
        with timings.stage("visualization_ms"):
            canvas = renderer.render(working, detection.detections, grouping)
            out_image = output_dir / f"{request_id}_visualization.jpg"
            renderer.save(canvas, out_image)

        return build_predict_response(
            request_id=request_id,
            detection=detection,
            grouping=grouping,
            original_size=(original.shape[1], original.shape[0]),
            processed_size=(working.shape[1], working.shape[0]),
            timings=timings.as_dict(),
            visualization_url=f"/outputs/{out_image.name}",
            parameters={
                "confidence_threshold": self.confidence or self.settings.detection_confidence,
                "group_threshold": self.threshold or self.settings.grouping_threshold,
            },
        )


class HttpRunner:
    """Drive a running gateway through its public API."""

    def __init__(self, base_url: str, confidence: float | None, threshold: float | None) -> None:
        import requests

        self.base = base_url.rstrip("/")
        self.session = requests.Session()
        self.confidence = confidence
        self.threshold = threshold

        health = self.session.get(f"{self.base}/health", timeout=15)
        health.raise_for_status()
        print(f"  gateway healthy: {health.json()}\n")

    def run(self, image_path: Path, request_id: str, output_dir: Path) -> dict:
        data: dict[str, str] = {}
        if self.confidence is not None:
            data["confidence_threshold"] = str(self.confidence)
        if self.threshold is not None:
            data["group_threshold"] = str(self.threshold)

        with image_path.open("rb") as handle:
            response = self.session.post(
                f"{self.base}/predict",
                files={"image": (image_path.name, handle, "image/jpeg")},
                data=data,
                timeout=600,
            )
        response.raise_for_status()
        body = response.json()

        url = (body.get("visualization") or {}).get("url")
        if url:
            image = self.session.get(f"{self.base}{url}", timeout=120)
            if image.ok:
                (output_dir / f"{request_id}_visualization.jpg").write_bytes(image.content)
        return body


# --------------------------------------------------------------------------
# Manifest (resumability)
# --------------------------------------------------------------------------
@dataclass
class Manifest:
    """Append-only record of processed images, used to resume a run.

    Only *successful* images count as done. A failure is recorded so it can be
    inspected, but it is retried on the next run -- most failures here are
    transient (an API rate-limit, a dropped connection), and silently skipping
    them would quietly shrink the dataset.
    """

    path: Path
    done: dict[str, dict] = field(default_factory=dict)

    @property
    def succeeded(self) -> set[str]:
        return {k for k, v in self.done.items() if v.get("status") == "success"}

    def load(self) -> None:
        if not self.path.is_file():
            return
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a partially written last line
            if row.get("image"):
                self.done[row["image"]] = row

    def append(self, row: dict) -> None:
        with self.path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        self.done[row["image"]] = row


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, help="Drive folder/file link, id, or local dir")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="api")
    parser.add_argument("--api-key", default=None, help="Google API key (backend=api)")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "drive_eval")
    parser.add_argument("--limit", type=int, default=None, help="stop after N images")
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--predict-url", default=None,
                        help="drive a running gateway instead of importing the pipeline")
    parser.add_argument("--keep-images", action="store_true",
                        help="keep downloaded images (default: delete after each)")
    parser.add_argument("--restart", action="store_true", help="ignore an existing manifest")
    parser.add_argument("--product-class", default="Product",
                        help="annotation class counted as a product (default: Product)")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU threshold for matching against ground truth")
    parser.add_argument("--no-truth", action="store_true",
                        help="ignore annotations even when present")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(args.out / "manifest.jsonl")
    if args.restart:
        manifest.path.unlink(missing_ok=True)
    manifest.load()

    print(f"\nSource   : {args.source}")
    print(f"Backend  : {args.backend}")
    print(f"Output   : {args.out}")

    backend = BACKENDS[args.backend](args.source, api_key=args.api_key)

    print("\nListing images ...")
    try:
        images = backend.list_images()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Could not list the source: {exc}", file=sys.stderr)
        return 1

    if not images:
        print("No images found. Check the link and that sharing is 'anyone with the link'.",
              file=sys.stderr)
        return 1

    succeeded = manifest.succeeded
    retrying = sorted(set(manifest.done) - succeeded)
    pending = [i for i in images if i.name not in succeeded]
    if args.limit:
        pending = pending[: args.limit]

    print(f"  {len(images)} image(s) in source, {len(succeeded)} already done, "
          f"{len(pending)} to process")
    if retrying:
        print(f"  retrying {len(retrying)} previously failed: "
              f"{', '.join(retrying[:5])}{' ...' if len(retrying) > 5 else ''}")
    print()
    if not pending:
        print("Nothing to do.")
        _write_summary(args.out, manifest)
        return 0

    runner = (
        HttpRunner(args.predict_url, args.confidence, args.threshold)
        if args.predict_url
        else InProcessRunner(args.confidence, args.threshold)
    )

    images_dir = args.out / "images"
    if args.keep_images:
        images_dir.mkdir(exist_ok=True)

    staging = Path(tempfile.mkdtemp(prefix="drive_eval_"))
    failures = 0
    try:
        for index, image in enumerate(pending, start=1):
            stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(image.name).stem)[:80]
            suffix = Path(image.name).suffix.lower() or ".jpg"
            local = staging / f"{stem}{suffix}"
            started = time.perf_counter()

            try:
                _fetch_with_retry(backend, image, local)
                body = runner.run(local, stem, args.out)
                (args.out / f"{stem}_result.json").write_text(json.dumps(body, indent=2))

                summary = body.get("summary", {})
                row = {
                    "image": image.name,
                    "status": "success",
                    "detections": summary.get("detection_count", 0),
                    "groups": summary.get("group_count", 0),
                    "brands": [
                        g["label"] for g in body.get("groups", [])
                        if g.get("label_source") == "ocr"
                    ],
                    "processing_time_ms": body.get("processing_time_ms"),
                    "timings_ms": body.get("timings_ms", {}),
                    "wall_ms": round((time.perf_counter() - started) * 1000, 1),
                }

                # Score against ground truth when the dataset carries it.
                if image.annotation and not args.no_truth and hasattr(backend, "fetch_json"):
                    import numpy as np

                    truth = parse_supervisely(backend.fetch_json(image.annotation))
                    dets = body.get("detections", [])
                    pred = np.array(
                        [[d["bbox"]["x1"], d["bbox"]["y1"], d["bbox"]["x2"], d["bbox"]["y2"]]
                         for d in dets], dtype=np.float32).reshape(-1, 4)
                    conf = np.array([d.get("confidence", 0.0) for d in dets], dtype=np.float32)
                    row["truth"] = score_against_truth(
                        pred, conf, truth, args.product_class, args.iou
                    )

                brands = ", ".join(row["brands"][:4]) or "—"
                truth_note = ""
                if row.get("truth"):
                    t = row["truth"]
                    truth_note = (f"  | GT {t['gt_boxes']:>4}  P {t['precision']:.2f} "
                                  f"R {t['recall']:.2f}")
                print(f"  [{index}/{len(pending)}] {image.name[:26]:<26} "
                      f"{row['detections']:>4} prod {row['groups']:>3} grp "
                      f"{row['wall_ms']:>6.0f}ms{truth_note}  {brands[:28]}")

            except KeyboardInterrupt:
                print("\nInterrupted. Progress is saved; re-run to resume.")
                break
            except Exception as exc:
                failures += 1
                row = {
                    "image": image.name,
                    "status": "error",
                    "error": redact(f"{type(exc).__name__}: {exc}")[:300],
                    "wall_ms": round((time.perf_counter() - started) * 1000, 1),
                }
                print(f"  [{index}/{len(pending)}] {image.name[:26]:<26} FAILED  {row['error'][:70]}")
                with (args.out / "errors.log").open("a") as log:
                    log.write(redact(traceback.format_exc()) + "\n")

            manifest.append(row)

            if args.keep_images and local.exists():
                shutil.move(str(local), images_dir / local.name)
            elif local.exists():
                local.unlink()   # bounded disk: one image at a time
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if hasattr(backend, "cleanup"):
            backend.cleanup()

    summary = _write_summary(args.out, manifest)
    print(f"\n{'=' * 60}")
    print(f"  processed {summary['succeeded']}/{summary['images']} images"
          f"{f', {failures} failed' if failures else ''}")
    if summary["succeeded"]:
        print(f"  {summary['total_detections']:,} products, "
              f"{summary['total_groups']:,} groups, "
              f"mean {summary['mean_total_ms']:.0f} ms/image")
    gt = summary.get("ground_truth")
    if gt:
        print(f"\n  --- vs ground truth ({gt['scored_images']} images, "
              f"{gt['gt_boxes']:,} annotated boxes) ---")
        print(f"  precision {gt['precision']:.4f}   recall {gt['recall']:.4f}   "
              f"F1 {gt['f1']:.4f}")
        print(f"  TP {gt['true_positives']:,}  FP {gt['false_positives']:,}  "
              f"FN {gt['false_negatives']:,}")
        if gt["false_positives_on_other_classes"]:
            print(f"  false positives landing on other annotated classes: "
                  f"{gt['false_positives_on_other_classes']}")
    print(f"  results: {args.out}")
    return 0 if failures == 0 else 2


def _fetch_with_retry(backend, image: RemoteImage, dest: Path, attempts: int = 3) -> Path:
    """Fetch with backoff. Drive returns transient 403/429 under burst load."""
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            return backend.fetch(image, dest)
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _write_summary(out: Path, manifest: Manifest) -> dict:
    rows = list(manifest.done.values())
    ok = [r for r in rows if r.get("status") == "success"]
    summary = {
        "images": len(rows),
        "succeeded": len(ok),
        "failed": len(rows) - len(ok),
        "total_detections": sum(r.get("detections", 0) for r in ok),
        "total_groups": sum(r.get("groups", 0) for r in ok),
        "mean_detections": round(sum(r.get("detections", 0) for r in ok) / max(len(ok), 1), 1),
        "mean_total_ms": round(
            sum(r.get("processing_time_ms") or 0 for r in ok) / max(len(ok), 1), 1
        ),
        "images_with_ocr_brand": sum(1 for r in ok if r.get("brands")),
    }

    scored = [r for r in ok if r.get("truth")]
    if scored:
        tp = sum(r["truth"]["tp"] for r in scored)
        fp = sum(r["truth"]["fp"] for r in scored)
        fn = sum(r["truth"]["fn"] for r in scored)
        other: dict[str, int] = {}
        for r in scored:
            for k, v in r["truth"]["fp_on_other_classes"].items():
                other[k] = other.get(k, 0) + v
        classes: dict[str, int] = {}
        for r in scored:
            for k, v in r["truth"]["gt_class_counts"].items():
                classes[k] = classes.get(k, 0) + v
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        summary["ground_truth"] = {
            "scored_images": len(scored),
            "gt_boxes": tp + fn,
            "gt_class_counts": classes,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(precision + recall, 1e-12), 4),
            "false_positives_on_other_classes": other,
        }

    summary["results"] = sorted(rows, key=lambda r: r["image"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
