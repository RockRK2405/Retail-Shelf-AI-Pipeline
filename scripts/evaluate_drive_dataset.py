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

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_MIMETYPES = {
    "image/jpeg", "image/png", "image/bmp", "image/webp", "image/jpg",
}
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
        return [
            RemoteImage(p.name, str(p), p.stat().st_size)
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]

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

    def list_images(self) -> list[RemoteImage]:
        if self.kind == "file":
            meta = self._get(f"files/{self.id}", fields="id,name,mimeType,size")
            return [RemoteImage(meta["name"], meta["id"], _int(meta.get("size")))]

        images: list[RemoteImage] = []
        page_token: str | None = None
        while True:
            params = {
                "q": f"'{self.id}' in parents and trashed = false",
                "fields": "nextPageToken, files(id, name, mimeType, size)",
                "pageSize": 1000,
                "includeItemsFromAllDrives": "true",
                "orderBy": "name",
            }
            if page_token:
                params["pageToken"] = page_token
            body = self._get("files", **params)

            for f in body.get("files", []):
                mime = f.get("mimeType", "")
                if mime in IMAGE_MIMETYPES or Path(f["name"]).suffix.lower() in IMAGE_SUFFIXES:
                    images.append(RemoteImage(f["name"], f["id"], _int(f.get("size"))))

            page_token = body.get("nextPageToken")
            if not page_token:
                break
        return sorted(images, key=lambda i: i.name)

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
    path: Path
    done: dict[str, dict] = field(default_factory=dict)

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

    pending = [i for i in images if i.name not in manifest.done]
    if args.limit:
        pending = pending[: args.limit]

    print(f"  {len(images)} image(s) in source, {len(manifest.done)} already done, "
          f"{len(pending)} to process\n")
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
                backend.fetch(image, local)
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
                brands = ", ".join(row["brands"][:4]) or "—"
                print(f"  [{index}/{len(pending)}] {image.name[:38]:<38} "
                      f"{row['detections']:>4} prod {row['groups']:>3} grp  "
                      f"{row['wall_ms']:>7.0f}ms  {brands}")

            except KeyboardInterrupt:
                print("\nInterrupted. Progress is saved; re-run to resume.")
                break
            except Exception as exc:
                failures += 1
                row = {
                    "image": image.name,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "wall_ms": round((time.perf_counter() - started) * 1000, 1),
                }
                print(f"  [{index}/{len(pending)}] {image.name[:38]:<38} FAILED  {row['error'][:60]}")
                traceback.print_exc(file=open(args.out / "errors.log", "a"))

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
    print(f"  results: {args.out}")
    return 0 if failures == 0 else 2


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
        "results": sorted(rows, key=lambda r: r["image"]),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
