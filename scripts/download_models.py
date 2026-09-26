#!/usr/bin/env python3
"""Fetch the model weights this project needs into ``models/``.

Both files are published as release assets on the Ultralytics GitHub
repository, which is the only place they are downloaded from:

  https://github.com/ultralytics/assets/releases

* ``yoloe-11s-seg-pf.pt`` -- YOLOE-11s, prompt-free open-vocabulary detector,
  used class-agnostically as the product detector.
* ``yolo11n-cls.pt``      -- YOLO11n classification model pretrained on
  ImageNet-1k, used as the crop embedding extractor.

The OCR models ship inside the ``rapidocr-onnxruntime`` wheel, so pip installs
them and there is nothing to download here.

Run it with no arguments; it skips anything already present.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "models"

RELEASE_BASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"

MODELS: dict[str, dict[str, object]] = {
    "yoloe-11s-seg-pf.pt": {
        "url": f"{RELEASE_BASE}/yoloe-11s-seg-pf.pt",
        "min_bytes": 20_000_000,
        "purpose": "product detector (open-vocabulary, used class-agnostically)",
    },
    "yolo11n-cls.pt": {
        "url": f"{RELEASE_BASE}/yolo11n-cls.pt",
        "min_bytes": 4_000_000,
        "purpose": "crop embedding extractor (ImageNet-1k pretrained)",
    },
}


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def download(name: str, spec: dict[str, object], target_dir: Path, force: bool) -> bool:
    target = target_dir / name
    min_bytes = int(spec["min_bytes"])  # type: ignore[arg-type]

    if target.is_file() and target.stat().st_size >= min_bytes and not force:
        print(f"  [skip] {name} already present ({human(target.stat().st_size)})")
        return True

    url = str(spec["url"])
    print(f"  [get ] {name} <- {url}")
    partial = target.with_suffix(target.suffix + ".part")

    try:
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            read = 0
            while chunk := response.read(262_144):
                handle.write(chunk)
                read += len(chunk)
                if total:
                    pct = 100 * read / total
                    print(f"\r         {pct:5.1f}%  {human(read)}", end="", flush=True)
            print()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        print(f"  [FAIL] {name}: {exc}", file=sys.stderr)
        return False

    if partial.stat().st_size < min_bytes:
        partial.unlink(missing_ok=True)
        print(f"  [FAIL] {name}: download truncated", file=sys.stderr)
        return False

    partial.replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()[:16]
    print(f"  [ ok ] {name}  {human(target.stat().st_size)}  sha256:{digest}…")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="target directory")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    args.dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model weights into {args.dir}\n")

    failures = []
    for name, spec in MODELS.items():
        print(f"{name}  ({spec['purpose']})")
        if not download(name, spec, args.dir, args.force):
            failures.append(name)
        print()

    if failures:
        print(
            "Could not download: " + ", ".join(failures) + "\n"
            "Check your network/proxy and retry. The application also falls back to\n"
            "letting Ultralytics fetch weights on first use.",
            file=sys.stderr,
        )
        return 1

    print("All model weights are in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
