"""The Drive dataset streaming evaluator.

Covers link parsing, manifest resumability and local listing. Network backends
are not exercised here -- they need credentials and a live folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_drive_dataset import (  # noqa: E402
    LocalBackend,
    Manifest,
    parse_drive_id,
)


# ------------------------------------------------------------ link parsing
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://drive.google.com/drive/folders/1AbC_defGHI-jkl123", ("folder", "1AbC_defGHI-jkl123")),
        ("https://drive.google.com/drive/folders/1AbC_defGHI-jkl123?usp=sharing", ("folder", "1AbC_defGHI-jkl123")),
        ("https://drive.google.com/file/d/1XyZ_abcDEF-ghi789/view", ("file", "1XyZ_abcDEF-ghi789")),
        ("https://drive.google.com/open?id=1QqQ_rstUVW-xyz456", ("file", "1QqQ_rstUVW-xyz456")),
        ("1BareFolderId_abc123", ("folder", "1BareFolderId_abc123")),
    ],
)
def test_drive_links_are_parsed(url, expected):
    assert parse_drive_id(url) == expected


@pytest.mark.parametrize("bad", ["", "not a link", "https://example.com/x", "short"])
def test_unparseable_sources_raise(bad):
    with pytest.raises(ValueError):
        parse_drive_id(bad)


# ---------------------------------------------------------------- listing
def test_local_backend_finds_only_images(tmp_path: Path):
    for name in ("a.jpg", "b.PNG", "c.webp", "notes.txt", "data.csv"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "d.jpeg").write_bytes(b"x")

    found = {i.name for i in LocalBackend(str(tmp_path)).list_images()}
    assert found == {"a.jpg", "b.PNG", "c.webp", "d.jpeg"}


def test_local_backend_rejects_a_missing_directory(tmp_path: Path):
    with pytest.raises(SystemExit):
        LocalBackend(str(tmp_path / "does-not-exist"))


# ------------------------------------------------------------- resumability
def test_manifest_round_trips(tmp_path: Path):
    manifest = Manifest(tmp_path / "m.jsonl")
    manifest.load()
    assert manifest.done == {}

    manifest.append({"image": "a.jpg", "status": "success", "detections": 12})
    manifest.append({"image": "b.jpg", "status": "error", "error": "boom"})

    reloaded = Manifest(tmp_path / "m.jsonl")
    reloaded.load()
    assert set(reloaded.done) == {"a.jpg", "b.jpg"}
    assert reloaded.done["a.jpg"]["detections"] == 12


def test_manifest_survives_a_truncated_final_line(tmp_path: Path):
    """A run killed mid-write must not make the manifest unreadable."""
    path = tmp_path / "m.jsonl"
    path.write_text(
        json.dumps({"image": "a.jpg", "status": "success"}) + "\n"
        + '{"image": "b.jpg", "status": "suc'          # interrupted
    )
    manifest = Manifest(path)
    manifest.load()
    assert set(manifest.done) == {"a.jpg"}


def test_completed_images_are_skipped_on_resume(tmp_path: Path):
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (tmp_path / name).write_bytes(b"x")

    manifest = Manifest(tmp_path / "m.jsonl")
    manifest.append({"image": "a.jpg", "status": "success"})

    images = LocalBackend(str(tmp_path)).list_images()
    pending = [i for i in images if i.name not in manifest.done]
    assert [i.name for i in pending] == ["b.jpg", "c.jpg"]


def test_api_backend_requires_a_key():
    from evaluate_drive_dataset import DriveApiBackend

    with pytest.raises(SystemExit, match="api-key"):
        DriveApiBackend("https://drive.google.com/drive/folders/1AbC_defGHI-jkl", api_key=None)


def test_only_successes_count_as_done(tmp_path: Path):
    """A failed image must be retried on resume, not silently skipped."""
    manifest = Manifest(tmp_path / "m.jsonl")
    manifest.append({"image": "ok.jpg", "status": "success"})
    manifest.append({"image": "bad.jpg", "status": "error", "error": "403"})

    assert manifest.succeeded == {"ok.jpg"}
    assert "bad.jpg" in manifest.done          # recorded for inspection
    assert "bad.jpg" not in manifest.succeeded  # but still pending


def test_resume_retries_failures_and_skips_successes(tmp_path: Path):
    for name in ("ok.jpg", "bad.jpg", "new.jpg"):
        (tmp_path / name).write_bytes(b"x")

    manifest = Manifest(tmp_path / "m.jsonl")
    manifest.append({"image": "ok.jpg", "status": "success"})
    manifest.append({"image": "bad.jpg", "status": "error"})

    images = LocalBackend(str(tmp_path)).list_images()
    pending = [i.name for i in images if i.name not in manifest.succeeded]
    assert sorted(pending) == ["bad.jpg", "new.jpg"]


# ------------------------------------------------------------- secret safety
def test_api_keys_are_redacted_from_error_text():
    """A Drive error quotes the request URL, which carries the API key.

    Without redaction a single 403 writes the caller's credential into the
    manifest and the error log -- which are committed artefacts.
    """
    from evaluate_drive_dataset import redact

    leaked = (
        "HTTPError: 403 for url: https://www.googleapis.com/drive/v3/files/abc"
        "?alt=media&key=AIzaSyFAKEKEY1234567890abcdefXYZ&supportsAllDrives=true"
    )
    cleaned = redact(leaked)
    assert "AIzaSy" not in cleaned
    assert "REDACTED" in cleaned
    assert "googleapis.com" in cleaned  # the useful part survives


@pytest.mark.parametrize(
    "text",
    [
        "bare AIzaSyFAKEKEY1234567890abcdefXYZ inline",
        "?key=AIzaSyFAKEKEY1234567890abcdefXYZ",
        "&access_token=ya29.SOMETHINGSECRET",
    ],
)
def test_credential_shapes_are_all_scrubbed(text):
    from evaluate_drive_dataset import redact

    cleaned = redact(text)
    assert "AIzaSy" not in cleaned
    assert "ya29.SOMETHINGSECRET" not in cleaned


def test_redaction_leaves_ordinary_text_alone():
    from evaluate_drive_dataset import redact

    msg = "InvalidImageError: Image is corrupted or could not be decoded."
    assert redact(msg) == msg
