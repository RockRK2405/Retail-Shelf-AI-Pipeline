"""Shared utilities, config and the two pipeline topologies."""
from __future__ import annotations

import numpy as np
import pytest

from app.common.config import Settings, reset_settings_cache
from app.common.errors import (
    ImageTooLargeError,
    InvalidImageError,
    InvalidParameterError,
    MissingImageError,
    PipelineError,
)
from app.common.logging import Timings
from app.common.utils import (
    clamp_box,
    crop_box,
    decode_image,
    decode_image_b64,
    encode_image_b64,
    new_request_id,
    parse_bool_param,
    parse_float_param,
    resize_to_max_dim,
    safe_output_name,
    sniff_image_format,
    validate_upload,
)

ALLOWED = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


# ------------------------------------------------------------- validation
def test_magic_bytes_identify_real_formats(jpeg_bytes, png_bytes):
    assert sniff_image_format(jpeg_bytes) == "jpeg"
    assert sniff_image_format(png_bytes) == "png"
    assert sniff_image_format(b"not an image at all, really") is None


def test_a_renamed_text_file_is_rejected():
    """Extension is never trusted -- the bytes decide."""
    with pytest.raises(InvalidImageError):
        validate_upload(b"#!/bin/sh\nrm -rf /", "photo.jpg", max_bytes=10**6, allowed_extensions=ALLOWED)


def test_empty_upload_is_rejected():
    with pytest.raises(MissingImageError):
        validate_upload(b"", "x.jpg", max_bytes=10**6, allowed_extensions=ALLOWED)


def test_oversized_upload_is_rejected(jpeg_bytes):
    with pytest.raises(ImageTooLargeError):
        validate_upload(jpeg_bytes, "x.jpg", max_bytes=10, allowed_extensions=ALLOWED)


def test_valid_upload_passes(jpeg_bytes):
    assert validate_upload(jpeg_bytes, "shelf.jpg", max_bytes=10**7, allowed_extensions=ALLOWED) == "jpeg"


# ---------------------------------------------------------------- decoding
def test_decode_round_trips_an_image(jpeg_bytes, shelf_image):
    decoded = decode_image(jpeg_bytes)
    assert decoded.shape == shelf_image.shape


def test_decoding_corrupt_bytes_raises_a_typed_error(jpeg_bytes):
    with pytest.raises(InvalidImageError):
        decode_image(jpeg_bytes[:30])


# --------------------------------------------------------------- resizing
def test_large_images_are_downscaled_preserving_aspect_ratio():
    image = np.zeros((3000, 2000, 3), dtype=np.uint8)
    resized, scale = resize_to_max_dim(image, 1600)

    assert max(resized.shape[:2]) == 1600
    assert scale == pytest.approx(1600 / 3000)
    assert resized.shape[1] / resized.shape[0] == pytest.approx(2000 / 3000, rel=0.01)


def test_small_images_are_left_alone():
    image = np.zeros((400, 600, 3), dtype=np.uint8)
    resized, scale = resize_to_max_dim(image, 1600)
    assert scale == 1.0
    assert resized.shape == image.shape


def test_rescaled_boxes_map_back_to_original_coordinates():
    """A box found on the downscaled image must land on the original."""
    original = np.zeros((3000, 2000, 3), dtype=np.uint8)
    _, scale = resize_to_max_dim(original, 1600)

    x1_work, x2_work = 100, 300
    factor = 1.0 / scale
    assert round(x1_work * factor) == pytest.approx(187, abs=2)
    assert round(x2_work * factor) == pytest.approx(562, abs=2)


# --------------------------------------------------- transport encoding
def test_image_survives_base64_transport(shelf_image):
    """This is how images move between services -- no shared filesystem."""
    restored = decode_image_b64(encode_image_b64(shelf_image))
    assert restored.shape == shelf_image.shape
    assert np.abs(restored.astype(int) - shelf_image.astype(int)).mean() < 12  # JPEG loss


def test_malformed_base64_raises_a_typed_error():
    with pytest.raises(InvalidImageError):
        decode_image_b64("!!!not base64!!!")
    with pytest.raises(InvalidImageError):
        decode_image_b64("")


# ------------------------------------------------------------------ boxes
def test_boxes_are_clamped_into_the_image():
    assert clamp_box(-50, -20, 5000, 4000, 640, 480) == (0, 0, 640, 480)


def test_inverted_boxes_are_normalised():
    assert clamp_box(300, 200, 100, 50, 640, 480) == (100, 50, 300, 200)


def test_crop_matches_the_box(shelf_image):
    crop = crop_box(shelf_image, {"x1": 20, "y1": 80, "x2": 115, "y2": 320})
    assert crop.shape[:2] == (240, 95)


def test_crop_survives_an_out_of_bounds_box(shelf_image):
    crop = crop_box(shelf_image, {"x1": -10, "y1": -10, "x2": 9999, "y2": 9999})
    assert crop.shape[:2] == shelf_image.shape[:2]


# ------------------------------------------------------------- parameters
def test_numeric_parameters_are_range_checked():
    assert parse_float_param("0.5", "t", low=0.0, high=1.0) == pytest.approx(0.5)
    assert parse_float_param(None, "t", low=0.0, high=1.0, default=0.3) == pytest.approx(0.3)
    for bad in ("2.0", "-1", "abc"):
        with pytest.raises(InvalidParameterError):
            parse_float_param(bad, "t", low=0.0, high=1.0)


def test_boolean_parameters():
    assert parse_bool_param("true", False) is True
    assert parse_bool_param("0", True) is False
    assert parse_bool_param(None, True) is True


# ------------------------------------------------------------------ ids
def test_request_ids_are_unique_and_url_safe():
    ids = {new_request_id() for _ in range(500)}
    assert len(ids) == 500
    assert all(i.isalnum() for i in ids)


def test_output_names_cannot_escape_the_output_directory():
    for attack in ("../../etc/passwd", "a/b/c", "..\\..\\win.ini", "", "  "):
        name = safe_output_name(attack)
        assert "/" not in name and "\\" not in name and ".." not in name
        assert name.endswith(".jpg")


# ----------------------------------------------------------------- timings
def test_timings_record_every_stage():
    timings = Timings()
    with timings.stage("detection_ms"):
        pass
    with timings.stage("grouping_ms"):
        pass

    body = timings.as_dict()
    assert {"detection_ms", "grouping_ms", "total_ms"} <= set(body)
    assert all(v >= 0 for v in body.values())


# ------------------------------------------------------------------ errors
def test_errors_carry_a_stable_code_and_status():
    error = InvalidImageError("bad image")
    body = error.to_dict()
    assert body["code"] == "INVALID_IMAGE"
    assert error.http_status == 400
    assert isinstance(error, PipelineError)


# ------------------------------------------------------------------ config
def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("DETECTION_CONFIDENCE", "0.33")
    monkeypatch.setenv("GROUPING_THRESHOLD", "0.81")
    monkeypatch.setenv("OCR_ENABLED", "false")
    reset_settings_cache()

    settings = Settings()
    assert settings.detection_confidence == pytest.approx(0.33)
    assert settings.grouping_threshold == pytest.approx(0.81)
    assert settings.ocr_enabled is False
    reset_settings_cache()


def test_bad_environment_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("DETECTION_CONFIDENCE", "not-a-number")
    reset_settings_cache()
    assert Settings().detection_confidence == pytest.approx(0.05)
    reset_settings_cache()


# ---------------------------------------------------------------- topology
def test_inproc_mode_is_the_default(monkeypatch):
    monkeypatch.delenv("PIPELINE_MODE", raising=False)
    reset_settings_cache()
    assert Settings().pipeline_mode == "inproc"
    reset_settings_cache()


def test_http_mode_builds_networked_clients(monkeypatch):
    """Selecting 'http' must not import or load any model."""
    monkeypatch.setenv("PIPELINE_MODE", "http")
    reset_settings_cache()

    from app.gateway.pipeline import (
        HttpDetectionClient,
        HttpGroupingClient,
        build_clients,
    )

    detection, grouping = build_clients(Settings())
    assert isinstance(detection, HttpDetectionClient)
    assert isinstance(grouping, HttpGroupingClient)
    assert detection.mode == "http"
    reset_settings_cache()


def test_unreachable_service_raises_a_clean_error(monkeypatch):
    monkeypatch.setenv("PIPELINE_MODE", "http")
    monkeypatch.setenv("DETECTOR_URL", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("SERVICE_TIMEOUT_S", "2")
    reset_settings_cache()

    from app.common.errors import ServiceUnavailableError
    from app.gateway.pipeline import HttpDetectionClient

    client = HttpDetectionClient(Settings())
    with pytest.raises(ServiceUnavailableError):
        client.detect(np.zeros((64, 64, 3), dtype=np.uint8), None)
    reset_settings_cache()
