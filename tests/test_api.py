"""The public /predict contract, including its failure modes."""
from __future__ import annotations

import io

import pytest


def _upload(client, data: bytes, filename: str = "shelf.jpg", **form):
    payload = {"image": (io.BytesIO(data), filename)}
    payload.update({k: str(v) for k, v in form.items()})
    return client.post("/predict", data=payload, content_type="multipart/form-data")


# --------------------------------------------------------------- happy path
def test_predict_returns_the_documented_shape(client, jpeg_bytes):
    response = _upload(client, jpeg_bytes)
    assert response.status_code == 200

    body = response.get_json()
    assert body["status"] == "success"
    for key in (
        "request_id",
        "processing_time_ms",
        "timings_ms",
        "image",
        "summary",
        "detections",
        "groups",
        "visualization",
    ):
        assert key in body, f"missing '{key}' in response"


def test_every_detection_has_a_group_id(client, jpeg_bytes):
    body = _upload(client, jpeg_bytes).get_json()

    assert body["detections"], "expected at least one detection"
    group_ids = {g["group_id"] for g in body["groups"]}
    for detection in body["detections"]:
        assert detection["group_id"] in group_ids
        assert detection["bbox"]["x2"] > detection["bbox"]["x1"]
        assert detection["bbox"]["y2"] > detection["bbox"]["y1"]
        assert 0.0 <= detection["confidence"] <= 1.0


def test_group_membership_matches_the_detection_list(client, jpeg_bytes):
    body = _upload(client, jpeg_bytes).get_json()

    listed = sum(g["member_count"] for g in body["groups"])
    assert listed == len(body["detections"])
    assert body["summary"]["group_count"] == len(body["groups"])
    assert body["summary"]["detection_count"] == len(body["detections"])


def test_boxes_stay_inside_the_original_image(client, jpeg_bytes):
    body = _upload(client, jpeg_bytes).get_json()
    width, height = body["image"]["width"], body["image"]["height"]

    for detection in body["detections"]:
        box = detection["bbox"]
        assert 0 <= box["x1"] < box["x2"] <= width
        assert 0 <= box["y1"] < box["y2"] <= height


def test_timings_are_reported_for_every_stage(client, jpeg_bytes):
    timings = _upload(client, jpeg_bytes).get_json()["timings_ms"]
    for stage in ("upload_ms", "preprocess_ms", "detection_ms", "grouping_ms", "total_ms"):
        assert stage in timings
        assert timings[stage] >= 0


def test_png_upload_is_accepted(client, png_bytes):
    assert _upload(client, png_bytes, "shelf.png").status_code == 200


def test_parameters_are_echoed_back(client, jpeg_bytes):
    body = _upload(client, jpeg_bytes, confidence_threshold=0.4, group_threshold=0.8).get_json()
    assert body["parameters"]["confidence_threshold"] == pytest.approx(0.4)
    assert body["parameters"]["group_threshold"] == pytest.approx(0.8)


# ------------------------------------------------------------ visualisation
def test_visualization_is_exposed_as_a_url_not_a_path(client, jpeg_bytes):
    visualization = _upload(client, jpeg_bytes).get_json()["visualization"]

    assert visualization["available"] is True
    url = visualization["url"]
    assert url.startswith("/outputs/")
    # A server filesystem path must never reach the client.
    assert not url.startswith("/home")
    assert ".." not in url


def test_visualization_url_serves_a_real_jpeg(client, jpeg_bytes):
    url = _upload(client, jpeg_bytes).get_json()["visualization"]["url"]

    response = client.get(url)
    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"
    assert response.data[:3] == b"\xff\xd8\xff"  # JPEG magic


def test_visualization_can_be_switched_off(client, jpeg_bytes):
    body = _upload(client, jpeg_bytes, visualize="false").get_json()
    assert body["visualization"]["available"] is False


# ------------------------------------------------------------------ errors
def test_missing_image_is_rejected(client):
    response = client.post("/predict", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "MISSING_IMAGE"


def test_non_image_content_is_rejected(client):
    response = _upload(client, b"this is definitely not an image")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "INVALID_IMAGE"


def test_disallowed_extension_is_rejected(client, jpeg_bytes):
    response = _upload(client, jpeg_bytes, filename="payload.exe")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "INVALID_IMAGE"


def test_truncated_image_is_rejected(client, jpeg_bytes):
    # Correct magic bytes, unusable content.
    response = _upload(client, jpeg_bytes[:40])
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "INVALID_IMAGE"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("confidence_threshold", 5.0),
        ("confidence_threshold", -1),
        ("confidence_threshold", "abc"),
        ("group_threshold", 2.5),
        ("group_threshold", "high"),
    ],
)
def test_out_of_range_parameters_are_rejected(client, jpeg_bytes, field, value):
    response = _upload(client, jpeg_bytes, **{field: value})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "INVALID_PARAMETER"


def test_errors_never_leak_a_stack_trace(client):
    body = _upload(client, b"not an image").get_json()
    serialised = str(body)
    assert "Traceback" not in serialised
    assert "File \"" not in serialised


# ---------------------------------------------------------------- security
@pytest.mark.parametrize(
    "attack",
    ["../../etc/passwd", "..%2f..%2fetc%2fpasswd", "....//etc/passwd", "/etc/passwd"],
)
def test_output_route_blocks_path_traversal(client, attack):
    response = client.get(f"/outputs/{attack}")
    assert response.status_code == 404
    assert b"root:" not in response.data


def test_output_id_is_server_generated_not_client_supplied(client, jpeg_bytes):
    """The filename comes from the server's request id, never from the upload."""
    body = _upload(client, jpeg_bytes, filename="../../evil.jpg").get_json()
    if body.get("status") == "success":
        assert body["visualization"]["url"] == f"/outputs/{body['request_id']}.jpg"


def test_oversized_upload_is_rejected(client, monkeypatch):
    from app.common.config import get_settings

    settings = get_settings()
    oversized = b"\xff\xd8\xff" + b"0" * (settings.max_image_bytes + 1024)
    response = _upload(client, oversized)
    assert response.status_code in (400, 413)


# ------------------------------------------------------------- model reuse
def test_models_are_not_reconstructed_per_request(client, jpeg_bytes, stub_clients):
    detector, grouper = stub_clients
    for _ in range(3):
        assert _upload(client, jpeg_bytes).status_code == 200

    # Called once per request, but the client object itself is never rebuilt.
    assert detector.calls == 3
    assert grouper.calls == 3
    assert client.application.config["DETECTION_CLIENT"] is detector
