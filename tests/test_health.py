"""Health and introspection endpoints."""
from __future__ import annotations


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200

    body = response.get_json()
    assert body["status"] == "ok"
    assert body["service"] == "infilect-ai-pipeline"
    assert "pipeline_mode" in body


def test_health_is_cheap_and_does_not_touch_models(client, stub_clients):
    detector, grouper = stub_clients
    client.get("/health")
    assert detector.calls == 0
    assert grouper.calls == 0


def test_ready_reports_every_block(client):
    response = client.get("/ready")
    assert response.status_code == 200

    blocks = response.get_json()["blocks"]
    assert blocks["detection"]["status"] == "ok"
    assert blocks["grouping"]["status"] == "ok"


def test_config_exposes_no_secrets_or_paths(client):
    body = client.get("/config").get_json()
    assert body["detection_confidence"] > 0
    assert body["grouping_threshold"] > 0
    # Only a bare filename is exposed, never a server directory.
    assert "/" not in body["detector_weights"]
    serialised = str(body).lower()
    for leaked in ("password", "secret", "token", "/home/", "/root/"):
        assert leaked not in serialised


def test_every_response_carries_a_request_id(client):
    response = client.get("/health")
    assert response.headers.get("X-Request-ID")


def test_unknown_route_returns_json_error(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404

    body = response.get_json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "NOT_FOUND"
