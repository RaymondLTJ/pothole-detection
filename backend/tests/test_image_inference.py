"""Image inference endpoint tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from tests.conftest import FakeModelService

IMAGE_URL = "/api/v1/inference/image"


def test_missing_model_returns_503(client: TestClient, image_bytes: bytes) -> None:
    response = client.post(
        IMAGE_URL, files={"file": ("road.jpg", image_bytes, "image/jpeg")}
    )
    assert response.status_code == 503
    assert "model" in response.json()["detail"].lower()


def test_image_inference_uses_configured_default_threshold(
    fake_client: TestClient, image_bytes: bytes, settings: Settings
) -> None:
    """Omitting the field must apply the configured default, never a client-side guess."""
    response = fake_client.post(
        IMAGE_URL, files={"file": ("road.jpg", image_bytes, "image/jpeg")}
    )
    assert response.status_code == 200, response.text
    assert response.json()["confidence_threshold"] == settings.confidence_threshold


def test_valid_image_inference_with_mocked_model(
    fake_client: TestClient, image_bytes: bytes
) -> None:
    response = fake_client.post(
        IMAGE_URL,
        files={"file": ("road.jpg", image_bytes, "image/jpeg")},
        data={"confidence_threshold": "0.3", "image_size": "640"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["original_filename"] == "road.jpg"
    assert payload["width"] == 160
    assert payload["height"] == 120
    assert payload["detection_count"] == 1
    assert payload["detections"][0]["class_name"] == "pothole"
    assert payload["confidence_threshold"] == 0.3
    assert payload["image_size"] == 640
    assert payload["model_name"] == "fake-best"
    assert payload["processing_time_ms"] >= 0

    output = fake_client.get(payload["output_url"])
    assert output.status_code == 200
    assert output.headers["content-type"] == "image/jpeg"
    assert len(output.content) > 100
    assert "attachment" not in output.headers.get("content-disposition", "")

    download = fake_client.get(payload["output_url"] + "?download=true")
    assert download.status_code == 200
    assert "attachment" in download.headers.get("content-disposition", "")

    upload_dir = fake_client.app.state.settings.upload_dir
    assert list(upload_dir.iterdir()) == []


def test_unsupported_extension_returns_415(
    fake_client: TestClient, image_bytes: bytes
) -> None:
    response = fake_client.post(
        IMAGE_URL, files={"file": ("notes.txt", image_bytes, "text/plain")}
    )
    assert response.status_code == 415


def test_corrupt_image_returns_415(fake_client: TestClient) -> None:
    response = fake_client.post(
        IMAGE_URL, files={"file": ("fake.jpg", b"not really an image", "image/jpeg")}
    )
    assert response.status_code == 415


def test_oversized_image_returns_413(fake_client: TestClient) -> None:
    payload = b"x" * (1024 * 1024 + 1024)
    response = fake_client.post(
        IMAGE_URL, files={"file": ("big.jpg", payload, "image/jpeg")}
    )
    assert response.status_code == 413
    assert "limit" in response.json()["detail"].lower()


def test_invalid_threshold_returns_400(
    fake_client: TestClient, image_bytes: bytes
) -> None:
    response = fake_client.post(
        IMAGE_URL,
        files={"file": ("road.jpg", image_bytes, "image/jpeg")},
        data={"confidence_threshold": "1.5"},
    )
    assert response.status_code == 400


def test_invalid_image_size_returns_400(
    fake_client: TestClient, image_bytes: bytes
) -> None:
    response = fake_client.post(
        IMAGE_URL,
        files={"file": ("road.jpg", image_bytes, "image/jpeg")},
        data={"image_size": "600"},
    )
    assert response.status_code == 400


def test_fake_model_produces_detections() -> None:
    import numpy as np

    detections, elapsed = FakeModelService().predict(
        np.zeros((100, 200, 3), dtype=np.uint8), 0.25, 640
    )
    assert len(detections) == 1
    assert detections[0].bbox_xyxy == [20.0, 10.0, 120.0, 60.0]
    assert elapsed == 1.5
