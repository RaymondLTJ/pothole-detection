"""Shared pytest fixtures for backend API tests."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas.common import Detection  # noqa: E402
from app.services.image_service import ImageService  # noqa: E402
from app.services.video_service import VideoService  # noqa: E402


class FakeModelService:
    """Deterministic stand-in for the YOLO model. Not a model evaluation."""

    available = True
    reason = None
    device = "cpu"
    model_name = "fake-best"
    class_names = ["pothole"]
    pothole_class_id = 0

    def predict(self, image, confidence_threshold: float, image_size: int):
        height, width = image.shape[:2]
        x1, y1 = width * 0.1, height * 0.1
        x2, y2 = width * 0.6, height * 0.6
        detection = Detection(
            class_id=0,
            class_name="pothole",
            confidence=0.91,
            bbox_xyxy=[x1, y1, x2, y2],
            bbox_xywhn=[
                (x1 + x2) / 2 / width,
                (y1 + y2) / 2 / height,
                (x2 - x1) / width,
                (y2 - y1) / height,
            ],
        )
        return [detection], 1.5


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        model_path=tmp_path / "missing.pt",
        model_metadata_path=tmp_path / "model_metadata.json",
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "outputs",
        frontend_dist=tmp_path / "dist",
        max_upload_mb=1,
        output_retention_hours=0,
        confidence_threshold=0.25,
        image_size=640,
    )


@pytest.fixture
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def fake_client(client: TestClient):
    app = client.app
    fake_model = FakeModelService()
    app.state.model_service = fake_model
    app.state.image_service = ImageService(
        fake_model, app.state.storage_service, app.state.settings
    )
    app.state.video_service = VideoService(
        fake_model,
        app.state.storage_service,
        app.state.settings,
        app.state.job_service,
    )
    return client


@pytest.fixture
def image_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (160, 120), color=(90, 90, 90)).save(buffer, format="JPEG")
    return buffer.getvalue()
