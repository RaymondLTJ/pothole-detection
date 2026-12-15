"""Health and model status tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_reports_missing_model(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_available"] is False
    assert payload["uptime_seconds"] >= 0


def test_model_status_missing_weights(client: TestClient) -> None:
    response = client.get("/api/v1/model/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is False
    assert payload["reason"]
    assert "not found" in payload["reason"].lower()
    assert payload["class_names"] == []
    assert payload["pothole_class_id"] is None


def test_model_status_reads_real_metadata_only(
    tmp_path: Path, settings: Settings
) -> None:
    metadata_path = tmp_path / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "E1_test",
                "split_seed": 42,
                "metrics": {"precision": 0.88, "recall": 0.86, "f1": 0.87, "map50": 0.9},
            }
        ),
        encoding="utf-8",
    )
    updated = settings.model_copy(update={"model_metadata_path": metadata_path})
    app = create_app(updated)
    with TestClient(app) as client:
        payload = client.get("/api/v1/model/status").json()
    assert payload["available"] is False
    assert payload["metadata"]["model_version"] == "E1_test"
    assert payload["metadata"]["metrics"]["precision"] == 0.88


def test_model_status_accepts_training_metadata_shape(
    tmp_path: Path, settings: Settings
) -> None:
    metadata_path = tmp_path / "model_metrics.json"
    metadata_path.write_text(
        json.dumps(
            {
                "run_name": "E01_yolo26m_1024_hrp4k_mix",
                "trained_at": "2026-01-10T12:00:00Z",
                "dataset_version": "hrp4k-dib-rdd-2026-01",
                "split_seed": 42,
                "ultralytics_version": "8.3.0",
                "notes": ["Actual run output.", "Threshold selected on validation."],
                "metrics": {"precision": 0.88, "recall": 0.86, "f1": 0.87, "map50": 0.9},
                "per_source": {"hrp4k": {"precision": 0.9}},
            }
        ),
        encoding="utf-8",
    )
    updated = settings.model_copy(update={"model_metadata_path": metadata_path})
    app = create_app(updated)
    with TestClient(app) as client:
        payload = client.get("/api/v1/model/status").json()
    metadata = payload["metadata"]
    assert metadata["model_version"] == "E01_yolo26m_1024_hrp4k_mix"
    assert metadata["notes"] == [
        "Actual run output.",
        "Threshold selected on validation.",
    ]
    assert metadata["metrics"]["map50"] == 0.9
    assert metadata["per_source"]["hrp4k"]["precision"] == 0.9


def test_invalid_metadata_is_ignored(tmp_path: Path, settings: Settings) -> None:
    metadata_path = tmp_path / "model_metadata.json"
    metadata_path.write_text("{not valid json", encoding="utf-8")
    updated = settings.model_copy(update={"model_metadata_path": metadata_path})
    app = create_app(updated)
    with TestClient(app) as client:
        payload = client.get("/api/v1/model/status").json()
    assert payload["available"] is False
    assert payload["metadata"] is None


def test_docs_available(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/api/v1/inference/image" in schema["paths"]
