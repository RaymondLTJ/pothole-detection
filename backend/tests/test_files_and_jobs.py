"""Output file and job manager tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient


def test_output_file_retrieval_and_download(
    client: TestClient, settings
) -> None:
    output_dir: Path = settings.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    sample = output_dir / "sample.jpg"
    sample.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 100)

    response = client.get("/api/v1/files/outputs/sample.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"

    download = client.get("/api/v1/files/outputs/sample.jpg?download=true")
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]


def test_output_file_rejects_unsafe_or_unknown_names(client: TestClient) -> None:
    assert client.get("/api/v1/files/outputs/not_allowed.txt").status_code == 404
    assert client.get("/api/v1/files/outputs/missing.jpg").status_code == 404
    traversal = client.get("/api/v1/files/outputs/%2e%2e%2fsecret.jpg")
    assert traversal.status_code == 404


def test_job_service_transitions(fake_client: TestClient) -> None:
    service = fake_client.app.state.job_service
    job = service.create_job(
        original_filename="test.mp4",
        confidence_threshold=0.25,
        image_size=640,
        total_frames=100,
        video_width=640,
        video_height=480,
        original_fps=30.0,
    )
    assert service.get(job.job_id).status == "queued"

    service.mark_processing(
        job.job_id, total_frames=100, video_width=640, video_height=480, original_fps=30.0
    )
    service.update_progress(
        job.job_id,
        processed_frames=50,
        frames_with_detections=20,
        total_detections=25,
        progress=50.0,
        processing_seconds=5.0,
        inference_fps=10.0,
    )
    processing = service.get(job.job_id)
    assert processing.status == "processing"
    assert processing.processed_frames == 50

    service.complete(
        job.job_id,
        output_filename="result.mp4",
        processed_frames=100,
        frames_with_detections=40,
        total_detections=55,
        total_frames=100,
        processing_seconds=10.0,
        inference_fps=10.0,
        video_width=640,
        video_height=480,
        original_fps=30.0,
    )
    completed = service.get(job.job_id)
    assert completed.status == "completed"
    assert completed.progress == 100.0

    second = service.create_job(
        original_filename="fail.mp4",
        confidence_threshold=0.25,
        image_size=640,
        total_frames=10,
        video_width=64,
        video_height=48,
        original_fps=10.0,
    )
    service.fail(second.job_id, "boom")
    failed = service.get(second.job_id)
    assert failed.status == "failed"
    assert failed.error == "boom"
