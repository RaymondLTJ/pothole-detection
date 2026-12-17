"""Video job endpoint tests using synthetic video fixtures and a mocked model."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

VIDEO_URL = "/api/v1/inference/video"


def make_video(path: Path, frames: int = 8, width: int = 64, height: int = 48) -> bytes:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height)
    )
    if not writer.isOpened():
        writer.release()
        pytest.skip("OpenCV cannot create a synthetic MP4 in this environment")
    try:
        for index in range(frames):
            frame = np.full((height, width, 3), 40 + index * 10, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    data = path.read_bytes()
    if not data:
        pytest.skip("Synthetic video encoding produced an empty file")
    return data


def poll_job(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in {"completed", "failed"}:
            return last
        time.sleep(0.05)
    pytest.fail(f"Job did not finish in time: {last}")


def remux_to_mkv(source: Path, destination: Path) -> bytes:
    """Copy the synthetic stream into an MKV container without re-encoding."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        executable = get_ffmpeg_exe()
    except Exception:  # pragma: no cover - env dependent
        pytest.skip("imageio-ffmpeg is not installed")

    result = subprocess.run(
        [executable, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-c", "copy", str(destination)],
        capture_output=True,
    )
    if result.returncode != 0 or not destination.is_file():
        pytest.skip(f"Could not remux to MKV: {result.stderr.decode('utf-8', 'replace')}")
    return destination.read_bytes()


def test_missing_model_returns_503(client: TestClient, tmp_path: Path) -> None:
    data = make_video(tmp_path / "input.mp4")
    response = client.post(VIDEO_URL, files={"file": ("road.mp4", data, "video/mp4")})
    assert response.status_code == 503


def test_unsupported_video_extension_returns_415(
    fake_client: TestClient, tmp_path: Path
) -> None:
    data = make_video(tmp_path / "input.mp4")
    response = fake_client.post(
        VIDEO_URL, files={"file": ("road.mp3", data, "audio/mpeg")}
    )
    assert response.status_code == 415


def test_corrupt_video_returns_400(fake_client: TestClient) -> None:
    payload = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200
    response = fake_client.post(
        VIDEO_URL, files={"file": ("bad.mp4", payload, "video/mp4")}
    )
    assert response.status_code == 400


def test_video_job_lifecycle_with_mocked_model(
    fake_client: TestClient, tmp_path: Path
) -> None:
    data = make_video(tmp_path / "input.mp4", frames=10)
    response = fake_client.post(
        VIDEO_URL,
        files={"file": ("drive.mp4", data, "video/mp4")},
        data={"confidence_threshold": "0.4", "image_size": "640"},
    )
    assert response.status_code == 202, response.text
    created = response.json()
    assert created["status"] == "queued"
    job_id = created["job_id"]

    completed = poll_job(fake_client, job_id)
    assert completed["status"] == "completed", completed
    assert completed["progress"] == 100.0
    assert completed["processed_frames"] >= 1
    assert completed["frames_with_detections"] == completed["processed_frames"]
    assert completed["total_detections"] == completed["processed_frames"]
    assert completed["confidence_threshold"] == 0.4
    assert completed["image_size"] == 640
    assert completed["video_width"] == 64
    assert completed["video_height"] == 48
    assert completed["output_url"]
    assert completed["error"] is None

    result = fake_client.get(f"/api/v1/jobs/{job_id}/result")
    assert result.status_code == 200
    assert result.json()["status"] == "completed"

    output = fake_client.get(completed["output_url"])
    assert output.status_code == 200
    assert output.headers["content-type"] == "video/mp4"
    assert len(output.content) > 100

    # Browsers can only play H.264 in an MP4: require the avc1 sample entry and
    # a leading moov atom (faststart) so playback starts before the full download.
    assert b"avc1" in output.content
    assert output.content.find(b"moov") < output.content.find(b"mdat")

    upload_dir = fake_client.app.state.settings.upload_dir
    assert list(upload_dir.iterdir()) == []


def test_mkv_input_is_accepted(fake_client: TestClient, tmp_path: Path) -> None:
    make_video(tmp_path / "input.mp4", frames=6)
    data = remux_to_mkv(tmp_path / "input.mp4", tmp_path / "input.mkv")

    response = fake_client.post(
        VIDEO_URL, files={"file": ("drive.mkv", data, "video/x-matroska")}
    )
    assert response.status_code == 202, response.text

    completed = poll_job(fake_client, response.json()["job_id"])
    assert completed["status"] == "completed", completed
    assert completed["processed_frames"] >= 1


def test_unknown_job_returns_404(fake_client: TestClient) -> None:
    assert fake_client.get("/api/v1/jobs/does-not-exist").status_code == 404
    assert fake_client.get("/api/v1/jobs/does-not-exist/result").status_code == 404


def test_result_before_completion_returns_409(fake_client: TestClient) -> None:
    job = fake_client.app.state.job_service.create_job(
        original_filename="pending.mp4",
        confidence_threshold=0.25,
        image_size=640,
        total_frames=10,
        video_width=64,
        video_height=48,
        original_fps=10.0,
    )
    response = fake_client.get(f"/api/v1/jobs/{job.job_id}/result")
    assert response.status_code == 409
    assert "not completed" in response.json()["detail"].lower()
