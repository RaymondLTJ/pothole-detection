"""Video job schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

JobStatus = Literal["queued", "processing", "completed", "failed"]


class VideoJobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus
    message: str


class VideoJobResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: float
    message: str
    original_filename: str
    total_frames: int
    processed_frames: int
    frames_with_detections: int
    total_detections: int
    original_fps: float
    processing_seconds: float
    inference_fps: float
    video_width: int
    video_height: int
    output_filename: str | None = None
    output_url: str | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    confidence_threshold: float
    image_size: int
