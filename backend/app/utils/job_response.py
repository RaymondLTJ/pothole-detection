"""Convert in-memory job records to API responses."""

from __future__ import annotations

from app.schemas.video import VideoJobResponse
from app.services.job_service import VideoJob
from app.services.storage_service import StorageService


def build_job_response(job: VideoJob, storage: StorageService) -> VideoJobResponse:
    return VideoJobResponse(
        job_id=job.job_id,
        status=job.status,  # type: ignore[arg-type]
        progress=round(job.progress, 1),
        message=job.message,
        original_filename=job.original_filename,
        total_frames=job.total_frames,
        processed_frames=job.processed_frames,
        frames_with_detections=job.frames_with_detections,
        total_detections=job.total_detections,
        original_fps=round(job.original_fps, 2),
        processing_seconds=round(job.processing_seconds, 2),
        inference_fps=round(job.inference_fps, 2),
        video_width=job.video_width,
        video_height=job.video_height,
        output_filename=job.output_filename,
        output_url=(
            storage.output_url(job.output_filename) if job.output_filename else None
        ),
        error=job.error,
        created_at=job.created_at.isoformat(),
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        confidence_threshold=job.confidence_threshold,
        image_size=job.image_size,
    )
