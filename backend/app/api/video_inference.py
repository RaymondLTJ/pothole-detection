"""Video inference endpoint (asynchronous job)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, Request, UploadFile, status

from app.errors import ModelUnavailableError
from app.schemas.video import VideoJobCreateResponse
from app.utils.files import VIDEO_EXTENSIONS, probe_video
from app.utils.parameters import resolve_confidence, resolve_image_size

logger = logging.getLogger(__name__)
router = APIRouter(tags=["inference"])


@router.post(
    "/inference/video",
    response_model=VideoJobCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def infer_video(
    request: Request,
    file: UploadFile = File(...),
    confidence_threshold: float | None = Form(default=None),
    image_size: int | None = Form(default=None),
) -> VideoJobCreateResponse:
    state = request.app.state
    model_service = state.model_service
    if not model_service.available:
        raise ModelUnavailableError(
            model_service.reason or "The custom pothole model is not available."
        )

    settings = state.settings
    confidence = resolve_confidence(confidence_threshold, settings.confidence_threshold)
    size = resolve_image_size(image_size, settings.image_size)

    storage = state.storage_service
    saved = await storage.save_upload(file, VIDEO_EXTENSIONS)

    try:
        probe = probe_video(saved.path)
        job = state.job_service.create_job(
            original_filename=saved.original_filename,
            confidence_threshold=confidence,
            image_size=size,
            total_frames=probe.frame_count,
            video_width=probe.width,
            video_height=probe.height,
            original_fps=probe.fps,
        )
        try:
            state.job_service.submit(
                job.job_id,
                lambda: state.video_service.process(
                    job.job_id, saved.path, probe, confidence, size
                ),
            )
        except Exception:
            storage.remove_upload(saved.path)
            state.job_service.fail(job.job_id, "Could not schedule video processing.")
            raise
    except Exception:
        storage.remove_upload(saved.path)
        raise

    logger.info(
        "Queued video job %s (%s, %s frames)", job.job_id, saved.original_filename, probe.frame_count
    )
    return VideoJobCreateResponse(
        job_id=job.job_id,
        status="queued",
        message="Video accepted. Poll the job endpoint for progress.",
    )
