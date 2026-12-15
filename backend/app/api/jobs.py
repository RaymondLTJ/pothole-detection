"""Video job status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.errors import ConflictError
from app.schemas.video import VideoJobResponse
from app.utils.job_response import build_job_response

router = APIRouter(tags=["jobs"])


@router.get("/jobs/{job_id}", response_model=VideoJobResponse)
def get_job(request: Request, job_id: str) -> VideoJobResponse:
    job = request.app.state.job_service.get(job_id)
    return build_job_response(job, request.app.state.storage_service)


@router.get("/jobs/{job_id}/result", response_model=VideoJobResponse)
def get_job_result(request: Request, job_id: str) -> VideoJobResponse:
    job = request.app.state.job_service.get(job_id)
    if job.status != "completed":
        raise ConflictError(
            f"Job is not completed (status: {job.status}). Poll the job endpoint for progress."
        )
    return build_job_response(job, request.app.state.storage_service)
