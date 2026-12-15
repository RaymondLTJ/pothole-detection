"""Pydantic schemas for the API."""

from app.schemas.common import Detection, ErrorResponse
from app.schemas.image import ImageInferenceResponse
from app.schemas.status import HealthResponse, ModelMetadata, ModelStatusResponse
from app.schemas.video import JobStatus, VideoJobCreateResponse, VideoJobResponse

__all__ = [
    "Detection",
    "ErrorResponse",
    "HealthResponse",
    "ImageInferenceResponse",
    "JobStatus",
    "ModelMetadata",
    "ModelStatusResponse",
    "VideoJobCreateResponse",
    "VideoJobResponse",
]
