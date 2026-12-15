"""Image inference schemas."""

from __future__ import annotations

from pydantic import BaseModel

from app.schemas.common import Detection


class ImageInferenceResponse(BaseModel):
    filename: str
    original_filename: str
    output_url: str
    width: int
    height: int
    detections: list[Detection]
    detection_count: int
    confidence_threshold: float
    image_size: int
    processing_time_ms: float
    model_name: str
