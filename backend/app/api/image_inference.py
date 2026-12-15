"""Image inference endpoint."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, Request, UploadFile

from app.errors import ModelUnavailableError
from app.schemas.image import ImageInferenceResponse
from app.utils.files import IMAGE_EXTENSIONS, validate_image_content
from app.utils.parameters import resolve_confidence, resolve_image_size

router = APIRouter(tags=["inference"])


@router.post("/inference/image", response_model=ImageInferenceResponse)
async def infer_image(
    request: Request,
    file: UploadFile = File(...),
    confidence_threshold: float | None = Form(default=None),
    image_size: int | None = Form(default=None),
) -> ImageInferenceResponse:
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
    saved = await storage.save_upload(file, IMAGE_EXTENSIONS)

    try:
        validate_image_content(saved.path)
        result = state.image_service.process(saved.path, confidence, size)
    finally:
        storage.remove_upload(saved.path)

    return ImageInferenceResponse(
        filename=result.output_filename,
        original_filename=saved.original_filename,
        output_url=storage.output_url(result.output_filename),
        width=result.width,
        height=result.height,
        detections=result.detections,
        detection_count=len(result.detections),
        confidence_threshold=confidence,
        image_size=size,
        processing_time_ms=result.processing_time_ms,
        model_name=model_service.model_name or "custom",
    )
