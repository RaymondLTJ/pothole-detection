"""Image inference service."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.config import Settings
from app.errors import InferenceError, UnsupportedMediaError
from app.schemas.common import Detection
from app.services.model_service import ModelService
from app.services.storage_service import StorageService
from app.utils.imaging import draw_detections


@dataclass(frozen=True)
class ImageResult:
    output_filename: str
    width: int
    height: int
    detections: list[Detection]
    processing_time_ms: float


class ImageService:
    def __init__(
        self,
        model_service: ModelService,
        storage: StorageService,
        settings: Settings,
    ) -> None:
        self.model_service = model_service
        self.storage = storage
        self.settings = settings

    def process(
        self,
        input_path: Path,
        confidence_threshold: float,
        image_size: int,
    ) -> ImageResult:
        started = time.perf_counter()
        image = self._read_image(input_path)
        height, width = image.shape[:2]

        detections, _ = self.model_service.predict(
            image, confidence_threshold, image_size
        )
        annotated = draw_detections(image, detections)

        output_filename = self.storage.generate_output_filename("_annotated", ".jpg")
        output_path = self.storage.output_path(output_filename)
        try:
            success, encoded = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
            )
            if not success:
                raise InferenceError("Failed to encode the annotated image.")
            output_path.write_bytes(encoded.tobytes())
        except InferenceError:
            raise
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            raise InferenceError(f"Failed to write annotated image: {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return ImageResult(
            output_filename=output_filename,
            width=width,
            height=height,
            detections=detections,
            processing_time_ms=round(elapsed_ms, 2),
        )

    @staticmethod
    def _read_image(path: Path) -> np.ndarray:
        """Decode with PIL (respecting EXIF orientation) and return BGR."""
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                rgb = image.convert("RGB")
                array = np.asarray(rgb)
        except Exception as exc:
            raise UnsupportedMediaError("The image could not be decoded.") from exc
        if array.size == 0:
            raise UnsupportedMediaError("The image could not be decoded.")
        return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
