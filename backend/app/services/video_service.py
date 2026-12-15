"""Sequential OpenCV video inference service."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import cv2

from app.config import Settings
from app.errors import AppError, InferenceError, ValidationError
from app.services.job_service import JobService
from app.services.model_service import ModelService
from app.services.storage_service import StorageService
from app.utils.files import VideoProbe
from app.utils.imaging import draw_detections

logger = logging.getLogger(__name__)

_CODECS = ("mp4v", "avc1")


class VideoService:
    def __init__(
        self,
        model_service: ModelService,
        storage: StorageService,
        settings: Settings,
        job_service: JobService,
    ) -> None:
        self.model_service = model_service
        self.storage = storage
        self.settings = settings
        self.job_service = job_service

    def process(
        self,
        job_id: str,
        input_path: Path,
        probe: VideoProbe,
        confidence_threshold: float,
        image_size: int,
    ) -> None:
        started = time.perf_counter()
        output_filename = self.storage.generate_output_filename("_annotated", ".mp4")
        output_path = self.storage.output_path(output_filename)

        capture: cv2.VideoCapture | None = None
        writer: cv2.VideoWriter | None = None
        completed = False

        try:
            self.job_service.mark_processing(
                job_id,
                total_frames=probe.frame_count,
                video_width=probe.width,
                video_height=probe.height,
                original_fps=probe.fps,
            )

            capture = cv2.VideoCapture(str(input_path))
            if not capture.isOpened():
                raise ValidationError("The video could not be opened for processing.")

            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValidationError("The video contains no decodable frames.")

            height, width = frame.shape[:2]
            if width <= 0 or height <= 0:
                raise ValidationError("The video has invalid frame dimensions.")

            fps = self._safe_fps(probe.fps or float(capture.get(cv2.CAP_PROP_FPS) or 0.0))
            total_frames = probe.frame_count
            if total_frames <= 0:
                total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            writer = self._open_writer(output_path, fps, width, height)

            processed = 0
            frames_with_detections = 0
            total_detections = 0

            while frame is not None:
                detections, _ = self.model_service.predict(
                    frame, confidence_threshold, image_size
                )
                annotated = draw_detections(frame, detections)
                writer.write(annotated)

                processed += 1
                if detections:
                    frames_with_detections += 1
                    total_detections += len(detections)

                elapsed = max(time.perf_counter() - started, 1e-6)
                if total_frames > 0:
                    progress = min(99.0, processed / total_frames * 100.0)
                else:
                    progress = min(95.0, processed / (processed + 25.0) * 100.0)
                self.job_service.update_progress(
                    job_id,
                    processed_frames=processed,
                    frames_with_detections=frames_with_detections,
                    total_detections=total_detections,
                    progress=progress,
                    processing_seconds=elapsed,
                    inference_fps=processed / elapsed,
                )

                ok, frame = capture.read()

            if processed == 0:
                raise ValidationError("No frames could be decoded from the video.")

            elapsed = max(time.perf_counter() - started, 1e-6)
            self.job_service.complete(
                job_id,
                output_filename=output_filename,
                processed_frames=processed,
                frames_with_detections=frames_with_detections,
                total_detections=total_detections,
                total_frames=total_frames,
                processing_seconds=elapsed,
                inference_fps=processed / elapsed,
                video_width=width,
                video_height=height,
                original_fps=fps,
            )
            completed = True
        except AppError as exc:
            logger.warning("Video job %s failed: %s", job_id, exc.message)
            self.job_service.fail(job_id, exc.message)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Video job %s failed unexpectedly", job_id)
            self.job_service.fail(job_id, f"Video processing failed: {exc}")
        finally:
            if writer is not None:
                writer.release()
            if capture is not None:
                capture.release()
            if not completed:
                output_path.unlink(missing_ok=True)
            self.storage.remove_upload(input_path)

    @staticmethod
    def _safe_fps(value: float) -> float:
        if not math.isfinite(value) or value < 1.0 or value > 120.0:
            return 25.0
        return float(value)

    @staticmethod
    def _open_writer(
        output_path: Path, fps: float, width: int, height: int
    ) -> cv2.VideoWriter:
        for codec in _CODECS:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(
                str(output_path), fourcc, fps, (int(width), int(height))
            )
            if writer.isOpened():
                logger.info("Video writer initialized with codec %s", codec)
                return writer
            writer.release()
            output_path.unlink(missing_ok=True)

        raise InferenceError(
            "Could not initialize an MP4 video writer (tried mp4v, avc1). "
            "The installed OpenCV may lack the required codec. Try an MP4 input or "
            "reinstall opencv-python."
        )
