"""In-memory video job manager with a conservative worker pool."""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable

from app.config import Settings
from app.errors import AppError, NotFoundError

logger = logging.getLogger(__name__)


@dataclass
class VideoJob:
    job_id: str
    status: str
    original_filename: str
    confidence_threshold: float
    image_size: int
    total_frames: int
    video_width: int
    video_height: int
    original_fps: float
    progress: float = 0.0
    message: str = "Queued"
    processed_frames: int = 0
    frames_with_detections: int = 0
    total_detections: int = 0
    processing_seconds: float = 0.0
    inference_fps: float = 0.0
    output_filename: str | None = None
    error: str | None = None
    created_at: datetime = None  # type: ignore[assignment]
    started_at: datetime | None = None
    completed_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.created_at is None:
            self.created_at = datetime.now(timezone.utc)


class JobService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._jobs: dict[str, VideoJob] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=settings.video_workers, thread_name_prefix="video-job"
        )

    # --------------------------------------------------------------- lifecycle
    def create_job(
        self,
        original_filename: str,
        confidence_threshold: float,
        image_size: int,
        total_frames: int,
        video_width: int,
        video_height: int,
        original_fps: float,
    ) -> VideoJob:
        job_id = uuid.uuid4().hex
        job = VideoJob(
            job_id=job_id,
            status="queued",
            original_filename=original_filename,
            confidence_threshold=confidence_threshold,
            image_size=image_size,
            total_frames=total_frames,
            video_width=video_width,
            video_height=video_height,
            original_fps=original_fps,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._prune_locked()
        return replace(job)

    def submit(self, job_id: str, work: Callable[[], None]) -> None:
        self._executor.submit(self._run, job_id, work)

    def _run(self, job_id: str, work: Callable[[], None]) -> None:
        try:
            work()
        except AppError as exc:
            logger.error("Video job %s failed: %s", job_id, exc.message)
            self.fail(job_id, exc.message)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Unexpected video job failure for %s", job_id)
            self.fail(job_id, f"Unexpected processing error: {exc}")
        else:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None and job.status not in {"completed", "failed"}:
                    self.fail(
                        job_id,
                        "Video processing ended without producing a result.",
                    )

    # ----------------------------------------------------------------- updates
    def mark_processing(
        self,
        job_id: str,
        total_frames: int,
        video_width: int,
        video_height: int,
        original_fps: float,
    ) -> None:
        with self._lock:
            job = self._require(job_id)
            job.status = "processing"
            job.message = "Processing frames"
            job.started_at = datetime.now(timezone.utc)
            if total_frames > 0:
                job.total_frames = total_frames
            if video_width > 0 and video_height > 0:
                job.video_width = video_width
                job.video_height = video_height
            if original_fps > 0:
                job.original_fps = original_fps

    def update_progress(
        self,
        job_id: str,
        processed_frames: int,
        frames_with_detections: int,
        total_detections: int,
        progress: float,
        processing_seconds: float,
        inference_fps: float,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "processing":
                return
            job.processed_frames = processed_frames
            job.frames_with_detections = frames_with_detections
            job.total_detections = total_detections
            job.progress = max(0.0, min(99.0, progress))
            job.processing_seconds = round(processing_seconds, 2)
            job.inference_fps = round(inference_fps, 2)

    def complete(
        self,
        job_id: str,
        output_filename: str,
        processed_frames: int,
        frames_with_detections: int,
        total_detections: int,
        total_frames: int,
        processing_seconds: float,
        inference_fps: float,
        video_width: int,
        video_height: int,
        original_fps: float,
    ) -> None:
        with self._lock:
            job = self._require(job_id)
            job.status = "completed"
            job.progress = 100.0
            job.message = "Processing completed"
            job.output_filename = output_filename
            job.processed_frames = processed_frames
            job.frames_with_detections = frames_with_detections
            job.total_detections = total_detections
            job.total_frames = total_frames if total_frames > 0 else processed_frames
            job.processing_seconds = round(processing_seconds, 2)
            job.inference_fps = round(inference_fps, 2)
            job.video_width = video_width or job.video_width
            job.video_height = video_height or job.video_height
            job.original_fps = original_fps or job.original_fps
            job.completed_at = datetime.now(timezone.utc)
            job.error = None

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.status == "completed":
                return
            job.status = "failed"
            job.message = "Processing failed"
            job.error = error
            job.completed_at = datetime.now(timezone.utc)

    # ------------------------------------------------------------------- reads
    def get(self, job_id: str) -> VideoJob:
        with self._lock:
            return replace(self._require(job_id))

    def _require(self, job_id: str) -> VideoJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise NotFoundError("Video job not found. Restarting the backend clears in-memory jobs.")
        return job

    def _prune_locked(self) -> None:
        retention_hours = self.settings.output_retention_hours
        now = datetime.now(timezone.utc)
        finished = [
            job for job in self._jobs.values() if job.status in {"completed", "failed"}
        ]
        for job in finished:
            if retention_hours > 0 and job.created_at is not None:
                age_hours = (now - job.created_at).total_seconds() / 3600
                if age_hours > retention_hours:
                    self._jobs.pop(job.job_id, None)
        if len(self._jobs) > 200:
            for job in sorted(self._jobs.values(), key=lambda item: item.created_at)[:50]:
                if job.status in {"completed", "failed"}:
                    self._jobs.pop(job.job_id, None)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
