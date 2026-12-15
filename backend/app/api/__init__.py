"""API routers."""

from app.api import files, health, image_inference, jobs, model, video_inference

__all__ = [
    "files",
    "health",
    "image_inference",
    "jobs",
    "model",
    "video_inference",
]
