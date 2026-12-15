"""File validation and safe filename helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError

from app.errors import UnsupportedMediaError, ValidationError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}

_OUTPUT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.(?:jpg|jpeg|png|mp4)$", re.IGNORECASE)


def sanitize_original_filename(name: str | None, fallback: str = "upload") -> str:
    """Return a display-only filename; never use this as a filesystem path."""
    candidate = Path(str(name or fallback)).name.strip()
    candidate = "".join(ch for ch in candidate if ch.isprintable())
    if not candidate:
        candidate = fallback
    return candidate[:200]


def extension_of(filename: str | None) -> str:
    return Path(str(filename or "")).suffix.lower()


def validate_image_content(path: Path) -> tuple[int, int, str]:
    """Fully decode an image to verify it is a supported, readable image."""
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            image_format = (image.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnsupportedMediaError("The uploaded file is not a readable image.") from exc

    if width <= 0 or height <= 0:
        raise UnsupportedMediaError("The uploaded image has invalid dimensions.")
    if image_format not in {"JPEG", "PNG", "BMP", "WEBP"}:
        raise UnsupportedMediaError(f"Unsupported image format: {image_format or 'unknown'}.")
    return width, height, image_format


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    frame_count: int


def _looks_like_video(path: Path) -> bool:
    try:
        header = path.read_bytes()[:32]
    except OSError:
        return False
    if len(header) < 12:
        return False
    if b"ftyp" in header[:16]:
        return True
    return header[:4] == b"RIFF" and b"AVI " in header[:16]


def probe_video(path: Path) -> VideoProbe:
    """Open a video, decode the first frame, and return metadata."""
    if not _looks_like_video(path):
        raise UnsupportedMediaError(
            "The uploaded file is not a recognizable MP4, MOV, or AVI video."
        )

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValidationError("The video container is recognized but cannot be decoded.")

    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValidationError("The video contains no decodable frames.")

        height, width = frame.shape[:2]
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()

    if width <= 0 or height <= 0:
        raise ValidationError("The video has invalid frame dimensions.")
    if frame_count < 0:
        frame_count = 0
    return VideoProbe(width=width, height=height, fps=fps, frame_count=frame_count)


def is_safe_output_name(filename: str) -> bool:
    return bool(_OUTPUT_NAME_RE.fullmatch(filename))
