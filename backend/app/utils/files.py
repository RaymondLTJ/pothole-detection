"""File validation and safe filename helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError

from app.errors import UnsupportedMediaError, ValidationError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {
    ".mp4",
    ".m4v",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".ts",
}

VIDEO_FORMATS_HINT = "MP4, M4V, MOV, AVI, MKV, WebM, WMV, FLV, MPEG, or TS"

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
        with path.open("rb") as handle:
            header = handle.read(512)
    except OSError:
        return False
    if len(header) < 12:
        return False
    # ISO base media file format: MP4, M4V, MOV, 3GP.
    if header[4:8] == b"ftyp":
        return True
    # RIFF AVI.
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return True
    # Matroska / WebM (EBML).
    if header[:4] == b"\x1aE\xdf\xa3":
        return True
    # ASF container: WMV / WMA.
    if header[:4] == b"\x30\x26\xb2\x75":
        return True
    # Flash video.
    if header[:4] == b"FLV\x01":
        return True
    # MPEG program stream.
    if header[:4] == b"\x00\x00\x01\xba":
        return True
    # MPEG transport stream (188-byte packets starting with 0x47).
    if header[0] == 0x47 and (len(header) < 189 or header[188] == 0x47):
        return True
    return False


def probe_video(path: Path) -> VideoProbe:
    """Open a video, decode the first frame, and return metadata."""
    if not _looks_like_video(path):
        raise UnsupportedMediaError(
            f"The uploaded file is not a recognizable video container ({VIDEO_FORMATS_HINT})."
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
