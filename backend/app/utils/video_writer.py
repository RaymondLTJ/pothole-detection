"""Browser-compatible annotated video writer.

The app streams BGR frames into a bundled FFmpeg process that encodes H.264/MP4
(`avc1`). OpenCV's default `mp4v` output is MPEG-4 Part 2, which browsers cannot
decode in a <video> element, so it is not used for delivered results.
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import numpy as np

from app.errors import InferenceError

logger = logging.getLogger(__name__)

_CREATIONFLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


class H264VideoWriter:
    """Encode annotated frames as a progressively downloadable H.264 MP4."""

    def __init__(self, path: Path, fps: float, width: int, height: int) -> None:
        self._path = path
        self._width = int(width)
        self._height = int(height)
        self._closed = False
        self._process = _start_encoder(path, fps, self._width, self._height)

    def write(self, frame: np.ndarray) -> None:
        if self._closed or self._process.stdin is None:
            raise InferenceError("The H.264 encoder is no longer accepting frames.")
        if frame.shape[0] != self._height or frame.shape[1] != self._width:
            raise InferenceError(
                "The video resolution changed while processing; cannot encode a stable MP4."
            )
        if self._process.poll() is not None:
            raise InferenceError(self._failure_message("The H.264 encoder stopped early."))
        try:
            self._process.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as exc:
            raise InferenceError(
                self._failure_message("The H.264 encoder stopped accepting frames.")
            ) from exc

    def close(self) -> None:
        """Flush the encoder and verify the MP4 was written. Idempotent."""
        if self._closed:
            return
        self._closed = True

        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                logger.debug("Encoder stdin was already closed", exc_info=True)
        return_code = self._process.wait()

        if return_code != 0:
            raise InferenceError(self._failure_message("Video encoding failed."))
        if not self._path.is_file() or self._path.stat().st_size == 0:
            raise InferenceError("Video encoding produced an empty file.")

    def _failure_message(self, prefix: str) -> str:
        detail = ""
        if self._process.stderr is not None:
            try:
                detail = self._process.stderr.read().decode("utf-8", "replace").strip()
            except (OSError, ValueError):
                detail = ""
        if detail:
            detail = f" {detail.splitlines()[-1]}"
        return f"{prefix}{detail}"


def _start_encoder(
    path: Path, fps: float, width: int, height: int
) -> subprocess.Popen[bytes]:
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        executable = get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on the installed env
        raise InferenceError(
            "The H.264 encoder is unavailable (imageio-ffmpeg is not installed). "
            "Install backend requirements: pip install -r backend/requirements.txt"
        ) from exc

    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        f"{max(float(fps), 1.0):.6f}",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    try:
        return subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_CREATIONFLAGS,
        )
    except OSError as exc:
        raise InferenceError(f"Could not start the H.264 encoder: {exc}") from exc
