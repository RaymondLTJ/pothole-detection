"""Local filesystem storage with generated names and size limits."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from app.config import Settings
from app.errors import NotFoundError, UploadTooLargeError
from app.utils.files import is_safe_output_name, sanitize_original_filename

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1024 * 1024
_UPLOAD_MAX_AGE_HOURS = 24


@dataclass(frozen=True)
class SavedUpload:
    path: Path
    original_filename: str
    size_bytes: int
    extension: str


class StorageService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.upload_dir = settings.upload_dir
        self.output_dir = settings.output_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_expired()

    # ------------------------------------------------------------------ names
    def _new_name(self, extension: str, suffix: str = "") -> str:
        return f"{uuid.uuid4().hex}{suffix}{extension}"

    def generate_output_filename(self, suffix: str, extension: str) -> str:
        return self._new_name(extension, suffix)

    def upload_path(self, filename: str) -> Path:
        return self.upload_dir / filename

    def output_path(self, filename: str) -> Path:
        return self.output_dir / filename

    def output_url(self, filename: str) -> str:
        return f"{self.settings.api_prefix}/files/outputs/{filename}"

    def resolve_output_file(self, filename: str) -> Path:
        if not is_safe_output_name(filename):
            raise NotFoundError("Output file not found.")
        path = (self.output_dir / filename).resolve()
        try:
            path.relative_to(self.output_dir.resolve())
        except ValueError as exc:
            raise NotFoundError("Output file not found.") from exc
        if not path.is_file():
            raise NotFoundError("Output file not found.")
        return path

    # ----------------------------------------------------------------- uploads
    async def save_upload(
        self, upload: UploadFile, allowed_extensions: set[str]
    ) -> SavedUpload:
        original = sanitize_original_filename(upload.filename)
        extension = Path(original).suffix.lower()
        if extension not in allowed_extensions:
            allowed = ", ".join(sorted(ext.lstrip(".") for ext in allowed_extensions))
            from app.errors import UnsupportedMediaError

            raise UnsupportedMediaError(f"Unsupported file type. Allowed: {allowed}.")

        filename = self._new_name(extension)
        destination = self.upload_path(filename)
        total = 0

        try:
            with destination.open("wb") as handle:
                while True:
                    chunk = await upload.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self.settings.max_upload_bytes:
                        raise UploadTooLargeError(
                            f"File exceeds the {self.settings.max_upload_mb} MB upload limit."
                        )
                    handle.write(chunk)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        finally:
            await upload.close()

        if total == 0:
            destination.unlink(missing_ok=True)
            from app.errors import ValidationError

            raise ValidationError("The uploaded file is empty.")

        return SavedUpload(
            path=destination,
            original_filename=original,
            size_bytes=total,
            extension=extension,
        )

    def remove_upload(self, path: Path) -> None:
        try:
            resolved = path.resolve()
            if resolved.parent == self.upload_dir.resolve():
                resolved.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove temporary upload %s", path)

    # ----------------------------------------------------------------- cleanup
    def _cleanup_expired(self) -> None:
        retention = self.settings.output_retention_hours
        if retention > 0:
            removed = _delete_older_than(self.output_dir, retention)
            if removed:
                logger.info("Removed %s expired output file(s)", removed)
        removed_uploads = _delete_older_than(self.upload_dir, _UPLOAD_MAX_AGE_HOURS)
        if removed_uploads:
            logger.info("Removed %s stale upload file(s)", removed_uploads)


def _delete_older_than(directory: Path, hours: int) -> int:
    cutoff = time.time() - hours * 3600
    removed = 0
    try:
        entries = list(directory.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if not entry.is_file():
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    return removed
