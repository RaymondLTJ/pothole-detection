"""Central configuration for the local pothole detection API."""

from __future__ import annotations

import math
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env` files."""

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", PROJECT_ROOT / "backend" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Pothole Detection API"
    version: str = "1.0.0"
    api_prefix: str = "/api/v1"

    model_path: Path = PROJECT_ROOT / "models" / "best.pt"
    model_metadata_path: Path = PROJECT_ROOT / "models" / "model_metadata.json"
    device: str = "auto"
    # Default for requests that omit `confidence_threshold`. This is the threshold frozen on
    # validation for the promoted E01 checkpoint (models/model_metadata.json), not a tuned value.
    confidence_threshold: float = 0.29
    image_size: int = 640

    max_upload_mb: int = 200
    upload_dir: Path = PROJECT_ROOT / "uploads"
    output_dir: Path = PROJECT_ROOT / "outputs"
    video_workers: int = 1
    output_retention_hours: int = 24

    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"
    frontend_dist: Path = PROJECT_ROOT / "frontend" / "dist"

    @field_validator(
        "model_path",
        "model_metadata_path",
        "upload_dir",
        "output_dir",
        "frontend_dist",
        mode="before",
    )
    @classmethod
    def _resolve_path(cls, value: object) -> object:
        if value is None:
            return value
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    @field_validator("confidence_threshold")
    @classmethod
    def _validate_threshold(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.01 <= value <= 0.99:
            raise ValueError("CONFIDENCE_THRESHOLD must be between 0.01 and 0.99")
        return float(value)

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if not 256 <= value <= 1536 or value % 32 != 0:
            raise ValueError("IMAGE_SIZE must be a multiple of 32 between 256 and 1536")
        return int(value)

    @field_validator("max_upload_mb")
    @classmethod
    def _validate_upload_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError("MAX_UPLOAD_MB must be at least 1")
        return int(value)

    @field_validator("video_workers")
    @classmethod
    def _validate_workers(cls, value: int) -> int:
        if not 1 <= value <= 4:
            raise ValueError("VIDEO_WORKERS must be between 1 and 4")
        return int(value)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


def get_settings() -> Settings:
    return Settings()
