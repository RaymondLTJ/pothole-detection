"""Request parameter validation helpers."""

from __future__ import annotations

import math

from app.errors import ValidationError


def resolve_confidence(value: float | None, default: float) -> float:
    threshold = default if value is None else float(value)
    if not math.isfinite(threshold) or not 0.01 <= threshold <= 0.99:
        raise ValidationError("confidence_threshold must be between 0.01 and 0.99.")
    return threshold


def resolve_image_size(value: int | None, default: int) -> int:
    size = default if value is None else int(value)
    if not 256 <= size <= 1536 or size % 32 != 0:
        raise ValidationError("image_size must be a multiple of 32 between 256 and 1536.")
    return size
