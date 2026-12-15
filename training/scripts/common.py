"""Shared helpers for dataset preparation scripts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def iter_images(root: Path, recursive: bool = True) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    walker: Iterable[Path] = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path for path in walker if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def iter_files(root: Path, suffixes: set[str], recursive: bool = True) -> list[Path]:
    if not root.is_dir():
        return []
    walker: Iterable[Path] = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path for path in walker if path.is_file() and path.suffix.lower() in suffixes
    )


def label_path_for_image(
    image_path: Path, images_root: Path, labels_root: Path, suffix: str
) -> Path:
    """Prefer mirrored relative structure, then fall back to a flat label folder."""
    try:
        relative = image_path.relative_to(images_root)
    except ValueError:
        relative = Path(image_path.name)
    candidate = labels_root / relative.with_suffix(suffix)
    if candidate.is_file():
        return candidate
    flat = labels_root / f"{image_path.stem}{suffix}"
    if flat.is_file():
        return flat
    return candidate


def image_index_by_stem(images_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for image in iter_images(images_root):
        index.setdefault(image.stem, []).append(image)
    return index


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def image_dimensions(path: Path, decode: bool = True) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            if decode:
                image.load()
            return image.size
    except Exception:
        return None


def dhash(path: Path, hash_size: int = 8) -> int | None:
    """Difference hash (64-bit) using a 9x8 grayscale image."""
    try:
        with Image.open(path) as image:
            gray = image.convert("L").resize(
                (hash_size + 1, hash_size), Image.Resampling.LANCZOS
            )
            gray.load()
            pixels = list(gray.tobytes())
    except Exception:
        return None

    value = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for column in range(hash_size):
            left = pixels[offset + column]
            right = pixels[offset + column + 1]
            value = (value << 1) | (1 if left > right else 0)
    return value


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def load_negatives(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    tokens: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens.add(_normalize_token(stripped))
    return tokens


def _normalize_token(value: str) -> str:
    return value.replace("\\", "/").strip().lower()


def is_confirmed_negative(
    image_path: Path, images_root: Path, negative_tokens: set[str]
) -> bool:
    if not negative_tokens:
        return False
    try:
        relative = image_path.relative_to(images_root).as_posix()
    except ValueError:
        relative = image_path.name
    candidates = {
        _normalize_token(relative),
        _normalize_token(image_path.name),
        _normalize_token(image_path.stem),
    }
    return bool(candidates & negative_tokens)


@dataclass(frozen=True)
class VocObject:
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class VocAnnotation:
    filename: str | None
    width: float | None
    height: float | None
    objects: tuple[VocObject, ...]


def parse_voc_xml(path: Path) -> VocAnnotation:
    import xml.etree.ElementTree as ET

    tree = ET.parse(path)
    root = tree.getroot()

    filename = root.findtext("filename")
    width_text = root.findtext("size/width")
    height_text = root.findtext("size/height")
    width = _float_or_none(width_text)
    height = _float_or_none(height_text)

    objects: list[VocObject] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        xmin = _float_or_none(obj.findtext("bndbox/xmin"))
        ymin = _float_or_none(obj.findtext("bndbox/ymin"))
        xmax = _float_or_none(obj.findtext("bndbox/xmax"))
        ymax = _float_or_none(obj.findtext("bndbox/ymax"))
        if xmin is None or ymin is None or xmax is None or ymax is None:
            continue
        objects.append(VocObject(name=name, xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax))

    return VocAnnotation(
        filename=filename.strip() if filename else None,
        width=width,
        height=height,
        objects=tuple(objects),
    )


def _float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
