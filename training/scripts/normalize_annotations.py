"""Normalize YOLO label files so every line is a 5-value bounding box.

Roboflow can export a project that mixes detection boxes with segmentation polygons.
A detection trainer reads every line as `class cx cy w h`, so a polygon line
(`class x1 y1 x2 y2 ...`) is either silently dropped or misread.

This script converts each closed polygon to the tightest axis-aligned box that
encloses it. That is a deterministic, lossless-for-detection conversion: the box
contains exactly the annotated region's extent. It never invents an object and
never turns an unlabeled image into a negative.

Input is never modified. Output mirrors the `train|valid|test` (any) layout under
the output directory, so a manifest can point at the normalized labels directly.

Usage:

    python training/scripts/normalize_annotations.py \
        --input data/raw/smartathon \
        --output data/staging/smartathon_labels \
        --report data/audit/normalize_smartathon.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import write_json

_BOX_TOKENS = 5
_MIN_POLYGON_TOKENS = 7  # class + at least three points


class NormalizationError(ValueError):
    """Raised when a label line cannot be interpreted safely."""


def polygon_to_bbox(tokens: list[str], path: Path, line_number: int) -> str:
    """Convert a `class x1 y1 x2 y2 ...` polygon line into a `class cx cy w h` line."""
    if len(tokens) < _MIN_POLYGON_TOKENS or len(tokens) % 2 != 1:
        raise NormalizationError(
            f"{path.name}:{line_number}: polygon must be a class plus an even number of "
            f"coordinates, found {len(tokens)} tokens."
        )
    class_id = tokens[0]
    points: list[tuple[float, float]] = []
    for index in range(1, len(tokens), 2):
        try:
            points.append((float(tokens[index]), float(tokens[index + 1])))
        except ValueError as error:
            raise NormalizationError(
                f"{path.name}:{line_number}: non-numeric polygon coordinate near token {index}."
            ) from error

    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_min, x_max = max(0.0, x_min), min(1.0, x_max)
    y_min, y_max = max(0.0, y_min), min(1.0, y_max)

    width = x_max - x_min
    height = y_max - y_min
    if width <= 0.0 or height <= 0.0:
        raise NormalizationError(
            f"{path.name}:{line_number}: polygon has zero extent after clamping to [0, 1]."
        )

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    return f"{class_id} {cx:.10f} {cy:.10f} {width:.10f} {height:.10f}"


def normalize_file(
    source: Path,
    destination: Path,
    allowed_classes: set[int],
    report: dict,
) -> None:
    raw_lines = source.read_text(encoding="utf-8-sig").splitlines()
    output_lines: list[str] = []
    file_stats = Counter()

    for number, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        tokens = stripped.split()

        if len(tokens) == _BOX_TOKENS:
            normalized = stripped
            file_stats["boxes_kept"] += 1
        elif len(tokens) > _BOX_TOKENS:
            normalized = polygon_to_bbox(tokens, source, number)
            file_stats["polygons_converted"] += 1
            report["polygon_examples"].append(
                {
                    "file": source.name,
                    "line": number,
                    "polygon_points": (len(tokens) - 1) // 2,
                    "bbox": normalized,
                }
            )
        else:
            raise NormalizationError(
                f"{source.name}:{number}: expected 5 values (box) or more (polygon), "
                f"found {len(tokens)}."
            )

        try:
            class_id = int(float(normalized.split()[0]))
        except ValueError as error:
            raise NormalizationError(
                f"{source.name}:{number}: non-numeric class id."
            ) from error
        if class_id not in allowed_classes:
            raise NormalizationError(
                f"{source.name}:{number}: class id {class_id} is not allowed "
                f"{sorted(allowed_classes)}."
            )
        output_lines.append(normalized)
        report["lines_total"] += 1

    report["boxes_kept"] += file_stats["boxes_kept"]
    report["polygons_converted"] += file_stats["polygons_converted"]
    if file_stats["polygons_converted"]:
        report["files_with_polygons"] += 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "\n".join(output_lines) + ("\n" if output_lines else ""), encoding="utf-8"
    )


def normalize_dataset(
    input_root: Path,
    output_root: Path,
    report_path: Path | None = None,
    allowed_classes: set[int] | None = None,
) -> dict:
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    allowed = allowed_classes or {0}

    label_dirs = sorted(path for path in input_root.rglob("labels") if path.is_dir())
    if not label_dirs:
        raise FileNotFoundError(f"No 'labels' directories found under {input_root}")

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "output_root": str(output_root),
        "allowed_classes": sorted(allowed),
        "conversion": "closed polygon -> tightest axis-aligned bounding box",
        "files_total": 0,
        "files_with_polygons": 0,
        "lines_total": 0,
        "boxes_kept": 0,
        "polygons_converted": 0,
        "empty_label_files": 0,
        "polygon_examples": [],
        "errors": [],
    }

    for labels_dir in label_dirs:
        split_root = labels_dir.parent
        relative_split = split_root.relative_to(input_root)
        for label_file in sorted(labels_dir.glob("*.txt")):
            destination = output_root / relative_split / label_file.name
            try:
                normalize_file(label_file, destination, allowed, report)
            except NormalizationError as error:
                report["errors"].append(str(error))
                continue
            report["files_total"] += 1
            if destination.stat().st_size == 0:
                report["empty_label_files"] += 1

    # Keep the report readable: a handful of examples is enough evidence.
    report["polygon_examples"] = report["polygon_examples"][:20]
    report["status"] = "failed" if report["errors"] else "ok"

    if report_path is not None:
        write_json(report_path.resolve(), report)
    if report["errors"]:
        raise NormalizationError(
            f"{len(report['errors'])} label line(s) could not be normalized; see "
            f"{report_path}. First: {report['errors'][0]}"
        )
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--allowed-classes", type=int, nargs="+", default=[0])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = normalize_dataset(
        input_root=args.input,
        output_root=args.output,
        report_path=args.report,
        allowed_classes=set(args.allowed_classes),
    )
    print(json.dumps({key: report[key] for key in (
        "files_total",
        "files_with_polygons",
        "lines_total",
        "boxes_kept",
        "polygons_converted",
        "empty_label_files",
        "status",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
