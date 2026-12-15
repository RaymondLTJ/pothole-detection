"""Validate YOLO annotation files and report issues without modifying data."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import (
    image_index_by_stem,
    is_confirmed_negative,
    iter_files,
    iter_images,
    label_path_for_image,
    load_negatives,
    write_json,
)

_EPSILON = 1e-6


def _issue(kind: str, path: Path, message: str, line: int | None = None) -> dict:
    issue = {"type": kind, "path": str(path), "message": message}
    if line is not None:
        issue["line"] = line
    return issue


def validate_annotations(
    images_root: Path,
    labels_root: Path,
    output: Path,
    negatives_file: Path | None = None,
    allowed_classes: set[int] | None = None,
    strict: bool = False,
) -> dict:
    images_root = images_root.resolve()
    labels_root = labels_root.resolve()
    allowed = {0} if allowed_classes is None else set(allowed_classes)
    images = iter_images(images_root)
    negatives = load_negatives(negatives_file)

    errors: list[dict] = []
    warnings: list[dict] = []
    used_labels: set[Path] = set()
    class_distribution: Counter[str] = Counter()

    missing_labels = 0
    confirmed_negatives = 0
    empty_unconfirmed = 0
    positive_images = 0
    valid_instances = 0

    for image_path in images:
        label_path = label_path_for_image(image_path, images_root, labels_root, ".txt")
        negative = is_confirmed_negative(image_path, images_root, negatives)

        if not label_path.is_file():
            missing_labels += 1
            if negative:
                confirmed_negatives += 1
            else:
                errors.append(
                    _issue(
                        "missing_label",
                        image_path,
                        "Image has no label file and is not listed as a confirmed negative.",
                    )
                )
            continue

        used_labels.add(label_path.resolve())
        try:
            text = label_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            errors.append(_issue("unreadable_label", label_path, str(exc)))
            continue

        lines = text.splitlines()
        meaningful = [line for line in lines if line.strip()]
        if not meaningful:
            if negative:
                confirmed_negatives += 1
            else:
                empty_unconfirmed += 1
                errors.append(
                    _issue(
                        "empty_label_unconfirmed",
                        label_path,
                        "Empty label is not confirmed as a negative; provide a negatives file "
                        "entry or annotation.",
                    )
                )
            continue

        image_instance_count = 0
        for line_number, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 5:
                errors.append(
                    _issue(
                        "malformed_line",
                        label_path,
                        f"Expected 5 values, found {len(parts)}.",
                        line_number,
                    )
                )
                continue
            try:
                class_id = int(parts[0])
                values = [float(value) for value in parts[1:]]
            except ValueError:
                errors.append(
                    _issue("malformed_line", label_path, "Non-numeric value.", line_number)
                )
                continue

            if class_id not in allowed:
                errors.append(
                    _issue(
                        "invalid_class_id",
                        label_path,
                        f"Class {class_id} not in allowed classes {sorted(allowed)}.",
                        line_number,
                    )
                )
                continue

            if any(not math.isfinite(value) for value in values):
                errors.append(
                    _issue("non_finite_value", label_path, "NaN or infinite value.", line_number)
                )
                continue

            center_x, center_y, width, height = values
            if not all(0.0 <= value <= 1.0 for value in values):
                errors.append(
                    _issue(
                        "coordinates_out_of_range",
                        label_path,
                        "Normalized values must be between 0 and 1.",
                        line_number,
                    )
                )
                continue
            if width <= 0.0 or height <= 0.0:
                errors.append(
                    _issue("non_positive_size", label_path, "Box width/height must be > 0.", line_number)
                )
                continue
            if (
                center_x - width / 2 < -_EPSILON
                or center_y - height / 2 < -_EPSILON
                or center_x + width / 2 > 1 + _EPSILON
                or center_y + height / 2 > 1 + _EPSILON
            ):
                errors.append(
                    _issue(
                        "box_out_of_bounds",
                        label_path,
                        "Box extends outside the image bounds.",
                        line_number,
                    )
                )
                continue

            image_instance_count += 1
            valid_instances += 1
            class_distribution[str(class_id)] += 1

        if negative and image_instance_count > 0:
            errors.append(
                _issue(
                    "negative_with_annotations",
                    image_path,
                    "Image is listed as a confirmed negative but its label contains boxes.",
                )
            )
        elif image_instance_count > 0:
            positive_images += 1

    # Labels with no corresponding image.
    all_labels = {
        path.resolve() for path in iter_files(labels_root, {".txt"})
    }
    stems = image_index_by_stem(images_root)
    orphan_labels = 0
    for label_path in sorted(all_labels - used_labels):
        orphan_labels += 1
        matching = stems.get(label_path.stem)
        if matching:
            warnings.append(
                _issue(
                    "label_path_mismatch",
                    label_path,
                    "Label file is not at the expected mirrored/flat path but an image with "
                    "the same stem exists.",
                )
            )
        else:
            errors.append(_issue("missing_image", label_path, "No image found for label file."))

    failing_errors = len(errors)
    failing_warnings = len(warnings) if strict else 0
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "images_root": str(images_root),
        "labels_root": str(labels_root),
        "negatives_file": str(negatives_file) if negatives_file else None,
        "allowed_classes": sorted(allowed),
        "strict": strict,
        "summary": {
            "total_images": len(images),
            "label_files_used": len(used_labels),
            "missing_label_images": missing_labels,
            "confirmed_negative_images": confirmed_negatives,
            "empty_label_unconfirmed_images": empty_unconfirmed,
            "positive_images": positive_images,
            "valid_instances": valid_instances,
            "orphan_label_files": orphan_labels,
            "errors": len(errors),
            "warnings": len(warnings),
        },
        "class_distribution": dict(class_distribution),
        "errors": errors,
        "warnings": warnings,
        "status": "fail" if failing_errors + failing_warnings else "pass",
    }

    write_json(output, report)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--negatives-file",
        type=Path,
        help="Text file listing confirmed negative images (relative path or filename)",
    )
    parser.add_argument(
        "--allowed-classes",
        type=int,
        nargs="+",
        default=[0],
        help="Allowed class IDs (default: 0)",
    )
    parser.add_argument(
        "--strict", action="store_true", help="Treat warnings as failures"
    )
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="Always exit 0 after writing the report",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = validate_annotations(
        images_root=args.images,
        labels_root=args.labels,
        output=args.output,
        negatives_file=args.negatives_file,
        allowed_classes=set(args.allowed_classes),
        strict=args.strict,
    )
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {args.output}")
    if report["status"] == "fail" and not args.no_fail:
        print("Validation FAILED. Fix the reported issues before training.")
        return 1
    print("Validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
