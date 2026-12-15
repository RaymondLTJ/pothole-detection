"""Inspect a pothole dataset without modifying it.

Counts images, annotations, confirmed negatives, instances, formats, dimensions, and
corruption. Writes a machine-readable audit report.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import (
    image_dimensions,
    is_confirmed_negative,
    iter_images,
    label_path_for_image,
    load_negatives,
    parse_voc_xml,
    write_json,
)


def _detect_format(labels_root: Path | None) -> tuple[str, dict[str, int], list[str]]:
    warnings: list[str] = []
    if labels_root is None:
        return "none", {}, ["No labels directory supplied."]
    if not labels_root.is_dir():
        return "none", {}, [f"Labels directory not found: {labels_root}"]

    counts = Counter(path.suffix.lower() for path in labels_root.rglob("*") if path.is_file())
    txt = counts.get(".txt", 0)
    xml = counts.get(".xml", 0)
    if txt and xml:
        warnings.append(
            f"Mixed annotation formats found ({txt} .txt, {xml} .xml); inspecting as YOLO."
        )
        return "yolo", {".txt": txt, ".xml": xml}, warnings
    if txt:
        return "yolo", {".txt": txt}, warnings
    if xml:
        return "voc", {".xml": xml}, warnings
    return "none", {}, ["No .txt or .xml annotation files found."]


def inspect_dataset(
    images_root: Path,
    labels_root: Path | None,
    output: Path,
    source: str = "dataset",
    label_format: str = "auto",
    negatives_file: Path | None = None,
    recursive: bool = True,
    decode: bool = True,
) -> dict:
    images_root = images_root.resolve()
    labels_root = labels_root.resolve() if labels_root else None
    images = iter_images(images_root, recursive=recursive)
    warnings: list[str] = []

    if label_format == "auto":
        resolved_format, format_counts, format_warnings = _detect_format(labels_root)
        warnings.extend(format_warnings)
    else:
        resolved_format = label_format
        format_counts = {}
        if labels_root and labels_root.is_dir():
            format_counts = dict(
                Counter(
                    path.suffix.lower()
                    for path in labels_root.rglob("*")
                    if path.is_file()
                )
            )

    negatives = load_negatives(negatives_file)
    if negatives and negatives_file is None:
        warnings.append("Negative tokens supplied without a negatives file path.")

    corrupted: list[str] = []
    missing_annotations: list[str] = []
    empty_labels: list[str] = []
    unlabeled: list[str] = []
    negative_with_annotations: list[str] = []
    malformed_labels: list[dict] = []

    widths: list[int] = []
    heights: list[int] = []
    size_counts: Counter[tuple[int, int]] = Counter()
    class_distribution: Counter[str] = Counter()

    annotation_files_found = 0
    positive_images = 0
    confirmed_negative_images = 0
    pothole_instances = 0

    for image_path in images:
        dimensions = image_dimensions(image_path, decode=decode)
        if dimensions is None:
            corrupted.append(str(image_path))
            continue
        width, height = dimensions
        widths.append(width)
        heights.append(height)
        size_counts[(width, height)] += 1

        instances = 0
        label_exists = False
        label_has_content = False

        if resolved_format == "yolo" and labels_root is not None:
            label_path = label_path_for_image(image_path, images_root, labels_root, ".txt")
            if label_path.is_file():
                label_exists = True
                annotation_files_found += 1
                lines = label_path.read_text(encoding="utf-8", errors="replace").splitlines()
                for line_number, line in enumerate(lines, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    label_has_content = True
                    parts = stripped.split()
                    try:
                        if len(parts) != 5:
                            raise ValueError("expected 5 tokens")
                        class_id = int(parts[0])
                        values = [float(value) for value in parts[1:]]
                        if any(value < 0.0 or value > 1.0 for value in values):
                            raise ValueError("coordinates outside [0, 1]")
                        if values[2] <= 0.0 or values[3] <= 0.0:
                            raise ValueError("box has zero size")
                    except ValueError as exc:
                        malformed_labels.append(
                            {
                                "label": str(label_path),
                                "line": line_number,
                                "error": str(exc),
                                "content": stripped[:200],
                            }
                        )
                        continue
                    instances += 1
                    class_distribution[str(class_id)] += 1
        elif resolved_format == "voc" and labels_root is not None:
            label_path = label_path_for_image(image_path, images_root, labels_root, ".xml")
            if label_path.is_file():
                label_exists = True
                annotation_files_found += 1
                try:
                    annotation = parse_voc_xml(label_path)
                    label_has_content = bool(annotation.objects)
                    for obj in annotation.objects:
                        instances += 1
                        class_distribution[obj.name or "unknown"] += 1
                except Exception as exc:
                    malformed_labels.append(
                        {"label": str(label_path), "error": f"XML parse error: {exc}"}
                    )
            # mirror the suffix logic used for YOLO

        pothole_instances += instances
        is_negative = is_confirmed_negative(image_path, images_root, negatives)

        if label_exists and instances == 0:
            empty_labels.append(str(image_path))

        if is_negative and instances > 0:
            negative_with_annotations.append(str(image_path))
        elif is_negative:
            confirmed_negative_images += 1
        elif instances > 0:
            positive_images += 1
        else:
            unlabeled.append(str(image_path))

        if not label_exists:
            missing_annotations.append(str(image_path))

    unknown_images = len(images) - len(widths)
    common_sizes = [
        {"width": width, "height": height, "count": count}
        for (width, height), count in size_counts.most_common(10)
    ]

    report = {
        "source": source,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "images_root": str(images_root),
        "labels_root": str(labels_root) if labels_root else None,
        "label_format": resolved_format,
        "recursive": recursive,
        "decode_checked": decode,
        "negatives_file": str(negatives_file) if negatives_file else None,
        "summary": {
            "total_images": len(images),
            "readable_images": len(widths),
            "corrupted_images": len(corrupted),
            "annotation_files_found": annotation_files_found,
            "positive_images": positive_images,
            "confirmed_negative_images": confirmed_negative_images,
            "unlabeled_images": len(unlabeled),
            "empty_label_images": len(empty_labels),
            "images_without_annotation": len(missing_annotations),
            "pothole_instances": pothole_instances,
            "malformed_label_lines": len(malformed_labels),
            "negative_images_with_annotations": len(negative_with_annotations),
        },
        "class_distribution": dict(class_distribution),
        "label_file_suffixes": format_counts,
        "dimensions": {
            "min_width": min(widths) if widths else None,
            "max_width": max(widths) if widths else None,
            "min_height": min(heights) if heights else None,
            "max_height": max(heights) if heights else None,
            "common_sizes": common_sizes,
            "uncounted_images": unknown_images,
        },
        "issues": {
            "corrupted_images": corrupted,
            "missing_annotations": missing_annotations,
            "empty_labels": empty_labels,
            "unlabeled_images": unlabeled,
            "negative_images_with_annotations": negative_with_annotations,
            "malformed_labels": malformed_labels[:500],
        },
        "warnings": warnings,
    }

    write_json(output, report)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path, help="Image root directory")
    parser.add_argument("--labels", type=Path, help="Annotation root directory")
    parser.add_argument(
        "--label-format",
        choices=["auto", "yolo", "voc", "none"],
        default="auto",
        help="Annotation format (default: auto)",
    )
    parser.add_argument(
        "--negatives-file",
        type=Path,
        help="Text file listing confirmed negative images (relative path or filename)",
    )
    parser.add_argument("--output", required=True, type=Path, help="Audit JSON path")
    parser.add_argument("--source", default="dataset", help="Source name for the report")
    parser.add_argument(
        "--no-recursive", action="store_true", help="Only scan the top-level image folder"
    )
    parser.add_argument(
        "--no-decode",
        action="store_true",
        help="Open image headers only (faster; may miss truncated image data)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = inspect_dataset(
        images_root=args.images,
        labels_root=args.labels,
        output=args.output,
        source=args.source,
        label_format=args.label_format,
        negatives_file=args.negatives_file,
        recursive=not args.no_recursive,
        decode=not args.no_decode,
    )
    summary = report["summary"]
    print(json.dumps(summary, indent=2))
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
