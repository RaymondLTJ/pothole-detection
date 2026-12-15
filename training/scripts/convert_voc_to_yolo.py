"""Convert Pascal VOC annotations to YOLO format.

For RDD2022, only the configured pothole class (default D40) is kept. Excluded objects
and invalid boxes are reported, never silently fixed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import (
    image_dimensions,
    image_index_by_stem,
    iter_files,
    parse_voc_xml,
    write_json,
)


def _normalize(name: str) -> str:
    return name.strip().lower()


def convert_voc_to_yolo(
    annotations_root: Path,
    images_root: Path,
    output_root: Path,
    source_class: str = "D40",
    class_id: int = 0,
    copy_images: bool = True,
    overwrite: bool = False,
    report_path: Path | None = None,
    infer_country: bool = True,
) -> dict:
    annotations_root = annotations_root.resolve()
    images_root = images_root.resolve()
    output_root = output_root.resolve()
    if not annotations_root.is_dir():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_root}")
    if not images_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_root}")

    output_images = output_root / "images"
    output_labels = output_root / "labels"
    if output_images.exists() or output_labels.exists():
        if not overwrite:
            if any(output_images.glob("*")) if output_images.exists() else False:
                raise FileExistsError(
                    f"Output already contains images: {output_images}. Use --overwrite to replace."
                )
            if any(output_labels.glob("*")) if output_labels.exists() else False:
                raise FileExistsError(
                    f"Output already contains labels: {output_labels}. Use --overwrite to replace."
                )
        if overwrite:
            shutil.rmtree(output_images, ignore_errors=True)
            shutil.rmtree(output_labels, ignore_errors=True)
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_index = image_index_by_stem(images_root)
    annotations = iter_files(annotations_root, {".xml"})
    target = _normalize(source_class)

    errors: list[dict] = []
    warnings: list[str] = []
    excluded_class_counts: Counter[str] = Counter()
    excluded_reasons: Counter[str] = Counter()
    excluded_samples: list[dict] = []
    per_country: Counter[str] = Counter()
    manifest_rows: list[dict] = []

    images_converted = 0
    images_without_target = 0
    valid_instances = 0
    excluded_instances = 0
    copied_images = 0

    for annotation_path in annotations:
        try:
            annotation = parse_voc_xml(annotation_path)
        except Exception as exc:
            errors.append(
                {"annotation": str(annotation_path), "error": f"XML parse failed: {exc}"}
            )
            continue

        image_path: Path | None = None
        if annotation.filename:
            candidate = images_root / Path(annotation.filename).name
            if candidate.is_file():
                image_path = candidate
        if image_path is None:
            matches = image_index.get(annotation_path.stem, [])
            if len(matches) == 1:
                image_path = matches[0]
            elif len(matches) > 1:
                errors.append(
                    {
                        "annotation": str(annotation_path),
                        "error": "Ambiguous image stem matches multiple files",
                    }
                )
                continue
        if image_path is None:
            errors.append(
                {
                    "annotation": str(annotation_path),
                    "error": "No matching image found",
                }
            )
            continue

        width = annotation.width
        height = annotation.height
        image_size = image_dimensions(image_path)
        if width is None or height is None or width <= 0 or height <= 0:
            if image_size is None:
                errors.append(
                    {
                        "annotation": str(annotation_path),
                        "error": "No usable image dimensions (missing XML size and unreadable image)",
                    }
                )
                continue
            width, height = float(image_size[0]), float(image_size[1])
        elif image_size is not None:
            if abs(image_size[0] - width) > 1 or abs(image_size[1] - height) > 1:
                warnings.append(
                    f"{annotation_path.name}: XML size {int(width)}x{int(height)} differs from "
                    f"image size {image_size[0]}x{image_size[1]}; using XML size."
                )

        country = ""
        if infer_country:
            try:
                relative = annotation_path.relative_to(annotations_root)
                country = relative.parts[0] if len(relative.parts) > 1 else ""
            except ValueError:
                country = ""

        lines: list[str] = []
        image_valid = 0
        for obj in annotation.objects:
            object_name = obj.name or ""
            if _normalize(object_name) != target:
                excluded_instances += 1
                excluded_class_counts[object_name or "unnamed"] += 1
                excluded_reasons["class_excluded"] += 1
                if len(excluded_samples) < 1000:
                    excluded_samples.append(
                        {
                            "annotation": str(annotation_path),
                            "name": object_name,
                            "reason": f"class not {source_class}",
                        }
                    )
                continue

            values = (obj.xmin, obj.ymin, obj.xmax, obj.ymax)
            if any(not math.isfinite(value) for value in values):
                excluded_instances += 1
                excluded_reasons["non_finite_coordinates"] += 1
                continue
            if obj.xmin < 0 or obj.ymin < 0 or obj.xmax > width or obj.ymax > height:
                excluded_instances += 1
                excluded_reasons["out_of_bounds"] += 1
                if len(excluded_samples) < 1000:
                    excluded_samples.append(
                        {
                            "annotation": str(annotation_path),
                            "name": object_name,
                            "reason": "box outside annotation dimensions",
                        }
                    )
                continue
            if obj.xmax <= obj.xmin or obj.ymax <= obj.ymin:
                excluded_instances += 1
                excluded_reasons["invalid_size"] += 1
                continue

            center_x = (obj.xmin + obj.xmax) / 2.0 / width
            center_y = (obj.ymin + obj.ymax) / 2.0 / height
            box_width = (obj.xmax - obj.xmin) / width
            box_height = (obj.ymax - obj.ymin) / height
            lines.append(
                f"{class_id} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
            )
            image_valid += 1

        if image_valid == 0:
            images_without_target += 1
            continue

        output_image = output_images / image_path.name
        output_label = output_labels / f"{image_path.stem}.txt"
        if output_image.exists() or output_label.exists():
            errors.append(
                {
                    "annotation": str(annotation_path),
                    "error": f"Output filename collision for {image_path.name}",
                }
            )
            continue

        if copy_images:
            try:
                shutil.copy2(image_path, output_image)
                copied_images += 1
            except OSError as exc:
                errors.append(
                    {"annotation": str(annotation_path), "error": f"Image copy failed: {exc}"}
                )
                continue
        output_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        images_converted += 1
        valid_instances += image_valid
        per_country[country or "unknown"] += 1
        manifest_rows.append(
            {
                "image_path": str(output_image if copy_images else image_path),
                "label_path": str(output_label),
                "source": "rdd2022",
                "country": country,
                "group_id": "",
                "is_negative": "false",
            }
        )

    manifest_path = output_root / "conversion_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "label_path", "source", "country", "group_id", "is_negative"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "annotations_root": str(annotations_root),
        "images_root": str(images_root),
        "output_root": str(output_root),
        "source_class": source_class,
        "target_class_id": class_id,
        "copy_images": copy_images,
        "summary": {
            "annotation_files": len(annotations),
            "images_converted": images_converted,
            "images_without_target": images_without_target,
            "valid_instances": valid_instances,
            "excluded_instances": excluded_instances,
            "copied_images": copied_images,
            "errors": len(errors),
            "warnings": len(warnings),
        },
        "excluded_class_counts": dict(excluded_class_counts),
        "excluded_reasons": dict(excluded_reasons),
        "excluded_samples": excluded_samples,
        "per_country": dict(per_country),
        "errors": errors,
        "warnings": warnings,
        "conversion_manifest": str(manifest_path),
    }

    destination = report_path or (output_root / "conversion_report.json")
    write_json(destination, report)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--class-name", default="D40", help="VOC class to keep (default: D40)")
    parser.add_argument("--class-id", type=int, default=0, help="YOLO class ID (default: 0)")
    parser.add_argument(
        "--no-copy-images",
        action="store_true",
        help="Write converted labels only; do not copy images",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output/images and output/labels",
    )
    parser.add_argument("--report", type=Path, help="Report JSON path")
    parser.add_argument(
        "--no-infer-country",
        action="store_true",
        help="Do not infer country from the first annotation subdirectory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = convert_voc_to_yolo(
        annotations_root=args.annotations,
        images_root=args.images,
        output_root=args.output,
        source_class=args.class_name,
        class_id=args.class_id,
        copy_images=not args.no_copy_images,
        overwrite=args.overwrite,
        report_path=args.report,
        infer_country=not args.no_infer_country,
    )
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {args.report or args.output / 'conversion_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
