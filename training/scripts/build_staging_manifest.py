"""Normalize raw source folders into one staging manifest for the splitter.

This is the missing "normalize sources" step from `docs/DATASET_STRATEGY.md`. It never copies data
and never invents labels. It only records what actually exists on disk, plus the explicit decisions
below, so that `create_dataset_split.py` has something auditable to consume.

Sources handled:

- `hrp4k`  : `V1.01/{train,valid,test}/{images,labels}`. Official partitions are preserved.
             Empty label files are treated as the dataset's documented negatives, but only if the
             empty count matches the expected number exactly. Otherwise the run fails.
- `smartathon` : Roboflow YOLO export, single class `Pothole`. Roboflow's own splits are random and
                 carry no sequence metadata, so they are NOT preserved. Empty label files are
                 dropped, never treated as negatives. When the export mixes in segmentation
                 polygons, pass `--smartathon-labels` pointing at the output of
                 `normalize_annotations.py`; the raw polygon files are never read directly.

Usage:

    python training/scripts/build_staging_manifest.py \
        --raw-root data/raw \
        --output data/staging/manifest.csv \
        --report data/audit/manifest_report.json
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import IMAGE_EXTENSIONS, iter_images, write_json

MANIFEST_COLUMNS = [
    "image_path",
    "label_path",
    "source",
    "country",
    "group_id",
    "official_split",
    "is_negative",
]

_SPLIT_ALIASES = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "validation": "val",
    "test": "test",
}


def _label_for(image: Path, images_root: Path, labels_root: Path) -> Path:
    relative = image.relative_to(images_root).with_suffix(".txt")
    candidate = labels_root / relative
    if candidate.is_file():
        return candidate
    return labels_root / f"{image.stem}.txt"


def _read_label_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _manifest_rel(path: Path, manifest_dir: Path) -> str:
    try:
        return path.resolve().relative_to(manifest_dir.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def collect_hrp4k(
    raw_root: Path,
    expected_negatives: int,
    manifest_dir: Path,
) -> tuple[list[dict[str, str]], dict, list[str]]:
    root = raw_root / "hrp4k"
    rows: list[dict[str, str]] = []
    negatives_by_split: dict[str, list[str]] = {}
    stats: dict = {}
    warnings: list[str] = []
    total_negatives = 0

    for directory in sorted(child for child in root.iterdir() if child.is_dir()):
        split = _SPLIT_ALIASES.get(directory.name.lower())
        if split is None:
            warnings.append(f"hrp4k: ignoring unrecognized directory '{directory.name}'")
            continue
        images_root = directory / "images"
        labels_root = directory / "labels"
        if not images_root.is_dir() or not labels_root.is_dir():
            warnings.append(f"hrp4k/{directory.name}: missing images/ or labels/, skipped")
            continue

        images = iter_images(images_root)
        negatives: list[str] = []
        missing_labels: list[str] = []
        for image in images:
            label = _label_for(image, images_root, labels_root)
            lines = _read_label_lines(label)
            if not label.is_file():
                missing_labels.append(image.name)
                continue
            is_negative = not lines
            if is_negative:
                negatives.append(image.name)
            rows.append(
                {
                    "image_path": _manifest_rel(image, manifest_dir),
                    "label_path": _manifest_rel(label, manifest_dir),
                    "source": "hrp4k",
                    "country": "China",
                    "group_id": "",
                    "official_split": split,
                    "is_negative": "true" if is_negative else "false",
                }
            )

        total_negatives += len(negatives)
        negatives_by_split[split] = negatives
        stats[split] = {
            "images": len(images),
            "negatives": len(negatives),
            "positives": len(images) - len(negatives),
            "missing_label_files": len(missing_labels),
        }
        if missing_labels:
            warnings.append(
                f"hrp4k/{directory.name}: {len(missing_labels)} image(s) have no label file and "
                "were excluded (a missing file is not a negative)."
            )

    if total_negatives != expected_negatives:
        raise ValueError(
            f"hrp4k: expected exactly {expected_negatives} empty-label images (the dataset's "
            f"documented negatives) but found {total_negatives}. Refusing to guess: inspect the "
            "labels and either fix --hrp4k-expected-negatives or exclude them."
        )

    summary = {
        "splits": stats,
        "negatives_total": total_negatives,
        "expected_negatives": expected_negatives,
    }
    return rows, summary, warnings


def collect_smartathon(
    raw_root: Path,
    manifest_dir: Path,
    labels_override: Path | None = None,
) -> tuple[list[dict[str, str]], dict, list[str]]:
    root = raw_root / "smartathon"
    rows: list[dict[str, str]] = []
    stats: dict = {}
    warnings: list[str] = []
    dropped_empty: list[str] = []

    if labels_override is not None:
        labels_override = labels_override.resolve()

    for directory in sorted(child for child in root.iterdir() if child.is_dir()):
        images_root = directory / "images"
        if labels_override is not None:
            labels_root = labels_override / directory.name
        else:
            labels_root = directory / "labels"
        if not images_root.is_dir() or not labels_root.is_dir():
            continue
        images = iter_images(images_root)
        seen = 0
        for image in images:
            label = _label_for(image, images_root, labels_root)
            lines = _read_label_lines(label)
            if not lines:
                dropped_empty.append(f"{directory.name}/{image.name}")
                continue
            seen += 1
            rows.append(
                {
                    "image_path": _manifest_rel(image, manifest_dir),
                    "label_path": _manifest_rel(label, manifest_dir),
                    "source": "smartathon",
                    "country": "",
                    # No verifiable sequence metadata. Left blank on purpose; the split report
                    # records the resulting leakage limitation.
                    "group_id": "",
                    # Roboflow splits are random and are not preserved.
                    "official_split": "",
                    "is_negative": "false",
                }
            )
        stats[directory.name] = {
            "images": len(images),
            "kept": seen,
            "dropped_empty_labels": len(images) - seen,
        }

    if dropped_empty:
        warnings.append(
            f"smartathon: dropped {len(dropped_empty)} image(s) with empty label files. They are "
            "not documented negatives, so they were excluded rather than relabelled."
        )
    return rows, {"splits": stats, "dropped_empty_labels": dropped_empty}, warnings


def build_manifest(
    raw_root: Path,
    output: Path,
    report_path: Path | None = None,
    expected_hrp4k_negatives: int = 2000,
    smartathon_labels: Path | None = None,
    hrp4k_splits: set[str] | None = None,
) -> dict:
    raw_root = raw_root.resolve()
    output = output.resolve()
    manifest_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    source_report: dict = {}
    warnings: list[str] = []

    included_splits = set(hrp4k_splits) if hrp4k_splits else set(_SPLIT_ALIASES.values())
    unknown = included_splits - set(_SPLIT_ALIASES.values())
    if unknown:
        raise ValueError(f"Unknown HRP4K split(s): {sorted(unknown)}")

    if (raw_root / "hrp4k").is_dir():
        source_rows, summary, source_warnings = collect_hrp4k(
            raw_root, expected_hrp4k_negatives, manifest_dir
        )
        kept = [row for row in source_rows if row["official_split"] in included_splits]
        excluded = [row for row in source_rows if row["official_split"] not in included_splits]
        summary["included_splits"] = sorted(included_splits)
        summary["excluded_splits"] = sorted(
            {row["official_split"] for row in excluded}
        )
        summary["rows_excluded_by_split"] = dict(
            Counter(row["official_split"] for row in excluded)
        )
        if excluded:
            warnings.append(
                f"hrp4k: {len(excluded)} row(s) from official split(s) "
                f"{summary['excluded_splits']} are excluded by --hrp4k-splits. They are not "
                "training data and never form a test tier."
            )
        rows.extend(kept)
        source_report["hrp4k"] = summary
        warnings.extend(source_warnings)
    else:
        warnings.append("hrp4k: not found, skipped")

    if (raw_root / "smartathon").is_dir():
        source_rows, summary, source_warnings = collect_smartathon(
            raw_root, manifest_dir, smartathon_labels
        )
        rows.extend(source_rows)
        source_report["smartathon"] = summary
        warnings.extend(source_warnings)
    else:
        warnings.append("smartathon: not found, skipped")

    if not rows:
        raise ValueError("No usable rows found. Check --raw-root.")

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["source"] for row in rows)
    negatives = sum(1 for row in rows if row["is_negative"] == "true")
    split_counts = Counter(row["official_split"] or "unassigned" for row in rows)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root),
        "manifest": str(output),
        "rows": len(rows),
        "by_source": dict(counts),
        "by_official_split": dict(split_counts),
        "negatives_total": negatives,
        "negative_provenance": (
            "HRP4K empty-label images. The dataset documents negative images; our audit finds "
            "exactly the expected count, so they are treated as documented negatives. This is a "
            "count-level verification, not a per-image visual review."
        ),
        "sources": source_report,
        "warnings": warnings,
    }

    if report_path is not None:
        write_json(report_path.resolve(), report)

    if "hrp4k" in source_report:
        _write_negative_lists(raw_root, expected_hrp4k_negatives, manifest_dir / "negatives")

    return report


def _write_negative_lists(raw_root: Path, expected: int, target_dir: Path) -> None:
    """Write per-split negative lists under staging so raw data stays untouched."""
    written = 0
    for directory in sorted(child for child in (raw_root / "hrp4k").iterdir() if child.is_dir()):
        images_root = directory / "images"
        labels_root = directory / "labels"
        if not images_root.is_dir():
            continue
        names: list[str] = []
        for image in iter_images(images_root):
            label = _label_for(image, images_root, labels_root)
            if label.is_file() and not _read_label_lines(label):
                names.append(image.name)
        target = target_dir / f"{directory.name}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# Verified negatives for this split.\n"
            "# Derived by build_staging_manifest.py: empty label file AND the total across splits\n"
            f"# equals the dataset's documented {expected} negative images.\n"
        )
        target.write_text(header + "\n".join(names) + "\n", encoding="utf-8")
        written += len(names)
    if written != expected:
        raise ValueError(
            f"Negative list consistency check failed: wrote {written}, expected {expected}."
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/staging/manifest.csv"))
    parser.add_argument("--report", type=Path, default=Path("data/audit/manifest_report.json"))
    parser.add_argument(
        "--hrp4k-expected-negatives",
        type=int,
        default=2000,
        help="Fail unless exactly this many HRP4K images have empty label files.",
    )
    parser.add_argument(
        "--smartathon-labels",
        type=Path,
        help="Normalized label root from normalize_annotations.py "
        "(required when the Roboflow export contains segmentation polygons).",
    )
    parser.add_argument(
        "--hrp4k-splits",
        default="train,val,test",
        help="Comma-separated HRP4K official partitions to keep in the manifest. Use 'train,val' "
        "to build the dataset v2 pool without HRP4K's official test partition (D-036).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = build_manifest(
        raw_root=args.raw_root,
        output=args.output,
        report_path=args.report,
        expected_hrp4k_negatives=args.hrp4k_expected_negatives,
        smartathon_labels=args.smartathon_labels,
        hrp4k_splits={
            _SPLIT_ALIASES.get(part.strip().lower(), part.strip().lower())
            for part in args.hrp4k_splits.split(",")
            if part.strip()
        },
    )
    print(f"Wrote {report['rows']} rows to {report['manifest']}")
    print("by source:", report["by_source"])
    print("by official split:", report["by_official_split"])
    print("negatives:", report["negatives_total"])
    for warning in report["warnings"]:
        print("WARNING:", warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
