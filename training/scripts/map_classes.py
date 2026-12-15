"""Map arbitrary source classes onto the single `pothole` class, or exclude them.

The mapping is data-driven: only classes explicitly listed in the config are accepted. Classes that
are neither accepted nor explicitly excluded are treated as unresolved and stop the run, because
guessing is how a manhole becomes a pothole.

Excluded objects are dropped from the label file. An image whose boxes were all dropped is *not*
written as an empty label, because an empty label would silently become a negative sample. It is
reported instead.

Usage (after inspecting the export):

    python training/scripts/map_classes.py \
        --config training/configs/dataset_sources.json \
        --source smartathon \
        --labels data/raw/smartathon/labels \
        --data-yaml data/raw/smartathon/data.yaml \
        --output data/staging/smartathon/labels \
        --audit-output data/audit/class_mapping_smartathon.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from common import iter_files, write_json

LABEL_SUFFIXES = {".txt"}


class MappingError(ValueError):
    """Raised when the mapping cannot be applied without human decisions."""


@dataclass
class SourceRule:
    map_classes: dict[str, int] = field(default_factory=dict)
    exclude: set[str] = field(default_factory=set)
    review: set[str] = field(default_factory=set)
    notes: str = ""

    def __post_init__(self) -> None:
        overlap = self.exclude & self.review
        if overlap:
            raise MappingError(f"Classes listed as both excluded and under review: {sorted(overlap)}")
        overlap = self.map_classes.keys() & self.exclude
        if overlap:
            raise MappingError(f"Classes both mapped and excluded: {sorted(overlap)}")
        overlap = self.map_classes.keys() & self.review
        if overlap:
            raise MappingError(f"Classes both mapped and under review: {sorted(overlap)}")


def load_config(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise MappingError(f"Config is not valid JSON: {path}: {error}") from error
    if not isinstance(data, dict) or "sources" not in data:
        raise MappingError("Config must contain a 'sources' object.")
    return data


def load_source_rule(config: dict, source: str) -> SourceRule:
    sources = config.get("sources") or {}
    if source not in sources:
        raise MappingError(
            f"Source '{source}' is not configured. Add it to the config before mapping."
        )
    raw = sources[source]
    mapped = raw.get("map") or {}
    rule = SourceRule(
        map_classes={str(key): int(value) for key, value in mapped.items()},
        exclude={str(value) for value in raw.get("exclude") or []},
        review={str(value) for value in raw.get("review") or []},
        notes=str(raw.get("notes") or ""),
    )
    target = int(config.get("target_class_id", 0))
    unexpected = {value for value in rule.map_classes.values() if value != target}
    if unexpected:
        raise MappingError(
            f"Mapped class IDs {sorted(unexpected)} do not equal the target class ID {target}."
        )
    return rule


def load_class_names(path: Path) -> dict[int, str]:
    """Read `names` from a YOLO data.yaml supporting both list and mapping forms."""
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - yaml raises several unrelated types
        raise MappingError(f"Could not read data.yaml: {path}: {error}") from error
    if not isinstance(data, dict) or "names" not in data:
        raise MappingError(f"data.yaml has no 'names' entry: {path}")

    names = data["names"]
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    raise MappingError(f"Unsupported 'names' structure in {path}: {type(names).__name__}")


def _resolve_action(name: str, rule: SourceRule) -> tuple[str, int | None]:
    if name in rule.map_classes:
        return "map", rule.map_classes[name]
    if name in rule.exclude:
        return "exclude", None
    if name in rule.review:
        return "review", None
    return "unknown", None


@dataclass
class MapOutcome:
    kept_lines: list[str]
    seen: Counter
    kept: Counter
    excluded: Counter
    emptied: bool


def map_label_file(path: Path, class_names: dict[int, str], rule: SourceRule) -> MapOutcome:
    kept_lines: list[str] = []
    seen: Counter = Counter()
    kept: Counter = Counter()
    excluded: Counter = Counter()
    had_boxes = False

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        had_boxes = True
        parts = stripped.split()
        if len(parts) != 5:
            raise MappingError(f"{path}:{line_number}: expected 5 fields, got {len(parts)}")
        try:
            class_id = int(float(parts[0]))
        except ValueError as error:
            raise MappingError(f"{path}:{line_number}: non-numeric class id") from error
        if class_id not in class_names:
            raise MappingError(
                f"{path}:{line_number}: class id {class_id} is not in data.yaml names "
                f"({sorted(class_names)}). Refusing to guess."
            )
        name = class_names[class_id]
        seen[name] += 1
        action, target = _resolve_action(name, rule)
        if action == "map":
            kept[name] += 1
            kept_lines.append(f"{target} {' '.join(parts[1:])}")
        elif action == "exclude":
            excluded[name] += 1
        elif action == "review":
            raise MappingError(
                f"Class '{name}' is marked for review but was found in {path}. "
                "Inspect sample images, then either map it to pothole or move it to "
                "'exclude' in the config. Ambiguous classes must not become training data."
            )
        else:
            raise MappingError(
                f"Class '{name}' is not configured for source mapping. Refusing to guess."
            )

    emptied = had_boxes and not kept_lines
    return MapOutcome(
        kept_lines=kept_lines,
        seen=seen,
        kept=kept,
        excluded=excluded,
        emptied=emptied,
    )


def map_dataset(
    labels_root: Path,
    output_root: Path,
    class_names: dict[int, str],
    rule: SourceRule,
    source: str,
    audit_output: Path | None = None,
    allow_review_as_excluded: bool = False,
    config_path: Path | None = None,
) -> dict:
    labels_root = labels_root.resolve()
    output_root = output_root.resolve()
    if not labels_root.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {labels_root}")

    if allow_review_as_excluded and rule.review:
        rule.exclude |= rule.review
        rule.review = set()

    label_files = iter_files(labels_root, LABEL_SUFFIXES)
    if not label_files:
        raise FileNotFoundError(f"No label files found under {labels_root}")

    seen: Counter = Counter()
    kept: Counter = Counter()
    excluded: Counter = Counter()
    emptied_images: list[str] = []
    warnings: list[str] = []
    written = 0

    for label_file in label_files:
        outcome = map_label_file(label_file, class_names, rule)
        relative = label_file.relative_to(labels_root)
        seen.update(outcome.seen)
        kept.update(outcome.kept)
        excluded.update(outcome.excluded)
        if outcome.emptied:
            emptied_images.append(relative.as_posix())
            continue
        if not outcome.kept_lines:
            # Genuinely empty source label. Not a negative, just nothing to write.
            continue
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("\n".join(outcome.kept_lines) + "\n", encoding="utf-8")
        written += 1

    if emptied_images:
        warnings.append(
            f"{len(emptied_images)} image(s) had all of their boxes excluded. They are reported "
            "and were not written as empty labels, because an empty label is not a negative."
        )
    if rule.review and not allow_review_as_excluded:
        warnings.append(
            f"Classes under review: {sorted(rule.review)}. They will stop the run if encountered."
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "config": str(config_path) if config_path else None,
        "labels_root": str(labels_root),
        "output_root": str(output_root),
        "class_names": {str(key): value for key, value in sorted(class_names.items())},
        "target_class_id": 0,
        "labels_scanned": len(label_files),
        "labels_written": written,
        "boxes_total": sum(seen.values()),
        "boxes_kept": sum(kept.values()),
        "boxes_excluded": sum(excluded.values()),
        "per_class": {
            name: {
                "seen": seen[name],
                "kept": kept[name],
                "excluded": excluded[name],
                "action": _resolve_action(name, rule)[0],
            }
            for name in sorted(seen)
        },
        "mapped_classes": sorted(rule.map_classes),
        "excluded_classes": sorted(rule.exclude),
        "review_classes": sorted(rule.review),
        "emptied_images": emptied_images,
        "review_overridden": bool(allow_review_as_excluded),
        "notes": rule.notes,
        "warnings": warnings,
    }

    if audit_output is not None:
        write_json(audit_output.resolve(), report)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--data-yaml",
        type=Path,
        help="YOLO data.yaml providing the class name for each numeric id.",
    )
    parser.add_argument(
        "--class-names",
        help="Comma-separated class names in id order, used when data.yaml is unavailable.",
    )
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument(
        "--allow-review-as-excluded",
        action="store_true",
        help="Treat classes under review as excluded instead of stopping. Recorded in the report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_config(args.config)
    rule = load_source_rule(config, args.source)

    if args.data_yaml:
        class_names = load_class_names(args.data_yaml)
    elif args.class_names:
        class_names = {
            index: name.strip()
            for index, name in enumerate(args.class_names.split(","))
        }
    else:
        raise SystemExit("Provide --data-yaml or --class-names so class ids can be resolved.")

    report = map_dataset(
        labels_root=args.labels,
        output_root=args.output,
        class_names=class_names,
        rule=rule,
        source=args.source,
        audit_output=args.audit_output,
        allow_review_as_excluded=args.allow_review_as_excluded,
        config_path=args.config,
    )

    summary = {
        "source": report["source"],
        "labels_scanned": report["labels_scanned"],
        "labels_written": report["labels_written"],
        "boxes_total": report["boxes_total"],
        "boxes_kept": report["boxes_kept"],
        "boxes_excluded": report["boxes_excluded"],
        "emptied_images": len(report["emptied_images"]),
        "warnings": report["warnings"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
