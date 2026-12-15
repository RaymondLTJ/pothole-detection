"""Create a reproducible, group-aware train/validation/test split.

Groups (source sequence/video/road segment and reviewed duplicate groups) are assigned
wholly to one split. A manifest is written and must be reused by every training run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from common import sha256_file, write_json


@dataclass
class ManifestRow:
    image_path: Path
    label_path: Path | None
    source: str
    country: str
    group_id: str
    duplicate_group: str
    is_negative: bool
    effective_group: str = ""
    official_split: str = ""


_SPLITS = ("train", "val", "test")

# Most restrictive first: when one duplicate group spans official partitions, it is pinned to the
# strictest one so training never absorbs an official val/test image.
_PARTITION_PRIORITY = ("test", "val", "train")


class _GroupUnion:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}

    def add(self, value: str) -> None:
        if value not in self.parent:
            self.parent[value] = value
            self.size[value] = 1

    def find(self, value: str) -> str:
        self.add(value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            value, self.parent[value] = self.parent[value], root
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def _parse_bool(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _resolve(base: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value.strip())
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _image_identity(path: Path) -> str:
    """Stable, case-insensitive identity of a source image across processed rebuilds."""
    return str(path.resolve()).replace("\\", "/").lower()


def _load_fixed_split(path: Path, split: str) -> set[str]:
    """Read the image identities locked to one split from a previous split manifest.

    Accepts either a full ``split_manifest.csv`` (rows filtered by its ``split`` column) or a
    plain list of source images. ``original_image_path`` is preferred because a processed manifest
    stores copied files whose names change when the dataset is rebuilt.
    """
    if not path.is_file():
        raise ValueError(f"Fixed split manifest not found: {path}")
    identities: set[str] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not (
            {"image_path", "original_image_path"} & set(reader.fieldnames)
        ):
            raise ValueError(
                f"Fixed split manifest {path} must contain 'image_path' or "
                "'original_image_path'."
            )
        for line_number, raw in enumerate(reader, start=2):
            row_split = (raw.get("split") or "").strip().lower()
            if row_split and row_split != split:
                continue
            candidate = (raw.get("original_image_path") or raw.get("image_path") or "").strip()
            resolved = _resolve(path.parent, candidate)
            if resolved is None:
                continue
            if not resolved.is_file():
                raise ValueError(
                    f"Fixed split manifest line {line_number} points at a missing image: "
                    f"{candidate}"
                )
            identities.add(_image_identity(resolved))
    if not identities:
        raise ValueError(f"Fixed split manifest {path} contains no '{split}' rows.")
    return identities


def _load_manifest(path: Path) -> list[ManifestRow]:
    base = path.parent
    rows: list[ManifestRow] = []
    errors: list[str] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "image_path" not in reader.fieldnames:
            raise ValueError("Manifest must contain an 'image_path' column.")
        for line_number, raw in enumerate(reader, start=2):
            image_path = _resolve(base, raw.get("image_path"))
            if image_path is None or not image_path.is_file():
                errors.append(f"Line {line_number}: image not found: {raw.get('image_path')}")
                continue
            is_negative = _parse_bool(raw.get("is_negative"))
            label_path = _resolve(base, raw.get("label_path"))
            if not is_negative:
                if label_path is None or not label_path.is_file():
                    errors.append(
                        f"Line {line_number}: positive image has no readable label: "
                        f"{raw.get('label_path')}"
                    )
                    continue
                if label_path.stat().st_size == 0:
                    errors.append(
                        f"Line {line_number}: positive image has an empty label. "
                        "Confirm negatives explicitly instead."
                    )
                    continue
            rows.append(
                ManifestRow(
                    image_path=image_path,
                    label_path=label_path,
                    source=(raw.get("source") or "unknown").strip() or "unknown",
                    country=(raw.get("country") or "").strip(),
                    group_id=(raw.get("group_id") or "").strip(),
                    duplicate_group="",
                    is_negative=is_negative,
                    official_split=(raw.get("official_split") or "").strip().lower(),
                )
            )
    if errors:
        preview = "\n".join(errors[:25])
        raise ValueError(f"Manifest validation failed ({len(errors)} issue(s)):\n{preview}")
    if not rows:
        raise ValueError("Manifest contains no usable rows.")
    return rows


def _duplicate_lookup(report_path: Path | None) -> tuple[dict[str, str], int, str | None]:
    if report_path is None:
        return {}, 0, None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    groups = report.get("groups")
    if groups is None:
        groups = list(report.get("exact_duplicate_groups", [])) + list(
            report.get("near_duplicate_groups", [])
        )
    images_root = report.get("images_root")
    lookup: dict[str, str] = {}
    merged = 0
    for position, group in enumerate(groups, start=1):
        group_id = str(group.get("group_id") or f"dup_{position:04d}")
        prefixed = f"dup::{group_id}"
        merged += 1
        for member in group.get("members", []):
            candidates = []
            if isinstance(member, str):
                candidates.append(member)
            else:
                if member.get("path"):
                    candidates.append(member["path"])
                if member.get("relative_path") and images_root:
                    candidates.append(str(Path(images_root) / member["relative_path"]))
            for candidate in candidates:
                try:
                    resolved = Path(candidate).resolve()
                except OSError:
                    continue
                lookup[str(resolved).replace("\\", "/").lower()] = prefixed
                lookup[str(resolved).lower()] = prefixed
    return lookup, merged, str(report_path)


def _assign_groups(
    rows: list[ManifestRow],
    seed: int,
    ratios: dict[str, float],
    pinned: dict[str, str] | None = None,
    train_val_only: set[str] | None = None,
    free_splits: tuple[str, ...] | None = None,
) -> tuple[dict[str, list[ManifestRow]], list[str]]:
    pinned = pinned or {}
    train_val_only = train_val_only or set()
    free_splits = free_splits or _SPLITS
    grouped: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in rows:
        grouped[row.effective_group].append(row)

    entries = list(grouped.items())
    if len(entries) < 3 and not pinned:
        raise ValueError(
            "Need at least 3 distinct groups to create three splits. "
            "Provide group_id metadata or use more sequences."
        )

    rng = random.Random(seed)
    rng.shuffle(entries)
    entries.sort(key=lambda item: len(item[1]), reverse=True)

    split_rows: dict[str, list[ManifestRow]] = {split: [] for split in _SPLITS}
    warnings: list[str] = []

    remaining: list[list[ManifestRow]] = []
    for group_key, group_rows in entries:
        target = pinned.get(group_key)
        if target in _SPLITS:
            # A preserved official partition wins even if its source is normally excluded
            # from test: a near-duplicate of a frozen test image must stay with the test set.
            split_rows[target].extend(group_rows)
        else:
            remaining.append(group_rows)

    def allowed_splits(group_rows: list[ManifestRow]) -> tuple[str, ...]:
        sources = {row.source for row in group_rows}
        base = ("train", "val") if sources and sources <= train_val_only else _SPLITS
        return tuple(split for split in base if split in free_splits)

    # Distribute only the unpinned remainder, proportionally, so preserved partitions are not
    # nudged by the balancing of the free groups. Targets are renormalized over the splits the
    # remainder may actually use (a train/val-only source must not leave 15% of the ratio unused).
    usable = [split for split in _SPLITS if any(split in allowed_splits(group) for group in remaining)]
    remaining_total = sum(len(group) for group in remaining)
    usable_ratio = sum(ratios[split] for split in usable) or 1.0
    targets = {
        split: max(ratios[split] / usable_ratio * remaining_total, 1e-9) for split in usable
    }
    assigned = {split: 0 for split in _SPLITS}

    for group in remaining:
        allowed = allowed_splits(group)
        if not allowed:
            keys = sorted({row.effective_group for row in group})
            raise ValueError(
                f"Group(s) {keys} have no allowed split: every candidate is pinned or "
                "restricted by the source rules."
            )

        def score(split: str) -> float:
            return assigned[split] / targets[split]

        minimum = min(score(split) for split in allowed)
        candidates = [split for split in allowed if abs(score(split) - minimum) < 1e-12]
        chosen = rng.choice(candidates)
        split_rows[chosen].extend(group)
        assigned[chosen] += len(group)

    for split in _SPLITS:
        if not split_rows[split]:
            warnings.append(
                f"Split '{split}' is empty. Group sizes are too large or too few groups exist."
            )

    return split_rows, warnings


def _load_balance_config(path: Path | None) -> dict | None:
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Balance config must be a JSON object.")
    if not raw.get("enabled", True):
        return None
    caps = raw.get("caps") or {}
    if not isinstance(caps, dict) or not caps:
        raise ValueError("Balance config must define a non-empty 'caps' object.")
    normalized: dict[str, int] = {}
    for source, cap in caps.items():
        try:
            value = int(cap)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Cap for source '{source}' is not an integer: {cap!r}") from error
        if value < 1:
            raise ValueError(f"Cap for source '{source}' must be at least 1.")
        normalized[str(source)] = value
    splits = [str(value) for value in raw.get("apply_to_splits") or ["train"]]
    unknown = set(splits) - set(_SPLITS)
    if unknown:
        raise ValueError(f"Unknown splits in balance config: {sorted(unknown)}")
    return {
        "caps": normalized,
        "apply_to_splits": splits,
        "seed_offset": int(raw.get("seed_offset") or 0),
        "path": str(path),
    }


def _apply_balance(
    split_rows: dict[str, list[ManifestRow]],
    balance: dict,
    seed: int,
) -> tuple[dict[str, list[ManifestRow]], list[dict]]:
    """Drop whole groups until each source fits its cap, in the configured splits only.

    Groups are never split and images are never duplicated. Dropped images are removed from the
    manifest, which changes the manifest hash, so a balanced run is never silently compared to an
    unbalanced one.
    """
    results: list[dict] = []
    adjusted: dict[str, list[ManifestRow]] = {split: list(rows) for split, rows in split_rows.items()}

    for split in balance["apply_to_splits"]:
        rows = adjusted[split]
        for source, cap in balance["caps"].items():
            source_rows = [row for row in rows if row.source == source]
            if not source_rows:
                continue
            by_group: dict[str, list[ManifestRow]] = defaultdict(list)
            for row in source_rows:
                by_group[row.effective_group].append(row)
            groups = list(by_group.items())
            rng = random.Random(seed + balance["seed_offset"] + sum(map(ord, source)))
            rng.shuffle(groups)
            groups.sort(key=lambda item: len(item[1]))

            kept_keys: set[str] = set()
            kept_images = 0
            for group_key, group_rows in groups:
                if kept_images + len(group_rows) <= cap:
                    kept_keys.add(group_key)
                    kept_images += len(group_rows)
            if not kept_keys and groups:
                # Always keep at least the smallest group so a too-small cap cannot empty a source.
                smallest_key, smallest_rows = groups[0]
                kept_keys.add(smallest_key)
                kept_images = len(smallest_rows)

            before = len(source_rows)
            dropped_rows = [row for row in source_rows if row.effective_group not in kept_keys]
            if dropped_rows:
                dropped_ids = {id(row) for row in dropped_rows}
                adjusted[split] = [
                    row for row in adjusted[split] if id(row) not in dropped_ids
                ]
            results.append(
                {
                    "split": split,
                    "source": source,
                    "cap": cap,
                    "images_before": before,
                    "images_after": before - len(dropped_rows),
                    "groups_kept": len(kept_keys),
                    "groups_dropped": len(groups) - len(kept_keys),
                    "images_dropped": len(dropped_rows),
                }
            )
    return adjusted, results


def create_split(
    manifest_path: Path,
    output_dir: Path,
    seed: int = 42,
    ratios: dict[str, float] | None = None,
    duplicate_report: Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    audit_dir: Path | None = None,
    balance_config: Path | None = None,
    preserve_partitions: bool = False,
    train_val_only_sources: set[str] | None = None,
    fixed_test_manifest: Path | None = None,
    fixed_val_manifest: Path | None = None,
) -> dict:
    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()
    if audit_dir is None:
        audit_dir = output_dir.parent / "audit"
    audit_dir = audit_dir.resolve()
    ratios = ratios or {"train": 0.70, "val": 0.15, "test": 0.15}
    normalized = {key: float(value) for key, value in ratios.items()}
    if set(normalized) != set(_SPLITS):
        raise ValueError("Ratios must define train, val, and test.")
    total_ratio = sum(normalized.values())
    if any(value <= 0 for value in normalized.values()) or abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("Ratios must be positive and sum to 1.0.")

    rows = _load_manifest(manifest_path)
    duplicate_lookup, duplicate_groups_merged, duplicate_source = _duplicate_lookup(
        duplicate_report
    )

    frozen: dict[str, set[str]] = {}
    fixed_manifest_paths = {"test": fixed_test_manifest, "val": fixed_val_manifest}
    for split, fixed_path in fixed_manifest_paths.items():
        if fixed_path is None:
            continue
        frozen[split] = _load_fixed_split(fixed_path.resolve(), split)
    if frozen and preserve_partitions:
        raise ValueError(
            "A fixed split manifest and --preserve-partitions cannot be combined: official "
            "partitions of a new source (for example HRP4K test) would enter the frozen tier."
        )
    if frozen:
        official_test_rows = [row for row in rows if row.official_split == "test"]
        if official_test_rows:
            sources = sorted({row.source for row in official_test_rows})
            raise ValueError(
                f"{len(official_test_rows)} manifest row(s) from an official 'test' partition "
                f"({', '.join(sources)}) cannot be combined with a fixed split tier: with "
                "val/test pinned they would be assigned to train. Filter them out of the staging "
                "manifest first."
            )

    for row in rows:
        row.duplicate_group = duplicate_lookup.get(
            str(row.image_path).replace("\\", "/").lower(),
            duplicate_lookup.get(str(row.image_path).lower(), ""),
        )
        if row.group_id:
            row.effective_group = f"{row.source}::{row.group_id}"
        else:
            row.effective_group = f"__image__::{str(row.image_path).replace(chr(92), '/').lower()}"

    # A duplicate link between two images must merge their entire source groups,
    # otherwise sequence/video leakage can still occur across splits.
    union = _GroupUnion()
    duplicate_to_groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        union.add(row.effective_group)
        if row.duplicate_group:
            duplicate_to_groups[row.duplicate_group].add(row.effective_group)
    for groups in duplicate_to_groups.values():
        ordered = sorted(groups)
        for group in ordered[1:]:
            union.union(ordered[0], group)

    for row in rows:
        root = union.find(row.effective_group)
        row.effective_group = f"grp::{root}"

    ungrouped_by_source: Counter = Counter()

    pinned: dict[str, str] = {}
    partition_conflicts: list[str] = []
    if preserve_partitions:
        official_by_group: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            if row.official_split:
                official_by_group[row.effective_group].add(row.official_split)
        for group_key, splits_seen in official_by_group.items():
            valid = {split for split in splits_seen if split in _SPLITS}
            unknown = splits_seen - valid
            if unknown:
                partition_conflicts.append(
                    f"Group {group_key} has unknown official split(s) {sorted(unknown)}."
                )
            if not valid:
                continue
            if len(valid) == 1:
                pinned[group_key] = next(iter(valid))
                continue
            target = next(split for split in _PARTITION_PRIORITY if split in valid)
            pinned[group_key] = target
            partition_conflicts.append(
                f"Group {group_key} spans official splits {sorted(splits_seen)}; pinned to "
                f"'{target}' so training never absorbs an official val/test image."
            )

    frozen_groups: dict[str, set[str]] = {}
    if frozen:
        group_by_identity = {
            _image_identity(row.image_path): row.effective_group for row in rows
        }
        for split, identities in frozen.items():
            missing = identities - group_by_identity.keys()
            if missing:
                preview = ", ".join(sorted(missing)[:5])
                raise ValueError(
                    f"{len(missing)} image(s) locked to '{split}' are absent from the manifest "
                    f"(for example {preview}). The frozen tier cannot be reproduced."
                )
            frozen_groups[split] = {group_by_identity[identity] for identity in identities}
        overlap = frozen_groups.get("test", set()) & frozen_groups.get("val", set())
        if overlap:
            raise ValueError(
                f"{len(overlap)} group(s) are locked to both 'test' and 'val'; the fixed "
                "manifests are inconsistent."
            )
        for split, groups in frozen_groups.items():
            for group in groups:
                pinned[group] = split

    balance = _load_balance_config(balance_config)
    if balance and any(split in frozen for split in balance["apply_to_splits"]):
        raise ValueError(
            "Source balancing cannot target a frozen split: dropping groups there would break "
            "the frozen tier."
        )

    # Count only images that are genuinely free to be assigned: a pinned official partition is not
    # randomly placed, so warning about it would overstate the residual leakage risk.
    for row in rows:
        if row.group_id or row.duplicate_group:
            continue
        base = row.effective_group.removeprefix("grp::")
        if not (
            base.startswith("__image__") and union.find(base) == base and union.size[base] == 1
        ):
            continue
        if row.effective_group in pinned:
            continue
        ungrouped_by_source[row.source] += 1
    ungrouped = sum(ungrouped_by_source.values())

    split_rows, warnings = _assign_groups(
        rows,
        seed,
        normalized,
        pinned,
        train_val_only_sources,
        free_splits=tuple(split for split in _SPLITS if split not in frozen),
    )
    warnings.extend(partition_conflicts)

    # A frozen split must reproduce the previous manifest exactly. Group purity can pull extra
    # rows in (for example an official HRP4K test image that duplicates a frozen Smartathon
    # image), and those rows are excluded entirely: training on them would leak into the frozen
    # tier, and keeping them would silently change it.
    excluded_from_fixed_splits: list[ManifestRow] = []
    if frozen:
        for split, identities in frozen.items():
            kept: list[ManifestRow] = []
            for row in split_rows[split]:
                if _image_identity(row.image_path) in identities:
                    kept.append(row)
                else:
                    excluded_from_fixed_splits.append(row)
            split_rows[split] = kept
        for split, identities in frozen.items():
            actual = {_image_identity(row.image_path) for row in split_rows[split]}
            if actual != identities:
                raise RuntimeError(
                    f"Frozen '{split}' tier does not match its manifest after assignment "
                    f"({len(actual)} vs {len(identities)} images)."
                )
        if excluded_from_fixed_splits:
            details = Counter(
                f"{row.source}::{row.effective_group}" for row in excluded_from_fixed_splits
            )
            warnings.append(
                f"{len(excluded_from_fixed_splits)} image(s) share a group with a frozen image "
                "but are not in the frozen manifest. They were excluded entirely to keep the "
                f"frozen tier exact and leakage-free. See 'excluded_from_fixed_splits'. "
                f"Groups affected: {len(details)}."
            )

    # Test must contain the frozen source only. A train/val-only image can end up in a test group
    # only because it is a near-duplicate of a test image; it must not be trained on, and it must not
    # pollute the frozen tier either, so it is excluded from the dataset and reported.
    excluded_for_test_purity: list[ManifestRow] = []
    if train_val_only_sources:
        for split in _SPLITS:
            kept: list[ManifestRow] = []
            for row in split_rows[split]:
                if split == "test" and row.source in train_val_only_sources:
                    excluded_for_test_purity.append(row)
                else:
                    kept.append(row)
            split_rows[split] = kept
        if excluded_for_test_purity:
            warnings.append(
                f"{len(excluded_for_test_purity)} image(s) from a train/val-only source are "
                "near-duplicates of frozen test images. They were excluded entirely: training on "
                "them would leak into test, and keeping them in test would break the single-source "
                "frozen tier. See 'excluded_for_test_purity' in the report."
            )

    balance_results: list[dict] = []
    if balance:
        split_rows, balance_results = _apply_balance(split_rows, balance, seed)
        dropped = sum(item["images_dropped"] for item in balance_results)
        if dropped:
            warnings.append(
                f"Source balancing dropped {dropped} image(s) from "
                f"{sorted(balance['apply_to_splits'])}. The manifest hash differs from an "
                "unbalanced run, so they are not directly comparable."
            )
    if ungrouped:
        detail = ", ".join(
            f"{source}={count}" for source, count in ungrouped_by_source.most_common()
        )
        warnings.append(
            f"{ungrouped} free image(s) have no group_id and no reviewed duplicate group "
            f"({detail}). Random image-level assignment may leak near-duplicates; this split "
            "cannot be claimed leakage-free."
        )
    if duplicate_source is None:
        warnings.append(
            "No duplicate report supplied. Cross-split near-duplicate leakage was not checked."
        )

    if not dry_run:
        existing = [
            output_dir / "images",
            output_dir / "labels",
            output_dir / "data.yaml",
            output_dir / "split_manifest.csv",
        ]
        if any(path.exists() for path in existing) and not overwrite:
            raise FileExistsError(
                f"Output already exists at {output_dir}. Use --overwrite to replace processed data."
            )
        if overwrite:
            shutil.rmtree(output_dir / "images", ignore_errors=True)
            shutil.rmtree(output_dir / "labels", ignore_errors=True)
            (output_dir / "data.yaml").unlink(missing_ok=True)
            (output_dir / "split_manifest.csv").unlink(missing_ok=True)

        for split in _SPLITS:
            (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        manifest_out = output_dir / "split_manifest.csv"
        with manifest_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "split",
                    "image_path",
                    "label_path",
                    "source",
                    "country",
                    "group_id",
                    "duplicate_group",
                    "official_split",
                    "is_negative",
                    "original_image_path",
                ],
            )
            writer.writeheader()
            for split in _SPLITS:
                for row in sorted(split_rows[split], key=lambda item: str(item.image_path)):
                    digest = hashlib.sha1(
                        str(row.image_path).replace("\\", "/").lower().encode("utf-8")
                    ).hexdigest()[:8]
                    filename = f"{row.image_path.stem}_{digest}{row.image_path.suffix.lower()}"
                    label_name = f"{Path(filename).stem}.txt"
                    image_dest = output_dir / "images" / split / filename
                    label_dest = output_dir / "labels" / split / label_name
                    shutil.copy2(row.image_path, image_dest)
                    if row.is_negative:
                        label_dest.write_text("", encoding="utf-8")
                    elif row.label_path is not None:
                        shutil.copy2(row.label_path, label_dest)
                    writer.writerow(
                        {
                            "split": split,
                            "image_path": image_dest.relative_to(output_dir).as_posix(),
                            "label_path": label_dest.relative_to(output_dir).as_posix(),
                            "source": row.source,
                            "country": row.country,
                            "group_id": row.group_id,
                            "duplicate_group": row.duplicate_group,
                            "official_split": row.official_split,
                            "is_negative": str(row.is_negative).lower(),
                            "original_image_path": str(row.image_path),
                        }
                    )

        data_yaml = (
            f"path: '{output_dir.as_posix()}'\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "nc: 1\n"
            "names:\n"
            "  0: pothole\n"
        )
        (output_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")
        manifest_hash = sha256_file(manifest_out)
    else:
        manifest_out = output_dir / "split_manifest.csv"
        manifest_hash = None

    totals = {split: len(split_rows[split]) for split in _SPLITS}
    total = sum(totals.values())
    actual_ratios = {
        split: (round(count / total, 4) if total else 0.0)
        for split, count in totals.items()
    }
    source_counts = {
        split: dict(Counter(row.source for row in split_rows[split])) for split in _SPLITS
    }
    negative_counts = {
        split: sum(1 for row in split_rows[split] if row.is_negative) for split in _SPLITS
    }
    country_counts = {
        split: dict(Counter(row.country or "unknown" for row in split_rows[split]))
        for split in _SPLITS
    }
    group_counts = {
        split: len({row.effective_group for row in split_rows[split]}) for split in _SPLITS
    }

    group_to_splits: dict[str, set[str]] = defaultdict(set)
    for split in _SPLITS:
        for row in split_rows[split]:
            group_to_splits[row.effective_group].add(split)
    cross_split_groups = sum(1 for splits in group_to_splits.values() if len(splits) > 1)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "output_dir": str(output_dir),
        "dry_run": dry_run,
        "seed": seed,
        "requested_ratios": normalized,
        "actual_counts": totals,
        "actual_ratios": actual_ratios,
        "total_images": total,
        "groups_total": len({row.effective_group for row in rows}),
        "group_counts": group_counts,
        "ungrouped_images": ungrouped,
        "ungrouped_by_source": dict(ungrouped_by_source),
        "excluded_for_test_purity": {
            "count": len(excluded_for_test_purity),
            "sources": sorted({row.source for row in excluded_for_test_purity}),
        },
        "fixed_splits": {
            split: {
                "manifest": str(fixed_manifest_paths[split].resolve()),
                "manifest_sha256": sha256_file(fixed_manifest_paths[split]),
                "images": len(frozen[split]),
            }
            for split in frozen
        },
        "excluded_from_fixed_splits": {
            "count": len(excluded_from_fixed_splits),
            "sources": sorted({row.source for row in excluded_from_fixed_splits}),
            "groups": len(
                {row.effective_group for row in excluded_from_fixed_splits}
            ),
            "images": [str(row.image_path) for row in excluded_from_fixed_splits],
        },
        "preserve_partitions": preserve_partitions,
        "train_val_only_sources": sorted(train_val_only_sources or set()),
        "pinned_groups": len(pinned),
        "partition_conflicts": partition_conflicts,
        "balance": {
            "config": balance["path"] if balance else None,
            "caps": balance["caps"] if balance else {},
            "apply_to_splits": balance["apply_to_splits"] if balance else [],
            "results": balance_results,
        },
        "duplicate_report": duplicate_source,
        "duplicate_groups_merged": duplicate_groups_merged,
        "cross_split_group_count": cross_split_groups,
        "negative_counts": negative_counts,
        "source_counts": source_counts,
        "country_counts": country_counts,
        "warnings": warnings,
        "split_manifest": str(manifest_out) if not dry_run else None,
        "split_manifest_sha256": manifest_hash,
        "data_yaml": str(output_dir / "data.yaml") if not dry_run else None,
    }

    write_json(audit_dir / "split_report.json", report)
    if balance:
        write_json(
            audit_dir / "balance_report.json",
            {
                "generated_at": report["generated_at"],
                "config": balance["path"],
                "caps": balance["caps"],
                "apply_to_splits": balance["apply_to_splits"],
                "results": balance_results,
            },
        )
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--duplicate-report", type=Path)
    parser.add_argument(
        "--balance-config",
        type=Path,
        help="Optional JSON with per-source group-level caps. Off by default.",
    )
    parser.add_argument(
        "--preserve-partitions",
        action="store_true",
        help="Pin groups to their 'official_split' manifest value (e.g. HRP4K train/val/test).",
    )
    parser.add_argument(
        "--train-val-only-source",
        action="append",
        default=[],
        metavar="SOURCE",
        help="Keep every group whose images all come from SOURCE out of the test split. "
        "Repeat for multiple sources. Pinned official partitions still win.",
    )
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument(
        "--fixed-test-manifest",
        type=Path,
        help="Previous split_manifest.csv (or image list) whose 'test' rows must stay in test "
        "byte-for-byte. New sources can then only enter train/val.",
    )
    parser.add_argument(
        "--fixed-val-manifest",
        type=Path,
        help="Same as --fixed-test-manifest but for 'val'. Use it when a new run must be "
        "compared against the previous validation score.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = create_split(
        manifest_path=args.manifest,
        output_dir=args.output,
        seed=args.seed,
        ratios={
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        duplicate_report=args.duplicate_report,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        audit_dir=args.audit_dir,
        balance_config=args.balance_config,
        preserve_partitions=args.preserve_partitions,
        train_val_only_sources=set(args.train_val_only_source),
        fixed_test_manifest=args.fixed_test_manifest,
        fixed_val_manifest=args.fixed_val_manifest,
    )
    print(
        json.dumps(
            {
                "counts": report["actual_counts"],
                "ratios": report["actual_ratios"],
                "groups": report["groups_total"],
                "fixed_splits": report["fixed_splits"],
                "warnings": report["warnings"],
            },
            indent=2,
        )
    )
    print("Split report written to the audit directory.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
