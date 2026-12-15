"""Find exact and near-duplicate images for review (never deletes)."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from common import (
    dhash,
    hamming_distance,
    image_dimensions,
    iter_images,
    sha256_file,
    write_json,
)


class _UnionFind:
    def __init__(self, count: int) -> None:
        self.parent = list(range(count))
        self.rank = [0] * count

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _near_pairs(hashes: list[int], threshold: int) -> list[tuple[int, int]]:
    if threshold <= 0:
        buckets: dict[int, list[int]] = defaultdict(list)
        for index, value in enumerate(hashes):
            buckets[value].append(index)
        return [
            (left, right)
            for indexes in buckets.values()
            for position, left in enumerate(indexes)
            for right in indexes[position + 1 :]
        ]

    band_count = min(64, threshold + 1)
    band_bits = max(1, 64 // band_count)
    mask = (1 << band_bits) - 1
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    pairs: set[tuple[int, int]] = set()

    for index, value in enumerate(hashes):
        for band in range(band_count):
            key = (band, (value >> (band * band_bits)) & mask)
            for candidate in buckets[key]:
                if hamming_distance(value, hashes[candidate]) <= threshold:
                    pairs.add((min(index, candidate), max(index, candidate)))
            buckets[key].append(index)
    return sorted(pairs)


def _split_chained(
    component: list[int],
    hashes: list[int],
    threshold: int,
    sha: list[str] | None = None,
) -> list[list[int]]:
    """Split a transitively-chained component into complete-linkage clusters.

    Union-find merges A~B and B~C into {A, B, C} even when A and C are far apart. On real
    road-scene datasets this chains unrelated images into one giant group (observed: 1,311
    images with a max pairwise Hamming distance of 42/64). Treating such a group as one
    indivisible split unit would be catastrophic.

    This greedy pass keeps the invariant that every pair inside a cluster is within
    ``threshold``. Order is the scan order, so the result is deterministic.

    When ``sha`` is provided, byte-identical images are fused into one atom first and are never
    separated: an exact duplicate is a certain duplicate, so it must not be split just because a
    greedy pass happened to fill its cluster with a farther image.
    """
    if sha is not None:
        by_sha: dict[str, list[int]] = defaultdict(list)
        for index in component:
            by_sha[sha[index]].append(index)
        atoms = [sorted(group) for group in by_sha.values()]
    else:
        atoms = [[index] for index in component]
    atoms.sort(key=lambda atom: atom[0])

    clusters: list[list[int]] = []
    for atom in atoms:
        value = hashes[atom[0]]
        for cluster in clusters:
            if all(hamming_distance(value, hashes[other]) <= threshold for other in cluster):
                cluster.extend(atom)
                break
        else:
            clusters.append(list(atom))
    return [sorted(cluster) for cluster in clusters]


def _make_group(members: list[dict]) -> dict:
    distances = [
        hamming_distance(int(members[left]["dhash"], 16), int(members[right]["dhash"], 16))
        for left in range(len(members))
        for right in range(left + 1, len(members))
    ]
    same_sha = len({member["sha256"] for member in members}) == 1
    keep = max(
        members,
        key=lambda member: (
            member["width"] * member["height"],
            member["size_bytes"],
            -member["index"],
        ),
    )
    return {
        "group_id": "",
        "exact": same_sha,
        "max_hamming_distance": max(distances) if distances else 0,
        "suggested_keep": keep["path"],
        "members": members,
    }


def deduplicate_dataset(
    images_root: Path,
    output: Path,
    source: str = "dataset",
    near_threshold: int = 6,
    skip_exact: bool = False,
    skip_near: bool = False,
) -> dict:
    images_root = images_root.resolve()
    if not 0 <= near_threshold <= 16:
        raise ValueError("near_threshold must be between 0 and 16")

    images = iter_images(images_root)
    records: list[dict] = []
    corrupted: list[str] = []
    hashes: list[int] = []
    hash_indexes: list[int] = []

    sha_groups: dict[str, list[int]] = defaultdict(list)
    for index, image_path in enumerate(images):
        try:
            digest = sha256_file(image_path)
            dimensions = image_dimensions(image_path)
            phash = dhash(image_path)
            size_bytes = image_path.stat().st_size
        except OSError as exc:
            corrupted.append(f"{image_path}: {exc}")
            continue
        if dimensions is None or phash is None:
            corrupted.append(str(image_path))
            continue
        record = {
            "index": index,
            "path": str(image_path),
            "relative_path": image_path.relative_to(images_root).as_posix(),
            "sha256": digest,
            "dhash": f"{phash:016x}",
            "width": dimensions[0],
            "height": dimensions[1],
            "size_bytes": size_bytes,
        }
        records.append(record)
        sha_groups[digest].append(len(records) - 1)
        hashes.append(phash)
        hash_indexes.append(len(records) - 1)

    exact_group_list = [
        {
            "sha256": digest,
            "members": [records[index] for index in indexes],
        }
        for digest, indexes in sha_groups.items()
        if len(indexes) > 1
    ]

    union = _UnionFind(len(records))
    exact_pairs: set[tuple[int, int]] = set()
    if not skip_exact:
        for indexes in sha_groups.values():
            for position, left in enumerate(indexes):
                for right in indexes[position + 1 :]:
                    exact_pairs.add((min(left, right), max(left, right)))
                    union.union(left, right)

    if not skip_near:
        for left_hash_index, right_hash_index in _near_pairs(hashes, near_threshold):
            left = hash_indexes[left_hash_index]
            right = hash_indexes[right_hash_index]
            union.union(left, right)

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        components[union.find(index)].append(index)

    clusters: list[list[int]] = []
    chained_components_split = 0
    for component in components.values():
        if len(component) < 2:
            continue
        if skip_near or near_threshold <= 0:
            clusters.append(sorted(component))
            continue
        pieces = _split_chained(
            component,
            hashes,
            near_threshold,
            sha=[record["sha256"] for record in records],
        )
        if len(pieces) > 1:
            chained_components_split += 1
        clusters.extend(piece for piece in pieces if len(piece) >= 2)

    groups: list[dict] = []
    for component in clusters:
        groups.append(_make_group([records[index] for index in sorted(component)]))

    groups.sort(key=lambda group: min(member["path"] for member in group["members"]))
    for position, group in enumerate(groups, start=1):
        group["group_id"] = f"dup_{position:04d}"

    near_groups = [group for group in groups if not group["exact"]]

    report = {
        "source": source,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "images_root": str(images_root),
        "near_threshold": near_threshold,
        "skip_exact": skip_exact,
        "skip_near": skip_near,
        "clustering": "complete-linkage",
        "summary": {
            "images_scanned": len(images),
            "readable_images": len(records),
            "corrupted_images": len(corrupted),
            "exact_duplicate_groups": len(exact_group_list),
            "exact_duplicate_images": sum(len(group["members"]) for group in exact_group_list),
            "near_duplicate_groups": len(near_groups),
            "duplicate_groups": len(groups),
            "images_in_duplicate_groups": sum(len(group["members"]) for group in groups),
            "chained_components_split": chained_components_split,
            "largest_group": max((len(group["members"]) for group in groups), default=0),
            "max_hamming_in_any_group": max(
                (group["max_hamming_distance"] for group in groups), default=0
            ),
            "review_required": len(groups) > 0,
        },
        "notes": [
            "This report is for review only. No images were deleted.",
            "Use group-aware splitting and merge these groups so duplicates do not cross splits.",
            "Near-duplicate detection uses a 64-bit difference hash; verify groups visually.",
            "Clusters are complete-linkage: every pair inside a group is within near_threshold.",
        ],
        "groups": groups,
        "exact_duplicate_groups": exact_group_list,
        "near_duplicate_groups": near_groups,
        "corrupted_images": corrupted,
    }

    write_json(output, report)
    return report


def recluster_report(input_report: Path, output: Path) -> dict:
    """Re-apply complete-linkage clustering to an existing scan report.

    The expensive part of a duplicate scan is hashing every image. Once that has run, the recorded
    hashes are enough to re-cluster, so this avoids rescaling tens of thousands of high-resolution
    images when only the clustering rule changed. It is exactly equivalent to running
    ``deduplicate_dataset`` again on the same inputs: the union-find components are deterministic
    and complete-linkage is applied per component either way.
    """
    report = json.loads(input_report.read_text(encoding="utf-8-sig"))
    threshold = int(report.get("near_threshold") or 0)
    original_groups = report.get("groups") or []

    groups: list[dict] = []
    chained_components_split = 0
    for group in original_groups:
        members = group.get("members") or []
        if len(members) < 2:
            continue
        if threshold <= 0:
            groups.append(_make_group(members))
            continue
        hashes = [int(member["dhash"], 16) for member in members]
        pieces = _split_chained(
            list(range(len(members))),
            hashes,
            threshold,
            sha=[member["sha256"] for member in members],
        )
        if len(pieces) > 1:
            chained_components_split += 1
        for piece in pieces:
            if len(piece) >= 2:
                groups.append(_make_group([members[index] for index in piece]))

    groups.sort(key=lambda group: min(member["path"] for member in group["members"]))
    for position, group in enumerate(groups, start=1):
        group["group_id"] = f"dup_{position:04d}"

    exact_groups = [group for group in groups if group["exact"]]
    near_groups = [group for group in groups if not group["exact"]]

    result = {
        **{key: value for key, value in report.items() if key not in {"groups", "summary"}},
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reclustered_from": str(input_report.resolve()),
        "clustering": "complete-linkage",
        "summary": {
            **(report.get("summary") or {}),
            "exact_duplicate_groups": len(exact_groups),
            "exact_duplicate_images": sum(len(group["members"]) for group in exact_groups),
            "near_duplicate_groups": len(near_groups),
            "duplicate_groups": len(groups),
            "images_in_duplicate_groups": sum(len(group["members"]) for group in groups),
            "chained_components_split": chained_components_split,
            "largest_group": max((len(group["members"]) for group in groups), default=0),
            "max_hamming_in_any_group": max(
                (group["max_hamming_distance"] for group in groups), default=0
            ),
            "review_required": len(groups) > 0,
        },
        "groups": groups,
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_groups": near_groups,
    }

    write_json(output, result)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", default="dataset")
    parser.add_argument(
        "--near-threshold",
        type=int,
        default=6,
        help="Maximum Hamming distance for near duplicates (0-16, default 6)",
    )
    parser.add_argument("--skip-exact", action="store_true")
    parser.add_argument("--skip-near", action="store_true")
    parser.add_argument(
        "--recluster-from",
        type=Path,
        help="Skip hashing; re-cluster an existing report and write to --output. "
        "Used after the clustering rule changes so images are not rescanned.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.recluster_from is not None:
        report = recluster_report(args.recluster_from, args.output)
    else:
        if args.images is None:
            raise SystemExit("--images is required unless --recluster-from is given.")
        report = deduplicate_dataset(
            images_root=args.images,
            output=args.output,
            source=args.source,
            near_threshold=args.near_threshold,
            skip_exact=args.skip_exact,
            skip_near=args.skip_near,
        )
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
