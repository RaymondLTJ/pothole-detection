"""Tests for duplicate detection and group-aware splitting."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from common import dhash, hamming_distance
from create_dataset_split import create_split
from deduplicate_dataset import _split_chained, deduplicate_dataset, recluster_report


def _make_pattern(path: Path, size=(80, 80), shift: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color=(200, 200, 200))
    draw = ImageDraw.Draw(image)
    draw.rectangle([10 + shift, 10, 50 + shift, 50], fill=(20, 20, 20))
    draw.ellipse([25 + shift, 25, 70 + shift, 70], fill=(90, 90, 90))
    draw.line([0, 60 + shift, size[0], 60 + shift], fill=(10, 10, 10), width=3)
    image.save(path, quality=95)


def _brighten(source: Path, destination: Path) -> None:
    with Image.open(source) as image:
        brightened = image.point(lambda value: min(255, value + 8))
        brightened.save(destination, quality=95)


def test_exact_and_near_duplicates_found_without_deletion(tmp_path: Path) -> None:
    images = tmp_path / "images"
    base = images / "base.jpg"
    _make_pattern(base)
    shutil.copy2(base, images / "base_copy.jpg")
    _brighten(base, images / "base_near.jpg")
    _make_pattern(images / "unique.jpg", shift=8)

    assert hamming_distance(dhash(base), dhash(images / "base_near.jpg")) <= 6

    report = deduplicate_dataset(
        images_root=images,
        output=tmp_path / "audit" / "duplicates.json",
        near_threshold=6,
    )

    assert report["summary"]["exact_duplicate_groups"] == 1
    assert report["summary"]["duplicate_groups"] >= 1
    all_members = {
        member["path"] for group in report["groups"] for member in group["members"]
    }
    assert str(base.resolve()) in all_members
    assert str((images / "base_near.jpg").resolve()) in all_members
    assert len(list(images.glob("*.jpg"))) == 4
    assert (tmp_path / "audit" / "duplicates.json").is_file()


def test_chained_component_is_split_into_strict_clusters() -> None:
    # a~b and a~c at <=4 bits, but b and c are 8 bits apart (a classic union-find chain).
    a, b, c = 0b0000, 0b1111, 0b11110000
    assert hamming_distance(a, b) == 4
    assert hamming_distance(a, c) == 4
    assert hamming_distance(b, c) == 8

    clusters = _split_chained([0, 1, 2], [a, b, c], threshold=4)

    assert sorted(sorted(cluster) for cluster in clusters) == [[0, 1], [2]]
    for cluster in clusters:
        for left in cluster:
            for right in cluster:
                assert hamming_distance([a, b, c][left], [a, b, c][right]) <= 4


def _make_dataset(tmp_path: Path, count: int = 20) -> tuple[Path, dict[str, str]]:
    images = tmp_path / "raw" / "images"
    labels = tmp_path / "raw" / "labels"
    rows: list[str] = ["image_path,label_path,source,country,group_id,is_negative"]
    paths: dict[str, str] = {}
    for index in range(count):
        image = images / f"img{index:02d}.jpg"
        label = labels / f"img{index:02d}.txt"
        _make_pattern(image, shift=index % 3)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
        group = f"seq_{index // 2:02d}"
        rows.append(
            f"{image},{label},hrp4k,Testland,{group},false"
        )
        paths[f"img{index:02d}"] = str(image.resolve())
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return manifest, paths


def test_group_aware_split_writes_dataset_and_manifest(tmp_path: Path) -> None:
    manifest, paths = _make_dataset(tmp_path)
    duplicate_report = tmp_path / "duplicates.json"
    duplicate_report.write_text(
        json.dumps(
            {
                "groups": [
                    {
                        "group_id": "dup_0001",
                        "members": [{"path": paths["img00"]}, {"path": paths["img02"]}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "processed"
    report = create_split(
        manifest_path=manifest,
        output_dir=output,
        seed=42,
        duplicate_report=duplicate_report,
        audit_dir=tmp_path / "audit",
    )

    assert sum(report["actual_counts"].values()) == 20
    assert report["actual_counts"]["train"] > 0
    assert report["actual_counts"]["val"] > 0
    assert report["actual_counts"]["test"] > 0
    assert report["cross_split_group_count"] == 0
    assert report["seed"] == 42

    image_files = list((output / "images").rglob("*.jpg"))
    label_files = list((output / "labels").rglob("*.txt"))
    assert len(image_files) == 20
    assert len(label_files) == 20
    assert (output / "data.yaml").is_file()
    assert (output / "split_manifest.csv").is_file()
    yaml_text = (output / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 1" in yaml_text
    assert "0: pothole" in yaml_text

    with (output / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    assert {row["country"] for row in rows} == {"Testland"}

    group_splits: dict[str, set[str]] = {}
    for row in rows:
        key = row["duplicate_group"] or row["group_id"]
        group_splits.setdefault(key, set()).add(row["split"])
    assert all(len(splits) == 1 for splits in group_splits.values())

    duplicate_group = [row for row in rows if row["duplicate_group"] == "dup::dup_0001"]
    assert len(duplicate_group) == 2
    assert len({row["split"] for row in duplicate_group}) == 1

    audit_report = json.loads(
        (tmp_path / "audit" / "split_report.json").read_text(encoding="utf-8")
    )
    assert audit_report["cross_split_group_count"] == 0

    # Reproducible for the same seed and manifest.
    second = tmp_path / "processed_second"
    create_split(
        manifest_path=manifest,
        output_dir=second,
        seed=42,
        duplicate_report=duplicate_report,
        audit_dir=tmp_path / "audit2",
    )
    first_rows = (output / "split_manifest.csv").read_text(encoding="utf-8")
    second_rows = (second / "split_manifest.csv").read_text(encoding="utf-8")
    assert first_rows == second_rows


def test_split_refuses_missing_positive_label(tmp_path: Path) -> None:
    image = tmp_path / "img.jpg"
    _make_pattern(image)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image_path,label_path,source,group_id,is_negative\n"
        f"{image},{tmp_path / 'missing.txt'},test,seq_01,false\n",
        encoding="utf-8",
    )
    try:
        create_split(manifest, tmp_path / "out", seed=1)
    except ValueError as exc:
        assert "no readable label" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected manifest validation failure")


def _write_manifest(
    tmp_path: Path, rows: list[dict[str, str]], name: str = "manifest.csv"
) -> Path:
    columns = [
        "image_path",
        "label_path",
        "source",
        "country",
        "group_id",
        "official_split",
        "is_negative",
    ]
    lines = [",".join(columns)]
    for row in rows:
        lines.append(",".join(row[column] for column in columns))
    manifest = tmp_path / name
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _row(tmp_path: Path, index: int, **overrides: str) -> dict[str, str]:
    image = tmp_path / "raw" / "images" / f"img{index:03d}.jpg"
    label = tmp_path / "raw" / "labels" / f"img{index:03d}.txt"
    _make_pattern(image, shift=index % 4)
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
    row = {
        "image_path": str(image.resolve()),
        "label_path": str(label.resolve()),
        "source": "hrp4k",
        "country": "China",
        "group_id": f"seq_{index:02d}",
        "official_split": "",
        "is_negative": "false",
    }
    row.update(overrides)
    return row


def test_preserve_partitions_pins_official_splits(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    index = 0
    for split in ("train", "val", "test"):
        for offset in range(2):
            rows.append(
                _row(
                    tmp_path,
                    index,
                    group_id=f"hrp_{split}",
                    official_split=split,
                )
            )
            index += 1
    for group in range(3):
        for offset in range(2):
            rows.append(_row(tmp_path, index, group_id=f"free_{group}"))
            index += 1

    manifest = _write_manifest(tmp_path, rows)
    report = create_split(
        manifest_path=manifest,
        output_dir=tmp_path / "processed",
        seed=42,
        audit_dir=tmp_path / "audit",
        preserve_partitions=True,
    )

    assert report["pinned_groups"] == 3
    assert report["preserve_partitions"] is True
    assert report["actual_counts"]["train"] >= 2

    with (tmp_path / "processed" / "split_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        written = list(csv.DictReader(handle))

    for row in written:
        if row["group_id"] == "hrp_train":
            assert row["split"] == "train"
        if row["group_id"] == "hrp_val":
            assert row["split"] == "val"
        if row["group_id"] == "hrp_test":
            assert row["split"] == "test"


def test_train_val_only_source_never_enters_test(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    index = 0
    for split in ("train", "val", "test"):
        for offset in range(3):
            rows.append(
                _row(tmp_path, index, group_id=f"hrp_{split}", official_split=split)
            )
            index += 1
    for group in range(10):
        for offset in range(2):
            rows.append(
                _row(
                    tmp_path,
                    index,
                    source="smartathon",
                    group_id=f"smart_{group:02d}",
                    country="",
                )
            )
            index += 1

    manifest = _write_manifest(tmp_path, rows)
    report = create_split(
        manifest_path=manifest,
        output_dir=tmp_path / "processed",
        seed=42,
        audit_dir=tmp_path / "audit",
        preserve_partitions=True,
        train_val_only_sources={"smartathon"},
    )

    assert report["train_val_only_sources"] == ["smartathon"]
    assert report["source_counts"]["test"] == {"hrp4k": 3}

    with (tmp_path / "processed" / "split_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        written = list(csv.DictReader(handle))
    assert {row["split"] for row in written if row["source"] == "smartathon"} <= {
        "train",
        "val",
    }
    assert report["cross_split_group_count"] == 0


def test_conflicting_partitions_pin_to_strictest_split(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    rows.append(_row(tmp_path, 0, group_id="leaky", official_split="train"))
    rows.append(_row(tmp_path, 1, group_id="leaky", official_split="test"))
    rows.append(_row(tmp_path, 2, group_id="soft", official_split="train"))
    rows.append(_row(tmp_path, 3, group_id="soft", official_split="val"))
    index = 4
    for group in range(6):
        for offset in range(2):
            rows.append(_row(tmp_path, index, group_id=f"free_{group}"))
            index += 1

    manifest = _write_manifest(tmp_path, rows)
    report = create_split(
        manifest_path=manifest,
        output_dir=tmp_path / "processed",
        seed=42,
        audit_dir=tmp_path / "audit",
        preserve_partitions=True,
    )

    assert any("pinned to 'test'" in warning for warning in report["partition_conflicts"])
    assert any("pinned to 'val'" in warning for warning in report["partition_conflicts"])

    with (tmp_path / "processed" / "split_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        written = list(csv.DictReader(handle))
    assert {row["split"] for row in written if row["group_id"] == "leaky"} == {"test"}
    assert {row["split"] for row in written if row["group_id"] == "soft"} == {"val"}
    # Training must never contain an image from an official val/test partition.
    train_rows = [row for row in written if row["split"] == "train"]
    assert all(row["official_split"] in ("", "train") for row in train_rows)


def test_exact_duplicates_never_split_by_complete_linkage() -> None:
    # a and b are byte-identical; c is within the threshold of b but far from a's cluster mate.
    a = 0b0000
    c = 0b0000000000000001  # 1 bit from a
    far = 0b1111111100000000  # 8 bits from a
    hashes = [a, a, c, far]
    sha = ["same", "same", "other", "far"]

    clusters = _split_chained([0, 1, 2, 3], hashes, threshold=2, sha=sha)

    exact_pair = [cluster for cluster in clusters if 0 in cluster]
    assert exact_pair and sorted(exact_pair[0])[:2] == [0, 1]


def test_recluster_report_splits_chained_groups(tmp_path: Path) -> None:
    hashes = [0b0000, 0b1111, 0b11110000]
    members = [
        {
            "index": index,
            "path": f"img{index}.jpg",
            "relative_path": f"img{index}.jpg",
            "sha256": f"sha{index}",
            "dhash": f"{value:016x}",
            "width": 10,
            "height": 10,
            "size_bytes": 1,
        }
        for index, value in enumerate(hashes)
    ]
    source = tmp_path / "scan.json"
    source.write_text(
        json.dumps(
            {
                "source": "test",
                "images_root": str(tmp_path),
                "near_threshold": 4,
                "skip_exact": False,
                "skip_near": False,
                "summary": {"images_scanned": 3, "readable_images": 3, "corrupted_images": 0},
                "groups": [
                    {
                        "group_id": "dup_0001",
                        "exact": False,
                        "max_hamming_distance": 8,
                        "suggested_keep": "img1.jpg",
                        "members": members,
                    }
                ],
                "exact_duplicate_groups": [],
                "near_duplicate_groups": [],
                "corrupted_images": [],
            }
        ),
        encoding="utf-8",
    )

    result = recluster_report(source, tmp_path / "reclustered.json")

    assert result["clustering"] == "complete-linkage"
    assert result["summary"]["duplicate_groups"] == 1
    assert result["summary"]["largest_group"] == 2
    assert result["summary"]["max_hamming_in_any_group"] <= 4
    assert result["summary"]["chained_components_split"] == 1


def test_balance_caps_drop_whole_groups(tmp_path: Path) -> None:
    rows = [
        _row(
            tmp_path,
            index,
            source="smartathon",
            group_id=f"grp_{index // 3:02d}",
            official_split="train",
        )
        for index in range(30)
    ]
    manifest = _write_manifest(tmp_path, rows)

    balance_config = tmp_path / "balance.json"
    balance_config.write_text(
        json.dumps(
            {
                "enabled": True,
                "apply_to_splits": ["train"],
                "caps": {"smartathon": 12},
            }
        ),
        encoding="utf-8",
    )

    report = create_split(
        manifest_path=manifest,
        output_dir=tmp_path / "processed",
        seed=42,
        audit_dir=tmp_path / "audit",
        preserve_partitions=True,
        balance_config=balance_config,
    )

    assert report["actual_counts"]["train"] == 12
    assert report["balance"]["caps"] == {"smartathon": 12}
    result = report["balance"]["results"][0]
    assert result["images_dropped"] == 18
    assert result["groups_kept"] == 4
    assert result["groups_dropped"] == 6

    with (tmp_path / "processed" / "split_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        written = list(csv.DictReader(handle))
    kept_groups: dict[str, int] = {}
    for row in written:
        kept_groups[row["group_id"]] = kept_groups.get(row["group_id"], 0) + 1
    assert all(count == 3 for count in kept_groups.values())

    balance_report = json.loads(
        (tmp_path / "audit" / "balance_report.json").read_text(encoding="utf-8")
    )
    assert balance_report["caps"] == {"smartathon": 12}
    assert any("Source balancing dropped" in warning for warning in report["warnings"])


def _identities(output: Path, split: str) -> set[str]:
    with (output / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        str(Path(row["original_image_path"]).resolve()).replace("\\", "/").lower()
        for row in rows
        if row["split"] == split
    }


def _write_fixed_manifest(path: Path, rows: list[Path], split: str = "test") -> Path:
    lines = ["split,image_path,original_image_path"]
    for index, image in enumerate(rows, start=1):
        lines.append(f"{split},images/{split}/copy{index}.jpg,{image.resolve()}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_fixed_test_and_val_manifests_keep_previous_tiers(tmp_path: Path) -> None:
    smart_rows = [
        _row(tmp_path, index, source="smartathon", group_id=f"smart_{index // 3:02d}")
        for index in range(30)
    ]
    first_manifest = _write_manifest(tmp_path, smart_rows, name="v1.csv")
    first = create_split(
        manifest_path=first_manifest,
        output_dir=tmp_path / "v1",
        seed=42,
        audit_dir=tmp_path / "audit_v1",
    )

    hrp_rows = [
        _row(tmp_path, 100 + index, source="hrp4k", group_id=f"hrp_{index // 2:02d}")
        for index in range(20)
    ]
    second_manifest = _write_manifest(tmp_path, smart_rows + hrp_rows, name="v2.csv")
    second = create_split(
        manifest_path=second_manifest,
        output_dir=tmp_path / "v2",
        seed=42,
        audit_dir=tmp_path / "audit_v2",
        train_val_only_sources={"hrp4k"},
        fixed_test_manifest=tmp_path / "v1" / "split_manifest.csv",
        fixed_val_manifest=tmp_path / "v1" / "split_manifest.csv",
    )

    assert second["actual_counts"]["test"] == first["actual_counts"]["test"]
    assert second["actual_counts"]["val"] == first["actual_counts"]["val"]
    assert _identities(tmp_path / "v2", "test") == _identities(tmp_path / "v1", "test")
    assert _identities(tmp_path / "v2", "val") == _identities(tmp_path / "v1", "val")
    assert second["source_counts"]["test"] == {"smartathon": first["actual_counts"]["test"]}
    assert second["source_counts"]["train"]["hrp4k"] == 20
    assert second["cross_split_group_count"] == 0
    assert second["fixed_splits"]["test"]["images"] == first["actual_counts"]["test"]
    assert second["fixed_splits"]["val"]["images"] == first["actual_counts"]["val"]
    assert "test" not in second["balance"]["apply_to_splits"]


def test_fixed_manifest_refuses_a_missing_frozen_image(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, index, source="smartathon", group_id=f"smart_{index // 3:02d}")
        for index in range(30)
    ]
    first_manifest = _write_manifest(tmp_path, rows, name="v1.csv")
    first = create_split(
        manifest_path=first_manifest,
        output_dir=tmp_path / "v1",
        seed=42,
        audit_dir=tmp_path / "audit_v1",
    )

    with (tmp_path / "v1" / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        frozen = next(row for row in csv.DictReader(handle) if row["split"] == "test")
    removed = Path(frozen["original_image_path"]).resolve()

    kept = [
        row
        for row in rows
        if Path(row["image_path"]).resolve() != removed
    ]
    second_manifest = _write_manifest(tmp_path, kept, name="v2.csv")
    try:
        create_split(
            manifest_path=second_manifest,
            output_dir=tmp_path / "v2",
            seed=42,
            audit_dir=tmp_path / "audit_v2",
            fixed_test_manifest=tmp_path / "v1" / "split_manifest.csv",
        )
    except ValueError as exc:
        assert "absent from the manifest" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected a failure when a frozen test image is missing")
    assert first["actual_counts"]["test"] > 0


def test_fixed_manifest_and_preserve_partitions_are_incompatible(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, index, source="smartathon", group_id=f"smart_{index // 3:02d}")
        for index in range(12)
    ]
    manifest = _write_manifest(tmp_path, rows)
    fixed = _write_fixed_manifest(tmp_path / "fixed.csv", [tmp_path / "raw" / "images" / "img000.jpg"])
    try:
        create_split(
            manifest_path=manifest,
            output_dir=tmp_path / "out",
            seed=42,
            audit_dir=tmp_path / "audit",
            preserve_partitions=True,
            fixed_test_manifest=fixed,
        )
    except ValueError as exc:
        assert "cannot be combined" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected the combination to be rejected")


def test_fixed_split_rejects_an_official_test_partition(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, index, source="smartathon", group_id=f"smart_{index // 3:02d}")
        for index in range(12)
    ]
    rows.append(_row(tmp_path, 50, source="hrp4k", group_id="hrp_50", official_split="test"))
    manifest = _write_manifest(tmp_path, rows)
    fixed = _write_fixed_manifest(
        tmp_path / "fixed.csv", [tmp_path / "raw" / "images" / "img000.jpg"]
    )
    try:
        create_split(
            manifest_path=manifest,
            output_dir=tmp_path / "out",
            seed=42,
            audit_dir=tmp_path / "audit",
            fixed_test_manifest=fixed,
        )
    except ValueError as exc:
        assert "official 'test' partition" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected official test rows to be rejected")


def test_fixed_split_excludes_unfrozen_members_of_a_frozen_group(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, index, source="smartathon", group_id=f"smart_{index // 3:02d}")
        for index in range(30)
    ]
    manifest = _write_manifest(tmp_path, rows)
    report = create_split(
        manifest_path=manifest,
        output_dir=tmp_path / "v1",
        seed=42,
        audit_dir=tmp_path / "audit_v1",
    )
    assert report["cross_split_group_count"] == 0

    frozen_images = [tmp_path / "raw" / "images" / f"img{index:03d}.jpg" for index in range(3)]
    fixed = _write_fixed_manifest(tmp_path / "fixed.csv", frozen_images)

    extra = _row(tmp_path, 200, source="smartathon", group_id="smart_00")
    second_manifest = _write_manifest(tmp_path, rows + [extra], name="v2.csv")
    second = create_split(
        manifest_path=second_manifest,
        output_dir=tmp_path / "v2",
        seed=42,
        audit_dir=tmp_path / "audit_v2",
        fixed_test_manifest=fixed,
    )

    test_identities = _identities(tmp_path / "v2", "test")
    assert test_identities == {
        str(image.resolve()).replace("\\", "/").lower() for image in frozen_images
    }
    assert second["excluded_from_fixed_splits"]["count"] == 1
    assert second["excluded_from_fixed_splits"]["groups"] == 1
    assert second["cross_split_group_count"] == 0
    assert any("frozen tier exact" in warning for warning in second["warnings"])
