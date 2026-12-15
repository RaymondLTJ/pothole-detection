"""Tests for turning raw source folders into one auditable manifest."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from build_staging_manifest import build_manifest


def _image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not-decoded")


def _label(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _hrp4k(root: Path, split: str, positives: int, negatives: int) -> None:
    for index in range(positives):
        image = root / split / "images" / f"p_{split}_{index}.jpg"
        _image(image)
        _label(root / split / "labels" / f"p_{split}_{index}.txt", "0 0.5 0.5 0.2 0.2\n")
    for index in range(negatives):
        image = root / split / "images" / f"n_{split}_{index}.jpg"
        _image(image)
        _label(root / split / "labels" / f"n_{split}_{index}.txt", "")


def _smartathon(root: Path, split: str, positives: int, empties: int) -> None:
    for index in range(positives):
        _image(root / split / "images" / f"s_{split}_{index}.jpg")
        _label(root / split / "labels" / f"s_{split}_{index}.txt", "0 0.4 0.4 0.1 0.1\n")
    for index in range(empties):
        _image(root / split / "images" / f"e_{split}_{index}.jpg")
        _label(root / split / "labels" / f"e_{split}_{index}.txt", "")


def test_manifest_records_hrp4k_splits_and_negatives(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _hrp4k(raw / "hrp4k", "train", positives=3, negatives=2)
    _hrp4k(raw / "hrp4k", "test", positives=1, negatives=1)
    output = tmp_path / "staging" / "manifest.csv"

    report = build_manifest(
        raw_root=raw,
        output=output,
        report_path=tmp_path / "audit" / "manifest_report.json",
        expected_hrp4k_negatives=3,
    )

    assert report["rows"] == 7
    assert report["by_source"] == {"hrp4k": 7}
    assert report["by_official_split"] == {"train": 5, "test": 2}
    assert report["negatives_total"] == 3

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["official_split"] for row in rows} == {"train", "test"}
    assert sum(1 for row in rows if row["is_negative"] == "true") == 3

    negatives_dir = tmp_path / "staging" / "negatives"
    assert (negatives_dir / "train.txt").is_file()
    assert (negatives_dir / "test.txt").is_file()
    assert not (raw / "hrp4k" / "train" / "negatives.txt").exists()


def test_manifest_fails_on_unexpected_negative_count(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _hrp4k(raw / "hrp4k", "train", positives=2, negatives=1)

    with pytest.raises(ValueError, match="expected exactly 5"):
        build_manifest(
            raw_root=raw,
            output=tmp_path / "staging" / "manifest.csv",
            expected_hrp4k_negatives=5,
        )


def test_manifest_drops_smartathon_empty_labels(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _smartathon(raw / "smartathon", "train", positives=4, empties=2)

    report = build_manifest(
        raw_root=raw,
        output=tmp_path / "staging" / "manifest.csv",
        expected_hrp4k_negatives=0,
    )

    assert report["by_source"] == {"smartathon": 4}
    assert report["by_official_split"] == {"unassigned": 4}
    assert report["negatives_total"] == 0
    assert any("dropped 2 image(s) with empty label files" in w for w in report["warnings"])


def test_manifest_can_exclude_hrp4k_official_test(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _hrp4k(raw / "hrp4k", "train", positives=2, negatives=1)
    _hrp4k(raw / "hrp4k", "test", positives=1, negatives=1)
    output = tmp_path / "staging" / "manifest_v2.csv"

    report = build_manifest(
        raw_root=raw,
        output=output,
        expected_hrp4k_negatives=2,
        hrp4k_splits={"train", "val"},
    )

    assert report["rows"] == 3
    assert report["by_official_split"] == {"train": 3}
    assert report["negatives_total"] == 1
    assert report["sources"]["hrp4k"]["included_splits"] == ["train", "val"]
    assert report["sources"]["hrp4k"]["excluded_splits"] == ["test"]
    assert report["sources"]["hrp4k"]["rows_excluded_by_split"] == {"test": 2}
    assert any("excluded by --hrp4k-splits" in w for w in report["warnings"])

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["official_split"] for row in rows} == {"train"}
    assert all(row["source"] == "hrp4k" for row in rows)


def test_manifest_uses_normalized_smartathon_labels(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _smartathon(raw / "smartathon", "train", positives=2, empties=0)
    normalized = tmp_path / "normalized"
    for index in range(2):
        _label(normalized / "train" / f"s_train_{index}.txt", "0 0.1 0.1 0.05 0.05\n")

    report = build_manifest(
        raw_root=raw,
        output=tmp_path / "staging" / "manifest.csv",
        report_path=tmp_path / "audit" / "report.json",
        expected_hrp4k_negatives=0,
        smartathon_labels=normalized,
    )

    with (tmp_path / "staging" / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert all("normalized" in Path(row["label_path"]).as_posix() for row in rows)
    assert report["rows"] == 2
    assert json.loads((tmp_path / "audit" / "report.json").read_text(encoding="utf-8"))["rows"] == 2
