"""Tests for segment-polygon to bounding-box normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from normalize_annotations import (
    NormalizationError,
    normalize_dataset,
    normalize_file,
    polygon_to_bbox,
)


def _write(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _report() -> dict:
    return {
        "lines_total": 0,
        "boxes_kept": 0,
        "polygons_converted": 0,
        "files_with_polygons": 0,
        "polygon_examples": [],
    }


def test_polygon_converts_to_tight_box() -> None:
    # A square-ish closed loop from (0.2,0.2) to (0.6,0.5).
    tokens = "0 0.2 0.2 0.6 0.2 0.6 0.5 0.2 0.5 0.2 0.2".split()
    line = polygon_to_bbox(tokens, Path("a.txt"), 1)
    values = [float(value) for value in line.split()]
    assert values[0] == 0
    assert values[1] == pytest.approx(0.4)  # cx
    assert values[2] == pytest.approx(0.35)  # cy
    assert values[3] == pytest.approx(0.4)  # w
    assert values[4] == pytest.approx(0.3)  # h


def test_polygon_is_clamped_to_image_bounds() -> None:
    tokens = "0 -0.1 -0.1 1.1 -0.1 1.1 1.1 -0.1 1.1".split()
    values = [float(value) for value in polygon_to_bbox(tokens, Path("a.txt"), 1).split()]
    assert values[1:] == pytest.approx([0.5, 0.5, 1.0, 1.0])


def test_even_token_count_raises() -> None:
    with pytest.raises(NormalizationError):
        polygon_to_bbox("0 0.1 0.1 0.2 0.2 0.3".split(), Path("a.txt"), 4)


def test_zero_extent_polygon_raises() -> None:
    with pytest.raises(NormalizationError):
        polygon_to_bbox("0 0.3 0.3 0.3 0.3 0.3 0.3".split(), Path("a.txt"), 2)


def test_box_lines_are_kept_verbatim(tmp_path: Path) -> None:
    source = _write(tmp_path / "a.txt", ["0 0.5 0.5 0.2 0.2", "0 0.1 0.1 0.05 0.05"])
    destination = tmp_path / "out" / "a.txt"
    report = _report()
    normalize_file(source, destination, {0}, report)
    assert destination.read_text(encoding="utf-8").splitlines() == [
        "0 0.5 0.5 0.2 0.2",
        "0 0.1 0.1 0.05 0.05",
    ]
    assert report["boxes_kept"] == 2
    assert report["polygons_converted"] == 0


def test_disallowed_class_raises(tmp_path: Path) -> None:
    source = _write(tmp_path / "a.txt", ["1 0.5 0.5 0.2 0.2"])
    with pytest.raises(NormalizationError):
        normalize_file(source, tmp_path / "out" / "a.txt", {0}, _report())


def test_normalize_dataset_mirrors_splits_and_reports(tmp_path: Path) -> None:
    root = tmp_path / "smartathon"
    _write(root / "train" / "labels" / "a.txt", ["0 0.2 0.2 0.6 0.2 0.6 0.5 0.2 0.5 0.2 0.2"])
    _write(root / "test" / "labels" / "b.txt", ["0 0.5 0.5 0.2 0.2"])
    _write(root / "train" / "labels" / "empty.txt", [])

    output = tmp_path / "normalized"
    report_path = tmp_path / "report.json"
    report = normalize_dataset(root, output, report_path=report_path)

    assert report["status"] == "ok"
    assert report["files_total"] == 3
    assert report["files_with_polygons"] == 1
    assert report["polygons_converted"] == 1
    assert report["boxes_kept"] == 1
    assert report["empty_label_files"] == 1
    assert (output / "train" / "a.txt").is_file()
    assert (output / "test" / "b.txt").is_file()
    assert (output / "train" / "empty.txt").read_text(encoding="utf-8") == ""
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "ok"


def test_normalize_dataset_fails_on_bad_line(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _write(root / "train" / "labels" / "a.txt", ["malformed"])
    with pytest.raises(NormalizationError):
        normalize_dataset(root, tmp_path / "out", report_path=tmp_path / "report.json")
