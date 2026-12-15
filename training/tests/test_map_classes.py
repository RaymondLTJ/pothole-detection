"""Tests for source class mapping into the single pothole class."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from map_classes import (
    MappingError,
    SourceRule,
    load_config,
    load_source_rule,
    map_dataset,
    map_label_file,
)

NAMES = {0: "pothole", 1: "manhole", 2: "bache", 3: "crack"}


def _rule() -> SourceRule:
    return SourceRule(
        map_classes={"pothole": 0, "bache": 0},
        exclude={"manhole"},
        review={"crack"},
    )


def _write_label(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_maps_configured_classes_to_zero(tmp_path: Path) -> None:
    label = _write_label(
        tmp_path / "a.txt",
        ["0 0.5 0.5 0.2 0.2", "2 0.3 0.3 0.1 0.1"],
    )
    outcome = map_label_file(label, NAMES, _rule())
    assert len(outcome.kept_lines) == 2
    assert all(line.startswith("0 ") for line in outcome.kept_lines)
    assert outcome.kept["pothole"] == 1
    assert outcome.kept["bache"] == 1


def test_excludes_manhole_and_keeps_pothole(tmp_path: Path) -> None:
    label = _write_label(
        tmp_path / "a.txt",
        ["1 0.5 0.5 0.2 0.2", "0 0.2 0.2 0.1 0.1"],
    )
    outcome = map_label_file(label, NAMES, _rule())
    assert outcome.excluded["manhole"] == 1
    assert len(outcome.kept_lines) == 1
    assert outcome.emptied is False


def test_image_with_only_excluded_boxes_is_not_written_as_negative(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    _write_label(labels / "manhole_only.txt", ["1 0.5 0.5 0.2 0.2"])
    _write_label(labels / "pothole.txt", ["0 0.5 0.5 0.2 0.2"])

    report = map_dataset(
        labels_root=labels,
        output_root=tmp_path / "out",
        class_names=NAMES,
        rule=_rule(),
        source="smartathon",
    )

    assert report["labels_written"] == 1
    assert report["emptied_images"] == ["manhole_only.txt"]
    assert not (tmp_path / "out" / "manhole_only.txt").exists()
    assert (tmp_path / "out" / "pothole.txt").is_file()
    assert any("not written as empty labels" in warning for warning in report["warnings"])


def test_unresolved_class_stops_the_run(tmp_path: Path) -> None:
    label = _write_label(tmp_path / "a.txt", ["3 0.5 0.5 0.2 0.2"])
    with pytest.raises(MappingError, match="marked for review"):
        map_label_file(label, NAMES, _rule())


def test_unknown_class_stops_the_run(tmp_path: Path) -> None:
    label = _write_label(tmp_path / "a.txt", ["9 0.5 0.5 0.2 0.2"])
    with pytest.raises(MappingError, match="not in data.yaml names"):
        map_label_file(label, NAMES, _rule())


def test_allow_review_as_excluded_is_recorded(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    _write_label(labels / "crack.txt", ["3 0.5 0.5 0.2 0.2"])
    _write_label(labels / "ok.txt", ["0 0.5 0.5 0.2 0.2"])

    report = map_dataset(
        labels_root=labels,
        output_root=tmp_path / "out",
        class_names=NAMES,
        rule=_rule(),
        source="smartathon",
        allow_review_as_excluded=True,
    )
    assert report["review_overridden"] is True
    assert report["labels_written"] == 1
    assert report["emptied_images"] == ["crack.txt"]


def test_rule_rejects_overlapping_configuration() -> None:
    with pytest.raises(MappingError, match="both mapped and excluded"):
        SourceRule(map_classes={"pothole": 0}, exclude={"pothole"})


def test_config_requires_the_source(tmp_path: Path) -> None:
    config_path = tmp_path / "sources.json"
    config_path.write_text(
        json.dumps({"target_class_id": 0, "sources": {"hrp4k": {"map": {"0": 0}}}}),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert load_source_rule(config, "hrp4k").map_classes == {"0": 0}
    with pytest.raises(MappingError, match="not configured"):
        load_source_rule(config, "smartathon")


def test_config_rejects_non_target_class_ids(tmp_path: Path) -> None:
    config_path = tmp_path / "sources.json"
    config_path.write_text(
        json.dumps({"target_class_id": 0, "sources": {"x": {"map": {"a": 5}}}}),
        encoding="utf-8",
    )
    with pytest.raises(MappingError, match="do not equal the target class ID"):
        load_source_rule(load_config(config_path), "x")
