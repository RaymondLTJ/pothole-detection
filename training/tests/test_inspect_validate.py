"""Tests for dataset inspection and annotation validation."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from inspect_dataset import inspect_dataset
from validate_annotations import validate_annotations


def _image(path: Path, size=(100, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(120, 120, 120)).save(path)


def _label(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_inspect_dataset_counts(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _image(images / "a.jpg")
    _image(images / "b.jpg")
    _image(images / "neg.jpg")
    _image(images / "unlabeled.jpg")
    _label(labels / "a.txt", "0 0.5 0.5 0.2 0.2\n")
    _label(labels / "b.txt", "0 0.4 0.4 0.1 0.1\n0 0.6 0.6 0.1 0.1\n")
    _label(labels / "neg.txt", "")
    negatives = tmp_path / "negatives.txt"
    negatives.write_text("neg.jpg\n", encoding="utf-8")

    output = tmp_path / "audit" / "inspect.json"
    report = inspect_dataset(
        images_root=images,
        labels_root=labels,
        output=output,
        source="test",
        negatives_file=negatives,
    )

    summary = report["summary"]
    assert summary["total_images"] == 4
    assert summary["positive_images"] == 2
    assert summary["confirmed_negative_images"] == 1
    assert summary["unlabeled_images"] == 1
    assert summary["pothole_instances"] == 3
    assert summary["images_without_annotation"] == 1
    assert summary["empty_label_images"] == 1
    assert summary["corrupted_images"] == 0
    assert report["class_distribution"] == {"0": 3}
    assert report["dimensions"]["min_width"] == 100
    assert json.loads(output.read_text(encoding="utf-8"))["source"] == "test"


def test_inspect_detects_corruption(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "broken.jpg").write_bytes(b"not an image")
    report = inspect_dataset(
        images_root=images,
        labels_root=None,
        output=tmp_path / "inspect.json",
        label_format="none",
    )
    assert report["summary"]["corrupted_images"] == 1
    assert report["summary"]["readable_images"] == 0


def test_validate_annotations_reports_issues(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _image(images / "good.jpg")
    _image(images / "neg.jpg")
    _image(images / "empty.jpg")
    _image(images / "bad.jpg")
    _image(images / "missing.jpg")
    _label(labels / "good.txt", "0 0.5 0.5 0.2 0.2\n")
    _label(labels / "neg.txt", "")
    _label(labels / "empty.txt", "")
    _label(
        labels / "bad.txt",
        "1 0.5 0.5 0.2 0.2\n0 1.2 0.5 0.2 0.2\n0 0.5 0.5 0.0 0.2\n"
        "0 0.5 0.5 -0.1 0.2\nmalformed\n",
    )
    negatives = tmp_path / "negatives.txt"
    negatives.write_text("neg.jpg\n", encoding="utf-8")

    output = tmp_path / "validation.json"
    report = validate_annotations(
        images_root=images,
        labels_root=labels,
        output=output,
        negatives_file=negatives,
        allowed_classes={0},
    )

    assert report["status"] == "fail"
    types = {issue["type"] for issue in report["errors"]}
    assert "missing_label" in types
    assert "empty_label_unconfirmed" in types
    assert "invalid_class_id" in types
    assert "coordinates_out_of_range" in types
    assert "non_positive_size" in types
    assert "malformed_line" in types
    assert report["summary"]["confirmed_negative_images"] == 1
    assert report["summary"]["positive_images"] == 1
    assert report["summary"]["errors"] >= 5
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "fail"


def test_validate_passes_on_clean_dataset(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _image(images / "a.jpg")
    _image(images / "neg.jpg")
    _label(labels / "a.txt", "0 0.5 0.5 0.2 0.2\n")
    _label(labels / "neg.txt", "")
    negatives = tmp_path / "negatives.txt"
    negatives.write_text("neg.jpg\n", encoding="utf-8")

    report = validate_annotations(
        images_root=images,
        labels_root=labels,
        output=tmp_path / "validation.json",
        negatives_file=negatives,
    )
    assert report["status"] == "pass"
    assert report["errors"] == []
