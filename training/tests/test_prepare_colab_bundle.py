"""Tests for the Colab transfer bundle.

The bundle may resample pixels, but it must never change the split, the labels, or the manifest.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from common import sha256_file
from prepare_colab_bundle import _resize_one, build_bundle


def _write_image(path: Path, size: tuple[int, int], color: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (color, color // 2, 255 - color))
    image.save(path, format="JPEG", quality=95)


def _make_processed(root: Path) -> Path:
    rows = []
    specs = [
        ("train", "img_a.jpg", (400, 200), 10),
        ("train", "img_b.jpg", (200, 400), 20),
        ("val", "img_c.jpg", (300, 300), 30),
        ("test", "img_d.jpg", (500, 250), 40),
    ]
    for split, name, size, color in specs:
        image = root / "images" / split / name
        _write_image(image, size, color)
        label = root / "labels" / split / f"{Path(name).stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        negative = name in {"img_c.jpg"}
        label.write_text("" if negative else "0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        rows.append(
            {
                "split": split,
                "image_path": f"images/{split}/{name}",
                "label_path": f"labels/{split}/{Path(name).stem}.txt",
                "source": "hrp4k",
                "country": "",
                "group_id": "",
                "is_negative": "true" if negative else "false",
            }
        )

    (root / "data.yaml").write_text(
        "path: 'C:/elsewhere/data/processed'\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames:\n  0: pothole\n",
        encoding="utf-8",
    )
    with (root / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_resized_bundle_keeps_split_labels_and_aspect_ratio(tmp_path: Path) -> None:
    source = _make_processed(tmp_path / "processed")
    output = tmp_path / "bundle"

    bundle = build_bundle(source, output, max_side=100, quality=90)

    assert bundle["resampled"] is True
    assert bundle["images_total"] == 4
    assert bundle["images_resized"] == 4
    assert bundle["counts"] == {"train": 2, "val": 1, "test": 1}
    assert bundle["negatives"] == {"val": 1}

    assert sha256_file(output / "split_manifest.csv") == sha256_file(source / "split_manifest.csv")
    for row in csv.DictReader((source / "split_manifest.csv").open(newline="", encoding="utf-8")):
        assert (output / row["label_path"]).read_bytes() == (source / row["label_path"]).read_bytes()

    assert Image.open(output / "images/train/img_a.jpg").size == (100, 50)
    assert Image.open(output / "images/train/img_b.jpg").size == (50, 100)
    assert Image.open(output / "images/val/img_c.jpg").size == (100, 100)
    assert bundle["largest_image_side"] == 100

    # data.yaml is copied verbatim; the notebook repoints `path:` at its own dataset root.
    assert (output / "data.yaml").read_text(encoding="utf-8") == (
        source / "data.yaml"
    ).read_text(encoding="utf-8")


def test_verbatim_bundle_is_pixel_identical(tmp_path: Path) -> None:
    source = _make_processed(tmp_path / "processed")
    output = tmp_path / "bundle"

    bundle = build_bundle(source, output, max_side=0)

    assert bundle["resampled"] is False
    assert bundle["images_resized"] == 0
    assert bundle["jpeg_quality"] is None
    for name in ("img_a.jpg", "img_b.jpg", "img_c.jpg", "img_d.jpg"):
        split = "train" if name in {"img_a.jpg", "img_b.jpg"} else ("val" if name == "img_c.jpg" else "test")
        assert (output / "images" / split / name).read_bytes() == (
            source / "images" / split / name
        ).read_bytes()


def test_small_max_side_warns(tmp_path: Path) -> None:
    source = _make_processed(tmp_path / "processed")
    bundle = build_bundle(source, tmp_path / "bundle", max_side=640)
    assert any("below the default training imgsz" in w for w in bundle["warnings"])


def test_max_side_above_every_image_is_not_reported_as_resampled(tmp_path: Path) -> None:
    """A large cap must not claim pixel changes when every image already fits."""
    source = _make_processed(tmp_path / "processed")
    bundle = build_bundle(source, tmp_path / "bundle", max_side=1600)

    assert bundle["images_resized"] == 0
    assert bundle["resampled"] is False
    assert bundle["jpeg_quality"] is None
    assert bundle["warnings"] == []


def test_zip_places_dataset_root_at_archive_root(tmp_path: Path) -> None:
    source = _make_processed(tmp_path / "processed")
    output = tmp_path / "bundle"
    zip_path = tmp_path / "bundle.zip"

    bundle = build_bundle(source, output, max_side=0, zip_path=zip_path, report_path=tmp_path / "r.json")

    assert bundle["zip"] == str(zip_path.resolve())
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
    assert "data.yaml" in names
    assert "split_manifest.csv" in names
    assert "bundle_report.json" in names
    assert "images/train/img_a.jpg" in names
    assert not any(name.startswith("bundle/") for name in names)

    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["split_manifest_sha256"] == bundle["split_manifest_sha256"]


def test_refuses_existing_output_without_overwrite(tmp_path: Path) -> None:
    source = _make_processed(tmp_path / "processed")
    output = tmp_path / "bundle"
    build_bundle(source, output, max_side=0)
    with pytest.raises(FileExistsError):
        build_bundle(source, output, max_side=0)


def test_refuses_incomplete_source(tmp_path: Path) -> None:
    source = tmp_path / "processed"
    source.mkdir()
    with pytest.raises(FileNotFoundError):
        build_bundle(source, tmp_path / "bundle", max_side=0)


def test_manifest_image_count_must_match(tmp_path: Path) -> None:
    source = _make_processed(tmp_path / "processed")
    (source / "images" / "train" / "extra.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="Manifest lists"):
        build_bundle(source, tmp_path / "bundle", max_side=0)


def test_report_travels_inside_the_bundle(tmp_path: Path) -> None:
    source = _make_processed(tmp_path / "processed")
    output = tmp_path / "bundle"

    bundle = build_bundle(source, output, max_side=100, report_path=tmp_path / "outer.json")

    inner = json.loads((output / "bundle_report.json").read_text(encoding="utf-8"))
    assert inner["max_side"] == 100
    assert inner["resampled"] is True
    assert inner["split_manifest_sha256"] == bundle["split_manifest_sha256"]
    # Size fields are outer-report only: a file cannot carry its own archive size.
    assert "bundle_bytes" not in inner
    assert "zip_bytes" not in inner

    outer = json.loads((tmp_path / "outer.json").read_text(encoding="utf-8"))
    assert outer["bundle_bytes"] > 0
    assert outer["labels_tree_sha256"] == bundle["labels_tree_sha256"]


def test_resize_one_keeps_extension_and_aspect_ratio(tmp_path: Path) -> None:
    source = tmp_path / "wide.png"
    Image.new("RGB", (400, 200), (12, 34, 56)).save(source, format="PNG")
    target = tmp_path / "out" / "wide.png"

    assert _resize_one(source, target, max_side=100, quality=90) == (400, 200, 100, 50, False)
    assert target.suffix == ".png"
    assert Image.open(target).size == (100, 50)


def test_resize_one_hardlinks_images_that_are_already_small(tmp_path: Path) -> None:
    source = tmp_path / "small.jpg"
    Image.new("RGB", (120, 80), (7, 8, 9)).save(source, format="JPEG")
    target = tmp_path / "out" / "small.jpg"

    assert _resize_one(source, target, max_side=1600, quality=90) == (120, 80, 120, 80, True)
    assert target.read_bytes() == source.read_bytes()


def test_resize_one_rejects_undecodable_image(tmp_path: Path) -> None:
    source = tmp_path / "broken.jpg"
    source.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="could not decode"):
        _resize_one(source, tmp_path / "out" / "broken.jpg", max_side=100, quality=90)


def test_resize_one_ignores_exif_rotation(tmp_path: Path) -> None:
    """Labels are in stored-pixel space, so a rotation tag must not move the pixels (D-030)."""
    source = tmp_path / "tagged.jpg"
    image = Image.new("RGB", (400, 200), (200, 100, 50))
    exif = image.getexif()
    exif[274] = 6  # rotate 90 CW when displayed by an EXIF-aware viewer
    image.save(source, format="JPEG", exif=exif)

    target = tmp_path / "out" / "tagged.jpg"
    assert _resize_one(source, target, max_side=100, quality=90) == (400, 200, 100, 50, False)
    assert Image.open(target).size == (100, 50)
    assert Image.open(target).getexif().get(274, 1) == 1
