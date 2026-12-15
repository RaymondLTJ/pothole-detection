"""Tests for VOC to YOLO conversion."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

from convert_voc_to_yolo import convert_voc_to_yolo


def _write_image(path: Path, size=(200, 100)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(80, 80, 80)).save(path)


def _write_xml(
    path: Path,
    filename: str,
    width: int,
    height: int,
    objects: list[tuple[str, int, int, int, int]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(
        f"""  <object>
    <name>{name}</name>
    <bndbox>
      <xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax>
    </bndbox>
  </object>"""
        for name, xmin, ymin, xmax, ymax in objects
    )
    path.write_text(
        f"""<annotation>
  <filename>{filename}</filename>
  <size><width>{width}</width><height>{height}</height></size>
{body}
</annotation>
""",
        encoding="utf-8",
    )


def test_convert_keeps_only_d40_and_normalizes(tmp_path: Path) -> None:
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    output = tmp_path / "out"
    _write_image(images / "img1.jpg", (200, 100))
    _write_image(images / "img2.jpg", (200, 100))
    _write_xml(
        annotations / "China_Drone" / "img1.xml",
        "img1.jpg",
        200,
        100,
        [("D40", 20, 10, 120, 50), ("D00", 0, 0, 10, 10)],
    )
    _write_xml(
        annotations / "China_Drone" / "img2.xml",
        "img2.jpg",
        200,
        100,
        [("D00", 0, 0, 10, 10)],
    )

    report = convert_voc_to_yolo(
        annotations_root=annotations,
        images_root=images,
        output_root=output,
        source_class="D40",
        class_id=0,
        copy_images=True,
    )

    label = output / "labels" / "img1.txt"
    assert label.is_file()
    assert label.read_text(encoding="utf-8").strip() == "0 0.350000 0.300000 0.500000 0.400000"
    assert (output / "images" / "img1.jpg").is_file()
    assert not (output / "labels" / "img2.txt").exists()

    assert report["summary"]["images_converted"] == 1
    assert report["summary"]["images_without_target"] == 1
    assert report["summary"]["valid_instances"] == 1
    assert report["summary"]["excluded_instances"] == 2
    assert report["excluded_class_counts"]["D00"] == 2
    assert report["per_country"]["China_Drone"] == 1

    with (output / "conversion_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["country"] == "China_Drone"
    assert rows[0]["is_negative"] == "false"


def test_convert_excludes_invalid_boxes(tmp_path: Path) -> None:
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    output = tmp_path / "out"
    _write_image(images / "bad.jpg", (100, 100))
    _write_xml(
        annotations / "Japan" / "bad.xml",
        "bad.jpg",
        100,
        100,
        [("D40", 50, 50, 40, 90)],
    )
    report = convert_voc_to_yolo(
        annotations_root=annotations,
        images_root=images,
        output_root=output,
    )
    assert report["summary"]["images_converted"] == 0
    assert report["excluded_reasons"]["invalid_size"] == 1
    assert not (output / "labels" / "bad.txt").exists()


def test_convert_uses_xml_dimensions_when_missing_size(tmp_path: Path) -> None:
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    output = tmp_path / "out"
    _write_image(images / "img.jpg", (100, 50))
    annotations.mkdir(parents=True)
    (annotations / "img.xml").write_text(
        """<annotation>
  <filename>img.jpg</filename>
  <object><name>D40</name><bndbox>
    <xmin>10</xmin><ymin>5</ymin><xmax>50</xmax><ymax>25</ymax>
  </bndbox></object>
</annotation>""",
        encoding="utf-8",
    )
    report = convert_voc_to_yolo(
        annotations_root=annotations, images_root=images, output_root=output
    )
    assert report["summary"]["images_converted"] == 1
    line = (output / "labels" / "img.txt").read_text(encoding="utf-8").strip()
    assert line == "0 0.300000 0.300000 0.400000 0.400000"
