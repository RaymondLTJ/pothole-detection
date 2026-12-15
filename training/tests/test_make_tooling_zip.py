"""Tests for the Colab tooling zip."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from make_tooling_zip import build_tooling_zip


def _project(root: Path) -> Path:
    (root / "training" / "scripts").mkdir(parents=True)
    (root / "training" / "scripts" / "common.py").write_text("x = 1\n", encoding="utf-8")
    (root / "training" / "scripts" / "evaluate_detections.py").write_text("y = 2\n", encoding="utf-8")
    (root / "training" / "colab").mkdir()
    (root / "training" / "colab" / "finetune_yolo26m_pothole.ipynb").write_text("{}", encoding="utf-8")
    (root / "training" / "colab" / "train_yolov8_pothole.ipynb").write_text("{}", encoding="utf-8")
    (root / "training" / "tests").mkdir()
    (root / "training" / "tests" / "test_x.py").write_text("z = 3\n", encoding="utf-8")
    (root / "training" / "scripts" / "__pycache__").mkdir()
    (root / "training" / "scripts" / "__pycache__" / "common.pyc").write_bytes(b"cache")
    (root / "training" / "configs").mkdir()
    (root / "training" / "configs" / "dataset_sources.json").write_text("{}", encoding="utf-8")
    (root / "training" / "configs" / "dataset_sources.example.json").write_text("{}", encoding="utf-8")
    (root / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
    (root / "data").mkdir()
    (root / "data" / "huge.bin").write_bytes(b"x" * 1024)
    return root


def test_zip_contains_only_tooling(tmp_path: Path) -> None:
    root = _project(tmp_path / "repo")
    output = tmp_path / "dist" / "tooling.zip"

    report = build_tooling_zip(root, output)

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())

    assert "training/scripts/common.py" in names
    assert "training/scripts/evaluate_detections.py" in names
    assert "training/colab/finetune_yolo26m_pothole.ipynb" in names
    assert "AGENTS.md" in names
    # Excluded: data, tests, caches, local config, superseded notebooks.
    assert "data/huge.bin" not in names
    assert not any(name.startswith("training/tests/") for name in names)
    assert not any("__pycache__" in name for name in names)
    assert "training/configs/dataset_sources.json" not in names
    assert "training/configs/dataset_sources.example.json" in names
    assert not any("yolov8" in name.lower() for name in names)

    assert report["files"] == len(names)
    assert report["bytes"] == output.stat().st_size
    assert not any(name.endswith(".pyc") for name in names)


def test_refuses_a_directory_that_is_not_the_project(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not look like the project root"):
        build_tooling_zip(tmp_path, tmp_path / "tooling.zip")
