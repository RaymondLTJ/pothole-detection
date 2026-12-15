"""Validate the Colab fine-tuning notebook's structure and required content.

Behavioural tests for the shared evaluator live in `test_evaluate.py`; the notebook imports that
module instead of carrying its own copy of the matcher.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "colab"
    / "finetune_yolo26m_pothole.ipynb"
)


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _source(cell: dict) -> str:
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else value


def _text() -> str:
    return "\n".join(_source(cell) for cell in _load_notebook()["cells"])


def test_notebook_is_valid_and_code_cells_parse() -> None:
    notebook = _load_notebook()
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) > 20
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for cell in code_cells:
        source = _source(cell)
        parse_source = "\n".join(
            "pass" if line.lstrip().startswith(("%", "!")) else line
            for line in source.splitlines()
        )
        ast.parse(parse_source)


def test_notebook_declares_the_experiment_matrix() -> None:
    text = _text()
    assert "E04_yolo26m_640_v2" in text
    assert "E01_yolo26m_640_smartathon" in text  # kept as the completed baseline
    # The retired sweep must not come back: one training path, one frozen evaluation.
    for retired in ("E00_initial_hrp4k_checkpoint", "E02_yolo26m", "E03_yolo26m", "E04_yolo26l"):
        assert retired not in text, retired


def test_notebook_contains_required_configuration() -> None:
    text = _text()
    required = [
        "DATASET_ROOT",
        "BASE_CHECKPOINT",
        "BASE_CHECKPOINT_PATH",
        "BASE_CHECKPOINT_SHA256",
        "EXPECTED_MANIFEST_SHA256",
        "ALLOW_MANIFEST_MISMATCH",
        "ULTRALYTICS_VERSION",
        "IMGSZ",
        "BATCH",
        "EPOCHS",
        "PATIENCE",
        "LR0",
        "SEED",
        "SELECTED_THRESHOLD",
        "VALIDATION_SPLIT",
        "ALLOW_CPU_SMOKE_TEST",
        "NMS_IOU",
        "MAX_DET",
    ]
    for token in required:
        assert token in text, token


def test_notebook_contains_required_artifacts() -> None:
    text = _text()
    required = [
        "model_metrics.json",
        "experiment_config.json",
        "environment_versions.txt",
        "threshold_freeze.json",
        "confusion_matrix.png",
        "split_manifest.csv",
        "data.yaml",
        "model_metadata.json",
        "training-results",
    ]
    for token in required:
        assert token in text, token


def test_notebook_keeps_evaluation_discipline() -> None:
    text = _text()
    assert "selected on validation" in text
    assert "evaluated once" in text
    assert "select_threshold" in text
    assert "validation" in text
    assert "test" in text


def test_notebook_is_yolo26_only() -> None:
    text = _text().lower()
    assert "yolo26" in text
    assert "yolov8" not in text
    assert "yolo11" not in text
    assert "rtdetr" not in text
    assert "8.4.153" in text


def test_notebook_records_the_base_checkpoint_hash() -> None:
    text = _text()
    assert "base_checkpoint.json" in text
    assert "attempt_download_asset" in text


def test_notebook_refuses_a_non_frozen_manifest() -> None:
    """Training on the wrong (e.g. stale) bundle must stop, not warn and continue."""
    text = _text()
    assert "ALLOW_MANIFEST_MISMATCH = False" in text
    assert "not the frozen split of record" in text
    guard_start = text.index("if EXPECTED_MANIFEST_SHA256 and MANIFEST_SHA256 !=")
    guard = text[guard_start:guard_start + 700]
    assert "raise SystemExit" in guard


def test_notebook_never_downloads_datasets_or_launches_training() -> None:
    text = _text().lower()
    for forbidden in ("wget ", "curl ", "roboflow", "zenodo.org", "colab.research"):
        assert forbidden not in text, forbidden
