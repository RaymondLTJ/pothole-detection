"""Tests for the shared evaluator: fixed-threshold P/R/F1, mAP, and threshold freezing."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluate_detections import (
    average_precision,
    box_iou,
    counts_at_threshold,
    evaluate,
    fixed_metrics,
    load_yolo_labels,
    mean_average_precision,
    per_source_metrics,
    select_threshold,
)


def _items() -> list[dict]:
    return [
        {
            "image": "a.jpg",
            "source": "hrp4k",
            "gt": [[0, 0, 10, 10], [20, 20, 30, 30]],
            "preds": [
                [0, 0, 10, 10, 0.9],
                [25, 25, 35, 35, 0.8],
                [0, 0, 10, 10, 0.7],
            ],
        },
        {
            "image": "b.jpg",
            "source": "dib",
            "gt": [],
            "preds": [[0, 0, 10, 10, 0.95]],
        },
    ]


def test_box_iou_bounds() -> None:
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert abs(box_iou([0, 0, 10, 10], [5, 0, 15, 10]) - (50 / 150)) < 1e-9
    assert box_iou([0, 0, 0, 0], [0, 0, 10, 10]) == 0.0


def test_one_to_one_matching_at_threshold() -> None:
    assert counts_at_threshold(_items(), 0.5) == (1, 3, 1)
    assert counts_at_threshold(_items(), 0.75) == (1, 2, 1)


def test_fixed_metrics_values() -> None:
    metrics = fixed_metrics(_items(), 0.5)
    assert metrics["precision"] == 0.25
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == round(2 * 0.25 * 0.5 / 0.75, 6)
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 3
    assert metrics["false_negatives"] == 1
    assert metrics["ground_truth"] == 2


def test_threshold_is_not_used_for_f1_only_for_filtering() -> None:
    item = {
        "gt": [[0, 0, 10, 10]],
        "preds": [[0, 0, 10, 10, 0.9]],
    }
    assert fixed_metrics([item], 0.1)["f1"] == 1.0
    assert fixed_metrics([item], 0.9)["f1"] == 1.0
    assert fixed_metrics([item], 0.95)["f1"] == 0.0


def test_select_threshold_prefers_highest_on_tie() -> None:
    item = {"gt": [[0, 0, 10, 10]], "preds": [[0, 0, 10, 10, 0.9]]}
    thresholds = [round(0.05 + 0.05 * step, 2) for step in range(19)]
    selection = select_threshold([item], thresholds)
    assert selection["selected_threshold"] == 0.9
    assert selection["objective"] == "f1"


def test_average_precision_perfect_and_partial() -> None:
    perfect = [{"gt": [[0, 0, 10, 10]], "preds": [[0, 0, 10, 10, 0.9]]}]
    assert average_precision(perfect, 0.5) == 1.0

    half_recall = [
        {
            "gt": [[0, 0, 10, 10], [20, 20, 30, 30]],
            "preds": [[0, 0, 10, 10, 0.9]],
        }
    ]
    assert average_precision(half_recall, 0.5) == 0.5

    undefined = [{"gt": [], "preds": [[0, 0, 10, 10, 0.9]]}]
    assert average_precision(undefined, 0.5) is None


def test_mean_average_precision_covers_all_iou_thresholds() -> None:
    perfect = [{"gt": [[0, 0, 10, 10]], "preds": [[0, 0, 10, 10, 0.9]]}]
    result = mean_average_precision(perfect)
    assert result["map50"] == 1.0
    assert result["map50_95"] == 1.0
    assert len(result["per_iou"]) == 10
    assert result["defined"] is True

    loose = [{"gt": [[0, 0, 10, 10]], "preds": [[0, 0, 10, 8, 0.9]]}]
    loose_result = mean_average_precision(loose)
    assert loose_result["map50"] == 1.0
    assert loose_result["map50_95"] < loose_result["map50"]


def test_per_source_metrics_are_separate() -> None:
    result = per_source_metrics(_items(), 0.5)
    assert set(result) == {"dib", "hrp4k"}
    assert result["hrp4k"]["recall"] == 0.5
    assert result["dib"]["recall"] == 0.0
    assert result["dib"]["false_positives"] == 1


def test_evaluate_reports_required_sections() -> None:
    result = evaluate(_items(), 0.5, split="val")
    assert result["split"] == "val"
    assert result["images"] == 2
    assert set(result["fixed"]) >= {"precision", "recall", "f1"}
    assert set(result["average_precision"]) >= {"map50", "map50_95"}
    assert "hrp4k" in result["per_source"]


def test_evaluate_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        evaluate([], 0.5)


def test_load_yolo_labels_denormalizes(tmp_path: Path) -> None:
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    boxes = load_yolo_labels(label, 100, 200)
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert (x1, y1, x2, y2) == pytest.approx((40.0, 60.0, 60.0, 140.0))


def test_load_yolo_labels_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_yolo_labels(tmp_path / "absent.txt", 10, 10) == []
