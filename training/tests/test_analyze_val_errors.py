"""Tests for the validation error analysis: size buckets, matching, and error causes."""

from __future__ import annotations

from analyze_val_errors import analyze, bucket_for_side, match_with_details
from evaluate_detections import fixed_metrics, match_flags


def _items() -> list[dict]:
    """Two images with one clean match, one recoverable miss, one silent miss, and three FP kinds."""
    return [
        {
            "image": "a.jpg",
            "source": "smartathon",
            "gt": [[0, 0, 20, 20], [100, 100, 150, 150]],
            "preds": [
                [0, 0, 20, 20, 0.9],
                [100, 100, 150, 150, 0.15],
                [400, 400, 450, 450, 0.5],
            ],
        },
        {
            "image": "b.jpg",
            "source": "smartathon",
            "gt": [[0, 0, 200, 200], [300, 300, 400, 400]],
            "preds": [
                [0, 0, 200, 200, 0.9],
                [2, 2, 198, 198, 0.8],
                [250, 250, 350, 350, 0.4],
            ],
        },
    ]


def test_size_bucket_boundaries() -> None:
    assert bucket_for_side(0.0) == "small"
    assert bucket_for_side(31.9) == "small"
    assert bucket_for_side(32.0) == "medium"
    assert bucket_for_side(95.9) == "medium"
    assert bucket_for_side(96.0) == "large"
    assert bucket_for_side(640.0) == "large"


def test_matching_matches_the_shared_evaluator() -> None:
    for item in _items():
        preds = sorted(
            (pred for pred in item["preds"] if pred[4] >= 0.29),
            key=lambda pred: pred[4],
            reverse=True,
        )
        shared = match_flags(item["gt"], preds)
        is_tp, _, unmatched = match_with_details(item["gt"], preds)
        assert [flag for _, flag in shared] == is_tp
        assert len(unmatched) == max(0, len(item["gt"]) - sum(is_tp))


def test_overall_counts_equal_the_shared_evaluator() -> None:
    analysis = analyze(_items(), 0.29, 0.50)
    assert analysis["fixed"] == fixed_metrics(_items(), 0.29, 0.50)


def test_recall_is_split_by_ground_truth_size() -> None:
    buckets = analyze(_items(), 0.29, 0.50)["recall_by_gt_size"]["buckets"]
    assert buckets["small"] == {"ground_truth": 1, "true_positives": 1, "false_negatives": 0, "recall": 1.0}
    assert buckets["medium"]["ground_truth"] == 1
    assert buckets["medium"]["recall"] == 0.0
    assert buckets["large"]["ground_truth"] == 2
    assert buckets["large"]["recall"] == 0.5


def test_misses_are_split_into_recoverable_and_silent() -> None:
    misses = analyze(_items(), 0.29, 0.50)["false_negatives"]
    assert misses["total"] == 2
    assert misses["causes"] == {"detected_below_threshold": 1, "not_detected": 1}
    assert misses["detected_below_threshold_confidence"]["0.15-0.20"] == 1


def test_false_positives_are_split_by_cause_and_size() -> None:
    fps = analyze(_items(), 0.29, 0.50)["false_positives"]
    assert fps["total"] == 3
    assert fps["causes"] == {"background": 1, "near_object": 1, "duplicate": 1}
    assert fps["by_prediction_size"] == {"small": 0, "medium": 1, "large": 2}
    assert fps["by_confidence"] == {"0.29-0.50": 1, "0.50-0.70": 1, "0.70-1.00": 1}
    assert fps["images_with_fp"] == 2
    assert fps["max_per_image"] == 2
