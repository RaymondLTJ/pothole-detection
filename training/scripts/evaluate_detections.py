"""One evaluator for every experiment.

Computes, from a predictions dump:

- fixed-threshold Precision / Recall / F1 using one-to-one greedy matching at IoU >= 0.50
- mAP50 and mAP50-95 using all-point precision-recall interpolation
- the same fixed-threshold metrics broken down per source and per country
- a validation threshold sweep and a freeze artifact

Predictions dump schema (JSON list, or an object with an "items" key):

    {
      "image": "val/img001.jpg",
      "split": "val",
      "source": "hrp4k",
      "country": "China",
      "gt": [[x1, y1, x2, y2], ...],           # pixel coordinates
      "preds": [[x1, y1, x2, y2, conf], ...]   # pixel coordinates, unthresholded
    }

The mAP values produced here come from this module's own matching, not from
`model.val()`. They are internally consistent across runs, which is what comparisons need, but they
are not interchangeable with Ultralytics' printed numbers. If both are recorded, they must be
labelled separately.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from common import write_json

Box = tuple[float, float, float, float]
Detection = tuple[float, float, float, float, float]  # x1, y1, x2, y2, confidence

DEFAULT_IOU = 0.50
DEFAULT_LAST_IOU = 0.95
IOU_STEP = 0.05


def box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    """IoU of two x1,y1,x2,y2 boxes. Returns 0.0 for degenerate boxes."""
    lx1, ly1, lx2, ly2 = (float(value) for value in left[:4])
    rx1, ry1, rx2, ry2 = (float(value) for value in right[:4])
    inter_x1 = max(lx1, rx1)
    inter_y1 = max(ly1, ry1)
    inter_x2 = min(lx2, rx2)
    inter_y2 = min(ly2, ry2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def match_flags(
    gt: Sequence[Sequence[float]],
    preds: Sequence[Sequence[float]],
    iou_threshold: float = DEFAULT_IOU,
) -> list[tuple[float, bool]]:
    """Greedy one-to-one matching. Returns (confidence, is_true_positive) per prediction."""
    order = sorted(range(len(preds)), key=lambda index: float(preds[index][4]), reverse=True)
    matched: set[int] = set()
    flags: list[tuple[float, bool]] = []
    for index in order:
        prediction = preds[index]
        best_iou = 0.0
        best_gt = -1
        for gt_index, gt_box in enumerate(gt):
            if gt_index in matched:
                continue
            iou = box_iou(prediction, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt_index
        if best_gt >= 0 and best_iou >= iou_threshold:
            matched.add(best_gt)
            flags.append((float(prediction[4]), True))
        else:
            flags.append((float(prediction[4]), False))
    return flags


def item_counts(
    item: dict[str, Any],
    threshold: float,
    iou_threshold: float = DEFAULT_IOU,
) -> tuple[int, int, int]:
    gt = item.get("gt") or []
    preds = [pred for pred in item.get("preds") or [] if float(pred[4]) >= threshold]
    flags = match_flags(gt, preds, iou_threshold)
    true_positives = sum(1 for _, is_tp in flags if is_tp)
    false_positives = sum(1 for _, is_tp in flags if not is_tp)
    # Each GT matches at most one prediction, so unmatched GT is exactly leftover ground truth.
    false_negatives = max(0, len(gt) - true_positives)
    return true_positives, false_positives, false_negatives


def counts_at_threshold(
    items: Iterable[dict[str, Any]],
    threshold: float,
    iou_threshold: float = DEFAULT_IOU,
) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for item in items:
        item_tp, item_fp, item_fn = item_counts(item, threshold, iou_threshold)
        tp += item_tp
        fp += item_fp
        fn += item_fn
    return tp, fp, fn


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def fixed_metrics(
    items: Sequence[dict[str, Any]],
    threshold: float,
    iou_threshold: float = DEFAULT_IOU,
) -> dict[str, Any]:
    tp, fp, fn = counts_at_threshold(items, threshold, iou_threshold)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * precision * recall, precision + recall)
    return {
        "threshold": round(float(threshold), 6),
        "iou_threshold": iou_threshold,
        "images": len(items),
        "ground_truth": tp + fn,
        "predictions": tp + fp,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def sweep_thresholds(
    items: Sequence[dict[str, Any]],
    thresholds: Sequence[float],
    iou_threshold: float = DEFAULT_IOU,
) -> list[dict[str, Any]]:
    return [
        {
            "threshold": round(float(threshold), 6),
            **_without_threshold(fixed_metrics(items, threshold, iou_threshold)),
        }
        for threshold in thresholds
    ]


def _without_threshold(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "threshold"}


def select_threshold(
    items: Sequence[dict[str, Any]],
    thresholds: Sequence[float],
    iou_threshold: float = DEFAULT_IOU,
    objective: str = "f1",
) -> dict[str, Any]:
    """Pick the threshold maximising the objective; ties go to the higher threshold."""
    if not items:
        raise ValueError("No items supplied for threshold selection.")
    sweep = sweep_thresholds(items, thresholds, iou_threshold)
    best = sweep[0]
    for row in sweep[1:]:
        value = row[objective]
        if value > best[objective] or (
            value == best[objective] and row["threshold"] > best["threshold"]
        ):
            best = row
    return {
        "objective": objective,
        "selected_threshold": best["threshold"],
        "sweep": sweep,
    }


def average_precision(
    items: Sequence[dict[str, Any]],
    iou_threshold: float = DEFAULT_IOU,
) -> float | None:
    """All-point interpolated AP for one IoU threshold. None when there is no ground truth."""
    records: list[tuple[float, bool]] = []
    total_gt = 0
    for item in items:
        gt = item.get("gt") or []
        total_gt += len(gt)
        records.extend(match_flags(gt, item.get("preds") or [], iou_threshold))
    if total_gt == 0:
        return None
    records.sort(key=lambda entry: entry[0], reverse=True)

    true_positives = 0
    false_positives = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for _, is_tp in records:
        if is_tp:
            true_positives += 1
        else:
            false_positives += 1
        recalls.append(true_positives / total_gt)
        precisions.append(_ratio(true_positives, true_positives + false_positives))

    mrec = [0.0, *recalls, 1.0]
    mpre = [0.0, *precisions, 0.0]
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    area = 0.0
    for index in range(len(mrec) - 1):
        area += (mrec[index + 1] - mrec[index]) * mpre[index + 1]
    return area


def mean_average_precision(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    thresholds = [
        round(DEFAULT_IOU + IOU_STEP * step, 2)
        for step in range(
            int(round((DEFAULT_LAST_IOU - DEFAULT_IOU) / IOU_STEP)) + 1
        )
    ]
    per_iou: dict[str, float | None] = {}
    for iou in thresholds:
        value = average_precision(items, iou)
        per_iou[f"{iou:.2f}"] = None if value is None else round(value, 6)
    map50 = per_iou.get("0.50")
    values = [value for value in per_iou.values() if value is not None]
    map50_95 = round(sum(values) / len(values), 6) if values else None
    return {
        "map50": map50,
        "map50_95": map50_95,
        "per_iou": per_iou,
        "defined": map50 is not None,
    }


def per_source_metrics(
    items: Sequence[dict[str, Any]],
    threshold: float,
    iou_threshold: float = DEFAULT_IOU,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[str(item.get("source") or "unknown")].append(item)
    return {
        source: fixed_metrics(bucket, threshold, iou_threshold)
        for source, bucket in sorted(buckets.items())
    }


def per_country_metrics(
    items: Sequence[dict[str, Any]],
    threshold: float,
    iou_threshold: float = DEFAULT_IOU,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[str(item.get("country") or "unknown")].append(item)
    if len(buckets) <= 1:
        return {}
    return {
        country: fixed_metrics(bucket, threshold, iou_threshold)
        for country, bucket in sorted(buckets.items())
    }


def evaluate(
    items: Sequence[dict[str, Any]],
    threshold: float,
    iou_threshold: float = DEFAULT_IOU,
    split: str | None = None,
) -> dict[str, Any]:
    if not items:
        raise ValueError("No items supplied for evaluation.")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "images": len(items),
        "fixed": fixed_metrics(items, threshold, iou_threshold),
        "average_precision": mean_average_precision(items),
        "per_source": per_source_metrics(items, threshold, iou_threshold),
        "per_country": per_country_metrics(items, threshold, iou_threshold),
    }


def load_yolo_labels(label_path: Path, width: int, height: int) -> list[list[float]]:
    """Convert a normalized YOLO label file to pixel x1,y1,x2,y2 boxes (class 0 assumed)."""
    boxes: list[list[float]] = []
    if not label_path.is_file():
        return boxes
    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 fields")
        _, cx, cy, box_w, box_h = (float(value) for value in parts)
        boxes.append(
            [
                (cx - box_w / 2) * width,
                (cy - box_h / 2) * height,
                (cx + box_w / 2) * width,
                (cy + box_h / 2) * height,
            ]
        )
    return boxes


def load_predictions(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("items")
    if not isinstance(data, list) or not data:
        raise ValueError(f"No prediction items found in {path}")
    return data


def _parse_thresholds(start: float, stop: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError("--threshold-step must be positive.")
    if stop < start:
        raise ValueError("--threshold-stop must be >= --threshold-start.")
    values: list[float] = []
    current = start
    while current <= stop + 1e-9:
        values.append(round(current, 6))
        current += step
    return values


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--split", default=None, help="Label recorded in the output.")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--select-threshold", action="store_true")
    parser.add_argument("--threshold-start", type=float, default=0.05)
    parser.add_argument("--threshold-stop", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--objective", default="f1", choices=["f1", "precision", "recall"])
    parser.add_argument("--freeze-output", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    items = load_predictions(args.predictions)
    thresholds = _parse_thresholds(
        args.threshold_start, args.threshold_stop, args.threshold_step
    )

    threshold = args.threshold
    if args.select_threshold:
        selection = select_threshold(items, thresholds, args.iou, args.objective)
        threshold = selection["selected_threshold"]
        freeze = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "split": args.split or "validation",
            "objective": selection["objective"],
            "iou_threshold": args.iou,
            "selected_threshold": threshold,
            "items": len(items),
            "ground_truth": fixed_metrics(items, threshold, args.iou)["ground_truth"],
            "sweep": selection["sweep"],
        }
        if args.freeze_output:
            write_json(args.freeze_output.resolve(), freeze)
        print(f"Selected threshold {threshold} on {freeze['split']} by {args.objective}.")

    if threshold is None:
        raise SystemExit("Provide --threshold, or use --select-threshold.")

    result = evaluate(items, threshold, args.iou, args.split)
    if args.output:
        write_json(args.output.resolve(), result)
    print(json.dumps({"fixed": result["fixed"], "map": result["average_precision"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
