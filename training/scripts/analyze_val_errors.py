"""Validation error analysis for the promoted checkpoint.

Runs the local weights over one split, dumps unthresholded predictions in the shared evaluator's
schema, and then measures where the fixed-threshold errors come from:

- recall per ground-truth box size,
- misses that are only detected below the frozen threshold (recoverable by a lower operating point),
- false positives split into background, near-object, and duplicate-of-a-real-object.

Validation only. The test split is never read here, so the single frozen test evaluation stays the
only test measurement. Nothing in this script changes the reported metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_detections  # noqa: E402
from evaluate_detections import DEFAULT_IOU, box_iou  # noqa: E402

DEFAULT_IMGSZ = 640
DEFAULT_CONF = 0.01
DEFAULT_NMS_IOU = 0.7
DEFAULT_MAX_DET = 300
DEFAULT_THRESHOLD = 0.29

# Box size is the longer side of the box in pixels on the original image
# (Smartathon images are 640x640), matching the "median box 81 px, 16.9% < 32 px" dataset notes.
SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("small", 0.0, 32.0),
    ("medium", 32.0, 96.0),
    ("large", 96.0, math.inf),
)

CONF_BINS: tuple[tuple[str, float, float], ...] = (
    ("0.01-0.10", 0.01, 0.10),
    ("0.10-0.15", 0.10, 0.15),
    ("0.15-0.20", 0.15, 0.20),
    ("0.20-0.25", 0.20, 0.25),
    ("0.25-threshold", 0.25, math.inf),
)
def box_side(box: Sequence[float]) -> float:
    """Longer side of an x1,y1,x2,y2 box in pixels."""
    return max(float(box[2]) - float(box[0]), float(box[3]) - float(box[1]))


def bucket_for_side(side: float) -> str:
    for name, low, high in SIZE_BUCKETS:
        if low <= side < high:
            return name
    return SIZE_BUCKETS[-1][0]


def bin_label(value: float, bins: Sequence[tuple[str, float, float]]) -> str:
    for name, low, high in bins:
        if low <= value < high:
            return name
    return bins[0][0] if value < bins[0][1] else bins[-1][0]


def fp_conf_bins(threshold: float) -> tuple[tuple[str, float, float], ...]:
    """False positives are, by definition, at or above the threshold, so bin only above it."""
    return (
        (f"{threshold:.2f}-0.50", threshold, 0.50),
        ("0.50-0.70", 0.50, 0.70),
        ("0.70-1.00", 0.70, math.inf),
    )


def match_with_details(
    gt: Sequence[Sequence[float]],
    preds: Sequence[Sequence[float]],
    iou_threshold: float = DEFAULT_IOU,
) -> tuple[list[bool], list[int | None], list[int]]:
    """Greedy one-to-one matching, identical to ``evaluate_detections.match_flags``.

    Returns ``(pred_is_true_positive, pred_matched_gt_index, unmatched_gt_indices)``.
    The matching order and tie-break are the same as the shared evaluator so the aggregate counts
    reproduce its fixed-threshold metrics.
    """
    order = sorted(range(len(preds)), key=lambda index: float(preds[index][4]), reverse=True)
    matched_gt: set[int] = set()
    pred_is_true_positive = [False] * len(preds)
    pred_matched_gt: list[int | None] = [None] * len(preds)

    for index in order:
        prediction = preds[index]
        best_iou = 0.0
        best_gt = -1
        for gt_index, gt_box in enumerate(gt):
            if gt_index in matched_gt:
                continue
            iou = box_iou(prediction, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt_index
        if best_gt >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt)
            pred_is_true_positive[index] = True
            pred_matched_gt[index] = best_gt

    unmatched = [index for index in range(len(gt)) if index not in matched_gt]
    return pred_is_true_positive, pred_matched_gt, unmatched


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def analyze(
    items: Sequence[dict[str, Any]],
    threshold: float,
    iou_threshold: float = DEFAULT_IOU,
) -> dict[str, Any]:
    """Break the fixed-threshold errors of one split down by cause."""
    overall = evaluate_detections.fixed_metrics(items, threshold, iou_threshold)

    buckets: dict[str, dict[str, Any]] = {
        name: {"ground_truth": 0, "true_positives": 0, "false_negatives": 0}
        for name, _, _ in SIZE_BUCKETS
    }
    fp_buckets: dict[str, int] = {name: 0 for name, _, _ in SIZE_BUCKETS}
    fp_bins_def = fp_conf_bins(threshold)
    fp_conf_counts: dict[str, int] = {name: 0 for name, _, _ in fp_bins_def}
    fp_causes = {"background": 0, "near_object": 0, "duplicate": 0}
    fn_causes = {"detected_below_threshold": 0, "not_detected": 0}
    fn_conf_counts: dict[str, int] = {name: 0 for name, _, _ in CONF_BINS}
    fn_sides: list[float] = []
    fp_per_image: list[int] = []

    for item in items:
        gt = item.get("gt") or []
        all_preds = [pred for pred in item.get("preds") or []]
        kept_preds = [pred for pred in all_preds if float(pred[4]) >= threshold]

        pred_tp, _, unmatched = match_with_details(gt, kept_preds, iou_threshold)
        fp_per_image.append(sum(1 for is_tp in pred_tp if not is_tp))

        for gt_index, gt_box in enumerate(gt):
            name = bucket_for_side(box_side(gt_box))
            buckets[name]["ground_truth"] += 1
            if gt_index in unmatched:
                buckets[name]["false_negatives"] += 1
                fn_sides.append(box_side(gt_box))
            else:
                buckets[name]["true_positives"] += 1

        for pred, is_tp in zip(kept_preds, pred_tp):
            confidence = float(pred[4])
            if is_tp:
                continue
            fp_buckets[bucket_for_side(box_side(pred))] += 1
            fp_conf_counts[bin_label(confidence, fp_bins_def)] += 1
            best_gt_iou = max((box_iou(pred, gt_box) for gt_box in gt), default=0.0)
            if best_gt_iou >= iou_threshold:
                fp_causes["duplicate"] += 1
            elif best_gt_iou >= 0.10:
                fp_causes["near_object"] += 1
            else:
                fp_causes["background"] += 1

        for gt_index in unmatched:
            gt_box = gt[gt_index]
            matching_conf = [
                float(pred[4])
                for pred in all_preds
                if box_iou(pred, gt_box) >= iou_threshold
            ]
            if matching_conf:
                fn_causes["detected_below_threshold"] += 1
                fn_conf_counts[bin_label(max(matching_conf), CONF_BINS)] += 1
            else:
                fn_causes["not_detected"] += 1

    for name, entry in buckets.items():
        entry["recall"] = round(_ratio(entry["true_positives"], entry["ground_truth"]), 6)

    fn_sides_sorted = sorted(fn_sides)
    median_fn_side = (
        fn_sides_sorted[len(fn_sides_sorted) // 2] if fn_sides_sorted else None
    )

    images_with_fp = sum(1 for count in fp_per_image if count > 0)
    return {
        "fixed": overall,
        "recall_by_gt_size": {
            "bucket_rule": "longer box side in pixels on the original image: small <32, "
            "medium 32-96, large >=96",
            "buckets": buckets,
        },
        "false_negatives": {
            "total": overall["false_negatives"],
            "causes": fn_causes,
            "detected_below_threshold_confidence": fn_conf_counts,
            "median_side_px": round(median_fn_side, 2) if median_fn_side is not None else None,
        },
        "false_positives": {
            "total": overall["false_positives"],
            "by_prediction_size": fp_buckets,
            "by_confidence": fp_conf_counts,
            "causes": fp_causes,
            "images_with_fp": images_with_fp,
            "images": len(items),
            "max_per_image": max(fp_per_image, default=0),
            "mean_per_image": round(_ratio(sum(fp_per_image), len(fp_per_image)), 4),
        },
        "notes": [
            "Matching is greedy one-to-one at IoU >= 0.50, the same rule as the shared evaluator.",
            "A ground-truth box counts as detected_below_threshold when at least one prediction "
            "reaches IoU >= 0.50 but its confidence is under the frozen threshold; that prediction "
            "may already be matched to another box, so treat the count as an upper bound.",
            "Duplicate false positives are predictions at IoU >= 0.50 with a box that the same "
            "image's one-to-one matching already gave to another prediction.",
        ],
    }


def load_split_rows(data_root: Path, split: str, limit: int | None = None) -> list[dict[str, str]]:
    manifest = data_root / "split_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    if limit is not None:
        rows = rows[:limit]
    return rows


def predict_split(
    weights: Path,
    data_root: Path,
    split: str,
    imgsz: int,
    conf: float,
    nms_iou: float,
    max_det: int,
    device: str,
    batch: int,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Run the weights over one split and return evaluator-shaped items."""
    from ultralytics import YOLO

    rows = load_split_rows(data_root, split, limit)
    model = YOLO(str(weights))
    print(
        f"model: {weights} | names={getattr(model, 'names', None)} | "
        f"split={split} | images={len(rows)} | device={device} | batch={batch}",
        flush=True,
    )

    items: list[dict[str, Any]] = []
    started = time.time()
    for start in range(0, len(rows), batch):
        chunk = rows[start : start + batch]
        paths = [str(data_root / row["image_path"]) for row in chunk]
        results = model.predict(
            source=paths,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        for row, path, result in zip(chunk, paths, results):
            height, width = result.orig_shape
            label_path = data_root / row["label_path"]
            if row["is_negative"] == "true":
                ground_truth: list[list[float]] = []
            else:
                ground_truth = evaluate_detections.load_yolo_labels(label_path, width, height)

            predictions: list[list[float]] = []
            if result.boxes is not None and len(result.boxes):
                xyxy = result.boxes.xyxy.cpu().numpy().tolist()
                scores = result.boxes.conf.cpu().numpy().tolist()
                for box, score in zip(xyxy, scores):
                    predictions.append(
                        [float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)]
                    )

            items.append(
                {
                    "image": row["image_path"],
                    "split": split,
                    "source": row["source"],
                    "country": row.get("country", ""),
                    "gt": ground_truth,
                    "preds": predictions,
                }
            )
        done = min(start + batch, len(rows))
        if done % 200 < batch or done == len(rows):
            elapsed = time.time() - started
            rate = done / elapsed if elapsed else 0.0
            print(f"  predicted {done}/{len(rows)} in {elapsed:.0f}s ({rate:.2f} img/s)", flush=True)
    return items


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, dest="iou_threshold")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    parser.add_argument("--max-det", type=int, default=DEFAULT_MAX_DET)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (smoke)")
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--reuse-predictions", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/audit_e01/val_error_analysis.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    data_root = args.data.resolve()
    predictions_path = args.predictions or (
        args.output.parent / f"predictions_{args.split}.json"
    )

    if args.reuse_predictions and predictions_path.is_file():
        items = json.loads(predictions_path.read_text(encoding="utf-8"))
        print(f"reused {predictions_path} ({len(items)} images)", flush=True)
    else:
        if args.split != "val":
            raise SystemExit(
                "Only the validation split may be analyzed here. The test split is evaluated once "
                "by the frozen protocol."
            )
        items = predict_split(
            weights=args.weights.resolve(),
            data_root=data_root,
            split=args.split,
            imgsz=args.imgsz,
            conf=args.conf,
            nms_iou=args.nms_iou,
            max_det=args.max_det,
            device=args.device,
            batch=args.batch,
            limit=args.limit,
        )
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(json.dumps(items), encoding="utf-8")
        print(f"wrote {predictions_path}", flush=True)

    report = {
        "weights": str(args.weights),
        "data": str(data_root),
        "split": args.split,
        "images": len(items),
        "threshold": args.threshold,
        "iou_threshold": args.iou_threshold,
        "imgsz": args.imgsz,
        "conf_floor": args.conf,
        "nms_iou": args.nms_iou,
        "analysis": analyze(items, args.threshold, args.iou_threshold),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fixed = report["analysis"]["fixed"]
    print(
        f"overall @ {args.threshold}: P {fixed['precision']:.3f} R {fixed['recall']:.3f} "
        f"F1 {fixed['f1']:.3f} (TP {fixed['true_positives']} FP {fixed['false_positives']} "
        f"FN {fixed['false_negatives']})",
        flush=True,
    )
    for name, entry in report["analysis"]["recall_by_gt_size"]["buckets"].items():
        print(
            f"  {name:6s} GT {entry['ground_truth']:5d} TP {entry['true_positives']:5d} "
            f"recall {entry['recall']:.3f}",
            flush=True,
        )
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
