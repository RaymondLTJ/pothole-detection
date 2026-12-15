# Evaluation Protocol

## 1. Principles

- The test split is frozen before model development and never used for tuning.
- The confidence threshold is selected on validation only and frozen before test evaluation.
- No metric is fabricated, simulated, or copied between splits.
- Report overall and per-source results; aggregate scores can hide weak datasets.
- Application readiness is separate from model quality.
- Every model, including the external base checkpoint, is measured with the same evaluator
  (`training/scripts/evaluate_detections.py`). No metric comes from a model card.
- The test tier is a frozen Smartathon holdout (D-032). It measures close-up 640x640 performance only.
  There is no independent unseen-source tier, so no wide-shot/4K generalization claim is made. See
  `docs/FINETUNING_STRATEGY.md`.

## 2. Metrics

### Precision (fixed threshold)
`TP / (TP + FP)` — of predicted potholes at the frozen confidence threshold, how many match a
ground-truth pothole.

### Recall (fixed threshold)
`TP / (TP + FN)` — of ground-truth potholes at the frozen threshold, how many are matched.

### F1
`2 * P * R / (P + R)` — zero when both are zero.

### mAP50
Mean average precision at IoU 0.50, computed by sweeping confidence over the full precision-recall
curve. For one class, it equals AP50 for pothole.

### mAP50-95
Average of AP at IoU thresholds 0.50:0.05:0.95. Secondary localization metric.

**mAP50 is not the same as fixed-threshold Precision or F1.** Both are reported.

## 3. Matching for fixed-threshold P/R/F1

- Input: predictions for one image at the frozen confidence threshold, after NMS.
- Ground truth: YOLO labels for that image; images with empty confirmed-negative labels contribute
  only false positives.
- Match predictions to GT greedily in descending confidence order, one-to-one, with IoU >= 0.50.
- A prediction matches at most one GT; a GT matches at most one prediction.
- Unmatched prediction = FP. Unmatched GT = FN.
- Aggregate TP/FP/FN over the split, then compute P/R/F1.
- Images with no predictions and no GT contribute nothing.
- Do not use a different threshold for Precision and Recall.

NMS configuration for fixed-threshold metrics: Ultralytics predict with `conf=<threshold>`,
`iou=0.7`, `max_det=300`, `agnostic_nms=False`. Record it.

## 4. Confidence threshold selection

1. Run predictions on the **validation** split at a very low confidence (e.g. 0.001), `iou=0.7`,
   `max_det=300`.
2. For each candidate threshold in 0.05..0.95 (step 0.01 or 0.05), compute validation P/R/F1 using
   the matching procedure above.
3. Select the threshold maximizing validation F1. Tie-break: prefer the higher threshold (fewer
   false positives) unless a documented alternative is chosen.
4. Record `selected_threshold`, the validation sweep table, and the objective in
   `model_metrics.json`.
5. Freeze the threshold. Do not change it after seeing test results.

If the target metrics are not met, document bottlenecks (small objects, label noise, domain shift,
class imbalance, resolution) instead of changing the test split.

## 5. Test evaluation

1. Load the frozen `best.pt`.
2. Evaluate on test with the frozen threshold and fixed NMS settings; compute test P/R/F1.
3. Run full-sweep test mAP50 and mAP50-95 via `model.val(split="test")` (or an equivalent validated
   evaluator). Record its confidence/NMS settings.
4. Compute per-source and per-country fixed-threshold P/R/F1 using `split_manifest.csv` metadata.
5. Save confusion matrix, PR curve, F1 curve, and example detections/FP/FN.
6. Report training/validation and test results separately and clearly.
7. Run the same evaluation on the independent test tier before making any generalization claim.

Test is evaluated once for the final model. If a code bug invalidates the result, fix it, document
the bug, and re-run; report the correction honestly.

## 5a. External reference measurement (replaces E00)

D-032 retired the HRP4K E00 baseline. The external HF YOLOv8s checkpoint was measured with this same
protocol on the Smartathon split: threshold 0.35 selected on val, then one test run (F1 0.813,
mAP50 0.840, mAP50-95 0.564). Its training data may overlap the test split, so the number is an
optimistic reference, **not** a project result and not a clean holdout estimate. Details in
`docs/EXPERIMENT_TRACKING.md` §2b.

E01 is the first checkpoint trained on the Smartathon-only split. Its validation-selected threshold
and single test evaluation are recorded in `docs/EXPERIMENT_TRACKING.md` §3.

## 5b. Validation error analysis

Diagnostics run on **validation only**, never on test:

```powershell
python training\scripts\analyze_val_errors.py `
  --weights models\best.pt --data data\processed --threshold 0.29 `
  --output data\audit_e01\val_error_analysis.json
```

It reports recall per ground-truth box size, how many misses are recoverable by a lower operating
point versus not detected at all, and how false positives split into background / near-object /
duplicate. The script refuses any split other than `val`. Reading the test split again to explain
errors would turn the single frozen evaluation into an iterative one, so test is left alone; the
result is quoted as-is even when the diagnosis is uncomfortable.

## 6. Required report content

- Overall P/R/F1 at frozen threshold, mAP50, mAP50-95.
- Validation metrics and selected threshold.
- Per-source dataset metrics; per-country metrics where metadata exists.
- Confusion matrix, PR curve, F1-confidence curve.
- Examples: true positives, false positives, false negatives (with source).
- NMS config, image size, model variant, dataset version, threshold.
- Honest statement if targets (>=0.85 each) were not met, with diagnosed bottlenecks.

## 7. Application metrics ≠ model metrics

The app reports per-request timings and per-video frame statistics (processed frames, frames with
detections, pipeline FPS). These are runtime statistics. A pothole visible in consecutive frames is
not a unique object; frame detections must not be presented as a unique pothole count.

## 8. Implementation references

- Colab: training and threshold selection call `training/scripts/evaluate_detections.py`; the notebook
  does not carry its own copy of the matcher.
- Backend: inference uses a single confidence threshold at runtime; it does not re-evaluate model
  accuracy.
- `model_metadata.json` may contain the actual evaluation output; the UI displays it verbatim.
