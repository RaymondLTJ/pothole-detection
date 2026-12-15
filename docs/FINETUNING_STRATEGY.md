# Fine-Tuning Strategy

Manual, reproducible plan for fine-tuning YOLO26m pothole detection. This document supersedes
`docs/TRAINING_PLAN.md`, which now points here.

Nothing in this repository downloads datasets, launches Colab, or runs training. Every run is
started by the human.

## 1. Objective

Produce one single-class (`pothole` = 0) YOLO26m detection checkpoint, trained from the official
`yolo26m.pt` COCO weights on the Smartathon-only split, with a measured result at a validation-frozen
threshold on the frozen test split. That checkpoint is the only candidate for `models/best.pt`.

The external HF YOLOv8s reference measured F1 0.813 / mAP50 0.840 on this test split, but its own
training split is leaky (R-37), so that number is optimistic. It is a reference point for reporting,
not a bar the project must beat before shipping, and not a project result.

Non-goals:

- Multi-class detection, severity classification, tracking, GPS.
- Beating any published number, including a contaminated reference measurement.
- Maximising dataset size. Split integrity and honest measurement dominate.

## 2. Starting point

Base: official `yolo26m.pt` (Ultralytics COCO checkpoint, `nc=80`), adapted to `nc=1` by the
trainer. Ultralytics fetches it on first use inside the Colab session; the measured SHA-256 is
recorded in that run's `base_checkpoint.json`. AGPL-3.0.

The external `dronefreak/hrp4k-yolo26m` checkpoint is **retired as a starting point** (D-033). Its
provenance and metrics stay documented in `docs/CHECKPOINT_ANALYSIS.md` for reference only. Neither
COCO weights nor the HRP4K checkpoint are ever an inference fallback: the app must return `503` when
`models/best.pt` is absent.

## 3. Data composition

| Source | Role | Included objects | Excluded |
|---|---|---|---|
| Smartathon (verified export) | Core dataset (D-032) | single class `Pothole` → `0` | empty labels, unresolved classes |
| HRP4K V1.01 train/valid | Dataset v2 training pool only (D-036) | single class `Pothole` → `0`, verified negatives | official test partition, unverified classes |

RDD2022 and Dib remain excluded (D-032); HRP4K is used only through its official train and valid
partitions and never as a test tier. Raw files stay on disk. Out of scope unless separately verified:
Chitale, Zenodo 13334878.

Rules that are not negotiable:

- Unlabeled images are never negatives.
- Unresolved classes go to an **excluded** list, not to the negative pool.
- Every mapping decision is emitted in a machine-readable report, not applied silently.

Details of source layout, conversion, and audit steps live in `docs/DATASET_STRATEGY.md`.

## 4. Splits

- 70/15/15 target, group-aware, seed `42`, recorded in `split_manifest.csv`.
- Groups are source sequences / video bursts / reviewed duplicate clusters. A group is never split
  across `train`, `val`, `test`.
- Leakage prevention takes priority over exact ratios. Deviations are reported.
- The test split is created once and frozen. It is reused byte-identically by every experiment, and
  its manifest hash is recorded in each run. The notebook stops if the hash is not the split of
  record, so a stale bundle cannot be trained on by accident.

The dataset is Smartathon only (D-032): 9,235 images split 6,464 / 1,386 / 1,385. The test tier is a
group-aware Smartathon holdout, so every number describes close-up 640x640 images. There are no
negatives, and there is no independent unseen-source tier; wide-shot/4K generalization and empty-road
false-positive rate are not measured and must not be claimed. 3,309 images have no group id, so the
split is not claimed leakage-free.

Dataset v2 (D-036) adds HRP4K train/valid to the training pool only: a measured 11,560 train images,
with the same 1,386 val and 1,385 test rows (1,699 negatives in train). The pool is 5,103 HRP4K plus
6,464 Smartathon, minus 7 HRP4K images that share a duplicate group with a frozen Smartathon val/test
image and are therefore excluded entirely. Both tiers are pinned with
`--fixed-test-manifest` / `--fixed-val-manifest`, so val and test are bit-identical to D-032 and the
val score remains directly comparable. The split manifest hash is
`eefc231865070afa337012d8b83e85412dbf52a6b26b5795a724b270cabd3582`. The processed copy, Colab bundle,
staging manifest, and raw HRP4K files were removed on 2026-12-16 during cleanup; only the hashes and
audit records remain, and rebuilding requires downloading HRP4K again.

E04 trained on this pool. It measured val F1 0.7001 (E01: 0.70994) and test F1 0.7248 (E01: 0.7231),
with test mAP50 0.735 (E01: 0.738) and mAP50-95 0.418 (E01: 0.429). It was never on the promotion path
(D-037), and its data was deleted after the decision to ship E01 (D-038).

## 5. Experiment matrix

One required experiment. Additional runs are only started after E01 has a recorded result.

| ID | Base weights | Data | imgsz | Purpose | Required |
|---|---|---|---|---|---|
| E01 | official `yolo26m.pt` | Smartathon train | 640 | Main fine-tune; produced the current `models/best.pt` | Done (final, D-038) |
| E02 | E01 `best.pt` | identical splits | 1280 | Resolution probe: does upsampling help? Rejected for E01 | Optional, not run |
| E03 | `yolo26l.pt` | identical splits | 640 | Capacity probe on Smartathon only | Optional, not run |
| E04 | official `yolo26m.pt` | dataset v2 train | 640 | Data probe: does HRP4K train/valid plus negatives help? Gate: val F1 ≥ 0.73 | Rejected; E01 final |
| E05 | official `yolo26l.pt` | dataset v2 train | 640 | Capacity probe on the v2 pool, only after E04 passes its gate | Not authorized; E01 final |

The earlier E00 (external HRP4K checkpoint) and mixed-data E01/E02 were retired with the dataset reset
(D-032) and the starting-point change (D-033). There is no controlled "COCO vs pothole-pretrained"
comparison left, because no pothole-pretrained YOLO26 checkpoint is used any more.

E04 changed one variable: the training data. Model, `imgsz`, epochs, seed, val, and test stayed fixed.
Its validation threshold was re-frozen from the new val sweep only, and test was evaluated once.
Measured val F1 0.7001 against the 0.73 gate, so E04 is rejected and E05 is not authorized. Any
future optional run still reuses its baseline's seed and manifest, and changes only one variable.

The delivered model is E01 (`E01_yolo26m_640_smartathon`, D-038). No further run is planned for this
project.

## 6. Training configuration

Starting point, all overridable in the notebook's single configuration cell.

| Parameter | Value | Notes |
|---|---|---|
| Model family | YOLO26 Detection | no YOLO11 / YOLOv8 / RT-DETR |
| Image size | 640 | native Smartathon size; larger only upsamples this dataset |
| Epochs | 50–100 | start at 60; fixed before training, never chosen on test |
| Batch | `-1` (AutoBatch) | explicit value on OOM |
| Optimizer | AdamW | |
| `lr0` | 0.001 | COCO weights to one class at 640 |
| Seed | 42 | |
| Workers | 2 | |
| AMP | on when supported | |
| Cache | false | |
| Patience | 15–20 | |
| NMS | IoU 0.7, `max_det` 300 | fixed for evaluation |

These are starting values, not guarantees of any metric target. Any deviation must be recorded in
that run's `experiment_config.json` and justified in its notes.

## 7. Source balancing

For E01 there is one source, so balancing is a no-op. Dataset v2 has two sources; the default policy is
still to report the natural distribution first, without reweighting. If balancing is ever enabled:

- Caps or sampling weights apply at **group** level, never by duplicating images.
- Balancing changes the manifest, therefore it produces a **new manifest with a new hash**. Runs
  with different manifests are not directly comparable.

Configuration example lives at `training/configs/balance.example.json`.

## 8. Evaluation protocol

One evaluator, used by every experiment: `training/scripts/evaluate_detections.py`.

It reports, per split and per source:

- Fixed-threshold P / R / F1 with one-to-one greedy matching at IoU ≥ 0.50.
- mAP50 and mAP50-95 from a confidence sweep.
- Per-country breakdown where metadata exists.

Threshold is selected on **validation only**, written to a freeze artifact, and reused unchanged for
test. Test is evaluated once per frozen model. The full rules are in
`docs/EVALUATION_PROTOCOL.md`.

The external HF YOLOv8s reference was measured with this protocol before any training (threshold
0.35 on val, one test run). Its number is optimistic because its training data may overlap the test
split (R-37); it is reported next to E01, never substituted for it.

## 9. Promotion criteria

A checkpoint may replace `models/best.pt` only when all of the following hold:

- [ ] Trained on the frozen manifest and the manifest hash is recorded.
- [ ] Threshold selected on validation and frozen before test.
- [ ] Evaluated on the frozen test split with the shared evaluator.
- [ ] Test metrics reported together with the val-selected threshold and the test-domain caveat.
- [ ] The external reference measurement is reported alongside, with its contamination caveat.
- [ ] Artifacts copied under `training-results/<EXP>/`.
- [ ] `models/model_metadata.json` written from actual measured values.

The checkpoint that gets copied is `best.pt` from that run, plus metadata. `last.pt` is never
promoted.

Promotion does not require beating the contaminated reference. It requires an honest, reproducible
measurement on the frozen split; the gap to the reference is reported, not hidden.

## 10. Artifact contract

Each experiment directory under `training-results/<EXP>/` contains:

```
E01_yolo26m_640_smartathon/
├── weights/best.pt
├── weights/last.pt
├── results.csv
├── results.png
├── confusion_matrix.png
├── BoxPR_curve.png
├── BoxF1_curve.png
├── model_metrics.json
├── experiment_config.json
├── base_checkpoint.json
├── threshold_freeze.json
├── environment_versions.txt
├── data.yaml
├── split_manifest.csv
└── bundle_report.json
```

`model_metrics.json` and `model_metadata.json` contain measured values only. Missing fields are
omitted, never invented.

## 11. Failure handling

- OOM: follow the ladder in `docs/TRAINING_ENVIRONMENT.md`, then record the reduced setting.
- Dataset integrity failure: stop. Do not train on a manifest that failed validation.
- Divergence / NaN: record it, restart from the base checkpoint, do not silently lower `lr0` mid-run.
- Interrupted run: with `RUNS_ON_DRIVE=True` the run directory survives a preemption; set
  `RESUME=True` to continue from `weights/last.pt`. The resume is logged as part of the same
  experiment, never as a new one.

## 12. What must never happen

- Training on any split other than `train`.
- Selecting the operating threshold on test.
- Quoting model-card numbers, or the contaminated HF reference, as our result.
- Treating unlabeled images as negatives.
- Reporting a metric that was not produced by the shared evaluator.
- Substituting COCO weights when the pothole checkpoint is missing.
- Claiming wide-shot, 4K, or empty-road false-positive performance from the Smartathon test tier.
