# Experiment Tracking

## 1. Naming

`E<number>_<model>_<imgsz>_<short-purpose>`

Examples:
- `E01_yolo26m_640_smartathon`
- `E02_yolo26m_1280_resolution` (optional)
- `E03_yolo26l_640_capacity` (optional)

The run name is set in the notebook configuration cell and used for the Colab run folder and the
`training-results/` export directory.

Fixed experiment IDs:

| ID | Meaning | Weights produced |
|---|---|---|
| E01 | Main fine-tune from official `yolo26m.pt` on Smartathon train | Yes |
| E02 | Optional resolution probe from the E01 winner | Yes |
| E03 | Optional capacity probe (`yolo26l.pt`) | Yes |
| E04 | Data probe: dataset v2 pool (Smartathon + HRP4K train/valid), `yolo26m.pt`, frozen Smartathon val/test (D-036) | Rejected (D-037); E01 final (D-038) |
| E05 | Conditional capacity probe on the v2 pool (`yolo26l.pt`), only if E04 passes its gate | Not authorized; E01 final (D-038) |

E00 (external HRP4K checkpoint) and the mixed-data E01/E02 were retired by D-032 and D-033.

E04 changed the training pool only (D-036); the Smartathon val/test tiers stayed frozen bit-identical,
so its val F1 is directly comparable to E01's 0.70994. The gate was val F1 ≥ 0.73 at a threshold
re-frozen from the new validation sweep. E04 measured 0.7001, so it is rejected and E05 is not
authorized (D-037).

**Delivered model:** E01 (`E01_yolo26m_640_smartathon`, SHA-256 `a0f59327…d637`) is final (D-038). No
further training is planned.

## 2. Required record per experiment

| Field | Example |
|---|---|
| Run name | E01_yolo26m_640_smartathon |
| Date / owner | 2026-12-13 / name |
| Base checkpoint | official `yolo26m.pt` (Ultralytics COCO) |
| Base checkpoint SHA-256 | measured in `base_checkpoint.json` |
| Ultralytics / PyTorch / CUDA | recorded automatically |
| GPU | Tesla T4, 15.6 GB |
| Peak VRAM allocated / reserved | actual values |
| Dataset version | Smartathon verified export, D-032 |
| Split manifest | `split_manifest.csv` SHA-256 |
| Manifest deviation from 70/15/15 | none: 70.0 / 15.0 / 15.0 |
| Balance config | none (single source) |
| Seed | 42 |
| imgsz / batch / epochs | 640 / -1 / 60 |
| Optimizer / lr0 | AdamW / 0.001 |
| Patience / AMP / cache | 15 / True / False |
| Validation P/R/F1 @ threshold | actual values |
| Validation threshold | selected on validation only |
| Test P/R/F1 @ frozen threshold | actual values |
| Test mAP50 / mAP50-95 | actual values |
| Per-source metrics | actual values (one source: Smartathon) |
| Inference time per source | actual values |
| Notes / failure modes | OOM, weak small-pothole recall, false positives on texture |
| Decision | keep / reject / follow-up |

Use `experiment_config.json` and `model_metrics.json` from the notebook as the machine-readable
source. Add a human note in this repository (e.g. `docs/experiments/E01.md`) only if the user wants a
persistent record; do not invent values.

## 2a. Frozen split of record

The dataset was frozen with:

```powershell
python training\scripts\create_dataset_split.py `
  --manifest data\staging\manifest_smartathon.csv --output data\processed --seed 42 `
  --duplicate-report data\audit\duplicates_all.json
```

| Field | Value |
|---|---|
| `split_manifest.csv` SHA-256 | `738a251ae74ab4d0628780ba9c3d6c19f63af5dca484ecbd39c1a4b30abb0a10` |
| Source manifest SHA-256 | `30120a581b011ecd6451045b8fc6299c6823c796ca63af6e8c40db8e7389238f` |
| Seed | 42 |
| Images | 9,235 (train 6,464 / val 1,386 / test 1,385) |
| Boxes | 23,697 (train 16,359 / val 3,718 / test 3,620) |
| Test sources | Smartathon only (D-032) |
| Negatives | none |
| Train cap | none |
| Ratios | 70.0 / 15.0 / 15.0 |
| Cross-split duplicate groups | 0 |

Training inputs are delivered to Colab as a bundle from `prepare_colab_bundle.py`. The bundle holds
the same `split_manifest.csv` (hash re-verified) and the same labels; with `--max-side 1600` only
oversized images are re-encoded, which is recorded in `bundle_report.json` and in each run's
`experiment_config.json`. Two runs are comparable only if the manifest hash **and** the bundle
`max_side` match. See D-029.

Every experiment must reuse this exact manifest. If the data changes, the manifest hash changes and
prior runs are no longer directly comparable — unless only the **training** pool changes while val and
test are pinned bit-identical to this manifest (D-036, E04); that exception still records a different
manifest hash and must be stated next to the results.

## 2b. External reference measurement (not E01)

`Samdutse/pothole-yolov8` (YOLOv8s, 22.5 MB, trained 60 epochs at 640 on the Roboflow
`New-pothole-detection-1` export) was measured once with the shared evaluator on the Smartathon-only
split. Local copy: `models/hf_yolov8s_smartathon.pt`, 22,519,594 bytes, SHA-256
`1067a09d37e4e9081164e6d6da337ad66d8ec7a884a6a194e58703beeee804aa2`. Threshold 0.35 was selected on
val by F1 and then applied to test.

| Metric | Val | Test (frozen 0.35) |
|---|---|---|
| Precision | 0.866 at 0.35 | 0.866 |
| Recall | 0.745 at 0.35 | 0.767 |
| F1 | 0.801 (best of sweep) | 0.813 |
| mAP50 | not computed | 0.840 |
| mAP50-95 | not computed | 0.564 |

**Caveat:** the checkpoint was trained on a Roboflow Smartathon export whose own split is leaky, and
its training images may overlap this test split. The test number is therefore optimistic and is
**not** a clean holdout estimate. It is a reference, not a project result; the model-card claims
(0.816 / 0.518) were not used. Artifacts: `data/audit_hf/`; script:
`training/scripts/eval_external_checkpoint.py`.

## 2c. Artifact layout

Every run exports to `training-results/<RUN_NAME>/`:

```
training-results/E01_yolo26m_640_smartathon/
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

`training-results/` is excluded from Git except for its `.gitkeep`. Weights are large; only the
selected final checkpoint is copied to `models/best.pt`, and only then is `models/model_metadata.json`
written from measured values.

## 3. Comparison table

Maintain a table in the user's notes or a local (non-fabricated) markdown file:

| Run | Val P | Val R | Val F1 | Test P | Test R | Test F1 | Test mAP50 | Test mAP50-95 | Notes |
|---|---|---|---|---|---|---|---|---|---|
| HF YOLOv8s reference | 0.866 | 0.745 | 0.801 | 0.866 | 0.767 | 0.813 | 0.840 | 0.564 | external, contaminated (R-37) |
| E01 | 0.774 | 0.656 | 0.710 | 0.780 | 0.674 | 0.723 | 0.738 | 0.429 | official yolo26m, Smartathon@640, threshold 0.29 |
| E02 |  |  |  |  |  |  |  |  | optional resolution probe |
| E03 |  |  |  |  |  |  |  |  | optional capacity probe |
| E04 | 0.779 | 0.636 | 0.700 | 0.797 | 0.664 | 0.725 | 0.735 | 0.418 | dataset v2 (HRP4K train/valid), yolo26m@640, val/test frozen; gate failed, E01 final (D-038) |
| E05 |  |  |  |  |  |  |  |  | conditional yolo26l on v2 pool; not authorized (E04 failed) |

E01 row provenance: validation values are the threshold sweep at 0.29 in `threshold_freeze.json`
(F1-optimal on val); test values are `model_metrics.json` at the same frozen threshold, evaluated
once on 1,385 images / 3,620 boxes. Test mAP comes from the project evaluator; the val mAP50 /
mAP50-95 reported by Ultralytics `model.val()` were 0.715 / 0.414 and are **not** directly comparable
with the test mAP columns. Training ran 60 epochs with one resume at epoch 45. The E01 test
P/R/F1/mAP50 are below the PRD research objective of 0.85, so the objective is reported as not met.

Leave cells blank until measured. Never copy validation numbers into test columns, and never paste
a model card's numbers or the contaminated reference into an E01 row.

E04 inputs were built and verified: `data/processed_v2` had 11,560 / 1,386 / 1,385 images (1,699
training negatives, 0 label errors, 0 cross-split groups), manifest SHA-256
`eefc231865070afa337012d8b83e85412dbf52a6b26b5795a724b270cabd3582`, and the bundle resized HRP4K to
max side 1280 (1.78 GB zip). E04 has run and its measured result is in §3d. The v2 processed data,
bundle, and raw HRP4K were removed on 2026-12-16 during cleanup (D-038); the manifest hash and measured
records remain.

## 3a. E01 validation error diagnosis

Run once on the 1,386 validation images with `training/scripts/analyze_val_errors.py`
(`conf` floor 0.01, NMS 0.7, `imgsz=640`, threshold 0.29). The recomputed fixed-threshold counts
(TP 2,439 / FP 714 / FN 1,279) match the notebook's validation sweep exactly. Report:
`data/audit_e01/val_error_analysis.json`; test was not read.

Recall by ground-truth box size (longer side in pixels):

| GT size | GT boxes | TP | Recall |
|---|---|---|---|
| small (< 32 px) | 321 | 98 | 0.305 |
| medium (32–96 px) | 1,352 | 833 | 0.616 |
| large (>= 96 px) | 2,045 | 1,508 | 0.737 |

Where the 1,279 misses go:

| Cause | Count | Share |
|---|---|---|
| Detected at IoU >= 0.50 but below the 0.29 threshold | 868 | 68% |
| Not detected at IoU >= 0.50 at any confidence >= 0.01 | 411 | 32% |

Of the recoverable misses, 409 sit at confidence 0.01–0.10, 116 at 0.10–0.15, 84 at 0.15–0.20,
87 at 0.20–0.25, and 172 at 0.25–0.29. Only that last 172 (13% of misses) is within reach of a small
threshold reduction; the 0.29 operating point is not the main cause of the recall gap. The count is an
upper bound, because a low-confidence detection may already be matched to another box.

Where the 714 false positives go:

| Cause | Count | Share |
|---|---|---|
| Background, IoU < 0.10 with every box | 361 | 51% |
| Near an object, 0.10 <= IoU < 0.50 | 308 | 43% |
| Duplicate of a box already matched | 45 | 6% |

Half of the false positives are at confidence 0.29–0.50, and 435 of 1,386 images (31%) have at least
one. Their size is mostly medium/large (301 and 363), not small speckles.

What this rules out and what it points to:

- Threshold choice is not the lever. F1 at val is flat between 0.20 and 0.40, and only 13% of misses
  are within 0.04 of the frozen threshold.
- Localisation is loose: 43% of false positives are boxes that overlap a real pothole but miss IoU 0.50,
  consistent with mAP50 0.715 vs mAP50-95 0.414. Training longer is unlikely to fix it: mAP50-95 moved
  +0.0014 between epoch 48 and epoch 60.
- Small-object recall is weak (0.305), but the majority of misses are medium/large boxes, so this is not
  only a tiny-object problem.
- 411 misses are never detected at IoU 0.50, so they are either model blindness or unlabeled/loosely
  labeled boxes; that needs a visual spot check on val before any retraining decision.
- Verified negatives would address at most the 361 background false positives, not the 308 near-object
  ones. Box quality comes first.

Audit sample of the 411 never-detected boxes (60 crops at up to 1.7x zoom, full-resolution pixels,
three contact sheets plus `audit_missing_gt_index.csv`):
`data/audit_e01/sheets/audit_missing_gt_01.png` … `_03.png`.

| Ground-truth subset | n | Median side | < 32 px | >= 96 px | Tiny/sliver/giant |
|---|---|---|---|---|---|
| All val boxes | 3,718 | 106 px | 8.6% | 55.0% | — |
| Matched (TP) | 2,439 | 127 px | 4.0% | 61.8% | — |
| Recoverable misses | 868 | 83 px | 14.2% | 44.0% | — |
| Never detected | 411 | 71 px | 24.3% | 37.7% | 15.1% |

The never-detected boxes are visibly biased small, and many of the 60 sampled crops sit on plain
asphalt, a gravel shoulder, a concrete repair, a vehicle shadow, or are too blurred to label. That is a
hypothesis about label noise, not a finding: 85% of those boxes are not structurally implausible
(not < 16 px, not a sliver, not covering > 25% of the image), so they cannot be dismissed by geometry.
Even if all 411 were removed as noise, recall would rise only to 0.738 against 3,307 remaining boxes,
so labels are not the main limiter; detection and localisation quality still are.

### 3b. Blind label audit (val only)

Method: `training/scripts/make_label_audit_sheets.py` draws only the ground-truth outline, hides the
filename, and shuffles two strata — 60 uniformly random boxes and 60 boxes no prediction touches at
IoU 0.50 — into 120 tiles (seed 42). Verdicts are `P` clear pothole, `A` ambiguous, `N` clearly not a
pothole, `B` pothole present but the box is wrong, `U` unreadable. Only `N`/`B` count as evidence of
a bad label.

First pass (assistant, single rater, 320 px tiles; `audit_blind_verdicts.csv`,
`data/audit_e01/label_audit.json`):

| Stratum | Judged | P | A | N | U | Flagged (N+B) |
|---|---|---|---|---|---|---|
| Random | 58 | 16 | 27 | 15 | 2 | 25.9% (95% 16–38) |
| Never detected | 48 | 7 | 29 | 12 | 12 | 25.0% (95% 15–39) |

The flag rate is the same in both strata, so the hypothesis that never-detected boxes are
disproportionately mislabelled is **not supported**. The real difference is readability: 20% of the
never-detected tiles are unjudgeable versus 3% of the random ones. The combined prevalence estimate
was 25.8%.

That estimate did **not** survive the reliability check. A human spot check of 30 randomly drawn tiles
(`audit_spotcheck_verdicts.csv`) agreed on 11/30 tiles (37%), Cohen's kappa 0.12, and kappa on the
binary flagged/clean decision 0.00 — chance level. The disagreement is systematic, not random: the
human used `B` (pothole present, box wrong) on 9 of 30 tiles where the assistant wrote `A` or `P`, and
flagged 12/30 against the assistant's 5/30.

**The 25.8% prevalence is withdrawn.** It was one rater on a 320 px contact sheet, and the second
rater does not reproduce it. What survives is narrower: only 3 of 30 tiles were judged "clearly not a
pothole", so phantom boxes look rare, while 9 of 30 were judged "pothole present, box wrong" — which is
consistent with the 308 near-object false positives and the mAP50 0.738 -> mAP50-95 0.429 gap. Box
geometry, not invented boxes, is the dominant defect the audit found.

The replacement two-question protocol is reported in §3c. Test is never read here; the frozen test
evaluation is unchanged.

### 3c. Two-question label audit

Replacement protocol: 40 uniformly sampled val boxes (`audit_protocol2_*`), one rater (the project
owner), 400 px crops. Question 1 asks whether a pothole is in the crop at all (`Y`/`N`/`U`); question 2
asks whether the drawn box covers it (`F` full, `P` partial, `M` misplaced). 8 tiles were unreadable and
are excluded from the denominators.

| Answer | n | Rate |
|---|---|---|
| pothole present (`Y`) | 31 | 96.9% of decided |
| no pothole (`N`) | 1 | 3.1% (95% 0.6–15.7) |
| box covers fully (`F`) | 7 | 22.6% of `Y` |
| partial (`P`) | 21 | 67.7% of `Y` |
| misplaced (`M`) | 3 | 9.7% of `Y` (95% 3.3–24.9) |

Phantom labels are rare, so the "the labels are invented" explanation for E01's 0.723 is rejected —
the earlier 25.8% came from the five-code sheet and does not survive either check. Box geometry is the
dominant label defect: only 23% of boxes fully contain their pothole, 68% are partial, and 10% are
misplaced. The misplaced rate (9.7%) is close to the near-object false-positive share
(308 / 3,718 = 8.3%), which is the mechanism that costs precision and mAP50-95; the 68% partial rate is
the likely cause of the mAP50 0.738 to mAP50-95 0.429 gap. Unboxed potholes (missing annotations) were
not recorded, so that rate is still unmeasured.

Caveat: one rater, 40 boxes, so the intervals are wide and no kappa exists for this protocol. Fixing
box geometry means a new manifest and a new frozen test, and it would not by itself reach 0.85.

### 3d. E04 outcome (dataset v2)

E04 ran the fixed recipe on the dataset v2 pool: 60 epochs, `yolo26m.pt`, 640 px, seed 42, AutoBatch,
on a Tesla T4 (14.6 GB; peak 3.07 GB allocated, 3.81 GB reserved). It ran in two sessions with one
resume at epoch 51 (`results.csv` time resets there); 60/60 epochs completed. AutoBatch resolved to
batch 5 in both E01 and E04 (read from each checkpoint's `train_args`), so batch size is not a
confound. The manifest hash matched the split of record (`eefc…3582`), base checkpoint
SHA-256 `401cea9a…d0b7`, `best.pt` SHA-256 `a8b06a6a…3610`. The validation sweep was re-frozen at
0.31 (F1-optimal on val) and test was evaluated once.

| Metric | E01 (Smartathon) | E04 (v2) | Delta |
|---|---|---|---|
| Val P | 0.7735 | 0.7794 | +0.0058 |
| Val R | 0.6560 | 0.6356 | −0.0204 |
| Val F1 | 0.7099 | 0.7001 | −0.0098 |
| Test P | 0.7802 | 0.7974 | +0.0172 |
| Test R | 0.6738 | 0.6644 | −0.0094 |
| Test F1 | 0.7231 | 0.7248 | +0.0017 |
| Test mAP50 | 0.7378 | 0.7354 | −0.0024 |
| Test mAP50-95 | 0.4293 | 0.4177 | −0.0115 |

Counts: val 3,718 GT / 3,032 predictions / TP 2,363 / FP 669 / FN 1,355; test 3,620 GT / 3,016
predictions / TP 2,405 / FP 611 / FN 1,215. E04's own recorded figures are
0.779354 / 0.635557 / 0.700148 on val and 0.797414 / 0.664365 / 0.724834 on test, with mAP50 0.73535
and mAP50-95 0.417739.

The extra 5,096 images (including 1,699 negatives) did not improve the comparable metric: val F1 fell
0.0098 below E01, and test mAP50-95 fell 0.0115. The +0.0017 test F1 is not supported by validation
and is far too small to treat as a gain. Precision rose while recall fell, but the frozen test tier has
no negatives, so the precision change cannot be credited to the 1,699 negative images, and the
empty-road false-positive rate remains unmeasured.

The pre-registered gate was val F1 ≥ 0.73. E04 measured 0.7001, so it is rejected and E05 (`yolo26l`
on v2) is not authorized. `models/best.pt` remains E01. Metric/config records remain in
`training-results/E04_yolo26m_640_v2/`; its weights and curves were removed in the 2026-12-16 cleanup.

## 4. Comparison rules

- Compare runs only with the same frozen split manifest.
- Change one major factor at a time when possible.
- Report per-source results, not only aggregates; a gain on one dataset can hide a regression.
- Do not use test metrics to choose the threshold, augmentations, model, or epoch.
- Re-run the final test evaluation once the model is frozen. If a bug is found, document it and
  re-evaluate once after fixing; report both clearly.
- Keep artifacts (metrics JSON, curves, configs) with the run name.

## 5. Reproducibility checklist

- [ ] `split_manifest.csv` hash matches previous runs.
- [ ] Seed and deterministic settings documented.
- [ ] Environment versions saved.
- [ ] Dataset version/source snapshot documented.
- [ ] Confidence threshold selected on validation and frozen before test.
- [ ] NMS settings recorded.
- [ ] All metrics are actual outputs.
