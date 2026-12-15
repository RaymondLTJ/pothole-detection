# Checkpoint Analysis — `dronefreak/hrp4k-yolo26m`

**Status: reference only.** D-033 retired this checkpoint as the E01 starting point; E01 now starts
from the official `yolo26m.pt` COCO weights. Nothing in this document is a project result, and the
checkpoint is not shipped. The analysis is kept because it records why it was not trusted.

Analysis of the external checkpoint that was originally proposed as the starting point for the
fine-tuning program. Everything below was read directly from the artifact or the Hugging Face dataset
card. Where a number comes from a model card claim rather than a re-run evaluation, it is labelled as
such.

## 1. Summary

The artifact is a genuine single-class YOLO26 **detection** model. It was considered as a fine-tuning
warm start and as an E00 baseline, then retired (D-033). It is **not** a validated production model:

- It was trained on an incomplete HRP4K V1.00 archive that contained only ~54% of the advertised
  training images.
- Its reported test metrics were produced on an HRP4K test split that is not leakage-free relative
  to the model's own development process.
- It carries AGPL-3.0 terms.

## 2. Verified artifact facts

| Property | Value | How verified |
|---|---|---|
| Repository | `dronefreak/hrp4k-yolo26m` | Hugging Face file listing |
| File | `best.pt` | downloaded and loaded |
| Task | `detect` | `YOLO(path).task` |
| Architecture | `DetectionModel`, scale `m` | checkpoint model object |
| Parameters | 21,774,430 | checkpoint model object |
| Classes | `nc=1`, `names={0: 'pothole'}` | checkpoint model object |
| File size | 44,272,921 bytes | filesystem |
| SHA-256 | `8f4d95794eb0056fb78e39c34afaf773ebe154dde86f6aba9edaed3722a44a00` | `sha256sum` |
| Ultralytics version at training time | `8.4.153` | checkpoint `version` key |
| License | `AGPL-3.0 (https://ultralytics.com/license)` | checkpoint `license` key |
| Training codebase | `dronefreak/DetectionBench` @ `fe8a38f0b4da71f790eb742918b0d38eecc1e006` | checkpoint `git` key |
| Runtime compatibility | loads and predicts under Ultralytics `8.4.234` | local smoke test, CPU |

The model loads and runs. A blank-image prediction returns an empty detection set, which is the
expected behaviour for a valid single-class detector on an empty frame.

## 3. Training configuration recovered from the checkpoint

`train_args` stored inside `best.pt`:

| Parameter | Value |
|---|---|
| Base weights | `yolo26m.pt` (official COCO-pretrained) |
| Epochs | 150 |
| Image size | 1536 |
| Batch | 2 |
| Optimizer | AdamW |
| `lr0` | 0.001 |
| Seed | 0 |
| Patience | 30 |
| AMP | true |
| `cos_lr` | true |
| `close_mosaic` | 15 |
| `deterministic` | true |

Epochs actually completed: 82. Best validation mAP50 was `0.50401` at epoch 62.

Note that this is a 1536px, batch-2 configuration. Our planned default is 1024px. The base model was
therefore trained at *higher* resolution than the plan's first experiment, which is a reason E03
(resolution sweep) matters more than usual, and a reason not to assume that fine-tuning at 1024 is
strictly better than the base.

## 4. Reported metrics — three distinct tiers

These must never be mixed together.

### 4.1 Stored validation metrics (from `ckpt["train_metrics"]`)

Produced by the checkpoint author's own validation run.

| Metric | Value |
|---|---|
| Precision | 0.58726 |
| Recall | 0.45323 |
| mAP50 | 0.49588 |
| mAP50-95 | 0.26726 |
| val box loss | 1.8731 |
| val cls loss | 1.90492 |

### 4.2 Best value in the training log (`results.csv`)

| Metric | Value |
|---|---|
| Best validation mAP50 | 0.50401 @ epoch 62 |

This is the "best epoch" selection metric. It is expected to be slightly higher than the final
`train_metrics` snapshot.

### 4.3 Model card claims (test split) — **UNVERIFIED**

| Metric | Claimed value |
|---|---|
| mAP50 | 51.62 |
| mAP50-95 | 29.83 |
| Precision | 57.33 |
| Recall | 49.89 |
| F1 | 53.35 |

These have not been reproduced. They are recorded here for provenance only and must not be quoted
as our results. The planned E00 that would have re-measured this checkpoint was retired (D-032,
D-033); no measurement of it exists, so no comparison against it may be made.

## 5. Training data provenance and the V1.00 completeness gap

The checkpoint was trained on an HRP4K snapshot that is **incomplete**.

| Split | Images present | Boxes | Empty label files |
|---|---|---|---|
| train | 2,286 | 2,790 | 789 |
| validation | 900 | 1,037 | 300 |
| test | 900 | 921 | 300 |
| total | 4,086 | 4,748 | 1,389 |

The archive referenced 4,203 training images but only contained IDs `0`–`2285`. Roughly 46% of the
claimed training set was missing.

Two consequences:

1. **The base model has seen far less data than advertised.** Its ceiling is limited by this, which
   was an argument that a pothole-pretrained warm start could help. That argument did not survive the
   dataset reset, and the checkpoint is retired (D-033).
2. **The 789 empty training label files are not verified negatives.** An empty YOLO label file means
   "no boxes recorded", not "reviewed as containing no pothole". Their provenance is unknown. They
   were never treated as background, and HRP4K is excluded from the training dataset (D-032).

HRP4K versions:

| Version | Zenodo DOI | Archive size | Status |
|---|---|---|---|
| V1.00 | `10.5281/zenodo.17522874` | 8,659,158,643 bytes | Incomplete; source of this checkpoint |
| V1.01 | `10.5281/zenodo.21941931` | 12,795,844,822 bytes | Claims the full image set; **counts unverified until audited** |

The HRP4K paper and repository state 6,003 images and 7,217 instances over 1,100 km of road. These
are the dataset authors' figures, not our measurements. Our audit must produce the real numbers for
whatever version is actually downloaded, and no document may assert 6,003 / 7,217 as fact until it
does.

## 6. Leakage analysis

The base model's reported test numbers were computed on the HRP4K test split after the model had
been developed against that dataset. That split is therefore **not an independent test set for this
checkpoint**, even though it is a legitimate frozen benchmark for comparing our own runs to each
other.

Implications:

- This checkpoint is retired (D-033); it is not measured, reported, or shipped, so its leakage no
  longer affects a project comparison.
- Its numbers must never be used as a baseline for a YOLO26 run trained on Smartathon.
- Any claim of generalization to unseen roads requires a separate independent test set assembled
  from sources the model never saw, with group-aware splitting and no near-duplicates against
  training data. No such tier exists.

## 7. Licensing

The checkpoint inherits `AGPL-3.0` from Ultralytics.

- This project uses the weights for local, personal inference only.
- Model weights are not redistributed by this repository, and `.gitignore` excludes them.
- Serving an AGPL-licensed model over a network can trigger source-availability obligations under
  AGPL §13. If this project is ever exposed beyond a local machine, that obligation must be
  reviewed before deployment.
- Training a derived model does not remove the upstream AGPL obligations on the resulting weights.

This is recorded as a standing constraint, not a resolved legal opinion.

## 8. Consequences for the fine-tuning plan

1. The checkpoint is retired as a starting point; E01 starts from official `yolo26m.pt` (D-033).
2. No measurement of this checkpoint exists in this project, and none may be quoted as a baseline.
3. The incomplete V1.00 training set is a real limitation of the checkpoint, but it no longer
   matters: HRP4K is excluded from the dataset (D-032).
4. The resolved plan uses `imgsz=640`, because Smartathon is natively 640x640. A larger size only
   upsamples and would be a separate experiment.
5. HRP4K's empty label files are never treated as negatives, and HRP4K is not used at all.
6. An independent, leakage-free test set from unseen sources is still a separate deliverable.

See `docs/FINETUNING_STRATEGY.md` for the current plan and `docs/TRAINING_ENVIRONMENT.md` for the
runtime configuration.
