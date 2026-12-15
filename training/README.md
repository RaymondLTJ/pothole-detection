# Training and Dataset Tooling

Manual dataset preparation, a shared evaluator, and the Google Colab fine-tuning notebook. Nothing
here downloads datasets, launches Colab, or trains models automatically.

## Files

```
training/
├── configs/
│   ├── dataset_sources.example.json   per-source class mapping (copy and edit)
│   └── balance.example.json           optional group-level source caps
├── scripts/
│   ├── common.py                      shared helpers
│   ├── inspect_dataset.py             counts, corruption, dimensions, formats
│   ├── validate_annotations.py        strict YOLO validation, negatives handling
│   ├── map_classes.py                 source classes -> single pothole class
│   ├── normalize_annotations.py       polygon -> bbox normalization for mixed exports
│   ├── convert_voc_to_yolo.py         VOC -> YOLO, RDD2022 D40 only
│   ├── deduplicate_dataset.py         SHA-256 + dHash complete-linkage review report
│   ├── build_staging_manifest.py      raw folders -> one auditable manifest CSV
│   ├── prepare_colab_bundle.py        processed dataset -> resized Colab upload bundle
│   ├── make_tooling_zip.py            source-only zip of `training/` for Colab
│   ├── create_dataset_split.py        group-aware split, partitions, balancing
│   ├── evaluate_detections.py         fixed-threshold metrics + mAP + threshold freeze
│   └── analyze_val_errors.py          validation error breakdown (size, misses, false positives)
├── colab/
│   ├── finetune_yolo26m_pothole.ipynb     current workflow
│   └── train_yolov8_pothole.ipynb         historical only, not used
└── README.md
```

Run everything with the backend virtual environment (Python 3.11, Ultralytics `8.4.153`):

```powershell
backend\.venv\Scripts\Activate.ps1
```

## 1. Prepare raw data (manual)

```
data/raw/
├── hrp4k/              # V1.01 (10.5281/zenodo.21941931)
│   ├── train/{images,labels,negatives.txt}
│   ├── valid/{images,labels,negatives.txt}
│   ├── test/{images,labels,negatives.txt}
│   └── {train,valid,test}.json
├── smartathon/         # manual Roboflow export; automation is blocked
│   ├── {train,valid,test}/{images,labels}
│   └── data.yaml
├── dib_potholes/
├── rdd2022/
└── chitale/            # only if rights/provenance are verified
```

Verified counts (2026-12-12): Smartathon 9,240 images / 23,697 boxes, single class `Pothole`,
1,094 polygons converted to boxes; the 5 empty label files are dropped, so the dataset is 9,235
images. HRP4K (6,003 images / 7,217 boxes / 2,000 documented negatives) was audited but is excluded
from the dataset (D-032); its raw files may stay on disk. See `docs/DATASET_STRATEGY.md` §2.

Only Smartathon is used. Do not use the Chitale dataset or Zenodo 13334878 by default. Never treat
unlabeled images as negatives. See `docs/DATASET_STRATEGY.md`.

## 2. Inspect and validate

```powershell
python training\scripts\inspect_dataset.py `
  --images data\raw\hrp4k\train\images `
  --labels data\raw\hrp4k\train\labels `
  --negatives-file data\raw\hrp4k\train\negatives.txt `
  --source hrp4k_train --no-decode `
  --output data\audit\inspect_hrp4k_train.json

python training\scripts\validate_annotations.py `
  --images data\raw\hrp4k\train\images `
  --labels data\raw\hrp4k\train\labels `
  --negatives-file data\raw\hrp4k\train\negatives.txt `
  --output data\audit\validate_hrp4k_train.json
```

Repeat for `valid` and `test`, and for each Smartathon split. `validate_annotations.py` exits non-zero
on errors. Use `--no-fail` only to produce a review report. It never modifies annotations. Confirmed
negatives need an explicit negatives file; HRP4K ships one per split.

## 2b. Normalize polygon annotations

Some Roboflow exports mix segmentation polygons into detection label files. Convert them before
anything reads the labels:

```powershell
python training\scripts\normalize_annotations.py `
  --input data\raw\smartathon `
  --output data\staging\smartathon_labels `
  --report data\audit\normalize_smartathon.json
```

Each closed polygon becomes its tightest axis-aligned box. Raw labels are never modified, and any line
that is not a 5-value box or a closed polygon stops the run.

## 3. Map classes to `pothole`

Copy `training/configs/dataset_sources.example.json` to `dataset_sources.json` and inspect the export
before approving anything.

```powershell
python training\scripts\map_classes.py `
  --config training\configs\dataset_sources.json `
  --source smartathon `
  --labels data\staging\smartathon_labels `
  --data-yaml data\raw\smartathon\data.yaml `
  --output data\staging\smartathon_mapped `
  --audit-output data\audit\class_mapping_smartathon.json
```

- Only classes listed under `map` are accepted.
- `manhole` is excluded; it is a different road feature.
- Classes under `review` stop the run until you either map them or move them to `exclude`.
- An image whose boxes were all excluded is **reported, not written as an empty label**, because an
  empty label is not a confirmed negative.

## 4. Convert RDD2022 D40

```powershell
python training\scripts\convert_voc_to_yolo.py `
  --annotations data\raw\rdd2022\annotations `
  --images data\raw\rdd2022\images `
  --output data\staging\rdd2022 `
  --class-name D40 --class-id 0 --copy-images
```

Only `D40` objects are kept. D00/D10/D20 are counted in `excluded_class_counts`. Country metadata is
preserved in `conversion_manifest.csv`.

## 5. Deduplicate

```powershell
python training\scripts\deduplicate_dataset.py `
  --images data\raw `
  --output data\audit\duplicates_all.json `
  --near-threshold 6
```

Exact SHA-256 duplicates and 64-bit dHash near-duplicates. **No files are deleted.** Clusters are
complete-linkage: every pair inside a group is within the threshold, so unrelated scenes cannot chain
into one giant group. Byte-identical images are never separated. Review the groups visually, then pass
the report to the split script.

If only the clustering rule changed, re-cluster without re-hashing:

```powershell
python training\scripts\deduplicate_dataset.py `
  --recluster-from data\audit\duplicates_scan_raw.json `
  --output data\audit\duplicates_all.json
```

## 6. Build a staging manifest

`build_staging_manifest.py` turns the raw folders into one auditable CSV. It records only what exists
and never invents labels or negatives:

```powershell
python training\scripts\build_staging_manifest.py `
  --raw-root data\raw `
  --output data\staging\manifest.csv `
  --report data\audit\manifest_report.json `
  --smartathon-labels data\staging\smartathon_mapped
```

It fails unless exactly the documented number of HRP4K negatives is found, writes per-split
`negatives.txt` lists, and drops empty Smartathon labels (they are not documented negatives).

For dataset v2 (D-036) keep only HRP4K's official train/valid partitions:

```powershell
python training\scripts\build_staging_manifest.py `
  --raw-root data\raw `
  --output data\staging\manifest_v2.csv `
  --report data\audit\manifest_v2_report.json `
  --smartathon-labels data\staging\smartathon_mapped `
  --hrp4k-splits train,val
```

That run is recorded: 14,338 rows (HRP4K 5,103 + Smartathon 9,235), 1,700 negatives, manifest
SHA-256 `d994cf7bbfb3c16fc23b611dbe1af0e30305bf8f7eaf12561e3a57a6532ea828`, and 900 HRP4K official
test rows excluded.

The split script consumes a CSV with these columns:

```csv
image_path,label_path,source,country,group_id,official_split,is_negative
C:\data\hrp4k\images\0001.jpg,C:\data\hrp4k\labels\0001.txt,hrp4k,China,seq_07,train,false
C:\data\smartathon\images\img1.jpg,C:\data\staging\smartathon\labels\img1.txt,smartathon,,clip_3,,false
```

- Paths can be absolute or relative to the manifest file.
- `group_id` identifies the capture sequence/video/road segment. Leave blank only if unavailable; the
  tool then records the leakage limitation.
- `official_split` is optional. When set, `--preserve-partitions` pins that group to that split.
- `is_negative=true` only for confirmed negatives.
- `country` is optional metadata (RDD2022) kept for per-country reporting.

## 7. Create the split

```powershell
python training\scripts\create_dataset_split.py `
  --manifest data\staging\manifest.csv `
  --output data\processed `
  --seed 42 `
  --duplicate-report data\audit\duplicates_all.json `
  --preserve-partitions `
  --train-val-only-source smartathon
```

Outputs:

```
data/processed/
├── images/{train,val,test}/
├── labels/{train,val,test}/
├── data.yaml
└── split_manifest.csv
data/audit/split_report.json
data/audit/balance_report.json      # only when balancing is enabled
```

- 70/15/15 target by image count, assigned by group with a deterministic fill-ratio scheduler.
- Duplicate groups and source groups are never split across train/val/test.
- `--preserve-partitions` keeps verifiable official HRP4K train/val/test partitions. A group that
  spans partitions is pinned to the strictest one (`test` > `val` > `train`).
- `--train-val-only-source` keeps a source out of test. A train/val-only image that is a near-duplicate
  of a frozen test image is excluded entirely (`excluded_for_test_purity` in the report).
- `--fixed-test-manifest` / `--fixed-val-manifest` take a previous `split_manifest.csv` (or a plain
  list of source images) and reproduce that tier **exactly**, then fill the remaining splits only with
  the other groups. A source added later therefore cannot enter a frozen tier, and the previous score remains
  directly comparable. A frozen image missing from the new manifest aborts the run; a group member
  that is not in the frozen manifest is excluded entirely and listed under
  `excluded_from_fixed_splits`. Combining either flag with `--preserve-partitions` is rejected,
  because an official partition of a new source would enter the frozen tier.
- `--balance-config` applies per-source caps at **group** level. Images are never duplicated, and a
  balanced manifest has a different hash, so it is not directly comparable to an unbalanced run.
- `--overwrite` is required to replace an existing processed dataset.
- `--dry-run` writes only the audit report.

The frozen split for this project is Smartathon only (D-032): 9,235 images at 70/15/15, no negatives,
and the test tier is a Smartathon holdout. See `data/audit/split_report.json`.

> **Note (2026-12-16):** the dataset v2 files (`data/processed_v2`, `data/colab_bundle_v2*`,
> `data/staging/manifest_v2.csv`) and `data/raw/hrp4k` were deleted when E01 was confirmed as the final
> model (D-038). The commands below are kept as the record of how E04 was built; rebuilding requires
> downloading HRP4K again and re-running `build_staging_manifest.py` first.

Rebuilding the manifest with an extra source (D-036) must pass both frozen tiers:

```powershell
python training\scripts\create_dataset_split.py `
  --manifest data\staging\manifest_v2.csv `
  --output data\processed_v2 `
  --seed 42 `
  --duplicate-report data\audit\duplicates_all.json `
  --train-val-only-source hrp4k `
  --fixed-test-manifest data\processed\split_manifest.csv `
  --fixed-val-manifest data\processed\split_manifest.csv
```

The v2 staging manifest was `data/staging/manifest_v2.csv`: HRP4K train/valid only, so its official test
partition cannot enter training. A dry run on it with both tiers frozen measured train 11,560 / val
1,386 / test 1,385 and 1,699 negatives. Train is 7 images below 6,464 + 5,103 because 7 HRP4K images
share a duplicate group with a frozen Smartathon val/test image; they are excluded entirely and listed
in `excluded_from_fixed_splits`. Re-running the same command on the Smartathon-only manifest
reproduces the D-032 hash `738a251ae74ab4d0628780ba9c3d6c19f63af5dca484ecbd39c1a4b30abb0a10` exactly
(0 rows moved).

## 8. Build the Colab transfer bundle

`data/processed` (E01, 0.50 GB) is small because every Smartathon image is natively 640x640. The
dataset v2 copy was 10.87 GB because it included HRP4K's 3,840x2,160 images; it has since been deleted
(D-038). `prepare_colab_bundle.py` produces a bundle that keeps the split intact.

For E01 / Smartathon only:

```powershell
python training\scripts\prepare_colab_bundle.py `
  --source data\processed --output data\colab_bundle `
  --max-side 1600 --zip data\colab_bundle.zip `
  --report data\audit\colab_bundle.json --workers 6
```

For dataset v2 (E04; files deleted, recipe kept for reference):

```powershell
python training\scripts\prepare_colab_bundle.py `
  --source data\processed_v2 --output data\colab_bundle_v2 `
  --max-side 1280 --zip data\colab_bundle_v2.zip `
  --report data\audit_v2\colab_bundle_v2.json --workers 6
```

The measured v2 build resized 5,096 HRP4K images to max side 1280 (JPEG q=92), hardlinked the 9,235
native Smartathon images and all 14,331 label files, and produced a 1.78 GB bundle / 1.78 GB zip. The
split manifest hash is unchanged by resampling.

- `--max-side` re-encodes only images whose long side exceeds the cap. Every Smartathon image is
  640x640, so the E01 build resized 0 images; `--max-side 0` is byte-identical.
- EXIF orientation is ignored while building copies, because the annotations are in stored-pixel
  space; the re-encode drops the stale tag (D-030).
- `split_manifest.csv`, `data.yaml` and every label file are copied verbatim and hash-checked. Files
  that do not need resampling are hardlinked when the filesystem allows it, so building the bundle is
  fast and costs no duplicate disk; a plain byte copy is used when linking fails.
- `bundle_report.json` lands inside the bundle and records `max_side`, whether pixels were resampled,
  the EXIF policy, and the manifest hash. The notebook refuses to train above `max_side` and records
  the bundle in `experiment_config.json`.
- The bundle is a transfer artifact, not a new dataset version (D-029).

Upload `data\colab_bundle_v2.zip` once, to Drive if it is large, and point `DATASET_ZIP` or
`DRIVE_DATASET_ZIP` at it in the notebook (the defaults already name the v2 zip). That zip no longer
exists locally (D-038); for the delivered E01 model the equivalent artifact is
`data\colab_bundle.zip`, built with the Smartathon-only command above.

## 9. Verify processed data

```powershell
python training\scripts\inspect_dataset.py `
  --images data\processed\images --labels data\processed\labels `
  --output data\audit\inspect_processed.json

python training\scripts\validate_annotations.py `
  --images data\processed\images --labels data\processed\labels `
  --output data\audit\validation_processed.json
```

Review `docs/DATASET_AUDIT_TEMPLATE.md` before training.

## 10. Evaluate with the shared evaluator

The evaluator consumes a predictions dump produced by the notebook, and is also usable standalone:

```powershell
python training\scripts\evaluate_detections.py `
  --predictions data\audit\val_predictions.json `
  --split validation `
  --select-threshold `
  --freeze-output training-results\E01\threshold_freeze.json

python training\scripts\evaluate_detections.py `
  --predictions data\audit\test_predictions.json `
  --split test `
  --threshold 0.42 `
  --output training-results\E01\model_metrics.json
```

It reports fixed-threshold P/R/F1 (one-to-one greedy matching at IoU ≥ 0.50), mAP50, mAP50-95, and
per-source / per-country breakdowns. Its mAP values come from its own matching, so they are
consistent across runs but are **not** interchangeable with Ultralytics `model.val()` output.

## 10b. Diagnose validation errors

`analyze_val_errors.py` runs the local weights over the **validation** split and explains where the
fixed-threshold errors come from, without touching test:

```powershell
python training\scripts\analyze_val_errors.py `
  --weights models\best.pt --data data\processed --threshold 0.29 `
  --output data\audit_e01\val_error_analysis.json
```

It writes the prediction dump and a JSON report with recall per ground-truth box size (longer side
&lt;32 / 32–96 / ≥96 px), misses split into "detected below the frozen threshold" versus "not detected
at all", and false positives split into background, near-object, and duplicate. The script refuses any
split other than `val`; test metrics stay the single frozen evaluation.

## 10c. Audit labels blindly

`make_label_audit_sheets.py` builds contact sheets for a label review of the **validation** split. Only
the ground-truth outline is drawn: no prediction, no filename, and the sampled strata are shuffled, so a
reviewer cannot tell a model miss from an ordinary box.

```powershell
python training\scripts\make_label_audit_sheets.py --per-stratum 60
```

It writes `data/audit_e01/sheets/audit_blind_01..06.png`, an index CSV mapping each tile to its image and
box, and an empty verdict CSV with five codes: `P` clear pothole, `A` ambiguous, `N` clearly not a
pothole, `B` pothole present but the box is wrong, `U` unreadable.

```powershell
python training\scripts\summarize_label_audit.py `
  --verdicts data\audit_e01\sheets\audit_blind_verdicts.csv `
  --verdicts data\audit_e01\sheets\audit_blind_verdicts_assistant.csv
```

The summary reports the flagged rate per stratum (the `random` stratum estimates prevalence, the
`never` stratum covers boxes no prediction touched), Wilson intervals, a label-noise estimate that
recombines both rates with the real stratum sizes, and Cohen's kappa between two passes. Only `N` and
`B` count as evidence of a bad label; `A` and `U` do not. Test is never read.

A 30-tile spot check against those five codes failed the reliability check (exact agreement 37%,
kappa 0.12, flag kappa 0.00), so the five-code prevalence was withdrawn (see
`docs/EXPERIMENT_TRACKING.md` §3b). The replacement asks two separate questions per box, which removes
the ambiguous boundaries between "ambiguous", "wrong box", and "not a pothole":

```powershell
python training\scripts\make_label_audit_sheets.py `
  --uniform 40 --seed 2026 --prefix audit_protocol2 `
  --tile 400 --cols 3 --rows 5 --verdict-schema two

python training\scripts\summarize_label_audit.py --schema two `
  --verdicts data\audit_e01\sheets\audit_protocol2_verdicts.csv
```

`present` is `Y`/`N`/`U` (is a pothole in the crop?), `cover` is `F`/`P`/`M`/`-` (does the drawn box
cover it fully, partially, or is it misplaced?), `others` counts further potholes visible in the crop
with no box of their own. A phantom box is `present=N`; a geometry error is `present=Y` with `cover`
`P` or `M`; a missing annotation is `others >= 1`. If a sheet predates the `others` column, `others=2`
in the `note` column is read the same way. `U` is excluded from the denominator because "cannot see"
is not evidence about the label.

## 11. Fine-tune in Colab (manual)

1. Build the transfer bundle (§8) and the tooling zip:

   ```powershell
   python training\scripts\make_tooling_zip.py --output dist\colab_tooling.zip
   ```

   The zip holds `training/` and `AGENTS.md` only: no data, weights, tests, caches, local configs, or
   superseded YOLOv8/YOLO11 notebooks.
2. Upload both zips to Drive or directly to Colab; set `TOOLING_ZIP`, and `DATASET_ZIP`, or
   `USE_DRIVE` plus `DRIVE_DATASET_ZIP`.
3. Open `training/colab/finetune_yolo26m_pothole.ipynb`.
4. Select a GPU runtime (T4 or L4).
5. Edit the single configuration cell: paths, `EXPERIMENT`, `IMGSZ`, `BATCH`, `EPOCHS`.
6. Run in order: environment → dataset integrity → sample review → base weights → train the configured
   experiment (`E04_yolo26m_640_v2`) → frozen-threshold evaluation.
7. Each experiment selects its threshold on validation, freezes it, then evaluates test once.
8. Export artifacts to `training-results/<EXPERIMENT>/` and copy them off the runtime.
9. Copy the winning `weights/best.pt` to `models/best.pt`, and `model_metadata.json` to
   `models/model_metadata.json`.

See `docs/FINETUNING_STRATEGY.md`, `docs/TRAINING_ENVIRONMENT.md`, `docs/EVALUATION_PROTOCOL.md`, and
`docs/EXPERIMENT_TRACKING.md`.

## 12. Tooling tests

```powershell
backend\.venv\Scripts\python.exe -m pytest training\tests -q
```

Fixtures cover inspection, validation, class mapping, VOC conversion, annotation normalization,
manifest building, duplicate detection, group-aware splitting with partition preservation and
balancing, the Colab transfer bundle, the evaluator, and notebook structure. Tests do not use real
datasets and do not measure model accuracy.
