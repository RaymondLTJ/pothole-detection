# Dataset Strategy

## 1. Objective

Build a single-class (`pothole` = 0) detection dataset from the verified Smartathon export only
(D-032). The pool is re-split group-aware, with no cross-split duplicate groups, and the test tier is a
frozen Smartathon holdout. The dataset has **no verified negatives** and no independent unseen-source
tier, so false-positive rate on empty road and wide-shot/4K generalization are not measurable with it.

Dataset v2 (D-036) adds HRP4K official train/valid images (including 1,700 verified negatives) to
training only. Smartathon val and test stay frozen so every run remains comparable to E01; HRP4K's
official test partition is not used.

**Annotation quality > dataset size.** Aggregating every available dataset is not a goal.

## 2. Sources and inclusion decisions

| Dataset | Source | Size | Annotations | License | Decision |
|---|---|---|---|---|---|
| HRP4K V1.01 | https://doi.org/10.5281/zenodo.21941931 | **Verified: 6,003 images / 7,217 boxes** (see §2.1) | YOLO + COCO | CC BY 4.0 | Audited. Excluded from E01 (D-032); **train/valid re-admitted for dataset v2** (D-036); official test partition unused |
| Smartathon | https://universe.roboflow.com/smartathon/new-pothole-detection | **Verified: 9,240 images / 23,697 boxes**, single class `Pothole` | Roboflow YOLO export (boxes + 1,094 polygons) | Public Domain | **Only dataset**, included |
| Dib water-filled/dry potholes | https://data.mendeley.com/datasets/tp95cdvgm8/1 | 713 images, 1,152 instances + 2 videos | YOLO TXT + VOC XML | CC BY 4.0 | **Excluded** (D-032) |
| RDD2022 | https://github.com/sekilab/RoadDamageDetector | ~47,420 images | Pascal VOC | CC BY-SA 4.0 per repo | **Excluded** (D-032) |
| Chitale | https://github.com/jaygala24/pothole-detection | ~1,243 images | YOLO TXT | Uncertain for images | **Optional / excluded by default** |
| Zenodo 13334878 | https://zenodo.org/records/13334878 | TBD | TBD | TBD | **Excluded** until object boxes verified |

Notes:
- D-032 narrowed E01's dataset to Smartathon only. **D-036 amends the training pool for dataset v2:**
  HRP4K's official train and valid partitions join Smartathon train, while Smartathon val and test
  stay frozen and HRP4K's official test partition is not used. The v2 pool is therefore 9,235
  Smartathon + 5,103 HRP4K train/valid images; it is not a claim that HRP4K is a second test tier.
- Dib, RDD2022, Chitale, and Zenodo 13334878 remain excluded.
- HRP4K V1.00 (`10.5281/zenodo.17522874`) is **incomplete** and was the source of the base
  checkpoint; V1.01 was the audited copy.
- Smartathon is a Roboflow project that blocks automated fetching, so the export must be downloaded
  manually in a browser. Only classes confirmed as pothole are mapped to `0`; ambiguous classes are
  excluded, never treated as negatives.
- Dib videos are qualitative demos only; no frame-level labels are assumed.
- RDD2022 costs: D40 -> class 0; D00/D10/D20 excluded and reported.
- Chitale: software license may not cover images. Include only if provenance and rights are
  documented; otherwise exclude and record the concern.
- Zenodo 13334878: image-level normal/pothole labels are insufficient for detection training. Exclude
  unless object-level boxes are confirmed.

## 2.1 Measured audit of delivered sources (2026-12-12)

Everything below is measured by the project tooling on the data actually on disk. It replaces the
authors' claims, which were not observations of this copy.

HRP4K V1.01 (`data/raw/hrp4k/`, all 3,840×2,160, 0 corrupted):

| Split | Images | Positives | Verified negatives | Boxes |
|---|---|---|---|---|
| train | 4,203 | 2,803 | 1,400 | 5,259 |
| valid | 900 | 600 | 300 | 1,037 |
| test | 900 | 600 | 300 | 921 |
| **total** | **6,003** | 4,003 | **2,000** | **7,217** |

The measured totals match the paper's 6,003 / 7,217, and the 2,000 empty label files match the
dataset's documented negative count exactly. `build_staging_manifest.py` fails unless that count is
exact, so a silently relabelled copy cannot pass. HRP4K ships official train/valid/test partitions
whose per-split images and boxes match its COCO JSON files.

Smartathon (`data/raw/smartathon/`, all 640×640, 0 corrupted, Roboflow export 2023-01-20 v2):

| Split | Images | Boxes |
|---|---|---|
| train | 6,091 | 15,830 |
| valid | 2,094 | 5,214 |
| test | 1,055 | 2,653 |
| **total** | **9,240** | **23,697** |

Verified classes: exactly one, `Pothole` -> `0`. There are **no** `manhole`, `bache`, `porthole`, or
other classes in this export, so the Smartathon class-review table in §3 has nothing to resolve here.
Five images have empty label files; they are **not** documented negatives and are dropped, never
relabelled.

The export mixes detection boxes with **1,094 segmentation polygons** across 365 label files. A
detection trainer reads every line as `class cx cy w h`, so polygons must be converted first.
`training/scripts/normalize_annotations.py` converts each closed polygon to its tightest
axis-aligned box (all polygons are valid closed loops with non-zero extent) and writes normalized
labels to `data/staging/smartathon_labels/`. Raw labels are never modified. The conversion count is
recorded in `data/audit/normalize_smartathon.json`.

Deduplication findings (`data/audit/duplicates_all.json`, dHash, threshold 6/64):

- Roboflow's own split is leaky: 92 **exact**-duplicate groups straddle Smartathon train/valid/test.
  This is why Smartathon's Roboflow split is discarded and re-split group-aware.
- HRP4K has **no** exact duplicates across its official partitions.
- A small number of HRP4K near-duplicates do straddle partitions (~131 train images, 114 pulled into
  test, 17 into val). They are kept whole and pinned to the strictest partition. See §7.

Resulting frozen split (`data/processed`, Smartathon only per D-032, seed 42, complete-linkage groups):

| Split | Images | Boxes | Negatives |
|---|---|---|---|
| train | 6,464 | 16,359 | 0 |
| val | 1,386 | 3,718 | 0 |
| test | 1,385 | 3,620 | 0 |
| **total** | **9,235** | **23,697** | **0** |

Ratios are 70.0 / 15.0 / 15.0. `cross_split_group_count` is 0. 3,309 Smartathon images have no
trustworthy sequence id and are split at image level, so the split is **not** claimed leakage-free.
The 22 Smartathon images that the old HRP4K-based split excluded are back in this pool. The 5 empty
label files in the export are dropped, never relabelled, so there are no negatives.

Frozen identifiers (`data/audit_smartathon/split_report.json`):

- `split_manifest.csv` SHA-256 `738a251ae74ab4d0628780ba9c3d6c19f63af5dca484ecbd39c1a4b30abb0a10`
- source `manifest_smartathon.csv` SHA-256
  `30120a581b011ecd6451045b8fc6299c6823c796ca63af6e8c40db8e7389238f`
- processed dataset size 0.50 GB (all images are natively 640x640); the Colab bundle uses
  `--max-side 1600`, so no image is resampled (D-029)
- HRP4K's EXIF-orientation defect (D-030) no longer applies to the dataset; Smartathon images carry
  no conflicting orientation tag

Every processed image/label pair was re-validated: 0 missing labels, 0 positive images with an empty
label, 0 negative images with boxes, 0 duplicate originals across splits. Boxes: train 16,359,
val 3,718, test 3,620.

## 3. Class mapping

| Class ID | Name | Source mapping |
|---|---|---|
| 0 | pothole | Smartathon single class `Pothole` |

Only one class is trained. All other RDD categories are excluded and counted in conversion reports.

Mapping is driven by an explicit config file (see `training/configs/dataset_sources.example.json`)
and applied by `training/scripts/map_classes.py`, which emits a report of every accepted and rejected
class label. No mapping happens implicitly.

Smartathon policy:

| Raw label | Action |
|---|---|
| `pothole` | map to `0` |
| `bache` (Spanish for pothole) | map to `0` only after reviewing sample images |
| `porthole` | review; map to `0` only if it is a pothole variant, not a mislabel |
| `-1`, `0`, unnamed index | resolve against the export's `data.yaml`; map only if the name is a verified pothole |
| `object` | review; exclude unless confirmed to be a pothole |
| `manhole` | **excluded**; it is a different road feature |
| anything unresolved | **excluded from training**, reported, never a negative |

## 4. Directory layout

```
data/
├── raw/
│   ├── hrp4k/              # audited, excluded (D-032); not used
│   ├── smartathon/         # manual Roboflow export (only dataset)
│   ├── dib_potholes/       # excluded (D-032)
│   ├── rdd2022/            # excluded (D-032)
│   └── chitale/            # only if approved
├── staging/                # normalized, mapped, one manifest row per image
├── processed/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   ├── data.yaml
│   └── split_manifest.csv
└── audit/
    ├── inspect_<dataset>.json
    ├── validation_<dataset>.json
    ├── duplicates_<dataset>.json
    ├── class_mapping_<dataset>.json
    ├── balance_report.json
    └── split_report.json
```

Raw data is immutable. Processed data is derived. Data files are never committed to Git.

## 5. Preparation pipeline (manual, reproducible)

1. **Download** datasets manually into `data/raw/<dataset>/`.
2. **Inspect** each source:
   `python training/scripts/inspect_dataset.py --source hrp4k --images ... --labels ...`
   (see `--help`; supports YOLO layouts and image-only negatives after explicit flag).
3. **Validate annotations**:
   `python training/scripts/validate_annotations.py --images ... --labels ... --output ...`
   - checks class IDs, normalized coords, width/height, bounds, malformed/empty files,
     missing images/labels
   - distinguishes explicit negatives from missing labels; never silently fixes issues.
4. **Normalize annotation geometry** (only when an export mixes polygons with boxes):
   `python training/scripts/normalize_annotations.py --input data/raw/smartathon --output data/staging/smartathon_labels --report data/audit/normalize_smartathon.json`
   - converts each closed polygon to its tightest axis-aligned box, deterministically
   - never modifies raw labels; writes a conversion report and fails on any unrecognized line
5. **Convert RDD2022 VOC -> YOLO**:
   `python training/scripts/convert_voc_to_yolo.py --annotations ... --images ... --output ...`
   - only D40 is kept, excluded objects reported.
6. **Map classes** to the single `pothole` class:
   `python training/scripts/map_classes.py --config training/configs/dataset_sources.json --source smartathon --labels data/staging/smartathon_labels --data-yaml data/raw/smartathon/data.yaml --output data/staging/smartathon_mapped --audit-output data/audit/class_mapping_smartathon.json`
   - accepts only configured pothole variants, excludes `manhole` and anything unresolved,
     writes `data/audit/class_mapping_<dataset>.json`.
   - an image whose boxes were all excluded is **not** written as an empty label.
7. **Normalize sources** into a staging layout with a source manifest (image, label, source,
   country, group/sequence id if available):
   `python training/scripts/build_staging_manifest.py --raw-root data/raw --output data/staging/manifest.csv --smartathon-labels data/staging/smartathon_mapped`
   - records only what exists; never invents labels or negatives
8. **Deduplicate**:
   `python training/scripts/deduplicate_dataset.py --images data/raw --output data/audit/duplicates_all.json`
   - SHA-256 exact duplicates; perceptual hash near-duplicates; generates review groups, never
     deletes automatically.
   - clusters are **complete-linkage**: every pair inside a group is within the threshold. Earlier
     transitive (union-find) clustering chained unrelated road scenes into one 1,311-image group with
     a max pairwise distance of 42/64; that is fixed and regression-tested.
9. **Create group-aware split**:
   `python training/scripts/create_dataset_split.py --manifest data/staging/manifest_smartathon.csv --output data/processed --seed 42 --duplicate-report data/audit/duplicates_all.json`
   - 70/15/15 target, grouped by duplicate/sequence when metadata exists, seeded (default 42)
   - near-duplicate groups are merged before splitting
   - `--balance-config` applies optional per-source caps at group level, and writes
     `data/audit/balance_report.json`. Any deviation from natural distribution is recorded. The
     current split uses no cap: all 9,235 images are used.
   - writes `data.yaml`, `split_manifest.csv`, `data/audit_smartathon/split_report.json`.
10. **Verify** processed dataset with the inspector/validator and review audit reports.
11. **Build the Colab transfer bundle** (only when training in Colab):
    `python training/scripts/prepare_colab_bundle.py --source data/processed --output data/colab_bundle --max-side 1600 --zip data/colab_bundle.zip --report data/audit/colab_bundle.json`
    - copies (or hardlinks, for unchanged files) `split_manifest.csv`, `data.yaml` and every label,
      then hash-checks them
    - re-encodes only images whose long side exceeds `--max-side`; `--max-side 0` copies pixels
    - ignores EXIF orientation so stored pixels and label coordinates stay aligned (D-030)
    - writes `bundle_report.json` so the notebook can prove which split it trained on (D-029)

    Measured build on 2026-12-12 for the Smartathon-only split (D-032): 9,235 images (train 6,464 /
    val 1,386 / test 1,385), 0 resized because every image is 640x640, 9,235 byte-identical copies,
    18,470 hardlinked files, largest side 640, bundle 0.50 GB, zip 0.51 GB (18,473 entries, matching
    the folder exactly). The val split re-validated inside the bundle: 1,386 images, 3,718 boxes,
    0 errors. `split_manifest.csv` hash in the bundle equals the split of record
    (`738a251a...bb0a10`).

## 6. Negative sample policy

Smartathon provides **no verified negatives**, so the dataset contains none. The 5 images with empty
label files are dropped rather than treated as background.

Negatives are allowed only when a source explicitly identifies the image as containing no pothole and
the image was reviewed as such. Never infer negatives from:
- missing label files,
- parse failures,
- unlabeled test splits,
- untrusted public test images.

For YOLO, a confirmed negative is represented by an empty label file **and** an explicit manifest flag
`is_negative=true`. The tooling requires the flag; an empty file alone is treated as "empty label"
unless confirmed.

**Consequence:** precision on this test set measures false positives on pothole-containing images only.
It does not measure the false-positive rate on empty road. That rate must not be claimed until a
separate verified negative set exists.

## 7. Deduplication and leakage prevention

- Exact duplicates: SHA-256 of file bytes.
- Near-duplicates: perceptual hash (dHash/pHash via Pillow), Hamming distance threshold configurable
  (default 6/64). Optionally compare aspect-normalized sizes.
- Duplicate groups are merged into clusters. Groups are assigned wholly to one split.
- Near-duplicate clusters are **complete-linkage**: every pair inside a cluster is within the
  threshold. Transitive chaining is rejected because it merges unrelated scenes into one giant group.
- Diffs from the same video or burst sequence (filename/time metadata) share a group.
- If grouping metadata is absent, the split report must clearly state that random image-level
  splitting may leak near-duplicates and that residual leakage risk is unresolved. Never claim
  leakage-free splitting without evidence.
- The test split is created once, frozen, and recorded in `split_manifest.csv` with the seed.
- **Test composition (D-032):** the test split is a group-aware Smartathon holdout (1,385 images,
  3,620 boxes). It measures close-up 640x640 performance only; it does not support a wide-shot or 4K
  generalization claim. 3,309 images have no trustworthy sequence id, so residual near-duplicate
  leakage is possible and the split is not claimed leakage-free.
- Leakage prevention takes priority over exact 70/15/15 ratios. Deviations are reported.
- There is no independent unseen-source tier: Smartathon is used for training, validation, and test.
  Generalization beyond Smartathon is therefore not claimed.

### 7.1 Dataset v2 keeps the frozen tiers bit-identical (D-036)

`create_dataset_split.py --fixed-test-manifest` and `--fixed-val-manifest` reproduce the previous
Smartathon val/test rows exactly before any other group is assigned. The rest of the pool may only
fill train (and val, when val is not frozen). Any row that shares a group with a frozen row but is not
in the frozen manifest is excluded entirely and reported under `excluded_from_fixed_splits`; it is
never trained on (leakage) and never added to the frozen tier (comparability).

Verified on the real data: re-running the split on `data/staging/manifest_smartathon.csv` with both
flags reproduces the D-032 manifest byte-for-byte, SHA-256
`738a251ae74ab4d0628780ba9c3d6c19f63af5dca484ecbd39c1a4b30abb0a10`, with 6,464 / 1,386 / 1,385
images and zero rows moved between tiers.

The v2 staging manifest was `data/staging/manifest_v2.csv` (14,338 rows, SHA-256
`d994cf7bbfb3c16fc23b611dbe1af0e30305bf8f7eaf12561e3a57a6532ea828`; HRP4K official test excluded,
1,700 negatives). The processed copy `data/processed_v2` was built and validated: 11,560 / 1,386 /
1,385, split manifest SHA-256
`eefc231865070afa337012d8b83e85412dbf52a6b26b5795a724b270cabd3582`, 1,699 training negatives, 0
cross-split groups, 0 label errors. Val (3,718 boxes) and test (3,620 boxes) are byte-identical to
D-032. The seven missing rows are HRP4K images whose duplicate group contains a frozen Smartathon
val/test image; they are excluded entirely, never trained on, and listed in
`excluded_from_fixed_splits`. The Colab bundle was `data/colab_bundle_v2.zip` (1.78 GB, HRP4K resized
to max side 1280, 5,096 images re-encoded; labels and manifest unchanged).

E04 trained on this pool and measured val F1 0.7001 against E01's 0.70994 on the same frozen val rows;
test F1 was 0.7248 against 0.7231. It did not improve the frozen metric, failed its pre-registered gate,
and was not promoted (D-037). The processed copy, bundle, staging manifest, and raw HRP4K files were
then removed from disk on 2026-12-16 (D-038); the hashes and audit records above are kept, but the
dataset can only be rebuilt by downloading HRP4K again.

## 8. Data quality risks

- Label noise/size errors in the community export; boxes were validated for geometry, not reviewed
  visually one by one.
- **No negatives:** false-positive rate on empty road is unmeasured.
- **Single domain:** every image is 640x640 close-up, so scale and resolution diversity are absent.
- 3,309 images have no group id; correlated frames may straddle splits.
- Licensing: attribution requirements; do not redistribute datasets in the repo.
- Video frames from the same sequence are highly correlated -> must be grouped.

## 9. Reproduction instructions

```powershell
# Activate the backend venv (contains dataset dependencies)
backend\.venv\Scripts\Activate.ps1

# Validate a processed split (strict, no negatives in this dataset)
python training\scripts\validate_annotations.py `
  --images data\processed\images\val --labels data\processed\labels\val `
  --output data\audit_smartathon\validate_val.json --strict

# Example class mapping report (Smartathon)
python training\scripts\map_classes.py `
  --config training\configs\dataset_sources.json --source smartathon `
  --labels data\staging\smartathon_labels `
  --output data\audit\class_mapping_smartathon.json

# Duplicate scan of the delivered sources
python training\scripts\deduplicate_dataset.py `
  --images data\raw --output data\audit\duplicates_all.json

# Split the Smartathon-only manifest (D-032)
python training\scripts\create_dataset_split.py `
  --manifest data\staging\manifest_smartathon.csv --output data\processed --seed 42 `
  --duplicate-report data\audit\duplicates_all.json
```

See each script's `--help` for exact arguments, and `docs/DATASET_AUDIT_TEMPLATE.md` for go/no-go
criteria.
