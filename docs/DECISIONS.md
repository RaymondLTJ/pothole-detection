# Decisions

## D-001 — Modular monolith, no database
A single FastAPI process with routers/services and local files. Job state is in memory. This matches
one local user, avoids operational overhead, and is explicitly allowed. Restart clears jobs.

## D-002 — Single-class model (`pothole` = 0)
Training and app assume one class. RDD2022 non-D40 classes are excluded. The model loader verifies a
class named `pothole` exists; it does not silently remap arbitrary classes.

## D-003 — No model fallback
If `models/best.pt` is missing or invalid, the app starts but inference returns 503 and the UI shows
unavailability. Never substitute `yolov8n.pt`/COCO weights, which would produce meaningless classes.

## D-004 — One model instance + serialized inference
Load once during lifespan; guard `predict` with a `threading.Lock`. Local GPUs/CPUs are small; serial
inference prevents memory spikes. Video jobs use a single worker by default (`VIDEO_WORKERS=1`).

## D-005 — In-memory job manager, HTTP 202
Video uploads return a job ID immediately. A `ThreadPoolExecutor` processes frames sequentially. This
keeps requests responsive without a broker/database. Progress is estimate-based when frame count is
unknown.

## D-006 — Output files served through a constrained endpoint
`/api/v1/files/outputs/{filename}` validates name pattern and resolved path. Avoids exposing a static
directory and path traversal. `download=true` sets attachment disposition.

## D-007 – Video output format

**Superseded by D-040 (2026-12-17):** `mp4v` is not browser-playable; output is now H.264.
Always MP4 (`mp4v` fourcc first, `avc1` fallback). Preserve source FPS (sane 1–120 clamp) and frame
dimensions. If no codec works, the job fails with a clear error; no silent corrupt output.

## D-008 — Runtime threshold/image size
Config defaults (`CONFIDENCE_THRESHOLD`, `IMAGE_SIZE`) can be overridden per request (0.01–0.99,
image size multiple of 32 from 256–1536). The UI exposes both. This is runtime inference config
only and does not alter evaluation.

## D-009 — Dataset splits are copy-based
Processed splits are materialized as copies (not symlinks) for Windows/Colab portability. Filenames
are made unique with a short content/path hash. The manifest is the source of truth.

## D-010 — Grouping and duplicates
Duplicate report groups can be merged into split groups via `--duplicate-report`. Missing grouping
metadata is reported as a limitation; the tool never claims leakage-free splitting without evidence.

## D-011 — Confirmed negatives only
Negative images require explicit provenance (`is_negative=true` in the manifest or negatives list).
Empty/missing/parse-failed labels are not automatically negative.

## D-012 — Evaluation threshold frozen from validation
Threshold selected by validation F1, stored in metadata, reused for test. mAP is swept separately.
Fixed-threshold P/R/F1 uses one-to-one IoU>=0.5 greedy matching. Test data is never used for tuning.

## D-013 — Frontend without a UI framework
React + TypeScript + Vite + hand-written CSS. Keeps the bundle small and the UI easy to audit. No
Redux; local state plus hooks is sufficient.

## D-014 — Tests mock weights; integration separate
Automated tests use a deterministic fake model to exercise upload/validation/rendering/job logic.
Real-weight tests require the user's `best.pt` and are not claimed as run. Mock tests are not model
evaluation.

## D-015 — Python 3.11 target, tested on available runtime
Project targets Python 3.11. The development machine currently has Python 3.14 only; code avoids
3.12+-only syntax, and the environment check reports the mismatch. Install 3.11 for the supported
configuration.

## D-016 — Local binding and CORS
Default host `127.0.0.1`. CORS allows the Vite dev origins only. Production is same-origin when
FastAPI serves the built frontend.

## D-017 — Retention
Outputs default to 24h retention, uploads purged at startup if older than 24h, and video input is
deleted after processing. Configurable; documented to avoid surprise deletion.

## D-018 — YOLO26 supersedes YOLOv8
The project targets Ultralytics YOLO26 Detection only. The delivered base checkpoint is a real YOLO26m
single-class pothole detector, so a YOLOv8-only rule would exclude the artifact the project is built
around. The previous YOLOv8 notebook remains on disk as historical reference but is not referenced by
tests or documentation. The backend stays architecture-agnostic: it loads any valid single-class model
at `models/best.pt` and validates the `pothole` class.

## D-019 — AGPL-3.0 weights, local use only (superseded by D-039)

**Superseded 2026-12-16:** the weights are now published under AGPL-3.0 with the source in this
repository (D-039). The text below is kept as the original record.

The base checkpoint and any derived weights inherit AGPL-3.0 from Ultralytics. Weights are not
redistributed by this repository. Use is local and personal. Exposing the app beyond a local machine
would trigger AGPL source-availability review before deployment. Recorded in
`docs/CHECKPOINT_ANALYSIS.md` and `docs/RISKS.md`.

## D-020 — Pin Ultralytics `==8.4.153`
The base checkpoint was produced with `8.4.153`. Pinning that exact version removes a source of
unexplained difference between our runs and the base model, and avoids silent behaviour changes in
augmentation defaults and metric semantics. This requires Python 3.11, which is already the project
target; the current 3.14 venv must be rebuilt.

## D-021 — E00 before any fine-tuning
The base checkpoint is measured with the project's own evaluator on the frozen splits before training.
Model-card numbers are unverified, and the base checkpoint was trained on an incomplete HRP4K V1.00
archive. E00 establishes an honest comparison point and selects the base model's threshold on
validation only.

## D-022 — One evaluator, one threshold freeze
All experiments use `training/scripts/evaluate_detections.py` for fixed-threshold P/R/F1 at IoU ≥ 0.50
plus mAP50 / mAP50-95. Thresholds are selected on validation, written to `threshold_freeze.json`, and
reused unchanged on test. No metric is quoted from a model card or copied between splits.

## D-023 — Two test tiers, never mixed
The HRP4K test split is a frozen benchmark for comparing our runs, but it is not independent of the
base checkpoint. Any generalization claim requires a separate test set from unseen sources with
group-aware splitting and no near-duplicates against training data. The two tiers are reported
separately and never averaged.

## D-024 — Balancing is group-level and opt-in
Source balancing is configurable via `--balance-config` and applied at group level. It never duplicates
images. The default is no reweighting; the natural per-source distribution is reported first. A
balancing change produces a new manifest hash, so runs with different manifests are not comparable.

## D-025 — Frozen test is HRP4K test only
The frozen benchmark split contains HRP4K test images only (900 official test images plus near-duplicate
partners from other HRP4K partitions that were pulled into test so they are never trained on). Smartathon
is declared a train/val-only source and never enters test. Two rules keep it that way:

- A duplicate group that spans official HRP4K partitions is pinned to the strictest partition
  (`test` > `val` > `train`), so training never absorbs an official val/test image.
- If such a group also contains a train/val-only image, that image is **excluded entirely**: training
  on it would leak into test, and keeping it in test would break the single-source frozen tier.
  The exclusion is counted in `split_report.json` (`excluded_for_test_purity`).

Global ratios become ~77/17/7 instead of 70/15/15 (before the D-031 train cap; with that cap they are
~65/25/10); the deviation is recorded. No independent unseen-source tier exists yet, so no
generalization claim is made.

## D-026 — Normalize polygon annotations before training
Roboflow can export a project that mixes detection boxes with segmentation polygons. YOLO detection
reads five values per line, so `normalize_annotations.py` converts each closed polygon to its tightest
axis-aligned box into `data/staging/`, never touching raw labels. This keeps the Smartathon data
instead of dropping 1,094 annotations. `build_staging_manifest.py --smartathon-labels` consumes the
normalized copy.

## D-027 — Complete-linkage duplicate clusters
`deduplicate_dataset.py` previously used union-find over near-duplicate pairs, which chains unrelated
images: the combined scan produced a 1,311-image group with a maximum pairwise Hamming distance of
42/64. Clusters now use complete-linkage, so every pair inside a group is within the threshold. The
largest groups are genuine near-identical frame runs. This is a correctness fix, not a tuning choice,
and is covered by a regression test.

## D-028 - Discard Roboflow's Smartathon split
The Smartathon export ships `train/valid/test` folders, but they are a random Roboflow split: 92
**exact**-duplicate groups straddle the three folders. Using them as delivered would leak identical
images across splits. The folders are treated as one pool and re-split group-aware with the rest of
the data (`--train-val-only-source smartathon`), and the Roboflow split is kept only as provenance in
`manifest.csv`.

## D-029 - Colab transfer bundle may be resampled; the split may not

The frozen dataset is ~12.6 GB at native resolution (HRP4K is 3,840x2,160), which cannot be uploaded
through a browser. `training/scripts/prepare_colab_bundle.py` builds a transfer bundle with one
allowed difference:

- `--max-side N` re-encodes only images whose long side exceeds `N` (default run: 1600 px, JPEG
  quality 92, ~2.4 GB after the D-031 cap). A 1024- or 1280-px training run would downscale the native images to that same
  size anyway, so what the model sees is unchanged in practice.
- `--max-side 0` copies images byte-for-byte and is provided when a pixel-identical transfer is
  required.

Everything that defines the experiment is copied verbatim and verified: `split_manifest.csv`,
`data.yaml`, and every label file. The manifest hash is re-checked, so a bundle can never silently
represent a different split. Files that need no resampling are hardlinked where the filesystem
supports it (instant, no duplicate disk) and byte-copied otherwise; hardlinks are safe because the
processed dataset is frozen, and deleting either path never destroys the data. `bundle_report.json`
records `max_side`, whether pixels were resampled, the manifest hash, and how many files were linked;
the notebook refuses to train at `imgsz` above `max_side` and records the bundle in
`experiment_config.json`.

A bundle is a transfer artifact, not a new dataset version. Runs made on differently resized bundles
must not be presented as the same experiment. Resampling is never used to pick a split, tune a
threshold, or improve a metric.

## D-030 - EXIF orientation is ignored on the dataset side, honoured for app uploads

Annotations define the coordinate space, and for HRP4K that space is the **stored** pixel grid, not
the EXIF-corrected view. Evidence: `valid/20103_0ae99764.jpg` carries EXIF orientation 8 (a 90°
rotation), but `valid.json` declares the image as 3,840x2,160 and its box
`[2338, 1158, 186, 42]` only makes sense in that landscape grid. Rotating the pixels to obey the tag
would move the pothole out from under its label. A full scan found this to be the only tagged image
out of 15,216, but the rule is general.

- Dataset-side copies (`prepare_colab_bundle.py`) decode with `IMREAD_IGNORE_ORIENTATION`, preserve
  the stored orientation, and re-encode, which drops the tag. No loader can then rotate the image out
  from under the labels.
- The native `data/processed` tree is left exactly as delivered, so provenance is unchanged. A trainer
  that reads it directly with a default EXIF-aware decoder would misalign that one image; the bundle
  avoids this by construction and records the policy in `bundle_report.json`.
- The app is the opposite case: uploads are arbitrary user photos, where EXIF describes how the photo
  should be displayed. Inference therefore keeps OpenCV's default EXIF handling, and boxes are drawn
  on the same decoded array that is shown.

## D-031 — Cap Smartathon in train to fit a T4 session

The natural split put 7,572 Smartathon images (19,147 boxes) in train: 60% of images, and every one is
natively 640x640. At `imgsz=1024` those images are upsampled 1.6x with no new information, while the
frozen test tier is 4K HRP4K with a median box of about 16 px at 1024. The split of record is therefore
rebuilt with a training-only cap:

- `training/configs/balance.json` caps `smartathon` at **2,500 images in train**. Caps apply at group
  level: a duplicate group is kept or dropped whole, and images are never duplicated or re-weighted.
- HRP4K keeps every train image, including all 1,359 verified negatives. Negatives exist only in
  HRP4K, so capping HRP4K would remove the only background examples.
- Val and test are unchanged **byte-for-byte** from the pre-cap split (2,558 / 1,014 images), so the
  test tier is untouched and E00/E01/E02 remain comparable on evaluation.
- Train becomes 6,572 images (HRP4K 4,072 + Smartathon 2,500) and 10,758 boxes, down from 11,644 and
  24,241. At 60 epochs this is ~42% of the earlier 80-epoch plan's compute at the same `imgsz`;
  one epoch is 54% of the old cost.

The cap is a compute decision, not a metric decision: nothing is tuned on test, and the 60-epoch
schedule is fixed before any training. A run on this split is a new split of record with its own
manifest hash, so it is not directly comparable to a hypothetical run on the 15,216-image split.

## D-032 — Smartathon becomes the only dataset (supersedes D-025 and D-031)

The project owner reset the dataset scope: HRP4K is excluded from training, validation, and test, and
only the verified single-class Smartathon export is used. Raw HRP4K files remain on disk but are not
part of any split.

- Pool: 9,235 Smartathon images (9,240 delivered minus 5 empty label files), 23,697 boxes, zero
  negatives, class 0 only.
- The Roboflow split stays discarded (D-028); the pool is re-split group-aware at 70/15/15 with seed
  42. The 22 Smartathon images that D-025 excluded as near-duplicates of HRP4K test images are back
  in the pool.
- Split of record: train 6,464 / val 1,386 / test 1,385; boxes 16,359 / 3,718 / 3,620;
  `cross_split_group_count = 0`; `split_manifest.csv` SHA-256
  `738a251ae74ab4d0628780ba9c3d6c19f63af5dca484ecbd39c1a4b30abb0a10`.
- D-025 (test = HRP4K only) and D-031 (Smartathon train cap) are superseded. There is no cap now: the
  whole Smartathon pool is used.
- The test tier is Smartathon held-out. It measures close-up 640x640 performance only and cannot
  support a wide-shot or 4K generalization claim. 3,309 images have no group id, so the split is not
  claimed leakage-free.
- There are no verified negatives, so a false-positive rate on empty road is unmeasured and must not
  be implied by precision on this test set.

## D-033 — E01 starts from official `yolo26m.pt`; the notebook has one training path (supersedes D-021)

After measuring the external `Samdutse/pothole-yolov8` checkpoint (YOLOv8s) on the Smartathon split,
the project owner chose to keep the YOLO26 family and train from official COCO weights rather than
adopt a YOLOv8 checkpoint whose own training split is leaky.

- E01 is the only required experiment: official `yolo26m.pt` → Smartathon train, `imgsz=640`,
  60 epochs, AdamW `lr0=0.001`, seed 42, patience 15.
- The external `dronefreak/hrp4k-yolo26m` checkpoint is retired as a starting point. It is not
  measured, quoted, or shipped. `docs/CHECKPOINT_ANALYSIS.md` is reference only.
- The earlier E00/E02 comparison (pothole-pretrained vs COCO) is retired with it; there is no
  pothole-pretrained YOLO26 checkpoint left in the plan.
- The Colab notebook was reduced from 29 to 24 cells: E00, E02, and the old E03/E04 sweep cells were
  removed. What remains is environment, dataset verification, base-weights resolution, E01 training,
  one frozen-threshold evaluation, artifact export, and promotion. (Those old sweep-cell names are
  historical; the current E04 is the dataset-v2 run defined in D-036 and closed in D-037.)
- The base checkpoint's SHA-256 is measured at runtime and written to `base_checkpoint.json`; it can
  then be pinned in the notebook config. COCO weights are a training starting point only and are
  never an inference fallback.
- The measured external reference (YOLOv8s: test F1 0.813, mAP50 0.840, mAP50-95 0.564 at a
  val-frozen 0.35) stays in `docs/EXPERIMENT_TRACKING.md` §2b as an optimistic reference. It is not a
  project result and is not a promotion bar.

Related tooling fix in the same change: `prepare_colab_bundle.py` reported `resampled: true` and a
non-null `jpeg_quality` whenever `--max-side` was set, even when zero images were re-encoded. It now
reports `resampled`/`jpeg_quality` from the actual count, and a regression test covers a cap above
every image's long side. The Smartathon bundle is therefore reported as `resampled: false` with 0
images resized.

## D-034 — The notebook refuses a manifest that is not the split of record

A real run was started on a stale `/content/dataset` left over from an earlier session: the log showed
11,644 train / 2,558 val images and 1,359 backgrounds, i.e. the retired mixed HRP4K+Smartathon split,
not the 9,235-image Smartathon split. The notebook only printed a warning, so training proceeded on the
wrong manifest.

- The dataset cell now raises `SystemExit` when `split_manifest.csv` does not hash to the split of
  record, and prints the observed counts next to the expected 6,464 / 1,386 / 1,385 with 0 negatives.
- `ALLOW_MANIFEST_MISMATCH = False` is the default. Setting it to `True` is the only way to train on a
  deliberately different manifest, and the mismatch is then recorded in `experiment_config.json`.
- A regression test asserts the guard is present and that the override defaults to off.
- Runs started on the wrong split are not comparable and must be discarded, including their Drive run
  directory, so `RESUME` cannot continue them.

## D-035 — The app defaults to the threshold frozen for the promoted checkpoint

The API default was `CONFIDENCE_THRESHOLD=0.25`, a round number that was never selected on data. E01's
validation sweep selected **0.29** by F1 and that value was frozen before the single test evaluation.

- `backend/app/config.py` and `backend/.env.example` now default to 0.29, and the UI starts from
  `/api/v1/model/status` instead of a hardcoded 0.25, so the slider and the server cannot drift apart.
- This is a deployment default copied from `threshold_freeze.json`, not a retune: no test data was used
  to pick it, and the reported test metrics remain the ones measured at 0.29.
- 0.29 is F1-optimal, not recall-optimal. The validation sweep shows recall can be traded for precision
  across 0.20-0.40 without changing F1 much; the operating point is a product choice recorded in
  `threshold_freeze.json`, not something the app re-derives.
- `models/model_metadata.json` records the same 0.29 in `confidence_threshold` and the provenance of
  every measured value.

## D-036 - Dataset v2 adds HRP4K train/valid, with Smartathon val and test frozen

E01 measured test F1 0.723 / mAP50 0.738 at the val-frozen threshold 0.29, against a PRD target of
0.85. The two-question label audit (EXPERIMENT_TRACKING section 3c) shows the labels are real: only
3.1% of sampled boxes are phantoms. Box geometry is the visible defect (9.7% misplaced, 67.7% partial),
and it overlaps the measured near-object false positives and the mAP50 to mAP50-95 drop. The audit
therefore does not justify a 20k-box relabelling project as the next step.

**Decision:** the next run (E04) changes the training pool, not the model, the resolution, or the
threshold.

- Pool: Smartathon train (6,464) + HRP4K official train and valid (4,203 + 900 = 5,103 images, of which
  1,700 are verified negatives). HRP4K's official test partition (900 images) is not used.
- Measured dry run: 11,560 train / 1,386 val / 1,385 test, 1,699 negatives. Train is 7 below the
  nominal 11,567 because 7 HRP4K images share a duplicate group with a frozen Smartathon val/test
  image; they are excluded entirely and listed in `excluded_from_fixed_splits`.
- Built and validated: `data/processed_v2` (split manifest SHA-256
  `eefc231865070afa337012d8b83e85412dbf52a6b26b5795a724b270cabd3582`, 0 cross-split groups, 0 label
  errors) and `data/colab_bundle_v2.zip` (1.78 GB, HRP4K resampled to max side 1280, labels and
  manifest unchanged). The notebook then defaulted to `E04_yolo26m_640_v2` with that manifest hash.
- These v2 data artifacts, the staging manifest, and the raw HRP4K copy were deleted on 2026-12-16
  after E01 was confirmed as the final model (D-038). Hashes and metric records remain.
- Smartathon val (1,386) and test (1,385) stay **bit-identical** to D-032. This is enforced by
  `create_dataset_split.py --fixed-test-manifest --fixed-val-manifest`, which was verified to
  reproduce the D-032 manifest hash `738a251ae74ab4d0628780ba9c3d6c19f63af5dca484ecbd39c1a4b30abb0a10`
  exactly on the Smartathon-only pool (0 rows moved).
- Model and training budget stay fixed: `yolo26m`, `imgsz=640`, 60 epochs, seed 42, AutoBatch
  (`batch=-1`; E01's measured value was 5). The
  confidence threshold is re-frozen from the new validation sweep only; test is evaluated once.
- Any row that shares a group with a frozen image but is absent from the frozen manifest is excluded
  entirely and reported, so it can neither leak into training nor silently change a frozen tier.

**Promotion gate:** promote E04 only if validation F1 at the frozen threshold is at least 0.73 (E01:
0.70994). If it fails, the extra data did not help and further runs stop. If it passes, the next
candidate is `yolo26l` on the same v2 pool (roughly 17-21 h, likely two Colab sessions with resume).
If test F1 after that is still below 0.80, stop chasing 0.85 and revise the PRD target with the
measured evidence; the remaining gap needs an annotation budget, not another architecture.

**Rejected for the next step:** manual cleanup of all 20k boxes (geometry is real but worth roughly
+0.03-0.05 F1, not +0.13); E02 at 1280 (upsampling, 4-6x T4 cost); more epochs (+0.0014 mAP50-95 from
epoch 48 to 60); lowering the threshold (F1 is flat 0.20-0.40); treating unlabeled crops as negatives.

## D-037 — E04 (dataset v2) fails its pre-registered gate; the data route stops here

**Date:** 2026-12-15

E04 (`E04_yolo26m_640_v2`) ran the fixed recipe (`yolo26m.pt`, 640 px, 60 epochs, seed 42, AutoBatch)
on the dataset v2 pool: 11,560 train / 1,386 val / 1,385 test, 1,699 training negatives, split
manifest SHA-256 `eefc231865070afa337012d8b83e85412dbf52a6b26b5795a724b270cabd3582`. The manifest
matched the split of record, all 60 epochs completed, and test was evaluated once at the
validation-frozen threshold 0.31.

**Measured:** val P/R/F1 = 0.779354 / 0.635557 / 0.700148; test P/R/F1 = 0.797414 / 0.664365 /
0.724834, mAP50 0.73535, mAP50-95 0.417739. E01 on the same frozen val/test tiers: val F1 0.70994,
test F1 0.723095, mAP50 0.737787, mAP50-95 0.42925.

**Decision:** the pre-registered gate was val F1 ≥ 0.73; E04 measured 0.700148, so E04 is rejected.

- `models/best.pt` remains E01 (SHA-256 `a0f593277de858e450251485766c20321704910f823de255c64925bd4aa9d637`).
  E04's artifact stays in `training-results/E04_yolo26m_640_v2/` and is not promoted.
- E05 (`yolo26l` on the v2 pool) is not authorized. Adding 5,096 images and 1,699 negatives moved val
  F1 by −0.0098 and test mAP50-95 by −0.0115, so the assumption that more data helps at this budget is
  not supported.
- This does not prove that more data never helps; it shows that this pool at this budget does not help
  the frozen Smartathon metric. A different mix, source weighting, or geometry-corrected labels is a
  new experiment and needs a new decision record.
- Test F1 0.7248 is below both 0.80 and the 0.85 PRD objective. No further architecture or data run is
  started without a new decision. The realistic levers left are label geometry (68% of audited boxes
  are partial) and, if wide-shot or empty-road behavior matters, an independently labeled source; both
  cost annotation time. The PRD target is revised only by the project owner.
- The frozen test tier still has no negatives, so the 1,699 training negatives cannot demonstrate an
  empty-road false-positive rate. That remains unmeasured and must be stated.

## D-038 — E01 is the final shipped model; no further training

**Date:** 2026-12-16

After E04 failed its gate (D-037), the project owner decided to stop experimenting and ship E01. This is
the final model decision for this project.

- `models/best.pt` is the E01 checkpoint, verified on disk: 44,023,833 bytes, SHA-256
  `a0f593277de858e450251485766c20321704910f823de255c64925bd4aa9d637`, run name
  `E01_yolo26m_640_smartathon`.
- `models/model_metadata.json` already mirrors that checkpoint and is not rewritten; it records only
  measured values (threshold 0.29, test P 0.78023 / R 0.673757 / F1 0.723095 / mAP50 0.737787 /
  mAP50-95 0.42925 on 1,385 images / 3,620 boxes).
- E02/E03 remain unrun optional probes. E05 is not authorized. Dataset v2, the E04 run, and their
  audits stay on disk as evidence; E04 is not promoted.
- The PRD research objective (P/R/F1/mAP50 ≥ 0.85) is **not met**. This decision does not lower the
  target: it records E01 as the delivered model and leaves the objective explicitly unmet.
- Known limits that must be repeated wherever the delivered model is described: Smartathon-only domain
  (close-up 640x640), no verified negatives so the empty-road false-positive rate is unmeasured, no
  independent unseen-source test tier, and 3,309 images split at image level so the split is not
  claimed leakage-free.
- No further training, dataset download, or Colab run is started by the assistant. Reopening training
  requires a new decision record from the project owner.

## D-039 — Publish the E01 checkpoint with the code under AGPL-3.0

**Date:** 2026-12-16

The project owner decided to publish this repository publicly **with** the delivered E01 checkpoint, so
another person can clone it and run inference locally without obtaining weights separately.

- Dataset: still Smartathon only (D-032). Its recorded license is **Public Domain**
  (https://universe.roboflow.com/smartathon/new-pothole-detection), so no dataset-license obstacle
  applies. Raw images, labels, manifests, audits, and split files are still not committed; the split
  manifest stays on disk and is regenerable.
- Weights: the checkpoint embeds `license = "AGPL-3.0 (https://ultralytics.com/license)"`. AGPL permits
  redistribution when the corresponding source is available, so `LICENSE` (AGPL-3.0) and this
  repository's code/training scripts accompany `models/best.pt`.
- Committed artifact: `models/best.pt`, 44,023,833 bytes, SHA-256
  `a0f593277de858e450251485766c20321704910f823de255c64925bd4aa9d637`. The third-party
  `hf_yolov8s_smartathon.pt` reference checkpoint stays out of Git.
- D-019 ("local use only, no redistribution") is **superseded**. Network serving still triggers the
  AGPL §13 source-availability obligation; this repository is the offered source.
- R-23 updated. No training, dataset, threshold, or metric change is implied by this decision.

## D-040 – Annotated videos are H.264 (`avc1`), not `mp4v`

**Date:** 2026-12-17

D-007 chose `mp4v` first with an `avc1` fallback. That combination does not produce a video a browser
can play: `mp4v` is MPEG-4 Part 2, which Chrome/Edge/Firefox cannot decode in a `<video>` element, and
on this Windows setup OpenCV reports `avc1` as opened even when the OpenH264 encoder is missing,
leaving a ~1.5 KB unplayable file. The UI therefore showed a player for a file it could never play.

- The writer now streams BGR frames into the FFmpeg binary bundled with `imageio-ffmpeg` and encodes
  `libx264` (`veryfast`, CRF 23, `yuv420p`, `+faststart`).
- Output is still `.mp4`; the encoder is started before frame processing, and a non-zero exit or empty
  file fails the job with a clear message. Partial output is deleted, as before.
- No `mp4v` fallback is kept: a silent unplayable file is worse than a failed job.
- `imageio-ffmpeg` is added to `backend/requirements.txt`.
- Video input containers are widened to MP4, M4V, MOV, AVI, MKV, WebM, WMV, FLV, MPEG, and TS. Each
  upload must still match a known container signature and decode with OpenCV.
- `mp4v` files produced before this change are not migrated; re-run the job.

D-007 is superseded. No model, threshold, or metric change is implied.
