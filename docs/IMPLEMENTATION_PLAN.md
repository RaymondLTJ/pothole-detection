# Implementation Plan

Status legend: `[ ]` pending, `[~]` in progress, `[x]` done.

## Phase 0 — Repository inspection

- [x] Inspect `C:\MyProjects\pothole-detection` (initially empty).
- [x] Check Python: 3.14.0 available; 3.11 not installed (target remains 3.11; code is 3.11+ compatible).
- [x] Check Node/npm: v24.11.1 / 11.6.2.
- [x] Check GPU: no `nvidia-smi`; assume CPU local inference.
- [x] Record state in docs and final report.

## Phase 1 — Planning and documentation

- [x] AGENTS.md, README.md, .gitignore
- [x] docs/PRD.md, REQUIREMENTS.md, ARCHITECTURE.md
- [x] docs/DATASET_STRATEGY.md, DATASET_AUDIT_TEMPLATE.md
- [x] docs/TRAINING_PLAN.md, EXPERIMENT_TRACKING.md, EVALUATION_PROTOCOL.md
- [x] docs/API_CONTRACT.md, IMPLEMENTATION_PLAN.md, DECISIONS.md, RISKS.md
- [x] Consistency review after implementation (paths, image-size validation, commands).

## Phase 2 — Dataset tooling and Colab preparation

- [x] `training/scripts/inspect_dataset.py`
- [x] `training/scripts/validate_annotations.py`
- [x] `training/scripts/convert_voc_to_yolo.py`
- [x] `training/scripts/deduplicate_dataset.py`
- [x] `training/scripts/create_dataset_split.py`
- [x] Shared helpers + fixture tests
- [x] `training/colab/train_yolov8_pothole.ipynb`
- [x] `training/README.md`
- [ ] User: download datasets and run audits (manual, external).

## Phase 3 — Backend foundation

- [x] FastAPI app, settings, lifespan, CORS
- [x] Storage service (UUID names, size limit, cleanup)
- [x] Model service (lazy import, single instance, lock, no COCO fallback)
- [x] Health + model status endpoints
- [x] Pydantic schemas, error handling
- [x] Unit tests (health, missing model, config, storage)

## Phase 4 — Image inference

- [x] Upload validation and safe storage
- [x] YOLOv8 prediction extraction (clamped boxes, normalized coords)
- [x] Annotated JPEG output + URL
- [x] Tests with mocked model and fixture image
- [ ] Real-weight integration test (requires user `best.pt`)

## Phase 5 — Video inference

- [x] Upload validation + probe
- [x] Sequential OpenCV frame processing
- [x] Annotated MP4 writer (H.264 via bundled FFmpeg)
- [x] In-memory job manager (single worker)
- [x] Progress/job endpoints + output retrieval
- [x] Resource cleanup and partial-output removal
- [x] Tests with synthetic video
- [ ] Real-weight integration test (requires user `best.pt`)

## Phase 6 — Frontend

- [x] React + TS + Vite project
- [x] Dashboard, image, video pages
- [x] Typed API client and interfaces
- [x] Drag/drop, previews, controls, progress polling
- [x] Error/loading states
- [x] Responsive styling
- [x] Typecheck, lint, production build

## Phase 7 — Integration

- [x] Backend starts without weights
- [x] Frontend builds and proxies `/api`
- [x] API contract alignment
- [x] Image flow verified with mocked model (automated)
- [x] Video flow verified with mocked model (automated)
- [x] Built UI served by FastAPI; dashboard/image/video pages browser-checked without console errors
- [x] Production startup script verified end-to-end (`start-app.ps1 -Production`)
- [x] Missing-model 503 responses and 404 job/file responses checked on a running server
- [ ] End-to-end verification with real `best.pt` (user action)
- [x] Confirm no DB/cloud dependency (verified by design and dependency list)

## Phase 8 — Final review

- [x] Run backend/dataset tests
- [x] Run frontend typecheck/lint/build
- [x] Remove unused files/dependencies
- [x] Update README commands
- [x] Final structured report

## Phase 9 — YOLO26m fine-tuning extension

- [x] `docs/CHECKPOINT_ANALYSIS.md` (verified artifact facts, V1.00 gap, leakage, AGPL; now reference only)
- [x] `docs/FINETUNING_STRATEGY.md` (single E01 path, promotion rules)
- [x] `docs/TRAINING_ENVIRONMENT.md` (T4/L4, OOM ladder, version pins)
- [x] Update `AGENTS.md` to YOLO26 and the Smartathon-only dataset policy
- [x] Update `DATASET_STRATEGY.md`, `EVALUATION_PROTOCOL.md`, `EXPERIMENT_TRACKING.md`
- [x] `training/scripts/map_classes.py` + source config
- [x] `create_dataset_split.py` group-level balancing and partition preservation
- [x] `training/scripts/evaluate_detections.py` + tests
- [x] `training/colab/finetune_yolo26m_pothole.ipynb`
- [x] Backend metadata schema and dashboard fields
- [x] Pin `ultralytics==8.4.153` in `backend/requirements.txt`
- [x] `training/scripts/normalize_annotations.py` (polygon -> bbox) + tests
- [x] `training/scripts/build_staging_manifest.py` (raw -> auditable manifest) + tests
- [x] Complete-linkage deduplication (fixes union-find chaining) + regression tests
- [x] `--train-val-only-source` and strictest-partition pinning in the splitter
- [x] Audit HRP4K V1.01 and Smartathon; measured counts recorded
- [x] Reset the dataset to Smartathon only (D-032): 9,235 images, 70/15/15
- [x] `--fixed-test-manifest` / `--fixed-val-manifest` in the splitter, verified to reproduce the D-032 hash byte-for-byte
- [x] Build the dataset v2 staging manifest (Smartathon + HRP4K train/valid only, official test dropped): 14,338 rows, 1,700 negatives
- [x] Build and verify `data/processed_v2`: 11,560 train / 1,386 val / 1,385 test, 1,699 negatives, 0 cross-split groups, 0 label errors; manifest SHA-256 `eefc231865070afa337012d8b83e85412dbf52a6b26b5795a724b270cabd3582`
- [x] Build and verify the frozen processed dataset (9,235 images, test = Smartathon held-out)
- [x] Build and verify `data/colab_bundle_v2.zip` (1.78 GB, HRP4K resampled to 1280, manifest hash unchanged)
- [x] Measure the external HF YOLOv8s checkpoint on val/test with the shared evaluator
- [x] Diagnose E01 validation errors (size-stratified recall, miss causes, FP causes) with `analyze_val_errors.py`
- [x] `training/scripts/prepare_colab_bundle.py` + tests (0.50 GB -> uploadable bundle, D-029)
- [x] `training/scripts/make_tooling_zip.py` + tests (source-only zip for Colab)
- [x] Python 3.11.9 installed and `backend/.venv` rebuilt on the pinned requirements
- [x] User: upload `data/colab_bundle_v2.zip` and `dist/colab_tooling.zip` to Colab or Drive, then run `E04_yolo26m_640_v2`: completed, 60 epochs with one resume at 51, val F1 0.7001 (gate 0.73) → failed
- [x] Project owner: decided to ship E01 as the final model and stop experimenting; E04 failed its gate and E05 is not authorized (D-038)
- [ ] User: confirm RDD2022 and Dib stay excluded (D-032); HRP4K train/valid is admitted for dataset v2 only (D-036)
- [x] User: run the E01 section in Colab and return artifacts (60 epochs, one resume at epoch 45)

## Acceptance criteria tracker

| Criterion | Status |
|---|---|
| Docs consistent | final pass completed (API image_size, env paths, startup scripts) |
| Dataset scripts work on fixtures | verified: 108 training tests |
| Group-aware split works | verified by tests + real 9,235-image run |
| Class mapping excludes ambiguous classes | verified by tests |
| Shared evaluator (fixed P/R/F1, mAP, freeze) | verified by tests |
| Partition preservation and source caps | supported and tested; not used by the Smartathon-only split |
| Frozen processed dataset | verified: 9,235 images, 0 label problems, test single-source (Smartathon), 0 cross-split groups |
| Colab transfer bundle | verified for E01 (0.51 GB zip, 9,235 images) and for E04 (1.78 GB zip, 14,331 images; 5,096 HRP4K resampled to 1280; manifest hash unchanged; val and test re-validated in the bundle with 0 errors). The E04 bundle was deleted after E01 was confirmed final (D-038) |
| External HF checkpoint | measured on the Smartathon test: P 0.866 / R 0.767 / F1 0.813, mAP50 0.840, mAP50-95 0.564 at val-frozen 0.35; **optimistic**, its Roboflow training split may overlap this test |
| T4 runtime budget | measured: ~5.4 min/epoch at effective batch 5 (E01); E04 used the same effective batch and also completed 60 epochs across two sessions |
| Tooling zip | verified: `make_tooling_zip.py` produces an 84 KB source-only archive; imports work from an extracted copy |
| Local venv | verified: Python 3.11.9 + ultralytics 8.4.153, 137 tests pass, API starts and reports missing weights |
| Colab notebook valid JSON | verified (24 cells) + AST parse of every code cell |
| FastAPI starts | verified on 127.0.0.1:8000 |
| Missing weights handled | verified: 503 + clear reason |
| Custom weights load | verified with E01 `models/best.pt` (SHA-256 `a0f59327…`): class `pothole`, class id 0, status `available: true` |
| Image annotated output | verified with real weights on one Smartathon test image: `POST /api/v1/inference/image` returned 1 detection at 0.826 and a 640x640 annotated JPEG in `outputs/` |
| Video sequential processing | mocked test only |
| Annotated video play/download | HTTP/file verified; playback user check |
| API contract match | verified by types/typecheck/build |
| TS checks pass | verified: typecheck + lint + build |
| Backend tests pass | verified: 29 backend tests (137 with training tests) |
| Frontend build succeeds | verified: Vite production build |
| No fake metrics | by design; metadata displayed verbatim or omitted |
| Model P/R/F1/mAP50 >= 0.85 | **not met**: E01 test P 0.780 / R 0.674 / F1 0.723 / mAP50 0.738 at the val-frozen 0.29; E04 test P 0.797 / R 0.664 / F1 0.725 / mAP50 0.735 at 0.31 |
| E01 executed | executed: 60 epochs on the frozen split; test measured once (`model_metrics.json`) |
| E04 executed | executed: 60 epochs with one resume at 51 on dataset v2; test measured once; val F1 0.7001 failed the 0.73 gate (D-037) |
| Delivered model | E01 final (`models/best.pt`, SHA-256 `a0f59327…d637`); 0.85 objective reported as not met (D-038) |
| Disk cleanup | removed `data/processed_v2`, `data/colab_bundle_v2*`, `data/processed_hrp4k_mix`, `data/processed_r1`, `data/raw/hrp4k`, stale staging manifests, and E04 weights/curves; kept E04 metric/config records (D-038) |
| Public repo with weights | `models/best.pt` committed under AGPL-3.0 with `LICENSE`; dataset and third-party checkpoints excluded (D-039) |
| Independent (unseen-source) test tier | designed; requires audited additional data |
