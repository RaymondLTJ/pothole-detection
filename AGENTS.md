# AGENTS.md — Persistent Project Instructions

## Project purpose

Local-first pothole detection application. Single-class (`pothole`, class ID 0) YOLO26 object detection
for uploaded images and videos, served by FastAPI with a React + TypeScript UI. A custom model is
trained by the human in Google Colab and copied into `models/best.pt`.

## Core technology

- Backend: Python 3.11 target, FastAPI, Uvicorn, Ultralytics `==8.4.153`, OpenCV, PyTorch.
- Frontend: React + TypeScript + Vite.
- Training: Google Colab notebooks only, Ultralytics YOLO26 Detection (`yolo26n/s/m/l.pt`).
- Synthetic / auxiliary augmentation is not used. Only real annotated data.
- Storage: local filesystem only. No database, no cloud inference, no auth.

## Architecture rules

- Modular monolith: `backend/app/{api,services,schemas,utils}`.
- One loaded model instance per process. Never reload per request.
- Serialize inference with a lock; no unbounded concurrency.
- Videos process frame-by-frame with `cv2.VideoCapture`/`VideoWriter`, never fully loaded into RAM.
- In-memory job registry for videos. Document that restart clears jobs.
- Frontend talks to backend through `/api/v1/...`; Vite proxies `/api` in development.
- Do not add unnecessary abstractions, databases, queues, Docker, or microservices.

## Hard constraints / prohibitions

- No MCP tools, MCP servers, or MCP connectors.
- Do not launch Google Colab, download datasets, or run training automatically.
- Do not use cloud inference, external inference APIs, Supabase, Firebase, Vercel, or Docker.
- Do not substitute COCO weights when `models/best.pt` is missing. Report unavailability.
- Never fabricate metrics, detections, dataset counts, or test results.
- Never treat unlabeled images as negative samples.
- Never tune the confidence threshold on the test set. Freeze it from validation only.
- Never claim model targets are met without an actual independent test evaluation.

## Coding conventions

- Python: typed public functions, `pathlib.Path`, small services, Pydantic schemas.
- API responses use snake_case; TypeScript interfaces mirror them exactly.
- File uploads: generated UUID names, extension + magic-byte + size validation, no user paths.
- Errors: clear JSON `{ "detail": ... }` responses with appropriate 4xx/5xx status codes.
- Frontend: functional components, typed API client, no fake production data.
- Keep changes surgical and consistent with existing patterns.

## Testing commands (run from repo root)

```powershell
# Backend
backend\.venv\Scripts\python.exe -m pytest backend\tests -q

# Dataset tooling
backend\.venv\Scripts\python.exe -m pytest training\tests -q

# Frontend
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run build
```

## Dataset restrictions

- E01's training dataset is Smartathon only: the verified single-class (`Pothole`) export, 9,235 images.
- Dataset v2 (D-036) adds HRP4K V1.01 official train/valid (5,103 images, 1,700 verified negatives) to
  training only. Smartathon val/test stay frozen bit-identical; HRP4K's official test partition is not
  used, and HRP4K is never a test tier. RDD2022 and Dib remain excluded. Raw files may stay on disk but
  are never used outside these rules. E04 trained on this pool and failed its pre-registered gate
  (val F1 0.7001 < 0.73), so E01 remains the served model and E05 is not authorized (D-037).
- The Roboflow Smartathon split is discarded; the pool is re-split group-aware at 70/15/15 with seed 42.
- E01's Smartathon pool has **no verified negatives**, so that model has no background examples.
  Dataset v2 adds 1,700 verified HRP4K negatives to training, but the frozen Smartathon test tier still
  has none, so empty-road false-positive rate remains unmeasured on test and must be reported, not hidden.
- The test tier is Smartathon held-out. There is no independent unseen-source tier, so a good test
  score does **not** establish wide-shot or 4K generalization.
- 3,309 Smartathon images have no trustworthy sequence id and are split at image level. The split is
  not claimed leakage-free.
- Excluded: Chitale unless licensing/provenance is verified; Zenodo 13334878 unless object-level
  boxes are verified.
- Ambiguous or unverified classes are excluded from training entirely. They are never reclassified
  as negatives.
- Keep raw data out of Git.
- Only verified negatives may be negatives.

## Model constraints

- Ultralytics YOLO26 Detection only. Do not switch to YOLO11/YOLOv8/RT-DETR.
- E01 starts from official `yolo26m.pt` COCO weights; see `docs/FINETUNING_STRATEGY.md`. The external
  `dronefreak/hrp4k-yolo26m` checkpoint is retired (D-033) and is reference-only.
- E01 is the final delivered model (D-038). Do not start new training or dataset work; reopening it
  requires a new decision record from the project owner.
- Required artifacts: `models/best.pt`, optionally `models/model_metadata.json`.
- Display actual metadata metrics only; never invent values.
- Never quote model-card metrics as project results; measure them with the shared evaluator.
- Weights and code are AGPL-3.0 and are distributed in this public repository (D-039); keep the license
  and corresponding source available. Dataset files and third-party checkpoints stay out of Git.

## Documentation source of truth

`docs/PRD.md`, `docs/REQUIREMENTS.md`, `docs/ARCHITECTURE.md`, `docs/API_CONTRACT.md`,
`docs/EVALUATION_PROTOCOL.md`, `docs/DATASET_STRATEGY.md`, `docs/CHECKPOINT_ANALYSIS.md`,
`docs/FINETUNING_STRATEGY.md`, `docs/TRAINING_ENVIRONMENT.md`, `docs/IMPLEMENTATION_PLAN.md`.
Update docs when behavior changes.
