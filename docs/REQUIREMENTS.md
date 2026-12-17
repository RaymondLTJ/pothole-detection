# Requirements

## 1. Functional requirements

### FR-1 Health and model status
- `GET /api/v1/health` returns app status and version.
- `GET /api/v1/model/status` returns availability, path, device, class names, threshold, image size,
  and optional metadata (version/metrics) from `model_metadata.json`.
- If weights are missing/invalid, the app still starts; status shows unavailable with a reason.

### FR-2 Image inference
- `POST /api/v1/inference/image` accepts multipart file plus optional `confidence_threshold`,
  `image_size`.
- Validates extension, size, magic bytes, and decodability.
- Runs YOLO26 once and returns detections (class id/name, confidence, xyxy and xywhn), timing,
  image dimensions, output URL.
- Output is an annotated JPEG stored under `outputs/`.
- Invalid input returns 4xx; missing model returns 503; inference failure 500.

### FR-3 Video inference
- `POST /api/v1/inference/video` accepts MP4/M4V/MOV/AVI/MKV/WebM/WMV/FLV/MPEG/TS, validates
  (extension + container signature + decodability) and stores the file, creates a job,
  returns `job_id` and status immediately (HTTP 202).
- Processing is sequential in a single background worker.
- `GET /api/v1/jobs/{job_id}` returns status, progress, counts, timing, FPS, output URL, and error.
- `GET /api/v1/jobs/{job_id}/result` returns the completed job payload (409 if not completed).
- Output MP4 preserves source dimensions/FPS when possible; encoded as H.264 (`avc1`) via the
  bundled FFmpeg so it plays in a browser. If the encoder fails, the job fails with a clear error
  and no partial output is kept.

### FR-4 Job lifecycle
- States: `queued` -> `processing` -> `completed` | `failed`.
- Progress based on processed/total frames; total may be unknown (0) for some containers.
- Jobs are in-memory; a restart clears them. Documented in UI/API.

### FR-5 File handling
- Unique generated names only (UUID + validated extension); never trust user filenames.
- Max upload size enforced while streaming (default 200 MB).
- Output retrieval is restricted to generated files under `outputs/`.
- Uploads are deleted after successful/failed job processing when configured; outputs retained per
  `OUTPUT_RETENTION_HOURS` cleanup.

### FR-6 Frontend
- Dashboard, Image Detection, Video Detection pages with typed API client.
- Shows backend/model status; disables actions with explanations when unavailable.
- Image: drag/drop + preview + threshold/size controls + result + download.
- Video: preview + controls + progress polling + player + download + summary.
- Clear errors for backend unreachable, invalid file, oversized file, model missing, inference fail.

### FR-7 Configuration
- `.env` / environment variables: `MODEL_PATH`, `DEVICE`, `CONFIDENCE_THRESHOLD`, `IMAGE_SIZE`,
  `MAX_UPLOAD_MB`, `UPLOAD_DIR`, `OUTPUT_DIR`, `VIDEO_WORKERS`, `OUTPUT_RETENTION_HOURS`,
  `CORS_ORIGINS`, `MODEL_METADATA_PATH`.
- Default bind `127.0.0.1`; default device `auto` (CUDA if available else CPU).

## 2. Non-functional requirements

- **NFR-1 Performance**: model loaded once (lifespan), inference serialized to protect VRAM.
- **NFR-2 Reliability**: resources released in `finally`; failed video jobs never leave open handles.
- **NFR-3 Memory**: videos streamed frame-by-frame; no whole-video buffering.
- **NFR-4 Security (local)**: path traversal prevented, upload size limited, content validated,
  output names generated, no arbitrary path exposure, localhost binding by default.
- **NFR-5 Portability**: Windows PowerShell scripts; Python 3.11 target; CPU fallback.
- **NFR-6 Maintainability**: typed services, Pydantic schemas, mirrored TS types, docs updated.
- **NFR-7 Testability**: unit tests with mocked model; optional integration tests behind marker.
- **NFR-8 Honesty**: no fabricated metrics/detections; missing model produces errors, never COCO
  fallback.

## 3. Dataset/training requirements (summary)

- Group-aware 70/15/15 split with recorded seed and manifest.
- Dataset for E01 is the verified single-class Smartathon export only (D-032). Dataset v2 (D-036)
  additionally trains on HRP4K V1.01 official train/valid images (5,103, including 1,700 verified
  negatives), while Smartathon val/test stay frozen and HRP4K's official test partition is unused.
  RDD2022 and Dib remain excluded. Their conversion tooling remains for audit reproducibility but is
  not part of the pipeline.
- A frozen split is reproduced exactly: `--fixed-test-manifest` / `--fixed-val-manifest` pin the
  previous val/test rows, and any group member absent from the frozen manifest is excluded entirely.
- Annotation validation before training; confirmed negatives only.
- Exact/near-duplicate detection with review report.
- Colab notebook performs GPU detection, dataset integrity checks, training, validation-only
  threshold selection, frozen test evaluation, artifact export.
- Metrics: P/R/F1 at one frozen threshold with IoU>=0.50 matching; mAP50 and mAP50-95 swept.

## 4. Acceptance criteria

Application-ready when docs are consistent, dataset scripts pass fixture tests, backend tests pass,
frontend typecheck/lint/build pass, image/video flows work against the backend, missing weights are
handled, and no fake data is shown. Model objectives are separate and only claimed after independent
test evaluation.
