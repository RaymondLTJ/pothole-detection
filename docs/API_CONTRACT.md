# API Contract

Base URL (development): `http://127.0.0.1:8000`
Prefix: `/api/v1`. All response fields use `snake_case`. TypeScript interfaces in
`frontend/src/types/api.ts` mirror these schemas exactly.

## Common types

```json
Detection {
  "class_id": 0,
  "class_name": "pothole",
  "confidence": 0.87,
  "bbox_xyxy": [120.5, 240.0, 300.2, 390.4],
  "bbox_xywhn": [0.33, 0.52, 0.18, 0.15]
}

Error { "detail": "Human-readable message" }
```

`bbox_xyxy` is in pixels, origin top-left, clipped to image bounds. `bbox_xywhn` is normalized
`[center_x, center_y, width, height]`.

## 1. Health

`GET /api/v1/health` -> `200`

```json
{
  "status": "ok",
  "app_name": "Pothole Detection API",
  "version": "1.0.0",
  "model_available": false,
  "uptime_seconds": 12.4
}
```

## 2. Model status

`GET /api/v1/model/status` -> `200` (always 200; availability is a field)

```json
{
  "available": false,
  "model_path": "C:\\MyProjects\\pothole-detection\\models\\best.pt",
  "model_name": null,
  "device": "cpu",
  "class_names": [],
  "pothole_class_id": null,
  "confidence_threshold": 0.29,
  "image_size": 640,
  "reason": "Model file not found. Place your trained best.pt in models/.",
  "metadata": null,
  "loaded_at": null
}
```

When loaded:

```json
{
  "available": true,
  "model_path": "...\\models\\best.pt",
  "model_name": "best",
  "device": "cuda:0",
  "class_names": ["pothole"],
  "pothole_class_id": 0,
  "confidence_threshold": 0.29,
  "image_size": 640,
  "reason": null,
  "metadata": {
    "model_version": "E01_yolo26m_640_smartathon",
    "experiment_id": "E01_yolo26m_640_smartathon",
    "architecture": "YOLO26m",
    "base_checkpoint": "yolo26m.pt",
    "checkpoint_sha256": "<sha256 of best.pt>",
    "dataset_manifest_sha256": "<sha256 of split_manifest.csv>",
    "trained_at": "2026-12-13T12:00:00Z",
    "dataset_version": "smartathon-verified-d032",
    "split_seed": 42,
    "ultralytics_version": "8.4.153",
    "image_size": 640,
    "confidence_threshold": 0.0,
    "gpu": "Tesla T4",
    "notes": "Actual metrics from frozen Smartathon test split",
    "metrics": { "precision": 0.0, "recall": 0.0, "f1": 0.0, "map50": 0.0, "map50_95": 0.0, "threshold": 0.0, "split": "test" }
  },
  "loaded_at": "2026-01-10T12:01:00Z"
}
```

`metadata` is read verbatim from `models/model_metadata.json`; unknown keys are preserved in
`metrics`/`per_source`. Never fabricate values. All provenance fields are optional, so an older or
hand-written metadata file still loads.

## 3. Image inference

`POST /api/v1/inference/image` — `multipart/form-data`

| Field | Type | Required | Rules |
|---|---|---|---|
| `file` | file | yes | jpg/jpeg/png/bmp/webp; max `MAX_UPLOAD_MB`; real image content |
| `confidence_threshold` | float | no | 0.01–0.99, default from settings |
| `image_size` | int | no | multiple of 32, 256–1536, default from settings |

`CONFIDENCE_THRESHOLD` defaults to **0.29**, the value frozen on validation for the promoted E01
checkpoint (`models/model_metadata.json`). It was not selected on the test split, and the app never
changes it automatically.

`200` response:

```json
{
  "filename": "3f2c..._annotated.jpg",
  "original_filename": "road.jpg",
  "output_url": "/api/v1/files/outputs/3f2c..._annotated.jpg",
  "width": 1920,
  "height": 1080,
  "detections": [ { "...": "Detection" } ],
  "detection_count": 1,
  "confidence_threshold": 0.29,
  "image_size": 640,
  "processing_time_ms": 148.2,
  "model_name": "best"
}
```

Errors: `413` too large, `415` unsupported type, `400` invalid/corrupt image or bad parameter,
`503` model unavailable, `500` inference failure.

## 4. Video job creation

`POST /api/v1/inference/video` — `multipart/form-data`

| Field | Type | Required | Rules |
|---|---|---|---|
| `file` | file | yes | MP4/M4V/MOV/AVI/MKV/WebM/WMV/FLV/MPEG/TS, decodable; max `MAX_UPLOAD_MB` |
| `confidence_threshold` | float | no | 0.01–0.99 |
| `image_size` | int | no | multiple of 32, 256–1536 |

`202` response:

```json
{ "job_id": "9b1d...", "status": "queued", "message": "Video accepted. Poll the job endpoint for progress." }
```

Errors: `400` invalid/undecodable video, `413`, `415`, `503` model unavailable.

Output: H.264 (`avc1`) MP4 with `+faststart`, served with `Range` support so browsers can play it
inline.

## 5. Job status

`GET /api/v1/jobs/{job_id}` -> `200`

```json
{
  "job_id": "9b1d...",
  "status": "processing",
  "progress": 42.5,
  "message": "Processing frames",
  "original_filename": "drive.mp4",
  "total_frames": 900,
  "processed_frames": 383,
  "frames_with_detections": 120,
  "total_detections": 180,
  "original_fps": 30.0,
  "processing_seconds": 21.3,
  "inference_fps": 18.0,
  "video_width": 1920,
  "video_height": 1080,
  "output_filename": null,
  "output_url": null,
  "error": null,
  "created_at": "2026-01-10T12:00:00Z",
  "started_at": "2026-01-10T12:00:01Z",
  "completed_at": null,
  "confidence_threshold": 0.29,
  "image_size": 640
}
```

- `status`: `queued` | `processing` | `completed` | `failed`.
- `progress` is 0–100. If the container does not expose a frame count, progress is an estimate and
  reaches 100 only on completion.
- `total_detections` counts frame-level detections; it is **not** a unique pothole count.
- `inference_fps` is approximate end-to-end pipeline FPS (`processed_frames / processing_seconds`).
- Jobs are in memory; restarting the backend clears them (`404` afterwards).

`404` unknown job.

## 6. Job result

`GET /api/v1/jobs/{job_id}/result`

- `200` with the same payload as job status when `completed`.
- `409` when queued/processing/failed (check `status`/`error` on the status endpoint).
- `404` unknown job.

## 7. Output files

`GET /api/v1/files/outputs/{filename}?download=true|false`

- `200` serves the image/video. `download=true` sets `Content-Disposition: attachment`.
- Only generated names matching `^[A-Za-z0-9._-]+\.(jpg|jpeg|png|mp4)$` under `OUTPUT_DIR` are
  allowed.
- `404` unknown or disallowed file.

## 8. Error responses

Custom errors return FastAPI's standard shape:

```json
{ "detail": "Unsupported image type. Allowed: jpg, jpeg, png, bmp, webp" }
```

Validation errors from FastAPI may return a `422` with `detail` as an array of field errors. The
frontend normalizes both shapes.

## 9. Frontend type mapping

| Backend schema | TypeScript |
|---|---|
| `HealthResponse` | `HealthResponse` |
| `ModelStatusResponse` | `ModelStatusResponse` |
| `ImageInferenceResponse` | `ImageInferenceResponse` |
| `VideoJobCreateResponse` | `VideoJobCreateResponse` |
| `VideoJobResponse` | `VideoJobResponse` |
| `Detection` | `Detection` |
| `ApiError` | `ApiError` |
