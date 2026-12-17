# Architecture

## 1. Overview

Modular monolith with three runtime pieces:

```
Browser (React + TS, Vite)
        |  /api/v1 (dev proxy, prod same origin)
        v
FastAPI (Uvicorn, 127.0.0.1:8000)
  ├── API routers: health, model, image_inference, video_inference, jobs, files
  ├── Services: model_service, image_service, video_service, job_service, storage_service
  ├── Schemas: Pydantic request/response models
  └── Utils: files, imaging, logging
        |
        ├── models/best.pt (+ model_metadata.json)  [manually supplied]
        ├── uploads/  (incoming, temporary)
        └── outputs/  (annotated images/videos)
```

No database, queue broker, or cloud service. Jobs live in memory. The model is loaded once per
process and reused.

## 2. Backend modules

| Module | Responsibility |
|---|---|
| `app/main.py` | App factory, lifespan (storage init + model load attempt), routers, CORS, SPA serving |
| `app/config.py` | Pydantic settings, project root resolution, directory creation |
| `app/api/health.py` | `GET /health` |
| `app/api/model.py` | `GET /model/status` |
| `app/api/image_inference.py` | `POST /inference/image` |
| `app/api/video_inference.py` | `POST /inference/video` |
| `app/api/jobs.py` | `GET /jobs/{id}`, `GET /jobs/{id}/result` |
| `app/api/files.py` | Safe output file retrieval (`GET /files/outputs/{name}`) |
| `app/services/model_service.py` | Load/validate YOLO weights, status, serialized predict, metadata |
| `app/services/image_service.py` | Validate image, run inference, draw boxes, save JPEG |
| `app/services/video_service.py` | Validate video, frame loop, writer, stats, cleanup |
| `app/services/job_service.py` | In-memory job registry, transitions, progress, executor |
| `app/services/storage_service.py` | Paths, UUID names, streaming size-limited saves, cleanup |
| `app/schemas/*` | Typed API contracts |
| `app/utils/files.py` | Extension/magic/size validation helpers |
| `app/utils/imaging.py` | Drawing helpers |

## 3. Inference flow

### Image
1. Router reads UploadFile with size limit into a UUID file in `uploads/`.
2. Validate extension, magic bytes, and decode (`cv2.imdecode` / PIL).
3. `model_service.predict` under `threading.Lock` (serialization).
4. Extract boxes: clamp to bounds, normalize coordinates, drop invalid.
5. Draw boxes/confidences, write JPEG to `outputs/`.
6. Return detections, timing, dimensions, output URL.
7. Delete input upload in `finally`.

### Video
1. Router streams upload to `uploads/` with size limit.
2. Validate extension/magic and open with `cv2.VideoCapture`; read width/height/fps/frame count.
3. Create job (`queued`) and submit to a single-worker `ThreadPoolExecutor`.
4. Job worker moves to `processing`, opens the capture and an H.264 writer (FFmpeg bundled with
   `imageio-ffmpeg`), then loops frames: infer -> draw -> encode; updates counters/progress under a lock.
5. On completion: flush/verify the encoder, `completed`, output URL, stats. On error: `failed`,
   message, cleanup.
6. Upload is deleted in `finally`; capture/writer released in `finally`.
7. HTTP request is never blocked for the whole processing duration.

Progress formula: `processed / total * 100` when total frames > 0, otherwise a capped estimate based
on elapsed time (`min(95, ...)`) until completion. This is documented as approximate.

## 4. Concurrency and GPU safety

- One model instance; a `threading.Lock` covers `model.predict`.
- Video executor uses `VIDEO_WORKERS` (default 1) to avoid VRAM exhaustion.
- Job registry guarded by an `RLock`.
- No streaming concurrency beyond one video job by default.

## 5. Storage layout

```
uploads/   UUID.ext input files (temporary)
outputs/   <stem>_annotated.jpg | <stem>_annotated.mp4
models/    best.pt, model_metadata.json
```

Output URLs are served by a constrained endpoint, not a directory listing/static mount. Only
`^[A-Za-z0-9._-]+\.(jpg|jpeg|png|mp4)$` names are accepted; resolved path must remain under
`OUTPUT_DIR`.

## 6. Frontend architecture

- `src/pages`: Dashboard, ImageDetection, VideoDetection, NotFound.
- `src/components`: Layout/Nav, UploadDropzone, StatusBadge, DetectionTable, ProgressBar, Alert.
- `src/services/api.ts`: typed fetch wrappers and error normalization.
- `src/types/api.ts`: interfaces mirroring Pydantic schemas.
- `src/hooks/useModelStatus.ts`, `useJobPolling.ts`.
- `src/utils/format.ts`: bytes, duration, percent.
- Styling: single global CSS with CSS variables; responsive grid; no heavy UI framework.
- State: local component state; no Redux.

## 7. Deployment/runtime

- Development: Vite on `:5173`, proxy `/api` to `:8000`.
- Production: `npm run build`, FastAPI serves `frontend/dist` with SPA fallback when present.
- Startup scripts: `scripts/start-backend.ps1`, `scripts/start-frontend.ps1`, `scripts/start-app.ps1`.
- Health check script: `scripts/check-environment.py`.

## 8. Key decisions

See `docs/DECISIONS.md`. Notable: no database, in-memory jobs, single-class model, no model fallback,
one-worker video queue, output endpoint instead of static directory exposure.
