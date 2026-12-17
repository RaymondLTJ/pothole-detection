# Pothole Detection — Local YOLO26 Application

Local-first, single-class pothole detection for images and videos. A YOLO26m checkpoint fine-tuned
manually in Google Colab is served by FastAPI; a React + TypeScript UI displays annotated results.

- **No cloud inference, no database, no authentication.**
- **No automatic dataset download or training.**
- **No fabricated metrics.** Only measured values are displayed.
- **Delivered model:** E01 (`yolo26m`, Smartathon, 640 px). Measured test F1 0.723 / mAP50 0.738, so the
  0.85 objective is **not met**; this is documented in `docs/DECISIONS.md` (D-037, D-038).

## Quick start

Prerequisites: Windows 10/11, PowerShell, **Python 3.11**, and Node.js **20.19+** or **22.12+**.

```powershell
cd C:\MyProjects\pothole-detection

# 1. Backend environment
py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 2. Frontend dependencies
npm --prefix frontend install

# 3. Optional: copy the default configuration
Copy-Item backend\.env.example backend\.env

# 4. Start backend + frontend
.\scripts\start-app.ps1
```

Open **http://127.0.0.1:5173**. The API is at **http://127.0.0.1:8000**, API docs at
**http://127.0.0.1:8000/docs**.

The trained model is already at `models/best.pt`. If it is missing, the app still starts, but
image/video inference returns `503`; COCO or other fallback weights are never substituted.

If PowerShell blocks the script, run it with a process-scoped policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\start-app.ps1
```

## 1. Requirements

| Component | Supported |
|---|---|
| OS | Windows 10/11 (PowerShell); the code is portable, the start scripts are PowerShell |
| Python | **3.11** (pinned `ultralytics==8.4.153` is not published for 3.14) |
| Node.js | 20.19+ or 22.12+ (required by Vite 8) |
| GPU | optional; CUDA PyTorch is used when available, CPU works but is slower |
| Disk | ~4–5 GB for dependencies; model 44 MB; optional dataset copies |
| Video input | MP4, M4V, MOV, AVI, MKV, WebM, WMV, FLV, MPEG, TS (must be decodable by OpenCV) |

Check the machine before installing:

```powershell
python scripts\check-environment.py
```

## 2. Install

### Backend

```powershell
py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Activation is optional; all commands below call `backend\.venv\Scripts\python.exe` directly.

If `py -3.11` is not available, use any Python 3.11 interpreter to create the venv:

```powershell
python -m venv backend\.venv
```

### Frontend

```powershell
npm --prefix frontend install
```

### Configuration

Defaults work without a `.env` file. To customize:

```powershell
Copy-Item backend\.env.example backend\.env
```

Relative paths in `backend\.env` resolve against the project root, not `backend/`.

## 3. Model files

The project ships the final E01 checkpoint:

```text
models/
├── best.pt                # E01_yolo26m_640_smartathon (YOLO26m, class 0 = pothole)
└── model_metadata.json    # measured metrics and provenance, displayed verbatim by the UI
```

Verify the checkpoint:

```powershell
(Get-FileHash models\best.pt -Algorithm SHA256).Hash.ToLower()
# expected: a0f593277de858e450251485766c20321704910f823de255c64925bd4aa9d637
```

The model must be a YOLO26 detection checkpoint with a class named `pothole` (class ID 0). To replace
it, copy the new `best.pt` (and optionally a metadata JSON with only measured values) into `models/`,
then restart the backend so the loaded model is refreshed.

`models/best.pt` is committed to this repository under **AGPL-3.0**, so a fresh clone can run inference
immediately. The checkpoint's embedded `license` key is `AGPL-3.0 (https://ultralytics.com/license)`;
see `LICENSE` and the License section below.

If `models/best.pt` is absent, `/api/v1/model/status` reports `available: false` with a reason, and
inference endpoints return `503`.

## 4. Start the application

Recommended (backend in a new window, frontend in the current one):

```powershell
.\scripts\start-app.ps1
```

Or start the two processes separately:

```powershell
.\scripts\start-backend.ps1     # http://127.0.0.1:8000
.\scripts\start-frontend.ps1    # http://127.0.0.1:5173
```

Production-style local run (build the frontend once, then serve it from FastAPI):

```powershell
npm --prefix frontend run build
.\scripts\start-app.ps1 -Production
# UI: http://127.0.0.1:8000
```

URLs:

- UI: http://127.0.0.1:5173 (development) or http://127.0.0.1:8000 (production)
- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/api/v1/health

Stop with `Ctrl+C` in the running window, or close the server windows. The first backend start takes a
few seconds while PyTorch and Ultralytics import; wait for `Application startup complete` before
opening the UI.

## 5. Verify the setup

With the backend running:

```powershell
curl.exe -s http://127.0.0.1:8000/api/v1/health
curl.exe -s http://127.0.0.1:8000/api/v1/model/status
```

Expected in the model status: `"available": true`, `"class_names": ["pothole"]`,
`"pothole_class_id": 0`, `"confidence_threshold": 0.29`, `"image_size": 640`, and the E01 metadata.

Test one image:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/inference/image `
  -F "file=@C:\path\to\photo.jpg"
```

The response includes `detection_count`, the `detections` array, and an `output_url` for the annotated
JPEG. Open `http://127.0.0.1:8000<output_url>` to view it. Uploads are written under `uploads/` and
annotated files under `outputs/`.

## 6. Configuration reference

`backend/.env` (defaults shown):

```dotenv
MODEL_PATH=models/best.pt
MODEL_METADATA_PATH=models/model_metadata.json
DEVICE=auto
CONFIDENCE_THRESHOLD=0.29
IMAGE_SIZE=640
MAX_UPLOAD_MB=200
UPLOAD_DIR=uploads
OUTPUT_DIR=outputs
VIDEO_WORKERS=1
OUTPUT_RETENTION_HOURS=24
CORS_ORIGINS=http://127.0.0.1:5173,http://localhost:5173
```

- `DEVICE=auto` uses CUDA when available, otherwise CPU.
- `CONFIDENCE_THRESHOLD=0.29` was selected on validation for E01 and frozen before the single test
  evaluation (D-035). The UI reads the value from `/api/v1/model/status`, so client and server stay in
  sync.
- `VIDEO_WORKERS=1` keeps inference serialized; increasing it is not recommended on local hardware.
- `OUTPUT_RETENTION_HOURS` controls cleanup of old annotated files; job state itself is in memory and
  is cleared by a backend restart.

## 7. Using the app

- **Dashboard** (`/`): model availability, device, threshold, and measured metadata.
- **Image** (`/image`): upload an image, inspect detections, view/download the annotated result.
- **Video** (`/video`): upload a video, follow job progress, then play or download the annotated video.

Video jobs are processed frame by frame and tracked in memory. Restarting the backend clears the job
list; completed files under `outputs/` remain until retention cleanup. Detections are per frame – there
is no tracking, so frame counts are **not** unique pothole counts.

Annotated videos are encoded as H.264 (`libx264`, via the FFmpeg binary bundled with
`imageio-ffmpeg`) so the browser can play them inline. The result is also downloadable as MP4.

### API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/health` | app health + model availability |
| GET | `/api/v1/model/status` | model details, device, metadata |
| POST | `/api/v1/inference/image` | upload and annotate an image |
| POST | `/api/v1/inference/video` | upload video, returns job ID |
| GET | `/api/v1/jobs/{job_id}` | job status/progress |
| GET | `/api/v1/jobs/{job_id}/result` | completed job payload |
| GET | `/api/v1/files/outputs/{filename}` | annotated output file |

Full contract: `docs/API_CONTRACT.md`.

## 8. Tests

```powershell
# Backend
backend\.venv\Scripts\python.exe -m pytest backend\tests -q

# Dataset / training tooling
backend\.venv\Scripts\python.exe -m pytest training\tests -q

# Frontend
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run build
```

Automated inference tests use a deterministic fake model: they verify plumbing, not accuracy. Real
model integration requires `models/best.pt`; never treat mocked results as evaluation.

## 9. Project structure

```text
backend/           FastAPI app, services, schemas, tests, requirements
frontend/          React + TypeScript + Vite UI
training/          Colab notebook + dataset preparation scripts + evaluator + tests
training-results/  per-experiment metric records (weights are not committed)
data/              raw / processed / audit (not committed)
models/            best.pt + model_metadata.json
uploads/           temporary inputs
outputs/           annotated results
scripts/           PowerShell starters + environment check
docs/              product, architecture, dataset, training, evaluation, API docs
```

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| UI says model unavailable | Check `models/best.pt` exists and is a YOLO26 detection model; inspect `/api/v1/model/status` reason; restart the backend after replacing weights |
| Backend will not start | Use Python 3.11 and reinstall `backend\requirements.txt`; check the traceback in the backend window |
| PowerShell blocks `start-app.ps1` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `npm` not found | Install Node.js 20.19+ or 22.12+ and reopen the terminal |
| Frontend cannot reach API | Start the backend on `127.0.0.1:8000`; Vite proxies `/api`; check `CORS_ORIGINS` |
| Port 8000 or 5173 already in use | Stop the other process or change the port in `scripts/start-backend.ps1` / Vite config |
| Upload rejected with 413 | Increase `MAX_UPLOAD_MB` or use a smaller file |
| Video job fails | Read the job `error`; reinstall `backend\requirements.txt` so `imageio-ffmpeg` (FFmpeg + libx264) is available; confirm the container is decodable |
| Video will not play in the UI | Only H.264 MP4 output is produced. Files created before D-040 were `mp4v` and are not browser-playable; re-run the job |
| Video is slow | CPU inference is expected; use CUDA PyTorch or a smaller `IMAGE_SIZE` |
| Jobs disappear | Job state is in memory; restarting the backend clears it. Output files remain |
| `ultralytics==8.4.153` fails to install | The venv is not Python 3.11; rebuild it with `py -3.11` |
| Model loads slowly on first request | PyTorch/Ultralytics import and weight loading happen at startup; wait for the log line |

## 11. Limitations

- No object tracking: frame detections are not unique pothole counts.
- No GPS, severity classification, multi-camera, authentication, or persistence.
- The delivered model is E01: test F1 0.723 / mAP50 0.738 at threshold 0.29, below the 0.85 objective.
  E04 (dataset v2) was measured and rejected (D-037); E01 is final (D-038).
- The dataset is Smartathon only: every image is a 640×640 close-up, there are no verified negatives,
  and there is no independent unseen-source test tier. Wide-shot/4K performance and the empty-road
  false-positive rate are **unmeasured**.
- 3,309 Smartathon images have no trustworthy sequence id and are split at image level; residual
  near-duplicate leakage is possible and is not claimed otherwise.
- The external HF YOLOv8s reference (test F1 0.813) is optimistic because its training split is leaky
  and may overlap this test set; it is not a project result.
- The delivered checkpoint and this code are distributed under AGPL-3.0; see the License section.
- Chitale is excluded unless licensing/provenance is verified; Zenodo 13334878 is excluded unless
  object-level boxes are verified.

## 12. Reproducing the model (reference only)

Training is **not** required to run the application, and no further training is planned. The delivered
E01 run used the official `yolo26m.pt` starting point on the frozen Smartathon split at 640 px; see
`docs/FINETUNING_STRATEGY.md` and `docs/EXPERIMENT_TRACKING.md`.

Dataset preparation, bundle creation, and Colab commands are documented in `training/README.md`.
The Colab notebook is currently left on the rejected E04 recipe for reproducibility; do not run it
unless you deliberately intend a new experiment.

## 13. License

- **Code and model weights:** GNU Affero General Public License v3.0 (`LICENSE`). `models/best.pt` is a
  fine-tune of the official Ultralytics `yolo26m.pt` checkpoint and inherits its AGPL-3.0 terms. The
  training scripts and experiment records that produced it are in this repository.
- **Dataset:** Smartathon only, recorded license **Public Domain**
  (https://universe.roboflow.com/smartathon/new-pothole-detection). Raw images, labels, manifests, and
  dataset audits are **not** committed; only the trained weights and code are distributed.
- The third-party reference checkpoint `hf_yolov8s_smartathon.pt` is not part of this repository and is
  not licensed for redistribution here.
- If you expose the app over a network, AGPL §13 requires offering the corresponding source to users;
  this repository is that source. This is not legal advice.

Copyright (c) 2026 Raymond Tjen. Ultralytics YOLO26 and the base checkpoint are copyright Ultralytics.
