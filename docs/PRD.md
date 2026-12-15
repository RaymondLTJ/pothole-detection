# Product Requirements Document (PRD)

## 1. Vision

Deliver a trustworthy, local-first pothole detection tool that a single engineer can run on a
Windows laptop. The tool must demonstrate a real computer vision pipeline — a custom YOLO26
single-class detector trained on pothole datasets, a reproducible evaluation protocol, and a clean
web application for image and video inference.

The project succeeds only if both tracks succeed:

1. **Application readiness** — upload, infer, visualize, download, and inspect results reliably.
2. **Model quality** — genuine, independently evaluated Precision/Recall/F1/mAP50. Application
   readiness never implies model quality.

## 2. Target user

- A developer/researcher who owns the dataset workflow and trains the model in Google Colab.
- A local user (one at a time) who uploads road images or dashcam videos and inspects detections.
- No authentication, multi-tenant usage, cloud deployment, or mobile support is in scope.

## 3. Problem statement

Manual road inspection is slow. A local detector can pre-screen images and video for potholes,
producing annotated outputs and detection metadata without sending data to third parties.

## 4. Goals

- Detect potholes in still images with annotated output and structured detections.
- Detect potholes frame-by-frame in videos with progress tracking and annotated output video.
- Never send data or inference to a cloud service.
- Provide a reproducible dataset preparation + Colab training workflow.
- Report real metrics with a frozen, group-aware test split.

## 5. Non-goals (MVP)

- Real-time multi-camera monitoring.
- Object tracking or unique-pothole counting across frames.
- GPS/geolocation, severity classification, or repair prioritization.
- User accounts, persistence/database, cloud storage, deployment to a public host.
- Mobile app, model training on the user's machine, or automatic dataset download.

## 6. User stories

| ID | As a... | I want to... | So that... |
|---|---|---|---|
| US-1 | user | see model availability and version | I know whether inference can run |
| US-2 | user | upload/drag an image and set a confidence threshold | I can inspect detections interactively |
| US-3 | user | view and download an annotated image | I can share evidence |
| US-4 | user | upload a video and see progress | I know the job is running and can wait |
| US-5 | user | play/download the annotated video | I can review the whole route |
| US-6 | user | see per-job video statistics | I can judge processing throughput |
| US-7 | user | get clear errors (no model, bad file, oversized, failure) | I can recover without guessing |
| US-8 | maintainer | reproduce dataset splits and training | experiments are comparable |

## 7. MVP features

### Dashboard
- App name, backend health, model status, model name/version (only if actual metadata exists),
  available inference modes, device and threshold information.

### Image detection
- Upload (click or drag/drop), preview, threshold and image-size controls, detect action, loading
  state, annotated result, detection list (class, confidence, box), download.

### Video detection
- Upload a video, preview, threshold and image-size controls, start job, progress polling, status
  (`queued`/`processing`/`completed`/`failed`), annotated playback, download, summary stats.

### Error/loading handling
- Missing model, unsupported/oversized/invalid upload, backend unreachable, failed job.
- No placeholder detections or invented metrics.

## 8. Success criteria

- All acceptance criteria in the master prompt are met at the application level.
- Model research objective (P/R/F1/mAP50 >= 0.85) is evaluated on a frozen, independent test set
  and reported honestly. Meeting it is not assumed. Measured so far: E01 test F1 0.723 / mAP50 0.738;
  E04 (dataset v2) test F1 0.725 / mAP50 0.735. The objective is not met, and E04 failed its
  pre-registered validation gate. The delivered model is E01 (D-038).

## 9. Assumptions

- The user provides `models/best.pt` trained in Colab.
- Local hardware may be CPU-only; the app must work with CPU inference (slower).
- Datasets are downloaded and prepared manually by the user.
- Video processing may be slow; asynchronous jobs are required.
