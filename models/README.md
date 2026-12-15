# Model artifacts

`models/best.pt` is the delivered E01 checkpoint and **is committed to this repository** under
AGPL-3.0 (D-039), so a clone can run inference immediately.

```text
models/
├── best.pt                # required for inference; E01_yolo26m_640_smartathon
└── model_metadata.json    # measured evaluation values only, displayed verbatim by the UI
```

- Fine-tuned in Google Colab from the official `yolo26m.pt` (D-033). The external
  `dronefreak/hrp4k-yolo26m` checkpoint is retired and never substituted.
- `best.pt` must be a **YOLO26** detection model with one class named `pothole` (class ID 0).
- `model_metadata.json` is copied from `training-results/<EXPERIMENT>/model_metadata.json` and is
  generated from measured values only.
- The application starts without `best.pt`, but image and video inference return `503`.
- No COCO, YOLOv8, YOLO11, RT-DETR, or other fallback weights are substituted.
- `best.pt` is AGPL-3.0 (checkpoint `license` key: `AGPL-3.0 (https://ultralytics.com/license)`); see
  the repository `LICENSE`. Source and training scripts are in this repository.
- Other checkpoints (`*.pt`) and datasets stay out of Git; `.gitignore` excludes them.
