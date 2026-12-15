# Model artifacts

This directory holds the locally trained weights. They are not committed to Git.

Place the manually trained artifacts here:

```text
models/
├── best.pt                 # required for inference
└── model_metadata.json     # optional; actual evaluation values only
```

- Fine-tune with `training/colab/finetune_yolo26m_pothole.ipynb` in Google Colab.
- `best.pt` must be a **YOLO26** detection model with one class named `pothole` (class ID 0).
- The starting checkpoint is the official `yolo26m.pt` (D-033); the external
  `dronefreak/hrp4k-yolo26m` checkpoint is retired and never substituted.
- `model_metadata.json` is copied from `training-results/<EXPERIMENT>/model_metadata.json`. It is
  generated from measured values only.
- The application starts without `best.pt`, but image and video inference return `503`.
- No COCO, YOLOv8, YOLO11, RT-DETR, or other fallback weights are substituted.
- Model weights are excluded from Git by `.gitignore`.
- Weights inherit AGPL-3.0 from Ultralytics and are for local use only; do not redistribute them.
