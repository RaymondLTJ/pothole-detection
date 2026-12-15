# Training Plan

This document has been superseded. Training is now organised around the YOLO26m fine-tuning program.

Use these instead:

| Topic | Document |
|---|---|
| Checkpoint facts, provenance, metrics, licensing | `docs/CHECKPOINT_ANALYSIS.md` |
| Experiment matrix, data composition, balancing, promotion rules | `docs/FINETUNING_STRATEGY.md` |
| Pinned versions, T4/L4 limits, OOM ladder, VRAM recording | `docs/TRAINING_ENVIRONMENT.md` |
| Metrics, matching, threshold freezing | `docs/EVALUATION_PROTOCOL.md` |
| Run naming and artifacts | `docs/EXPERIMENT_TRACKING.md` |
| Dataset sources, mapping, splits | `docs/DATASET_STRATEGY.md` |

Notebook: `training/colab/finetune_yolo26m_pothole.ipynb`

The previous YOLOv8 workflow (`training/colab/train_yolov8_pothole.ipynb`) is retained as historical
reference only. It is not part of the current training path and its outputs must not be mixed with
YOLO26 results.
