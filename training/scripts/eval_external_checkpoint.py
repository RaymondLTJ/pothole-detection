"""One-off evaluation of the external HF YOLOv8s checkpoint on the Smartathon-only split.

Ported from the Colab notebook's build_items/evaluate flow so the shared evaluator is used
unchanged. Writes a predictions dump, a val threshold freeze, and test metrics.
"""

import csv
import json
import sys
import time
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_detections  # noqa: E402
from evaluate_detections import DEFAULT_IOU, evaluate, select_threshold  # noqa: E402

ROOT = Path("data/processed_smartathon").resolve()
MODEL_PATH = Path("models/hf_yolov8s_smartathon.pt").resolve()
OUT = Path("data/audit_hf")
OUT.mkdir(parents=True, exist_ok=True)

IMGSZ = 640
CONF = 0.001
NMS_IOU = 0.7
MAX_DET = 300
DEVICE = "cpu"

rows = list(csv.DictReader((ROOT / "split_manifest.csv").open(newline="", encoding="utf-8")))
model = YOLO(str(MODEL_PATH))
print("model names:", getattr(model, "names", None), "| task:", getattr(model, "task", None), flush=True)


def build_items(split: str) -> list[dict]:
    split_rows = [row for row in rows if row["split"] == split]
    items = []
    started = time.time()
    for index, row in enumerate(split_rows, start=1):
        image_path = ROOT / row["image_path"]
        label_path = ROOT / row["label_path"]
        result = model.predict(
            source=str(image_path),
            imgsz=IMGSZ,
            conf=CONF,
            iou=NMS_IOU,
            max_det=MAX_DET,
            device=DEVICE,
            verbose=False,
        )[0]
        height, width = result.orig_shape
        if row["is_negative"] == "true":
            ground_truth = []
        else:
            ground_truth = evaluate_detections.load_yolo_labels(label_path, width, height)

        predictions = []
        if result.boxes is not None and len(result.boxes):
            xyxy = result.boxes.xyxy.cpu().numpy().tolist()
            scores = result.boxes.conf.cpu().numpy().tolist()
            for box, score in zip(xyxy, scores):
                predictions.append(
                    [float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)]
                )

        items.append(
            {
                "image": row["image_path"],
                "split": split,
                "source": row["source"],
                "country": row.get("country", ""),
                "gt": ground_truth,
                "preds": predictions,
            }
        )
        if index % 200 == 0:
            print(f"  {split}: {index}/{len(split_rows)} ({time.time() - started:.0f}s)", flush=True)
    print(f"{split}: predicted {len(items)} image(s) in {time.time() - started:.0f}s", flush=True)
    return items


val_items = build_items("val")
(OUT / "predictions_val.json").write_text(json.dumps(val_items), encoding="utf-8")

thresholds = [round(0.05 * i, 2) for i in range(1, 20)]
selection = select_threshold(val_items, thresholds, DEFAULT_IOU, "f1")
selected = selection["selected_threshold"]
freeze = {
    "experiment": "HF_yolov8s_smartathon",
    "model": str(MODEL_PATH),
    "split": "val",
    "objective": "f1",
    "iou_threshold": DEFAULT_IOU,
    "selected_threshold": selected,
    "nms_iou": NMS_IOU,
    "max_det": MAX_DET,
    "imgsz": IMGSZ,
    "sweep": selection["sweep"],
}
(OUT / "threshold_freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
print("selected threshold:", selected, flush=True)

test_items = build_items("test")
(OUT / "predictions_test.json").write_text(json.dumps(test_items), encoding="utf-8")
metrics = evaluate(test_items, selected, DEFAULT_IOU, split="test")
metrics["experiment"] = "HF_yolov8s_smartathon"
metrics["note"] = (
    "External HF checkpoint evaluated once on the Smartathon-only test split at the threshold "
    "frozen on val. It was trained on a Roboflow Smartathon export whose split is leaky and whose "
    "images may overlap this test split, so this is an optimistic estimate, not a clean holdout."
)
(OUT / "metrics_test.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps({"fixed": metrics["fixed"], "map": metrics["average_precision"]}, indent=2), flush=True)
