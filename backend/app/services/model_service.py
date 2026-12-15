"""YOLO26 model loading, status, and serialized inference."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings
from app.errors import InferenceError, ModelUnavailableError
from app.schemas.common import Detection
from app.schemas.status import ModelMetadata, ModelStatusResponse

logger = logging.getLogger(__name__)


def normalize_class_names(names: Any) -> dict[int, str]:
    """Normalize Ultralytics names (dict or list) to {int: name}."""
    if isinstance(names, dict):
        result: dict[int, str] = {}
        for key, value in names.items():
            try:
                index = int(key)
            except (TypeError, ValueError):
                continue
            result[index] = str(value)
        return result
    if isinstance(names, (list, tuple)):
        return {index: str(value) for index, value in enumerate(names)}
    return {}


def find_class_id(names: dict[int, str], target: str = "pothole") -> int | None:
    target_normalized = target.strip().lower()
    for class_id, name in names.items():
        if name.strip().lower() == target_normalized:
            return class_id
    return None


class ModelService:
    """Owns the single YOLO model instance and serializes inference."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any | None = None
        self._reason = "Model has not been loaded."
        self._loaded_at: str | None = None
        self._device = "cpu"
        self._class_names: list[str] = []
        self._class_map: dict[int, str] = {}
        self._pothole_class_id: int | None = None
        self._model_name: str | None = None
        self._metadata: ModelMetadata | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    # ------------------------------------------------------------------ status
    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def reason(self) -> str | None:
        return None if self.available else self._reason

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_name(self) -> str | None:
        return self._model_name

    def status(self) -> ModelStatusResponse:
        return ModelStatusResponse(
            available=self.available,
            model_path=str(self.settings.model_path),
            model_name=self._model_name,
            device=self._device,
            class_names=list(self._class_names),
            pothole_class_id=self._pothole_class_id,
            confidence_threshold=self.settings.confidence_threshold,
            image_size=self.settings.image_size,
            reason=self.reason,
            metadata=self._metadata,
            loaded_at=self._loaded_at,
        )

    # -------------------------------------------------------------------- load
    def load(self) -> bool:
        """Attempt to load the custom model. Returns True when available."""
        with self._load_lock:
            self._metadata = self._read_metadata()
            self._reset_model_fields()

            try:
                self._device = self._resolve_device()
            except Exception as exc:  # device configuration problem
                self._reason = f"Device configuration error: {exc}"
                logger.error(self._reason)
                return False

            path = self.settings.model_path
            if not path.is_file():
                self._reason = (
                    f"Model file not found at {path}. "
                    "Train the model in Colab and copy best.pt to models/best.pt."
                )
                logger.warning(self._reason)
                return False

            try:
                from ultralytics import YOLO  # lazy import; app starts without it
            except Exception as exc:  # pragma: no cover - dependency issue
                self._reason = f"Ultralytics is not available: {exc}"
                logger.error(self._reason)
                return False

            try:
                model = YOLO(str(path))
                task = str(getattr(model, "task", "") or "").strip().lower()
                if task and task != "detect":
                    raise ValueError(f"expected a detection model, got task='{task}'")

                class_map = normalize_class_names(getattr(model, "names", {}))
                if not class_map:
                    raise ValueError("model exposes no class names")

                pothole_id = find_class_id(class_map, "pothole")
                if pothole_id is None:
                    raise ValueError(
                        "model has no class named 'pothole'; class names are "
                        + ", ".join(sorted(class_map.values()))
                    )

                self._model = model
                self._class_map = class_map
                self._class_names = [class_map[index] for index in sorted(class_map)]
                self._pothole_class_id = pothole_id
                self._model_name = path.stem
                self._loaded_at = datetime.now(timezone.utc).isoformat()
                self._reason = "Model unavailable."
                logger.info(
                    "Loaded YOLO model %s on %s (classes: %s)",
                    path,
                    self._device,
                    self._class_names,
                )
                return True
            except Exception as exc:
                logger.exception("Failed to load YOLO model from %s", path)
                self._reason = f"Failed to load model: {exc}"
                return False

    def _reset_model_fields(self) -> None:
        self._model = None
        self._class_map = {}
        self._class_names = []
        self._pothole_class_id = None
        self._model_name = None
        self._loaded_at = None
        self._reason = "Model has not been loaded."

    def _resolve_device(self) -> str:
        requested = (self.settings.device or "auto").strip()
        normalized = requested.lower()
        if normalized == "auto":
            try:
                import torch

                return "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        if normalized.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "CUDA was requested but is not available. Use DEVICE=auto or DEVICE=cpu."
                    )
                requested = "cuda:0" if normalized == "cuda" else requested
            except ImportError as exc:
                raise RuntimeError(f"PyTorch is not installed: {exc}") from exc
        return requested

    def _read_metadata(self) -> ModelMetadata | None:
        path: Path = self.settings.model_metadata_path
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("metadata root must be an object")
            return ModelMetadata.model_validate(raw)
        except Exception:
            logger.warning("Ignoring invalid model metadata at %s", path, exc_info=True)
            return None

    # ---------------------------------------------------------------- predict
    def predict(
        self,
        image: np.ndarray,
        confidence_threshold: float,
        image_size: int,
    ) -> tuple[list[Detection], float]:
        """Run one prediction. Serialized to protect local GPU/CPU memory."""
        if self._model is None:
            raise ModelUnavailableError(self._reason)

        if image is None or image.size == 0:
            raise InferenceError("Cannot run inference on an empty image.")

        started = time.perf_counter()
        with self._inference_lock:
            try:
                results = self._model.predict(
                    source=image,
                    conf=confidence_threshold,
                    imgsz=image_size,
                    device=self._device,
                    iou=0.7,
                    max_det=300,
                    verbose=False,
                )
                detections = self._extract_detections(results, image.shape)
            except Exception as exc:
                logger.exception("YOLO inference failed")
                self._release_cuda_cache()
                raise InferenceError(f"Model inference failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return detections, elapsed_ms

    def _extract_detections(
        self, results: Any, shape: tuple[int, ...]
    ) -> list[Detection]:
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        height, width = int(shape[0]), int(shape[1])
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        if len(xyxy) == 0:
            return []

        detections: list[Detection] = []
        for box, confidence, class_id in zip(xyxy, confidences, class_ids, strict=False):
            x1 = max(0.0, min(float(box[0]), float(width)))
            y1 = max(0.0, min(float(box[1]), float(height)))
            x2 = max(0.0, min(float(box[2]), float(width)))
            y2 = max(0.0, min(float(box[3]), float(height)))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue

            confidence_value = float(confidence)
            if confidence_value < 0.0 or confidence_value > 1.0:
                continue

            class_name = self._class_map.get(int(class_id), f"class_{int(class_id)}")
            normalized = [
                round((x1 + x2) / 2.0 / width, 6),
                round((y1 + y2) / 2.0 / height, 6),
                round((x2 - x1) / width, 6),
                round((y2 - y1) / height, 6),
            ]
            detections.append(
                Detection(
                    class_id=int(class_id),
                    class_name=class_name,
                    confidence=round(confidence_value, 4),
                    bbox_xyxy=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    bbox_xywhn=normalized,
                )
            )
        return detections

    @staticmethod
    def _release_cuda_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
