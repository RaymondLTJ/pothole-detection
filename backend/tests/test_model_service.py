"""Unit tests for model service helpers and detection extraction."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.config import Settings
from app.services.model_service import (
    ModelService,
    find_class_id,
    normalize_class_names,
)


class _Array:
    """Minimal tensor-like wrapper for ultralytics boxes."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._array


def test_normalize_class_names_accepts_dict_and_list() -> None:
    assert normalize_class_names({0: "pothole"}) == {0: "pothole"}
    assert normalize_class_names({"0": "pothole"}) == {0: "pothole"}
    assert normalize_class_names(["pothole"]) == {0: "pothole"}
    assert normalize_class_names(None) == {}


def test_find_class_id_is_case_insensitive() -> None:
    assert find_class_id({0: "Pothole"}) == 0
    assert find_class_id({1: "car"}) is None


def test_missing_weights_status(settings: Settings) -> None:
    service = ModelService(settings)
    assert service.load() is False
    status = service.status()
    assert status.available is False
    assert status.reason
    assert status.class_names == []


def test_extract_detections_clips_boxes(settings: Settings) -> None:
    service = ModelService(settings)
    service._class_map = {0: "pothole"}
    boxes = SimpleNamespace(
        xyxy=_Array(np.array([[-10.0, 5.0, 150.0, 95.0]])),
        conf=_Array(np.array([0.9])),
        cls=_Array(np.array([0])),
    )
    results = [SimpleNamespace(boxes=boxes)]
    detections = service._extract_detections(results, (100, 100, 3))

    assert len(detections) == 1
    detection = detections[0]
    assert detection.bbox_xyxy == [0.0, 5.0, 100.0, 95.0]
    assert detection.bbox_xywhn == [0.5, 0.5, 1.0, 0.9]
    assert detection.class_name == "pothole"


def test_extract_detections_ignores_degenerate_boxes(settings: Settings) -> None:
    service = ModelService(settings)
    service._class_map = {0: "pothole"}
    boxes = SimpleNamespace(
        xyxy=_Array(np.array([[10.0, 10.0, 10.5, 40.0]])),
        conf=_Array(np.array([0.9])),
        cls=_Array(np.array([0])),
    )
    assert service._extract_detections([SimpleNamespace(boxes=boxes)], (100, 100, 3)) == []
