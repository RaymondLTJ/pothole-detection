"""Drawing helpers for annotated images and video frames."""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.common import Detection

_BOX_COLOR = (60, 220, 60)
_TEXT_COLOR = (255, 255, 255)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels on a BGR image in place and return it."""
    if not detections:
        return image

    height, width = image.shape[:2]
    thickness = max(2, int(round(min(height, width) / 400)))
    font_scale = max(0.45, min(1.0, min(height, width) / 900))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for detection in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox_xyxy)
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(image, (x1, y1), (x2, y2), _BOX_COLOR, thickness)

        label = f"{detection.class_name} {detection.confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        label_top = max(0, y1 - text_height - baseline - 6)
        cv2.rectangle(
            image,
            (x1, label_top),
            (x1 + text_width + 8, label_top + text_height + baseline + 6),
            _BOX_COLOR,
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1 + 4, label_top + text_height + 3),
            font,
            font_scale,
            _TEXT_COLOR,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return image
