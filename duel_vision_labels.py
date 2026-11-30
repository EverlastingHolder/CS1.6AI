"""Refine the visible Gunner label using the captured frame's native pixels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path


def refine_frame_targets(
    frames: Iterable[np.ndarray],
    server_targets: Iterable[Sequence[float]],
    person_segmenter: PersonSegmenter | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    boxes, methods = [], []
    for frame, prior in zip(frames, server_targets, strict=True):
        box = None if person_segmenter is None else person_segmenter.box(frame, prior)
        if box is not None:
            methods.append("pphumanseg")
        else:
            box = target_on_frame(frame, prior)
            methods.append("grabcut" if box is not None else "")
        boxes.append(box if box is not None else (np.nan,) * 4)
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(methods, dtype="U10")


class PersonSegmenter:
    """Find a human silhouette on a crop of the same native RGB frame."""

    def __init__(self, model_path: Path):
        import cv2

        self.net = cv2.dnn.readNetFromONNX(str(model_path))

    def box(self, rgb: np.ndarray, rough_box: Sequence[float]) -> tuple[float, float, float, float] | None:
        import cv2

        height, width = rgb.shape[:2]
        cx, cy, expected_w, expected_h = np.asarray(rough_box, dtype=np.float64) * (width, height, width, height)
        if not np.all(np.isfinite((cx, cy, expected_w, expected_h))) or expected_w < 4 or expected_h < 10:
            return None

        side = min(height, width, max(74, round(1.88 * expected_h)))
        x0 = int(np.clip(round(cx - side / 2), 0, width - side))
        y0 = int(np.clip(round(cy - side / 2), 0, height - side))
        crop = rgb[y0:y0 + side, x0:x0 + side]
        self.net.setInput(cv2.dnn.blobFromImage(crop, 2 / 255, (192, 192), (127.5,) * 3))
        prediction = self.net.forward()
        if prediction.shape != (1, 2, 192, 192):
            raise RuntimeError(f"Expected PPHumanSeg output 1x2x192x192, got {prediction.shape}")
        foreground = cv2.resize(prediction[0, 1], (side, side), interpolation=cv2.INTER_LINEAR)
        mask = (foreground >= 0.68).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        _, components, stats, centers = cv2.connectedComponentsWithStats(mask)

        best = None
        best_score = 0.0
        for index, (left, top, span_x, span_y, area) in enumerate(stats[1:], start=1):
            if (
                span_y < max(12, 0.51 * expected_h) or span_y > 1.32 * expected_h
                or span_x < 0.25 * expected_w or span_x > 2.45 * expected_w
                or span_x > 1.22 * span_y or area / (span_x * span_y) < 0.25
                or left == 0 or top == 0 or left + span_x == side or top + span_y == side
            ):
                continue
            local_cx, local_cy = centers[index]
            offset_x = (x0 + local_cx - cx) / expected_h
            offset_y = (y0 + local_cy - cy) / expected_h
            if abs(offset_x) > 0.68 or abs(offset_y) > 0.40:
                continue
            confidence = foreground[components == index].mean()
            score = float(confidence * area / (1 + 3 * (offset_x ** 2 + offset_y ** 2)))
            if score > best_score:
                best_score = score
                best = ((x0 + left + span_x / 2) / width, (y0 + top + span_y / 2) / height,
                        span_x / width, span_y / height)
        return best


def target_on_frame(rgb: np.ndarray, rough_box: Sequence[float]) -> tuple[float, float, float, float] | None:
    """Return a candidate box in normalized coordinates, or skip an uncertain frame."""
    import cv2

    height, width = rgb.shape[:2]
    cx, cy, box_width, box_height = np.asarray(rough_box, dtype=np.float64) * (width, height, width, height)
    if not np.all(np.isfinite((cx, cy, box_width, box_height))) or box_width < 6 or box_height < 15:
        return None

    x0 = max(0, round(cx - max(20, 1.8 * box_width)))
    x1 = min(width, round(cx + max(20, 1.8 * box_width)))
    y0 = max(0, round(cy - 0.75 * box_height))
    y1 = min(height, round(cy + 0.80 * box_height))
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    if crop.size == 0:
        return None

    red, green, blue = crop.astype(np.int16).transpose(2, 0, 1)
    # The supplied Gunner skin has dark blue sleeves.
    blue_sleeve = (blue - green >= 5) & (blue - red >= 11) & (green < 76) & (blue < 125)
    row, col = np.ogrid[y0:y1, x0:x1]
    expected_torso_y = cy - 0.11 * box_height
    blue_sleeve &= (row >= cy - 0.47 * box_height) & (row <= cy + 0.12 * box_height)
    count, components, stats, centers = cv2.connectedComponentsWithStats(blue_sleeve.astype(np.uint8))
    if count <= 1:
        return None
    area = stats[1:, cv2.CC_STAT_AREA]
    distance = ((centers[1:, 0] + x0 - cx) / box_width) ** 2
    distance += ((centers[1:, 1] + y0 - expected_torso_y) / (0.4 * box_height)) ** 2
    scores = area / (1.0 + 0.6 * distance)
    component = int(scores.argmax()) + 1
    if area[component - 1] < max(5, 0.002 * box_width * box_height):
        return None

    seed = components == component
    anchor_x, anchor_y = centers[component] + (x0, y0)
    candidate = (np.abs(col - anchor_x) <= 1.08 * box_width)
    candidate = candidate & (row >= anchor_y - 0.47 * box_height) & (row <= anchor_y + 0.72 * box_height)
    mask = np.full(crop.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    mask[candidate] = cv2.GC_PR_FGD
    mask[seed] = cv2.GC_FGD
    cv2.grabCut(crop, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    foreground = (mask & 1).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    _, objects, stats, _ = cv2.connectedComponentsWithStats(foreground)
    votes = np.bincount(objects[seed])
    votes[0] = 0
    index = int(votes.argmax())
    if index == 0:
        return None

    left, top, span_x, span_y, pixels = stats[index]
    if (
        span_y < 0.70 * box_height or span_y > 1.27 * box_height
        or span_x < 0.26 * box_width or span_x > 2.05 * box_width
        or pixels / (span_x * span_y) < 0.26
        or left == 0 or top == 0 or left + span_x == crop.shape[1] or top + span_y == crop.shape[0]
    ):
        return None
    return ((x0 + left + span_x / 2) / width, (y0 + top + span_y / 2) / height,
            span_x / width, span_y / height)
