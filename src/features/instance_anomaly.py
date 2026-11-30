"""实例 Polygon 内外的局部异常统计。"""
from typing import Any

import cv2
import numpy as np


def _measure_mask(anomaly_map: np.ndarray, mask: np.ndarray, warning: float, high: float, rules: dict[str, float]) -> dict[str, Any]:
    binary = mask > 0
    kernel_size = max(3, int(rules['ring_width_px']) * 2 + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    inner = binary & (cv2.erode(mask, kernel) == 0)
    outer = (cv2.dilate(mask, kernel) > 0) & ~binary
    x, y, width, height = cv2.boundingRect(mask)
    background = np.zeros_like(binary)
    background[y:y+height, x:x+width] = True
    background &= ~binary
    components, _ = cv2.connectedComponents(((anomaly_map > high) & binary).astype(np.uint8))

    def mean(region):
        return round(float(anomaly_map[region].mean()), 8) if region.any() else 0.0

    return dict(mask_mean_anomaly=mean(binary),
                mask_normal_pixel_ratio=round(float((anomaly_map[binary] < warning).mean()), 8) if binary.any() else 1.0,
                bbox_background_mean_anomaly=mean(background), inner_ring_anomaly=mean(inner),
                outer_ring_anomaly=mean(outer), high_components=max(0, components-1))
