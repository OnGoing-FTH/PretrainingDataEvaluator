"""原图固定视野裁剪。"""
import cv2
import numpy as np


def crop_centered_tile(image: np.ndarray, center_x: float, center_y: float, tile_size: int) -> tuple[np.ndarray, dict[str, int]]:
    """提取固定物理视野上下文；越界部分使用反射填充。"""
    height, width = image.shape[:2]
    left, top = round(center_x - tile_size / 2), round(center_y - tile_size / 2)
    right, bottom = left + tile_size, top + tile_size
    x, y = max(0, left), max(0, top)
    end_x, end_y = min(width, right), min(height, bottom)
    crop = image[y:end_y, x:end_x]
    tile = cv2.copyMakeBorder(crop, y - top, bottom - end_y, x - left, right - end_x, cv2.BORDER_REFLECT_101)
    return tile, dict(x=x, y=y, width=end_x - x, height=end_y - y)
