from __future__ import annotations

import cv2
import numpy as np


def cv_rotate_90_ccw(img: np.ndarray) -> np.ndarray:
    """90-degree counter-clockwise rotation matching OpenCV cv::rotate."""
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def cv_resize_bilinear(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Bilinear resize matching OpenCV cv::INTER_LINEAR subpixel precision."""
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
