from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np

# Load native shared library
_LIB_PATH = Path(__file__).resolve().parent.parent.parent / "build" / "libfast_cv.so"
_lib = ctypes.CDLL(str(_LIB_PATH))

# Signature definitions
_lib.fast_rotate_90_ccw.argtypes = [
    ctypes.c_void_p,  # const uint8_t* src
    ctypes.c_int,     # int h
    ctypes.c_int,     # int w
    ctypes.c_int,     # int c
    ctypes.c_void_p,  # uint8_t* dst
]
_lib.fast_rotate_90_ccw.restype = None

_lib.fast_resize_bilinear.argtypes = [
    ctypes.c_void_p,  # const uint8_t* src
    ctypes.c_int,     # int h
    ctypes.c_int,     # int w
    ctypes.c_int,     # int c
    ctypes.c_void_p,  # uint8_t* dst
    ctypes.c_int,     # int dst_w
    ctypes.c_int,     # int dst_h
]
_lib.fast_resize_bilinear.restype = None


def cv_rotate_90_ccw(img: np.ndarray) -> np.ndarray:
    """90-degree counter-clockwise rotation matching OpenCV cv::rotate."""
    if not img.flags["C_CONTIGUOUS"]:
        img = np.ascontiguousarray(img)
    h, w, c = img.shape
    dst = np.empty((w, h, c), dtype=np.uint8)
    _lib.fast_rotate_90_ccw(img.ctypes.data, h, w, c, dst.ctypes.data)
    return dst


def cv_resize_bilinear(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Bilinear resize matching OpenCV cv::INTER_LINEAR subpixel precision."""
    if not img.flags["C_CONTIGUOUS"]:
        img = np.ascontiguousarray(img)
    h, w, c = img.shape
    dst = np.empty((target_h, target_w, c), dtype=np.uint8)
    _lib.fast_resize_bilinear(
        img.ctypes.data, h, w, c, dst.ctypes.data, target_w, target_h
    )
    return dst
