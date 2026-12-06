from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Sequence
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass

from ndlocr_nextgen.cv_ops import cv_rotate_90_ccw, cv_resize_bilinear
from ndlocr_nextgen.decoder import NDLmojiDecoder
from ndlocr_nextgen.paths import FT_V1_MODEL_DIR, OFFICIAL_MODEL_DIR

DEFAULT_PARSEQ_PROFILE = "official"


def resolve_parseq_model_dir(
    profile: str | None = None,
    model_dir: str | Path | None = None,
) -> tuple[str, Path]:
    if model_dir is not None:
        return "custom", Path(model_dir)
    env_dir = os.environ.get("NDLOCR_PARSEQ_DIR", "").strip()
    if env_dir:
        return "custom_env", Path(env_dir)
    prof = (profile or os.environ.get("NDLOCR_PARSEQ_PROFILE", "") or DEFAULT_PARSEQ_PROFILE).strip()
    if prof == "ft_v1":
        return "ft_v1", FT_V1_MODEL_DIR
    if prof == "official":
        return "official", OFFICIAL_MODEL_DIR
    raise ValueError(f"Unknown PARSeq profile: {prof!r} (expected 'official' or 'ft_v1')")


class PurePARSeqRecognizer:
    """Pure PARSeq recognizer supporting 30/50/100 tier cascading.

    Free from XML/ElementTree, using fast native C++ resize/rotation and
    multi-threaded execution without GIL contention in Python 3.14t.
    """

    def __init__(
        self,
        model30_path: str | Path | None = None,
        model50_path: str | Path | None = None,
        model100_path: str | Path | None = None,
        charset_path: str | Path | None = None,
        num_threads: int = 4,
        profile: str | None = None,
        model_dir: str | Path | None = None,
    ) -> None:
        resolved_profile, base = resolve_parseq_model_dir(profile=profile, model_dir=model_dir)
        self.model_profile = resolved_profile
        self.model_dir = base
        self.model30_path = Path(
            model30_path
            or base
            / "parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx"
        )
        self.model50_path = Path(
            model50_path
            or base
            / "parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx"
        )
        self.model100_path = Path(
            model100_path
            or base
            / "parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx"
        )
        self.decoder = NDLmojiDecoder(charset_path)
        self.num_threads = num_threads

        # Session options
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]

        self.sess30 = ort.InferenceSession(str(self.model30_path), opts, providers=providers)
        self.sess50 = ort.InferenceSession(str(self.model50_path), opts, providers=providers)
        self.sess100 = ort.InferenceSession(str(self.model100_path), opts, providers=providers)

        self.in_name30 = self.sess30.get_inputs()[0].name
        self.in_name50 = self.sess50.get_inputs()[0].name
        self.in_name100 = self.sess100.get_inputs()[0].name

    def preprocess_crop(self, crop: np.ndarray, target_w: int) -> np.ndarray:
        """Preprocess line crop using native C++ rotate & resize."""
        h, w = crop.shape[:2]
        # Rotate vertical text lines (height > width)
        if h > w:
            crop = cv_rotate_90_ccw(crop)

        resized = cv_resize_bilinear(crop, target_w, 24)

        # Convert RGB to BGR and normalize to [-1.0, 1.0]
        bgr = np.ascontiguousarray(resized[:, :, ::-1], dtype=np.float32)
        norm = bgr / 127.5 - 1.0
        tensor = norm.transpose(2, 0, 1)[np.newaxis, :, :, :]
        return tensor

    def read_single_tier(
        self, crop: np.ndarray, sess: ort.InferenceSession, in_name: str, target_w: int
    ) -> str:
        """Read single crop with specific PARSeq tier."""
        if crop is None or crop.size == 0:
            return ""
        tensor = self.preprocess_crop(crop, target_w)
        logits = sess.run(None, {in_name: tensor})[0]
        return self.decoder.decode_logits_row(logits[0])

    def read_line_cascade(self, crop: np.ndarray, pred_char_count: int | float) -> str:
        """Recognize line image with 30 -> 50 -> 100 cascading logic."""
        if crop is None or crop.size == 0:
            return ""

        pred_tier = int(pred_char_count)

        if pred_tier == 3:
            text = self.read_single_tier(crop, self.sess30, self.in_name30, 256)
            if len(text) >= 25:
                text = self.read_single_tier(crop, self.sess50, self.in_name50, 384)
                if len(text) >= 45:
                    text = self.read_single_tier(crop, self.sess100, self.in_name100, 768)
        elif pred_tier == 2:
            text = self.read_single_tier(crop, self.sess50, self.in_name50, 384)
            if len(text) >= 45:
                text = self.read_single_tier(crop, self.sess100, self.in_name100, 768)
        else:
            text = self.read_single_tier(crop, self.sess100, self.in_name100, 768)

        # Handle ultra-long lines (split if >= 98 and horizontal)
        if len(text) >= 98 and crop.shape[0] < crop.shape[1]:
            mid = crop.shape[1] // 2
            left_part = self.read_single_tier(crop[:, :mid, :], self.sess100, self.in_name100, 768)
            right_part = self.read_single_tier(crop[:, mid:, :], self.sess100, self.in_name100, 768)
            text = left_part + right_part

        return text

    def read_lines(
        self, crops: Sequence[np.ndarray], pred_char_counts: Sequence[int | float]
    ) -> list[str]:
        """Recognize multiple lines using multi-threading pool."""
        if not crops:
            return []

        if self.num_threads <= 1 or len(crops) == 1:
            return [
                self.read_line_cascade(c, cnt)
                for c, cnt in zip(crops, pred_char_counts)
            ]

        with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
            futures = [
                pool.submit(self.read_line_cascade, c, cnt)
                for c, cnt in zip(crops, pred_char_counts)
            ]
            return [f.result() for f in futures]
