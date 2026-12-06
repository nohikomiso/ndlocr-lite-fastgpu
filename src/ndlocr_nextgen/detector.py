from __future__ import annotations

import time
from pathlib import Path
from typing import List
import numpy as np
import onnxruntime as ort
from PIL import Image

ort.set_default_logger_severity(3)
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass

from ndlocr_nextgen.paths import deim_model_path
from ndlocr_nextgen.types import BBox, Detection


class PureDEIMDetector:
    """Clean-room DEIM detector using ONNX Runtime GPU directly.

    Eliminates XML, ElementTree, and intermediate string conversions.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cuda",
        device_id: int = 0,
        conf_threshold: float = 0.25,
        input_size: int = 800,
        profile: str | None = None,
    ) -> None:
        self.model_path = str(model_path or deim_model_path(profile=profile))
        self.conf_threshold = conf_threshold
        self.input_size = input_size

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = []
        if device.lower() in ("cuda", "gpu"):
            providers.append(("CUDAExecutionProvider", {"device_id": device_id}))
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(self.model_path, sess_opts, providers=providers)
        self.in_names = [inp.name for inp in self.session.get_inputs()]
        
        # Precomputed constants
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.inv_std = 1.0 / self.std

    def detect(self, img: np.ndarray) -> List[Detection]:
        img_h, img_w = img.shape[:2]
        max_wh = max(img_h, img_w)

        # 1. Square pad
        padded = np.zeros((max_wh, max_wh, 3), dtype=np.uint8)
        padded[:img_h, :img_w, :] = img

        # 2. Resize to (800, 800) matching official DEIM pre-processing (default: BICUBIC)
        resized = Image.fromarray(padded).resize(
            (self.input_size, self.input_size)
        )

        # 3. Normalize in-place
        norm = np.asarray(resized, dtype=np.float32) * np.float32(1.0 / 255.0)
        norm -= self.mean
        norm *= self.inv_std

        # 4. CHW & batch
        tensor = norm.transpose(2, 0, 1)[np.newaxis, :, :, :]
        target_sizes = np.array([[self.input_size, self.input_size]], dtype=np.int64)

        # 5. Run ONNX Session
        outputs = self.session.run(
            None,
            {
                self.in_names[0]: tensor,
                self.in_names[1]: target_sizes,
            },
        )

        class_ids, bboxes, scores, char_counts = [np.squeeze(x) for x in outputs]

        # 6. Filter by conf_threshold
        mask = scores > self.conf_threshold
        filtered_boxes = bboxes[mask]
        filtered_scores = scores[mask]
        filtered_classes = class_ids[mask]
        filtered_counts = char_counts[mask]

        # 7. Scale back to original coordinates
        scale = max_wh / float(self.input_size)
        scaled_boxes = (filtered_boxes * scale).astype(np.int32)
        scaled_boxes[:, [0, 2]] = np.clip(scaled_boxes[:, [0, 2]], 0, max_wh)
        scaled_boxes[:, [1, 3]] = np.clip(scaled_boxes[:, [1, 3]], 0, max_wh)

        detections = []
        for i in range(len(scaled_boxes)):
            box = scaled_boxes[i]
            detections.append(
                Detection(
                    box=BBox(
                        xmin=int(box[0]),
                        ymin=int(box[1]),
                        xmax=int(box[2]),
                        ymax=int(box[3]),
                    ),
                    class_index=int(filtered_classes[i]) - 1,
                    confidence=float(filtered_scores[i]),
                    pred_char_count=int(filtered_counts[i]),
                )
            )

        return detections
