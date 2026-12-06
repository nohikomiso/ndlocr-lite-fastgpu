from __future__ import annotations

from pathlib import Path
from typing import Sequence, List
import time
import numpy as np
from PIL import Image

try:
    from turbojpeg import TurboJPEG
    _turbojpeg = TurboJPEG()
except Exception:
    _turbojpeg = None

from ndlocr_nextgen.types import (
    BBox, Detection, TextLine, PageResult,
    LineDetail, BlockDetail, NextGenPageDetail
)
from ndlocr_nextgen.detector import PureDEIMDetector
from ndlocr_nextgen.recognizer import PurePARSeqRecognizer
from ndlocr_nextgen.layout import LayoutResolver


class NextGenOCRPipeline:
    """End-to-End Pure NextGen OCR Pipeline with Recursive XY-Cut & Semantic Layout Resolution."""

    def __init__(
        self,
        det_model_path: str | Path | None = None,
        conf_threshold: float = 0.25,
        num_threads: int = 4,
        enable_xy_cut: bool = True,
        recognize_meta: bool = True,
        parseq_profile: str | None = None,
        parseq_model_dir: str | Path | None = None,
    ) -> None:
        self.detector = PureDEIMDetector(
            model_path=det_model_path,
            conf_threshold=conf_threshold,
            profile=parseq_profile,
        )
        self.recognizer = PurePARSeqRecognizer(
            num_threads=num_threads,
            profile=parseq_profile,
            model_dir=parseq_model_dir,
        )
        self.layout_resolver = LayoutResolver(enable_xy_cut=enable_xy_cut)
        self.recognize_meta = recognize_meta

    def load_image(self, img_path: str | Path) -> np.ndarray:
        """Fast image load using TurboJPEG with PIL fallback."""
        img_path = Path(img_path)
        if _turbojpeg is not None and img_path.suffix.lower() in [".jpg", ".jpeg"]:
            with open(img_path, "rb") as f:
                return _turbojpeg.decode(f.read())
        # PNG or other formats
        pil_img = Image.open(img_path).convert("RGB")
        return np.array(pil_img, dtype=np.uint8)

    def process_image(
        self,
        img: np.ndarray | str | Path,
        page_index: int = 0,
        image_name: str = "",
    ) -> PageResult:
        """Process a single image page end-to-end with hierarchical layout analysis."""
        t0 = time.perf_counter()

        if isinstance(img, (str, Path)):
            img_path = Path(img)
            if not image_name:
                image_name = img_path.name
            np_img = self.load_image(img_path)
        else:
            np_img = img

        h, w = np_img.shape[:2]

        # 1. Layout & Line Detection
        detections = self.detector.detect(np_img)

        # 2. Semantic Layout Resolution & Recursive XY-Cut Ordering
        resolved = self.layout_resolver.resolve(detections, w, h)
        body_dets = resolved.ordered_body_lines
        header_dets = resolved.headers if self.recognize_meta else []
        footer_dets = resolved.footers if self.recognize_meta else []

        # 3. Crop Images for Body and Meta lines
        all_dets = body_dets + header_dets + footer_dets
        crops: List[np.ndarray] = []
        counts: List[int | float] = []
        for d in all_dets:
            ymin = max(0, min(h, d.box.ymin))
            ymax = max(0, min(h, d.box.ymax))
            xmin = max(0, min(w, d.box.xmin))
            xmax = max(0, min(w, d.box.xmax))
            crop = np_img[ymin:ymax, xmin:xmax, :]
            crops.append(crop)
            counts.append(d.pred_char_count)

        # 4. Text Recognition via Cascading PARSeq
        texts = self.recognizer.read_lines(crops, counts) if crops else []

        n_body = len(body_dets)
        n_head = len(header_dets)
        body_texts = texts[:n_body]
        header_texts = texts[n_body : n_body + n_head]
        footer_texts = texts[n_body + n_head :]

        # 5. Build TextLines (Main Body)
        lines: List[TextLine] = []
        line_details: List[LineDetail] = []
        for idx, (d, text) in enumerate(zip(body_dets, body_texts)):
            tl = TextLine(
                id=idx,
                box=d.box,
                text=text,
                confidence=d.confidence,
                class_index=d.class_index,
                is_vertical=d.box.is_vertical,
                reading_order=idx,
            )
            lines.append(tl)
            line_details.append(
                LineDetail(
                    id=idx,
                    box=d.box,
                    text=text,
                    confidence=d.confidence,
                    class_index=d.class_index,
                    class_name=d.class_name,
                    is_vertical=d.box.is_vertical,
                    reading_order=idx,
                )
            )

        # 6. Build Headers and Footers Detail
        headers_detail: List[LineDetail] = [
            LineDetail(
                id=idx,
                box=d.box,
                text=text,
                confidence=d.confidence,
                class_index=d.class_index,
                class_name=d.class_name,
                is_vertical=d.box.is_vertical,
            )
            for idx, (d, text) in enumerate(zip(header_dets, header_texts))
        ]

        footers_detail: List[LineDetail] = [
            LineDetail(
                id=idx,
                box=d.box,
                text=text,
                confidence=d.confidence,
                class_index=d.class_index,
                class_name=d.class_name,
                is_vertical=d.box.is_vertical,
            )
            for idx, (d, text) in enumerate(zip(footer_dets, footer_texts))
        ]

        # 7. Build Figures, Ads and Blocks Detail
        figures_detail: List[BlockDetail] = [
            BlockDetail(
                id=idx,
                box=d.box,
                class_index=d.class_index,
                class_name=d.class_name,
                is_vertical=d.box.is_vertical,
                confidence=d.confidence,
            )
            for idx, d in enumerate(resolved.figures)
        ]

        ads_detail: List[BlockDetail] = [
            BlockDetail(
                id=idx,
                box=d.box,
                class_index=d.class_index,
                class_name=d.class_name,
                is_vertical=d.box.is_vertical,
                confidence=d.confidence,
            )
            for idx, d in enumerate(resolved.ads)
        ]

        blocks_detail: List[BlockDetail] = [
            BlockDetail(
                id=idx,
                box=d.box,
                class_index=d.class_index,
                class_name=d.class_name,
                is_vertical=d.box.is_vertical,
                confidence=d.confidence,
            )
            for idx, d in enumerate(resolved.blocks)
        ]

        page_detail = NextGenPageDetail(
            page_index=page_index,
            image_name=image_name,
            width=w,
            height=h,
            lines=line_details,
            blocks=blocks_detail,
            headers=headers_detail,
            footers=footers_detail,
            figures=figures_detail,
            ads=ads_detail,
        )

        t1 = time.perf_counter()
        return PageResult(
            image_name=image_name,
            width=w,
            height=h,
            lines=lines,
            inference_time_ms=(t1 - t0) * 1000.0,
            detail=page_detail,
        )
