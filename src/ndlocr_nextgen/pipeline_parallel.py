from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence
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
from ndlocr_nextgen.layout import LayoutResolver, ResolvedLayout

logger = logging.getLogger(__name__)

# Typical FQ org_scan page (fallback when IHDR cannot be read)
_DEFAULT_PLACEHOLDER_SIZE = (1168, 1720)


@dataclass
class PrefetchedPage:
    page_index: int
    image_name: str
    image_path: Path
    np_img: np.ndarray
    load_time_ms: float
    load_error: str | None = None


@dataclass
class DetectedPage:
    page_index: int
    image_name: str
    np_img: np.ndarray
    detections: List[Detection]
    det_time_ms: float
    load_error: str | None = None


@dataclass
class PreparedCropsPage:
    page_index: int
    image_name: str
    width: int
    height: int
    resolved: ResolvedLayout
    n_body: int
    n_head: int
    crops: List[np.ndarray]
    char_counts: List[int | float]
    crop_time_ms: float
    load_error: str | None = None


class ParallelNextGenPipeline:
    """4-Stage Parallel Pipelined OCR Engine on CUDA and OpenCV.

    Stages:
    1. Prefetch Stage (I/O thread): Asynchronously decodes images using PyTurboJPEG/PIL.
    2. Detection Stage (GPU/DEIM): Fast batch=1 layout & text line detection on CUDA.
    3. Crop & Layout Stage (CPU ThreadPool): Parallel multi-core cropping,
       Recursive XY-Cut layout resolution, and OpenCV preprocessing.
    4. Recognition Stage (PARSeq Cascade): Parallel multi-threaded recognition on CUDA.
    """

    def __init__(
        self,
        det_model_path: Optional[str | Path] = None,
        conf_threshold: float = 0.25,
        rec_threads: int = 4,
        crop_workers: int = 4,
        queue_size: int = 8,
        enable_xy_cut: bool = True,
        recognize_meta: bool = True,
        placeholder_size: tuple[int, int] = _DEFAULT_PLACEHOLDER_SIZE,
        parseq_profile: str | None = None,
        parseq_model_dir: Optional[str | Path] = None,
    ) -> None:
        self.detector = PureDEIMDetector(
            model_path=det_model_path,
            conf_threshold=conf_threshold,
            profile=parseq_profile,
        )
        self.recognizer = PurePARSeqRecognizer(
            num_threads=rec_threads,
            profile=parseq_profile,
            model_dir=parseq_model_dir,
        )
        self.layout_resolver = LayoutResolver(enable_xy_cut=enable_xy_cut)
        self.crop_workers = crop_workers
        self.queue_size = queue_size
        self.recognize_meta = recognize_meta
        self.placeholder_size = placeholder_size
        self.last_load_failures: list[dict[str, str | int]] = []

    @staticmethod
    def _png_ihdr_size(img_path: Path) -> tuple[int, int] | None:
        try:
            with img_path.open("rb") as f:
                header = f.read(24)
        except OSError:
            return None
        if len(header) < 24 or header[:4] != b"\x89PNG":
            return None
        import struct

        try:
            w, h = struct.unpack(">II", header[16:24])
            if w > 0 and h > 0:
                return w, h
        except struct.error:
            return None
        return None

    def placeholder_image(self, img_path: Path) -> np.ndarray:
        size = self._png_ihdr_size(img_path) or self.placeholder_size
        w, h = size
        return np.full((h, w, 3), 255, dtype=np.uint8)

    @classmethod
    def load_image(cls, img_path: Path) -> np.ndarray:
        """Load scan image; raises on unreadable files (use try_load_image in pipeline)."""
        arr, err = cls.try_load_image(img_path)
        if err is not None:
            raise OSError(err)
        return arr

    @classmethod
    def try_load_image(cls, img_path: Path) -> tuple[np.ndarray, str | None]:
        if _turbojpeg is not None and img_path.suffix.lower() in [".jpg", ".jpeg"]:
            try:
                with open(img_path, "rb") as f:
                    bgr = _turbojpeg.decode(f.read())
                return bgr[:, :, ::-1].copy(), None
            except Exception:
                pass
        try:
            with Image.open(img_path) as pil_img:
                pil_img.load()
                rgb = pil_img.convert("RGB")
            return np.array(rgb, dtype=np.uint8), None
        except Exception as e:
            return np.array([], dtype=np.uint8), f"{type(e).__name__}: {e}"

    def _empty_page_result(
        self,
        *,
        page_index: int,
        image_name: str,
        width: int,
        height: int,
        load_error: str,
        inference_time_ms: float = 0.0,
    ) -> PageResult:
        detail = NextGenPageDetail(
            page_index=page_index,
            image_name=image_name,
            width=width,
            height=height,
        )
        return PageResult(
            image_name=image_name,
            width=width,
            height=height,
            lines=[],
            inference_time_ms=inference_time_ms,
            detail=detail,
            scan_load_error=load_error,
        )

    def process_pages(
        self,
        image_paths: Sequence[Path | str],
        on_page_done: Optional[Callable[[PageResult], None]] = None,
    ) -> List[PageResult]:
        """Execute pipelined processing across a list of image paths."""
        total_pages = len(image_paths)
        if total_pages == 0:
            self.last_load_failures = []
            return []

        paths = [Path(p) for p in image_paths]
        results: List[Optional[PageResult]] = [None] * total_pages
        load_failures: list[dict[str, str | int]] = []

        prefetch_queue: queue.Queue[Optional[PrefetchedPage]] = queue.Queue(maxsize=self.queue_size)
        detect_queue: queue.Queue[Optional[DetectedPage]] = queue.Queue(maxsize=self.queue_size)
        crop_queue: queue.Queue[Optional[PreparedCropsPage]] = queue.Queue(maxsize=self.queue_size)

        def stage_prefetch():
            try:
                for idx, p in enumerate(paths):
                    t0 = time.perf_counter()
                    np_img, load_err = self.try_load_image(p)
                    if load_err is not None:
                        np_img = self.placeholder_image(p)
                        logger.warning(
                            "org_scan load failed page_index=%s file=%s: %s",
                            idx + 1,
                            p.name,
                            load_err,
                        )
                        load_failures.append(
                            {
                                "page_index": idx + 1,
                                "zip_source": p.name,
                                "path": str(p),
                                "error": load_err,
                            }
                        )
                    t_load = (time.perf_counter() - t0) * 1000.0
                    prefetch_queue.put(
                        PrefetchedPage(
                            page_index=idx,
                            image_name=p.name,
                            image_path=p,
                            np_img=np_img,
                            load_time_ms=t_load,
                            load_error=load_err,
                        )
                    )
            except Exception:
                logger.error("PrefetchThread crashed:\n%s", traceback.format_exc())
            finally:
                prefetch_queue.put(None)

        def stage_detect():
            try:
                while True:
                    item = prefetch_queue.get()
                    if item is None:
                        break
                    try:
                        t0 = time.perf_counter()
                        dets = self.detector.detect(item.np_img)
                        t_det = (time.perf_counter() - t0) * 1000.0
                        detect_queue.put(
                            DetectedPage(
                                page_index=item.page_index,
                                image_name=item.image_name,
                                np_img=item.np_img,
                                detections=dets,
                                det_time_ms=t_det,
                                load_error=item.load_error,
                            )
                        )
                    except Exception as e:
                        logger.error(
                            "Detect failed page_index=%s: %s",
                            item.page_index + 1,
                            e,
                        )
                        detect_queue.put(
                            DetectedPage(
                                page_index=item.page_index,
                                image_name=item.image_name,
                                np_img=item.np_img,
                                detections=[],
                                det_time_ms=0.0,
                                load_error=item.load_error or str(e),
                            )
                        )
            except Exception:
                logger.error("DetectThread crashed:\n%s", traceback.format_exc())
            finally:
                detect_queue.put(None)

        def stage_crop():
            try:
                with ThreadPoolExecutor(max_workers=self.crop_workers) as pool:
                    while True:
                        item = detect_queue.get()
                        if item is None:
                            break
                        try:
                            t0 = time.perf_counter()
                            np_img = item.np_img
                            h, w = np_img.shape[:2]

                            resolved = self.layout_resolver.resolve(item.detections, w, h)
                            body_dets = resolved.ordered_body_lines
                            header_dets = resolved.headers if self.recognize_meta else []
                            footer_dets = resolved.footers if self.recognize_meta else []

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

                            t_crop = (time.perf_counter() - t0) * 1000.0
                            crop_queue.put(
                                PreparedCropsPage(
                                    page_index=item.page_index,
                                    image_name=item.image_name,
                                    width=w,
                                    height=h,
                                    resolved=resolved,
                                    n_body=len(body_dets),
                                    n_head=len(header_dets),
                                    crops=crops,
                                    char_counts=counts,
                                    crop_time_ms=t_crop,
                                    load_error=item.load_error,
                                )
                            )
                        except Exception as e:
                            logger.error(
                                "Crop failed page_index=%s: %s",
                                item.page_index + 1,
                                e,
                            )
                            h, w = item.np_img.shape[:2]
                            crop_queue.put(
                                PreparedCropsPage(
                                    page_index=item.page_index,
                                    image_name=item.image_name,
                                    width=w,
                                    height=h,
                                    resolved=ResolvedLayout(
                                        ordered_body_lines=[],
                                        headers=[],
                                        footers=[],
                                        figures=[],
                                        ads=[],
                                        tables=[],
                                        blocks=[],
                                    ),
                                    n_body=0,
                                    n_head=0,
                                    crops=[],
                                    char_counts=[],
                                    crop_time_ms=0.0,
                                    load_error=item.load_error or str(e),
                                )
                            )
            except Exception:
                logger.error("CropThread crashed:\n%s", traceback.format_exc())
            finally:
                crop_queue.put(None)

        t_pref = threading.Thread(target=stage_prefetch, name="PrefetchThread")
        t_det = threading.Thread(target=stage_detect, name="DetectThread")
        t_crop = threading.Thread(target=stage_crop, name="CropThread")

        t_pref.start()
        t_det.start()
        t_crop.start()

        while True:
            item = crop_queue.get()
            if item is None:
                break

            if item.load_error:
                res = self._empty_page_result(
                    page_index=item.page_index,
                    image_name=item.image_name,
                    width=item.width,
                    height=item.height,
                    load_error=item.load_error,
                )
                results[item.page_index] = res
                if on_page_done is not None:
                    on_page_done(res)
                continue

            t0 = time.perf_counter()
            texts = self.recognizer.read_lines(item.crops, item.char_counts) if item.crops else []
            t_rec = (time.perf_counter() - t0) * 1000.0

            n_body = item.n_body
            n_head = item.n_head
            body_texts = texts[:n_body]
            header_texts = texts[n_body : n_body + n_head]
            footer_texts = texts[n_body + n_head :]

            body_dets = item.resolved.ordered_body_lines
            header_dets = item.resolved.headers if self.recognize_meta else []
            footer_dets = item.resolved.footers if self.recognize_meta else []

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

            figures_detail: List[BlockDetail] = [
                BlockDetail(
                    id=idx,
                    box=d.box,
                    class_index=d.class_index,
                    class_name=d.class_name,
                    is_vertical=d.box.is_vertical,
                    confidence=d.confidence,
                )
                for idx, d in enumerate(item.resolved.figures)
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
                for idx, d in enumerate(item.resolved.ads)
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
                for idx, d in enumerate(item.resolved.blocks)
            ]

            page_detail = NextGenPageDetail(
                page_index=item.page_index,
                image_name=item.image_name,
                width=item.width,
                height=item.height,
                lines=line_details,
                blocks=blocks_detail,
                headers=headers_detail,
                footers=footers_detail,
                figures=figures_detail,
                ads=ads_detail,
            )

            res = PageResult(
                image_name=item.image_name,
                width=item.width,
                height=item.height,
                lines=lines,
                inference_time_ms=t_rec,
                detail=page_detail,
                scan_load_error=item.load_error,
            )
            results[item.page_index] = res
            if on_page_done is not None:
                on_page_done(res)

        t_pref.join()
        t_det.join()
        t_crop.join()

        self.last_load_failures = load_failures
        if load_failures:
            logger.warning(
                "org_scan: %s page(s) used placeholder (re-scan same filename to recover)",
                len(load_failures),
            )

        out: List[PageResult] = []
        for idx, slot in enumerate(results):
            if slot is not None:
                out.append(slot)
            else:
                p = paths[idx]
                ph = self.placeholder_image(p)
                h, w = ph.shape[:2]
                out.append(
                    self._empty_page_result(
                        page_index=idx,
                        image_name=p.name,
                        width=w,
                        height=h,
                        load_error="missing pipeline result",
                    )
                )
        return out
