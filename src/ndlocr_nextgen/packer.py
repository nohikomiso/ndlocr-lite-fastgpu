"""Pack NextGen OCR PageResults into Intermediate Format (pages.jsonl & reading_stream.jsonl)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, List, Optional
import numpy as np
import ujson

# Optional local scripts (ln_plain_format). Not part of the public install.
_scripts = os.environ.get("NDLOCR_LN_SCRIPTS", "").strip()
if _scripts and _scripts not in sys.path:
    sys.path.insert(0, _scripts)

try:
    from ln_plain_format import plain_text_ln_blocks
    from ln_span import build_reading_units
    from ln_stage_scene import normalize_stage_scene
except ImportError:
    plain_text_ln_blocks = None
    build_reading_units = None
    normalize_stage_scene = None

from ndlocr_nextgen.types import PageResult, NextGenPageDetail
from ndlocr_nextgen.figure_cropper import export_figure_assets, export_full_page_asset

GALLERY_IMAGE_ROLES = frozenset({
    "cover",
    "obi",
    "frontispiece",
    "map_spread",
    "map_detail",
})


def pack_page_result(
    result: PageResult,
    *,
    page_index: int,
    volume_id: str = "new_fq_01",
    role: str = "body",
    reader_include: bool = True,
    stage_no: Optional[int] = None,
    scene_no: Optional[int] = None,
    printed_page: Optional[str] = None,
    img: Optional[np.ndarray] = None,
    assets_dir: Optional[Path | str] = None,
    repo_root: Optional[Path | str] = None,
    content_kind: Optional[str] = None,
) -> dict[str, Any]:
    """Convert a single PageResult into a pages.jsonl compatible record."""
    raw_text = result.full_text
    root_path = Path(repo_root) if repo_root is not None else None

    if plain_text_ln_blocks is not None:
        blocks = plain_text_ln_blocks(raw_text)
    else:
        # Fallback simple block splitter if script not available
        blocks = [
            {"type": "paragraph", "text": line.strip(), "ln_meta": {}}
            for line in raw_text.splitlines()
            if line.strip()
        ]

    # Extract header / footer / assets from detail if available
    header_str = None
    footer_str = None
    assets: List[dict[str, Any]] = []
    layout_meta = None
    detected_figures = []
    detected_ads = []

    if result.detail is not None:
        if result.detail.headers:
            header_str = " ".join(h.text for h in result.detail.headers if h.text.strip())
        if result.detail.footers:
            footer_str = " ".join(f.text for f in result.detail.footers if f.text.strip())
            if printed_page is None and footer_str:
                printed_page = footer_str
        detected_figures = list(result.detail.figures)
        detected_ads = list(result.detail.ads)

        layout_meta = {
            "num_lines": len(result.detail.lines),
            "num_headers": len(result.detail.headers),
            "num_footers": len(result.detail.footers),
            "num_figures": len(detected_figures),
            "num_ads": len(detected_ads),
            "num_blocks": len(result.detail.blocks),
        }

    # Handle image cropping and asset export if img and assets_dir are provided
    if assets_dir is not None and img is not None:
        adir = Path(assets_dir)
        to_crop = detected_figures + detected_ads
        if to_crop:
            exported = export_figure_assets(
                img=img,
                figures=to_crop,
                page_index=page_index,
                assets_dir=adir,
                repo_root=root_path,
                num_body_lines=len(blocks),
            )
            assets.extend(exported)
        elif role in GALLERY_IMAGE_ROLES or (len(blocks) == 0 and result.width > 0):
            # Image-only page without explicit figure bbox
            full_asset = export_full_page_asset(
                img=img,
                page_index=page_index,
                assets_dir=adir,
                repo_root=root_path,
                source="org_scan_full",
                role="full_page",
            )
            assets.append(full_asset)
    elif result.detail is not None:
        # If no image provided, still record metadata of detected figures
        for fig in detected_figures:
            assets.append({
                "kind": "figure",
                "bbox": fig.box.as_tuple(),
                "class_name": fig.class_name,
            })
        for ad in detected_ads:
            assets.append({
                "kind": "figure",
                "bbox": ad.box.as_tuple(),
                "class_name": ad.class_name,
            })

    # Auto-detect content_kind if not explicitly specified
    if content_kind is None:
        if role in GALLERY_IMAGE_ROLES or (len(blocks) == 0 and len(assets) > 0):
            content_kind = "illustration_page"

    record: dict[str, Any] = {
        "page_index": page_index,
        "zip_source": result.image_name,
        "role": role,
        "reader_include": reader_include,
        "stage_no": stage_no,
        "scene_no": scene_no,
        "printed_page": printed_page,
        "header": header_str,
        "footer": footer_str,
        "blocks": blocks,
        "assets": assets,
        "ocr": {
            "engine": "ndlocr-nextgen",
            "format": "plain_text",
            "postprocess": "ln_plain_format",
            "device": "cuda",
            "inference_time_ms": round(result.inference_time_ms, 2),
            "layout": layout_meta,
        },
        "ln_postprocess": "nextgen_plain",
    }
    if content_kind:
        record["content_kind"] = content_kind

    if result.scan_load_error:
        record["scan_load_error"] = result.scan_load_error
        record["needs_rescan"] = True

    return record


def export_pages_jsonl(
    page_records: List[dict[str, Any]],
    output_path: Path,
) -> None:
    """Export page records directly to pages.jsonl using ultra-fast ujson."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in page_records:
            line_str = ujson.dumps(rec, ensure_ascii=False)
            f.write(line_str + "\n")


def export_page_detail_jsonl(
    results: List[PageResult],
    output_path: Path,
) -> None:
    """Export full raw layout and line details for deep inspection and analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for res in results:
            if res.detail is None:
                continue
            d = res.detail
            rec = {
                "page_index": d.page_index,
                "image_name": d.image_name,
                "width": d.width,
                "height": d.height,
                "inference_time_ms": round(res.inference_time_ms, 2),
                "lines": [
                    {
                        "id": l.id,
                        "text": l.text,
                        "bbox": l.box.as_tuple(),
                        "confidence": round(l.confidence, 4),
                        "class_index": l.class_index,
                        "class_name": l.class_name,
                        "is_vertical": l.is_vertical,
                        "reading_order": l.reading_order,
                    }
                    for l in d.lines
                ],
                "headers": [
                    {
                        "id": h.id,
                        "text": h.text,
                        "bbox": h.box.as_tuple(),
                        "confidence": round(h.confidence, 4),
                        "class_name": h.class_name,
                    }
                    for h in d.headers
                ],
                "footers": [
                    {
                        "id": f_item.id,
                        "text": f_item.text,
                        "bbox": f_item.box.as_tuple(),
                        "confidence": round(f_item.confidence, 4),
                        "class_name": f_item.class_name,
                    }
                    for f_item in d.footers
                ],
                "figures": [
                    {
                        "id": fig.id,
                        "bbox": fig.box.as_tuple(),
                        "class_name": fig.class_name,
                        "confidence": round(fig.confidence, 4),
                    }
                    for fig in d.figures
                ],
                "ads": [
                    {
                        "id": ad.id,
                        "bbox": ad.box.as_tuple(),
                        "class_name": ad.class_name,
                        "confidence": round(ad.confidence, 4),
                    }
                    for ad in d.ads
                ],
                "blocks": [
                    {
                        "id": blk.id,
                        "bbox": blk.box.as_tuple(),
                        "class_name": blk.class_name,
                    }
                    for blk in d.blocks
                ],
            }
            f.write(ujson.dumps(rec, ensure_ascii=False) + "\n")


def export_reading_stream_jsonl(
    page_records: List[dict[str, Any]],
    output_path: Path,
    volume_id: str = "new_fq_01",
) -> None:
    """Normalize stage/scenes and compile reading_stream.jsonl."""
    if build_reading_units is None or normalize_stage_scene is None:
        raise RuntimeError("ln_stage_scene or ln_span not importable")

    normalized_pages, _ = normalize_stage_scene(page_records, volume_id)
    units = build_reading_units(normalized_pages)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for u in units:
            f.write(ujson.dumps(u, ensure_ascii=False) + "\n")
