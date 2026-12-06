"""Figure cropping and asset resolution for NDLOCR-NextGen.

Eliminates external yomitoku dependency by cropping illustrations (block_fig),
advertisements (block_ad), and full-page images directly from DEIM detections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence
import numpy as np
from PIL import Image

from ndlocr_nextgen.types import BBox, BlockDetail


def crop_image_box(img: np.ndarray, box: BBox, padding: int = 4) -> np.ndarray:
    """Crop image with padding clamped to image boundaries."""
    h, w = img.shape[:2]
    xmin = max(0, box.xmin - padding)
    ymin = max(0, box.ymin - padding)
    xmax = min(w, box.xmax + padding)
    ymax = min(h, box.ymax + padding)
    return img[ymin:ymax, xmin:xmax, :]


def classify_figure_role(
    fig_box: BBox,
    page_w: int,
    page_h: int,
    num_body_lines: int,
    class_name: str,
) -> str:
    """Classify figure asset role into full_page, inset_ad, character_figure, or inset_flow."""
    page_area = max(1, page_w * page_h)
    fig_area = max(0, fig_box.width * fig_box.height)
    area_ratio = fig_area / page_area

    # If the figure covers >= 55% of the page or there are practically no text lines, it's a full page illustration
    if area_ratio >= 0.55 or num_body_lines <= 2:
        return "full_page"
    elif class_name == "block_ad":
        return "inset_ad"
    else:
        return "inset_flow"


def export_figure_assets(
    img: np.ndarray,
    figures: Sequence[BlockDetail],
    page_index: int,
    assets_dir: Path,
    repo_root: Optional[Path] = None,
    num_body_lines: int = 0,
    padding: int = 4,
) -> List[dict[str, Any]]:
    """Crop all detected figures and save to assets_dir as PNG files.

    Returns a list of asset dict records compatible with intermediate format (pages.jsonl).
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    h, w = img.shape[:2]
    assets: List[dict[str, Any]] = []

    for idx, fig in enumerate(figures):
        role = classify_figure_role(
            fig_box=fig.box,
            page_w=w,
            page_h=h,
            num_body_lines=num_body_lines,
            class_name=fig.class_name,
        )

        cropped = crop_image_box(img, fig.box, padding=padding)
        if cropped.size == 0:
            continue

        if role == "full_page" and len(figures) == 1:
            filename = f"page_{page_index:04d}_full.png"
        else:
            filename = f"page_{page_index:04d}_fig{idx}.png"

        dest_path = assets_dir / filename
        pil_crop = Image.fromarray(cropped)
        pil_crop.save(dest_path, format="PNG")

        # Compute path relative to repo root if provided
        if repo_root is not None:
            try:
                rel_path = str(dest_path.resolve().relative_to(repo_root.resolve()))
            except ValueError:
                rel_path = str(dest_path)
        else:
            rel_path = str(dest_path)

        assets.append({
            "kind": "figure",
            "path": rel_path,
            "source": "nextgen_crop",
            "role": role,
            "figure_index": idx,
            "bbox": fig.box.as_tuple(),
            "class_name": fig.class_name,
            "confidence": round(fig.confidence, 4),
        })

    return assets


def export_full_page_asset(
    img: np.ndarray,
    page_index: int,
    assets_dir: Path,
    repo_root: Optional[Path] = None,
    source: str = "org_scan_full",
    role: str = "full_page",
) -> dict[str, Any]:
    """Save full page as an asset (useful for gallery / cover / frontispiece pages)."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    filename = f"page_{page_index:04d}_full.png"
    dest_path = assets_dir / filename

    pil_img = Image.fromarray(img)
    pil_img.save(dest_path, format="PNG")

    if repo_root is not None:
        try:
            rel_path = str(dest_path.resolve().relative_to(repo_root.resolve()))
        except ValueError:
            rel_path = str(dest_path)
    else:
        rel_path = str(dest_path)

    return {
        "kind": "figure",
        "path": rel_path,
        "source": source,
        "role": role,
    }
