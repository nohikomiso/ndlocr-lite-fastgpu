"""Step 3: Inspect structured layout (headers/footers/figures) and crop illustrations.

Usage:
    uv run python examples/03_layout_and_figures.py
    uv run python examples/03_layout_and_figures.py path/to/page.png /tmp/out_dir
"""

from __future__ import annotations

import sys
from pathlib import Path

from ndlocr_nextgen.figure_cropper import export_figure_assets
from ndlocr_nextgen.packer import export_page_detail_jsonl
from ndlocr_nextgen.pipeline import NextGenOCRPipeline

DEFAULT_IMAGE = Path(__file__).resolve().parent / "samples" / "sample_horizontal.png"
DEFAULT_OUT = Path("/tmp/ndlocr_tutorial_step3")


def main() -> None:
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    if not image_path.is_file():
        raise SystemExit(f"Image not found: {image_path}")

    pipeline = NextGenOCRPipeline()
    img = pipeline.load_image(image_path)
    result = pipeline.process_image(img, page_index=1, image_name=image_path.name)
    detail = result.detail
    assert detail is not None

    print(f"Image: {result.image_name}")
    print(f"Body lines: {len(detail.lines)}")
    print(f"Headers:    {[h.text for h in detail.headers]}")
    print(f"Footers:    {[f.text for f in detail.footers]}")
    print(f"Figures:    {len(detail.figures)}")

    figures_dir = out_dir / "figures"
    assets = export_figure_assets(
        img=img,
        figures=detail.figures + detail.ads,
        page_index=1,
        assets_dir=figures_dir,
        num_body_lines=len(detail.lines),
    )
    for asset in assets:
        print(
            f"Cropped {asset['class_name']} ({asset['role']}) "
            f"box={asset['bbox']} -> {asset['path']}"
        )

    jsonl_path = out_dir / "page_detail.jsonl"
    export_page_detail_jsonl([result], jsonl_path)
    print(f"Saved structured detail JSONL -> {jsonl_path}")


if __name__ == "__main__":
    main()
