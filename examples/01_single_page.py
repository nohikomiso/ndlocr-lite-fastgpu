"""Step 1: Single-page OCR using NextGenOCRPipeline.

Usage:
    uv run python examples/01_single_page.py
    uv run python examples/01_single_page.py path/to/your_page.png
"""

from __future__ import annotations

import sys
from pathlib import Path

from ndlocr_nextgen.pipeline import NextGenOCRPipeline

DEFAULT_IMAGE = Path(__file__).resolve().parent / "samples" / "sample_vertical.png"


def main() -> None:
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE
    if not image_path.is_file():
        raise SystemExit(f"Image not found: {image_path}")

    pipeline = NextGenOCRPipeline()
    result = pipeline.process_image(image_path)

    print(f"Image: {result.image_name} ({result.width}x{result.height})")
    print(f"Lines: {len(result.lines)} | Time: {result.inference_time_ms:.1f} ms")
    print("\n--- Full Text (reading order) ---")
    print(result.full_text)

    print("\n--- First 5 lines detail ---")
    for line in result.lines[:5]:
        direction = "V" if line.is_vertical else "H"
        print(
            f"[{line.reading_order:02d}] ({direction}, conf={line.confidence:.2f}) "
            f"box={line.box.as_tuple()} -> {line.text}"
        )


if __name__ == "__main__":
    main()
