"""Step 2: Multi-page parallel OCR using ParallelNextGenPipeline.

Usage:
    uv run python examples/02_batch_parallel.py
    uv run python examples/02_batch_parallel.py path/to/scans_dir
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from ndlocr_nextgen.cli import collect_images
from ndlocr_nextgen.pipeline_parallel import ParallelNextGenPipeline

DEFAULT_DIR = Path(__file__).resolve().parent / "samples"


def main() -> None:
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    images = collect_images(target_dir)
    if not images:
        raise SystemExit(f"No images found in {target_dir}")

    pipeline = ParallelNextGenPipeline(
        rec_threads=4,
        crop_workers=4,
        queue_size=8,
    )

    t0 = time.perf_counter()
    results = pipeline.process_pages(images)
    elapsed = time.perf_counter() - t0

    print(f"Processed {len(results)} page(s) in {elapsed:.2f}s "
          f"({elapsed / len(results):.3f}s/page)")
    for res in results:
        first_line = res.lines[0].text if res.lines else "(empty)"
        print(f"- {res.image_name}: {len(res.lines)} lines | first={first_line}")


if __name__ == "__main__":
    main()
