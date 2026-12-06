"""Public CLI for NDLOCR-Lite fastGPU."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

SUPPORTED_EXTENSIONS = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
})


def collect_images(source_dir: Path) -> list[Path]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {source_dir}")
    images = [
        p
        for p in sorted(source_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return images


def page_result_to_dict(res: Any, *, page_index: int = 0) -> dict[str, Any]:
    detail = res.detail
    return {
        "page_index": page_index,
        "image_name": res.image_name,
        "width": res.width,
        "height": res.height,
        "inference_time_ms": round(res.inference_time_ms, 2),
        "full_text": res.full_text,
        "lines": [
            {
                "id": line.id,
                "text": line.text,
                "bbox": list(line.box.as_tuple()),
                "confidence": round(line.confidence, 4),
                "class_index": line.class_index,
                "class_name": line.class_name,
                "is_vertical": line.is_vertical,
                "reading_order": line.reading_order,
            }
            for line in res.lines
        ],
        "headers": [
            {
                "id": h.id,
                "text": h.text,
                "bbox": list(h.box.as_tuple()),
                "confidence": round(h.confidence, 4),
                "class_name": h.class_name,
            }
            for h in (detail.headers if detail else [])
        ],
        "footers": [
            {
                "id": f.id,
                "text": f.text,
                "bbox": list(f.box.as_tuple()),
                "confidence": round(f.confidence, 4),
                "class_name": f.class_name,
            }
            for f in (detail.footers if detail else [])
        ],
        "figures": [
            {
                "id": fig.id,
                "bbox": list(fig.box.as_tuple()),
                "confidence": round(fig.confidence, 4),
                "class_name": fig.class_name,
            }
            for fig in (detail.figures if detail else [])
        ],
        "ads": [
            {
                "id": ad.id,
                "bbox": list(ad.box.as_tuple()),
                "confidence": round(ad.confidence, 4),
                "class_name": ad.class_name,
            }
            for ad in (detail.ads if detail else [])
        ],
        "blocks": [
            {
                "id": blk.id,
                "bbox": list(blk.box.as_tuple()),
                "confidence": round(blk.confidence, 4),
                "class_name": blk.class_name,
            }
            for blk in (detail.blocks if detail else [])
        ],
    }


def _output_stem(img_path: Path, used_stems: set[str]) -> str:
    stem = img_path.stem
    if stem in used_stems:
        stem = img_path.name.replace(".", "_")
    used_stems.add(stem)
    return stem


def write_outputs(
    results: Sequence[tuple[Path, Any]],
    output_dir: Path,
    fmt: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    used_stems: set[str] = set()
    for idx, (img_path, res) in enumerate(results):
        stem = _output_stem(img_path, used_stems)
        if fmt in ("txt", "both"):
            txt_path = output_dir / f"{stem}.txt"
            txt_path.write_text(res.full_text + ("\n" if res.full_text else ""), encoding="utf-8")
        if fmt in ("json", "both"):
            json_path = output_dir / f"{stem}.json"
            payload = page_result_to_dict(res, page_index=idx)
            json_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ndlocr-nextgen",
        description="NDLOCR-Lite fastGPU: Fast GPU OCR CLI using NDLOCR-Lite ONNX weights.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--sourceimg",
        type=Path,
        help="Path to a single input image file",
    )
    src.add_argument(
        "--sourcedir",
        type=Path,
        help="Path to a directory containing input images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for .txt/.json files (if omitted, prints recognized text to stdout)",
    )
    parser.add_argument(
        "--format",
        choices=("txt", "json", "both"),
        default="both",
        help="Output file format when --output is set (default: both)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--profile",
        choices=("official", "v2", "v1", "ft_v1"),
        default=None,
        help=(
            "Model profile (match scripts/fetch_models.py): "
            "'v2'/'official' (NDLOCR-Lite 2.0.0, default; handwriting and Latin), "
            "'v1' (1.4.0 official), or 'ft_v1' (printed fiction, forces 1.4.0 base)"
        ),
    )
    parser.add_argument(
        "--no-xy-cut",
        action="store_true",
        help="Disable Recursive XY-Cut reading order resolution (use 1D sort)",
    )
    parser.add_argument(
        "--no-meta",
        action="store_true",
        help="Skip recognition of headers and footers",
    )
    parser.add_argument(
        "--rec-threads",
        type=int,
        default=4,
        help="PARSeq worker threads (default: 4)",
    )
    parser.add_argument(
        "--crop-workers",
        type=int,
        default=4,
        help="Crop stage worker threads for --sourcedir (default: 4)",
    )
    parser.add_argument(
        "--queue-size",
        type=int,
        default=8,
        help="Pipeline queue size for --sourcedir (default: 8)",
    )
    return parser


def _check_runtime_prerequisites(profile: str | None) -> str | None:
    from ndlocr_nextgen.paths import (
        charset_path,
        deim_model_path,
        normalize_profile,
        parseq_model_paths,
    )

    try:
        resolved = normalize_profile(profile)
        deim = deim_model_path(profile=profile)
        charset = charset_path(profile=profile)
        _, parseq_dir, parseq_paths = parseq_model_paths(profile=profile)
    except ValueError as exc:
        return str(exc)

    if resolved == "ft_v1":
        if not deim.is_file() or not charset.is_file():
            return (
                "Profile 'ft_v1' requires NDLOCR-Lite 1.4.0 base models "
                "(not compatible with v2.0.0).\n"
                "Run: uv run python scripts/fetch_models.py --profile ft_v1"
            )
        if not parseq_dir.is_dir() or not all(p.is_file() for p in parseq_paths):
            return (
                f"PARSeq ft_v1 weights not found under: {parseq_dir}\n"
                "Run: uv run python scripts/fetch_models.py --profile ft_v1"
            )
        return None

    if resolved == "v1":
        if not deim.is_file() or not charset.is_file() or not all(p.is_file() for p in parseq_paths):
            return (
                "NDLOCR-Lite 1.4.0 weights or charset file not found.\n"
                "Run: uv run python scripts/fetch_models.py --profile v1"
            )
        return None

    if not deim.is_file() or not charset.is_file() or not all(p.is_file() for p in parseq_paths):
        return (
            "NDLOCR-Lite v2.0.0 weights or charset file not found.\n"
            "Run: uv run python scripts/fetch_models.py --profile v2"
        )
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.sourceimg is not None and not args.sourceimg.is_file():
        print(f"Error: image file not found: {args.sourceimg}", file=sys.stderr)
        return 1

    if args.sourcedir is not None:
        try:
            images = collect_images(args.sourcedir)
        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        if not images:
            print(f"Error: no supported images found in {args.sourcedir}", file=sys.stderr)
            return 1
    else:
        images = [args.sourceimg]

    err_msg = _check_runtime_prerequisites(args.profile)
    if err_msg is not None:
        print(f"Error: {err_msg}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    if args.sourceimg is not None:
        from ndlocr_nextgen.pipeline import NextGenOCRPipeline

        pipeline = NextGenOCRPipeline(
            conf_threshold=args.conf,
            num_threads=args.rec_threads,
            enable_xy_cut=not args.no_xy_cut,
            recognize_meta=not args.no_meta,
            parseq_profile=args.profile,
        )
        res = pipeline.process_image(args.sourceimg)
        paired = [(args.sourceimg, res)]
    else:
        from ndlocr_nextgen.pipeline_parallel import ParallelNextGenPipeline

        pipeline = ParallelNextGenPipeline(
            conf_threshold=args.conf,
            rec_threads=args.rec_threads,
            crop_workers=args.crop_workers,
            queue_size=args.queue_size,
            enable_xy_cut=not args.no_xy_cut,
            recognize_meta=not args.no_meta,
            parseq_profile=args.profile,
        )
        results = pipeline.process_pages(images)
        paired = list(zip(images, results))

    elapsed = time.perf_counter() - t0

    if args.output is not None:
        write_outputs(paired, args.output, args.format)
        print(
            f"Processed {len(paired)} image(s) in {elapsed:.2f}s -> {args.output}",
            file=sys.stderr,
        )
    else:
        if len(paired) == 1:
            print(paired[0][1].full_text)
        else:
            for img_path, res in paired:
                print(f"=== {img_path.name} ===")
                print(res.full_text)
                print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
