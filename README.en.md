# NDLOCR-Lite fastGPU

[日本語](README.md) | **English**

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](.python-version)
[![ONNX Runtime CUDA](https://img.shields.io/badge/ONNX_Runtime-CUDA-76B900?logo=nvidia&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A high-throughput GPU inference engine for the pretrained ONNX weights published by Japan's National Diet Library ([NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite)), built for NVIDIA GPUs and Python 3.14.

> **Note:** This repository is **not** an official National Diet Library project or a fork of `ndl-lab/ndlocr-lite`. It is an independent inference pipeline re-implemented for GPU execution and multi-stage parallelism.

## Key Features

- **GPU-Accelerated Inference**: Runs layout/line detection (DEIMv2) and text recognition (3-stage PARSeq cascade) via ONNX Runtime CUDA.
- **4-Stage Parallel Pipeline**: Overlaps image decoding, GPU detection, CPU cropping + reading-order resolution, and GPU recognition across worker threads (ONNX Runtime, OpenCV, and NumPy release the GIL in C/C++).
- **In-Memory Processing (No XML Overhead)**: Replaces intermediate XML files with `opencv-python-headless` and a NumPy-based Recursive XY-Cut solver.
- **Structured Layout Output**: Separates running headers (`headers`), page numbers (`footers`), figures (`figures`), and advertisements (`ads`) alongside reading-ordered body text.

## Benchmark

End-to-end comparison on a full 350-page paperback book scan using the exact same machine and the exact same NDL `1.4.0` ONNX weights:

| Metric | Official NDLOCR-Lite (CUDA, single process) | NDLOCR-Lite fastGPU |
|---|---:|---:|
| Total time (350 pages) | 574 s (~9.5 min) | **40 s** |
| Time per page | 1.64 s | **0.114 s** |

<details>
<summary>Test environment &amp; methodology</summary>

- **Date**: December 6, 2026
- **Hardware / OS**: Ubuntu 24.04 / Core i5-13400 / 64 GB RAM / GeForce RTX 5060 Ti 16 GB
- **Weights**: Official NDL NDLOCR-Lite `1.4.0` ONNX weights (identical for both)
- **Scope**: Wall-clock time from process launch to completion of all 350 pages (actual throughput depends on GPU and image resolution).

</details>

## Requirements

- **OS**: Ubuntu 24.04 (Linux, tested) / Windows (`win_amd64` wheels resolved, untested)
- **GPU**: CUDA-capable NVIDIA GPU with drivers installed
- **Python**: Python 3.14 — installed automatically via [uv](https://docs.astral.sh/uv/)
- **Optional speedup**: `libturbojpeg`, `libturbojpeg0-dev` (optional on Linux; falls back to Pillow if omitted; no C++ compiler or `libopencv-dev` is required)

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/nohikomiso/ndlocr-lite-fastgpu.git
cd ndlocr-lite-fastgpu
```

(Optional) Install `libturbojpeg` only if you want faster JPEG decoding:

```bash
sudo apt update && sudo apt install -y libturbojpeg libturbojpeg0-dev
```

### 2. Sync Python environment and dependencies

Because `.python-version` pins `3.14`, `uv sync` installs Python 3.14, creates `.venv`, and pulls CUDA/cuDNN-enabled ONNX Runtime and `opencv-python-headless`:

```bash
uv sync
```

### 3. Fetch official ONNX weights

```bash
uv run python scripts/fetch_official_models.py
```

- By default, this downloads **NDLOCR-Lite `2.0.0` (ver.2)** weights and `NDLmoji.yaml` into `models/official_v2/`. Type `yes` to confirm the upstream source and license (CC BY 4.0), or pass `--yes` for non-interactive runs.
- To fetch **`1.4.0` (ver.1)** instead (required when using `ft_v1`), pass `--version 1.4.0` (or `--v1`), which saves files into `models/official/`:

```bash
uv run python scripts/fetch_official_models.py --version 1.4.0
```

### 4. (Optional) Fetch fine-tuned PARSeq weights (`ft_v1`)

An optional PARSeq profile (`ft_v1`) fine-tuned for modern Japanese light novels and vertical-text fiction (small kana, conversational punctuation, symbols) is distributed via GitHub Releases.

> **Warning:** `ft_v1` is built exclusively for **NDLOCR-Lite `1.4.0` (ver.1)** and is **NOT compatible with ver.2 (`2.0.0`) weights**. Selecting `--profile ft_v1` forces the detector (DEIMv2) and charset (`NDLmoji.yaml`) to **ver.1 (`1.4.0`)** automatically. Make sure you also download the `1.4.0` base weights:

```bash
uv run python scripts/fetch_official_models.py --version 1.4.0
uv run python scripts/fetch_ft_models.py
```

Enable it with `--profile ft_v1` (or `NDLOCR_PARSEQ_PROFILE=ft_v1`):

```bash
uv run ndlocr-nextgen --profile ft_v1 --sourceimg examples/samples/sample_vertical.png
```

To explicitly run the original `1.4.0` combination, pass `--profile v1`.

## Usage

> **Note:** The repository/package name is `ndlocr-lite-fastgpu`, while the Python import name is `ndlocr_nextgen`. Run commands with `uv run ...` (or activate `.venv`).

### Quick Start (CLI on bundled samples)

Try OCR immediately on the bundled public-domain sample images under `examples/samples/`:

```bash
# OCR a single page and print reading-ordered text to stdout
uv run ndlocr-nextgen --sourceimg examples/samples/sample_vertical.png

# Batch-process a directory in parallel and write .txt / .json outputs
uv run ndlocr-nextgen --sourcedir examples/samples --output /tmp/ndlocr_out
```

For step-by-step hands-on examples, see the **[Tutorial](docs/tutorial.md)** *(Japanese)* and `examples/`:

- `examples/01_single_page.py`: Minimal single-page OCR
- `examples/02_batch_parallel.py`: Directory batch parallel OCR
- `examples/03_layout_and_figures.py`: Header/footer separation, figure cropping, and JSONL export

### Unit Tests (Layout &amp; JSON Packing)

Portable tests that do not require a GPU or external datasets live in `tests/` (see [tests/README.md](tests/README.md) *(Japanese)*):

```bash
uv run python tests/test_layout_unit.py
uv run python tests/test_packer_integration.py
```

### Python API — Single Page (`NextGenOCRPipeline`)

```python
from ndlocr_nextgen.pipeline import NextGenOCRPipeline

pipeline = NextGenOCRPipeline()
result = pipeline.process_image("page.png")

print(result.full_text)
for line in result.lines:
    print(line.reading_order, line.box.as_tuple(), line.text)
```

### Python API — Multi-Page Parallel (`ParallelNextGenPipeline`)

For multi-page scans, use the 4-stage parallel pipeline:

```python
from pathlib import Path
from ndlocr_nextgen.pipeline_parallel import ParallelNextGenPipeline

pipeline = ParallelNextGenPipeline(
    rec_threads=4,
    crop_workers=4,
    queue_size=8,
)
pages = sorted(Path("scans").glob("*.png"))
results = pipeline.process_pages(pages)

for res in results:
    print(f"=== {res.image_name} ({len(res.lines)} lines) ===")
    print(res.full_text)
```

### Main Output Fields (`PageResult`)

- `result.full_text`: Reading-ordered body text joined by newlines (Recursive XY-Cut)
- `result.lines`: List of `TextLine` (`text`, `box`, `confidence`, `is_vertical`, `reading_order`)
- `result.detail`: `NextGenPageDetail` retaining `headers`, `footers`, `figures`, `ads`, and `blocks`

## Environment Variables (Custom Model Paths)

Set these only when overriding the default `models/official_v2/` (or `models/official/` for `v1`/`ft_v1`) paths:

| Variable | Default / Purpose |
|---|---|
| `NDLOCR_DEIM_ONNX` | Path to layout detection model (`models/official_v2/deim-s-1024x1024-261124.onnx`, or `models/official/deim-s-1024x1024.onnx` under `v1`/`ft_v1`) |
| `NDLOCR_CHARSET` | Path to character table (`models/official_v2/NDLmoji.yaml`, or `models/official/NDLmoji.yaml` under `v1`/`ft_v1`) |
| `NDLOCR_PARSEQ_DIR` | Directory containing the 3 PARSeq ONNX recognition models |
| `NDLOCR_PARSEQ_PROFILE` | `official` / `v2` (default: NDLOCR-Lite `2.0.0`), `v1` (`1.4.0`), or `ft_v1` (`models/parseq_ft_v1/`, forcing `1.4.0` base weights) |

## Pipeline Overview &amp; Technical Notes

1. **Image Decode**: PyTurboJPEG (when available for JPEG) or Pillow to RGB array.
2. **Layout &amp; Line Detection (GPU)**: DEIMv2 detects body lines, titles, headers, footers, figures, etc.
3. **Cropping &amp; Reading Order (CPU)**: NumPy Recursive XY-Cut computes reading order; OpenCV (`cv2`) rotates and resizes crops.
4. **Text Recognition (GPU)**: Routes each line crop to the 30 / 50 / 100-character PARSeq ONNX model based on predicted character count.

<details>
<summary>Implementation notes (v2.0.0 / v1.4.0 support, CUDA preload)</summary>

- **NDLOCR-Lite `2.0.0` (ver.2) support**: The default profile (`official` / `v2`) runs with the official `2.0.0` DEIMv2, 3-stage PARSeq (`261124`), and `NDLmoji.yaml` combination (v2-only features such as `tablecenternet` HTML table extraction, Text DAISY, and character variant normalization are not implemented).
- **Forcing `1.4.0` for `ft_v1`**: Because `ft_v1` was fine-tuned on `1.4.0` weights, it is incompatible with `2.0.0`. Selecting `--profile ft_v1` forces `1.4.0` DEIM/charset weights and rejects overriding `NDLOCR_DEIM_ONNX` with `2.0.0` weights.
- **If CUDA shared libraries fail to load**: `onnxruntime.preload_dlls()` normally loads the wheel-bundled CUDA/cuDNN libraries automatically. If your environment still cannot locate them, prepend `.venv/lib/python3.14/site-packages/nvidia/*/lib` to `LD_LIBRARY_PATH`.

</details>

## License &amp; Credits

- **Source Code**: [MIT License](LICENSE)
- **Official Pretrained Weights &amp; Charset (`NDLmoji.yaml`)**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by the National Diet Library ([`ndl-lab/ndlocr-lite`](https://github.com/ndl-lab/ndlocr-lite) `2.0.0` / `1.4.0`, not bundled in this repository).
- **Fine-Tuned PARSeq Weights (`ft_v1`)**: Derived from the National Diet Library NDLOCR-Lite `1.4.0` weights with fine-tuning modifications for modern Japanese fiction and light novels (small kana, symbols, conversational text). Distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) via GitHub Releases (contains weights only; no source books or training corpora are included). When redistributing weights, retain attribution, license, modification notice, and upstream URLs.

### References

- [ndl-lab/ndlocr-lite](https://github.com/ndl-lab/ndlocr-lite) (National Diet Library)
- DEIMv2: Shihua Huang, Yongjie Hou, Longfei Liu, Xuanlong Yu, Xi Shen. arXiv:2509.20787
- PARSeq: Darwin Bautista, Rowel Atienza. arXiv:2207.06966
