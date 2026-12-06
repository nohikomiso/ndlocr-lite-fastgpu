"""Locations for official NDLOCR-Lite weights. No home-directory defaults."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OFFICIAL_MODEL_DIR = REPO_ROOT / "models" / "official"
FT_V1_MODEL_DIR = REPO_ROOT / "models" / "parseq_ft_v1"

DEIM_FILENAME = "deim-s-1024x1024.onnx"
CHARSET_FILENAME = "NDLmoji.yaml"
PARSEQ_FILENAMES = (
    "parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx",
    "parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx",
    "parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx",
)


def deim_model_path() -> Path:
    override = os.environ.get("NDLOCR_DEIM_ONNX", "").strip()
    if override:
        return Path(override)
    return OFFICIAL_MODEL_DIR / DEIM_FILENAME


def charset_path() -> Path:
    override = os.environ.get("NDLOCR_CHARSET", "").strip()
    if override:
        return Path(override)
    return OFFICIAL_MODEL_DIR / CHARSET_FILENAME
