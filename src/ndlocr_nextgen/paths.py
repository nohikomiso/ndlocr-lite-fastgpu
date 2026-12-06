"""Locations and profile resolution for NDLOCR-Lite weights.

Defaults to NDLOCR-Lite v2.0.0 (models/official_v2/).
Profile 'v1' forces v1.4.0 (models/official/).
Profile 'ft_v1' (fine-tuned for light novels) is only compatible with v1.4.0 and
forces v1.4.0 DEIM/charset weights even when v2.0.0 weights are installed.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OFFICIAL_V2_MODEL_DIR = REPO_ROOT / "models" / "official_v2"
OFFICIAL_V1_MODEL_DIR = REPO_ROOT / "models" / "official"
OFFICIAL_MODEL_DIR = OFFICIAL_V1_MODEL_DIR  # legacy alias (v1.4.0)
FT_V1_MODEL_DIR = REPO_ROOT / "models" / "parseq_ft_v1"

CHARSET_FILENAME = "NDLmoji.yaml"

V2_DEIM_FILENAME = "deim-s-1024x1024-261124.onnx"
V2_PARSEQ_FILENAMES = (
    "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
    "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
    "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
)

V1_DEIM_FILENAME = "deim-s-1024x1024.onnx"
V1_PARSEQ_FILENAMES = (
    "parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx",
    "parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx",
    "parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx",
)

# Legacy constants kept for compatibility with external callers.
DEIM_FILENAME = V1_DEIM_FILENAME
PARSEQ_FILENAMES = V1_PARSEQ_FILENAMES

DEFAULT_PROFILE = "official"

_PROFILE_ALIASES = {
    "official": "official",
    "v2": "official",
    "official_v2": "official",
    "v1": "v1",
    "official_v1": "v1",
    "ft_v1": "ft_v1",
}


def normalize_profile(profile: str | None = None) -> str:
    raw = (
        profile
        or os.environ.get("NDLOCR_PARSEQ_PROFILE", "")
        or DEFAULT_PROFILE
    ).strip()
    canonical = _PROFILE_ALIASES.get(raw)
    if canonical is None:
        raise ValueError(
            f"Unknown model profile: {raw!r} "
            "(expected 'official', 'v2', 'v1', or 'ft_v1')"
        )
    return canonical


def _looks_like_v2_path(raw: str | Path) -> bool:
    s = str(raw)
    return "261124" in s or "official_v2" in Path(s).parts


def deim_model_path(profile: str | None = None) -> Path:
    resolved = normalize_profile(profile)
    override = os.environ.get("NDLOCR_DEIM_ONNX", "").strip()
    if resolved == "ft_v1":
        if override:
            if _looks_like_v2_path(override):
                raise ValueError(
                    "Profile 'ft_v1' is based on NDLOCR-Lite 1.4.0 and is NOT "
                    "compatible with v2.0.0 weights (NDLOCR_DEIM_ONNX points to v2)."
                )
            return Path(override)
        return OFFICIAL_V1_MODEL_DIR / V1_DEIM_FILENAME
    if override:
        return Path(override)
    if resolved == "v1":
        return OFFICIAL_V1_MODEL_DIR / V1_DEIM_FILENAME
    return OFFICIAL_V2_MODEL_DIR / V2_DEIM_FILENAME


def charset_path(profile: str | None = None) -> Path:
    resolved = normalize_profile(profile)
    override = os.environ.get("NDLOCR_CHARSET", "").strip()
    if override:
        return Path(override)
    if resolved in ("v1", "ft_v1"):
        return OFFICIAL_V1_MODEL_DIR / CHARSET_FILENAME
    return OFFICIAL_V2_MODEL_DIR / CHARSET_FILENAME


def parseq_model_paths(
    profile: str | None = None,
    model_dir: str | Path | None = None,
) -> tuple[str, Path, tuple[Path, Path, Path]]:
    explicit_prof = (profile or os.environ.get("NDLOCR_PARSEQ_PROFILE", "")).strip()
    resolved = normalize_profile(explicit_prof) if explicit_prof else DEFAULT_PROFILE

    if model_dir is not None:
        base = Path(model_dir)
        tag = "custom"
    else:
        env_dir = os.environ.get("NDLOCR_PARSEQ_DIR", "").strip()
        if env_dir:
            base = Path(env_dir)
            tag = "custom_env"
        else:
            base = None
            tag = ""

    if base is not None:
        if resolved == "ft_v1" and _looks_like_v2_path(base):
            raise ValueError(
                "Profile 'ft_v1' is based on NDLOCR-Lite 1.4.0 and is NOT "
                "compatible with v2.0.0 weights."
            )
        v2_paths = tuple(base / name for name in V2_PARSEQ_FILENAMES)
        v1_paths = tuple(base / name for name in V1_PARSEQ_FILENAMES)
        if all(p.is_file() for p in v2_paths):
            return tag, base, v2_paths
        return tag, base, v1_paths

    if resolved == "ft_v1":
        return "ft_v1", FT_V1_MODEL_DIR, tuple(FT_V1_MODEL_DIR / n for n in V1_PARSEQ_FILENAMES)
    if resolved == "v1":
        return "v1", OFFICIAL_V1_MODEL_DIR, tuple(OFFICIAL_V1_MODEL_DIR / n for n in V1_PARSEQ_FILENAMES)
    return "official", OFFICIAL_V2_MODEL_DIR, tuple(OFFICIAL_V2_MODEL_DIR / n for n in V2_PARSEQ_FILENAMES)
