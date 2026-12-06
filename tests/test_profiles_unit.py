"""Unit tests for model profile and version resolution (v2 default / v1 & ft_v1 forced)."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

from ndlocr_nextgen import paths
from ndlocr_nextgen.cli import _check_runtime_prerequisites


def test_default_profile_selects_v2() -> None:
    with mock.patch.dict(os.environ, {}, clear=True):
        assert paths.normalize_profile(None) == "official"
        assert paths.normalize_profile("v2") == "official"
        assert paths.deim_model_path().name == paths.V2_DEIM_FILENAME
        assert paths.deim_model_path().parent == paths.OFFICIAL_V2_MODEL_DIR
        assert paths.charset_path().parent == paths.OFFICIAL_V2_MODEL_DIR
        prof, base, p_paths = paths.parseq_model_paths()
        assert prof == "official"
        assert base == paths.OFFICIAL_V2_MODEL_DIR
        assert tuple(p.name for p in p_paths) == paths.V2_PARSEQ_FILENAMES


def test_v1_profile_forces_v1_official() -> None:
    with mock.patch.dict(os.environ, {}, clear=True):
        assert paths.normalize_profile("v1") == "v1"
        assert paths.deim_model_path("v1").name == paths.V1_DEIM_FILENAME
        assert paths.deim_model_path("v1").parent == paths.OFFICIAL_V1_MODEL_DIR
        assert paths.charset_path("v1").parent == paths.OFFICIAL_V1_MODEL_DIR
        prof, base, p_paths = paths.parseq_model_paths("v1")
        assert prof == "v1"
        assert base == paths.OFFICIAL_V1_MODEL_DIR
        assert tuple(p.name for p in p_paths) == paths.V1_PARSEQ_FILENAMES


def test_ft_v1_profile_forces_v1_base_and_rejects_v2_override() -> None:
    with mock.patch.dict(os.environ, {}, clear=True):
        assert paths.normalize_profile("ft_v1") == "ft_v1"
        assert paths.deim_model_path("ft_v1").parent == paths.OFFICIAL_V1_MODEL_DIR
        assert paths.deim_model_path("ft_v1").name == paths.V1_DEIM_FILENAME
        assert paths.charset_path("ft_v1").parent == paths.OFFICIAL_V1_MODEL_DIR
        prof, base, p_paths = paths.parseq_model_paths("ft_v1")
        assert prof == "ft_v1"
        assert base == paths.FT_V1_MODEL_DIR
        assert tuple(p.name for p in p_paths) == paths.V1_PARSEQ_FILENAMES

    with mock.patch.dict(
        os.environ,
        {"NDLOCR_DEIM_ONNX": str(paths.OFFICIAL_V2_MODEL_DIR / paths.V2_DEIM_FILENAME)},
        clear=True,
    ):
        try:
            paths.deim_model_path("ft_v1")
        except ValueError as exc:
            assert "1.4.0" in str(exc)
        else:
            raise AssertionError("Expected ValueError when mixing ft_v1 with v2 DEIM")


def test_cli_prerequisite_messages(tmp_path: Path) -> None:
    empty_v2 = tmp_path / "official_v2"
    empty_v1 = tmp_path / "official"
    empty_ft = tmp_path / "parseq_ft_v1"
    with (
        mock.patch.object(paths, "OFFICIAL_V2_MODEL_DIR", empty_v2),
        mock.patch.object(paths, "OFFICIAL_V1_MODEL_DIR", empty_v1),
        mock.patch.object(paths, "FT_V1_MODEL_DIR", empty_ft),
        mock.patch.dict(os.environ, {}, clear=True),
    ):
        msg_v2 = _check_runtime_prerequisites(None)
        assert msg_v2 is not None and "fetch_models.py --profile v2" in msg_v2

        msg_v1 = _check_runtime_prerequisites("v1")
        assert msg_v1 is not None and "fetch_models.py --profile v1" in msg_v1

        msg_ft = _check_runtime_prerequisites("ft_v1")
        assert msg_ft is not None and "fetch_models.py --profile ft_v1" in msg_ft


if __name__ == "__main__":
    test_default_profile_selects_v2()
    test_v1_profile_forces_v1_official()
    test_ft_v1_profile_forces_v1_base_and_rejects_v2_override()
    test_cli_prerequisite_messages(Path("/tmp/ndlocr_test_profiles_nonexistent"))
    print("ALL PROFILE TESTS PASSED!")
