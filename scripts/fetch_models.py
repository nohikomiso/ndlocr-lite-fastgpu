#!/usr/bin/env python3
"""Download the weight bundle for one inference profile.

Profiles:
  ft_v1  printed vertical fiction (NDLOCR-Lite 1.4.0 + light-novel PARSeq)
  v1     NDLOCR-Lite 1.4.0 official weights only
  v2     NDLOCR-Lite 2.0.0 official weights (handwriting / Latin text)

This wrapper calls fetch_official_models.py and, for ft_v1, fetch_ft_models.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(script: str, extra: list[str]) -> int:
    cmd = [sys.executable, str(ROOT / script), *extra]
    return subprocess.call(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        required=True,
        choices=("ft_v1", "v1", "v2", "official"),
        help="ft_v1: 活字の縦書き小説 / v1: 1.4.0 公式 / v2|official: 2.0.0（手書き・英文）",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="同意の入力を待たずに取得する",
    )
    args = parser.parse_args()
    yes = ["--yes"] if args.yes else []
    profile = "v2" if args.profile == "official" else args.profile

    if profile == "v2":
        return _run("fetch_official_models.py", ["--version", "2.0.0", *yes])
    code = _run("fetch_official_models.py", ["--version", "1.4.0", *yes])
    if code != 0 or profile == "v1":
        return code
    return _run("fetch_ft_models.py", yes)


if __name__ == "__main__":
    sys.exit(main())
