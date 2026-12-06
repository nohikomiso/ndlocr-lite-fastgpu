#!/usr/bin/env python3
"""Download NDLOCR-Lite ONNX weights and character table after consent.

Defaults to NDLOCR-Lite v2.0.0 (models/official_v2/).
Pass --version 1.4.0 (or --v1) to download v1.4.0 (models/official/), which is
required when using the optional light-novel fine-tuned PARSeq profile (ft_v1).
This repository is not an official National Diet Library product.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

UPSTREAM = "https://github.com/ndl-lab/ndlocr-lite"
V2_ONNX_BASE = "https://lab.ndl.go.jp/dataset/ndlocr-lite/onnx/v2/"
V2_RAW_BASE = f"https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/2.0.0"
V1_RAW_BASE = f"https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/1.4.0"

MODEL_SPECS: dict[str, dict[str, object]] = {
    "2.0.0": {
        "subdir": Path("models") / "official_v2",
        "files": (
            (
                "deim-s-1024x1024-261124.onnx",
                f"{V2_ONNX_BASE}deim-s-1024x1024-261124.onnx",
                "f9a41c8453dd687f370bee199fd6d47ecf583cc14f1d839a0b416db39b356e8c",
            ),
            (
                "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
                f"{V2_ONNX_BASE}parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
                "063ec5b3201bce79d56c3ad73b5726cf76ec6a82f42e11a89466ae683755296c",
            ),
            (
                "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
                f"{V2_ONNX_BASE}parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
                "d3dd9e7733aeff5c9f50687c7da6e8d01915a0bf07cfbefe1d9ac58241c61471",
            ),
            (
                "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
                f"{V2_ONNX_BASE}parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
                "06462b0dbd5b0b8508545c8c3d485cf20dbf4ffa652fe145e69c9e7457080602",
            ),
            (
                "NDLmoji.yaml",
                f"{V2_RAW_BASE}/src/config/NDLmoji.yaml",
                "f6ad5a2de444b495155866af811cf1a98309dcae3225db802767ea531a2dc529",
            ),
        ),
    },
    "1.4.0": {
        "subdir": Path("models") / "official",
        "files": (
            (
                "deim-s-1024x1024.onnx",
                f"{V1_RAW_BASE}/src/model/deim-s-1024x1024.onnx",
                "c156ce0c4e704bc3bf7e4016d0a87b949cffa8b3724f4b4cc696b8284c3c7373",
            ),
            (
                "parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx",
                f"{V1_RAW_BASE}/src/model/parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx",
                "9e651bae4c1a4d5254da1127e86e82e21ef62d5339b37e62d4a3d3d30831772d",
            ),
            (
                "parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx",
                f"{V1_RAW_BASE}/src/model/parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx",
                "49cea9db4552f19eb05c8ee202fcf74714977749b2f4c9376b127fde41b07a99",
            ),
            (
                "parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx",
                f"{V1_RAW_BASE}/src/model/parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx",
                "06462b0dbd5b0b8508545c8c3d485cf20dbf4ffa652fe145e69c9e7457080602",
            ),
            (
                "NDLmoji.yaml",
                f"{V1_RAW_BASE}/src/config/NDLmoji.yaml",
                "f6ad5a2de444b495155866af811cf1a98309dcae3225db802767ea531a2dc529",
            ),
        ),
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_verified(url: str, target: Path, expected_sha256: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, suffix=".part", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        urllib.request.urlretrieve(url, tmp_path)
        actual = sha256_file(tmp_path)
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {target.name}: "
                f"expected {expected_sha256}, got {actual}"
            )
        tmp_path.replace(target)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        choices=("2.0.0", "1.4.0"),
        default="2.0.0",
        help="取得する NDLOCR-Lite モデルバージョン (既定: 2.0.0)",
    )
    parser.add_argument(
        "--v1",
        action="store_const",
        const="1.4.0",
        dest="version",
        help="--version 1.4.0 の省略指定 (ft_v1 利用時に必要)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="同意文を表示したあと、入力を待たずに取得する",
    )
    args = parser.parse_args()

    version: str = args.version
    spec = MODEL_SPECS[version]
    subdir = spec["subdir"]
    files = spec["files"]

    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / subdir

    notice = f"""\
次のファイルは国立国会図書館が CC BY 4.0 で公開している NDLOCR-Lite {version} の
学習済みモデルと文字表です。このリポジトリの付属物ではなく、公式製品でもありません。

  配布元          : {UPSTREAM} (tag {version})
  ライセンス      : https://creativecommons.org/licenses/by/4.0/deed.ja
  取得バージョン  : {version}
  保存先          : {subdir}/ (git には入れません)
"""
    if version == "2.0.0":
        notice += (
            "\n※ 注意: 小説・ライトノベル向け微調整モデル (ft_v1) は NDLOCR-Lite 1.4.0 専用です。\n"
            "  ver.2 (2.0.0) のモデルとは組み合わせられないため、ft_v1 を使う場合は\n"
            "  `--version 1.4.0` を指定して 1.4.0 モデルも別途取得してください。\n"
        )

    print(notice)
    if not args.yes:
        try:
            answer = input("取得しますか？ [yes/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "yes":
            print("中止しました。")
            return 1

    pending = []
    for fname, url, expected in files:
        target = out_dir / fname
        if target.is_file() and sha256_file(target) == expected:
            continue
        pending.append((fname, url, expected, target))

    if not pending:
        print(f"{subdir}/ に必要なファイルは既に揃っています。再取得しません。")
        return 0

    for fname, url, expected, target in pending:
        print(f"取得: {url}")
        download_verified(url, target, expected)
        print(f"保存: {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
