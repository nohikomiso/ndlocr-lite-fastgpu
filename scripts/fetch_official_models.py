#!/usr/bin/env python3
"""Download NDLOCR-Lite ONNX weights and the character table after consent.

Files land in models/official/ and are not committed. Source is the
ndl-lab/ndlocr-lite tag 1.4.0 (CC BY 4.0). This repository is not an
official National Diet Library product.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

# 2.0.0 renamed the ONNX files. 1.4.0 is the newest tag whose names match this runtime.
TAG = "1.4.0"
UPSTREAM = "https://github.com/ndl-lab/ndlocr-lite"
RAW = f"https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/{TAG}"

FILES = (
    "src/model/deim-s-1024x1024.onnx",
    "src/model/parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx",
    "src/model/parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx",
    "src/model/parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx",
    "src/config/NDLmoji.yaml",
)

NOTICE = f"""\
次のファイルは国立国会図書館が CC BY 4.0 で公開している NDLOCR-Lite {TAG} の
学習済みモデルと文字表です。このリポジトリの付属物ではなく、公式製品でもありません。

  配布元: {UPSTREAM}
  ライセンス: https://creativecommons.org/licenses/by/4.0/deed.ja
  取得するタグ: {TAG}

取得先は models/official/ です。git には入れません。
"""


def dest_for(repo: Path, remote_path: str) -> Path:
    return repo / "models" / "official" / Path(remote_path).name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="同意文を表示したあと、入力を待たずに取得する",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent.parent

    print(NOTICE)
    if not args.yes:
        try:
            answer = input("取得しますか？ [yes/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "yes":
            print("中止しました。")
            return 1

    pending = [rel for rel in FILES if not dest_for(repo, rel).is_file()]
    if not pending:
        print("models/official/ に必要なファイルは既にあります。再取得しません。")
        return 0

    out_dir = repo / "models" / "official"
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in pending:
        url = f"{RAW}/{rel}"
        target = dest_for(repo, rel)
        print(f"取得: {url}")
        urllib.request.urlretrieve(url, target)
        print(f"保存: {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
