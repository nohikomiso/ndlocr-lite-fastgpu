#!/usr/bin/env python3
"""Download optional fine-tuned PARSeq weights (ft_v1) from GitHub Releases.

Files land in models/parseq_ft_v1/ and are not committed.
Derived from ndl-lab/ndlocr-lite tag 1.4.0 (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO_SLUG = "nohikomiso/ndlocr-lite-fastgpu"
RELEASE_TAG = "weights-ft-v1"
ASSET_NAME = "parseq_ft_v1.tar.gz"
ASSET_URL = f"https://github.com/{REPO_SLUG}/releases/download/{RELEASE_TAG}/{ASSET_NAME}"
ARCHIVE_SHA256 = "d982619b97453b62470a8768b3acc0e55746d91d1650c7e417d9fb10ec7b5e6f"

EXPECTED_ONNX: dict[str, str] = {
    "parseq-ndl-24x256-30-tiny-189epoch-tegaki3-r8data-202604.onnx": (
        "bdfc49818c00aee4d12dac3a35e7e268d2b58464d79056cbb511cf93da92d692"
    ),
    "parseq-ndl-24x384-50-tiny-300epoch-tegaki3-r8data-202604.onnx": (
        "e5b763c0fe72e3f14216c25d1ed1e7957eb9a1766a92cc34fe74ac1c1ca672b1"
    ),
    "parseq-ndl-24x768-100-tiny-153epoch-tegaki3-r8data-202604.onnx": (
        "be8b52eb8418c4d44fa3641f0cc8b51e1e823d2db96f8c535826c438c39b85c1"
    ),
}

NOTICE = f"""\
次のファイルは、国立国会図書館の NDLOCR-Lite (1.4.0 / CC BY 4.0) の PARSeq
学習済みモデルを基に、現代日本語の小説・ライトノベル（小書き仮名・記号・会話文など）
向けにファインチューニング（改変）した派生モデル（ft_v1）です。

  配布元（派生モデル）: https://github.com/{REPO_SLUG}/releases/tag/{RELEASE_TAG}
  元モデル配布元      : https://github.com/ndl-lab/ndlocr-lite (tag 1.4.0)
  ライセンス          : https://creativecommons.org/licenses/by/4.0/deed.ja
  改変の有無          : あり（上記用途向けのファインチューニング重み）

取得先は models/parseq_ft_v1/ です。git には入れません。
※ 注意: ft_v1 は NDLOCR-Lite 1.4.0 専用であり、ver.2 (2.0.0) のモデルでは動作しません。
   --profile ft_v1 指定時は自動的にバージョン 1 (1.4.0) の DEIMv2・文字表を強制使用します。
   未取得の場合は `uv run python scripts/fetch_official_models.py --version 1.4.0` を実行してください。
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def already_installed(out_dir: Path) -> bool:
    for name, expected in EXPECTED_ONNX.items():
        p = out_dir / name
        if not p.is_file() or sha256_file(p) != expected:
            return False
    return True


def download_archive(dest: Path) -> None:
    print(f"取得: {ASSET_URL}")
    try:
        urllib.request.urlretrieve(ASSET_URL, dest)
        return
    except urllib.error.HTTPError as exc:
        if exc.code not in (401, 403, 404):
            raise
        gh = shutil.which("gh")
        if gh:
            print(f"HTTP {exc.code} のため gh CLI 経由で取得を試みます...")
            proc = subprocess.run(
                [
                    gh,
                    "release",
                    "download",
                    RELEASE_TAG,
                    "--repo",
                    REPO_SLUG,
                    "--pattern",
                    ASSET_NAME,
                    "--output",
                    str(dest),
                    "--clobber",
                ],
                check=False,
            )
            if proc.returncode == 0 and dest.is_file():
                return
        raise RuntimeError(
            f"アセットの取得に失敗しました (HTTP {exc.code})。"
            "リポジトリが非公開の場合は `gh auth login` 後に再実行してください。"
        ) from exc


def safe_extract(archive: Path, out_dir: Path) -> None:
    out_resolved = out_dir.resolve()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (out_resolved / Path(member.name).name).resolve()
            if target.parent != out_resolved:
                raise ValueError(f"Unsafe archive entry: {member.name}")
            src_file = tf.extractfile(member)
            if src_file is None:
                continue
            with src_file, target.open("wb") as dst:
                shutil.copyfileobj(src_file, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="同意文を表示したあと、入力を待たずに取得する",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="既存ファイルがあっても再取得して上書きする",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "models" / "parseq_ft_v1"

    print(NOTICE)
    if not args.yes:
        try:
            answer = input("取得しますか？ [yes/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "yes":
            print("中止しました。")
            return 1

    if not args.force and already_installed(out_dir):
        print("models/parseq_ft_v1/ に必要なファイルは既に揃っています。再取得しません。")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        archive = Path(tmpdir) / ASSET_NAME
        download_archive(archive)
        actual = sha256_file(archive)
        if actual != ARCHIVE_SHA256:
            raise RuntimeError(
                f"SHA-256 mismatch for {ASSET_NAME}: expected {ARCHIVE_SHA256}, got {actual}"
            )
        safe_extract(archive, out_dir)

    if not already_installed(out_dir):
        raise RuntimeError("展開後の ONNX ファイル検証に失敗しました。")

    print(f"展開完了: {out_dir}")
    for name in EXPECTED_ONNX:
        p = out_dir / name
        print(f"  - {name} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
