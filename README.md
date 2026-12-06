# NDLOCR-Lite fastGPU

**日本語** | [English](README.en.md)

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](.python-version)
[![ONNX Runtime CUDA](https://img.shields.io/badge/ONNX_Runtime-CUDA-76B900?logo=nvidia&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

国立国会図書館の [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite) が公開している学習済み ONNX モデルを、NVIDIA GPU と Python 3.14 上で高速推論する OCR エンジンです。

> **Note:** 本リポジトリは国立国会図書館の公式ソフトウェアではありません。本家のフォークではなく、推論パイプラインを GPU・並列実行向けに独自実装したものです。

## 主な特徴

- **GPU 推論の最適化**: レイアウト検出（DEIMv2）と文字認識（PARSeq 3 段カスケード）を ONNX Runtime CUDA で実行
- **4 段パイプライン並列**: 画像読み込み・GPU 検出・CPU 切り出し / 読み順解析・GPU 認識をマルチスレッドで並列処理（ONNX Runtime / OpenCV / NumPy は C/C++ 側で GIL を解放）
- **脱 XML のインメモリ処理**: `opencv-python-headless` と NumPy ベースの Recursive XY-Cut により、中間ファイルや XML 変換のオーバーヘッドを削減
- **構造化出力**: 本文行の読み順解決に加え、柱（`headers`）・ノンブル（`footers`）・図版（`figures`）・広告（`ads`）などの領域情報を保持

## ベンチマーク

文庫本 1 冊分（350 ページ）のスキャン画像を、同一マシン・同一モデルで一括処理した比較結果です。

| 項目 | 本家 NDLOCR-Lite（CUDA・1 プロセス） | NDLOCR-Lite fastGPU |
|---|---:|---:|
| 350 ページの合計 | 574 秒（約 9 分半） | **40 秒** |
| 1 ページあたり | 1.64 秒 | **0.114 秒** |

<details>
<summary>計測環境・条件</summary>

- **計測日**: 2026 年 12 月 6 日
- **環境**: Ubuntu 24.04 / Core i5-13400 / RAM 64GB / GeForce RTX 5060 Ti 16GB
- **使用モデル**: 国立国会図書館 NDLOCR-Lite `1.4.0` 配布モデル（両者同一）
- **計測範囲**: プロセス起動から全 350 ページの処理完了まで（実測値は GPU や画像解像度に依存します）

</details>

## 動作要件

- **OS**: Ubuntu 24.04（Linux・検証済み）／Windows（`win_amd64` wheel 対応・実機未検証）
- **GPU**: CUDA 対応 NVIDIA GPU（NVIDIA ドライバ導入済み）
- **Python**: Python 3.14 — [uv](https://docs.astral.sh/uv/) で自動導入します
- **任意高速化パッケージ**: `libturbojpeg`, `libturbojpeg0-dev`（Linux のみ任意。未導入時は Pillow へフォールバック。C++ コンパイラや `libopencv-dev` は不要です）

## セットアップ

### 1. リポジトリ取得

```bash
git clone https://github.com/nohikomiso/ndlocr-lite-fastgpu.git
cd ndlocr-lite-fastgpu
```

（任意）JPEG デコードをさらに高速化したい場合のみシステムパッケージを導入します：

```bash
sudo apt update && sudo apt install -y libturbojpeg libturbojpeg0-dev
```

### 2. Python 環境と依存パッケージの同期

`.python-version` に `3.14` が指定されているため、`uv sync` で Python 3.14 の導入・`.venv` 作成・CUDA/cuDNN ランタイムおよび `opencv-python-headless` を含む依存パッケージのインストールがまとめて完了します。

```bash
uv sync
```

### 3. 公式モデルの取得

```bash
uv run python scripts/fetch_official_models.py
```

- デフォルトでは最新版の **NDLOCR-Lite `2.0.0`（ver.2）** のモデルと文字表（`NDLmoji.yaml`）を `models/official_v2/` に取得します。取得前にモデル配布元とライセンス（CC BY 4.0）の確認が表示されるため、`yes` を入力してください（確認を省略する場合は `--yes`）。
- 従来の **`1.4.0`（ver.1）** を使いたい場合（または下記の `ft_v1` を使う場合）は `--version 1.4.0`（または `--v1`）を指定してください（`models/official/` に保存されます）：

```bash
uv run python scripts/fetch_official_models.py --version 1.4.0
```

### 4. （任意）ライトノベル向け微調整モデル（`ft_v1`）の取得

現代日本語の小説・ライトノベル（小書き仮名・記号・会話文など）向けに PARSeq 重みをファインチューニングしたオプションプロファイル（`ft_v1`）を GitHub Releases から取得できます。

> **Warning（重要）:** `ft_v1` は **NDLOCR-Lite `1.4.0`（ver.1）専用** の派生モデルであり、**ver.2（`2.0.0`）のモデルとは互換性がなく動作しません**。`--profile ft_v1` を指定した場合は検出モデル（DEIMv2）と文字表（`NDLmoji.yaml`）も **自動的にバージョン 1（`1.4.0`）を強制使用** するため、あらかじめ `1.4.0` のベースモデルを取得してください。

```bash
uv run python scripts/fetch_official_models.py --version 1.4.0
uv run python scripts/fetch_ft_models.py
```

使用時は `--profile ft_v1`（または環境変数 `NDLOCR_PARSEQ_PROFILE=ft_v1`）を指定します。

```bash
uv run ndlocr-nextgen --profile ft_v1 --sourceimg examples/samples/sample_vertical.png
```

公式の `1.4.0` オリジナル組み合わせを明示的に使いたい場合は `--profile v1` を指定します。

## 使い方

> **Note:** パッケージ・リポジトリ名は `ndlocr-lite-fastgpu` ですが、Python のインポート名は `ndlocr_nextgen` です。コマンド実行時は `uv run ...`（または `source .venv/bin/activate` 後の直接実行）を使用します。

### クイックスタート（CLI でサンプル画像を試す）

同梱のサンプル画像（`examples/samples/`）を使って、コードを書かずにすぐ OCR を試せます。

```bash
# 1 枚を OCR して標準出力へ表示
uv run ndlocr-nextgen --sourceimg examples/samples/sample_vertical.png

# フォルダ内の画像を一括並列 OCR して .txt / .json を出力
uv run ndlocr-nextgen --sourcedir examples/samples --output /tmp/ndlocr_out
```

段階的なハンズオン（`.txt` / `.json` の見方、Python 組込、図版クロップ）は **[チュートリアル（`docs/tutorial.md`）](docs/tutorial.md)** と `examples/` を参照してください。

- `examples/01_single_page.py`: 1 ページ OCR の最小構成
- `examples/02_batch_parallel.py`: ディレクトリ一括並列 OCR
- `examples/03_layout_and_figures.py`: 柱・ノンブル分離、図版切り出し、JSONL 出力

### 単体テスト（レイアウト・JSON 出力）

GPU や外部データセットを使わないテストは `tests/` にあります。実行例は [tests/README.md](tests/README.md) を参照してください。

### Python ライブラリとして 1 ページを OCR する（`NextGenOCRPipeline`）

```python
from ndlocr_nextgen.pipeline import NextGenOCRPipeline

pipeline = NextGenOCRPipeline()
result = pipeline.process_image("page.png")

print(result.full_text)
for line in result.lines:
    print(line.reading_order, line.box.as_tuple(), line.text)
```

上記を `ocr.py` として保存した場合：

```bash
uv run python ocr.py
```

### 複数ページを並列処理する（`ParallelNextGenPipeline`）

書籍スキャンなど多数のページをまとめて処理する場合は、4 段パイプライン並列版を使用します。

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

### 主な戻り値（`PageResult`）

- `result.full_text`: 読み順（Recursive XY-Cut）で並べた本文テキスト（改行区切り）
- `result.lines`: `TextLine` のリスト（`text`, `box`, `confidence`, `is_vertical`, `reading_order`）
- `result.detail`: `NextGenPageDetail`（本文行に加え、`headers`, `footers`, `figures`, `ads`, `blocks` を保持）

## 環境変数（モデルパスの変更）

モデルの配置先を標準の `models/official_v2/`（`v1` / `ft_v1` の場合は `models/official/`）から変更する場合のみ設定してください。

| 変数名 | 既定値 / 役割 |
|---|---|
| `NDLOCR_DEIM_ONNX` | レイアウト検出モデル（既定: `models/official_v2/deim-s-1024x1024-261124.onnx`、`v1`/`ft_v1` 時: `models/official/deim-s-1024x1024.onnx`）のパス |
| `NDLOCR_CHARSET` | 文字表（既定: `models/official_v2/NDLmoji.yaml`、`v1`/`ft_v1` 時: `models/official/NDLmoji.yaml`）のパス |
| `NDLOCR_PARSEQ_DIR` | 文字認識用 PARSeq ONNX 3 モデルを格納したディレクトリ |
| `NDLOCR_PARSEQ_PROFILE` | `official` / `v2`（既定: NDLOCR-Lite `2.0.0`）、`v1`（`1.4.0`）、`ft_v1`（`models/parseq_ft_v1/` ＋ `1.4.0` ベースを強制使用） |

## 処理フローと技術補足

1. **画像読み込み**: PyTurboJPEG（JPEG 時・導入済みの場合）または Pillow で RGB 配列へ展開
2. **レイアウト・行検出（GPU）**: DEIMv2 により本文行・タイトル・柱・ノンブル・図版などを検出
3. **切り出しと読み順解決（CPU）**: NumPy ベースの Recursive XY-Cut で読み順を決定し、OpenCV（`cv2`）で回転・リサイズを実行
4. **文字認識（GPU）**: 予測文字数に応じて 3 種の PARSeq ONNX（30 / 50 / 100 文字枠）をカスケード実行

<details>
<summary>実装上の補足（NDLOCR-Lite v2.0.0 / v1.4.0 対応・CUDA ライブラリパス）</summary>

- **NDLOCR-Lite `2.0.0`（ver.2）の扱い**: 既定プロファイル（`official` / `v2`）は `2.0.0` のレイアウト検出（DEIMv2）・文字認識（PARSeq 3 段）・文字表（`NDLmoji.yaml`）のオリジナル組み合わせで動作します（表構造推定・テキストデイジー・異体字包摂等の v2 追加機能は未実装）。
- **`ft_v1`（小説向け微調整モデル）と `1.4.0` の強制**: `ft_v1` は `1.4.0` の重みをベースに調整しているため `2.0.0` とは互換性がなく動作しません。`--profile ft_v1` 指定時は環境変数 `NDLOCR_DEIM_ONNX` で v2 モデルが指定されていても拒否し、`1.4.0` ベースモデルを強制使用します。
- **CUDA 共有ライブラリが見つからないエラーが出る場合**: 既定では `onnxruntime-gpu[cuda,cudnn]` と起動時の `onnxruntime.preload_dlls()` により自動でロードされます。環境依存で認識されない場合のみ、`LD_LIBRARY_PATH` に `.venv/lib/python3.14/site-packages/nvidia/*/lib` を追加してください。

</details>

## ライセンスとクレジット

- **ソースコード**: [MIT License](LICENSE)
- **公式学習済みモデル・文字表（`NDLmoji.yaml`）**: 国立国会図書館（[`ndl-lab/ndlocr-lite`](https://github.com/ndl-lab/ndlocr-lite) `2.0.0` / `1.4.0`）による [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)（本リポジトリには同梱していません）
- **微調整済み PARSeq モデル（`ft_v1`）**: 上記の国立国会図書館 NDLOCR-Lite `1.4.0` 学習済みモデルを基に、現代日本語の小説・ライトノベル（小書き仮名・記号・会話文など）向けにファインチューニング（改変）した派生モデルであり、同じく [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja) で配布しています（学習に使用した元書籍データ等は一切含みません）。モデルを再配布する場合は著作権表示・ライセンス・改変の有無・配布元 URL を明記してください。

### 参照

- [ndl-lab/ndlocr-lite](https://github.com/ndl-lab/ndlocr-lite)（国立国会図書館）
- DEIMv2: Shihua Huang, Yongjie Hou, Longfei Liu, Xuanlong Yu, Xi Shen. arXiv:2509.20787
- PARSeq: Darwin Bautista, Rowel Atienza. arXiv:2207.06966
