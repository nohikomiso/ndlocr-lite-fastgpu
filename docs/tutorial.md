# チュートリアル

このガイドでは、同梱のサンプル画像（`examples/samples/`）を使って、CLI での即時実行から Python ライブラリとしての組み込み・図版切り出しまでを順を追って体験します。

## 前提（セットアップ完了確認）

[README](../README.md) のセットアップ手順に従って、以下が完了している状態から始めます。

1. `uv sync`
2. `uv run python scripts/fetch_official_models.py`
3. `bash scripts/build_fast_cv.sh`

まず CLI のヘルプが表示できれば準備完了です。

```bash
uv run ndlocr-nextgen --help
```

---

## Step 1: CLI で 1 枚だけ OCR してみる

縦書きのサンプル画像 `examples/samples/sample_vertical.png` を処理し、読み順で並んだ本文を標準出力に表示します。

```bash
uv run ndlocr-nextgen --sourceimg examples/samples/sample_vertical.png
```

出力例：

```text
吾輩は猫である。名前はまだ無い。
どこで生れたかとんと見当がつかぬ。
何でも薄暗いじめじめした所でニャーニャー
泣いていた事だけは記憶している。
...
```

`--output` を指定すると、テキストファイル（`.txt`）とレイアウト情報付き JSON（`.json`）を両方保存します。

```bash
uv run ndlocr-nextgen \
  --sourceimg examples/samples/sample_vertical.png \
  --output /tmp/ndlocr_out
```

生成されるファイル：

- `/tmp/ndlocr_out/sample_vertical.txt`: 本文テキストのみ
- `/tmp/ndlocr_out/sample_vertical.json`: 行ごとの座標・信頼度・縦横判定・柱・ノンブル・図版枠を含む構造化データ

---

## Step 2: フォルダ内の画像を一括高速 OCR する（CLI）

`--sourcedir` を指定すると、4 段パイプライン並列版（`ParallelNextGenPipeline`）でディレクトリ内の画像をまとめて処理します。

```bash
uv run ndlocr-nextgen \
  --sourcedir examples/samples \
  --output /tmp/ndlocr_batch
```

### 主な CLI オプション

| オプション | 既定値 | 説明 |
|---|---:|---|
| `--format` | `both` | `--output` 指定時の保存形式（`txt` / `json` / `both`） |
| `--conf` | `0.25` | レイアウト・行検出の信頼度閾値 |
| `--profile` | `official` | PARSeq モデルプロファイル（`official` / `ft_v1`） |
| `--no-xy-cut` | `false` | Recursive XY-Cut による読み順解決を無効化し、単純座標ソートにする |
| `--no-meta` | `false` | 柱（`headers`）とノンブル（`footers`）の認識をスキップする |
| `--rec-threads` | `4` | 文字認識スレッド数 |
| `--crop-workers` | `4` | `--sourcedir` 時の切り出しスレッド数 |
| `--queue-size` | `8` | パイプライン各段のキュー長 |

※ コマンド名は `ndlocr-nextgen` と `ndlocr-lite-fastgpu` のどちらでも同じ CLI が起動します（`uv run python -m ndlocr_nextgen ...` も可）。

---

## Step 3: Python から 1 ページ処理する

スクリプトから最小構成で呼び出すサンプルが `examples/01_single_page.py` です。

```bash
uv run python examples/01_single_page.py
```

手持ちの画像を指定する場合：

```bash
uv run python examples/01_single_page.py path/to/your_page.png
```

コードのポイント（`NextGenOCRPipeline`）：

- `pipeline.process_image(path)` が `PageResult` を返します。
- `result.full_text` で改行区切りの本文テキスト、`result.lines` で各行の `reading_order`・`box`・`confidence`・`is_vertical`・`text` を参照できます。

---

## Step 4: Python から複数ページを並列処理する

書籍スキャンなど複数ページをまとめて処理するサンプルが `examples/02_batch_parallel.py` です。

```bash
uv run python examples/02_batch_parallel.py
```

`ParallelNextGenPipeline` は「画像読み込み → GPU 行検出 → CPU 切り出し/XY-Cut → GPU 文字認識」を 4 スレッド段で並列化し、Python 3.14t（GIL なし）環境で高いスループットを引き出します。

---

## Step 5: レイアウト構造と図版クロップを活用する

横書き・図版付きサンプル画像から、本文・柱・ノンブルの分離、図版領域の PNG 切り出し、およびページ詳細の JSONL 出力を行うサンプルが `examples/03_layout_and_figures.py` です。

```bash
uv run python examples/03_layout_and_figures.py
```

実行すると以下が出力されます：

- 標準出力: 本文行数、検出された `Headers`（例: `['p.12']`）・`Footers`・`Figures` の数
- `/tmp/ndlocr_tutorial_step3/figures/page_0001_fig0.png`: 検出された図版矩形を切り出した PNG
- `/tmp/ndlocr_tutorial_step3/page_detail.jsonl`: 1 ページ分の詳細レイアウト JSONL

### JSON 出力の主なフィールド

`ndlocr-nextgen --output ...` で出力される JSON には以下のキーが含まれます。

| キー | 内容 |
|---|---|
| `full_text` | 読み順（Recursive XY-Cut）で並べた本文テキスト |
| `lines` | 本文行リスト（`id`, `text`, `bbox`, `confidence`, `class_name`, `is_vertical`, `reading_order`） |
| `headers` | 柱（`block_pillar`）として認識されたテキストと座標 |
| `footers` | ノンブル（`block_folio`）として認識されたテキストと座標 |
| `figures` | 図版（`block_fig`）の座標と信頼度 |
| `ads` | 広告枠（`block_ad`）の座標と信頼度 |
| `blocks` | テキストブロック（`text_block`）の座標と信頼度 |

---

## よくあるトラブルと対処

- **`Official NDLOCR-Lite weights or charset file not found` が出る**:
  `uv run python scripts/fetch_official_models.py` を実行して `models/official/` にモデルを保存してください。
- **`Native OpenCV wrapper not found` が出る**:
  `bash scripts/build_fast_cv.sh` を実行して `build/libfast_cv.so` をビルドしてください。
- **`libcudnn.so` が見つからない等、GPU でエラーになる**:
  通常は `onnxruntime.preload_dlls()` により自動解決されますが、環境依存で失敗する場合は `LD_LIBRARY_PATH` に `.venv/lib/python3.14t/site-packages/nvidia/*/lib` を追加してください。
