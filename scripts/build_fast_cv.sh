#!/usr/bin/env bash
# Build the thin OpenCV wrapper used on CPython 3.14 free-threaded.
# Does not compile OpenCV itself. Does not run apt.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/src/native/fast_cv.cpp"
OUT="$ROOT/build/libfast_cv.so"

missing=0
if ! command -v g++ >/dev/null 2>&1; then
  missing=1
fi
if ! command -v pkg-config >/dev/null 2>&1 || ! pkg-config --exists opencv4; then
  missing=1
fi

if [[ "$missing" -ne 0 ]]; then
  cat <<'EOF'
コンパイラか OpenCV の開発用パッケージがありません。Ubuntu 24.04 では次を実行してから、このスクリプトを再実行してください。

  sudo apt install build-essential pkg-config libopencv-dev libturbojpeg libturbojpeg0-dev

libturbojpeg は画像デコードを速くするための任意パッケージです。無くても Pillow に落ちます。
Python 3.14 と NVIDIA ドライバは、この apt 行には含まれません。
EOF
  exit 1
fi

mkdir -p "$ROOT/build"
g++ -shared -fPIC -O2 -o "$OUT" "$SRC" $(pkg-config --cflags --libs opencv4)
echo "作成: $OUT"
