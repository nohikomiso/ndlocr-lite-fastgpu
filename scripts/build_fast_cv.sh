#!/usr/bin/env bash
# Build the thin OpenCV wrapper used on CPython 3.14 free-threaded.
# Does not compile OpenCV itself. Does not run apt.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/src/native/fast_cv.cpp"
OUT="$ROOT/build/libfast_cv.so"

print_help() {
  cat <<'EOF'
コンパイラか OpenCV の開発用パッケージがありません。Ubuntu 24.04 では次を実行してから、このスクリプトを再実行してください。

  sudo apt install build-essential pkg-config libopencv-dev libturbojpeg libturbojpeg0-dev

最小構成（core/imgproc のみ）の場合は libopencv-dev の代わりに以下でもビルドできます:
  sudo apt install build-essential libopencv-core-dev libopencv-imgproc-dev

libturbojpeg は画像デコードを速くするための任意パッケージです。無くても Pillow に落ちます。
Python 3.14 と NVIDIA ドライバは、この apt 行には含まれません。
EOF
}

if ! command -v g++ >/dev/null 2>&1; then
  print_help
  exit 1
fi

mkdir -p "$ROOT/build"

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists opencv4; then
  # shellcheck disable=SC2046
  g++ -shared -fPIC -O2 -o "$OUT" "$SRC" $(pkg-config --cflags --libs opencv4)
  echo "作成: $OUT"
  exit 0
fi

if [[ -f /usr/include/opencv4/opencv2/core.hpp && -f /usr/include/opencv4/opencv2/imgproc.hpp ]]; then
  if g++ -shared -fPIC -O2 -I/usr/include/opencv4 -o "$OUT" "$SRC" -lopencv_core -lopencv_imgproc; then
    echo "作成: $OUT"
    exit 0
  fi
fi

print_help
exit 1
