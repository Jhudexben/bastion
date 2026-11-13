#!/usr/bin/env bash
# Converts Leela training data in bulk. Output stays in the notebook's output under data/.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
python3 -m pip -q install chess 2>&1 | tail -1
python3 tools/test_lc0_convert.py || { echo "CONVERTER SELF-TEST FAILED"; exit 1; }
python3 kaggle/leela_convert.py "$OUT"
