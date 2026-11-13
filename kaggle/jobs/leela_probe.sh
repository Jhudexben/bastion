#!/usr/bin/env bash
# Downloads a small sample of Leela training data, converts it, and reports
# whether the conversion is correct and how fast it runs. About 15 minutes.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
python3 -m pip -q install chess 2>&1 | tail -1
python3 tools/test_lc0_convert.py || { echo "CONVERTER SELF-TEST FAILED"; exit 1; }
python3 kaggle/leela_probe.py "$OUT"
