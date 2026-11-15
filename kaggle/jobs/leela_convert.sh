#!/usr/bin/env bash
# Converts Leela training data in bulk. Output stays in the notebook's output under data/.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
python3 -m pip -q install chess 2>&1 | tail -1
python3 tools/test_lc0_convert.py || { echo "CONVERTER SELF-TEST FAILED"; exit 1; }
# Collect the lists of files that earlier conversion runs already used.
rm -rf /tmp/res && git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/res 2>/dev/null
cat /tmp/res/leela_convert-*/tars.txt 2>/dev/null > /tmp/used_tars.txt
echo "files already converted by earlier runs: $(wc -l < /tmp/used_tars.txt)"
# Hard stop well inside Kaggle's 12-hour limit, so the output is always saved.
SKIP_FILE=/tmp/used_tars.txt timeout -s TERM -k 5m "$(python3 -c "print(int((float('${HOURS:-10.5}') + 0.6) * 3600))")" python3 kaggle/leela_convert.py "$OUT"
