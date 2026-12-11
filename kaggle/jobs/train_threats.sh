#!/usr/bin/env bash
# The normal training job with threat inputs switched on (set THREATS, for example ACDE).
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
python3 tools/threat_apply.py trainer jobs || exit 1
bash kaggle/jobs/train.sh "$OUT"
