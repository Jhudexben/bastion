#!/usr/bin/env bash
# The normal network test, run with the threat-capable engine on both sides.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
python3 tools/threat_apply.py || exit 1
bash kaggle/jobs/net_test.sh "$OUT"
