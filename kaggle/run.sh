#!/usr/bin/env bash
# Runs one Kaggle job and pushes its results to the "results" branch.
# Usage: bash kaggle/run.sh <job>     (job = a script name in kaggle/jobs, without .sh)
set -uo pipefail
JOB=${1:?job name}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAMP=$(date -u +%Y%m%d-%H%M%S)
export OUT="$ROOT/results/$JOB-$STAMP" STAMP
mkdir -p "$OUT"
cd "$ROOT"
bash "kaggle/jobs/$JOB.sh" "$OUT" 2>&1 | tee "$OUT/log.txt"
STATUS=${PIPESTATUS[0]}
echo "job exit status: $STATUS" >> "$OUT/log.txt"
bash kaggle/push.sh "$OUT" "Results: $JOB $STAMP (final)"
PUSH_STATUS=$?
if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
exit "$PUSH_STATUS"
