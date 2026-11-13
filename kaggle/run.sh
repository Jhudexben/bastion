#!/usr/bin/env bash
# Runs one Kaggle job and pushes its results to the "results" branch.
# Usage: bash kaggle/run.sh <job>     (job = a script name in kaggle/jobs, without .sh)
set -uo pipefail
JOB=${1:?job name}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAMP=$(date -u +%Y%m%d-%H%M)
OUT="$ROOT/results/$JOB-$STAMP"
mkdir -p "$OUT"

cd "$ROOT"
bash "kaggle/jobs/$JOB.sh" "$OUT" 2>&1 | tee "$OUT/log.txt"
STATUS=${PIPESTATUS[0]}
echo "job exit status: $STATUS" >> "$OUT/log.txt"

# Keep a copy in the notebook output in case the push fails
if [ -d /kaggle/working ]; then mkdir -p /kaggle/working/results && cp -r "$OUT" /kaggle/working/results/; fi

if [ "${PUSH:-1}" = "1" ]; then
    URL=$(git -C "$ROOT" remote get-url origin)
    RES=/tmp/bastion-results
    rm -rf "$RES"
    if ! git clone -q --depth 1 --branch results "$URL" "$RES" 2>/dev/null; then
        mkdir -p "$RES" && git -C "$RES" init -q && git -C "$RES" checkout -q -b results && git -C "$RES" remote add origin "$URL"
    fi
    cp -r "$OUT" "$RES/"
    git -C "$RES" add -A
    git -C "$RES" -c user.name="Bastion Kaggle" -c user.email="kaggle@bastion.local" commit -qm "Results: $JOB $STAMP"
    git -C "$RES" push -q origin results && echo "results pushed to branch 'results'" || echo "PUSH FAILED: download results from the notebook output instead"
fi
exit "$STATUS"
