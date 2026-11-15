#!/usr/bin/env bash
# Tunes the search constants (SPSA), then checks the tuned values against the defaults.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TUNE_HOURS=${TUNE_HOURS:-8}
CHECK_HOURS=${CHECK_HOURS:-2.3}
TC=${TC:-5+0.05}
cd "$ROOT"
python3 -m pip -q install chess 2>&1 | tail -1
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
./bastion bench | tail -1

# Start from an earlier tuning state if one was given (URL-free: a file committed in the repository).
[ -n "${START_STATE:-}" ] && [ -f "$START_STATE" ] && cp "$START_STATE" "$OUT/tune.json"

END=$(( $(date +%s) + $(python3 -c "print(int($TUNE_HOURS * 3600))") ))
while [ "$(date +%s)" -lt "$END" ]; do
    LEFT=$(( END - $(date +%s) )); CHUNK=$(( LEFT < 3600 ? LEFT : 3600 ))
    python3 tools/spsa.py --engine ./bastion --state "$OUT/tune.json" --tc "$TC" \
        --concurrency "$(nproc)" --max-seconds "$CHUNK" ${ONLY:+--only "$ONLY"} > "$OUT/tune_table.md"
    tail -3 "$OUT/tune_table.md" | head -1
    bash kaggle/push.sh "$OUT" "Progress: tune $STAMP, $(grep -m1 'rounds so far' "$OUT/tune_table.md")" > /dev/null
done

OPTS=$(grep '^options: ' "$OUT/tune_table.md" | sed 's/^options: //')
echo "tuned values: $OPTS"
python3 tools/match.py --a ./bastion --a-options "$OPTS" --b ./bastion --games 5000 --tc 10+0.1 \
    --concurrency "$(nproc)" --sprt --elo0 0 --elo1 10 --state "$OUT/check.json" \
    --max-seconds "$(python3 -c "print(int($CHECK_HOURS * 3600))")" | tee "$OUT/check.txt"

{
    echo "# Tuning $STAMP"
    echo
    grep -v '^options: ' "$OUT/tune_table.md"
    echo
    echo "Tuned values against the defaults (10+0.1):"
    echo
    sed 's/^/    /' "$OUT/check.txt" | tail -4
    echo
    echo "    options: $OPTS"
} | tee "$OUT/summary.md"
