#!/usr/bin/env bash
# Pushes a results folder to the "results" branch. Safe to call repeatedly.
# Usage: bash kaggle/push.sh <results-folder> <message>
OUT=${1:?results folder}; MSG=${2:-results}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [ -d /kaggle/working ]; then mkdir -p /kaggle/working/results && cp -r "$OUT" /kaggle/working/results/; fi
[ "${PUSH:-1}" = "1" ] || exit 0
URL=$(git -C "$ROOT" remote get-url origin)
RES=/tmp/bastion-results
# Several runs push to the same branch, so a push can lose the race. Try up to five times,
# each time starting from the newest state of the branch.
for TRY in 1 2 3 4 5; do
    rm -rf "$RES"
    if ! git clone -q --depth 1 --branch results "$URL" "$RES" 2>/dev/null; then
        mkdir -p "$RES" && git -C "$RES" init -q && git -C "$RES" checkout -q -b results && git -C "$RES" remote add origin "$URL"
    fi
    rm -rf "$RES/$(basename "$OUT")" && cp -r "$OUT" "$RES/"
    git -C "$RES" add -A
    git -C "$RES" -c user.name="Bastion Kaggle" -c user.email="kaggle@bastion.local" commit -qm "$MSG" 2>/dev/null
    if git -C "$RES" push -q origin results 2>/dev/null; then echo "results pushed ($MSG)"; exit 0; fi
    sleep $((RANDOM % 20 + 5))
done
echo "PUSH FAILED: results are in the notebook output; check the run's GitHub token and repository Contents write access"
exit 1
