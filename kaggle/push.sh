#!/usr/bin/env bash
# Pushes a results folder to the "results" branch. Safe to call repeatedly.
# Usage: bash kaggle/push.sh <results-folder> <message>
OUT=${1:?results folder}; MSG=${2:-results}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [ -d /kaggle/working ]; then mkdir -p /kaggle/working/results && cp -r "$OUT" /kaggle/working/results/; fi
[ "${PUSH:-1}" = "1" ] || exit 0
URL=$(git -C "$ROOT" remote get-url origin)
RES=/tmp/bastion-results
rm -rf "$RES"
if ! git clone -q --depth 1 --branch results "$URL" "$RES" 2>/dev/null; then
    mkdir -p "$RES" && git -C "$RES" init -q && git -C "$RES" checkout -q -b results && git -C "$RES" remote add origin "$URL"
fi
rm -rf "$RES/$(basename "$OUT")" && cp -r "$OUT" "$RES/"
git -C "$RES" add -A
git -C "$RES" -c user.name="Bastion Kaggle" -c user.email="kaggle@bastion.local" commit -qm "$MSG" 2>/dev/null
git -C "$RES" push -q origin results && echo "results pushed ($MSG)" || echo "PUSH FAILED: results are in the notebook output"
