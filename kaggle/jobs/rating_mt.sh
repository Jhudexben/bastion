#!/usr/bin/env bash
# Bastion with THREADS threads against full-strength Stockfish 8 and 11 with the same number of threads.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
CORES=$(nproc); T=${THREADS:-2}; GAMES=${GAMES:-400}; TC=${TC:-10+0.1}; WORK=/tmp/anchors
python3 -m pip -q install chess 2>&1 | tail -1
python3 tools/threat_apply.py match || exit 1
make -j"$CORES" || { echo "BUILD FAILED"; exit 1; }
for TAG in sf_8 sf_11; do
    git clone -q --depth 1 --branch "$TAG" https://github.com/official-stockfish/Stockfish "$WORK/$TAG" \
        && make -C "$WORK/$TAG/src" -j"$CORES" build ARCH=x86-64-modern > "$WORK/$TAG.log" 2>&1 \
        || echo "anchor build failed: $TAG"
done
CONC=$(( CORES / T )); [ "$CONC" -lt 1 ] && CONC=1
echo "threads $T each side, $CONC games at a time, $GAMES games per anchor at $TC"
python3 tools/match.py --a ./bastion --b "$WORK/sf_8/src/stockfish" --games "$GAMES" --tc "$TC" \
    --concurrency "$CONC" --a-options "Threads=$T" --b-options "Threads=$T" | tee "$OUT/match_sf8_full.txt"
python3 tools/match.py --a ./bastion --b "$WORK/sf_11/src/stockfish" --games "$GAMES" --tc "$TC" \
    --concurrency "$CONC" --a-options "Threads=$T" --b-options "Threads=$T" | tee "$OUT/match_sf11_full.txt"
python3 kaggle/summarise_baseline.py "$OUT" | tee "$OUT/summary.md"
