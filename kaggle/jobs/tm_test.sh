#!/usr/bin/env bash
# SPRT: candidate time allocation (-DTM_NEW) against the current one, at a blitz-like control.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HOURS=${HOURS:-10}
TC=${TC:-60+0.6}
cd "$ROOT"
python3 -m pip -q install chess 2>&1 | tail -1
SRC="src/main.cpp src/bitboard.cpp src/position.cpp src/eval.cpp src/search.cpp src/nnue.cpp src/tune.cpp"
FLAGS="-O3 -std=c++17 -march=native -DNDEBUG -DEXP -pthread"
mkdir -p /tmp/tm
g++ $FLAGS $SRC -o /tmp/tm/old || { echo "BUILD FAILED (old)"; exit 1; }
g++ $FLAGS -DTM_NEW $SRC -o /tmp/tm/new || { echo "BUILD FAILED (new)"; exit 1; }
make -s; cp bastion.nnue /tmp/tm/old.nnue; cp bastion.nnue /tmp/tm/new.nnue
python3 tools/match.py --a /tmp/tm/new --b /tmp/tm/old --games 4000 --tc "$TC" --concurrency "$(nproc)" \
    --sprt --elo0 0 --elo1 10 --state "$OUT/state.json" --max-seconds $((HOURS * 3600)) | tee "$OUT/summary.md"
