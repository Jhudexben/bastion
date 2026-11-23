#!/usr/bin/env bash
# Job 0: record the machine, build Bastion, and measure it against anchor engines.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CORES=$(nproc)
GAMES=${GAMES:-200}
TC=${TC:-10+0.1}
WORK=${WORK:-/tmp/anchors}
mkdir -p "$WORK"

{
    echo "date: $(date -u)"
    echo "cores: $CORES"
    lscpu | grep -E "Model name" || true
    grep -o -m1 -E "avx512f|avx2|bmi2" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
    free -g | head -2
    nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "gpu: none"
    g++ --version | head -1
    python3 --version
    df -h /kaggle/working 2>/dev/null | tail -1 || true
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"

cd "$ROOT"
make -j"$CORES" || { echo "BUILD FAILED"; exit 1; }
./bastion bench | tee "$OUT/bench.txt"
echo -e "position startpos\ngo perft 5\nquit" | ./bastion | tee "$OUT/perft.txt"

# Data generation speed on this machine (one thread)
rm -f /tmp/speed.bin
( time ./bastion datagen 300 3000 7 /tmp/speed.bin ) 2>&1 | tail -5 | tee "$OUT/datagen_speed.txt"

python3 -m pip -q install chess 2>&1 | tail -1

# Anchor engines, built from source
for TAG in sf_8 sf_11; do
    if [ ! -x "$WORK/$TAG/src/stockfish" ]; then
        git clone -q --depth 1 --branch "$TAG" https://github.com/official-stockfish/Stockfish "$WORK/$TAG" \
            && make -C "$WORK/$TAG/src" -j"$CORES" build ARCH=x86-64-modern > "$WORK/$TAG.log" 2>&1 \
            || echo "anchor build failed: $TAG (see $WORK/$TAG.log)"
    fi
done

play() {
    local name=$1 engine=$2; shift 2
    if [ ! -x "$engine" ]; then echo "skipping $name: engine missing" | tee "$OUT/match_$name.txt"; return; fi
    python3 tools/match.py --a ./bastion --b "$engine" --games "$GAMES" --tc "$TC" --concurrency "$CORES" "$@" \
        | tee "$OUT/match_$name.txt"
}
# ONLY_FULL=1: skip the limited anchors (Bastion is now far above them) and spend the
# whole session on the two full-strength Stockfish anchors.
if [ "${ONLY_FULL:-0}" != 1 ]; then
    play sf11_at_2700 "$WORK/sf_11/src/stockfish" --b-elo 2700
    play sf11_at_2850 "$WORK/sf_11/src/stockfish" --b-elo 2850
fi
play sf8_full     "$WORK/sf_8/src/stockfish"
play sf11_full    "$WORK/sf_11/src/stockfish"

python3 kaggle/summarise_baseline.py "$OUT" | tee "$OUT/summary.md"
