#!/usr/bin/env bash
# Threat-input feature groups compared by validation loss: the same Leela data, the same number of
# positions, the same validation set, one network per group set (see src/threats.h).
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
VARIANTS=${VARIANTS:-none A AB AC AD AE ABCDE}
POS_M=${POS_M:-600}
HIDDEN=${HIDDEN:-512}; IN_BUCKETS=${IN_BUCKETS:-8}
IN=${IN:-/kaggle/input}
TOTAL_M=$(find "$IN" -name 'leela-*.bin' -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s/28/1e6}')
[ "${TOTAL_M:-0}" -gt 0 ] || { echo "NO DATA: attach the Leela conversion notebooks"; exit 1; }
PASSES=$(python3 -c "print(round($POS_M / $TOTAL_M, 4))")
echo "data: ${TOTAL_M}M positions; each network sees ${POS_M}M (passes $PASSES)"
g++ -O3 -march=native -std=c++17 -shared -fPIC -DNDEBUG src/threats.cpp src/bitboard.cpp -o /tmp/libthreats.so || exit 1
mkdir -p /kaggle/working/ckpt
for V in $VARIANTS; do
    echo "=== $V"
    T=""; [ "$V" != none ] && T="--threats $V"
    python3 tools/train_gpu.py --data "$IN/**/leela-*.bin" --hidden "$HIDDEN" --in-buckets "$IN_BUCKETS" --buckets 8 \
        --passes "$PASSES" $T --ckpt "/kaggle/working/ckpt/threat-$V.pt" --out "/tmp/threat-$V.nnue" 2>&1 \
        | tee "$OUT/run-$V.log" | grep -E "threat inputs|finished|seen|Error"
    bash kaggle/push.sh "$OUT" "Progress: threat_test, $V done" > /dev/null
done
{
    echo "# Threat inputs: validation loss after ${POS_M}M positions (hidden $HIDDEN, input buckets $IN_BUCKETS)"
    echo
    echo "| Features | Validation loss | Speed | Minutes |"
    echo "|---|---|---|---|"
    for V in $VARIANTS; do
        L=$(grep "finished:" "$OUT/run-$V.log" | tail -1)
        SP=$(grep -oE "[0-9]+k/s" "$OUT/run-$V.log" | tail -1)
        echo "| $V | $(echo "$L" | grep -oE 'val [0-9.]+' | cut -d' ' -f2) | ${SP:-?} | $(echo "$L" | grep -oE '[0-9]+ min' | cut -d' ' -f1) |"
    done
} | tee "$OUT/summary.md"
