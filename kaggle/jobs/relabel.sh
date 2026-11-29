#!/usr/bin/env bash
# Relabels Bastion's own self-play positions with a deeper search (NODES per position, default
# 30000, ten times the self-play setting). Writes deep-*.bin (new labels) and orig-*.bin (the
# same positions with their original labels, for a control network). Pure: no outside engine.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
NODES=${NODES:-30000}
HOURS=${HOURS:-11}
MIN_GAP=${MIN_GAP:-0}
NET=${NET:-}
[ -n "$NET" ] && make NET="$NET" -j"$(nproc)" || make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
DATA=/kaggle/working/data; mkdir -p "$DATA"
STAMP=$(date +%Y%m%d-%H%M%S)
mapfile -t FILES < <(find /kaggle/input -name 'self-*.bin' | sort)
[ "${#FILES[@]}" = 0 ] && { echo "NO DATA: attach self-play notebooks"; exit 1; }
CORES=$(nproc)
echo "relabel: ${#FILES[@]} input files, $CORES processes, $NODES nodes, $HOURS hours, net $(ls -la bastion.nnue)"
SECS=$(python3 -c "print(int(float('$HOURS')*3600))")
PIDS=()
for i in $(seq 0 $((CORES - 1))); do
    F=${FILES[$(( i % ${#FILES[@]} ))]}
    # Different processes on the same file start at different places
    START=$(( (i / ${#FILES[@]}) * 5000000 ))
    timeout "${SECS}s" ./bastion relabel "$F" "$DATA/deep-$STAMP-$i.bin" "$NODES" "$MIN_GAP" "$START" 0 > "$OUT/relabel$i.log" 2>&1 &
    PIDS+=($!)
done
# Wait on the process ids (a pgrep check could run before the processes had started).
alive() { for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while alive; do
    for _ in $(seq 180); do alive || break; sleep 10; done
    POS=$(( $(cat "$DATA"/deep-"$STAMP"-*.bin 2>/dev/null | wc -c) / 28 ))
    echo "progress: $POS positions relabelled"
    echo "$POS" > "$OUT/progress.txt"; bash kaggle/push.sh "$OUT" "Progress: relabel $STAMP, $POS positions"
done
POS=$(( $(cat "$DATA"/deep-"$STAMP"-*.bin | wc -c) / 28 ))
{
    echo "# Relabel $STAMP"
    echo "- $POS positions relabelled at $NODES nodes (min gap $MIN_GAP)"
    for i in $(seq 0 $((CORES - 1))); do tail -n 1 "$OUT/relabel$i.log" | sed 's/^/- /'; done
} | tee "$OUT/summary.md"
