#!/usr/bin/env bash
# Relabels positions with a deeper search:
#   MODE=relabel (default): ./bastion relabel (self-*.bin -> deep-*.bin + orig-*.bin)
#   MODE=harvest: ./bastion harvest (PV-leaf + WDL disagreement filter + hybrid MCTS/alpha-beta blend)
# Optional: RUN + NET (and SMALL_RUN + SMALL_NET) to use a trained network from results.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
MODE=${MODE:-relabel}
NODES=${NODES:-30000}
HARVEST_NODES=${HARVEST_NODES:-8000}
WDL_GAP=${WDL_GAP:-0.35}
HOURS=${HOURS:-11}
MIN_GAP=${MIN_GAP:-0}
PATTERN=${PATTERN:-self-*.bin}
[ "$MODE" = "harvest" ] && [ "${PATTERN:-self-*.bin}" = "self-*.bin" ] && PATTERN="leela-*.bin"

MAKE_NET=""
if [ -n "${RUN:-}" ] && [ -n "${NET:-}" ]; then
    rm -rf /tmp/res && git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/res || { echo "cannot read results branch"; exit 1; }
    [ -f "/tmp/res/$RUN/nets/$NET.nnue" ] || { echo "network not found: $RUN/nets/$NET.nnue"; exit 1; }
    MAKE_NET="NET=/tmp/res/$RUN/nets/$NET.nnue"
fi
make -j"$(nproc)" $MAKE_NET || { echo "BUILD FAILED"; exit 1; }
if [ -n "${SMALL_RUN:-}" ] && [ -n "${SMALL_NET:-}" ]; then
    [ -d /tmp/res ] || git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/res || true
    [ -f "/tmp/res/$SMALL_RUN/nets/$SMALL_NET.nnue" ] && cp "/tmp/res/$SMALL_RUN/nets/$SMALL_NET.nnue" bastion.small.nnue
fi

DATA=/kaggle/working/data; mkdir -p "$DATA"
STAMP=$(date +%Y%m%d-%H%M%S)
mapfile -t FILES < <(find /kaggle/input -name "$PATTERN" | sort)
[ "${#FILES[@]}" = 0 ] && { echo "NO DATA: attach notebooks matching $PATTERN"; exit 1; }
CORES=$(nproc)
echo "$MODE: ${#FILES[@]} input files, $CORES processes, $NODES nodes, $HOURS hours, net $(ls -la bastion.nnue)"
SECS=$(python3 -c "print(int(float('$HOURS')*3600))")
PIDS=()
OUT_PRE=$([ "$MODE" = "harvest" ] && echo "harvest" || echo "deep")
for i in $(seq 0 $((CORES - 1))); do
    F=${FILES[$(( i % ${#FILES[@]} ))]}
    START=$(( (i / ${#FILES[@]}) * 5000000 ))
    if [ "$MODE" = "harvest" ]; then
        timeout "${SECS}s" ./bastion harvest "$F" "$DATA/$OUT_PRE-$STAMP-$i.bin" "$HARVEST_NODES" "$NODES" "$WDL_GAP" "$START" 0 > "$OUT/relabel$i.log" 2>&1 &
    else
        timeout "${SECS}s" ./bastion relabel "$F" "$DATA/$OUT_PRE-$STAMP-$i.bin" "$NODES" "$MIN_GAP" "$START" 0 > "$OUT/relabel$i.log" 2>&1 &
    fi
    PIDS+=($!)
done
alive() { for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while alive; do
    for _ in $(seq 180); do alive || break; sleep 10; done
    POS=$(( $(cat "$DATA"/"$OUT_PRE"-"$STAMP"-*.bin 2>/dev/null | wc -c) / 28 ))
    echo "progress: $POS positions"
    echo "$POS" > "$OUT/progress.txt"; bash kaggle/push.sh "$OUT" "Progress: $MODE $STAMP, $POS positions"
done
POS=$(( $(cat "$DATA"/"$OUT_PRE"-"$STAMP"-*.bin | wc -c) / 28 ))
{
    echo "# $MODE $STAMP"
    echo "- $POS positions written at $NODES nodes (pattern $PATTERN)"
    for i in $(seq 0 $((CORES - 1))); do tail -n 1 "$OUT/relabel$i.log" | sed 's/^/- /'; done
} | tee "$OUT/summary.md"
