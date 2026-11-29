#!/usr/bin/env bash
# Learning from the bot's own Lichess games. Finds the positions where Bastion's judgement went
# wrong (its evaluation fell soon after, or the game was lost), plays short self-play games from
# them (two random moves first, so each start gives many different games), then relabels those
# positions with a ten-times deeper search. Output: deep-crit-*.bin and the control orig-crit-*.bin.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
GEN_HOURS=${GEN_HOURS:-3}; LABEL_HOURS=${LABEL_HOURS:-7.5}; NODES=${NODES:-30000}; NET=${NET:-}
python3 -m pip -q install chess 2>&1 | tail -1
if [ -n "$NET" ]; then make NET="$NET" -j"$(nproc)"; else make -j"$(nproc)"; fi || { echo "BUILD FAILED"; exit 1; }
rm -rf /tmp/res && git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/res || { echo "cannot read results"; exit 1; }
find /tmp/res -path '*lichess-*/pgn/*games.pgn' -print0 | xargs -0 cat > /tmp/games.pgn
python3 tools/critical_fens.py /tmp/games.pgn /tmp/crit.txt | tee "$OUT/critical.txt"
cp /tmp/crit.txt "$OUT/critical_fens.txt"
DATA=/kaggle/working/data; mkdir -p "$DATA"
STAMP=$(date +%Y%m%d-%H%M%S); CORES=$(nproc)
secs() { python3 -c "print(int(float('$1') * 3600))"; }
echo "phase 1: $GEN_HOURS h of self-play from the critical positions"
PIDS=()
for i in $(seq 0 $((CORES - 1))); do
    timeout "$(secs "$GEN_HOURS")s" ./bastion datagen 100000000 3000 $((RANDOM * 100 + i)) "/tmp/crit-$STAMP-$i.bin" /tmp/crit.txt > "$OUT/gen$i.log" 2>&1 &
    PIDS+=($!)
done
wait "${PIDS[@]}"
echo "positions: $(( $(cat /tmp/crit-$STAMP-*.bin | wc -c) / 28 ))"
bash kaggle/push.sh "$OUT" "Progress: learn_games $STAMP, positions ready" > /dev/null
echo "phase 2: relabel at $NODES nodes for $LABEL_HOURS h"
PIDS=()
for i in $(seq 0 $((CORES - 1))); do
    timeout "$(secs "$LABEL_HOURS")s" ./bastion relabel "/tmp/crit-$STAMP-$i.bin" "$DATA/deep-crit-$STAMP-$i.bin" "$NODES" 0 0 0 > "$OUT/relabel$i.log" 2>&1 &
    PIDS+=($!)
done
wait "${PIDS[@]}"
POS=$(( $(cat "$DATA"/deep-crit-"$STAMP"-*.bin | wc -c) / 28 ))
{
    echo "# Learn from games $STAMP"
    cat "$OUT/critical.txt" | sed 's/^/- /'
    echo "- $POS positions relabelled at $NODES nodes (net $(basename "${NET:-default}"))"
    for i in $(seq 0 $((CORES - 1))); do tail -n 1 "$OUT/relabel$i.log" | sed 's/^/- /'; done
} | tee "$OUT/summary.md"
