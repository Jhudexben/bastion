#!/usr/bin/env bash
# Generates self-play training data on every core for HOURS hours.
# The data files stay in the notebook's output (/kaggle/working/data).
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CORES=$(nproc)
HOURS=${HOURS:-11}
NODES=${NODES:-3000}
SECS=$(python3 -c "print(int(float('$HOURS') * 3600))")
DATA=${DATA:-/kaggle/working/data}
[ -d /kaggle/working ] || DATA=/tmp/bastion-data
mkdir -p "$DATA"
STAMP=${STAMP:-$(date -u +%Y%m%d-%H%M)}
SEED=$(( $(od -An -N4 -tu4 /dev/urandom) % 2000000000 ))   # random, so sessions started together never share games

cd "$ROOT"
make -j"$CORES" || { echo "BUILD FAILED"; exit 1; }
./bastion bench | tail -1
echo "self-play: $CORES processes, $HOURS hours, $NODES nodes per move, network $(ls nets | tail -1)"

for i in $(seq 1 "$CORES"); do
    timeout "${SECS}s" ./bastion datagen 100000000 "$NODES" $((SEED + i)) "$DATA/self-$STAMP-$i.bin" > "$OUT/gen$i.log" 2>&1 &
done

# Progress line every 10 minutes, and a checkpoint push every hour
START=$(date +%s); TICK=0; N=0
while pgrep -f "bastion datagen" > /dev/null; do
    sleep 30
    TICK=$((TICK + 1))
    [ $((TICK % 20)) -eq 0 ] || continue
    N=$((N + 1))
    POS=$(( $(cat "$DATA"/self-"$STAMP"-*.bin 2>/dev/null | wc -c) / 28 ))
    echo "progress: $(( ($(date +%s) - START) / 60 )) min, $POS positions"
    if [ $((N % 6)) -eq 0 ]; then
        echo "positions so far: $POS" > "$OUT/progress.txt"
        bash kaggle/push.sh "$OUT" "Progress: selfplay $STAMP, $POS positions" || true
    fi
done
wait

POS=$(( $(cat "$DATA"/self-"$STAMP"-*.bin | wc -c) / 28 ))
{
    echo "# Self-play run $STAMP"
    echo
    echo "- positions: $POS"
    echo "- hours: $HOURS, cores: $CORES, nodes per move: $NODES"
    echo "- network used: $(basename "${NET:-$(grep -m1 "^NET" Makefile | sed "s/.*= //")}")"
    echo "- files (in the notebook output, folder data/):"
    ls -la "$DATA"/self-"$STAMP"-*.bin | awk '{print "  - " $9 ", " $5 " bytes"}'
} | tee "$OUT/summary.md"
