#!/usr/bin/env bash
# DAgger for the main lineage: positions from Bastion's OWN games (main network), judged by a
# stronger expert (Stockfish 17.1). Writes sfall-*.bin (every labelled position) and sfhard-*.bin
# (only those where Bastion's static evaluation and the expert disagree), for fine-tuning.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
GEN_HOURS=${GEN_HOURS:-1.5}; LABEL_HOURS=${LABEL_HOURS:-9.3}; SF_NODES=${SF_NODES:-20000}; GAP=${GAP:-0.12}
python3 -m pip -q install chess 2>&1 | tail -1
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
mkdir -p /tmp/sf && curl -sL -o /tmp/sf/sf.tar https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-ubuntu-x86-64-avx2.tar \
  && tar xf /tmp/sf/sf.tar -C /tmp/sf || { echo "cannot download Stockfish"; exit 1; }
SF=$(find /tmp/sf -type f -name 'stockfish-ubuntu*' | head -1); chmod +x "$SF"
echo "expert: $SF ($(echo -e 'uci\nquit' | "$SF" | head -1))"
DATA=/kaggle/working/data; mkdir -p "$DATA"
STAMP=$(date +%Y%m%d-%H%M%S)
CORES=$(nproc)
echo "phase 1: $GEN_HOURS h of Bastion self-play with the main network ($(ls -la bastion.nnue | awk '{print $5}') bytes), $CORES processes"
for i in $(seq 0 $((CORES - 1))); do
    timeout "$(python3 -c "print(int(float('$GEN_HOURS')*3600))")s" ./bastion datagen 100000000 3000 $((RANDOM * 100 + i)) "/tmp/pos-$STAMP-$i.bin" > "$OUT/gen$i.log" 2>&1 &
done
wait
echo "positions: $(( $(cat /tmp/pos-$STAMP-*.bin | wc -c) / 28 ))"
bash kaggle/push.sh "$OUT" "Progress: dagger $STAMP, positions ready" > /dev/null
echo "phase 2: expert labels at $SF_NODES nodes, gap $GAP"
python3 tools/sf_label.py --bastion ./bastion --expert "$SF" --data "/tmp/pos-$STAMP-*.bin" --out "$DATA" \
    --workers "$CORES" --nodes "$SF_NODES" --gap "$GAP" --tag "$STAMP" \
    --seconds "$(python3 -c "print(int(float('$LABEL_HOURS')*3600))")" 2>&1 | tee "$OUT/label.log" | awk 'NR % 50 == 0'
{
    echo "# DAgger $STAMP"
    echo "- expert Stockfish 17.1 at $SF_NODES nodes, disagreement gap $GAP (expected score)"
    tail -n 2 "$OUT/label.log" | sed 's/^/- /'
    ls -la "$DATA" | awk '/sf/ {print "- " $9 ", " $5 " bytes"}'
} | tee "$OUT/summary.md"
