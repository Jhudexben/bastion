#!/usr/bin/env bash
# Plays every network from the latest training run against the current network.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GAMES=${GAMES:-160}
TC=${TC:-10+0.1}
cd "$ROOT"
python3 -m pip -q install chess 2>&1 | tail -1
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }

rm -rf /tmp/res && git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/res || { echo "cannot read results branch"; exit 1; }
RUN=${RUN:-$(ls -d /tmp/res/train-*/nets 2>/dev/null | sort | tail -1)}
[ -d "$RUN" ] || { echo "no trained networks found on the results branch"; exit 1; }
echo "testing networks from $RUN"

mkdir -p /tmp/nt
cp bastion /tmp/nt/base; cp nets/bastion-n2.nnue /tmp/nt/base.nnue
for NET in "$RUN"/*.nnue; do
    NAME=$(basename "$NET" .nnue)
    cp bastion "/tmp/nt/$NAME"; cp "$NET" "/tmp/nt/$NAME.nnue"
    echo "=== $NAME"
    echo -e "uci\nquit" | "/tmp/nt/$NAME" | grep -m1 "network loaded" || { echo "network did not load"; continue; }
    python3 tools/match.py --a "/tmp/nt/$NAME" --b /tmp/nt/base --games "$GAMES" --tc "$TC" --concurrency "$(nproc)" \
        | tee "$OUT/match_$NAME.txt"
done

{
    echo "# Network test $STAMP (each against the current network, $GAMES games at $TC)"
    echo
    echo "| Network | Result | Elo difference |"
    echo "|---|---|---|"
    for F in "$OUT"/match_*.txt; do
        N=$(basename "$F" .txt); N=${N#match_}
        echo "| $N | $(grep -m1 'score' "$F" | sed 's/^A vs B: //') | $(grep -m1 'Elo difference' "$F" | sed 's/^Elo difference: //') |"
    done
} | tee "$OUT/summary.md"
