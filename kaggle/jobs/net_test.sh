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
if [ -n "${RUN:-}" ]; then
    [[ "$RUN" != /* ]] && RUN="/tmp/res/$RUN/nets"
else
    RUN=$(ls -d /tmp/res/train[-_]*/nets 2>/dev/null | sort | tail -1)
fi
[ -d "$RUN" ] || { echo "no trained networks found on the results branch"; exit 1; }

echo "testing networks from $RUN"

mkdir -p /tmp/nt
cp bastion /tmp/nt/base; cp bastion.nnue /tmp/nt/base.nnue
# BASE_NET: compare against a network from the training run instead of the current one.
[ -n "${BASE_NET:-}" ] && cp "$RUN/$BASE_NET.nnue" /tmp/nt/base.nnue
PICK=${PICK:-*}
PICK=${PICK%.nnue}
RAN=0
for NET in "$RUN"/$PICK.nnue; do
    [ -f "$NET" ] || { echo "no matching networks: $RUN/$PICK.nnue"; continue; }
    NAME=$(basename "$NET" .nnue)
    cp bastion "/tmp/nt/$NAME"; cp "$NET" "/tmp/nt/$NAME.nnue"
    [ -n "${AOPTS:-}" ] && NAME="$NAME-opts"; [ -n "${AOPTS:-}" ] && cp "/tmp/nt/${NAME%-opts}" "/tmp/nt/$NAME" && cp "$NET" "/tmp/nt/$NAME.nnue"
    echo "=== $NAME"
    # Capture first: with pipefail, grep -m1 closing the pipe early made the first network look broken.
    UCI=$(echo -e "uci\nquit" | "/tmp/nt/$NAME" 2>&1)
    echo "$UCI" | grep -m1 "network loaded" || { echo "network did not load"; continue; }
    RAN=$((RAN + 1))
    # SPRT=1: play until the test decides whether the network is better (bounds 0 and 10 Elo).
    EXTRA=""; [ "${SPRT:-0}" = 1 ] && MAX_SECS=$(python3 -c "print(int(float('${HOURS:-10}') * 3600))") && EXTRA="--sprt --elo0 0 --elo1 10 --max-seconds $MAX_SECS"
    python3 tools/match.py --a "/tmp/nt/$NAME" --b /tmp/nt/base --games "$GAMES" --tc "$TC" --concurrency "$(nproc)" $EXTRA ${AOPTS:+--a-options "$AOPTS"} ${BOPTS:+--b-options "$BOPTS"} \
        | tee "$OUT/match_$NAME.txt"
done
[ "$RAN" -gt 0 ] || { echo "NET_TEST FAILED: no networks tested"; exit 1; }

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
