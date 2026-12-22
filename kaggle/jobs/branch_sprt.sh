#!/usr/bin/env bash
# SPRT test: compares a candidate git branch (BRANCH) against main (or BASE) at TC.
# Optional:
#   RUN + NET               network from results used for candidate (and base unless BASE_NET is set)
#   RUN_PREFIX + NET        newest results run starting with RUN_PREFIX that has NET (use with WAIT_RUN=1)
#   BASE_RUN + BASE_NET     override base network (set BASE_NET=default to use main's bastion-n6.nnue)
#   SMALL_RUN + SMALL_NET   secondary H<=128 net for candidate (and base if SMALL_BASE=1)
#   SMALL_PREFIX + SMALL_NET  newest results run starting with SMALL_PREFIX that has SMALL_NET
#   WAIT_RUN=1 / WAIT_SMALL=1  poll results branch while the network is still being produced
#   AOPTS / BOPTS           UCI options for candidate / base, as Name=Value,Name=Value
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BRANCH=${BRANCH:?BRANCH is required (e.g. feat/corr-nonpawn)}
BASE=${BASE:-main}
GAMES=${GAMES:-5000}
TC=${TC:-10+0.1}
ELO0=${ELO0:-0}
ELO1=${ELO1:-10}
HOURS=${HOURS:-10.5}
WAIT_SMALL=${WAIT_SMALL:-0}
WAIT_MAX_SECS=${WAIT_MAX_SECS:-14400}

cd "$ROOT"
python3 -m pip -q install chess 2>&1 | tail -1

clone_res() {
    [ -d /tmp/res ] && return 0
    git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/res || { echo "cannot read results branch"; exit 1; }
}
fetch_res() {
    git -C /tmp/res fetch -q origin results 2>/dev/null && git -C /tmp/res reset -q --hard origin/results 2>/dev/null || true
}

WAITED=0
if [ -z "${RUN:-}" ] && [ -n "${RUN_PREFIX:-}" ] && [ -n "${NET:-}" ]; then
    clone_res
    FOUND=$(ls -d /tmp/res/${RUN_PREFIX}*/nets/$NET.nnue 2>/dev/null | sort | tail -1)
    if [ -z "$FOUND" ] && [ "${WAIT_RUN:-0}" = "1" ]; then
        echo "waiting for newest ${RUN_PREFIX}*/nets/$NET.nnue on results branch..."
        while [ -z "$FOUND" ] && [ "$WAITED" -lt "$WAIT_MAX_SECS" ]; do
            sleep 120
            WAITED=$((WAITED + 120))
            fetch_res
            FOUND=$(ls -d /tmp/res/${RUN_PREFIX}*/nets/$NET.nnue 2>/dev/null | sort | tail -1)
        done
        echo "waited ${WAITED}s for candidate network"
    fi
    [ -n "$FOUND" ] || { echo "network not found: ${RUN_PREFIX}*/nets/$NET.nnue"; exit 1; }
    RUN=$(basename "$(dirname "$(dirname "$FOUND")")")
fi

CAND_MAKE="NET=nets/bastion-n6.nnue SMALL_NET="
if [ -n "${RUN:-}" ] && [ -n "${NET:-}" ]; then
    clone_res
    [ -f "/tmp/res/$RUN/nets/$NET.nnue" ] || { echo "network not found: $RUN/nets/$NET.nnue"; exit 1; }
    CAND_MAKE="NET=/tmp/res/$RUN/nets/$NET.nnue SMALL_NET="
    echo "candidate network: $RUN/nets/$NET.nnue"
fi

BASE_MAKE="$CAND_MAKE"
if [ "${BASE_NET:-}" = "default" ]; then
    BASE_MAKE="NET=nets/bastion-n6.nnue SMALL_NET="
    echo "base network: repo default"
elif [ -n "${BASE_RUN:-}" ] && [ -n "${BASE_NET:-}" ]; then
    clone_res
    [ -f "/tmp/res/$BASE_RUN/nets/$BASE_NET.nnue" ] || { echo "base network not found: $BASE_RUN/nets/$BASE_NET.nnue"; exit 1; }
    BASE_MAKE="NET=/tmp/res/$BASE_RUN/nets/$BASE_NET.nnue SMALL_NET="
    echo "base network: $BASE_RUN/nets/$BASE_NET.nnue"
fi

SMALL_FILE=""
if [ -z "${SMALL_RUN:-}" ] && [ -n "${SMALL_PREFIX:-}" ] && [ -n "${SMALL_NET:-}" ]; then
    clone_res
    SFOUND=$(ls -d /tmp/res/${SMALL_PREFIX}*/nets/$SMALL_NET.nnue 2>/dev/null | sort | tail -1)
    if [ -z "$SFOUND" ] && [ "$WAIT_SMALL" = "1" ]; then
        echo "waiting for newest ${SMALL_PREFIX}*/nets/$SMALL_NET.nnue on results branch..."
        while [ -z "$SFOUND" ] && [ "$WAITED" -lt "$WAIT_MAX_SECS" ]; do
            sleep 120
            WAITED=$((WAITED + 120))
            fetch_res
            SFOUND=$(ls -d /tmp/res/${SMALL_PREFIX}*/nets/$SMALL_NET.nnue 2>/dev/null | sort | tail -1)
        done
        echo "waited ${WAITED}s for small network"
    fi
    [ -n "$SFOUND" ] || { echo "small network not found: ${SMALL_PREFIX}*/nets/$SMALL_NET.nnue"; exit 1; }
    SMALL_RUN=$(basename "$(dirname "$(dirname "$SFOUND")")")
fi
if [ -n "${SMALL_RUN:-}" ] && [ -n "${SMALL_NET:-}" ]; then
    clone_res
    SMALL_FILE="/tmp/res/$SMALL_RUN/nets/$SMALL_NET.nnue"
    if [ ! -f "$SMALL_FILE" ] && [ "$WAIT_SMALL" = "1" ]; then
        echo "waiting for $SMALL_RUN/nets/$SMALL_NET.nnue on results branch..."
        while [ ! -f "$SMALL_FILE" ] && [ "$WAITED" -lt "$WAIT_MAX_SECS" ]; do
            sleep 120
            WAITED=$((WAITED + 120))
            fetch_res
        done
        echo "waited ${WAITED}s for small network"
    fi
    [ -f "$SMALL_FILE" ] || { echo "small network not found: $SMALL_RUN/nets/$SMALL_NET.nnue"; exit 1; }
    echo "using small network: $SMALL_RUN/nets/$SMALL_NET.nnue"
fi

mkdir -p /tmp/sprt
if [ "$BASE" = "main" ]; then
    make -j"$(nproc)" $BASE_MAKE || { echo "BUILD FAILED (base: $BASE)"; exit 1; }
    cp bastion /tmp/sprt/base; cp bastion.nnue /tmp/sprt/base.nnue
else
    rm -rf /tmp/base && git clone -q --depth 1 --branch "$BASE" "$(git remote get-url origin)" /tmp/base || { echo "cannot clone base branch: $BASE"; exit 1; }
    (cd /tmp/base && make -j"$(nproc)" $BASE_MAKE) || { echo "BUILD FAILED (base: $BASE)"; exit 1; }
    cp /tmp/base/bastion /tmp/sprt/base; cp /tmp/base/bastion.nnue /tmp/sprt/base.nnue
fi
[ -n "$SMALL_FILE" ] && [ "${SMALL_BASE:-0}" = "1" ] && cp "$SMALL_FILE" /tmp/sprt/base.small.nnue

rm -rf /tmp/cand && git clone -q --depth 1 --branch "$BRANCH" "$(git remote get-url origin)" /tmp/cand || { echo "cannot clone branch: $BRANCH"; exit 1; }
(cd /tmp/cand && make -j"$(nproc)" $CAND_MAKE) || { echo "BUILD FAILED (cand: $BRANCH)"; exit 1; }
cp /tmp/cand/bastion /tmp/sprt/cand; cp /tmp/cand/bastion.nnue /tmp/sprt/cand.nnue
[ -n "$SMALL_FILE" ] && cp "$SMALL_FILE" /tmp/sprt/cand.small.nnue

echo "=== Base ($BASE) bench ==="
/tmp/sprt/base bench | tail -1 || { echo "BENCH FAILED (base: $BASE)"; exit 1; }
echo "=== Candidate ($BRANCH) bench ==="
/tmp/sprt/cand bench | tail -1 || { echo "BENCH FAILED (candidate: $BRANCH)"; exit 1; }

MAX_SECS=$(python3 -c "print(max(1800, int(float('$HOURS') * 3600) - $WAITED))")
python3 tools/match.py --a /tmp/sprt/cand --b /tmp/sprt/base --games "$GAMES" --tc "$TC" --concurrency "$(nproc)" \
    --sprt --elo0 "$ELO0" --elo1 "$ELO1" --state "$OUT/state.json" --max-seconds "$MAX_SECS" \
    ${AOPTS:+--a-options "$AOPTS"} ${BOPTS:+--b-options "$BOPTS"} | tee "$OUT/match.txt" \
    || { echo "MATCH FAILED: see match.txt and log.txt"; exit 1; }
grep -q "^SPRT verdict:" "$OUT/match.txt" || { echo "MATCH FAILED: missing SPRT verdict in match.txt"; exit 1; }

{
    echo "# Branch SPRT $STAMP ($BRANCH vs $BASE at $TC)"
    echo
    echo "- Result: $(grep 'score' "$OUT/match.txt" | tail -1 | sed 's/^A vs B: //')"
    echo "- Elo difference: $(grep 'Elo difference' "$OUT/match.txt" | tail -1 | sed 's/^Elo difference: //')"
    echo "- Verdict: $(grep 'SPRT verdict' "$OUT/match.txt" | tail -1 | sed 's/^SPRT verdict: //')"
} | tee "$OUT/summary.md"
