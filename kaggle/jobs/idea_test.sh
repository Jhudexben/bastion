#!/usr/bin/env bash
# Tests each candidate against the current engine, one at a time, and writes one table.
# Candidates: S2 S5 D6 D7 (own ideas, each alone), ALL (the four together),
#             TM (new time management), SCALE160 (network output scale 160 in place of 250),
#             TT (two-way hash buckets with ageing), TE (hash score as evaluation), RZ (razoring),
#             PC (ProbCut), HP (history pruning), ALLX (those five together),
#             SMP2 / SMP3 (Lazy SMP: 2 or 3 threads against 1 thread, same clock).
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TESTS=${TESTS:-"SCALE160 TM S2 S5 D6 D7 ALL"}
HOURS=${HOURS:-10.5}
TC=${TC:-10+0.1}
cd "$ROOT"
python3 -m pip -q install chess 2>&1 | tail -1
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
SRC="src/main.cpp src/bitboard.cpp src/position.cpp src/eval.cpp src/search.cpp src/nnue.cpp src/tune.cpp"
FLAGS="-O3 -std=c++17 -march=native -DNDEBUG -DEXP -DTM_NEW -pthread"
W=/tmp/it; mkdir -p "$W"
cp bastion "$W/base"; cp bastion.nnue "$W/base.nnue"
N=$(echo $TESTS | wc -w)
EACH=$(python3 -c "print(int($HOURS * 3600 / $N))")
echo "tests: $TESTS; $EACH seconds each at $TC"

for T in $TESTS; do
    AOPT=""; CONC=$(nproc)
    case $T in
        SMP2) cp bastion "$W/$T"; cp bastion.nnue "$W/$T.nnue"; AOPT="Threads=2"; CONC=$(( $(nproc) / 3 )) ;;
        SMP3) cp bastion "$W/$T"; cp bastion.nnue "$W/$T.nnue"; AOPT="Threads=3"; CONC=$(( $(nproc) / 4 )) ;;
        TT2) g++ $FLAGS -DIDEA_TT2 $SRC -o "$W/$T" && cp bastion.nnue "$W/$T.nnue" ;;
        TE2) g++ $FLAGS -DIDEA_TE2 $SRC -o "$W/$T" && cp bastion.nnue "$W/$T.nnue" ;;
        ALLX) g++ $FLAGS -DTM_NEW -DIDEA_TT -DIDEA_TE -DIDEA_RZ -DIDEA_PC -DIDEA_HP $SRC -o "$W/$T" && cp bastion.nnue "$W/$T.nnue" ;;
        SCALE160) cp bastion "$W/$T"; cp nets/bastion-n3-s160.nnue "$W/$T.nnue" ;;
        TM)  g++ $FLAGS -DTM_NEW $SRC -o "$W/$T" && cp bastion.nnue "$W/$T.nnue" ;;
        ALL) g++ $FLAGS -DIDEA_S2 -DIDEA_S5 -DIDEA_D6 -DIDEA_D7 $SRC -o "$W/$T" && cp bastion.nnue "$W/$T.nnue" ;;
        *)   g++ $FLAGS -DIDEA_$T $SRC -o "$W/$T" && cp bastion.nnue "$W/$T.nnue" ;;
    esac
    [ -x "$W/$T" ] || { echo "build failed: $T"; continue; }
    echo "=== $T"
    python3 tools/match.py --a "$W/$T" --b "$W/base" --games 5000 --tc "$TC" --concurrency "$(( CONC < 1 ? 1 : CONC ))" --a-options "$AOPT" \
        --sprt --elo0 0 --elo1 10 --state "$OUT/state_$T.json" --max-seconds "$EACH" | tee "$OUT/match_$T.txt"
    bash kaggle/push.sh "$OUT" "Progress: idea_test $STAMP, $T done" > /dev/null
done

{
    echo "# Idea test $STAMP (each candidate against the current engine at $TC)"
    echo
    echo "| Candidate | Result | Elo difference | Verdict |"
    echo "|---|---|---|---|"
    for T in $TESTS; do
        F="$OUT/match_$T.txt"; [ -f "$F" ] || continue
        echo "| $T | $(grep 'score' "$F" | tail -1 | sed 's/^A vs B: //') | $(grep 'Elo difference' "$F" | tail -1 | sed 's/^Elo difference: //') | $(grep 'SPRT verdict' "$F" | tail -1 | sed 's/^SPRT verdict: //') |"
    done
} | tee "$OUT/summary.md"
