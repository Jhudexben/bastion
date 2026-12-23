#!/usr/bin/env bash
# Trains the two network lineages on a Kaggle GPU:
#   self  - self-play data only
#   leela - Leela data only
#   mix   - the leela network, then fine-tuned on self-play data
# Data comes from the two data notebooks attached as inputs (/kaggle/input/...).
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HIDDEN=${HIDDEN:-512}
BUCKETS=${BUCKETS:-8}
IN_BUCKETS=${IN_BUCKETS:-1}      # 8 = king buckets
TAG=${TAG:-}                     # added to network names, e.g. -kb1024
SKIP_SELF=${SKIP_SELF:-0}
SELF_HOURS=${SELF_HOURS:-1.5}
LEELA_HOURS=${LEELA_HOURS:-4}
TUNE_HOURS=${TUNE_HOURS:-0.75}
DISTILL_RUN=${DISTILL_RUN:-}     # results run holding the distillation teacher network
DISTILL_NET=${DISTILL_NET:-}     # teacher network name inside that run's nets/
DISTILL_WDL=${DISTILL_WDL:-0}    # weight of game result blended into the teacher target
EG_OVERSAMPLE=${EG_OVERSAMPLE:-1}
PAIRWISE=${PAIRWISE:-0}         # 1 = BST5 pairwise cross terms in the output layer
PA_OPTS=""; [ "$PAIRWISE" = "1" ] && PA_OPTS="--pairwise"
INIT_NET=${INIT_NET:-}           # optional .nnue / .pt initial weights (e.g. nets/bastion-n6.nnue)
INIT_OPTS=""; [ -n "$INIT_NET" ] && INIT_OPTS="--init $INIT_NET"
PASSES=${PASSES:-3}
LR=${LR:-}; LR_OPTS=""; [ -n "$LR" ] && LR_OPTS="--lr $LR"
IN=${IN:-/kaggle/input}
CK=/kaggle/working/ckpt
NETS="$OUT/nets"
mkdir -p "$CK" "$NETS" /kaggle/working/nets
cd "$ROOT"
secs() { python3 -c "print(int(float('$1') * 3600))"; }

nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || { echo "NO GPU: turn on the GPU accelerator for this notebook"; exit 1; }
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }

SELF_N=$(find "$IN" -name 'self-*.bin' 2>/dev/null | wc -l)
LEELA_N=$(find "$IN" -name 'leela-*.bin' 2>/dev/null | wc -l)
echo "self-play files: $SELF_N ($(find "$IN" -name 'self-*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {printf "%.1f", s/28/1e6}') million positions)"
echo "leela files: $LEELA_N ($(find "$IN" -name 'leela-*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {printf "%.1f", s/28/1e6}') million positions)"
DEEP_KINDS=${DEEP_KINDS:-deep orig}     # fine-tune data kinds: deep/orig (relabel job), sfall/sfhard (dagger job)
DEEP_N=0; for K in $DEEP_KINDS; do DEEP_N=$(( DEEP_N + $(find "$IN" -name "$K-*.bin" 2>/dev/null | wc -l) )); done
echo "fine-tune files ($DEEP_KINDS): $DEEP_N"
if [ "$SELF_N" = 0 ] && [ "$LEELA_N" = 0 ] && [ "$DEEP_N" = 0 ]; then echo "NO DATA: attach the data notebooks as inputs"; exit 1; fi
# MIN_LEELA_M / MIN_SELF_M: refuse to train if less data than this (millions of positions) was found.
LEELA_M=$(find "$IN" -name 'leela-*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print int(s/28/1e6)}')
SELF_M=$(find "$IN" -name 'self-*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print int(s/28/1e6)}')
if [ "$LEELA_M" -lt "${MIN_LEELA_M:-0}" ] || [ "$SELF_M" -lt "${MIN_SELF_M:-0}" ]; then
    echo "NOT ENOUGH DATA: found $LEELA_M million Leela and $SELF_M million self-play positions; expected at least ${MIN_LEELA_M:-0} and ${MIN_SELF_M:-0}"
    exit 1
fi

FIRST=$(find "$IN" -name '*-*.bin' -size +1M 2>/dev/null | head -1)
python3 tools/train_gpu.py --selftest ./bastion --data "$FIRST" --hidden "$HIDDEN" --in-buckets "$IN_BUCKETS" $PA_OPTS || { echo "SELF-TEST FAILED: not training"; exit 1; }
bash kaggle/push.sh "$OUT" "Progress: train $STAMP, data found and self-test passed" > /dev/null

DISTILL_OPT=""
if [ -n "$DISTILL_RUN" ] && [ -n "$DISTILL_NET" ]; then
    rm -rf /tmp/dist_res
    git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/dist_res || { echo "cannot read results branch for teacher"; exit 1; }
    TEACHER_FILE="/tmp/dist_res/$DISTILL_RUN/nets/$DISTILL_NET.nnue"
    [ -f "$TEACHER_FILE" ] || { echo "teacher network not found: $DISTILL_RUN/nets/$DISTILL_NET.nnue"; exit 1; }
    cp "$TEACHER_FILE" /kaggle/working/teacher.nnue
    DISTILL_OPT="--distill /kaggle/working/teacher.nnue --distill-wdl $DISTILL_WDL"
    echo "distilling teacher: $DISTILL_RUN/nets/$DISTILL_NET.nnue"
fi
EG_OPT="--eg-oversample $EG_OVERSAMPLE"

variants() {   # name: write the net at output scales suited to plain vs threat nets
    local scales="400 250 160"
    [ -n "${THREATS:-}" ] && scales="110 130 145 160"
    local thr2_opt=""
    [ "${THR2:-0}" = "1" ] && thr2_opt="--thr2"
    for S in $scales; do
        python3 tools/train_gpu.py --data "$FIRST" --init "$CK/$1.pt" --export-only ${THREATS:+--threats $THREATS} --scale "$S" $thr2_opt --out "$NETS/$1-s$S.nnue"
    done
}

LOSS_POW=${LOSS_POW:-2.6}
THR2_OPT=""; [ "${THR2:-0}" = "1" ] && THR2_OPT="--thr2"

if [ "$SELF_N" != 0 ] && [ "$SKIP_SELF" != 1 ]; then
    echo "=== self: self-play data only"
    python3 tools/train_gpu.py --data "$IN/**/self-*.bin" --hidden "$HIDDEN" --buckets "$BUCKETS" --in-buckets "$IN_BUCKETS" --heads "${HEADS:-0}" ${THREATS:+--threats $THREATS} --loss-pow "$LOSS_POW" $THR2_OPT $DISTILL_OPT $EG_OPT $PA_OPTS \
        --passes 8 --max-seconds "$(secs "$SELF_HOURS")" --ckpt "$CK/self$TAG.pt" --out "$NETS/self$TAG-s400.nnue" \
        && variants self$TAG && bash kaggle/push.sh "$OUT" "Progress: train $STAMP, self done"
fi
if [ "$LEELA_N" != 0 ]; then
    echo "=== leela: Leela data only"
    python3 tools/train_gpu.py --data "$IN/**/leela-*.bin" --hidden "$HIDDEN" --buckets "$BUCKETS" --in-buckets "$IN_BUCKETS" --heads "${HEADS:-0}" ${THREATS:+--threats $THREATS} --loss-pow "$LOSS_POW" $THR2_OPT $DISTILL_OPT $EG_OPT $PA_OPTS $INIT_OPTS $LR_OPTS \
        --passes "$PASSES" --max-seconds "$(secs "$LEELA_HOURS")" --ckpt "$CK/leela$TAG.pt" --out "$NETS/leela$TAG-s400.nnue" \
        && variants leela$TAG && bash kaggle/push.sh "$OUT" "Progress: train $STAMP, leela done"
fi
if [ "$DEEP_N" != 0 ]; then
    # Deep labels: fine-tune an existing network on positions relabelled with a ten-times deeper
    # search, and, as a control, on the very same positions with their original labels.
    INIT=$(find "$IN" "$CK" -name "${INIT_CK:-self-g5}.pt" 2>/dev/null | head -1)
    [ -z "$INIT" ] && { echo "no checkpoint ${INIT_CK:-self-g5}.pt among the inputs"; ls -R "$IN" | head -40; }
    for KIND in $DEEP_KINDS; do
        [ -z "$INIT" ] && break
        echo "=== $KIND: fine-tune of $(basename "$INIT") on $KIND-* positions"
        cp "$INIT" "$CK/$KIND$TAG.pt"
        python3 tools/train_gpu.py --data "$IN/**/$KIND-*.bin" --init "$INIT" --heads "${HEADS:-0}" ${THREATS:+--threats $THREATS} $PA_OPTS \
            --passes "${DEEP_PASSES:-6}" --lr "${DEEP_LR:-0.0003}" --lr-end 0.00002 --max-seconds "$(secs "${DEEP_HOURS:-3}")" \
            --ckpt "$CK/$KIND$TAG.pt" --out "$NETS/$KIND$TAG-s400.nnue" \
            && variants "$KIND$TAG" && bash kaggle/push.sh "$OUT" "Progress: train $STAMP, $KIND done"
    done
fi
if [ "$SELF_N" != 0 ] && [ -f "$CK/leela$TAG.pt" ]; then
    echo "=== mix: leela network fine-tuned on self-play data"
    python3 tools/train_gpu.py --data "$IN/**/self-*.bin" --init "$CK/leela$TAG.pt" $PA_OPTS \
        --passes 1 --lr 0.0002 --lr-end 0.00002 --max-seconds "$(secs "$TUNE_HOURS")" \
        --ckpt "$CK/mix$TAG.pt" --out "$NETS/mix$TAG-s400.nnue" && variants mix$TAG
fi

cp "$NETS"/*.nnue /kaggle/working/nets/ 2>/dev/null
{
    echo "# Training $STAMP"
    echo
    echo "- hidden $HIDDEN, output buckets $BUCKETS, input buckets $IN_BUCKETS"
    echo "- networks written:"
    ls -1 "$NETS" | sed 's/^/  - /'
    echo
    echo "Final lines of each run:"
    grep -E "^=== |finished:" "$OUT/log.txt" 2>/dev/null | sed 's/^/    /'
} | tee "$OUT/summary.md"
