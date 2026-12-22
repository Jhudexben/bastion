#!/usr/bin/env bash
# Comprehensive verification job for any feature branch (ACC_CHECK, THR1+THR2 selftest,
# distill_policy selftest, harvest smoke test, and Kaggle VM NPS for plain / THR1 / THR2).
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BRANCH=${BRANCH:-feat/dataset-and-policy}
S="$OUT/summary.md"

python3 -m pip -q install numpy 2>&1 | tail -1
rm -rf /tmp/cand && git clone -q --depth 1 --branch "$BRANCH" "$(git -C "$ROOT" remote get-url origin)" /tmp/cand || { echo "clone failed"; exit 1; }
cd /tmp/cand

{
    echo "# Branch check $STAMP ($BRANCH)"
    echo
} > "$S"

make -j"$(nproc)" EXTRA=-DACC_CHECK EXE=/tmp/bastion_chk > "$OUT/build_chk.txt" 2>&1 || { echo "- ACC_CHECK build FAILED" >> "$S"; cat "$S"; exit 1; }
cp nets/bastion-n6.nnue /tmp/bastion_chk.nnue
/tmp/bastion_chk datagen 40 3000 11 /tmp/rec.bin > /dev/null 2>&1
POS_CNT=$(( $(wc -c < /tmp/rec.bin) / 28 ))
echo "- datagen test records: $POS_CNT" >> "$S"

python3 tools/threat_selftest.py /tmp/bastion_chk /tmp/rec.bin > "$OUT/selftest.txt" 2>&1 || { echo "- threat_selftest FAILED" >> "$S"; cat "$S"; exit 1; }
echo "- THR1 + THR2 exactness:" >> "$S"
grep -E "EXACT|MISMATCH|Error|Traceback" "$OUT/selftest.txt" | sed 's/^/  - /' >> "$S"

echo "- ACC_CHECK THR2 bench:" >> "$S"
cp /tmp/threat-THR2-ACDE-512-8.nnue /tmp/bastion_chk.nnue
/tmp/bastion_chk bench | tail -1 | sed 's/^/  - /' >> "$S" || { echo "- ACC_CHECK bench FAILED" >> "$S"; cat "$S"; exit 1; }

echo "- ACC_CHECK perft 4:" >> "$S"
printf "uci\nposition startpos\ngo perft 4\nposition fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1\ngo perft 4\nquit\n" \
    | /tmp/bastion_chk | grep "^perft" | sed 's/^/  - /' >> "$S" || { echo "- perft FAILED" >> "$S"; cat "$S"; exit 1; }

make clean > /dev/null && make -j"$(nproc)" > "$OUT/build_rel.txt" 2>&1 || { echo "- Release build FAILED" >> "$S"; cat "$S"; exit 1; }
python3 tools/distill_policy.py --selftest ./bastion >> "$S" 2>&1 || { echo "- distill_policy selftest FAILED" >> "$S"; cat "$S"; exit 1; }
./bastion harvest /tmp/rec.bin /tmp/harvest.bin 500 1000 0.35 0 60 > "$OUT/harvest.txt" 2>&1 || { echo "- harvest smoke FAILED" >> "$S"; cat "$S"; exit 1; }
echo "- harvest smoke: $(tail -1 "$OUT/harvest.txt")" >> "$S"

if python3 -c "import torch" 2>/dev/null; then
    python3 tools/train_gpu.py --selftest ./bastion --data /tmp/rec.bin --hidden 64 --in-buckets 8 > "$OUT/train_selftest.txt" 2>&1 || { echo "- train_gpu --selftest FAILED" >> "$S"; cat "$S"; exit 1; }
    echo "- train_gpu --selftest: $(grep -E 'ok|MISMATCH' "$OUT/train_selftest.txt" | tr '\n' ';')" >> "$S"
fi

python3 - <<PY
import shutil, struct
for fmt, sz in (("THR1", 2), ("THR2", 1)):
    out = f"/tmp/n6-{fmt}.nnue"
    shutil.copyfile("nets/bastion-n6.nnue", out)
    with open(out, "ab") as f:
        f.write(b"\x00" * (12384 * 512 * sz))
        f.write(fmt.encode() + struct.pack("<iii", 29, 12384, 512))
PY
echo "- Release bench NPS (Kaggle VM):" >> "$S"
echo "  - plain: $(./bastion bench | tail -1)" >> "$S"
cp /tmp/n6-THR1.nnue bastion.nnue
echo "  - tACDE THR1: $(./bastion bench | tail -1)" >> "$S"
cp /tmp/n6-THR2.nnue bastion.nnue
echo "  - tACDE THR2: $(./bastion bench | tail -1)" >> "$S"

cat "$S"
