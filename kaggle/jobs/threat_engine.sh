#!/usr/bin/env bash
# Threat inputs in the engine. The overlay is applied inside this run only (nothing is committed).
# Builds, checks that normal play is unchanged, proves the engine reproduces the trainer's numbers
# exactly, and measures the speed cost.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
python3 -m pip -q install numpy 2>&1 | tail -1
S="$OUT/summary.md"
echo "# Threat engine check $STAMP" > "$S"

make -j"$(nproc)" > "$OUT/build_plain.txt" 2>&1 || { echo "- plain build FAILED" >> "$S"; cat "$S"; exit 1; }
NODES0=$(./bastion bench | tail -1 | grep -oE "nodes [0-9]+")

python3 tools/threat_apply.py > "$OUT/apply.txt" 2>&1
if grep -q "PATCH FAILED" "$OUT/apply.txt"; then
    echo "- overlay FAILED: $(grep 'PATCH FAILED' "$OUT/apply.txt")" >> "$S"; cat "$S"; exit 1
fi
make -j"$(nproc)" > "$OUT/build.txt" 2>&1 || {
    echo "- patched build FAILED:" >> "$S"; grep -E "error" "$OUT/build.txt" | head -20 >> "$S"; cat "$S"; exit 1; }
NODES1=$(./bastion bench | tail -1 | grep -oE "nodes [0-9]+")
if [ "$NODES0" = "$NODES1" ]; then echo "- normal play unchanged by the overlay ($NODES1)" >> "$S"
else echo "- WARNING: bench changed from $NODES0 to $NODES1" >> "$S"; fi

./bastion datagen 40 3000 11 /tmp/rec.bin > /dev/null 2>&1
echo "- positions for the check: $(( $(wc -c < /tmp/rec.bin) / 28 ))" >> "$S"
python3 tools/threat_selftest.py ./bastion /tmp/rec.bin > "$OUT/selftest.txt" 2>&1
echo "- exactness against the trainer's numbers:" >> "$S"
grep -E "EXACT|MISMATCH|Error|Traceback" "$OUT/selftest.txt" | sed 's/^/  - /' >> "$S"

nps() {   # $1 = binary; positions per second searching a fixed position for 4 seconds
    (printf 'position startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6\ngo movetime 4000\n'; sleep 5; echo quit) \
        | "$1" 2>/dev/null | grep "^info depth" | tail -1 | grep -oE "nps [0-9]+" | cut -d' ' -f2
}
mkdir -p /tmp/spd
cp bastion /tmp/spd/plain; cp bastion.nnue /tmp/spd/plain.nnue
cp bastion /tmp/spd/tA; cp /tmp/threat-A-512-8.nnue /tmp/spd/tA.nnue 2>/dev/null
cp bastion /tmp/spd/tACDE; cp /tmp/threat-ACDE-512-8.nnue /tmp/spd/tACDE.nnue 2>/dev/null
echo "- search speed, positions per second (the random threat networks make the search wander, so this is a rough guide):" >> "$S"
for n in plain tA tACDE; do echo "  - $n: $(nps /tmp/spd/$n)" >> "$S"; done
cat "$S"
