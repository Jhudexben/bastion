#!/usr/bin/env bash
# Distills Lc0 policy priors from training tars into bastion.policy (POL1) and SPRT-tests
# QuietPolicy move ordering on the candidate branch at 10+0.1.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BRANCH=${BRANCH:-feat/dataset-and-policy}
LC0_DIR=${LC0_DIR:-test91/}
MAX_TARS=${MAX_TARS:-8}
export LC0_DIR MAX_TARS OUT
TC=${TC:-10+0.1}
HOURS=${HOURS:-4}

python3 -m pip -q install chess numpy 2>&1 | tail -1
rm -rf /tmp/cand && git clone -q --depth 1 --branch "$BRANCH" "$(git -C "$ROOT" remote get-url origin)" /tmp/cand || { echo "clone failed"; exit 1; }
cd /tmp/cand
make -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }

python3 - <<'PY' > "$OUT/distill.txt" 2>&1
import gzip, io, os, re, sys, tarfile, urllib.request
import numpy as np
sys.path.insert(0, "tools")
from distill_policy import accumulate_buffer, export_policy

out_dir = os.environ["OUT"]
base = "https://storage.lczero.org/files/training_data/"
url = base + os.environ.get("LC0_DIR", "test91/")
html = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bastion"}), timeout=60).read().decode(errors="replace")
tars = [h for h in re.findall(r'href="([^"]+)"', html) if h.endswith(".tar")][-int(os.environ.get("MAX_TARS", "8")):]
sum_p = np.zeros((6, 64, 64), dtype=np.float64)
cnt_l = np.zeros((6, 64, 64), dtype=np.int64)
total = 0
for tname in tars:
    raw_tar = urllib.request.urlopen(urllib.request.Request(url + tname, headers={"User-Agent": "bastion"}), timeout=180).read()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".gz"):
                continue
            data = tf.extractfile(m).read()
            total += accumulate_buffer(gzip.decompress(data), sum_p, cnt_l)
    print(f"tar {tname}: total {total:,} positions", flush=True)
pol_out = os.path.join(out_dir, "bastion.policy")
export_policy(pol_out, sum_p, cnt_l)
print(f"saved {pol_out} from {total:,} positions", flush=True)
PY
cat "$OUT/distill.txt"
[ -f "$OUT/bastion.policy" ] || { echo "policy distillation failed"; exit 1; }

mkdir -p /tmp/pol
cp bastion /tmp/pol/base; cp bastion.nnue /tmp/pol/base.nnue
cp bastion /tmp/pol/cand; cp bastion.nnue /tmp/pol/cand.nnue
cp "$OUT/bastion.policy" /tmp/pol/cand.policy

python3 tools/match.py --a /tmp/pol/cand --b /tmp/pol/base --games 5000 --tc "$TC" --concurrency "$(nproc)" \
    --sprt --elo0 0 --elo1 10 --state "$OUT/state.json" --max-seconds "$(python3 -c "print(int(float('$HOURS') * 3600))")" \
    | tee "$OUT/match.txt"

{
    echo "# Policy distill SPRT $STAMP ($BRANCH at $TC)"
    echo
    echo "- Distill: $(tail -1 "$OUT/distill.txt")"
    echo "- Result: $(grep 'score' "$OUT/match.txt" | tail -1 | sed 's/^A vs B: //')"
    echo "- Elo difference: $(grep 'Elo difference' "$OUT/match.txt" | tail -1 | sed 's/^Elo difference: //')"
    echo "- Verdict: $(grep 'SPRT verdict' "$OUT/match.txt" | tail -1 | sed 's/^SPRT verdict: //')"
} | tee "$OUT/summary.md"
