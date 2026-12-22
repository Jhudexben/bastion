#!/usr/bin/env python3
"""Exactness check for threat-input networks (both THR1 int16 and THR2 int8). A random network
with a threat table is evaluated by the engine ("bastion nneval") and by an independent numpy
computation; they must agree on every position.
Usage: python3 tools/threat_selftest.py ./bastion records.bin"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_gpu as T

CASES = [("A", 512, 8), ("ACDE", 512, 8), ("ABCDE", 512, 8), ("CDR", 512, 8), ("CDR", 64, 1), ("ACDE", 64, 1)]


def check(exe, recs_path, letters, hidden, ib, thr2=False, n=1500):
    T.set_inputs(ib)
    T.setup_threats(letters)
    recs = np.fromfile(recs_path, dtype=T.REC, count=n)
    n = len(recs)
    cnt, mask = T.THREATS["count"], T.THREATS["mask"]
    rng = np.random.default_rng(3 + int(thr2))
    w1 = np.clip(rng.standard_normal((T.PAD + 1, hidden)) * 0.05, -1.98, 1.98).astype(np.float32)
    w1[T.PAD] = 0
    wt = np.clip(rng.standard_normal((cnt + 1, hidden)) * 0.05, -1.98, 1.98).astype(np.float32)
    wt[cnt] = 0
    b1 = np.full(hidden, 0.3, np.float32)
    w2 = np.clip(rng.standard_normal((8, 2 * hidden)) * 0.4, -1.98, 1.98).astype(np.float32)
    b2 = np.linspace(-0.2, 0.2, 8).astype(np.float32)
    fmt = "THR2" if thr2 else "THR1"
    path = f"/tmp/threat-{fmt}-{letters}-{hidden}-{ib}.nnue"
    T.export_net(path, w1, b1, w2, b2, 250)
    T.append_threat_table(path, wt, cnt, mask, thr2=thr2)

    out = subprocess.run([exe, "nneval", path, recs_path, str(n)], capture_output=True, text=True).stdout.split()
    eng = np.array([int(x) for x in out if x.lstrip("-").isdigit()][-n:], dtype=np.int64)

    q1, qb1, q2, qb2 = T.quantise(w1, b1, w2, b2)
    q1p = np.vstack([q1.astype(np.int64), np.zeros((1, hidden), np.int64)])
    if thr2:
        qwt = np.round(np.clip(wt, -T.CLIP, T.CLIP) * (T.QA / 4.0)).astype(np.int64) * 4
    else:
        qwt = np.round(np.clip(wt, -T.CLIP, T.CLIP) * T.QA).astype(np.int64)
    qwt[cnt] = 0
    ref = np.empty(n, np.int64)
    for s in range(0, n, 300):
        r = np.ascontiguousarray(recs[s:s + 300])
        xs, xn, counts = T.np_features(r)
        tw, tb = T.threat_arrays(r.view(np.uint8).reshape(-1, 28))
        stm = r["stm"].astype(bool)[:, None]
        ts, tn = np.where(stm, tb, tw), np.where(stm, tw, tb)
        k = T.bucket_of(counts, 8)
        a = np.clip(q1p[xs].sum(1) + qwt[ts].sum(1) + qb1, 0, T.QA)
        b = np.clip(q1p[xn].sum(1) + qwt[tn].sum(1) + qb1, 0, T.QA)
        w = q2[k].astype(np.int64)
        total = (a * w[:, :hidden] * a + b * w[:, hidden:] * b).sum(1)
        inner = np.sign(total) * (np.abs(total) // T.QA)
        v = (inner + qb2[k].astype(np.int64)) * 250
        ref[s:s + 300] = np.sign(v) * (np.abs(v) // (T.QA * T.QB))

    same = len(eng) == n and np.array_equal(eng, ref)
    bad = "" if same else f"  ({int((eng[:len(ref)] != ref[:len(eng)]).sum()) if len(eng) else n} differ, engine returned {len(eng)})"
    print(f"{fmt} {letters} hidden {hidden} king buckets {ib}: {n} positions, {'EXACT' if same else 'MISMATCH'}{bad}", flush=True)
    return same


if __name__ == "__main__":
    ok = all([check(sys.argv[1], sys.argv[2], *c, thr2=t2) for t2 in (False, True) for c in CASES])
    sys.exit(0 if ok else 1)
