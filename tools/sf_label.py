"""Labels Bastion's own positions with an expert engine (DAgger-style data for the main lineage).

Reads 28-byte records, asks Bastion for each position's FEN and static evaluation ("bastion
dumpfen"), asks the expert for a win/draw/loss estimate at a fixed node count, and converts it to
Bastion's training scale: score = 400 * logit(expected score). Writes every labelled record to
<out>/sfall-<tag>.bin and those where Bastion and the expert disagree by at least --gap (in
expected score) also to <out>/sfhard-<tag>.bin.

Usage: python3 tools/sf_label.py --bastion ./bastion --expert stockfish --data 'glob' --out dir
           --workers 4 --nodes 20000 --gap 0.12 --seconds 36000
"""
import argparse, glob, math, multiprocessing as mp, os, subprocess, sys, time
import numpy as np

REC = 28


def worker(i, a, files, deadline):
    import chess, chess.engine
    eng = chess.engine.SimpleEngine.popen_uci(a.expert)
    eng.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
    fa = open(os.path.join(a.out, f"sfall-{a.tag}-{i}.bin"), "ab")
    fh = open(os.path.join(a.out, f"sfhard-{a.tag}-{i}.bin"), "ab")
    done = hard = 0; diffs = []
    t0 = time.time()
    for f in files[i::a.workers]:
        n = os.path.getsize(f) // REC
        for start in range(0, n, a.chunk):
            if time.time() > deadline: break
            cnt = min(a.chunk, n - start)
            lines = [l for l in subprocess.run([a.bastion, "dumpfen", f, str(start), str(cnt)], capture_output=True,
                                               text=True).stdout.splitlines() if not l.startswith("info")]
            raw = np.fromfile(f, dtype=np.uint8, count=cnt * REC, offset=start * REC).reshape(-1, REC)
            for k, line in enumerate(lines[:len(raw)]):
                if line == "bad" or time.time() > deadline: continue
                fen, ev = line.rsplit("|", 1)
                try:
                    info = eng.analyse(chess.Board(fen), chess.engine.Limit(nodes=a.nodes))
                except Exception:
                    continue
                w = info.get("wdl")
                if w is None: continue
                w = w.relative
                e = min(max((w.wins + w.draws / 2) / max(1, w.total()), 0.002), 0.998)
                sc = int(round(400 * math.log(e / (1 - e))))
                eb = 1 / (1 + math.exp(-int(ev) / 400))
                rec = raw[k].copy()
                rec[24:26] = np.frombuffer(np.int16(max(-2999, min(2999, sc))).tobytes(), dtype=np.uint8)
                fa.write(rec.tobytes()); done += 1
                diffs.append(abs(eb - e))
                if abs(eb - e) >= a.gap:
                    fh.write(rec.tobytes()); hard += 1
            fa.flush(); fh.flush()
            if i == 0:
                d = np.array(diffs[-20000:])
                print(f"worker 0: labelled {done}, hard {hard} ({hard * 100 // max(1, done)}%), "
                      f"{done / (time.time() - t0):.0f}/s, mean |diff| {d.mean():.3f}", flush=True)
        if time.time() > deadline: break
    eng.quit()
    return done, hard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bastion", required=True); ap.add_argument("--expert", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--nodes", type=int, default=20000); ap.add_argument("--gap", type=float, default=0.12)
    ap.add_argument("--chunk", type=int, default=5000); ap.add_argument("--seconds", type=int, default=36000)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    a = ap.parse_args()
    files = sorted(glob.glob(a.data, recursive=True))
    if not files: sys.exit("no data files")
    os.makedirs(a.out, exist_ok=True)
    deadline = time.time() + a.seconds
    with mp.Pool(a.workers) as pool:
        res = pool.starmap(worker, [(i, a, files, deadline) for i in range(a.workers)])
    tot = sum(r[0] for r in res); hard = sum(r[1] for r in res)
    print(f"labelled {tot} positions, {hard} disagreements ({hard * 100 // max(1, tot)}%)")


if __name__ == "__main__":
    main()
