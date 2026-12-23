"""Print the live standing of a match.py --state file.

Usage: python tools/match_status.py build/fn_tr160_vs_cdr512.json [--elo0 0 --elo1 15]
Re-run it anytime; it reads the JSON the running match updates after every game.
"""
import argparse
import json
import math
import os
import sys
import time


def elo_to_score(e):
    return 1.0 / (1.0 + 10 ** (-e / 400.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("--elo0", type=float, default=0.0)
    ap.add_argument("--elo1", type=float, default=15.0)
    ap.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    args = ap.parse_args()

    while True:
        if not os.path.exists(args.state):
            print("no state file yet:", args.state)
        else:
            r = json.load(open(args.state))
            n = len(r)
            if n:
                w, d, l = r.count(1.0), r.count(0.5), r.count(0.0)
                sc = (w + d / 2) / n
                elo = 400 * math.log10(sc / (1 - sc)) if 0 < sc < 1 else float("inf")
                var = max(1e-9, (w * (1 - sc) ** 2 + d * (0.5 - sc) ** 2 + l * sc ** 2) / n)
                s0, s1 = elo_to_score(args.elo0), elo_to_score(args.elo1)
                llr = n * (s1 - s0) * (2 * sc - s0 - s1) / (2 * var)
                verdict = "ACCEPTED" if llr > 2.94 else "REJECTED" if llr < -2.94 else "running"
                mt = time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(args.state)))
                print(f"{n:4d} games: {w:3d}W {d:3d}D {l:3d}L  score {sc:5.1%}  ~{elo:+5.0f} Elo  "
                      f"LLR {llr:+5.2f}  [{verdict}]  (updated {mt})")
            else:
                print("state file exists but is empty")
        if args.watch <= 0:
            break
        time.sleep(args.watch)
        print("-" * 60)


if __name__ == "__main__":
    sys.exit(main())
