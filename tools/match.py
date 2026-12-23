"""Engine match runner.

Plays engine A against engine B from a small opening set, each opening with
both colours, and prints the score and an Elo difference estimate.

Usage:
  python3 tools/match.py --a ./bastion --b /path/to/stockfish --games 40 \
      --tc 8+0.08 --concurrency 2 --b-elo 2200
"""
import argparse
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import chess

OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6", "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6",
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6", "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6", "d2d4 d7d5 g1f3 g8f6 c1f4 c7c5",
    "e2e4 e7e5 f1c4 g8f6 d2d3 f8c5", "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6",
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6", "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",
]


class Engine:
    def __init__(self, path, options):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.send("uci")
        self.wait("uciok")
        for k, v in options.items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.wait("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, token):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine closed")
            if line.startswith(token):
                return line.strip()

    def quit(self):
        try:
            self.send("quit")
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


def play(idx, args):
    """Returns the result from engine A's point of view: 1, 0.5 or 0."""
    opening = OPENINGS[(idx // 2) % len(OPENINGS)].split()
    a_white = idx % 2 == 0
    a = Engine(args.a, {"Hash": 32, **args.a_opts})
    b_opts = {"Hash": 32, **args.b_opts}
    if args.b_elo:
        b_opts.update({"UCI_LimitStrength": "true", "UCI_Elo": args.b_elo})
    b = Engine(args.b, b_opts)
    base, inc = args.base_ms, args.inc_ms
    clock = {True: base, False: base}
    board = chess.Board()
    moves = []
    for m in opening:
        board.push_uci(m)
        moves.append(m)
    result = None
    try:
        for e in (a, b):
            e.send("ucinewgame")
        while True:
            if board.is_checkmate():
                winner_white = not board.turn
                result = 1.0 if winner_white == a_white else 0.0
                break
            if (board.is_stalemate() or board.is_insufficient_material()
                    or board.can_claim_draw() or len(moves) >= 400):
                result = 0.5
                break
            eng = a if (board.turn == chess.WHITE) == a_white else b
            eng.send("position startpos moves " + " ".join(moves))
            eng.send(f"go wtime {int(clock[True])} btime {int(clock[False])} winc {inc} binc {inc}")
            t0 = time.time()
            mv = eng.wait("bestmove").split()[1]
            used = (time.time() - t0) * 1000
            clock[board.turn] -= used
            mover_is_a = eng is a
            if clock[board.turn] < -50:      # flag fall (50 ms grace for pipe latency)
                result = 0.0 if mover_is_a else 1.0
                break
            clock[board.turn] += inc
            try:
                board.push_uci(mv)
            except ValueError:
                result = 0.0 if mover_is_a else 1.0   # illegal move loses
                print(f"  illegal move {mv} by {'A' if mover_is_a else 'B'}")
                break
            moves.append(mv)
    finally:
        a.quit()
        b.quit()
    return result


def elo_to_score(e):
    return 1 / (1 + 10 ** (-e / 400))


def summarise(results, args):
    w, d, l = results.count(1.0), results.count(0.5), results.count(0.0)
    n = len(results)
    score = (w + d / 2) / n
    var = max(1e-9, (w * (1 - score) ** 2 + d * (0.5 - score) ** 2 + l * score ** 2) / n)
    s0, s1 = elo_to_score(args.elo0), elo_to_score(args.elo1)
    llr = n * (s1 - s0) * (2 * score - s0 - s1) / (2 * var)
    label = f" (Elo {args.b_elo})" if args.b_elo else ""
    print(f"A vs B{label}: +{w} ={d} -{l}  score {score:.1%} over {n} games")
    if 0 < score < 1:
        se = math.sqrt(var / n)
        f = lambda x: -400 * math.log10(1 / min(max(x, 1e-6), 1 - 1e-6) - 1)
        print(f"Elo difference: {f(score):+.0f}  (95% interval {f(score - 1.96 * se):+.0f} to {f(score + 1.96 * se):+.0f})")
    print(f"SPRT [{args.elo0}, {args.elo1}]: LLR {llr:+.2f} (accept above +2.94, reject below -2.94)")
    return llr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=40, help="maximum games in total")
    ap.add_argument("--tc", default="8+0.08", help="seconds+increment")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--a-options", default="", help="UCI options for engine A, as Name=Value,Name=Value")
    ap.add_argument("--b-options", default="", help="UCI options for engine B")
    ap.add_argument("--b-elo", type=int, default=0, help="limit engine B with UCI_Elo")
    ap.add_argument("--elo0", type=float, default=0)
    ap.add_argument("--elo1", type=float, default=15)
    ap.add_argument("--sprt", action="store_true", help="stop early when the SPRT concludes")
    ap.add_argument("--state", default="", help="file to store results so a run can be resumed")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop starting games after this long")
    args = ap.parse_args()
    args.a_opts = dict(kv.split("=", 1) for kv in args.a_options.split(",") if "=" in kv)
    args.b_opts = dict(kv.split("=", 1) for kv in args.b_options.split(",") if "=" in kv)
    base, inc = args.tc.split("+")
    args.base_ms, args.inc_ms = float(base) * 1000, int(float(inc) * 1000)

    import json, os
    results = []
    if args.state and os.path.exists(args.state):
        results = json.load(open(args.state))
    t0 = time.time()
    verdict = "inconclusive"
    with ThreadPoolExecutor(args.concurrency) as ex:
        while len(results) < args.games:
            batch = range(len(results), min(args.games, len(results) + args.concurrency))
            results += list(ex.map(lambda i: play(i, args), batch))
            if args.state:
                json.dump(results, open(args.state, "w"))
            if len(results) % 10 == 0:
                w, d, l = results.count(1.0), results.count(0.5), results.count(0.0)
                n = len(results); sc = (w + d / 2) / n
                el = int(time.time() - t0)
                print(f"progress: {n} games ({el // 60}m{el % 60:02d}s): +{w} ={d} -{l} score {sc:.1%}", flush=True)
            if args.sprt and len(results) >= 20 and len(results) % 2 == 0:
                w, d, l = results.count(1.0), results.count(0.5), results.count(0.0)
                n = len(results); sc = (w + d / 2) / n
                var = max(1e-9, (w * (1 - sc) ** 2 + d * (0.5 - sc) ** 2 + l * sc ** 2) / n)
                s0, s1 = elo_to_score(args.elo0), elo_to_score(args.elo1)
                llr = n * (s1 - s0) * (2 * sc - s0 - s1) / (2 * var)
                if llr > 2.94: verdict = "ACCEPTED"; break
                if llr < -2.94: verdict = "REJECTED"; break
            if args.max_seconds and time.time() - t0 > args.max_seconds:
                break
    summarise(results, args)
    if args.sprt:
        print("SPRT verdict:", verdict)


if __name__ == "__main__":
    main()
