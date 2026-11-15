"""SPSA tuner for Bastion's search constants.

Each round nudges every constant up or down by a small random step, plays the "up" version
against the "down" version (two games, colours swapped, same opening), and moves each constant
a little towards the side that scored better. Thousands of rounds average out the noise.

Usage:
  python3 tools/spsa.py --engine ./bastion --state tune.json --max-seconds 3600 --concurrency 2
The state file holds the current values, so the run can be stopped and resumed.
"""
import argparse, json, math, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import Engine, OPENINGS


def read_tunables(src):
    """Names, defaults, limits and step sizes from src/tune.cpp."""
    out = []
    for m in re.finditer(r'\{"(\w+)",\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\}', open(src).read()):
        out.append({"name": m.group(1), "def": int(m.group(3)), "lo": int(m.group(4)),
                    "hi": int(m.group(5)), "step": int(m.group(6))})
    return out


def game(engine, opts_w, opts_b, opening, base_ms, inc_ms):
    """One game. Returns White's score: 1, 0.5 or 0."""
    w = Engine(engine, {"Hash": 32, **opts_w})
    b = Engine(engine, {"Hash": 32, **opts_b})
    clock = {True: base_ms, False: base_ms}
    board, moves = chess.Board(), []
    for m in opening.split():
        board.push_uci(m); moves.append(m)
    try:
        for e in (w, b):
            e.send("ucinewgame")
        while True:
            if board.is_checkmate():
                return 0.0 if board.turn == chess.WHITE else 1.0
            if (board.is_stalemate() or board.is_insufficient_material()
                    or board.can_claim_draw() or len(moves) >= 400):
                return 0.5
            eng = w if board.turn == chess.WHITE else b
            eng.send("position startpos moves " + " ".join(moves))
            eng.send(f"go wtime {int(clock[True])} btime {int(clock[False])} winc {inc_ms} binc {inc_ms}")
            t0 = time.time()
            mv = eng.wait("bestmove").split()[1]
            clock[board.turn] -= (time.time() - t0) * 1000
            if clock[board.turn] < -50:
                return 0.0 if board.turn == chess.WHITE else 1.0
            clock[board.turn] += inc_ms
            try:
                board.push_uci(mv)
            except ValueError:
                return 0.0 if board.turn == chess.WHITE else 1.0
            moves.append(mv)
    finally:
        w.quit(); b.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--tune-src", default=os.path.join(os.path.dirname(__file__), "..", "src", "tune.cpp"))
    ap.add_argument("--state", required=True)
    ap.add_argument("--tc", default="5+0.05")
    ap.add_argument("--concurrency", type=int, default=2, help="games played at the same time")
    ap.add_argument("--max-seconds", type=float, default=3600)
    ap.add_argument("--lr", type=float, default=0.15, help="move per round, in steps, at the start")
    ap.add_argument("--horizon", type=int, default=3000, help="rounds over which the step sizes decay")
    ap.add_argument("--only", default="", help="comma-separated names to tune (default: all)")
    args = ap.parse_args()
    base, inc = args.tc.split("+")
    base_ms, inc_ms = int(float(base) * 1000), int(float(inc) * 1000)

    params = read_tunables(args.tune_src)
    if args.only:
        params = [p for p in params if p["name"] in args.only.split(",")]
    if os.path.exists(args.state):
        st = json.load(open(args.state))
    else:
        st = {"rounds": 0, "theta": {p["name"]: float(p["def"]) for p in params}, "score_plus": 0.0}
    theta, lock, t_end = st["theta"], threading.Lock(), time.time() + args.max_seconds

    def one_round(_):
        with lock:
            k = st["rounds"]
            ck = 1.0 / (1 + k / args.horizon) ** 0.1          # size of the trial nudge, in steps
            ak = args.lr / (1 + k / args.horizon) ** 0.6       # size of the update, in steps
            delta = {p["name"]: random.choice((-1, 1)) for p in params}
            plus = {p["name"]: int(round(min(p["hi"], max(p["lo"], theta[p["name"]] + ck * p["step"] * delta[p["name"]])))) for p in params}
            minus = {p["name"]: int(round(min(p["hi"], max(p["lo"], theta[p["name"]] - ck * p["step"] * delta[p["name"]])))) for p in params}
        opening = random.choice(OPENINGS)
        try:
            s = game(args.engine, plus, minus, opening, base_ms, inc_ms)             # plus is White
            s += 1.0 - game(args.engine, minus, plus, opening, base_ms, inc_ms)      # plus is Black
        except Exception as e:
            print("  game failed:", e, flush=True)
            return
        r = s - 1.0                                            # -1 .. +1, positive if "plus" did better
        with lock:
            for p in params:
                n = p["name"]
                theta[n] = min(p["hi"], max(p["lo"], theta[n] + ak * p["step"] * r * delta[n]))
            st["rounds"] += 1
            st["score_plus"] += s
            if st["rounds"] % 20 == 0:
                json.dump(st, open(args.state, "w"))

    workers = max(1, args.concurrency)
    with ThreadPoolExecutor(workers) as ex:
        while time.time() < t_end:
            list(ex.map(one_round, range(workers)))
    json.dump(st, open(args.state, "w"))

    print(f"rounds so far: {st['rounds']} ({2 * st['rounds']} games)")
    print("| Constant | Start | Now | Change in steps |")
    print("|---|---|---|---|")
    for p in params:
        v = theta[p["name"]]
        print(f"| {p['name']} | {p['def']} | {v:.1f} | {(v - p['def']) / p['step']:+.1f} |")
    print("options: " + ",".join(f"{p['name']}={int(round(theta[p['name']]))}" for p in params))


if __name__ == "__main__":
    main()
