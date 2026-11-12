"""Smoke test: the engine plays itself from several openings and must never
crash, hang or return an illegal move. Usage: python3 tools/selfplay_smoke.py ./bastion"""
import subprocess, sys

exe = sys.argv[1] if len(sys.argv) > 1 else "./bastion"
openings = ["", "e2e4 e7e5", "d2d4 d7d5 c2c4", "e2e4 c7c5", "g1f3 g8f6 c2c4", "e2e4 e7e6 d2d4 d7d5"]
p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

def send(s):
    p.stdin.write(s + "\n"); p.stdin.flush()

def bestmove():
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("engine died")
        if line.startswith("bestmove"):
            return line.split()[1]

for op in openings:
    moves = op.split()
    send("ucinewgame")
    result = "max length"
    for ply in range(400):
        send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        send("go depth 7")
        m = bestmove()
        if m == "0000":
            result = "game over (mate or stalemate)"
            break
        moves.append(m)
        send("position startpos moves " + " ".join(moves))
        send("fen")
        fen = p.stdout.readline().split()
        if len(moves) != (int(fen[5]) - 1) * 2 + (1 if fen[1] == "b" else 0):
            raise RuntimeError("illegal move returned: " + m)
        if int(fen[4]) >= 100:
            result = "50-move draw"
            break
    print(f"opening [{op or 'startpos'}]: {len(moves)} plies, {result}")
send("quit")
print("smoke test passed")
