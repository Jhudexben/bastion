"""Finds the positions in BastionEngine's Lichess games where its judgement went wrong.

For every standard game, takes Bastion's own evaluation after each of its moves (from the PGN
comments lichess-bot writes, White's point of view). Where the evaluation fell by at least
--swing pawns for Bastion within its next few moves, the positions leading up to the fall are
critical: Bastion misjudged them. All positions after move 10 of lost games are added too.
Writes one FEN per line (duplicates removed).

Usage: python3 tools/critical_fens.py games.pgn out.txt [--swing 0.6] [--back 3]
"""
import argparse, re
import chess, chess.pgn

ap = argparse.ArgumentParser()
ap.add_argument("pgn"); ap.add_argument("out")
ap.add_argument("--swing", type=float, default=0.6); ap.add_argument("--back", type=int, default=3)
ap.add_argument("--me", default="BastionEngine")
a = ap.parse_args()

def ev_of(node):
    for v in node.variations[1:]:
        c = v
        while True:
            m = re.search(r"\[%eval ([-#0-9.]+)", c.comment or "")
            if m:
                t = m.group(1)
                return (30.0 if not t.startswith("#-") else -30.0) if t.startswith("#") else float(t)
            if not c.variations: break
            c = c.variations[0]
    return None

out, seen, games, lost = set(), set(), 0, 0
with open(a.pgn) as f:
    while True:
        g = chess.pgn.read_game(f)
        if g is None: break
        h = g.headers
        if h.get("Site") in seen or h.get("Variant", "Standard") != "Standard": continue
        seen.add(h.get("Site")); games += 1
        white = h.get("White") == a.me
        res = {"1-0": 1, "0-1": 0, "1/2-1/2": .5}.get(h.get("Result"))
        if res is None: continue
        score = res if white else 1 - res
        board, node, mine = g.board(), g, []   # (fen before Bastion's move, Bastion's eval after it)
        while node.variations:
            nxt = node.variations[0]
            if board.turn == (chess.WHITE if white else chess.BLACK):
                e = ev_of(node)
                if e is not None:
                    mine.append((board.fen(), e if white else -e, board.fullmove_number))
            board.push(nxt.move); node = nxt
        for i in range(len(mine)):
            ahead = [x[1] for x in mine[i + 1:i + 1 + a.back]]
            if ahead and mine[i][1] - min(ahead) >= a.swing:
                for j in range(max(0, i - a.back + 1), i + 1): out.add(mine[j][0])
        if score == 0:
            lost += 1
            out.update(fen for fen, _, mv in mine if mv > 10)
with open(a.out, "w") as f:
    f.write("\n".join(sorted(out)) + "\n")
print(f"{games} games ({lost} lost): {len(out)} critical positions")
