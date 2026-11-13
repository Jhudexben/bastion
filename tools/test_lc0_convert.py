"""Unit test for tools/lc0_convert.py using synthetic Leela records built from
real chess positions. Checks every converted position against python-chess."""
import math, random, struct, sys
import numpy as np, chess
sys.path.insert(0, "tools")
from lc0_convert import convert, detect_flip, new_stats, to_fen, REC

def encode(board, q, result_q, result_d, version=6, flip_ranks=False, inv=0):
    """One Leela record for the position, from the side to move's view."""
    b = board if board.turn == chess.WHITE else board.mirror()      # "us" becomes White
    rec = bytearray(8356 if version == 6 else 8396)
    struct.pack_into("<II", rec, 0, version, 1)
    for i, (color, pt) in enumerate([(c, p) for c in (chess.WHITE, chess.BLACK) for p in range(1, 7)]):
        bb = int(b.pieces(pt, color))
        raw = bytes(int(f"{x:08b}"[::-1], 2) for x in bb.to_bytes(8, "little"))   # a-file in the top bit, as Leela stores it
        if flip_ranks: raw = raw[::-1]
        rec[7440 + 8 * i: 7448 + 8 * i] = raw
    rec[8278] = inv
    struct.pack_into("<f", rec, 8284, q); struct.pack_into("<f", rec, 8308, result_q); struct.pack_into("<f", rec, 8312, result_d)
    return bytes(rec), b

def main():
    random.seed(5)
    ok = True
    for version, flip in [(6, False), (7, False), (6, True)]:
        buf, expect = b"", []
        board = chess.Board()
        for ply in range(120):
            if board.is_game_over(): board = chess.Board()
            board.push(random.choice(list(board.legal_moves)))
            q = random.uniform(-0.9, 0.9)
            r, us = encode(board, q, 1.0, 0.0, version, flip)
            buf += r; expect.append((us.copy(), q))
        st = new_stats()
        flip_needed = detect_flip([buf])
        assert flip_needed == flip, (flip_needed, flip)
        out = convert(buf, st, flip_needed)
        assert len(out) == len(expect), (len(out), len(expect))
        for rec, (us, q) in zip(out, expect):
            fen = to_fen(rec)
            if fen.split()[0] != us.board_fen():
                ok = False; print("MISMATCH", fen, us.board_fen()); break
            p = (q + 1) / 2
            if abs(int(rec["score"]) - round(400 * math.log(p / (1 - p)))) > 1 or rec["result"] != 2 or rec["stm"] != 0:
                ok = False; print("LABEL MISMATCH"); break
        print(f"version {version} flipped-input {flip}: {len(out)} positions, flipped batches detected {st['flipped_batches']}, "
              f"our pawns mean rank {st['our_pawn_rank_sum']/st['pawn_count']:.2f}")
    # rejected records
    board = chess.Board()
    r1, _ = encode(board, 0.1, 0, 1, inv=0x02); r2, _ = encode(board, 0.1, 0, 1, inv=0x40); r3, _ = encode(board, float("nan"), 0, 1)
    st = new_stats(); out = convert(r1 + r2 + r3, st)
    print("rejected:", {k: st[k] for k in ("transformed", "deleted", "bad_value", "kept")})
    ok = ok and len(out) == 0 and st["transformed"] == 1 and st["deleted"] == 1 and st["bad_value"] == 1
    # draw and loss labels
    r4, _ = encode(board, 0.0, 0.0, 1.0); r5, _ = encode(board, -0.5, -1.0, 0.0)
    out = convert(r4 + r5, new_stats()); print("results (draw, loss):", out["result"].tolist(), "scores:", out["score"].tolist())
    ok = ok and out["result"].tolist() == [1, 0]
    print("ALL OK" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
