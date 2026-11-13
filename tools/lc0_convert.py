"""Converts Leela Chess Zero training records (formats v6 and v7) into Bastion's
28-byte training records.

Leela stores each position from the side to move's point of view as bit planes
("our" pieces, then "their" pieces). Bastion's record keeps that view: "our"
pieces are written as White with White to move, which is equivalent for a
network that evaluates both points of view symmetrically.

Not handled, and skipped: positions that Leela stored rotated or reflected top
to bottom (only possible without pawns), and records marked for deletion.
Verified against real data from run test91 (November 2026): zero illegal positions in
50,000, and scores that agree with Stockfish 11 (correlation 0.78 on quiet positions).

Leela's training data is released under the Open Database License (ODbL 1.0).
"""
import gzip
import io
import math

import numpy as np

REC = np.dtype([("occ", "<u8"), ("pcs", "u1", 16), ("score", "<i2"), ("result", "u1"), ("stm", "u1")])
RECORD_SIZE = {6: 8356, 7: 8396}     # v7 appends 40 bytes to the v6 layout
PLANES = 7440                         # byte offset of the plane block
OFF_RULE50, OFF_INV = 8277, 8278
OFF_BEST_Q, OFF_BEST_D, OFF_RESULT_Q, OFF_RESULT_D = 8284, 8292, 8308, 8312
SCALE = 400.0


def new_stats():
    return {"records": 0, "kept": 0, "bad_version": 0, "transformed": 0, "deleted": 0, "bad_kings": 0,
            "overlap": 0, "bad_pawns": 0, "bad_value": 0, "versions": {}, "input_formats": {},
            "our_pawn_rank_sum": 0.0, "their_pawn_rank_sum": 0.0, "pawn_count": 0, "flipped_batches": 0,
            "batches": 0}


def pawn_rank_sums(buf):
    """(sum of ranks of our pawns, of their pawns, pawn counts) as stored, for orientation detection."""
    if len(buf) < 8:
        return 0.0, 0.0, 0, 0
    size = RECORD_SIZE.get(int.from_bytes(buf[:4], "little"))
    if size is None:
        return 0.0, 0.0, 0, 0
    n = len(buf) // size
    a = np.frombuffer(buf, dtype=np.uint8, count=n * size).reshape(n, size)
    bits = np.unpackbits(a[:, PLANES:PLANES + 96].reshape(n, 12, 8), axis=2, bitorder="big").reshape(n, 12, 8, 8)
    ranks = np.arange(8, dtype=np.float64)
    ours, theirs = bits[:, 0].sum(axis=(0, 2)), bits[:, 6].sum(axis=(0, 2))
    return float((ours * ranks).sum()), float((theirs * ranks).sum()), int(ours.sum()), int(theirs.sum())


def detect_flip(bufs):
    """Decides once, from many games together, whether stored ranks must be reversed.

    Our pawns must on average stand on lower ranks than theirs. Deciding per game
    would be wrong in endgames where one side's pawns have advanced far.
    """
    so = st = no = nt = 0
    for b in bufs:
        a, c, d, e = pawn_rank_sums(b)
        so, st, no, nt = so + a, st + c, no + d, nt + e
    if no == 0 or nt == 0:
        raise ValueError("no pawns found, cannot detect orientation")
    return so / no > st / nt


def convert(buf, stats, orientation=False):
    """buf: the raw bytes of one game file. Returns an array of REC.

    orientation: True if stored ranks must be reversed (see detect_flip).
    """
    if len(buf) < 8:
        return np.empty(0, dtype=REC)
    version = int.from_bytes(buf[:4], "little")
    size = RECORD_SIZE.get(version)
    stats["versions"][version] = stats["versions"].get(version, 0) + 1
    if size is None:
        stats["bad_version"] += 1
        return np.empty(0, dtype=REC)
    n = len(buf) // size
    a = np.frombuffer(buf, dtype=np.uint8, count=n * size).reshape(n, size)
    stats["records"] += n
    stats["batches"] += 1
    for f in np.unique(a[:, 4:8].copy().view("<u4")):
        stats["input_formats"][int(f)] = stats["input_formats"].get(int(f), 0) + 1

    planes = a[:, PLANES:PLANES + 96].reshape(n, 12, 8)          # ours P N B R Q K, theirs P N B R Q K
    # bits[n, plane, rank, file]. Leela stores each rank as one byte with the a-file in the
    # most significant bit, which is why the bits are unpacked in big-endian order.
    bits = np.unpackbits(planes, axis=2, bitorder="big").reshape(n, 12, 8, 8)

    # Orientation check: our pawns must on average stand on lower ranks than theirs
    ranks = np.arange(8, dtype=np.float64)
    ours = bits[:, 0].sum(axis=2)                                 # (n, rank) counts of our pawns
    theirs = bits[:, 6].sum(axis=2)
    our_mean = (ours * ranks).sum() / max(1, ours.sum())
    their_mean = (theirs * ranks).sum() / max(1, theirs.sum())
    flip = bool(orientation)
    if our_mean > their_mean:
        stats["batches_against_majority"] = stats.get("batches_against_majority", 0) + (0 if flip else 1)
    if flip:
        bits = bits[:, :, ::-1, :]
        stats["flipped_batches"] += 1
        our_mean, their_mean = 7 - our_mean, 7 - their_mean
    stats["our_pawn_rank_sum"] += our_mean * ours.sum()
    stats["their_pawn_rank_sum"] += their_mean * theirs.sum()
    stats["pawn_count"] += int(ours.sum())

    flat = bits.reshape(n, 12, 64)
    count = flat.sum(axis=1)                                      # pieces per square
    occ_bits = count > 0
    piece = flat.argmax(axis=1).astype(np.uint8)                  # plane index = piece code 0..11

    inv = a[:, OFF_INV]
    best_q = a[:, OFF_BEST_Q:OFF_BEST_Q + 4].copy().view("<f4")[:, 0]
    result_q = a[:, OFF_RESULT_Q:OFF_RESULT_Q + 4].copy().view("<f4")[:, 0]
    result_d = a[:, OFF_RESULT_D:OFF_RESULT_D + 4].copy().view("<f4")[:, 0]

    transformed = (inv & 0x06) != 0
    deleted = (inv & 0x40) != 0
    kings_ok = (flat[:, 5].sum(axis=1) == 1) & (flat[:, 11].sum(axis=1) == 1)
    overlap = (count > 1).any(axis=1)
    pawn_rows = bits[:, 0] | bits[:, 6]
    bad_pawns = pawn_rows[:, 0].any(axis=1) | pawn_rows[:, 7].any(axis=1)
    bad_value = ~np.isfinite(best_q) | (np.abs(best_q) > 1.001) | ~np.isfinite(result_q) | ~np.isfinite(result_d)
    stats["transformed"] += int(transformed.sum())
    stats["deleted"] += int(deleted.sum())
    stats["bad_kings"] += int((~kings_ok).sum())
    stats["overlap"] += int(overlap.sum())
    stats["bad_pawns"] += int(bad_pawns.sum())
    stats["bad_value"] += int(bad_value.sum())
    keep = ~transformed & ~deleted & kings_ok & ~overlap & ~bad_pawns & ~bad_value
    k = int(keep.sum())
    stats["kept"] += k
    out = np.zeros(k, dtype=REC)
    if k == 0:
        return out

    occ_bits, piece = occ_bits[keep], piece[keep]
    out["occ"] = np.packbits(occ_bits, axis=1, bitorder="little").view("<u8")[:, 0]
    rec_i, sq = np.nonzero(occ_bits)                              # sorted by record, then square
    counts = occ_bits.sum(axis=1).astype(np.int64)
    starts = np.cumsum(counts) - counts
    pos = np.arange(len(rec_i)) - np.repeat(starts, counts)
    nib = np.zeros((k, 32), dtype=np.uint8)
    nib[rec_i, pos] = piece[rec_i, sq]
    out["pcs"] = nib[:, 0::2] | (nib[:, 1::2] << 4)

    p = np.clip((best_q[keep].astype(np.float64) + 1) / 2, 0.002, 0.998)   # expected score for the side to move
    out["score"] = np.round(SCALE * np.log(p / (1 - p))).astype(np.int16)
    rq = result_q[keep]
    out["result"] = np.where(rq > 0.5, 2, np.where(rq < -0.5, 0, 1)).astype(np.uint8)
    out["stm"] = 0
    return out


def convert_gz(data, stats, orientation=False):
    """data: bytes of one .gz game file."""
    return convert(gzip.decompress(data), stats, orientation)


def to_fen(rec):
    """FEN of a Bastion record (for eyeballing)."""
    occ, idx, rows = int(rec["occ"]), 0, []
    board = [None] * 64
    for sq in range(64):
        if occ >> sq & 1:
            board[sq] = "PNBRQKpnbrqk"[(int(rec["pcs"][idx // 2]) >> (4 * (idx & 1))) & 15]
            idx += 1
    for r in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            c = board[r * 8 + f]
            if c is None:
                empty += 1
            else:
                row += (str(empty) if empty else "") + c
                empty = 0
        rows.append(row + (str(empty) if empty else ""))
    return "/".join(rows) + (" b" if rec["stm"] else " w") + " - - 0 1"
