"""GPU trainer for Bastion's evaluation network (PyTorch).

Network: (IB x 768 -> H) x 2 -> B outputs, squared clipped ReLU, one accumulator per side's
point of view. The output used for a position depends on its piece count (output buckets).
With IB = 8 input buckets, each side's features depend on where its own king stands, and the
view is mirrored so that king is always on files a-d (same rules as src/nnue.cpp).

Reads the 28-byte records written by "bastion datagen" and tools/lc0_convert.py straight
from disk in large chunks, decodes them on the GPU, and never holds the whole data set in
memory, so it handles hundreds of millions of positions.

Usage:
  python3 tools/train_gpu.py --data '/kaggle/input/**/leela-*.bin' --out leela.nnue \
      --ckpt leela.pt --hidden 512 --buckets 8 --passes 3 --max-seconds 14000
  python3 tools/train_gpu.py --selftest ./bastion --data some.bin      (checks trainer against engine)
"""
import argparse
import glob
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

REC = np.dtype([("occ", "<u8"), ("pcs", "u1", 16), ("score", "<i2"), ("result", "u1"), ("stm", "u1")])
REC_SIZE = REC.itemsize          # 28 bytes
IB = 1                           # input buckets (1 or 8); set with set_inputs()
PAD = 768                        # index of the all-zero padding feature (IB * 768)


def set_inputs(ib):
    global IB, PAD
    assert ib in (1, 8)
    IB, PAD = ib, ib * 768


# King bucket by square for a king on files a-d, as bucketOf() in src/nnue.cpp.
KBUCKET = np.array([[f if r == 0 else (4 if f < 2 else 5) if r == 1 else 6 if r < 4 else 7
                     for f in range(8)] for r in range(8)], dtype=np.int64).reshape(64)


def np_view_index(piece, sq, ksq, view):
    """Feature index for one view, given the square of that view's own king (numpy arrays)."""
    p = piece if view == 0 else (piece + 6) % 12
    s = sq if view == 0 else sq ^ 56
    if IB == 1:
        return p * 64 + s
    k = ksq if view == 0 else ksq ^ 56
    m = (k & 7) >= 4
    s = np.where(m, s ^ 7, s)
    k = np.where(m, k ^ 7, k)
    return KBUCKET[k] * 768 + p * 64 + s
QA, QB = 255, 64                 # quantisation factors of the two layers
TARGET_SCALE = 400.0             # score / 400 through a sigmoid gives the expected result
CLIP = 1.98                      # weight limit that keeps quantised values inside int16


# ---------------------------------------------------------------- numpy reference code
def np_features(recs):
    """Reference decoder: (side-to-move view, other view) index arrays (N, 32) padded with PAD,
    plus the piece count of each record."""
    n = len(recs)
    bits = np.unpackbits(recs["occ"].copy().view(np.uint8).reshape(n, 8), axis=1, bitorder="little")
    rec_i, sq = np.nonzero(bits)
    counts = bits.sum(axis=1).astype(np.int64)
    starts = np.cumsum(counts) - counts
    pos = np.arange(len(rec_i)) - np.repeat(starts, counts)
    nib = np.empty((n, 32), dtype=np.uint8)
    nib[:, 0::2] = recs["pcs"] & 15
    nib[:, 1::2] = recs["pcs"] >> 4
    piece = nib[rec_i, pos].astype(np.int64)
    sq = sq.astype(np.int64)
    wk = np.full(n, 4, dtype=np.int64); bk = np.full(n, 60, dtype=np.int64)
    wk[rec_i[piece == 5]] = sq[piece == 5]
    bk[rec_i[piece == 11]] = sq[piece == 11]
    iw = np.full((n, 32), PAD, dtype=np.int64)
    ib = np.full((n, 32), PAD, dtype=np.int64)
    iw[rec_i, pos] = np_view_index(piece, sq, wk[rec_i], 0)
    ib[rec_i, pos] = np_view_index(piece, sq, bk[rec_i], 1)
    stm = recs["stm"].astype(bool)[:, None]
    return np.where(stm, ib, iw), np.where(stm, iw, ib), counts


def bucket_of(counts, buckets):
    if buckets == 1:
        return np.zeros(len(counts), dtype=np.int64)
    return np.clip((counts - 2) // 4, 0, buckets - 1)


def quantise(w1, b1, w2, b2):
    """Float weights -> the integers the engine uses. w1 (PAD or PAD + 1 rows, H), w2 (B, 2H), b2 (B)."""
    return (np.round(w1[:PAD] * QA).astype("<i2"), np.round(b1 * QA).astype("<i2"),
            np.round(w2 * QB).astype("<i2"), np.round(b2 * QA * QB).astype("<i4"))


QX = QB   # cross weights share the output layer's /QB dequantisation in the engine


def quantise_wx(wx, bx):
    """Pairwise cross weights -> engine ints. wx (B, H), bx (B)."""
    return (np.clip(np.round(wx * QX), -32768, 32767).astype("<i2"),
            np.round(bx * QA * QB).astype("<i4"))


def export_net(path, w1, b1, w2, b2, scale=400, heads=(), wx=None, bx=None):
    """heads: extra outputs as (w, b) pairs shaped like (w2, b2); written as a BST4 file.
    wx/bx: optional pairwise cross weights (B, H) / (B,) -> BST5."""
    q1, qb1, q2, qb2 = quantise(w1, b1, w2, b2)
    bst5 = wx is not None
    with open(path, "wb") as f:
        if bst5 or heads:
            f.write((b"BST5" if bst5 else b"BST4") + struct.pack("<iiiii", q1.shape[1], q2.shape[0], int(scale), IB, len(heads)))
        elif IB == 1:
            f.write(b"BST2" + struct.pack("<iii", q1.shape[1], q2.shape[0], int(scale)))
        else:
            f.write(b"BST3" + struct.pack("<iiii", q1.shape[1], q2.shape[0], int(scale), IB))
        f.write(q1.tobytes()); f.write(qb1.tobytes()); f.write(q2.tobytes()); f.write(qb2.tobytes())
        for hw, hb in heads:
            _, _, qh, qhb = quantise(w1, b1, hw, hb)
            f.write(qh.tobytes()); f.write(qhb.tobytes())
        if bst5:
            qx, qbx = quantise_wx(wx, bx)
            f.write(qx.tobytes()); f.write(qbx.tobytes())


def np_engine_eval(recs, w1, b1, w2, b2, scale=400, wx=None, bx=None):
    """Bit-exact copy of NN::evaluate in src/nnue.cpp, on quantised weights."""
    q1, qb1, q2, qb2 = quantise(w1, b1, w2, b2)
    q1p = np.vstack([q1.astype(np.int64), np.zeros((1, q1.shape[1]), dtype=np.int64)])
    xs, xn, counts = np_features(recs)
    k = bucket_of(counts, q2.shape[0])
    h = q1.shape[1]
    a = np.clip(q1p[xs].sum(axis=1) + qb1, 0, QA)
    b = np.clip(q1p[xn].sum(axis=1) + qb1, 0, QA)
    w = q2[k].astype(np.int64)
    total = (a * w[:, :h] * a + b * w[:, h:] * b).sum(axis=1)
    if wx is not None:
        qx, qbx = quantise_wx(wx, bx)
        xk = qx[k].astype(np.int64)
        h2 = h // 2
        cross = (a[:, :h2] * a[:, h2:] * xk[:, :h2] + b[:, :h2] * b[:, h2:] * xk[:, h2:]).sum(axis=1)
        total = total + cross
        qb2e = qb2[k].astype(np.int64) + qbx[k].astype(np.int64)
    else:
        qb2e = qb2[k].astype(np.int64)
    inner = np.sign(total) * (np.abs(total) // QA)                          # C++ division truncates
    v = (inner + qb2e) * int(scale)
    return (np.sign(v) * (np.abs(v) // (QA * QB))).astype(np.int64)      # C++ division truncates


# ---------------------------------------------------------------- data
class Chunks:
    """Yields shuffled groups of raw records. Each group mixes several chunks taken from
    different places in the data, so one batch never comes from a single stretch of games."""

    def __init__(self, files, chunk, group, skip_head, seed, eg_oversample=1):
        self.files, self.chunk, self.group, self.eg_oversample = files, chunk, group, eg_oversample
        self.rng = np.random.default_rng(seed)
        self.pieces = []
        for f in files:
            n = os.path.getsize(f) // REC_SIZE
            for start in range(skip_head, n, chunk):
                self.pieces.append((f, start, min(chunk, n - start)))
        self.total = sum(p[2] for p in self.pieces)

    @staticmethod
    def read(piece):
        f, start, count = piece
        with open(f, "rb") as fh:
            fh.seek(start * REC_SIZE)
            raw = np.frombuffer(fh.read(count * REC_SIZE), dtype=np.uint8)
        return raw[: len(raw) // REC_SIZE * REC_SIZE].reshape(-1, REC_SIZE)

    def one_pass(self):
        order = self.rng.permutation(len(self.pieces))
        groups = [order[i:i + self.group] for i in range(0, len(order), self.group)]
        nxt = {}

        def load(i):
            raw = np.concatenate([self.read(self.pieces[j]) for j in groups[i]])
            st = threat_arrays(raw, THREATS) if THREATS else None
            tt = threat_arrays(raw, TEACHER["cfg"]) if TEACHER and TEACHER["cfg"] else None
            if self.eg_oversample > 1:
                eg = np.unpackbits(raw[:, :8], axis=1).sum(axis=1) <= 12
                if eg.any():
                    raw = np.concatenate([raw] + [raw[eg]] * (self.eg_oversample - 1))
                    def repeat(x):
                        if x is None: return None
                        tw, tb = x
                        return (np.concatenate([tw] + [tw[eg]] * (self.eg_oversample - 1)),
                                np.concatenate([tb] + [tb[eg]] * (self.eg_oversample - 1)))
                    st, tt = repeat(st), repeat(tt)
            if st is None and tt is None:
                nxt[i] = raw
            else:
                sw, sb = st if st is not None else (None, None)
                tw, tb = tt if tt is not None else (None, None)
                nxt[i] = (raw, sw, sb, tw, tb)   # threat features computed while the GPU works

        t = threading.Thread(target=load, args=(0,)); t.start()
        for i in range(len(groups)):
            t.join()
            cur = nxt.pop(i)
            if i + 1 < len(groups):
                t = threading.Thread(target=load, args=(i + 1,)); t.start()   # read ahead
            yield cur


def expand_files(patterns):
    files = []
    for p in patterns:
        files += sorted(glob.glob(p, recursive=True))
    files = [f for f in dict.fromkeys(files) if os.path.getsize(f) >= REC_SIZE]
    return files


# ---------------------------------------------------------------- threat inputs (experimental)
THREAT_CAP = {"A": 64, "B": 64, "C": 24, "D": 24, "E": 8, "R": 64}
THREATS = None   # set by setup_threats: dict(lib, mask, count, maxper)


def append_threat_table(path, wt, count, mask, thr2=False):
    """Appends the threat rows and a footer to a network file; the engine finds the table by the footer."""
    clipped = np.clip(wt[:count], -CLIP, CLIP)
    if thr2:
        q = np.round(clipped * (QA / 4.0)).astype("<i1")
        magic = b"THR2"
    else:
        q = np.round(clipped * QA).astype("<i2")
        magic = b"THR1"
    with open(path, "ab") as f:
        f.write(q.tobytes())
        f.write(magic + struct.pack("<iii", int(mask), int(count), int(wt.shape[1])))


def fold_wt(W):
    """Folds virtual threat factorization tables (if present) into the concrete wt matrix."""
    wt = W["wt"].copy()
    if "wt_a_type" in W:
        wt[:9216] = (wt[:9216].reshape(12, 12, 64, -1) + W["wt_a_type"][:, :, None, :]).reshape(9216, -1)
    if "wt_e_type" in W and THREATS and THREATS["hasE"]:
        e_off = THREATS["offE"]
        wt[e_off:e_off + 1536] = (wt[e_off:e_off + 1536].reshape(12, 64, 2, -1) + W["wt_e_type"][:, None, :, :]).reshape(1536, -1)
    return np.clip(wt, -CLIP, CLIP)


def load_threat_lib():
    """Loads (building if needed) the C++ threat-feature code shared with the engine."""
    import ctypes
    lib_path = os.environ.get("BASTION_THREATS_LIB", "/tmp/libthreats.so")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    srcs = [os.path.join(src, f) for f in ("threats.cpp", "threats.h", "bitboard.cpp", "bitboard.h", "types.h")]
    if not os.path.exists(lib_path) or max(os.path.getmtime(f) for f in srcs) > os.path.getmtime(lib_path):
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-DNDEBUG",
                        os.path.join(src, "threats.cpp"), os.path.join(src, "bitboard.cpp"), "-o", lib_path], check=True)
    return ctypes.CDLL(lib_path)


def threat_cfg(mask, lib=None, letters=""):
    """Feature-extraction configuration for a threat mask (same cap as src/threatnet.cpp)."""
    lib = lib or load_threat_lib()
    count = lib.bastion_threat_count(mask)
    maxper = min(160, sum(THREAT_CAP[c] for i, c in enumerate("ABCDER") if mask & (1 << i)))
    hasA = (mask & 1) != 0
    hasE = (mask & 16) != 0
    # Group offsets follow the bit order; count(submask) is the summed size of its groups.
    offE = lib.bastion_threat_count(mask & 15) if hasE else -1
    offR = lib.bastion_threat_count(mask & 31) if (mask & 32) else -1
    return dict(lib=lib, mask=mask, count=count, maxper=maxper,
                hasA=hasA, hasE=hasE, offE=offE, offR=offR)


def setup_threats(letters):
    global THREATS
    mask = sum(1 << "ABCDER".index(c) for c in letters.upper())
    THREATS = threat_cfg(mask)
    print(f"threat inputs {letters.upper()}: {THREATS['count']} features, up to {THREATS['maxper']} per position",
          flush=True)


def threat_arrays(raw_np, T=None, threads=4):
    """(N, 28) uint8 records -> White-view and Black-view feature lists (N, maxper) int32."""
    import ctypes
    T = T or THREATS
    n = len(raw_np)
    raw_np = np.ascontiguousarray(raw_np)
    tw = np.empty((n, T["maxper"]), np.int32); tb = np.empty((n, T["maxper"]), np.int32)
    P = ctypes.POINTER
    def run(a, b):
        T["lib"].bastion_threats(raw_np[a:b].ctypes.data_as(P(ctypes.c_uint8)), b - a, T["maxper"], T["mask"],
                                 tw[a:b].ctypes.data_as(P(ctypes.c_int32)), tb[a:b].ctypes.data_as(P(ctypes.c_int32)))
    step = (n + threads - 1) // threads
    ts = [threading.Thread(target=run, args=(i, min(n, i + step))) for i in range(0, n, step)]
    for t in ts: t.start()
    for t in ts: t.join()
    return tw, tb


# ---------------------------------------------------------------- distillation teacher
TEACHER = None   # set by load_teacher: dict(path, P, cfg, hidden, buckets, ib)


def read_nnue(path, torch, device, load_heads=False):
    with open(path, "rb") as f:
        data = f.read()
    magic = data[:4]
    bst5 = magic == b"BST5"
    if bst5 or magic == b"BST4":
        h, nb, sc, tib, nh = struct.unpack_from("<iiiii", data, 4); off = 24
    elif magic == b"BST3":
        h, nb, sc, tib = struct.unpack_from("<iiii", data, 4); nh = 0; off = 20
    elif magic == b"BST2":
        h, nb, sc = struct.unpack_from("<iii", data, 4); tib = 1; nh = 0; off = 16
    elif magic == b"BSTN":
        (h,) = struct.unpack_from("<i", data, 4); nb, sc, tib, nh, off = 1, 400, 1, 0, 8
    else:
        raise ValueError(f"unknown network format {magic!r}")
    rows = 768 * tib
    end = len(data)
    if end >= 16 and data[-16:-12] in (b"THR1", b"THR2"):
        end -= 16

    def take(dtype, count):
        nonlocal off
        arr = np.frombuffer(data, dtype=dtype, count=count, offset=off)
        off += arr.nbytes
        return arr

    q1 = take("<i2", rows * h).reshape(rows, h)
    qb1 = take("<i2", h)
    q2 = take("<i2", nb * 2 * h).reshape(nb, 2 * h)
    qb2 = take("<i4", nb)
    deq = lambda a, div: torch.from_numpy(a.astype(np.float32) / div).to(device)
    P = {
        "w1": torch.cat([deq(q1, QA), torch.zeros(1, h, device=device)], dim=0),
        "b1": deq(qb1, QA),
        "w2": deq(q2, QB),
        "b2": torch.from_numpy(qb2.astype(np.float32) / (QA * QB)).to(device),
    }
    for x in range(nh):
        qhx = take("<i2", nb * 2 * h).reshape(nb, 2 * h)
        qhbx = take("<i4", nb)
        if load_heads and x < 2:
            wname, bname = ("wd", "bd") if x == 0 else ("wu", "bu")
            P[wname] = deq(qhx, QB)
            P[bname] = torch.from_numpy(qhbx.astype(np.float32) / (QA * QB)).to(device)
    if bst5:
        qx = take("<i2", nb * h).reshape(nb, h)
        qbx = take("<i4", nb)
        P["wx"] = torch.from_numpy(qx.astype(np.float32) / QX).to(device)
        P["bx"] = torch.from_numpy(qbx.astype(np.float32) / (QA * QB)).to(device)
    cfg = None
    if end < len(data):
        foot = data[-16:]
        mask, count, th = struct.unpack_from("<iii", foot, 4)
        if th != h:
            raise ValueError(f"teacher threat table hidden {th} != network hidden {h}")
        elem = 2 if foot[:4] == b"THR1" else 1
        table_start = end - count * h * elem
        if table_start != off:
            raise ValueError(f"teacher threat table offset {table_start} != expected {off}")
        q = np.frombuffer(data, dtype="<i2" if elem == 2 else "<i1", count=count * h, offset=table_start).reshape(count, h)
        wt = q.astype(np.float32) * ((1.0 / QA) if elem == 2 else (4.0 / QA))
        P["wt"] = torch.from_numpy(np.vstack([wt, np.zeros((1, h), np.float32)])).to(device)
        cfg = threat_cfg(mask)
        if cfg["count"] != count:
            raise ValueError(f"teacher feature count {count} != {cfg['count']} for mask {mask}")
    return dict(P=P, cfg=cfg, hidden=h, buckets=nb, ib=tib, heads=nh)


def load_teacher(path, torch, device):
    """Reads a trained network (including its THR1/THR2 table) as a frozen distillation teacher."""
    global TEACHER
    info = read_nnue(path, torch, device, load_heads=False)
    if info["ib"] != IB:
        raise ValueError(f"teacher input buckets {info['ib']} != student input buckets {IB}")
    TEACHER = dict(path=path, P=info["P"], cfg=info["cfg"], hidden=info["hidden"], buckets=info["buckets"], ib=info["ib"])
    print(f"distill teacher {os.path.basename(path)}: hidden {info['hidden']}, buckets {info['buckets']}, "
          f"threats {('mask ' + str(info['cfg']['mask'])) if info['cfg'] else 'none'}", flush=True)


def teacher_forward(torch, xs, xn, counts, ts=None, tn=None):
    T = TEACHER
    with torch.no_grad():
        tb = ((counts - 2) // 4).clamp(0, T["buckets"] - 1) if T["buckets"] > 1 else torch.zeros_like(counts)
        return forward(torch, T["P"], xs, xn, tb, ts=ts, tn=tn)


def distill_target(torch, tout, score, result, args):
    tg = torch.sigmoid(tout)
    if args.distill_wdl > 0:
        tg = (1 - args.distill_wdl) * tg + args.distill_wdl * target_of(torch, score, result, args.wdl)
    return tg


# ---------------------------------------------------------------- torch code
def build(torch, hidden, buckets, device, seed=1, heads=0, factorize=True, distill=False, pairwise=False):
    g = torch.Generator().manual_seed(seed)
    w1 = (torch.randn(PAD + 1, hidden, generator=g) * 0.1)
    w1[PAD] = 0
    params = {
        "w1": w1,
        "b1": torch.zeros(hidden),
        "w2": torch.randn(buckets, 2 * hidden, generator=g) * 0.1,
        "b2": torch.zeros(buckets),
    }
    # Extra outputs: draw chance (logit) and the expected error of the main output.
    if THREATS:
        params["wt"] = torch.zeros(THREATS["count"] + 1, hidden)   # starts at zero: the plain net
        if factorize:
            if THREATS["hasA"]:
                params["wt_a_type"] = torch.zeros(12, 12, hidden)
            if THREATS["hasE"]:
                params["wt_e_type"] = torch.zeros(12, 2, hidden)
    if distill:
        # A distilled small net has one extra output: its expected error against the big net.
        if heads >= 1:
            params["wu"] = torch.randn(buckets, 2 * hidden, generator=g) * 0.01
            params["bu"] = torch.zeros(buckets)
    else:
        if heads >= 1:
            params["wd"] = torch.randn(buckets, 2 * hidden, generator=g) * 0.01
            params["bd"] = torch.zeros(buckets)
        if heads >= 2:
            params["wu"] = torch.randn(buckets, 2 * hidden, generator=g) * 0.01
            params["bu"] = torch.zeros(buckets)
    if pairwise:
        # BST5 cross-neuron weights; zero init lets them grow from the quadratic solution.
        params["wx"] = torch.zeros(buckets, hidden)
        params["bx"] = torch.zeros(buckets)
    return {k: v.to(device).requires_grad_(True) for k, v in params.items()}


def decode(torch, raw, buckets):
    """raw: uint8 tensor (N, 28) on the device. Returns side-to-move indices, other-side indices
    (both (N, 64), PAD on empty squares), output bucket, search score, game result."""
    dev = raw.device
    r = raw.long()
    shifts = torch.arange(8, device=dev)
    bits = ((r[:, :8, None] >> shifts) & 1).reshape(-1, 64)            # square = byte * 8 + bit
    count = bits.sum(dim=1)
    order = (torch.cumsum(bits, dim=1) - 1).clamp(0, 31)               # which piece of the record
    pcs = r[:, 8:24]
    nib = torch.stack([pcs & 15, pcs >> 4], dim=2).reshape(-1, 32)     # low nibble first
    piece = torch.gather(nib, 1, order)
    sq = torch.arange(64, device=dev)[None, :]
    occupied = bits.bool()
    pad = torch.full_like(piece, PAD)
    if IB == 1:
        fw = torch.where(occupied, piece * 64 + sq, pad)
        fb = torch.where(occupied, ((piece + 6) % 12) * 64 + (sq ^ 56), pad)
    else:
        kb = torch.tensor(KBUCKET, device=dev)
        def ksq(code):                                                 # king square, 4 / 60 if none
            m = occupied & (piece == code)
            return torch.where(m.any(dim=1), m.long().argmax(dim=1), torch.full_like(count, 4 if code == 5 else 60))
        def view(p, s, k):                                             # k: (N,) own king square, in view
            mir = ((k & 7) >= 4)[:, None]
            s = torch.where(mir, s ^ 7, s)
            k = torch.where(mir[:, 0], k ^ 7, k)
            return kb[k][:, None] * 768 + p * 64 + s
        fw = torch.where(occupied, view(piece, sq.expand_as(piece), ksq(5)), pad)
        fb = torch.where(occupied, view((piece + 6) % 12, (sq ^ 56).expand_as(piece), ksq(11) ^ 56), pad)
    score = r[:, 24] | (r[:, 25] << 8)
    score = torch.where(score >= 32768, score - 65536, score).float()  # signed 16-bit, little endian
    result = r[:, 26].float()
    stm = r[:, 27].bool()[:, None]
    xs = torch.where(stm, fb, fw)
    xn = torch.where(stm, fw, fb)
    if buckets == 1:
        bucket = torch.zeros_like(count)
    else:
        bucket = ((count - 2) // 4).clamp(0, buckets - 1)
    return xs, xn, bucket, score, result


def mirror(torch, idx):
    """Flips the board left to right (valid because the network ignores castling rights).
    Only used with one input bucket: with king buckets the view is already mirrored."""
    flipped = (idx & ~7) | (7 - (idx & 7))
    return torch.where(idx == PAD, idx, flipped)


def effective_wt(torch, P):
    wt = P["wt"]
    if "wt_a_type" in P:
        a = (wt[:9216].view(12, 12, 64, -1) + P["wt_a_type"][:, :, None, :]).reshape(9216, -1)
        wt = torch.cat([a, wt[9216:]], dim=0)
    if "wt_e_type" in P and THREATS and THREATS["hasE"]:
        e_off = THREATS["offE"]
        e = (wt[e_off:e_off + 1536].view(12, 64, 2, -1) + P["wt_e_type"][:, None, :, :]).reshape(1536, -1)
        wt = torch.cat([wt[:e_off], e, wt[e_off + 1536:]], dim=0)
    return wt


def forward(torch, P, xs, xn, bucket, all_heads=False, ts=None, tn=None):
    F = torch.nn.functional
    a = F.embedding_bag(xs, P["w1"], mode="sum", padding_idx=PAD) + P["b1"]
    b = F.embedding_bag(xn, P["w1"], mode="sum", padding_idx=PAD) + P["b1"]
    if ts is not None:
        wt = effective_wt(torch, P)
        pad_t = wt.shape[0] - 1
        a = a + F.embedding_bag(ts, wt, mode="sum", padding_idx=pad_t)
        b = b + F.embedding_bag(tn, wt, mode="sum", padding_idx=pad_t)
    a = a.clamp(0, 1); b = b.clamp(0, 1)
    hcat = torch.cat([a * a, b * b], dim=1)
    pick = lambda h, w, bias: (h @ P[w].t() + P[bias]).gather(1, bucket[:, None]).squeeze(1)
    out = pick(hcat, "w2", "b2")
    if "wx" in P:
        # BST5 pairwise cross terms: a[i]*a[i+H/2] and b[i]*b[i+H/2], H/2 weights each.
        h2 = a.shape[1] // 2
        cross = torch.cat([a[:, :h2] * a[:, h2:], b[:, :h2] * b[:, h2:]], dim=1)
        out = out + pick(cross, "wx", "bx")
    if not all_heads:
        return out
    # The extra outputs read the hidden layer but do not train it: run D showed that letting them
    # shape it made the main score worse (validation 0.01556 against 0.01525).
    hd = hcat.detach()
    return out, (pick(hd, "wd", "bd") if "wd" in P else None), (pick(hd, "wu", "bu") if "wu" in P else None)


def head_pairs(W):
    if "wd" in W:
        return [(W[w], W[b]) for w, b in (("wd", "bd"), ("wu", "bu")) if w in W]
    if "wu" in W:           # distilled small net: head 0 is the uncertainty head
        return [(W["wu"], W["bu"])]
    return []


def target_of(torch, score, result, wdl):
    return (1 - wdl) * torch.sigmoid(score / TARGET_SCALE) + wdl * result / 2


def to_numpy(P):
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in P.items()}


def wx_pair(W):
    return (W["wx"], W["bx"]) if "wx" in W else (None, None)


def selftest(torch, engine, files, device, hidden=64, pairwise=False):
    """Checks that this trainer and the engine agree, before any GPU time is spent."""
    recs = np.fromfile(files[0], dtype=REC, count=20000)
    raw = torch.from_numpy(recs.view(np.uint8).reshape(-1, REC_SIZE).copy()).to(device)
    ok = True

    # 1. GPU decoder against the reference decoder
    xs, xn, bucket, score, result = decode(torch, raw, 8)
    rs, rn, counts = np_features(recs)
    same = (np.array_equal(np.sort(xs.cpu().numpy(), axis=1)[:, :32], np.sort(rs, axis=1))
            and np.array_equal(np.sort(xn.cpu().numpy(), axis=1)[:, :32], np.sort(rn, axis=1))
            and np.array_equal(bucket.cpu().numpy(), bucket_of(counts, 8))
            and np.array_equal(score.cpu().numpy().astype(np.int64), recs["score"].astype(np.int64))
            and np.array_equal(result.cpu().numpy().astype(np.int64), recs["result"].astype(np.int64)))
    print("selftest decode:", "ok" if same else "MISMATCH"); ok &= same

    # 2. exported network in the engine against the bit-exact reference, and against the float model
    P = build(torch, hidden, 8, device, seed=7, heads=2, pairwise=pairwise)
    with torch.no_grad():
        P["b1"] += 0.3; P["b2"] += torch.linspace(-0.2, 0.2, 8, device=device)
        if pairwise: P["wx"] += torch.randn_like(P["wx"]) * 0.05   # mixed signs: quantisation errors cancel
    W = to_numpy(P)
    with torch.no_grad():
        P["bd"] += 0.2; P["wu"] += 0.02
    W = to_numpy(P)
    st_path = os.path.join(tempfile.gettempdir(), "selftest.nnue")
    wx, bx = wx_pair(W)
    export_net(st_path, W["w1"], W["b1"], W["w2"], W["b2"], 400, head_pairs(W), wx, bx)
    n = min(2000, len(recs))
    rows = np.array([[int(v) for v in line.split()] for line in
                     subprocess.run([engine, "nneval", st_path, files[0], str(n)],
                                    capture_output=True, text=True).stdout.splitlines()
                     if line.strip() and all(v.lstrip("-").isdigit() for v in line.split())][-n:], dtype=np.int64)
    eng = rows[:, 0] if rows.ndim == 2 and rows.shape[1] == 3 else np.zeros(0)
    ref = np_engine_eval(recs[:n], W["w1"], W["b1"], W["w2"], W["b2"], 400, wx, bx)
    exact = len(eng) == n and np.array_equal(eng, ref)
    for col, (hw, hb) in enumerate(head_pairs(W), start=1):
        exact = exact and np.array_equal(rows[:, col], np_engine_eval(recs[:n], W["w1"], W["b1"], hw, hb, 400))
    print("selftest engine vs integer reference:", "ok" if exact else "MISMATCH"); ok &= exact
    with torch.no_grad():
        flt = (forward(torch, P, xs[:n], xn[:n], bucket[:n]) * 400).cpu().numpy()
    err = float(np.median(np.abs(flt - ref)))
    # Rounding the weights to integers adds an error that grows with the width of the layer:
    # about 4 at width 64 with these test weights, so allow 12 scaled by sqrt(width / 64).
    # Pairwise cross terms add H/2 products of two noisy activations, roughly doubling the
    # quantization noise, so the bound is doubled. (The exact check above is what matters;
    # this only catches a wrong scale.)
    tol = 12 * (hidden / 64) ** 0.5 * (2 if pairwise else 1)
    close = err < tol
    print(f"selftest float model vs engine: median difference {err:.2f} centipawns",
          "ok" if close else "TOO LARGE"); ok &= close

    # 2b. a small network (BST4 with heads) in the engine's SmallNN loader
    Ps = build(torch, 64, 8, device, seed=11, heads=2, factorize=False)
    with torch.no_grad():
        Ps["b1"] += 0.2
        Ps["bd"] += 0.1
        Ps["wu"] += 0.02
    Sw = to_numpy(Ps)
    sp_path = os.path.join(tempfile.gettempdir(), "selftest.small.nnue")
    export_net(sp_path, Sw["w1"], Sw["b1"], Sw["w2"], Sw["b2"], 400, head_pairs(Sw))
    srows = np.array([[int(v) for v in line.split()] for line in
                      subprocess.run([engine, "smalleval", sp_path, files[0], str(n)],
                                     capture_output=True, text=True).stdout.splitlines()
                      if line.strip() and all(v.lstrip("-").isdigit() for v in line.split())][-n:], dtype=np.int64)
    seng = srows[:, 0] if srows.ndim == 2 and srows.shape[1] == 3 else np.zeros(0)
    sref = np_engine_eval(recs[:n], Sw["w1"], Sw["b1"], Sw["w2"], Sw["b2"], 400)
    sexact = len(seng) == n and np.array_equal(seng, sref)
    for col, (hw, hb) in enumerate(head_pairs(Sw), start=1):
        sexact = sexact and np.array_equal(srows[:, col], np_engine_eval(recs[:n], Sw["w1"], Sw["b1"], hw, hb, 400))
    print("selftest small net vs integer reference:", "ok" if sexact else "MISMATCH"); ok &= sexact

    # 3. mirrored positions keep their piece counts and stay inside the feature range
    if IB > 1:
        rng = bool((xs <= PAD).all() and (xs >= 0).all() and (xn <= PAD).all())
        print("selftest feature range:", "ok" if rng else "MISMATCH"); ok &= rng
        return ok
    m = mirror(torch, xs)
    good = bool(((m == PAD) == (xs == PAD)).all() and (m <= PAD).all() and (m >= 0).all()
                and torch.equal(mirror(torch, m), xs))
    print("selftest mirror:", "ok" if good else "MISMATCH"); ok &= good
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="files or glob patterns")
    ap.add_argument("--out", default="net.nnue")
    ap.add_argument("--ckpt", default="", help="float checkpoint to write (and resume from with --init)")
    ap.add_argument("--init", default="", help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--in-buckets", type=int, default=1, help="king buckets: 1 (none) or 8")
    ap.add_argument("--heads", type=int, default=0, help="extra outputs: 0, 1 (draw chance) or 2 (and uncertainty)")
    ap.add_argument("--passes", type=float, default=3.0, help="how many times to go through the data")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--lr-end", type=float, default=0.00003)
    ap.add_argument("--wdl", type=float, default=0.25, help="weight of the game result in the target")
    ap.add_argument("--chunk", type=int, default=2_000_000, help="records per chunk read from disk")
    ap.add_argument("--group", type=int, default=6, help="chunks mixed together before batching")
    ap.add_argument("--val", type=int, default=100_000, help="records held out at the head of each file")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--scale", type=int, default=400, help="output scale written into the net file")
    ap.add_argument("--export-only", action="store_true", help="write --out from --init and exit")
    ap.add_argument("--selftest", default="", help="path to the engine; run the checks and exit")
    ap.add_argument("--threats", default="", help="experimental threat inputs: any of A B C D E R (see src/threats.h)")
    ap.add_argument("--thr2", action="store_true", help="export threat table as int8 (THR2) instead of int16 (THR1)")
    ap.add_argument("--no-factorize", action="store_true", help="disable virtual threat feature factorization")
    ap.add_argument("--loss-pow", type=float, default=2.6, help="WDL loss exponent (default 2.6; 2.0 = MSE)")
    ap.add_argument("--eg-oversample", type=int, default=1, help="repeat low-piece endgame records (<=12 pcs) N times")
    ap.add_argument("--distill", default="", help="teacher .nnue (with optional THR1/THR2 table) to distil into this net")
    ap.add_argument("--distill-wdl", type=float, default=0.0, help="blend this weight of the data target into the teacher target")
    ap.add_argument("--pairwise", action="store_true", help="BST5: add H/2 pairwise cross terms per side to the output")
    args = ap.parse_args()

    import torch
    set_inputs(args.in_buckets)
    init_nnue = None
    if args.init:   # a checkpoint or .nnue file decides its own input layout
        if args.init.endswith(".nnue"):
            init_nnue = read_nnue(args.init, torch, "cpu", load_heads=True)
            set_inputs(init_nnue["ib"])
        else:
            rows = torch.load(args.init, map_location="cpu")["params"]["w1"].shape[0]
            set_inputs((rows - 1) // 768)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.threats:
        setup_threats(args.threats)
        if args.group == 6: args.group = 1 if THREATS["maxper"] > 100 else 2   # the feature lists take host memory
    files = expand_files(args.data)
    if not files:
        print("no data files found for", args.data); sys.exit(1)
    print(f"device {device}, torch {torch.__version__}, {len(files)} data files", flush=True)

    if args.selftest:
        sys.exit(0 if selftest(torch, args.selftest, files, device, args.hidden, args.pairwise) else 1)

    if args.export_only:
        ck = torch.load(args.init, map_location="cpu")
        W = {k: v.numpy().astype(np.float32) for k, v in ck["params"].items()}
        wx, bx = wx_pair(W)
        export_net(args.out, W["w1"], W["b1"], W["w2"], W["b2"], args.scale, head_pairs(W), wx, bx)
        if THREATS and "wt" in W:
            append_threat_table(args.out, fold_wt(W), THREATS["count"], THREATS["mask"], thr2=args.thr2)
        print("saved", args.out, "scale", args.scale, ("THR2" if args.thr2 else ""))
        return

    if args.distill:
        load_teacher(args.distill, torch, device)
    data = Chunks(files, args.chunk, args.group, args.val, seed=1, eg_oversample=args.eg_oversample)
    print(f"{data.total:,} training positions", flush=True)
    val_np = np.concatenate([Chunks.read((f, 0, args.val)) for f in files[:8]])
    val_raw = torch.from_numpy(val_np.copy()).to(device)
    val_s = threat_arrays(val_np, THREATS) if THREATS else None
    val_t = threat_arrays(val_np, TEACHER["cfg"]) if TEACHER and TEACHER["cfg"] else None

    if args.init:
        if init_nnue is not None:
            P = {k: v.to(device).requires_grad_(True) for k, v in init_nnue["P"].items()}
        else:
            ck = torch.load(args.init, map_location=device)
            P = {k: v.to(device).requires_grad_(True) for k, v in ck["params"].items()}
        hidden, buckets = P["w1"].shape[1], P["w2"].shape[0]
        if args.pairwise and "wx" not in P:
            P["wx"] = torch.zeros(buckets, hidden, device=device, requires_grad=True)
            P["bx"] = torch.zeros(buckets, device=device, requires_grad=True)
        print(f"starting from {args.init} (hidden {hidden}, buckets {buckets})")
    else:
        hidden, buckets = args.hidden, args.buckets
        P = build(torch, hidden, buckets, device, heads=args.heads, factorize=not args.no_factorize,
                  distill=bool(args.distill), pairwise=args.pairwise)
    opt = torch.optim.Adam(list(P.values()), lr=args.lr)

    total_steps = max(1, int(data.total * args.passes / args.batch))
    t0 = time.time()

    def progress(step):
        p = step / total_steps
        if args.max_seconds:
            p = max(p, (time.time() - t0) / args.max_seconds)
        return min(p, 1.0)

    def threat_views(raw_rows, tw_np, tb_np):
        tw = torch.from_numpy(np.ascontiguousarray(tw_np)).to(device).long()
        tb = torch.from_numpy(np.ascontiguousarray(tb_np)).to(device).long()
        stm = raw_rows[:, 27].bool()[:, None]
        return torch.where(stm, tb, tw), torch.where(stm, tw, tb)

    def validate():
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_raw), 65536):
                xs, xn, bucket, score, result = decode(torch, val_raw[i:i + 65536], buckets)
                ts = tn = None
                if val_s is not None:
                    ts, tn = threat_views(val_raw[i:i + 65536], val_s[0][i:i + 65536], val_s[1][i:i + 65536])
                out = forward(torch, P, xs, xn, bucket, ts=ts, tn=tn)
                if TEACHER is not None:
                    tts = ttn = None
                    if val_t is not None:
                        tts, ttn = threat_views(val_raw[i:i + 65536], val_t[0][i:i + 65536], val_t[1][i:i + 65536])
                    counts = (xs != PAD).sum(dim=1)
                    tout = teacher_forward(torch, xs, xn, counts, tts, ttn)
                    tg = distill_target(torch, tout, score, result, args)
                else:
                    tg = target_of(torch, score, result, args.wdl)
                tot += float(((torch.sigmoid(out) - tg) ** 2).sum())
                n += len(xs)
        return tot / max(n, 1)

    def save():
        W = to_numpy(P)
        wx, bx = wx_pair(W)
        export_net(args.out, W["w1"], W["b1"], W["w2"], W["b2"], args.scale, head_pairs(W), wx, bx)
        if THREATS:
            append_threat_table(args.out, fold_wt(W), THREATS["count"], THREATS["mask"], thr2=args.thr2)
        if args.ckpt:
            torch.save({"params": {k: v.detach().cpu() for k, v in P.items()}}, args.ckpt)

    step, seen, run, nrun, last_report, done = 0, 0, 0.0, 0, t0, False
    while not done:
        for item in data.one_pass():
            if isinstance(item, tuple):
                raw_np, sw_np, sb_np, tw_np, tb_np = item
            else:
                raw_np = item
                sw_np = sb_np = tw_np = tb_np = None
            raw = torch.from_numpy(raw_np).to(device)
            perm_np = np.random.permutation(len(raw))
            perm = torch.from_numpy(perm_np).to(device)
            for i in range(0, len(raw) - args.batch + 1, args.batch):
                p = progress(step)
                if p >= 1.0:
                    done = True
                    break
                lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1 + np.cos(np.pi * p))
                for gr in opt.param_groups:
                    gr["lr"] = lr
                rows = raw[perm[i:i + args.batch]]
                xs, xn, bucket, score, result = decode(torch, rows, buckets)
                ts = tn = None
                need_sel = THREATS is not None or (TEACHER is not None and TEACHER["cfg"] is not None)
                sel = perm_np[i:i + args.batch] if need_sel else None
                if THREATS:
                    ts, tn = threat_views(rows, sw_np[sel], sb_np[sel])
                elif step & 1 and IB == 1 and TEACHER is None:
                    xs, xn = mirror(torch, xs), mirror(torch, xn)
                out, dl, ul = forward(torch, P, xs, xn, bucket, all_heads=True, ts=ts, tn=tn)
                pr = torch.sigmoid(out)
                tout = None
                if TEACHER is not None:
                    tts = ttn = None
                    if TEACHER["cfg"] is not None:
                        tts, ttn = threat_views(rows, tw_np[sel], tb_np[sel])
                    counts = (xs != PAD).sum(dim=1)
                    tout = teacher_forward(torch, xs, xn, counts, tts, ttn)
                    tg = distill_target(torch, tout, score, result, args)
                else:
                    tg = target_of(torch, score, result, args.wdl)
                diff = (pr - tg).abs()
                loss = (diff * diff).mean() if args.loss_pow == 2.0 else (diff.clamp(min=1e-6) ** args.loss_pow).mean()
                if dl is not None:      # draw chance: was this game drawn?
                    loss = loss + 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(dl, (result == 1).float())
                if ul is not None:      # expected error of the main output, learnt without moving it
                    utarget = ((out - tout).abs().detach() if TEACHER is not None else (pr - tg).abs().detach())
                    loss = loss + 0.1 * ((ul - utarget) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for k in ("w1", "w2", "wd", "wu", "wt", "wt_a_type", "wt_e_type"):
                        if k in P:
                            P[k].clamp_(-CLIP, CLIP)
                    P["w1"][PAD] = 0
                    if "wt" in P:
                        P["wt"][-1] = 0
                step += 1; seen += args.batch
                if step % 50 == 0:
                    run += float(loss); nrun += 1
                if time.time() - last_report > 600:
                    last_report = time.time()
                    print(f"{seen / 1e6:8.1f}M seen  {100 * p:5.1f}%  train {run / max(nrun, 1):.5f}  "
                          f"val {validate():.5f}  lr {lr:.6f}  {seen / (time.time() - t0) / 1e3:.0f}k/s  "
                          f"{(time.time() - t0) / 60:.0f} min", flush=True)
                    run, nrun = 0.0, 0
                    save()
            del raw
            if done:
                break
    print(f"finished: {seen / 1e6:.1f}M positions seen, val {validate():.5f}, "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)
    save()
    print("saved", args.out)


if __name__ == "__main__":
    main()
