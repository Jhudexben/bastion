"""Trains Bastion's evaluation network from self-play data.

Network: (768 -> H) x 2 -> 1 with squared clipped ReLU, one accumulator per
side's point of view. Written with numpy and scipy only, so it runs on a CPU
with no deep-learning framework installed.

Usage:
  python3 tools/train.py --data d1.bin d2.bin --out bastion.nnue --hidden 64 --epochs 30
"""
import argparse
import struct
import time

import numpy as np
from scipy.sparse import csr_matrix

REC = np.dtype([("occ", "<u8"), ("pcs", "u1", 16), ("score", "<i2"), ("result", "u1"), ("stm", "u1")])
PAD = 768           # index of an all-zero feature row used for padding
SCALE = 400.0       # network output 1.0 corresponds to 400 centipawns
QA, QB = 255, 64    # quantisation factors for the two layers


def load(paths):
    parts = []
    for p in paths:
        raw = np.fromfile(p, dtype=np.uint8)
        raw = raw[: len(raw) // REC.itemsize * REC.itemsize]   # ignore a half-written last record
        parts.append(raw.view(REC))
    return np.concatenate(parts)


def features(recs):
    """Returns (white-view, black-view) feature index arrays, shape (N, 32), padded with PAD."""
    n = len(recs)
    bits = np.unpackbits(recs["occ"].copy().view(np.uint8).reshape(n, 8), axis=1, bitorder="little")
    rec_i, sq = np.nonzero(bits)                      # sorted by record, then square
    counts = bits.sum(axis=1).astype(np.int64)
    starts = np.cumsum(counts) - counts
    pos = np.arange(len(rec_i)) - np.repeat(starts, counts)
    nib = np.empty((n, 32), dtype=np.uint8)
    nib[:, 0::2] = recs["pcs"] & 15
    nib[:, 1::2] = recs["pcs"] >> 4
    piece = nib[rec_i, pos].astype(np.int32)          # 0..11 = colour * 6 + type
    fw = piece * 64 + sq
    fb = ((piece + 6) % 12) * 64 + (sq ^ 56)
    iw = np.full((n, 32), PAD, dtype=np.int16)
    ib = np.full((n, 32), PAD, dtype=np.int16)
    iw[rec_i, pos] = fw
    ib[rec_i, pos] = fb
    return iw, ib


def to_csr(idx):
    b = idx.shape[0]
    return csr_matrix((np.ones(b * 32, dtype=np.float32), idx.ravel().astype(np.int32),
                       np.arange(0, b * 32 + 1, 32, dtype=np.int32)), shape=(b, PAD + 1))


def mirror(idx):
    """Flips the board left to right (valid because the network ignores castling rights)."""
    out = idx.copy()
    m = out != PAD
    out[m] = (out[m] & ~7) | (7 - (out[m] & 7))
    return out


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads):
        self.t += 1
        for x, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            x -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def forward(xs, xn, w1, b1, w2, b2):
    a_s, a_n = xs @ w1 + b1, xn @ w1 + b1
    c_s, c_n = np.clip(a_s, 0, 1), np.clip(a_n, 0, 1)
    h = w1.shape[1]
    out = (c_s * c_s) @ w2[:h] + (c_n * c_n) @ w2[h:] + b2[0]
    return a_s, a_n, c_s, c_n, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="bastion.nnue")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--wdl", type=float, default=0.25, help="weight of the game result in the target")
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(1)
    recs = load(args.data)
    print(f"{len(recs):,} positions loaded", flush=True)
    iw, ib = features(recs)
    stm = recs["stm"].astype(bool)[:, None]
    xs_all, xn_all = np.where(stm, ib, iw), np.where(stm, iw, ib)
    del iw, ib
    target = ((1 - args.wdl) / (1 + np.exp(-recs["score"].astype(np.float32) / SCALE))
              + args.wdl * recs["result"].astype(np.float32) / 2).astype(np.float32)

    order = rng.permutation(len(recs))
    n_val = max(1000, len(recs) // 50)
    val, train = order[:n_val], order[n_val:]

    h = args.hidden
    w1 = (rng.standard_normal((PAD + 1, h)) * 0.1).astype(np.float32)
    w1[PAD] = 0
    b1 = np.zeros(h, dtype=np.float32)
    w2 = (rng.standard_normal(2 * h) * 0.1).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    opt = Adam([w1, b1, w2, b2], args.lr)

    def loss_on(ids):
        tot = 0.0
        for i in range(0, len(ids), 65536):
            j = ids[i:i + 65536]
            out = forward(to_csr(xs_all[j]), to_csr(xn_all[j]), w1, b1, w2, b2)[4]
            tot += float(np.sum((1 / (1 + np.exp(-out)) - target[j]) ** 2))
        return tot / len(ids)

    t0 = time.time()
    for epoch in range(args.epochs):
        opt.lr = args.lr * (1.0 if epoch < args.epochs * 0.6 else 0.3 if epoch < args.epochs * 0.85 else 0.1)
        rng.shuffle(train)
        run, nb = 0.0, 0
        for i in range(0, len(train) - args.batch + 1, args.batch):
            j = np.sort(train[i:i + args.batch])
            a, b = xs_all[j], xn_all[j]
            if rng.random() < 0.5:
                a, b = mirror(a), mirror(b)
            xs, xn = to_csr(a), to_csr(b)
            a_s, a_n, c_s, c_n, out = forward(xs, xn, w1, b1, w2, b2)
            pred = 1 / (1 + np.exp(-out))
            err = pred - target[j]
            run += float(np.mean(err * err)); nb += 1
            d_out = (2 * err * pred * (1 - pred) / len(j)).astype(np.float32)
            g_w2 = np.concatenate([(c_s * c_s).T @ d_out, (c_n * c_n).T @ d_out])
            d_s = d_out[:, None] * w2[:h] * 2 * c_s * ((a_s > 0) & (a_s < 1))
            d_n = d_out[:, None] * w2[h:] * 2 * c_n * ((a_n > 0) & (a_n < 1))
            g_w1 = np.asarray(xs.T @ d_s + xn.T @ d_n, dtype=np.float32)
            g_w1[PAD] = 0
            opt.step([g_w1, (d_s + d_n).sum(axis=0), g_w2, np.array([d_out.sum()], dtype=np.float32)])
            np.clip(w2, -1.98, 1.98, out=w2)      # keep the output layer inside int16 after scaling
            np.clip(w1, -1.98, 1.98, out=w1)
        print(f"epoch {epoch + 1:3d}  train {run / max(nb, 1):.5f}  val {loss_on(val):.5f}  "
              f"lr {opt.lr:.4f}  {time.time() - t0:.0f}s", flush=True)
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            print("time limit reached, stopping early")
            break

    # Quantise and save: "BSTN", hidden size, W1 (768 x H), b1, W2, b2
    with open(args.out, "wb") as f:
        f.write(b"BSTN" + struct.pack("<i", h))
        f.write(np.round(w1[:PAD] * QA).astype("<i2").tobytes())
        f.write(np.round(b1 * QA).astype("<i2").tobytes())
        f.write(np.round(w2 * QB).astype("<i2").tobytes())
        f.write(struct.pack("<i", int(round(float(b2[0]) * QA * QB))))
    print("saved", args.out)


if __name__ == "__main__":
    main()
