"""Leela data probe: downloads a small sample of Leela Chess Zero training data,
converts it with tools/lc0_convert.py, and writes a report that shows whether
the conversion is correct and how fast the pipeline is on this machine.

Usage: python3 kaggle/leela_probe.py <results-folder>
Environment: LC0_LOCAL_TAR=<file> uses a local tar instead of downloading (for testing).
"""
import os
import re
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from lc0_convert import REC, convert, detect_flip, new_stats, to_fen  # noqa: E402

BASE = "https://storage.lczero.org/files/training_data/"
OUT = sys.argv[1]
MAX_GAMES = int(os.environ.get("MAX_GAMES", "3000"))
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "600"))
report = []


def say(line=""):
    print(line, flush=True)
    report.append(line)


def listing(url):
    req = urllib.request.Request(url, headers={"User-Agent": "bastion-probe"})
    html = urllib.request.urlopen(req, timeout=60).read().decode(errors="replace")
    hrefs = re.findall(r'href="([^"]+)"', html)
    return [h for h in hrefs if not h.startswith(("?", "/", "http", "..", "#"))]


def choose_tar():
    """Finds one recent tar file of training games, descending at most two levels."""
    root = listing(BASE)
    say(f"Root listing: {len(root)} entries. First 40: {', '.join(root[:40])}")
    dirs = [d for d in root if d.endswith("/")]
    preferred = [d for d in dirs if any(k in d for k in ("test80", "test91", "test79"))] or dirs
    for d in preferred[::-1] + ([""] if any(x.endswith(".tar") for x in root) else []):
        entries = listing(BASE + d) if d else root
        tars = sorted(e for e in entries if e.endswith(".tar"))
        if not tars:
            sub = [e for e in entries if e.endswith("/")]
            if sub:
                entries2 = listing(BASE + d + sub[-1])
                tars = sorted(sub[-1] + e for e in entries2 if e.endswith(".tar"))
        if tars:
            say(f"Directory '{d}': {len(tars)} tar files. First: {tars[0]}. Last: {tars[-1]}")
            return BASE + d + tars[len(tars) // 2]      # a file from the middle of the run
    raise RuntimeError("no tar files found under " + BASE)


def main():
    local = os.environ.get("LC0_LOCAL_TAR")
    if local:
        url, stream = local, open(local, "rb")
        say(f"Using local file {local}")
    else:
        url = choose_tar()
        req = urllib.request.Request(url, headers={"User-Agent": "bastion-probe"})
        stream = urllib.request.urlopen(req, timeout=120)
        size = stream.headers.get("Content-Length")
        say(f"Sample file: {url}")
        say(f"Full size of that file: {int(size) / 1e6:.0f} MB" if size else "Full size: not reported")

    import gzip
    stats = new_stats()
    parts, games, compressed, raw_bytes, conv_time = [], 0, 0, 0, 0.0
    head, flip = [], None        # the first games are held back to decide the orientation once
    t0 = time.time()
    with tarfile.open(fileobj=stream, mode="r|") as tf:
        for m in tf:
            if not m.isfile():
                continue
            data = tf.extractfile(m).read()
            compressed += len(data)
            t1 = time.time()
            if m.name.endswith(".gz"):
                data = gzip.decompress(data)
            raw_bytes += len(data)
            games += 1
            if games == 1:
                say(f"First member: {m.name}, {len(data)} bytes unpacked, record version {int.from_bytes(data[:4], 'little')}")
            if flip is None:
                head.append(data)
                if len(head) >= 40:
                    flip = detect_flip(head)
                    parts += [convert(h, stats, flip) for h in head]
                    head = []
            else:
                parts.append(convert(data, stats, flip))
            conv_time += time.time() - t1
            if games >= MAX_GAMES or time.time() - t0 > MAX_SECONDS:
                break
    if flip is None and head:
        flip = detect_flip(head)
        parts += [convert(h, stats, flip) for h in head]
    say(f"Stored ranks reversed relative to our convention: {flip}")
    elapsed = time.time() - t0
    recs = np.concatenate(parts) if parts else np.empty(0, dtype=REC)

    say()
    say("## Conversion")
    say(f"- games read: {games}, records: {stats['records']}, kept: {stats['kept']}")
    say(f"- record versions (per game): {stats['versions']}, input formats: {stats['input_formats']}")
    say(f"- skipped: transformed {stats['transformed']}, marked deleted {stats['deleted']}, bad kings {stats['bad_kings']}, "
        f"overlapping pieces {stats['overlap']}, bad pawns {stats['bad_pawns']}, bad values {stats['bad_value']}")
    if stats["pawn_count"]:
        say(f"- orientation: our pawns mean rank {stats['our_pawn_rank_sum'] / stats['pawn_count']:.2f}, "
            f"their pawns {stats['their_pawn_rank_sum'] / stats['pawn_count']:.2f} (0 = our back rank). "
            f"Games whose own pawns pointed the other way (normal in some endgames): "
            f"{stats.get('batches_against_majority', 0)} of {stats['batches']}")
    if len(recs) == 0:
        say("NO POSITIONS CONVERTED")
        return 1

    say()
    say("## Speed")
    say(f"- compressed size per kept position: {compressed / len(recs):.0f} bytes")
    say(f"- download and read: {compressed / 1e6 / max(elapsed - conv_time, 1e-6):.1f} MB/s over {elapsed:.0f} s (includes unpacking the stream)")
    say(f"- conversion: {len(recs) / max(conv_time, 1e-6):,.0f} positions per second on one core")
    per_hour = len(recs) / elapsed * 3600
    say(f"- end to end on one core: {per_hour / 1e6:.1f} million positions per hour, "
        f"so roughly {per_hour * 11 / 1e6:.0f} million in an 11-hour session before parallelising")

    say()
    say("## Labels")
    sc = recs["score"].astype(np.float64)
    say(f"- score (centipawn-like, side to move): mean {sc.mean():.0f}, std {sc.std():.0f}, "
        f"share beyond 1000: {(np.abs(sc) > 1000).mean():.1%}")
    res = np.bincount(recs["result"], minlength=3) / len(recs)
    say(f"- results for the side to move: loss {res[0]:.1%}, draw {res[1]:.1%}, win {res[2]:.1%}")
    pieces = np.array([bin(int(o)).count("1") for o in recs["occ"][:20000]])
    say(f"- pieces on board: mean {pieces.mean():.1f}, min {pieces.min()}, max {pieces.max()}")

    path = os.path.join(OUT, "sample.bin")
    recs[:50000].tofile(path)

    say()
    say("## Check against Bastion")
    root = os.path.join(os.path.dirname(__file__), "..")
    exe = os.path.join(root, "bastion")
    filtered = "/tmp/leela_probe_filtered.bin"
    f = subprocess.run([exe, "filter", path, filtered, "80"], capture_output=True, text=True)
    say("- " + f.stdout.strip().splitlines()[-1])
    # Bastion's own evaluation of the same positions must agree in sign and trend with Leela's
    sample = recs[:3000]
    cmds = "".join(f"position fen {to_fen(r)}\neval\n" for r in sample) + "quit\n"
    ev = subprocess.run([exe], input=cmds, capture_output=True, text=True).stdout
    ours = np.array([int(line.split()[1]) for line in ev.splitlines() if line.startswith("eval ")], dtype=np.float64)
    if len(ours) == len(sample):
        theirs = sample["score"].astype(np.float64)
        corr = np.corrcoef(np.clip(ours, -1500, 1500), np.clip(theirs, -1500, 1500))[0, 1]
        agree = (np.sign(ours[np.abs(theirs) > 150]) == np.sign(theirs[np.abs(theirs) > 150])).mean()
        say(f"- correlation between Leela's score and Bastion's evaluation: {corr:.2f} (should be clearly positive)")
        say(f"- sign agreement where Leela's score is beyond 150: {agree:.1%}")
        say("- VERDICT: " + ("conversion looks correct" if corr > 0.5 and agree > 0.75 else "CHECK NEEDED, agreement is too low"))
    else:
        say(f"- could not evaluate sample ({len(ours)} of {len(sample)} evaluations returned)")

    say()
    say("## Sample positions (ours are White, White to move)")
    step = max(1, len(recs) // 12)
    for r in recs[::step][:12]:
        say(f"- `{to_fen(r)}`  score {int(r['score'])}  result {'loss draw win'.split()[int(r['result'])]}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        say("PROBE FAILED:")
        say(traceback.format_exc())
        code = 1
    with open(os.path.join(OUT, "report.md"), "w") as fh:
        fh.write("# Leela data probe\n\n" + "\n".join(report) + "\n")
    sys.exit(code)
