"""Bulk conversion of Leela Chess Zero training data into Bastion's format.

Several workers each stream tar files from Leela's server, convert the games,
keep quiet legal positions (using Bastion's filter), and append them to their
own output file. Stops at a time limit or a disk budget.

Usage: python3 kaggle/leela_convert.py <results-folder>
Environment:
  LC0_DIR       run directory on the server (default test91/)
  HOURS         time limit (default 10.5)
  CAP_GB        stop when the output reaches this size (default 17)
  WORKERS       parallel downloads (default 4)
  LC0_LOCAL_TARS  comma-separated local tar files, for testing without the server

Leela's training data is released under the Open Database License (ODbL 1.0).
The list of files used is written to tars.txt for provenance.
"""
import gzip
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from lc0_convert import REC, convert, detect_flip, new_stats  # noqa: E402

BASE = "https://storage.lczero.org/files/training_data/"
OUT = sys.argv[1]
LC0_DIR = os.environ.get("LC0_DIR", "test91/")
HOURS = float(os.environ.get("HOURS", "10.5"))
CAP = float(os.environ.get("CAP_GB", "17")) * 1e9
WORKERS = int(os.environ.get("WORKERS", "4"))
DATA = os.environ.get("DATA", "/kaggle/working/data" if os.path.isdir("/kaggle/working") else "/tmp/bastion-data")
STAMP = os.environ.get("STAMP", time.strftime("%Y%m%d-%H%M", time.gmtime()))
EXE = os.path.join(ROOT, "bastion")
START = time.time()


def listing(url):
    req = urllib.request.Request(url, headers={"User-Agent": "bastion-convert"})
    html = urllib.request.urlopen(req, timeout=120).read().decode(errors="replace")
    return [h for h in re.findall(r'href="([^"]+)"', html) if not h.startswith(("?", "/", "http", "..", "#"))]


def out_size():
    return sum(os.path.getsize(os.path.join(DATA, f)) for f in os.listdir(DATA) if f.startswith(f"leela-{STAMP}-"))


def convert_tar(source, wid):
    """Streams one tar, returns (records read, positions kept after filtering)."""
    if source.startswith("http"):
        req = urllib.request.Request(source, headers={"User-Agent": "bastion-convert"})
        stream = urllib.request.urlopen(req, timeout=300)
    else:
        stream = open(source, "rb")
    stats, parts, head, flip = new_stats(), [], [], None
    with tarfile.open(fileobj=stream, mode="r|") as tf:
        for m in tf:
            if not m.isfile():
                continue
            data = tf.extractfile(m).read()
            if m.name.endswith(".gz"):
                data = gzip.decompress(data)
            if flip is None:
                head.append(data)
                if len(head) >= 40:
                    flip = detect_flip(head)
                    parts += [convert(h, stats, flip) for h in head]
                    head = []
            else:
                parts.append(convert(data, stats, flip))
    if flip is None and head:
        flip = detect_flip(head)
        parts += [convert(h, stats, flip) for h in head]
    if not parts:
        return 0, 0
    raw, kept = f"/tmp/leela-w{wid}.raw.bin", f"/tmp/leela-w{wid}.kept.bin"
    np.concatenate(parts).tofile(raw)
    subprocess.run([EXE, "filter", raw, kept, "80"], capture_output=True, text=True, check=True)
    with open(os.path.join(DATA, f"leela-{STAMP}-{wid}.bin"), "ab") as dst, open(kept, "rb") as src:
        dst.write(src.read())
    n_kept = os.path.getsize(kept) // REC.itemsize
    os.remove(raw)
    os.remove(kept)
    return stats["records"], n_kept


def worker(wid, sources, queue):
    for src in sources:
        if time.time() - START > HOURS * 3600 or out_size() >= CAP:
            break
        name = src.rsplit("/", 1)[-1]
        for attempt in (1, 2):
            try:
                t0 = time.time()
                read, kept = convert_tar(src, wid)
                queue.put((name, read, kept, time.time() - t0, ""))
                break
            except Exception:
                if attempt == 2:
                    queue.put((name, 0, 0, 0.0, traceback.format_exc(limit=2).strip().splitlines()[-1]))
                else:
                    time.sleep(20)
    queue.put(None)


def main():
    os.makedirs(DATA, exist_ok=True)
    local = os.environ.get("LC0_LOCAL_TARS")
    if local:
        sources = local.split(",")
    else:
        tars = sorted(e for e in listing(BASE + LC0_DIR) if e.endswith(".tar"))
        # Spread the files across the whole run, newest first within the spread
        # Files converted by earlier runs are left out, so every run adds new positions.
        used = set()
        skip = os.environ.get("SKIP_FILE", "")
        if skip and os.path.exists(skip):
            used = {line.split()[0] for line in open(skip) if line.strip()}
        fresh = [t for t in tars if t not in used]
        want = int(os.environ.get("MAX_TARS", "1500"))
        step = max(1, len(fresh) // want)
        sources = [BASE + LC0_DIR + t for t in fresh[::-1][::step]]
        print(f"{len(tars)} tar files in {LC0_DIR}; {len(tars) - len(fresh)} already used; "
              f"{len(sources)} selected (every {step})", flush=True)

    queue = mp.Queue()
    procs = [mp.Process(target=worker, args=(i + 1, sources[i::WORKERS], queue)) for i in range(WORKERS)]
    for p in procs:
        p.start()
    done, used, total_read, total_kept, errors, last_print, last_push = 0, [], 0, 0, 0, time.time(), time.time()
    with open(os.path.join(OUT, "tars.txt"), "w") as log:
        # A worker can hang on a stalled download. The main loop therefore never waits more
        # than a minute at a time, and gives up on stragglers 20 minutes after the time limit
        # or the size cap is reached, so the run always ends and Kaggle keeps its output.
        give_up = None
        while done < WORKERS:
            if give_up is None and (time.time() - START > HOURS * 3600 or out_size() >= CAP):
                give_up = time.time() + 1200
            if give_up is not None and time.time() > give_up:
                print("stopping: workers still busy 20 minutes after the limit; ending without them", flush=True)
                break
            try:
                item = queue.get(timeout=60)
            except Exception:
                continue
            if item is None:
                done += 1
                continue
            name, read, kept, secs, err = item
            if err:
                errors += 1
                print(f"ERROR {name}: {err}", flush=True)
                continue
            total_read += read
            total_kept += kept
            log.write(f"{name} {read} {kept}\n")
            log.flush()
            used.append(name)
            if time.time() - last_print > 600 or len(used) <= 4:
                mins = (time.time() - START) / 60
                print(f"progress: {mins:.0f} min, {len(used)} files, {total_kept:,} positions kept "
                      f"({total_kept / max(total_read, 1):.0%} of read), {out_size() / 1e9:.1f} GB", flush=True)
                last_print = time.time()
            if time.time() - last_push > 3600:
                with open(os.path.join(OUT, "progress.txt"), "w") as f:
                    f.write(f"files {len(used)}, positions kept {total_kept}\n")
                subprocess.run(["bash", os.path.join(ROOT, "kaggle", "push.sh"), OUT,
                                f"Progress: leela_convert {STAMP}, {total_kept} positions"])
                last_push = time.time()
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()

    hours = (time.time() - START) / 3600
    lines = [f"# Leela conversion {STAMP}", "",
             f"- source: {BASE + LC0_DIR if not local else 'local test files'}",
             f"- files converted: {len(used)}, errors: {errors}",
             f"- records read: {total_read:,}",
             f"- positions kept (quiet, legal, not in check): {total_kept:,}",
             f"- output size: {out_size() / 1e9:.2f} GB in {DATA} (files leela-{STAMP}-*.bin)",
             f"- time: {hours:.2f} hours, {total_kept / max(hours, 1e-9) / 1e6:.1f} million positions per hour",
             "- licence: Leela Chess Zero training data, Open Database License (ODbL 1.0)"]
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0 if total_kept > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
