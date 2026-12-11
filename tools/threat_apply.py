#!/usr/bin/env python3
"""Applies the threat-input changes to a checkout, in place. Safe to run twice.

Every edit must match where expected; if the source has drifted it stops and names the edit.
Nothing is committed: Kaggle jobs run this on their own fresh clone.
Usage: python3 tools/threat_apply.py [threats] [trainer] [jobs] [match]   (default: all)
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def edit(path, old, new, minimum=1, exact=None):
    p = os.path.join(ROOT, path)
    s = open(p).read()
    if new in s:
        print(f"already applied: {path}: {new.strip()[:60]!r}")
        return
    n = s.count(old)
    ok = (n == exact) if exact is not None else (n >= minimum)
    if not ok:
        want = f"exactly {exact}" if exact is not None else f"at least {minimum}"
        sys.exit(f"PATCH FAILED: {path}: expected {want} match(es) of {old.strip()[:80]!r}, found {n}")
    open(p, "w").write(s.replace(old, new))
    print(f"patched: {path}: {new.strip()[:60]!r}")


def threats():
    if "src/threatnet.cpp" in open(os.path.join(ROOT, "Makefile")).read():
        print("already applied: threats integrated in src/ and Makefile")
        return
    edit("Makefile", "src/nnue.cpp src/tune.cpp", "src/nnue.cpp src/tune.cpp src/threatnet.cpp src/threats.cpp", exact=1)
    edit("src/eval.cpp", '#include "eval.h"\n', '#include "eval.h"\n#include "threatnet.h"\n', exact=1)
    edit("src/eval.cpp", "NN::evaluate(pos.acc", "NN::evaluate(ThreatNet::acc(pos)")
    edit("src/eval.cpp", "NN::evaluateHead(pos.acc", "NN::evaluateHead(ThreatNet::acc(pos)", minimum=0)
    edit("src/main.cpp", '#include "eval.h"\n', '#include "eval.h"\n#include "threatnet.h"\n', exact=1)
    edit("src/main.cpp", "NN::load(", "ThreatNet::load(")
    edit("src/main.cpp", "NN::evaluate(p.acc", "NN::evaluate(ThreatNet::acc(p)")
    edit("src/main.cpp", "NN::evaluateHead(p.acc", "NN::evaluateHead(ThreatNet::acc(p)", minimum=0)
    edit("src/threats.cpp", "    initBitboards();\n    int n = 0;",
         "    if (!KnightAttacks[0]) initBitboards();\n    int n = 0;", exact=1)
    # FixedNodes: search a fixed number of nodes per move, for per-node comparisons of networks
    edit("src/main.cpp", "static Searcher searcher;",
         "static Searcher searcher;\nstatic U64 fixedNodes = 0;   // FixedNodes option: nodes per move, ignoring the clock", exact=1)
    edit("src/main.cpp", 'option name Ponder type check default false"',
         'option name Ponder type check default false"\n'
         '                      << "\\noption name FixedNodes type spin default 0 min 0 max 4000000000"', exact=1)
    edit("src/main.cpp", 'else if (name == "Threads")',
         'else if (name == "FixedNodes") { stopSearch(); fixedNodes = std::strtoull(value.c_str(), nullptr, 10); }\n'
         '            else if (name == "Threads")', exact=1)
    edit("src/main.cpp", "    Position root = pos;\n",
         "    if (fixedNodes) { lim.nodes = fixedNodes; lim.softMs = lim.hardMs = -1; lim.dynamic = false; }\n"
         "    Position root = pos;\n", exact=1)


FUNC = '''def append_threat_table(path, wt, count, mask):
    """Appends the threat rows and a footer to a network file; the engine finds the table by the footer."""
    q = np.round(wt[:count] * QA).astype("<i2")
    with open(path, "ab") as f:
        f.write(q.tobytes())
        f.write(b"THR1" + struct.pack("<iii", int(mask), int(count), int(wt.shape[1])))


'''


def trainer():
    if "def append_threat_table" in open(os.path.join(ROOT, "tools", "train_gpu.py")).read():
        print("already applied: trainer integrated in tools/train_gpu.py")
        return
    edit("tools/train_gpu.py", "def setup_threats(letters):", FUNC + "def setup_threats(letters):", exact=1)
    edit("tools/train_gpu.py",
         '        if not THREATS:   # the engine cannot read threat nets yet: checkpoint only\n'
         '            export_net(args.out, W["w1"], W["b1"], W["w2"], W["b2"], args.scale, head_pairs(W))\n',
         '        export_net(args.out, W["w1"], W["b1"], W["w2"], W["b2"], args.scale, head_pairs(W))\n'
         '        if THREATS:\n'
         '            append_threat_table(args.out, W["wt"], THREATS["count"], THREATS["mask"])\n', exact=1)
    edit("tools/train_gpu.py",
         '        export_net(args.out, W["w1"], W["b1"], W["w2"], W["b2"], args.scale, head_pairs(W))\n'
         '        print("saved", args.out, "scale", args.scale)',
         '        export_net(args.out, W["w1"], W["b1"], W["w2"], W["b2"], args.scale, head_pairs(W))\n'
         '        if THREATS and "wt" in W:\n'
         '            append_threat_table(args.out, W["wt"], THREATS["count"], THREATS["mask"])\n'
         '        print("saved", args.out, "scale", args.scale)', exact=1)


def jobs():
    edit("kaggle/jobs/train.sh", '--heads "${HEADS:-0}"', '--heads "${HEADS:-0}" ${THREATS:+--threats $THREATS}')
    edit("kaggle/jobs/train.sh", "--export-only", "--export-only ${THREATS:+--threats $THREATS}")
    edit("kaggle/jobs/net_test.sh", '${AOPTS:+--a-options "$AOPTS"}',
         '${AOPTS:+--a-options "$AOPTS"} ${BOPTS:+--b-options "$BOPTS"}', exact=1)


def match():
    edit("tools/match.py",
         '    ap.add_argument("--a-options", default="", help="UCI options for engine A, as Name=Value,Name=Value")\n',
         '    ap.add_argument("--a-options", default="", help="UCI options for engine A, as Name=Value,Name=Value")\n'
         '    ap.add_argument("--b-options", default="", help="UCI options for engine B")\n', exact=1)
    edit("tools/match.py",
         '    args.a_opts = dict(kv.split("=", 1) for kv in args.a_options.split(",") if "=" in kv)\n',
         '    args.a_opts = dict(kv.split("=", 1) for kv in args.a_options.split(",") if "=" in kv)\n'
         '    args.b_opts = dict(kv.split("=", 1) for kv in args.b_options.split(",") if "=" in kv)\n', exact=1)
    edit("tools/match.py", '    b_opts = {"Hash": 32}\n', '    b_opts = {"Hash": 32, **args.b_opts}\n', exact=1)


GROUPS = {"threats": threats, "trainer": trainer, "jobs": jobs, "match": match}

if __name__ == "__main__":
    for g in sys.argv[1:] or list(GROUPS):
        if g not in GROUPS:
            sys.exit(f"unknown group {g}")
        GROUPS[g]()
    print("overlay applied")
