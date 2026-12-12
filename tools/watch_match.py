"""Live visual match & rating dashboard for Bastion chess engine.

Fetches trained NNUE weights from origin/results, compiles static Windows
binaries for Next-Gen Bastion (feat/dataset-and-policy) and Baseline Bastion
(main), auto-detects local Stockfish, and runs timed UCI matches (default
10+0.1) in either a live Tkinter GUI dashboard or headless --smoke mode.

Usage:
  python tools/watch_match.py
  python tools/watch_match.py --opponent stockfish --sf-elo 3190
  python tools/watch_match.py --fetch --build
  python tools/watch_match.py --smoke --games 2
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import chess
import chess.pgn

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"

IS_WIN = os.name == "nt"
EXE_SUFFIX = ".exe" if IS_WIN else ""
NEXTGEN_EXE = BUILD_DIR / f"bastion-nextgen{EXE_SUFFIX}"
BASE_EXE = BUILD_DIR / f"bastion-base{EXE_SUFFIX}"

BIG_NET_NAME = "leela-tr-s160.nnue"
SMALL_NET_NAME = "leela-small-s160.nnue"
BASE_NET_NAME = "bastion-n6.nnue"

BIG_NET_RES = f"train_threats-20261211-014611/nets/{BIG_NET_NAME}"
SMALL_NET_RES = f"train-20261211-213655/nets/{SMALL_NET_NAME}"
BASE_NET_PATH = REPO_ROOT / "nets" / BASE_NET_NAME
DEFAULT_PGN_PATH = BUILD_DIR / "live_matches.pgn"

BASE_CCRL_ANCHOR = 3475
BASE_LICHESS_ANCHOR = 2830
SF_FULL_CCRL_EST = 3640

OPENINGS: List[Tuple[str, str]] = [
    ("Ruy Lopez Morphy", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"),
    ("Sicilian Najdorf Setup", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4"),
    ("Queen's Gambit Declined", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"),
    ("King's Indian Classical", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7"),
    ("French Classical", "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6"),
    ("Caro-Kann Classical", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4"),
    ("English Reversed Sicilian", "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6"),
    ("Reti King's Indian Attack", "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6"),
    ("Petrov Defence", "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6"),
    ("Queen's Indian Defence", "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6"),
    ("Pirc Defence", "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6"),
    ("London vs ...c5", "d2d4 d7d5 g1f3 g8f6 c1f4 c7c5"),
    ("Bishop's Opening", "e2e4 e7e5 f1c4 g8f6 d2d3 f8c5"),
    ("Closed Sicilian", "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6"),
    ("Dutch Leningrad", "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6"),
    ("Alekhine Defence", "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6"),
    ("Slav Defence", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6"),
    ("Italian Giuoco Piano", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"),
    ("English Symmetrical", "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6"),
    ("Scandinavian 3...Qa5", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"),
    ("Nimzo-Indian Rubinstein", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8"),
    ("Grunfeld Exchange", "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5"),
    ("Catalan Closed", "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7"),
    ("Sicilian Taimanov", "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6"),
    ("Sicilian Dragon", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6"),
    ("Sicilian Sveshnikov", "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5"),
    ("Queen's Gambit Accepted", "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6"),
    ("Benoni Modern", "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6"),
    ("Scotch Game", "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6"),
    ("Vienna Game", "e2e4 e7e5 b1c3 g8f6 f2f4 d7d5"),
    ("Semi-Slav Meran", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6 e2e3 b8d7"),
    ("King's Gambit Declined", "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6"),
]


def _win_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WIN else 0


def _git_cmd(args: List[str], check: bool = True, binary: bool = False) -> subprocess.CompletedProcess:
    cmd = ["git", "-C", str(REPO_ROOT)] + args
    return subprocess.run(
        cmd,
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not binary,
        creationflags=_win_flags(),
    )


def discover_gxx() -> Optional[str]:
    on_path = shutil.which("g++")
    if on_path:
        return on_path
    if IS_WIN:
        candidates: List[Path] = []
        winget_root = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
        if winget_root.exists():
            candidates.extend(winget_root.glob("BrechtSanders.WinLibs*/mingw64/bin/g++.exe"))
        candidates.extend([
            Path("C:/msys64/ucrt64/bin/g++.exe"),
            Path("C:/msys64/mingw64/bin/g++.exe"),
            Path("C:/mingw64/bin/g++.exe"),
        ])
        for cand in candidates:
            if cand.exists():
                return str(cand)
    return None


def discover_stockfish(explicit: str = "") -> Optional[Path]:
    def _is_bin(p: Path) -> bool:
        if not p.is_file():
            return False
        return p.suffix.lower() == ".exe" if IS_WIN else ".js" not in p.name.lower()

    if explicit:
        p = Path(explicit)
        if _is_bin(p):
            return p
    on_path = shutil.which("stockfish")
    if on_path:
        p = Path(on_path)
        if _is_bin(p):
            return p
    search_roots = [REPO_ROOT, BUILD_DIR, REPO_ROOT.parent]
    for root in search_roots:
        if not root.exists():
            continue
        pat = "stockfish*.exe" if IS_WIN else "stockfish*"
        for m in root.glob(pat):
            if _is_bin(m):
                return m
        for sub in root.glob("stockfish*"):
            if sub.is_dir():
                for m in sub.rglob(pat):
                    if _is_bin(m):
                        return m
    return None


def fetch_weights(log_cb: Callable[[str], None] = print, do_git_fetch: bool = True) -> Dict[str, Optional[Path]]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if do_git_fetch:
        log_cb("Fetching origin/results...")
        res = _git_cmd(["-c", "http.sslBackend=openssl", "fetch", "origin", "results"], check=False)
        if res.returncode != 0:
            log_cb(f"Warning: git fetch origin results failed ({res.stderr.strip()}); using local refs.")

    big_dst = BUILD_DIR / BIG_NET_NAME
    small_dst = BUILD_DIR / SMALL_NET_NAME
    base_dst = BUILD_DIR / BASE_NET_NAME

    big_check = _git_cmd(["cat-file", "-e", f"origin/results:{BIG_NET_RES}"], check=False)
    if big_check.returncode == 0:
        data = _git_cmd(["show", f"origin/results:{BIG_NET_RES}"], check=True, binary=True).stdout
        big_dst.write_bytes(data)
        (BUILD_DIR / f"bastion-nextgen{EXE_SUFFIX}.nnue").write_bytes(data)
        log_cb(f"Extracted {BIG_NET_NAME} ({len(data) / (1024 * 1024):.2f} MB)")
    elif big_dst.exists():
        shutil.copy2(big_dst, BUILD_DIR / f"bastion-nextgen{EXE_SUFFIX}.nnue")
        log_cb(f"Using cached {BIG_NET_NAME}")
    else:
        raise FileNotFoundError(f"Could not find {BIG_NET_RES} on origin/results and no local cache exists.")

    small_check = _git_cmd(["cat-file", "-e", f"origin/results:{SMALL_NET_RES}"], check=False)
    small_autoload = BUILD_DIR / f"bastion-nextgen{EXE_SUFFIX}.small.nnue"
    if small_check.returncode == 0:
        sdata = _git_cmd(["show", f"origin/results:{SMALL_NET_RES}"], check=True, binary=True).stdout
        small_dst.write_bytes(sdata)
        small_autoload.write_bytes(sdata)
        log_cb(f"Extracted {SMALL_NET_NAME} ({len(sdata) / (1024 * 1024):.2f} MB) — Dual-Net enabled")
    elif small_dst.exists():
        shutil.copy2(small_dst, small_autoload)
        log_cb(f"Using cached {SMALL_NET_NAME} — Dual-Net enabled")
    else:
        small_dst_opt: Optional[Path] = None
        if small_autoload.exists():
            small_autoload.unlink()
        log_cb(f"Note: {SMALL_NET_NAME} not yet on origin/results; Next-Gen will run big threat net alone.")
        small_dst = small_dst_opt  # type: ignore[assignment]

    if BASE_NET_PATH.exists():
        shutil.copy2(BASE_NET_PATH, base_dst)
        shutil.copy2(BASE_NET_PATH, BUILD_DIR / f"bastion-base{EXE_SUFFIX}.nnue")
        log_cb(f"Prepared baseline net {BASE_NET_NAME}")
    else:
        raise FileNotFoundError(f"Missing baseline net {BASE_NET_PATH}")

    return {
        "big": big_dst,
        "small": small_dst if small_dst and small_dst.exists() else None,
        "base": base_dst,
    }


def _compile_worktree(ref: str, wt_dir: Path, src_files: List[str], out_exe: Path, gxx: str, log_cb: Callable[[str], None]) -> None:
    if wt_dir.exists():
        _git_cmd(["worktree", "remove", "--force", str(wt_dir)], check=False)
        if wt_dir.exists():
            shutil.rmtree(wt_dir, ignore_errors=True)
    log_cb(f"Checking out {ref} in temp worktree...")
    _git_cmd(["worktree", "add", "--detach", str(wt_dir), ref], check=True)
    try:
        flags = ["-O3", "-std=c++17", "-march=native", "-DNDEBUG", "-DEXP", "-DTM_NEW", "-pthread"]
        if IS_WIN:
            flags += ["-static", "-Wl,--stack,8388608", "-Wa,-muse-unaligned-vector-move"]
        cmd = [gxx] + flags + [str(wt_dir / "src" / f) for f in src_files] + ["-o", str(out_exe)]
        log_cb(f"Compiling {out_exe.name} from {ref}...")
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=_win_flags())
        if res.returncode != 0:
            raise RuntimeError(f"Compilation failed for {out_exe.name}:\n{res.stdout}")
        log_cb(f"Built {out_exe.name} ({out_exe.stat().st_size / (1024 * 1024):.2f} MB)")
    finally:
        _git_cmd(["worktree", "remove", "--force", str(wt_dir)], check=False)


def build_binaries(log_cb: Callable[[str], None] = print, force: bool = False) -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    gxx = discover_gxx()
    if not gxx:
        raise RuntimeError("Could not locate g++.exe (PATH, WinLibs, or MSYS2).")

    nextgen_srcs = [
        "main.cpp", "bitboard.cpp", "position.cpp", "eval.cpp", "search.cpp",
        "nnue.cpp", "smallnn.cpp", "tune.cpp", "threatnet.cpp", "threats.cpp",
    ]
    base_srcs = [
        "main.cpp", "bitboard.cpp", "position.cpp", "eval.cpp", "search.cpp",
        "nnue.cpp", "tune.cpp", "threatnet.cpp", "threats.cpp",
    ]

    if force or not NEXTGEN_EXE.exists():
        _compile_worktree("feat/dataset-and-policy", BUILD_DIR / "_wt_nextgen", nextgen_srcs, NEXTGEN_EXE, gxx, log_cb)
    else:
        log_cb(f"Using existing {NEXTGEN_EXE.name}")

    if force or not BASE_EXE.exists():
        _compile_worktree("main", BUILD_DIR / "_wt_base", base_srcs, BASE_EXE, gxx, log_cb)
    else:
        log_cb(f"Using existing {BASE_EXE.name}")


def ensure_assets(fetch: bool = False, rebuild: bool = False, log_cb: Callable[[str], None] = print) -> Dict[str, Optional[Path]]:
    need_weights = fetch or not (BUILD_DIR / BIG_NET_NAME).exists() or not (BUILD_DIR / BASE_NET_NAME).exists()
    weights = fetch_weights(log_cb=log_cb, do_git_fetch=fetch or need_weights)
    if rebuild or not NEXTGEN_EXE.exists() or not BASE_EXE.exists():
        build_binaries(log_cb=log_cb, force=rebuild)
    return weights


def parse_tc(tc_str: str) -> Tuple[int, int]:
    parts = tc_str.strip().split("+")
    base_sec = float(parts[0])
    inc_sec = float(parts[1]) if len(parts) > 1 else 0.0
    return max(100, int(round(base_sec * 1000))), max(0, int(round(inc_sec * 1000)))


def compute_elo_stats(w: int, d: int, l: int, opp_ccrl: int, opp_lichess: Optional[int]) -> Dict[str, object]:
    n = w + d + l
    if n == 0:
        return {
            "n": 0, "score": 0.0, "draw_pct": 0.0,
            "elo_diff": None, "ci_lo": None, "ci_hi": None, "ci_half": None,
            "est_ccrl": None, "est_lichess": None, "bounded": False,
            "text": "Elo diff: -- (waiting for first finished game)",
        }

    score = (w + 0.5 * d) / n
    draw_pct = d / n
    var = max(1e-9, (w * (1.0 - score) ** 2 + d * (0.5 - score) ** 2 + l * score ** 2) / n)
    se = math.sqrt(var / n)
    to_elo = lambda s: -400.0 * math.log10(1.0 / min(max(s, 1e-4), 1.0 - 1e-4) - 1.0)

    if 0.0 < score < 1.0:
        elo_diff = to_elo(score)
        ci_lo = to_elo(score - 1.96 * se)
        ci_hi = to_elo(score + 1.96 * se)
        ci_half = (ci_hi - ci_lo) / 2.0
        bounded = True
        elo_str = f"{elo_diff:+.0f} ± {ci_half:.0f} Elo (95% CI: {ci_lo:+.0f} .. {ci_hi:+.0f})"
    else:
        # Jeffreys-like +0.5 draw smoothing keeps early 100%/0% sweeps readable
        smooth_score = (w + 0.5 * d + 0.5) / (n + 1.0)
        elo_diff = to_elo(smooth_score)
        ci_lo = ci_hi = ci_half = None
        bounded = False
        sign = ">" if score == 1.0 else "<"
        elo_str = f"{sign}{elo_diff:+.0f} Elo (extreme {score:.0%} sweep over {n}g)"

    est_ccrl = round(opp_ccrl + elo_diff)
    est_lichess = round(opp_lichess + elo_diff) if opp_lichess is not None else None
    return {
        "n": n, "score": score, "draw_pct": draw_pct,
        "elo_diff": elo_diff, "ci_lo": ci_lo, "ci_hi": ci_hi, "ci_half": ci_half,
        "est_ccrl": est_ccrl, "est_lichess": est_lichess, "bounded": bounded,
        "text": elo_str,
    }


@dataclass
class EngineTelemetry:
    name: str
    net_info: str = ""
    depth: int = 0
    seldepth: int = 0
    nodes: int = 0
    nps: int = 0
    score_cp: Optional[int] = 0
    score_mate: Optional[int] = None
    best_move: str = "-"
    pv_san: str = ""


class UCIEngine:
    def __init__(self, path: Path, name: str, options: Dict[str, object]):
        self.path = path
        self.name = name
        self.options: Dict[str, Tuple[Optional[int], Optional[int]]] = {}
        self.info_strings: List[str] = []
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self.proc = subprocess.Popen(
            [str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_win_flags(),
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        self.send("uci")
        self._wait_uciok()
        for k, v in options.items():
            if v is None or v == "":
                continue
            if k not in self.options and k not in ("Hash", "Threads"):
                continue
            val = v
            if k == "UCI_Elo" and k in self.options:
                lo, hi = self.options[k]
                iv = int(v)
                if lo is not None:
                    iv = max(lo, iv)
                if hi is not None:
                    iv = min(hi, iv)
                val = iv
            self.send(f"setoption name {k} value {val}")
        self.send("isready")
        self._wait_token("readyok")

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._q.put(line.rstrip("\r\n"))
        finally:
            self._q.put(None)

    def send(self, cmd: str) -> None:
        if self.proc.stdin and self.proc.poll() is None:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()

    def _wait_uciok(self, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        opt_re = re.compile(r"^option name (\S+).*?(?:min (-?\d+)\s+max (-?\d+))?$")
        while True:
            rem = max(0.1, deadline - time.monotonic())
            line = self._q.get(timeout=rem)
            if line is None:
                raise RuntimeError(f"{self.name} exited during UCI handshake")
            if line.startswith("info string "):
                self.info_strings.append(line[12:].strip())
            elif line.startswith("option name "):
                m = opt_re.match(line)
                if m:
                    lo = int(m.group(2)) if m.group(2) is not None else None
                    hi = int(m.group(3)) if m.group(3) is not None else None
                    self.options[m.group(1)] = (lo, hi)
            elif line.startswith("uciok"):
                return

    def _wait_token(self, token: str, timeout: float = 15.0) -> str:
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.1, deadline - time.monotonic())
            line = self._q.get(timeout=rem)
            if line is None:
                raise RuntimeError(f"{self.name} closed unexpectedly waiting for {token}")
            if line.startswith("info string "):
                self.info_strings.append(line[12:].strip())
            elif line.startswith(token):
                return line

    def go_move(
        self,
        moves_uci: List[str],
        board: chess.Board,
        wtime_ms: int,
        btime_ms: int,
        inc_ms: int,
        info_cb: Optional[Callable[[Dict[str, object]], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[str, Dict[str, object], float]:
        pos_cmd = "position startpos" + (" moves " + " ".join(moves_uci) if moves_uci else "")
        self.send(pos_cmd)
        self.send(f"go wtime {max(1, wtime_ms)} btime {max(1, btime_ms)} winc {inc_ms} binc {inc_ms}")

        t0 = time.perf_counter()
        last_info: Dict[str, object] = {}
        last_emit = 0.0
        sent_stop = False

        while True:
            if stop_event and stop_event.is_set() and not sent_stop:
                self.send("stop")
                sent_stop = True
            try:
                line = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError(f"{self.name} crashed mid-search")
            if line.startswith("info string "):
                self.info_strings.append(line[12:].strip())
            elif line.startswith("info ") and " pv " in line:
                parsed = self._parse_info(line, board)
                if parsed:
                    last_info.update(parsed)
                    now = time.perf_counter()
                    if info_cb and (now - last_emit >= 0.05 or parsed.get("depth", 0) != last_info.get("_prev_depth")):
                        last_emit = now
                        last_info["_prev_depth"] = parsed.get("depth")
                        info_cb(dict(last_info))
            elif line.startswith("bestmove "):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                parts = line.split()
                bm = parts[1] if len(parts) > 1 else "(none)"
                if info_cb and last_info:
                    info_cb(dict(last_info))
                return bm, last_info, elapsed_ms

    @staticmethod
    def _parse_info(line: str, board: chess.Board) -> Dict[str, object]:
        toks = line.split()
        out: Dict[str, object] = {}
        i = 1
        while i < len(toks):
            t = toks[i]
            if t == "depth" and i + 1 < len(toks):
                out["depth"] = int(toks[i + 1]); i += 2
            elif t == "seldepth" and i + 1 < len(toks):
                out["seldepth"] = int(toks[i + 1]); i += 2
            elif t == "nodes" and i + 1 < len(toks):
                out["nodes"] = int(toks[i + 1]); i += 2
            elif t == "nps" and i + 1 < len(toks):
                out["nps"] = int(toks[i + 1]); i += 2
            elif t == "score" and i + 2 < len(toks):
                kind = toks[i + 1]
                val = int(toks[i + 2])
                sign = 1 if board.turn == chess.WHITE else -1
                if kind == "cp":
                    out["score_cp"] = val * sign
                    out["score_mate"] = None
                elif kind == "mate":
                    out["score_mate"] = val * sign
                    out["score_cp"] = None
                i += 3
            elif t == "pv":
                pv_uci = toks[i + 1:i + 9]
                tmp = board.copy(stack=False)
                san_list = []
                for um in pv_uci:
                    try:
                        mv = chess.Move.from_uci(um)
                        if mv in tmp.legal_moves:
                            san_list.append(tmp.san(mv))
                            tmp.push(mv)
                        else:
                            break
                    except ValueError:
                        break
                out["pv_san"] = " ".join(san_list)
                if san_list:
                    out["best_san"] = san_list[0]
                break
            else:
                i += 1
        return out

    def quit(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=1.5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


@dataclass
class MatchConfig:
    opponent: str = "base"          # "base" or "stockfish"
    stockfish_path: Optional[Path] = None
    sf_elo: int = 0                 # 0 = full strength
    tc: str = "10+0.1"
    threads: int = 2
    hash_mb: int = 256
    games: int = 20                 # 0 = infinite
    pgn_path: Path = DEFAULT_PGN_PATH
    big_net: Optional[Path] = None
    small_net: Optional[Path] = None
    base_net: Optional[Path] = None


class MatchRunner:
    def __init__(self, cfg: MatchConfig, event_q: "queue.Queue[Tuple[str, object]]"):
        self.cfg = cfg
        self.event_q = event_q
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()

    def _emit(self, kind: str, payload: object) -> None:
        self.event_q.put((kind, payload))

    def _make_engines(self) -> Tuple[UCIEngine, UCIEngine, str, str, int, Optional[int]]:
        cfg = self.cfg
        nextgen_opts: Dict[str, object] = {"Threads": cfg.threads, "Hash": cfg.hash_mb}
        if cfg.big_net and cfg.big_net.exists():
            nextgen_opts["EvalFile"] = os.path.relpath(cfg.big_net, REPO_ROOT).replace("\\", "/")
        if cfg.small_net and cfg.small_net.exists():
            nextgen_opts["SmallEvalFile"] = os.path.relpath(cfg.small_net, REPO_ROOT).replace("\\", "/")
        eng_a = UCIEngine(NEXTGEN_EXE, "Bastion Next-Gen", nextgen_opts)
        net_a = f"{BIG_NET_NAME}" + (f" + {SMALL_NET_NAME}" if cfg.small_net and cfg.small_net.exists() else " (no small gate)")

        if cfg.opponent == "stockfish":
            if not cfg.stockfish_path or not cfg.stockfish_path.exists():
                eng_a.quit()
                raise FileNotFoundError("Stockfish binary not found. Pass --stockfish <path>.")
            b_opts: Dict[str, object] = {"Threads": cfg.threads, "Hash": cfg.hash_mb}
            if cfg.sf_elo > 0:
                b_opts["UCI_LimitStrength"] = "true"
                b_opts["UCI_Elo"] = cfg.sf_elo
                opp_label = f"Stockfish (Elo {cfg.sf_elo})"
                opp_ccrl = cfg.sf_elo
                opp_lichess = None
            else:
                opp_label = "Stockfish (Full AVX2)"
                opp_ccrl = SF_FULL_CCRL_EST
                opp_lichess = None
            eng_b = UCIEngine(cfg.stockfish_path, opp_label, b_opts)
            net_b = "Stockfish NNUE"
        else:
            b_opts = {"Threads": cfg.threads, "Hash": cfg.hash_mb}
            if cfg.base_net and cfg.base_net.exists():
                b_opts["EvalFile"] = os.path.relpath(cfg.base_net, REPO_ROOT).replace("\\", "/")
            eng_b = UCIEngine(BASE_EXE, "Bastion Base (n6)", b_opts)
            opp_label = "Bastion Base (n6)"
            net_b = BASE_NET_NAME
            opp_ccrl = BASE_CCRL_ANCHOR
            opp_lichess = BASE_LICHESS_ANCHOR

        return eng_a, eng_b, net_a, net_b, opp_ccrl, opp_lichess

    def _run(self) -> None:
        cfg = self.cfg
        base_ms, inc_ms = parse_tc(cfg.tc)
        cfg.pgn_path.parent.mkdir(parents=True, exist_ok=True)
        w = d = l = 0
        eng_a: Optional[UCIEngine] = None
        eng_b: Optional[UCIEngine] = None

        try:
            eng_a, eng_b, net_a, net_b, opp_ccrl, opp_lichess = self._make_engines()
            self._emit("engines_ready", {
                "a_name": "Bastion Next-Gen",
                "a_net": net_a,
                "a_info": "; ".join(eng_a.info_strings),
                "b_name": eng_b.name,
                "b_net": net_b,
                "b_info": "; ".join(eng_b.info_strings),
                "opp_ccrl": opp_ccrl,
                "opp_lichess": opp_lichess,
            })

            game_idx = 0
            while not self.stop_event.is_set() and (cfg.games <= 0 or game_idx < cfg.games):
                while self.pause_event.is_set() and not self.stop_event.is_set():
                    time.sleep(0.1)
                if self.stop_event.is_set():
                    break

                opening_name, opening_line = OPENINGS[(game_idx // 2) % len(OPENINGS)]
                a_white = (game_idx % 2 == 0)
                white_name = "Bastion Next-Gen" if a_white else eng_b.name
                black_name = eng_b.name if a_white else "Bastion Next-Gen"
                white_side = "a" if a_white else "b"
                black_side = "b" if a_white else "a"

                board = chess.Board()
                moves_uci: List[str] = []
                moves_san: List[str] = []
                for uci in opening_line.split():
                    mv = chess.Move.from_uci(uci)
                    moves_san.append(board.san(mv))
                    board.push(mv)
                    moves_uci.append(uci)

                clock = {True: float(base_ms), False: float(base_ms)}
                for e in (eng_a, eng_b):
                    e.send("ucinewgame")
                    e.send("isready")
                    e._wait_token("readyok")

                self._emit("game_start", {
                    "game_num": game_idx + 1,
                    "total_games": cfg.games,
                    "opening": opening_name,
                    "a_white": a_white,
                    "white_name": white_name,
                    "black_name": black_name,
                    "white_side": white_side,
                    "black_side": black_side,
                    "fen": board.fen(),
                    "moves_san": list(moves_san),
                    "wtime_ms": clock[True],
                    "btime_ms": clock[False],
                    "turn": board.turn,
                })

                pgn_result = "*"
                termination = "normal"
                a_score: Optional[float] = None

                while not self.stop_event.is_set():
                    while self.pause_event.is_set() and not self.stop_event.is_set():
                        time.sleep(0.1)
                    if self.stop_event.is_set():
                        break

                    if board.is_checkmate():
                        winner_white = not board.turn
                        pgn_result = "1-0" if winner_white else "0-1"
                        a_score = 1.0 if (winner_white == a_white) else 0.0
                        termination = "checkmate"
                        break
                    if board.is_stalemate():
                        pgn_result, a_score, termination = "1/2-1/2", 0.5, "stalemate"
                        break
                    if board.is_insufficient_material():
                        pgn_result, a_score, termination = "1/2-1/2", 0.5, "insufficient material"
                        break
                    if board.is_repetition(3) or board.can_claim_fifty_moves() or len(moves_uci) >= 400:
                        pgn_result, a_score, termination = "1/2-1/2", 0.5, "draw rule"
                        break

                    turn_white = (board.turn == chess.WHITE)
                    mover_is_a = (turn_white == a_white)
                    eng = eng_a if mover_is_a else eng_b
                    side_key = "a" if mover_is_a else "b"

                    self._emit("turn_start", {
                        "side": side_key,
                        "turn": board.turn,
                        "wtime_ms": clock[True],
                        "btime_ms": clock[False],
                    })

                    def on_info(info: Dict[str, object], sk: str = side_key) -> None:
                        self._emit("engine_info", {"side": sk, **info})

                    bm, _, elapsed_ms = eng.go_move(
                        moves_uci, board, int(clock[True]), int(clock[False]), inc_ms,
                        info_cb=on_info, stop_event=self.stop_event,
                    )
                    if self.stop_event.is_set():
                        break

                    clock[board.turn] -= elapsed_ms
                    if clock[board.turn] < -50.0:
                        pgn_result = "0-1" if turn_white else "1-0"
                        a_score = 0.0 if mover_is_a else 1.0
                        termination = "time forfeit"
                        break

                    clock[board.turn] += inc_ms
                    try:
                        mv = chess.Move.from_uci(bm)
                        if mv not in board.legal_moves:
                            raise ValueError(bm)
                    except ValueError:
                        pgn_result = "0-1" if turn_white else "1-0"
                        a_score = 0.0 if mover_is_a else 1.0
                        termination = f"illegal move {bm}"
                        break

                    san = board.san(mv)
                    board.push(mv)
                    moves_uci.append(bm)
                    moves_san.append(san)

                    self._emit("move_played", {
                        "fen": board.fen(),
                        "last_from": mv.from_square,
                        "last_to": mv.to_square,
                        "in_check": board.is_check(),
                        "check_sq": board.king(board.turn) if board.is_check() else None,
                        "san": san,
                        "moves_san": list(moves_san),
                        "wtime_ms": clock[True],
                        "btime_ms": clock[False],
                        "turn": board.turn,
                    })

                if self.stop_event.is_set() or a_score is None:
                    break

                if a_score == 1.0:
                    w += 1
                elif a_score == 0.5:
                    d += 1
                else:
                    l += 1

                self._save_pgn(board, game_idx + 1, white_name, black_name, pgn_result, opening_name, termination)
                stats = compute_elo_stats(w, d, l, opp_ccrl, opp_lichess)
                self._emit("game_end", {
                    "game_num": game_idx + 1,
                    "result": pgn_result,
                    "termination": termination,
                    "w": w, "d": d, "l": l,
                    "stats": stats,
                })
                game_idx += 1

            self._emit("match_done", {"w": w, "d": d, "l": l})
        except Exception as exc:
            self._emit("error", str(exc))
        finally:
            if eng_a:
                eng_a.quit()
            if eng_b:
                eng_b.quit()

    def _save_pgn(
        self,
        board: chess.Board,
        round_num: int,
        white: str,
        black: str,
        result: str,
        opening: str,
        termination: str,
    ) -> None:
        game = chess.pgn.Game.from_board(board)
        game.headers["Event"] = f"Bastion Live Match ({self.cfg.tc})"
        game.headers["Site"] = "Local Windows Match Viewer"
        game.headers["Date"] = dt.date.today().strftime("%Y.%m.%d")
        game.headers["Round"] = str(round_num)
        game.headers["White"] = white
        game.headers["Black"] = black
        game.headers["Result"] = result
        game.headers["Opening"] = opening
        game.headers["TimeControl"] = self.cfg.tc
        game.headers["Termination"] = termination
        with self.cfg.pgn_path.open("a", encoding="utf-8") as fh:
            fh.write(str(game) + "\n\n")


# ---------------------------------------------------------------------------
# Tkinter Live Graphical Match & Rating Dashboard
# ---------------------------------------------------------------------------
class LiveMatchDashboard:
    SOLID_GLYPHS = {
        chess.KING: "\u265A",
        chess.QUEEN: "\u265B",
        chess.ROOK: "\u265C",
        chess.BISHOP: "\u265D",
        chess.KNIGHT: "\u265E",
        chess.PAWN: "\u265F",
    }
    PIECE_VALS = {chess.QUEEN: 9, chess.ROOK: 5, chess.BISHOP: 3, chess.KNIGHT: 3, chess.PAWN: 1}

    def __init__(self, cfg: MatchConfig, auto_start: bool = True):
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.cfg = cfg
        self.event_q: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self.runner: Optional[MatchRunner] = None

        self.root = tk.Tk()
        self.root.title("Bastion Live Match & Rating Dashboard")
        self.root.configure(bg="#0f172a")
        self.root.geometry("1260x820")
        self.root.minsize(1060, 720)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.board = chess.Board()
        self.flipped = False
        self.last_from: Optional[int] = None
        self.last_to: Optional[int] = None
        self.check_sq: Optional[int] = None

        self.white_name = "Bastion Next-Gen"
        self.black_name = "Bastion Base (n6)"
        self.white_side = "a"
        self.black_side = "b"
        self.wtime_ms = 10000.0
        self.btime_ms = 10000.0
        self.turn = chess.WHITE
        self.clock_running = False
        self.clock_tick_ref = time.perf_counter()

        self.eval_cp: Optional[int] = 0
        self.eval_mate: Optional[int] = None
        self.opp_ccrl = BASE_CCRL_ANCHOR
        self.opp_lichess: Optional[int] = BASE_LICHESS_ANCHOR

        self._build_ui()
        self._draw_board()
        self._draw_eval_bar()
        self.root.after(40, self._poll_events)
        if auto_start:
            self.root.after(200, self.start_match)

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        main_frame = tk.Frame(self.root, bg="#0f172a", padx=14, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)
        main_frame.grid_columnconfigure(0, weight=0)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)

        # ---- Left Column: Eval bar + Board + Player Clocks ----
        left = tk.Frame(main_frame, bg="#0f172a")
        left.grid(row=0, column=0, sticky="ns", padx=(0, 14))

        self.top_banner = self._make_player_banner(left)
        self.top_banner["frame"].pack(fill=tk.X, pady=(0, 6))

        board_row = tk.Frame(left, bg="#0f172a")
        board_row.pack()

        self.eval_canvas = tk.Canvas(board_row, width=32, height=560, bg="#1e293b", highlightthickness=1, highlightbackground="#334155")
        self.eval_canvas.pack(side=tk.LEFT, padx=(0, 8))

        self.board_canvas = tk.Canvas(board_row, width=560, height=560, bg="#1e293b", highlightthickness=2, highlightbackground="#334155")
        self.board_canvas.pack(side=tk.LEFT)

        self.bot_banner = self._make_player_banner(left)
        self.bot_banner["frame"].pack(fill=tk.X, pady=(6, 0))

        # ---- Right Column: Controls + Elo + Telemetry + Moves ----
        right = tk.Frame(main_frame, bg="#0f172a")
        right.grid(row=0, column=1, sticky="nsew")

        # Controls card
        ctrl = tk.Frame(right, bg="#1e293b", highlightbackground="#334155", highlightthickness=1, padx=10, pady=8)
        ctrl.pack(fill=tk.X, pady=(0, 8))

        r1 = tk.Frame(ctrl, bg="#1e293b")
        r1.pack(fill=tk.X, pady=(0, 6))
        tk.Label(r1, text="Opponent:", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_opp = tk.StringVar(value=self.cfg.opponent)
        opp_menu = ttk.Combobox(r1, textvariable=self.var_opp, values=["base", "stockfish"], width=10, state="readonly")
        opp_menu.pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(r1, text="SF Elo:", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.var_sf_elo = tk.StringVar(value=str(self.cfg.sf_elo) if self.cfg.sf_elo else "Full")
        tk.Entry(r1, textvariable=self.var_sf_elo, width=6, bg="#0f172a", fg="#f8fafc", insertbackground="#f8fafc", relief=tk.FLAT).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(r1, text="TC:", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.var_tc = tk.StringVar(value=self.cfg.tc)
        tk.Entry(r1, textvariable=self.var_tc, width=7, bg="#0f172a", fg="#f8fafc", insertbackground="#f8fafc", relief=tk.FLAT).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(r1, text="Games:", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.var_games = tk.StringVar(value=str(self.cfg.games))
        tk.Entry(r1, textvariable=self.var_games, width=5, bg="#0f172a", fg="#f8fafc", insertbackground="#f8fafc", relief=tk.FLAT).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(r1, text="Thr:", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.var_threads = tk.StringVar(value=str(self.cfg.threads))
        tk.Entry(r1, textvariable=self.var_threads, width=3, bg="#0f172a", fg="#f8fafc", insertbackground="#f8fafc", relief=tk.FLAT).pack(side=tk.LEFT, padx=(4, 0))

        r2 = tk.Frame(ctrl, bg="#1e293b")
        r2.pack(fill=tk.X)
        self.btn_start = tk.Button(r2, text="Start / Restart", command=self.start_match, bg="#22c55e", fg="#052e16", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.btn_start.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_pause = tk.Button(r2, text="Pause", command=self.toggle_pause, bg="#f59e0b", fg="#451a03", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.btn_pause.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_stop = tk.Button(r2, text="Stop", command=self.stop_match, bg="#ef4444", fg="#fff", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_rebuild = tk.Button(r2, text="Fetch & Rebuild", command=self.fetch_and_rebuild, bg="#3b82f6", fg="#fff", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.btn_rebuild.pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(r2, text="Flip", command=self.flip_board, bg="#334155", fg="#f8fafc", font=("Segoe UI", 9), relief=tk.FLAT, padx=10, pady=4, cursor="hand2").pack(side=tk.RIGHT)

        # Score + Elo / CCRL / Lichess card
        score_card = tk.Frame(right, bg="#1e293b", highlightbackground="#334155", highlightthickness=1, padx=12, pady=10)
        score_card.pack(fill=tk.X, pady=(0, 8))

        self.lbl_match_title = tk.Label(score_card, text="Bastion Next-Gen vs Bastion Base (n6)", bg="#1e293b", fg="#94a3b8", font=("Segoe UI", 9, "bold"))
        self.lbl_match_title.pack(anchor="w")

        self.lbl_wdl = tk.Label(score_card, text="+0  =0  -0   |   0.0%   (0 games)", bg="#1e293b", fg="#f8fafc", font=("Consolas", 15, "bold"))
        self.lbl_wdl.pack(anchor="w", pady=(2, 2))

        self.lbl_elo_ci = tk.Label(score_card, text="Elo diff: -- (waiting for first finished game)", bg="#1e293b", fg="#38bdf8", font=("Segoe UI", 10, "bold"))
        self.lbl_elo_ci.pack(anchor="w")

        self.lbl_rating = tk.Label(score_card, text=f"Anchored Rating: CCRL ~{BASE_CCRL_ANCHOR}  |  Lichess ~{BASE_LICHESS_ANCHOR}", bg="#1e293b", fg="#4ade80", font=("Segoe UI", 10, "bold"))
        self.lbl_rating.pack(anchor="w", pady=(2, 0))

        # Side-by-side Engine Telemetry Cards
        telem_row = tk.Frame(right, bg="#0f172a")
        telem_row.pack(fill=tk.X, pady=(0, 8))
        telem_row.grid_columnconfigure(0, weight=1)
        telem_row.grid_columnconfigure(1, weight=1)

        self.card_a = self._make_telemetry_card(telem_row, "Bastion Next-Gen", "#22c55e")
        self.card_a["frame"].grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.card_b = self._make_telemetry_card(telem_row, "Opponent", "#60a5fa")
        self.card_b["frame"].grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        # Move list & game status
        moves_card = tk.Frame(right, bg="#1e293b", highlightbackground="#334155", highlightthickness=1, padx=10, pady=8)
        moves_card.pack(fill=tk.BOTH, expand=True)

        self.lbl_opening = tk.Label(moves_card, text="Game #0  |  Ready", bg="#1e293b", fg="#fbbf24", font=("Segoe UI", 9, "bold"))
        self.lbl_opening.pack(anchor="w", pady=(0, 4))

        scroll = tk.Scrollbar(moves_card)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_moves = tk.Text(
            moves_card, bg="#0f172a", fg="#e2e8f0", font=("Consolas", 10),
            wrap=tk.WORD, relief=tk.FLAT, padx=8, pady=6, yscrollcommand=scroll.set, state=tk.DISABLED,
        )
        self.txt_moves.pack(fill=tk.BOTH, expand=True)
        scroll.config(command=self.txt_moves.yview)

        self.lbl_status = tk.Label(right, text=f"PGN auto-save: {self.cfg.pgn_path}", bg="#0f172a", fg="#64748b", font=("Segoe UI", 8), anchor="w")
        self.lbl_status.pack(fill=tk.X, pady=(6, 0))

    def _make_player_banner(self, parent) -> Dict[str, object]:
        tk = self.tk
        fr = tk.Frame(parent, bg="#1e293b", highlightbackground="#334155", highlightthickness=1, padx=10, pady=6)
        lbl_dot = tk.Label(fr, text="●", bg="#1e293b", fg="#475569", font=("Segoe UI", 12))
        lbl_dot.pack(side=tk.LEFT, padx=(0, 6))
        lbl_name = tk.Label(fr, text="Engine", bg="#1e293b", fg="#f8fafc", font=("Segoe UI", 11, "bold"))
        lbl_name.pack(side=tk.LEFT)
        lbl_cap = tk.Label(fr, text="", bg="#1e293b", fg="#cbd5e1", font=("Segoe UI Symbol", 11))
        lbl_cap.pack(side=tk.LEFT, padx=(10, 0))
        lbl_clk = tk.Label(fr, text="0:10.0", bg="#0f172a", fg="#f8fafc", font=("Consolas", 13, "bold"), padx=10, pady=2)
        lbl_clk.pack(side=tk.RIGHT)
        return {"frame": fr, "dot": lbl_dot, "name": lbl_name, "cap": lbl_cap, "clock": lbl_clk}

    def _make_telemetry_card(self, parent, title: str, accent: str) -> Dict[str, object]:
        tk = self.tk
        fr = tk.Frame(parent, bg="#1e293b", highlightbackground="#334155", highlightthickness=1, padx=10, pady=8)
        lbl_title = tk.Label(fr, text=title, bg="#1e293b", fg=accent, font=("Segoe UI", 10, "bold"))
        lbl_title.pack(anchor="w")
        lbl_net = tk.Label(fr, text="Net: --", bg="#1e293b", fg="#94a3b8", font=("Segoe UI", 8), wraplength=250, justify=tk.LEFT)
        lbl_net.pack(anchor="w", pady=(1, 4))
        lbl_nps = tk.Label(fr, text="NPS: --", bg="#1e293b", fg="#f8fafc", font=("Consolas", 13, "bold"))
        lbl_nps.pack(anchor="w")
        lbl_meta = tk.Label(fr, text="Eval: --   Depth: --   Nodes: --", bg="#1e293b", fg="#cbd5e1", font=("Consolas", 9))
        lbl_meta.pack(anchor="w", pady=(2, 2))
        lbl_pv = tk.Label(fr, text="PV: --", bg="#1e293b", fg="#94a3b8", font=("Consolas", 8), wraplength=260, justify=tk.LEFT, anchor="w")
        lbl_pv.pack(anchor="w", fill=tk.X)
        return {"frame": fr, "title": lbl_title, "net": lbl_net, "nps": lbl_nps, "meta": lbl_meta, "pv": lbl_pv}

    def flip_board(self) -> None:
        self.flipped = not self.flipped
        self._draw_board()
        self._update_banners()

    def _draw_eval_bar(self) -> None:
        c = self.eval_canvas
        c.delete("all")
        w, h = 32, 560
        if self.eval_mate is not None:
            white_frac = 0.98 if self.eval_mate > 0 else 0.02
            txt = f"M{abs(self.eval_mate)}"
        else:
            cp = float(self.eval_cp or 0)
            white_frac = 0.5 + 0.48 * math.tanh(cp / 420.0)
            txt = f"{cp / 100.0:+.1f}"
        split_y = int(round((1.0 - white_frac) * h))
        c.create_rectangle(0, 0, w, split_y, fill="#1e293b", outline="")
        c.create_rectangle(0, split_y, w, h, fill="#f1f5f9", outline="")
        c.create_line(0, h // 2, w, h // 2, fill="#64748b", width=1)
        if white_frac >= 0.5:
            c.create_text(w // 2, h - 14, text=txt, fill="#0f172a", font=("Consolas", 8, "bold"))
        else:
            c.create_text(w // 2, 14, text=txt, fill="#f8fafc", font=("Consolas", 8, "bold"))

    def _draw_board(self) -> None:
        c = self.board_canvas
        c.delete("all")
        sq_sz = 70
        for r_idx in range(8):
            for c_idx in range(8):
                file_idx = (7 - c_idx) if self.flipped else c_idx
                rank_idx = r_idx if self.flipped else (7 - r_idx)
                sq = chess.square(file_idx, rank_idx)
                is_light = ((file_idx + rank_idx) % 2 == 1)

                if sq == self.last_from or sq == self.last_to:
                    bg = "#f3d56b" if is_light else "#caa43b"
                else:
                    bg = "#ebd6b7" if is_light else "#a77b54"

                x0, y0 = c_idx * sq_sz, r_idx * sq_sz
                c.create_rectangle(x0, y0, x0 + sq_sz, y0 + sq_sz, fill=bg, outline="")

                if sq == self.check_sq:
                    c.create_oval(x0 + 4, y0 + 4, x0 + sq_sz - 4, y0 + sq_sz - 4, outline="#ef4444", width=4)

                if c_idx == 0:
                    c.create_text(x0 + 6, y0 + 10, text=str(rank_idx + 1), fill="#7c5a3c" if is_light else "#e9d5b5", font=("Segoe UI", 8, "bold"))
                if r_idx == 7:
                    c.create_text(x0 + sq_sz - 7, y0 + sq_sz - 9, text="abcdefgh"[file_idx], fill="#7c5a3c" if is_light else "#e9d5b5", font=("Segoe UI", 8, "bold"))

                piece = self.board.piece_at(sq)
                if piece is not None:
                    glyph = self.SOLID_GLYPHS[piece.piece_type]
                    cx, cy = x0 + sq_sz // 2, y0 + sq_sz // 2 - 1
                    fnt = ("Segoe UI Symbol", 35)
                    if piece.color == chess.WHITE:
                        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, -2), (0, 2), (-2, 0), (2, 0)):
                            c.create_text(cx + dx, cy + dy, text=glyph, fill="#1e293b", font=fnt)
                        c.create_text(cx, cy, text=glyph, fill="#ffffff", font=fnt)
                    else:
                        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            c.create_text(cx + dx, cy + dy, text=glyph, fill="#e2e8f0", font=fnt)
                        c.create_text(cx, cy, text=glyph, fill="#0f172a", font=fnt)

    def _captured_info(self) -> Tuple[str, str]:
        start_counts = {chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 2, chess.KNIGHT: 2, chess.PAWN: 8}
        cur_w = {pt: len(self.board.pieces(pt, chess.WHITE)) for pt in start_counts}
        cur_b = {pt: len(self.board.pieces(pt, chess.BLACK)) for pt in start_counts}
        w_cap, b_cap = [], []
        w_mat = b_mat = 0
        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
            # Pieces captured BY White (missing Black pieces)
            diff_b = max(0, start_counts[pt] - cur_b[pt])
            w_cap.extend([self.SOLID_GLYPHS[pt]] * diff_b)
            # Pieces captured BY Black (missing White pieces)
            diff_w = max(0, start_counts[pt] - cur_w[pt])
            b_cap.extend([self.SOLID_GLYPHS[pt]] * diff_w)
            w_mat += cur_w[pt] * self.PIECE_VALS[pt]
            b_mat += cur_b[pt] * self.PIECE_VALS[pt]
        w_str = "".join(w_cap) + (f" +{w_mat - b_mat}" if w_mat > b_mat else "")
        b_str = "".join(b_cap) + (f" +{b_mat - w_mat}" if b_mat > w_mat else "")
        return w_str.strip(), b_str.strip()

    @staticmethod
    def _fmt_clock(ms: float) -> str:
        ms = max(0.0, ms)
        secs = ms / 1000.0
        mins = int(secs // 60)
        rem = secs - mins * 60
        return f"{mins}:{rem:04.1f}" if mins > 0 else f"0:{rem:04.1f}"

    def _update_banners(self) -> None:
        w_cap, b_cap = self._captured_info()
        top_is_white = self.flipped
        top = (self.white_name, self.wtime_ms, w_cap, self.turn == chess.WHITE) if top_is_white else (self.black_name, self.btime_ms, b_cap, self.turn == chess.BLACK)
        bot = (self.black_name, self.btime_ms, b_cap, self.turn == chess.BLACK) if top_is_white else (self.white_name, self.wtime_ms, w_cap, self.turn == chess.WHITE)

        for banner, (nm, clk_ms, cap_s, active) in ((self.top_banner, top), (self.bot_banner, bot)):
            banner["name"].config(text=nm)
            banner["cap"].config(text=cap_s)
            banner["clock"].config(
                text=self._fmt_clock(clk_ms),
                bg="#166534" if (active and self.clock_running) else "#0f172a",
                fg="#fef08a" if (clk_ms < 2000 and active) else "#f8fafc",
            )
            banner["dot"].config(fg="#22c55e" if (active and self.clock_running) else "#475569")

    def start_match(self) -> None:
        self.stop_match()
        opp = self.var_opp.get().strip()
        sf_elo_raw = self.var_sf_elo.get().strip().lower()
        sf_elo = int(sf_elo_raw) if sf_elo_raw not in ("", "full", "0") and sf_elo_raw.isdigit() else 0
        try:
            games = max(0, int(self.var_games.get().strip() or "20"))
            threads = max(1, int(self.var_threads.get().strip() or "2"))
        except ValueError:
            self.messagebox.showerror("Invalid setting", "Games and Threads must be integers.")
            return
        tc = self.var_tc.get().strip() or "10+0.1"
        try:
            parse_tc(tc)
        except Exception:
            self.messagebox.showerror("Invalid TC", "Time control must look like 10+0.1")
            return

        sf_path = self.cfg.stockfish_path or discover_stockfish()
        if opp == "stockfish" and not sf_path:
            self.messagebox.showerror("Stockfish not found", "Could not locate stockfish*.exe locally.")
            return

        new_cfg = MatchConfig(
            opponent=opp,
            stockfish_path=sf_path,
            sf_elo=sf_elo,
            tc=tc,
            threads=threads,
            hash_mb=self.cfg.hash_mb,
            games=games,
            pgn_path=self.cfg.pgn_path,
            big_net=self.cfg.big_net,
            small_net=self.cfg.small_net,
            base_net=self.cfg.base_net,
        )
        self.cfg = new_cfg
        self.lbl_wdl.config(text="+0  =0  -0   |   0.0%   (0 games)")
        self.lbl_elo_ci.config(text="Elo diff: -- (match starting...)")
        self.runner = MatchRunner(new_cfg, self.event_q)
        self.runner.start()

    def toggle_pause(self) -> None:
        if not self.runner:
            return
        if self.runner.pause_event.is_set():
            self.runner.pause_event.clear()
            self.btn_pause.config(text="Pause")
            self.lbl_status.config(text="Resumed.")
        else:
            self.runner.pause_event.set()
            self.btn_pause.config(text="Resume")
            self.lbl_status.config(text="Paused (current move finishes first).")

    def stop_match(self) -> None:
        self.clock_running = False
        if self.runner:
            self.runner.stop()
            self.runner = None
        self.btn_pause.config(text="Pause")

    def fetch_and_rebuild(self) -> None:
        self.stop_match()
        self.lbl_status.config(text="Fetching origin/results and compiling binaries...")

        def worker() -> None:
            try:
                weights = ensure_assets(fetch=True, rebuild=True, log_cb=lambda m: self.event_q.put(("status", m)))
                self.cfg.big_net = weights["big"]
                self.cfg.small_net = weights["small"]
                self.cfg.base_net = weights["base"]
                self.event_q.put(("status", "Weights fetched & binaries rebuilt successfully."))
            except Exception as exc:
                self.event_q.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _render_moves(self, moves_san: List[str]) -> None:
        lines = []
        for idx in range(0, len(moves_san), 2):
            mnum = idx // 2 + 1
            w_mv = moves_san[idx]
            b_mv = moves_san[idx + 1] if idx + 1 < len(moves_san) else ""
            lines.append(f"{mnum:>3}. {w_mv:<8} {b_mv}")
        self.txt_moves.config(state=self.tk.NORMAL)
        self.txt_moves.delete("1.0", self.tk.END)
        self.txt_moves.insert("1.0", "\n".join(lines))
        self.txt_moves.see(self.tk.END)
        self.txt_moves.config(state=self.tk.DISABLED)

    def _poll_events(self) -> None:
        now = time.perf_counter()
        if self.clock_running:
            dt_ms = (now - self.clock_tick_ref) * 1000.0
            self.clock_tick_ref = now
            if self.turn == chess.WHITE:
                self.wtime_ms = max(0.0, self.wtime_ms - dt_ms)
            else:
                self.btime_ms = max(0.0, self.btime_ms - dt_ms)
            self._update_banners()
        else:
            self.clock_tick_ref = now

        try:
            while True:
                kind, data = self.event_q.get_nowait()
                self._handle_event(kind, data)
        except queue.Empty:
            pass
        self.root.after(40, self._poll_events)

    def _handle_event(self, kind: str, data: object) -> None:
        d = data if isinstance(data, dict) else {}
        if kind == "status":
            self.lbl_status.config(text=str(data))
        elif kind == "error":
            self.clock_running = False
            self.lbl_status.config(text=f"Error: {data}")
        elif kind == "engines_ready":
            self.opp_ccrl = int(d["opp_ccrl"])
            self.opp_lichess = d["opp_lichess"]
            self.lbl_match_title.config(text=f"{d['a_name']}  vs  {d['b_name']}")
            self.card_a["title"].config(text=str(d["a_name"]))
            self.card_a["net"].config(text=f"Net: {d['a_net']}")
            self.card_b["title"].config(text=str(d["b_name"]))
            self.card_b["net"].config(text=f"Net: {d['b_net']}")
            lic_txt = f"  |  Lichess ~{self.opp_lichess}" if self.opp_lichess else ""
            self.lbl_rating.config(text=f"Opponent Anchor: CCRL ~{self.opp_ccrl}{lic_txt}")
        elif kind == "game_start":
            self.board = chess.Board(str(d["fen"]))
            self.last_from = self.last_to = self.check_sq = None
            self.white_name = str(d["white_name"])
            self.black_name = str(d["black_name"])
            self.white_side = str(d["white_side"])
            self.black_side = str(d["black_side"])
            self.wtime_ms = float(d["wtime_ms"])
            self.btime_ms = float(d["btime_ms"])
            self.turn = bool(d["turn"])
            self.clock_running = True
            self.clock_tick_ref = time.perf_counter()
            tot = f"/{d['total_games']}" if int(d["total_games"]) > 0 else ""
            self.lbl_opening.config(text=f"Game #{d['game_num']}{tot}  |  {d['opening']}")
            self._render_moves(list(d["moves_san"]))
            self._draw_board()
            self._update_banners()
        elif kind == "turn_start":
            self.turn = bool(d["turn"])
            self.wtime_ms = float(d["wtime_ms"])
            self.btime_ms = float(d["btime_ms"])
            self.clock_tick_ref = time.perf_counter()
            self._update_banners()
        elif kind == "engine_info":
            card = self.card_a if d.get("side") == "a" else self.card_b
            nps = int(d.get("nps", 0) or 0)
            nodes = int(d.get("nodes", 0) or 0)
            depth = int(d.get("depth", 0) or 0)
            seldepth = int(d.get("seldepth", 0) or 0)
            if d.get("score_mate") is not None:
                mval = int(d["score_mate"])
                ev_str = f"M{mval:+d}"
                self.eval_mate = mval
                self.eval_cp = None
            elif d.get("score_cp") is not None:
                cp = int(d["score_cp"])
                ev_str = f"{cp / 100.0:+.2f}"
                self.eval_cp = cp
                self.eval_mate = None
            else:
                ev_str = "--"
            nps_txt = f"{nps / 1000.0:,.1f}k nps" if nps >= 1000 else f"{nps} nps"
            card["nps"].config(text=f"NPS: {nps_txt}")
            sd_str = f"/{seldepth}" if seldepth else ""
            card["meta"].config(text=f"Eval(W): {ev_str}  D:{depth}{sd_str}  N:{nodes:,}")
            pv = str(d.get("pv_san", ""))
            if pv:
                card["pv"].config(text=f"PV: {pv}")
            self._draw_eval_bar()
        elif kind == "move_played":
            self.board = chess.Board(str(d["fen"]))
            self.last_from = int(d["last_from"])
            self.last_to = int(d["last_to"])
            self.check_sq = d["check_sq"]
            self.wtime_ms = float(d["wtime_ms"])
            self.btime_ms = float(d["btime_ms"])
            self.turn = bool(d["turn"])
            self.clock_tick_ref = time.perf_counter()
            self._render_moves(list(d["moves_san"]))
            self._draw_board()
            self._update_banners()
        elif kind == "game_end":
            self.clock_running = False
            w, dd, l = int(d["w"]), int(d["d"]), int(d["l"])
            st = d["stats"]
            n = int(st["n"])
            self.lbl_wdl.config(text=f"+{w}  ={dd}  -{l}   |   {st['score']:.1%}   ({n} games)")
            self.lbl_elo_ci.config(text=f"Elo diff: {st['text']}")
            lic = f"  |  Est. Lichess: ~{st['est_lichess']}" if st["est_lichess"] is not None else ""
            self.lbl_rating.config(text=f"Est. Next-Gen CCRL: ~{st['est_ccrl']}{lic}")
            self.lbl_status.config(text=f"Game #{d['game_num']} finished: {d['result']} ({d['termination']}) -> saved to {self.cfg.pgn_path}")
        elif kind == "match_done":
            self.clock_running = False
            self.lbl_status.config(text=f"Match finished (+{d['w']} ={d['d']} -{d['l']}). PGN: {self.cfg.pgn_path}")

    def _on_close(self) -> None:
        self.stop_match()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def run_smoke_test(cfg: MatchConfig) -> int:
    print(f"[smoke] Running {cfg.games}-game headless {cfg.tc} test ({cfg.opponent}, threads={cfg.threads}, hash={cfg.hash_mb})...", flush=True)
    ev_q: "queue.Queue[Tuple[str, object]]" = queue.Queue()
    runner = MatchRunner(cfg, ev_q)
    runner.start()
    last_stats = None
    last_wdl = (0, 0, 0)
    last_nps: Dict[str, int] = {"a": 0, "b": 0}
    err_msg: Optional[str] = None

    while True:
        kind, payload = ev_q.get()
        d = payload if isinstance(payload, dict) else {}
        if kind == "engines_ready":
            print(f"  Next-Gen net: {d['a_net']} | UCI info: {d['a_info']}", flush=True)
            print(f"  Opponent net: {d['b_net']} | UCI info: {d['b_info']}", flush=True)
        elif kind == "game_start":
            print(f"  Game #{d['game_num']}: {d['white_name']} (W) vs {d['black_name']} (B) [{d['opening']}]", flush=True)
        elif kind == "engine_info":
            sk = str(d.get("side", ""))
            if sk in last_nps and d.get("nps"):
                last_nps[sk] = int(d["nps"])
        elif kind == "game_end":
            last_wdl = (int(d["w"]), int(d["d"]), int(d["l"]))
            last_stats = d["stats"]
            print(f"    -> {d['result']} ({d['termination']}) | score +{last_wdl[0]} ={last_wdl[1]} -{last_wdl[2]} | last NPS A={last_nps['a']:,} B={last_nps['b']:,}", flush=True)
        elif kind == "match_done":
            break
        elif kind == "error":
            err_msg = str(payload)
            break

    if err_msg:
        print(f"[smoke] FAILED: {err_msg}", file=sys.stderr, flush=True)
        return 1
    w, dd, l = last_wdl
    print(f"[smoke] PASSED: +{w} ={dd} -{l}", flush=True)
    if last_stats:
        print(f"[smoke] {last_stats['text']} | Est. CCRL: ~{last_stats['est_ccrl']}", flush=True)
    print(f"[smoke] PGN written: {cfg.pgn_path} (exists={cfg.pgn_path.exists()}, size={cfg.pgn_path.stat().st_size if cfg.pgn_path.exists() else 0} bytes)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Bastion Live Visual Chess Match & Rating Dashboard")
    ap.add_argument("--opponent", choices=["base", "stockfish"], default="base", help="Opponent engine (default: base)")
    ap.add_argument("--stockfish", default="", help="Explicit path to Stockfish binary")
    ap.add_argument("--sf-elo", type=int, default=0, help="Limit Stockfish with UCI_Elo (0 = full strength)")
    ap.add_argument("--tc", default="10+0.1", help="Time control seconds+increment (default: 10+0.1)")
    ap.add_argument("--threads", type=int, default=2, help="Search threads per engine (default: 2)")
    ap.add_argument("--hash", type=int, default=256, dest="hash_mb", help="Hash MB per engine (default: 256)")
    ap.add_argument("--games", type=int, default=20, help="Number of games, 0 = endless (default: 20)")
    ap.add_argument("--pgn", default=str(DEFAULT_PGN_PATH), help="Output PGN path")
    ap.add_argument("--fetch", action="store_true", help="Fetch latest weights from origin/results")
    ap.add_argument("--build", action="store_true", help="Force recompile bastion-nextgen and bastion-base")
    ap.add_argument("--setup-only", action="store_true", help="Fetch weights / build binaries and exit")
    ap.add_argument("--smoke", action="store_true", help="Run headless verification match and exit")
    args = ap.parse_args()

    weights = ensure_assets(fetch=args.fetch, rebuild=args.build, log_cb=print)
    if args.setup_only:
        return 0

    sf_path = discover_stockfish(args.stockfish)
    if args.opponent == "stockfish" and not sf_path:
        print("Error: Stockfish binary not found locally. Pass --stockfish <path>.", file=sys.stderr)
        return 2

    cfg = MatchConfig(
        opponent=args.opponent,
        stockfish_path=sf_path,
        sf_elo=args.sf_elo,
        tc=args.tc,
        threads=args.threads,
        hash_mb=args.hash_mb,
        games=2 if args.smoke and args.games == 20 else args.games,
        pgn_path=Path(args.pgn),
        big_net=weights["big"],
        small_net=weights["small"],
        base_net=weights["base"],
    )

    if args.smoke:
        return run_smoke_test(cfg)

    dash = LiveMatchDashboard(cfg)
    dash.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
