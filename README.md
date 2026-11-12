# Bastion

A UCI chess engine written in C++17. Working name, change it freely in `src/main.cpp`.

Version 0.2 is the foundation plus the first tested improvements. The
long-term aim is a top-tier engine with NNUE evaluation and proven draw detection.

## What is in 0.2

- Bitboards with magic move generation
- Copy-make position with Zobrist hashing
- Alpha-beta search: iterative deepening, aspiration windows, transposition
  table, null move pruning, reverse futility pruning, late move reductions and
  pruning, killer and history move ordering, quiescence search
- Draw detection: repetition, 50-move rule, insufficient material
- **Sealed Regions test** (`isSealed` in `src/eval.cpp`): proves a draw when
  every pawn is blocked by a pawn and neither side's pieces can ever reach the
  other. The evaluation returns 0 for such positions.
- Static exchange evaluation for move ordering and pruning
- Futility, late move and SEE pruning, internal iterative reduction
- Hand-written evaluation with mobility, pawn structure and king safety
  (to be replaced by NNUE)

## Build

Linux, macOS, or Windows with MSYS2 or WSL:

    make

This produces the `bastion` executable. A compiler with C++17 support is needed
(g++ 9 or newer, or clang 10 or newer).

## Use

Bastion speaks UCI, so it loads into any chess GUI (Cute Chess, Arena, En Croissant).
Extra commands for development:

| Command | Purpose |
|---|---|
| `go perft N` | Count leaf nodes to depth N (move generator test) |
| `bench` | Fixed-depth search over test positions, prints nodes and speed |
| `sealed` | Run the Sealed Regions test on the current position |
| `eval` | Print the static evaluation |
| `fen` | Print the current position |

## Verification

Move generation matches the published perft counts:

| Position | Depth | Nodes |
|---|---|---|
| Start position | 6 | 119,060,324 |
| Kiwipete | 4 | 4,085,603 |
| Position 3 | 6 | 11,030,083 |
| Position 4 | 5 | 15,833,292 |
| Position 5 | 4 | 2,103,487 |
| Position 6 | 4 | 3,894,594 |

`python3 tools/selfplay_smoke.py ./bastion` plays the engine against itself and
fails if it crashes or returns an illegal move.

Sealed test examples:

- `r1bqkb1r/8/8/pppppppp/PPPPPPPP/8/8/R1BQKB1R w - - 0 1` gives `true`
- The same position with knights added gives `false`, because a knight can
  capture a pawn and open the position.

## Test results

Each change was accepted by an SPRT with bounds [0, 15] at 3s+0.03s, playing
the previous version (`tools/match.py --sprt`).

| Change | Games | Self-play Elo | Verdict |
|---|---|---|---|
| Static exchange evaluation | 184 | +87 (47 to 129) | Accepted |
| Pruning refinements | 170 | +94 (52 to 140) | Accepted |
| Evaluation terms | 36 | +298 (195 to 478) | Accepted |

Self-play gains overstate real gains. Against Stockfish 11 with
`UCI_LimitStrength` at 6s+0.06s:

| Version | Opponent setting | Score | Implied rating |
|---|---|---|---|
| 0.1 | 2000 / 2200 / 2350 | 77.5% / 42.5% / 30.0% | about 2200 |
| 0.2 | 2350 / 2500 | 61.0% / 45.7% | about 2450 |

These ratings are approximate (roughly plus or minus 80) and tied to
Stockfish 11's own scale at a fast time control.

## Roadmap

1. Singular extensions, continuation history, capture history
2. Fortress test suite to measure the Sealed Regions test
3. Self-play data generation and a first NNUE network trained with Bullet
4. Proof-aware search built on the Sealed Regions test
5. Multithreading, tablebases
