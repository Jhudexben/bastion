# Bastion

A UCI chess engine written in C++17. Working name, change it freely in `src/main.cpp`.

Version 0.3 adds a neural network evaluation trained on the engine's own games. The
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

## Sealed Regions test

`isSealed` proves a draw when all of these hold:

1. Every pawn is blocked head-on by another pawn.
2. No pawn attacks an enemy pawn.
3. No piece can ever reach a square from which it attacks an enemy pawn, or a
   square where an enemy pawn could capture it.
4. Neither king can reach an undefended enemy pawn. Kings can never enter
   squares attacked by the frozen pawns.
5. The squares the two armies can reach never overlap.

The test over-estimates where pieces can go, so it only answers "true" when
the draw is certain. It misses many real fortresses, by design.

`tools/sealed_test.cpp` is a property test: it generates random blocked
positions and, for every one the detector accepts, checks that each legal move
is a non-capturing piece move with no check that leads to another sealed
position. Latest run: 1,717 distinct sealed positions, 101,324 positions
visited, 456,526 legal moves checked, 0 violations.

This test caught a real bug. Version 0.2 and earlier wrongly accepted flat
pawn walls (for example pawns on a4 to h4 against a5 to h5), where pawns can
simply capture each other. Condition 2 was missing. Fixed in 0.2.1.

Example: `4k3/8/8/p1p1p1p1/PpPpPpPp/1P1P1P1P/8/3BKB2 w - - 0 1`. White is two
bishops up but can never attack anything. Bastion reports a proven draw
instantly. Stockfish 11 evaluates it as +9.22 at depth 60.

## Neural network evaluation

From 0.3 the evaluation is a small network, (768 -> 128) x 2 -> 1 with squared
clipped ReLU, stored in `nets/`. `make` copies it next to the executable as
`bastion.nnue`, and the engine loads that file at start. Without it the engine
falls back to the hand-written evaluation.

The pipeline:

1. `./bastion datagen <games> <nodes> <seed> <file>` plays self-play games from
   random openings and writes quiet positions with their search score and the
   game result (28 bytes each).
2. `python3 tools/train.py --data <files> --out net.nnue --hidden 128` trains
   the network. It needs only numpy and scipy and runs on a CPU.
3. The new network is tested by SPRT before it replaces the old one.

| Network | Training data | Result vs hand-written evaluation |
|---|---|---|
| n1, hidden 64 | 2.0M positions labelled by the hand-written evaluation | +34 Elo (7 to 62) over 452 games, SPRT inconclusive |
| n2, hidden 128 | the same plus 2.3M positions labelled by n1 | +122 Elo (72 to 178) over 148 games, SPRT accepted |

The engine's integer network arithmetic was checked against an independent
Python implementation on four positions and matched exactly.

## Endgame draw knowledge

`drawScale` in `src/eval.cpp` scales the evaluation down in textbook drawn or
drawish endings: lone minor piece, two knights against a bare king, pawnless
endings with only a minor piece extra, rook pawns with the defending king at
the queening corner (with no pieces or with the wrong-coloured bishop), and
opposite-coloured bishops. Verified on known positions, not by Elo: these
endings are too rare to measure in a few hundred games.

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
| 0.3 | 2600 / 2750 | 52.9% / 38.0% | about 2640 |

These ratings are approximate (roughly plus or minus 80) and tied to
Stockfish 11's own scale at a fast time control.

## Roadmap

1. Singular extensions, continuation history, capture history
2. Fortress test suite to measure the Sealed Regions test
3. Self-play data generation and a first NNUE network trained with Bullet
4. Proof-aware search built on the Sealed Regions test
5. Multithreading, tablebases

## Browser version

`web/template.html` is a phone-friendly page for playing against the engine.
The engine is compiled to WebAssembly from `src/wasm_api.cpp` with zig:

    python3 -m ziglang c++ -target wasm32-wasi -O2 -s -std=c++17 -fno-exceptions \
      -fno-rtti -DNDEBUG -mexec-model=reactor -Wl,--max-memory=268435456 \
      -Wl,--strip-all -o web/bastion.wasm src/wasm_api.cpp src/bitboard.cpp \
      src/position.cpp src/eval.cpp src/search.cpp src/nnue.cpp

Run `python3 tools/embed_net.py nets/bastion-n2.nnue src/net_data.h` first so the
network is compiled into the module. The page embeds the module as base64 in place of `__WASM_BASE64__`.
