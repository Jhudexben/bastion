# Bastion

A UCI chess engine written in C++17. Working name, change it freely in `src/main.cpp`.

Version 0.2.2 is the foundation plus the first tested improvements. The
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
      src/position.cpp src/eval.cpp src/search.cpp

The page embeds the module as base64 in place of `__WASM_BASE64__`.
