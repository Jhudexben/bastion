# Threat inputs (in progress)

Goal: let the network see attacks directly, not only where pieces stand. Stockfish 18 added
"threat inputs" (a subset of piece-square to piece-square pairs) after about half a year of work;
PlentyChess and Yukari merged their own versions. Some other engines reported no gain, so this is
tested like everything else.

Bastion's version (simpler than Stockfish's): one feature per (attacking piece, attacked piece,
attacked square), per point of view, 12 x 12 x 64 = 9,216 features. Defended pieces count too.

Measured (src/threats.cpp): about 24 active features per middlegame position (up to about 60),
12 in endgames; 0.57 microseconds per position on one core, so the trainer can compute them on
the CPU while the GPU trains.

Steps:
1. [done] Feature extractor in C++ with a C entry point for the trainer (ctypes).
2. Trainer: --threats adds a 9,216 x H table summed into each accumulator; loader computes the
   features per chunk; export as BST5 (threat table after W1).
3. Engine: read BST5; per evaluation add the threat rows to a copy of the accumulator (computed
   from scratch first; incremental updates only if the idea passes).
4. Train a 512 net with threats on the same Leela data as n6 and compare val loss and Elo, with a
   plain 512 net trained the same length as the control.

Update 2026-11-29: five feature groups (src/threats.h), each on its own switch:
A attacker -> attacked piece on square (9,216); B Stockfish-style full pairs, attacker square
included, reachable pairs only (90,384); C king zone: empty squares next to a king attacked, by
piece, direction and king region (768); D pins and x-rays: slider, piece in between, piece behind
(864); E loose pieces: attacked by a cheaper piece, or attacked and undefended (1,536).
Measured per middlegame position: A 24 active, B 24, C 7.5, D 7, E 0.5; all together 63 active and
2.3 us per position on one core. Pin and loose-piece features unit-checked on a hand-made position.
Trainer: --threats letters adds a zero-initialised table, so a threat net starts as the plain net.
threat_test job trains plain, A, AB, AC, AD, AE and ABCDE on the same 600M Leela positions with the
same validation set and compares the losses. Engine support only for the winner.

Update 2026-12-22: group R = group A with the victim square folded into its 2x2 board region
(12 x 12 x 16 = 2,304 features), so the chosen CDR set (C+D+R, mask 44) has 3,936 rows instead of
the 12,384 of ACDE and fits in cache. Threat totals support int16 rows (THR1) and int8 rows
(THR2, QA/4, wtScale 4); CDR THR2 at H512 is about 2 MB. The incremental update cancels rows that
are both removed and added (common with R) and multiplies remaining rows by their signed count,
which removes about 38% of row loads while staying bit-exact. Dual-net: a small H<=128 net can
carry an uncertainty head (BST4 extra output) distilled from the big network; the search gate
uses SmallGateBase + SmallGateK * predicted error instead of the fixed 180 cp margin.
Threat-delta correction history (ThrCorr, default 0) keys a correction table by the threat-row
delta of the move played; it is queued for an SPRT.
