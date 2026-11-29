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
