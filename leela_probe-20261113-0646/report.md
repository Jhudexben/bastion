# Leela data probe

Root listing: 96 entries. First 40: cleanvisits-bt4tf13g-v7op1/, cv2-tau07-tail-bt4tf13g-v7debl-op1/, k2hybrid-bt4tf13g-v7op1/, run1/, run2/, run3/, test30/, test40/, test60/, test71/, test71_5/, test75/, test78/, test79/, test80/, test90/, test91/, LICENSE.txt, training-run1--20200711-2017.tar, training-run1--20200712-0817.tar, training-run1--20200713-0817.tar, training-run1--20210605-0516.tar, training-run1--20230415-1317.tar, training-run1--20230415-1417.tar, training-run1--20230505-0217.tar, training-run1--20230505-0317.tar, training-run1--20230505-0817.tar, training-run1--20230505-0917.tar, training-run1--20240819-1917.tar, training-run1--20250209-1017.tar, training-run1--20250209-1117.tar, training-run1--20250209-1217.tar, training-run1--20250209-1317.tar, training-run1--20250209-1417.tar, training-run1--20250209-1517.tar, training-run1--20250209-1617.tar, training-run1--20250209-1717.tar, training-run1--20250209-1817.tar, training-run1--20250209-1917.tar, training-run1--20250209-2017.tar
Directory 'test91/': 7279 tar files. First: training-run2-test91-20251220-0017.tar. Last: training-run2-test91-20261113-0617.tar
Sample file: https://storage.lczero.org/files/training_data/test91/training-run2-test91-20260601-1617.tar
Full size of that file: 134 MB
First member: training-run2-test91-20260601-1617/training.210499029.gz, 701904 bytes unpacked, record version 6
Stored ranks reversed relative to our convention: False

## Conversion
- games read: 3000, records: 335762, kept: 335762
- record versions (per game): {6: 3000}, input formats: {1: 3000}
- skipped: transformed 0, marked deleted 0, bad kings 0, overlapping pieces 0, bad pawns 0, bad values 0
- orientation: our pawns mean rank 1.90, their pawns 5.11 (0 = our back rank). Games whose own pawns pointed the other way (normal in some endgames): 0 of 3000

## Speed
- compressed size per kept position: 204 bytes
- download and read: 2.5 MB/s over 34 s (includes unpacking the stream)
- conversion: 47,162 positions per second on one core
- end to end on one core: 35.2 million positions per hour, so roughly 387 million in an 11-hour session before parallelising

## Labels
- score (centipawn-like, side to move): mean 13, std 804, share beyond 1000: 13.9%
- results for the side to move: loss 19.8%, draw 60.5%, win 19.7%
- pieces on board: mean 18.9, min 3, max 32

## Check against Bastion
- filter: total 50000 kept 39629 illegal 0 in-check 3039 noisy 7332
- correlation between Leela's score and Bastion's evaluation: 0.54 (should be clearly positive)
- sign agreement where Leela's score is beyond 150: 86.4%
- VERDICT: conversion looks correct

## Sample positions (ours are White, White to move)
- `rnbkqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR w - - 0 1`  score 26  result draw
- `8/8/2pkp1r1/p4p1p/P2P4/K1P1RPr1/8/7R w - - 0 1`  score -1  result draw
- `7B/8/3pp2P/1kp5/pP2bP2/P1K5/8/8 w - - 0 1`  score 18  result draw
- `r1b1rk2/q1p2ppp/p4n2/Bpbp4/3N4/4PP2/PPP2P1P/1KR1QB1R w - - 0 1`  score -7  result win
- `rnbkqbnr/pppppp1p/8/6p1/8/8/PPPPPPPP/RNBKQBNR w - - 0 1`  score 20  result loss
- `1kb1rr2/1pp5/p2p3R/3B4/PQ2pP2/1P6/2P2q2/1KR5 w - - 0 1`  score -1041  result win
- `8/2P5/b4K2/8/4p3/4Pk2/6p1/6B1 w - - 0 1`  score 15  result draw
- `8/8/1k4q1/8/3PK3/3R4/1r6/3Q4 w - - 0 1`  score -199  result draw
- `6R1/8/pk6/8/7r/K7/8/8 w - - 0 1`  score 0  result draw
- `1k6/p7/3r4/3nq3/2Q5/PP6/K1P4R/8 w - - 0 1`  score -16  result draw
- `8/8/8/4b3/p1k5/3n2P1/1P5P/1KN5 w - - 0 1`  score -1680  result loss
- `3R4/4kpp1/1nP5/KP6/8/8/P6p/4B2r w - - 0 1`  score 643  result draw
