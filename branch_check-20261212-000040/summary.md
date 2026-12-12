# Branch check 20261212-000040 (feat/dataset-and-policy)

- datagen test records: 2273
- THR1 + THR2 exactness:
  - THR1 A hidden 512 king buckets 8: 1500 positions, EXACT
  - THR1 ACDE hidden 512 king buckets 8: 1500 positions, EXACT
  - THR1 ABCDE hidden 512 king buckets 8: 1500 positions, EXACT
  - THR1 ACDE hidden 64 king buckets 1: 1500 positions, EXACT
  - THR2 A hidden 512 king buckets 8: 1500 positions, EXACT
  - THR2 ACDE hidden 512 king buckets 8: 1500 positions, EXACT
  - THR2 ABCDE hidden 512 king buckets 8: 1500 positions, EXACT
  - THR2 ACDE hidden 64 king buckets 1: 1500 positions, EXACT
- ACC_CHECK THR2 bench:
  - bench nodes 1060136 time 18438 nps 57497
- ACC_CHECK perft 4:
  - perft 4 nodes 197281 time 134 nps 1472246
  - perft 4 nodes 4085603 time 2451 nps 1666912
distill_policy selftest: ok
- harvest smoke: harvest done: seen 60 written 48 skipped 8 disagreed 4 in 0 s
- train_gpu --selftest: selftest decode: ok;selftest engine vs integer reference: ok;selftest float model vs engine: median difference 4.46 centipawns ok;selftest feature range: ok;
- Release bench NPS (Kaggle VM):
  - plain: bench nodes 192602 time 359 nps 536495
  - tACDE THR1: bench nodes 192602 time 1007 nps 191263
  - tACDE THR2: bench nodes 192602 time 933 nps 206433
