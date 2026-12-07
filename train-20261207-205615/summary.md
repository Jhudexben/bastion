# Training 20261207-205615

- hidden 512, output buckets 8, input buckets 8
- networks written:
  - deep-lg-s160.nnue
  - deep-lg-s250.nnue
  - deep-lg-s400.nnue
  - orig-lg-s160.nnue
  - orig-lg-s250.nnue
  - orig-lg-s400.nnue

Final lines of each run:
    === deep: fine-tune of leela-r3.pt on deep-* positions
    finished: 9.0M positions seen, val 0.00860, 1 min
    === orig: fine-tune of leela-r3.pt on orig-* positions
    finished: 9.0M positions seen, val 0.00782, 1 min
