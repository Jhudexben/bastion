# Training 20261207-205544

- hidden 512, output buckets 8, input buckets 1
- networks written:
  - deep-pd-s160.nnue
  - deep-pd-s250.nnue
  - deep-pd-s400.nnue
  - orig-pd-s160.nnue
  - orig-pd-s250.nnue
  - orig-pd-s400.nnue

Final lines of each run:
    === deep: fine-tune of self-g5.pt on deep-* positions
    finished: 12.7M positions seen, val 0.00997, 1 min
    === orig: fine-tune of self-g5.pt on orig-* positions
    finished: 12.7M positions seen, val 0.00908, 1 min
