# Training 20261114-0253

- hidden 512, output buckets 8
- networks written:
  - leela-s160.nnue
  - leela-s250.nnue
  - leela-s400.nnue
  - mix-s160.nnue
  - mix-s250.nnue
  - mix-s400.nnue
  - self-s400.nnue

Final lines of each run:
    === self: self-play data only
    finished: 789.9M positions seen, val 0.00765, 45 min
    === leela: Leela data only
    finished: 1823.0M positions seen, val 0.01552, 102 min
    === mix: leela network fine-tuned on self-play data
    finished: 98.7M positions seen, val 0.00782, 6 min
