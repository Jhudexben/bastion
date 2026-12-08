# Training 20261208-121627

- hidden 512, output buckets 8, input buckets 8
- networks written:
  - sfall-dg-s160.nnue
  - sfall-dg-s250.nnue
  - sfall-dg-s400.nnue
  - sfhard-dg-s160.nnue
  - sfhard-dg-s250.nnue
  - sfhard-dg-s400.nnue

Final lines of each run:
    === sfall: fine-tune of leela-r3.pt on sfall-* positions
    finished: 6.0M positions seen, val 0.02740, 0 min
    === sfhard: fine-tune of leela-r3.pt on sfhard-* positions
    finished: 1.9M positions seen, val 0.05070, 0 min
