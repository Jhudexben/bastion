// Bastion chess engine - neural network evaluation.
// Architecture: (IB x 768 -> H) x 2 -> B outputs, squared clipped ReLU, one accumulator per
// side's point of view.
//   IB input buckets: each side's features depend on where its own king stands. With more
//      than one bucket the board is also mirrored left to right so that the king is always
//      on files a-d, which halves what the network has to learn.
//   B output buckets, chosen by how many pieces are on the board.
// Weights are trained by tools/train_gpu.py.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace NN {

constexpr int MAX_HIDDEN = 1024;
constexpr int MAX_BUCKETS = 8;
constexpr int MAX_IN_BUCKETS = 8;

struct Accumulator {
    int16_t v[2][MAX_HIDDEN];
};

extern bool loaded;
extern int hidden;
extern int buckets;
extern int inBuckets;
// Extra outputs (BST4 files). Each uses the same hidden layer as the main score.
//   head 0: draw chance, as a logit in the same units as the main score
//   head 1: expected size of the main score's error (uncertainty)
extern int heads;

bool load(const std::string& path);
bool loadMemory(const unsigned char* data, size_t size);

// Which weights a side's point of view uses, given that side's king square. When this value
// changes after a move, that view must be rebuilt from scratch, not updated.
int viewKey(int view, int kingSq);
// Rebuilds one view of the accumulator from the whole board (board[sq] = piece or 12 = empty).
void refresh(Accumulator& acc, int view, const uint8_t board[64], int kingSq);
// dst view = src view with up to two pieces added and two removed. Entries are
// piece * 64 + square, or -1 for none. kingSq is that view's own king square.
void apply(Accumulator& dst, const Accumulator& src, int view, int kingSq,
           const int adds[2], const int subs[2]);
// Score in centipawns from the side to move's point of view.
// pieceCount is the number of pieces on the board, kings included.
int evaluate(const Accumulator& acc, int stm, int pieceCount);
int evaluate(const Accumulator& acc, const int32_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount);
int evaluate(const Accumulator& acc, const int16_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount);
// BST5 networks add cross-neuron pairwise terms a[i]*a[i+H/2]*w to the quadratic output.
// The same calculation with an extra output's weights (0 <= head < heads).
int evaluateHead(const Accumulator& acc, int stm, int pieceCount, int head);
int evaluateHead(const Accumulator& acc, const int32_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount, int head);
int evaluateHead(const Accumulator& acc, const int16_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount, int head);
int outputScale();

}
