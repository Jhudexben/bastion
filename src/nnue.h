// Bastion chess engine - neural network evaluation.
// Architecture: (768 -> H) x 2 -> B outputs, squared clipped ReLU, one accumulator per
// side's point of view. The output used depends on how many pieces are on the board.
// Weights are trained by tools/train.py (CPU) or tools/train_gpu.py (GPU).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace NN {

constexpr int MAX_HIDDEN = 512;
constexpr int MAX_BUCKETS = 8;

struct Accumulator {
    int16_t v[2][MAX_HIDDEN];
};

extern bool loaded;
extern int hidden;
extern int buckets;

bool load(const std::string& path);
bool loadMemory(const unsigned char* data, size_t size);
void reset(Accumulator& acc);
void add(Accumulator& acc, int piece, int sq);
void sub(Accumulator& acc, int piece, int sq);
// Score in centipawns from the side to move's point of view.
// dst = src with up to two pieces added and two removed, in one pass.
// Each entry is piece * 64 + square, or -1 for "none".
void apply(Accumulator& dst, const Accumulator& src, const int adds[2], const int subs[2]);
// pieceCount is the number of pieces on the board, kings included.
int evaluate(const Accumulator& acc, int stm, int pieceCount);

}
