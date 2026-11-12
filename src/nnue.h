// Bastion chess engine - neural network evaluation.
// Architecture: (768 -> H) x 2 -> 1, squared clipped ReLU, one accumulator per
// side's point of view. Weights are trained by tools/train.py.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace NN {

constexpr int MAX_HIDDEN = 256;

struct Accumulator {
    int16_t v[2][MAX_HIDDEN];
};

extern bool loaded;
extern int hidden;

bool load(const std::string& path);
bool loadMemory(const unsigned char* data, size_t size);
void reset(Accumulator& acc);
void add(Accumulator& acc, int piece, int sq);
void sub(Accumulator& acc, int piece, int sq);
// Score in centipawns from the side to move's point of view.
int evaluate(const Accumulator& acc, int stm);

}
