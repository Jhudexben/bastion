// Bastion chess engine - neural network evaluation
#include "nnue.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace NN {

bool loaded = false;
int hidden = 0;

static int16_t W1[768][MAX_HIDDEN];
static int16_t B1[MAX_HIDDEN];
static int16_t W2[2 * MAX_HIDDEN];
static int32_t B2;

constexpr int QA = 255, QB = 64, SCALE = 400;

bool loadMemory(const unsigned char* d, size_t size) {
    int32_t h = 0;
    if (size < 8 || std::memcmp(d, "BSTN", 4) != 0) return false;
    std::memcpy(&h, d + 4, 4);
    if (h <= 0 || h > MAX_HIDDEN) return false;
    size_t need = 8 + size_t(768) * h * 2 + size_t(h) * 2 + size_t(h) * 4 + 4;
    if (size < need) return false;
    const unsigned char* p = d + 8;
    for (int i = 0; i < 768; i++) { std::memcpy(W1[i], p, size_t(h) * 2); p += size_t(h) * 2; }
    std::memcpy(B1, p, size_t(h) * 2); p += size_t(h) * 2;
    std::memcpy(W2, p, size_t(h) * 4); p += size_t(h) * 4;
    std::memcpy(&B2, p, 4);
    hidden = h;
    loaded = true;
    return true;
}

bool load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<unsigned char> buf;
    unsigned char chunk[65536];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) buf.insert(buf.end(), chunk, chunk + n);
    std::fclose(f);
    return loadMemory(buf.data(), buf.size());
}

void reset(Accumulator& acc) {
    std::memcpy(acc.v[0], B1, sizeof(int16_t) * hidden);
    std::memcpy(acc.v[1], B1, sizeof(int16_t) * hidden);
}

// Feature index of a piece on a square, seen from White's and from Black's side
static inline int featW(int piece, int sq) { return piece * 64 + sq; }
static inline int featB(int piece, int sq) { return ((piece + 6) % 12) * 64 + (sq ^ 56); }

void add(Accumulator& acc, int piece, int sq) {
    const int16_t* w = W1[featW(piece, sq)];
    const int16_t* b = W1[featB(piece, sq)];
    for (int i = 0; i < hidden; i++) { acc.v[0][i] += w[i]; acc.v[1][i] += b[i]; }
}

void sub(Accumulator& acc, int piece, int sq) {
    const int16_t* w = W1[featW(piece, sq)];
    const int16_t* b = W1[featB(piece, sq)];
    for (int i = 0; i < hidden; i++) { acc.v[0][i] -= w[i]; acc.v[1][i] -= b[i]; }
}

int evaluate(const Accumulator& acc, int stm) {
    const int16_t* us = acc.v[stm];
    const int16_t* them = acc.v[stm ^ 1];
    int64_t sum = 0;
    for (int i = 0; i < hidden; i++) {
        int32_t a = std::clamp<int32_t>(us[i], 0, QA);
        int32_t b = std::clamp<int32_t>(them[i], 0, QA);
        sum += a * W2[i] * a + b * W2[hidden + i] * b;
    }
    return int((sum / QA + B2) * SCALE / (QA * QB));
}

}
