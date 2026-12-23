// Fast secondary evaluation network (H <= 512, plain PSQT) for dual-net gating / split-depth eval.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace SmallNN {

constexpr int MAX_HIDDEN = 512;
constexpr int MAX_BUCKETS = 8;
constexpr int MAX_IN_BUCKETS = 8;

struct Accumulator {
    int16_t v[2][MAX_HIDDEN];
};

extern bool loaded;
extern int hidden;
extern int buckets;
extern int inBuckets;
// Extra outputs (BST4 files), stored after the main B2: head 0 is the small net's uncertainty
// (expected absolute difference from the big network's score).
extern int heads;

bool load(const std::string& path);
bool loadMemory(const unsigned char* data, size_t size);

int viewKey(int view, int kingSq);
void refresh(Accumulator& acc, int view, const uint8_t board[64], int kingSq);
void apply(Accumulator& dst, const Accumulator& src, int view, int kingSq,
           const int adds[2], const int subs[2]);
int evaluate(const Accumulator& acc, int stm, int pieceCount);
int evaluateHead(const Accumulator& acc, int stm, int pieceCount, int head);

}
