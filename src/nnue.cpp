// Bastion chess engine - neural network evaluation
#include "nnue.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace NN {

bool loaded = false;
int hidden = 0;

int buckets = 1;

static int16_t W1[768][MAX_HIDDEN];
static int16_t B1[MAX_HIDDEN];
static int16_t W2[MAX_BUCKETS][2 * MAX_HIDDEN];
static int32_t B2[MAX_BUCKETS];
static int32_t outScale = 400;

constexpr int QA = 255, QB = 64;

// Two file formats:
//   "BSTN": int32 hidden, then W1, B1, W2, B2 for a single output (scale 400).
//   "BST2": int32 hidden, int32 buckets, int32 scale, then W1, B1, W2 per bucket, B2 per bucket.
bool loadMemory(const unsigned char* d, size_t size) {
    int32_t h = 0, nb = 1, sc = 400;
    size_t head = 8;
    if (size < 16) return false;
    if (std::memcmp(d, "BST2", 4) == 0) {
        std::memcpy(&h, d + 4, 4); std::memcpy(&nb, d + 8, 4); std::memcpy(&sc, d + 12, 4);
        head = 16;
    } else if (std::memcmp(d, "BSTN", 4) == 0) {
        std::memcpy(&h, d + 4, 4);
    } else return false;
    if (h <= 0 || h > MAX_HIDDEN || nb <= 0 || nb > MAX_BUCKETS || sc <= 0 || sc > 4000) return false;
    size_t need = head + size_t(768) * h * 2 + size_t(h) * 2 + size_t(nb) * h * 4 + size_t(nb) * 4;
    if (size < need) return false;
    const unsigned char* p = d + head;
    for (int i = 0; i < 768; i++) { std::memcpy(W1[i], p, size_t(h) * 2); p += size_t(h) * 2; }
    std::memcpy(B1, p, size_t(h) * 2); p += size_t(h) * 2;
    for (int k = 0; k < nb; k++) { std::memcpy(W2[k], p, size_t(h) * 4); p += size_t(h) * 4; }
    std::memcpy(B2, p, size_t(nb) * 4);
    hidden = h; buckets = nb; outScale = sc;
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

static const int16_t ZERO_ROW[MAX_HIDDEN] = {};

void apply(Accumulator& dst, const Accumulator& src, const int adds[2], const int subs[2]) {
    for (int view = 0; view < 2; view++) {
        const int16_t* row[4];
        for (int j = 0; j < 4; j++) {
            int code = j < 2 ? adds[j] : subs[j - 2];
            if (code < 0) { row[j] = ZERO_ROW; continue; }
            int piece = code >> 6, sq = code & 63;
            row[j] = W1[view == 0 ? featW(piece, sq) : featB(piece, sq)];
        }
        const int16_t* in = src.v[view];
        int16_t* out = dst.v[view];
        const int16_t *a0 = row[0], *a1 = row[1], *s0 = row[2], *s1 = row[3];
        for (int i = 0; i < hidden; i++)
            out[i] = int16_t(in[i] + a0[i] + a1[i] - s0[i] - s1[i]);
    }
}

int evaluate(const Accumulator& acc, int stm, int pieceCount) {
    const int16_t* us = acc.v[stm];
    const int16_t* them = acc.v[stm ^ 1];
    // Output bucket by piece count: 2-5 pieces use bucket 0, ..., 30-32 use the last one.
    int k = buckets == 1 ? 0 : std::clamp((pieceCount - 2) / 4, 0, buckets - 1);
    const int16_t* w = W2[k];
    int64_t sum = 0;
    int i = 0;
#ifdef __AVX2__
    // 16 neurons at a time. v is clamped to 0..255 and |w| <= 127, so v*w fits in 16 bits;
    // madd then forms (v*w)*v and adds neighbours into 32-bit lanes. With at most 512
    // neurons per side each lane stays below 2^31. The result is identical to the plain loop.
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
    __m256i acc32 = _mm256_setzero_si256();
    for (; i + 16 <= hidden; i += 16) {
        __m256i a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(us + i)), zero), qa);
        __m256i b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(them + i)), zero), qa);
        __m256i wa = _mm256_loadu_si256((const __m256i*)(w + i));
        __m256i wb = _mm256_loadu_si256((const __m256i*)(w + hidden + i));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(a, wa), a));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(b, wb), b));
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256((__m256i*)lanes, acc32);
    for (int k2 = 0; k2 < 8; k2++) sum += lanes[k2];
#endif
    for (; i < hidden; i++) {
        int32_t a = std::clamp<int32_t>(us[i], 0, QA);
        int32_t b = std::clamp<int32_t>(them[i], 0, QA);
        sum += a * w[i] * a + b * w[hidden + i] * b;
    }
    return int((sum / QA + B2[k]) * outScale / (QA * QB));
}

}
