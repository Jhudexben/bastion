#include "threatnet.h"
#include "position.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace ThreatNet {

bool loaded = false;
int mask = 0;
int cap = 0;
static std::vector<int16_t> table;   // rows x NN::hidden

// Same cap as tools/train_gpu.py (THREAT_CAP), so engine and trainer see the same features.
static int capFor(int m) {
    int c = (m & 1 ? 64 : 0) + (m & 2 ? 64 : 0) + (m & 4 ? 24 : 0) + (m & 8 ? 24 : 0) + (m & 16 ? 8 : 0);
    return std::min(160, c);
}

// A threat network is an ordinary network file followed by int16 rows and a 16-byte footer:
// "THR1", mask, row count, hidden size.
bool load(const std::string& path) {
    loaded = false; mask = 0; cap = 0; table.clear();
    if (!NN::load(path)) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return true;
    unsigned char foot[16];
    bool magic = std::fseek(f, -16, SEEK_END) == 0 && std::fread(foot, 1, 16, f) == 16
                 && std::memcmp(foot, "THR1", 4) == 0;
    bool ok = false;
    if (magic) {
        int32_t m, c, h;
        std::memcpy(&m, foot + 4, 4); std::memcpy(&c, foot + 8, 4); std::memcpy(&h, foot + 12, 4);
        if (h == NN::hidden && c > 0 && c == Threats::count(m)) {
            table.resize(size_t(c) * h);
            ok = std::fseek(f, -16 - long(table.size() * 2), SEEK_END) == 0
                 && std::fread(table.data(), 2, table.size(), f) == table.size();
            if (ok) { loaded = true; mask = m; cap = capFor(m); }
        }
    }
    std::fclose(f);
    if (magic && !ok) { table.clear(); NN::loaded = false; return false; }
    return true;
}

void copy(ThreatAcc& dst, const ThreatAcc& src) {
    const size_t bytes = sizeof(int32_t) * size_t(NN::hidden);
    std::memcpy(dst.v[0], src.v[0], bytes);
    std::memcpy(dst.v[1], src.v[1], bytes);
}

static void sumRowsZero(int32_t* dst, const uint32_t* idx, int n) {
    const int h = NN::hidden;
    const int16_t* tbl = table.data();
    int i = 0;
#ifdef __AVX2__
    constexpr int BLOCK = 64;   // 8 YMM registers = 64 int32s kept in registers per strip
    for (; i + BLOCK <= h; i += BLOCK) {
        __m256i r0 = _mm256_setzero_si256(), r1 = _mm256_setzero_si256();
        __m256i r2 = _mm256_setzero_si256(), r3 = _mm256_setzero_si256();
        __m256i r4 = _mm256_setzero_si256(), r5 = _mm256_setzero_si256();
        __m256i r6 = _mm256_setzero_si256(), r7 = _mm256_setzero_si256();
        for (int k = 0; k < n; k++) {
            const int16_t* w = tbl + size_t(idx[k]) * h + i;
            r0 = _mm256_add_epi32(r0, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w +  0))));
            r1 = _mm256_add_epi32(r1, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w +  8))));
            r2 = _mm256_add_epi32(r2, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 16))));
            r3 = _mm256_add_epi32(r3, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 24))));
            r4 = _mm256_add_epi32(r4, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 32))));
            r5 = _mm256_add_epi32(r5, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 40))));
            r6 = _mm256_add_epi32(r6, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 48))));
            r7 = _mm256_add_epi32(r7, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 56))));
        }
        _mm256_storeu_si256((__m256i*)(dst + i +  0), r0);
        _mm256_storeu_si256((__m256i*)(dst + i +  8), r1);
        _mm256_storeu_si256((__m256i*)(dst + i + 16), r2);
        _mm256_storeu_si256((__m256i*)(dst + i + 24), r3);
        _mm256_storeu_si256((__m256i*)(dst + i + 32), r4);
        _mm256_storeu_si256((__m256i*)(dst + i + 40), r5);
        _mm256_storeu_si256((__m256i*)(dst + i + 48), r6);
        _mm256_storeu_si256((__m256i*)(dst + i + 56), r7);
    }
    for (; i + 16 <= h; i += 16) {
        __m256i r0 = _mm256_setzero_si256(), r1 = _mm256_setzero_si256();
        for (int k = 0; k < n; k++) {
            const int16_t* w = tbl + size_t(idx[k]) * h + i;
            r0 = _mm256_add_epi32(r0, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 0))));
            r1 = _mm256_add_epi32(r1, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 8))));
        }
        _mm256_storeu_si256((__m256i*)(dst + i + 0), r0);
        _mm256_storeu_si256((__m256i*)(dst + i + 8), r1);
    }
#endif
    for (; i < h; i++) {
        int32_t s = 0;
        for (int k = 0; k < n; k++) s += tbl[size_t(idx[k]) * h + i];
        dst[i] = s;
    }
}

static void applyViewDelta(int32_t* dst, const int32_t* src,
                           const uint32_t* addIdx, int nAdd,
                           const uint32_t* subIdx, int nSub) {
    const int h = NN::hidden;
    const int16_t* tbl = table.data();
    int i = 0;
#ifdef __AVX2__
    constexpr int BLOCK = 64;
    for (; i + BLOCK <= h; i += BLOCK) {
        __m256i r0 = _mm256_loadu_si256((const __m256i*)(src + i +  0));
        __m256i r1 = _mm256_loadu_si256((const __m256i*)(src + i +  8));
        __m256i r2 = _mm256_loadu_si256((const __m256i*)(src + i + 16));
        __m256i r3 = _mm256_loadu_si256((const __m256i*)(src + i + 24));
        __m256i r4 = _mm256_loadu_si256((const __m256i*)(src + i + 32));
        __m256i r5 = _mm256_loadu_si256((const __m256i*)(src + i + 40));
        __m256i r6 = _mm256_loadu_si256((const __m256i*)(src + i + 48));
        __m256i r7 = _mm256_loadu_si256((const __m256i*)(src + i + 56));
        for (int k = 0; k < nAdd; k++) {
            const int16_t* w = tbl + size_t(addIdx[k]) * h + i;
            r0 = _mm256_add_epi32(r0, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w +  0))));
            r1 = _mm256_add_epi32(r1, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w +  8))));
            r2 = _mm256_add_epi32(r2, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 16))));
            r3 = _mm256_add_epi32(r3, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 24))));
            r4 = _mm256_add_epi32(r4, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 32))));
            r5 = _mm256_add_epi32(r5, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 40))));
            r6 = _mm256_add_epi32(r6, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 48))));
            r7 = _mm256_add_epi32(r7, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 56))));
        }
        for (int k = 0; k < nSub; k++) {
            const int16_t* w = tbl + size_t(subIdx[k]) * h + i;
            r0 = _mm256_sub_epi32(r0, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w +  0))));
            r1 = _mm256_sub_epi32(r1, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w +  8))));
            r2 = _mm256_sub_epi32(r2, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 16))));
            r3 = _mm256_sub_epi32(r3, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 24))));
            r4 = _mm256_sub_epi32(r4, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 32))));
            r5 = _mm256_sub_epi32(r5, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 40))));
            r6 = _mm256_sub_epi32(r6, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 48))));
            r7 = _mm256_sub_epi32(r7, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 56))));
        }
        _mm256_storeu_si256((__m256i*)(dst + i +  0), r0);
        _mm256_storeu_si256((__m256i*)(dst + i +  8), r1);
        _mm256_storeu_si256((__m256i*)(dst + i + 16), r2);
        _mm256_storeu_si256((__m256i*)(dst + i + 24), r3);
        _mm256_storeu_si256((__m256i*)(dst + i + 32), r4);
        _mm256_storeu_si256((__m256i*)(dst + i + 40), r5);
        _mm256_storeu_si256((__m256i*)(dst + i + 48), r6);
        _mm256_storeu_si256((__m256i*)(dst + i + 56), r7);
    }
    for (; i + 16 <= h; i += 16) {
        __m256i r0 = _mm256_loadu_si256((const __m256i*)(src + i + 0));
        __m256i r1 = _mm256_loadu_si256((const __m256i*)(src + i + 8));
        for (int k = 0; k < nAdd; k++) {
            const int16_t* w = tbl + size_t(addIdx[k]) * h + i;
            r0 = _mm256_add_epi32(r0, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 0))));
            r1 = _mm256_add_epi32(r1, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 8))));
        }
        for (int k = 0; k < nSub; k++) {
            const int16_t* w = tbl + size_t(subIdx[k]) * h + i;
            r0 = _mm256_sub_epi32(r0, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 0))));
            r1 = _mm256_sub_epi32(r1, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + 8))));
        }
        _mm256_storeu_si256((__m256i*)(dst + i + 0), r0);
        _mm256_storeu_si256((__m256i*)(dst + i + 8), r1);
    }
#endif
    for (; i < h; i++) {
        int32_t s = src[i];
        for (int k = 0; k < nAdd; k++) s += tbl[size_t(addIdx[k]) * h + i];
        for (int k = 0; k < nSub; k++) s -= tbl[size_t(subIdx[k]) * h + i];
        dst[i] = s;
    }
}

void refresh(ThreatAcc& dst, const uint8_t board[64], const uint64_t pieces[6], const uint64_t colors[2], int& nThreats) {
    uint32_t idxW[Threats::MAX_ACTIVE], idxB[Threats::MAX_ACTIVE];
    const int total = Threats::featuresBoth(board, pieces, colors, mask, cap, idxW, idxB);
    nThreats = total;
    const int n = std::min(total, cap);
    sumRowsZero(dst.v[0], idxW, n);
    sumRowsZero(dst.v[1], idxB, n);
}

void applyDelta(ThreatAcc& dst, const ThreatAcc& src, const Threats::ThreatDelta& delta) {
    applyViewDelta(dst.v[0], src.v[0], delta.addW, delta.nAdd, delta.subW, delta.nSub);
    applyViewDelta(dst.v[1], src.v[1], delta.addB, delta.nAdd, delta.subB, delta.nSub);
}

const NN::Accumulator& acc(const Position& pos) {
    pos.ensureAcc();
    if (!loaded) return pos.acc;
    static thread_local NN::Accumulator scratch;
    const int h = NN::hidden;
    for (int view = 0; view < 2; view++) {
        const int16_t* base = pos.acc.v[view];
        const int32_t* tv = pos.tacc.v[view];
        int16_t* out = scratch.v[view];
        int i = 0;
#ifdef __AVX2__
        for (; i + 16 <= h; i += 16) {
            __m256i lo = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(base + i))),
                                          _mm256_loadu_si256((const __m256i*)(tv + i)));
            __m256i hi = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(base + i + 8))),
                                          _mm256_loadu_si256((const __m256i*)(tv + i + 8)));
            _mm256_storeu_si256((__m256i*)(out + i), _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8));
        }
#endif
        for (; i < h; i++)
            out[i] = int16_t(std::clamp<int32_t>(int32_t(base[i]) + tv[i], -32768, 32767));
    }
    return scratch;
}

int evaluate(const Position& pos) {
    pos.ensureAcc();
    const int pc = popcount(pos.occ());
    return loaded ? NN::evaluate(pos.acc, pos.tacc.v, pos.stm, pc)
                  : NN::evaluate(pos.acc, pos.stm, pc);
}

int evaluateHead(const Position& pos, int head) {
    pos.ensureAcc();
    const int pc = popcount(pos.occ());
    return loaded ? NN::evaluateHead(pos.acc, pos.tacc.v, pos.stm, pc, head)
                  : NN::evaluateHead(pos.acc, pos.stm, pc, head);
}

#ifdef ACC_CHECK
void verify(const Position& pos) {
    if (!loaded) return;
    const int h = NN::hidden;
    const U64 occ = pos.occ();
    uint32_t idx[Threats::MAX_ACTIVE];
    for (int view = 0; view < 2; view++) {
        const int rawN = Threats::features(pos.board, occ, view, mask, idx);
        const int n = std::min(rawN, cap);
        std::vector<int32_t> expected(h, 0);
        for (int k = 0; k < n; k++) {
            const int16_t* w = &table[size_t(idx[k]) * h];
            for (int i = 0; i < h; i++) expected[i] += w[i];
        }
        if (rawN != pos.nThreats || std::memcmp(expected.data(), pos.tacc.v[view], sizeof(int32_t) * h) != 0) {
            std::fprintf(stderr, "THREAT ACC_CHECK mismatch view %d (n=%d vs %d) at %s\n",
                         view, pos.nThreats, rawN, pos.fen().c_str());
            std::abort();
        }
    }
}
#endif

}  // namespace ThreatNet
