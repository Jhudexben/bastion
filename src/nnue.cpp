// Bastion chess engine - neural network evaluation
#include "nnue.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define NNUE_X86 1
static inline bool cpuAvx512() {
    static const bool v = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    return v;
}
#endif

namespace NN {

bool loaded = false;
int hidden = 0;

int buckets = 1;
int inBuckets = 1;
int heads = 0;

static int16_t W1[MAX_IN_BUCKETS * 768][MAX_HIDDEN];
alignas(32) static int16_t B1[MAX_HIDDEN];
alignas(32) static int16_t W2[MAX_BUCKETS][2 * MAX_HIDDEN];
static int32_t B2[MAX_BUCKETS];
alignas(32) static int16_t W2H[2][MAX_BUCKETS][2 * MAX_HIDDEN];
static int32_t B2H[2][MAX_BUCKETS];
// BST5: pairwise cross terms. For i < hidden/2 the output gains
//   a[i]*a[i+H/2]*WX[k][i] + b[i]*b[i+H/2]*WX[k][H/2+i],
// folded into the same int64 sum before the /QA normalisation.
alignas(32) static int16_t WX[MAX_BUCKETS][MAX_HIDDEN];
static int32_t BX[MAX_BUCKETS];
static bool hasWX = false;
static int32_t outScale = 400;
struct CacheEntry {
    alignas(32) int16_t acc[MAX_HIDDEN];
    uint64_t pieces[12];
    bool valid;
};
static thread_local CacheEntry cache[2][2 * MAX_IN_BUCKETS];

constexpr int QA = 255, QB = 64;

// King bucket for a king on files a-d (after mirroring), by square:
//   rank 1: a, b, c, d each their own bucket (0-3); rank 2: a-b -> 4, c-d -> 5;
//   ranks 3-4 -> 6; ranks 5-8 -> 7.
static int bucketOf(int ks) {
    int f = ks & 7, r = ks >> 3;
    if (r == 0) return f;
    if (r == 1) return f < 2 ? 4 : 5;
    return r < 4 ? 6 : 7;
}

// File formats:
//   "BSTN": int32 hidden; W1, B1, W2, B2 for one output (scale 400).
//   "BST2": int32 hidden, buckets, scale; W1, B1, W2 per bucket, B2 per bucket.
//   "BST3": int32 hidden, buckets, scale, input buckets; then as BST2 with IB x 768 rows of W1.
//   "BST4": as BST3 plus int32 number of extra outputs; after B2, W2 and B2 for each extra output.
bool loadMemory(const unsigned char* d, size_t size) {
    int32_t h = 0, nb = 1, sc = 400, ib = 1, nh = 0;
    size_t head = 8;
    const bool bst5 = size >= 4 && std::memcmp(d, "BST5", 4) == 0;
    if (size < 16) return false;
    if (bst5 || std::memcmp(d, "BST4", 4) == 0) {
        if (size < 24) return false;
        std::memcpy(&h, d + 4, 4); std::memcpy(&nb, d + 8, 4); std::memcpy(&sc, d + 12, 4);
        std::memcpy(&ib, d + 16, 4); std::memcpy(&nh, d + 20, 4);
        head = 24;
    } else if (std::memcmp(d, "BST3", 4) == 0) {
        if (size < 20) return false;
        std::memcpy(&h, d + 4, 4); std::memcpy(&nb, d + 8, 4); std::memcpy(&sc, d + 12, 4); std::memcpy(&ib, d + 16, 4);
        head = 20;
    } else if (std::memcmp(d, "BST2", 4) == 0) {
        std::memcpy(&h, d + 4, 4); std::memcpy(&nb, d + 8, 4); std::memcpy(&sc, d + 12, 4);
        head = 16;
    } else if (std::memcmp(d, "BSTN", 4) == 0) {
        std::memcpy(&h, d + 4, 4);
    } else return false;
    if (h <= 0 || h > MAX_HIDDEN || h % 16 || nb <= 0 || nb > MAX_BUCKETS || sc <= 0 || sc > 4000
        || (ib != 1 && ib != 8) || nh < 0 || nh > 2) return false;
    size_t rows = size_t(768) * ib;
    size_t need = head + rows * h * 2 + size_t(h) * 2 + size_t(1 + nh) * (size_t(nb) * h * 4 + size_t(nb) * 4);
    if (size < need) return false;
    const unsigned char* p = d + head;
    for (size_t i = 0; i < rows; i++) { std::memcpy(W1[i], p, size_t(h) * 2); p += size_t(h) * 2; }
    std::memcpy(B1, p, size_t(h) * 2); p += size_t(h) * 2;
    for (int k = 0; k < nb; k++) { std::memcpy(W2[k], p, size_t(h) * 4); p += size_t(h) * 4; }
    std::memcpy(B2, p, size_t(nb) * 4); p += size_t(nb) * 4;
    for (int x = 0; x < nh; x++) {
        for (int k = 0; k < nb; k++) { std::memcpy(W2H[x][k], p, size_t(h) * 4); p += size_t(h) * 4; }
        std::memcpy(B2H[x], p, size_t(nb) * 4); p += size_t(nb) * 4;
    }
    hasWX = false;
    if (bst5) {
        // WX section: per bucket H int16 cross weights + one int32 bias.
        size_t xneed = size_t(nb) * (size_t(h) * 2 + 4);
        if (size >= size_t(p - d) + xneed) {
            for (int k = 0; k < nb; k++) { std::memcpy(WX[k], p, size_t(h) * 2); p += size_t(h) * 2; }
            std::memcpy(BX, p, size_t(nb) * 4); p += size_t(nb) * 4;
            hasWX = true;
        }
    }
    heads = nh;
    hidden = h; buckets = nb; outScale = sc; inBuckets = ib;
    std::memset(cache, 0, sizeof(cache));   // cached totals belong to the previous network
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

// Point of view: White sees the board as it is; Black sees it flipped top to bottom with the
// colours swapped. With input buckets the view is also mirrored so its own king is on files a-d.
int viewKey(int view, int kingSq) {
    if (inBuckets == 1) return 0;
    int ks = view == 0 ? kingSq : (kingSq ^ 56);
    int mirror = (ks & 7) >= 4;
    if (mirror) ks ^= 7;
    return bucketOf(ks) * 2 + mirror;
}

static inline int feature(int view, int key, int piece, int sq) {
    int p = view == 0 ? piece : (piece + 6) % 12;
    int s = view == 0 ? sq : (sq ^ 56);
    if (inBuckets == 1) return p * 64 + s;
    if (key & 1) s ^= 7;
    return (key >> 1) * 768 + p * 64 + s;
}

// Rebuilding a view from scratch costs one row per piece. Instead, keep for every view and king
// bucket the totals of the last position seen there, with its pieces, and only apply the
// difference (an "accumulator cache"). The result is identical; only the cost changes.

#ifdef NNUE_X86
__attribute__((target("avx512f,avx512bw")))
static inline void addRow512(int16_t* out, const int16_t* w, int n) {
    for (int i = 0; i < n; i += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i*)(out + i));
        __m512i d = _mm512_loadu_si512((const __m512i*)(w + i));
        _mm512_storeu_si512((__m512i*)(out + i), _mm512_add_epi16(v, d));
    }
}
__attribute__((target("avx512f,avx512bw")))
static inline void subRow512(int16_t* out, const int16_t* w, int n) {
    for (int i = 0; i < n; i += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i*)(out + i));
        __m512i d = _mm512_loadu_si512((const __m512i*)(w + i));
        _mm512_storeu_si512((__m512i*)(out + i), _mm512_sub_epi16(v, d));
    }
}
__attribute__((target("avx512f,avx512bw")))
static inline void applyRows512(int16_t* out, const int16_t* in,
                                const int16_t* a0, const int16_t* a1,
                                const int16_t* s0, const int16_t* s1, int n) {
    for (int i = 0; i < n; i += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i*)(in + i));
        v = _mm512_add_epi16(v, _mm512_loadu_si512((const __m512i*)(a0 + i)));
        v = _mm512_add_epi16(v, _mm512_loadu_si512((const __m512i*)(a1 + i)));
        v = _mm512_sub_epi16(v, _mm512_loadu_si512((const __m512i*)(s0 + i)));
        v = _mm512_sub_epi16(v, _mm512_loadu_si512((const __m512i*)(s1 + i)));
        _mm512_storeu_si512((__m512i*)(out + i), v);
    }
}
#endif

static inline void addRow(int16_t* out, const int16_t* w) {
    int i = 0;
#ifdef NNUE_X86
    if (cpuAvx512() && !(hidden & 31)) { addRow512(out, w, hidden); return; }
#endif
#ifdef __AVX2__
    for (; i + 16 <= hidden; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(out + i));
        __m256i d = _mm256_loadu_si256((const __m256i*)(w + i));
        _mm256_storeu_si256((__m256i*)(out + i), _mm256_add_epi16(v, d));
    }
#endif
    for (; i < hidden; i++) out[i] += w[i];
}

static inline void subRow(int16_t* out, const int16_t* w) {
    int i = 0;
#ifdef NNUE_X86
    if (cpuAvx512() && !(hidden & 31)) { subRow512(out, w, hidden); return; }
#endif
#ifdef __AVX2__
    for (; i + 16 <= hidden; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(out + i));
        __m256i d = _mm256_loadu_si256((const __m256i*)(w + i));
        _mm256_storeu_si256((__m256i*)(out + i), _mm256_sub_epi16(v, d));
    }
#endif
    for (; i < hidden; i++) out[i] -= w[i];
}

void refresh(Accumulator& acc, int view, const uint8_t board[64], int kingSq) {
    int key = viewKey(view, kingSq);
    CacheEntry& e = cache[view][key];
    uint64_t cur[12] = {};
    for (int sq = 0; sq < 64; sq++)
        if (board[sq] < 12) cur[board[sq]] |= 1ULL << sq;
    if (!e.valid) {
        std::memcpy(e.acc, B1, sizeof(int16_t) * hidden);
        std::memset(e.pieces, 0, sizeof(e.pieces));
        e.valid = true;
    }
    for (int p = 0; p < 12; p++) {
        for (uint64_t b = cur[p] & ~e.pieces[p]; b; b &= b - 1)
            addRow(e.acc, W1[feature(view, key, p, __builtin_ctzll(b))]);
        for (uint64_t b = e.pieces[p] & ~cur[p]; b; b &= b - 1)
            subRow(e.acc, W1[feature(view, key, p, __builtin_ctzll(b))]);
        e.pieces[p] = cur[p];
    }
    std::memcpy(acc.v[view], e.acc, sizeof(int16_t) * hidden);
}

alignas(32) static const int16_t ZERO_ROW[MAX_HIDDEN] = {};

void apply(Accumulator& dst, const Accumulator& src, int view, int kingSq,
           const int adds[2], const int subs[2]) {
    int key = viewKey(view, kingSq);
    const int16_t* row[4];
    for (int j = 0; j < 4; j++) {
        int code = j < 2 ? adds[j] : subs[j - 2];
        row[j] = code < 0 ? ZERO_ROW : W1[feature(view, key, code >> 6, code & 63)];
    }
    const int16_t* in = src.v[view];
    int16_t* out = dst.v[view];
    const int16_t *a0 = row[0], *a1 = row[1], *s0 = row[2], *s1 = row[3];
    int i = 0;
#ifdef NNUE_X86
    if (cpuAvx512() && !(hidden & 31)) {
        applyRows512(out, in, a0, a1, s0, s1, hidden);
        return;
    }
#endif
#ifdef __AVX2__
    for (; i + 16 <= hidden; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(in + i));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(a0 + i)));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(a1 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(s0 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(s1 + i)));
        _mm256_storeu_si256((__m256i*)(out + i), v);
    }
#endif
    for (; i < hidden; i++)
        out[i] = int16_t(in[i] + a0[i] + a1[i] - s0[i] - s1[i]);
}

template <typename T>
static int outputOfT(const Accumulator& acc, const T (*tacc)[MAX_HIDDEN], int tscale, int stm, const int16_t* w, int32_t bias,
                     const int16_t* wx = nullptr, int32_t biasX = 0);
int outputScale() { return outScale; }

int evaluate(const Accumulator& acc, int stm, int pieceCount) {
    // Output bucket by piece count: 2-5 pieces use bucket 0, ..., 30-32 use the last one.
    int k = buckets == 1 ? 0 : std::clamp((pieceCount - 2) / 4, 0, buckets - 1);
    return outputOfT<int32_t>(acc, nullptr, 1, stm, W2[k], B2[k], hasWX ? WX[k] : nullptr, hasWX ? BX[k] : 0);
}

int evaluate(const Accumulator& acc, const int32_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount) {
    int k = buckets == 1 ? 0 : std::clamp((pieceCount - 2) / 4, 0, buckets - 1);
    return outputOfT<int32_t>(acc, tacc, tscale, stm, W2[k], B2[k], hasWX ? WX[k] : nullptr, hasWX ? BX[k] : 0);
}

int evaluate(const Accumulator& acc, const int16_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount) {
    int k = buckets == 1 ? 0 : std::clamp((pieceCount - 2) / 4, 0, buckets - 1);
    return outputOfT<int16_t>(acc, tacc, tscale, stm, W2[k], B2[k], hasWX ? WX[k] : nullptr, hasWX ? BX[k] : 0);
}

int evaluateHead(const Accumulator& acc, int stm, int pieceCount, int head) {
    int k = buckets == 1 ? 0 : std::clamp((pieceCount - 2) / 4, 0, buckets - 1);
    return outputOfT<int32_t>(acc, nullptr, 1, stm, W2H[head][k], B2H[head][k]);
}

int evaluateHead(const Accumulator& acc, const int32_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount, int head) {
    int k = buckets == 1 ? 0 : std::clamp((pieceCount - 2) / 4, 0, buckets - 1);
    return outputOfT<int32_t>(acc, tacc, tscale, stm, W2H[head][k], B2H[head][k]);
}

int evaluateHead(const Accumulator& acc, const int16_t tacc[2][MAX_HIDDEN], int tscale, int stm, int pieceCount, int head) {
    int k = buckets == 1 ? 0 : std::clamp((pieceCount - 2) / 4, 0, buckets - 1);
    return outputOfT<int16_t>(acc, tacc, tscale, stm, W2H[head][k], B2H[head][k]);
}

#ifdef NNUE_X86
// 32 neurons per step. Same integer math as the AVX2 path, so results are
// bit-identical; 16 i32 lanes are emptied into the 64-bit total every 1024
// neurons to keep the same overflow bound the AVX2 path relies on.
__attribute__((target("avx512f,avx512bw")))
static int64_t outputSum512(const int16_t* us, const int16_t* them, const int16_t* w, int n) {
    const __m512i zero = _mm512_setzero_si512(), qa = _mm512_set1_epi16(QA);
    __m512i acc32 = _mm512_setzero_si512();
    int64_t sum = 0;
    int32_t lanes[16];
    for (int i = 0; i < n; i += 32) {
        if (i && (i & 1023) == 0) {
            _mm512_storeu_si512((__m512i*)lanes, acc32);
            for (int k = 0; k < 16; k++) sum += lanes[k];
            acc32 = _mm512_setzero_si512();
        }
        __m512i a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512((const __m512i*)(us + i)), zero), qa);
        __m512i b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512((const __m512i*)(them + i)), zero), qa);
        __m512i wa = _mm512_loadu_si512((const __m512i*)(w + i));
        __m512i wb = _mm512_loadu_si512((const __m512i*)(w + n + i));
        acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(_mm512_mullo_epi16(a, wa), a));
        acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(_mm512_mullo_epi16(b, wb), b));
    }
    _mm512_storeu_si512((__m512i*)lanes, acc32);
    for (int k = 0; k < 16; k++) sum += lanes[k];
    return sum;
}
#endif

// T is the element type of tacc: int32_t for THR1 files, int16_t for THR2.
template <typename T>
static int outputOfT(const Accumulator& acc, const T (*tacc)[MAX_HIDDEN], int tscale, int stm, const int16_t* w, int32_t bias,
                     const int16_t* wx, int32_t biasX) {
    const int16_t* us = acc.v[stm];
    const int16_t* them = acc.v[stm ^ 1];
    const T* tus = tacc ? tacc[stm] : nullptr;
    const T* tthem = tacc ? tacc[stm ^ 1] : nullptr;
    int64_t sum = 0;
    int i = 0;
#ifdef NNUE_X86
    if (!tacc && !wx && !(hidden & 31) && cpuAvx512()) {
        int64_t s512 = outputSum512(us, them, w, hidden);
        return int((s512 / QA + bias) * outScale / (QA * QB));
    }
#endif
#ifdef __AVX2__
    // 16 neurons at a time. v is clamped to 0..255 and |w| <= 127, so v*w fits in 16 bits;
    // madd then forms (v*w)*v and adds neighbours into 32-bit lanes. With at most 512
    // neurons per side each lane stays below 2^31, so for wider networks the 32-bit lanes are
    // emptied into the 64-bit total every 512 neurons. The result is identical to the plain loop.
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
    __m256i acc32 = _mm256_setzero_si256();
    int32_t lanes[8];
    if (!tacc) {
        for (; i + 16 <= hidden; i += 16) {
            if (i && (i & 511) == 0) {
                _mm256_storeu_si256((__m256i*)lanes, acc32);
                for (int k2 = 0; k2 < 8; k2++) sum += lanes[k2];
                acc32 = _mm256_setzero_si256();
            }
            __m256i a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(us + i)), zero), qa);
            __m256i b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(them + i)), zero), qa);
            __m256i wa = _mm256_loadu_si256((const __m256i*)(w + i));
            __m256i wb = _mm256_loadu_si256((const __m256i*)(w + hidden + i));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(a, wa), a));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(b, wb), b));
        }
    } else {
        const __m256i qa32 = _mm256_set1_epi32(QA);
        const __m256i tsc = _mm256_set1_epi32(tscale);
        auto scaleT = [&](__m256i tv) {
            if (tscale == 1) return tv;
            if (tscale == 4) return _mm256_slli_epi32(tv, 2);
            return _mm256_mullo_epi32(tv, tsc);
        };
        auto loadT = [](const T* p) {
            if constexpr (sizeof(T) == 2)
                return _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)p));
            else
                return _mm256_loadu_si256((const __m256i*)p);
        };
        auto loadClamped = [&](const int16_t* p, const T* tp, int idx) {
            __m256i lo = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(p + idx))),
                                          scaleT(loadT(tp + idx)));
            __m256i hi = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(p + idx + 8))),
                                          scaleT(loadT(tp + idx + 8)));
            lo = _mm256_min_epi32(_mm256_max_epi32(lo, zero), qa32);
            hi = _mm256_min_epi32(_mm256_max_epi32(hi, zero), qa32);
            return _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8);
        };
        for (; i + 16 <= hidden; i += 16) {
            if (i && (i & 511) == 0) {
                _mm256_storeu_si256((__m256i*)lanes, acc32);
                for (int k2 = 0; k2 < 8; k2++) sum += lanes[k2];
                acc32 = _mm256_setzero_si256();
            }
            __m256i a = loadClamped(us, tus, i);
            __m256i b = loadClamped(them, tthem, i);
            __m256i wa = _mm256_loadu_si256((const __m256i*)(w + i));
            __m256i wb = _mm256_loadu_si256((const __m256i*)(w + hidden + i));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(a, wa), a));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(b, wb), b));
        }
    }
    _mm256_storeu_si256((__m256i*)lanes, acc32);
    for (int k2 = 0; k2 < 8; k2++) sum += lanes[k2];
#endif
    for (; i < hidden; i++) {
        int32_t a = std::clamp<int32_t>(tacc ? int32_t(us[i]) + int32_t(tus[i]) * tscale : us[i], 0, QA);
        int32_t b = std::clamp<int32_t>(tacc ? int32_t(them[i]) + int32_t(tthem[i]) * tscale : them[i], 0, QA);
        sum += a * w[i] * a + b * w[hidden + i] * b;
    }
    if (wx) {
        // BST5 pairwise cross terms: a[j]*a[j+H/2] and b[j]*b[j+H/2] for j < H/2.
        // WX weights can span full int16, so 8-lane products use exact 32->64-bit multiplies.
        const int16_t* wxu = wx;
        const int16_t* wxt = wx + hidden / 2;
        const int h2 = hidden / 2;
        int j = 0;
#ifdef __AVX2__
        __m256i acc64 = _mm256_setzero_si256();
        auto mulAcc64 = [&](__m256i p, const int16_t* wp) {
            __m256i w32 = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)wp));
            acc64 = _mm256_add_epi64(acc64, _mm256_mul_epi32(p, w32));
            acc64 = _mm256_add_epi64(acc64, _mm256_mul_epi32(_mm256_srli_epi64(p, 32),
                                                               _mm256_srli_epi64(w32, 32)));
        };
        if (!tacc) {
            const __m128i z16 = _mm_setzero_si128(), qa16 = _mm_set1_epi16(QA);
            auto clamp8 = [&](const int16_t* p) {
                __m128i v = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128((const __m128i*)p), z16), qa16);
                return _mm256_cvtepi16_epi32(v);
            };
            for (; j + 8 <= h2; j += 8) {
                __m256i pa = _mm256_mullo_epi32(clamp8(us + j), clamp8(us + j + h2));
                __m256i pb = _mm256_mullo_epi32(clamp8(them + j), clamp8(them + j + h2));
                mulAcc64(pa, wxu + j);
                mulAcc64(pb, wxt + j);
            }
        } else {
            const __m256i qa32 = _mm256_set1_epi32(QA);
            const __m256i tsc = _mm256_set1_epi32(tscale);
            auto scaleT = [&](__m256i tv) {
                if (tscale == 1) return tv;
                if (tscale == 4) return _mm256_slli_epi32(tv, 2);
                return _mm256_mullo_epi32(tv, tsc);
            };
            auto loadT = [](const T* p) {
                if constexpr (sizeof(T) == 2)
                    return _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)p));
                else
                    return _mm256_loadu_si256((const __m256i*)p);
            };
            auto clamp8T = [&](const int16_t* p, const T* tp) {
                __m256i v = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)p)),
                                             scaleT(loadT(tp)));
                return _mm256_min_epi32(_mm256_max_epi32(v, zero), qa32);
            };
            for (; j + 8 <= h2; j += 8) {
                __m256i pa = _mm256_mullo_epi32(clamp8T(us + j, tus + j), clamp8T(us + j + h2, tus + j + h2));
                __m256i pb = _mm256_mullo_epi32(clamp8T(them + j, tthem + j), clamp8T(them + j + h2, tthem + j + h2));
                mulAcc64(pa, wxu + j);
                mulAcc64(pb, wxt + j);
            }
        }
        int64_t lanes64[4];
        _mm256_storeu_si256((__m256i*)lanes64, acc64);
        for (int k2 = 0; k2 < 4; k2++) sum += lanes64[k2];
#endif
        for (; j < h2; j++) {
            int32_t ai = std::clamp<int32_t>(int32_t(us[j]) + (tacc ? int32_t(tus[j]) * tscale : 0), 0, QA);
            int32_t aj = std::clamp<int32_t>(int32_t(us[j + h2]) + (tacc ? int32_t(tus[j + h2]) * tscale : 0), 0, QA);
            int32_t bi = std::clamp<int32_t>(int32_t(them[j]) + (tacc ? int32_t(tthem[j]) * tscale : 0), 0, QA);
            int32_t bj = std::clamp<int32_t>(int32_t(them[j + h2]) + (tacc ? int32_t(tthem[j + h2]) * tscale : 0), 0, QA);
            sum += int64_t(ai) * aj * wxu[j] + int64_t(bi) * bj * wxt[j];
        }
        bias += biasX;
    }
    return int((sum / QA + bias) * outScale / (QA * QB));
}

}
