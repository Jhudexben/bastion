#include "threatnet.h"
#include "position.h"
#include "cdr512_order.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace ThreatNet {

bool loaded = false;
int mask = 0;
int cap = 0;
int wtScale = 1;
static std::vector<int16_t> table16;   // THR1: rows x NN::hidden (int16)
static std::vector<int8_t> table8;     // THR2: rows x NN::hidden (int8, wtScale = 4)

// Row-access profiler for table-layout work: BASTION_PROF=<file> counts every deduplicated
// threat-row touch and dumps the histogram at exit.
static bool profOn = false;
static std::vector<uint64_t> profRows;
static void profDump() {
    const char* path = std::getenv("BASTION_PROF");
    if (!path || profRows.empty()) return;
    FILE* f = std::fopen(path, "wb");
    if (!f) return;
    const uint64_t n = profRows.size();
    std::fwrite(&n, 8, 1, f);
    std::fwrite(profRows.data(), 8, n, f);
    std::fclose(f);
    uint64_t tot = 0, run = 0;
    std::vector<uint64_t> s = profRows;
    std::sort(s.rbegin(), s.rend());
    for (uint64_t v : s) tot += v;
    int marks[] = {64, 128, 256, 512, 1024, 2048, 4096};
    std::fprintf(stderr, "threat-prof: %llu rows, %llu touches; coverage:",
                 (unsigned long long)n, (unsigned long long)tot);
    size_t at = 0;
    for (int m : marks) {
        while (at < s.size() && (int)at < m) run += s[at++];
        std::fprintf(stderr, " top%d=%.1f%%", m, tot ? 100.0 * run / tot : 0.0);
    }
    std::fprintf(stderr, "\n");
}
static void profInit() {
    if (!std::getenv("BASTION_PROF")) return;
    profOn = true;
    const size_t rows = wtScale == 4 ? table8.size() / size_t(NN::hidden)
                                     : table16.size() / size_t(NN::hidden);
    profRows.assign(rows, 0);
    std::atexit(profDump);
}
static inline void profTouch(uint32_t row) {
    if (profOn && row < profRows.size()) profRows[row]++;
}

// Access-frequency row permutation (CDR mask, THR2): profiling shows the top ~1k of 3936 rows
// serve >96% of touches, so hot rows are moved to a compact prefix that stays cache-resident.
// rowMap[oldRow] = newRow; the table itself is physically permuted at load.
static std::vector<uint32_t> rowMap;
static void applyRowOrder(int32_t m, int32_t c, int32_t h) {
    rowMap.clear();
    if (m != 44 || c != 3936 || h != NN::hidden || table8.empty()) return;
    const int n = NN::hidden;
    rowMap.resize(c);
    std::vector<int8_t> tmp(table8.size());
    for (int nw = 0; nw < c; nw++) {
        const int old = kCdr512Order[nw];
        rowMap[old] = uint32_t(nw);
        std::memcpy(tmp.data() + size_t(nw) * n, table8.data() + size_t(old) * n, n);
    }
    table8.swap(tmp);
}

// Same cap as tools/train_gpu.py (THREAT_CAP), so engine and trainer see the same features.
static int capFor(int m) {
    int c = (m & 1 ? 64 : 0) + (m & 2 ? 64 : 0) + (m & 4 ? 24 : 0) + (m & 8 ? 24 : 0) + (m & 16 ? 8 : 0)
          + (m & 32 ? 64 : 0);
    return std::min(160, c);
}

// A threat network is an ordinary network file followed by threat rows and a 16-byte footer:
//   "THR1", mask, row count, hidden size (int16 rows, wtScale = 1)
//   "THR2", mask, row count, hidden size (int8 rows, wtScale = 4 -> QA/4 quantization)
bool load(const std::string& path) {
    loaded = false; mask = 0; cap = 0; wtScale = 1;
    table16.clear(); table8.clear();
    if (!NN::load(path)) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return true;
    unsigned char foot[16];
    bool magic1 = false, magic2 = false;
    if (std::fseek(f, -16, SEEK_END) == 0 && std::fread(foot, 1, 16, f) == 16) {
        magic1 = std::memcmp(foot, "THR1", 4) == 0;
        magic2 = std::memcmp(foot, "THR2", 4) == 0;
    }
    bool ok = false;
    if (magic1 || magic2) {
        int32_t m, c, h;
        std::memcpy(&m, foot + 4, 4); std::memcpy(&c, foot + 8, 4); std::memcpy(&h, foot + 12, 4);
        if (h == NN::hidden && c > 0 && c == Threats::count(m)) {
            const size_t n = size_t(c) * h;
            if (magic1) {
                table16.resize(n);
                ok = std::fseek(f, -16 - long(n * 2), SEEK_END) == 0
                     && std::fread(table16.data(), 2, n, f) == n;
                if (ok) wtScale = 1;
            } else {
                table8.resize(n);
                ok = std::fseek(f, -16 - long(n), SEEK_END) == 0
                     && std::fread(table8.data(), 1, n, f) == n;
                if (ok) wtScale = 4;
            }
            if (ok) { loaded = true; mask = m; cap = capFor(m); applyRowOrder(m, c, h); profInit(); }
        }
    }
    std::fclose(f);
    if ((magic1 || magic2) && !ok) {
        table16.clear(); table8.clear();
        NN::loaded = false;
        return false;
    }
    return true;
}

void copy(ThreatAcc& dst, const ThreatAcc& src) {
    if (wtScale == 4) {
        const size_t bytes = sizeof(int16_t) * size_t(NN::hidden);
        std::memcpy(dst.v16[0], src.v16[0], bytes);
        std::memcpy(dst.v16[1], src.v16[1], bytes);
    } else {
        const size_t bytes = sizeof(int32_t) * size_t(NN::hidden);
        std::memcpy(dst.v32[0], src.v32[0], bytes);
        std::memcpy(dst.v32[1], src.v32[1], bytes);
    }
}

// Collapses add and sub feature lists into signed row counts (negative = removed, positive =
// added). The region-folded R features omit the squares of both pieces, so a move often removes
// and re-adds the same row; those pairs cancel here and repeated rows need one load instead of
// several.
static constexpr int MAX_UNIQUE = Threats::ThreatDelta::MAX_DELTA * 2;

static int dedupeCounts(const uint32_t* addIdx, int nAdd, const uint32_t* subIdx, int nSub,
                        uint32_t* outIdx, int16_t* outCnt) {
    const int n = nAdd + nSub;
    if (n == 0) return 0;
    int bits = 1;
    while ((1 << bits) < n * 2) bits++;
    const int tabSize = 1 << bits, tabMask = tabSize - 1, shift = 32 - bits;
    uint32_t keys[1024];
    int16_t vals[1024];
    uint16_t used[1024];
    std::memset(keys, 0, sizeof(uint32_t) * size_t(tabSize));
    int usedN = 0;
    for (int pass = 0; pass < 2; pass++) {
        const uint32_t* list = pass == 0 ? subIdx : addIdx;
        const int cnt = pass == 0 ? nSub : nAdd;
        const int delta = pass == 0 ? -1 : 1;
        for (int k = 0; k < cnt; k++) {
            const uint32_t key = list[k] + 1;
            int s = int((key * 2654435761u) >> shift);
            while (keys[s] && keys[s] != key) s = (s + 1) & tabMask;
            if (!keys[s]) {
                keys[s] = key;
                vals[s] = 0;
                used[usedN++] = uint16_t(s);
            }
            vals[s] = int16_t(vals[s] + delta);
        }
    }
    int m = 0;
    for (int j = 0; j < usedN; j++) {
        const int s = used[j];
        if (vals[s] != 0) {
            outIdx[m] = keys[s] - 1;
            outCnt[m] = vals[s];
            if (profOn) profTouch(outIdx[m]);
            if (!rowMap.empty()) outIdx[m] = rowMap[outIdx[m]];
            m++;
        }
    }
    return m;
}

#ifdef __AVX2__
static inline __m256i load8x32(const int16_t* p) {
    return _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)p));
}
static inline __m256i load8x32(const int8_t* p) {
    return _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)p));
}
static inline __m256i load16x16(const int8_t* p) {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)p));
}
#endif

// THR1: rows are int16 and their sum can leave the int16 range, so totals are int32.
#ifdef __AVX2__
template <typename T>
static inline __m256i loadScaled8x32(const T* p, int c) {
    const __m256i v = load8x32(p);
    if (c == 1) return v;
    if (c == -1) return _mm256_sub_epi32(_mm256_setzero_si256(), v);
    return _mm256_mullo_epi32(v, _mm256_set1_epi32(c));
}
#endif

template <typename T>
static void sumRowsZeroT(int32_t* dst, const T* tbl, const uint32_t* idx, int n) {
    const int h = NN::hidden;
    uint32_t uidx[Threats::MAX_ACTIVE];
    int16_t ucnt[Threats::MAX_ACTIVE];
    const int un = dedupeCounts(idx, n, nullptr, 0, uidx, ucnt);
    int i = 0;
#ifdef __AVX2__
    constexpr int BLOCK = 64;
    for (; i + BLOCK <= h; i += BLOCK) {
        __m256i r0 = _mm256_setzero_si256(), r1 = _mm256_setzero_si256();
        __m256i r2 = _mm256_setzero_si256(), r3 = _mm256_setzero_si256();
        __m256i r4 = _mm256_setzero_si256(), r5 = _mm256_setzero_si256();
        __m256i r6 = _mm256_setzero_si256(), r7 = _mm256_setzero_si256();
        for (int k = 0; k < un; k++) {
            const T* w = tbl + size_t(uidx[k]) * h + i;
            const int c = ucnt[k];
            r0 = _mm256_add_epi32(r0, loadScaled8x32(w +  0, c));
            r1 = _mm256_add_epi32(r1, loadScaled8x32(w +  8, c));
            r2 = _mm256_add_epi32(r2, loadScaled8x32(w + 16, c));
            r3 = _mm256_add_epi32(r3, loadScaled8x32(w + 24, c));
            r4 = _mm256_add_epi32(r4, loadScaled8x32(w + 32, c));
            r5 = _mm256_add_epi32(r5, loadScaled8x32(w + 40, c));
            r6 = _mm256_add_epi32(r6, loadScaled8x32(w + 48, c));
            r7 = _mm256_add_epi32(r7, loadScaled8x32(w + 56, c));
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
        for (int k = 0; k < un; k++) {
            const T* w = tbl + size_t(uidx[k]) * h + i;
            const int c = ucnt[k];
            r0 = _mm256_add_epi32(r0, loadScaled8x32(w + 0, c));
            r1 = _mm256_add_epi32(r1, loadScaled8x32(w + 8, c));
        }
        _mm256_storeu_si256((__m256i*)(dst + i + 0), r0);
        _mm256_storeu_si256((__m256i*)(dst + i + 8), r1);
    }
#endif
    for (; i < h; i++) {
        int32_t s = 0;
        for (int k = 0; k < un; k++) s += int(ucnt[k]) * int(tbl[size_t(uidx[k]) * h + i]);
        dst[i] = s;
    }
}

// THR2: at most 160 active rows of |w| <= 126 sum to within int16, so 16 int8 weights are
// accumulated per instruction into int16 totals.
static void sumRowsZero8(int16_t* dst, const int8_t* tbl, const uint32_t* idx, int n) {
    const int h = NN::hidden;
    uint32_t uidx[Threats::MAX_ACTIVE];
    int16_t ucnt[Threats::MAX_ACTIVE];
    const int un = dedupeCounts(idx, n, nullptr, 0, uidx, ucnt);
    int i = 0;
#ifdef __AVX2__
    for (; i + 16 <= h; i += 16) {
        __m256i r = _mm256_setzero_si256();
        for (int k = 0; k < un; k++) {
            __m256i v = load16x16(tbl + size_t(uidx[k]) * h + i);
            const int c = ucnt[k];
            if (c != 1) v = _mm256_mullo_epi16(v, _mm256_set1_epi16(int16_t(c)));
            r = _mm256_add_epi16(r, v);
        }
        _mm256_storeu_si256((__m256i*)(dst + i), r);
    }
#endif
    for (; i < h; i++) {
        int32_t s = 0;
        for (int k = 0; k < un; k++) s += int(ucnt[k]) * int(tbl[size_t(uidx[k]) * h + i]);
        dst[i] = int16_t(s);
    }
}

template <typename T>
static void applyViewDeltaT(int32_t* dst, const int32_t* src, const T* tbl,
                            const uint32_t* addIdx, int nAdd,
                            const uint32_t* subIdx, int nSub) {
    const int h = NN::hidden;
    uint32_t uidx[MAX_UNIQUE];
    int16_t ucnt[MAX_UNIQUE];
    const int un = dedupeCounts(addIdx, nAdd, subIdx, nSub, uidx, ucnt);
    if (un == 0) {
        std::memcpy(dst, src, sizeof(int32_t) * size_t(h));
        return;
    }
    int i = 0;
#ifdef __AVX2__
    const T *p1[MAX_UNIQUE], *pm[MAX_UNIQUE], *px[MAX_UNIQUE];
    int16_t cx[MAX_UNIQUE];
    int n1 = 0, nm = 0, nx = 0;
    for (int k = 0; k < un; k++) {
        const T* row = tbl + size_t(uidx[k]) * h;
        const int c = ucnt[k];
        if (c == 1) p1[n1++] = row;
        else if (c == -1) pm[nm++] = row;
        else { px[nx] = row; cx[nx] = int16_t(c); nx++; }
    }
    constexpr int BLOCK = 64;
    for (; i + BLOCK <= h; i += BLOCK) {
        if (i + BLOCK < h) {
            for (int k = 0; k < n1; k++) {
                _mm_prefetch((const char*)(p1[k] + i + BLOCK), _MM_HINT_T0);
                if constexpr (sizeof(T) == 2) _mm_prefetch((const char*)(p1[k] + i + BLOCK + 32), _MM_HINT_T0);
            }
            for (int k = 0; k < nm; k++) {
                _mm_prefetch((const char*)(pm[k] + i + BLOCK), _MM_HINT_T0);
                if constexpr (sizeof(T) == 2) _mm_prefetch((const char*)(pm[k] + i + BLOCK + 32), _MM_HINT_T0);
            }
            for (int k = 0; k < nx; k++) {
                _mm_prefetch((const char*)(px[k] + i + BLOCK), _MM_HINT_T0);
                if constexpr (sizeof(T) == 2) _mm_prefetch((const char*)(px[k] + i + BLOCK + 32), _MM_HINT_T0);
            }
        }
        __m256i r0 = _mm256_loadu_si256((const __m256i*)(src + i +  0));
        __m256i r1 = _mm256_loadu_si256((const __m256i*)(src + i +  8));
        __m256i r2 = _mm256_loadu_si256((const __m256i*)(src + i + 16));
        __m256i r3 = _mm256_loadu_si256((const __m256i*)(src + i + 24));
        __m256i r4 = _mm256_loadu_si256((const __m256i*)(src + i + 32));
        __m256i r5 = _mm256_loadu_si256((const __m256i*)(src + i + 40));
        __m256i r6 = _mm256_loadu_si256((const __m256i*)(src + i + 48));
        __m256i r7 = _mm256_loadu_si256((const __m256i*)(src + i + 56));
        for (int k = 0; k < n1; k++) {
            const T* w = p1[k] + i;
            r0 = _mm256_add_epi32(r0, load8x32(w +  0));
            r1 = _mm256_add_epi32(r1, load8x32(w +  8));
            r2 = _mm256_add_epi32(r2, load8x32(w + 16));
            r3 = _mm256_add_epi32(r3, load8x32(w + 24));
            r4 = _mm256_add_epi32(r4, load8x32(w + 32));
            r5 = _mm256_add_epi32(r5, load8x32(w + 40));
            r6 = _mm256_add_epi32(r6, load8x32(w + 48));
            r7 = _mm256_add_epi32(r7, load8x32(w + 56));
        }
        for (int k = 0; k < nm; k++) {
            const T* w = pm[k] + i;
            r0 = _mm256_sub_epi32(r0, load8x32(w +  0));
            r1 = _mm256_sub_epi32(r1, load8x32(w +  8));
            r2 = _mm256_sub_epi32(r2, load8x32(w + 16));
            r3 = _mm256_sub_epi32(r3, load8x32(w + 24));
            r4 = _mm256_sub_epi32(r4, load8x32(w + 32));
            r5 = _mm256_sub_epi32(r5, load8x32(w + 40));
            r6 = _mm256_sub_epi32(r6, load8x32(w + 48));
            r7 = _mm256_sub_epi32(r7, load8x32(w + 56));
        }
        for (int k = 0; k < nx; k++) {
            const T* w = px[k] + i;
            const int c = cx[k];
            r0 = _mm256_add_epi32(r0, loadScaled8x32(w +  0, c));
            r1 = _mm256_add_epi32(r1, loadScaled8x32(w +  8, c));
            r2 = _mm256_add_epi32(r2, loadScaled8x32(w + 16, c));
            r3 = _mm256_add_epi32(r3, loadScaled8x32(w + 24, c));
            r4 = _mm256_add_epi32(r4, loadScaled8x32(w + 32, c));
            r5 = _mm256_add_epi32(r5, loadScaled8x32(w + 40, c));
            r6 = _mm256_add_epi32(r6, loadScaled8x32(w + 48, c));
            r7 = _mm256_add_epi32(r7, loadScaled8x32(w + 56, c));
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
        for (int k = 0; k < un; k++) {
            const T* w = tbl + size_t(uidx[k]) * h + i;
            const int c = ucnt[k];
            r0 = _mm256_add_epi32(r0, loadScaled8x32(w + 0, c));
            r1 = _mm256_add_epi32(r1, loadScaled8x32(w + 8, c));
        }
        _mm256_storeu_si256((__m256i*)(dst + i + 0), r0);
        _mm256_storeu_si256((__m256i*)(dst + i + 8), r1);
    }
#endif
    for (; i < h; i++) {
        int32_t s = src[i];
        for (int k = 0; k < un; k++) s += int(ucnt[k]) * int(tbl[size_t(uidx[k]) * h + i]);
        dst[i] = s;
    }
}

// THR2: 16 int8 weights per instruction accumulated in int16 lanes. The delta stays within
// MAX_DELTA * 128 < 32768, and src + delta is the child's true total (<= cap rows * 126),
// so neither intermediate can overflow. Rows are deduplicated with signed counts, and since
// the table is larger than the cache, rows are walked in 64-column blocks with the next block
// of every unique row prefetched while the current one is being accumulated.
static void applyViewDelta8(int16_t* dst, const int16_t* src, const int8_t* tbl,
                            const uint32_t* addIdx, int nAdd,
                            const uint32_t* subIdx, int nSub) {
    const int h = NN::hidden;
    uint32_t uidx[MAX_UNIQUE];
    int16_t ucnt[MAX_UNIQUE];
    const int un = dedupeCounts(addIdx, nAdd, subIdx, nSub, uidx, ucnt);
    if (un == 0) {
        std::memcpy(dst, src, sizeof(int16_t) * size_t(h));
        return;
    }
    int i = 0;
#ifdef __AVX2__
    const int8_t *p1[MAX_UNIQUE], *pm[MAX_UNIQUE], *px[MAX_UNIQUE];
    int16_t cx[MAX_UNIQUE];
    int n1 = 0, nm = 0, nx = 0;
    for (int k = 0; k < un; k++) {
        const int8_t* row = tbl + size_t(uidx[k]) * h;
        const int c = ucnt[k];
        if (c == 1) p1[n1++] = row;
        else if (c == -1) pm[nm++] = row;
        else { px[nx] = row; cx[nx] = int16_t(c); nx++; }
    }
    for (; i + 64 <= h; i += 64) {
        if (i + 64 < h) {
            for (int k = 0; k < n1; k++) _mm_prefetch((const char*)(p1[k] + i + 64), _MM_HINT_T0);
            for (int k = 0; k < nm; k++) _mm_prefetch((const char*)(pm[k] + i + 64), _MM_HINT_T0);
            for (int k = 0; k < nx; k++) _mm_prefetch((const char*)(px[k] + i + 64), _MM_HINT_T0);
        }
        for (int j = i; j < i + 64; j += 16) {
            __m256i d = _mm256_setzero_si256();
            for (int k = 0; k < n1; k++) d = _mm256_add_epi16(d, load16x16(p1[k] + j));
            for (int k = 0; k < nm; k++) d = _mm256_sub_epi16(d, load16x16(pm[k] + j));
            for (int k = 0; k < nx; k++)
                d = _mm256_add_epi16(d, _mm256_mullo_epi16(load16x16(px[k] + j),
                                                           _mm256_set1_epi16(cx[k])));
            __m256i s = _mm256_loadu_si256((const __m256i*)(src + j));
            _mm256_storeu_si256((__m256i*)(dst + j), _mm256_add_epi16(s, d));
        }
    }
#endif
    for (; i < h; i++) {
        int32_t s = src[i];
        for (int k = 0; k < un; k++) s += int(ucnt[k]) * int(tbl[size_t(uidx[k]) * h + i]);
        dst[i] = int16_t(s);
    }
}

void refresh(ThreatAcc& dst, const uint8_t board[64], const uint64_t pieces[6], const uint64_t colors[2], int& nThreats) {
    uint32_t idxW[Threats::MAX_ACTIVE], idxB[Threats::MAX_ACTIVE];
    const int total = Threats::featuresBoth(board, pieces, colors, mask, cap, idxW, idxB);
    nThreats = total;
    const int n = std::min(total, cap);
    if (wtScale == 4) {
        sumRowsZero8(dst.v16[0], table8.data(), idxW, n);
        sumRowsZero8(dst.v16[1], table8.data(), idxB, n);
    } else {
        sumRowsZeroT(dst.v32[0], table16.data(), idxW, n);
        sumRowsZeroT(dst.v32[1], table16.data(), idxB, n);
    }
}

void applyDelta(ThreatAcc& dst, const ThreatAcc& src, const Threats::ThreatDelta& delta) {
    if (wtScale == 4) {
        applyViewDelta8(dst.v16[0], src.v16[0], table8.data(), delta.addW, delta.nAdd, delta.subW, delta.nSub);
        applyViewDelta8(dst.v16[1], src.v16[1], table8.data(), delta.addB, delta.nAdd, delta.subB, delta.nSub);
    } else {
        applyViewDeltaT(dst.v32[0], src.v32[0], table16.data(), delta.addW, delta.nAdd, delta.subW, delta.nSub);
        applyViewDeltaT(dst.v32[1], src.v32[1], table16.data(), delta.addB, delta.nAdd, delta.subB, delta.nSub);
    }
}

int evaluate(const Position& pos) {
    pos.ensureAcc();
    const int pc = popcount(pos.occ());
    if (!loaded) return NN::evaluate(pos.acc, pos.stm, pc);
    return wtScale == 4 ? NN::evaluate(pos.acc, pos.tacc.v16, wtScale, pos.stm, pc)
                        : NN::evaluate(pos.acc, pos.tacc.v32, wtScale, pos.stm, pc);
}

int evaluateHead(const Position& pos, int head) {
    pos.ensureAcc();
    const int pc = popcount(pos.occ());
    if (!loaded) return NN::evaluateHead(pos.acc, pos.stm, pc, head);
    return wtScale == 4 ? NN::evaluateHead(pos.acc, pos.tacc.v16, wtScale, pos.stm, pc, head)
                        : NN::evaluateHead(pos.acc, pos.tacc.v32, wtScale, pos.stm, pc, head);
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
            const uint32_t row = rowMap.empty() ? idx[k] : rowMap[idx[k]];
            const size_t off = size_t(row) * h;
            if (wtScale == 4) {
                for (int i = 0; i < h; i++) expected[i] += table8[off + i];
            } else {
                for (int i = 0; i < h; i++) expected[i] += table16[off + i];
            }
        }
        bool same = rawN == pos.nThreats;
        for (int i = 0; same && i < h; i++)
            same = wtScale == 4 ? expected[i] == pos.tacc.v16[view][i] : expected[i] == pos.tacc.v32[view][i];
        if (!same) {
            std::fprintf(stderr, "THREAT ACC_CHECK mismatch view %d (n=%d vs %d) at %s\n",
                         view, pos.nThreats, rawN, pos.fen().c_str());
            std::abort();
        }
    }
}
#endif

}  // namespace ThreatNet
