#include "threatnet.h"
#include "threats.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ThreatNet {

bool loaded = false;
int mask = 0;
static int cap = 0;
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

const NN::Accumulator& acc(const Position& pos) {
    pos.ensureAcc();
    if (!loaded) return pos.acc;
    static thread_local NN::Accumulator scratch;
    uint32_t idx[Threats::MAX_ACTIVE];
    const int h = NN::hidden;
    for (int view = 0; view < 2; view++) {
        const int n = std::min(Threats::features(pos.board, pos.occ(), view, mask, idx), cap);
        int32_t sum[NN::MAX_HIDDEN];
        const int16_t* base = pos.acc.v[view];
        for (int i = 0; i < h; i++) sum[i] = base[i];
        for (int k = 0; k < n; k++) {
            const int16_t* w = &table[size_t(idx[k]) * h];
            for (int i = 0; i < h; i++) sum[i] += w[i];
        }
        int16_t* out = scratch.v[view];
        for (int i = 0; i < h; i++) out[i] = int16_t(std::clamp<int32_t>(sum[i], -32768, 32767));
    }
    return scratch;
}

}  // namespace ThreatNet
