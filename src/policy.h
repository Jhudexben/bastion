// Lightweight distilled Lc0 quiet move-ordering policy table: [pieceType][relFrom][relTo].
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace Policy {

inline bool loaded = false;
inline int16_t Quiet[6][64][64] = {};

inline bool load(const std::string& path) {
    loaded = false;
    std::memset(Quiet, 0, sizeof(Quiet));
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char hdr[4];
    bool ok = std::fread(hdr, 1, 4, f) == 4 && std::memcmp(hdr, "POL1", 4) == 0
           && std::fread(Quiet, sizeof(int16_t), 6 * 64 * 64, f) == 6 * 64 * 64;
    std::fclose(f);
    if (!ok) {
        std::memset(Quiet, 0, sizeof(Quiet));
        return false;
    }
    loaded = true;
    return true;
}

inline int bonus(int pt, int rfrom, int rto) {
    return loaded ? Quiet[pt][rfrom][rto] : 0;
}

}  // namespace Policy
