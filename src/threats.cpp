#include "threats.h"
#include "bitboard.h"

namespace Threats {

int features(const uint8_t board[64], U64 occ, int view, uint16_t* out) {
    int n = 0;
    U64 b = occ;
    while (b) {
        int s = popLsb(b);
        int pa = board[s];
        int pt = pieceType(pa), c = pieceColor(pa);
        U64 att = pt == PAWN ? PawnAttacks[c][s] : pieceAttacks(pt, s, occ);
        att &= occ;
        int ra = view == 0 ? pa : (pa + 6) % 12;
        while (att && n < MAX_ACTIVE) {
            int t = popLsb(att);
            int pv = board[t];
            int rv = view == 0 ? pv : (pv + 6) % 12;
            int rt = view == 0 ? t : t ^ 56;
            out[n++] = uint16_t((ra * 12 + rv) * 64 + rt);
        }
    }
    return n;
}

}  // namespace Threats

extern "C" int bastion_threats(const uint8_t* recs, int n, int maxPer, int padIdx, int16_t* outW, int16_t* outB) {
    static bool ready = false;
    if (!ready) { initBitboards(); ready = true; }
    int most = 0;
    uint16_t buf[Threats::MAX_ACTIVE];
    for (int i = 0; i < n; i++) {
        const uint8_t* r = recs + 28 * i;
        U64 occ = 0;
        for (int k = 0; k < 8; k++) occ |= U64(r[k]) << (8 * k);
        uint8_t board[64];
        for (int k = 0; k < 64; k++) board[k] = NO_PIECE;
        U64 b = occ; int j = 0;
        while (b) { int s = popLsb(b); board[s] = (r[8 + j / 2] >> (4 * (j & 1))) & 15; j++; }
        for (int view = 0; view < 2; view++) {
            int16_t* o = (view == 0 ? outW : outB) + i * maxPer;
            int c = Threats::features(board, occ, view, buf);
            if (c > most) most = c;
            for (int k = 0; k < maxPer; k++) o[k] = int16_t(k < c ? buf[k] : padIdx);
        }
    }
    return most;
}
