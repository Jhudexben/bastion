// Bastion chess engine - attack table initialisation (magic bitboards)
#include "bitboard.h"

U64 PawnAttacks[2][64];
U64 KnightAttacks[64];
U64 KingAttacks[64];
Magic RookMagics[64];
Magic BishopMagics[64];

static U64 RookTable[102400];
static U64 BishopTable[5248];

static U64 slidingAttack(int sq, U64 occ, bool rook) {
    static const int rd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    static const int bd[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    U64 att = 0;
    for (int d = 0; d < 4; d++) {
        int df = rook ? rd[d][0] : bd[d][0];
        int dr = rook ? rd[d][1] : bd[d][1];
        int f = fileOf(sq) + df, r = rankOf(sq) + dr;
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int s = makeSq(f, r);
            att |= bit(s);
            if (occ & bit(s)) break;
            f += df; r += dr;
        }
    }
    return att;
}

// Small deterministic PRNG for magic number search
struct Rng {
    U64 s;
    U64 next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; }
    U64 sparse() { return next() & next() & next(); }
};

static void initMagics(bool rook, Magic magics[], U64 table[]) {
    static U64 occ[4096], ref[4096];
    static int epoch[4096];
    for (int i = 0; i < 4096; i++) epoch[i] = 0;
    Rng rng{rook ? 0x9E3779B97F4A7C15ULL : 0xD1B54A32D192ED03ULL};
    int cnt = 0, size = 0;

    for (int sq = 0; sq < 64; sq++) {
        U64 rankBB = RANK_1 << (8 * rankOf(sq));
        U64 fileBB = FILE_A << fileOf(sq);
        U64 edges = ((RANK_1 | RANK_8) & ~rankBB) | ((FILE_A | FILE_H) & ~fileBB);

        Magic& m = magics[sq];
        m.mask = slidingAttack(sq, 0, rook) & ~edges;
        m.shift = 64 - popcount(m.mask);
        m.attacks = sq == 0 ? table : magics[sq - 1].attacks + size;

        U64 b = 0;
        size = 0;
        do {
            occ[size] = b;
            ref[size] = slidingAttack(sq, b, rook);
            size++;
            b = (b - m.mask) & m.mask;
        } while (b);

        for (int i = 0; i < size;) {
            do m.magic = rng.sparse();
            while (popcount((m.magic * m.mask) >> 56) < 6);
            for (++cnt, i = 0; i < size; ++i) {
                unsigned idx = m.index(occ[i]);
                if (epoch[idx] < cnt) {
                    epoch[idx] = cnt;
                    m.attacks[idx] = ref[i];
                } else if (m.attacks[idx] != ref[i]) break;
            }
        }
    }
}

void initBitboards() {
    for (int sq = 0; sq < 64; sq++) {
        int f = fileOf(sq), r = rankOf(sq);
        U64 n = 0, k = 0;
        static const int kn[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
        for (auto& d : kn) {
            int nf = f + d[0], nr = r + d[1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) n |= bit(makeSq(nf, nr));
        }
        for (int df = -1; df <= 1; df++)
            for (int dr = -1; dr <= 1; dr++) {
                if (!df && !dr) continue;
                int nf = f + df, nr = r + dr;
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) k |= bit(makeSq(nf, nr));
            }
        KnightAttacks[sq] = n;
        KingAttacks[sq] = k;
        U64 w = 0, b = 0;
        if (r < 7) { if (f > 0) w |= bit(sq + 7); if (f < 7) w |= bit(sq + 9); }
        if (r > 0) { if (f > 0) b |= bit(sq - 9); if (f < 7) b |= bit(sq - 7); }
        PawnAttacks[WHITE][sq] = w;
        PawnAttacks[BLACK][sq] = b;
    }
    initMagics(true, RookMagics, RookTable);
    initMagics(false, BishopMagics, BishopTable);
}
