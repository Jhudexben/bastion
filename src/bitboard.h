// Bastion chess engine - attack tables
#pragma once
#include "types.h"

struct Magic {
    U64 mask, magic;
    U64* attacks;
    int shift;
    unsigned index(U64 occ) const { return unsigned(((occ & mask) * magic) >> shift); }
};

extern U64 PawnAttacks[2][64];
extern U64 KnightAttacks[64];
extern U64 KingAttacks[64];
extern Magic RookMagics[64];
extern Magic BishopMagics[64];

void initBitboards();

inline U64 rookAttacks(int s, U64 occ) { return RookMagics[s].attacks[RookMagics[s].index(occ)]; }
inline U64 bishopAttacks(int s, U64 occ) { return BishopMagics[s].attacks[BishopMagics[s].index(occ)]; }
inline U64 queenAttacks(int s, U64 occ) { return rookAttacks(s, occ) | bishopAttacks(s, occ); }

inline U64 pieceAttacks(int pt, int s, U64 occ) {
    switch (pt) {
        case KNIGHT: return KnightAttacks[s];
        case BISHOP: return bishopAttacks(s, occ);
        case ROOK:   return rookAttacks(s, occ);
        case QUEEN:  return queenAttacks(s, occ);
        case KING:   return KingAttacks[s];
        default:     return 0;
    }
}
