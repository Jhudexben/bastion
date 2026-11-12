// Bastion chess engine - simple tapered evaluation and the Sealed Regions test.
// The hand-written evaluation is a placeholder until the NNUE network replaces it.
#include "eval.h"
#include <algorithm>

const int PieceValue[7] = {100, 320, 330, 500, 900, 0, 0};
static const int PhaseWeight[6] = {0, 1, 1, 2, 4, 0};
static const int PassedBonus[8] = {0, 5, 10, 25, 50, 90, 150, 0};

static int PstMg[6][64], PstEg[6][64];   // from White's point of view
static U64 PassedMask[2][64];

void initEval() {
    for (int sq = 0; sq < 64; sq++) {
        int f = fileOf(sq), r = rankOf(sq);
        int cf = std::min(f, 7 - f), cr = std::min(r, 7 - r);
        int centre = cf + cr;                       // 0 (corner) to 6 (centre)

        PstMg[PAWN][sq] = r * 3 + ((f == 3 || f == 4) && (r == 3 || r == 4) ? 18 : 0)
                          + ((f == 2 || f == 5) && r == 3 ? 6 : 0);
        PstEg[PAWN][sq] = r * 10;
        PstMg[KNIGHT][sq] = centre * 9 - 28;
        PstEg[KNIGHT][sq] = centre * 6 - 18;
        PstMg[BISHOP][sq] = centre * 5 - 14;
        PstEg[BISHOP][sq] = centre * 4 - 12;
        PstMg[ROOK][sq] = (r == 6 ? 15 : 0) + cf * 3;
        PstEg[ROOK][sq] = (r == 6 ? 10 : 0);
        PstMg[QUEEN][sq] = centre * 2 - 6;
        PstEg[QUEEN][sq] = centre * 5 - 15;
        PstMg[KING][sq] = (r == 0 ? (cf <= 1 ? 30 : (cf == 2 ? 10 : -5)) : -20 * r);
        PstEg[KING][sq] = centre * 10 - 30;

        U64 w = 0, b = 0;
        for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ff++) {
            for (int rr = r + 1; rr < 8; rr++) w |= bit(makeSq(ff, rr));
            for (int rr = r - 1; rr >= 0; rr--) b |= bit(makeSq(ff, rr));
        }
        PassedMask[WHITE][sq] = w;
        PassedMask[BLACK][sq] = b;
    }
}

// Squares a piece of type pt starting on sq could ever stand on, with all
// pawns frozen as obstacles and every other piece ignored (an over-estimate).
// 'forbidden' squares can never be entered (used for kings and pawn attacks).
// 'hits' collects the pawn squares it could attack along the way.
static U64 flood(int pt, int sq, U64 pawns, U64 forbidden, U64& hits) {
    U64 visited = bit(sq), frontier = bit(sq);
    while (frontier) {
        int s = popLsb(frontier);
        U64 att = pieceAttacks(pt, s, pawns);
        hits |= att & pawns;
        U64 fresh = att & ~pawns & ~forbidden & ~visited;
        visited |= fresh;
        frontier |= fresh;
    }
    return visited;
}

bool isSealed(const Position& pos) {
    U64 wp = pos.bb(WHITE, PAWN), bp = pos.bb(BLACK, PAWN), pawns = wp | bp;
    if (!wp || !bp || pos.epSq != NO_SQ) return false;
    // Every pawn must be blocked head-on by another pawn.
    if (((wp << 8) & ~pawns) || ((bp >> 8) & ~pawns)) return false;

    U64 pawnAtt[2] = {((wp & ~FILE_A) << 7) | ((wp & ~FILE_H) << 9),
                      ((bp & ~FILE_A) >> 9) | ((bp & ~FILE_H) >> 7)};
    // No pawn may be able to capture a pawn.
    if ((pawnAtt[WHITE] & bp) || (pawnAtt[BLACK] & wp)) return false;
    U64 myPawns[2] = {wp, bp};

    U64 reach[2] = {0, 0};
    for (int c = WHITE; c <= BLACK; c++) {
        int them = c ^ 1;
        // A king standing on a pawn-attacked square means check: not sealed.
        if (bit(pos.kingSq(c)) & pawnAtt[them]) return false;
        U64 pieceHits = 0, kingHits = 0, pieceReach = 0;
        for (int pt = KNIGHT; pt <= QUEEN; pt++) {
            U64 b = pos.bb(c, pt);
            while (b) pieceReach |= flood(pt, popLsb(b), pawns, 0, pieceHits);
        }
        // The pawns never move, so a king can never step onto a square they attack.
        U64 kingReach = flood(KING, pos.kingSq(c), pawns, pawnAtt[them], kingHits);
        // A piece could capture (or sacrifice itself on) an enemy pawn.
        if (pieceHits & myPawns[them]) return false;
        // A king can only capture a pawn that no pawn defends.
        if (kingHits & myPawns[them] & ~pawnAtt[them]) return false;
        // A piece could step onto a square where an enemy pawn captures it.
        if (pieceReach & pawnAtt[them]) return false;
        reach[c] = pieceReach | kingReach;
    }
    // The two armies could meet: captures or checks become possible.
    if (reach[WHITE] & reach[BLACK]) return false;
    return true;
}

static const int MobMg[6] = {0, 4, 5, 2, 1, 0}, MobEg[6] = {0, 4, 5, 4, 2, 0};
static const int MobBase[6] = {0, 4, 6, 7, 13, 0};
static const int AttackWeight[6] = {0, 2, 2, 3, 5, 0};

int evaluate(const Position& pos) {
    U64 wp = pos.bb(WHITE, PAWN), bp = pos.bb(BLACK, PAWN), pawns = wp | bp;
    // Cheap pre-check before the full sealed test: all pawns blocked by pawns.
    if (wp && bp && !((wp << 8) & ~pawns) && !((bp >> 8) & ~pawns) && isSealed(pos))
        return 0;

    U64 occ = pos.occ();
    U64 pawnAtt[2] = {((wp & ~FILE_A) << 7) | ((wp & ~FILE_H) << 9),
                      ((bp & ~FILE_A) >> 9) | ((bp & ~FILE_H) >> 7)};
    int mg = 0, eg = 0, phase = 0;

    for (int c = WHITE; c <= BLACK; c++) {
        int sign = c == WHITE ? 1 : -1, them = c ^ 1;
        U64 own = pos.colors[c], myPawns = pos.bb(c, PAWN), theirPawns = pos.bb(them, PAWN);
        int ksq = pos.kingSq(c), eksq = pos.kingSq(them);
        U64 kingZone = KingAttacks[eksq] | bit(eksq);
        int attackers = 0, units = 0;

        for (int pt = PAWN; pt <= KING; pt++) {
            U64 b = pos.bb(c, pt);
            while (b) {
                int sq = popLsb(b);
                int rel = c == WHITE ? sq : sq ^ 56;
                mg += sign * (PieceValue[pt] + PstMg[pt][rel]);
                eg += sign * (PieceValue[pt] + PstEg[pt][rel]);
                phase += PhaseWeight[pt];
                U64 fileBB = FILE_A << fileOf(sq);

                if (pt == PAWN) {
                    if (!(PassedMask[c][sq] & theirPawns)) {
                        int bonus = PassedBonus[rankOf(rel)];
                        mg += sign * bonus / 2;
                        eg += sign * bonus;
                    }
                    U64 adj = ((fileBB & ~FILE_A) >> 1) | ((fileBB & ~FILE_H) << 1);
                    if (!(adj & myPawns)) { mg -= sign * 12; eg -= sign * 15; }       // isolated
                    if (popcount(fileBB & myPawns) > 1) { mg -= sign * 5; eg -= sign * 10; }  // doubled
                } else if (pt != KING) {
                    U64 att = pieceAttacks(pt, sq, occ);
                    int mob = popcount(att & ~own & ~pawnAtt[them]) - MobBase[pt];
                    mg += sign * MobMg[pt] * mob;
                    eg += sign * MobEg[pt] * mob;
                    if (att & kingZone) { attackers++; units += AttackWeight[pt] * popcount(att & kingZone); }
                    if (pt == ROOK) {
                        if (!(fileBB & pawns)) { mg += sign * 20; eg += sign * 10; }
                        else if (!(fileBB & myPawns)) { mg += sign * 10; eg += sign * 5; }
                    }
                }
            }
        }
        if (popcount(pos.bb(c, BISHOP)) >= 2) { mg += sign * 30; eg += sign * 40; }
        // Pressure on the enemy king counts only when several pieces take part
        if (attackers >= 2) mg += sign * std::min(250, units * units / 2);
        // Pawn shield in front of our own king
        int kr = c == WHITE ? rankOf(ksq) : 7 - rankOf(ksq);
        if (kr <= 1) {
            U64 front = c == WHITE ? KingAttacks[ksq] << 8 : KingAttacks[ksq] >> 8;
            U64 near = KingAttacks[ksq] & (c == WHITE ? ~0ULL << (8 * (rankOf(ksq) + 1))
                                                      : ~0ULL >> (8 * (8 - rankOf(ksq))));
            mg += sign * (12 * popcount(near & myPawns) + 5 * popcount(front & myPawns & ~near));
        }
    }
    phase = std::min(phase, 24);
    int score = (mg * phase + eg * (24 - phase)) / 24;
    // Fade the score as the 50-move counter climbs: no progress means drawish
    score = score * (200 - std::min(pos.halfmove, 100)) / 200;
    return (pos.stm == WHITE ? score : -score) + 10;
}
