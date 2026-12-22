#include "threats.h"
#include "bitboard.h"

namespace Threats {

static const int A_SIZE = 12 * 12 * 64;
static int bOffset[12][64];      // B: first pair index for a piece on a square
static U64 bReach[12][64];       // B: squares that piece can attack from there on an empty board
static int B_SIZE = 0;
static const int C_SIZE = 2 * 12 * 8 * 4;
static const int D_SIZE = 6 * 12 * 12;
static const int E_SIZE = 12 * 64 * 2;
static const int R_SIZE = 12 * 12 * 16;
static const int VALUE[6] = {1, 3, 3, 5, 9, 100};
static const int DIR[3][3] = {{0, 1, 2}, {3, -1, 4}, {5, 6, 7}};
static const int DIR_FLIP[8] = {5, 6, 7, 3, 4, 0, 1, 2};
static bool ready = false;

void init() {
    if (ready) return;
    if (!KnightAttacks[0]) initBitboards();
    int n = 0;
    for (int p = 0; p < 12; p++)
        for (int s = 0; s < 64; s++) {
            int pt = pieceType(p), c = pieceColor(p);
            bReach[p][s] = pt == PAWN ? PawnAttacks[c][s] : pieceAttacks(pt, s, 0);
            bOffset[p][s] = n;
            n += popcount(bReach[p][s]);
        }
    B_SIZE = n * 12;
    ready = true;
}

int count(int mask) {
    init();
    return (mask & GA ? A_SIZE : 0) + (mask & GB ? B_SIZE : 0) + (mask & GC ? C_SIZE : 0)
         + (mask & GD ? D_SIZE : 0) + (mask & GE ? E_SIZE : 0) + (mask & GR ? R_SIZE : 0);
}

// 2x2 block of a square: (rank / 2) * 4 + (file / 2). Flipping ranks maps block r to 3 - r.
static inline int regionOf(int sq) { return ((sq >> 4) << 2) | ((sq >> 1) & 3); }

static inline int flipPiece(int p) { return p < 6 ? p + 6 : p - 6; }

static inline U64 attacksOf(int piece, int s, U64 occ) {
    int pt = pieceType(piece);
    return pt == PAWN ? PawnAttacks[pieceColor(piece)][s] : pieceAttacks(pt, s, occ);
}

// All pieces (both colours) attacking square `sq` under occupancy `occ`.
static inline U64 attackersOf(const U64 pieces[6], const U64 colors[2], U64 occ, int sq) {
    return (PawnAttacks[BLACK][sq] & (colors[WHITE] & pieces[PAWN]))
         | (PawnAttacks[WHITE][sq] & (colors[BLACK] & pieces[PAWN]))
         | (KnightAttacks[sq] & pieces[KNIGHT])
         | (KingAttacks[sq] & pieces[KING])
         | (bishopAttacks(sq, occ) & (pieces[BISHOP] | pieces[QUEEN]))
         | (rookAttacks(sq, occ) & (pieces[ROOK] | pieces[QUEEN]));
}

// Emits Group A, B and/or R features for attacker (pa on s) -> target (pt on t).
template <typename Emit>
static inline void emitAB(int mask, int offB, int offR, int pa, int s, int pt, int t, Emit&& emit) {
    const int fpa = flipPiece(pa), fpt = flipPiece(pt), ft = t ^ 56;
    if (mask & GA)
        emit(uint32_t((pa * 12 + pt) * 64 + t),
             uint32_t((fpa * 12 + fpt) * 64 + ft));
    if (mask & GB) {
        const int fs = s ^ 56;
        const int localW = popcount(bReach[pa][s] & ((1ULL << t) - 1));
        const int localB = popcount(bReach[fpa][fs] & ((1ULL << ft) - 1));
        emit(uint32_t(offB + (bOffset[pa][s] + localW) * 12 + pt),
             uint32_t(offB + (bOffset[fpa][fs] + localB) * 12 + fpt));
    }
    if (mask & GR)
        emit(uint32_t(offR + (pa * 12 + pt) * 16 + regionOf(t)),
             uint32_t(offR + (fpa * 12 + fpt) * 16 + regionOf(ft)));
}

// Emits Group D (pins and x-rays) for slider `pa` on square `s`.
template <typename Emit>
static inline void emitSliderD(int offD, const uint8_t board[64], U64 occ, int pa, int s, U64 att, Emit&& emit) {
    const U64 first = att & occ;
    const U64 behind = attacksOf(pa, s, occ ^ first) & ~att & occ;
    if (!behind) return;
    const int slW = (pa % 6 - BISHOP) + (pa >= 6 ? 3 : 0);
    const int slB = (slW + 3) % 6;
    for (U64 x = behind; x;) {
        const int t2 = popLsb(x);
        const bool straight = (s >> 3) == (t2 >> 3) || (s & 7) == (t2 & 7);
        const int lt = straight ? ROOK : BISHOP;
        const U64 line = pieceAttacks(lt, s, 1ULL << t2) & pieceAttacks(lt, t2, 1ULL << s) & first;
        if (popcount(line) != 1) continue;
        const int t1 = lsb(line);
        const int p1 = board[t1], p2 = board[t2];
        emit(uint32_t(offD + (slW * 12 + p1) * 12 + p2),
             uint32_t(offD + (slB * 12 + flipPiece(p1)) * 12 + flipPiece(p2)));
    }
}

// Emits Group C features for one empty king-zone square `t` of king `k` (whose == king color).
template <typename Emit>
static inline void emitZoneSqC(int offC, const uint8_t board[64], const U64 pieces[6], const U64 colors[2],
                               U64 occ, int whose, int k, int region, int t, Emit&& emit) {
    const int dr = (t >> 3) - (k >> 3), df = (t & 7) - (k & 7);
    const int dirW = DIR[dr + 1][df + 1];
    const int dirB = DIR_FLIP[dirW];
    U64 att = attackersOf(pieces, colors, occ, t) & ~(1ULL << k);
    while (att) {
        const int s = popLsb(att);
        const int pa = board[s];
        emit(uint32_t(offC + ((whose * 12 + pa) * 8 + dirW) * 4 + region),
             uint32_t(offC + (((whose ^ 1) * 12 + flipPiece(pa)) * 8 + dirB) * 4 + region));
    }
}

// Emits Group E features for non-king piece `p` on square `s`.
template <typename Emit>
static inline void emitLooseE(int offE, const U64 pieces[6], const U64 colors[2], U64 occ, int p, int s, Emit&& emit) {
    const int c = pieceColor(p), pt = pieceType(p), en = c ^ 1;
    const U64 bAtt = bishopAttacks(s, occ);
    const U64 rAtt = rookAttacks(s, occ);
    const U64 pEn = PawnAttacks[c][s] & (colors[en] & pieces[PAWN]);
    const U64 nEn = KnightAttacks[s] & (colors[en] & pieces[KNIGHT]);
    const U64 bEn = bAtt & (colors[en] & pieces[BISHOP]);
    const U64 rEn = rAtt & (colors[en] & pieces[ROOK]);
    const U64 qEn = (bAtt | rAtt) & (colors[en] & pieces[QUEEN]);
    const U64 kEn = KingAttacks[s] & (colors[en] & pieces[KING]);
    if (!(pEn | nEn | bEn | rEn | qEn | kEn)) return;

    const int cheap = pEn ? 1 : ((nEn | bEn) ? 3 : (rEn ? 5 : (qEn ? 9 : 100)));
    const uint32_t baseW = uint32_t(offE + (p * 64 + s) * 2);
    const uint32_t baseB = uint32_t(offE + (flipPiece(p) * 64 + (s ^ 56)) * 2);
    if (cheap < VALUE[pt]) emit(baseW, baseB);

    const U64 def = (PawnAttacks[en][s] & (colors[c] & pieces[PAWN]))
                  | (KnightAttacks[s] & (colors[c] & pieces[KNIGHT]))
                  | (bAtt & (colors[c] & (pieces[BISHOP] | pieces[QUEEN])))
                  | (rAtt & (colors[c] & (pieces[ROOK] | pieces[QUEEN])))
                  | (KingAttacks[s] & (colors[c] & pieces[KING]));
    if (!def) emit(baseW + 1, baseB + 1);
}

int features(const uint8_t board[64], U64 occ, int view, int mask, uint32_t* out) {
    init();
    int n = 0;
    auto rel = [&](int p) { return view == 0 ? p : flipPiece(p); };
    auto rsq = [&](int s) { return view == 0 ? s : s ^ 56; };
    auto push = [&](int f) { if (n < MAX_ACTIVE) out[n++] = uint32_t(f); };
    const int offB = mask & GA ? A_SIZE : 0;
    const int offC = offB + (mask & GB ? B_SIZE : 0);
    const int offD = offC + (mask & GC ? C_SIZE : 0);
    const int offE = offD + (mask & GD ? D_SIZE : 0);
    const int offR = offE + (mask & GE ? E_SIZE : 0);

    U64 attBy[2] = {0, 0};
    int cheapestBy[2][64];
    for (int s = 0; s < 64; s++) cheapestBy[0][s] = cheapestBy[1][s] = 1000;

    for (U64 b = occ; b;) {
        int s = popLsb(b);
        int pa = board[s];
        U64 att = attacksOf(pa, s, occ);
        int c = pieceColor(pa), v = VALUE[pieceType(pa)];
        attBy[c] |= att;
        if (mask & GE) {
            for (U64 a = att; a;) { int t = popLsb(a); if (v < cheapestBy[c][t]) cheapestBy[c][t] = v; }
        }
        const int ra = rel(pa), rs = rsq(s);
        if (mask & (GA | GB | GR)) {
            for (U64 a = att & occ; a;) {
                int t = popLsb(a);
                const int rv = rel(board[t]);
                const int rt = rsq(t);
                if (mask & GA) push((ra * 12 + rv) * 64 + rt);
                if (mask & GB) {
                    U64 reach = bReach[ra][rs];
                    int local = popcount(reach & ((1ULL << rt) - 1));
                    push(offB + (bOffset[ra][rs] + local) * 12 + rv);
                }
                if (mask & GR) push(offR + (ra * 12 + rv) * 16 + regionOf(rt));
            }
        }
        if ((mask & GD) && pieceType(pa) >= BISHOP && pieceType(pa) <= QUEEN) {
            U64 first = att & occ;
            U64 behind = attacksOf(pa, s, occ ^ first) & ~att & occ;
            for (U64 x = behind; x;) {
                int t2 = popLsb(x);
                const bool straight = (s >> 3) == (t2 >> 3) || (s & 7) == (t2 & 7);
                const int lt = straight ? ROOK : BISHOP;
                U64 line = pieceAttacks(lt, s, 1ULL << t2) & pieceAttacks(lt, t2, 1ULL << s) & first;
                if (popcount(line) != 1) continue;
                int t1 = lsb(line);
                int slider = (ra % 6 - BISHOP) + (ra >= 6 ? 3 : 0);
                push(offD + (slider * 12 + rel(board[t1])) * 12 + rel(board[t2]));
            }
        }
    }

    if (mask & GC) {
        U64 pieces[6] = {}, colors[2] = {};
        for (U64 b = occ; b;) {
            int s = popLsb(b), p = board[s];
            pieces[pieceType(p)] |= 1ULL << s;
            colors[pieceColor(p)] |= 1ULL << s;
        }
        for (int c = 0; c < 2; c++) {
            U64 kb = colors[c] & pieces[KING];
            if (!kb) continue;
            int k = lsb(kb);
            const int whose = rel(makePiece(c, KING)) >= 6 ? 1 : 0;
            const int rk = rsq(k);
            const int region = ((rk & 7) >= 4 ? 1 : 0) + ((rk >> 3) == (whose == 0 ? 0 : 7) ? 0 : 2);
            for (U64 z = KingAttacks[k] & ~occ; z;) {
                int t = popLsb(z);
                int rt = rsq(t);
                int dr = (rt >> 3) - (rk >> 3), df = (rt & 7) - (rk & 7);
                int dir = DIR[dr + 1][df + 1];
                for (U64 a = attackersOf(pieces, colors, occ, t) & ~(1ULL << k); a;) {
                    int s = popLsb(a);
                    push(offC + ((whose * 12 + rel(board[s])) * 8 + dir) * 4 + region);
                }
            }
        }
    }

    if (mask & GE) {
        for (U64 o = occ; o;) {
            int s = popLsb(o);
            int p = board[s], c = pieceColor(p), pt = pieceType(p);
            if (pt == KING) continue;
            const int en = c ^ 1;
            if (!(attBy[en] & (1ULL << s))) continue;
            const int base = offE + (rel(p) * 64 + rsq(s)) * 2;
            if (cheapestBy[en][s] < VALUE[pt]) push(base);
            if (!(attBy[c] & (1ULL << s))) push(base + 1);
        }
    }
    return n;
}

int featuresBoth(const uint8_t board[64], const U64 pieces[6], const U64 colors[2],
                 int mask, int cap, uint32_t* outW, uint32_t* outB) {
    init();
    const U64 occ = colors[0] | colors[1];
    const int offB = mask & GA ? A_SIZE : 0;
    const int offC = offB + (mask & GB ? B_SIZE : 0);
    const int offD = offC + (mask & GC ? C_SIZE : 0);
    const int offE = offD + (mask & GD ? D_SIZE : 0);
    const int offR = offE + (mask & GE ? E_SIZE : 0);
    int n = 0;
    auto push = [&](uint32_t fw, uint32_t fb) {
        if (n < cap) { outW[n] = fw; outB[n] = fb; }
        n++;
    };

    for (U64 b = occ; b;) {
        const int s = popLsb(b);
        const int pa = board[s];
        const U64 att = attacksOf(pa, s, occ);
        if (mask & (GA | GB | GR)) {
            for (U64 a = att & occ; a;) {
                const int t = popLsb(a);
                emitAB(mask, offB, offR, pa, s, board[t], t, push);
            }
        }
        if ((mask & GD) && pieceType(pa) >= BISHOP && pieceType(pa) <= QUEEN)
            emitSliderD(offD, board, occ, pa, s, att, push);
    }

    if (mask & GC) {
        for (int c = 0; c < 2; c++) {
            const U64 kb = colors[c] & pieces[KING];
            if (!kb) continue;
            const int k = lsb(kb);
            const int region = ((k & 7) >= 4 ? 1 : 0) + ((k >> 3) == (c == 0 ? 0 : 7) ? 0 : 2);
            for (U64 z = KingAttacks[k] & ~occ; z;) {
                const int t = popLsb(z);
                emitZoneSqC(offC, board, pieces, colors, occ, c, k, region, t, push);
            }
        }
    }

    if (mask & GE) {
        for (U64 o = occ & ~pieces[KING]; o;) {
            const int s = popLsb(o);
            emitLooseE(offE, pieces, colors, occ, board[s], s, push);
        }
    }
    return n;
}

// Compiled once per threat mask so that every group test (`MASK & GA`, ...) is folded away.
template <int MASK>
static void diffT(const uint8_t pBoard[64], const U64 pPieces[6], const U64 pColors[2],
                  const uint8_t cBoard[64], const U64 cPieces[6], const U64 cColors[2],
                  U64 touchedSq, U64 dirtyOcc, ThreatDelta& out) {
    init();
    out.nSub = 0;
    out.nAdd = 0;
    out.overflow = false;
    if constexpr (!MASK) return;

    const int offB = MASK & GA ? A_SIZE : 0;
    const int offC = offB + (MASK & GB ? B_SIZE : 0);
    const int offD = offC + (MASK & GC ? C_SIZE : 0);
    const int offE = offD + (MASK & GD ? D_SIZE : 0);
    const int offR = offE + (MASK & GE ? E_SIZE : 0);
    constexpr bool needAB = (MASK & (GA | GB | GR)) != 0;
    constexpr bool needAttUnion = (MASK & (GC | GE)) != 0;

    auto pushSub = [&](uint32_t fw, uint32_t fb) {
        if (out.nSub < ThreatDelta::MAX_DELTA) {
            out.subW[out.nSub] = fw;
            out.subB[out.nSub] = fb;
            out.nSub++;
        } else out.overflow = true;
    };
    auto pushAdd = [&](uint32_t fw, uint32_t fb) {
        if (out.nAdd < ThreatDelta::MAX_DELTA) {
            out.addW[out.nAdd] = fw;
            out.addB[out.nAdd] = fb;
            out.nAdd++;
        } else out.overflow = true;
    };

    const U64 occP = pColors[0] | pColors[1];
    const U64 occC = cColors[0] | cColors[1];
    const U64 diagP = pPieces[BISHOP] | pPieces[QUEEN], orthP = pPieces[ROOK] | pPieces[QUEEN];
    const U64 diagC = cPieces[BISHOP] | cPieces[QUEEN], orthC = cPieces[ROOK] | cPieces[QUEEN];
    [[maybe_unused]] U64 attUnion = 0;

    if constexpr (needAB || needAttUnion) {
        U64 affectedSliders = 0;
        for (U64 d = dirtyOcc; d;) {
            const int b = popLsb(d);
            affectedSliders |= (bishopAttacks(b, occP) & diagP) | (rookAttacks(b, occP) & orthP);
            affectedSliders |= (bishopAttacks(b, occC) & diagC) | (rookAttacks(b, occC) & orthC);
        }
        const U64 movedP = touchedSq & occP;
        const U64 movedC = touchedSq & occC;
        const U64 xraySliders = affectedSliders & ~touchedSq;

        for (U64 b = movedP; b;) {
            const int s = popLsb(b);
            const int pa = pBoard[s];
            const U64 att = attacksOf(pa, s, occP);
            attUnion |= att;
            if constexpr (needAB) {
                for (U64 a = att & occP; a;) {
                    const int t = popLsb(a);
                    emitAB(MASK, offB, offR, pa, s, pBoard[t], t, pushSub);
                }
            }
        }
        for (U64 b = movedC; b;) {
            const int s = popLsb(b);
            const int pa = cBoard[s];
            const U64 att = attacksOf(pa, s, occC);
            attUnion |= att;
            if constexpr (needAB) {
                for (U64 a = att & occC; a;) {
                    const int t = popLsb(a);
                    emitAB(MASK, offB, offR, pa, s, cBoard[t], t, pushAdd);
                }
            }
        }
        for (U64 b = xraySliders; b;) {
            const int s = popLsb(b);
            const int pa = pBoard[s];
            const U64 aP = attacksOf(pa, s, occP);
            const U64 aC = attacksOf(pa, s, occC);
            const U64 lost = aP & ~aC;
            const U64 gain = aC & ~aP;
            attUnion |= lost | gain;
            if constexpr (needAB) {
                for (U64 a = lost & occP & ~touchedSq; a;) {
                    const int t = popLsb(a);
                    emitAB(MASK, offB, offR, pa, s, pBoard[t], t, pushSub);
                }
                for (U64 a = gain & occC & ~touchedSq; a;) {
                    const int t = popLsb(a);
                    emitAB(MASK, offB, offR, pa, s, cBoard[t], t, pushAdd);
                }
            }
        }
    }

    if constexpr (needAB) {
        const U64 movedP = touchedSq & occP;
        const U64 movedC = touchedSq & occC;
        for (U64 b = movedP; b;) {
            const int t = popLsb(b);
            const int pt = pBoard[t];
            for (U64 a = attackersOf(pPieces, pColors, occP, t) & ~movedP; a;) {
                const int s = popLsb(a);
                emitAB(MASK, offB, offR, pBoard[s], s, pt, t, pushSub);
            }
        }
        for (U64 b = movedC; b;) {
            const int t = popLsb(b);
            const int pt = cBoard[t];
            for (U64 a = attackersOf(cPieces, cColors, occC, t) & ~movedC; a;) {
                const int s = popLsb(a);
                emitAB(MASK, offB, offR, cBoard[s], s, pt, t, pushAdd);
            }
        }
    }

    if constexpr (MASK & GD) {
        U64 dSliders = touchedSq & (diagP | orthP | diagC | orthC);
        for (U64 d = touchedSq; d;) {
            const int b = popLsb(d);
            const U64 bP = bishopAttacks(b, occP), rP = rookAttacks(b, occP);
            const U64 bC = bishopAttacks(b, occC), rC = rookAttacks(b, occC);
            dSliders |= (bP & diagP) | (rP & orthP) | (bC & diagC) | (rC & orthC);
            dSliders |= (bishopAttacks(b, occP ^ (bP & occP)) & ~bP & diagP)
                      | (rookAttacks(b, occP ^ (rP & occP)) & ~rP & orthP)
                      | (bishopAttacks(b, occC ^ (bC & occC)) & ~bC & diagC)
                      | (rookAttacks(b, occC ^ (rC & occC)) & ~rC & orthC);
        }
        for (U64 b = dSliders & (diagP | orthP); b;) {
            const int s = popLsb(b);
            const int pa = pBoard[s];
            emitSliderD(offD, pBoard, occP, pa, s, attacksOf(pa, s, occP), pushSub);
        }
        for (U64 b = dSliders & (diagC | orthC); b;) {
            const int s = popLsb(b);
            const int pa = cBoard[s];
            emitSliderD(offD, cBoard, occC, pa, s, attacksOf(pa, s, occC), pushAdd);
        }
    }

    if constexpr (MASK & GC) {
        for (int c = 0; c < 2; c++) {
            const U64 kbP = pColors[c] & pPieces[KING];
            const U64 kbC = cColors[c] & cPieces[KING];
            const int kP = kbP ? lsb(kbP) : -1;
            const int kC = kbC ? lsb(kbC) : -1;
            if (kP != kC) {
                if (kP >= 0) {
                    const int regP = ((kP & 7) >= 4 ? 1 : 0) + ((kP >> 3) == (c == 0 ? 0 : 7) ? 0 : 2);
                    for (U64 z = KingAttacks[kP] & ~occP; z;)
                        emitZoneSqC(offC, pBoard, pPieces, pColors, occP, c, kP, regP, popLsb(z), pushSub);
                }
                if (kC >= 0) {
                    const int regC = ((kC & 7) >= 4 ? 1 : 0) + ((kC >> 3) == (c == 0 ? 0 : 7) ? 0 : 2);
                    for (U64 z = KingAttacks[kC] & ~occC; z;)
                        emitZoneSqC(offC, cBoard, cPieces, cColors, occC, c, kC, regC, popLsb(z), pushAdd);
                }
            } else if (kP >= 0) {
                const int reg = ((kP & 7) >= 4 ? 1 : 0) + ((kP >> 3) == (c == 0 ? 0 : 7) ? 0 : 2);
                const U64 zDirty = KingAttacks[kP] & (touchedSq | attUnion);
                for (U64 z = zDirty; z;) {
                    const int t = popLsb(z);
                    if (!(occP & (1ULL << t)))
                        emitZoneSqC(offC, pBoard, pPieces, pColors, occP, c, kP, reg, t, pushSub);
                    if (!(occC & (1ULL << t)))
                        emitZoneSqC(offC, cBoard, cPieces, cColors, occC, c, kC, reg, t, pushAdd);
                }
            }
        }
    }

    if constexpr (MASK & GE) {
        const U64 candE = touchedSq | attUnion;
        for (U64 b = occP & ~pPieces[KING] & candE; b;) {
            const int s = popLsb(b);
            emitLooseE(offE, pPieces, pColors, occP, pBoard[s], s, pushSub);
        }
        for (U64 b = occC & ~cPieces[KING] & candE; b;) {
            const int s = popLsb(b);
            emitLooseE(offE, cPieces, cColors, occC, cBoard[s], s, pushAdd);
        }
    }
}

void diff(const uint8_t pBoard[64], const U64 pPieces[6], const U64 pColors[2],
          const uint8_t cBoard[64], const U64 cPieces[6], const U64 cColors[2],
          U64 touchedSq, U64 dirtyOcc, int mask, ThreatDelta& out) {
    switch (mask & 63) {
#define BASTION_DIFF(m) \
        case m: diffT<m>(pBoard, pPieces, pColors, cBoard, cPieces, cColors, touchedSq, dirtyOcc, out); break;
        BASTION_DIFF(0)  BASTION_DIFF(1)  BASTION_DIFF(2)  BASTION_DIFF(3)  BASTION_DIFF(4)  BASTION_DIFF(5)  BASTION_DIFF(6)  BASTION_DIFF(7)
        BASTION_DIFF(8)  BASTION_DIFF(9)  BASTION_DIFF(10)  BASTION_DIFF(11)  BASTION_DIFF(12)  BASTION_DIFF(13)  BASTION_DIFF(14)  BASTION_DIFF(15)
        BASTION_DIFF(16)  BASTION_DIFF(17)  BASTION_DIFF(18)  BASTION_DIFF(19)  BASTION_DIFF(20)  BASTION_DIFF(21)  BASTION_DIFF(22)  BASTION_DIFF(23)
        BASTION_DIFF(24)  BASTION_DIFF(25)  BASTION_DIFF(26)  BASTION_DIFF(27)  BASTION_DIFF(28)  BASTION_DIFF(29)  BASTION_DIFF(30)  BASTION_DIFF(31)
        BASTION_DIFF(32)  BASTION_DIFF(33)  BASTION_DIFF(34)  BASTION_DIFF(35)  BASTION_DIFF(36)  BASTION_DIFF(37)  BASTION_DIFF(38)  BASTION_DIFF(39)
        BASTION_DIFF(40)  BASTION_DIFF(41)  BASTION_DIFF(42)  BASTION_DIFF(43)  BASTION_DIFF(44)  BASTION_DIFF(45)  BASTION_DIFF(46)  BASTION_DIFF(47)
        BASTION_DIFF(48)  BASTION_DIFF(49)  BASTION_DIFF(50)  BASTION_DIFF(51)  BASTION_DIFF(52)  BASTION_DIFF(53)  BASTION_DIFF(54)  BASTION_DIFF(55)
        BASTION_DIFF(56)  BASTION_DIFF(57)  BASTION_DIFF(58)  BASTION_DIFF(59)  BASTION_DIFF(60)  BASTION_DIFF(61)  BASTION_DIFF(62)  BASTION_DIFF(63)
#undef BASTION_DIFF
    }
}

}  // namespace Threats

extern "C" int bastion_threat_count(int mask) { return Threats::count(mask); }

extern "C" int bastion_threats(const uint8_t* recs, int n, int maxPer, int mask, int32_t* outW, int32_t* outB) {
    Threats::init();
    const int pad = Threats::count(mask);
    int most = 0;
    uint32_t buf[Threats::MAX_ACTIVE];
    for (int i = 0; i < n; i++) {
        const uint8_t* r = recs + 28 * size_t(i);
        U64 occ = 0;
        for (int k = 0; k < 8; k++) occ |= U64(r[k]) << (8 * k);
        uint8_t board[64];
        for (int k = 0; k < 64; k++) board[k] = NO_PIECE;
        U64 b = occ; int j = 0;
        while (b) { int s = popLsb(b); board[s] = (r[8 + j / 2] >> (4 * (j & 1))) & 15; j++; }
        for (int view = 0; view < 2; view++) {
            int32_t* o = (view == 0 ? outW : outB) + size_t(i) * maxPer;
            int c = Threats::features(board, occ, view, mask, buf);
            if (c > most) most = c;
            for (int k = 0; k < maxPer; k++) o[k] = k < c ? int32_t(buf[k]) : pad;
        }
    }
    return most;
}
