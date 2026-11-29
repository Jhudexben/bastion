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
static const int VALUE[6] = {1, 3, 3, 5, 9, 100};
static bool ready = false;

void init() {
    if (ready) return;
    initBitboards();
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
         + (mask & GD ? D_SIZE : 0) + (mask & GE ? E_SIZE : 0);
}

static inline U64 attacksOf(int piece, int s, U64 occ) {
    int pt = pieceType(piece);
    return pt == PAWN ? PawnAttacks[pieceColor(piece)][s] : pieceAttacks(pt, s, occ);
}

int features(const uint8_t board[64], U64 occ, int view, int mask, uint32_t* out) {
    init();
    int n = 0;
    auto rel = [&](int p) { return view == 0 ? p : (p + 6) % 12; };   // relative piece
    auto rsq = [&](int s) { return view == 0 ? s : s ^ 56; };          // relative square
    auto push = [&](int f) { if (n < MAX_ACTIVE) out[n++] = uint32_t(f); };
    const int offB = mask & GA ? A_SIZE : 0;
    const int offC = offB + (mask & GB ? B_SIZE : 0);
    const int offD = offC + (mask & GC ? C_SIZE : 0);
    const int offE = offD + (mask & GD ? D_SIZE : 0);

    U64 attBy[2] = {0, 0};               // all squares attacked by each colour
    int cheapest[64];                    // cheapest attacker value per square, per colour below
    int cheapestBy[2][64];
    for (int s = 0; s < 64; s++) cheapestBy[0][s] = cheapestBy[1][s] = 1000;

    U64 b = occ;
    while (b) {
        int s = popLsb(b);
        int pa = board[s];
        U64 att = attacksOf(pa, s, occ);
        int c = pieceColor(pa), v = VALUE[pieceType(pa)];
        attBy[c] |= att;
        for (U64 a = att; a;) { int t = popLsb(a); if (v < cheapestBy[c][t]) cheapestBy[c][t] = v; }
        const int ra = rel(pa), rs = rsq(s);
        for (U64 a = att & occ; a;) {
            int t = popLsb(a);
            const int rv = rel(board[t]);
            if (mask & GA) push((ra * 12 + rv) * 64 + rsq(t));
            if (mask & GB) {
                // the pair is indexed from the viewer's side: piece ra on rs attacking rsq(t)
                U64 reach = bReach[ra][rs];
                int local = popcount(reach & ((1ULL << rsq(t)) - 1));
                push(offB + (bOffset[ra][rs] + local) * 12 + rv);
            }
        }
        if ((mask & GD) && pieceType(pa) >= BISHOP && pieceType(pa) <= QUEEN) {
            // x-ray: what the slider would hit if the first pieces on its lines were removed
            U64 first = att & occ;
            U64 behind = attacksOf(pa, s, occ ^ first) & ~att & occ;
            for (U64 x = behind; x;) {
                int t2 = popLsb(x);
                // squares strictly between s and t2 on their shared line; the blocker is the one occupied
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
    (void)cheapest;

    if (mask & GC) {
        for (int c = 0; c < 2; c++) {
            U64 kb = occ;
            int k = -1;
            while (kb) { int s = popLsb(kb); if (board[s] == makePiece(c, KING)) { k = s; break; } }
            if (k < 0) continue;
            const int whose = rel(makePiece(c, KING)) >= 6 ? 1 : 0;
            const int rk = rsq(k);
            const int region = ((rk & 7) >= 4 ? 1 : 0) + ((rk >> 3) == (whose == 0 ? 0 : 7) ? 0 : 2);
            U64 zone = KingAttacks[k] & ~occ;
            for (U64 z = zone; z;) {
                int t = popLsb(z);
                int rt = rsq(t);
                int dr = (rt >> 3) - (rk >> 3), df = (rt & 7) - (rk & 7);
                static const int DIR[3][3] = {{0, 1, 2}, {3, -1, 4}, {5, 6, 7}};
                int dir = DIR[dr + 1][df + 1];
                // every piece attacking that empty square
                U64 att = 0;
                for (U64 o = occ; o;) {
                    int s = popLsb(o);
                    if (pieceType(board[s]) == KING && s == k) continue;
                    if (attacksOf(board[s], s, occ) & (1ULL << t)) push(offC + ((whose * 12 + rel(board[s])) * 8 + dir) * 4 + region);
                }
                (void)att;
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
