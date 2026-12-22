// Bastion chess engine - position, make move, move generation, perft
#include "position.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <sstream>

const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static U64 ZPiece[12][64], ZCastle[16], ZEp[8], ZSide;
static int CastleMask[64];

// Chess960 support. The castling rooks and kings may start on any file; the squares are the
// same for a whole game, so they are kept here and set when a position is loaded.
int Variant = VAR_CHESS;
static U64 ZCheck[2][4];
bool Chess960 = false;                       // true: castling is written as "king takes rook"
static int CRook[4] = {7, 0, 63, 56};        // rook start squares: white king side, white queen side, black king side, black queen side
static int CKing[2] = {4, 60};               // king start squares

static void setCastleMasks() {
    for (int i = 0; i < 64; i++) CastleMask[i] = 15;
    CastleMask[CRook[0]] &= ~WK_CASTLE; CastleMask[CRook[1]] &= ~WQ_CASTLE;
    CastleMask[CRook[2]] &= ~BK_CASTLE; CastleMask[CRook[3]] &= ~BQ_CASTLE;
    CastleMask[CKing[0]] &= ~(WK_CASTLE | WQ_CASTLE);
    CastleMask[CKing[1]] &= ~(BK_CASTLE | BQ_CASTLE);
}
static inline U64 rankSpan(int a, int b) {   // squares from a to b inclusive (same rank)
    if (a > b) std::swap(a, b);
    return ((bit(b) << 1) - 1) & ~(bit(a) - 1);
}

void initZobrist() {
    U64 s = 0x2545F4914F6CDD1DULL;
    auto next = [&]() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; };
    for (auto& p : ZPiece) for (auto& k : p) k = next();
    for (auto& k : ZCastle) k = next();
    for (auto& k : ZEp) k = next();
    ZSide = next();
    for (auto& c : ZCheck) for (auto& k : c) k = next();   // last, so the standard keys stay as they were
    setCastleMasks();
}

std::string moveToStr(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s;
    int f = moveFrom(m), t = moveTo(m);
    if (Chess960 && (moveFlag(m) == KING_CASTLE || moveFlag(m) == QUEEN_CASTLE))
        t = CRook[(rankOf(f) == 0 ? 0 : 2) + (moveFlag(m) == QUEEN_CASTLE ? 1 : 0)];   // king takes rook
    s += char('a' + fileOf(f)); s += char('1' + rankOf(f));
    s += char('a' + fileOf(t)); s += char('1' + rankOf(t));
    if (isPromo(m)) s += "nbrq"[moveFlag(m) & 3];
    return s;
}

void Position::put(int piece, int sq) {
    thrDeltaOk = false;
    board[sq] = uint8_t(piece);
    pieces[pieceType(piece)] |= bit(sq);
    colors[pieceColor(piece)] |= bit(sq);
    key ^= ZPiece[piece][sq];
    if (pieceType(piece) == PAWN) pawnKey ^= ZPiece[piece][sq];
    else nonPawnKey[pieceColor(piece)] ^= ZPiece[piece][sq];
    if (NN::loaded || SmallNN::loaded) {
        if (!accParent || (NN::loaded && accOk) || (SmallNN::loaded && smallOk)) {
            accOk = !NN::loaded; smallOk = !SmallNN::loaded; accParent = nullptr; nChanges = 0;
        } else {
            changes[nChanges++] = {uint8_t(piece), uint8_t(sq), 1};
        }
    }
}

void Position::remove(int sq) {
    thrDeltaOk = false;
    int piece = board[sq];
    board[sq] = NO_PIECE;
    pieces[pieceType(piece)] &= ~bit(sq);
    colors[pieceColor(piece)] &= ~bit(sq);
    key ^= ZPiece[piece][sq];
    if (pieceType(piece) == PAWN) pawnKey ^= ZPiece[piece][sq];
    else nonPawnKey[pieceColor(piece)] ^= ZPiece[piece][sq];
    if (NN::loaded || SmallNN::loaded) {
        if (!accParent || (NN::loaded && accOk) || (SmallNN::loaded && smallOk)) {
            accOk = !NN::loaded; smallOk = !SmallNN::loaded; accParent = nullptr; nChanges = 0;
        } else {
            changes[nChanges++] = {uint8_t(piece), uint8_t(sq), 0};
        }
    }
}

#ifdef ACC_CHECK
void Position::checkKeys() const {
    U64 pk = 0, npk[2] = {0, 0};
    for (int sq = 0; sq < 64; sq++) {
        int p = board[sq];
        if (p == NO_PIECE) continue;
        if (pieceType(p) == PAWN) pk ^= ZPiece[p][sq];
        else npk[pieceColor(p)] ^= ZPiece[p][sq];
    }
    if (pk != pawnKey || npk[0] != nonPawnKey[0] || npk[1] != nonPawnKey[1]) {
        std::fprintf(stderr, "KEY_CHECK mismatch at %s\n", fen().c_str());
        std::abort();
    }
}
#endif

static inline uint16_t threatDeltaFingerprint(const Threats::ThreatDelta& d) {
    auto mix = [](uint32_t x) {
        x = (x + 1u) * 2654435761u;
        x ^= x >> 15;
        return (x * 2246822519u) ^ (x >> 13);
    };
    uint32_t add = 0, sub = 0;
    for (int i = 0; i < d.nAdd; i++) add += mix(d.addW[i]) ^ (mix(d.addB[i]) * 3u);
    for (int i = 0; i < d.nSub; i++) sub += mix(d.subW[i]) ^ (mix(d.subB[i]) * 3u);
    uint32_t h = add * 3266489917u ^ sub * 668265263u;
    h ^= h >> 16;
    h *= 2246822519u;
    h ^= h >> 13;
    return uint16_t(h);
}

void Position::ensureAcc() const {
    if (accOk) return;
    const int kw = bb(WHITE, KING) ? kingSq(WHITE) : 4, kb = bb(BLACK, KING) ? kingSq(BLACK) : 60;
    if (!accParent) {                       // no parent to update from: build both views
        NN::refresh(acc, 0, board, kw);
        NN::refresh(acc, 1, board, kb);
        if (ThreatNet::loaded) ThreatNet::refresh(tacc, board, pieces, colors, nThreats);
        thrDeltaOk = false;
        accOk = true;
        return;
    }
    accParent->ensureAcc();
    const int pkw = accParent->bb(WHITE, KING) ? accParent->kingSq(WHITE) : 4;
    const int pkb = accParent->bb(BLACK, KING) ? accParent->kingSq(BLACK) : 60;
    // A move adds at most two pieces and removes at most two (castling: two of each).
    int adds[2] = {-1, -1}, subs[2] = {-1, -1}, na = 0, ns = 0;
    for (int i = 0; i < nChanges; i++) {
        int code = changes[i].piece * 64 + changes[i].sq;
        if (changes[i].add) adds[na++] = code; else subs[ns++] = code;
    }
    // A view whose own king changed bucket (or side of the board) is rebuilt; the other is updated.
    for (int v = 0; v < 2; v++) {
        int k = v == 0 ? kw : kb, pk = v == 0 ? pkw : pkb;
        if (NN::viewKey(v, k) != NN::viewKey(v, pk)) NN::refresh(acc, v, board, k);
        else NN::apply(acc, accParent->acc, v, k, adds, subs);
    }
    if (ThreatNet::loaded) {
        thrDeltaOk = false;
        if (nChanges == 0) {
            ThreatNet::copy(tacc, accParent->tacc);
            nThreats = accParent->nThreats;
        } else if (accParent->nThreats >= ThreatNet::cap) {
            ThreatNet::refresh(tacc, board, pieces, colors, nThreats);
        } else {
            U64 touchedSq = 0;
            for (int i = 0; i < nChanges; i++) touchedSq |= bit(changes[i].sq);
            const U64 dirtyOcc = accParent->occ() ^ occ();
            Threats::ThreatDelta d;
            Threats::diff(accParent->board, accParent->pieces, accParent->colors,
                          board, pieces, colors, touchedSq, dirtyOcc, ThreatNet::mask, d);
            const int nextN = accParent->nThreats - d.nSub + d.nAdd;
            if (d.overflow || nextN >= ThreatNet::cap) {
                ThreatNet::refresh(tacc, board, pieces, colors, nThreats);
            } else {
                ThreatNet::applyDelta(tacc, accParent->tacc, d);
                nThreats = nextN;
                thrDeltaKey = threatDeltaFingerprint(d);
                thrDeltaCnt = uint8_t(std::min(255, d.nAdd + d.nSub));
                thrDeltaOk = true;
            }
        }
    }
    accOk = true;
#ifdef ACC_CHECK
    // Debug build only: the updated totals must equal totals built from scratch.
    NN::Accumulator fresh;
    NN::refresh(fresh, 0, board, kw); NN::refresh(fresh, 1, board, kb);
    if (std::memcmp(fresh.v[0], acc.v[0], sizeof(int16_t) * NN::hidden)
        || std::memcmp(fresh.v[1], acc.v[1], sizeof(int16_t) * NN::hidden)) {
        std::fprintf(stderr, "ACC_CHECK mismatch at %s\n", fen().c_str());
        std::abort();
    }
    if (ThreatNet::loaded) ThreatNet::verify(const_cast<Position&>(*this));
    if (SmallNN::loaded) ensureSmallAcc();
    checkKeys();
#endif
}

void Position::ensureSmallAcc() const {
    if (smallOk) return;
    const int kw = bb(WHITE, KING) ? kingSq(WHITE) : 4, kb = bb(BLACK, KING) ? kingSq(BLACK) : 60;
    if (!accParent) {
        SmallNN::refresh(smallAcc, 0, board, kw);
        SmallNN::refresh(smallAcc, 1, board, kb);
        smallOk = true;
        return;
    }
    accParent->ensureSmallAcc();
    const int pkw = accParent->bb(WHITE, KING) ? accParent->kingSq(WHITE) : 4;
    const int pkb = accParent->bb(BLACK, KING) ? accParent->kingSq(BLACK) : 60;
    int adds[2] = {-1, -1}, subs[2] = {-1, -1}, na = 0, ns = 0;
    for (int i = 0; i < nChanges; i++) {
        int code = changes[i].piece * 64 + changes[i].sq;
        if (changes[i].add) adds[na++] = code; else subs[ns++] = code;
    }
    for (int v = 0; v < 2; v++) {
        int k = v == 0 ? kw : kb, pk = v == 0 ? pkw : pkb;
        if (SmallNN::viewKey(v, k) != SmallNN::viewKey(v, pk)) SmallNN::refresh(smallAcc, v, board, k);
        else SmallNN::apply(smallAcc, accParent->smallAcc, v, k, adds, subs);
    }
    smallOk = true;
#ifdef ACC_CHECK
    SmallNN::Accumulator freshS;
    SmallNN::refresh(freshS, 0, board, kw);
    SmallNN::refresh(freshS, 1, board, kb);
    if (std::memcmp(freshS.v[0], smallAcc.v[0], sizeof(int16_t) * SmallNN::hidden)
        || std::memcmp(freshS.v[1], smallAcc.v[1], sizeof(int16_t) * SmallNN::hidden)) {
        std::fprintf(stderr, "SMALL ACC_CHECK mismatch at %s\n", fen().c_str());
        std::abort();
    }
    checkKeys();
#endif
}

bool Position::attacked(int sq, int by) const {
    U64 o = occ();
    if (PawnAttacks[by ^ 1][sq] & bb(by, PAWN)) return true;
    if (KnightAttacks[sq] & bb(by, KNIGHT)) return true;
    if (KingAttacks[sq] & bb(by, KING)) return true;
    if (bishopAttacks(sq, o) & colors[by] & (pieces[BISHOP] | pieces[QUEEN])) return true;
    if (rookAttacks(sq, o) & colors[by] & (pieces[ROOK] | pieces[QUEEN])) return true;
    return false;
}

bool Position::insufficientMaterial() const {
    if (pieces[PAWN] | pieces[ROOK] | pieces[QUEEN]) return false;
    return popcount(pieces[KNIGHT] | pieces[BISHOP]) <= 1;
}

void Position::setFen(const std::string& fen) {
    for (auto& p : pieces) p = 0;
    colors[0] = colors[1] = 0;
    for (auto& b : board) b = NO_PIECE;
    key = 0;
    pawnKey = 0;
    nonPawnKey[0] = nonPawnKey[1] = 0;
    accOk = !NN::loaded;
    smallOk = !SmallNN::loaded;
    thrDeltaOk = false;
    accParent = nullptr;
    nChanges = 0;
    std::istringstream ss(fen);
    std::string brd, side, cast, ep;
    halfmove = 0; fullmove = 1;
    checks[0] = checks[1] = 0;
    ss >> brd >> side >> cast >> ep;
    std::string rest;
    if (ss >> rest) {
        // Three-check positions carry "3+3" here: the checks White and Black still need.
        size_t plus = rest.find('+');
        if (plus != std::string::npos && plus > 0) {
            checks[WHITE] = uint8_t(std::clamp(3 - std::atoi(rest.substr(0, plus).c_str()), 0, 3));
            checks[BLACK] = uint8_t(std::clamp(3 - std::atoi(rest.substr(plus + 1).c_str()), 0, 3));
            ss >> halfmove >> fullmove;
        } else {
            halfmove = std::atoi(rest.c_str());
            ss >> fullmove;
        }
    }
    int f = 0, r = 7;
    for (char c : brd) {
        if (c == '/') { f = 0; r--; }
        else if (c >= '1' && c <= '8') f += c - '0';
        else {
            const std::string pcs = "PNBRQKpnbrqk";
            size_t idx = pcs.find(c);
            if (idx != std::string::npos && f < 8 && r >= 0) put(int(idx), makeSq(f, r));
            f++;
        }
    }
    stm = side == "b" ? BLACK : WHITE;
    // Castling rights. Accepts KQkq (the outermost rook on that side of the king) and
    // file letters such as HAha (Chess960 positions), and records where those pieces stand.
    castling = 0;
    for (char c : cast) {
        if (c == '-') continue;
        int col = (c >= 'a' && c <= 'z') ? BLACK : WHITE;
        char u = char(c >= 'a' ? c - 32 : c);
        U64 kings = bb(col, KING) & (col == WHITE ? 0xFFULL : 0xFFULL << 56);
        if (!kings) continue;
        int ks = lsb(kings), base = col == WHITE ? 0 : 56, kf = fileOf(ks), rf = -1;
        U64 rooks = bb(col, ROOK);
        if (u == 'K') { for (int x = 7; x > kf; x--) if (rooks & bit(base + x)) { rf = x; break; } }
        else if (u == 'Q') { for (int x = 0; x < kf; x++) if (rooks & bit(base + x)) { rf = x; break; } }
        else if (u >= 'A' && u <= 'H' && (rooks & bit(base + (u - 'A')))) rf = u - 'A';
        if (rf < 0 || rf == kf) continue;
        int idx = (col == WHITE ? 0 : 2) + (rf < kf ? 1 : 0);
        CRook[idx] = base + rf;
        CKing[col] = ks;
        castling |= 1 << idx;
    }
    setCastleMasks();
    epSq = NO_SQ;
    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h') {
        int s = makeSq(ep[0] - 'a', ep[1] - '1');
        if (PawnAttacks[stm ^ 1][s] & bb(stm, PAWN)) epSq = s;
    }
    key ^= ZCastle[castling];
    if (epSq != NO_SQ) key ^= ZEp[fileOf(epSq)];
    if (stm == BLACK) key ^= ZSide;
    if (Variant == VAR_3CHECK) key ^= ZCheck[0][checks[0]] ^ ZCheck[1][checks[1]];
}

std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int p = board[makeSq(f, r)];
            if (p == NO_PIECE) { empty++; continue; }
            if (empty) { s += char('0' + empty); empty = 0; }
            s += "PNBRQKpnbrqk"[p];
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += stm == WHITE ? " w " : " b ";
    std::string c;
    if (Chess960) {
        for (int i = 0; i < 4; i++)
            if (castling & (1 << i)) c += char((i < 2 ? 'A' : 'a') + fileOf(CRook[i]));
    } else {
        if (castling & WK_CASTLE) c += 'K';
        if (castling & WQ_CASTLE) c += 'Q';
        if (castling & BK_CASTLE) c += 'k';
        if (castling & BQ_CASTLE) c += 'q';
    }
    s += c.empty() ? "-" : c;
    s += ' ';
    if (epSq == NO_SQ) s += '-';
    else { s += char('a' + fileOf(epSq)); s += char('1' + rankOf(epSq)); }
    s += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
    return s;
}

bool Position::makeMove(Move m) {
    int f = moveFrom(m), t = moveTo(m), fl = moveFlag(m);
    int pc = board[f], pt = pieceType(pc);
    int us = stm, them = us ^ 1;

    if (epSq != NO_SQ) key ^= ZEp[fileOf(epSq)];
    epSq = NO_SQ;
    key ^= ZCastle[castling];
    halfmove++;

    if (fl == KING_CASTLE || fl == QUEEN_CASTLE) {
        // The king goes to the g or c file and the rook to the f or d file, wherever they
        // started. Both are lifted first because their squares can overlap in Chess960.
        int rs = CRook[(us == WHITE ? 0 : 2) + (fl == QUEEN_CASTLE ? 1 : 0)];
        int rd = (us == WHITE ? 0 : 56) + (fl == KING_CASTLE ? 5 : 3);
        int rk = board[rs];
        remove(f); remove(rs);
        put(pc, t); put(rk, rd);
    } else {
        if (fl == EP_CAPTURE) { remove(t + (us == WHITE ? -8 : 8)); halfmove = 0; }
        else if (fl & CAPTURE) { remove(t); halfmove = 0; }

        remove(f);
        if (fl & PROMO) put(makePiece(us, KNIGHT + (fl & 3)), t);
        else put(pc, t);
    }

    if (pt == PAWN) {
        halfmove = 0;
        if (fl == DOUBLE_PUSH) {
            int s = (f + t) / 2;
            if (PawnAttacks[us][s] & bb(them, PAWN)) { epSq = s; key ^= ZEp[fileOf(s)]; }
        }
    }

    castling &= CastleMask[f] & CastleMask[t];
    key ^= ZCastle[castling];
    stm = them;
    key ^= ZSide;
    if (us == BLACK) fullmove++;
    if (attacked(kingSq(us), them)) return false;
    if (Variant == VAR_3CHECK && checks[us] < 3 && attacked(kingSq(them), us)) {
        key ^= ZCheck[us][checks[us]];
        checks[us]++;
        key ^= ZCheck[us][checks[us]];
    }
    return true;
}

void Position::makeNull() {
    thrDeltaOk = false;
    if (epSq != NO_SQ) key ^= ZEp[fileOf(epSq)];
    epSq = NO_SQ;
    stm ^= 1;
    key ^= ZSide;
    halfmove++;
}

static void addPromos(MoveList& ml, int from, int to, bool capture, bool queenOnly) {
    int base = capture ? PROMO_CAPTURE : PROMO;
    ml.add(makeMove(from, to, base + 3));
    if (queenOnly) return;
    ml.add(makeMove(from, to, base + 2));
    ml.add(makeMove(from, to, base + 1));
    ml.add(makeMove(from, to, base));
}

void genMoves(const Position& pos, MoveList& ml, bool capturesOnly) {
    int us = pos.stm, them = us ^ 1;
    U64 occ = pos.occ(), empty = ~occ, enemy = pos.colors[them];
    U64 pawns = pos.bb(us, PAWN);
    int up = us == WHITE ? 8 : -8;
    U64 promoRank = us == WHITE ? RANK_8 : RANK_1;

    // Pawn pushes
    U64 push1 = (us == WHITE ? pawns << 8 : pawns >> 8) & empty;
    U64 b = push1 & promoRank;
    while (b) { int t = popLsb(b); addPromos(ml, t - up, t, false, capturesOnly); }
    if (!capturesOnly) {
        b = push1 & ~promoRank;
        while (b) { int t = popLsb(b); ml.add(makeMove(t - up, t, QUIET)); }
        U64 push2 = us == WHITE ? ((push1 & RANK_3) << 8) & empty : ((push1 & RANK_6) >> 8) & empty;
        while (push2) { int t = popLsb(push2); ml.add(makeMove(t - 2 * up, t, DOUBLE_PUSH)); }
    }
    // Pawn captures
    U64 p = pawns;
    while (p) {
        int f = popLsb(p);
        U64 att = PawnAttacks[us][f] & enemy;
        while (att) {
            int t = popLsb(att);
            if (bit(t) & promoRank) addPromos(ml, f, t, true, false);
            else ml.add(makeMove(f, t, CAPTURE));
        }
    }
    if (pos.epSq != NO_SQ) {
        U64 att = PawnAttacks[them][pos.epSq] & pawns;
        while (att) { int f = popLsb(att); ml.add(makeMove(f, pos.epSq, EP_CAPTURE)); }
    }
    // Pieces
    U64 targets = capturesOnly ? enemy : ~pos.colors[us];
    for (int pt = KNIGHT; pt <= KING; pt++) {
        U64 pcs = pos.bb(us, pt);
        while (pcs) {
            int f = popLsb(pcs);
            U64 att = pieceAttacks(pt, f, occ) & targets;
            while (att) {
                int t = popLsb(att);
                ml.add(makeMove(f, t, (bit(t) & enemy) ? CAPTURE : QUIET));
            }
        }
    }
    // Castling (general form, which also covers Chess960). Every square the king and the rook
    // pass over or land on must be empty apart from those two pieces, and the king may not
    // start on, cross or land on an attacked square. A check uncovered by the rook leaving
    // its square is caught by makeMove, which tests the final position.
    if (!capturesOnly) {
        for (int side = 0; side < 2; side++) {
            int idx = (us == WHITE ? 0 : 2) + side;
            if (!(pos.castling & (1 << idx))) continue;
            int base = us == WHITE ? 0 : 56;
            int ks = CKing[us], rs = CRook[idx];
            int kd = base + (side == 0 ? 6 : 2), rd = base + (side == 0 ? 5 : 3);
            if (pos.board[ks] != makePiece(us, KING) || pos.board[rs] != makePiece(us, ROOK)) continue;
            U64 need = rankSpan(ks, kd) | rankSpan(rs, rd);
            if ((occ ^ bit(ks) ^ bit(rs)) & need) continue;
            bool safe = true;
            for (U64 path = rankSpan(ks, kd); path && safe; path &= path - 1)
                if (pos.attacked(lsb(path), them)) safe = false;
            if (safe) ml.add(makeMove(ks, kd, side == 0 ? KING_CASTLE : QUEEN_CASTLE));
        }
    }
}

Move parseMove(const Position& pos, const std::string& s) {
    MoveList ml;
    genMoves(pos, ml, false);
    for (int i = 0; i < ml.n; i++) {
        if (moveToStr(ml.moves[i]) == s) {
            Position c = pos;
            if (c.makeMove(ml.moves[i])) return ml.moves[i];
        }
    }
    return MOVE_NONE;
}

U64 perft(const Position& pos, int depth) {
    MoveList ml;
    genMoves(pos, ml, false);
    U64 nodes = 0;
    for (int i = 0; i < ml.n; i++) {
        Position c = pos;
        if (!c.makeMove(ml.moves[i])) continue;
#ifdef ACC_CHECK
        c.checkKeys();
#endif
        nodes += depth <= 1 ? 1 : perft(c, depth - 1);
    }
    return nodes;
}

static const int SeeValue[7] = {100, 320, 330, 500, 900, 20000, 0};

bool see(const Position& p, Move m, int threshold) {
    int fl = moveFlag(m);
    if (fl == KING_CASTLE || fl == QUEEN_CASTLE || fl == EP_CAPTURE || isPromo(m))
        return threshold <= 0;
    int from = moveFrom(m), to = moveTo(m);
    int swap = (p.board[to] == NO_PIECE ? 0 : SeeValue[pieceType(p.board[to])]) - threshold;
    if (swap < 0) return false;
    swap = SeeValue[pieceType(p.board[from])] - swap;
    if (swap <= 0) return true;

    U64 occ = (p.occ() ^ bit(from)) | bit(to);
    U64 diag = p.pieces[BISHOP] | p.pieces[QUEEN], orth = p.pieces[ROOK] | p.pieces[QUEEN];
    U64 attackers = (PawnAttacks[BLACK][to] & p.bb(WHITE, PAWN))
                  | (PawnAttacks[WHITE][to] & p.bb(BLACK, PAWN))
                  | (KnightAttacks[to] & p.pieces[KNIGHT])
                  | (KingAttacks[to] & p.pieces[KING])
                  | (bishopAttacks(to, occ) & diag)
                  | (rookAttacks(to, occ) & orth);
    int stm = p.stm;
    int res = 1;
    while (true) {
        stm ^= 1;
        attackers &= occ;
        U64 mine = attackers & p.colors[stm];
        if (!mine) break;
        res ^= 1;
        U64 b;
        if ((b = mine & p.pieces[PAWN])) {
            if ((swap = SeeValue[PAWN] - swap) < res) break;
            occ ^= b & -b;
            attackers |= bishopAttacks(to, occ) & diag;
        } else if ((b = mine & p.pieces[KNIGHT])) {
            if ((swap = SeeValue[KNIGHT] - swap) < res) break;
            occ ^= b & -b;
        } else if ((b = mine & p.pieces[BISHOP])) {
            if ((swap = SeeValue[BISHOP] - swap) < res) break;
            occ ^= b & -b;
            attackers |= bishopAttacks(to, occ) & diag;
        } else if ((b = mine & p.pieces[ROOK])) {
            if ((swap = SeeValue[ROOK] - swap) < res) break;
            occ ^= b & -b;
            attackers |= rookAttacks(to, occ) & orth;
        } else if ((b = mine & p.pieces[QUEEN])) {
            if ((swap = SeeValue[QUEEN] - swap) < res) break;
            occ ^= b & -b;
            attackers |= (bishopAttacks(to, occ) & diag) | (rookAttacks(to, occ) & orth);
        } else {
            // King: can only capture if the opponent has no attackers left
            return (attackers & ~p.colors[stm]) ? res ^ 1 : res;
        }
    }
    return res;
}
