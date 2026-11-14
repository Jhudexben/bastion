// Bastion chess engine - position, make move, move generation, perft
#include "position.h"
#include <sstream>

const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static U64 ZPiece[12][64], ZCastle[16], ZEp[8], ZSide;
static int CastleMask[64];

void initZobrist() {
    U64 s = 0x2545F4914F6CDD1DULL;
    auto next = [&]() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; };
    for (auto& p : ZPiece) for (auto& k : p) k = next();
    for (auto& k : ZCastle) k = next();
    for (auto& k : ZEp) k = next();
    ZSide = next();
    for (int i = 0; i < 64; i++) CastleMask[i] = 15;
    CastleMask[0] &= ~WQ_CASTLE;  CastleMask[7] &= ~WK_CASTLE;
    CastleMask[4] &= ~(WK_CASTLE | WQ_CASTLE);
    CastleMask[56] &= ~BQ_CASTLE; CastleMask[63] &= ~BK_CASTLE;
    CastleMask[60] &= ~(BK_CASTLE | BQ_CASTLE);
}

std::string moveToStr(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s;
    int f = moveFrom(m), t = moveTo(m);
    s += char('a' + fileOf(f)); s += char('1' + rankOf(f));
    s += char('a' + fileOf(t)); s += char('1' + rankOf(t));
    if (isPromo(m)) s += "nbrq"[moveFlag(m) & 3];
    return s;
}

void Position::put(int piece, int sq) {
    board[sq] = uint8_t(piece);
    pieces[pieceType(piece)] |= bit(sq);
    colors[pieceColor(piece)] |= bit(sq);
    key ^= ZPiece[piece][sq];
    if (NN::loaded) {
        if (accOk) NN::add(acc, piece, sq);
        else changes[nChanges++] = {uint8_t(piece), uint8_t(sq), 1};
    }
}

void Position::remove(int sq) {
    int piece = board[sq];
    board[sq] = NO_PIECE;
    pieces[pieceType(piece)] &= ~bit(sq);
    colors[pieceColor(piece)] &= ~bit(sq);
    key ^= ZPiece[piece][sq];
    if (NN::loaded) {
        if (accOk) NN::sub(acc, piece, sq);
        else changes[nChanges++] = {uint8_t(piece), uint8_t(sq), 0};
    }
}

void Position::ensureAcc() const {
    if (accOk) return;
    accParent->ensureAcc();
    // A move adds at most two pieces and removes at most two (castling: two of each).
    int adds[2] = {-1, -1}, subs[2] = {-1, -1}, na = 0, ns = 0;
    for (int i = 0; i < nChanges; i++) {
        int code = changes[i].piece * 64 + changes[i].sq;
        if (changes[i].add) adds[na++] = code; else subs[ns++] = code;
    }
    NN::apply(acc, accParent->acc, adds, subs);
    accOk = true;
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
    accOk = true; accParent = nullptr; nChanges = 0;
    if (NN::loaded) NN::reset(acc);
    std::istringstream ss(fen);
    std::string brd, side, cast, ep;
    halfmove = 0; fullmove = 1;
    ss >> brd >> side >> cast >> ep >> halfmove >> fullmove;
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
    castling = 0;
    for (char c : cast) {
        if (c == 'K') castling |= WK_CASTLE;
        if (c == 'Q') castling |= WQ_CASTLE;
        if (c == 'k') castling |= BK_CASTLE;
        if (c == 'q') castling |= BQ_CASTLE;
    }
    epSq = NO_SQ;
    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h') {
        int s = makeSq(ep[0] - 'a', ep[1] - '1');
        if (PawnAttacks[stm ^ 1][s] & bb(stm, PAWN)) epSq = s;
    }
    key ^= ZCastle[castling];
    if (epSq != NO_SQ) key ^= ZEp[fileOf(epSq)];
    if (stm == BLACK) key ^= ZSide;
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
    if (castling & WK_CASTLE) c += 'K';
    if (castling & WQ_CASTLE) c += 'Q';
    if (castling & BK_CASTLE) c += 'k';
    if (castling & BQ_CASTLE) c += 'q';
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

    if (fl == EP_CAPTURE) { remove(t + (us == WHITE ? -8 : 8)); halfmove = 0; }
    else if (fl & CAPTURE) { remove(t); halfmove = 0; }

    remove(f);
    if (fl & PROMO) put(makePiece(us, KNIGHT + (fl & 3)), t);
    else put(pc, t);

    if (pt == PAWN) {
        halfmove = 0;
        if (fl == DOUBLE_PUSH) {
            int s = (f + t) / 2;
            if (PawnAttacks[us][s] & bb(them, PAWN)) { epSq = s; key ^= ZEp[fileOf(s)]; }
        }
    }
    if (fl == KING_CASTLE) { int rk = board[t + 1]; remove(t + 1); put(rk, t - 1); }
    else if (fl == QUEEN_CASTLE) { int rk = board[t - 2]; remove(t - 2); put(rk, t + 1); }

    castling &= CastleMask[f] & CastleMask[t];
    key ^= ZCastle[castling];
    stm = them;
    key ^= ZSide;
    if (us == BLACK) fullmove++;
    return !attacked(kingSq(us), them);
}

void Position::makeNull() {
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
    // Castling
    if (!capturesOnly) {
        if (us == WHITE) {
            if ((pos.castling & WK_CASTLE) && !(occ & 0x60ULL) &&
                !pos.attacked(4, them) && !pos.attacked(5, them) && !pos.attacked(6, them))
                ml.add(makeMove(4, 6, KING_CASTLE));
            if ((pos.castling & WQ_CASTLE) && !(occ & 0x0EULL) &&
                !pos.attacked(4, them) && !pos.attacked(3, them) && !pos.attacked(2, them))
                ml.add(makeMove(4, 2, QUEEN_CASTLE));
        } else {
            if ((pos.castling & BK_CASTLE) && !(occ & (0x60ULL << 56)) &&
                !pos.attacked(60, them) && !pos.attacked(61, them) && !pos.attacked(62, them))
                ml.add(makeMove(60, 62, KING_CASTLE));
            if ((pos.castling & BQ_CASTLE) && !(occ & (0x0EULL << 56)) &&
                !pos.attacked(60, them) && !pos.attacked(59, them) && !pos.attacked(58, them))
                ml.add(makeMove(60, 58, QUEEN_CASTLE));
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
