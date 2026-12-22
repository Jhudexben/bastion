// Bastion chess engine - board state
#pragma once
#include "bitboard.h"
#include "nnue.h"
#include "smallnn.h"
#include "threatnet.h"

// Rule variants. The moves are those of chess; only the way a game is won differs.
enum { VAR_CHESS = 0, VAR_KOTH = 1, VAR_3CHECK = 2 };
extern int Variant;
extern bool Chess960;   // Chess960 notation for castling (UCI_Chess960)
constexpr int WK_CASTLE = 1, WQ_CASTLE = 2, BK_CASTLE = 4, BQ_CASTLE = 8;
extern const char* START_FEN;

// The board itself. Kept separate so that it can be copied without the network totals.
struct Board {
    U64 pieces[6];
    U64 colors[2];
    uint8_t board[64];
    int stm, castling, epSq, halfmove, fullmove;
    U64 key;
    U64 pawnKey = 0;
    U64 nonPawnKey[2] = {0, 0};
    uint8_t checks[2];   // three-check only: checks given so far by White and by Black
};

struct Position : Board {
    // Network totals for this position. They are either up to date (accOk), or described as
    // "the parent's totals plus these few piece changes" and worked out only when an
    // evaluation is actually needed. Most positions the search creates are never evaluated.
    struct Change { uint8_t piece, sq, add; };
    struct LazyTag {};
    mutable NN::Accumulator acc;
    mutable SmallNN::Accumulator smallAcc;
    mutable ThreatNet::ThreatAcc tacc;
    mutable int nThreats = 0;
    mutable uint16_t thrDeltaKey = 0;   // fingerprint of the threat rows added/removed by the last move
    mutable uint8_t thrDeltaCnt = 0;    // clamped add+sub threat count from the last move
    mutable bool thrDeltaOk = false;
    mutable bool accOk = true;
    mutable bool smallOk = true;
    const Position* accParent = nullptr;
    int nChanges = 0;
    Change changes[4];

    Position() = default;
    // Ordinary copy: a complete, independent position.
    Position(const Position& o) : Board(o), accOk(true), smallOk(true) {
        if (NN::loaded) {
            o.ensureAcc();
            acc = o.acc;
            if (ThreatNet::loaded) { ThreatNet::copy(tacc, o.tacc); nThreats = o.nThreats; }
        }
        if (SmallNN::loaded) {
            o.ensureSmallAcc();
            smallAcc = o.smallAcc;
        }
        thrDeltaKey = o.thrDeltaKey; thrDeltaCnt = o.thrDeltaCnt; thrDeltaOk = o.thrDeltaOk;
    }
    Position& operator=(const Position& o) {
        if (this != &o) {
            if (NN::loaded) {
                o.ensureAcc();
                acc = o.acc;
                if (ThreatNet::loaded) { ThreatNet::copy(tacc, o.tacc); nThreats = o.nThreats; }
            }
            if (SmallNN::loaded) {
                o.ensureSmallAcc();
                smallAcc = o.smallAcc;
            }
            Board::operator=(o);
            thrDeltaKey = o.thrDeltaKey; thrDeltaCnt = o.thrDeltaCnt; thrDeltaOk = o.thrDeltaOk;
            accOk = true; smallOk = true; accParent = nullptr; nChanges = 0;
        }
        return *this;
    }
    // Search copy: the parent must outlive this position (it does: the child is a local
    // variable of the function that received the parent by reference).
    Position(const Position& parent, LazyTag)
        : Board(parent), accOk(!NN::loaded), smallOk(!SmallNN::loaded), accParent(&parent) {}
    void ensureAcc() const;
    void ensureSmallAcc() const;
#ifdef ACC_CHECK
    void checkKeys() const;
#endif

    U64 occ() const { return colors[WHITE] | colors[BLACK]; }
    U64 bb(int c, int pt) const { return colors[c] & pieces[pt]; }
    int kingSq(int c) const { return lsb(bb(c, KING)); }
    bool attacked(int sq, int by) const;
    bool inCheck() const { return attacked(kingSq(stm), stm ^ 1); }
    bool hasNonPawn(int c) const { return colors[c] & ~(pieces[PAWN] | pieces[KING]); }
    bool insufficientMaterial() const;
    // True if the side that has just moved has already won under the variant's rule.
    bool variantLost() const {
        if (Variant == VAR_KOTH) return (bb(stm ^ 1, KING) & 0x0000001818000000ULL) != 0;   // king on d4, e4, d5 or e5
        if (Variant == VAR_3CHECK) return checks[stm ^ 1] >= 3;
        return false;
    }

    void put(int piece, int sq);
    void remove(int sq);
    void setFen(const std::string& fen);
    std::string fen() const;

    // Plays the move. Returns false if it leaves the mover in check
    // (the position is then invalid; callers always work on a copy).
    bool makeMove(Move m);
    void makeNull();
};

void initZobrist();
void genMoves(const Position& pos, MoveList& ml, bool capturesOnly);
Move parseMove(const Position& pos, const std::string& s);
U64 perft(const Position& pos, int depth);

// Static exchange evaluation: true if the exchange sequence started by m
// wins at least 'threshold' centipawns for the side to move.
bool see(const Position& pos, Move m, int threshold);
