// Bastion chess engine - board state
#pragma once
#include "bitboard.h"
#include "nnue.h"

constexpr int WK_CASTLE = 1, WQ_CASTLE = 2, BK_CASTLE = 4, BQ_CASTLE = 8;
extern const char* START_FEN;

struct Position {
    U64 pieces[6];
    U64 colors[2];
    uint8_t board[64];
    int stm, castling, epSq, halfmove, fullmove;
    U64 key;
    NN::Accumulator acc;   // network inputs, kept in step with the board

    U64 occ() const { return colors[WHITE] | colors[BLACK]; }
    U64 bb(int c, int pt) const { return colors[c] & pieces[pt]; }
    int kingSq(int c) const { return lsb(bb(c, KING)); }
    bool attacked(int sq, int by) const;
    bool inCheck() const { return attacked(kingSq(stm), stm ^ 1); }
    bool hasNonPawn(int c) const { return colors[c] & ~(pieces[PAWN] | pieces[KING]); }
    bool insufficientMaterial() const;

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
