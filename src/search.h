// Bastion chess engine - search
#pragma once
#include "position.h"
#include <atomic>
#include <chrono>
#include <vector>

struct TTEntry {
    U64 key;
    int16_t score;
    Move move;
    int8_t depth;
    uint8_t flag;   // 0 none, 1 exact, 2 lower bound, 3 upper bound
};

struct Limits {
    int depth = MAX_PLY - 1;
    long long softMs = -1, hardMs = -1;
    bool dynamic = false;   // softMs may be stretched or cut according to how settled the best move is
    U64 nodes = 0;
};

class Searcher {
public:
    explicit Searcher(int hashMb = 64);
    void setHash(int mb);
    void clear();
    // Searches the position and returns the best move. Prints UCI info lines
    // unless quiet is set.
    Move think(const Position& root, const Limits& lim, bool quiet = false);
    // Quiescence score of a position (captures resolved), for data filtering.
    int quiesce(const Position& pos);

    std::atomic<bool> stop{false};
    std::vector<U64> gameKeys;   // keys of all positions played so far, including the root
    U64 nodes = 0;
    int lastScore = 0, lastDepth = 0;   // result of the last completed iteration
    std::vector<Move> rootSkip;         // root moves to leave out (used to find alternatives)

private:
    int search(const Position& pos, int alpha, int beta, int depth, int ply, bool nullOk);
    int qsearch(const Position& pos, int alpha, int beta, int ply);
    bool isRepetition(const Position& pos, int ply) const;
    void scoreMoves(const Position& pos, MoveList& ml, Move ttMove, int ply) const;
    bool timeUp();
    long long elapsed() const;
    std::string pvString(Position pos, int maxLen) const;

    std::vector<TTEntry> tt;
    U64 ttMask = 0;
    Move killers[MAX_PLY + 1][2];
    int history[2][64][64];
    int lmr[64][64];
    int evalStack[MAX_PLY + 4];
    U64 keyStack[MAX_PLY + 1024];
    int rootKeyIdx = 0;
    Move rootBest = MOVE_NONE;
    Limits limits;
    std::chrono::steady_clock::time_point start;
};
