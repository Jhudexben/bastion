// Bastion chess engine - search
#pragma once
#include "position.h"
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>

// 16-byte transposition entry: one 64-byte bucket holds four of them (one cache line).
// info packs depth(7b) | flag(2b: 0 none,1 exact,2 lower,3 upper) | pv(1b) | age(6b).
// A zero seval means "no usable static eval stored" (evals are never mate scores here).
struct TTEntry {
    U64 key;
    int16_t score;
    int16_t seval;      // static evaluation stored with the result
    Move move;
    uint16_t info;

    int tDepth() const { return info & 0x7F; }
    int tFlag() const { return (info >> 7) & 3; }
    bool tPv() const { return (info & 0x200) != 0; }
    int tAge() const { return (info >> 10) & 0x3F; }
    void setInfo(int depth, int flag, bool pv, int age) {
        info = uint16_t((depth & 0x7F) | ((flag & 3) << 7) | (pv ? 0x200 : 0) | ((age & 0x3F) << 10));
    }
    void refreshAge(int age) { info = uint16_t((info & ~0xFC00) | ((age & 0x3F) << 10)); }
};
static constexpr int TT_BUCKET = 4;   // entries per bucket: 4 * 16B = 64B

struct Limits {
    int depth = MAX_PLY - 1;
    long long softMs = -1, hardMs = -1;
    bool dynamic = false;   // softMs may be stretched or cut according to how settled the best move is
    U64 nodes = 0;
};

class Searcher {
public:
    explicit Searcher(int hashMb = 64);
    struct HelperTag {};
    Searcher(HelperTag, int id);          // a helper thread's searcher (shares the main table)
    void setThreads(int n);               // Lazy SMP: total number of search threads
    int threadCount() const { return threads; }
    void setHash(int mb);
    void initLmr();          // rebuilds the reduction table from the tunable constants
    void clear();
    // Searches the position and returns the best move. Prints UCI info lines
    // unless quiet is set.
    Move think(const Position& root, const Limits& lim, bool quiet = false);
    // Quiescence score of a position (captures resolved), for data filtering.
    int quiesce(const Position& pos);

    // Contempt: a drawn outcome counts as this many points bad for the side Bastion plays,
    // so it avoids repetitions and dead-level lines while it is not worse. 0 = off.
    int contempt = 0;
    std::atomic<bool> stop{false};
    // Pondering: searching on the opponent's time. While set, no time limit applies.
    std::atomic<bool> pondering{false};
    void ponderHit();                                    // the expected move was played: start the clock
    Move ponderMove(const Position& root, Move best) const;   // expected reply to our move, or MOVE_NONE
    std::vector<U64> gameKeys;   // keys of all positions played so far, including the root
    U64 nodes = 0;
    int lastScore = 0, lastDepth = 0;   // result of the last completed iteration
    std::vector<Move> rootSkip;         // root moves to leave out (used to find alternatives)
    Move resultMove = MOVE_NONE;        // best move found by the last think() (helpers vote with it)

private:
    int search(const Position& pos, int alpha, int beta, int depth, int ply, bool nullOk, bool cutNode = false);
    int qsearch(const Position& pos, int alpha, int beta, int ply);
    bool isRepetition(const Position& pos, int ply) const;
    void scoreMoves(const Position& pos, MoveList& ml, Move ttMove, int ply, bool useCont = true) const;
    bool timeUp();
    long long elapsed() const;
    std::string pvString(Position pos, int maxLen) const;

    void clearHistories();
    TTEntry* ttSlot(U64 key, int depth);                 // matching entry, or the one to replace
    const TTEntry* ttFind(U64 key) const;     // matching entry or nullptr
    uint8_t ttAge = 0;
    U64 liveHelperNodes() const;
    std::vector<TTEntry> tt;
    TTEntry* ttp = nullptr;      // the table in use: this searcher's own, or the main one's for a helper
    U64 ttMask = 0;
    bool helper = false;
    int helperId = 0, threads = 1;
    U64 helperNodes = 0;
    std::vector<std::unique_ptr<Searcher>> helpers;
    Move killers[MAX_PLY + 1][2];
    int history[2][64][64];
    int lmr[64][64];
    int evalStack[MAX_PLY + 4];
    U64 keyStack[MAX_PLY + 1024];
    int rootKeyIdx = 0;
    Move rootBest = MOVE_NONE;
    U64 rootBestNodes = 0;
#ifdef EXP
    // Search bundle added in 0.5 (on by default through -DEXP in the Makefile; passed SPRT).
    int16_t contHist[12][64][12][64];   // how well a quiet move did after a given earlier move
    int16_t capHist[12][64][6];         // how well a capture did: moving piece, target square, victim
    int16_t corrPawn[2][16384];         // learned error of the static evaluation, by pawn structure
    int16_t corrNonPawn[2][2][16384];   // learned error by side's non-pawn piece configuration
    static constexpr int THR_CORR_SIZE = 16384;
    int16_t corrThrDelta[2][THR_CORR_SIZE];   // learned error by the threat-row delta of the move played
    Move counterHist[12][64];         // countermove: the quiet move that refuted the previous move's piece/to
    int stPiece[MAX_PLY + 4], stTo[MAX_PLY + 4];   // move played at each ply (index ply + 2), -1 if none
    Move excluded[MAX_PLY + 4];         // move left out during a singular-extension test
    int rootDepth = 0;
    int contScore(int ply, int piece, int to) const;
#endif
#ifdef IDEA_S2
    // Bastion's own ideas (docs/IDEAS.md), each behind its own switch: -DIDEA_S2, -DIDEA_S5, -DIDEA_D6, -DIDEA_D7. Unproven until tested.
    int16_t threatHist[2][16384];       // S2: evaluation error by which pieces are under attack
#endif
    Limits limits;
    std::atomic<long long> startMs{0};   // search start (or ponder hit) on the steady clock
};
