// Bastion chess engine - WebAssembly interface for the browser UI.
// Text is exchanged through one shared buffer.
#include "eval.h"
#include "search.h"
#include <cstdio>
#include <cstring>
#include <sstream>

static Position pos;
static Searcher* searcher = nullptr;
static std::vector<U64> keys;
static char buf[16384];

#define EXPORT(name) __attribute__((export_name(name)))

extern "C" {

EXPORT("bastion_buffer") char* bastion_buffer() { return buf; }

EXPORT("bastion_init") void bastion_init() {
    initBitboards();
    initZobrist();
    initEval();
    searcher = new Searcher(32);
}

// In:  space-separated UCI moves from the starting position.
// Out: "fen|inCheck|sealed|legal moves". Returns the game status:
// 0 playing, 1 checkmate, 2 stalemate, 3 fifty-move draw, 4 threefold repetition,
// 5 insufficient material, -1 illegal move in the list.
EXPORT("bastion_setup") int bastion_setup() {
    std::istringstream ss(buf);
    pos.setFen(START_FEN);
    keys.assign(1, pos.key);
    std::string tok;
    while (ss >> tok) {
        Move m = parseMove(pos, tok);
        if (m == MOVE_NONE) return -1;
        pos.makeMove(m);
        keys.push_back(pos.key);
    }
    MoveList ml;
    genMoves(pos, ml, false);
    std::string legal;
    int n = 0;
    for (int i = 0; i < ml.n; i++) {
        Position c = pos;
        if (!c.makeMove(ml.moves[i])) continue;
        legal += (n++ ? " " : "") + moveToStr(ml.moves[i]);
    }
    bool check = pos.inCheck();
    int reps = 0;
    for (U64 k : keys) reps += k == pos.key;
    int status = 0;
    if (n == 0) status = check ? 1 : 2;
    else if (pos.halfmove >= 100) status = 3;
    else if (reps >= 3) status = 4;
    else if (pos.insufficientMaterial()) status = 5;
    std::snprintf(buf, sizeof(buf), "%s|%d|%d|%s", pos.fen().c_str(), int(check),
                  int(isSealed(pos)), legal.c_str());
    return status;
}

// Searches the position from the last bastion_setup call for about ms milliseconds.
// Out: "bestmove score depth nodes" with the score in centipawns for the side to move.
EXPORT("bastion_go") void bastion_go(int ms) {
    Limits lim;
    lim.softMs = ms * 6 / 10;
    lim.hardMs = ms;
    searcher->gameKeys = keys;
    Move m = searcher->think(pos, lim, true);
    std::snprintf(buf, sizeof(buf), "%s %d %d %llu", moveToStr(m).c_str(), searcher->lastScore,
                  searcher->lastDepth, (unsigned long long)searcher->nodes);
}

// Like bastion_go, but picks at random among the best few moves whose scores
// are within marginCp of the best one. Used by the web page for opening variety.
EXPORT("bastion_go_varied") void bastion_go_varied(int ms, int marginCp, unsigned rnd) {
    struct Cand { Move m; int score, depth; };
    Cand cands[3];
    int n = 0;
    unsigned long long nodes = 0;
    searcher->gameKeys = keys;
    searcher->rootSkip.clear();
    static const int share[3] = {50, 25, 25};
    for (int i = 0; i < 3; i++) {
        Limits lim;
        lim.hardMs = ms * share[i] / 100;
        lim.softMs = lim.hardMs * 6 / 10;
        Move m = searcher->think(pos, lim, true);
        nodes += searcher->nodes;
        if (m == MOVE_NONE) break;
        // An alternative only counts if it was searched properly and is nearly as good
        if (i > 0 && (searcher->lastDepth < cands[0].depth - 3
                      || searcher->lastScore < cands[0].score - marginCp)) break;
        cands[n++] = {m, searcher->lastScore, searcher->lastDepth};
        searcher->rootSkip.push_back(m);
    }
    searcher->rootSkip.clear();
    if (n == 0) { std::snprintf(buf, sizeof(buf), "0000 0 0 0"); return; }
    const Cand& c = cands[rnd % n];
    std::snprintf(buf, sizeof(buf), "%s %d %d %llu", moveToStr(c.m).c_str(), c.score, c.depth, nodes);
}

EXPORT("bastion_newgame") void bastion_newgame() { searcher->clear(); }

}
