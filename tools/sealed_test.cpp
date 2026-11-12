// Property test for the Sealed Regions detector.
// Generates random blocked positions, keeps those the detector calls sealed,
// then checks the claim the proof rests on: from a sealed position every legal
// move is a non-capturing piece move that gives no check and leads to another
// sealed position. If that holds for all of them, no capture, pawn move or
// mate can ever happen, so the game must be drawn.
// Build: g++ -O2 -std=c++17 tools/sealed_test.cpp src/bitboard.cpp src/position.cpp src/eval.cpp -o sealed_test
#include "../src/eval.h"
#include <iostream>
#include <random>
#include <set>

static std::mt19937_64 rng(20261112);
static int rnd(int n) { return int(rng() % n); }

static bool checkInductive(const Position& p, std::string& why) {
    MoveList ml;
    genMoves(p, ml, false);
    for (int i = 0; i < ml.n; i++) {
        Move m = ml.moves[i];
        Position c = p;
        if (!c.makeMove(m)) continue;
        if (isCapture(m)) { why = "capture " + moveToStr(m); return false; }
        if (pieceType(p.board[moveFrom(m)]) == PAWN) { why = "pawn move " + moveToStr(m); return false; }
        if (c.inCheck()) { why = "check " + moveToStr(m); return false; }
        if (!isSealed(c)) { why = "unsealed after " + moveToStr(m); return false; }
    }
    return true;
}

int main() {
    initBitboards(); initZobrist(); initEval();
    long generated = 0, sealed = 0, withKnights = 0, movesChecked = 0, walkPlies = 0, failures = 0;
    std::set<U64> seen;
    const char* types = "BBBBRQN";
    while (sealed < 20000 && generated < 20000000) {
        generated++;
        char b[64];
        for (char& c : b) c = '.';
        int wr[8];
        wr[0] = 1 + rnd(5);
        for (int f = 1; f < 8; f++) {
            do wr[f] = 1 + rnd(5); while (rnd(8) && wr[f] == wr[f - 1]);   // mostly staggered
        }
        for (int f = 0; f < 8; f++) {
            b[makeSq(f, wr[f])] = 'P';
            b[makeSq(f, wr[f] + 1)] = 'p';
            if (rnd(6) == 0 && wr[f] >= 2) b[makeSq(f, wr[f] - 1)] = 'P';   // doubled pawn
        }
        for (int c = 0; c < 2; c++) {
            auto place = [&](char pc) {
                for (int tries = 0; tries < 30; tries++) {
                    int f = rnd(8);
                    int lo = c == 0 ? 0 : wr[f] + 2, hi = c == 0 ? wr[f] - 1 : 7;
                    if (lo > hi) continue;
                    int sq = makeSq(f, lo + rnd(hi - lo + 1));
                    if (b[sq] != '.') continue;
                    b[sq] = c == 0 ? pc : char(pc + 32);
                    return true;
                }
                return false;
            };
            if (!place('K')) { b[0] = '!'; break; }
            for (int i = 0; i < 7; i++)
                if (rnd(types[i] == 'B' ? 2 : 5) == 0) place(types[i]);
        }
        if (b[0] == '!') continue;
        std::string fen;
        for (int r = 7; r >= 0; r--) {
            int empty = 0;
            for (int f = 0; f < 8; f++) {
                char c = b[makeSq(f, r)];
                if (c == '.') { empty++; continue; }
                if (empty) { fen += char('0' + empty); empty = 0; }
                fen += c;
            }
            if (empty) fen += char('0' + empty);
            if (r) fen += '/';
        }
        fen += rnd(2) ? " w - - 0 1" : " b - - 0 1";
        Position p;
        p.setFen(fen);
        if (popcount(p.bb(WHITE, KING)) != 1 || popcount(p.bb(BLACK, KING)) != 1) continue;
        if (p.attacked(p.kingSq(p.stm ^ 1), p.stm)) continue;      // illegal position
        if (!isSealed(p)) continue;
        if (!seen.insert(p.key).second) continue;
        sealed++;
        if (p.pieces[KNIGHT] | p.pieces[BISHOP] | p.pieces[ROOK] | p.pieces[QUEEN]) withKnights++;

        // Random walk of 60 plies, checking every legal move at every step
        Position cur = p;
        for (int ply = 0; ply < 60; ply++) {
            std::string why;
            MoveList ml;
            genMoves(cur, ml, false);
            if (!checkInductive(cur, why)) {
                failures++;
                if (failures <= 5) std::cout << "FAIL: " << cur.fen() << " : " << why << "\n";
                break;
            }
            Move legal[256]; int n = 0;
            for (int i = 0; i < ml.n; i++) { Position c = cur; if (c.makeMove(ml.moves[i])) legal[n++] = ml.moves[i]; }
            movesChecked += n;
            walkPlies++;
            if (n == 0) break;      // stalemate: still a draw
            cur.makeMove(legal[rnd(n)]);
        }
    }
    std::cout << "random positions generated: " << generated << "\n"
              << "distinct sealed positions:  " << sealed << " (" << withKnights << " with pieces besides kings)\n"
              << "positions visited in walks: " << walkPlies << "\n"
              << "legal moves checked:        " << movesChecked << "\n"
              << "violations:                 " << failures << "\n";
    return failures ? 1 : 0;
}
