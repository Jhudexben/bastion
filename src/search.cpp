// Bastion chess engine - alpha-beta search
#include "search.h"
#include "eval.h"
#include "syzygy.h"
#include "tune.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>

Searcher::Searcher(int hashMb) {
    initLmr();
    setHash(hashMb);
    clear();
}

// A helper thread's searcher: no table of its own, it shares the main searcher's.
Searcher::Searcher(HelperTag, int id) : helper(true), helperId(id) {
    initLmr();
    clearHistories();
}

void Searcher::setThreads(int n) {
    threads = std::max(1, n);
    helpers.clear();
}

void Searcher::initLmr() {
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++)
            lmr[d][m] = (d && m) ? int(TV(T_LMR_BASE) / 100.0 + std::log(d) * std::log(m) / (TV(T_LMR_DIV) / 100.0)) : 0;
}

void Searcher::setHash(int mb) {
    U64 entries = (U64(mb) * 1024 * 1024) / sizeof(TTEntry);
    U64 size = 1;
    while (size * 2 <= entries) size *= 2;
    tt.assign(size, TTEntry{});
    ttp = tt.data();
    ttMask = size - 1;
}

void Searcher::clear() {
    std::fill(tt.begin(), tt.end(), TTEntry{});
    clearHistories();
    bumpEvalCache();
    for (auto& h : helpers) h->clearHistories();
}

void Searcher::clearHistories() {
    std::memset(killers, 0, sizeof(killers));
    std::memset(history, 0, sizeof(history));
#ifdef EXP
    std::memset(contHist, 0, sizeof(contHist));
    std::memset(capHist, 0, sizeof(capHist));
    std::memset(corrPawn, 0, sizeof(corrPawn));
    std::memset(corrNonPawn, 0, sizeof(corrNonPawn));
    std::memset(corrThrDelta, 0, sizeof(corrThrDelta));
#ifdef IDEA_S2
    std::memset(threatHist, 0, sizeof(threatHist));
#endif
    for (int i = 0; i < MAX_PLY + 4; i++) { stPiece[i] = -1; stTo[i] = 0; excluded[i] = MOVE_NONE; }
#endif
}

#ifdef EXP
// Sum of the continuation histories for the moves played one and two plies ago.
int Searcher::contScore(int ply, int piece, int to) const {
    int v = 0;
    for (int k = 1; k <= 2; k++) {
        int p = stPiece[ply + 2 - k];
        if (p >= 0) v += contHist[p][stTo[ply + 2 - k]][piece][to];
    }
    return v;
}
static inline void histUpdate(int16_t& h, int bonus) { h = int16_t(h + bonus - h * std::abs(bonus) / 16384); }
static inline int capVictim(const Position& pos, Move m) {
    if (moveFlag(m) == EP_CAPTURE) return PAWN;
    return isCapture(m) ? pieceType(pos.board[moveTo(m)]) : KING;   // KING slot = promotion without capture
}
#endif

static long long nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

long long Searcher::elapsed() const { return nowMs() - startMs; }

void Searcher::ponderHit() {
    startMs = nowMs();      // time limits count from now
    pondering = false;
}

Move Searcher::ponderMove(const Position& root, Move best) const {
    Position c = root;
    if (best == MOVE_NONE || !c.makeMove(best)) return MOVE_NONE;
    const TTEntry* ep = ttFind(c.key);
    if (!ep || ep->move == MOVE_NONE) return MOVE_NONE;
    const TTEntry& e = *ep;
    MoveList ml;
    genMoves(c, ml, false);
    for (int i = 0; i < ml.n; i++)
        if (ml.moves[i] == e.move) { Position d = c; return d.makeMove(e.move) ? e.move : MOVE_NONE; }
    return MOVE_NONE;
}

bool Searcher::timeUp() {
    if (stop) return true;
    if ((nodes & 2047) == 0) {
        if (!pondering && limits.hardMs >= 0 && elapsed() >= limits.hardMs) stop = true;
        if (limits.nodes && nodes >= limits.nodes) stop = true;
    }
    return stop;
}

#ifdef IDEA_S2
// S2: a fingerprint of the tactical situation: every piece attacked by a cheaper enemy piece.
// Positions sharing it tend to be misjudged by the network in the same direction.
static inline int threatIndex(const Position& pos) {
    const U64 occ = pos.occ();
    U64 hit = 0;
    for (int c = 0; c < 2; c++) {            // c attacks, c ^ 1 is attacked
        const U64 them = pos.colors[c ^ 1];
        const U64 p = pos.bb(c, PAWN);
        const U64 pawnAtt = c == WHITE ? (((p & ~FILE_A) << 7) | ((p & ~FILE_H) << 9))
                                       : (((p & ~FILE_A) >> 9) | ((p & ~FILE_H) >> 7));
        hit |= pawnAtt & them & ~pos.pieces[PAWN] & ~pos.pieces[KING];
        const U64 majors = them & (pos.pieces[ROOK] | pos.pieces[QUEEN]);
        U64 minorAtt = 0;
        for (U64 b = pos.bb(c, KNIGHT); b; b &= b - 1) minorAtt |= KnightAttacks[lsb(b)];
        for (U64 b = pos.bb(c, BISHOP); b; b &= b - 1) minorAtt |= bishopAttacks(lsb(b), occ);
        hit |= minorAtt & majors;
        U64 rookAtt = 0;
        for (U64 b = pos.bb(c, ROOK); b; b &= b - 1) rookAtt |= rookAttacks(lsb(b), occ);
        hit |= rookAtt & them & pos.pieces[QUEEN];
    }
    return int((hit * 0xD6E8FEB86659FD93ULL) >> 50);
}
#endif

bool Searcher::isRepetition(const Position& pos, int ply) const {
    int idx = rootKeyIdx + ply;
    int last = std::max(0, idx - pos.halfmove);
    for (int i = idx - 2; i >= last; i -= 2)
        if (keyStack[i] == pos.key) return true;
    return false;
}

void Searcher::scoreMoves(const Position& pos, MoveList& ml, Move ttMove, int ply, bool useCont) const {
    (void)useCont;
    for (int i = 0; i < ml.n; i++) {
        Move m = ml.moves[i];
        int s;
        if (m == ttMove) s = 10000000;
        else if (isCapture(m) || isPromo(m)) {
            int victim = moveFlag(m) == EP_CAPTURE ? PAWN
                       : (isCapture(m) ? pieceType(pos.board[moveTo(m)]) : NO_PT);
            s = PieceValue[victim] * 16 - pieceType(pos.board[moveFrom(m)]);
            if (isPromo(m)) s += PieceValue[promoType(m)] * 16;
#ifdef EXP
            s += capHist[pos.board[moveFrom(m)]][moveTo(m)][capVictim(pos, m)] / 8;
#endif
            // Order captures/promos ahead of quiets upfront; losing captures defer lazily via SEE.
            s += 1000000;
        }
        else if (m == killers[ply][0]) s = 900000;
        else if (m == killers[ply][1]) s = 800000;
        else {
            s = history[pos.stm][moveFrom(m)][moveTo(m)];
#ifdef EXP
            if (useCont) s += contScore(ply, pos.board[moveFrom(m)], moveTo(m));
#endif
        }
        ml.scores[i] = s;
    }
}

static Move pickMove(MoveList& ml, int i) {
    int best = i;
    for (int j = i + 1; j < ml.n; j++)
        if (ml.scores[j] > ml.scores[best]) best = j;
    std::swap(ml.moves[i], ml.moves[best]);
    std::swap(ml.scores[i], ml.scores[best]);
    return ml.moves[i];
}

int Searcher::qsearch(const Position& pos, int alpha, int beta, int ply) {
    nodes++;
    if (timeUp()) return 0;
    if (Variant && pos.variantLost()) return -MATE + ply;   // the opponent has already won
    if (ply >= MAX_PLY) return evaluate(pos);

#ifdef EXP
    // The hash table can answer quiescence nodes too: any stored entry is at least as deep.
    TTEntry& qe = *ttSlot(pos.key, 0);
    if (qe.key == pos.key && qe.flag) {
        int s = qe.score;
        if (s >= MATE_BOUND) s -= ply; else if (s <= -MATE_BOUND) s += ply;
        if (qe.flag == 1 || (qe.flag == 2 && s >= beta) || (qe.flag == 3 && s <= alpha)) return s;
    }
    int qAlpha = alpha;
#endif

    bool inCheck = pos.inCheck();
    int best = -INF, stand = -INF;
    if (!inCheck) {
        stand = best = evaluate(pos, alpha, beta);
        if (best >= beta) return best;
        if (best > alpha) alpha = best;
    }

    MoveList ml;
    genMoves(pos, ml, !inCheck);
    scoreMoves(pos, ml, MOVE_NONE, ply, false);
    int legal = 0;
    for (int i = 0; i < ml.n; i++) {
        Move m = pickMove(ml, i);
        if (!inCheck && isCapture(m) && !isPromo(m)) {
            int victim = moveFlag(m) == EP_CAPTURE ? PAWN : pieceType(pos.board[moveTo(m)]);
            if (stand + PieceValue[victim] + TV(T_QS_DELTA) < alpha) continue;   // delta pruning
            if (!see(pos, m, 0)) continue;                             // losing capture
        }
        Position c(pos, Position::LazyTag{});
        if (!c.makeMove(m)) continue;
        legal++;
        int score = -qsearch(c, -beta, -alpha, ply + 1);
        if (stop) return 0;
        if (score > best) {
            best = score;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }
    if (inCheck && legal == 0) return -MATE + ply;
#ifdef EXP
#if defined(IDEA_TT) && !defined(TT_QBASE)
    if (qe.key == pos.key ? qe.depth <= 0 : (qe.flag == 0 || qe.depth <= 0 || qe.age != ttAge)) {
#else
    if (qe.key != pos.key || qe.depth <= 0) {   // never overwrite a deeper result for this position
#endif
        int store = best;
        if (store >= MATE_BOUND) store += ply; else if (store <= -MATE_BOUND) store -= ply;
        if (qe.key != pos.key) qe.move = MOVE_NONE;
        qe.key = pos.key;
        qe.age = ttAge;
        qe.score = int16_t(store);
        qe.depth = 0;
        qe.flag = best >= beta ? 2 : (best > qAlpha ? 1 : 3);
    }
#endif
    return best;
}

int Searcher::search(const Position& pos, int alpha, int beta, int depth, int ply, bool nullOk, bool cutNode) {
    bool pvNode = beta - alpha > 1;
    bool root = ply == 0;

    if (!root) {
        if (Variant && pos.variantLost()) return -MATE + ply;
        if (pos.halfmove >= 100 || (!Variant && pos.insufficientMaterial()) || isRepetition(pos, ply))
            return (ply & 1) ? contempt : -contempt;   // even ply = the side Bastion plays is to move
        if (ply >= MAX_PLY) return evaluate(pos);
        // Mate distance pruning
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    bool inCheck = pos.inCheck();
    if (inCheck) depth++;
    if (depth <= 0) return qsearch(pos, alpha, beta, ply);

    nodes++;
    if (timeUp()) return 0;

    // Transposition table probe
    TTEntry& e = *ttSlot(pos.key, depth);
    Move ttMove = MOVE_NONE;
#ifdef EXP
    const Move skip = excluded[ply];
    int ttScore = 0, ttDepth = -1, ttFlag = 0;
#else
    const Move skip = MOVE_NONE;
#endif
    if (e.key == pos.key && e.flag) {
        ttMove = e.move;
        int s = e.score;
        if (s >= MATE_BOUND) s -= ply; else if (s <= -MATE_BOUND) s += ply;
#ifdef EXP
        ttScore = s; ttDepth = e.depth; ttFlag = e.flag;
#endif
        if (!pvNode && !root && e.depth >= depth && skip == MOVE_NONE) {
            if (e.flag == 1) return s;
            if (e.flag == 2 && s >= beta) return s;
            if (e.flag == 3 && s <= alpha) return s;
        }
    }

    bool usedFast = false;
    int staticEval = inCheck ? -INF
                   : ((!pvNode && depth <= 3) ? evaluate(pos, alpha, beta, &usedFast, 0)
                                              : evaluate(pos));
    // Margin added to pruning when the network says its own score is unsure (UncertK, default off).
    const int unc = inCheck ? 0 : LastUncert * TV(T_UNC_K) / 100;
#ifdef EXP
    // Correction history: adjust staticEval using learned errors for pawn and non-pawn structures.
    const int pIdx = int(pos.pawnKey >> 50);
    const int wIdx = int(pos.nonPawnKey[WHITE] >> 50);
    const int bIdx = int(pos.nonPawnKey[BLACK] >> 50);
    const int tdIdx = pos.thrDeltaKey & (THR_CORR_SIZE - 1);
    const bool useThrCorr = TV(T_THR_CORR) > 0 && ThreatNet::loaded && pos.accOk && pos.thrDeltaOk;
    if (!inCheck && !usedFast) {
        int corr = corrPawn[pos.stm][pIdx]
                 + corrNonPawn[pos.stm][WHITE][wIdx]
                 + corrNonPawn[pos.stm][BLACK][bIdx];
        if (useThrCorr) corr += corrThrDelta[pos.stm][tdIdx] * TV(T_THR_CORR) / 100;
        staticEval = std::clamp(staticEval + corr / TV(T_CORR_DIV), -MATE_BOUND + 1, MATE_BOUND - 1);
    }
    const int corrEval = staticEval;
#endif
#ifdef IDEA_S2
    const int tIdx = inCheck ? 0 : threatIndex(pos);
    if (!inCheck) staticEval += threatHist[pos.stm][tIdx] / 256;
#endif
    evalStack[ply] = staticEval;
#if defined(IDEA_TE) || defined(IDEA_TE2)
    // A stored result for this position is a better guess than the raw evaluation when its
    // bound points the same way.
#ifdef IDEA_TE2
    // Quiescence entries store the raw stand-pat score; using them would undo the correction
    // history, so only real searches (depth 1 or more) may replace the evaluation.
    if (!inCheck && ttFlag && ttDepth >= 1 && std::abs(ttScore) < MATE_BOUND
#else
    if (!inCheck && ttFlag && ttDepth >= 0 && std::abs(ttScore) < MATE_BOUND
#endif
        && (ttFlag == 1 || (ttFlag == 2 && ttScore > staticEval) || (ttFlag == 3 && ttScore < staticEval)))
        staticEval = ttScore;
#endif
#ifdef IDEA_RZ
    if (!pvNode && !inCheck && !root && depth <= 3 && skip == MOVE_NONE && std::abs(alpha) < MATE_BOUND
        && staticEval + 300 * depth <= alpha) {
        int v = qsearch(pos, alpha, alpha + 1, ply);
        if (stop) return 0;
        if (v <= alpha) return v;
    }
#endif
    // Is our position getting better compared with two plies ago (skipping in-check -INF plies)?
    bool improving = false;
    if (!inCheck) {
        if (ply >= 2 && evalStack[ply - 2] != -INF) improving = staticEval > evalStack[ply - 2];
        else if (ply >= 4 && evalStack[ply - 4] != -INF) improving = staticEval > evalStack[ply - 4];
    }

    // Internal iterative reduction: no hash move means this node is likely unimportant
    if (depth >= 4 && ttMove == MOVE_NONE && !inCheck) depth--;

    if (!pvNode && !inCheck && std::abs(beta) < MATE_BOUND) {
        // Reverse futility pruning
        if (depth <= 7 && staticEval - TV(T_RFP) * (depth - improving) - unc >= beta) return staticEval;
        // Null move pruning
        if (nullOk && depth >= 3 && staticEval >= beta && pos.hasNonPawn(pos.stm)
            && !(ttFlag == 3 && ttScore < beta)) {
            Position c(pos, Position::LazyTag{});
            c.makeNull();
            keyStack[rootKeyIdx + ply + 1] = c.key;
#ifdef EXP
            stPiece[ply + 2] = -1;
#endif
            int R = 3 + depth / 4 + std::min((staticEval - beta) / 200, 3);
            int score = -search(c, -beta, -beta + 1, depth - 1 - R, ply + 1, false, !cutNode);
            if (stop) return 0;
            if (score >= beta && score < MATE_BOUND && depth >= 12
                && popcount(pos.colors[pos.stm] & ~(pos.pieces[PAWN] | pos.pieces[KING])) <= 2) {
                int v = search(pos, beta - 1, beta, std::max(1, depth - 1 - R), ply, false, false);
                if (stop) return 0;
                score = v;
            }
#ifdef IDEA_S5
            // S5: with at most one piece besides king and pawns, "passing" may be the only
            // good move (zugzwang), so a null-move cutoff is confirmed by a real search.
            if (score >= beta && depth >= 6
                && popcount(pos.colors[pos.stm] & ~(pos.pieces[PAWN] | pos.pieces[KING])) <= 1) {
                int v = search(pos, beta - 1, beta, depth - 1 - R, ply, false, false);
                if (stop) return 0;
                if (v < beta) score = v;
            }
#endif
            if (score >= beta) return score >= MATE_BOUND ? beta : score;
        }
    }

#ifdef IDEA_PC
    // ProbCut: a capture that still beats beta by a margin after a shallower search will
    // almost surely beat beta at full depth.
    if (!pvNode && !inCheck && !root && depth >= 5 && skip == MOVE_NONE && std::abs(beta) < MATE_BOUND) {
        const int probBeta = beta + 170;
        if (!(ttDepth >= depth - 3 && ttFlag && std::abs(ttScore) < MATE_BOUND && ttScore < probBeta)) {
            MoveList pm;
            genMoves(pos, pm, true);
            scoreMoves(pos, pm, ttMove, ply, false);
            for (int i = 0; i < pm.n; i++) {
                Move m = pickMove(pm, i);
                if (!see(pos, m, probBeta - staticEval)) continue;
                Position c(pos, Position::LazyTag{});
                if (!c.makeMove(m)) continue;
                keyStack[rootKeyIdx + ply + 1] = c.key;
                stPiece[ply + 2] = pos.board[moveFrom(m)];
                stTo[ply + 2] = moveTo(m);
                int sc = -qsearch(c, -probBeta, -probBeta + 1, ply + 1);
                if (sc >= probBeta) sc = -search(c, -probBeta, -probBeta + 1, depth - 4, ply + 1, true, !cutNode);
                if (stop) return 0;
                if (sc >= probBeta) return sc;
            }
        }
    }
#endif

    MoveList ml;
    genMoves(pos, ml, false);
    scoreMoves(pos, ml, ttMove, ply);

    // Tablebase move ordering at the root: when DTZ is available, order moves
    // by the child's DTZ. Winning: fastest conversion first, then draws, then
    // losses. Losing: draws first, then longest resistance, then getting mated.
    if (root) {
        int rootDtz;
        if (TB::probeDTZ(pos, rootDtz) && rootDtz != 0) {
            const bool winning = rootDtz > 0;
            for (int i = 0; i < ml.n; i++) {
                Position c(pos, Position::LazyTag{});
                int cd = 0;
                if (!c.makeMove(ml.moves[i]) || !TB::probeDTZ(c, cd)) {
                    ml.scores[i] = winning ? -1000000 : 200000;
                    continue;
                }
                if (winning) {
                    if (cd < 0)      ml.scores[i] = 100000 + cd;  // opponent losing: -1 beats -30
                    else if (cd == 0) ml.scores[i] = 50000;      // draw
                    else             ml.scores[i] = cd;          // opponent winning
                } else {
                    if (cd == 0)      ml.scores[i] = 100000;     // escape to a draw
                    else if (cd > 0)  ml.scores[i] = 50000 + cd; // larger dtz = longer resistance
                    else             ml.scores[i] = cd;          // we would be winning: rare
                }
            }
        }
    }

    int best = -INF, legal = 0, origAlpha = alpha;
    Move bestMove = MOVE_NONE;
    Move quiets[256];
    int nQuiets = 0;
#ifdef EXP
    Move caps[64];
    int nCaps = 0;
#endif

    for (int i = 0; i < ml.n; i++) {
        Move m = pickMove(ml, i);
        while (ml.scores[i] >= 1000000 && m != ttMove && isCapture(m) && !isPromo(m)) {
            int victim = moveFlag(m) == EP_CAPTURE ? PAWN : pieceType(pos.board[moveTo(m)]);
            if (PieceValue[victim] >= PieceValue[pieceType(pos.board[moveFrom(m)])] || see(pos, m, 0)) break;
            ml.scores[i] -= 2000000;
            m = pickMove(ml, i);
        }
        bool quiet = !isCapture(m) && !isPromo(m);

        if (!root && !inCheck && best > -MATE_BOUND && legal > 0) {
            if (quiet) {
                // Late move pruning: skip late quiet moves at shallow depth
                if (!pvNode && depth <= 5 && legal > (3 + depth * depth) / (2 - improving)) continue;
                // Futility pruning: a quiet move is unlikely to lift a hopeless eval
                if (!pvNode && depth <= 6 && staticEval + TV(T_FUT_BASE) + TV(T_FUT_MUL) * depth + unc <= alpha) continue;
#ifdef IDEA_HP
                // History pruning: moves that have repeatedly failed in similar positions
                if (!pvNode && depth <= 4 && history[pos.stm][moveFrom(m)][moveTo(m)]
                        + contScore(ply, pos.board[moveFrom(m)], moveTo(m)) < -1200 * depth) continue;
#endif
                // SEE pruning: the moved piece would simply be lost
                if (depth <= 7 && !see(pos, m, -TV(T_SEE_QUIET) * depth)) continue;
            } else if (depth <= 6 && ml.scores[i] < 0 && !see(pos, m, -TV(T_SEE_CAP) * depth * depth)) {
                continue;   // heavily losing capture
            }
        }

        if (root && !rootSkip.empty() && std::find(rootSkip.begin(), rootSkip.end(), m) != rootSkip.end()) continue;
        if (m == skip) continue;

        int ext = 0;
#ifdef EXP
        // Singular extension: if the hash move is the only move that holds the score
        // (every alternative fails well below it), search it one or two plies deeper.
        if (!root && depth >= 8 && m == ttMove && skip == MOVE_NONE && ttDepth >= depth - 3
            && (ttFlag == 1 || ttFlag == 2) && std::abs(ttScore) < MATE_BOUND && ply < 2 * rootDepth) {
            int sBeta = ttScore - TV(T_SE_MUL) * depth / 16;
            excluded[ply] = m;
            int s = search(pos, sBeta - 1, sBeta, (depth - 1) / 2, ply, false, cutNode);
            excluded[ply] = MOVE_NONE;
            if (stop) return 0;
            if (s < sBeta) ext = (!pvNode && s < sBeta - 50 - depth) ? 2 : 1;
            else if (sBeta >= beta) return sBeta;      // several moves beat beta: cut off now
            else if (ttScore >= beta) ext = -1;        // the hash move is not special: search it less
        }
#endif

        Position c(pos, Position::LazyTag{});
        if (!c.makeMove(m)) continue;
        legal++;
        keyStack[rootKeyIdx + ply + 1] = c.key;
#ifdef EXP
        const int movedPiece = pos.board[moveFrom(m)];
        stPiece[ply + 2] = movedPiece;
        stTo[ply + 2] = moveTo(m);
#endif
        const U64 moveStartNodes = root ? nodes : 0;

        int score;
        if (legal == 1) {
            score = -search(c, -beta, -alpha, depth - 1 + ext, ply + 1, true, pvNode ? false : !cutNode);
        } else {
            int r = 0;
            if (depth >= 3 && legal > 3 && !inCheck) {
                if (quiet) {
                    r = lmr[std::min(depth, 63)][std::min(legal, 63)];
                    if (pvNode) r--;
                    if (cutNode) r++;
                    if (m == killers[ply][0] || m == killers[ply][1]) r--;
                    if (c.inCheck()) r--;
                    if (!improving) r++;
                    if (pos.thrDeltaOk && pos.thrDeltaCnt >= 28) r--;
#ifdef IDEA_D7
                    // D7: nothing has been captured or pushed for a while and the evaluation has
                    // not moved over the last four plies: the line is shuffling, so look less deep.
                    if (pos.halfmove >= 10 && ply >= 4 && std::abs(staticEval - evalStack[ply - 2]) <= 8
                        && std::abs(staticEval - evalStack[ply - 4]) <= 8) r++;
#endif
#ifdef EXP
                    r -= (history[pos.stm][moveFrom(m)][moveTo(m)] + contScore(ply, movedPiece, moveTo(m))) / TV(T_HIST_DIV);
                    if (ttMove != MOVE_NONE && isCapture(ttMove)) r++;   // a capture is expected to be best here
#else
                    r -= history[pos.stm][moveFrom(m)][moveTo(m)] / 6000;
#endif
                    r = std::clamp(r, 0, depth - 2);
                } else if (!pvNode && !c.inCheck()) {
                    r = lmr[std::min(depth, 63)][std::min(legal, 63)] / 2;
                    if (!improving) r++;
                    if (cutNode) r++;
#ifdef EXP
                    r -= capHist[movedPiece][moveTo(m)][capVictim(pos, m)] / 4000;
#endif
                    r = std::clamp(r, 0, depth - 2);
                }
            }
            score = -search(c, -alpha - 1, -alpha, depth - 1 + ext - r, ply + 1, true, true);
            if (score > alpha && r > 0) {
                const int newD = depth - 1 + ext + ((!pvNode && score > best + 45 + 2 * depth) ? 1 : 0)
                               - ((depth >= 5 && score < best + depth) ? 1 : 0);
                score = -search(c, -alpha - 1, -alpha, std::max(1, newD), ply + 1, true, !cutNode);
            }
            if (score > alpha && score < beta)
                score = -search(c, -beta, -alpha, depth - 1 + ext, ply + 1, true, false);
        }
        if (stop) return 0;

        if (score > best) {
            best = score;
            bestMove = m;
            if (score > alpha) {
                alpha = score;
                if (root) { rootBest = m; rootBestNodes = nodes - moveStartNodes; }
                if (alpha >= beta) {
                    if (quiet) {
                        if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                        int bonus = std::min(depth * depth * 16, 2000);
                        auto update = [&](Move q, int b) {
                            int& h = history[pos.stm][moveFrom(q)][moveTo(q)];
                            h += b - h * std::abs(b) / 16384;
                        };
                        update(m, bonus);
                        for (int q = 0; q < nQuiets; q++) update(quiets[q], -bonus);
#ifdef EXP
                        auto cont = [&](Move q, int b) {
                            int pc = pos.board[moveFrom(q)];
                            for (int k = 1; k <= 2; k++) {
                                int pp = stPiece[ply + 2 - k];
                                if (pp >= 0) histUpdate(contHist[pp][stTo[ply + 2 - k]][pc][moveTo(q)], b);
                            }
                        };
                        cont(m, bonus);
                        for (int q = 0; q < nQuiets; q++) cont(quiets[q], -bonus);
#endif
                    }
#ifdef EXP
                    {
                        int bonus = std::min(depth * depth * 16, 2000);
                        if (!quiet) histUpdate(capHist[pos.board[moveFrom(m)]][moveTo(m)][capVictim(pos, m)], bonus);
                        for (int q = 0; q < nCaps; q++)
                            histUpdate(capHist[pos.board[moveFrom(caps[q])]][moveTo(caps[q])][capVictim(pos, caps[q])], -bonus);
                    }
#endif
                    break;
                }
            }
        }
        if (quiet && nQuiets < 256) quiets[nQuiets++] = m;
#ifdef EXP
        if (!quiet && nCaps < 64) caps[nCaps++] = m;
#endif
    }

    if (legal == 0) return skip != MOVE_NONE ? alpha : (inCheck ? -MATE + ply : 0);
    if (skip != MOVE_NONE) return best;   // a singular test must not write to the hash table

#ifdef EXP
    // Teach the correction history how far the search result was from the corrected static evaluation.
    if (!usedFast && !inCheck && std::abs(best) < MATE_BOUND && (bestMove == MOVE_NONE || !isCapture(bestMove))
        && !(best >= beta && best <= corrEval) && !(best <= origAlpha && best >= corrEval)) {
        int w = std::min(depth + 1, 16);
        int diff = std::clamp(best - corrEval, -512, 512) * 256;
        auto updCorr = [&](int16_t& entry) {
            int v = (entry * (256 - w) + diff * w) / 256;
            entry = int16_t(std::clamp(v, -12000, 12000));
        };
        updCorr(corrPawn[pos.stm][pIdx]);
        updCorr(corrNonPawn[pos.stm][WHITE][wIdx]);
        updCorr(corrNonPawn[pos.stm][BLACK][bIdx]);
        if (useThrCorr) updCorr(corrThrDelta[pos.stm][tdIdx]);
#ifdef IDEA_S2
        int t = (threatHist[pos.stm][tIdx] * (256 - w) + diff * w) / 256;
        threatHist[pos.stm][tIdx] = int16_t(std::clamp(t, -12000, 12000));
#endif
    }
#endif

    int store = best;
    if (store >= MATE_BOUND) store += ply; else if (store <= -MATE_BOUND) store -= ply;
#ifdef IDEA_D6
    // D6: an exact forced-mate result for this position is a proof; never replace it with a guess.
    if (e.key == pos.key && e.flag == 1 && std::abs(e.score) >= MATE_BOUND && std::abs(store) < MATE_BOUND)
        return best;
#endif
#if defined(IDEA_TT) && !defined(TT_NOKEEP)
    // A shallow bound must not wipe a much deeper result for the same position.
    const bool exact = best < beta && best > origAlpha;
    if (e.key == pos.key && e.flag && !exact && depth + 3 < e.depth) {
        if (bestMove != MOVE_NONE && e.move == MOVE_NONE) e.move = bestMove;
        e.age = ttAge;
        return best;
    }
#endif
#ifdef EXP
    if (bestMove != MOVE_NONE || e.key != pos.key) e.move = bestMove;   // keep a known good move
#else
    e.move = bestMove;
#endif
    e.key = pos.key;
    e.age = ttAge;
    e.score = int16_t(store);
    e.depth = int8_t(depth);
    e.flag = best >= beta ? 2 : (best > origAlpha ? 1 : 3);
    return best;
}

std::string Searcher::pvString(Position pos, int maxLen) const {
    std::string s;
    for (int i = 0; i < maxLen; i++) {
        const TTEntry* ep = ttFind(pos.key);
        if (!ep || ep->move == MOVE_NONE) break;
        const TTEntry& e = *ep;
        Move m = parseMove(pos, moveToStr(e.move));   // verifies legality
        if (m == MOVE_NONE) break;
        s += (i ? " " : "") + moveToStr(m);
        pos.makeMove(m);
    }
    return s;
}

const TTEntry* Searcher::ttFind(U64 key) const {
#if defined(IDEA_TT) || defined(IDEA_TT2)
    const TTEntry* a = &ttp[key & ttMask & ~1ULL];
    if (a->key == key && a->flag) return a;
    if (a[1].key == key && a[1].flag) return a + 1;
    return nullptr;
#else
    const TTEntry& e = ttp[key & ttMask];
    return (e.key == key && e.flag) ? &e : nullptr;
#endif
}

TTEntry* Searcher::ttSlot(U64 key, int depth) {
    (void)depth;
#ifdef IDEA_TT2
    // Two-tier bucket: slot a holds the deepest recent result, slot b always takes the newest.
    TTEntry* a = &ttp[key & ttMask & ~1ULL];
    TTEntry* b = a + 1;
    if (a->key == key && a->flag) return a;
    if (b->key == key && b->flag) return b;
    if (a->flag == 0 || a->age != ttAge || depth >= a->depth) {
        if (a->flag) *b = *a;   // the displaced deep entry moves to the always-replace slot
        a->flag = 0; a->key = 0;
        return a;
    }
    return b;
#elif defined(IDEA_TT)
    // Two entries share a slot pair. A match is reused; otherwise the less valuable one
    // (empty, then old, then shallow) is the one to replace.
    TTEntry* a = &ttp[key & ttMask & ~1ULL];
    TTEntry* b = a + 1;
    if (a->key == key && a->flag) { a->age = ttAge; return a; }
    if (b->key == key && b->flag) { b->age = ttAge; return b; }
    auto worth = [&](const TTEntry* x) { return x->flag == 0 ? -1000 : int(x->depth) - 8 * int(uint8_t(ttAge - x->age)); };
    return worth(a) <= worth(b) ? a : b;
#else
    return &ttp[key & ttMask];
#endif
}

U64 Searcher::liveHelperNodes() const {
    U64 t = 0;
    for (auto& h : helpers) t += h->nodes;
    return t;
}

Move Searcher::think(const Position& root, const Limits& lim, bool quiet) {
    limits = lim;
    RootSide = root.stm;
    if (!helper) ttAge++;
    startMs = nowMs();
    if (!helper) stop = false;
    nodes = 0;
    std::memset(killers, 0, sizeof(killers));

    // Load game history for repetition detection
    int n = int(gameKeys.size());
    int skip = std::max(0, n - 1000);
    for (int i = skip; i < n; i++) keyStack[i - skip] = gameKeys[i];
    rootKeyIdx = n - skip - 1;
    if (rootKeyIdx < 0) { rootKeyIdx = 0; keyStack[0] = root.key; }

    // Fallback: first legal move
    Move best = MOVE_NONE;
    MoveList ml;
    genMoves(root, ml, false);
    for (int i = 0; i < ml.n && best == MOVE_NONE; i++) {
        if (std::find(rootSkip.begin(), rootSkip.end(), ml.moves[i]) != rootSkip.end()) continue;
        Position c = root;
        if (c.makeMove(ml.moves[i])) best = ml.moves[i];
    }
    if (best == MOVE_NONE) return MOVE_NONE;

    // Lazy SMP: helper threads search the same root with the shared table, each skipping some
    // depths so that they spread over different parts of the tree. Only this thread reports.
    std::vector<std::thread> pool;
    if (!helper && threads > 1) {
        if (NN::loaded) root.ensureAcc();
        if (SmallNN::loaded) root.ensureSmallAcc();
        while (int(helpers.size()) < threads - 1) helpers.push_back(std::make_unique<Searcher>(HelperTag{}, int(helpers.size()) + 1));
        Limits hl;
        hl.depth = limits.depth;
        for (auto& h : helpers) {
            h->ttp = ttp; h->ttMask = ttMask; h->ttAge = ttAge;
            h->contempt = contempt; h->gameKeys = gameKeys; h->rootSkip = rootSkip;
            h->stop = false;
            Searcher* hp = h.get();
            pool.emplace_back([hp, &root, hl]() {
                GateScalePct = (hp->helperId & 1) ? 70 : 100;
                hp->think(root, hl, true);
                GateScalePct = 100;
            });
        }
    }
    if (!helper) GateScalePct = 100;
    auto stopHelpers = [&]() {
        for (auto& h : helpers) h->stop = true;
        for (auto& t : pool) t.join();
        pool.clear();
        U64 extra = 0;
        for (auto& h : helpers) extra += h->nodes;
        helperNodes = extra;
    };
    static const int skipSize[20]  = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static const int skipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

    int prev = 0, stable = 0;
    Move lastBest = MOVE_NONE;
    lastScore = 0;
    lastDepth = 0;
    for (int d = 1; d <= limits.depth; d++) {
        if (helper && d > 1) {
            int i = (helperId - 1) % 20;
            if (((d + skipPhase[i]) / skipSize[i]) & 1) continue;
        }
        rootBest = MOVE_NONE;
        rootBestNodes = 0;
#ifdef EXP
        rootDepth = d;
        stPiece[0] = stPiece[1] = -1;
#endif
        int alpha = -INF, beta = INF, delta = TV(T_ASP), score = 0;
        if (d >= 5) { alpha = std::max(-INF, prev - delta); beta = std::min(INF, prev + delta); }
        while (true) {
            score = search(root, alpha, beta, d, 0, false, false);
            if (stop) break;
            if (score <= alpha) { beta = (alpha + beta) / 2; alpha = std::max(-INF, score - delta); }
            else if (score >= beta) { beta = std::min(INF, score + delta); }
            else break;
            delta += delta / 2 + 5;
        }
        if (rootBest != MOVE_NONE) best = rootBest;
        if (stop) break;
        const int evalDrop = (d >= 4) ? (prev - score) : 0;
        prev = score;
        lastScore = score;
        lastDepth = d;

        long long ms = elapsed();
        if (!quiet) {
            std::cout << "info depth " << d << " score ";
            if (std::abs(score) >= MATE_BOUND)
                std::cout << "mate " << (score > 0 ? (MATE - score + 1) / 2 : -(MATE + score + 1) / 2);
            else std::cout << "cp " << score;
            U64 tot = nodes + liveHelperNodes();
            std::cout << " nodes " << tot << " nps " << tot * 1000 / std::max(1LL, ms)
                      << " time " << ms << " pv " << pvString(root, d) << std::endl;
        }
        long long soft = limits.softMs;
        if (limits.dynamic && soft >= 0) {
            // Settled best move: stop early. Best move changed or score dropped: think longer.
            stable = (best == lastBest && evalDrop < 20) ? stable + 1 : 0;
            lastBest = best;
            static const int pct[6] = {130, 110, 90, 75, 60, 50};
            int mult = pct[std::min(stable, 5)];
            if (evalDrop >= 25) mult = std::max(mult, std::min(190, 120 + evalDrop));
            if (nodes > 100 && rootBestNodes > 0) {
                if (rootBestNodes * 100 < nodes * 35) mult = mult * 115 / 100;
                else if (rootBestNodes * 100 > nodes * 75 && stable >= 3 && evalDrop < 10) mult = mult * 85 / 100;
            }
            soft = soft * mult / 100;
        }
        if (!pondering && soft >= 0 && ms >= soft) break;
    }
    stopHelpers();
    return best;
}

int Searcher::quiesce(const Position& pos) {
    limits = Limits{};
    stop = false;
    nodes = 1;            // avoids the time check firing on node zero
    rootKeyIdx = 0;
    keyStack[0] = pos.key;
    return qsearch(pos, -INF, INF, 0);
}
