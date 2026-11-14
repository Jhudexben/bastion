// Bastion chess engine - alpha-beta search
#include "search.h"
#include "eval.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

Searcher::Searcher(int hashMb) {
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++)
            lmr[d][m] = (d && m) ? int(0.75 + std::log(d) * std::log(m) / 2.25) : 0;
    setHash(hashMb);
    clear();
}

void Searcher::setHash(int mb) {
    U64 entries = (U64(mb) * 1024 * 1024) / sizeof(TTEntry);
    U64 size = 1;
    while (size * 2 <= entries) size *= 2;
    tt.assign(size, TTEntry{});
    ttMask = size - 1;
}

void Searcher::clear() {
    std::fill(tt.begin(), tt.end(), TTEntry{});
    std::memset(killers, 0, sizeof(killers));
    std::memset(history, 0, sizeof(history));
}

long long Searcher::elapsed() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
}

bool Searcher::timeUp() {
    if (stop) return true;
    if ((nodes & 2047) == 0) {
        if (limits.hardMs >= 0 && elapsed() >= limits.hardMs) stop = true;
        if (limits.nodes && nodes >= limits.nodes) stop = true;
    }
    return stop;
}

bool Searcher::isRepetition(const Position& pos, int ply) const {
    int idx = rootKeyIdx + ply;
    int last = std::max(0, idx - pos.halfmove);
    for (int i = idx - 2; i >= last; i -= 2)
        if (keyStack[i] == pos.key) return true;
    return false;
}

void Searcher::scoreMoves(const Position& pos, MoveList& ml, Move ttMove, int ply) const {
    for (int i = 0; i < ml.n; i++) {
        Move m = ml.moves[i];
        int s;
        if (m == ttMove) s = 10000000;
        else if (isCapture(m) || isPromo(m)) {
            int victim = moveFlag(m) == EP_CAPTURE ? PAWN
                       : (isCapture(m) ? pieceType(pos.board[moveTo(m)]) : NO_PT);
            s = PieceValue[victim] * 16 - pieceType(pos.board[moveFrom(m)]);
            if (isPromo(m)) s += PieceValue[promoType(m)] * 16;
            // Winning and equal captures first, losing captures after all quiet moves
            s += see(pos, m, 0) ? 1000000 : -1000000;
        }
        else if (m == killers[ply][0]) s = 900000;
        else if (m == killers[ply][1]) s = 800000;
        else s = history[pos.stm][moveFrom(m)][moveTo(m)];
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
    if (ply >= MAX_PLY) return evaluate(pos);

    bool inCheck = pos.inCheck();
    int best = -INF, stand = -INF;
    if (!inCheck) {
        stand = best = evaluate(pos);
        if (best >= beta) return best;
        if (best > alpha) alpha = best;
    }

    MoveList ml;
    genMoves(pos, ml, !inCheck);
    scoreMoves(pos, ml, MOVE_NONE, ply);
    int legal = 0;
    for (int i = 0; i < ml.n; i++) {
        Move m = pickMove(ml, i);
        if (!inCheck && isCapture(m) && !isPromo(m)) {
            int victim = moveFlag(m) == EP_CAPTURE ? PAWN : pieceType(pos.board[moveTo(m)]);
            if (stand + PieceValue[victim] + 200 < alpha) continue;   // delta pruning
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
    return best;
}

int Searcher::search(const Position& pos, int alpha, int beta, int depth, int ply, bool nullOk) {
    bool pvNode = beta - alpha > 1;
    bool root = ply == 0;

    if (!root) {
        if (pos.halfmove >= 100 || pos.insufficientMaterial() || isRepetition(pos, ply)) return 0;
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
    TTEntry& e = tt[pos.key & ttMask];
    Move ttMove = MOVE_NONE;
    if (e.key == pos.key && e.flag) {
        ttMove = e.move;
        int s = e.score;
        if (s >= MATE_BOUND) s -= ply; else if (s <= -MATE_BOUND) s += ply;
        if (!pvNode && !root && e.depth >= depth) {
            if (e.flag == 1) return s;
            if (e.flag == 2 && s >= beta) return s;
            if (e.flag == 3 && s <= alpha) return s;
        }
    }

    int staticEval = inCheck ? -INF : evaluate(pos);
    evalStack[ply] = staticEval;
    // Is our position getting better compared with two plies ago?
    bool improving = !inCheck && ply >= 2 && staticEval > evalStack[ply - 2];

    // Internal iterative reduction: no hash move means this node is likely unimportant
    if (depth >= 4 && ttMove == MOVE_NONE && !inCheck) depth--;

    if (!pvNode && !inCheck && std::abs(beta) < MATE_BOUND) {
        // Reverse futility pruning
        if (depth <= 7 && staticEval - 75 * (depth - improving) >= beta) return staticEval;
        // Null move pruning
        if (nullOk && depth >= 3 && staticEval >= beta && pos.hasNonPawn(pos.stm)) {
            Position c(pos, Position::LazyTag{});
            c.makeNull();
            keyStack[rootKeyIdx + ply + 1] = c.key;
            int R = 3 + depth / 4;
            int score = -search(c, -beta, -beta + 1, depth - 1 - R, ply + 1, false);
            if (stop) return 0;
            if (score >= beta) return score >= MATE_BOUND ? beta : score;
        }
    }

    MoveList ml;
    genMoves(pos, ml, false);
    scoreMoves(pos, ml, ttMove, ply);

    int best = -INF, legal = 0, origAlpha = alpha;
    Move bestMove = MOVE_NONE;
    Move quiets[256];
    int nQuiets = 0;

    for (int i = 0; i < ml.n; i++) {
        Move m = pickMove(ml, i);
        bool quiet = !isCapture(m) && !isPromo(m);

        if (!root && !inCheck && best > -MATE_BOUND && legal > 0) {
            if (quiet) {
                // Late move pruning: skip late quiet moves at shallow depth
                if (!pvNode && depth <= 5 && legal > (3 + depth * depth) / (2 - improving)) continue;
                // Futility pruning: a quiet move is unlikely to lift a hopeless eval
                if (!pvNode && depth <= 6 && staticEval + 90 + 80 * depth <= alpha) continue;
                // SEE pruning: the moved piece would simply be lost
                if (depth <= 7 && !see(pos, m, -60 * depth)) continue;
            } else if (depth <= 6 && ml.scores[i] < 0 && !see(pos, m, -30 * depth * depth)) {
                continue;   // heavily losing capture
            }
        }

        if (root && !rootSkip.empty() && std::find(rootSkip.begin(), rootSkip.end(), m) != rootSkip.end()) continue;

        Position c(pos, Position::LazyTag{});
        if (!c.makeMove(m)) continue;
        legal++;
        keyStack[rootKeyIdx + ply + 1] = c.key;

        int score;
        if (legal == 1) {
            score = -search(c, -beta, -alpha, depth - 1, ply + 1, true);
        } else {
            int r = 0;
            if (depth >= 3 && legal > 3 && quiet && !inCheck) {
                r = lmr[std::min(depth, 63)][std::min(legal, 63)];
                if (pvNode) r--;
                if (m == killers[ply][0] || m == killers[ply][1]) r--;
                if (c.inCheck()) r--;
                if (!improving) r++;
                r -= history[pos.stm][moveFrom(m)][moveTo(m)] / 6000;
                r = std::clamp(r, 0, depth - 2);
            }
            score = -search(c, -alpha - 1, -alpha, depth - 1 - r, ply + 1, true);
            if (score > alpha && r > 0)
                score = -search(c, -alpha - 1, -alpha, depth - 1, ply + 1, true);
            if (score > alpha && score < beta)
                score = -search(c, -beta, -alpha, depth - 1, ply + 1, true);
        }
        if (stop) return 0;

        if (score > best) {
            best = score;
            bestMove = m;
            if (score > alpha) {
                alpha = score;
                if (root) rootBest = m;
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
                    }
                    break;
                }
            }
        }
        if (quiet && nQuiets < 256) quiets[nQuiets++] = m;
    }

    if (legal == 0) return inCheck ? -MATE + ply : 0;

    int store = best;
    if (store >= MATE_BOUND) store += ply; else if (store <= -MATE_BOUND) store -= ply;
    e.key = pos.key;
    e.score = int16_t(store);
    e.move = bestMove;
    e.depth = int8_t(depth);
    e.flag = best >= beta ? 2 : (best > origAlpha ? 1 : 3);
    return best;
}

std::string Searcher::pvString(Position pos, int maxLen) const {
    std::string s;
    for (int i = 0; i < maxLen; i++) {
        const TTEntry& e = tt[pos.key & ttMask];
        if (e.key != pos.key || e.move == MOVE_NONE) break;
        Move m = parseMove(pos, moveToStr(e.move));   // verifies legality
        if (m == MOVE_NONE) break;
        s += (i ? " " : "") + moveToStr(m);
        pos.makeMove(m);
    }
    return s;
}

Move Searcher::think(const Position& root, const Limits& lim, bool quiet) {
    limits = lim;
    start = std::chrono::steady_clock::now();
    stop = false;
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

    int prev = 0, stable = 0;
    Move lastBest = MOVE_NONE;
    lastScore = 0;
    lastDepth = 0;
    for (int d = 1; d <= limits.depth; d++) {
        rootBest = MOVE_NONE;
        int alpha = -INF, beta = INF, delta = 25, score = 0;
        if (d >= 5) { alpha = std::max(-INF, prev - delta); beta = std::min(INF, prev + delta); }
        while (true) {
            score = search(root, alpha, beta, d, 0, false);
            if (stop) break;
            if (score <= alpha) { beta = (alpha + beta) / 2; alpha = std::max(-INF, score - delta); }
            else if (score >= beta) { beta = std::min(INF, score + delta); }
            else break;
            delta += delta / 2 + 5;
        }
        if (rootBest != MOVE_NONE) best = rootBest;
        if (stop) break;
        prev = score;
        lastScore = score;
        lastDepth = d;

        long long ms = elapsed();
        if (!quiet) {
            std::cout << "info depth " << d << " score ";
            if (std::abs(score) >= MATE_BOUND)
                std::cout << "mate " << (score > 0 ? (MATE - score + 1) / 2 : -(MATE + score + 1) / 2);
            else std::cout << "cp " << score;
            std::cout << " nodes " << nodes << " nps " << nodes * 1000 / std::max(1LL, ms)
                      << " time " << ms << " pv " << pvString(root, d) << std::endl;
        }
        long long soft = limits.softMs;
        if (limits.dynamic && soft >= 0) {
            // Settled best move: stop early. Best move just changed: think longer.
            stable = (best == lastBest) ? stable + 1 : 0;
            lastBest = best;
            static const int pct[6] = {130, 110, 90, 75, 60, 50};
            soft = soft * pct[std::min(stable, 5)] / 100;
        }
        if (soft >= 0 && ms >= soft) break;
    }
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
