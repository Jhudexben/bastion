// Bastion chess engine - UCI front end
#include "eval.h"
#include "policy.h"
#include "search.h"
#include "smallnn.h"
#include "threatnet.h"
#include "tune.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>

static const char* ENGINE_NAME = "Bastion 0.8";
static const char* ENGINE_AUTHOR = "Anietie Ben";

static Position pos;
static Searcher searcher;
static U64 fixedNodes = 0;   // FixedNodes option: nodes per move, ignoring the clock
static std::thread worker;

// Contempt (draw score for the side Bastion plays). With RatingContempt > 0 it also grows by
// that many centipawns per 100 rating points the opponent is below Bastion (and shrinks when the
// opponent is stronger): avoid draws against weaker opponents, accept them against stronger ones.
static int baseContempt = 0, ratingContempt = 0, ownRating = 2800, oppRating = -1;
static void applyContempt();

static void stopSearch() {
    searcher.stop = true;
    if (worker.joinable()) worker.join();
    searcher.pondering = false;
}

static void setPosition(std::istringstream& ss) {
    std::string tok, fen;
    ss >> tok;
    if (tok == "startpos") { fen = START_FEN; ss >> tok; }
    else if (tok == "fen") {
        while (ss >> tok && tok != "moves") fen += tok + " ";
    }
    pos.setFen(fen);
    searcher.gameKeys.clear();
    searcher.gameKeys.push_back(pos.key);
    if (tok == "moves") {
        while (ss >> tok) {
            Move m = parseMove(pos, tok);
            if (m == MOVE_NONE) break;
            pos.makeMove(m);
            searcher.gameKeys.push_back(pos.key);
        }
    }
}

static void go(std::istringstream& ss) {
    Limits lim;
    long long wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1;
    int movestogo = 0;
    bool ponder = false;
    std::string tok;
    while (ss >> tok) {
        if (tok == "wtime") ss >> wtime;
        else if (tok == "btime") ss >> btime;
        else if (tok == "winc") ss >> winc;
        else if (tok == "binc") ss >> binc;
        else if (tok == "movestogo") ss >> movestogo;
        else if (tok == "movetime") ss >> movetime;
        else if (tok == "ponder") ponder = true;
        else if (tok == "depth") ss >> lim.depth;
        else if (tok == "nodes") ss >> lim.nodes;
    }
    lim.depth = std::clamp(lim.depth, 1, MAX_PLY - 1);
    long long time = pos.stm == WHITE ? wtime : btime;
    long long inc = pos.stm == WHITE ? winc : binc;
    if (movetime >= 0) {
        lim.softMs = lim.hardMs = std::max(1LL, movetime - 20);
    } else if (time >= 0) {
#ifdef TM_NEW
        // Candidate (not yet proven): a base slice per move, which the search then cuts short
        // when the best move has stayed the same for several iterations and stretches when
        // it keeps changing (see Searcher::think).
        long long slice = time / (movestogo > 0 ? movestogo + 2 : 30) + inc * 3 / 4;
        lim.hardMs = std::max(1LL, std::min(slice * 4, time * 2 / 5) - 20);
        lim.softMs = std::max(1LL, std::min(slice, lim.hardMs));
        lim.dynamic = true;
#else
        long long slice = time / (movestogo > 0 ? movestogo + 2 : 25) + inc * 3 / 4;
        lim.softMs = std::max(1LL, std::min(slice, time - 30));
        lim.hardMs = std::max(1LL, std::min(slice * 4, time * 2 / 5) - 20);
        lim.softMs = std::min(lim.softMs, lim.hardMs);
#endif
    }
    stopSearch();
    if (fixedNodes) { lim.nodes = fixedNodes; lim.softMs = lim.hardMs = -1; lim.dynamic = false; }
    Position root = pos;
    searcher.pondering = ponder;
    worker = std::thread([root, lim]() {
        Move m = searcher.think(root, lim);
        // A ponder search that finishes early must still wait for "ponderhit" or "stop".
        while (searcher.pondering && !searcher.stop) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        Move reply = searcher.ponderMove(root, m);
        std::cout << "bestmove " << moveToStr(m);
        if (reply != MOVE_NONE) std::cout << " ponder " << moveToStr(reply);
        std::cout << std::endl;
    });
}

static void bench() {
    static const char* fens[] = {
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
        "8/8/4k3/3p4/3P4/4K3/8/8 w - - 0 1",
    };
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* f : fens) {
        Position p;
        p.setFen(f);
        searcher.clear();
        searcher.gameKeys = {p.key};
        Limits lim;
        lim.depth = 10;
        searcher.think(p, lim, true);
        total += searcher.nodes;
    }
    long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    std::cout << "bench nodes " << total << " time " << ms << " nps "
              << total * 1000 / std::max(1LL, ms) << std::endl;
}

// Self-play data generation for network training.
// Each record is 28 bytes: occupancy bitboard, one nibble per piece (in square
// order), search score and game result from the side to move's view, side to move.
#pragma pack(push, 1)
struct DataRec { U64 occ; uint8_t pcs[16]; int16_t score; uint8_t result; uint8_t stm; };
#pragma pack(pop)

static void datagen(int games, U64 nodesPerMove, U64 seed, const std::string& out, const std::string& startFile = "") {
    // Optional start positions (one FEN per line): each game starts from a random one, plus two
    // random moves, instead of the opening position plus eight or nine random moves.
    std::vector<std::string> starts;
    if (!startFile.empty()) {
        std::ifstream sf(startFile);
        for (std::string l; std::getline(sf, l);) if (l.size() > 10) starts.push_back(l);
        std::cout << "datagen: " << starts.size() << " start positions" << std::endl;
    }
    std::mt19937_64 rng(seed);
    FILE* f = std::fopen(out.c_str(), "ab");
    if (!f) { std::cout << "cannot open " << out << std::endl; return; }
    Searcher s(16);
    U64 written = 0, played = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int g = 0; g < games; g++) {
        Position p;
        p.setFen(starts.empty() ? START_FEN : starts[rng() % starts.size()]);
        s.clear();
        std::vector<U64> keys{p.key};
        bool ok = true;
        // Random opening moves give every game a different start
        for (int i = 0, n = starts.empty() ? 8 + (g & 1) : 2; i < n && ok; i++) {
            MoveList ml;
            genMoves(p, ml, false);
            Move legal[256]; int cnt = 0;
            for (int j = 0; j < ml.n; j++) { Position c = p; if (c.makeMove(ml.moves[j])) legal[cnt++] = ml.moves[j]; }
            if (!cnt) { ok = false; break; }
            p.makeMove(legal[rng() % cnt]);
            keys.push_back(p.key);
        }
        if (!ok) continue;
        std::vector<DataRec> recs;
        int result = -1, winCnt = 0, drawCnt = 0;   // result from White's view: 0 loss, 1 draw, 2 win
        for (int ply = 0; ply < 400; ply++) {
            MoveList ml;
            genMoves(p, ml, false);
            bool any = false;
            for (int j = 0; j < ml.n && !any; j++) { Position c = p; any = c.makeMove(ml.moves[j]); }
            if (!any) { result = p.inCheck() ? (p.stm == WHITE ? 0 : 2) : 1; break; }
            int reps = 0;
            for (U64 k : keys) reps += k == p.key;
            if (p.halfmove >= 100 || p.insufficientMaterial() || reps >= 3) { result = 1; break; }

            Limits lim;
            lim.nodes = nodesPerMove;
            s.gameKeys = keys;
            Move m = s.think(p, lim, true);
            int sc = s.lastScore;
            if (ply == 0 && std::abs(sc) > (starts.empty() ? 300 : 1000)) { recs.clear(); result = -2; break; }   // lopsided opening
            int ws = p.stm == WHITE ? sc : -sc;
            if (std::abs(sc) >= 1500) { if (++winCnt >= 4) { result = ws > 0 ? 2 : 0; break; } } else winCnt = 0;
            if (ply >= 60 && std::abs(sc) <= 8) { if (++drawCnt >= 12) { result = 1; break; } } else drawCnt = 0;

            // Keep quiet positions only: the network should learn static judgement
            if (!p.inCheck() && !isCapture(m) && !isPromo(m) && std::abs(sc) < 3000) {
                DataRec r{};
                r.occ = p.occ();
                U64 b = r.occ; int i = 0;
                while (b) { int sq = popLsb(b); r.pcs[i / 2] |= uint8_t(p.board[sq] << (4 * (i & 1))); i++; }
                r.score = int16_t(sc);
                r.stm = uint8_t(p.stm);
                recs.push_back(r);
            }
            p.makeMove(m);
            keys.push_back(p.key);
        }
        if (result == -2) continue;
        if (result < 0) result = 1;
        for (auto& r : recs) r.result = uint8_t(r.stm == WHITE ? result : 2 - result);
        std::fwrite(recs.data(), sizeof(DataRec), recs.size(), f);
        std::fflush(f);
        written += recs.size(); played++;
        if (played % 200 == 0) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "games " << played << " positions " << written << " (" << int(written / sec) << "/s)" << std::endl;
        }
    }
    std::fclose(f);
    std::cout << "done: games " << played << " positions " << written << std::endl;
}

// Keeps only quiet, legal positions from a data file: not in check, and with no
// capture sequence that changes the evaluation by more than the margin.
// Rebuilds the position stored in a training record. Sets bad if a piece code is invalid.
static std::string recToFen(const DataRec& r, bool& bad) {
    std::string fen;
    int idx = 0, pieceAt[64];
    for (int sq = 0; sq < 64; sq++)
        pieceAt[sq] = (r.occ >> sq) & 1 ? ((r.pcs[idx / 2] >> (4 * (idx & 1))) & 15) : -1, idx += (r.occ >> sq) & 1;
    for (int rank = 7; rank >= 0; rank--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int p = pieceAt[rank * 8 + f];
            if (p < 0) { empty++; continue; }
            if (p > 11) { bad = true; p = 0; }
            if (empty) { fen += char('0' + empty); empty = 0; }
            fen += "PNBRQKpnbrqk"[p];
        }
        if (empty) fen += char('0' + empty);
        if (rank) fen += '/';
    }
    fen += r.stm ? " b - - 0 1" : " w - - 0 1";
    return fen;
}

// Prints the raw network output for the first n records of a data file (trainer self-check).
static void nnEval(const std::string& in, int n) {
    FILE* fi = std::fopen(in.c_str(), "rb");
    if (!fi) { std::cout << "cannot open file" << std::endl; return; }
    DataRec r;
    while (n-- > 0 && std::fread(&r, sizeof(r), 1, fi) == 1) {
        bool bad = false;
        Position p;
        p.setFen(recToFen(r, bad));
        p.ensureAcc();
        std::cout << ThreatNet::evaluate(p);
        for (int h = 0; h < NN::heads; h++) std::cout << " " << ThreatNet::evaluateHead(p, h);
        std::cout << "\n";
    }
    std::fclose(fi);
}

static void filterData(const std::string& in, const std::string& out, int margin) {
    FILE* fi = std::fopen(in.c_str(), "rb");
    FILE* fo = std::fopen(out.c_str(), "wb");
    if (!fi || !fo) { std::cout << "cannot open files" << std::endl; return; }
    Searcher s(1);
    DataRec r;
    U64 total = 0, kept = 0, illegal = 0, checks = 0, noisy = 0;
    while (std::fread(&r, sizeof(r), 1, fi) == 1) {
        total++;
        bool bad = false;
        std::string fen = recToFen(r, bad);
        Position p;
        p.setFen(fen);
        if (bad || popcount(p.bb(WHITE, KING)) != 1 || popcount(p.bb(BLACK, KING)) != 1
            || ((p.pieces[PAWN]) & (RANK_1 | RANK_8)) || p.attacked(p.kingSq(p.stm ^ 1), p.stm)) { illegal++; continue; }
        if (p.inCheck()) { checks++; continue; }
        if (std::abs(s.quiesce(p) - evaluate(p)) > margin) { noisy++; continue; }
        std::fwrite(&r, sizeof(r), 1, fo);
        kept++;
    }
    std::fclose(fi);
    std::fclose(fo);
    std::cout << "filter: total " << total << " kept " << kept << " illegal " << illegal
              << " in-check " << checks << " noisy " << noisy << std::endl;
}

// Relabels training records with a deeper search ("bastion relabel in out nodes [min_gap] [start] [count]").
// With min_gap > 0 only records whose stored score and the network's static evaluation differ by
// at least min_gap are searched and written: the positions the network gets most wrong.
static void relabelData(const std::string& in, const std::string& out, U64 nodes, int minGap, U64 start, U64 count) {
    FILE* fi = std::fopen(in.c_str(), "rb");
    FILE* fo = std::fopen(out.c_str(), "ab");
    // The same positions with their original labels go to a twin file (deep-* -> orig-*), so a
    // control network can be trained on exactly the same positions.
    std::string twin = out;
    size_t at = twin.rfind("deep-");
    if (at != std::string::npos) twin.replace(at, 5, "orig-"); else twin += ".orig";
    FILE* fw = std::fopen(twin.c_str(), "ab");
    if (!fi || !fo || !fw) { std::cout << "cannot open files" << std::endl; return; }
    std::fseek(fi, long(start * sizeof(DataRec)), SEEK_SET);
    Searcher s(16);
    DataRec r;
    U64 seen = 0, done = 0, skipped = 0, moved = 0;
    double absDiff = 0;
    auto t0 = std::chrono::steady_clock::now();
    while ((count == 0 || seen < count) && std::fread(&r, sizeof(r), 1, fi) == 1) {
        seen++;
        bool bad = false;
        std::string fen = recToFen(r, bad);
        if (bad) { skipped++; continue; }
        Position p;
        p.setFen(fen);
        if (popcount(p.bb(WHITE, KING)) != 1 || popcount(p.bb(BLACK, KING)) != 1 || p.inCheck()
            || p.attacked(p.kingSq(p.stm ^ 1), p.stm)) { skipped++; continue; }
        if (minGap > 0 && std::abs(int(r.score) - evaluate(p)) < minGap) { skipped++; continue; }
        Limits lim;
        lim.nodes = nodes;
        s.gameKeys = {p.key};
        s.think(p, lim, true);
        int sc = s.lastScore;
        if (std::abs(sc) >= 3000) { skipped++; continue; }
        absDiff += std::abs(sc - r.score);
        moved += std::abs(sc - r.score) >= 50;
        std::fwrite(&r, sizeof(r), 1, fw);
        r.score = int16_t(sc);
        std::fwrite(&r, sizeof(r), 1, fo);
        done++;
        if (done % 1000 == 0) { std::fflush(fo); std::fflush(fw); }   // a timeout kill loses little
        if (done % 20000 == 0) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "relabel: seen " << seen << " written " << done << " (" << int(done / sec) << "/s)"
                      << " mean change " << int(absDiff / done) << " moved 50+ " << moved * 100 / done << "%" << std::endl;
            std::fflush(fo);
            std::fflush(fw);
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "relabel done: seen " << seen << " written " << done << " skipped " << skipped
              << " mean change " << (done ? int(absDiff / done) : 0) << " moved 50+ " << (done ? moved * 100 / done : 0)
              << "% in " << int(sec) << " s" << std::endl;
    std::fclose(fi);
    std::fclose(fo);
    std::fclose(fw);
}

static DataRec packRec(const Position& p, int16_t score, uint8_t result) {
    DataRec r{};
    r.occ = p.occ();
    U64 b = r.occ; int i = 0;
    while (b) { int sq = popLsb(b); r.pcs[i / 2] |= uint8_t(p.board[sq] << (4 * (i & 1))); i++; }
    r.score = score;
    r.result = result;
    r.stm = uint8_t(p.stm);
    return r;
}

// PV-leaf harvesting + hybrid MCTS/alpha-beta WDL filtering & blending:
//   bastion harvest in.bin out.bin [harvestNodes=8000] [relabelNodes=25000] [maxGap=0.35] [start=0] [count=0]
static void harvestData(const std::string& in, const std::string& out, U64 harvestNodes,
                        U64 relabelNodes, double maxGap, U64 start, U64 count) {
    FILE* fi = std::fopen(in.c_str(), "rb");
    FILE* fo = std::fopen(out.c_str(), "ab");
    if (!fi || !fo) { std::cout << "cannot open files" << std::endl; return; }
    std::fseek(fi, long(start * sizeof(DataRec)), SEEK_SET);
    Searcher s(16);
    DataRec r;
    const int scScale = std::max(1, NN::outputScale());
    U64 seen = 0, written = 0, skipped = 0, disagreed = 0;
    auto t0 = std::chrono::steady_clock::now();
    while ((count == 0 || seen < count) && std::fread(&r, sizeof(r), 1, fi) == 1) {
        seen++;
        bool bad = false;
        std::string fen = recToFen(r, bad);
        if (bad) { skipped++; continue; }
        Position p;
        p.setFen(fen);
        if (popcount(p.bb(WHITE, KING)) != 1 || popcount(p.bb(BLACK, KING)) != 1 || p.inCheck()
            || p.attacked(p.kingSq(p.stm ^ 1), p.stm)) { skipped++; continue; }

        Limits lim;
        lim.nodes = harvestNodes;
        s.gameKeys = {p.key};
        s.think(p, lim, true);
        int scRoot400 = s.lastScore * 400 / scScale;
        if (std::abs(scRoot400) >= 3000) { skipped++; continue; }

        const double wdlLc0 = 1.0 / (1.0 + std::exp(-double(r.score) / 400.0));
        const double wdlSearchRoot = 1.0 / (1.0 + std::exp(-double(scRoot400) / 400.0));
        if (std::abs(wdlLc0 - wdlSearchRoot) > maxGap) { disagreed++; continue; }

        Position leaf = s.pvLeaf(p, s.lastDepth);
        if (popcount(leaf.bb(WHITE, KING)) != 1 || popcount(leaf.bb(BLACK, KING)) != 1 || leaf.inCheck()
            || leaf.attacked(leaf.kingSq(leaf.stm ^ 1), leaf.stm)) { skipped++; continue; }

        int scLeaf400 = scRoot400;
        const U64 targetNodes = popcount(leaf.occ()) <= 12 ? relabelNodes * 2 : relabelNodes;
        if (leaf.key != p.key || targetNodes > harvestNodes) {
            lim.nodes = targetNodes;
            s.gameKeys = {leaf.key};
            s.think(leaf, lim, true);
            scLeaf400 = s.lastScore * 400 / scScale;
            if (std::abs(scLeaf400) >= 3000) { skipped++; continue; }
        }

        const double wdlLc0Leaf = (leaf.stm == p.stm) ? wdlLc0 : (1.0 - wdlLc0);
        const double wdlSearchLeaf = 1.0 / (1.0 + std::exp(-double(scLeaf400) / 400.0));
        if (std::abs(wdlLc0Leaf - wdlSearchLeaf) > maxGap) { disagreed++; continue; }

        const double wdlBlend = std::clamp(0.65 * wdlSearchLeaf + 0.35 * wdlLc0Leaf, 0.002, 0.998);
        const int16_t blendScore = int16_t(std::clamp<long>(
            std::lround(400.0 * std::log(wdlBlend / (1.0 - wdlBlend))), -2999, 2999));
        const uint8_t leafRes = uint8_t(leaf.stm == p.stm ? r.result : (2 - r.result));
        DataRec outRec = packRec(leaf, blendScore, leafRes);
        std::fwrite(&outRec, sizeof(DataRec), 1, fo);
        written++;
        if (written % 1000 == 0) std::fflush(fo);
        if (written % 10000 == 0) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "harvest: seen " << seen << " written " << written
                      << " (" << int(written / std::max(0.01, sec)) << "/s) disagreed " << disagreed << std::endl;
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "harvest done: seen " << seen << " written " << written
              << " skipped " << skipped << " disagreed " << disagreed << " in " << int(sec) << " s" << std::endl;
    std::fclose(fi);
    std::fclose(fo);
}

// Prints one line per record ("bastion dumpfen in start count"): "fen|static evaluation on the
// 400 training scale", or "bad" for a record that does not decode, so lines stay aligned.
static void dumpFens(const std::string& in, U64 start, U64 count) {
    FILE* fi = std::fopen(in.c_str(), "rb");
    if (!fi) { std::cout << "cannot open " << in << std::endl; return; }
    std::fseek(fi, long(start * sizeof(DataRec)), SEEK_SET);
    DataRec r;
    const int sc = std::max(1, NN::outputScale());
    for (U64 n = 0; (count == 0 || n < count) && std::fread(&r, sizeof(r), 1, fi) == 1; n++) {
        bool bad = false;
        std::string fen = recToFen(r, bad);
        Position p;
        if (!bad) p.setFen(fen);
        if (bad || popcount(p.bb(WHITE, KING)) != 1 || popcount(p.bb(BLACK, KING)) != 1 || p.inCheck()
            || p.attacked(p.kingSq(p.stm ^ 1), p.stm)) { std::cout << "bad\n"; continue; }
        std::cout << fen << "|" << evaluate(p) * 400 / sc << "\n";
    }
    std::cout.flush();
    std::fclose(fi);
}

static void applyContempt() {
    int c = baseContempt;
    if (ratingContempt > 0 && oppRating > 0)
        c += std::clamp((ownRating - oppRating) * ratingContempt / 100, -3 * ratingContempt, 6 * ratingContempt);
    searcher.contempt = std::clamp(c, -100, 150);
    if (oppRating > 0 && ratingContempt > 0)
        std::cout << "info string contempt " << searcher.contempt << " (opponent " << oppRating << ")" << std::endl;
}

int main(int argc, char** argv) {
    initBitboards();
    initZobrist();
    initEval();
    // A network file named after the executable ("bastion.nnue") is loaded if present
    if (ThreatNet::load(std::string(argv[0]) + ".nnue"))
        std::cout << "info string network loaded, hidden size " << NN::hidden << std::endl;
    if (SmallNN::load(std::string(argv[0]) + ".small.nnue"))
        std::cout << "info string small network loaded, hidden size " << SmallNN::hidden << std::endl;
    if (Policy::load(std::string(argv[0]) + ".policy"))
        std::cout << "info string policy table loaded" << std::endl;
    pos.setFen(START_FEN);
    searcher.gameKeys = {pos.key};

    if (argc > 1 && std::string(argv[1]) == "bench") { bench(); return 0; }
    if (argc > 3 && std::string(argv[1]) == "nneval") {
        if (!ThreatNet::load(argv[2])) { std::cout << "cannot load network" << std::endl; return 1; }
        nnEval(argv[3], argc > 4 ? std::atoi(argv[4]) : 1000);
        return 0;
    }
    if (argc > 3 && std::string(argv[1]) == "filter") {
        filterData(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 80);
        return 0;
    }
    if (argc > 2 && std::string(argv[1]) == "dumpfen") {
        dumpFens(argv[2], argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 0, argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 0);
        return 0;
    }
    if (argc > 4 && std::string(argv[1]) == "relabel") {
        relabelData(argv[2], argv[3], std::strtoull(argv[4], nullptr, 10), argc > 5 ? std::atoi(argv[5]) : 0,
                    argc > 6 ? std::strtoull(argv[6], nullptr, 10) : 0, argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 0);
        return 0;
    }
    if (argc > 3 && std::string(argv[1]) == "harvest") {
        harvestData(argv[2], argv[3],
                    argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 8000,
                    argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 25000,
                    argc > 6 ? std::atof(argv[6]) : 0.35,
                    argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 0,
                    argc > 8 ? std::strtoull(argv[8], nullptr, 10) : 0);
        return 0;
    }
    if (argc > 5 && std::string(argv[1]) == "datagen") {
        datagen(std::atoi(argv[2]), std::strtoull(argv[3], nullptr, 10), std::strtoull(argv[4], nullptr, 10), argv[5],
                argc > 6 ? argv[6] : "");
        return 0;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "uci") {
            std::cout << "id name " << ENGINE_NAME << "\nid author " << ENGINE_AUTHOR
                      << "\noption name Hash type spin default 64 min 1 max 65536"
                      << "\noption name Threads type spin default 1 min 1 max 64"
                      << "\noption name Ponder type check default false"
                      << "\noption name FixedNodes type spin default 0 min 0 max 4000000000"
                      << "\noption name Contempt type spin default 0 min -200 max 200"
                      << "\noption name RatingContempt type spin default 0 min 0 max 50"
                      << "\noption name OwnRating type spin default 2800 min 0 max 4000"
                      << "\noption name UCI_Opponent type string default <empty>"
                      << "\noption name UCI_Chess960 type check default false"
                      << "\noption name UCI_Variant type combo default chess var chess var kingofthehill var 3check";
            for (int i = 0; i < T_COUNT; i++)
                std::cout << "\noption name " << TUNE[i].name << " type spin default " << TUNE[i].def
                          << " min " << TUNE[i].lo << " max " << TUNE[i].hi;
            std::cout
                      << "\noption name EvalFile type string default <none>"
                      << "\noption name SmallEvalFile type string default <none>"
                      << "\noption name PolicyFile type string default <none>"
                      << "\nuciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string name, value, tok;
            ss >> tok >> name >> tok >> value;
            if (name == "Hash") { stopSearch(); searcher.setHash(std::max(1, std::stoi(value))); }
            else if (name == "FixedNodes") { stopSearch(); fixedNodes = std::strtoull(value.c_str(), nullptr, 10); }
            else if (name == "Threads") { stopSearch(); searcher.setThreads(std::clamp(std::stoi(value), 1, 64)); }
            else if (name == "UCI_Chess960") { stopSearch(); Chess960 = (value == "true"); }
            else if (name == "UCI_Variant") {
                stopSearch();
                Variant = value == "kingofthehill" ? VAR_KOTH : (value == "3check" ? VAR_3CHECK : VAR_CHESS);
                searcher.clear();            // stored results belong to the other rule set
                pos.setFen(START_FEN);
            }
            else if (name == "Contempt") { stopSearch(); baseContempt = std::clamp(std::stoi(value), -200, 200); applyContempt(); }
            else if (name == "RatingContempt") { stopSearch(); ratingContempt = std::clamp(std::stoi(value), 0, 50); applyContempt(); }
            else if (name == "OwnRating") { stopSearch(); ownRating = std::stoi(value); applyContempt(); }
            else if (name == "UCI_Opponent") {
                // "<title|none> <rating|none> <computer|human> <name>": only the rating is used.
                stopSearch();
                std::string rating;
                ss >> rating;
                oppRating = (!rating.empty() && std::isdigit((unsigned char)rating[0])) ? std::stoi(rating) : -1;
                applyContempt();
            }
            else if (!value.empty() && (std::isdigit((unsigned char)value[0]) || value[0] == '-')
                     && (stopSearch(), setTunable(name.c_str(), std::stoi(value)))) searcher.initLmr();
            else if (name == "EvalFile") {
                stopSearch();
                std::string fen = pos.fen();
                bool ok = ThreatNet::load(value);
                pos.setFen(fen);
                std::cout << "info string " << (ok ? "network loaded" : "could not load network") << std::endl;
            }
            else if (name == "SmallEvalFile") {
                stopSearch();
                std::string fen = pos.fen();
                bool ok = SmallNN::load(value);
                pos.setFen(fen);
                std::cout << "info string " << (ok ? "small network loaded" : "could not load small network") << std::endl;
            }
            else if (name == "PolicyFile") {
                stopSearch();
                bool ok = Policy::load(value);
                std::cout << "info string " << (ok ? "policy table loaded" : "could not load policy table") << std::endl;
            }
        } else if (cmd == "ucinewgame") {
            stopSearch();
            searcher.clear();
        } else if (cmd == "position") {
            stopSearch();
            setPosition(ss);
        } else if (cmd == "go") {
            std::string peek;
            std::streampos p = ss.tellg();
            ss >> peek;
            if (peek == "perft") {
                int d = 1;
                ss >> d;
                auto t0 = std::chrono::steady_clock::now();
                U64 n = perft(pos, d);
                long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                std::cout << "perft " << d << " nodes " << n << " time " << ms
                          << " nps " << n * 1000 / std::max(1LL, ms) << std::endl;
            } else {
                ss.clear();
                ss.seekg(p);
                go(ss);
            }
        } else if (cmd == "ponderhit") {
            searcher.ponderHit();
        } else if (cmd == "stop") {
            stopSearch();
        } else if (cmd == "eval") {
            std::cout << "eval " << evaluate(pos) << " cp (side to move)" << std::endl;
        } else if (cmd == "sealed") {
            std::cout << "sealed " << (isSealed(pos) ? "true (proven draw)" : "false") << std::endl;
        } else if (cmd == "fen") {
            std::cout << pos.fen() << std::endl;
        } else if (cmd == "bench") {
            stopSearch();
            bench();
        } else if (cmd == "quit") {
            break;
        }
    }
    stopSearch();
    return 0;
}
