// Bastion chess engine - UCI front end
#include "eval.h"
#include "search.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>

static const char* ENGINE_NAME = "Bastion 0.2.2";
static const char* ENGINE_AUTHOR = "Anietie Ben";

static Position pos;
static Searcher searcher;
static std::thread worker;

static void stopSearch() {
    searcher.stop = true;
    if (worker.joinable()) worker.join();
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
    std::string tok;
    while (ss >> tok) {
        if (tok == "wtime") ss >> wtime;
        else if (tok == "btime") ss >> btime;
        else if (tok == "winc") ss >> winc;
        else if (tok == "binc") ss >> binc;
        else if (tok == "movestogo") ss >> movestogo;
        else if (tok == "movetime") ss >> movetime;
        else if (tok == "depth") ss >> lim.depth;
        else if (tok == "nodes") ss >> lim.nodes;
    }
    lim.depth = std::clamp(lim.depth, 1, MAX_PLY - 1);
    long long time = pos.stm == WHITE ? wtime : btime;
    long long inc = pos.stm == WHITE ? winc : binc;
    if (movetime >= 0) {
        lim.softMs = lim.hardMs = std::max(1LL, movetime - 20);
    } else if (time >= 0) {
        long long slice = time / (movestogo > 0 ? movestogo + 2 : 25) + inc * 3 / 4;
        lim.softMs = std::max(1LL, std::min(slice, time - 30));
        lim.hardMs = std::max(1LL, std::min(slice * 4, time * 2 / 5) - 20);
        lim.softMs = std::min(lim.softMs, lim.hardMs);
    }
    stopSearch();
    Position root = pos;
    worker = std::thread([root, lim]() {
        Move m = searcher.think(root, lim);
        std::cout << "bestmove " << moveToStr(m) << std::endl;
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

int main(int argc, char** argv) {
    initBitboards();
    initZobrist();
    initEval();
    pos.setFen(START_FEN);
    searcher.gameKeys = {pos.key};

    if (argc > 1 && std::string(argv[1]) == "bench") { bench(); return 0; }

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "uci") {
            std::cout << "id name " << ENGINE_NAME << "\nid author " << ENGINE_AUTHOR
                      << "\noption name Hash type spin default 64 min 1 max 65536"
                      << "\noption name Threads type spin default 1 min 1 max 1"
                      << "\nuciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string name, value, tok;
            ss >> tok >> name >> tok >> value;
            if (name == "Hash") { stopSearch(); searcher.setHash(std::max(1, std::stoi(value))); }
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
