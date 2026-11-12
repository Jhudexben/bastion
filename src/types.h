// Bastion chess engine - basic types
#pragma once
#include <cstdint>
#include <string>

using U64 = uint64_t;
using Move = uint16_t;

enum Color : int { WHITE, BLACK };
enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PT };

constexpr int NO_PIECE = 12;
constexpr int NO_SQ = 64;
constexpr int MAX_PLY = 128;
constexpr int INF = 32500;
constexpr int MATE = 32000;
constexpr int MATE_BOUND = MATE - 2 * MAX_PLY;

inline int makePiece(int c, int pt) { return c * 6 + pt; }
inline int pieceType(int p) { return p % 6; }
inline int pieceColor(int p) { return p / 6; }
inline int fileOf(int s) { return s & 7; }
inline int rankOf(int s) { return s >> 3; }
inline int makeSq(int f, int r) { return r * 8 + f; }

// Move encoding: from (6 bits) | to (6 bits) | flag (4 bits)
enum MoveFlag : int {
    QUIET = 0, DOUBLE_PUSH = 1, KING_CASTLE = 2, QUEEN_CASTLE = 3,
    CAPTURE = 4, EP_CAPTURE = 5, PROMO = 8, PROMO_CAPTURE = 12
};
constexpr Move MOVE_NONE = 0;

inline Move makeMove(int from, int to, int flag) {
    return Move(from | (to << 6) | (flag << 12));
}
inline int moveFrom(Move m) { return m & 63; }
inline int moveTo(Move m) { return (m >> 6) & 63; }
inline int moveFlag(Move m) { return m >> 12; }
inline bool isCapture(Move m) { return moveFlag(m) & CAPTURE; }
inline bool isPromo(Move m) { return moveFlag(m) & PROMO; }
inline int promoType(Move m) { return KNIGHT + (moveFlag(m) & 3); }

inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int popLsb(U64& b) { int s = lsb(b); b &= b - 1; return s; }
inline U64 bit(int s) { return 1ULL << s; }

constexpr U64 FILE_A = 0x0101010101010101ULL;
constexpr U64 FILE_H = FILE_A << 7;
constexpr U64 RANK_1 = 0xFFULL;
constexpr U64 RANK_3 = RANK_1 << 16;
constexpr U64 RANK_6 = RANK_1 << 40;
constexpr U64 RANK_8 = RANK_1 << 56;

struct MoveList {
    Move moves[256];
    int scores[256];
    int n = 0;
    void add(Move m) { moves[n++] = m; }
};

std::string moveToStr(Move m);
