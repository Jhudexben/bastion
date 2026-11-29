// Threat features for the evaluation network (experimental, "threat inputs").
//
// Feature groups, chosen with a mask (bit 0 = A ... bit 4 = E). All are seen from one side's
// point of view: for Black's view colours are swapped and the board is flipped, as for the
// piece-square features. Pieces are relative: 0-5 the viewer's, 6-11 the opponent's.
//   A  attacker piece -> attacked piece on square                       12 x 12 x 64
//   B  attacker piece on its square -> attacked piece, only for pairs of squares that
//      piece can reach on an empty board (Stockfish-style full pairs)    about 90,000
//   C  king zone: an empty square next to a king attacked by a piece:
//      (whose king, attacker piece, direction from the king, king region)  2 x 12 x 8 x 4
//   D  pins and x-rays: a bishop, rook or queen whose line runs through one piece onto another:
//      (slider, piece in between, piece behind)                          6 x 12 x 12
//   E  loose pieces: a piece attacked by a cheaper enemy piece, or attacked and not defended:
//      (piece, square, which of the two)                                 12 x 64 x 2
#pragma once
#include <cstdint>
#include "types.h"

namespace Threats {
constexpr int MAX_ACTIVE = 256;
enum Group { GA = 1, GB = 2, GC = 4, GD = 8, GE = 16 };
void init();
int count(int mask);   // number of features for this mask (the padding index)
// board[sq] = piece (0..11) or NO_PIECE. Writes the feature indices for `view`, returns how many.
int features(const uint8_t board[64], U64 occ, int view, int mask, uint32_t* out);
}

// C entry points for the trainer (ctypes).
extern "C" int bastion_threat_count(int mask);
// For n 28-byte records writes up to maxPer feature indices per view into outW and outB (padded
// with the feature count); returns the largest count seen.
extern "C" int bastion_threats(const uint8_t* recs, int n, int maxPer, int mask, int32_t* outW, int32_t* outB);
