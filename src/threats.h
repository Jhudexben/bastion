// Threat features for the evaluation network (experimental, "threat inputs").
//
// For every piece and every occupied square it attacks, one feature: (attacking piece, attacked
// piece, attacked square), seen from one side's point of view (for Black's view colours are
// swapped and the board is flipped, as for the piece-square features). 12 x 12 x 64 = 9,216
// features per view. Defended pieces count too: "my knight is guarded by a pawn" is information.
#pragma once
#include <cstdint>
#include "types.h"

namespace Threats {
constexpr int COUNT = 12 * 12 * 64;
constexpr int MAX_ACTIVE = 160;
// board[sq] = piece (0..11) or NO_PIECE. Writes the feature indices for `view`, returns how many.
int features(const uint8_t board[64], U64 occ, int view, uint16_t* out);
}

// C entry point for the trainer (ctypes): for n 28-byte records, writes up to maxPer feature
// indices per view into outW and outB (padded with padIdx); returns the largest count seen.
extern "C" int bastion_threats(const uint8_t* recs, int n, int maxPer, int padIdx, int16_t* outW, int16_t* outB);
