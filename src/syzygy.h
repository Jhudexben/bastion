// Bastion chess engine - Syzygy tablebase probing (WDL + DTZ)
// Ported from python-chess syzygy.py (niklasf), which implements the
// Syzygy format specification. Supports up to 7 pieces, limited by the
// table files present in the configured directory.
#pragma once
#include "position.h"
#include <string>

namespace TB {

// Directory scanned for .rtbw/.rtbz files (set via UCI SyzygyPath).
void setPath(const std::string& dir);
const std::string& path();
bool ready();           // true once a directory has been scanned
int  maxPieces();       // largest endgame for which tables are installed

// Probe WDL for the side to move. Returns false when no table covers the
// position (or a needed dependency is missing). wdl in {-2,-1,0,1,2}:
//  2 unconditional win, 1 cursed win (draw under 50-move), 0 draw,
// -1 blessed loss, -2 unconditional loss.
bool probeWDL(const Position& pos, int& wdl);

// Probe DTZ50. Returns false when unavailable. dtz sign = side to move:
// positive winning, negative losing, 0 draw; |dtz| <= 100 plies to a
// zeroing move, |dtz| > 100 involves a 50-move-rule phase.
bool probeDTZ(const Position& pos, int& dtz);

// Score mapping for search/eval integration. Returns a centipawn-like
// score from the side-to-move perspective, or false if not probeable.
bool probeScore(const Position& pos, int& score);

// UCI helper: prints WDL/DTZ for a FEN ("tbprobe" command).
void probeFen(const std::string& fen);

} // namespace TB
