// Bastion chess engine - evaluation
#pragma once
#include "position.h"

extern const int PieceValue[7];

void initEval();

// Static evaluation in centipawns from the side to move's point of view.
int evaluate(const Position& pos, int alpha = -INF, int beta = INF, bool* usedFast = nullptr, int gateDepth = 0);
void bumpEvalCache();
extern thread_local int GateScalePct;

// Sealed Regions test. Returns true only when the position is a PROVEN draw:
// every pawn is permanently blocked by another pawn, and neither side's pieces
// can ever reach a square where a capture or a check becomes possible.
// The test over-estimates where pieces can go, so a "true" answer is sound.
bool isSealed(const Position& pos);

// Set by the search: the side Bastion is playing (for draw aversion).
extern int RootSide;
// Uncertainty predicted for the last position evaluated (0 without a BST4 network).
extern thread_local int LastUncert;
