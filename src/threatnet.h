// Threat-input networks: the extra table that follows a network file, and incremental
// threat accumulator maintenance.
#pragma once
#include <cstdint>
#include <string>
#include "nnue.h"
#include "threats.h"

struct Position;

namespace ThreatNet {

struct ThreatAcc {
    int32_t v[2][NN::MAX_HIDDEN];
};

extern bool loaded;
extern int mask;
extern int cap;
extern int wtScale;

// NN::load, then the threat table if the file has one. False if the file is unusable.
bool load(const std::string& path);

// Copies src -> dst for NN::hidden elements.
void copy(ThreatAcc& dst, const ThreatAcc& src);

// Builds both views of ThreatAcc from scratch and stores the active feature count in nThreats.
void refresh(ThreatAcc& dst, const uint8_t board[64], const uint64_t pieces[6], const uint64_t colors[2], int& nThreats);

// Copies src -> dst while applying the delta threat rows in one blocked AVX2 pass per view.
void applyDelta(ThreatAcc& dst, const ThreatAcc& src, const Threats::ThreatDelta& delta);

// The position's combined accumulator (PSQT + clamped threat totals).
const NN::Accumulator& acc(const Position& pos);

// Direct evaluation helpers (when loaded, fuses pos.acc + pos.tacc in registers without copying).
int evaluate(const Position& pos);
int evaluateHead(const Position& pos, int head);

#ifdef ACC_CHECK
// Verifies incremental ThreatAcc against from-scratch Threats::features + table sum.
void verify(const Position& pos);
#endif

}
