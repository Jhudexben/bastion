// Threat-input networks: the extra table that follows a network file, and incremental
// threat accumulator maintenance.
#pragma once
#include <cstdint>
#include <string>
#include "nnue.h"
#include "threats.h"

struct Position;

namespace ThreatNet {

// THR2 rows are int8 and at most 160 are active, so their totals fit in int16
// (160 * 126 = 20160) and stay in v16. THR1 rows are int16 and can add up past that,
// so THR1 uses the 32-bit view of the same storage.
struct ThreatAcc {
    union {
        int16_t v16[2][NN::MAX_HIDDEN];
        int32_t v32[2][NN::MAX_HIDDEN];
    };
};

extern bool loaded;
extern int mask;
extern int cap;
extern int wtScale;

// NN::load, then the threat table if the file has one. False if the file is unusable.
bool load(const std::string& path);

// Copies src -> dst for NN::hidden elements of the view selected by the file format.
void copy(ThreatAcc& dst, const ThreatAcc& src);

// Builds both views of ThreatAcc from scratch and stores the active feature count in nThreats.
void refresh(ThreatAcc& dst, const uint8_t board[64], const uint64_t pieces[6], const uint64_t colors[2], int& nThreats);

// Copies src -> dst while applying the delta threat rows in one pass per view.
void applyDelta(ThreatAcc& dst, const ThreatAcc& src, const Threats::ThreatDelta& delta);

// Direct evaluation helpers (when loaded, fuses pos.acc + pos.tacc in registers without copying).
int evaluate(const Position& pos);
int evaluateHead(const Position& pos, int head);

#ifdef ACC_CHECK
// Verifies incremental ThreatAcc against from-scratch Threats::features + table sum.
void verify(const Position& pos);
#endif

}
