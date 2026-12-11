// Threat-input networks: the extra table that follows a network file.
#pragma once
#include <string>
#include "nnue.h"
#include "position.h"

namespace ThreatNet {
extern bool loaded;
extern int mask;
// NN::load, then the threat table if the file has one. False if the file is unusable.
bool load(const std::string& path);
// The position's accumulator with the threat rows added (the plain one without a threat table).
const NN::Accumulator& acc(const Position& pos);
}
