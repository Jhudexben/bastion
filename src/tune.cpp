#include "tune.h"
#include <algorithm>
#include <cstring>

Tunable TUNE[T_COUNT] = {
    {"EvalScale", 100, 100,   40,   200,  8},
    {"RfpMargin",  75,  75,   30,   200, 10},
    {"FutBase",    90,  90,   30,   250, 12},
    {"FutMul",     80,  80,   30,   200, 10},
    {"SeeQuiet",   60,  60,   20,   150,  8},
    {"SeeCap",     30,  30,   10,    90,  5},
    {"LmrBase",    75,  75,   30,   150,  8},
    {"LmrDiv",    225, 225,  120,   400, 15},
    {"HistDiv",  9000, 9000, 3000, 20000, 800},
    {"SeMul",      32,  32,    8,    96,  5},
    {"AspDelta",   25,  25,    8,    80,  4},
    {"QsDelta",   200, 200,   80,   500, 25},
    {"CorrDiv",   256, 256,  100,   800, 30},
    {"ThrCorr",     0,   0,    0,   300, 25},
    {"DrawAversion", 0, 0,    0,   100,  6},
    {"UncertK",    0,   0,    0,   300, 20},
    {"SmallGateMargin", 180, 180, 50, 500, 20},
    {"SmallGateBase", 40, 40, 0, 500, 20},
    {"SmallGateK", 150, 150, 0, 400, 25},
    {"SplitDepth",   0,   0, 0,  12,  1},
    {"SmallScalePct", 100, 100, 20, 200, 5},
    {"GateDepth",      3,   3, 0,  64,  1},
    {"GateWin",        0,   0,-100,200,  5},
    {"GateDepthPen",   0,   0,-200,400, 10},
};

bool setTunable(const char* name, int value) {
    for (int i = 0; i < T_COUNT; i++)
        if (std::strcmp(TUNE[i].name, name) == 0) {
            TUNE[i].value = std::clamp(value, TUNE[i].lo, TUNE[i].hi);
            return true;
        }
    return false;
}
