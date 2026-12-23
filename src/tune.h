// Bastion chess engine - search constants that can be changed at run time for tuning.
// Each one is a UCI option. The defaults are the values the engine was tested with.
#pragma once

struct Tunable { const char* name; int value, def, lo, hi, step; };

enum {
    T_EVAL_SCALE,   // network output, percent
    T_RFP,          // reverse futility margin per ply
    T_FUT_BASE, T_FUT_MUL,       // futility pruning
    T_SEE_QUIET, T_SEE_CAP,      // SEE pruning margins
    T_LMR_BASE, T_LMR_DIV,       // late move reductions, in hundredths
    T_HIST_DIV,                  // history influence on reductions
    T_SE_MUL,                    // singular margin per ply, in sixteenths
    T_ASP,                       // aspiration window
    T_QS_DELTA,                  // quiescence delta margin
    T_CORR_DIV,                  // correction history divisor
    T_THR_CORR,                  // threat-delta correction history weight, percent
    T_DRAW_AV,                   // draw aversion: centipawns per unit of predicted draw chance (needs a BST4 net)
    T_UNC_K,                     // pruning margins widened by this percent of predicted uncertainty
    T_SMALL_MARGIN,              // dual-net gate margin around [alpha, beta] to skip big net eval
    T_SMALL_GATE_BASE,           // learned gate: fixed margin floor (with a small net that has an uncertainty head)
    T_SMALL_GATE_K,              // learned gate: percent of predicted error added to the floor
    T_SPLIT_DEPTH,               // split-depth eval: 0=gate, >=1 uses SmallNN on non-PV qs / depth <= SplitDepth-1
    T_SMALL_SCALE,               // SmallNN output scale percent (e.g. 64 aligns 250-scale n6 to 160-scale threat net)
    T_GATE_DEPTH,                // max non-PV depth where the small-net gate may skip the big eval (0=off)
    T_GATE_WIN,                  // gate margin subtracted per unit of window width beyond 1 (cap 16)
    T_GATE_DPEN,                 // gate margin added per remaining depth (0=flat; was hardcoded 45, never active)
    T_COUNT
};

extern Tunable TUNE[T_COUNT];
#define TV(i) (TUNE[i].value)
bool setTunable(const char* name, int value);   // true if the name is a tunable
