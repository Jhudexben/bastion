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
    T_DRAW_AV,                   // draw aversion: centipawns per unit of predicted draw chance (needs a BST4 net)
    T_UNC_K,                     // pruning margins widened by this percent of predicted uncertainty
    T_SMALL_MARGIN,              // dual-net gate margin around [alpha, beta] to skip big net eval
    T_COUNT
};

extern Tunable TUNE[T_COUNT];
#define TV(i) (TUNE[i].value)
bool setTunable(const char* name, int value);   // true if the name is a tunable
