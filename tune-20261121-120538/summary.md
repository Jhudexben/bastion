# Tuning 20261121-120538

rounds so far: 2988 (5976 games)
| Constant | Start | Now | Change in steps |
|---|---|---|---|
| EvalScale | 100 | 104.0 | +0.5 |
| RfpMargin | 75 | 69.4 | -0.6 |
| FutBase | 90 | 61.2 | -2.4 |
| FutMul | 80 | 77.3 | -0.3 |
| SeeQuiet | 60 | 64.5 | +0.6 |
| SeeCap | 30 | 37.0 | +1.4 |
| LmrBase | 75 | 61.2 | -1.7 |
| LmrDiv | 225 | 245.7 | +1.4 |
| HistDiv | 9000 | 8024.0 | -1.2 |
| SeMul | 32 | 27.5 | -0.9 |
| AspDelta | 25 | 22.4 | -0.7 |
| QsDelta | 200 | 213.2 | +0.5 |
| CorrDiv | 256 | 285.5 | +1.0 |
| DrawAversion | 0 | 16.6 | +2.8 |
| UncertK | 0 | 34.2 | +1.7 |

Tuned values against the defaults (10+0.1):

    A vs B: +114 =617 -117  score 49.8% over 848 games
    Elo difference: -1  (95% interval -13 to +11)
    SPRT [0.0, 10.0]: LLR -1.61 (accept above +2.94, reject below -2.94)
    SPRT verdict: inconclusive

    options: EvalScale=104,RfpMargin=69,FutBase=61,FutMul=77,SeeQuiet=64,SeeCap=37,LmrBase=61,LmrDiv=246,HistDiv=8024,SeMul=27,AspDelta=22,QsDelta=213,CorrDiv=286,DrawAversion=17,UncertK=34
