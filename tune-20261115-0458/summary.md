# Tuning 20261115-0458

rounds so far: 2872 (5744 games)
| Constant | Start | Now | Change in steps |
|---|---|---|---|
| EvalScale | 100 | 88.4 | -1.5 |
| RfpMargin | 75 | 98.9 | +2.4 |
| FutBase | 90 | 119.7 | +2.5 |
| FutMul | 80 | 69.2 | -1.1 |
| SeeQuiet | 60 | 72.4 | +1.6 |
| SeeCap | 30 | 22.1 | -1.6 |
| LmrBase | 75 | 72.7 | -0.3 |
| LmrDiv | 225 | 192.8 | -2.1 |
| HistDiv | 9000 | 6907.3 | -2.6 |
| SeMul | 32 | 38.4 | +1.3 |
| AspDelta | 25 | 16.2 | -2.2 |
| QsDelta | 200 | 235.4 | +1.4 |
| CorrDiv | 256 | 347.8 | +3.1 |

Tuned values against the defaults (10+0.1):

    A vs B: +139 =550 -139  score 50.0% over 828 games
    Elo difference: -0  (95% interval -14 to +14)
    SPRT [0.0, 10.0]: LLR -1.02 (accept above +2.94, reject below -2.94)
    SPRT verdict: inconclusive

    options: EvalScale=88,RfpMargin=99,FutBase=120,FutMul=69,SeeQuiet=72,SeeCap=22,LmrBase=73,LmrDiv=193,HistDiv=6907,SeMul=38,AspDelta=16,QsDelta=235,CorrDiv=348
