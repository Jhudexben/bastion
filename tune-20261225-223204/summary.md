# Tuning 20261225-223204

rounds so far: 3016 (6032 games)
| Constant | Start | Now | Change in steps |
|---|---|---|---|
| EvalScale | 100 | 67.2 | -4.1 |
| RfpMargin | 75 | 40.0 | -3.5 |
| FutBase | 90 | 144.6 | +4.5 |
| FutMul | 80 | 36.1 | -4.4 |
| SeeQuiet | 60 | 52.8 | -0.9 |
| SeeCap | 30 | 34.1 | +0.8 |
| LmrBase | 75 | 96.2 | +2.7 |
| LmrDiv | 225 | 261.4 | +2.4 |
| HistDiv | 9000 | 8668.1 | -0.4 |
| SeMul | 32 | 17.1 | -3.0 |
| AspDelta | 25 | 10.1 | -3.7 |
| QsDelta | 200 | 138.9 | -2.4 |
| CorrDiv | 256 | 154.7 | -3.4 |
| ThrCorr | 0 | 113.8 | +4.6 |
| DrawAversion | 0 | 0.3 | +0.0 |
| UncertK | 0 | 7.9 | +0.4 |
| SmallGateMargin | 180 | 165.9 | -0.7 |
| SmallGateBase | 40 | 2.0 | -1.9 |
| SmallGateK | 150 | 230.9 | +3.2 |

Tuned values against the defaults (10+0.1):

    A vs B: +119 =620 -101  score 51.1% over 840 games
    Elo difference: +7  (95% interval -5 to +19)
    SPRT [0.0, 10.0]: LLR +0.65 (accept above +2.94, reject below -2.94)
    SPRT verdict: inconclusive

    options: EvalScale=67,RfpMargin=40,FutBase=145,FutMul=36,SeeQuiet=53,SeeCap=34,LmrBase=96,LmrDiv=261,HistDiv=8668,SeMul=17,AspDelta=10,QsDelta=139,CorrDiv=155,ThrCorr=114,DrawAversion=0,UncertK=8,SmallGateMargin=166,SmallGateBase=2,SmallGateK=231
