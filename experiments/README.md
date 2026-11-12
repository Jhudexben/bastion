# Shelved experiments

Patches that were built and tested but did not reach an SPRT verdict with the
games we could afford. They are not merged. Re-test with more games before use.

| Patch | Games | Result vs 0.2 | Status |
|---|---|---|---|
| continuation_history.patch | 202 | +2 Elo (-33 to +36) | Inconclusive |
| singular_extensions.patch | 196 | +16 Elo (-16 to +48) | Inconclusive |
| eval_knowledge_bundle.patch | 182 | +4 Elo (-37 to +45) | Inconclusive |

Both are standard techniques in strong engines and are expected to help at
longer time controls, but that is not shown here.

The evaluation bundle adds refined passed pawns, connected pawns, outposts,
bad bishops, open files near the king and threat terms, all with hand-chosen
weights. It was at -57 after 86 games and +4 after 182, which shows how noisy
small samples are. These terms should be re-introduced with weights fitted
from game data instead of chosen by hand.
