# Original ideas backlog ("Group 2")

End goal: a 3750-rated engine. For scale, the top of CCRL 40/15 in late 2026 is
about 3650, so the goal is above every engine that exists today.

Rule: an idea is merged only if it passes a no-regression SPRT on normal games
and, where it has one, its own benchmark. Anything else is shelved with its
result recorded. Novelty is not verified: some of these may have been tried
elsewhere.

Status: `todo`, `testing`, `merged`, `shelved`, `rejected` (on reasoning, untested).

## Draw knowledge and conversion

| ID | Idea | How it could hurt | Test | Status |
|---|---|---|---|---|
| D1 | Sealed Regions: prove a draw when the armies can never meet | Rare; cost of the check | Property test, fortress suite | merged |
| D2 | Textbook endgame draw scaling | Wrong in exceptions | Known positions | merged |
| D3 | Convertibility output: separate network output for "advantage cannot be won", trained first on tablebase contradictions | Mislabels hard wins as draws | Hold rate, SPRT | todo |
| D4 | Conversion play-outs: label big-advantage positions by whether a long play-out converts | Play-out failure is not proof | SPRT with D3 | todo |
| D5 | Automatic freezing: exact on-the-fly solving when only two or three pieces can move | Clock time | Fortress suite, SPRT with time budget | todo |
| D6 | Proof-aware transposition table: proven results are never overwritten | Bugs in proof status | SPRT | todo |
| D7 | No-progress reduction: reduce lines that shuffle with unchanged evaluation | Misses slow manoeuvres | SPRT | todo |

## Network and data

| ID | Idea | How it could hurt | Test | Status |
|---|---|---|---|---|
| N1 | Comparison training: pairs of end positions from the two best lines, penalised when ranked wrongly | Score scale drifts | Equal-data SPRT | todo |
| N2 | Disagreement mining: extra data where network and search disagree most | Skews the data | Equal-data SPRT | todo |
| N3 | Stability weighting: down-weight positions whose score changes a lot with depth (the opposite bet to N2; one experiment settles both) | Throws away useful hard cases | Equal-data SPRT | todo |
| N4 | Phase-dependent target mix: trust game results more in endgames, search scores more in middlegames | Small effect | SPRT | todo |
| N5 | Criticality output: predict where deeper search changes the result | Slower network | SPRT, extend-only | todo |
| N6 | Unequal-strength self-play: one side searches more, giving more decisive games | Results reflect the handicap, not the position | Equal-data SPRT | todo |
| N7 | Tablebase frontier data: over-sample positions one capture away from tablebase range | Over-weights endgames | SPRT | todo |

## Search

| ID | Idea | How it could hurt | Test | Status |
|---|---|---|---|---|
| S1 | Swindle tie-break: among equal moves, pick the one a conventional engine is likeliest to misjudge | None on true value if ties are exact | Hold rate | todo |
| S2 | Threat-keyed correction history: correction table indexed by which pieces are attacked | Table collisions | SPRT | todo |
| S3 | Criticality-driven extensions (uses N5): search deeper where the network expects surprises | Wasted time | SPRT | todo |
| S4 | Convertibility-aware move choice (uses D3): when ahead, prefer lines that keep winning chances alive | Wrong when D3 is wrong | SPRT, hold rate | todo |
| S5 | Zugzwang-aware null move: skip null-move pruning when the side to move has few safe moves | Less pruning | SPRT | todo |
| S6 | Small policy output for move ordering at important nodes | Cost per node | SPRT | todo |

## Rejected on reasoning

| Idea | Why |
|---|---|
| Full opponent-model search | Breaks alpha-beta pruning; plays bad moves on purpose if the model is wrong |
| Fifty-move counter as a network input | Teaches the engine to push pawns to reset the counter |
| "Door count" network inputs | Threat and pawn-pair inputs already carry most of this |
| Second checking search with different pruning | The time is better spent searching deeper |
| Small fast network before the big one | Stockfish tried a second small network and retired it in version 19 |
| Risk-seeking play against weaker engines | Helps rating lists only, not games against the strongest engines |

## Shelved after testing (see experiments/)

| Idea | Result |
|---|---|
| Continuation history | +2 Elo over 202 games, inconclusive. Re-test with the stronger network |
| Singular extensions | +16 Elo over 196 games, inconclusive. Re-test |
| Hand-weighted evaluation knowledge bundle | +4 Elo over 182 games, inconclusive. Superseded by the network |

## Log

- 2026-11-14, Bastion 0.5: search bundle merged after SPRT [0, 15] accepted at +97 Elo
  (+21 =47 -2 over 70 games, 10+0.1, against 0.4): continuation history (1 and 2 plies),
  capture history, pawn-structure correction history, singular extensions with multi-cut and
  negative extension, hash table use in quiescence, hash move preservation. Tested as one
  bundle, so the share of each part is unknown; constants are untuned.
- 2026-11-14: S2, S5, D6 and D7 implemented, each behind its own build switch (-DIDEA_S2 etc.).
  First look at all four together against 0.5: +2 =15 -7 over 24 games (about -73 Elo, range
  -164 to +8). Not merged. kaggle/jobs/idea_test.sh tests each one alone to find which hurts.
  D3, D4, D5, S1, S3, S4, S6 and all N ideas need a new network output or new training data
  and cannot be built into the engine by themselves.
- 2026-11-15, Bastion 0.5.1: stability-based time management merged. SPRT [0, 10] accepted at
  +50 (+55 =164 -21, 240 games, 10+0.1); with the earlier inconclusive 532 games (+16) the
  pooled estimate is about +26.
- 2026-11-15: own ideas S2 (-1), S5 (-10), D6 (-4), D7 (+4), each over about 520 games, all
  inconclusive; all four together rejected by SPRT at -6 over 816 games. None merged.
- 2026-11-15: SPSA, 2,872 rounds on 13 constants: tuned values scored exactly 50.0% over 828
  games against the defaults. Defaults kept; retune after the next network.
- 2026-11-15: network scale 160 against 250: -12 over 532 games. 250 kept.
- 2026-11-15: network format BST3 with 8 king buckets (horizontal mirroring) and width up to
  1024; accumulator cache for king moves. Verified bit-exact against the trainer's integer
  reference (widths 64 and 1024, worst-case weights) and with an ACC_CHECK debug build that
  compares every incremental update with a full rebuild. Speed with random 1024 nets:
  flat 1024 about -15 to -25%, king buckets 1024 about -30%, against the 512 net.
- 2026-11-16, Bastion 0.6: network n4 (512, 1.23 billion Leela positions): +37 over 400 games.
- 2026-11-16: run B (king buckets, 1024, extra outputs trained jointly): -103 over 400 games. Rejected.
- 2026-11-16: run C (king buckets at 512): +14 over 600 games (-1 to +30); SPRT running.
- 2026-11-16: run D (extra outputs at 512, trained jointly): validation 0.01556 against 0.01525,
  so joint training hurt the main score. Extra outputs now trained on a detached hidden layer.
- 2026-11-17, Bastion 0.7: network n5 = run C (king buckets, 512). SPRT [0, 10] accepted:
  +162 =457 -113 over 732 games, +23 (+8 to +39) against n4.
- 2026-11-17: run E (king buckets 512, extra outputs on a detached layer): validation 0.01517,
  the best so far, so detaching fixed run D's problem. Game test and option tests queued.
- 2026-11-17: run E against n5: +2 over 600 games (-13 to +18): detached extra outputs cost nothing.
- 2026-11-17: DrawAversion=30 and UncertK=100 with run E's network: both rejected by SPRT
  [0, 10] (-7 over 936 games and -10 over 828 games). Not used. The outputs stay available
  for other uses (time management, Lichess draw decisions).
- 2026-11-17: pure generation 2 (king buckets 512, 68.6M own positions): Stockfish 8 26.5%,
  Stockfish 11 21.0% (about 3220), below generation 1 (about 3280). Too little data for king
  buckets. Next: plain 512 on all 90M pure positions.
- 2026-11-18: Bastion 0.7 against Stockfish (200 games each, 10+0.1): Stockfish 8 61.3% (3439),
  Stockfish 11 50.7% (3499). About 3470.
- 2026-11-18: pure generation 3 (plain 512, 90.1M own positions): Stockfish 8 49.2% (3353),
  Stockfish 11 29.0% (3338). About 3345, up from about 3280 (generation 1).
- 2026-11-21: SPSA for 0.7 (15 constants): tuned values -1 over 848 games. Defaults kept.
- 2026-11-21: third Leela batch, 610M positions (1.84 billion in total).
- 2026-11-22: pure generation 4 (137M own positions): Stockfish 8 49.5% (3356), Stockfish 11
  38.5% (3413), about 3385.
- 2026-11-23, Bastion 0.8: network n6 = main round 3 (king buckets 512, extra outputs, 1.84
  billion Leela positions, validation 0.01478). SPRT accepted: +142 =508 -98 over 748 games,
  +20 (+6 to +35) against n5.
- 2026-11-23: Bastion 0.8 against Stockfish (200 games each): Stockfish 8 61.8% (3443),
  Stockfish 11 47.0% (3473). About 3460, level with 0.7 within the error of 200 games.
  A 1,000-game run against both full anchors is queued to measure it precisely.

- 2026-11-28: GitHub reconnected (collaborator access). Bastion 0.8 against full Stockfish, 1,000 games
  each (10+0.1): Stockfish 8 65.1% (3467), Stockfish 11 54.1% (3523). About 3495.
- 2026-11-28: search-side work that needs no training (Group 3), each behind its own switch:
  Lazy SMP (Threads option, shared table, helpers skip depths; thread-local accumulator cache),
  TT (two-way buckets with ageing and no overwrite of much deeper results), TE (hash score as
  evaluation when its bound agrees), RZ (razoring), PC (ProbCut, margin 170, depth 5+), HP
  (history pruning at depth 4 or less). 40-game smoke runs at 3+0.03 on two cores, each alone
  against the current engine: TT +26, TE +9, RZ -44, PC +17, HP 0 (all inside the error); all five
  together -127 over 40 games, so the combination or one part may be wrong. Full SPRTs queued.
  2 threads reached depth 23 against 22 for 1 thread in 8 seconds.
- 2026-11-28 (full SPRTs, 10+0.1): SMP2 +52 (148 games) ACCEPTED, SMP3 +82 (86 games) ACCEPTED, so the
  bot now runs 3 threads. TT -32, TE -62, RZ -28 REJECTED. PC -6 and HP +4 inconclusive (neutral,
  not merged). The quick two-core smoke tests were misleading for TT and TE.
- 2026-11-28: pure generation 5 trained (self-g5-s400, plain 512, val 0.00764). Tested next.
- 2026-11-29: hash debugging. Measured nodes to reach depth 12 over a 70-position game. The
  "keep a much deeper result" rule in TT cost about 13% more nodes (bounds that fail to cut get
  re-searched again and again): that is the main cause of TT -32. Without it, replacement makes no
  measurable difference at 10+0.1, because the table is never under pressure at that clock; it can
  only matter at long clocks. New TT2: classic two-tier bucket (deep slot + always-replace slot).
- 2026-11-29: TE bug found. Quiescence entries store the raw stand-pat score, so using them as the
  evaluation undid the correction history whenever the correction pointed the other way. TE2 uses
  only entries from real searches (depth 1+). Both queued for SPRT.
- 2026-11-29: bot oversubscribed: 2 games at once x 3 threads (+ pondering) on 4 cores. Threads now
  default to cores / games (2 each).
- 2026-11-29: opening-book data check: 407 standard bot games, 369 distinct 16-ply lines, only 2 of
  367 same-opponent pairs repeated 16 plies, no repeated losses. A self-learning book has almost
  nothing to learn yet and no opponent is exploiting determinism, so it is parked.
- 2026-11-29: label quality of the pure data. Self-play labels come from 3,000-node searches.
  Re-searching the same positions at 3,000 nodes moves the score by 48 cp on average (27% of
  positions by 50+): the labels carry about 50 cp of noise. At 30,000 nodes the mean change is
  72 cp (35% by 50+). New "bastion relabel" command and relabel job (pure: p4 net, no outside
  engine) writes deep-* and twin orig-* files; train.sh then fine-tunes g5 on each (DEEP_N), so the
  deep-label network has an exact control trained on the same positions.
- 2026-11-29: Stockfish 17.1 (120k nodes) over all 68 standard losses and 60 draws of the bot.
  47 of 68 losses had no single decisive error (slow squeeze; median opponent 2860 on Lichess).
  21 had one (18 in the middlegame, median ply 70); in 13 of them Bastion's own score did not see
  it. In 60 draws Bastion never had a 2-pawn edge (median best edge +0.3): draws are not missed
  wins. Eval bias against Stockfish: +31 cp optimistic with 21+ pieces, -45 with 11-20, -77 with
  10 or fewer (scales differ, so treat the sign trend, not the size). Conclusion: the weakness is
  positional judgement, i.e. the network, not tactics or search.
- 2026-11-29: on 1,566 main-net self-play positions: static eval vs Bastion 20k-node search corr
  0.75; static vs Stockfish 20k corr 0.56; Bastion 20k vs Stockfish 20k corr 0.70. New DAgger job:
  positions from Bastion's own games, labelled by Stockfish 17.1 WDL (converted to the 400 scale),
  sfall (all) and sfhard (disagreement >= 0.12 expected score, about 45%). Fine-tune n6 on each.
- 2026-11-29: rating-based contempt: UCI_Opponent (sent by lichess-bot) gives the opponent's rating;
  contempt = Contempt + RatingContempt x (OwnRating - opponent) / 100, capped. Bot: 15 + 10 per 100
  points (55 against a 2400 bot, -15 against 3100). Lichess only; judge it on Lichess results.
- 2026-11-29: learn_games job: 5,275 critical positions from the bot's 408 standard games (evaluation
  fell 0.6+ within 3 own moves, or lost games after move 10); short self-play from each (datagen now
  takes a start-position file); relabelled at 30k nodes; deep-crit with orig-crit control.
- 2026-11-29: threat inputs started (docs/THREATS.md): feature extractor done, 24 active features per
  middlegame position, 0.57 us per position. Trainer and engine support next.
- 2026-12-19: results branch review. feat/dual-net-gate SPRT ACCEPTED at 10+0.1 (+23, +8..+38,
  784 games) but REJECTED at 30+0.3 (-144 on only 56 games; the run was cut short, so that number
  is noise-level evidence, not a verdict). Three re-runs are RUNNING in Kaggle as of 2026-12-12:
  sprt-dual-net-10s, sprt-dual-net-vs-n6-10s, sprt-dual-net-vs-n6-30s. Do not merge or touch the
  bot until those finish.
- 2026-12-19: threat-train (ACDE, full length) finished: 3,774.7M seen, val 0.01446, best loss to
  date. Timed test vs n6: -149 Elo (the 22x slow recomputation path eats everything). Equal-node
  tests with FixedNodes: s160 +80 (+47..+114), s250 +17, s400 +35. The network is stronger per node;
  the incremental accumulator update is the gate. branch_check THR2 numbers: tACDE bench nps
  206k vs plain 536k (2.6x cost); if incremental brings it near parity, +80 equal-node becomes a
  real timed gain.
- 2026-12-19: feat/corr-nonpawn SPRT REJECTED (-3, -12..+7, 1484 games). Policy distill inconclusive
  (+3, -7..+12, 1456 games). rating_mt at 2 threads: SF8 65.4% (unchanged from 1 thread), SF11
  48.2% (up from ~36% at 1 thread) - Bastion scales better than SF11 at 2 threads. Bot threads-3
  restart queue file was CANCEL_ACKNOWLEDGED, never ran; the bot is still on the old setting and
  likely offline (last lichess run 2026-12-11-160543).
