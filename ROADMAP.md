# Bastion Roadmap & Architecture Status

Living reference for Bastion's current strength baseline, verified incremental threat-NNUE milestones, stacked feature branches, active Kaggle runs, and staged engineering roadmap.

---

## 1. Current Baseline & Verified Milestones

* **Baseline `bastion-n6.nnue` (`512` hidden, `IB=8`, `B=8`):**
  * Implied strength (`rating_mt-20261211-014032`, 2-thread anchors): **~3470–3481 CCRL 40/15** (`65.4%` vs full Stockfish 8, `48.2%` vs full Stockfish 11).
  * Plain search speed: ~723k NPS on Kaggle VM; **500k–669k NPS** locally (WinLibs GCC 16.2 / WSL2 GCC 13.3 on i5-5200U).
* **`leela-tr-s160` (`RUN=train_threats-20261211-014611`, `tACDE` threats):**
  * **FixedNodes (`20,000` nodes, 240 games vs `bastion-n6.nnue`):** **+80 Elo** (`+96 =102 -42`, `61.3%` score, SPRT `[0, 15]` PASSED at `LLR +4.02`).
  * **Timed `10+0.1` (`net_test_threats-20261211-203258`, 200 games):** **-149 Elo** (`+7 =105 -88`, `29.8%` score) — up **+392 Elo** from the old from-scratch `-541 Elo` baseline, with the remaining gap caused by the ~2.8x NPS cost of updating `ThreatAcc` on every evaluated node.
* **Incremental Threat Accumulator (`main`, `bd64dc4`..`9555d65`):**
  * Integrated `src/threats.*` and `src/threatnet.*` directly into `src/` and `Makefile` (idempotent no-op for `tools/threat_apply.py threats`).
  * Verified **0 mismatches across 8.8M+ nodes** under `-DACC_CHECK` (`A`, `ACDE`, `ABCDE`, en passant, promotions, Chess960 castling, and `>120` feature `cap` fallback) and **8 / 8 `EXACT`** in `tools/threat_selftest.py`.
  * Achieved **7.38x speedup** on `bench` (`23,786` → `175,609` NPS locally) with **0 regression** on plain `bastion-n6.nnue`.
  * Fixed Windows x64 MinGW GCC 16 AVX2 stack alignment (`alignas(32)` removal + `-Wl,--stack,8388608 -static`), and added `SMALL_RUN` / `SMALL_NET` support to `kaggle/jobs/branch_sprt.sh`.

---

## 2. Stacked Feature Branches on `origin`

All feature branches keep **all `tACDE` threat groups intact** and stack cleanly in order:

1. **`feat/corr-nonpawn`** (`f85c964`, branched from `main`) — **Stage A: Pawn + Non-Pawn Correction History**
   * Incremental `pawnKey` and `nonPawnKey[2]` in `Board` (`src/position.h`, `src/position.cpp`), verified over `5.4M+` `-DACC_CHECK` `bench` + `perft 4` nodes (0 mismatches).
   * `corrPawn[2][16384]` + `corrNonPawn[2][2][16384]` in `Searcher` (`src/search.h`, `src/search.cpp`), reducing `bench` nodes by **-7.1%** (`207,395` → `192,602`).
   * **Active Kaggle Run:** `anietieben/bastion-20261211-2215-sprt-corr-nonpawn` (`RUNNING`).

2. **`feat/dual-net-gate`** (`d6b6068`, branched from `feat/corr-nonpawn`) — **Stage B: Dual-Net Fast/Big Eval Gate**
   * `SmallNN` (`H <= 128`, plain PSQT, AVX2 + scalar fallback) in `src/smallnn.h` / `src/smallnn.cpp`, `SmallEvalFile` UCI option + auto-load `<exe>.small.nnue`, and `SmallGateMargin` (`180` cp default).
   * Decoupled `smallOk` lazy accumulator in `Position` (`512` bytes) so `qsearch()` stand-pat and non-PV `search()` nodes (`depth <= 3`) skip `ThreatAcc` (`Threats::diff` + `ThreatNet::applyDelta`) when `SmallNN` clears `[alpha - margin, beta + margin]`. Skips `corrPawn`/`corrNonPawn` updates when `usedFast == true`.
   * Added `-Wa,-muse-unaligned-vector-move` under `Windows_NT` in `Makefile`.
   * **Active Fast-Net Training Run:** `train-20261211-213655` (`anietieben/bastion-20261211-2235-train-small128`, `RUNNING` on `1838.3M` Leela positions, `cuda` selftest passed).

3. **`feat/nnue-thr2-train`** (`1d1daf0`, branched from `feat/dual-net-gate`) — **Stage D: `THR2` `int8` Threat Table & Trainer Upgrades**
   * `THR2` (`int8_t` rows quantized at `QA / 4 = 63.75`, `wtScale = 4` bit-shift `<< 2`), halving the `tACDE` threat table from `12.68 MB` to `6.34 MB` while staying backwards-compatible with `THR1` (`leela-tr-s160.nnue`).
   * **+27.3% NPS over `THR1`** locally (`151,178` → `192,409` NPS on `n6-tACDE`, ~8.1x over original from-scratch `tACDE`), with 8 / 8 `EXACT` in `tools/threat_selftest.py` and 0 mismatches across `1.44M` `-DACC_CHECK` nodes.
   * `tools/train_gpu.py`: Virtual Threat Feature Factorization (`wt_a_type` `(12, 12, H)` for Group A, `wt_e_type` `(12, 2, H)` for Group E, folded into `wt` at export time) + Power-2.6 WDL loss (`--loss-pow 2.6`).

4. **`feat/dataset-and-policy`** (`c8f2076`, branched from `feat/nnue-thr2-train`) — **Stage C: Superior Dataset Pipeline & Lc0 Policy Move Ordering**
   * `bastion harvest` (`src/main.cpp`, `Searcher::pvLeaf` in `src/search.cpp`): harvests quiet PV leaves from Lc0 shards, allocates 2x nodes on endgames (`popcount <= 12`), filters tactical disagreements (`|wdl_lc0 - wdl_search| > 0.35`), and blends `0.65 * wdl_search + 0.35 * wdl_lc0`.
   * `--eg-oversample` in `tools/train_gpu.py` `Chunks` (oversamples `popcount <= 12` records after threat extraction).
   * `tools/distill_policy.py` + `src/policy.h` (`QuietPolicy[6][64][64]`, `POL1` binary, `PolicyFile` UCI option / `<exe>.policy` auto-load) for Lc0 quiet move ordering in `Searcher::scoreMoves()`.
   * Updated `kaggle/jobs/relabel.sh` (`MODE=harvest`, `RUN`/`NET`, `SMALL_RUN`/`SMALL_NET`) and `kaggle/jobs/selfplay.sh` (`NODES=15000`, `RUN`/`NET`, `SMALL_RUN`/`SMALL_NET`).

---

## 3. Step-by-Step Execution & Testing Order

- [ ] **Step 1 — Verify & Merge Stage A (`feat/corr-nonpawn`):**
  * Check `origin/results` for `bastion-20261211-2215-sprt-corr-nonpawn`.
  * Once SPRT `[0, 10]` passes, merge `feat/corr-nonpawn` into `main` and rebase/merge `main` into `feat/dual-net-gate`.

- [ ] **Step 2 — Queue & Run Stage B Dual-Net SPRT (`feat/dual-net-gate`):**
  * Once `train-20261211-213655/nets/leela-small-s160.nnue` appears on `origin/results`, push both queue files below to `kaggle/queue/` on `main`:
  * **Test 1 (`10+0.1` bullet SPRT `[0, 10]`):**
    ```json
    {"job": "branch_sprt", "env": {"BRANCH": "feat/dual-net-gate", "RUN": "train_threats-20261211-014611", "NET": "leela-tr-s160", "SMALL_RUN": "train-20261211-213655", "SMALL_NET": "leela-small-s160", "TC": "10+0.1", "ELO0": "0", "ELO1": "10", "GAMES": "5000", "HOURS": "10.5"}}
    ```
  * **Test 2 (`30+0.3` blitz scaling check, 120 games):**
    ```json
    {"job": "branch_sprt", "env": {"BRANCH": "feat/dual-net-gate", "RUN": "train_threats-20261211-014611", "NET": "leela-tr-s160", "SMALL_RUN": "train-20261211-213655", "SMALL_NET": "leela-small-s160", "TC": "30+0.3", "ELO0": "0", "ELO1": "15", "GAMES": "120", "HOURS": "10.5"}}
    ```

- [ ] **Step 3 — Merge Stage B + Stage D (`THR2`) & Deploy Live on Lichess:**
  * Merge `feat/dual-net-gate` and `feat/nnue-thr2-train` into `main`.
  * Deploy `leela-tr-s160` + `leela-small-s160` via `lichess.sh` (`RUN`, `NET`, `SMALL_RUN`/`SMALL_NET` or `bastion.small.nnue`).

- [ ] **Step 4 — Merge Stage C & Test Lc0 Policy Move Ordering:**
  * Merge `feat/dataset-and-policy` into `main`.
  * Run `tools/distill_policy.py` on Lc0 `.gz` shards to produce `bastion.policy` and SPRT-test `[0, 10]` against un-guided `scoreMoves()`.

- [ ] **Step 5 — Run Next-Gen Dataset & `THR2` Training Pipeline:**
  1. Harvest & hybrid-relabel Lc0 shards (`relabel.sh` with `MODE=harvest`, `HARVEST_NODES=8000`, `NODES=25000`, `WDL_GAP=0.35`, using `leela-tr-s160` + `leela-small-s160`).
  2. Generate self-play data (`selfplay.sh` at `NODES=15000` with `leela-tr-s160` + `leela-small-s160`) and mix 50% relabeled Lc0 + 50% self-play.
  3. Train next-gen `THR2` threat network (`train_threats.sh` with `THREATS=ACDE`, `THR2=1`, `LOSS_POW=2.6`, `--eg-oversample 2`, exporting scales `110 130 145 160`) plus matching `H=128` fast network on the same superior dataset.

- [ ] **Step 6 — Final Anchors & `v1.0` Release:**
  * Benchmark next-gen Bastion (`rating_mt.sh` against Stockfish 11 / 12 / 13).
  * Package static Windows x64 `v1.0` binary (`mingw32-make -j4 EXE=bastion-v1.0.exe`) for CCRL submission.

---

## 4. Long-Term Frontier Roadmap (3600+ CCRL Push)

* **Wider Sparse Layer Stacks (`1024–1536` hidden) + `PP_3Wide` / Pairwise Features + AVX-512 VNNI:** Scale L1 capacity with Finny/King-bucket caching and pairwise/quadratic hidden interactions (`L1 -> L2 -> L3`).
* **Dynamic WDL / Sharpness Contempt:** Use predicted draw/uncertainty heads (`BST4` head 0/1) to adapt contempt and pruning margins dynamically by game sharpness and opponent rating.
* **Policy-Guided Fractional Search Extensions:** Extend promising quiet/tactical lines using distilled policy + continuation history confidence (`ext` fractional plies).
* **Adversarial Weakness-Mining Self-Play:** Target opening/endgame positions where `SmallNN` vs `ThreatNet` or search vs static eval diverge most (`minGap` / DAgger loop) for continuous retraining.
