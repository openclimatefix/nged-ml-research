# Experiment 777: Opus code review of the fit-side code (commit 6e69de73b)

**Verdict: not ready to run.** One blocker stops arms C and F at the second refit, and seven major
findings must be fixed or recorded as approved departures before any fit:

- the quantile quadrature is wrong where a mixture component is narrow;
- the quantile step alone would use most of the GPU stop line;
- the pair projection refuses every pair;
- the known-answer test departs from the plan in its bars;
- the review-gate check is weaker than the plan requires;
- arm F's inputs can be overwritten behind finished fits;
- the margin known answer tests nothing new.

The look-ahead rules, the seed pairing, the per-row loss, and the output folders are right. The
reviewer read every file listed at the end, ran `ruff`, `ty`, the quadrature and capacity self-tests,
and a Monte Carlo check, and verified PM30's predictions under the upgraded dependencies. No GPU fit
was run.

## Blocker

**B1. Arms C and F crash at refit 2 with `KeyError: 'location'`.** `e00777_fit.py:673` calls
`previous_location` for every capacity arm. That function reads
`history["parameters"]["location"]` (`:501`), but arm C's history holds only `spread`
(`e00777_quadrature.py:199-207`) and arm F's holds `{}` (`e00777_fit.py:332`). The reviewer
reproduced the error on the CPU with both history shapes. The smoke test fits one refit, so it
cannot catch this, and refit 1's GPU time would be spent before the crash. **Fix:**
`warm = previous_location(...) if arm in paths.LEARNED_LOCATION_ARMS else None`, then add a CPU
synthetic run of every capacity arm over two refits to the smoke phase.

## Major

**M1. The quadrature quantiles are inaccurate where a component is narrower than y × spread.** The
code is `e00777_quadrature.py:313-348`, and part 1's `quadrature_quantiles` has the same fault, so
the test "match part 1 to 1e-6" passes. A Monte Carlo run with 2 million draws per row checked one
narrow component centred at 0.6. The table shows each quantile's largest gap from the Monte Carlo
CDF and from the Monte Carlo quantile.

| Component sd | Spread | Largest CDF gap | Largest quantile error (fraction of capacity) |
|---|---|---|---|
| 0.0025 | 0.1 | 0.044 | 0.017 |
| 0.0025 | 0.05 | 0.037 | 0.006 |
| 0.01 | 0.1 | 0.021 | 0.006 |
| 0.03 or wider | any | 0.0007 or less | 0.0003 or less |

At a component standard deviation of 0.01 or more with a spread of 0.05 or less, the error is
under 0.0003. The loss is correct: over 73 points, the gap between the quadrature likelihood and
its Monte Carlo estimate had a largest |z| of 2.29 and a mean z of 0.008. Narrow components sit on
the clear-day plateau, which is exactly where the believability share B is read, so arms C, D, F
and control PD are exposed. **Fix:** in the CDF, apply the loss's switch to each component: where
sd_k < y e^-loc spread, put the nodes on Z and use the closed-form log-normal CDF
Phi((ln y - ln z - loc) / spread). Add a Monte Carlo CDF test (gap at most 1e-3) to
`e00777_quadrature.py`.

**M2. The quantile step alone needs about 13 GPU-process-hours, against the plan's 0.17 to 0.34
per arm.** `scaled_quantiles` takes 21 s per 20,000 rows on one thread. A PM30 refit has 125,114,
185,166, or 252,550 target rows, so one seed over the three refits takes about 590 s. The step runs
inside the `gpu_fit` block (`e00777_fit.py:653-711`) while the fit process holds the GPU. Over 20
seeds that adds about 3.3 hours to arm C, 3.3 to arm F, and 6.6 to arm D (whose run also computes
PD's table). Arms D and C run last, so they would hit the 15.0 stop line. **Fix:** either run the
bisection in `torch` on the GPU, or save the mixture arrays, release the GPU, and run the quantiles
in CPU workers. CPU workers would put the CPU total near 23 core-hours, against a line of 16. Send
the manager the new projection before the fits start.

**M3. `e00777_ledger.py` would refuse every pair.** Lines 30-38 project a full fit from the smoke
ledger as `seconds / (train_rows × epochs)`, taking the largest rate over the smoke fits. The smoke
fits run one epoch on one farm, so fixed costs dominate their seconds: the first fit's CUDA
start-up, writing the state file, and the prediction step, which grows with the target rows rather
than the training rows. Multiplied by 1.2 to 1.5 million training rows and 20 epochs, that rate
projects tens to hundreds of hours a pair, and `project` exits with code 8. **Fix:** record the
training seconds per epoch and the prediction seconds per target row separately. Project from
those two rates, leaving out the first fit of each process.

**M4. The known-answer test departs from the plan on gating points.**

- **Bar 2 is an average, not a per-farm limit.** `e00777_capacity_known_answer.py:386-388` passes
  bar 2 when the mean over farms is at most 1 false step a year; the plan requires it "at every
  tested farm".
- **The stride decides which farms are tested.** `--stride 3` (`e00777_phases.sh:161`) keeps every
  third start day (`:148`), and the 10-start-day minimum applies after striding (`:199`). The plan
  uses every update day, so the stride changes which farms are tested, and therefore bar 1 and
  which farms are active.
- **The 15-update-day rule is off by one.** `:148` allows starts with only 14 update days after
  them.
- **Bar 4 stops early.** Bar 4 truncates the real series at 2025-10-31 (`:297`, `:313`), where the
  plan says to run it to 2026-06-30.
- **Three scenarios are planted at the wrong starts.** The slow fall, commissioning, and outage are
  planted at every start, not as the plan specifies.
- **The winter-hold coverage uses calendar months.** It reads November to February, where the plan
  reads days with no update day in the last 90 days.
- **The smoke run may stop here.** The smoke run's `--stride 10` may leave every farm under 10
  start days, which raises `ValueError` at `:355`.

**Fix:** match the plan, or get each departure approved and recorded before any number exists.

**M5. The review gate is weaker than the plan requires.**

- **An empty marker passes.** `require_marker` (`e00777_common.py:383-400`) accepts an empty or
  partial marker.
- **The marker cannot hash the frozen tolerances.** The check resolves names only under `CODE_DIR`,
  so it cannot hash `frozen_tolerances.json`, which the plan's fit marker must record.
- **No fit checks the frozen tolerances.** No fit refuses to start when `frozen_tolerances.json`
  is missing.

**Fix:**

- require every `e00777_*.py` file and `e00777_phases.sh` to be listed in the marker;
- accept paths relative to the data folder;
- in `e00777_fit.py`, refuse a fit outside the smoke test unless the frozen tolerances exist.

**M6. Arm F's inputs can be overwritten behind finished fits.** `write_parquet` and `write_json`
overwrite five outputs without a claim: `saturation.parquet`, `update_days.parquet`, `gates.json`,
and `rows/refit=*.parquet` (`e00777_capacity.py:612-614, 1031, 1060`), and `identifiability/*.json`.
Arm F's stamp (`e00777_fit.py:609-612`) does not hash the rows files, so a rerun of the `estimates`
phase changes arm F's inputs while the finished fits are skipped as done. Arms PA and PB also
overwrite their tables (`e00777_predict_pb.py:211, 228`). **Fix:** claim and stamp these files,
and add `files_digest` of `rows/` and `gates.json` to arm F's stamp options.

**M7. The margin known answer is tautological.** `check_margin_identity` (`e00777_fit.py:504-531`)
calls 745's `fit_and_predict` twice on the same rows. The only difference between the calls is
`scaled / 1.0`, so the check shows determinism and nothing about arm TA's path: the division by
m_r and `mw_table` with `unit_mw`. The check is also missing from the GPU ledger. **Fix:** run the
script's own arm TA branch (`:663-671` with `mw_table`) at a margin of 1.0, and compare its MW
table with 745's `fraction × new_mw`. Assert `check_cap` in the fit itself as well.

## Minor

1. **The anchor gate and bar 5 read different data from the plan.** Both estimate at O = d, so the
   estimate reads update days up to d - 3 (`e00777_capacity.py:885, 950`); the plan's text says the
   origin is three days before the day. Align the code, or record the departure.
2. **The activity share counts the wrong rows.** The share counts origin-days and includes July
   origins (`:1006-1008`), where the plan counts headline rows.
3. **An update day also requires power above 0** (`:364`). The plan does not say so; state it.
4. **m_ref has no per-refit assert.** Only the threshold is asserted (`:1046-1049`); the plan asks
   for both.
5. **A crash can strand PD and PE.** Their tables are written after the main stamp
   (`e00777_fit.py:737-740`), so after a crash between the two writes, a rerun skips them.
6. **Two codes are folded together.** In `e00777_phases.sh` `step` and `pair`, a Python exit 5 (a
   hash mismatch) is reported as 3.
7. **The ledger file has another name.** It is `gpu_ledger.csv`, where the plan names
   `time_log.csv`; record this in the write-up.
8. **The zero-spread known answer passes in 64-bit only.** At 32 bits the gap is 3.7e-5, above the
   1e-5 tolerance; record this.
9. **A stale failure record sits in the real data folder.**
   `failures/e00777_capacity_20261209T102752_609550.json` comes from an earlier selftest.
10. **The input stamps are not checked.** `load_frame` skips 745's check that each input file has
    a stamp.
11. **Two repeat fits are missing from the smoke phase.** `use_deterministic_algorithms(...,
    warn_only=True)` only warns, so the plan's two repeat smoke fits are needed, and they are not
    in the phases script.
12. **The smoke test misses two paths.** It does not run `e00777_identifiability.py --stage
    select|compare` or a second refit.

## Verified as right

- **Look-ahead.** Training needs `time < refit - 1 d` and `init_time < refit` (asserted), the
  stopping window ends before the refit, and targets start at the refit. `capacity_before` reads
  power before the refit (asserted), and the threshold windows end at r - 3 d (asserted). Arm F's
  estimate at each origin reads update days up to O - 3, asserted per row in `rows_for` and
  `attach_f`.
- **Cleaned power.** `nged_data.cleaning.flag_nged_power` has one point-wise rule,
  `substation_zero`, which does not apply to generators, so the cleaning reads no later data.
- **Loss and seed pairing.**
    - The loss is right: the per-row likelihood, arm E's exact density, the prior divided by N, the
      second AdamW group with weight decay 0, and the stored-epoch rule copied from 742.
    - Seed pairing holds: `manual_seed`, then `MixtureHead`, then fixed parameters, with the same
      batch order as 742.
    - Products with the one-hot matrix replace the gathers in the backward pass.
- **The arms' quantile formulas.** PD is min(SZ, 1) and PE is min(e^lambda max(q, 0), 1). Arm E
  is e^lambda times the clamped quantile, and TA's unit is m_r × `capacity_before`.
- **Output folders.** Every write goes to 777's folder. Nothing calls `e00745_solar_fit.main` or
  any other experiment's `guarded_main`.
- **Phase script.** Each phase stops without its marker (exit 5), and the failure, GPU-busy, query,
  stop-line, and load-wait exits are 3, 4, 6, 8, and 9. Every Python process runs in a scope capped
  at 16 GB with no swap, and the BLAS libraries get one thread. The code uses no multiprocessing.
- **Shared ledger.** The stop line and the warning work across two processes under `flock`, and
  each process stops before its next fit.
- **Checks.** `ruff` and `ty` are clean. The quadrature self-test (4 passes) and the capacity
  self-test pass.
- **CAMS file.** Its site labels are pv_sites' A to F, and its times are period-ending, as the code
  assumes.

## What the later phases must satisfy

- **Frozen tolerances.** Freeze the CRPS and B standard deviations from PM30's seed draws, with
  sqrt(30/29) and 4·sqrt(2), before the first fit. The fit marker hashes the file (see M5).
- **Reproduction.** Compare R2 with PM30 at every row and level. A miss of more than 3 sd stops
  the run and goes to the manager.
- **Export.** 745's `served_solar` defaults to 4 refits and a full year. Use the three headline
  refits and rows. Clamp the arms' night rows the same way.
- **Score.** The score must:
    - assert row by row that `init_time` is 00 UTC on the origin's day and at least 9 h before the
      12:00 origin, for every arm and for K_ens;
    - assert 434,600 headline rows and 477 farm-days;
    - use 745's joint bootstrap exactly (2,000 seed draws, 40,000 block resamples, inflation,
      centring, 35 resamples a tail), with block sums for B, T, and q01, and per-farm draws;
    - build PA from R2 inside each draw;
    - run the block controls (at least 6 blocks);
    - print every verdict mapping, with the TA-against-PB margins and half-widths;
    - print K1-L and the real-loss farm-months;
    - print the not-converged and at-bound flags, the smallest component sd per arm, and the
      update-day counts;
    - stream scoring one group at a time, inside a memory cap.
- **Charts.** Use part 1's private labels. Keep Figures 7 and 8 private. Encode every legend glyph
  to match its mark.
- **CAMS extension and deliverable.** Freeze every parameter first. The deliverable starts on
  2019-09-01, not 2025-11-01, as `write_deliverable` has it now. It holds the median over the stored
  effective capacity, the date of the last step, the active flag, and the "now" value at the latest
  refit.
- **Smoke test of the whole chain.** It must also time prediction separately (M2, M3).

## SHA-256 of every file read

```text
d606bacd00eaefc52369a62c30e5faf3ee2882fdb0d524eaba74e61b64560534  e00777_capacity.py
917173b99592e177b3cfee583521194a74157d6d2ab546346e33b523f9562267  e00777_capacity_known_answer.py
0ffc0925e6d6fd124ad62754b185f9d6d9cded3e0d5a0aef64ceff4bc37281c7  e00777_common.py
cd74b8b155d89f0f305dbe445f6be96fc55f36a8bdfda2bd1310eb32a4739693  e00777_fit.py
753188b98aa4efd167085289bb45f72aec0caebb06ee55cac6050397bb1be8bd  e00777_identifiability.py
6290e4f71809f076b2727c5aa397576c17fbd82a3bcfe1b9ebbcf73953cff5ec  e00777_ledger.py
72ad835db7c0c8647754a57d4275b6dc032c96673d2807d1ebd81b0cfe2592f0  e00777_predict_pb.py
1aaf1b43666b59c9b37a0be15be0b8799ee07be287e43971ae28d18171cfe6a7  e00777_quadrature.py
0fc8956eac78c07992855ef2f880e846425bee5a05b97a53f7aaf459440b1b5d  e00777_phases.sh
4e970bce5589fdeabe7432285da92f2735ff1be444727de568af3ef8338a4eb1  HANDOVER.md (untracked)
d729db63a0b05036a239e040b2c786d71f3aae2b1a04fb04ae9b32637271d9db  plan_review_fable.md
f9c6ce3ef9a8395c875b3daf1078120ed7fdc192c53307afe7af671ac612f9eb  plan_review_opus.md
a9d247ff849613921129e6bb02408bb0c842db2cf1ee06aa07c32156da4e1dd2  docs/ml-experiments/00777-*/result.md
dd8a8015e36ca313d226d75789db7aaeba66017a3063f2cfd86b8a24f0a79c1c  .claude/skills/ml-experiment/SKILL.md
d4d55bc2e2cfdcb4625ff4264213074788513aca3471e20ffd39e1bdb510ba17  e00745_common.py (full read)
5d37004963f5129254e53f64663babd7ed1088e2de2500ad9a2b0b52c4be1a09  e00745_fitting.py (full read)
2ce9f9fc3fd6a6f907f9a35d0be883c707912a554491b040a7d3e4bec110b802  e00745_solar_fit.py (full read)
e890aaaaf507e78678b83d121fec9a17f506210d0abdb68830eee41115b0c8ed  e00745_export.py (full read)
c2ed60f959efd1c8f26a540189a4423b629175e6dc4256aaf3f398236a9fee1b  e00742_solar_fit.py
4cba431e77fd4f55ebc8c586f1b2e8dbc27e9863935c1348f9be9e6cd0c67d35  e00666_network.py
0fc10f69d5d8ce740f2a77df9b78d2731231b20bf3105c6f7d6a380c532d9f3b  e00666_common.py
9e083f3142d8466f6864282dcce6bcb9bd1b2c0709dd0927edbafd7ea6bd1ab3  e00618_common.py
57d333750e082d8b27e42148e16f2254e678ccb329ca5e38ba2f9bd6e4d6e029  e00618_known_answer.py
d9ebeaf7d51a11801f88191a6ad65da3d91df96d640123b7fe2b5a53163a816a  e00775_predict.py
bade733ad7529f99bc153798c40e6c200f4c4c31ad4424e4ce4455585f272de7  e00775_common.py
bd5ef23915451af2fc0d973ce4a19b0ced68e46b117cd17fc2781c8c245cafb8  pyproject.toml
02b7e4e7c7b5d2de1527c206acfec5375ec40aef1975c0ab5bee7590ca9c1f94  uv.lock
```
