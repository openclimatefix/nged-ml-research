# Experiment 799: handover of the stage A to C code

## What exists

The code for stages A (screen), B (full window plus December 2022), and E (2022 folds) of the GB
K1 network, adapted from experiment 779. It reads experiment 793's built tables and writes under
`data/ml-experiments/00799-national-demand-gb-part-2-k1-network/`. No chain has been run, no row
table has been built against the real tables, and no number exists yet.

| File | Role |
|---|---|
| `e00799_settings.py` | Run settings, the eight arms, stages with stop lines, `plan_jobs` |
| `e00799_world.py` | Builder of vintages and rows tables, lags, capacity, embedded forecasts, layouts, arrays |
| `e00799_model.py`, `e00799_train.py` | `GbK1` network and the two-step recipe (torch) |
| `e00799_chain.py` | One chain (arm, month, seed); writes `predictions.parquet`, `done.json` or `failure.json` |
| `e00799_launch.py` | One GPU process; phase gates, stop lines, per-phase time log |
| `e00799_score.py` | Streaming scorer, contrasts C1 to C7, `K1-L`, futility gate |
| `e00799_lookahead.py` | Row-by-row look-ahead check; run on the smoke build for the review, then on the real build |
| `e00799_gate.py`, `e00799_paths.py` | Review markers, exit codes, sealed-month refusal, paths |
| `test_e00799_code.py` | CPU tests |

## Order of work

1. `e00799_world.py vintages --smoke`, then `e00799_world.py build --origin 09utc --smoke` and
   `--origin 12utc --smoke` (CPU only), then `e00799_lookahead.py --smoke`. The look-ahead script
   needs no marker. A non-zero exit stops everything.
2. The code review, then the three markers `code_review`, `fixed_code_review`, `smoke_review` under
   `<output root>/review/` (each records the hash of every script, so any later edit invalidates
   them).
3. After the markers exist: the real `vintages` and `build` for both origins, then
   `e00799_lookahead.py` again on the real tables. It writes `lookahead/09utc.json`,
   `lookahead/12utc.json`, and `lookahead/training_targets.json`; the launcher refuses stages A,
   B, and E unless all three exist with no violation.
4. `e00799_launch.py A`, then `e00799_score.py --mode screen` (writes `scores/screen.json`; stage B
   refuses to start unless `advance` is true), then `--mode controls`.
5. `e00799_launch.py B`, then `e00799_score.py --mode final`.

Each chain's `done.json` and `summary.json` record the code fingerprint. The launcher reruns a
chain finished under other code, and the scorer refuses such a chain unless it is given
`--accept-fingerprint <sha>`.

## Departures from the plan, for the write-up

- **Total cloud cover is not an input.** Experiment 793's hourly ENS table has no total cloud cover
  for the 599 runs of 1 April 2024 to 20 November 2025, so the column is NaN in 646,920 of
  2,428,920 hourly rows, including all four screen months. The layout leaves out its mean and
  spread (`LAYOUT_ENS_VARIABLES`), so every arm reads 9 ENS variables, not 10.
- **NESO embedded issue times are read as UTC.** The archive's `Forecast_Datetime` text carries a
  literal `Z`, and the plan said to convert it from London time to UTC. If the text is London local
  time, the reading makes an issue look up to 1 hour later than it was, so no origin reads an
  issue before it was published and the inputs are at most 1 hour staler.

## Known gaps and risks to review first

- The build step has been type-checked and unit-tested on synthetic frames only. Its first run on
  the real tables is the most likely place for a schema surprise.
- The NESO embedded archive's issue-time convention is read as UTC text, which can only make a
  capacity or forecast look later than it was. If the archive is local time, nothing leaks, but
  the inputs are staler than necessary.
- Regional lags are about a week old, because a settlement run is published two days after its
  `flow_run_date`; `DAY_LAG_SEARCH_DAYS` is 14. Check the share of rows whose lag is older than
  7 days.
- 793 stores no `predictions/` set. Benchmarks are read from `fits/gam_<origin>.parquet` (`g`,
  `gk`) and `benchmarks/national_<origin>.parquet`.
- The Triad-avoidance and Demand Flexibility Service day slices are not scored, because 793 stores
  no day lists.
- C5 and C7 (pre-trained arms) are marked pending; stages D1 and D2 are `ready=False`.
- `K1-L` needs consecutive months; stage B's December 2022 chains seed January 2023's window.
- A per-file `ty` override (`import-not-found = "ignore"`) in `pyproject.toml` covers this folder,
  as for 779, because `torch` is not installed in the default environment.

## Stage D1 (K1-P, K1-E200, placebo): order of work

The D1 code is in the `e00799_d1_*.py` files and reads the same world as stages A to E. The D1
stages need the three markers `d1_code_review`, `d1_fixed_code_review`, and `d1_smoke_review`
(`D1_MARKERS`), which are recorded under the `d1_` names, not under the names of stages A to C.

1. **Smoke world first.** Run `e00799_world.py vintages --smoke`, then `e00799_world.py build
   --origin 09utc --smoke`, so that the smoke folder holds `tables/vintages.parquet`,
   `tables/rows_09utc/`, and `tables/embedded_issues.parquet`.
2. **Smoke step 0.** Run `e00799_d1_step0.py build --smoke` into the same smoke folder. It reads the
   world tables from the smoke folder (`data_root(holds="vintages.parquet")`) and writes
   `tables/step0_base/` there. A later smoke chain reads `step0_base` from the smoke folder once it
   exists (`data_root(holds="step0_base/complete.json")`), and the real folder otherwise. The build writes
   `complete.json` last, so an interrupted build is refused and must be rerun; a `step0_base`
   built before the marker existed must be rebuilt.
3. **Weather tables.** The launcher and the readers refuse with exit code 10 until the GB ERA5 and
   CAMS tables exist, hold the planned columns and at least 1,000,000 rows, and span 2015-01-01 to
   the first day of the last development fold. The validated tables are the manager's go.
4. **Data checks before any fit** (no GPU, torch-free): `e00799_d1_checks.py --mode overlap`
   (ERA5 and CAMS minus ENS per variable, by hour of day, and the CAMS-to-ENS irradiance ratio) and
   `--mode finite` (the share of finite cells per input column per fold). Both write under
   `<experiment folder>/checks/`. The real `e00799_d1_step0.py build` prints the restated against
   archive capacity by month, and stores every overlap day in `step0_build_report.json`.
5. **Real run.** `e00799_launch.py D1smoke`, `D1ctl`, then the stages in the order of
   `D1_STAGES`. `e00799_d1_score.py` reads every chain that has a `done.json`. It refuses chains
   finished under a fingerprint that is neither the current one nor passed with
   `--accept-fingerprint`, and it prints the fingerprints it reads.

Choices the plan left open, for the write-up:

- **Regional step-0 rows** exist where the 799 build holds a group vintage, not where a raw `sf_mw`
  value exists. Targets before 2020-08-10 are masked, so those rows train the national series only.
- **The placebo's clock-change days** (a demand day of 24 hours given a donor day of 23 or 25 hours)
  are dropped from both `K1-P` and the placebo, and each chain prints and records their count in
  `summary.json` (`step0.clock_change_days_dropped`).
- **C5's bounds** in the six-outcome mapping are the wider of the 99.29% bootstrap bound and the
  t bound on both sides, as for D-C2 to D-C4.
- **D-C4** in `d1_e200.json` is read against `k1` and says so (`reference_arm`); in `d1_final.json`
  it is read against the comparator arm that the control check selected.
- **The ERA5-to-ENS shift** is in each chain's `summary.json` (`standardiser_shift_by_step`), with
  the ENS rows' own mean and standard deviation beside the kept step-0 statistics.
- **Capacity** at step 0 is the start-of-day value, so it differs from `origins_09utc` on the days
  an update arrives before 09:00 UTC (mean absolute difference about 5 MW, largest about 1.5 GW). A
  test checks this on the real data.

## Stage D1 amendments: K1-Pw, K1-P-Ns, and the weather-ceiling (cheat) arms

**New order of work.** The amendment code is in the `e00799_d1_*.py` files. Work in this order:

1. Review the amendment code (the delta since the last review). Re-record the three D1 markers
   (`d1_code_review`, `d1_fixed_code_review`, `d1_smoke_review`) under the new code, because the gate
   hashes every `*.py` in this folder, the tests and the new modules included. The hash is automatic.
2. Rebuild the step-0 base: `complete.json` now stores `build_hashes` of `e00799_d1_step0.py`,
   `e00799_d1_sources.py`, and `e00799_d1_calendar.py`, and a base built by other code is refused.
   `last_built_day` is now 2026-05-31.
3. Control check under the new fingerprint, then D1a, D1b, and the placebo.
4. `D1pw` (K1-Pw screen: 4 months, 12 chains, stop line 0.5) and `D1ns` (K1-P-Ns screen: 12 chains,
   stop line 0.5). Score with `e00799_d1_score.py --mode pw_screen` and `--mode ns_screen`.
5. `D1pwb` and `D1pwe` run only if `scores/d1_pw_screen.json` says `advance` (a mean gain of at least
   15 MW against K1-P); the launcher checks this. `D1nsb` (the other 37 months, stop line 5.0 with
   the screen counted) needs `D1ns` finished.
6. Cheat option A with its reproduction first, then option B for K1, then option B for K1-P only if
   `K1-cheat` minus `K1` has a point estimate below -15 MW. The launcher does not run the cheat
   stages. The cheat runner appends every chain, the reproduction chains included, to
   `logs/time_log.jsonl` under the phases `cheat-a`, `cheat-b-k1`, and `cheat-b-k1p`. Before each
   chain it checks the stage's logged hours (across restarts) against its line (A 1.6, B K1 1.5, B K1-P
   3.5 GPU-process-hours) and all phases against the part's 42. It refuses with exit 7 when more than
   2 other processes hold the GPU, stops after 3 failed chains, and uses 1 torch thread.

**K1-Pw** weights each step-0 row by `w = max(0.25, 0.5**(a/730))`, where `a` is the days from the
fold's first day back to the row's date. The weight applies to step 0's loss and to its held-week
loss (`held_loss_weighted`). Every other step and arm stays unweighted, and a test checks this. Each
chain prints the share of step-0 weight on the months that ERA5T supplies.

**K1-P-Ns step-0 constant.** `embedded_solar_forecast_gw` is in the weather block of every step, as
in experiment 802's `k1-ns`, but ERA5 has no embedded-solar forecast. In step 0 the column is held
at its ENS-step training mean (0 after standardising), and the standardiser is seeded with the
ENS-step mean and standard deviation, so step 0 carries no information in the column and the ENS step
meets the column at its normal scale. The constant is in `summary.json` (`step0.neso_solar_constant`).

**Reading 802's chains.** The contrast K1-P-Ns minus K1-Ns reads 802's chains at
`data/ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/chains/k1-ns/<month>/s<seed>/`.
Those chains were run under other code, so pass their fingerprint with `--accept-fingerprint`. The
`k1-ns` chains of 802 that exist so far all carry
`45b3e6f4898d60a72d4029986189305dbecffd2ba661b137771d3ab1dd96ef40`; read the full hash from each
`done.json` again once 802 has finished, because the scorer needs all 41 months by 3 seeds, names each
chain that is missing or not accepted, and refuses the contrast otherwise. The fingerprints of 799's
own earlier chains (`75d52885`, `f83cac64`, `633e3e03`) are a separate matter: pass those for 799's
chains finished before the amendment code, and the fingerprint of this code needs no flag.

**Order of the later stages.** Run `D1nsb` before `D1pwb` and `D1pwe`. The launcher gates `D1pwb` and
`D1pwe` on the screen only, so the operator checks that the hours left under the part's 42-hour line
cover them. The `K1-Pw` screen advances on the maintainer's rule alone: a mean gain of at least 15 MW
against K1-P on the screen months. The earlier "negative in 3 of 4 months" rule no longer applies,
and the write-up must say so.

**Cheat commands** (the runner is gated by the three D1 markers, has no smoke run, and needs the
waiver named on the command line):

```bash
.venv/bin/python e00799_d1_cheat_run.py --option a --mode reproduce
.venv/bin/python e00799_d1_cheat_run.py --option a --mode run --allow-post-origin-weather
.venv/bin/python e00799_d1_cheat_run.py --option b --mode run --allow-post-origin-weather
.venv/bin/python e00799_d1_cheat_run.py --option b --mode run --arm k1-p --allow-post-origin-weather
.venv/bin/python e00799_d1_cheat_run.py --option a --mode score    # also --option b
```

Option A refuses a stored chain whose fingerprint has no passing reproduction in
`cheat/a/reproduction.json` (every forecast within 1 MW). Outputs go only under
`cheat/<option>/<arm>/<month>/s<seed>/` and `scores/cheat_*.json`, never `chains/`, `verdict.json`,
or `production_candidate`. The runner hashes the stored chain files (`model_*.pt` included) before
and after and raises on any change. Run it with the environment's `.venv/bin/python`, not `uv run`,
so the cgroup limits hold. The `--mode score` runs refuse stored chains under other code unless
`--accept-fingerprint` names them.
