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
