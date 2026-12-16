---
id: "00818"
slug: wind-arm-b-release-bundle-2026-12
title: >-
  Can the wind network trained with missing weather (arm B of experiment 814) be released as a bundle
  whose 5-95% band holds 88% to 92% of readings when the whole run's weather is missing?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
status: planned
kind: other
date: 2026-12-16
size: >-
  Anything else, full tier. (1) Stores 40 development fits, 20 release fits, scored quantile tables,
  and a bundle folder, all private under the data folder; the held-out scores re-read the 100 stored
  arm B fits of experiment 814. (2) The fit recipe is fixed by the maintainer's decision, so one
  design is defensible for the fits; the widening rule for masked rows is the one open design, and
  this plan fixes it before any fit. (3) Callers: this folder's scripts, which import experiments
  666, 742, 745, 811, and 814 and production's `contracts`. (4) Touches no serving path and no
  degradation rule. (5) Changes no contract. Reviews: an Opus plan review by the manager, an Opus
  code review, an Opus review of the fixed code, a smoke review, a review of the write-up against the
  printed report, and a prose review.
hypothesis: >-
  H1: one widening constant k for masked rows, chosen on development refits alone, brings the 5-95%
  band to 88% to 92% of readings on rows whose whole run's weather is missing, with at most 1.5% of
  readings below q01 and at most 1.5% above q99. H2: the 20 release fits export as a bundle whose
  numpy-only reference check reproduces the training-time predictions to 1e-5 on a full-weather
  run, on rows whose indicator is set, and on a whole-run-missing run. H3: on the held-out months of
  experiment 814, the released network keeps full-weather skill (no more than 0.01 points of
  capacity worse than experiment 811's network) and ties the per-farm power climatology on
  whole-run-missing rows.
prediction: >-
  Written before any fit. Arm B at k = 1.20 holds 95.3% of readings on whole-run-missing held-out
  rows (experiment 814), so the chosen k is between 1.00 and 1.10, and on the development block it
  holds 88% to 92% there. At the chosen k, the held-out whole-run-missing coverage is 87% to 93%.
  The score gaps repeat experiment 814's (full weather -0.005 points of capacity against experiment
  811's network; whole-run-missing 0.013 worse than the fallback), because k does not change the
  median. The reference check passes at 1e-5.
decision_rule: >-
  Fixed before any fit. Step 1 picks k_masked on development refits (see Method): the grid value
  whose whole-run-missing coverage is closest to 90%, if it is within 88% to 92% and the tails are
  within 1.5% each; otherwise the experiment stops and asks the manager. Verdict `supported` needs
  all of: the reference check passes at 1e-5; held-out whole-run-missing coverage within 87% to 93%
  with tails within 1.5%; the upper end of the 95% interval of (arm B minus experiment 811's network)
  on full-weather rows at most +0.01 points; the upper end of (arm B minus the fallback) on
  whole-run-missing rows at most +0.50 points. `partly supported` if the bundle passes the reference
  check but one score line fails. `not supported` if no k meets the development window.
benchmark: >-
  Experiment 811's stored "widened" forecast on full-weather rows, and the per-farm
  month-by-half-hour power climatology on masked rows, on the 289,569 held-out rows of experiment
  814.
row_set_id: >-
  The 289,569 rows of `scored/rows.parquet` in experiment 811 (the 3 metered wind farms, the 5
  held-out refits of 2026-07-01 to 2026-11-01), as in experiment 814. The development block, for
  choosing k, is the 8 refits of 2025-11-01 to 2026-06-01 with valid times before 2026-07-01.
metric: >-
  Quantile score at the 13 delivery levels (points of capacity), share of readings inside the 5-95%
  band, below q01, and above q99, by scenario and lead band, pooled over farms.
production_status: candidate
adopted_in: none
---

**Status: planned.** No fit has run. The maintainer decided on 2026-12-16 that the released wind
model is arm B of [experiment 814](../00814-wind-network-with-missing-weather/result.md): the wind
network trained with some weather masked, where a masked row's ten weather summaries are replaced by
a day-of-year climatology and a missing-indicator input says so. Production then needs no
climatology fallback for missing weather. This experiment chooses the widening constant for masked
rows, fits the 20 release networks, exports the bundle `wind/2026-12-missing-weather`, and scores
it. [Experiment 811](../00811-wind-v1-bundle-refit-2026-12/result.md)'s bundle (raw training) stays
the interim model.

## Answers for the wind production session

These definitions are fixed now, and the bundle's `README.md` and manifest repeat them.

- **Which half-hours count as missing.** A row (one farm, one valid time, one run) is masked unless
  all ten weather summaries are computed from the full ensemble of that run. A run that is absent,
  a lead past the run's last step, a missing member, and a missing grid cell all set the
  indicator. Experiment 814 trained and tested only two patterns: the whole run masked, and every
  lead past a cut-off masked. A missing member or cell was never tested, so production should treat
  it as a masked row, which is the conservative reading. When an older run exists, production's rule
  of falling back to the latest available run applies first, and only the leads that run does not
  cover are masked.
- **The weather climatology tables.** One Parquet file per farm, at
  `components/wind_s/weather_climatology/<time_series_id>.parquet`. Keys: `lead_band` (0 to 3, from
  the lead since the run's 00 UTC start, edges at 36, 84, and 168 hours), `half_hour` (0 to 47, UTC),
  and `day_of_year` (1 to 366). Values: `mean_0` to `mean_9` and `std_0` to `std_9`, the mean and
  standard deviation of the ten summaries in the order of `columns.json`. The window is plus or
  minus 7 days (21 days where fewer than 30 cases, then the pooled half-hours), over all training
  rows before 2026-12-01. The training copies used leave-one-year-out tables; the bundle ships the
  table with no year left out, as experiment 814 scored.
- **The indicator input.** The input vector is experiment 666's design (ten summaries, the lead
  terms, the farm one-hot), then one `masked` column (1.0 on a masked row, else 0.0), then ten
  `weather_std_*` columns (the climatology's standard deviation on a masked row, 0.0 otherwise). On
  a masked row the ten summaries are the climatology's means. The lead terms and farm one-hot are
  never masked.
- **The power-climatology table.** The bundle keeps its own per-farm power climatology under
  `components/wind_s/climatology/`, unchanged from experiment 811's bundle format.
- **The manifest keys.** As in experiment 817's `wind/2026-12` copy: `components.wind_s.kind`
  (the new kind `wind_farm_nn_v2`, because the input list and fill rule change, so an old loader fails
  loudly instead of reading the wrong inputs), `shared_files`, `libraries_not_applicable`, and `research_git.commit`. The manifest adds
  `components.wind_s.missing_weather` (the masking rule above, the table directory, and the two
  widening constants), and `config.json` holds `k_full_weather` (1.20, from experiment 811) and
  `k_masked`.
- **`columns.json`.** Lists every input column in order, including `masked` and the ten
  `weather_std_*` columns, and carries a `fill_rule` entry describing how a masked row is filled.

## Method

**Architecture and training (reused from experiment 814, arm B, without edits).**

- The network is experiment 811's arm WS (experiment 666's mixture of three Gaussians, PCHIP wind
  inputs, 40 epochs, 62-day stopping window, one pooled network per refit and seed), reading 21 more
  inputs: the indicator and the ten climatology spreads.
- Every training row appears once unmasked and once with a mask drawn per run. A run is masked
  whole with probability 0.25, else every lead past a cut-off drawn from 12 to 336 hours.
- The weather at each valid time is the ensemble summary of a run stamped before the forecast
  origin. The climatology uses only cases with valid time and run stamp before the refit, and a
  masked training copy uses the table with its own calendar year left out. A test asserts both.

**Step 1: choosing k_masked.**

- Fit arm B at the 8 development refits (2025-11-01 to 2026-06-01) with seeds 100 to 104: 40
  fits, about 1.2 GPU-process-hours.
- Score each fit's rows with valid time before 2026-07-01, with the whole run masked and the
  full-train climatology. For every k in 1.00, 1.05, ..., 1.50, read the five-seed-mean
  quantiles (each seed clamped to [0, 1.025] and sorted, averaged, clamped and sorted again, as in
  experiment 811) and compute the shares inside the 5-95% band, below q01, and above q99.
- Pick the grid value whose share inside the band is closest to 90%, if it is within 88% to 92%
  and both tails are within 1.5%. No held-out row is read. The choice is written once to
  `k_choice.json` before any held-out or release step.
- Full-weather rows keep k = 1.20, experiment 811's constant. At serving time `k_masked` applies to
  every row whose indicator is set, and `k_full_weather` to the rest.

**Step 2: release fits.** 20 fits (seeds 100 to 119) of arm B at 2026-12-01, about 0.7
GPU-process-hours, run by experiment 814's own fit driver with its data folder redirected to this
experiment's folder.

**Step 3: bundle.** `wind/2026-12-missing-weather`, in experiment 811's format 2 layout plus the
additions above, built by a copy of `e00811_export_bundle.py` under this folder. It reads the 20
states, `k_choice.json`, and both climatologies. The script refuses to run on uncommitted code. I
never touch the `data/bundles/` symlinks. I check the bundle with production's
`scripts/deploy/verify_bundle.py` (for `shared_files`, library pins, and
`libraries_not_applicable: ["holidays", "pvlib"]`) and record the result.

**Step 4: reference check.** The bundle's numpy-only `reference_check.py` rebuilds the inputs from
the climatology tables and the indicator, and must reproduce the training-time predictions (the
torch networks on the CPU, through `e00811_readout.forecast` and the masked design of experiment
814) to 1e-5, on a full-weather run, on rows whose indicator is set (a cut-off run), and on a
whole-run-missing day. The comparison with the stored GPU fit tables keeps experiment 811's 1e-4.

**Step 5: scoring.** The 100 stored held-out arm B fits of experiment 814 are re-read at the
chosen k. The scores are: full-weather loss against experiment 811's network, whole-run-missing score
against the fallback, and coverage by share of weather missing (0%, 25%, 50%, 75%, 100% of runs).
The held-out rows are read once, after `k_choice.json` exists. Aggregate figures only: the farms are
W1 to W3 where a farm must be named, and no chart shows a farm's time series or a date.

**Compute and safety.** Torch 2.15.0, `uv run --no-sync` (fits through `.venv/bin/python`), cores
8 to 13, a memory-capped `systemd-run` scope, one BLAS thread. Projected 1.9 GPU-process-hours,
warn at 2.5, stop line 3. Scoring streams one refit and one seed at a time; the expected peak is
under 3 GB, from about 465,000 development rows of 13 levels in float64 per seed. A per-phase time
log records each job's device, start, and end. The GPU guard exits at 3 or more GPU compute
processes. The phases script refuses to start a phase unless the `code_review`,
`fixed_code_review`, and `smoke_review` markers match the hash of every `*.py` of this folder.

**Standing practices.** Cleaned data and the D15/D18 cut do not apply (wind farms). Fits save
their state files and loss histories; the write-up plots training against validation loss for one
refit and seed of the release. No simulated data is used, so there is no synthetic gallery. The
write-up shows no per-farm time series, because the generator rule allows aggregates only.

## Reviews and order

1. Manager's Opus plan review (this plan), before any fit.
2. Code written by Sonnet, then an Opus code review and an Opus review of the fixed code; a
   read-only reuse verdict for experiment 814's and 811's files against their reviewed commits.
3. Smoke test on the real device and files (two epochs, one development refit, scratch folder).
4. Step 1, then the markers, then steps 2 to 5; a write-up review and a prose review before the pull
   request leaves draft.

## Files

- `ml-experiments/00818-wind-arm-b-release-bundle-2026-12/`: to be written after the plan review.
- Private, under `data/ml-experiments/00818-wind-arm-b-release-bundle-2026-12/`: fits, models,
  `k_choice.json`, scores, the bundle, `time_log.csv`, and `review/`.
