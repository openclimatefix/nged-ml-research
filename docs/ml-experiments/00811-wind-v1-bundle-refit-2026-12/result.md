---
id: "00811"
slug: wind-v1-bundle-refit-2026-12
title: >-
  Can the wind network of experiment 784's arm R be refitted at 2026-12-01 and exported as a format 2
  bundle whose 13 delivery quantiles are not overconfident on held-out months?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
status: planned
kind: other
size: >-
  Anything else, light tier for the reused fit code and full tier for the new scripts. (1) Stores 20
  fitted wind networks at the release refit, 50 networks at the five held-out refits, a bundle
  folder, and scored quantile tables, all private under the data folder. (2) The brief fixes the
  recipe (arm R), so one design is defensible for the fit; the widening rule is the one open design,
  and the plan fixes it before any held-out score is read. (3) Callers: this folder's scripts, which
  import experiments 666, 742, 745, 784, and 785 and production's `contracts` and `ml_core`. (4)
  Touches no serving path and no degradation rule. (5) Changes no contract. Reviews: Opus plan
  review, Opus code review, Opus review of the fixed code and the smoke test, one review of the
  write-up against the printed report, and a prose review.
hypothesis: >-
  Arm R of experiment 784 (the wind network of experiment 745's arm WS20, trained on raw power with
  no idle mask), read out at NGED's 13 delivery levels and refitted at 2026-12-01, is a usable wind
  v1.0 release. H1: the 13 levels need no calibrator, because the network's mixture of three
  Gaussians can be read at any level. H2: the unwidened network is slightly overconfident on held-out
  months, as the development block was (88.8% inside the 5-95% band, 1.53% of readings above q99),
  and one constant that widens the mixture's standard deviations, fixed on the development block,
  brings the held-out months to 90% to 93% inside the band and at most 1.0% above q99.
prediction: >-
  Written before any held-out score. The unwidened network covers 87% to 90% inside the 5-95% band
  and puts 1.2% to 2.0% of readings above q99 on the held-out months. A widening constant of 1.10 to
  1.25 on the standard deviations passes the gate. The widened network beats the month-by-half-hour
  climatology at every lead band, and loses to the previous candidate (experiment 745's arm WS20,
  which trained with the idle mask of experiment 210) by under 0.05 points of capacity on the
  quantile score. The widening may fail, because three farms are few and one windy month moves the
  coverage by several points.
decision_rule: >-
  Fixed before any held-out score. The widening constant k multiplies every mixture component's
  standard deviation at read-out. It is the smallest k on the grid 1.00, 1.05, ..., 1.50 for which,
  pooled over the eight development refits (2025-11-01 to 2026-06-01) and the 10 stored seeds, at
  least 90.0% of readings fall inside the 5-95% band and at most 1.0% fall above q99. The held-out
  months are the five refits 2026-07-01 to 2026-11-01, never fitted for arm R, and are scored once
  with k fixed. The release passes if on the held-out months (a) the coverage of the 5-95% band is
  from 90.0% to 93.0% and the share above q99 is at most 1.0%, pooled, and the pooled coverage is at
  least 88% in each of the four lead bands; (b) the quantile score (points of capacity, true days 1
  to 14) is below the climatology's in every lead band; and (c) the widened network's quantile score
  is at most 0.10 points above the unwidened network's (widening may lose a little score). A
  coverage above 93% reads as too wide and the verdict is `partly supported`. A coverage below 90%
  on the held-out months is `not supported`, and the release then ships with k raised one grid step
  and the report says so. Intervals: resample in blocks of one week of valid time, 95% two-sided.
  Interpolation contrast (pre-registered, reported only): arm WL (the same network on production's
  linear interpolation of the wind components, experiment 745's `wind_features/WC`) against arm WS
  (PCHIP), both unwidened, seeds 100 to 104, on the five held-out refits. The report gives the paired
  difference of the 13-level quantile score, WL minus WS, in points of capacity, with a 95% interval
  (blocks of one week of valid time), by lead band, plus both arms' 5-95% coverage. The release stays
  on arm WS whatever the gap, because the maintainer decides whether production adopts PCHIP for wind
  (production's issue 1743); no rule switches the release to linear. The widening constant k is fixed
  on arm WS's development block.
  Cap: the quantile cap is 1.025 times the capacity scale (solar's convention); the held-out score of
  cap 1.0 is reported beside it, and the cap changes to 1.0 only if cap 1.0's interval on the
  quantile score is wholly below cap 1.025's.
benchmark: >-
  The month-by-half-hour climatology of each farm's cleaned power, trained before each refit (the
  lookup tables also ship in the bundle). The previous candidate: experiment 745's stored arm WS20
  forecasts at the refits 2026-07-01 to 2026-10-01, and experiment 784's arm R at the development
  refits.
row_set_id: >-
  Development: the half-hours of the 3 metered wind farms with valid times from 2025-11-01 to before
  2026-07-01, at the 8 refits of experiment 784's arm R. Held-out: valid times from 2026-07-01 to the
  last half-hour with stored power, at the 5 refits 2026-07-01 to 2026-11-01. Not comparable with the
  leaderboard.
metric: >-
  Share of readings inside the 5-95% band and above q99, quantile score at 13 levels (points of
  capacity, as experiment 33 defines it, with the 13 levels), and the mean absolute error of the
  median forecast, each by lead band and on high-output half-hours, per farm and pooled.
---

**This plan builds the wind v1.0 release bundle, and its main scientific question is whether the
release forecast is overconfident.** The wind production worker asked for a refit of arm R of
[experiment 784](../00784-wind-idle-mask-monthly-refit-and-masked-training/result.md) at 2026-12-01
under torch 2.15.0, exported in the format 2 layout of [experiment
785](../00785-solar-release-refit-2026-12/result.md)'s solar bundle, with a calibration report on
held-out months. Nothing has run. No fit, download, or GPU job starts before the manager records the
review markers.

## What exists and what must be built

**Experiment 784 holds raw weights and quantile tables only.** The 80 fits of arm R (10 seeds, 100 to
109, at 8 monthly refits from 2025-11-01 to 2026-06-01) store `models/R/wind_S_R_<date>_seed<N>.pt`
and a table at the 11 levels of experiment 666. There is no standardiser file, no manifest, no
fixture, and no quantile export. Experiment 784 fitted no refit from 2026-07-01 on, so those months
are held out for arm R.

- **Reused unedited.** The fit code of experiments 666, 742, and 745 (`fit_and_predict` of
  `e00745_wind_fit.py`); the bundle writer's hashing, manifest, `git_state`, and
  `library_versions` helpers of `e00785_export_bundle.py`.
- **Built here.**
    1. `e00811_extend_inputs.py`: extends experiment 745's `wind_features/WS` and `WC` tables
       (stored to the run of 2026-10-31, valid to 2026-11-15) to the run of 2026-11-30, with 745's
       unedited
       builder on the local ECMWF ensemble table, which experiment 808 found holds all 51 members to
       2026-12-14. **No download is planned.** The ERA5 extension of experiment 784 is not needed,
       because arm R reads no mask.
    2. `e00811_fit.py`: a thin driver that calls `fit_and_predict` for arm R with no mask file,
       for arm WS (seeds 100 to 109 at the five held-out refits), arm WL (seeds 100 to 104 at the
       same refits), and the release refit of arm WS (seeds 100 to 119 at 2026-12-01). A
       reproduction gate comes first: seed 100 at 2026-06-01 must equal experiment 784's stored
       quantiles to 1e-4 MW under the same stack (torch 2.15.0+cu132).
    3. `e00811_readout.py`: reads each stored network at the 13 levels of
       `contracts.common.DELIVERY_QUANTILES` by bisection on the mixture's cumulative distribution
       (experiment 785's `read_out`, with the standard deviation scaled by k), then clamps, sorts,
       averages the seeds, and sorts again.
    4. `e00811_calibration.py`: fixes k on the development block, then scores the held-out block once.
    5. `e00811_export_bundle.py`: the format 2 bundle, with `reference_check.py` and four fixture
       origins.
    6. `e00811_climatology.py`: the climatology lookup tables, by farm, month, and half-hour.

**The 13 levels need no calibrator.** The network's output is the weights, means, and standard
deviations of three Gaussians, so the level is an argument of the read-out, as in the solar network.
The 11 stored levels (0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, 0.99) do not
include 0.02, 0.20, 0.35, 0.65, 0.80, and 0.98, so every table is rebuilt from the stored states.

## Design

**One wind model, one release.** The bundle holds one component, `wind_s`: the pooled network over the
three metered wind farms (one-hot farm input), 20 seeds, the 10 weather summaries and lead terms of
experiment 666, trained on raw power over the farm's capacity scale. The capacity scale is the 99.9th
percentile of the farm's cleaned power over the 730 days before the refit. Final megawatts are the
quantiles multiplied by that scale. The release refit is 2026-12-01 00:00 UTC; every training case has
a run stamp and a valid time before the refit, which the fit script asserts, and the manifest's
`training_cutoff_utc` is `refit_time_utc` minus one day, as in the solar bundle.

**The widening is inside the model and fixed on the development block.** The constant k scales each
Gaussian's standard deviation. It is chosen on the eight development refits only, from the stored
states read at the 13 levels, and is then frozen for the held-out refits and the release. The
maintainer prefers a band slightly too wide to one overconfident, so the rule picks the smallest k
that reaches 90% coverage, and a held-out coverage up to 93% passes.

**The held-out report.** For the unwidened and the widened network, the climatology, and the previous
candidate, the report gives: coverage of the 5-95% band; the share of readings above q99; the 13-level
quantile score; the mean absolute error of the median; each in four lead bands (12 to 36 h,
36 to 84 h,
84 to 168 h, and 168 to 348 h after the run stamp) and on high-output half-hours (readings of at least
50% of the capacity scale). The pooled and per-farm numbers are both reported, with farms labelled
by the private labels of experiment 784, so no wind farm name or dated series is published.

**Bundle conventions copied from experiment 785.** The cap is 1.025 times the capacity scale, applied
per seed and after the five-seed mean (here the 20-seed mean). `refit_time_utc` is the training
cut-off
and `built_utc` is the build time. The manifest holds a SHA-256 of every file, `model_release`
(0, because no wind model is in production), `refit_month`, the research commit,
`library_versions`, and the
15 answers that `briefs/solar_cmed_bundle_answers_2026-12-14.md` lists, each answered for the wind
network. The wind network uses no holiday calendar, so `holiday_calendar_sha256` and
`holiday_calendar_years` are omitted. `reference_check.py` runs under `python -I`, and the export
refuses to run on a dirty checkout.

## Answers from the wind production worker

- **Release number:** no wind model is in production, so `model_release` is 0.
- **Interpolation:** production already has PCHIP in `_upsample_nwp_to_half_hourly` (used for
  long-wave radiation) and applies linear interpolation to wind components. The release stays on
  PCHIP, and arm WL measures the gap to linear on the held-out refits, for the maintainer's decision.
- **Climatology:** tables stop at the 347.5 h lead; nothing beyond it ships.
- **Ids:** the plan took 811 because the briefs name 809 and 810 for the GB experiments.

## Cost and stop line

**Projected 8.8 GPU-process-hours, stop line 10.5.** Experiment 784's fits took about 5.5 minutes each.
The plan needs 50 fits of arm WS and 25 of arm WL at the held-out refits, 20 release fits, and 1
reproduction gate, which is 96 fits. One GPU process at a time, on the cores the manager assigns.
CPU-only work (feature extension, read-outs, scoring, export) is under 2 CPU-hours.

## Standing practices

The plan follows the standing practices of the `ml-experiment` skill: monthly refits, cleaned data,
`ty` clean, a smoke test of every stage on the real device and files before any quoted fit, and a
private output folder. The advice lists of earlier wind experiments have not yet been read for this
plan, and the plan states no departure from them.

## Files

- `ml-experiments/00811-wind-v1-bundle-refit-2026-12/`: the scripts above (none written yet).
- Data: `data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/` (private).
