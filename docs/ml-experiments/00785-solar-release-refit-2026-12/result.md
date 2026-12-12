---
id: "00785"
slug: solar-release-refit-2026-12
title: >-
  Can the solar neural network of experiment 745's arm PM30 be refitted at 2026-12-01 with 20 seeds,
  and does the same code reproduce arm PM30's own daylight CRPS at the 2026-05-01 refit within seed
  noise?
theme: production-reference-and-best-guess
also_relevant_to:
  - generator-forecasting
status: finished
kind: other
size: >-
  Anything else, light tier for the reused fit script and full tier for the new input-extension
  script. (1) It stores 40 fitted solar networks (20 seeds at 2 refit times), their per-seed
  quantile tables and loss histories, a climatology table and a capacity scale per farm and refit,
  all private in the data folder. (2) The brief fixes the recipe (arm PM30), so one design is
  defensible. (3) It reuses code from experiments 666, 742, 743, and 745 and production's `ml_core`
  at the pinned commit, and adds one script that extends experiment 745's inputs by 40 runs. (4) It
  touches no serving path and no degradation rule. (5) It changes no contract. Reviews: an Opus
  verdict file on the reuse of experiment 745's unedited fit script, an Opus code review, an Opus
  review of the fixed code and the smoke test, one review of the write-up against the printed
  reports, and a prose review.
hypothesis: >-
  Experiment 745's unedited fit script, run on the current lock (torch 2.15.0, where experiment 745
  ran on 2.14.1), refits solar network PLP of arm PM30 at 2026-05-01 with 20 seeds, and its served
  daylight CRPS on the daylight half-hours of the runs from 2026-05-01 with a valid time before
  2026-07-01 lies within seed noise of the CRPS of experiment 745's stored PM30 fits at the same
  rows. If the check passes, the same script refitted at 2026-12-01 on inputs extended to the runs
  of 2026-11-01 to 2026-12-10 gives the production solar release fits.
prediction: >-
  Written after the reproduction fits finished and before the release fit started. The reproduction
  passes: the 20-seed served CRPS differs from PM30's seeds 100 to 119 by less than two standard
  deviations of the difference of two independent 20-seed means. The extension rebuilds the stored
  runs of 2026-10-17 to 2026-10-31 identically to 1e-6. The observed power of November 2026 is
  thinner than that of earlier Novembers.
decision_rule: >-
  Descriptive, with one stop rule. The reproduction passes when the absolute difference in served
  daylight CRPS between the new 20-seed fits and PM30's seeds 100 to 119 is at most two standard
  deviations of a difference of two independent 20-seed means, estimated from 500 random 20-of-30
  subsets of PM30's seeds. If it fails, the release fit does not start and the manager is told.
benchmark: >-
  Experiment 745's stored PM30 fits at the 2026-05-01 refit (seeds 100 to 129).
row_set_id: not_applicable_refit_reproduction
metric: >-
  Served daylight CRPS and the mean absolute error of the median, in points of the refit's capacity
  scale (the 99.9th percentile of cleaned power over the 730 days before the refit), on the daylight
  half-hours of the runs from 2026-05-01 with valid time before 2026-07-01.
verdict: supported
best_arm: >-
  Not applicable (one recipe). On torch 2.14.1 the 20-seed reproduction refit has a served daylight
  CRPS of 2.8363 points of the capacity scale, equal to experiment 745's stored PM30 value.
headline: >-
  The release refit at 2026-12-01 (20 seeds, torch 2.14.1) is exported as a solar bundle. Its
  reproduction at 2026-05-01 gives the same served daylight CRPS as experiment 745's stored PM30
  fits (2.8363 against 2.8363 points of capacity), and torch 2.15.0 gives 2.8389, which is 0.0026
  higher and inside seed noise (a standard deviation of 0.0109 for the difference).
lessons: >-
  The refit script of experiment 745 reproduces its own stored forecasts bit for bit when the torch
  version is the same, so a stored result can be checked with one 10-minute refit. A newer torch
  version moves the median of single networks by about 0.9 points of capacity but that of the
  20-seed forecast by 0.17.
  The thin November 2026 power data (42% to 78% of daylight half-hours observed per farm) limits
  how far the release scores can be trusted.
take_home_message: >-
  The solar network that production will ship was retrained on data to the end of November 2026, and
  the same code, run again for an earlier date, gives exactly the forecasts that were stored before.
  The retraining code is therefore reliable, but the new forecasts have barely been scored, because
  the observed power of November 2026 is thin.
advice:
  - >-
    Refit the production solar network on torch 2.14.1, because production pins that version and
    the refit then reproduces experiment 745's stored forecasts exactly (Checks, torch versions).
  - >-
    Treat the first solar release's quantile cap of 1.025 as a maintainer decision resting on
    experiments 777 and 783, not on this experiment, whose reproduction rows move by 0.0006 points
    of CRPS between caps 1.0 and 1.025 (Checks, quantile cap).
  - >-
    Check the observed power of the newest weeks before scoring a release, because the missing
    readings of November 2026 are more frequent at low output (Checks, thin power).
production_status: candidate
adopted_in: none
---

**The solar network that production will ship was retrained on power data to the end of November
2026, and the same code reproduces the forecasts that were stored for an earlier retraining.** We
asked two questions. Can the solar neural network of [experiment
745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) (the variant we call PM30)
be retrained, which this page calls a refit, on all data to 2026-11-30 for the first production
release? PM30 reads the 51 members of the ECMWF ensemble weather forecast (51 slightly different
runs of one forecast) and gives 13 probability levels of a solar farm's output, such as the 5th and
95th percentiles, for each half-hour. And does the same refit script, run for 2026-05-01, give the
forecasts that experiment 745 stored? We ran the script 20 times at each date, with 20 different
random starting points (seeds), and averaged the 20 networks' forecasts. We did this once under
PyTorch 2.14.1, the neural-network library version that the forecasting service runs, and once under
PyTorch 2.15.0. The reproduction gave the stored continuous ranked probability score (CRPS, smaller
is better) exactly under 2.14.1, and within the spread between repeated 20-seed fits under 2.15.0.
The release fits are written as a folder of the 20 networks plus lookup tables, in the format that
the forecasting service loads.

**Verdict: supported, because the same code reproduced the stored score.** The score is the CRPS of
the averaged forecast, in points of the farm's capacity scale. The capacity scale is the 99.9th
percentile of the farm's cleaned power over the 730 days before the refit, and "points of capacity"
below means percent of that scale. The CRPS is computed from the 11 quantile levels that the fits
store, as their mean pinball loss; the 13 delivery levels of the bundle were not scored. A CRPS of
2.84 is an average score of 2.84% of the scale.

- **Reproduction under PyTorch 2.14.1.** The served daylight CRPS is 2.8363, equal to the 2.8363 of
  experiment 745's stored PM30 fits at seeds 100 to 119 (a difference of 0.0000). The 20 seeds' full
  fit tables (252,550 rows each) equal experiment 745's PM30 tables exactly, a largest difference of
  0.0 MW, so the refit is bit-for-bit.
- **Reproduction under PyTorch 2.15.0.** The served CRPS is 2.8389, which is 0.0026 higher than
  experiment 745's 2.8363, against a standard deviation of 0.0109 for the difference of two
  independent 20-seed means. The check therefore passes at two standard deviations.
- **Release refit.** 20 networks (seeds 100 to 119) were trained at 2026-12-01 on 1,927,667 rows,
  each row being one farm, one run, and one daylight half-hour. They are stored beside their
  climatology tables and capacity scales, and exported to the bundle.

**Caveat: the observed power of November 2026 is thin.** Between 42% and 78% of each farm's daylight
half-hours in November 2026 were observed in the table built for this experiment (52% to 96% on the
readings available later), against close to 100% in earlier Novembers, so the release networks saw
fewer recent rows than usual (the shortfall was not counted). The missing readings are not random:
three of the six farms have no zero readings at all since April 2026, and low-output half-hours are
missing more often than high-output ones, so the newest training targets, the release scores, and
the low climatology quantiles are probably biased upward. The release rows are the daylight
half-hours of the runs from 2026-12-01 to 2026-12-10 observed so far. Their 3,594 half-hours are too
few to compare with the 137,694 half-hours scored in the reproduction.

![Day-ahead forecasts of the release refit](fig1_release_days.svg)

![Day-ahead forecasts of the reproduction refit](fig2_reproduction_days.svg)

![One 14-day forecast of the reproduction refit](fig3_reproduction_horizon.svg)

## Checks

- **Torch versions (2.15.0 minus 2.14.1).** On all 252,550 reproduction fit rows the 20-seed median
  differs by 0.17 points of capacity on average (largest 2.4), and a single seed's median differs by
  0.89 points on average (largest over rows 30.7). On all 12,603 release fit rows the figures are
  0.16 points (largest 2.2) and 0.67 points (largest 33.0). The 20-seed mean therefore averages out
  most of the movement of single networks.
- **Quantile cap.** The quantile cap is the largest value a forecast quantile may take. The stored
  fits set it to 1.0 times the capacity scale. The maintainer decided on 2026-12-11 that the first
  release uses 1.025, resting on experiments 777 and 783 (which found no harm; experiment 783's
  confirmation was partly supported, with an interval that includes zero); this experiment does not
  test the cap. On the reproduction rows, cap 1.0 gives a CRPS of 2.8363 and cap 1.025 gives 2.8369.
  The share of readings above the forecast 99th percentile is 1.06% at cap 1.0 and 0.98% at cap
  1.025 (nominal 1%). On the release rows both caps give a CRPS of 1.0985 and a median absolute
  error of 3.77 points of capacity, with 0.47% of readings above the 99th percentile and 2.23% above
  the 95th.
- **Median error.** The mean absolute error of the median forecast is 10.482 points of capacity on
  the reproduction rows, equal to the stored 10.482 under PyTorch 2.14.1 (10.485 under 2.15.0).
- **Window-edge steps.** The ECMWF forecast arrives in 3-hour and then 6-hour windows, and the
  served median can jump at a window's edge. The jump is measured as in experiment 745: `R` is the
  signed square root of the mean squared jump at window edges minus that at control half-hours
  (knots away from edges and midpoints), in points of capacity. On the reproduction rows `R` is
  1.138 for 3-hour windows and 1.126 for 6-hour windows, identical to the stored PM30 values. On the
  release rows it is 0.479 (300 edge knots) and 0.585 (480 edge knots). The release figures come
  from 10 winter runs, when output is small, so they are not comparable with the reproduction
  figures.
- **Input extension.** The runs of 2026-11-01 to 2026-12-10 were built with experiment 745's
  functions. All 40 runs had every ensemble stamp. A rebuild of the runs of 2026-10-17 to 2026-10-31
  matched experiment 745's stored rows exactly.
- **Thin power.** The observed daylight share per farm in November 2026 is 42% to 78% in the merged
  table (32% at one farm in October 2026) and 52% to 96% on later readings, because the merged table
  keeps experiment 745's stored `actual`. The merged inputs keep experiment 745's stored `actual`
  for the rows built earlier, so 1,620 daylight training rows observed only after experiment 745's
  build (9 to 14 November) lack a target there. The missing targets reduce the training rows
  slightly, and we did not correct them.
- **Climatology.** All 576 month-and-half-hour cells exist for each farm; the smallest holds 26
  readings in the release table. Some low quantiles are negative because the raw power includes
  small negative readings, so the bundle states that production clips the table at 0 and sets every
  night quantile to 0.
- **Audit triggers.** None fired: the experiment has no contrast, no failed control, and no nested
  arm. The reproduction criterion is a stop rule, and it passed.
- **Median minus mean.** The fits store quantiles only, so no mean forecast exists to compare with
  the median.
- **Look-ahead.** Every input of a half-hour comes from the forecast run issued at 00:00 UTC alone,
  and the half-hour ends 12 to 347.5 hours after the run. Training rows have a valid time before
  2026-11-30 and a run before 2026-12-01.

## Method

- **Architecture.** One pooled network serves all six farms and has no farm input. It reads 18
  inputs: the ensemble mean and standard deviation of shortwave radiation, 2 m temperature, and 10 m
  wind speed; the ensemble means of relative humidity, longwave radiation, precipitation, and
  surface pressure; the mean and standard deviation of a fixed physics-based power estimate and of
  the cell temperature; the sun's elevation and the sine and cosine of its azimuth; and the lead in
  hours. It has two hidden layers of 64 units with GELU, and 9 outputs: the weights, means, and log
  standard deviations (clamped to −6 to 1) of a three-component Gaussian mixture centred on the mean
  physics-based power estimate. The 13 delivery quantiles of the bundle come from 40 steps of
  bisection over ±2 around that centre.
- **Weather inputs.** Each of the 51 ECMWF ensemble members goes through production's
  `_upsample_nwp_to_half_hourly` at the pinned commit, with the farm's coordinates. A half-hour is
  daylight when the sun's apparent zenith, from pvlib, is below 90° at the end label minus 15
  minutes; at night every quantile is 0.
- **Training regime.** The fit uses daylight half-hours with a valid time before 2026-11-30 and a
  run before 2026-12-01, with lead below 348 hours (1,927,667 rows; 1,494,237 for the reproduction).
  The target is cleaned power over the refit's capacity scale. The optimiser is AdamW (learning rate
  2e-3, weight decay 1e-4, batch 2,048) for 20 epochs, and the epoch with the lowest loss on the
  last 61 days is kept (the kept epoch ranged from 1 to 10, median 2). The 20 seeds are 100 to 119.
  The fit script is experiment 745's `e00745_solar_fit.py`, unedited. The GPU time was about 2,420
  seconds in total (about 41 minutes) for 80 fits across two PyTorch versions.
- **Measurement.** The reproduction is scored on the daylight half-hours of the runs from 2026-05-01
  with a valid time before 2026-07-01 (137,694 rows), against experiment 745's stored PM30 fits. It
  passes when the difference of the served CRPS is within two standard deviations of a difference of
  two independent 20-seed means, estimated from 500 random 20-of-30 subsets of PM30's 30 seeds.
  Scores at the two caps re-predict from the saved networks. In the three figures, the farm labels
  (Solar farm A to F) are shuffled once from operating-system entropy.

**Disclosure.** The reproduction fits and their score on PyTorch 2.15.0 were seen before this page's
plan was committed, so the prediction that the reproduction passes was written after that score was
known. The PyTorch 2.14.1 runs were requested later and had no separate prediction. The launcher
started the PyTorch 2.14.1 release fit in the same second that the 2.14.1 reproduction finished,
without waiting for the reproduction check, so the stop rule was not enforced for that fit. The
check passed afterwards, and the release fit is unchanged by the breach.

## Files

- `ml-experiments/00785-solar-release-refit-2026-12/e00785_extend_inputs.py`: builds the inputs of
  the runs of 2026-11-01 to 2026-12-10 and merges them with experiment 745's stored rows.
- `e00785_climatology.py`: writes each farm's climatology table and capacity scale.
- `e00785_repro_score.py`, `e00785_cap_scores.py`, `e00785_steps.py`, `e00785_torch_gap.py`: the
  reproduction test, the scores at the two caps, the window-edge steps, and the difference between
  PyTorch versions.
- `e00785_charts.py`: the three figures.
- `e00785_export_bundle.py` and `e00785_bundle_reference_check.py`: the bundle export and the
  standalone check that is copied into the bundle.
- `fit_chain.sh`, `record_environment.py`, and `HANDOVER.md`: the launcher, the environment record,
  and the handover notes.
- `data/ml-experiments/00785-solar-release-refit-2026-12/runs/torch-2.14.1/` and `torch-2.15.0/`
  (private): fits, networks, climatology, capacity scales, scores, and the environment record of
  each version; the 2.15.0 folder is the comparison.
- `data/ml-experiments/00785-solar-release-refit-2026-12/bundle/2026-12/` (private, never
  committed): the bundle exported from the PyTorch 2.14.1 fits.
- `data/ml-experiments/00785-solar-release-refit-2026-12/bundle/2026-12-torch-2.15.0/` (private, never
  committed): the same export from the PyTorch 2.15.0 fits, made later with `E00785_TORCH=2.15.0`.
