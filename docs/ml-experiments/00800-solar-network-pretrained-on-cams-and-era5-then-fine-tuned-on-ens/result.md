---
id: "00800"
slug: solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens
title: >-
  Does a solar network pre-trained on 15-minute CAMS and ERA5 estimates of past weather and then
  fine-tuned on ENS forecasts have a smaller autumn bias and error than the network trained on ENS
  and than the network trained on past weather and fed ENS, and does a trailing 28-day bias
  correction add anything?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: planned
kind: other
date: 2026-12-13
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (quantile tables per refit and seed),
  network state files, and per-epoch loss histories in the data folder only. (2) More than one
  design would test the hypothesis: the plan fixes two routes (fine-tune the stored pre-trained
  network, arm F, and train one network on both kinds of rows with a source flag, arm M, then
  fine-tune it, arm MF) and asks the plan reviewer to challenge the fine-tune settings. (3) Spans
  code from experiments 666, 742, 745, 791, 792, and 795, imported without edits. (4) Touches no
  serving path, no degradation rule, and no production package. (5) Changes no contract. Reviews: a
  fresh Opus review of this plan, of the reused code (a diff against the reviewed commit), and of
  the write-up; the full tier (markers `code_review`, `smoke_review`, and `fixed_code_review`,
  recorded by the manager); the manager's audit; and a Sonnet prose review.
hypothesis: >-
  A solar network that is first pre-trained on 15-minute CAMS irradiance and ERA5 weather and then
  fine-tuned on ENS forecast rows (arm F) has a smaller autumn bias than the same network trained
  on ENS (arm E0), without a higher mean absolute error or continuous ranked probability score
  (CRPS), and has a lower CRPS than the pre-trained network fed ENS without fine-tuning (arm A2)
  without a larger autumn bias than A2's by more than 1.0 point. The mechanism is that pre-training
  teaches the map from irradiance to power without the bias of the ENS irradiance in the training
  years, and the short fine-tune on ENS rows restores the bands that A2 lacks (A2's forecasts of
  experiment 795 exceed their 99th percentile in 5.9% of observations, against 1.6% for E0).
prediction: >-
  Written before any fit. B(arm, block) is the mean over the block's origin months of the absolute
  monthly mean error of the median, in points of capacity (experiment 795's statistic). From
  experiment 795, block D: E0 5.46, E0B 3.44, A2 1.69. (1) Fine-tuning pulls the network back toward
  E0: B(F, D) is 3.5 (2.0 to 5.0), so the contrast E0 minus F on D is +2.0 (0 to +3.5) and the
  contrast F minus A2 on bias is -1.8 (-3.0 to -0.5). (2) The contrast on the mean absolute error,
  E0 minus F, is +0.2 (-0.3 to +0.6), because experiments 275 and 430 found a gain of 0.55% and a
  loss of 0.30% for the same step on the older backtest. (3) CRPS of F minus CRPS of E0 over Y is
  +0.1 (-0.1 to +0.3), and A2 minus F is +0.4 (+0.2 to +0.6), because the fine-tune widens the
  bands. (4) B(FB, D) is 2.4 (1.2 to 3.6), a gain of about 1.1 over F that the correction adds
  because F still carries part of E0's level error. (5) B(M, D) is 4.5 (3.0 to 6.0) and M minus E0
  on bias is +1.0 (-0.5 to +2.5); MF is within 0.5 points of F on bias. (6) Predicted verdict:
  `partly supported`, most likely because F's bias against A2 fails the 1.0 point limit, or `not
  supported` if the fine-tune restores E0's bias entirely.
decision_rule: >-
  Written before any fit. The rows, the blocks (D, K, Y), the bootstrap, the inflation, the
  28-day correction, and the harm guards are experiment 795's: daylight half-hours (sun at least 5
  degrees up) of the six metered solar farms on 00 UTC runs, leads 12 to 347.5 hours, refit age 0,
  origin months 2025-09 to 2026-11. D holds 2025-09, 2025-10, 2026-09, and 2026-10; K is 2026-11,
  scored once after the D facts are committed; Y is the 14 origin months 2025-09 to 2026-10 without
  the 2026-06-17 to 2026-06-30 origins. Intervals resample four origin blocks per month, 20,000
  resamples, seed 800, one set of draws for every arm, with deviations inflated by the square root
  of 4/3 (the uninflated interval is printed beside). Deciding contrasts at 97.5%: bias (B) and mean
  absolute error (MAE) of E0 minus F on D and K (C1), and CRPS of F minus E0 on Y (guard).
  Reference contrasts at 95%: A2 minus F on bias and CRPS (C2); E0B minus FB (C3); A2B minus FB
  (C4); F minus FB for what the correction adds (C5); F minus MF and E0 minus M (C6, C7). Smallest
  gain worth porting is 1.0 point of capacity on bias, because the fine-tuned network adds a
  second training stage and two data sources to the production retrain. MAE and CRPS carry a
  no-harm limit of -0.20 points on the point estimate (the arm may not be worse than the
  comparison by more than 0.20 points). Criterion (a): E0 minus F on bias is at least +1.0 on D
  with an interval that excludes zero, and E0 minus F on MAE and F minus E0 on CRPS (both signed so
  that positive is a gain) are at least -0.20. Criterion (b): A2 minus F on CRPS is at least +0.20
  with an interval that excludes zero, and A2's B minus F's B on D is at least -1.0.
benchmark: >-
  Arm E0 (11-input network trained and fed on ENS), E0B, A2, and A2B, all read from experiment
  795's stored forecasts (seeds 310 to 319, refits 2025-08-01 to 2026-11-01), and a
  month-by-half-hour climatology on the same rows.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  The mean error of the median by origin month and the block statistic B, the mean absolute error of
  the median (MAE), and the daylight CRPS, each in points of stored effective capacity, with the
  q01, q05, q95, and q99 pinball losses and the share of observations above q99.
production_status: not-for-production
adopted_in: none
---

**The plan registers the arms, the fine-tune settings, the contrasts, and the verdict mapping
before any fit.** Experiment 800 (a solar forecast network pre-trained on estimates of past weather
and then fine-tuned on ensemble forecasts) asks whether training in two stages keeps the small
autumn bias of the network that trains on past weather (arm A2 of
[experiment 795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md))
and the well-calibrated forecast ranges of the network that trains on ENS (arm E0), for the six
metered solar farms. The trailing 28-day correction of experiment 795 is applied on top to see
whether it still adds anything.

## Prior work

- **Pre-train then fine-tune on ENS for metered solar farms was screened twice in October 2026 and
  gained nothing.** Experiment 275 (the long-history neural head, arm L3) gained 0.55% (interval
  -1.20 to 0.00%), and experiment 430 (the unified solar forecaster, arm A6) was 0.30% worse than
  ENS-only. Both used a screening schedule without monthly refits, no bias correction, and the
  older backtest, and 430's pre-training rows were single-member.
- **No experiment combined a fine-tune with the trailing 28-day correction or used 15-minute CAMS
  for pre-training.** Experiments 791, 795, 796, and 797 trained on CAMS and ERA5 and fed ENS
  with no fine-tune. A mix of both kinds of rows with an input flag was tested in experiments 275
  (arm L2) and 284 (arm T3) only, and it beat ENS-only training by 0.47% (interval -1.11 to +0.07).
- **The gain from pre-training shrinks as the ENS history grows.** Experiment 707 (demand at six
  signed-MW Primaries) found that, and experiment 710's ENS-only recipe beat its three-stage
  recipe. Those experiments forecast demand, so they bear on this experiment only as a warning.

## Arms

Every arm uses experiment 745's mixture-density network (two hidden layers of 64 units, three
Gaussian components around the physics-lite power, 11 quantiles), AdamW with weight decay 1e-4,
batch size 2048, the capacity scale of experiment 666, the 1-day refit gap, and the 61-day
stopping window of experiment 795. The 16 monthly refits (2025-08-01 to 2026-11-01) and the seeds
310 to 319 are experiment 795's.

- **F: pre-train, then fine-tune on ENS.** The start is the stored best-epoch state of A2 for the
  same refit and seed (`models/solar_PLP_A2_<refit>_seed<seed>.pt` of experiment 795, trained on
  15-minute CAMS irradiance and ERA5 weather, standardised by the mean and standard deviation
  stored with it). All weights are fine-tuned on the ENS rows that E0 trains on (valid time before
  the refit minus 1 day, run before the refit, ensemble-mean inputs), at a learning rate of 2e-4
  (a tenth of the pre-training rate of 2e-3), for at most 8 epochs, stopping after 2 epochs
  without a fall in the ENS-fed loss on the 61-day stopping window and keeping the best epoch.
  At least one epoch is always taken, so F cannot equal A2.
- **FB: F with the trailing 28-day correction.** The multiplicative correction is experiment
  795's, defined exactly as for E0B and A2B: the ratio r of observed power to the seed-averaged
  median of the same arm over the farm's daylight half-hours whose valid time lies in the 28 days
  ending 1 day before the origin, clipped to 0.5 to 2.0, set to 1 under 50 daylight rows, applied
  to every quantile and the mixture mean, with the result capped at the capacity.
- **M: one network trained on both kinds of rows with a source flag.** The input is the 11
  columns plus a flag (0 on a row of analysis weather, 1 on a row of ENS weather). The rows are all
  analysis rows of A2's training window and all ENS rows of E0's, at their natural counts, trained
  from scratch for 20 epochs and stopped on the ENS-fed stopping window. The flag is 1 at forecast
  time. The 12 inputs are standardised on the fit rows.
- **MF: M fine-tuned on recent ENS only.** The same fine-tune as F (2e-4, at most 8 epochs, patience
  2, stopping window as above, flag fixed at 1), on the ENS rows whose valid time lies in the 365
  days before the refit minus 1 day.
- **MFB: MF with the trailing 28-day correction.** MB (M with the correction) is scored too, because
  the correction needs no fits.
- **Placebo, only if the plan reviewer asks.** The pre-training repeated on analysis rows with
  the power targets shuffled across days within the pre-training window, then fine-tuned as F. It
  tests whether F's gain over E0 comes from the pre-training information or from extra
  optimisation steps. It costs about 1.5 GPU-process-hours and is not in the estimate below.
- **References from stored forecasts of experiment 795:** E0, E0B, A2, A2B, and the
  month-by-half-hour climatology.

## Design

- **Rows and scoring are experiment 795's.** The scorer, the bootstrap, the blocks, the known-answer
  controls of the two reference families, and the verdict machinery are imported from the
  experiment 795 folder, and the new code only adds the fits, the arms' names, and the contrasts.
- **Look-ahead.** Every pre-training and fine-tune row has a valid time before the refit minus 1
  day and a run before the refit. Every scored row's ENS inputs come from its own 00 UTC run at or
  before the origin and equal the 11 ENS columns of experiment 792's table byte for byte. The 28-day
  window of FB, MFB, and MB uses valid times at least 1 day before the origin and runs before the
  origin. A check script asserts each row by row, and a unit test places an origin mid-window.
- **Known-answer controls.** The stored A2 state of refit 2025-09-01, seed 310, reloaded and scored
  through the new loader, must reproduce experiment 795's stored forecast table to within 1e-5
  points (this tests the loader and the standardisation, which F depends on). A fine-tune of 0
  epochs of F must equal A2 by the same test.
- **Fine-tune settings are fixed here and not tuned on D.** The learning rate, the epoch cap, and
  the patience are set to common values (a tenth of the base rate, 8, 2), and no run varies them.
  If the plan reviewer wants a sweep, it uses only the stopping window and the months outside D.
- **Stopping-window caveat.** A2's best epoch was chosen on analysis-fed stopping rows, and F's on
  ENS-fed ones, so F's stopping window is the ENS-fed loss of the same 61 days that E0 uses.
- **Not done by design.** No new data are downloaded, so no licence is accepted. The sources are
  the ones of experiments 791, 792, and 795 (CAMS from the Copernicus Atmosphere Monitoring Service,
  ERA5 from the Copernicus Climate Change Service, ENS from ECMWF open data), whose licences and
  links the write-up lists.

## Verdict mapping (first match)

- **(a) `inconclusive`:** a known-answer control fails, a look-ahead assertion fails, fewer than 8 of
  10 seeds finish for any fitted arm at any refit, or the stop line is reached before every arm
  finishes.
- **(b) `refuted`:** F is worse than E0 on bias and on CRPS, with both 95% intervals wholly on
  the side of harm.
- **(c) `supported`:** criteria (a) and (b) of the decision rule both hold on D, and the contrast of
  E0 minus F on bias on K is positive.
- **(d) `partly supported`:** exactly one of criteria (a) and (b) holds.
- **(e) `small gain`:** E0 minus F on bias is positive with an interval that excludes zero but is
  under 1.0 point, and no harm.
- **(f) `not supported`:** otherwise.
- **The correction and the flag are reported, not decided.** C3 and C4 answer whether a trailing
  correction adds to the fine-tuned network, and C5, C6, and C7 compare the routes. A finding on any
  of them goes in the take-home message and in `advice`.

## Advice followed and standing practices

- **Advice followed (experiments 795, 796, 797).** Compare any new level correction with E0B on the
  same rows; score the correction over the whole year and on the 99th percentile tail, not on the
  autumn alone; keep ensemble forecasts as training inputs when the bands matter; expect a large
  November under-forecast whatever the arm. This plan departs from none of them.
- **Standing practices.** Monthly refits, cleaned data (the `substation_zero` flags enter through
  experiment 792's tables), models saved in the data folder, stored forecasts reused as controls,
  q01, q05, q95, and q99 coverage and pinball loss, training and stopping-window loss plots per arm
  for one refit and one seed, a day-ahead and a 14-day forecast example against the observation
  (anonymised farm labels, days counted from the run, no calendar dates), a per-phase time log, the
  review gates, and the smoke test of one epoch per arm on the real device with outputs in a scratch
  folder. The farms' series appear only as aggregates and as labelled examples with no dates.

## GPU and CPU estimate, memory, and stop lines

- **GPU.** F needs 160 fine-tunes of at most 8 epochs on the ENS rows (about 10 seconds each, 0.45
  GPU-process-hours), M needs 160 fits on both kinds of rows (about 45 seconds each, 2.0), and MF
  needs 160 shorter fine-tunes (about 5 seconds each, 0.2). The estimate is 2.7 GPU-process-hours,
  and the plan is 3. Warn the manager at 4 and stop at 5. One GPU process on the cores the manager
  assigns, with one BLAS thread, under `systemd-run --user` with `MemoryMax=12G`, using
  `.venv/bin/python` and `taskset`, on torch 2.15.0.
- **CPU.** About 2 CPU-process-hours for the checks and the scoring, which streams one refit at a
  time with an expected peak under 8 GB (about 700,000 rows per arm, 11 quantiles, seeds read one at
  a time).

## Method

To be written when the experiment finishes. Architecture, training regime, and measurement are the
bullets of the "Arms" and "Design" sections above, restated for the arm that carries the headline.

## Files

- Code (to be added): `ml-experiments/00800-solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens/`,
  which holds the fit driver, the checks, the scorer for the new arms, the phases script with its
  review gates, and the charts, importing the folders of experiments 666, 742, 745, 791, 792, and
  795.
- Data (never committed): `data/ml-experiments/00800-solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens/`
  will hold `fits/`, `models/`, `scores/`, `checks.json`, `time_log.csv`, and `review/`. The
  experiment reads the stored states and forecasts of experiment 795 under
  `data/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/`.
