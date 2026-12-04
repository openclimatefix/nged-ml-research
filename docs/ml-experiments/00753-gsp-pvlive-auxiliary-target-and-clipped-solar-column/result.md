---
id: "00753"
slug: gsp-pvlive-auxiliary-target-and-clipped-solar-column
title: >-
  Does predicting PV_Live's solar load factor during pre-training, or feeding the grid supply point
  neural network an explicit clipped solar column, lower its CRPS at Bicker Fen?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores 240 pre-trained, 240 step-2, and 240 fine-tuned networks
  (2 arms, 12 folds, 10 seeds) and their forecasts at 13 levels, plus 4 gate fits; (2) more than
  one design is defensible (where the auxiliary head acts, how the solar load factor is defined);
  (3) it runs experiment 740's reviewed scripts through a new network class and a new launcher,
  and the import closure (experiment 669 and the 24 experiments under it) cannot be named without
  searching; (4) it touches no serving path and no degradation rule; (5) it changes no contract.
  The manager's brief sets the reviews: an Opus plan review, an Opus code review, a second Opus
  review of the fixed code before the long run, a review of the write-up against the printed
  report, a prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 740's arm R (the lag-enabled mixture-density neural network at series 28, Bicker Fen
  132kV, D1, and series 27, Walpole 132kV, D6) forecasts series 28 better at days 0 to 5 if (X) its
  pre-training also predicts PV_Live's solar load factor for the grid supply point's region, or (S)
  it reads an explicit solar load factor derived from the ensemble-mean shortwave radiation, with a
  learnable soft clip per grid supply point. Arm R misses about a third of the ensemble-forecast
  solar response at Bicker Fen, and the unmetered solar there is 1.4 to 1.6 times the DC capacity
  that PV_Live reports.
prediction: >-
  Written before any fit. At series 28, on valid times before 2026-07-01 and leads 0 to 5 days
  from the 12:00 UTC relabelled origin, each arm lowers the 13-level CRPS by at least 0.05 points of
  capacity against arm R's stored 10 seeds. Over all leads, each gain is under 0.05 points. The
  origin-known error slope (the slope of the median's error on the ensemble-mean shortwave
  anomaly) moves towards zero.
decision_rule: >-
  Two primary contrasts, each the 13-level CRPS of an arm's 10-seed quantile average minus the
  control's, at series 28, leads 0 to 5 days, valid times before 2026-07-01 (8 origin-month
  blocks): CX is arm X minus arm R, and CS is arm S minus arm R. The control is experiment 750's
  stored 10 seeds of arm R. Each interval is point plus or minus 2.2414 times the square root of
  the sum of the data variance (a month-block bootstrap of the per-row contrast, 20,000 resamples)
  and the seed variance (the delete-one-seed jackknife variance of each arm's 10-seed CRPS, summed
  over the arm and the control), at 97.5% (a Bonferroni correction over the 2 contrasts). Verdict
  map for each arm: supported if the interval's upper bound is below 0 and at least 7 of the 10
  seed pairs (arm seed i minus control seed i) are below 0; refuted if the lower bound is at or
  above 0; inconclusive otherwise. The size prediction is scored separately: met if the upper bound
  is at or below -0.05, failed if the lower bound is above -0.05, and not shown otherwise. Two
  known-answer gates come first (see "Stop rules").
benchmark: >-
  Experiment 750's stored arm R, seeds 0 to 9, 12 folds, 13 levels (not refitted). Also
  month-by-half-hour climatology and the production manual heuristic, as experiment 740 stored them
  for arm R.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median
  (percent of capacity), the MAE and mean error of the median in MW, q05 to q95 coverage, and q01,
  q05, q95, and q99 coverage and pinball loss, per series, by lead band and by month.
date: 2026-12-04
production_status: not-for-production
adopted_in: none
---

**Status: planned.** Nothing has been fitted. This page fixes the question, the contrasts, and the
rules for reading the result before any fit runs.

**The question.** The grid supply point neural network under-forecasts the solar response at Bicker
Fen (series 28), where unmetered solar generation is about 1.4 to 1.6 times its DC capacity. This
experiment tests two changes to experiment 740's arm R. Arm X adds a second training target in
pre-training, PV_Live's load factor (the fraction of capacity that PV_Live, the Sheffield Solar
estimate of GB solar output, reports for the grid supply point's region). Arm S adds two solar
columns to the weather encoder's inputs, one of them a soft-clipped solar load factor with a
learnable clip level per grid supply point. Each arm is compared with experiment 750's 10 stored
seeds of arm R.

**The verdict will read as a screen.** Experiment 750 put the seed-noise half-width of a 10-seed
against 10-seed contrast at 0.12 points of CRPS at series 28 on the selection months. The predicted
gain of 0.05 points is below that half-width, so "inconclusive" is the likely verdict unless a gain
is near 0.17 points, which is the 80%-power figure from experiment 750.

## Contrasts, decision rule, and verdict map

- **Primary contrasts.** CX is arm X minus the control and CS is arm S minus the control. Both are
  the CRPS of the 10-seed quantile average (levels averaged across seeds, then sorted, as in
  experiment 750), at series 28, leads above 0 and up to 120 hours from the 12:00 UTC origin, on
  valid times before 2026-07-01.
- **Secondary contrasts, reported and deciding nothing.** Series 27 on the same rows; both series
  over all leads; each lead band of experiment 740's scorer; the valid-time band 09:00 to 15:30
  UTC; all 12 months, descriptive only.
- **Interval.** As in the front matter's decision rule, with z = 2.2414. A t interval with 7
  degrees of freedom is printed beside it, as experiment 750's audit did.
- **Seed-pair agreement.** Pair i is arm seed i minus control seed i, on single-seed CRPS over the
  primary rows. The report counts the pairs below zero.
- **Verdict map, per arm.** Supported if the interval's upper bound is below 0 and at least 7 of
  the 10 seed pairs are below 0. Refuted if the interval's lower bound is at or above 0.
  Inconclusive otherwise.
- **Size prediction, scored separately.** Met if the upper bound is at or below -0.05. Failed if
  the lower bound is above -0.05. Not shown otherwise.
- **The experiment's verdict is the pair (CX, CS).** The write-up leads with whichever contrast
  decides a port. Arm X ships weights only, so a threshold of zero is its porting rule. Arm S
  changes the serving inputs, so a "supported" verdict for arm S leads to a described port, not a
  made one.
- **Selection rule.** No row with a valid time on or after 2026-07-01 informs a tuned choice.
  Every constant (the auxiliary weight 0.2, the softmin temperature 0.05, the column scales, the
  panel tilt, the starting clip level) is fixed in the plan before any fit.

## The arms

- **Control C: experiment 750's arm R, seeds 0 to 9.** Read from the stored 13-level forecasts,
  not refitted. The 120 files (12 folds by 10 seeds) are present and at the native 09:00 UTC origin.
- **Arm X (the auxiliary target).** Arm R plus an auxiliary head that predicts PV_Live's load
  factor, with loss weight 0.2, **in pre-training only.** Arm R freezes the weather and datetime
  encoders in step 2 and in fine-tuning, so a head that reads them can shape them only while they
  train. In step 2 and fine-tuning, arm X runs arm R's code path unchanged, so arm X differs from
  arm R only through its pre-trained weights. At serving the head is dropped by deleting the
  `aux_pv.*` keys of the weights.
- **Arm S (the clipped solar column).** Arm R plus two columns in the weather encoder's extra
  inputs in all three stages: `u`, a solar load factor, and `softmin(u, k_g)`, which clips `u` at a
  learnable level `k_g` per grid supply point, starting at 1/1.3 = 0.769. The network forms both
  columns from its own ensemble-mean shortwave input, so every weather value comes from an input
  that experiment 740's origin test already checks.
    - `u` is the shortwave over 1000 W/m², times one plus the clear-sky fraction `k` times the
      clear-sky tilt gain minus one. The tilt gain is the plane-of-array over horizontal
      irradiance of a south-facing panel at 35 degrees, from production's clear-sky shortwave
      curve. The gain stays in `u` because it is what turns horizontal irradiance into a solar
      load factor.
    - The softmin is `-0.05 log(exp(-u/0.05) + exp(-k_g/0.05))`.
- **Seeds and folds.** Seeds 0 to 9 and experiment 669's 12 monthly folds for both arms.
- **No combined arm.** A combined arm answers a question only if both X and S win, and then it is
  a follow-up of about 0.72 GPU process-hours.

## Stop rules

1. **Known-answer gates.** Arm X0 (auxiliary weight 0) and arm S0 (both solar inputs forced to
   exact zero, new weights initialised at zero) must each reproduce experiment 750's stored seed 0
   forecasts on 2 folds (2025-12 and 2026-06) to within 1e-4 of capacity. A gap from 1e-4 to 1e-3
   continues and is reported as loose, and the write-up says whether the gap is numerical or a
   wiring fault: a guard test compares the forward pass of each gate network with experiment 669's
   network on the CPU (it must agree to 1e-6), and arm S0's wider first layer can change the GPU's
   matrix-multiply kernel, which moves the last bits. A gap above 1e-3 stops that arm.
2. **Arm X's auxiliary loss must fall.** After 3 epochs of the smoke pre-training, the auxiliary
   validation loss must be below 0.8 times the loss of a constant predictor (the training rows'
   mean load factor). Otherwise arm X stops.
3. **Arm S's origin test must pass.** The test recomputes `u` for every test row from the ensemble
   run issued 9 hours before the origin, and asserts that it equals the network's own `u` to 1e-4.
   A negative control from the next day's run must differ on at least half of the daylight rows.
   If the test fails, arm S stops. Rule 2 runs right after the first two seeds' pre-training of
   arm X, and rule 3 runs on the two gate months right after gate S0, so either stops the arm
   before its step 2 and fine-tuning or its own fits; both repeat over every fold after the fits.

## Method

### Architecture

- **The neural network is experiment 750's arm R, unchanged except for the one addition per
  arm.** It is the lag-enabled mixture-density neural network of experiment 669, trained with
  series 28's sign repaired as in experiment 740, with the series 27 and series 28 pooled in one
  neural network.
- **Arm X's head.** A one-hidden-layer perceptron of 32 units that reads the weather encoder's
  output, the datetime encoder's output, and the series embedding, and returns one number. It is
  built last, under a fixed random seed, so every other module's initial weights are bit-identical
  to arm R's.
- **Arm S's columns.** The network un-standardises its `mean_shortwave` input, forms `u` and
  `softmin(u, k_g)`, scales both as (value - 0.1) / 0.2, and widens the weather encoder's first
  layer by 2 input columns that start at zero weight. The data side appends only the clear-sky
  shortwave and the tilt gain, which depend on valid time and location alone.
- **PV_Live labels (arm X).** The 2019-to-2026 market download, whose `time` is the start of the
  half-hour, shifted by 30 minutes to our end-of-half-hour labels, for the grid supply points
  `BICF_1` (gsp_id 24, series 28) and `WALP_B` (gsp_id 298, series 27). The label is generation
  over PV_Live's own capacity, and a missing value carries no loss. The label builder asserts, over
  the overlap with experiment 749's file, a correlation above 0.99 and a median absolute
  difference below 1 MW.

### Training regime

- **Schedule.** Experiment 750's: pre-training on ERA5 and CAMS pseudo-runs, a step 2 with a fresh
  mixer and frozen encoders, and a fine-tune with a 90-day half-life, in 12 monthly folds.
- **Auxiliary loss (arm X).** The mixture negative log-likelihood plus 0.2 times the mean over
  labelled rows of half the squared error of the load factor, scaled as (value - 0.1) / 0.2. Early
  stopping uses the main validation loss only.
- **Leakage rule.** PV_Live is ex-post and revised, so it is a training target only. Labels exist
  only for pre-training rows with valid time at least 3 days before the refit, the label rides as
  one extra column of the pre-training matrix only, and the model raises if a label column reaches
  the forward pass in evaluation mode.
- **Choices and caveats of the code review.** Weight decay (1e-3 at a learning rate of 5e-4) acts
  on arm S's clip parameters `r_g` too, a pull towards `softplus(0)` = 0.693 of about 5e-7 of
  `r_g` per step, which is negligible. `r_g` trains in step 2 and fine-tuning while the weather
  encoder weights that read the clipped column are frozen, so `r_g` moves only through the
  mixer's response, and the fitted `k_g` is logged after each stage. At a lag's own time the solar
  slots read 0, which is a load factor of 0.1 after the fixed scaling, the same convention as
  arm R's other extra weather columns. The PV_Live labels are the download's latest revisions
  (`updated_at` from 2026-05-09), so a fold before that date sees revisions made after its refit,
  and the 3-day embargo does not cover revisions; the labels are a pre-training target only. The
  clip-active share in the `k_g` log uses `u` from the unclipped short-wave, while the network
  reads the short-wave clipped at 5 standard deviations, which rarely differs. The label
  builder's alignment check compares PV_Live files over 2024-01 to 2026-10, which includes rows
  after 2026-07-01, but only as a pass-or-fail alignment test that tunes nothing.
- **Compute.** About 0.75 GPU process-hours per arm, 1.65 in total with the gates and the smoke
  run. The brief's 2.75 hours came from experiment 740's scaling, and experiment 750 measured 0.72
  hours for one 10-seed arm.

### Measurement

- **Primary measure.** The CRPS of the 10-seed quantile average at series 28, as above.
- **Checks beside CRPS.** The top decile of PV_Live's load factor (mean error of the median, MAE of
  the median, and CRPS); the fitted `k_g` per grid supply point and stage, with the share of
  daylight rows where `u` exceeds `k_g`; the smoothness of the median over consecutive half-hours;
  the median minus the mean; the window-edge step statistic; the origin-known error slope, with the
  control's own value printed first; the tail coverage and pinball tables; and the audit's seven
  triggers with the error of the median beside each contrast.
- **Origin rule.** Every weather input is the 00:00 UTC ensemble run issued before the origin,
  and a test asserts that no input looks past the origin.
- **Figures.** At least 10, covering both series: the contrasts by lead band, CRPS by lead, the
  seed pairs, forecast examples for series 28 and 27, a sunny day and a cloudy day showing `u`,
  `softmin(u, k_g)`, and PV_Live's load factor beside the medians, the `k_g` distribution, arm X's
  loss history, the top-decile error, and the smoothness and edge statistics. No metered generator
  is shown, and PV_Live is public.

## Files

- `ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/e00753_common.py`:
  the roots, the arms, the constants, and the review markers (`GateError` derives from experiment
  740's, so a stale marker exits 5).
- `e00753_run740.py`: runs experiment 740's scripts unchanged under this experiment's markers.
- `e00753_columns.py`: the PV_Live label builder (with the grid supply point name check), the
  clear-sky solar grid, which runs to 2026-12-31 so that it covers every test row, the reference
  formula for `u`, and the reader of experiment 633's node summaries that the checks and figures
  use.
- `e00753_model.py`: the network class with arm X's head and arm S's columns.
- `e00753_fit.py`: the fit script, with the origin test for `u`, the `k_g` log, and the auxiliary
  loss check.
- `e00753_grid.py`, `e00753_gate.py`: the fit grid and the known-answer gates.
- `e00753_score.py`, `e00753_report.py`, `e00753_checks.py`, `e00753_figures.py`: the scorer, the
  printed report, the checks, and the figures.
- `gpu.sh`, `run_fits.sh`, `run_score.sh`: the launcher and the chains.
- `test_e00753_guards.py`: the guard tests, including the label-column rule, equality with
  experiment 669's network at initialisation, and the solar-grid coverage.
- `data/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/`: written by
  the experiment, one folder per arm (`X`, `S`, `X0`, `S0`), `inputs/solar_grid.npz`, `checks/`,
  `logs/`, and `reviews/`.
- `data/studies/downloads/market/pv_live_gsp/pv_live_gsp.parquet`: read, PV_Live's half-hourly
  estimates for grid supply points 24 and 298.
- `data/ml-experiments/00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/inputs/ens_summary_nodes/`:
  read, the ensemble-mean weather summaries (`mean_shortwave`) of series 27 and 28.
