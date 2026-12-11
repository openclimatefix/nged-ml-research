---
id: "00783"
slug: solar-cap-1025-confirmation-from-july-2026
title: >-
  Does raising the solar neural network's cap from 1.0 to 1.025 times the effective capacity still
  cut the share of clear-forecast days on which a farm's output beats the forecast's 99% limit, on
  forecast target times from 2026-07-01?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - calibration-and-uncertainty
status: planned
kind: other
date: 2026-12-11
size: >-
  Anything else. (1) Stores private Parquet forecast tables (30 seeds, 2 refits, 2 caps), served
  forecasts, scores, and printed reports in the data folder only; fits nothing and saves no network.
  (2) More than one design would test the hypothesis: prediction-only runs of experiment 745's
  stored networks (chosen, because arm PB of experiment 777 ran the same cap change on
  retrained networks) or a fresh refit at
  2026-12-01 (rejected: the refit reads power from before 2026-12-01, so it would train on the
  confirmation block). (3) Spans code from experiments 745, 775, and 777, whose prediction and
  scoring functions this folder imports unedited, and whose callers are listed in those
  experiments' Files sections. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract and no production package. Review tier: light (CPU-only prediction and scoring, no fit,
  an estimated 0.3 core-hours against the cap of about 1 GPU-process-hour), so the Opus verdict
  file replaces the review markers. Reviews: one Opus plan review, one Opus verdict file on the
  code, one review of the write-up against the printed report, and one prose review.
hypothesis: >-
  On forecast target times from 2026-07-01, which no earlier experiment used to choose the margin,
  running the six metered solar farms' stored networks (experiment 745's arm PM, 30 seeds) with the
  cap raised from 1.0 to 1.025 times `capacity_before` lowers the believability share B (the share
  of forecast-clear day-ahead farm-days whose observed daily peak beats the day's largest q99)
  without raising the overall daylight CRPS by 0.02 points of capacity or more.
prediction: >-
  Written before any confirmation-block number exists. (1) R0's B (cap 1.0) on the block is between
  3% and 8%. (2) PB minus R0 in B is between -3 and -0.5 points, smaller in size than experiment
  777's -4.19, because the block holds no April-type fortnight (777's gain outside that fortnight
  was -0.95 points). (3) PB minus R0 in daylight CRPS is inside ±0.002 points. (4) The verdict is
  `partly supported` or `supported`, and `partly supported` is the likelier.
decision_rule: >-
  Fixed before any confirmation-block number exists: the margin is 1.025 and the rule is
  experiment 775's `predict_capped` with the ceiling at 1.025 times `capacity_before`; no other
  margin is run. Rows: the daylight half-hours (sun above the horizon at the half-hour's midpoint)
  of the six farms with valid time from 2026-07-01 to 2026-11-08 23:30 UTC, at leads of 0 to 14
  days, from the 00 UTC runs of 2026-07-01 to 2026-10-31, each served by its own refit: 2026-05-01
  for runs before 2026-08-01, and 2026-08-01 from then on (a test asserts this). B and T are scored
  on the eligible forecast-clear day-ahead farm-days (a farm-day is eligible when at least 90% of its
  daylight half-hours are observed) that experiment 775's rule defines on these runs, as experiment
  777 scored them; the clear flag reads the inputs and not the observed power. Raising a cap can only raise quantiles, so a
  farm-day can leave B and none can enter. The sign of the B contrast is therefore fixed, and the
  deciding quantity is its size. Two deciding intervals (PB minus R0 in B and in daylight CRPS)
  form the Bonferroni family, so every interval is 97.5% (1 - 0.05/2), from 40,000 joint
  resamples of 14-day blocks of origins and 2,000 paired seed draws, centred on the point
  estimate as in experiment 745's bootstrap. T, the q01 pinball loss, and the share above q99 are
  printed, and q01 is exactly unchanged by construction. The harm guard of PB passes when all hold:
  the upper end of the CRPS interval is below +0.02 points (the solar-v1 headline tolerance) and
  its lower end is not above +0.005 points (a significant rise smaller than 0.005 points is not
  harm); the upper end of PB minus R0 in T is below +5% of R0's T; PB's
  pooled share of block rows above q99 is at least 0.5%; and no farm has PB minus R0 in CRPS above
  +0.05 points with a 95% interval wholly above zero. A size is worth porting when the B point
  estimate is at most -1.0 points (about 3 of the block's clear farm-days) and stays below zero
  with the largest 14-day block left out. Verdict, first match: (a) a control fails (R0's cap-1.0
  run differs from the stored PM30 tables by more than 1e-4 of `capacity_before` at any row and
  level, any input weather value is dated after its origin, a scored row is not served by its own
  refit, fewer than 4 of the 14-day blocks hold a changed or failing farm-day, or R0's B is below
  3.0% so that there is no room to cut): `inconclusive`, with the reason stated; (b) the lower end
  of the CRPS interval is above +0.02, or the harm guard fails on any other clause: `refuted`;
  (c) the harm guard passes, the upper end of the B interval is below zero, the B point estimate
  is at most -1.0 points, and it stays below zero with the largest block left out: `supported`;
  (d) the harm guard passes and the B point estimate is below zero, but (c) does not hold: `partly
  supported` ("the direction holds, as it must; the block is too small to show a size worth
  porting"); (e) every other case, including a B point estimate of zero: `not supported`. Post-hoc
  readings, each labelled: by refit, by farm (shuffled labels), and by calendar month. A
  `supported` verdict is stated as covering July to October and not spring: the April-type test
  needs forecast target times from 2027-03-15 to 2027-05-01, whose inputs and observed power exist
  from May 2027, with a refit on 2027-02-01. Smallest gain worth porting: any gain whose interval
  excludes zero, because the port changes one constant in the bundle manifest (`quantile_cap`) and
  adds no model, source, or pipeline step; the -1.0 point floor guards against a count of one or
  two farm-days.
benchmark: >-
  R0, experiment 745's stored arm PM30 networks run with the cap at 1.0 times `capacity_before`
  through the same code as PB (checked against 745's stored tables), as the paired reference of
  every contrast.
row_set_id: solar_cap_confirmation_2026-07_to_2026-11_v1
metric: >-
  The believability share B; the upper-tail pinball loss T (mean of q95 and q99) on the rows of the
  forecast-clear day-ahead farm-days; daylight CRPS (11 levels) and the normalised MAE of the median
  on all block rows; q01, q05, q95, and q99 coverage and pinball loss; the share of rows above q99;
  the clip-binding share (rows with q99 within 0.5% of the cap); the median minus the mean of the
  forecast per farm; all in points of the stored effective capacity, except B and the shares.
---
**Status: planned.** *Plan only: no number exists yet.* We ask whether raising the solar forecast's
cap by 2.5% (the cap is the largest output that the forecast allows, set from the farm's earlier
power) still cuts the share of clear-forecast days on which a farm beats the forecast's 99% limit,
on four months that no earlier experiment used to choose the margin. We run the already-trained
networks of [experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)
twice on the same weather forecasts, once with the cap at 1.0 and once at 1.025, and compare the two.
This follows arm PB of [experiment
777](../00777-solar-effective-capacity-part-2-training-rule/result.md), which found a drop of 4.19
points in that share on the 477 farm-days of [experiment
775](../00775-solar-effective-capacity-part-1/result.md), the same farm-days that chose the margin.

## What the plan commits to

- **No fit.** The confirmation reuses the 30 stored networks per refit of experiment 745's arm PM at
  the refits of 2026-05-01 and 2026-08-01. The refit of 2026-12-01 cannot serve the block, because it
  trains on power from the block.
- **Compute.** CPU only, an estimated 0.3 core-hours (experiment 777's equal prediction phase took 638
  seconds for 3 refits), with a memory cap of 16 GB, streamed one seed at a time.
- **Data horizon.** The inputs hold 00 UTC runs to 2026-10-31 and the scorer's observed
  power reaches past 2026-11-08, so the
  block is 4 months of origins. It holds no April-type spring. A second spring needs target times to
  2027-05-01, so its data arrive in May 2027.
- **Origin-time weather.** Every input row passes experiment 775's `assert_origin_time_weather`.
- **Anonymisation.** Farm labels are shuffled as in experiment 775, no dates appear on axes, and no
  farm's series is shown with a name or identifier.
- **Reported beside every metric:** the normalised MAE of the median, the median minus the mean per
  farm, and the pre-registered triggers of "Audit before merge".

## Amendment before the first scored run

- **The harm guard's CRPS lower-end clause moved from zero to +0.005 points.** A one-seed smoke run
  on scratch output showed that the clause as first written (lower end not above zero) would give
  `refuted` for a significant rise of 0.00004 points, which no tolerance of the plan supports.
  The change is made before any full-seed scoring and is disclosed here. The smoke run's numbers
  are not quoted.

- **T is scored on the eligible forecast-clear farm-days, as in experiment 777.** The Opus code review
  noted that experiment 775's own scorer applies no eligibility filter to T. Experiment 777, whose
  arm PB this experiment confirms, defines T on the eligible farm-days only, and so does this plan.

## Planned code

- `e00783_rows.py`: the block's rows, forecast-clear farm-days, and 14-day blocks, importing 775's
  functions with the window moved to 2026-07-01.
- `e00783_predict.py`: the networks of experiment 745's arm PM30 run at caps 1.0 and 1.025 through
  `e00775_predict.predict_capped`, with the cap-1.0 table checked against the stored table.
  Experiment 775's code stops at the
  refit of
  2026-05-01, so this folder passes the refit list, the window, and `capacity_before` (read from the
  `new_mw` column of experiment 745's stored tables) explicitly.
- `e00783_score.py`: the four contrasts, the harm guard, the verdict, and the printed report, using
  experiment 745's joint bootstrap.
- `e00783_charts.py`: the figures, each following the `dataviz` skill.
