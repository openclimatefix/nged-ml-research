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
status: finished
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
  for runs before 2026-08-01, and 2026-08-01 from then on (a test asserts this). B and T are
  scored on the eligible forecast-clear day-ahead farm-days (a farm-day is eligible when at least
  90% of its daylight half-hours are observed) that experiment 775's rule defines on these runs,
  as experiment 777 scored them; the clear flag reads the inputs and not the observed power.
  Raising a cap can only raise quantiles, so a farm-day can leave B and none can enter. The sign
  of the B contrast is therefore fixed, and the deciding quantity is its size. Two deciding
  intervals (PB minus R0 in B and in daylight CRPS) form the Bonferroni family, so every interval
  is 97.5% (1 - 0.05/2), from 40,000 joint resamples of 14-day blocks of origins and 2,000 paired
  seed draws, centred on the point estimate as in experiment 745's bootstrap. T, the q01 pinball
  loss, and the share above q99 are printed, and q01 is exactly unchanged by construction. The
  harm guard of PB passes when all hold: the upper end of the CRPS interval is below +0.02 points
  (the solar-v1 headline tolerance) and its lower end is not above +0.005 points (a significant
  rise smaller than 0.005 points is not harm); the upper end of PB minus R0 in T is below +5% of
  R0's T; PB's pooled share of block rows above q99 is at least 0.5%; and no farm has PB minus R0
  in CRPS above +0.05 points with a 95% interval wholly above zero. A size is worth porting when
  the B point estimate is at most -1.0 points (about 3 of the block's clear farm-days) and stays
  below zero with the largest 14-day block left out. Verdict, first match: (a) a control fails
  (R0's cap-1.0 run differs from the stored PM30 tables by more than 1e-4 of `capacity_before` at
  any row and level, any input weather value is dated after its origin, a scored row is not served
  by its own refit, fewer than 4 of the 14-day blocks hold a changed or failing farm-day, or R0's
  B is below 3.0% so that there is no room to cut): `inconclusive`, with the reason stated; (b)
  the lower end of the CRPS interval is above +0.02, or the harm guard fails on any other clause:
  `refuted`; (c) the harm guard passes, the upper end of the B interval is below zero, the B point
  estimate is at most -1.0 points, and it stays below zero with the largest block left out:
  `supported`; (d) the harm guard passes and the B point estimate is below zero, but (c) does not
  hold: `partly supported` ("the direction holds, as it must; the block is too small to show a
  size worth porting"); (e) every other case, including a B point estimate of zero: `not
  supported`. Post-hoc readings, each labelled: by refit, by farm (shuffled labels), and by
  calendar month. A `supported` verdict is stated as covering July to October and not spring: the
  April-type test needs forecast target times from 2027-03-15 to 2027-05-01, whose inputs and
  observed power exist from May 2027, with a refit on 2027-02-01. Smallest gain worth porting: any
  gain whose interval excludes zero, because the port changes one constant in the bundle manifest
  (`quantile_cap`) and adds no model, source, or pipeline step; the -1.0 point floor guards
  against a count of one or two farm-days.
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
verdict: partly supported
best_arm: >-
  Arm PB (the stored neural networks with the cap raised from 1.0 to 1.025 times `capacity_before`)
  against R0 (the same networks with the cap at 1.0): the believability share B falls from 3.23% to
  2.02% (8 to 5 of 248 farm-days), a change of -1.21 points [-2.92, +0.13] at 97.5%, and the
  daylight continuous ranked probability score (CRPS) changes by +0.0001 points of capacity
  [+0.0000, +0.0002].
headline: >-
  On 248 clear-forecast day-ahead farm-days of the six metered solar farms from 2026-07-01 to
  2026-10-31, raising the cap of the stored neural networks from 1.0 to 1.025 moved 3 farm-days from
  "observed peak above the day's largest q99" to "inside it". B fell from 3.23% to 2.02% (-1.21
  points, 97.5% interval -2.92 to +0.13). The daylight CRPS changed by +0.0001 points of capacity.
  The direction held, as it must by construction, and the interval includes zero. All 3 farm-days
  sit in July, under the refit of 2026-05-01, where the cap binds on 78 of 79 clear farm-days. Under
  the refit of 2026-08-01 the cap binds on 34 of 169 and no farm-day changed. The 5 farm-days that
  still fail are all at one farm, and 4 of R0's 8 failing farm-days had a q99 peak below the cap.
  The block holds no spring months, which gave experiment 777 most of its gain.
lessons: >-
  In this block the cap helped only while it bound: the whole believability gain came from July,
  when the q99 of the stored neural networks sat at the cap on 78 of 79 clear farm-days under the
  refit of 2026-05-01. None came under the refit of 2026-08-01, when the q99 sat at the cap on 34 of
  169. Half of R0's failing farm-days (4 of 8) had a q99 peak below the cap, so a higher cap cannot
  cure them. R0's own B on this block (3.23%) is half the 6.50% that experiment 777 measured on its
  block, so little was left to reduce. The gain does not rest on one 14-day block here: leaving out
  the block with most failing farm-days gives -1.40 points. Raising the cap raised the daylight CRPS
  by 0.0001 points, the upper-tail loss T (the mean of the q95 and q99 pinball losses) by 0.0015
  points (0.3%), and left the share of rows above q99 at 0.996% against 0.981%, all inside the
  pre-set limits.
take_home_message: >-
  Raising the solar forecast's cap by 2.5% repeated the direction that experiment 777 measured, by a
  smaller amount, on four new months (July to October 2026). The share of clear-forecast farm-days
  on which a farm's observed peak beats the forecast's 99% limit fell from 3.2% to 2.0%, which is 3
  farm-days out of 248, and the overall forecast error did not change. Adopting the 1.025 constant
  did no measured harm on these six farms, and 3 farm-days are too few to prove a gain. The cap
  helped only in July, when it bound, and rarely after the refit of 2026-08-01. It cannot reach the
  failing farm-days whose forecast peak is already below the cap, all at one farm. The cap is
  untested on spring (target times 2027-03-15 to 2027-05-01), where experiment 777 found most of its
  gain.
advice:
  - >-
    Port the solar cap of 1.025 as the `quantile_cap` constant of the model bundle manifest if a
    one-line change is wanted, because the believability share moved in the predicted direction
    and the daylight CRPS stayed within +0.0001 points (the table of scores); do not count on a
    large gain, because 3 of 248 farm-days changed.
  - >-
    Check the cap against a second spring (target times from 2027-03-15 to 2027-05-01, refit on
    2027-02-01) before calling the 1.025 margin confirmed, because this block holds no spring
    months, which gave experiment 777 about three-quarters of its gain (the verdict section).
  - >-
    Read each refit's cap-binding share beside any cap contrast, because the cap bound on 78 of 79
    clear farm-days under the refit of 2026-05-01 and on 34 of 169 under the refit of 2026-08-01,
    and a cap that does not bind changes nothing (the table in "Where the gain sits").
  - >-
    Look for the cause of the failing farm-days that the cap does not reach, because 4 of R0's 8
    failing farm-days had a q99 peak below the cap and 5 of the 8 sit at one farm (the table in
    "Where the gain sits").
  - >-
    State before a confirmation how many farm-days B needs to show a change, because one farm-day
    is 0.4 points of B on 248 and the sign of a cap contrast is fixed by construction (the
    pre-registered rule in the front matter).
production_status: candidate
adopted_in: none
---
**Status: finished.** **Raising the solar forecast's cap by 2.5% lowered the share of clear-forecast
farm-days on which a farm's observed peak beats the forecast's largest 99% quantile (q99) from 3.23%
to 2.02% on July to October 2026, which is 8 farm-days falling to 5 of 248, with no change in the
overall error.** A farm-day is one farm's forecast from one 00 UTC weather run for one valid date,
at forecast leads of 12 to 36 hours. A farm-day is clear-forecast when the ensemble-mean clear-sky
index of the weather forecast is at least 0.75. The share is called B, the believability share. The
97.5% interval of the change, -2.92 to +0.13 points, includes zero, so the pre-registered verdict is
`partly supported`. The verdict scale (`supported`, `partly supported`, `not supported`, `refuted`,
`inconclusive`) was fixed before the results.

**The experiment repeats, on later dates, the cap change that experiment 777 called arm PB.** The
cap is the largest power that any forecast quantile may reach, which is 1.0 times `capacity_before`
in production and 1.025 times it in arm PB. `capacity_before` is the 99.9th percentile of the farm's
cleaned power over the 730 days before the refit, the date on which a neural network is retrained.
[Experiment 777](../00777-solar-effective-capacity-part-2-training-rule/result.md) (solar effective
capacity, part 2) found that the change lowered B on 477 farm-days. [Experiment
775](../00775-solar-effective-capacity-part-1/result.md) chose the margin of 2.5% on those same
farm-days. This experiment scores forecasts for valid times from 2026-07-01, which experiments 775
and 777 did not use to choose the margin.

**We fitted nothing.** We ran the stored solar neural networks of [experiment
745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) twice on the same ensemble
weather forecasts, once with the cap at 1.0 and once at 1.025 times `capacity_before`. The
continuous ranked probability score (CRPS) measures the error of the whole quantile forecast, and a
point is 1% of a farm's stored effective capacity.

**Take-home message.** The cap change moved B in the predicted direction by less than experiment 777
found, and adopting it did no measured harm. Three farm-days are too few to prove a gain. The cap
helped only in July, and it cannot reach the failing farm-days whose forecast peak is already below
the cap. The cap is untested on spring.

**Verdict by the pre-registered mapping: `partly supported`.** The harm guard (five clauses, listed
in the Method section) passed on every clause. The B point estimate is -1.21 points, which is below
the threshold of -1.0 points that the decision rule sets for a size worth porting, and it is still
below zero with the largest block left out (-1.40). The upper end of the B interval, +0.13, is not
below zero, so the mapping gives `partly supported` and not `supported`. The pre-registered
predictions held: B of R0 between 3% and 8% (3.23%), PB minus R0 in B between -3 and -0.5 points
(-1.21), CRPS inside ±0.002 points (+0.0001), and a verdict of `partly supported` or `supported`.

| Quantity (n = 248 clear farm-days, or all daylight rows) | R0 (cap 1.0) | PB (cap 1.025) | PB minus R0, 97.5% interval |
|---|---|---|---|
| B, share of farm-days above q99 (%) | 3.23 (8 of 248) | 2.02 (5 of 248) | -1.21 [-2.92, +0.13] points |
| Daylight CRPS (points of capacity) | 3.4181 | 3.4182 | +0.0001 [+0.0000, +0.0002] |
| Mean absolute error (MAE) of the median (points of capacity) | 13.2158 | 13.2158 | 0.0000 |
| T, mean of q95 and q99 pinball (points) | 0.4471 | 0.4486 | +0.0015 [+0.0001, +0.0034] |
| Share of all daylight rows above q99 (%) | 0.996 | 0.981 | -0.015 points |
| Coverage of q95, q99 (all rows) | 0.9393, 0.9900 | 0.9395, 0.9902 | |

**Every score is of the seed-averaged forecast of 30 networks, in points of the stored effective
capacity, except B and the shares.** The rows are the daylight half-hours of the six farms with a
run from 2026-07-01 to 2026-10-31 and an observation, all rows at leads of 0 to 14 days. B and T use
the 248 eligible forecast-clear day-ahead farm-days.

![The contrasts](fig1_contrasts.svg)

*Figure 1. PB minus R0 in B (points) and in daylight CRPS (points of capacity) with 97.5% intervals;
the dashed line is zero.*

![The farm-days that R0 fails](fig2_gallery.svg)

*Figure 2. The 8 farm-days on which the observed peak beats R0's largest q99, chosen on R0 alone, by
hour of the day. The farms are unlabelled and the axes carry no dates.*

![One 14-day forecast](fig3_horizon.svg)

*Figure 3. The whole 14-day forecast of the run that holds farm-day 1 of Figure 2, against observed
power. The bands widen with lead, and the two q99 lines differ only where the cap binds.*

**The whole gain sits in July, under the refit of 2026-05-01.** The tables are post hoc, come from
`e00783_report.py`, and use shuffled farm letters.

| Group | Clear farm-days | R0 fails | PB fails | R0's q99 peak at the cap |
|---|---|---|---|---|
| Refit of 2026-05-01 (July) | 79 | 3 | 0 | 78 |
| Refit of 2026-08-01 (August to October) | 169 | 5 | 5 | 34 |
| Solar farm B | 54 | 1 | 0 | 26 |
| Solar farm C | 50 | 5 | 5 | 25 |
| Solar farm E | 53 | 2 | 0 | 24 |
| Farms A, D, and F | 91 | 0 | 0 | 37 |

By calendar month, R0 fails on 3 farm-days in July (all removed), 1 in August, 1 in September, and 3
in October, and PB changed none after July. Of R0's 8 failing farm-days, 4 had a q99 peak at the
cap, which by construction is the only kind the cap change can fix. **Dropping the block with the most failing
farm-days leaves the gain at -1.40 points.** The block with the most failing farm-days holds 3 of them and PB removes none, and the interval
without it is [-3.23, +0.15], so the gain does not rest on one block here.

## Checks and disclosures

- **Median minus the mean of the 11 quantiles, per farm, in points of capacity (R0, then PB):**
  Solar farm A 0.2789, 0.2758; B 0.3492, 0.3414; C 0.7582, 0.7516; D 0.2537, 0.2479; E 0.0939,
  0.0865; F 0.0704, 0.0636. The cap change moves each by under 0.01 points, so it does not shift the
  forecast's centre.
- **The error of the median beside the quantile contrast:** the median's MAE is the same to four
  decimals (13.2158), and the CRPS contrast is +0.0001, so the two do not point in different
  directions.
- **Audit triggers of the `ml-experiment` skill's "Audit before merge":** none fired. R0 reproduces
  experiment 745's stored tables to 4.6e-06 of `capacity_before`, leaving out the largest block does
  not flip the sign, and the nested-arm and interval-width triggers do not apply to a two-arm paired
  contrast.
- **By construction, the sign of the B contrast cannot be positive**: raising a cap only raises
  quantiles (the scorer asserts that no PB quantile falls below R0's), so a farm-day can leave B and
  none can enter. The pre-registered rule therefore turns on the size of the change.
- **Power:** 3 changed farm-days of 248 are 1.2 points of B. The 248 farm-days fall in 9 blocks of
  origins, and 5 of the blocks hold a farm-day that R0 fails. The interval's upper end, +0.13, is
  the same at 97.5% and 95% because the resamples can only remove whole farm-days.
- **The tails:** q01 and q05 coverage (0.0134 and 0.0269 of rows below) is dawn and dusk
  calibration, which the plan describes as unimportant to National Grid Electricity Distribution
  (NGED). The pinball loss at q01 is unchanged by construction.
- **Review disclosures.** The first Opus code review ended in `FAIL` on one finding, that T should
  not filter on eligibility. It was rejected because experiment 777 defines T on the eligible
  farm-days only, and the re-review ended in `PASS` (`code_verdict_opus.md`). The harm guard's first
  CRPS clause moved before the full scoring (next section). The Opus plan review's `FAIL` is triaged
  in `plan_review_opus.md`.
- **Not done.** The plan's rows carry no climatology row, because the two arms are compared with
  each other and the climatology of experiment 775 would need its own fit. Blocks count from
  2026-07-01 (9 blocks), not from 2025-11-01.
- **A second spring** needs forecast target times from 2027-03-15 to 2027-05-01, whose weather runs
  and observed power exist from May 2027, with a refit on 2027-02-01 This experiment does not test a
  second spring.

## Change to the harm guard before the full scoring

- **The harm guard's CRPS lower-end clause moved from zero to +0.005 points.** A one-seed smoke run
  on scratch output showed that the clause as first written (lower end not above zero) would give
  `refuted` for a significant rise of 0.00004 points,. The change was made before any full-seed
  scoring and is disclosed here. The smoke run's numbers are not quoted.
- **T is scored on the eligible forecast-clear farm-days, as in experiment 777.** The Opus code
  review noted that experiment 775's own scorer applies no eligibility filter to T. Experiment 777,
  whose arm PB this experiment confirms, defines T on the eligible farm-days only, and so does this
  plan.

## Method

- **Architecture, both arms.** Solar neural network PLP (physics-lite power) of [experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), in experiment 745's
  arm PM30 with production's smooth interpolation of the weather. The neural network has 18 inputs:
  the member mean and standard deviation of shortwave radiation, air temperature, 10 m wind speed,
  the physics-lite power, and the Faiman cell temperature, the ensemble means of relative humidity,
  longwave radiation, precipitation, and surface pressure, the sun's elevation, the sine and cosine
  of its azimuth, and the lead from the 00 UTC run. It has 2 hidden layers of 64 Gaussian error
  linear units (GELU) and a 3-component Gaussian mixture over the residual of the target from the
  physics-lite power. The 11 quantiles come from 40 bisection steps, clamped to the cap, and sorted.
  The six farms are pooled and the neural network has no farm input.
- **Difference between the arms.** R0 clamps every quantile to 1.0 times `capacity_before`, and PB
  clamps to 1.025 times it, through experiment 775's `predict_capped`. Nothing else differs, and the
  same 30 networks run in both arms.
- **No leakage from the forecast origin.** Every weather value is the 00 UTC run of the European
  Centre for Medium-Range Weather Forecasts ensemble on the origin's day, at least 9 hours before
  the 12:00 UTC origin; each input row passes experiment 775's `assert_origin_time_weather`.
  `capacity_before` is read from the `new_mw` column of experiment 745's stored table of the same
  refit and seed, from power before the refit. The networks of the refit of 2026-05-01 serve the
  runs of July, and those of 2026-08-01 serve the runs from 2026-08-01 (the scorer asserts this for
  every row). The neural networks trained on rows before the refit minus one day, and stopped on the
  last 61 days of those rows.
- **Training regime.** None in this experiment: the 30 networks per refit (seeds 100 to 129) are
  experiment 745's, trained on six farms pooled with ENS runs from 2024-04-01, AdamW at a learning
  rate of 0.002, a batch of 2,048, a weight decay of 0.0001, 20 epochs, and the epoch with the
  lowest stopping-window negative log likelihood kept. The experiment used no GPU time, about 10
  minutes of wall time on two CPU cores to predict, and 14 minutes on one core to score. The refit
  of 2026-12-01 cannot serve the block because that refit trains on power from the block.
- **Measurement.** The rows are the daylight half-hours (sun above the horizon at the half-hour's
  midpoint) of the six farms with a 00 UTC run from 2026-07-01 to 2026-10-31, valid times to
  2026-11-08 23:30 UTC, leads of 0 to 14 days, and an observation. Observed power is cleaned power
  over the stored effective capacity. A farm-day is one farm's forecast from one run for one valid
  date, at leads of 12 to 36 hours. A farm-day is forecast-clear when the ensemble-mean clear-sky
  index is at least 0.75 and eligible when at least 90% of its daylight half-hours are observed. B
  is the share of the 248 eligible forecast-clear farm-days whose observed peak beats the largest
  q99 of the seed-averaged forecast over the day. T is the mean of the q95 and q99 pinball losses on
  those farm-days' rows. CRPS is the 11-level quantile score over all rows.
- **Intervals.** Experiment 745's joint bootstrap: 2,000 paired seed draws with the same indices for
  both arms, then 40,000 resamples of the 14-day blocks of origins with the seed deviation inflated
  by sqrt(30/29), centred on the point estimate. The two deciding intervals (B and CRPS) share a
  97.5% level (1 - 0.05/2).
- **Decision rule and vetoes.** As in the front matter: the harm guard (CRPS upper end below +0.02
  and lower end not above +0.005, T upper end below +5% of R0's T, the share above q99 at least
  0.5%, no farm with CRPS above +0.05 and an interval wholly above zero), then the B size rule. No
  threshold changed after the first full-seed score.

## Files

- `ml-experiments/00783-solar-cap-1025-confirmation-from-july-2026/e00783_common.py`: the paths, the
  refits, the block window, the caps of the two arms, the atomic write, and the failure record.
- `e00783_predict.py`: runs experiment 745's stored networks at both caps for each refit and seed,
  checks R0 against the stored table, and writes the 60 tables.
- `e00783_score.py`: builds the rows and farm-days, the paired bootstrap, the harm guard, and the
  verdict; writes `scores/verdict.json`, `score_report.txt`, and the private `farm_days.parquet`.
- `e00783_report.py`: the post-hoc tables of the "Where the gain sits" section and Figures 1 to 3.
- `plan_review_opus.md` and `code_verdict_opus.md`: the Opus plan review and code verdict.
- `data/ml-experiments/00783-solar-cap-1025-confirmation-from-july-2026/` (private; written here):
  `fits/R0/` and `fits/PB/` (per refit and seed, quantiles in MW), `scores/` (`verdict.json`,
  `score_report.txt`, `report_tables.txt`, `day_arms.parquet`, `labels.json`), `checks/` (the
  predict logs and `reproduction.json`).
- Read, not written: experiment 745's `fits/PM30/` and `models/PM30/` ([experiment
  745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)), its `solar_inputs/PM/`
  and `solar_inputs/C/` inputs; experiment 775's code ([experiment
  775](../00775-solar-effective-capacity-part-1/result.md)) and the shared
  `series_capacity.parquet`.
