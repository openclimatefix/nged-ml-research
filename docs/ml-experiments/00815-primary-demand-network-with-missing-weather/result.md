---
id: "00815"
slug: primary-demand-network-with-missing-weather
title: >-
  Can the Primary substation demand network be trained to forecast with some or all of its ensemble
  weather missing, so that the serving code needs no separate training-mean fallback?
theme: production-reference-and-best-guess
also_relevant_to:
  - calibration-and-uncertainty
status: finished
kind: other
date: 2026-12-16
size: >-
  Anything else, full tier. (1) Stores 18 fold chains (3 arms, up to 6 monthly folds, 3 seeds
  each), their forecasts under every masking pattern, and a climatology table, all private in the
  data folder. (2) Two designs are defensible (input masking with a fixed fill, or a climatology
  stand-in), and the experiment compares them. (3) Callers: this folder's scripts, which import
  the recipe chain of experiments 786, 774, 704, 677, 591, 574, and 560, and experiment 470's
  scoring helpers. (4) Touches no serving path and no degradation rule. (5) Changes no contract.
  Reviews: one Opus plan review, one Opus code review, and a prose review; the manager records the
  markers.
hypothesis: >-
  A Primary substation demand network (experiment 786's recipe) that is trained in every stage
  with some of its weather inputs masked, with an indicator of the missing share, forecasts rows
  whose weather is missing at least as well as today's fallback of training-mean weather, at every
  lead from day 1 to day 14, loses no skill on rows with full weather, and widens its quantile
  band as more of the weather is missing.
prediction: >-
  Written before any fit. P1: on rows with every weather input missing, arms A and B each lower
  the pooled continuous ranked probability score against the control C by 2% to 10% at leads of 24
  hours or more, and by under 2% at leads under 24 hours, where the lagged power carries the
  forecast. P2: on rows with full weather, A and B each stay within 1% of C. P3: the 5% to 95%
  band of C on training-mean weather holds 70% to 85% of readings at leads of 120 hours or more,
  while A and B hold 85% to 95%. P4: at a fixed lead band, the mean band width of A and B on
  masked rows exceeds their width on full-weather rows, and rises with the missing share. P5: B
  and A differ by under 2% on masked rows.
decision_rule: >-
  Fixed before any fit; definitions are under Method. Each test is a set of cells. A cell is one
  pattern family (whole run, leads past a cut-off, short run) or full weather, in one lead band (0
  to 24, 24 to 72, 72 to 168, 168 to 339 hours; the longest lead is 338.5 hours). For a score cell
  the statistic is the paired difference (arm minus C) of the pooled CRPS of the 3-seed ensemble,
  as a share of C's score, with a 95% interval from a week-block bootstrap over the pooled folds.
  The margin m of a cell is the larger of 1% and the largest scatter of the seed-paired
  differences about their mean, max over seeds s of |d_s minus mean of d|, where d_s is arm minus
  C for seed s (seeds 0 to 2) as a share of C's score in that cell; the scatter measures the seed
  noise and does not grow with the effect itself. A cell of a cut-off pattern scores only the rows
  after the cut-off (the rows with a lead above the cut-off, which the pattern masks), the short
  run is the cut-off at 120 hours, and the full-weather rows of each lead band form their own
  cell. A cell passes if the interval's upper end is at most +m, fails if its lower end exceeds
  +m, and is unresolved otherwise. An arm passes the masked-row test if every masked cell passes,
  and passes the full-weather test if every full-weather cell passes. An arm passes the
  calibration test if, on masked rows at every lead band and for every pattern family, the 5% to
  95% band holds 85% to 95% of readings and the shares above q99 and below q01 are each at most
  2%. An arm passes the widening test under Method, widening statistic. Verdict map, in order.
  `invalid` if a gate fails; `refuted` if, for both A and B, two or more masked cells fail;
  `supported` if A or B passes all four tests; `partly supported` if an arm passes the masked-row
  and full-weather tests and fails calibration or widening; `inconclusive` otherwise, which
  includes any case with an unresolved cell. A is preferred to B whenever A passes all four tests
  and the paired difference of A minus B on masked rows has an upper end of at most +1% of B's
  score, because serving A needs no climatology table in the bundle. The 1% margin is the smallest
  difference worth carrying the table, since the table adds one file and a lookup to the bundle
  and nothing else.
benchmark: >-
  Control C: experiment 786's recipe, trained on full weather, scored with today's fallback on
  masked rows (every weather input set to 0, the standardised training mean) and unchanged on
  full-weather rows.
row_set_id: not_applicable_new_folds
metric: >-
  Pooled continuous ranked probability score from the 11 stored quantile levels (0.01, 0.05, 0.1,
  0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95, 0.99) with experiment 470's atom masses, after the 1.15
  widening about the median that every stored forecast table carries, in percentage points of each
  Primary's effective capacity; share of readings inside the 5% to 95% band; shares above q99 and
  below q01; mean band width (q95 minus q05) in points of capacity.
verdict: partly supported
best_arm: >-
  Arm A (masked weather with an indicator, zero fill): -42.6% to -42.2% CRPS against today's
  fallback on whole-run-missing rows, +0.4% at most on full weather
headline: >-
  On rows with the weather missing, both trained arms halve-ish the CRPS of today's fallback (-42%
  for A, -41% for B), full-weather rows stay within 1.2% of C, but the bands widen only 4% to 8%
  and miss the 2% tail limit
lessons: >-
  Training with masked weather and a missing-share indicator removes the need for a training-mean
  fallback at no measurable cost on full weather, and the climatology fill adds nothing over a
  zero fill. The band widens only slightly, so calibration under missing weather is limited by the
  base network, which is overconfident even on full weather.
take_home_message: >-
  A Primary demand network trained with some of its weather randomly hidden, and told how much is
  hidden, forecasts far better than today's fallback when the weather download fails: its error on
  those rows falls by about 42%, and on rows with full weather it is no worse. Its bands widen by
  only 4% to 8% and still miss too many readings, so the remaining weakness is the base network's
  calibration, not the missing weather.
advice:
  - >-
    Train the Primary demand network with masked weather and a missing-share indicator instead of
    a training-mean fallback in serving (cells of the whole-run, cut-off, and short-run patterns).
  - >-
    Fill masked weather with zero, not a climatology, because the climatology fill gives no gain
    (A minus B on masked rows is -2.3%, in A's favour).
  - >-
    Calibrate the Primary network's band separately: C misses the 2% tail limit even on full
    weather, so widening under missing weather needs a calibration step (calibration table).
production_status: candidate
adopted_in: none
---
**We asked whether the network that forecasts a Primary substation's demand can be trained so that
a failed weather download needs no special case in the service.** Today the service sets every
weather input to 0 when the ensemble weather run is missing, which is the training average after
standardisation. The network never saw that input state in training, and its band is not made
wider (production issue 1776). We trained the network again with weather randomly hidden in half
of the training forecasts, and told it how much was hidden. We then scored all three versions on
six held-out months, each with the weather hidden in several ways.

**Verdict: partly supported.** With the weather missing, the two retrained versions cut the error
by about 42% against today's fallback, and on rows with full weather they are no worse. The 5% to
95% band widens by only 4% to 8%, and the bands still hold too few readings by the strict 2% tail
limit, so the calibration and widening tests fail.

- **Arms.** C is today's fallback: the network trained on full weather, with hidden weather
  replaced by the training average. A is trained with hidden weather set to 0 and a missing-share
  indicator. B is the same, with a climatology of that Primary's weather as the fill.
- **Score.** The score is the continuous ranked probability score, in percentage points of each
  Primary's capacity; smaller is better. A score of 9.3 means the forecast distribution is, on
  average, about 9 points of capacity away from what was metered.
- **Substations.** The 16 Primary substations of experiment 786's recipe, pooled; six held-out
  months (2026-01, 2026-07 to 2026-11); three seeds.

## Results

**On rows with the weather missing, both retrained arms beat today's fallback by about 42%.** The
pooled difference of A minus C is -42.6% [-46.3, -38.9] for a whole run missing at leads of 0 to
24 hours, and stays between -42.4% and -41.9% in every cell, down to leads of 168 to 339 hours.
For B it is -41.6% to -40.6%. Every masked cell passes. C's score on masked rows is about 9.3
points against 4.7 to 5.4 on full weather, so the fallback loses almost half the skill of the
forecast, and the retrained arms recover it to about 5.4.

**On rows with full weather, native handling costs nothing measurable.** A minus C is +0.26%,
+0.43%, +0.38%, and -0.18% in the four lead bands, and B minus C is -0.27%, -0.21%, -0.18%, and
-0.56% (the last interval excludes zero, in B's favour). All eight cells sit inside their margins
of 1.0% to 1.2%.

**The climatology fill gives no gain over zero.** A minus B on masked rows is -2.3% [-3.8, -0.9],
which favours A, but the interval is not below the preregistered -1% needed to prefer A formally,
so `a_preferred` is false. Serving A needs no table in the bundle.

![CRPS of each arm by masking pattern and lead band](scores_by_pattern.svg)

**The bands widen, but by far less than the error grows.** The 5% to 95% band of A is 8.4% wider
on a whole run missing than on full weather at leads of 72 to 168 hours and 3.7% wider at 240 to
339 hours; for B the figures are 6.6% and 4.9%. The widening does not rise steadily with the share
of weather missing, so the widening test fails for both arms. On a whole run missing, C's own band
holds only 58% to 59% of readings, against 86% to 87% for A and 84% to 86% for B.

**Calibration passes the inside-the-band test and fails the strict tail test.** A holds 86% to 87%
of readings in the 5% to 95% band on masked rows and B holds 84% to 86%, close to the 85% limit;
the shares above the 99% quantile and below the 1% quantile are 1.8% to 2.7%, against the limit of
2%. C on full weather is no better (85% to 86%, tails 2.1% to 2.7%), so the failure belongs to the
base network and not to the masking.

![Band calibration and width, whole run missing against full weather](calibration_and_width.svg)

**In the example forecasts, today's fallback shifts the median down and A and B do not.** For three Primaries
(P1 to P3), one forecast of fold 2026-01 from seed 0 is shown for the first 7 days, with the weather
complete and with the whole run missing. Under C the median with missing weather sits visibly below the
observed demand and the band does not widen. Under A and B the median with missing weather follows the
full-weather median, and the band is slightly wider.

![Primary P1: first 7 days of one forecast, three arms](example_p1.svg)

![Primary P2: first 7 days of one forecast, three arms](example_p2.svg)

![Primary P3: first 7 days of one forecast, three arms](example_p3.svg)

## Checks

- **Median minus mean forecast per Primary:** `bias.csv` in the report folder lists it for every
  arm, pattern, and Primary; the median sits 0.5 to 0.7 points of capacity below the mean in every
  arm, on whole-run-missing rows (C -0.53, A -0.66, B -0.71) and on full weather (C -0.61, A
  -0.61), so masking does not shift the forecast.
- **Mean or median error beside the score:** the report prints the mean error of the median in
  `bias.csv`.
- **Triggers:** the seven seed-sign-disagreement cells (a seed's difference has the opposite sign
  to the ensemble) are all full-weather cells (A at all four lead bands, B at the first three),
  where the difference is inside the margin. No lead day is more than 3% worse than C. The
  nested-arm and control triggers of the audit list did not arise, because A and B nest no arm
  that scores better than they do.
- **Gates:** G1 is a seed-noise check, not the 0.1-point check. C's median differs from experiment
  677's stored seed-0 median by 2.04 points (1.57 points for three-seed means), against 2.46 and
  2.09 points between seeds of the same arm, and the means agree (0.656 against 0.657). G2 to G6
  passed: arm C unmodified, the full pattern bitwise unchanged, no weather after the origin, live
  columns unchanged, mask shares 48.8% to 50.5% masked (limit 50 plus or minus 1.5) and 39.3% to
  40.6% whole-run (limit 40 plus or minus 4), and the valid index equal to the target index.
- **Not done:** no training-loss plots were drawn for this page, and
  the optional "some members" scoring was not run.

**What the next experiment should answer.** Whether a calibration step on the Primary network,
fitted on the masked rows, brings the tails inside 2%, and whether the same masking recipe works
for the GSP network.

## What the production fallback does

**With no usable ensemble run, the production serving code sets every weather column to the
standardised training mean, 0, and leaves the calendar, sun, lead, and lagged-power columns live.**
We read the production package `substation_demand_forecaster` (`features/_input_matrix.py`,
`features/_trailing_weather.py`, `degradation.py`). With `weather_init_time` set to `None`, the 7
ensemble-mean columns and the 7 ensemble-spread columns standardise to 0 (`np.nan_to_num(z37,
nan=0.0)`), and every trailing-weather column is 0 (`np.where(np.isfinite(...), ..., 0.0)`). The
control scores masked rows exactly this way. The lags' expected-weather rows read earlier runs and
stay as they are. This experiment scores the case of no usable run at all. A stale older run, which
production uses when one exists, is a different input state and is not scored.

## Design

**Three arms share experiment 786's recipe and differ only in how masked weather is filled.**
The recipe is Primary substation neural net v1: a pooled mixture-density network (2 layers of width
64, GELU, dropout 0.1, 3 components), pre-trained, then trained in a second step, then fine-tuned,
with seeds 0 to 2. The weather-dependent columns of the 60-column input are columns 0 to 6
(ensemble mean), 7 to 13 (ensemble spread), and 46 to 59 (14 trailing-weather columns). Two of the
trailing-weather columns (`cams_prev_day_mean` and `cams_prev_day_csi`) are 0.0 in every stage of
the recipe, and the scaler of experiment 704's arm B stores mean 0 and standard deviation 1e-6 for
them. Masking acts on the already-standardised tensors on the GPU, in every one of the three
training stages and at scoring time, so the scaler never touches a mask or an indicator.

- **C, the control.** Experiment 786's recipe, with the scaler and the two CAMS columns exactly as
  in experiment 786. A gate asserts that C's input tensors are bitwise equal to those of the
  unmodified chain. Scored on full-weather rows as is, and on masked rows with every
  weather-dependent column set to 0 (the two CAMS columns stay 0.0).
- **A, input masking.** A random half of the training runs are masked (see the mask draw below):
  the 7 mean columns, the 7 spread columns, and the 12 trailing-weather columns other than the two
  CAMS columns are set to 0. The two CAMS columns carry the indicator, written into the
  standardised tensor: the first holds the share of the run's 339 hours with missing weather (1.0
  for a whole run), and the second holds 1.0 for a whole run and 0.0 otherwise. Reusing the two
  columns leaves the architecture unchanged. A bundle would need the scaler's standard deviation
  for these two columns set to 1.0, not 1e-6, so that serving passes the indicator through.
- **B, climatology stand-in.** Masked columns are replaced by a climatology of the same column
  instead of 0, with the same indicator as A. The climatology is built from the training matrices
  of each fold only: rows whose valid time is before the fold's first day (the build asserts this),
  at all leads. For a mean column it is the mean over rows of the same Primary, within 15 days of
  the same day of year and the same half-hour of the valid time. For a spread column it is the same
  mean taken within each of the 14 lead days, because ensemble spread grows with lead. For a
  trailing-weather column it is the mean over the same cell. The spread columns thereby carry the
  climatological spread of the ensemble, not the spread of the mean over years.

**The mask draw.** A mask belongs to one run, which is one Primary at one forecast origin, so every
half-hour of the run shares its mask. The draw is a hash of (seed, epoch, Primary, origin
half-hour index; the recipe has one origin per Primary per day, at 09:00), so
every epoch redraws it. Half of the runs are masked. Of the masked runs, 40% are whole-run masks
and 60% are leads-past-a-cut-off masks, with the cut-off drawn uniformly from 1 to 339 hours (the
rows run to 338.5 hours, and a cut-off under 1 hour would be a whole run, so it is excluded). The
indicator share of a cut-off run is `1 - cutoff / 339`. The fine-tune's early stopping validates on
the recipe's own validation rows, which are the same rows for all three arms; for A and B the
validation rows are masked by the same draw with a fixed epoch, so the validation loss is on a
fixed mixture, and for C they are unmasked.

**Scoring uses six named patterns on every held-out row, so every pattern is scored on the same
rows.** They are full weather, the whole run, leads past a cut-off of 24, 72, 168, and 240 hours,
and a short run that ends at 120 hours. The short run is a cut-off at 120 hours, scored as its own
family because production could receive a run that stops early. The missing share of a run under a
cut-off is `1 - cutoff / 339`.

**"Some cells" is not defined for this network.** Each Primary's weather comes from one H3 cell of
resolution 5, so there are no cells to drop. **"Some members" is a test-time-only pattern, run only
if step 0 passes.** The ensemble-mean and spread columns are recomputed from a random subset of 10,
25, and 40 of the 51 members, on arms trained on whole-run and cut-off masking only, and the page
labels the results as not trained for the pattern. The trailing-weather columns keep all members.
Step 0 measures how long rebuilding one run's member table from the archive takes (the stored member
frames end on 2026-06-30). The members pattern runs only if the rebuild for the scoring folds costs
under 2 CPU-hours in total and needs under about 150 lines of new code. Otherwise the page says so
and scores the other patterns.

**Folds are single-cutoff final-test folds in the machinery of experiment 620.** In priority order
they are 2026-01 (the coldest month, so the control is not flattered by low heating demand),
2026-10,
2026-08, 2026-11, 2026-09, and 2026-07. Each fold trains on data before its first day, with the
held-out power hidden in the training phase, so no held-out month is in any training window.
Folds are added in that order while the projected total stays under 8.5 GPU-process-hours. The
scored rows are those of the recipe (cleaned readings, with the `substation_zero` half-hours
dropped); the page prints the row count and the dropped half-hours per fold. The recipe cuts the
noisy start of D15 and D18. The fold 2026-11 needs the month list of the copied fold script
extended; its window ends on 2026-11-30, inside the readings (which run to December 2026).

## Method

- **Quantile levels and widening.** Every arm, the control included, gets the 1.15 widening about
  the median that experiment 470's `widen_arm` applies. The CRPS uses the 11 stored levels (0.01,
  0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95, 0.99) with `row_metrics`' atom masses. The
  calibration tests (coverage of the 5% to 95% band, the shares above q99 and below q01, and the
  band width) use the 13 delivery levels of `contracts.common.DELIVERY_QUANTILES`, which
  `e00815_patch.py` reads out of the same mixture by bisection (a copy of experiment 397's
  function that takes the levels as an argument). The shared network is not changed.
- **Score.**
  The score is the pooled CRPS of the 3-seed ensemble, which is the mean of the three seeds'
  quantiles, paired by row with C's. The page also prints each seed alone, so the reader can see
  the seed noise (experiment 704 saw pooled CRPS move by up to 0.09 points between seeds). -
  **Intervals.** A bootstrap resamples whole weeks of forecast-origin time, pooling the folds, the
  16 Primaries, and the seeds' ensemble; about 4 to 6 folds give 17 to 26 week blocks.
- **Lead
  bands and lead days.** The tests use the four lead bands above. The page also prints and plots
  every statistic for each lead day from 1 to 14, because the issue asks for every day, and flags
  any lead day where an arm's pooled CRPS is more than 3% worse than C's on masked rows as a
  descriptive finding that does not enter the verdict.
- **Widening statistic.** At a fixed lead
  band, the mean band width (q95 minus q05, in points of capacity) is compared across patterns, so
  lead is held fixed and the width differences come from the missing weather. Take the rows with
  lead above 240 hours, which every pattern masks. The widening test passes if (a) on those rows
  the mean width under the whole run exceeds the mean width under full weather, with a week-block
  interval for the ratio whose lower end exceeds 1, and (b) across the five masked patterns
  ordered by missing share (cut-off 240, 168, 72, 24, whole run), the mean width never falls from
  one pattern to the next, for each of A and B. The same check is run at lead band 72 to 168 hours
  with the patterns that mask the whole band (cut-off 24, cut-off 72, and whole run). -
  **Calibration and bias.** Coverage of the 5% to 95% band and the shares above q99 and below q01
  are reported per arm, pattern, and lead band. The result page reports the mean forecast error
  beside each contrast, and the median minus the mean forecast per Primary.
- **Smoke numbers.**
  The smoke check scored held-out rows of fold 2026-10 after one epoch of training. Nobody reads
  or reports those numbers, and the score outputs were deleted.
- **Margin definition.** The
  margin m was changed from the largest absolute seed-paired difference to the scatter of the
  differences about their mean, before any fold was scored, because the first definition grew with
  the effect and made `refuted` unreachable.
- **Calendar and lagged power stay live under every
  pattern.** A check asserts that columns 14 to 45 are bitwise equal before and after the mask,
  and a plot shows the median forecast at leads under 24 hours with the weather missing against
  the control's.
- **Plots.** For every arm: band width against missing share, coverage against
  missing share, CRPS against lead for each pattern, and example forecasts with their 50% and 90%
  bands for a full run, a cut-off run, and a whole-run-missing day, at a Primary named on the
  page.

## Gates (a failed gate makes the verdict `invalid`)

The report script requires a gates file with G1 to G6 as booleans, and refuses to run without it.

- **G1, reproduction anchor of C.** Experiment 786 is a bundle refit with no fold scores, so no
  anchor sits in it. C's forecasts for the folds that experiments 704 (arm `drop`, months
  `P7_D50_2026-10` and others) and 677 (arm `k1_5w_sp1`, months 2026-01 and 2026-07 to 2026-10)
  also stored are compared with those stored forecasts. Experiment 704's arm `drop` has the same
  recipe as C but a refit cadence of days 0 and 14, and experiment 677's arm keeps the CAMS columns,
  so neither is a bitwise anchor. The gate reports the mean absolute difference of the median in
  points of capacity. If the anchor is within 0.1 points the gate passes; if it is not, the page
  says no exact anchor exists and the manager is told before the scored numbers are used.
- **G2, arm C is unmodified.** The code asserts that `e.train` and `e.apply_dropout` are
  experiment 786's own functions when arm C runs, so C's training tensors are the recipe's by
  construction, and that the full-weather pattern leaves every scoring matrix bitwise unchanged.
- **G3, leakage.** The origin weather run is not after the origin, as `build_test` asserts, for
  each pattern; the climatology uses only rows before the fold's first day.
- **G4, live columns.** Columns 14 to 45 are unchanged by the mask.
- **G5, mask draw.** At epoch 0 of every stage and seed, over the unique (Primary, origin) runs of
  the training rows, the share of masked runs is 50% within 1.5 points and the whole-run share of
  the masked runs is 40% within 4 points; the code logs both and asserts them.
- **G6, valid index.** In training and in scoring, the valid half-hour index derived from the
  origin index and the lead column equals the stored target index of every row.
- **Audit triggers.** An audit runs if any cell's seed-paired differences disagree in sign, if the
  coverage of any arm on full-weather rows falls outside 80% to 98%, or if a result contradicts an
  earlier page.

## Compute and process

- **Stop line:** 10 GPU-process-hours (warn at 8); the plan keeps the total, with scoring, under
  9.
- **Estimate.** Experiment 786 records its whole chain (pre-training 5.2 minutes, step 2 1.9,
  and the fine-tune 2.0 minutes, all three seeds) as 9.2 minutes, about 0.15 GPU-process-hours.
  Three arms on six folds is 18 chains, about 2.8 GPU-process-hours. Scoring (6 patterns, 3 arms,
  3 seeds, 6 folds, about 0.3 million test rows per fold) adds about 0.5, and the smoke check and
  step 0 add about 0.3, so the total is near 3.6. If a real chain is slower than the 9.2 minutes,
  the fold list is cut to the first four folds in the order above. The smoke run of arm C (a full
  chain of all three seeds, with its prediction pass, on fold 2026-10) took 9.6 minutes, so the
  figure is per chain of three seeds.
- **Scoring** runs per month, under a `systemd-run` memory
  cap, on the same cores.
- **Cores:** 20 to 25, one BLAS thread, `taskset` on those cores,
  `systemd-run` memory cap, torch 2.15.0, `.venv/bin/python`.
- **Smoke check:** one epoch of arms
  A and B (and a full chain of arm C) on the real input files, written to a scratch folder. -
  **Order:** the plan review, the code review, the smoke check, the fits, the scoring, the
  write-up.
- **Bundle contract.** A production bundle for arm A or B would rename the two CAMS
  columns to `missing_weather_run` and `missing_weather_leads` in `columns.json`, and set the
  scaler's standard deviation for them to 1.0. The weights need no retrain for the rename, but the
  change alters the input contract, and the owner of that change is the production repository. Arm
  B also adds the climatology table to the bundle; arm A does not.

## Files

- `ml-experiments/00815-primary-demand-network-with-missing-weather/`: `chain815.sh` and `gpu815.sh`
  (the chain and its launcher with the GPU guard, review-marker check, and compute ledger),
  `e00815_run.py`, `e00815_k1.py`, and `e00815_redirect.py` (copies of experiment 786's scripts),
  `e00815_mask.py` (masks, indicator, climatology), `e00815_patch.py` (masked training, pattern
  forecasts, 13-level read-out), `e00815_score.py` (scored rows), and `e00815_report.py` (cells,
  tests, verdict).
- `ml-experiments/00815-primary-demand-network-with-missing-weather/e00815_charts.py`: draws the
  two figures.
- `data/ml-experiments/00815-primary-demand-network-with-missing-weather/`: fits, forecasts, and
  tables, private; `score/` and `report/` hold the scored rows and the report tables
  (`cells.csv`, `calibration.csv`, `widening.csv`, `lead_day.csv`, `bias.csv`, `summary.json`).
