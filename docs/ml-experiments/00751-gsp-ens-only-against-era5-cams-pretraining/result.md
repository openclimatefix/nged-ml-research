---
id: "00751"
slug: gsp-ens-only-against-era5-cams-pretraining
title: >-
  At the 2 grid supply points, does pre-training the lag-enabled neural network on ERA5 and CAMS
  beat training it on ECMWF ensemble forecasts alone?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
  - weather-products-and-blending
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores 240 stage-2 networks and 240 fine-tuned networks (2 new
  arms, 12 folds, 10 seeds), their forecasts at 13 levels, and new ENS-derived input caches for
  series 27 and 28 from 2020-10-15 to 2024-03-31; (2) more than one design defensibly tests the
  hypothesis (how long the ENS history is, whether the encoders stay frozen, which scalers the long
  rows use); (3) it patches experiment 740's import closure (experiment 669 and the 24 experiments
  under it), whose callers cannot be named without searching; (4) it touches no serving path and no
  degradation rule; (5) it changes no contract. Reviews, as the manager's brief sets them: Opus plan
  review, Opus code review, a second Opus review of the fixed code before the long run, an Opus
  review of the write-up against the printed report, and an Opus prose review (5 Opus reviews), plus
  an audit if a trigger fires. Sonnet agents write the code and the write-up.
hypothesis: >-
  At the 2 grid supply points, pre-training the lag-enabled mixture-density neural network on
  ERA5 and CAMS estimates of past weather teaches its weather encoder how sunshine drives the
  metered power, because CAMS measures the sunshine that the embedded solar panels received. A
  network trained on ECMWF ensemble (ENS) forecasts alone learns that response only through
  forecast cloud, whose error grows with lead. The solar signal at the grid supply points is two to
  five times larger, relative to capacity, than at the Primaries, where experiments 707 and 710
  found pre-training of little or no benefit.
prediction: >-
  Written before any fit. At series 28 (Bicker Fen 132kV, D1), on the selection months, the
  ENS-only arm O scores at least 0.05 points of capacity worse CRPS than the 3-step arm R3 at lead
  days 0 to 5 (C1 at least +0.05), and worse than arm R3L, which has the same long ENS history as O
  (C3 above 0). Arm R3L, which adds 2021-10-01 to 2024-03-31 to the ENS stage of arm R3, is within
  0.03 points of R3 over all leads (C4). As a description, not a test, the O minus R3 gap at days 6
  to 13 (C2) is expected to be smaller than at days 0 to 5. The prediction fails if C1's interval
  lies wholly below +0.05.
decision_rule: >-
  Five planned contrasts at series 28, each a 13-level CRPS difference over the selection months
  (valid times 2025-11-01 to 2026-06-30, 8 monthly folds): C1 = O minus R3 at lead days 0 to 5
  (the deciding contrast); C2 = O minus R3 at days 6 to 13; C3 = O minus R3L at days 0 to 5; C4 =
  R3L minus R3 at days 0 to 13; C5 = O minus R3 at days 0 to 13. Each arm's forecast is the
  quantile average of seeds 0 to 9, sorted. Each interval is the point estimate plus or minus t
  times the square root of the sum of two variances: the month-block bootstrap variance of the
  per-row contrast of the seed-averaged forecasts (8 blocks by origin month, `studies.bootstrap`),
  and the delete-one-seed jackknife variance, ((n - 1) / n) times the sum of squared deviations
  of the 10 leave-one-seed-out contrasts, with no rescaling. Seeds are paired by index: R3L and R3
  share step 1 at each seed, while the pairing of O with R3 is arbitrary, so O's jackknife is
  computed with each arm's seed left out in turn. t is the two-sided 99% quantile (Bonferroni over
  the 5 contrasts) of Student's t on 7 degrees of freedom, because the bootstrap has 8 blocks. The
  threshold for porting is zero, because every arm serves the same inputs and ships as weights
  only. Verdict map for the hypothesis, read on C1 and C3: supported if C1's lower bound is above 0
  and C3's point estimate is above 0 (pre-training, not the shorter ENS history, carries the
  gain); partly supported if C1's lower bound is above 0 and C3's point estimate is at or below 0;
  refuted if C1's upper bound is below 0; inconclusive otherwise. If C1's realised half-width
  exceeds 0.05 points, the experiment is reported as a screen and its verdict cannot be better
  than inconclusive; the predicted size of +0.05 is reported against C1 but does not change the
  verdict. Ship rule, read on the selection months: arm O replaces R3 in the shipped recipe only if
  C5's upper bound is below 0 and the same contrast's point estimate at series 27 is at or below 0;
  arm R3L replaces R3 only if C4's upper bound is below 0 and its series 27 point estimate is at or
  below 0; if both qualify, the one with the lower CRPS summed over the two series ships. If
  experiment 750's reproduction gate fails, this experiment has no control and stops before
  scoring. Series 27 (Walpole 132kV, D6) carries the same five contrasts as secondary readings,
  outside the family. The folds 2026-07 to 2026-10 are scored and reported as a confirmation
  reading only; they decide nothing.
benchmark: >-
  Arm R3, the ship candidate: experiment 750's 10 seeds of experiment 740's arm R (ERA5 and CAMS
  pre-training, step 2 on ENS, fine-tune with a 90-day half-life), read from experiment 750's
  stored forecasts. Also month-by-half-hour climatology and the production manual heuristic, as
  experiment 740 stored them for arm R.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels, by lead band (days 0 to 5 and 6 to
  13) and by valid-time band (09:00 to 15:00 UTC against the rest). Also the normalised MAE of the
  median (percent of capacity), the MAE and mean error of the median in MW, the share of readings
  below the median, q05 to q95 coverage, q01, q05, q95, and q99 coverage and pinball loss, the
  window-edge excess of the median at 09:30, 12:30, and 15:30 UTC (experiment 742's statistic),
  and a smoothness measure of the median (mean absolute second difference over half-hours, in
  points of capacity).
date: 2026-12-04
---

**Plan, written before any fit.**

**We ask whether the grid supply point (GSP) neural network needs to learn from estimates of past
weather before it learns from weather forecasts.** The neural network forecasts the power at Bicker
Fen 132kV (series 28, D1) and Walpole 132kV (series 27, D6), the two substations where the
transmission grid feeds NGED's distribution network in this project. Today it trains in three
steps. It first pre-trains on ERA5 (the European Centre for Medium-Range Weather Forecasts'
(ECMWF's) reanalysis of past weather) and CAMS (the Copernicus Atmosphere Monitoring Service's
satellite estimate of sunshine). It then trains on about two years of ECMWF ensemble (ENS) weather
forecasts, and finally fine-tunes on the last 730 days of ENS forecasts, weighting recent days more.
The alternative trains on ENS forecasts alone, but on a longer ENS history, from 2021-10-01.

**Each GSP carries two to five times more embedded solar than a Primary substation, relative to its
capacity, so pre-training on measured sunshine could matter more here than it did at the
Primaries.** At the Primaries, [experiment
707](../00707-ens-backfill-pretraining-gain-against-ens-history-length/result.md) (pre-training gain
against ENS history length) found pre-training changed CRPS by +0.019 points at the six signed-MW
Primaries and -0.041 at the eight MVA-only Primaries. [Experiment
710](../00710-ens-only-one-shot-training-recipe/result.md) (an ENS-only training recipe) found the
ENS-only recipe `FTh90d-i` 0.034 points better at the six. This experiment ports experiment 710's
ENS-only recipe to the GSP network of [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the GSP retrain after series 28's
sign repair).

## Arms

- **R3, the control: experiment 740's arm R recipe, seeds 0 to 9, read from [experiment
  750](../00750-gsp-lag-network-ten-seeds/result.md) (ten seeds of arm R).** Step 1 pre-trains the
  whole neural network on ERA5 and CAMS pseudo-runs from 2019-09. Step 2 freezes the weather and
  date-time encoders, gives the mixer fresh weights, and trains on ENS rows with flat weights. Step
  3 fine-tunes from step 2 with the encoders still frozen and a 90-day half-life. Steps 2 and 3
  read the 730 days before the cut-off, bounded below by the start of the cached ENS summaries, so
  the first ENS run trained on is 2024-04-10 for every fold from 2025-11 to 2026-04.
- **O, ENS-only: no step 1.** Stage A trains the whole neural network from random weights, with
  every part trainable, on ENS rows with valid times from 2021-10-01 to the cut-off, flat weights,
  experiment 740's pre-training learning rate and epoch limit, and early stopping on the held-out
  weeks of the whole window. Stage A is an `ft`-stage network, so it trains `mixer_ft`, which reads
  the ENS spread and lead columns. Every monthly offset knot is a trainable parameter in stage A,
  as in experiment 572's `OffsetFtOnly`, because in an `ft`-stage network every knot but the newest
  is a frozen buffer that arms R3 and R3L fill from pre-training. Stage A's knots are copied into
  the stage-B network, and a test asserts that arm O's knots from 2021-10 to the cut-off are not
  all zero. Stage B is arm R3's step 3 unchanged: the same rows, the same 90-day
  half-life, the same frozen encoders, started from stage A's weights. This is experiment 710's
  `FTh90d` (an ENS stage on the long window, then a 90-day fine-tune) on the GSP network. Arm O
  trains without synthetic event injection, as arm R3 does.
- **R3L, the 3-step recipe on the same long ENS history as O.** Step 1 is experiment 750's stored
  pre-trained network of the same fold and seed, so R3L and R3 share step 1 exactly. Step 2 reads
  ENS rows from 2021-10-01 to the cut-off instead of the last 730 days. Step 3 is R3's. R3L
  separates the two changes that arm O makes at once: C3 (O minus R3L) is the effect of
  pre-training at equal ENS history, and C4 (R3L minus R3) is the effect of the longer ENS history
  with pre-training kept.

**The research plan's arm R3h is dropped, because arm R3 already fine-tunes with the 90-day
half-life.** The plan proposed R3h as "the 3-step recipe with the 90-day half-life" from experiment
710's `M1h90`. Experiment 740's `Spec` sets `half_life=90.0` for arm P5, which arm R uses
(`e00574_fit.py`), so R3h would equal R3. R3L takes its slot.

**The ENS history starts on 2021-10-01, not on 2020-10-15.** Experiment 710's `FTh90d` used
experiment 707's window F, which starts on 2021-07-20, after the lockdown flag ends (the calendar
input `covid` is 1 from 2020-03-23 to 2021-07-19). Walpole's monthly mean power was also negative,
winter included, from 2020-05 to 2021-09, a regime unlike any month since. Starting both series on
2021-10-01 keeps both periods out of the two new arms. The input caches are still built from
2020-10-15, so that a later experiment can test a longer window without a rebuild.

**The long window has its own held-out weeks, and the fine-tune keeps arm R3's.** The 730-day
window is set in `e00397_prep.WINDOW_DAYS` and `e00510_common.WINDOW_DAYS`, and `select_rows` draws
its held-out weeks from the last 730 days only. Arm O's stage A and arm R3L's step 2 use the same
84-day purge cycle (`e00422_prep.purge_masks`, anchored at 2024-04-01) over the whole long window:
days 77 to 83 of each cycle are held out, and days 62 to 76 and 0 to 8 are purged. Both new arms
use the same rule, and the 3-day embargo applies. Stage B and step 3 keep the 730-day window, the
held-out weeks, and the embargo of arm R3 unchanged.

**Every scaler stays arm R3's.** The input standardiser, the per-series target mean and standard
deviation, the pooled lag statistics, and the B1 column scale are the ones arm R3 fits on its own
730-day rows. The long-window rows are standardised with them, and a test asserts that each fold's
scalers are byte-equal to arm R3's. Arm R3L must do this, because its frozen encoders were pre-
trained on inputs scaled that way. Arm O does the same, so that the two new arms differ from R3 only
in the rows of the stage before the fine-tune.

**A 15-minute CAMS pre-training arm (R3c) is not part of this experiment.** Arm R3 pre-trains on
the pre-training matrices of experiment 564, which carry hourly CAMS. Pre-training on 15-minute
CAMS needs those matrices rebuilt, and it changes step 1, so experiment 750's seeds would no longer
be its control. The arm belongs in its own experiment, after the ship decision of 2026-12-08. This
session fetches the 15-minute CAMS that it, and research plan item E4 (GSP solar capacity), need
(see "Data").

## What pre-training could teach at long leads

**At days 6 to 13 the ENS irradiance forecast is close to climatology, so pre-training can help
there only through the parts of the response that do not depend on that day's forecast weather.**
The research plan's diagnostic found that ENS forecast shortwave correlates with PV_Live's anomaly at
only 0.28 at days 6 to 13, and that arm R's error has no slope on it there. The parts that remain
are the seasonal and daily shape of solar output, the temperature response of demand, and the
calibration of the spread. Days 0 to 5 therefore decide (C1), and days 6 to 13 (C2) are read for
those other routes.

**A readout with climatological weather tests whether either arm uses the long-lead weather at
all.** At days 6 to 13, each arm is scored a second time, prediction only, with its 14 ENS columns
(the mean and standard deviation of 7 variables) replaced by their month-by-half-hour climatology.
The climatology is the mean of each column over the fold's 730-day fine-tune rows at the series'
cell whose lead is at least 147 hours from the 09:00 native origin (days 6 to 13 only), by UTC
calendar month and half-hour of the day. The restriction applies to the mean columns and to the
standard-deviation columns, so that the replacement spread is as large as the spread of the rows it
replaces. Only the forecast weather at the valid time is replaced. The B1 thermal-lag and solar-gain
columns and the lag-time expected-weather table read weather from before the origin, so they keep
their real values. An arm "moves" when the 95% paired month-block interval of its
climatology-minus-real CRPS excludes zero. If neither arm moves, neither arm uses the long-lead
weather, and C2 measures shape and calibration, not solar physics. This readout is descriptive and
outside the family.

## Data

- **ENS summaries for D1 and D6, 00:00 UTC runs from 2020-10-15 to 2024-03-31 (1,263 runs; the
  2024-01-03 run is missing from the archive).** Built with experiment 707's `run_summary`, which
  reads the archive through the production `Nwp.scan_delta`, for the two GSP cells only, into this
  experiment's data folder, beside links to experiment 633's 944 summaries from 2024-04-01.
  Experiment 707 flags an ENS resolution upgrade on 2023-06-27 and a change of source on
  2024-04-01. Experiment 707's step check runs at both dates on D1 and D6 before any fit, and its
  result is reported.
- **Stop rule before any fit: a known-answer check.** On the overlapping runs from 2024-04-01 to
  2024-06-30, the new summaries for D1 and D6 must match experiment 633's stored summaries to
  1e-4 in every column. The training rows rebuilt over the new summaries must match experiment
  633's stored rows key by key on the overlap (`e00633_nodes.check_overlap`).
- **Training rows, B1 thermal-lag and solar-gain columns, and expected-weather tables** are rebuilt
  for D1 and D6 into fresh folders, never into experiment 633's or 740's, because
  `e00560_data.raw_table` loads any existing cache without checking its length.
- **Power** is experiment 740's arm R grid (series 28 negated), which starts on 2019-09-17. The
  `substation_zero` flags for 2020-10-15 to 2024-04-30 come from the cleaned power table's
  `drop_reason`, the source of experiment 398's flag file, which starts on 2024-05-01. On
  2024-05-01 to 2026-03-05 the derived flags must equal experiment 398's for series 27 and 28.
- **15-minute CAMS.** Experiment 744 (ENS half-hourly interpolation) has fetched the 15-minute
  CAMS series at the D1 and D6 points from 2019-09-01 to 2026-06-30. This session fetches the same
  two points from 2026-07-01 to 2026-11-30 from the Atmosphere Data Store (free; the account has
  accepted the licence), following the `data-download` and `data-validation` skills. The manager
  assigned this fetch to the session on 2026-12-04, for research plan item E4 and a later 15-minute
  pre-training arm. No arm here reads it.

## Measurement

- **Rows:** experiment 740's 243,437 scored rows per series (365 daily origins at 12:00 UTC, 14
  days ahead). The verdict reads the selection months only. The folds 2026-07 to 2026-10 are a
  confirmation reading: the ml-experiment skill keeps valid times from 2026-07-01 for a finalist,
  and this experiment departs from it as experiments 740 and 750 did, because the ship candidate's
  backtest covers all 12 folds and the brief compares against it there.
- **Power:** a rough estimate from experiment 740's seed gap of 0.18 points puts the seed
  half-width of C1 near 0.14 points, so the predicted 0.05 points may be undetectable, and the
  screen rule above applies. C4 is better powered, because R3L and R3 share step 1 at each seed.
- **Tails and cost:** cold winter nights (December to February, 18:00 to 06:00 London time) are
  reported beside the tail table. The avoidable-curtailment cost does not apply, because the GSP
  network forecasts no generators.
- **Lead days** count from the 12:00 UTC contract origin: days 0 to 5 are leads below 144 hours,
  and days 6 to 13 are leads from 144 hours.
- **Every input with a valid time carries only what was known at the origin.** The origin-time test
  of experiment 740 runs on both new arms, and the hidden-power gate (every power reading from the
  cut-off on set to missing) runs on one fold at seed 0 for each new arm.
- **Robust to a missing ENS run:** the training rows of the missing 2024-01-03 run are absent, and
  serving is unchanged from arm R.
- **Figures:** CRPS by lead day for the three arms with intervals, the four contrasts, the
  climatological-weather readout, example forecasts at both GSPs (a winter and a summer day-ahead
  forecast and one full 14-day forecast), the smoothness measure, and the training and validation
  losses of stage A or step 2 and of the fine-tune for one fold and one seed per arm.
- **What would ship if O or R3L wins:** 10 weight files of that recipe refitted on data to
  2026-11-30 by `e00740_bundle.py`, with the serving inputs, the bundle layout, and the inference
  code unchanged.

## Compute

- **Scoring** streams one arm and one fold at a time; the expected peak is under 4 GB (243,437
  rows, 13 levels, 10 seeds, float32). A per-phase time log records each job's device and times,
  and the manager gets a "fits starting" line.
- **CPU (cores 30-31):** the ENS summaries, training rows, B1 tables, and expected-weather tables
  for D1 and D6, about 4 CPU core-hours.
- **GPU (cores 8-15, one GPU process, 12 GB cap, after experiment 746 ends):** arm O's stage A (about
  three times arm R3's step-2 rows, every part trainable) and fine-tune, arm R3L's step 2 and
  fine-tune, the readouts, and the hidden-power gates, about 2.5 GPU-process-hours, with a stop line
  of 4. Experiment 740's fits peaked at 475 MB of GPU memory and 3.2 GB of RAM.

## Standing practices

- Followed: monthly refits; cleaned data (`substation_zero` flags, counts reported per fold); every
  fitted network and its loss history saved in the data folder; stored predictions reused
  (experiment 750's forecasts and pre-trained networks); origin-time inputs shown by a test;
  example forecasts and loss plots; tails; a per-phase time log; a code review and a smoke test
  before the first fit; draft pull request.
- Not applicable: the D15 and D18 cut (both series are GSPs); the few-fold screen (the arms are
  compared on the ship candidate's 12 folds); load-shift scenarios; the synthetic world gallery
  (nothing is simulated); anonymisation of generators (series 27 and 28 are substations).
- No calendar input beyond arm R's own, which every arm shares.
