---
id: "00756"
slug: gsp-msa-level-following-arms-part-1
title: >-
  Does the axial-attention demand network, given ways to follow a shift in the demand level,
  forecast the two grid supply points better than the production GSP network (arm R)?
theme: production-reference-and-best-guess
also_relevant_to:
  - lagged-power-and-error-correction
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores about 370 fitted state files of the axial-attention
  network (40 three-stage fits of arm M0 and 120 two-stage fits of arms M1 to M3 over 8 monthly
  folds and 5 seeds, plus 2 gate fits), their forecasts at 13 levels, loss
  histories, and score tables, about 1.5 GB in all; (2) more than one design defensibly tests the
  hypothesis (which level-following mechanism, where an added input enters the network, how many
  seeds, whether the GSP's children enter as rows), so the plan fixes one and gives each choice its
  reason; (3) it adapts experiment 713's network, experiment 716's history path, and experiment
  725's history-weather rule to experiment 740's GSP input closure (experiment 669 and the
  experiments under it), whose callers cannot be named without searching; (4) it touches no serving
  path and no degradation rule; (5) it changes no contract. Reviews, set by the manager's brief:
  an Opus plan review, an Opus design review, an Opus code review, a second Opus review of the fixed
  code before the long run, a smoke run, an Opus results review, a review of the write-up against
  the printed report, a prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 713's axial-attention demand network (the MSA), trained at series 28 (Bicker Fen
  132kV, D1) and series 27 (Walpole 132kV, D6) with one of three level-following additions (M1:
  training on injected persistent level steps that shift history and target together; M2: an
  explicit input, the night-time level of the last 2 days minus that of the last 14 days; M3:
  PV_Live's estimate of the GSP region's solar generation as a history channel, at least 48 hours
  old at the origin), forecasts series 28 with a lower CRPS than experiment 740's arm R averaged
  over experiment 750's 10 seeds, because a network that reads 14 days of the GSP's own readings
  and is taught to carry a recent level forward can follow the month-scale level swings that
  experiment 748 found arm R misses.
prediction: >-
  Written before any fit. At series 28, on valid times before 2026-07-01 and all leads from 0 to
  336 hours after the 12:00 UTC origin: (a) M0, the MSA with no addition, does not beat arm R (C0's
  point estimate at or above zero), because the MSA's newest reading is 24 hours old at the 09:00
  UTC origin (experiment 713 hides the newest 48 half-hours) against arm R's 3.5 hours, and the
  MSA trains on 2 series; (b) M2 beats arm R by at
  least 0.10 points of capacity (C2's point at or below -0.10), M2 beats M0 (D2 below zero), and
  more than half of D2's gain falls on the half-hours within 14 days after a detected level shift.
  M2's input covers only the night, where experiment 748 found the median well calibrated (48.9%
  of readings below it), so M2 can address only the night part of the error unless a midday input
  is added (see the pre-fit checks). The prediction fails if C0's point is below zero, if C2's
  point is above -0.10, if D2 is at or
  above zero, or if the post-shift slice carries less than half of D2. The likeliest verdict row is
  8 (`inconclusive`), because the expected half-width of each counted interval is about 0.2 to 0.3
  points at series 28.
decision_rule: >-
  Four counted contrasts, each the 13-level CRPS of an M arm's 5-seed quantile average minus arm
  R's 10-seed quantile average (experiment 750's stored forecasts), at series 28, all leads, valid
  times before 2026-07-01 (8 origin-month blocks, 2025-11 to 2026-06): C0 (M0 minus R), C1 (M1
  minus R), C2 (M2 minus R), and C3 (M3 minus R). Each interval is the point plus or minus z =
  2.4977 (two-sided 98.75%, a Bonferroni correction over 4 contrasts) times the square root of the
  data variance (a month-block bootstrap of the per-row contrast, 8 blocks, 20,000 resamples) plus
  the seed variance (the delete-one-seed jackknife variance of each average, summed over the arm
  and arm R), as in experiment 753. The smallest gain worth porting, g, is 0.17 points of capacity
  at series 28: porting any M arm adds a new model family and a history-matrix pipeline to
  production (M3 also a daily PV_Live feed), and 0.17 is experiment 750's 10-against-10 seed-noise
  half-width at series 28 (0.1232, a 97.5% figure with z = 2.2414) rescaled to the counted 98.75%
  level (times 2.4977 / 2.2414, giving 0.137) and to 5 seeds against 10 (times the square root of
  1.5, giving 0.168). The scaling assumes that the MSA's seed variance equals arm R's, which the
  report tests by printing both standard deviations.
  Each nested reading Dk is Mk minus M0, paired by seed, with a 97.5% interval of the same form; it
  is not counted. Verdict, first row that matches: (0) stopped, a stop rule fired, verdict as the
  stop rule states (the timing-gate stop gives no verdict, and the manager decides); (1)
  `invalid`, a leakage, poison, or origin-time test failed on a scored run;
  (2) `failed`, an arm has fewer than 4 seeds on any of the 8 folds; (3) `supported`, for some
  k in 1 to 3, Ck's upper bound is below 0, Ck's point is at or below -g, at least 4 of the 5 seed
  pairs (Mk seed i minus R seed i) are below 0, and Dk's point is below 0; (4) `small gain`, for
  some k in 1 to 3, Ck's upper bound is below 0 and Dk's point is below 0, and row 3 fails; (5)
  `partly supported`, C0's upper bound is below 0, or some Ck (k in 1 to 3) has its upper bound
  below 0 with Dk's point at or above 0 (the MSA helps, the level-following addition does not);
  (6) `refuted`, the lower bounds of C1, C2, and C3 are all above -g, which rules out a gain worth
  porting; (7) `not supported`, the screen's
  futility rule fired; (8) `inconclusive`, every other case. Stop rules: the timing gate stops the
  run and asks the manager if the projected total exceeds 8 GPU-process-hours; after the four screen
  folds (2025-11, 2026-01, 2026-03, 2026-06) the run stops with row 7 if every M arm's 5-seed CRPS
  at series 28 is at least 0.40 points above arm R's on the same rows (an interim reading), and
  stops for a bug audit, with no verdict, if any M arm scores worse than climatology there; the
  run stops at 8.0 GPU-process-hours spent, whatever the phase. Extra seeds are left to a
  follow-up experiment, and the verdict is read at 5 seeds.
benchmark: >-
  Experiment 750's stored arm R, seeds 0 to 9, 13 levels, the folds 2025-11 to 2026-06
  (not refitted). Also month-by-half-hour climatology and the production manual heuristic, as
  experiment 740 stored them for arm R. M0 is the reference for the nested readings D1 to D3.
row_set_id: >-
  backtest_year_2025_11_to_2026_10_daily_12utc, restricted to valid times before 2026-07-01 for
  every counted and secondary reading.
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels. Also the normalised MAE of the median,
  the MAE and mean error of the median in MW, the share of readings below the median by month,
  q05 to q95 coverage, q01, q05, q95, and q99 coverage and pinball loss, per series, by lead band
  (days 0 to 1, 1 to 3, 3 to 7, 7 to 10, and 10 to 14), by month, and in the three level-shift
  slices; the level-swing oracle gain of experiment 748; the follow share on injected steps; and
  two smoothness measures (the lead-day seam excess at 12:00 UTC and experiment 742's window-edge
  excess).
date: 2026-12-05
---

**Plan, written before any fit.**

**We ask whether a neural network that reads a grid supply point's last 14 days of readings, and is
taught to carry a recent change in the demand level forward, forecasts the two grid supply points
better than the network production serves.** A grid supply point (GSP) is a substation where the
transmission grid feeds NGED's distribution network. Series 28 (Bicker Fen 132kV, D1) and series 27
(Walpole 132kV, D6) are the two GSPs in this project. Production serves arm R of [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the GSP retrain after series 28's
sign repair), a lag-enabled mixture-density neural network. [Experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md) (the diagnosis of
series 28's median bias) found that arm R's error at series 28 holds an offset that swings from +48
MW to -27 MW between months, and that removing each month's own median error would gain 0.315
points of continuous ranked probability score (CRPS, in percent of capacity). That 0.315 is the
headroom a level-following network could at most remove in a month-constant form.

**The network under test is the axial-attention demand network (the MSA) of [experiment
713](../00713-msa-axial-attention-demand-network-part-1/result.md).** The MSA forecasts one target
day of 48 half-hours from a matrix of the 14 previous days, with attention along the days and along
the half-hours. At the Primaries, the MSA followed any level change in its history, lasting or
temporary ([experiment 713](../00713-msa-axial-attention-demand-network-part-1/result.md) and
[experiment 726](../00726-msa-candidate-follow-share-on-injected-shift-bank/result.md), the follow
share on an injected shift bank). At the GSPs that habit may help, because the maintainer expects
more lasting level shifts there, and Walpole's reading stepped from about 300 MW to 497 MW on
2026-10-19 ([experiment
669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md), the
one-year backtest at the bulk and grid supply points).

## Arms

**Each arm is the MSA plus at most one change, so each nested reading Dk = Mk minus M0 isolates one
mechanism.**

| Arm | What it is | Stages fitted | New parameters |
|---|---|---|---|
| M0 | Experiment 713's selected arm (frozen pre-trained encoders), at the 2 GSPs, with experiment 725's live-buildable history weather; no PV_Live | 1, 2, and 3 | none |
| M1 | M0 trained on injected persistent level steps that shift the history from the step's onset and the whole target row together | 2 and 3, from M0's stage 1 of the same fold and seed | none |
| M2 | M0 plus one explicit input per sample: the GSP's night-time level over the 2 newest history days minus its night-time level over all 14 | 2 and 3, from M0's stage 1 | about 400, all starting at zero |
| M3 | M0 plus PV_Live's GSP-region solar generation as a channel of each history token, visible only where at least 48 hours old at the origin | 2 and 3, from M0's stage 1 | about 2,300, experiment 716's history path, starting at zero |

- **M0 is "the MSA as it stands".** M0 is experiment 713's `M1` arm, whose weather, date-time, and
  embedding encoders are loaded from the pre-training of the production network for the same fold
  and seed and frozen. M0 uses the frozen date-time encoders exactly as arm R does, so it memorises
  no calendar pattern beyond arm R's. At the GSPs those encoders come from experiment 750's arm R
  pre-training
  (`pretrained_K_LG35_B1/<month>_s<seed>.pt`), which was trained only on data before each fold's
  cutoff. M0 keeps experiment 713's stage 3 lag-only temporary shifts from experiment 581's bank,
  which teach the MSA not to follow a move that has ended. The history rows read the weather that
  a live service holds at the origin, by the rule of [experiment
  725](../00725-msa-live-buildable-history-weather/result.md), which moved CRPS by -0.005 at the six
  signed-MW Primaries.
- **M1's steps are persistent and are rewarded for being followed.** In stages 2 and 3, each
  training sample receives a step with probability 0.3. The onset is drawn uniformly over the
  sample's visible history tokens only (the 672 history half-hours less those hidden by the 24-hour
  power delay), so up to 14 days of post-step history are visible. The depth is
  drawn uniformly from 3% to 30% of effective capacity, with a random sign, and is added to every
  history token at or after the onset and to every target token, in standardised units. The range
  covers experiment 748's month-scale offsets (+48 MW and -27 MW, 28% and 16% of series 28's
  capacity). Missing half-hours stay missing. This design follows experiment 710's synthetic
  switching with the opposite reward, as the GSP research plan of 2026-12-04 proposed.
- **M2's input is origin-known and free of solar.** The night half-hours are those whose period
  ends from 22:30 to 03:00 UTC, which are dark at both GSPs all year. The input is `Δ`, the mean
  standardised reading over the visible night half-hours of the 2 newest history rows minus the same
  mean over all 14 history rows, with a flag that is 1, and `Δ` 0, where fewer than 8 night
  half-hours are visible in the 2 newest rows. `[Δ, flag]` enters through a zero-initialised linear
  map (2 to 64) added to every target-row token, and as 2 extra head inputs with zero weights, so an
  M2 network loaded from M0's stage 1 gives M0's output exactly until training moves the new
  weights. `Δ` is a night-only measure, and experiment 748 found the median well calibrated at night
  (48.9% of readings below it) and too high at midday (58.0%). M2 can therefore address only the
  night part of the error. The pre-fit check of M2's reach pre-registers the response: add a midday
  `Δ` column to M2 only if the check shows a midday correlation above the night correlation, and
  otherwise state the limit on the page.
- **M3's PV_Live channel obeys the 48-hour rule.** PV_Live's half-hourly generation for `BICF_1`
  (`gsp_id` 24, series 28) and `WALP_B` (`gsp_id` 298, series 27), stamped at the half-hour's end as
  [experiment 753](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md) (the
  PV_Live auxiliary target) established, is divided by the series' effective capacity. A history
  token sees the value only where its end stamp is at or before the 09:00 UTC native origin minus
  48 hours. The newest history row (age 2) is therefore hidden in full, the row of age 3 is
  visible up to 09:00 UTC two days before the origin day, and the older 12 rows are visible. The
  value enters through experiment 716's history-token path (`PvNet` arm `H`), which starts at
  zero.

**The GSP's BSPs and Primaries do not enter as rows.** The GSP research plan of 2026-12-04 listed
them, but [experiment
715](../00715-msa-neighbour-row-group-in-the-axial-attention-demand-network/result.md)
found no gain from neighbour rows at the Primaries, and building the child rows would roughly double
the input work. The manager's brief for this experiment defines the four arms without them.

## Design

- **Series and sign.** Series 28 and series 27, pooled in one network per fold and seed, as arm R
  pools them. Series 28 carries experiment 740's corrected sign everywhere: training rows, history
  rows, and the truth are read through experiment 740's arm R observed-power file and
  `cleaned_truth`, and a check asserts that series 28's mean cleaned reading is positive and equals
  the rebuilt cleaned table. The earlier MSA experiments never trained on series 28.
- **Folds.** Arm R's backtest folds from 2025-11 to 2026-06, each refitted on the first of its
  month with daily 12:00 UTC origins and a 14-day horizon, which are the 8 folds whose valid times
  decide every reading. The folds 2026-07 to 2026-09 are not fitted: they decide nothing and would
  cost about 1.9 GPU-process-hours. The fold 2026-10 is not fitted either, because the ERA5 weather
  table ends on 2026-10-31 and does not cover that fold's forecast windows (a departure from the
  first plan, which fitted it at 2 seeds for report-only plots).
- **Seeds.** Seeds 0 to 4 for every arm. Arm Mk's seed s starts stages 2 and 3 from M0's stage 1
  state of seed s, so every Dk is paired by seed. The control is arm R's 10-seed average. Ten
  seeds per M arm would double the cost to about 11 GPU-process-hours. Five seeds carry three
  limits. The square-root-of-1.5 scaling of arm R's seed noise assumes that the MSA's seed variance
  equals arm R's, and the report prints the MSA's measured seed standard deviation beside arm R's.
  The delete-one-seed jackknife of 5 seeds has 4 degrees of freedom, so its variance estimate is
  weak. Experiment 750's 0.1232 is a 97.5% figure, so the plan rescales it to the counted 98.75%
  level (about 0.17 from seed noise alone, after the 5-seed scaling) and sets g at that value, so
  that a gain at the porting threshold is no smaller than the seed noise. The counted half-widths
  are expected to be 0.2 to 0.3 points and the oracle headroom is 0.315 points, so only a
  near-total recovery of the level swing is detectable. Nothing extends the seeds mid-run, because
  a rule that adds seeds when an interval is close would be optional stopping.
- **Training regime.** Experiment 713's three stages: stage 1 on daily origins from 2019-10 to the
  cutoff with ERA5 and CAMS target weather; stage 2 on the 730 days before the cutoff with the ECMWF
  ENS 00:00 UTC run, targets cut 3 further days; stage 3 with targets cut 7 further days, a 90-day
  recency half-life, and experiment 581's lag-only shifts. AdamW, batch 256, patience 8, block
  dropout of history power as in experiment 713. Every training process sets the cleaned power to
  NaN from the cutoff on; prediction runs in a separate process. Two stated departures, both because
  a pass at the GSPs holds about one eighth of the samples of a pass over the 16 Primaries: the
  warm-up lasts 3 passes instead of 300 steps (300 steps would be about 20 passes of stage 1 and the
  whole of stages 2 and 3), and the pass cap is 120 with no rerun, where experiment 713 capped at 60
  and reran capped stages at 120.
- **Read-out.** The 3-component mixture is read out at NGED's 13 delivery levels by bisection on the
  mixture's distribution function (experiment 740's `mixture_quantiles_at`), rescaled to shares of
  capacity, and stored in experiment 750's layout (native 09:00 UTC origin, 13 levels and the mean),
  so experiment 740's `scored_window` relabels both the M arms and arm R to the 12:00 UTC origin.
  The seeds' quantiles are averaged level by level and sorted. Every model, arm R, and the baselines
  are scored on the intersection of their keys, the scorer prints the rows it drops, and the predict
  script and the scorer apply the same key rule. Arm R and the M arms use the same CAMS treatment:
  the two previous-day CAMS columns as arm R is served, with the zeroed variant a read-out only.
- **Detected level shifts (for slices and plots only, never an input).** A hindsight rule on the
  cleaned readings: the night level of day d is the mean reading over the night ending on day d
  (at least 8 of the 10 night half-hours present); the statistic is the mean night level of days d
  to d + 6 minus that of days d - 7 to d - 1 (each with at least 5 nights); an onset is a day whose
  statistic is at least 8% of effective capacity in magnitude, is the largest in magnitude within 7
  days either side, and lies at least 14 days after the previous onset. The rule runs before any
  fit,
  and its onsets are printed and plotted in the gallery. If no onset falls in the selection months
  at
  series 28, the slice readings are void and the page says so.
- **Slices (the four scenarios of the `study` skill, adapted to level shifts).** NGED's event log
  holds no GSP event in the year, so the slices use the detected onsets. The scenario *all rows* is
  every row. The scenario *outside + at least 7 days after* is *outside*: every row that is in
  neither *inside* nor *after*. The scenario *inside* is valid times 0 to 14 days after an onset
  (the shift is partly in the history rows). The scenario *7 days after event* is *after*: 14 to
  21 days after an onset. Each arm, arm R, and the baselines are scored on each slice.

## Readings that are not counted

- **D1, D2, and D3** (Mk minus M0) at both series, on all rows and on the *inside* slice, with
  97.5% intervals; the *inside* reading of D1 is the GSP research plan's "M1 minus M0 on the
  half-hours within 14 days after a detected level shift".
- **C0 to C3 at series 27,** with the same intervals as the counted contrasts.
- **The level-swing reading, which answers the brief's question.** For each arm and arm R, the
  monthly mean error of the median at series 28, its standard deviation over the 8 months, the share
  of readings below the median by month (experiment 748's bias measure), and experiment 748's
  hindsight oracle: the CRPS gain from subtracting each month's own median error. Arm R's oracle
  gain is 0.315 points. An arm *shrinks the level swing* if its oracle gain is below 0.25 points and
  its CRPS is not above arm R's; this word sits beside the verdict and does not change it.
- **Follow share on injected steps (prediction only).** On the test origins of folds 2026-01 and
  2026-06, seeds 0 and 1, each arm forecasts with a persistent step of plus or minus 10% of capacity
  injected into the history from a mid-day onset (13:30 UTC) at ages 2, 4, 8, and 13 days, and with
  a temporary move of the same depth that ended 2 days before the origin. The follow share per lead
  day is the change in the median divided by the step. The ideal is 1 for the persistent step and 0
  for the temporary move. Arm R is not run on the bank.
- **Smoothness, because expert readers judge the forecasts by eye.** The lead-day seam excess: at
  each 12:00 UTC boundary between two lead-day rows of the MSA, which come from separate samples,
  the absolute change of the median across the boundary minus the mean absolute change across the
  neighbouring half-hours, in points of capacity, averaged over origins and seams, for every arm,
  arm R, and the readings. Beside it, experiment 742's window-edge excess at 09:30, 12:30, and 15:30
  UTC up to 144 hours of lead, as experiments 750 and 753 report it.
- **CAMS-zero read-out.** M0 and the arm with the lowest C point forecast again with the two
  previous-day CAMS columns set to zero, as production serves arm R (experiment 740's check).
- **Also reported:** each arm's absolute CRPS against arm R, climatology, and the manual heuristic,
  by lead band and by month; the tail table, in which cold winter nights join the extremes at both
  ends of the readings; the pass on which each stage stopped, because a patience of 8 on passes of
  about 1,460 samples is noisy; and the GPU-process-hours.

## Checks

- **Median minus mean.** The report prints the mean forecast minus the median forecast per series.
- **Median error beside CRPS.** The report prints the error of the median (normalised MAE and mean
  error) beside each CRPS contrast.
- **Audit triggers.** The report lists which audit triggers fired.

## Pre-fit checks

**Three CPU checks run before the first fit, and each can change what the page claims.**

- **M2's reach.** The check correlates M2's origin-known `Δ` with the median error of arm R's stored
  forecasts over the next 14 days, at series 28, split into night half-hours and midday half-hours
  (09:00 to 15:30 UTC), over every origin before 2026-07-01. Experiment 748 found that the monthly
  error correlates 0.19 with the previous month's and the weekly error 0.67, so a low correlation is
  expected. The response is pre-registered in the description of M2 above.
- **PV_Live coverage.** The check asserts that PV_Live covers each stage 2 window (the cutoff minus
  730 days, from about 2023-11) at `gsp_id` 24 and 298, and prints the missing share per fold.
- **Weather fallbacks.** The check counts the training history cells that fall back from ENS to
  analysis weather, per fold, and prints the share. In fold 2025-11, 24% of the training history
  cells fall back, against 2.5% in fold 2026-06, so the training weather differs from the weather
  at prediction time by more in the earlier folds.

## Origin-time evidence

**Every input with a valid time carries only what a live service holds at the 09:00 UTC native
origin, and a test proves each rule on the stored inputs.**

- **Target-row weather.** Every scored target row reads the ENS 00:00 UTC run of the origin day,
  issued 9 hours before the native origin; the test asserts `run + 9 h == native origin` for every
  scored origin and prints one example row.
- **History weather.** Experiment 725's live rule: ENS runs held at the origin at ages 2 to 6, CAMS
  analyses only up to UTC day D - 3, and ERA5 analyses only from age 7; the test recomputes each
  history cell's source from datetime arithmetic and asserts every ENS run it reads was issued at or
  before the native origin.
- **History power.** Experiment 713 sets `POWER_CAP_STEPS` to 48, so the newest visible reading ends
  24 hours before the native origin (09:00 UTC on the day before the origin day), and the last 6
  half-hours of the age-2 row are hidden. The MSA keeps the Primaries' 24-hour power delay although
  the GSPs' readings are available after 3.5 hours (experiment 669), so the comparison with arm R is
  a comparison of the MSA as it stands. A poison test sets every reading after the native origin
  minus 24 hours to 1e6 and asserts that every
  forecast is unchanged to the bit, for every arm; M2's `Δ` is covered because it is computed from
  the visible history tokens.
- **PV_Live.** A token sees PV_Live only where its end stamp is at least 48 hours before the native
  origin. The test checks the mask against datetime arithmetic for a full origin, and a poison test
  sets every younger value to 1e6 and asserts unchanged forecasts. PV_Live's stored history is the
  revised series (revisions dated 2026-05, 2026-08, and 2026-11), which differs from the day-after
  values a live service would read by about 1.3% at midday; the page states that difference as a
  caveat.
- **Training.** A poison test sets every reading from the fold's cutoff on to 1e6 and asserts that
  every training and validation batch of every stage is unchanged; a hidden-power gate fits M0 and
  M1 once (fold 2026-03, seed 0) from a power file with every reading from the cutoff set to NaN
  and requires the forecasts to match the normal fits within 1e-3 of capacity. The gate runs after
  the timing gate, because it compares with the normal forecasts, and every fit sets PyTorch's
  deterministic-algorithms mode so that two fits of the same inputs agree.
- **No tuned choice reads a scored valid time on or after 2026-07-01.** Every constant above is
  fixed in this plan; early stopping reads held-out origin days before the cutoff; the scorer raises
  if a row on or after 2026-07-01 enters a counted reading, or the screen rule.

## Compute

- **Fits: 162.** Phase A has 160: 40 three-stage fits of M0 and 120 two-stage fits of M1, M2, and
  M3 (8 folds, 5 seeds). The hidden-power gate has 2. The smoke run (one pass of each arm on the real
  device and files, written to `.claude/scratch/`) is not counted as a fit.
- **GPU-process-hours: about 5.6, range 4.1 to 7.6, stop line 8.0.** Experiment 713's 40 fits of
  its `M1` arm logged a mean of 582 seconds over 3 stages at 16 Primaries: stage 1 took 33 passes of
  22,628 samples (13.8 seconds a pass), and stages 2 and 3 took 13 to 16 passes of 7,246 samples.
  At 2 GSPs a stage 1 pass holds about 4,600 samples (about 2.7 seconds) and a stage 2 or 3 pass
  about 1,460 (about 1 second). Allowing 50 stage 1 passes, 30 passes of each later stage, 5 seconds
  of prediction, and 15 seconds of input building per fit, an M0 fit takes about 210 seconds and a
  warm-started fit about 80 seconds. Phase A is then 40 × 0.058 + 120 × 0.022 = 5.0 hours. The
  other phases add 0.15 (smoke), 0.08 (hidden gate), and 0.3 (follow-share
  bank, CAMS-zero, and attention read-outs). A timing gate, which is fold 2026-03, seed 0, of all
  four arms and counts towards Phase A, projects the total before the other fits; if the projection
  exceeds 8.0, the session stops and asks the manager, offering to drop the
  read-outs first.
  The projection formula was corrected after the timing fold and before any main-run fit. The first
  formula multiplied each arm's seed-0 fit and predict time by 40, which counted the per-fit fixed
  cost of building the fold's data once per seed, although
  one process fits and predicts all 5 seeds of an arm and fold and pays that cost once. The measured
  seed-0 times were 251 s (M0), 183 s (M1), 171 s (M2), and 160 s (M3), fit plus predict, and the
  first formula projected 9.7 hours. The corrected formula takes each arm's fixed cost from the smoke
  run's fit and predict lines, and counts it 8 times (once per fold) plus the marginal per-seed time
  40 times. Phase P3 also scored fold 2026-03 at seed 0, and nobody read those scores before the
  correction.
- **Slot.** Cores 16 to 23, one GPU process, `systemd-run --user --scope -p MemoryMax=16G -p
  MemorySwapMax=0 -p OOMPolicy=continue`, `taskset -c 16-23`, one BLAS thread, `.venv/bin/python`.
  The cap is set from the smoke run's measured peak.
- **Peak memory.** A fit process is expected to peak under 8 GB resident and under 2 GB of GPU
  memory: experiment 733's timing gate peaked at 10.8 GB and 3.6 GB with 16 Primaries, and the GSP
  dense arrays are one eighth of that size. The scorer streams one fold at a time: 5 models (arm R
  at 10 seeds, 4 arms at 5 seeds) × 2 series × about 21,000 rows × 13 levels in float32 is about 0.1
  GB a fold, so its peak is expected under 3 GB (experiment 753's scorer peaked at 1.4 GB).
- **Storage: about 1.5 GB, at most 3 GB.** About 370 state files of 0.55 MB (0.2 GB), 162 forecast
  files of about 3 MB (0.5 GB), the per-fold loss tables (about 0.4 GB compressed), and the dense
  input cache of the 2 series (about 0.2 GB). `/mnt/data` is 93% full, so the session stops and asks
  if the folder passes 5 GB.
- **Time log.** Every phase appends its device, start, and end to `logs/phase_times.tsv`, summed
  into GPU-process-hours after each phase; the manager gets the "fits starting" line with the fit
  count, the projection, the caps, and the cores.

## Figures planned

- **Synthetic-world gallery, shown before the first fit and again in the write-up.** M1's injected
  steps on real GSP windows: 8 panels of 15-day windows (both GSPs, both signs, mid-day onsets and
  onsets in the newest row, small and large depths), each showing the clean history and target, the
  injected series, and their difference, which must be exactly zero before the onset; histograms of
  the drawn depths, onset ages, and injected share per pass from the real fold 2026-03, seed 0
  stream. Beside them, the real night-level series of each GSP from 2024 to 2026 with the detected
  onsets marked. A smoke check asserts that every injected sample's step is nonzero from its onset
  on, in the files the fits read.
- **The headline chart:** C0 to C3 and D1 to D3 at both series with their intervals, against the
  0.17 threshold and experiment 750's seed-noise half-widths.
- **The level-swing chart:** the monthly mean error of the median at series 28 for each arm and arm
  R, with each arm's oracle gain.
- **Many forecast time series:** for each GSP, a day-ahead and a full 14-day forecast in winter and
  in summer for every arm and arm R against the readings (median, 50% and 90% bands where the
  stored levels allow, otherwise 60% and 90%); at least 6 detected level shifts across both GSPs,
  from 14 days before to 21 days after each onset, with the stitched lead-day-1 and lead-day-7
  medians of M0, the best M arm, and arm R.
- **Attention maps:** the across-day attention and the read-out weights over the 14 history ages for
  M0, M1, and M2, on a quiet origin and on origins 1, 3, and 7 days after a detected onset.
- **Loss curves:** training and validation loss per pass for every stage of fold 2026-03, seed 0,
  for each arm, with the stored pass marked.
- **Smoothness:** the seam excess and window-edge excess per arm, with zoomed panels at the 12:00
  UTC seams.

## Standing practices

- **Followed:** monthly refits; cleaned data (experiment 398's flags, 855 at series 28 and 1 at
  series 27, with the count per fold reported); every fitted state file and loss history saved in
  the data folder; stored forecasts reused (arm R's 10 seeds from experiment 750, the baselines from
  experiment 740, and arm R's pre-trained encoders); a four-fold screen first with a pre-registered
  stop rule and interim labels; tails; forecast example plots; level-shift plots with the
  unlogged-event caveat (NGED's log holds no GSP event, so the slices rest on a hindsight rule);
  loss plots; origin-time inputs proven by tests; scoring streamed one fold at a time; a per-phase
  time log; review markers that gate each phase; the mid-day onset test and an oracle check of the
  follow share; the synthetic-world gallery; and a draft pull request.
- **Unhashed imports:** experiments 713, 716, 725, and 753 modules are imported without being
  hashed, so they must not change during the run.
- **Not applicable:** the D15 and D18 cut (both series are GSPs); the avoidable-curtailment cost
  (experiment 669 reports none for the GSPs); anonymisation beyond the usual check (the GSPs are
  substations and PV_Live is public).

## Earlier advice followed and departed from

- **Followed.** Experiment 750: use arm R's 10-seed average as the control and read contrasts
  against its seed-noise half-width. Experiment 753: expect half-widths of about 0.10 to 0.13 points
  at series 28 and report the window-edge excess. Experiment 748: measure a median's bias by the
  share of readings below it, bound a level correction with the hindsight oracle, and add no shift
  by recent errors. Experiment 740: train and score on series 28's corrected sign and read out the
  CAMS-zero variant. Experiment 669: model level shifts before judging Walpole's 2026-10-19 step,
  and report days 10 to 14. Experiment 725: treat live-buildable history weather as free, and refit
  stages 2 and 3 from a stored stage 1 state of the same seed. Experiment 733: time a fit on the
  real
  GPU before fixing the pass cap, and pre-register the slices. Experiment 726: judge following on
  persistent level steps, not only on temporary moves. Experiment 717: load one fold at a time when
  scoring.
- **Departed.** Experiment 750 advises 10 seeds per arm; this plan fits 5 per M arm and leaves more
  seeds to a follow-up experiment, because the cost would exceed the brief's 8-hour line. Experiment
  713 advises scoring arm `K` (a learned read-out with no attention) before crediting attention;
  this
  experiment makes no claim about attention, so it fits no `K`. Experiment 716 advises reading a
  history input against a wrong-day placebo; M3 has no placebo, so a gain of M3 over M0 cannot be
  told from the effect of the added parameters, and a placebo becomes the next step if D3 shows a
  gain. Experiment 738 advises a longer memory, 60 to 120 days, for level shifts; the brief fixes
  the
  14-day window and M2's 14-day reference. Experiment 726 advises testing a shorter history window
  before attention variants; this experiment tests neither. Experiment 710 advises selecting the
  fine-tune on a recency-weighted held-out set; this experiment keeps experiment 713's recipe so
  that
  M0 is the MSA as it stands. Experiment 715 advises 400 passes with a patience of 30 before a
  known-answer test; this experiment runs no known-answer gate, and its follow share is a
  report-only reading.

## Open questions for the manager

- **The 8-hour line is close.** The central estimate is 5.6 GPU-process-hours, with an upper end of
  7.6. The timing gate decides.
- **The input adapter is the main risk.** The MSA's code reads experiment 667's Primary pipeline;
  this experiment points it at experiment 669's GSP closure. The design depends on three checks that
  run before any fit: that experiment 632's dense ERA5 and CAMS arrays build for the GSP cells, that
  arm R's pre-trained encoder files load into the MSA's encoders, and that experiment 581's shift
  generator runs with 2 series. If any check fails, the session reports a blocker rather than
  changing the design.
- **Resolution.** The expected counted half-widths, about 0.2 to 0.3 points, are close to experiment
  748's oracle headroom of 0.315, so the experiment can detect only a gain near the full month-scale
  swing (see the seed limits above).
