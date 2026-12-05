---
id: "00757"
slug: gsp-constant-scaling-control-of-the-solar-column
title: >-
  Does multiplying the solar input of the grid supply point neural network by a constant, with no
  information about when the capacity grew, lower the forecast error at Bicker Fen as much as
  experiment 755's growing capacity path did?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: planned
kind: other
date: 2026-12-05
size: >-
  Anything else, not simple. (1) It stores one fitted arm of 120 fine-tuned neural networks, a
  two-fit known-answer gate arm, a table of 48 constants, and scores; (2) more than one design
  defensibly tests the hypothesis (which rows, which loss weights, and which column set the
  constant, and whether one constant serves both training stages); (3) it runs the reviewed scripts
  of experiments 755 and 753 through imports and a wrapper, and their import closure (experiments
  740, 669, 574, 510, and the folders those experiments import) cannot be named without searching;
  (4) it touches no serving path and no degradation rule; (5) it changes no contract. The manager's
  brief sets the reviews: Opus for the plan, the code, a second review of the fixed code, the
  results, the write-up, and the prose.
hypothesis: >-
  The gain that experiment 755's arm SP showed at series 28 (Bicker Fen 132kV, D1) is a change in
  the level of the solar response that the neural network learns, not knowledge of when the solar
  capacity grew. Arm SP multiplied the two solar columns of experiment 753's arm S by a capacity
  ratio that varied from month to month on the training rows and was 1 on every test row. Arm K
  multiplies the same two columns by one constant per series on every training row of a training
  stage, and by 1 on every test row. The constant is set so that the mean of the scaled solar column
  over the stage's training rows equals the mean of arm SP's scaled column, so arm K keeps arm SP's
  level and removes its timing. Arm K therefore lowers the continuous ranked probability score
  (CRPS) at series 28 about as much as arm SP did.
prediction: >-
  Written before any fit. At series 28, on the primary rows (leads above 0 and up to 120 hours,
  valid times before 2026-07-01), arm K minus arm S1 (CK) has a point estimate at or below -0.05
  points of capacity, so arm K keeps at least about half of arm SP's gain of 0.0934, and arm K minus
  arm SP (CKP) lies between -0.05 and +0.05. The paired half-width should be about 0.05 points, as
  for experiment 755's contrast CP (0.0527), so CK detects a gain of about 0.07 points with 80%
  power, and CKP cannot tell arm K from arm SP when the two differ by less than about 0.07. At
  series 27 (Walpole 132kV, D6), arm SP's ratio is not close to 1 over the training window (the
  smoke run gave constants of about 0.87 to 0.88 for the 2026-03 fold, read from the stored path
  before any score), and arm K is expected to move the CRPS by less than 0.05 points in
  either direction.
decision_rule: >-
  Two contrasts at series 28, each the 13-level CRPS of one arm's 10-seed quantile average minus
  another arm's, on the primary rows (8 origin-month blocks): CK is arm K minus arm S1, and CKP is
  arm K minus arm SP. Each interval is the point plus or minus z = 2.2414 (97.5%, a Bonferroni
  correction over the 2 contrasts) times the square root of the data variance (a month-block
  bootstrap, 20,000 resamples) plus the seed variance (the delete-one-seed jackknife of the contrast
  itself, leaving seed i out of both arms, because the three arms share seeds and pre-trained
  weights), reported beside a t interval with 7 degrees of freedom over the 8 blocks. CK is
  supported if its upper bound is below 0 and at least 7 of 10 seed pairs are below 0, refuted if
  its lower bound is at or above 0, and inconclusive otherwise. The share s is CK divided by arm SP
  minus arm S1 on the same rows (experiment 755 printed -0.0934, and the scorer must reproduce that
  value). The verdict uses the point value of s. The write-up also prints the interval of CK minus
  0.5 times CP (the same month-block bootstrap of the paired contrasts plus the delete-one-seed
  jackknife) beside the point rule, and says when that interval straddles 0. The experiment is
  supported (the gain is a level shift) if CK is supported, CKP's lower bound is at or below 0, and
  s is at least 0.5; partly supported (part level shift, part timing) if CK is supported and either
  CKP's lower bound is above 0 or s is below 0.5; refuted (the gain needs the month-to-month
  variation of arm SP's ratio) if CK is refuted, or if CK is inconclusive and CKP's lower bound is
  above 0; and inconclusive otherwise. The size prediction is the point estimate of CK at or below
  -0.05. The formal size test uses the interval: the size prediction is met if CK's upper bound is
  at or below -0.05, failed if CK's lower bound is above -0.05, and not shown otherwise. The point
  estimate and the bounds are both printed. The threshold for CK is 0 points, because a fixed
  multiplication of an existing column adds no model, data feed, or pipeline step. No adoption
  follows from this experiment, because arm K's constants are computed from the surrogate-probe
  capacity path. Series 27, all 12 months, the lead bands, and the solar hours are descriptive. No
  seed is added and no constant is changed after the first fit of arm K.
benchmark: >-
  Arm S1, experiment 753's stored arm S (seeds 0 to 9, 12 folds, 13 levels), which experiment 755
  used as its control; arm SP, experiment 755's stored surrogate-probe arm (seeds 0 to 9, 12 folds,
  13 levels). Neither is refitted. Climatology and the manual heuristic as experiment 740 stored
  them.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels, plus the normalised mean absolute error
  of the median, the mean error of the median in MW, and tail coverage and pinball loss.
---

**This page is the plan of experiment 757, written before any fit.** [Experiment
755](../00755-gsp-pv-capacity-three-methods-and-s-cap-test/result.md) multiplied the solar inputs of
the grid supply point neural network by an estimate of how the solar capacity behind Bicker Fen
grew, and the forecast error fell. A deliberately wrong-timed capacity estimate lowered the error as
much, so the gain may have nothing to do with knowing the capacity. This experiment asks whether
multiplying the same solar inputs by a fixed number, which carries no information about when
capacity grew, gives the same gain. If the fixed number gains as much as the capacity estimate, the
gain is a change in how strongly the neural network responds to sunshine, and the capacity estimate
added nothing.

**Bicker Fen (series 28) and Walpole (series 27) are the two grid supply points that one neural
network forecasts.** A grid supply point is a substation where the transmission grid feeds an
electricity distribution network. The neural network is [experiment
753](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md)'s arm S: a lag-enabled
mixture-density neural network that reads the European Centre for Medium-Range Weather Forecasts
(ECMWF) ensemble, power readings at least 3.5 hours old, and two explicit solar columns. The first
solar column is `u`, the solar load factor from the ensemble-mean shortwave radiation, and the
second is `softmin(u, k_g)`, a soft clip of `u` at a learnable level `k_g` per grid supply point.
Bicker Fen decides the verdict, as it did in experiment 755, and Walpole is descriptive.

## What experiment 755 found and why a control is needed

**Experiment 755's arm SP lowered the CRPS at series 28 by 0.0934 points of capacity, and the
audit tied about half of that gain to a daytime downward shift of the median forecast.** CRPS (the
continuous ranked probability score) is the error of the forecast's whole range of quantiles, in
points of capacity, where a point is 1% of the series' effective capacity. Arm SP multiplied arm
S's two solar columns by a ratio `r(o) = C(month_start(o)) / C(refit)`, where `C` is the
surrogate-probe capacity path (an as-of estimate of the solar capacity in MW, one knot per month),
`o` is the row's forecast origin, and `refit` is the first day of the fold's test month. The ratio
is exactly 1 on every test row and mostly below 1 on older training rows, so arm SP acted only
through its training rows. The contrast CP (arm SP minus the control) was -0.0934, with a 97.5%
interval of -0.1461 to -0.0408 and 10 of 10 seed pairs below zero.

**A stale capacity path gained as much as the probe's path, so the gain cannot yet be credited to
the capacity estimate.** Experiment 755's arm SQ used PV_Live's capacity moved 12 months late and
scored -0.1317 against the control. The audit found that the three arms lowered the median forecast
in solar hours (09:00 to 15:30 UTC) by 2.8 MW (SP), 1.3 MW (SL, the PV_Live path), and 3.9 MW
(SQ), against a control that over-forecasts series 28 by 18.7 MW in those hours. Shifting the
control's median by arm SP's mean shift per half-hour reproduced 44% of arm SP's gain. Experiment
755's most likely mechanism, read after the scores, is that a ratio below 1 on the training rows
makes the neural network learn a larger response to the solar columns, and any rising path would do
that. A constant scaling of the solar column tests that mechanism directly, which is the first
`advice` item of experiment 755.

## The three scored arms and the gate

- **Arm S1 is arm S with no scaling.** Its forecasts are experiment 753's stored arm S, seeds 0 to
  9, on the 12 monthly folds, which experiment 755 used as its control. Arm S1 is not refitted.
  Experiment 755 used the name S1 for a two-fit gate arm; on this page S1 means the full stored
  control.
- **Arm SP is experiment 755's stored surrogate-probe arm.** It is read from experiment 755's data
  folder and not refitted.
- **Arm K is arm S with its two solar columns multiplied by a constant `c` on every training row and
  by 1 on every test row.** Arm K is fitted here from experiment 753's stored pre-trained arm S
  states, with the same 12 folds, the same 10 seeds, and the same step-2 and fine-tuning recipe as
  arm SP. Arm K puts `c` on training rows only, because a constant on every row, test rows included,
  would be absorbed by the learned weights and test nothing; arm SP's ratio is 1 on test rows. The
  only difference from arm SP is the ratio column: arm SP's varies with each row's origin month, and
  arm K's is one number per series on every training row of a training stage.
- **Arm K1 is a known-answer gate, not a scored arm.** Arm K1 runs arm K's code with `c` fixed at 1,
  on folds 2025-12 and 2026-06 with seed 0. Arm K1 must reproduce experiment 753's stored arm S to
  within 1e-3 of capacity (a pass above 1e-4 is reported as loose), as experiment 755's gate did to
  3.4e-6. The K1 gate is how this experiment reproduces experiment 755's arm S1.

**Arm K shares seeds and pre-trained weights with arms S1 and SP, so both contrasts are paired.**
Each of the three arms starts every fold and seed from the same stored pre-trained state, and the
weather encoder is frozen after pre-training, so the scaling acts in step 2 and the fine-tune only.

## How the constant is set

**Each constant matches the loss-weighted mean of arm SP's scaled solar column over one training
stage's training rows.** Arm S is trained in two stages after pre-training, and both stages read
the same rows: every row with a valid time in the 730 days before the fold's refit, a valid time at
least 3.5 hours before the refit, an origin at or before the refit, and the newest 3 days of
targets left out (the embargo). Step 2 trains a fresh mixer on those rows with every row's loss
weight equal to 1. The fine-tune starts from the step-2 weights and weights each row's loss by
`0.5 ** (age / 90)`, where `age` is the row's valid time's distance from the refit in days. For
each fold `m`, each series `g`, and each stage, the constant is

`c(m, g, stage) = sum(w * r_SP * u) / sum(w * u)`,

summed over the stage's training rows of series `g`, where `w` is the stage's loss weight, `r_SP`
is the ratio that arm SP's code gives the row, and `u` is the row's solar load factor as the neural
network computes the load factor from its inputs. The training rows are the rows whose loss trains
the network; the early-stopping rows inside the window are left out of the sum, and receive the same
constant as the training rows.

**The constant matches the mean of the scaled solar column rather than the mean of the ratio.** The
mean of `c * u` equals the mean of `r_SP * u` over the stage's rows by construction. A plain mean of
`r_SP` would give night rows, where `u` is 0 and the scaling does nothing, the same weight as midday
rows. Weighting by `u` gives the summer middays that carry the solar signal the most weight. The
second solar column, `softmin(u, k_g)`, takes the same constant. Experiment 753 found the clip
active on about 0.2% of daylight half-hours at series 28, so the mean of `c * softmin(u, k_g)`
differs from arm SP's by a negligible amount; the report prints that difference at `k_g` = 0.836
(series 28) and 0.870 (series 27), the median levels that experiment 755 found after fine-tuning.

**Each training stage gets its own constant, because the two stages weight the same rows
differently.** The brief asks for one constant per series. This plan uses one per fold, series, and
stage, because a constant shared across folds would read rows after a fold's refit, and a constant
shared across stages would match only one stage's loss weighting. Step 2 weights every row equally,
so old rows with a low arm SP ratio count fully. The fine-tune's 90-day half-life gives most of its
weight to the last few months, where the ratio is close to 1. A rough estimate from the stored path
knots, by day and without the `u` weighting, puts the step-2 constant at series 28 between 0.72 and
0.89 across the 12 folds and the fine-tune constant between 0.88 and 1.08. A single constant could
match only one of the two stages, so arm K would then differ from arm SP in level as well as in
timing. The same row's multiplier is about 0.8 in step 2 and about 0.95 in the fine-tune, so arm K
jumps between the two stages. In arm SP the multiplier of a row is the same in both stages, so the
jump is a difference from arm SP. Within each stage, every training row of a series carries the same
constant, so arm K holds no information about when capacity grew. The constants differ between folds
because each fold's training window ends at a different refit.

**The constants are computed once, in a short GPU phase, and frozen before any fit of arm K.** The
phase builds each fold's training rows with experiment 753's solar patches, computes `r_SP` with
experiment 755's `ratio_column` on a hash-checked copy of experiment 755's frozen path table,
computes `u` with experiment 753's `load_factor_u`, and selects each stage's rows and weights with
the same `select_rows` and embargo functions the fits call. The table of 48 constants (12 folds, 2
series, 2 stages) is written once, its SHA-256 is recorded in a review marker, and every fit refuses
to start if the table's hash differs. The table also holds, for the reader, the constant weighted by
`u` squared (the weighting under which a least-squares fit of a gain on the column would keep arm
SP's learned gain, but only if the target is proportional to `r_SP * u`, which holds only if the
capacity path is right), the plain loss-weighted mean of `r_SP`, and the row counts.

**The run stops before any fit if a constant is not finite or falls outside 0.4 to 1.3.** The
stored path gives arm SP ratios between 0.50 and 1.28 on the training rows of the 12 folds, so a
constant outside that range would mean a wrong row set or a wrong weight.

## The contrasts, the verdict, and what each outcome means

**The two primary contrasts are CK (arm K minus arm S1) and CKP (arm K minus arm SP), at series 28
on the primary rows.** The primary rows are the forecasts at leads above 0 and up to 120 hours from
the 12:00 UTC origin, with valid times before 2026-07-01, which form 8 origin-month blocks (2025-11
to 2026-06) and 57,470 rows. Each contrast is the 13-level CRPS of one arm's 10-seed quantile
average minus the other's. The interval and the verdict map are in the front matter: a 97.5%
interval (z = 2.2414, a Bonferroni correction over 2 contrasts) built from a month-block bootstrap
of the per-row contrast and the delete-one-seed jackknife of the contrast itself.

**The share s says how much of arm SP's gain arm K keeps.** The share is CK divided by arm SP minus
arm S1 on the same rows. Arm SP minus arm S1 is experiment 755's CP, and the scorer must reproduce
the printed -0.0934 before any contrast with arm K is read, with the point to 1e-8 and the interval
to 1e-6. The bootstrap RNG is seeded per call, so the check does not depend on call order. The
verdict needs s of at least 0.5 for "supported", because CKP alone cannot separate arm K from arm SP
when the two differ by less than about 0.07 points.

| Outcome | Rule | What the outcome means |
|---|---|---|
| Arm K gains as much as arm SP | CK supported, CKP's lower bound at or below 0, s at least 0.5 | The result is consistent with a level shift; any part due to timing is below about 0.07 points, which CKP cannot resolve. A constant scaling, or a daytime correction of the median, is a simpler route to the same gain. |
| Arm K gains, but less than arm SP | CK supported, and CKP's lower bound above 0 or s below 0.5 | Part of the gain is a level shift and part needs the month-to-month variation of arm SP's ratio, either the timing of capacity growth or the ratio acting as a recency flag. |
| Arm K does not gain | CK refuted, or CK inconclusive with CKP's lower bound above 0 | The gain needs the variation of arm SP's ratio across the training window, so a level shift does not explain the gain, and the stale arm SQ's gain needs another explanation. An alternative explanation is that matching the mean under-matched arm SP's effective push, because arm K puts `c` below 1 on recent rows where arm SP's ratio is about 1. The daytime-median-shift check below reads that alternative (interpretive, not part of the verdict): if arm K's solar-hours median shift is clearly smaller than arm SP's 2.8 MW, the constant under-matched the level; if arm K shifts the median as much but gains less, per-row variation matters. |
| The data cannot tell | Every other case | The page says so and gives the measured half-widths. |

**Arm K beating arm SP outright counts as a level shift.** If CKP's upper bound is below 0 and at
least 7 of 10 seed pairs (arm K minus arm SP) are below 0, arm K keeps more than all of arm SP's
gain, the verdict is "supported", and the page says that the capacity path's timing made the
forecast worse than a constant.

**The noise floor sets what the experiment can see.** [Experiment
750](../00750-gsp-lag-network-ten-seeds/result.md) measured a half-width of 0.12 points at series
28 and 0.15 at series 27 for 10 seeds against 10 independent seeds. Experiment 755's paired
contrast CP had a half-width of 0.0527 at series 28 and a minimum detectable effect of 0.0724 at
80% power, because its arms shared seeds and pre-trained weights. Arm K shares both with arms S1
and SP, so the plan expects a half-width of about 0.05 points for CK and CKP and prints the measured
values. A difference between arm K and arm SP smaller than about 0.07 points is below what CKP can
resolve, which is why the share s carries the "as much as" reading.

**The threshold for CK is 0 points.** Multiplying an existing column by a fixed number adds no
model, data feed, or pipeline step, so any gain whose interval excludes zero would be worth a
production test. This experiment does not provide that test, because each constant is computed
from the surrogate-probe path, which production does not have. A production version would set the
constant without a capacity estimate, and that is a separate experiment. The 0.05-point threshold
of experiment 755 was set for a change that adds a capacity model and a data feed, so it does not
apply here.

## Using only information known at the forecast origin

**Every input to a constant is known at the fold's refit, before the first test origin of the
fold.** The training rows end 3.5 hours before the refit, with the newest 3 days of targets
embargoed, and no row's origin is after the refit. Arm SP's ratio on a training row reads the path
knot at the start of the row's origin month and the knot at the refit; experiment 755's test showed
that every knot reads data ending at least 7 days before the knot. The load factor `u` on a
training row comes from the ensemble run issued before that row's origin. The phase that computes
the constants never builds the test rows. Every test row's ratio is exactly 1, so the test inputs
of arm K equal arm S's.

**A test proves each part of that argument before the fits.** The guard tests check, on synthetic
rows, that changing a row after the refit, a test-month row, or a path knot after the refit leaves
every constant unchanged, and that the constant phase fails if anything calls the test-row builder.
The origin test on the GPU checks every fold's real rows: every training row's ratio equals the
frozen constant of its fold, series, and stage exactly; every test row's ratio is exactly 1; the
constants recomputed inside the process match the frozen table to 1e-6; and the copied path table's
SHA-256 equals the one experiment 755 froze. The folds whose test months fall after June 2026 use
training rows from July 2026 onwards, as every earlier refit of this neural network did, and no
scored valid time on or after 2026-07-01 informs any choice, because the constants follow a rule
fixed on this page and read no score.

## Checks planned beside the verdict

**These checks describe the result and do not change the verdict.** Each is written here, before
the run, and the write-up labels any further analysis as post hoc.

- **The daytime shift of the median.** For series 28 and series 27, the mean error of the median
  forecast (forecast minus reading, MW) in solar hours (09:00 to 15:30 UTC) and at other hours, for
  arms S1, SP, and K, and the share of each contrast that falls in solar hours.
- **The level-shift reconstruction.** Shift arm S1's median by arm K's mean shift per half-hour of
  the day, and by arm SP's, and report the share of each arm's CRPS gain that the shift reproduces,
  as experiment 755's audit did (44% for arm SP).
- **The load-factor deciles.** Arm K's and arm SP's contrasts against arm S1, and the mean error of
  the median, in night rows and in 10 equal-count deciles of PV_Live's daytime load factor, as
  experiment 755's table did.
- **The constants.** The 48 constants, the `u`-squared-weighted constants, the plain mean ratios,
  and the second-column mismatch, per fold, series, and stage.
- **The clip level.** The median fitted `k_g` of arm K after fine-tuning, beside 0.836 and 0.870.
- **The per-origin link.** The correlation, across origins, between arm K's CRPS gain and the
  daytime shift of its median.
- **Tails and shape.** The q05 to q95 coverage, the q01, q05, q95, and q99 coverage and pinball
  loss, the error in the top decile of PV_Live's load factor, the error slope on the shortwave
  anomaly, the window-edge excess of the median, and the mean absolute second difference of the
  median, so a reader can check that arm K's forecasts still look believable.
- **The audit's "Checks" list.** The median minus the mean forecast per series, the mean absolute
  error of the median beside every CRPS contrast, and which audit triggers fired. A result in which
  arm K beats arm SP by more than CKP's half-width fires trigger 2 (a result against an earlier
  finding) and gets an audit.

**The write-up draws at least these figures.** The two contrasts with their intervals at both
series, the seed pairs, the contrasts by origin month and by lead band, the daytime error of the
median per arm, the constants by fold and stage, a day-ahead forecast and a full 14-day forecast
from a winter and a summer origin at both series, and the training and validation loss of arm K's
fine-tune for fold 2026-03 and all 10 seeds.

## Compute, storage, and stop rules

**The plan expects about 0.6 GPU-process-hours, and the run stops at 2.0.** Arm K's fits take
about 25 GPU-minutes, from experiment 755's time log for arm SP: the origin test on two folds (1.4
minutes), step 2 (2.5 and 6.6 minutes for seeds 0 to 1 and 2 to 9), the fine-tune (2.3 and 4.3),
the readout (1.7 and 1.7), and the origin test on all folds (4.9). The constant phase should take
about 5 GPU-minutes, the gate arm K1 about 4, and the smoke run about 5. The CPU phases (assembly,
scoring, the report, the checks, and the figures) add about 10 minutes of wall time. The two stored
arms save 240 step-2 fits and 240 fine-tunes, about 0.85 GPU-process-hours.
The smoke run's GPU time is logged in the scratch log, and the 2.0 GPU-process-hour stop does not
count it.

**Every phase runs in a memory-capped scope on cores 8 to 15.** Each phase is one process under
`systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue`, pinned with
`taskset -c 8-15`, with one BLAS thread and `.venv/bin/python`. The launcher refuses a GPU phase
while another GPU phase of this experiment runs or while the GPU has under 4,000 MiB free. The
smoke run records the GPU memory peak, and the run stops if the peak passes the 12 GB cap. The
scorer reads one arm's 10 seeds of one fold at a time; experiment 755's scorer peaked at 1,280 MB
with five arms, so the scorer runs under a 6 GB cap.

**The new files take about 2.1 GB on `/mnt/data`, which has about 117 GB free.** Arm K's folder
takes about 1.7 GB, as arm SP's does (0.97 GB of per-window forecast frames, 0.25 GB of 13-level
forecasts, and 23 MB each of fine-tuned states, step-2 states, and copied pre-trained states), the
gate arm K1 about 0.25 GB, and the constants and scores under 0.1 GB.

**The run stops, and the session asks the manager, on any of these.**

1. A guard test fails; no GPU phase runs.
2. The copied path table's hash differs from the hash in experiment 755's frozen-paths marker.
3. A constant is not finite or falls outside 0.4 to 1.3, or the constants recomputed in a fit
   process differ from the frozen table by more than 1e-6.
4. The known-answer gate K1 fails (a difference above 1e-3 of capacity, or rows that differ).
5. A fit's loss is not finite.
6. The summed GPU-process-hours pass 2.0 (a note prints at 1.5).
7. The scorer does not reproduce experiment 755's CP point to 1e-8 and its interval to 1e-6.

## Standing practices

- **Followed:** monthly refits; cleaned readings (experiment 398's flags dropped and series 28's
  sign repaired, from the hash-checked copy of experiment 753's `observed.parquet`); every fitted
  neural network saved; stored predictions reused (arms S1 and SP, climatology, and the manual
  heuristic); tails reported; example forecasts plotted; loss histories saved and plotted;
  origin-time inputs shown by test; streamed scoring with the peak memory stated; a "fits starting"
  line to the manager; a per-phase time log; a phases script that checks the review marker of each
  phase; the hash of every reviewed script recorded; the anonymisation check before the pull request
  leaves draft; the pull request opened as a draft.
- **Not applied:** the cut of D15 and D18 before 2025-03-01 (both are Primaries, and this experiment
  forecasts grid supply points); the avoidable-curtailment cost (experiment 669 reports none at the
  grid supply points); load-shift scenarios and plots (no load-shift events are scored); the
  synthetic-world gallery (nothing is simulated); the mid-day onset test (no measure of how a
  forecast follows an event).
- **Departed from:** the few-fold screen. The question is a direct control of experiment 755's
  full-year result, and the contrast with arm SP needs arm K on the same 12 folds and seeds; the
  full run costs about 0.6 GPU-process-hours.

**The plan follows the `advice` of the earlier grid supply point experiments.** It runs the control
that experiment 755's first two items ask for (a constant scaling of the solar column), plans paired
arms with a paired seed jackknife and a half-width of about 0.05 points (experiment 755), averages
10 seeds and treats an unpaired difference under about 0.12 points as seed noise (experiment 750),
and reads the top-decile error of PV_Live's load factor as a check of any change to the solar
response (experiment 753). It departs from experiment 750's margin of 0.12 points for a contrast
of 10 seeds against 10, because that margin is for unpaired arms.

## Anonymisation

**No metered generator's data enters this experiment.** Arm K reads the grid supply points'
readings, the ensemble weather, and experiment 755's capacity path table, which holds one capacity
per series and month and no farm data. The guard test of experiment 755 that searches published
files for farm labels and farm-place columns runs on this page and on the report.

## Order of work and review gates

**Each phase waits for a review marker in this experiment's data folder, and the phases script
checks the marker before it starts the phase.**

1. This plan, reviewed by Opus (marker `plan_review`), committed with status `planned`. The session
   sends the manager a one-line report at four points: plan committed, fits started, fits finished,
   and pull request merged.
2. Sonnet writes the code; Opus reviews it (marker `code_review`).
3. The smoke run: one epoch of arm K and arm K1 on fold 2026-03 and seed 0, on the real device and
   files, with outputs under the repository's `.claude/scratch/`, the readout on validation rows,
   and the scorer, report, and figures on those rows. Opus reviews the smoke run (marker
   `smoke_review`).
4. The fixes, then a second Opus review of the fixed code before the long run (marker
   `second_review`).
5. The constant phase; the session checks the 48 constants against the range above and writes the
   marker `constants_frozen` with the table's SHA-256.
6. The gate arm K1, then arm K: seeds 0 and 1 on all 12 folds, then seeds 2 to 9, then the origin
   test on all folds. The manager gets a line when the fits start and when they finish (the same
   four reports as in step 1).
7. The scorer's known-answer check against experiment 755's CP, then the scores and the report.
8. An Opus results review (marker `results_review`), then the planned checks and the figures.
9. The write-up by Sonnet, an Opus review of the write-up against the printed report, an audit if a
   trigger fires, and an Opus prose review. The pull request stays a draft for the manager.

## Reuse of earlier code and stored forecasts

**The new folder `ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column/` imports
the reviewed code of experiments 755 and 753 and edits none of it.** Arm K's fit wrapper installs
experiment 755's patch with the ratio held at 1 (experiment 755's arm S1 code path) and replaces
only the last input column with the constant. The neural network is experiment 755's
`CapSolarLagMdn`, unchanged. The preparation, file copies, and hash checks are experiment 755's
functions. The scorer and the report are copies adapted from experiment 755's, because experiment
755's versions write to experiment 755's data folder and score against a fixed control; both copies
call experiment 753's row metrics, block bootstrap, and jackknife. No script writes to the data
folder of experiment 753 or 755. The guard compares the full file listing (path, size, and
modification time) under the whole of `data/ml-experiments/00753-*` and `00755-*` before and after
each phase. The root binding asserts that experiment 755's `OUTPUT_DIR` resolves to this
experiment's root (`gpu.sh` exports `E755_ROOT`) and that `E00740_ROOT` equals this experiment's
arm folder. This experiment never imports experiment 755's `e00755_posthoc`, `e00755_audit_*`,
`e00755_score`, or `e00755_report` (their helpers are copied), and never calls an experiment 755
function that writes under its `reviews_dir()` or `DATA_DIR`; an AST guard test enforces both.
Every GPU entry point calls `torch.cuda.set_per_process_memory_fraction` for 12 GiB of the total
and logs `torch.cuda.max_memory_reserved()` per phase, and the run stops above 12 GB. The constant
build refuses to overwrite `inputs/constants.parquet` once the file or `constants_frozen.ok` exists,
and `load_constants` accepts the 4-row smoke subset when the smoke run is on.
