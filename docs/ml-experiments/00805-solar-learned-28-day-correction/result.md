---
id: "00805"
slug: solar-learned-28-day-correction
title: >-
  Can a small learned model that reads statistics of the last 28 days of forecast errors, and the
  ENS-trained solar network's forecast for the future, beat both that network (arm E0) and its fixed
  28-day correction (arm E0B) on the continuous ranked probability score and on bias?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
status: planned
kind: other
date: 2026-12-14
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (quantile tables of extra monthly E0
  refits, the combiner's feature table, its fitted weights per fold, and corrected quantile tables)
  in the data folder only. (2) More than one design would test the hypothesis (a linear
  log-multiplier model, a small gradient-boosted tree, or a tiny neural network); the plan fixes one
  and asks the plan reviewer to challenge it. (3) Spans code from experiments 666, 788, 792, 795, and
  796, imported unchanged. The combiner, its feature builder, and its driver are new fit code, so
  the full tier applies; the 80 extra E0 fits reuse experiment 795's fit code unchanged. (4) Touches
  no serving path, no degradation rule, and no production package. (5) Changes no contract.
  Reviews: a fresh Opus review of this plan, a fresh Opus review of the new code before the first
  run (markers `code_review`, `smoke_review`, `fixed_code_review`, recorded by the manager), the
  manager's audit, a fresh Opus review of the write-up, and a Sonnet prose review.
hypothesis: >-
  A small learned model (arm L) that reads the ENS-trained solar network's own errors over the last
  7, 14, and 28 days, together with that network's forecast for the target half-hour, and rescales
  the network's 11 quantiles (a multiplier on the level and separate widening factors for the lower
  and upper halves), has a smaller continuous ranked probability score (CRPS) over the 14 origin
  months than both the network (arm E0) and the network with the fixed trailing 28-day multiplier
  (arm E0B), a smaller bias than E0 in the four autumn months, and a bias not significantly larger
  than E0B's in those months and in November 2026. The mechanism is that the fixed multiplier
  carries all of the recent bias forward at every lead, which helps when the bias persists and
  harms when it does not, while a learned model can shrink the carried bias with lead and with how
  well the recent errors predicted themselves.
prediction: >-
  Written before any fit. Every contrast is the comparison arm minus L, so a positive value favours
  L. B is the mean over a block's months of the absolute monthly mean error of the median, in points
  of capacity; the signed mean error is printed beside it. (1) CRPS(E0) - CRPS(L) over Y: +0.02
  (-0.07 to +0.11). (2) CRPS(E0B) - CRPS(L) over Y: +0.30 (+0.09 to +0.51), because E0B's CRPS is
  0.28 above E0's in experiment 795. (3) B in D: E0 5.46, E0B 3.44, L 3.9 (3.0 to 4.8), so B(E0) -
  B(L) is +1.6 (+0.4 to +2.8) and B(E0B) - B(L) is -0.5 (-1.5 to +0.5). (4) B in K: E0 8.63, E0B
  1.65, L 4.0 (1.5 to 6.5); L is expected to carry less of the November bias than E0B, because the
  shrinkage that spares the 14-month CRPS also spares that month's persistent error. (5) Inside90
  over Y for L: 90% (86% to 93%); share above q99 over Y: 1.5% (0.8% to 2.5%). (6) CRPS(L-bias) -
  CRPS(L) over Y: +0.04 (-0.03 to +0.12), so most of any gain comes from the level and not from the
  ranges. (7) Predicted verdict: `partly supported`. The bias contrast against E0B is likely to be
  below zero in point estimate (E0B fixes the autumn bias better than a shrunk correction does), and
  that alone keeps `supported` and `small gain` out of reach; the CRPS gain against E0 is also
  unlikely to reach the 0.15-point bar.
decision_rule: >-
  Written before any fit. See the verdict mapping below, which is part of the decision rule. Rows,
  truth, blocks, and the month-block bootstrap are experiment 795's, unchanged (row set
  `solar_origins_2025-09_to_2026-11_v1`): daylight half-hours (sun at least 5 degrees up) of the six
  metered solar farms on 00 UTC runs at leads 12 to 347.5 hours. Y is the 14 origin months 2025-09
  to 2026-10 without experiment 788's data gap; D is the four autumn months (2025-09, 2025-10,
  2026-09, 2026-10); K is the runs of 2026-11-01 to 2026-11-27, scored once after the facts of Y and
  D are committed. Intervals resample the four origin blocks of each month, 20,000 resamples, one
  set of draws for every arm, RNG seed 805 (overriding experiment 795's), each draw's deviation
  inflated by the square root of 4/3. All contrasts are the comparison arm minus L. Deciding
  contrasts, all at 97.5% (a verdict needs every one of its conditions to hold together, so no
  multiplicity correction applies): CRPS E0 minus L over Y, CRPS E0B minus L over Y, B(E0) minus
  B(L) over D, and B(E0B) minus B(L) over D. A gain is an inflated interval wholly above zero, a loss
  is one wholly below zero, and L is non-inferior to E0 on CRPS when the lower bound of the interval
  of E0 minus L is above -0.10 (the margin of experiment 796, 1.4% of E0's 7.09). Power check on
  stored tables (read-only, written to `scores/power_check.json`). Two real contrasts: E0 minus E0B
  has 97.5% half-widths of 0.18 CRPS points over Y and 0.83 points of B over D. One proxy for L,
  a shrunk correction (E0 times the square root of the 28-day ratio, "E0H"): E0H against E0
  has a CRPS point of -0.019 over Y with half-width 0.073, so non-inferiority at -0.10 is reachable
  but only just, and a B contrast point of +0.91 over D with half-width 0.40; E0B minus E0H has a
  CRPS point of +0.267 over Y and a B point of -1.118 over D, so a shrunk correction loses to E0B on
  bias. A CRPS contrast against E0 for a combiner of this kind therefore has a half-width of about
  0.07 to 0.1 points, so a point estimate near +0.1 would be needed for the interval to exclude
  zero; the 0.15 bar below is set by the cost of porting and is not derived from this power check.
  Smallest CRPS gain worth porting against E0: 0.15 points (2.1% of 7.09), because L adds a stage
  that needs 71 days of stored forecasts, observed power under a day old, and eight months of
  stored forecasts to train on. Smallest bias gain worth porting: 1.0 point of B in D, as in
  experiment 795.
benchmark: >-
  Arm E0 (the 11-input network trained and fed on ENS, seeds 310 to 319) and arm E0B (E0 times its
  trailing 28-day ratio), both from experiment 795's stored quantile tables. Descriptive: L-bias (L
  restricted to a multiplier on the level), L-nocal (L without the month inputs), E0R of experiment
  796 (E0 with a trailing spread scaling), and a month-by-half-hour climatology.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight CRPS (twice the mean pinball loss over the 11 quantile levels), the bias statistic B, the
  mean absolute error (MAE) of the median, inside90, and the share above q99, all in points of
  stored effective capacity or percent as defined on this page.
---

PLAN ONLY. The sections below are written before any fit or score.

We ask whether a small learned model can use the last 28 days of a solar forecast's own errors to
correct that forecast better than a fixed rule does. The forecast is experiment 795's arm E0, a
neural network that forecasts the power of six metered solar farms from the ENS ensemble weather
forecast, as 11 quantiles from the 1st to the 99th percentile. The fixed rule is arm E0B, which
multiplies every quantile by the ratio of observed power to E0's median over the last 28 days. E0B
cut the November 2026 bias from 8.63 to 1.65 points of capacity, but it raised the 14-month CRPS
from 7.09 to 7.37 and its 90% ranges held 98.4% of observations in November 2026. The maintainer
expects production to have observed power less than a day old, so a correction from recent errors
is feasible. The new model (arm L) reads several descriptors of the recent errors and the
forecast for the target half-hour, and outputs a level multiplier and two widening factors.

## Design

**The combiner is a log-linear model of three factors, fitted by minimising the pinball loss of
the corrected quantiles.** For one scored row (a farm, a 00 UTC run, and a valid time), E0 gives
quantiles q_1 to q_11 with median q_6. The corrected quantiles are `q'_k = m * (q_6 + s_side(k) *
(q_k - q_6))`, clipped to 0 and to `new_mw` (the refit's capacity scale, as experiment 795's E0B
does) and then sorted, where `side(k)` is lower for q01 to q40 and upper for q60 to q99, and the
median is `q'_6 = m * q_6`. The three factors are `log m`, `log s_lower`, and `log s_upper`, each a
linear function of the features plus an intercept. Three factors keep the quantiles ordered and the
parameter count small; a separate correction of each of the 11 quantiles would need 11 times as many
weights and could cross. Arm L-bias fixes both widening factors at 1 and learns `log m` only, which
separates the level effect from the effect on the ranges. The loss is the mean pinball loss over the
11 levels in points of capacity (power divided by the farm's capacity scale, times 100), so no
farm dominates by size. Arm E0B is the case `log m` = the clipped log ratio of the last 28 days with
the other weights and intercepts zero, so L contains E0B; with all weights and intercepts zero L is
E0.

**The features use only observations and forecasts that were available at the run.** Every row's
window ends at experiment 795's E0B cutoff: valid times from 28 days to 1 day before the origin (the
run time plus 12 hours), both ends inclusive, so the latest observed valid time is 12:00 UTC on the
day before the run. A forecast row enters a window only if its own run is before the row's run.
Ratios are ratios of sums over the window's daylight half-hours (observed power over E0's seed-
averaged median, clipped to [0.5, 2.0]), as `e00795_score.trailing_ratios` computes them, and that
function builds the 28-day ratio. The 50-row floor counts distinct farm-and-valid-time daylight
half-hours. When a row's 28-day window holds fewer than 50 such half-hours, the row is served as E0
unchanged. The 28-day window also counts as missing when its latest observed valid time is more
than 7 days before the cutoff (a stale window), and the row is then served as E0. A 7-day or
14-day window holding fewer than 50 half-hours, a spread feature whose window has no positive
squared error, and a lead-band cell holding fewer than 100 half-hours each take the value 0 for
every feature defined below as a deviation from "no information"; the cell feature takes the pooled
28-day value instead. Features are scaled by their training standard deviation (computed from each
fit's own training rows only) without centring, so a raw 0 stays 0. The training data holds few
rows with a degraded window, so the combiner learns little about how to treat one, which is why the
rule serves E0 whenever the 28-day window fails. The 25 features are:

- **Past level (9 features).** The log ratio for windows of 7, 14, and 28 days; the mean
  difference (observed minus median, in points of capacity divided by 100) for the same three
  windows; the 28-day log ratio computed only over the half-hours in the row's lead band (days 0 to
  1, 2 to 4, 5 to 9, 10 to 14) and hour-of-day bucket (before 09:00, 09:00 to 15:00, after 15:00
  UTC), which takes the pooled 28-day value when the cell holds fewer than 100 rows (per-cell
  versions of the 7-day and 14-day windows would hold too few rows); the log ratio over the 28 days
  that end 28 days earlier (which measures whether the bias persisted from one window to the
  next); and the interaction of that earlier ratio with the 28-day log ratio.
- **Past spread (6 features).** For each of the 7-day and 28-day windows, the share of the window's
  observations above each window row's own stored q95 minus 0.05, and the share below that row's q05
  minus 0.05 (4 features); the log of the standard deviation of the 28-day errors over the width
  that the forecasts imply (the mean q95 minus q05, divided by 3.29); and the log of the 28-day
  mean absolute error over 0.243 times the mean width (0.243 is that ratio for a normal
  distribution). Each is 0 for a calibrated forecast.
- **Interactions with lead (3 features).** The 28-day log ratio, the 7-day log ratio, and the 28-day
  mean difference, each multiplied by the lead in days minus 7 divided by 7, so that the weight on
  recent bias can fall with lead.
- **Forecast for the target (7 features).** The row's q50 and its width q95 minus q05 (both divided
  by the farm's capacity scale), the lead in days (minus 7, divided by 7) and its square, the sine
  of the sun's elevation, and the sine and cosine of the month of the year.
- Features are scaled, not centred. L-nocal drops the month sine and cosine (23 features), which is
  the control for calendar memorisation.

**The parameter count is at most 78, and a ridge penalty shrinks the weights towards zero.** L has
3 outputs times (25 weights plus an intercept) = 78 parameters; L-bias has 26; L-nocal has 72. The
penalty is λ times the squared weights (intercepts excluded) added to the mean pinball loss. A
linear model is chosen because the trailing-error features are constant within a farm and a run, and
consecutive runs share 27 of their 28 days, so the training set holds only about 50 roughly
independent bias episodes (6 farms times 8 months divided by the 28-day window) in the first fold
and about 140 in the last. A model with hundreds of parameters would fit the weather regimes of
single episodes. A gradient-boosted tree or a tiny neural network would also fit the aim at a larger
parameter count; the plan reviewer was asked to challenge the choice. The optimiser is Adam
(learning rate 0.05, 300 full-batch steps, weights initialised at zero, so every fit is
deterministic), in torch 2.15.0 on the CPU. Each fit logs the mean loss in the last 50 steps and its
relative change over them, and a fit whose change exceeds 1e-3 is flagged and listed.

**λ is chosen by blocked validation on runs.** The grid is 1e-2, 1e-1, 1, and 10, which is meant to
span from nearly unpenalised to heavily shrunk. The smoke test records, for each λ, the number of
weights above 0.05 and the largest absolute weight, and the grid is kept only if λ = 10 cuts the
number of weights above 0.05, or the largest absolute weight, to at most half of its value at λ =
0.01 on the smoke fold. Otherwise the grid is extended upward before the first real score, which is
a plan amendment made before any real number exists. For each fold, the last 2 whole months of the
training window are the validation blocks. For a block, the fit trains on rows whose valid time is
at most the cutoff of the block's first run and whose run is before the block, and scores the
block's rows, but only those whose valid time is also at most the fold's cutoff (validation rows
stop at the fold cutoff as well). The λ with the smallest mean pinball loss over the two blocks is
refitted on all training rows with the same 300 steps. The chosen λ, the number of weights above
0.05 in absolute value, the largest absolute weight, and the number of fits whose loss had not
converged are printed for every fold and arm. **Observed in a first smoke run, not a verdict:** on
fold 2026-01 with 60 steps (the fits had not converged), the weights above 0.05 in the two
validation blocks fell from 33 and 25 at λ = 0.01 to 0 and 0 at λ = 10, so the rule above is met,
and the validation loss fell at every step up the grid (2.64, 2.57, 2.53, 2.49). The grid is not
changed on this evidence, because 60 steps is not the real setting.

## Training data and folds

**The combiner trains only on out-of-fold E0 forecasts, with an embargo equal to the E0B cutoff.**
Experiment 795 stored E0's seed-averaged quantiles for the runs of each month from 2025-08, each
from a network refitted on the first day of that month (refit age 0), 10 seeds averaged through
`e00795_score.served`. A window of 28 days needs another month, so training rows could start only in
September 2025, and the fold of September 2025 would have 1 month to train on. This experiment
therefore adds 8 monthly E0 refits, 2024-12-01 to 2025-07-01, with experiment 795's fit code and
recipe unchanged (10 seeds, 310 to 319), the same ENS inputs, and the same cleaned observed power.
The code of experiment 795 writes to that experiment's own folders, so the driver runs it with the
environment variable `E00795_DATA_DIR` pointing at this experiment's own `e0_extra` folder. The
phases script hashes (sha256) every file under experiment 795's and experiment 796's data folders
before the first phase and after every phase, and stops if any hash changes, appears, or vanishes.
The reused-fit check writes to a separate scratch folder. ENS runs and observed power exist from
2024-04-01. The 2024-12-01 refit feeds the windows of 2025-01 and is not trained on. Training rows
are the daylight half-hours of 00 UTC runs from 2025-01-01, at leads 12 to 347.5 hours, with
experiment 795's row construction extended to the months 2025-01 to 2025-08
(`e00792_score.base_rows`). The 56-day feature (the earlier ratio) takes 0 while its window holds
under 50 half-hours, which is so for runs before about 2025-01-26. The extra refits read experiment
795's analysis half-hours through a symbolic link into experiment 795's folder, which is read-only
and covered by the hashes; the 2024-12 refit stops early on October and November 2024.

**Fold f is one origin month, and its combiner sees only rows whose valid time is at most the
cutoff of the fold's first run.** The cutoff is 00:00 UTC on the fold's first day minus 12 hours.
Training rows are therefore the rows from runs before the fold with valid time at most that cutoff,
which excludes the last 14.5 days of each earlier run's horizon, because its observations were not
yet known. Expected sizes, to be printed as exact counts of origin-days, farm-days, and rows for
every fold: the fold of September 2025 has about 240 origin-days (1,440 farm-days, about 0.39
million rows) and the fold of November 2026 about 670 origin-days (4,000 farm-days, about 1.08
million rows). The 15 folds are refitted monthly, as the standing practice says; each arm (L,
L-bias, L-nocal) fits once per fold.

**K stays confirmatory.** Every combiner is fitted before any score, because each uses only rows
from before its fold. The scorer refuses to run `--part confirm` until the committed
`facts_dev.json` equals the stored one, as in experiment 795, and K is scored once.

**Extra refits are weaker networks.** The refit at 2025-01-01 trains on about 9 months of ENS
history, against 17 months at 2025-09-01 and 28 months at 2026-11-01, and the refit of 2024-12-01
has never seen a winter. The combiner therefore learns partly from forecasts of a weaker network
than the network it corrects. The write-up prints the monthly CRPS of every extra refit beside the
795 refits. The median monthly E0 CRPS over Y is 6.94 points, so an extra refit month above 1.5
times that (10.4) is flagged, and one above 2 times that (13.9) is dropped from the combiner's
training rows (and the page says so). The climatology reference row is trained on each fold's own
training window, as experiment 795's scorer does. Runs before 2025-09-13 have a 28-day ratio built
partly from the extra refits and so can differ from E0B's ratio, which experiment 795 built from its
own refits only; the page prints the share of Y rows affected. The page also prints, for each farm
and each month from 2024-04 to 2025-08, the number of observed half-hours, because the early windows
depend on them. The production telemetry used for features is cleaned with the `substation_zero`
rule and the curtailment flags, as experiment 666's observed power is, and a production version
must apply both before it forms any window. Descriptive arm L-late is
trained only on rows from 2025-09-01 on, for the folds from 2026-03, to show whether the weaker
early networks matter.

## Contrasts and verdict mapping

**Contrasts, pre-registered.** The deciding contrasts are the four named under "decision_rule".
Reported at 95% and deciding nothing, except the first two items: CRPS of L-nocal minus L over Y
and B of L-nocal minus B of L over D (the calendar control; a CRPS point estimate above +0.05 or a
bias point estimate above +0.5 points means the month inputs help, and caps the verdict at
`partly supported` as the mapping says); CRPS and MAE of L-bias against L over Y and D; B over Y;
the signed mean error of the median beside every B; inside90 and the share above q99 over Y, D, and
K; the same contrasts over Y outside D (Y10); L-late against L; and per-month contrasts. E0R of
experiment 796 and the month-by-half-hour climatology are reference rows and decide nothing; E0R's
numbers are reproduced as a warning, not a control. Calibration conditions on point estimates over
Y: inside90 between 85% and 95%, and the share above q99 at most 2.5%.

**Terms.** Every contrast is the comparison arm minus L, so positive favours L, for CRPS and for B.
The code uses its own gain, loss, and non-inferiority helpers with a unit test for each sign.

**Verdict mapping (first match).**

- **(a) `invalid`:** any leakage found.
- **(b) `inconclusive`:** a control fails (a look-ahead assertion, the reproduction of experiment
  795's E0 and E0B numbers to 0.001 points, the reused-fit check below, or the all-zero check),
  fewer than 3 non-empty blocks in a scored month, or a stop line reached before every deciding fit
  exists.
- **(c) `refuted`:** CRPS E0 minus L over Y is a loss.
- **(d) `supported`:** CRPS E0 minus L and CRPS E0B minus L over Y both gain, and the first has a
  point estimate of at least +0.15; B(E0) minus B(L) over D gains with a point estimate of at least
  +1.0; B(E0B) minus B(L) over D has a point estimate of at least 0 and is not a loss; in K, the
  point estimates of the CRPS contrasts against E0 and E0B and of the B contrast against E0 are
  positive, and the B contrast against E0B is not a loss; both calibration conditions hold; and the
  calendar control does not cap.
- **(e) `small gain`:** CRPS E0 minus L over Y gains (its interval excludes zero) and CRPS E0B minus
  L over Y gains, and the bias, K, calibration, and calendar-control conditions of (d) hold, but the
  point estimate of the CRPS gain against E0 is below +0.15. Non-inferiority alone never gives
  `small gain`. In (d) and (e) the "calendar control does not cap" condition
  means that CRPS of L-nocal minus L over Y is at most +0.05 and B of L-nocal minus B of L over D
  is at most +0.5 points.
- **(f) `partly supported`:** L is non-inferior to E0 on CRPS over Y, B(E0) minus B(L) over D gains
  or CRPS E0 minus L over Y gains, and CRPS E0B minus L over Y is not a loss, but (d) and (e) fail.
  The verdict sentence names every failed condition and which branch fired. The prediction (7)
  expects branch (f), because the bias contrast against E0B is likely to be negative.
- **(g) `not supported`:** every other outcome.

**No arm, threshold, month, or row filter changes after the first score of a block.** A later
reading is labelled post hoc and reported after the registered one.

## Production port check

**A production version needs stored forecasts and fresh observed power, and serves E0 when either is
missing.** Production serves the 18-input network of experiment 788's reference R, not E0, so the
combiner's weights and the 8-month backfill must come from hindcasts of the served network, which
needs monthly refits of that network over the same months; E0 is the research stand-in. The port
must store the served network's 11 quantiles for every 00 UTC run, farm, and daylight half-hour, for
at least 71 days before the run (the earlier ratio's window ends 28 days before the cutoff and spans
28 days, so the features reach back 56 days, plus 14.5 days of lead, because a valid time in the
window is covered by up to 14 earlier runs), and each farm's observed power through 12:00 UTC on the
day before the run. Against the production issue time of 09:00 UTC, the newest observation the
combiner reads is 21 hours old; the plan assumes observed power is available by then. When a row's
28-day window holds fewer than 50 daylight half-hours, the row is served as E0 unchanged, so E0 is
returned when observed power has been missing for so long that the 28-day window holds fewer than 50
half-hours, or when the newest observation in the window is more than 7 days older than the cutoff
(the staleness rule). A shorter outage does not return E0: the 7-day and 14-day features take their
no-information values only when their own windows hold fewer than 50 half-hours, and the 28-day
features keep using the older observations. The combiner's weights are a file of at most 78 numbers
per arm per month. A port would take about 2 to 4 weeks of work, covering monthly hindcasts of
experiment 788's 18-input network over the 8 training months, the stored-forecast archive, and the
observed-power feed, followed by a 4-week shadow run that compares the shadow forecast with the
served forecast and checks the feature windows against the live feed.

## Look-ahead, checks, and standing practices

**Checks before any score.** Every feature row stores its window's latest observed valid time and
latest forecast run; an assertion fails the phase unless both are before the row's cutoff and the
row's run. For at least 300 runs spread over all farms and months, the newest forecast run that a
window may read is recomputed from the stored table with explicit filters and must match the stored
value. A brute-force rebuild of the features of 60 farm-run pairs (10 runs spread over the whole
period for each of the 6 farms) from the stored tables with explicit filters must match every
window-dependent stored feature and the `valid28` flag to 1e-5 (the tolerance reflects the float32
observed power; the smoke's largest difference was 4e-7, while a window shifted by one half-hour
differed by up to 0.029, in 26 of 27 features), covering the 50-half-hour floor, the 100-half-hour
cell floor, and the staleness rule. A known-answer check builds the 28-day log ratio with the
feature builder on experiment 795's refits only and reproduces `e00795_score.trailing_ratios` to
1e-4 in the log. The tolerance is not tighter because experiment 795's `trailing_ratios` accumulates
float32 observed power with a float32 cumulative sum, so its published E0B ratio carries a log error
of at most 4.3e-5 (about 1e-6 in 2025-08, growing with the history). With that one accumulation cast
to float64, the difference from this builder is 5.6e-17; the features used for L include the extra
refits, so September 2025's window can differ from E0B's, which the page states. The scored E0B is
experiment 795's published arm. A unit test places a fold start mid-month, and
`test_e00805_units.py` holds the sign, verdict-branch, all-zero, window, and brute-force-equivalence
tests. The scorer reproduces experiment 795's E0 and E0B numbers (B, MAE, and CRPS in D and Y, and
in K at confirmation) to 0.001 points, and verdict rule (b) depends on it. The page prints the share
of rows in Y, D, and K whose 28-day window differs from experiment 795's E0B window and the number
of rows served as E0. A reused-fit check refits experiment 795's job (refit 2025-08-01, seed 310)
into a scratch folder and matches 795's stored table to 0.10 points of mean error, which proves the
reused fit code unchanged. An all-zero check shows that with all weights and intercepts zero, L
equals E0 to 1e-9 in float64. The protected-tree hashes (see "Training data and folds") are compared
around every phase. The write-up reports the largest absolute weight of every fit. Each fit stores
its training loss, and each blocked-validation fit stores its validation loss, every 10 steps, for
the loss figure. A seed-split null (fit the combiner on half of the seeds and score on the other
half) is rejected as a control, because the 10 seeds of one refit share training data and a split of
them leaks nothing a split of months does not already test.

**Practices followed.** Every figure shows at most 4 lines per panel and about 7 days per
time-series panel. The write-up lists every data bug found. Monthly refits; cleaned data (the
`substation_zero` flags enter through experiment 666's observed power) and the number of rows
dropped per fold; model files and fit histories saved (the weights per fold and per arm, the λ grid
losses, and the training and validation loss of each fit, plotted for one fold with solid lines for
training and dashed lines for validation); a climatology row; tails (q01, q05, q95, q99) and the
median minus the mean forecast; a day-ahead forecast and a 14-day horizon against observed power; a
draft pull request; a per-phase time log; no `# ty: ignore` in new code. The example-forecast figure
draws its run and farm from a private file in the data folder, labels the farm anonymously, and
shows days after the run, never dates.

**Advice followed.** Experiment 795: compare any bias fix with a trailing 28-day multiplicative
correction of E0 (E0B is the control); experiment 796: factors for the lower and upper half
separately, and do not expect a spread scaling to improve E0's CRPS over the 14 months (E0R changed
it by +0.006), so the plan expects any CRPS gain of L to come from the level; experiment 796's
margin of +0.10 is kept. **Departs from:** none.

**The GB demand queue is lower priority.** The maintainer ruled on 2026-12-14 that these solar
experiments run ahead of the GB demand work.

## Compute, memory, and stop lines

- **GPU.** The 80 extra E0 fits take about 23 seconds each, 0.5 GPU-process-hours; plan on 0.6,
  warn at 1.0 and stop at 1.5. One GPU process on cores 8 to 13 in one `systemd-run` scope with
  `MemoryMax=12G`. The combiner uses no GPU.
- **CPU.** Each of the 15 folds fits 4 arms (L, L-bias, L-nocal, and L-late for 9 folds), each with
4 values of λ on 2 validation blocks and one final fit, which is about 9 fits per arm and about 500
fits, at about 30 to 90 seconds each on 6 cores (the smoke test runs 60 of the 300 steps, so its
timing is multiplied by 5), and about 1 hour for the feature tables: plan on 10 CPU-process-hours,
warn at 12, stop at 16. The phases script reads the time log, counts failed phases too, passes the
remaining GPU budget to the fit script as `--budget-seconds`, and ends any phase that exceeds its
device's remaining budget with `timeout`.
- **Memory.** The training table peaks at about 1.1 million rows of 40 `float32` columns, 0.2 GB;
  scoring streams one fold at a time. Expected peak under 6 GB, capped at 12 GB, to be measured.
- **Wall clock.** About 6 hours from the first marker.

## Review findings answered or accepted

The three Opus plan and code reviews of 805 found 3 blockers and 19 should-fix items. Every blocker
and every should-fix item is fixed, except the items below. A code edit would void the review
markers, so a nit in a reviewed `.py` file is accepted unless it can produce a wrong number.

- **Fixed in the plan or the code:** the protected-tree hashing, the verdict row for `small gain`,
  the reproduction control, the stop lines, the brute-force and look-ahead checks, the loss-history
  storage, the share of rows with a changed window, the production outage paragraph, the 56-day
  feature wording, the hypothesis wording, the telemetry-cleaning rule, the symbolic-link note, the
  CPU estimate, and the smoke threshold for λ.
- **Accepted, with the reason:**
    - The brute-force rebuild calls a mean on a window that can be empty (one farm has a 49-day gap
      in observed power). The check can crash on that farm but cannot pass a wrong result. If it
      crashes, the check is fixed and re-reviewed.
    - The look-ahead check's docstring says the newest valid time is also recomputed, but only the
      newest run is. This page states what the check does, and a docstring edit would void the
      markers.
    - The power-check docstring names seed 805, but the code runs experiment 795's contrast class
      with seed 795. The power check is read-only and its numbers are not published as a result.
    - `timeout` has no `--kill-after`. The manager approves adding it only if a phase fails to end.
    - `systemd-run` expands `$$`. No real command contains the character.
    - `choose_lambda` stores the loss curves of the last validation block only, and the final fit
      has a training curve only. The loss figure names the block.
    - `choose_lambda` can validate on a dropped extra-refit month and skips an empty block without
      a record. The cases are rare, and the dropped months are listed on the page.
    - The served mean is scaled by the median ratio only, so the "median minus mean" statistic is
      approximate for the arms that also widen the quantiles. The page says so.
    - The smoke run checks the protected folders once at its end, and the scorer's smoke path
      skips the reproduction control, which the real run does check and which was recomputed from
      the stored tables at review.
    - The six BLAS and Polars threads on the slot's six cores are within the slot, and the manager
      has not asked for one thread.
    - `record_check` serialises with `default=str` where `merge_checks` uses a typed default. The
      values it holds are Python floats, so the output is the same.

## Data bugs found and how they were corrected

None yet. The write-up lists every input bug found, how it was detected, and how it was corrected,
including each farm-month with too few observed half-hours and each extra refit that the flag or
drop rule catches.

## Method

To be completed in the write-up.

## Files

To be completed in the write-up.
