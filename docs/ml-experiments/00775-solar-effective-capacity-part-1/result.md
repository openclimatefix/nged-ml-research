---
id: "00775"
slug: solar-effective-capacity-part-1
title: >-
  Does more room above the effective capacity (a headroom margin, a raised clip, or a capacity
  distribution), applied after the fact to stored solar forecasts, lift the 99% quantile on clear
  days without making the forecast worse?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - calibration-and-uncertainty
status: finished
kind: other
date: 2026-12-08
size: >-
  Anything else. (1) Stores private Parquet forecast tables (one per file and arm), per-refit
  capacity parameters, and printed reports in the data folder only; fits nothing and saves no new
  network. (2) More than one design would test the hypothesis: post-hoc changes to stored forecasts
  (chosen, part 1) or refits with the capacity rule inside training (part 2, sketched below and run
  only if part 1 passes its gate). (3) Spans code from experiments 666, 742, and 745, whose
  prediction, export, and scoring functions this folder imports, and whose callers are listed in
  those experiments' Files sections. (4) Touches no serving path and no degradation rule. (5)
  Changes no contract. Reviews, all by fresh Opus agents under the maintainer's standing rule: a
  plan review, a code review before the first predict-only run (and a second if the first finds many
  problems), a review of the write-up against the printed report, and a prose review.
hypothesis: >-
  The 99% quantile (q99) of the six metered solar farms' one-year backtest sits below observed
  output on clear days partly because each neural network's quantiles are capped at an effective
  capacity (the 99.9th percentile of the farm's power over the 730 days before each refit) that
  clear-day output exceeds. Giving the forecast room above that capacity after the fact, by any of
  three rules whose parameters come from power before each refit, lowers the upper-tail pinball loss
  on days the weather forecast expects to be clear, without raising the overall daylight continuous
  ranked probability score (CRPS) by 0.02 points of capacity or more. The three rules are a headroom
  margin on the capacity (arm A), a clip raised to the farm's largest earlier daily output (arm B),
  and a log-normal distribution over the capacity (arm C).
prediction: >-
  Written before any number of this experiment exists. On experiment 745's 30-seed served forecast
  trained on production's smooth weather interpolation (file PM30), on forecast-clear day-ahead
  farm-days: (1) the share of farm-days whose observed daily peak exceeds the forecast's daily peak
  of q99 (the believability share) is between 20% and 40% for the stored forecast; (2) on the
  farm-days where that happens, the served q99 sits within 0.5% of its cap at the peak half-hour on
  30% to 60% of them, so the cap explains part, not all, of the shortfall; (3) arm B lowers the
  upper-tail pinball loss (the mean of the q95 and q99 pinball losses) by 3% to 8% and changes the
  overall daylight CRPS by less than 0.005 points; (4) arm A, at a margin of 1.04 to 1.10, lowers
  the believability share the most of the three but raises the overall CRPS by 0.01 to 0.04 points
  and may fail the harm guard; (5) arm C, at a spread of 0.03 to 0.08 in log units, lowers the
  upper-tail pinball loss by 2% to 5% with an overall CRPS change inside ±0.01; (6) no arm meets the
  believability bar (a pooled share at or below 5% and no farm above 10%), so the expected verdict
  is `partly supported`; (7) the stored forecast on held-constant weather (file C30) has a
  believability share within 5 percentage points of PM30's, so the weather interpolation is not the
  main cause.
decision_rule: >-
  Headline file PM30; headline rows are experiment 745's: daylight half-hours (sun above the horizon
  at the half-hour's midpoint) at the six farms with valid time from 2025-11-01 to before
  2026-07-01. T is the upper-tail pinball loss on forecast-clear day-ahead rows; CRPS is the
  11-level daylight CRPS on all headline rows; both in points of the stored effective capacity.
  Every score is of the served (seed-averaged) forecast, and every contrast pairs an arm with the
  reference R0, which is the served forecast rebuilt from the predict-only control R-po by the same
  code as the arms. Nine deciding intervals (K1 to K3: arm A, B, and C minus R0 on PM30, each in T,
  in CRPS, and in the q01 pinball loss) form the Bonferroni family, so every interval is 99.444% (1
  - 0.05/9), from 40,000 resamples of 14-day blocks of origins; K4 (R on PM30 minus R on C30, in T
  and in the believability share) is printed at the same level outside the family. An arm passes the
  harm guard when the upper end of its CRPS interval is below +0.02 points (the solar-v1 headline
  tolerance), the upper end of its q01 pinball-loss interval is below +0.05 points (the solar-v1
  tail tolerance), and its pooled share above q99 on all headline rows stays at or above 0.5%. An
  arm gains when the upper end of its T interval is below its threshold: 0 for arms A and B, which
  port as one number per farm per refit, and -5% of R0's T for arm C, which adds a quadrature step
  to serving and a spread per farm. An arm meets the believability bar on PM30 when the pooled point
  estimate of the believability share is at or below 5% and no farm with at least 10 forecast-clear
  day-ahead farm-days has a share above 10%. Verdict, first match: (a) R does not reproduce
  experiment 745's printed scores of PM30 and C30 to 4 decimal places, R-po differs from the stored
  per-seed quantiles by more than 1e-4 of `capacity_before` at any row and level, or fewer than 8 of
  the 14-day blocks hold a forecast-clear day-ahead farm-day: `inconclusive`, and the run stops; (b)
  an arm gains, passes the harm guard, meets the believability bar, and has a negative T point
  estimate on C30 too: `supported`; (c) an arm gains and passes the harm guard but misses the
  believability bar or the C30 sign: `partly supported`; (d) no arm meets (b) or (c), and arm C's T
  interval lies wholly below zero but its upper end is not below its -5% threshold, with the harm
  guard passed: `small gain`; (e) every other case: `not supported`. The best arm is the arm of the
  highest verdict with the lowest T. No arm parameter, slice, or threshold changes after the data
  look; a change after it is post hoc. Part 2 runs only on verdict `supported` or `partly
  supported`.
benchmark: >-
  R, the stored served forecasts unchanged: experiment 745's PM30 (headline) and C30 (30 seeds
  each), experiment 742's arm IX and experiment 666's `solar.parquet` (3 seeds each, descriptive),
  and the calibrated copy `solar_calibrated.parquet` (descriptive, R and arm A only), scored on
  identical rows; R0, the served forecast rebuilt from the predict-only control, as the paired
  reference of every arm; and the climatology row as experiment 745's scorer builds it.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Upper-tail pinball loss T (mean of q95 and q99 pinball) on forecast-clear day-ahead rows; the
  believability share (forecast-clear day-ahead farm-days whose observed daily peak exceeds the
  daily peak of q99); daylight CRPS (11 levels) and normalised mean absolute error (MAE) of the
  median, in points of the stored effective capacity; q01, q05, q95, and q99 coverage and pinball
  loss; shares above q99 and below q01; the clip-binding share; by lead band (days 1, 2-3, 4-7,
  8-14), by month, by farm, and on forecast-clear, forecast-cloudy, and observed-clear slices.
verdict: not supported
best_arm: >-
  None. The verdict rule names no best arm. Arm B (raised clip) has the lowest upper-tail loss T,
  0.4738 points of capacity, which is -0.0015 [-0.0077, +0.0017] against the unchanged forecast R0
  on PM30, so its interval includes zero.
headline: >-
  Giving the stored solar forecasts room above their effective capacity after the fact did not meet
  the pre-registered gain on the upper-tail pinball loss T (the mean of the q95 and q99 pinball
  losses on forecast-clear day-ahead rows) for any of the three rules, on the headline file PM30 at
  the six metered solar farms. Against the unchanged forecast R0, the headroom margin (arm A, 1.025
  times the capacity at every refit) moved T by +0.0049 [-0.0204, +0.0221] points of capacity and
  the overall daylight CRPS by +0.0114 [-0.0098, +0.0348], which fails the harm guard (the plan's
  limit on how much an arm may worsen the overall error) because the upper end is above +0.02; the
  raised clip (arm B) moved T by -0.0015 [-0.0077, +0.0017] and CRPS by -0.0001 [-0.0005, +0.0002];
  the log-normal capacity distribution (arm C) moved T by +0.0071 [-0.0026, +0.0135] against a
  threshold of -0.0238, and CRPS by -0.0002 [-0.0023, +0.0019]. All intervals are 99.444% from
  14-day blocks of origins. The believability share (the share of 477 forecast-clear day-ahead
  farm-days on which the observed daily peak beat the day's largest q99) is 6.7% for the stored
  forecast, 1.0% for arm A, 5.2% for arm B, and 2.3% for arm C, against a bar of 5%. The experiment
  does not show that the weather interpolation explains the shortfall: PM30 minus C30 in the share
  is +1.0 points [-0.4, +3.5], and that interval allows up to about half of the 6.7%. The
  pre-registered verdict is `not supported` (rule (e), the last case of the verdict mapping), which
  says that no arm met the gain threshold on T. The verdict does not say that a capacity rule cannot
  help, because the intervals are too wide to exclude a gain from a margin.
lessons: >-
  The shortfall the experiment set out to fix is small. The stored q99 reaches 99.5% of its cap at
  the peak half-hour on 43% of the forecast-clear farm-days and on 22 of the 32 days on which the
  observed peak beats that q99, but the observed peak exceeds the q99 by less than 2 points of
  capacity on 27 of the 32. The farms' observed clear-day peaks reach at most 1.048 of
  `capacity_before`, and the share above 1.0 is 0% to 9.5% by farm, so the farms rarely exceed the
  cap. A margin of 2.5% lifts the q99 enough to bring the share to 1.0%, but the margin also lifts
  the median by 0.77 points of capacity on average (post hoc), so the overall error rises by 0.0114
  points (interval -0.0098 to +0.0348) and the q95 pinball loss on clear days rises by 0.0107 points
  even as the q99 pinball loss falls by 0.0010. The raised clip leaves q95 alone and lowers q99
  pinball loss on clear days by 0.0024 points (post hoc, no interval), but its clip is only 0.0% to
  8.0% above the capacity figure at five of the six farms, so the believability share falls from
  6.7% to 5.2%, and arm B is nearly a null arm. The capacity distribution moves the median down by
  0.048 points and widens both tails, and raises T. The stored share's 95% interval (2.5% to 13.2%)
  includes 5%, which the plan gave as what a calibrated forecast with strongly correlated errors at
  the clear-day plateau would show, so the pooled share cannot say the stored forecast is
  miscalibrated on clear days. The pooled share hides a concentration (post hoc, 76 farm-days on 8
  dates): 15 of the 32 failures fall in April, which is 15 of 76 April farm-days (19.7%) at three
  farms, against 17 of 401 farm-days (4.2%) in the other months. Five of the plan's seven
  predictions failed, one held in part, and one (the weather interpolation) held. The five failures:
  the stored share was predicted at 20% to 40% and is 6.7%; the cap was predicted to bind on 30% to
  60% of the failing days and binds on 69%; arm B's gain was predicted at 3% to 8% of T and is 0.3%
  (interval including zero); arm C's gain was predicted at 2% to 5% and is a loss of 1.5%; and two
  arms meet the believability bar where none was predicted to. The margin of 1.025 lies outside the
  predicted 1.04 to 1.10, so prediction 4 held in part.
take_home_message: >-
  None of the three ways of giving the solar forecasts more room above their capacity figure (a high
  percentile of the farm's earlier output) after the fact (a margin, a higher ceiling, or an
  uncertain capacity) met the pre-registered gain on the 95% and 99% upper limits on clear days, so
  none is worth porting on this evidence. The intervals are too wide to exclude a gain from a
  margin: the margin's change in the upper-tail loss is -4.3% to +4.6% of the unchanged forecast's
  loss. The 2.5% margin cut the share of clear days on which a farm's peak beat the 99% limit from
  6.7% to 1.0%, but the margin lifted the whole forecast, and the interval of its overall-error
  change reached past the harm limit, the plan's largest allowed rise in the overall error. The
  experiment neither shows that the capacity figure causes the shortfall nor rules it out, and the
  next question is how large the shortfall of a calibrated forecast would be.
advice:
  - >-
    Do not port a margin, a raised clip, or a log-normal spread of the capacity on this evidence,
    because none met the pre-registered gain on the upper-tail pinball loss at the six metered solar
    farms (K1 to K3). The intervals are wide (arm A's is -4.3% to +4.6% of the unchanged forecast's
    loss), so a larger set of clear days could still show a small gain.
  - >-
    Report the pinball loss and the overall CRPS beside the believability share when fixing the
    clear-day tail, because a 2.5% margin cut the share from 6.7% to 1.0% while the point estimate
    of the overall CRPS rose by 0.0114 (interval -0.0098 to +0.0348, which includes zero) and the
    q95 pinball loss on clear days rose by 0.0107 (no interval; K1; tail table).
  - >-
    Settle what believability share a calibrated forecast gives before choosing a bar, because the
    5% bar of this experiment is a plan figure, and the stored forecast's share is 6.7% with a 95%
    interval of 2.5% to 13.2% on 477 farm-days (believability table). Read the share by month too,
    because 15 of the 32 failures fall in April (post hoc, 76 farm-days).
  - >-
    Do not read this experiment as showing that the cap causes the clear-day shortfall, or that it
    does not. The stored q99 sits at its cap on 22 of the 32 failing farm-days, which is a lower
    bound because it is read on the seed average, yet raising the cap to each farm's earlier largest
    output cut the share only from 6.7% to 5.2%, and that raised cap is under 1% above 1.0 at five
    of the six farms. Also, 27 of the 32 misses are under 2 points of capacity (clip-binding table;
    K2).
  - >-
    Choose a clear-day slice by the forecast's own weather input, not by observed weather, because a
    slice chosen by the outcome favours any forecast that is raised: on the observed-clear slice the
    stored forecast's share above q99 is 2.46% against 1.35% on all headline rows (post hoc, no
    interval; Checks, slices chosen by outcome).
  - >-
    Read a median-error change beside every tail-score change when a rule moves the median, because
    arm C lowered the error of the median by 0.0278 points while raising T by 0.0071 (Checks, the
    median-error table).
  - >-
    Recompute a stored capacity from the cleaned power record, and rescale the stored table by the
    ratio before an identity check, because one farm's capacity was 0.04% to 0.11% below the
    recomputed value after the record was rewritten (Checks; the entry on rebuilding a stored
    forecast in the data processing page).
production_status: not-for-production
adopted_in: none
---
**Status: finished.** We asked why the highest forecast limit of a solar farm's output, the 99%
limit that the farm's output should stay below on 99 half-hours in 100, sometimes sits below what
the farm produces on a clear day, and whether giving the forecast more headroom would fix the
shortfall. Each stored forecast is a small neural network's prediction of a farm's output as a
fraction of a capacity figure (a high percentile of the farm's earlier output, not a physical
rating), and the forecast cannot go above the figure. We took the stored forecasts of the six solar
farms for a year of backtest (forecasts replayed for past dates) and rebuilt them, without refitting
any neural network, in three ways that add headroom: multiplying the capacity figure by a margin
(arm A), raising the ceiling to the largest output the farm had reached before (arm B), and treating
the capacity as uncertain (arm C). We compared each rebuilt forecast with the unchanged forecast on
the same half-hours. We scored how accurate the upper limits are, and how believable the forecast
looks on days that the weather forecast expects to be clear, which we measured as the share of those
farm-days on which a farm's observed peak beat the forecast's highest upper limit of the day. The
plan, written before any result existed, set the gain that each rule had to show on the accuracy of
the upper limits, and a harm limit on how much a rule could worsen the forecast's overall error.
None of the three rules met the planned gain on the accuracy of the upper limits. The margin's point
estimate of the forecast's error over the whole year was higher, with an interval (the range of
values that the data support) that includes zero and reaches past the harm limit. Two of the rules,
the margin and the uncertain capacity, made the forecast look more believable on clear days, at no
measured gain in accuracy.

**Take-home message: none of the three rules for adding headroom after the fact met the
pre-registered gain on the solar forecast's upper limits on clear days, so none is worth porting on
this evidence, but the intervals are too wide to exclude a gain from a margin.** On 6.7% of 477
clear-forecast farm-days (32 days), a farm's observed peak of the day beat the largest 99% limit of
the forecast, and on 27 of those 32 days the peak beat the limit by less than 2 points of capacity.
A point of capacity is 1% of a farm's stored effective capacity, which is a high percentile of the
farm's cleaned power record. The margin (arm A) cut the shortfall to 1.0% of the days by raising
every limit of the forecast, the median included. That moved the whole-year error by +0.0114 points
of capacity with an interval of -0.0098 to +0.0348, against a harm limit of +0.02, the largest rise
in the whole-year error that the plan allowed. An interval here is the range of values that the data
support, and later intervals appear in square brackets. The margin's upper-tail loss, the forecast's
loss on its highest limits on clear days, moved by +0.0049 [-0.0204, +0.0221], which is -4.3% to
+4.6% of the unchanged forecast's loss, so the interval cannot exclude a gain. The raised ceiling
(arm B) moved the upper-tail loss by -0.0015 [-0.0077, +0.0017], and the uncertain capacity (arm C)
by +0.0071 [-0.0026, +0.0135]. The experiment shows neither that the capacity figure causes the
shortfall nor that it does not. The stored 99% limit sits at the capacity figure on 22 of the 32
failing days, and a 2.5% margin cut the share from 6.7% to 1.0%, but the raised ceiling was under 1%
above the capacity figure at five of the six farms. The stored forecast's share of failing days has
a 95% interval of 2.5% to 13.2%, which includes the 5% that the plan gave for a calibrated forecast
with correlated errors, so the experiment cannot say the stored forecast is wrong on clear days. The
failures also concentrate in one month (post hoc, meaning chosen after the data were seen): 15 of
the 32 fall in April, which is 15 of 76 April farm-days (19.7%) at three farms, against 17 of 401
farm-days (4.2%) in the other months.

**Verdict: `not supported`, because no arm gained.** The pre-registered verdict mapping reaches its
last case, rule (e), which applies when no earlier case does, and `not supported` here means that no
arm met the gain threshold on T. The verdict does not mean that the experiment showed a rule cannot
help. An arm gains under the pre-registered rule when the upper end of its upper-tail-loss interval
falls below a threshold: 0 for the margin (arm A) and the raised ceiling (arm B), and -5% of the
unchanged forecast's loss, which is -0.0238 points of capacity, for the uncertain capacity (arm C).
The upper ends are +0.0221 (arm A), +0.0017 (arm B), and +0.0135 (arm C). The experiment names no
best arm. Arm A also fails the harm guard, because the upper end of its overall-CRPS interval,
+0.0348, is above the limit of +0.02. Arm B passes the harm guard and fails the believability bar
(5.2% of clear days against a limit of 5%). Arm C passes the guard and the bar and fails the gain
test. The part 2 refits of the plan run only on a verdict of `supported` or `partly supported`, so
part 2 does not run.

**The terms used below:** the stored forecast R is experiment 745's served forecast on the headline
file PM30 (30 neural networks per refit, where a refit is a retraining at a later date, trained on
production's smooth weather interpolation), and R0 is the same forecast rebuilt by this experiment's
own code from the stored networks, so every arm differs from R0 only in the rule under test. T is
the upper-tail pinball loss, the mean of the pinball losses of the upper quantiles q95 and q99, on
forecast-clear day-ahead half-hours. CRPS is the continuous ranked probability score over 11
quantile levels, on all headline half-hours. A forecast-clear farm-day is a farm and a valid day on
which the weather forecast's clear-sky index (the forecast sunlight as a share of the sunlight under
a cloudless sky) is at least 0.75, at a lead of 12 to 36 hours from the origin, the time at which
the forecast is issued. The believability share is the share of forecast-clear farm-days on which
the observed daily peak beat the forecast's largest q99 of that day. The cap is the capacity figure,
above which the stored forecast cannot go. Every difference is the arm minus R0, so a negative
number is an improvement.

## Figures

![Each farm's observed daily peaks over its capacity figure](charts/fig1_raw_data.svg)

**Figure 1 shows that the farms' observed clear-day peaks seldom pass the cap.** Each panel is one
solar farm under an anonymous label, and each bar counts forecast-clear day-ahead farm-days by the
observed daily peak divided by `capacity_before`, the capacity figure the neural networks were
trained on. The black rule marks the cap at 1.0, the blue rule the margin of arm A (1.025), and the
orange rule the raised clip of arm B. Observed peaks pass 1.0 on 0% to 9.5% of the days of each farm
and never pass 1.048, and the raised clip sits within 0.01 of 1.0 at five of the six farms.

![Six day-ahead example days with the q99 of each arm](charts/fig2_gallery_PM30.svg)

**Figure 2 shows that the three rules lift the q99 curve by small and uneven amounts without
changing its shape.** The six days were chosen before any arm was drawn, by ranking every
forecast-clear farm-day by the ratio of its observed peak to the stored forecast's daily peak of q99
and taking the days at the 1/12, 3/12, 5/12, 7/12, 9/12, and 11/12 quantiles of that ratio. Dots are
observed power as a fraction of the farm's stored effective capacity. The dashed line is the stored
median, the grey band runs from q05 to q95, and the four coloured lines are the q99 of the stored
forecast (R, black), arm A (blue), arm B (orange), and arm C (green). On example day 1, arm C's q99
sits about 0.14 of capacity above the stored q99, and on the other five days the four q99 lines lie
within about 0.05 of one another (read from the chart). Observed power comes closest to the q99
lines near midday on example day 6, and sits well below them on days 1 to 4. The days carry no farm
label and no date. In the exported chart the legend draws R with a dashed line like the median, and
R's black q99 line is not visible.

![Upper-tail scores of each arm in each stored file](charts/fig3_upper_tail.svg)

**Figure 3 shows that arm A's intervals for the share above q99 and the believability share lie
below the stored forecast's on PM30 and overlap it on C30, IX, and 666.** Every arm's T interval
overlaps the stored forecast's. Each row is a stored file (PM30 is the headline), each dot is one
arm, and each line is a 95% interval from 14-day blocks of origins. The chart's subtitle names
dotted rules at the nominal 1% and at the 5% of the believability bar, but the rules and their
labels are invisible in the exported PNG, so read the two levels off the axes. Arm A lowers the
share above q99 and the believability share the most, and raises T in every file. Arm B changes the
share above q99 from 1.35% to 1.21% on PM30 and leaves T within 0.002 points of the stored forecast.

![One forecast over 14 days, stored and arm A](charts/fig6_horizon.svg)

**Figure 4 shows one forecast over its full 14 days, and that arm A lifts the whole band.** The
panels show the forecast behind example day 3 over 14 days from the origin, for the stored forecast
(R) and arm A. The chart draws arm A because the verdict names no best arm. Observed power is drawn
as dots, the median as a dashed line, the q05-to-q95 band as a shade, and the q99 as a solid line.
The q05-to-q95 band does not visibly widen from day 1 to day 14 in this one example, so the example
does not show how the bands change with lead, which the lead-band slices of the private score report
measure. Arm A raises the q99 and the median together.

## Results

### The pre-registered contrasts

**All nine deciding intervals include zero, and the three T intervals do not reach the thresholds
that would count as a gain.** Every row is the arm minus R0 on PM30, in points of capacity, with a
two-sided 99.444% interval (the Bonferroni level for nine deciding intervals) from 40,000 resamples
of 18 blocks of 14-day origins. T is read on the 12,264 rows of the forecast-clear day-ahead
farm-days, and CRPS and the q01 pinball loss on all 434,600 headline rows. The last column is the
change in the normalised mean absolute error (MAE) of the median forecast on the same rows.

| Contrast | Metric | Difference | 99.444% interval | Median-error change |
|---|---|---|---|---|
| K1: arm A (margin) | T | +0.0049 | -0.0204 to +0.0221 | +0.0182 |
| K1 | Daylight CRPS | +0.0114 | -0.0098 to +0.0348 | +0.0344 |
| K1 | q01 pinball | -0.00006 | -0.00019 to +0.00009 | +0.0344 |
| K2: arm B (raised clip) | T | -0.0015 | -0.0077 to +0.0017 | +0.0006 |
| K2 | Daylight CRPS | -0.00006 | -0.00045 to +0.00021 | +0.0002 |
| K2 | q01 pinball | 0.00000 | 0.00000 to 0.00000 | +0.0002 |
| K3: arm C (capacity distribution) | T | +0.0071 | -0.0026 to +0.0135 | -0.0278 |
| K3 | Daylight CRPS | -0.00017 | -0.00234 to +0.00190 | -0.0107 |
| K3 | q01 pinball | +0.00000 | -0.00000 to +0.00001 | -0.0107 |

**The gain test and the harm guard decide each arm.** The thresholds come from the plan: the upper
end of the T interval below 0 for arms A and B and below -0.0238 for arm C, the upper end of the
CRPS interval below +0.02, the upper end of the q01 pinball interval below +0.05, and a pooled share
above q99 of at least 0.5% on all headline rows. The share above q99 is 0.71% (arm A), 1.21% (arm
B), and 1.07% (arm C), against 1.35% for R0.

| Arm | T upper end | Gain threshold | Gain | CRPS upper end | Harm guard | Believability bar | T on C30 |
|---|---|---|---|---|---|---|---|
| A (margin) | +0.0221 | 0 | No | +0.0348 | Fails | Met (1.0%) | +0.0105 |
| B (raised clip) | +0.0017 | 0 | No | +0.0002 | Passes | Not met (5.2%) | -0.0008 |
| C (capacity distribution) | +0.0135 | -0.0238 | No | +0.0019 | Passes | Met (2.3%) | +0.0081 |

**Every interval is an interval over the weather, not over the neural-network seeds.** Each arm and
R0 are 30-seed averages of the same stored networks, so the intervals resample only the 18 blocks of
origins. Arm B changed the forecast by very little, so its intervals are narrow: arm B's T moved by
0.3% of R0's T.

### The pre-registered predictions

**Five of the seven predictions failed, one held in part, and one held.** Each prediction is in the
front matter, and each is compared below with the printed number.

- **Prediction 1 failed.** The stored forecast's believability share was predicted at 20% to 40% and
  is 6.7% (32 of 477 farm-days), with a 95% interval of 2.5% to 13.2%.
- **Prediction 2 failed on the high side.** The share of failing farm-days whose served q99 sits
  within 0.5% of its cap at the peak half-hour was predicted at 30% to 60% and is 69% (22 of 32).
- **Prediction 3 failed on size.** Arm B was predicted to lower T by 3% to 8% and lowers it by 0.3%,
  and its overall CRPS changed by -0.00006, inside the predicted 0.005.
- **Prediction 4 held in part.** The margin selected by the plan's rule is 1.025 at every refit,
  below the predicted range of 1.04 to 1.10, so the prediction's margin range did not hold. The
  other parts held: arm A lowers the believability share the most of the three arms (1.0%), raises
  the overall CRPS by 0.0114 (the predicted range was 0.01 to 0.04, and the interval includes zero),
  and fails the harm guard.
- **Prediction 5 failed.** The capacity spread per farm and refit is 0.003 to 0.054 in log units,
  below the predicted 0.03 to 0.08. Arm C was predicted to lower T by 2% to 5%, and raises T by
  1.5%.
- **Prediction 6 failed.** Two arms (A and C) meet the believability bar where none was predicted
  to, and the verdict is `not supported` where `partly supported` was predicted.
- **Prediction 7 held.** The stored forecast on held-constant weather (C30) has a believability
  share of 5.7% against 6.7% on PM30, a difference of 1.0 points against the predicted limit of 5.

### Each arm's absolute scores

**The three arms and R0 score within 0.01 points of T of each other, and all four beat
climatology.** The table gives each arm on PM30 in points of capacity, with 95% intervals from the
same 14-day blocks. The normalised MAE of the median is on all headline rows. R and R0 are identical
to the printed precision, and R reproduces experiment 745's daylight CRPS of 3.1032 and share above
q99 of 0.0135.

| Arm on PM30 | Daylight CRPS | Normalised MAE of the median | T (forecast-clear) | Share above q99 | Believability share |
|---|---|---|---|---|---|
| R0 (unchanged) | 3.1032 | 11.9118 | 0.4753 [0.4134, 0.5626] | 1.35% [0.99%, 1.77%] | 6.7% [2.5%, 13.2%] |
| A (margin 1.025) | 3.1145 | 11.9462 | 0.4802 [0.4218, 0.5647] | 0.71% [0.54%, 0.93%] | 1.0% [0.3%, 2.3%] |
| B (raised clip) | 3.1031 | 11.9120 | 0.4738 [0.4116, 0.5626] | 1.21% [0.95%, 1.50%] | 5.2% [1.6%, 10.7%] |
| C (capacity distribution) | 3.1030 | 11.9011 | 0.4824 [0.4228, 0.5717] | 1.07% [0.86%, 1.31%] | 2.3% [1.0%, 4.1%] |
| Climatology | 3.5709 | 13.7452 | 0.5670 | 1.78% | not scored |

### The tails

**On clear days the stored q95 and q99 are under-covered, and each rule moves the coverage toward or
past the nominal level while the pinball losses move both ways.** The tables show, for each arm on
PM30, the share of observations at or below each quantile (the coverage, nominally 1%, 5%, 95%, and
99%) and the pinball loss at that quantile. The coverage at q01 counts a half-hour whose observed
power is exactly zero as inside the quantile, so the coverage exceeds 1% in every row, and the share
strictly below q01 is printed beside it. The first table is the forecast-clear day-ahead rows, where
T is read.

| Arm | q01 at or below | q01 strictly below | q05 | q95 | q99 | Pinball q01 | q05 | q95 | q99 |
|---|---|---|---|---|---|---|---|---|---|
| R0 | 3.01% | 2.05% | 4.10% | 93.61% | 98.30% | 0.4120 | 1.6565 | 0.7655 | 0.1851 |
| A | 3.01% | 2.05% | 4.23% | 96.18% | 99.29% | 0.4117 | 1.6485 | 0.7762 | 0.1841 |
| B | 3.01% | 2.05% | 4.10% | 93.88% | 98.61% | 0.4120 | 1.6565 | 0.7649 | 0.1827 |
| C | 3.01% | 3.01% | 4.09% | 94.30% | 98.97% | 0.4120 | 1.6557 | 0.7782 | 0.1866 |
| Climatology | 2.48% | 0.44% | 2.71% | 91.05% | 96.76% | 0.4508 | 2.0049 | 0.9115 | 0.2225 |

The second table is all 434,600 headline daylight rows.

| Arm | q01 at or below | q01 strictly below | q05 | q95 | q99 | Pinball q01 | q05 | q95 | q99 |
|---|---|---|---|---|---|---|---|---|---|
| R0 | 6.53% | 2.49% | 8.50% | 94.49% | 98.65% | 0.2974 | 1.3255 | 1.2221 | 0.2856 |
| A | 6.53% | 2.49% | 8.61% | 96.22% | 99.29% | 0.2974 | 1.3238 | 1.2345 | 0.2876 |
| B | 6.53% | 2.49% | 8.50% | 94.56% | 98.79% | 0.2974 | 1.3255 | 1.2218 | 0.2849 |
| C | 6.53% | 6.53% | 8.50% | 94.71% | 98.93% | 0.2974 | 1.3254 | 1.2296 | 0.2874 |
| Climatology | 5.96% | 1.31% | 8.81% | 95.13% | 98.22% | 0.3440 | 1.4769 | 1.3831 | 0.3168 |

**Arms A and B lower the q99 pinball loss on forecast-clear rows, and arms A and C raise the q95
pinball loss.** The q99 pinball loss on clear rows changes by -0.0010 (arm A), -0.0024 (arm B), and
+0.0015 (arm C), and the q95 pinball loss by +0.0107, -0.0006, and +0.0127. The per-quantile
differences are read from the printed means and have no interval, and they are post hoc: the
pre-registered metric is their mean, T. Arm C's q01 is above zero at all 22,065 half-hours whose
observed power is exactly zero (R0's is above zero at 20.4% of them), which is why arm C's
strictly-below share at q01 rises from 2.5% to 6.5%. This explanation is post hoc. The rise is a tie
effect and not a wider lower tail in the loss: the q01 pinball loss does not change.

### The believability share, per farm, and the clip

**The stored forecast fails the believability bar on its pooled share only, and arm B fails the same
way.** The bar needs a pooled share at or below 5% and no farm above 10% (among farms with at least
10 farm-days). Every farm has 48 to 91 farm-days, so one farm-day moves a farm's share by 1.1 to 2.1
points. The table gives each farm's share of forecast-clear day-ahead farm-days on PM30 on which the
observed peak beat the largest q99 of the day, under the anonymous labels.

| Farm | Farm-days | R0 | A | B | C |
|---|---|---|---|---|---|
| Solar farm A | 89 | 9.0% | 0.0% | 9.0% | 1.1% |
| Solar farm B | 48 | 8.3% | 6.2% | 8.3% | 8.3% |
| Solar farm C | 74 | 9.5% | 0.0% | 4.1% | 2.7% |
| Solar farm D | 88 | 4.5% | 2.3% | 4.5% | 2.3% |
| Solar farm E | 87 | 0.0% | 0.0% | 0.0% | 0.0% |
| Solar farm F | 91 | 9.9% | 0.0% | 6.6% | 2.2% |
| Pooled | 477 | 6.7% | 1.0% | 5.2% | 2.3% |

**The failures concentrate in April, which the pooled share hides (post hoc).** Of the 32 failing
farm-days of the stored forecast, 15 fall in April: 15 of 76 April forecast-clear farm-days (19.7%,
on 8 of the 18 clear April dates, at three farms only), against 17 of 401 farm-days (4.2%) in the
other months. Arm A removes all 15 April failures, arm C leaves 2, and arm B leaves 11. The 32
failures fall on 22 distinct dates, and 8 dates have two or more failing farms, because the six
farms share weather, so the effective count of independent days is smaller than 477 and the April
excess rests on 8 dates. The conclusion that the experiment cannot say the stored forecast is
miscalibrated rests on the pooled 6.7%, and the April concentration is a reason to doubt that the
pooled interval covers every month.

**The clip-binding share is 43% of all forecast-clear farm-days and 69% of the failing ones.** The
clip-binding share is the share of farm-days on which the served q99 at the forecast's peak
half-hour is at least 99.5% of the cap in megawatts. The plan read a share below 20% on the failing
days as meaning the cap is not the main cause, and 69% is above that. The cap binds at the peak
half-hour on 22 of the 32 failing days of PM30. On 27 of the 32, the observed peak beats the largest
q99 of the day by less than 2 points of capacity, and the five larger misses are 1.0% of the 477
farm-days.

**Arm B is nearly a null arm, because its raised clip barely exceeds the capacity figure at five of
the six farms.** Arm B's raised clip is 1.000 to 1.080 times `capacity_before` per farm and refit,
and the observed peaks that beat the cap beat it by up to 1.3% at four farms, by up to 4.8% at one
farm, and never at the sixth. Arm B's cap is 1.000 to 1.008 times `capacity_before` at five of the
six farms and 1.062 to 1.080 at the sixth, so the cap lets the q99 rise by under 1% of
`capacity_before` on those five farms' days and leaves 25 farm-days failing. Its narrow intervals
therefore say little about a larger raised cap.

**The seed average understates how often single seeds hit the cap.** The clip-binding shares are
read on the seed-average forecast, where the q99 can sit below the cap even though individual seeds
are capped (arm B differs from R0 on 7.3% of rows for that reason), so the 43% and 69% are lower
bounds on the binding of single seeds.

| File | Clip-binding share, all farm-days | Clip-binding share, failing farm-days | Failing farm-days | Believability share |
|---|---|---|---|---|
| PM30 (R) | 43.2% | 68.8% | 32 | 6.7% |
| C30 (R) | 46.5% | 81.5% | 27 | 5.7% |
| IX (R) | 46.3% | 74.2% | 31 | 6.5% |
| 666 (R) | 46.8% | 88.5% | 26 | 5.5% |
| 666cal (R) | 28.5% | 54.3% | 35 | 7.3% |
| PMw10 (R) | 45.3% | 75.9% | 29 | 6.1% |

### The effect of the weather interpolation (K4, outside the family)

**The experiment does not show that the weather interpolation explains the shortfall, and it does
not rule out a part of it.** K4 is R on PM30 minus R on C30, at the same 99.444% level and outside
the family. T differs by +0.0010 [-0.0101, +0.0172] points of capacity, and the believability share
by +1.0 points [-0.4, +3.5], an interval whose upper end is about half of the stored forecast's
6.7%. The normalised MAE of the median on the forecast-clear rows is 0.2117 points of capacity lower
on PM30, while T is slightly higher, the same disagreement of directions as arm C shows. Each arm's
effect on PM30 against its effect on C30 differs by at most 0.006 points of T (arm A -0.0056
[-0.0145, -0.00001], arm B -0.0007 [-0.0011, -0.0002], arm C -0.0010 [-0.0046, +0.0005]) and by at
most 0.0011 points of CRPS. The difference for arm B excludes zero, and the difference for arm A
touches it, so the page does not claim that a capacity rule acts the same way on both
interpolations. PMw10, production's interpolation with the window-mean daylight rule, has a
believability share of 6.1%, which is 0.6 points below PM30's. That difference has no interval and
therefore does not show whether the daylight rule explains part of the shortfall.

### The descriptive files and grids

**The other stored files give the same picture as PM30.** Each row is one stored file, and each
entry is the arm minus R0 in T (and, where the interval matters, its 99.444% interval), outside the
family. On C30 and file 666, arm C's T interval lies wholly above zero, so arm C is worse on both
files by 0.0081 and 0.0087 points. File 666 is the file the maintainer's plotted median values
match, together with its calibrated copy (666cal), and neither file's results differ from PM30's in
direction.

| File | Seeds | Arm A T | Arm B T | Arm C T | R believability | R T |
|---|---|---|---|---|---|---|
| PM30 | 30 | +0.0049 [-0.0204, +0.0221] | -0.0015 [-0.0077, +0.0017] | +0.0071 [-0.0026, +0.0135] | 6.7% | 0.4753 |
| C30 | 30 | +0.0105 [-0.0080, +0.0239] | -0.0008 [-0.0067, +0.0026] | +0.0081 [+0.0008, +0.0135] | 5.7% | 0.4743 |
| IX | 3 | +0.0069 [-0.0176, +0.0234] | -0.0006 [-0.0068, +0.0032] | +0.0071 [-0.0017, +0.0132] | 6.5% | 0.4821 |
| 666 | 3 | +0.0088 [-0.0081, +0.0212] | -0.0010 [-0.0062, +0.0018] | +0.0087 [+0.0030, +0.0131] | 5.5% | 0.4769 |
| 666cal | 3 | +0.0098 [-0.0047, +0.0204] | not run | not run | 7.3% | 0.4711 |

**The descriptive grids show T rising with every step of headroom while the believability share
falls and levels off.** Arm A at fixed margins on PM30 (30 seeds, absolute values against R0's T of
0.4753, CRPS of 3.1032, and believability share of 6.7%) gives T of 0.4769, 0.5050, and 0.5731, CRPS
of 3.1108, 3.1430, and 3.2394, and believability shares of 1.5%, 0.4%, and 0.2% at margins of 1.02,
1.05, and 1.10. Arm C at fixed spreads on PM30, on 10 of the 30 seeds and against R0 served from the
same 10 seeds (a believability share of 6.3%), changes T by -0.0022 [-0.0125, +0.0049], +0.0167
[-0.0044, +0.0316], and +0.0882 [+0.0186, +0.1238], CRPS by -0.0004 [-0.0016, +0.0008], +0.0015
[-0.0031, +0.0072], and +0.0148 [-0.0004, +0.0328], and gives believability shares of 1.9%, 1.5%,
and 0.2% at spreads of 0.02, 0.05, and 0.10. The sigma grid uses 10 seeds, so its rows carry more
retraining noise than the headline rows.

### What the result rules out and what it narrows the search to

**The result rules out two readings of the shortfall and weakens a third.** First, arm B's T cannot
have fallen by the 3% to 8% that the plan predicted, because the lower end of its interval is -1.6%
of R0's T, and arm C's T cannot have fallen by the 5% of its threshold, because the lower end of its
interval is -0.5%. Arm A's T may have fallen by up to 4.3%, but arm A fails the harm guard. Second,
the shortfall is not a large miss: the observed peak beats the largest q99 by less than 2 points of
capacity on 27 of the 32 failing days, and the largest observed ratio of a clear-day peak to
`capacity_before` is 1.048. The weather interpolation (K4) is the weakened reading: its interval
allows about half of the 6.7%.

**The result narrows the search to the shape of the clear-day tail and to the size of the shortfall
itself.** The stored forecast's q99 sits at its cap on 22 of the 32 failing days, so the tail is cut
off there, but the misses are small. A rule applied to every row (a margin, or a spread) raised the
point estimate of T for arms A and C, with intervals that include zero, so the data do not show
whether such a rule makes the forecast worse on the rows where the forecast was right. The q95
pinball loss on clear days rose under arms A and C (no interval), so a fix that lifts q99 on clear
days should be checked against q95 too. Arm B left q95 alone, but arm B is nearly a null arm. The
believability share's interval includes 5%, so the experiment cannot tell a forecast that is wrong
on clear days from one that is calibrated with correlated errors at the plateau. The April
concentration of the failures (post hoc) is a further reason to read the share by month.

### What the next experiment should answer

**The next experiment should answer how large the believability share of a calibrated forecast is at
these farms.** The answer needs a calibrated reference, such as a simulation that draws observed
power from the stored forecast's quantiles with the half-hour-to-half-hour correlation of the
forecast's errors, scored with the same believability rule on the same 477 farm-days. If the
reference's share is close to the stored forecast's 6.7%, the shortfall is the expected result of a
calibrated forecast read by the eye. If the reference's share is well below 6.7%, the next question
is whether a correction fitted on earlier months and applied only on forecast-clear days lowers the
q99 pinball loss without changing the other rows. The slice holds 477 farm-days in 18 blocks, so a
follow-up experiment would need more clear days to resolve the 6.7% from 5%.

## Checks

**Of the seven audit triggers, triggers 1 to 5 fired, and triggers 6 and 7 do not apply as
written.** The audit triggers are the seven conditions in the `ml-experiment` skill that send a
result to an independent audit. An independent audit then re-derived the headline numbers, and each
trigger below is explained by its findings. The audit file is private and is not linked.

- **Trigger 1 (a control fails) fired, and the audit explains it.** The first run of the
  predict-only identity check (R-po against the stored per-seed tables) failed at a largest gap of
  1.05e-3 of `capacity_before`, because the code had not yet applied the plan's rescale of file
  666's stored tables by the capacity ratio. The gap equals the capacity ratio of 1.0011 for one
  farm in file 666 alone, and the ratio is 1.0 for every other farm and refit. A second attempt
  stopped at the guard that refuses to overwrite stored files from other code. The third run passed,
  with a largest gap of 5.1e-5, a mean gap of 3.0e-8, and 198 tables checked, against a tolerance of
  1e-4. R equals R0 on PM30 to within 4e-6 points of CRPS, and R reproduces experiment 745's
  daylight CRPS of 3.1032 and 3.1141 and shares above q99 of 0.0135 and 0.0133 for PM30 and C30, to
  4 decimal places. Every known-answer check passed (arms A, B, and C at their null settings equal
  R-po, the quadrature matches a Monte Carlo within 0.0016, and a power record multiplied by 1,000
  from the refit onwards changes no parameter).
- **Trigger 2 (a result contradicts its own prediction) fired.** Five of the seven predictions
  failed (see "The pre-registered predictions"). The plan's own account of the first failure is that
  experiment 659's 10.6% to 12.7% excess came from days picked by observed power. The observed-clear
  slice (days chosen by the Copernicus Atmosphere Monitoring Service (CAMS) clear-sky index, a slice
  that is not part of the verdict) supports the account in direction: the stored forecast's share
  above q99 on that slice is 2.46% against 1.35% on all headline rows, and arm A lowers the share to
  1.17%, the CRPS from 3.1087 to 3.0439, and T from 0.5320 to 0.5137 there. The slice is chosen by
  the outcome, so the observed-clear numbers favour any forecast that is raised, and no interval was
  computed. The believability share was not computed on the slice, so the account is only partly
  tested. The audit found the stored share of 6.7% inside the range that a calibrated forecast with
  correlated errors would show, with a block bootstrap interval of 2.5% to 13.0%.
- **Trigger 3 (the quantile-score contrast and the median-error contrast point in different
  directions) fired, and the audit explains it as mechanical.** The table in "The pre-registered
  contrasts" gives the median-error change beside every contrast. For arm C, T rises by 0.0071 while
  the median error falls by 0.0278 (and the CRPS falls by 0.00017 while the median error falls by
  0.0107, which agree). For arm B, T and CRPS fall by 0.0015 and 0.00006 while the median error
  rises by 0.0006 and 0.0002. K4 shows the same disagreement as arm C: PM30's T is higher by 0.0010
  while its median error is 0.2117 points lower. The explanation for arm C is post hoc. On
  forecast-clear rows the stored median sits 0.87 points of capacity above the observation, and arm
  C lowers the median by 0.39 points on rows whose median is at least 0.8 of capacity, because
  smearing the cap's atom (the probability mass that the clamp piles up exactly at the cap) puts
  about half of it below 1.0, so the median error falls. Arm C's rise in the q95 pinball loss
  (+0.0127) is a second-order effect: the first-order term is +0.0001 and the remainder is +0.0126.
  The rise comes from the 19% of clear rows (2,297 rows) whose stored median is at least 0.8 of
  capacity, where arm C raises q95 by 1.47 points and moves the q95 coverage from 93.8% to 96.6%,
  which overshoots the nominal 95%. That group supplies +0.0088 of the +0.0127, while the pooled
  coverage moves only from 93.6% to 94.3%.
- **Trigger 4 (leaving one farm out flips a contrast) fired, and the audit explains it as noise.**
  The point estimates, read without an interval, change sign in three places (post hoc): arm A's T
  on PM30 is -0.0015 without Solar farm E (against +0.0049 with all farms), arm B's CRPS is +0.00006
  and +0.00005 without Solar farm F or Solar farm A (against -0.00006), and arm C's CRPS is +0.0004
  without Solar farm D (against -0.0002). The audit computed a 99.444% interval for each of the 36
  cases (3 arms, 2 metrics, 6 farms left out), and none excludes zero, so no flip is a significant
  change. Arm C's T stays above zero without any farm, arm A's CRPS stays above zero, and the
  verdict is unchanged under every leave-one-out.
- **Trigger 5 (a nested arm beats the arm that contains the nested arm, or a control moves the score
  by more than the half-width of the control's own interval) fired in its first reading and did not
  fire in its second, and the audit explains the first.** The unchanged forecast R0 is the null case
  of arms A (m = 1) and C (sigma = 0), and R0 has a lower T and CRPS than arm A on PM30, and a lower
  T than arm C. The null settings reproduce R0 exactly (the known-answer check), and an added
  parameter can make a forecast worse, as the mechanisms under trigger 3 show. In the second
  reading, R and R0 are identical to 6 decimal places on PM30, C30, and IX, and on file 666 (where R
  is the stored table and R0 is rebuilt with a rescaling) R minus R0 is +0.0002 [-0.0001, +0.0006]
  in T and +0.00007 [-0.0001, +0.0003] in CRPS, inside half-widths of 0.0003 and 0.0002.
- **Trigger 6 (an interval more than twice or less than half as wide as a sister experiment's) does
  not apply as written.** The pages read for this experiment hold no interval for T or the
  believability share from a sister experiment on the same rows. Experiment 745's interval for PM30
  minus C30 in CRPS (half-width 0.014, one-sided 95%, with seed draws) is a different contrast from
  K4, which is on T and the believability share.
- **Trigger 7 (a later experiment's design depends on this result's headline) does not apply as
  written.** The verdict stops part 2, so no later design depends on this result, and the experiment
  reports no replication.
- **An independent audit re-derived the headline contrasts and found the same numbers and no bug.**
  The auditor recomputed every contrast of PM30 from the stored served tables with its own pinball,
  coverage, peak, bootstrap, and leave-one-farm-out code, and every figure matched this page to the
  third decimal. The served forecasts R0, B, and C equal the per-row mean of the 30 seeds, and arm
  A's forecast is exactly 1.025 times R0's in every row and quantile. The stored B q99 reaches 1.080
  of `capacity_before` and the C q99 reaches 1.127, so nothing re-clamps at 1.0, and a Monte Carlo
  of the mixture matches the stored quantiles to 0.004. The clear slice recomputed with no mismatch
  (529 forecast-clear farm-days, of which 477 are eligible), the parameters read power from before
  each refit only, and the truth, the join keys, and the origin time are aligned. The audit found no
  unit error, misalignment, or leakage, and added two findings that this page now states: the April
  concentration of the believability failures, and that arm B is nearly a null arm at five of six
  farms.

**A stored capacity can differ from a recomputed one when the cleaned power record is rewritten.**
The stored tables of file 666 were built before the record was rewritten, so for one farm the
capacity recomputed from the current record is 0.04% to 0.11% above the stored one at refits 1 to 3
(ratios 1.0011, 1.0004, and 1.0008), and the five other farms agree to better than 1e-9. The
identity check rescales each stored 666 table by its ratio, as the plan states, and every arm is
paired with R0, so the arm contrasts and the headline files PM30 and C30 are unaffected.

**The median forecast minus the mean forecast, per farm, is about +0.8 points of capacity for every
arm (post hoc).** The forecast stores quantiles only, so the mean is approximated by the trapezoid
integral of the quantile function over the 11 levels, rescaled to the span from q01 to q99, which
ignores the tails beyond q01 and q99. On PM30 the median minus the approximate mean, in points of
capacity, is +0.827 pooled for R0 (+0.72 to +0.95 by farm), +0.847 for arm A, +0.823 for arm B, and
+0.769 for arm C. Arm C lowers the gap at Solar farm A by 0.13 and at Solar farm D by 0.19, the two
farms with the largest fitted spreads, and leaves the other farms within 0.01. The gap changes by at
most 0.02 for arms A and B. Arm A's gap is +0.847 pooled and arm B's is +0.823, so arm A's median
rise of 0.77 points (post hoc) moves the median and the approximate mean together.

**The believability share, the clip-binding share, and the other slices are printed in the private
score report.** The report also holds the lead-band, calendar-month, and per-farm slices, the
observed-clear slice, and the forecast-cloudy slice. On the forecast-cloudy slice (21,717 rows), arm
A raises the CRPS by 0.0204 (1.4840 to 1.5044) and arms B and C change the CRPS by less than 0.0001,
so the harm of the margin falls on rows where the forecast expected cloud. The read-only checks
quoted on this page are printed in
`data/ml-experiments/00775-solar-effective-capacity-part-1/scores/writeup_checks.txt`.

**The experiment's own look-ahead tests passed.** The known-answer check multiplied the power from
the refit date onwards by 1,000 and no margin, clip, spread, or capacity parameter changed, and the
parameter table asserts that the latest power read lies before each refit. The origin-time assertion
on the ensemble weather of the K_ens inputs, which `e00775_rows.py` runs row by row, passed on the
inputs that script reads.

## Method

- **Architecture:** each stored forecast is experiment 666's solar network PLP, described in
  [experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), which
  this experiment does not retrain. The network has 18 inputs (the member mean and standard
  deviation of shortwave, air temperature, 10 m wind speed, the physics-lite power, and the Faiman
  cell temperature; the ensemble means of relative humidity, longwave, precipitation, and surface
  pressure; the sun's elevation and the sine and cosine of its azimuth; and the lead from the 00 UTC
  run), two hidden layers of 64 GELU units, and a 3-component Gaussian mixture over the farm's power
  as a fraction of `capacity_before`, with 11 quantiles read by 40 bisection steps, clamped at 1.0,
  and sorted. Every weather value comes from the 00 UTC ENS run of the origin's day.
- **Architecture, the arms:** arm A multiplies every quantile of every per-seed table by a margin
  per refit, found as the smallest value on a grid from 1.000 to 1.300 in steps of 0.005 at which
  the share of held-out daylight half-hours above the margin times the earlier 99.9th percentile is
  at most 0.05%; the margin is 1.025 at all three refits. Arm B recomputes the quantiles from the
  mixture with a cap equal to the largest earlier daily third-highest half-hour of power over
  `capacity_before`, and at least 1.0, which is 1.000 to 1.080 per farm and refit. Arm C treats the
  capacity as `capacity_before` times a log-normal factor with a per-farm spread (0.003 to 0.054,
  the sample standard deviation of the log of the farm's 99.9th percentile over non-overlapping
  365-day blocks; one farm took the median spread of the others), integrates the factor out with the
  cap's atom handled exactly and 21 Gauss-Hermite nodes for the continuous part, and finds each
  quantile by 40 bisection steps.
- **Architecture, descriptive grids:** the descriptive grids use arm A at margins of 1.02, 1.05, and
  1.10 on PM30, and arm C at spreads of 0.02, 0.05, and 0.10 on PM30's seeds 100 to 109.
- **Architecture, look-ahead:** every parameter reads cleaned power from before the refit date only,
  and every origin a refit serves is at or after that date.
- **Training regime:** no network is fitted. The stored networks are the 30 seeds (100 to 129) of
  experiment 745's PM30 and C30, the 3 seeds of experiment 742's arm IX, and the 3 seeds of
  experiment 666, all with experiment 666's recipe and each file's own inputs, at refits on
  2025-11-01, 2026-02-01, and 2026-05-01, trained on the six metered solar farms pooled with ENS
  runs from 2024-04-01, with the last 61 days before each refit as the early-stopping window, AdamW
  at a learning rate of 0.002, a batch of 2,048, a weight decay of 0.0001, and 20 epochs. No
  synthetic data, no pre-training, and no GPU were used; the predict-only phases ran on the CPU.
- **Training regime, compute:** the predict-only phases ran 594 jobs on 5 single-thread workers. Of
  the 594 jobs, 396 are R-po jobs (198 in the first run, which failed the identity check, and 198 in
  the rerun, whose tables the page uses) and 198 are arm jobs. The arm phase took 11,862 seconds of
  wall time and the rerun's R-po phase took 409 seconds. The 594 job times sum to 17.1
  CPU-core-hours, of which both R-po runs are 0.96 (the run log's total, with the other phases, was
  17.74, below the 20-hour stop line), and the largest process used 4.7 GB inside a 14 GB cap. The
  descriptive sigma grid ran on 10 of the 30 PM30 seeds (100 to 109), because the full grid would
  have taken more than twice the stop line. The wall time from the parameter phase to the charts was
  3 hours 47 minutes.
- **Measurement:** the rows are the 434,600 daylight half-hours (sun above the horizon at the
  half-hour's midpoint) of the six metered solar farms with valid times from 2025-11-01 to before
  2026-07-01, at leads of 0 to 14 days, which experiment 745 scored. Power is divided by the stored
  effective capacity (`series_capacity.parquet`), and the truth is cleaned observed power read
  through `studies.power.scan_power`. T and the believability share are read at day-ahead leads (12
  to 36 hours) on forecast-clear farm-days (clear-sky index at least 0.75 from the ensemble-mean
  shortwave, with at least 90% of the day's daylight half-hours observed); 529 of 1,437 farm-days
  are forecast-clear at the threshold, and 477 have enough observations. The CRPS uses 11 levels.
- **Measurement, identity check:** before any arm is scored, R-po (the stored networks rerun on the
  CPU) must equal the stored per-seed quantiles to within 1e-4 of `capacity_before` at every row and
  level. Experiment 666's stored tables are rescaled by each farm's and refit's ratio of the
  capacity recomputed from the cleaned record to the stored capacity before that comparison, as
  "Checks" describes, and only file 666 needs the rescale.
- **Measurement, intervals and rule:** each contrast pairs an arm with R0 on the run and the valid
  time and resamples 14-day blocks of origins (18 blocks) 40,000 times at 99.444%, which is the
  Bonferroni level for the nine deciding intervals; absolute rows use 95%. The verdict, the gain
  thresholds, the harm guard, and the believability bar are the plan's, quoted in "The plan" below,
  and no threshold or slice changed after the data look. Climatology is the month-by-half-hour
  baseline of experiment 745's scorer. The audit checks are in "Checks".
- **Measurement, anonymisation:** the farm labels A to F were drawn once with
  `secrets.SystemRandom().shuffle` and are stored only in the private data folder. The charts carry
  no date, name, identifier, or size, and give power as a fraction of the stored effective capacity.

## The plan

**The sections below are the plan, as committed before any number of the experiment existed, apart
from heading levels.** The front matter's hypothesis, prediction, and decision rule are unchanged.
The results above are the report of the plan's run, and no section below describes a result.

**We ask whether the solar forecasts' 99% quantile falls short of clear-day output because the
forecast is capped at a capacity figure the farms exceed, and whether giving the forecast more room
fixes the shortfall without making the forecast worse.** A user of the one-year solar backtest saw a
farm's observed peak on a clear day about 13% above the top of the 99% band. Every solar forecast in
the backtest is a small neural network's forecast of the farm's output as a fraction of a capacity
figure, capped at 1.0 of that figure and multiplied back into megawatts. The experiment changes only
the capacity figure and the cap, after the fact, on stored forecasts, and fits no neural network.
The experiment tests three ways to add room: multiply the capacity by a margin, raise the cap to the
largest output the farm reached before, and treat the capacity as uncertain. Experts read these
forecasts by eye, so the experiment scores how believable the forecast looks on clear days as well
as its accuracy.

**This experiment is part 1 of a series whose slugs share the words `solar-effective-capacity`.**
Part 2, which would refit the network with a capacity rule inside training, runs only if part 1
shows that the capacity scale is a real lever.

### Why the question is open

**The capacity rule that the backtest uses was chosen on pooled tail shares, and the clear-day tail
was never fixed.** The pages below establish the facts the plan rests on:

- [Experiment 453](../00453-effective-capacity-upper-bound-data-look/result.md) rejected each farm's
  maximum as a capacity, because one farm's maximum is a two-half-hour spike at 1.49 of its
  capacity, and recommended the 99.9th percentile of earlier power. That percentile cut the pooled
  share of observations above q99 from 3.42% to 1.48%, against a nominal 1% and a project limit of
  1.5%.
- [Experiment 505](../00505-rolling-p99-9-effective-capacity-for-wind-and-solar/result.md) found
  that the 730-day window, the window the final networks use, gives a pooled solar share above q99
  of 1.449%, with one farm at 1.506%.
- [Experiment 659](../00659-simple-shared-network-with-fixed-physics-lite-power-wind-and-solar/result.md)
  found that on 27 very sunny farm-days, 10.6% to 12.7% of observations exceed q99 in every simple
  solar arm. The sunny days were picked by observed power, so part of that excess is expected even
  from a calibrated forecast, as "Metrics" explains.
- [Experiment 666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md) caps
  every quantile at 1.0 of the 730-day 99.9th percentile, which is 1.02 to 1.12 times the stored
  effective capacity, and observed solar output exceeds the stored capacity on 5% to 9% of April
  daylight half-hours.
- [Experiment 451](../00451-farm-a-upper-tail-exceedances-and-capacity-state/result.md) raised the
  cap from 1.0 to the largest earlier output over capacity at a wind farm, which cut that farm's
  share above q99 from 1.76% to 1.17%. No experiment we found has tried the raised cap on solar.
- [Experiment 618](../00618-solar-effective-capacity-sunny-rows-and-known-answer-test/result.md)
  found clear-day output levels that differ between years by 11% to 14% at two farms, and
  [experiment 26](../00026-capacity-features-solar-wind/result.md) and the [effective-capacity
  study](../../studies/forecasts/effective-capacity.md) found that a capacity feature or a daily
  capacity estimate did not lower the forecast error detectably. No experiment we found has tested a
  distribution over the capacity.

**The shortfall may come only partly from the cap.** The Gaussian mixture of the solar neural
network can put mass above 1.0, because the training target is not capped, so a q99 that sits below
the cap on a clear day points to a tail that is too narrow, whatever the capacity. The clip-binding
diagnostic below separates the two causes before any arm is judged.

**A rescale of the stored quantiles cannot widen the tail relative to the median, so arms B and C
rerun the stored neural networks.** Arm A multiplies q50 and q99 by the same margin, so the ratio of
q99 to q50 is unchanged and the median rises with the tail. A cap raised on the stored quantiles
changes nothing, because every stored quantile already sits at or below 1.0 and the mass the cap
removed is lost. Arm B therefore recomputes the quantiles from the mixture with a higher cap, and
arm C recomputes them from a wider distribution, and both need the saved state files of every seed.
The state files exist for PM30, C30, IX, and 666 in the table below: 120 for each 30-seed file and
12 for each 3-seed file, over 4 refits. The calibrated copy has no state files of its own, because a
post-processing step built the calibrated copy from experiment 666's file.

### The stored forecasts and the rows

**Every arm is applied to four stored solar backtest files, which differ in how the weather input
was spread over half-hours and in how many neural-network seeds were averaged, and R and arm A are
also applied to a fifth file, a calibrated copy of experiment 666's file.** All five forecast the
six metered solar farms from the 00 UTC run of the ECMWF ensemble (ENS) on the origin's day, with
the origin at 12:00 UTC, quarterly refits on 2025-11-01, 2026-02-01, and 2026-05-01, and the
physics-lite power neural network (arm PLP) of experiment 666.

| File | Source | Weather spread over half-hours | Seeds | Role |
|---|---|---|---|---|
| PM30 | [Experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) | Production's interpolation | 30 | Headline |
| C30 | Experiment 745 | Held constant inside each 3-hour window | 30 | Interpolation contrast and replicate |
| IX | [Experiment 742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) | All five inputs interpolated | 3 | Descriptive |
| 666 | Experiment 666's `solar.parquet` | Held constant | 3 | Descriptive; a candidate for the file the user read |
| 666cal | The shared backtest folder's `solar_calibrated.parquet` | Held constant | 3 | Descriptive, R and arm A only; the other candidate |

**Experiment 666's file and its calibrated copy are two candidates for the file the user read, and
the headline stays on the experiment 745 files.** The calibrated copy scales each quantile's
distance from q50 by a factor per farm, origin month, and lead band, fitted on the 90 days before
the origin month, so its q50 is the same as experiment 666's and its q99 differs. The believability
share, the clip-binding share, and T of both files print beside PM30's, outside the family. The
identity of the file the user read was settled outside this experiment, by comparing plotted q50
values with the stored files (see "Controls, smoke test, and compute"). The code
`e00775_file_identity.py` stays in the folder for a run in which the private query file exists.

**PM30 carries the headline because production already interpolates the weather this way, and
because 30 seeds average away most of the retraining noise.** [Experiment
742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) found that a refit of this
network moves its three-seed mean CRPS by about 0.04 points of capacity per refit period, so a
refit-based test of a capacity rule would drown in that noise. A post-hoc change to a stored
forecast has no retraining noise: the arm and the control share every neural-network weight, and the
paired interval measures only the change the arm makes.

**The headline rows are experiment 745's: 434,600 daylight half-hours at the six farms with valid
time from 2025-11-01 to before 2026-07-01.** A half-hour is daylight when the sun is above the
horizon at its midpoint. Refit 4 (origins from August 2026) and every valid time from 2026-07-01 are
left out of every number, as the skill's rule for valid times on or after 2026-07-01 requires; no
confirmatory block is scored in part 1. The scores divide megawatts by the stored effective capacity
(`series_capacity.parquet`, each farm's 99th percentile over its whole cleaned record). That divisor
looks ahead into the test months, but the divisor only scales every arm's score by the same per-farm
constant and never enters a forecast, as on the pages of experiments 742 and 745.

### The arms

**Each arm changes the capacity scale or the cap of every per-seed forecast, then rebuilds the
served forecast with the export code of the file's own experiment** (the mean of the seeds'
quantiles level by level, sorted within the row, then the night clamp). For the 666 file the night
clamp is experiment 668's (`e00668_clamp_fixes.py`), which the shared backtest folder's
`solar.parquet` carries; for PM30, C30, and IX it is the clamp inside the export code of experiments
745 and 742. The neural network's output is a three-component Gaussian mixture over the farm's
output as a fraction of `capacity_before`, the 99.9th percentile of all the farm's non-null cleaned
half-hours over the 730 days before the refit (`e00666_common.capacity_before`). Effective capacity
is a percentile of the farm's past power, not a physical limit, so every arm may put a quantile
above 1.0 of `capacity_before`. Every parameter below is computed per farm f and refit r from
cleaned power (`studies.power.scan_power`) with time before r only, and "day" means a UTC calendar
day.

- **R (control).** The stored served forecast, unchanged. R must reproduce experiment 745's printed
  daylight CRPS of 3.1032 (PM30) and 3.1141 (C30), and its shares above q99 of 0.0135 and 0.0133, on
  the headline rows.
- **R-po (predict-only control) and R0.** The stored state files of every seed, run in prediction
  only on the stored inputs through `e00666_network.predict_quantiles` with the cap at 1.0. R-po
  must equal the stored per-seed quantile tables to within 1e-4 of `capacity_before` at every row
  and level; the maximum and the mean absolute difference are printed. The tolerance allows for the
  stored tables having been computed on the GPU in float32, and the predict-only run uses the device
  the arms use. **For file 666 only, the stored table is first rescaled by its farm's capacity
  ratio, which is R-po's `new_mw` over the stored table's own `new_mw` column, and the 1e-4
  tolerance then applies unchanged.** The stored 666 forecasts were built on 9 November, before the
  cleaned power record was rewritten, so the capacity that the current record gives for one farm is
  0.04% to 0.11% above the stored capacity (ratios 1.0004 to 1.0011 over refits 1 to 3). The
  difference rescales every stored quantile of that farm by one factor. The same rescaling applies
  to every farm of file 666, with no farm special-cased. A ratio outside [0.995, 1.005] for any
  table fails the control, and the ratios go to `controls.json`, keyed by file 666's one-letter farm
  label and the refit number. This decision was made before any arm result existed. The files PM30,
  C30, and IX agree with the recomputed capacity and are compared without rescaling. R0 is the
  served forecast built from R-po's per-seed tables by the export code, and it is the paired
  reference of every arm, so that an arm at its null setting equals R0 exactly. Arms B and C reuse
  the R-po code path, so R-po proves that path before either arm is read.
- **A (headroom margin).** Every quantile of every per-seed table times m_r, which is the same as
  setting the capacity to m_r times `capacity_before` with the cap at 1.0. Arm A is applied to the
  R-po tables, and to the served file directly for 666cal. The margin comes from a held-out earlier
  year of power, never from a forecast or a test month. For each farm with cleaned power from r
  minus 1,095 days, cap'_f is the 99.9th percentile of all non-null half-hours over [r - 1,095 d,
  r - 365 d), and e_f(m) is the share of the daylight half-hours in the held-out year [r - 365 d, r)
  whose power exceeds m times cap'_f. m_r is the smallest value on the grid 1.000, 1.005, ..., 1.300
  at which the mean of e_f(m) over those farms, weighted by each farm's count of daylight
  half-hours, is at most 0.05%; if no grid value qualifies, m_r is 1.300 and the report says so. One
  margin per refit serves all six farms, because a single held-out year per farm is too noisy to set
  a margin farm by farm; the per-farm values are printed beside it. A farm without 1,095 days of
  history before r takes the pooled margin and contributes nothing to it; five of the six farms have
  that history at every refit.
- **B (raised clip).** Predict-only through `e00666_network.mixture_quantiles` with `ceiling` set to
  c_f,r instead of 1.0. For each day in [r - 730 d, r) with at least 3 non-null cleaned half-hours,
  take the day's third-highest half-hour of power; c_f,r is the largest of those values divided by
  `capacity_before`, and at least 1.0. The third-highest half-hour drops a spike of one or two
  half-hours, such as the two-half-hour spike at 1.49 of capacity that experiment 453 found, while
  keeping a genuine clear-day plateau. The capacity scale is unchanged, so arm B moves only the
  quantiles that the cap had cut, and the bisection bracket of `mixture_quantiles` (2.0 either side
  of the mixture's centre) holds every cap arm B can set.
- **C (capacity distribution).** Predict-only with the capacity treated as `capacity_before` times
  S, where log S is normal with mean 0 and standard deviation sigma_f,r. Let M be the CDF of the
  neural network's mixture in fractions of `capacity_before`, and F the CDF of the mixture as
  `mixture_quantiles` clamps it: 0 below 0, M from 0 to 1, and 1 at and above 1, so F has an atom of
  mass 1 - M(1) at 1. The predictive CDF of each seed is G(y) = E[F(y / S)], which for y above 0 is
  G(y) = (1 - M(1)) Phi(ln(y) / sigma_f,r) + sum over j of w_j M(min(y / s_j, 1)), where Phi is the
  standard normal CDF, s_j = exp(sqrt(2) sigma_f,r x_j), and w_j = h_j / sqrt(pi) from the 21 nodes
  x_j and weights h_j of Gauss-Hermite quadrature (`numpy.polynomial.hermite.hermgauss(21)`). The
  first term integrates the atom at the cap exactly; the nodes integrate only the continuous part.
  Putting the atom through the nodes instead spreads its mass over 21 separate steps, and missed a
  Monte Carlo of a mixture with 5% of its mass above 1.0 by 0.007 in fraction units at 21 and at 41
  nodes, against 0.0014 or less for the exact atom. Each of the 11 quantiles is found by 40 steps of
  bisection on G over [0, max_j s_j], then the 11 are sorted, as `predict_quantiles` sorts them.
  sigma_f,r is the sample standard deviation (one degree of freedom removed) of the log of the
  99.9th percentile of all non-null half-hours in each non-overlapping 365-day block [r - 365 d, r),
  [r - 730 d, r - 365 d), and so on back to the start of the cleaned record, counting only blocks
  with at least 80% of their daylight half-hours present. A farm with fewer than 3 such blocks takes
  the median sigma of the other farms at that refit. The spread measures how far the farm's
  top-percentile output moved from year to year, which is what an uncertain capacity means here.
- **Descriptive grids, outside every decision.** Arm A at m in {1.02, 1.05, 1.10} on PM30 and C30
  costs no neural-network run, so it covers every seed. Arm C at sigma in {0.02, 0.05, 0.10} runs on
  PM30 only, and on only 10 of its 30 seeds: the 10 lowest seed ids, 100 to 109. Each sigma-grid row
  is scored against R0 served from the same 10 seeds (`R0s10`), never against the 30-seed R0, and
  every table and chart labels the row "on 10 of 30 seeds". The grid rows never enter the
  nine-interval family; the code asserts that the family holds exactly the nine deciding intervals.
  The grid shows how T, CRPS, and the believability share respond to the size of the change.

**Arm C widens the lower tail as well as the upper tail**, because a capacity below
`capacity_before` is as likely as one above it in log units. The harm guard's q01 term catches a
lower tail that the widening damages.

### Metrics and slices

**A forecast-clear farm-day is a day the weather forecast itself expected to be clear, so the
calibration of q99 on such days is a fair test.** A slice chosen by observed output, such as
experiment 659's very sunny days, selects the days whose outcome was high, so even a calibrated
forecast has more than 1% of observations above q99 there. A slice chosen by the forecast's own
input does not have that bias. The forecast's clear-sky index K_ens of a farm-day is the sum of the
half-hourly ensemble-mean shortwave (`ghi_mean`) over the day's half-hours with the sun at least 10
degrees above the horizon, divided by the sum of the Haurwitz clear-sky irradiance over the same
half-hours. K_ens is read from experiment 745's arm C inputs for every file, so every file is scored
on the same farm-days; the computation reads the inputs' `ghi_mean` and `elevation_deg` columns and
never their `actual` column. A farm-day is forecast-clear when K_ens is at least 0.75. If fewer than
60 forecast-clear day-ahead farm-days exist in the headline rows, the threshold falls to each farm's
top decile of K_ens by calendar month, a rule that reads no observed power.

**Day-ahead means the valid day after the origin's day: leads from 12 to 36 hours.** The
believability share and T are read at day-ahead leads, because that is the forecast a reader looks
at first and the 12-to-36-hour band that the solar-v1 protocol scores. Every metric is also printed
by lead band (days 1, 2-3, 4-7, and 8-14).

**The metrics:**

- **T, the upper-tail pinball loss:** the mean of the q95 and q99 pinball losses over every daylight
  half-hour of the forecast-clear day-ahead farm-days, in points of the stored effective capacity.
- **The believability share:** the share of forecast-clear day-ahead farm-days on which the observed
  daily peak (the largest cleaned half-hour) exceeds the forecast's largest q99 of that day. A
  farm-day counts only when at least 90% of its daylight half-hours have an observation. The share
  is printed pooled, per farm with its count of farm-days, and with its 95% interval from the same
  14-day blocks.
- **The believability bar:** a pooled share at or below 5%, and no farm with at least 10
  forecast-clear day-ahead farm-days above 10%. A calibrated forecast whose errors at the peak
  half-hours were perfectly correlated would score about 1%, and one whose errors at the six to
  eight half-hours of a clear-day plateau were independent would score at most about 6% to 8%, so a
  pooled 5% is what a calibrated forecast with strongly correlated errors at the plateau would
  reach. The six farms sit in one small area and share their weather, so the pooled share rests on
  far fewer independent days than farm-days, and one farm can fail badly while the pool passes. The
  per-farm limit stops a pooled pass from hiding one farm whose forecast an expert would see as
  wrong day after day. The share whose observed peak exceeds the q99 peak by more than 2 points of
  capacity, a gap a reader sees in a day-ahead chart, is printed beside the share and decides
  nothing.
- **The clip-binding share:** on the same farm-days, the share whose served q99 at the forecast's
  peak half-hour is at least 99.5% of the cap in megawatts, printed separately for the farm-days
  that fail the believability test. A share below 20% on the failing farm-days means the cap is not
  the main cause of the shortfall.
- **Daylight CRPS and the normalised MAE of the median** on all headline rows, as experiment 745
  scores them.
- **Tails:** q01, q05, q95, and q99 coverage and pinball loss, and the shares above q99 and below
  q01, on all headline rows and on the forecast-clear rows.
- **Slices:** all headline rows, forecast-clear, forecast-cloudy (K_ens below 0.4), lead band,
  calendar month, and farm. An observed-clear slice (the CAMS clear-sky index at least 0.8 over the
  day, from the CAMS data that experiments 433 and 618 used; the worker confirms the path) is
  printed for comparison with experiment 659 and decides nothing, because the slice is chosen by the
  outcome's weather.

### Planned contrasts, intervals, and the verdict

**Nine deciding intervals form the Bonferroni family, so every interval is a two-sided 99.444%
interval.** The family holds every interval that can change the verdict: T, daylight CRPS, and the
q01 pinball loss for each of the three arms. K4 decides nothing and is printed at the same level
outside the family. The contrasts are paired on the run and the valid time through
`experiment_store.losses_for_bootstrap`, and read through
`studies.bootstrap.bootstrap_difference_at_level` with 14-day blocks of origins (block =
floor((origin date - 2025-11-01) / 14 days), passed as the month grouping, as experiment 742 does)
and 40,000 resamples, so each tail holds about 111 draws. The headline rows span 18 blocks, and the
T contrasts resample only the blocks that hold a forecast-clear day-ahead farm-day; the report
prints that count, and fewer than 8 such blocks makes the run `inconclusive`. The block-level
believability share of K4 is built with one loss row per farm-day, keyed on the day's first daylight
half-hour.

**Every interval is an interval over the weather, not over the seeds.** Each arm and its reference
are seed-averaged served forecasts that share every neural-network weight, so the frames carry one
constant `seed` value and the resampling draws only 14-day blocks. The arm's effect could differ
from seed to seed; the interval does not cover that spread, and part 2's refits do.

| Contrast | Difference | Metrics |
|---|---|---|
| K1 | Arm A minus R0, on PM30 | T; daylight CRPS; q01 pinball loss |
| K2 | Arm B minus R0, on PM30 | T; daylight CRPS; q01 pinball loss |
| K3 | Arm C minus R0, on PM30 | T; daylight CRPS; q01 pinball loss |
| K4 | R on PM30 minus R on C30 (outside the family) | T; believability share |

**The smallest gain worth porting differs by arm, because the arms differ in what they add to
serving.** Arms A and B each add one number per farm per refit, computed from power the serving path
already stores, so any gain whose interval excludes zero is worth porting. Arm C adds a spread per
farm per refit and a quadrature over the network's mixture at every forecast, so arm C must lower T
by at least 5% of R0's T. The 5% is the smallest change in the clear-day tail that we judge a reader
would see in a day-ahead chart, and the judgement has no measurement behind it.

**The verdict mapping is the ordered list in the front matter's `decision_rule`, written before any
number exists.** The mapping's five outcomes, in brief:

- **`inconclusive`:** a control fails, or fewer than 8 blocks hold a forecast-clear day-ahead
  farm-day, and the run stops before any arm is read.
- **`supported`:** an arm lowers T past its threshold, passes the harm guard, meets the
  believability bar on PM30, and lowers T on C30 as well.
- **`partly supported`:** an arm gains and passes the harm guard, but misses the believability bar
  or the C30 replicate.
- **`small gain`:** no arm reaches `supported` or `partly supported`, and arm C's T interval lies
  wholly below zero, short of its 5% threshold, with the harm guard passed.
- **`not supported`:** every other case.

**The pre-registered numbers are reported first, and every number designed after the first score is
labelled post hoc.** The arms are reported on C30, IX, and 666, and R and arm A on 666cal, at the
same interval level, outside the family. Every contrast prints the normalised MAE of the median
beside it.

### Separating the weather interpolation from the capacity question

**The interpolation and the capacity are separated by applying every arm to forecasts that share the
network recipe and the seeds, and differ only in how the weather was spread over half-hours.** PM30
and C30 are 30-seed served forecasts of experiment 666's recipe with seeds 100 to
129. PM30 trains on production's interpolation and on the half-hours with the sun above the horizon
at their midpoints, and C30 on held-constant weather and experiment 666's window-mean daylight rule,
so K4 measures the interpolation and the daylight rule together, as experiment 745's PM30 minus C30
contrast does. Three readings follow:

- **K4** says how much of the clear-day shortfall the smooth interpolation removes on its own.
- **Each arm's effect on PM30 against its effect on C30** says whether a capacity fix works the same
  way whatever the interpolation. The difference of the two effects is printed with its interval,
  outside the family.
- **The 3-seed files IX and 666** repeat the comparison at the seed count of the backtest the user
  read.

**The limit of the separation:** a held-constant weather input could change the shape of the
network's clear-day peak, not only its level, and no stored file holds a held-constant forecast with
the PM30 daylight rule. Experiment 745's PMw10 file (production's interpolation with the window-mean
daylight rule, 10 seeds) is scored as a descriptive row so that the daylight rule's share can be
read off.

### The look-ahead test

**Every input with a valid time carries only what was known at the forecast origin, and the code
asserts each case before any score is printed.**

- **Weather.** Each forecast reads the 00 UTC ENS run of the origin's own day, available by 09:00
  UTC, three hours before the 12:00 UTC origin. The stored inputs of experiments 666, 742, and 745
  assert the run time; this experiment asserts again, row by row, that the run's initialisation time
  is the origin's day at 00 UTC and is at least 9 hours before the origin, for the arm inputs and
  for K_ens.
- **Capacity parameters.** `capacity_before`, m_r, c_f,r, and sigma_f,r read cleaned power with time
  before the refit date only, and every origin a refit serves is at or after that date. The code
  asserts the latest timestamp each parameter read.
- **Scoring only.** The CAMS clear-sky index and the stored effective capacity enter the scoring and
  never a forecast; the page states both.

### Diagnostics before the arms

**A data look comes first, and plots the raw power before any forecast.** For each farm under an
anonymous label, the worker prints and plots the ratio of each day's observed peak to that refit's
`capacity_before` on forecast-clear days, the parameters m_r, c_f,r, and sigma_f,r per farm and
refit, and the clip-binding share of R on every file. These numbers are printed before any arm's
score is computed, and are labelled interim. The data look reads observed power in the test months,
so every arm parameter, slice, and threshold is fixed by the rules on this page before the data look
runs, and a change after it is post hoc.

### Figures

**The charts follow the repository's `dataviz` skill: colours from `plotting.ocf_theme`, colour
first, width `CONTENT_WIDTH_PX`, keys above the plot, SVG through `svgo`, and every chart
self-contained.** Farm labels "Solar farm A" to "Solar farm F" are drawn once with
`secrets.SystemRandom().shuffle` and stored only in the private data folder; no label derives from a
seed in committed code. Power is a fraction of the stored effective capacity, no axis or caption
carries a calendar date or a generator name, identifier, or size, and `aria=False` is set on every
mark that draws a farm's series.

1. **Raw data:** for each farm, the distribution of observed daily peak over `capacity_before` on
   forecast-clear days, with vertical rules at 1.0, at m_r, and at c_f,r. One panel per farm,
   stacked.
2. **Day-ahead gallery:** six forecast-clear day-ahead farm-days from PM30, chosen before any arm is
   drawn. Rank every forecast-clear day-ahead farm-day by the ratio of its observed peak to R's
   daily peak of q99, and take the days at the 1/12, 3/12, 5/12, 7/12, 9/12, and 11/12 quantiles of
   that ratio. Each panel shows observed power as dots, R's median as a line and q05-to-q95 band as
   a shade, and the q99 of R, A, B, and C as lines in four colours, over hours 4 to 20 UTC labelled
   at 4, 8, 12, 16, and 20, titled "example day 1" to "example day 6". A second gallery repeats the
   same six farm-days on C30.
3. **Upper tail by arm:** a dot chart (the `dot_chart` of experiment 700) of the share above q99,
   the believability share, and T, with rows for each file and lanes for the four arms, intervals as
   lines, and the nominal 1% and the pooled 5% of the believability bar as labelled rules.
4. **Response curves:** T, daylight CRPS, and the believability share against the descriptive grids
   of m (arm A, PM30 and C30) and sigma (arm C, PM30 only, labelled "on 10 of 30 seeds" and drawn
   against R0 on the same 10 seeds), with the pre-registered values marked.
5. **Clip binding:** the distribution of R's q99 over the cap at the peak half-hour of each
   forecast-clear day-ahead farm-day, on PM30 and C30, coloured by whether the farm-day failed the
   believability test.
6. **One forecast's 14-day horizon:** the forecast behind gallery day 3, from R and the best arm,
   against observed power, so the reader sees whether the bands widen with lead.

**No loss plot is drawn, because the experiment fits no network.**

### Controls, smoke test, and compute

**Three known-answer checks run before any real number:** arm A at m = 1, arm B at a cap of 1.0, and
arm C at sigma = 0 each reproduce R-po exactly; arm C's quadrature matches a Monte Carlo of 10^6
draws of S at every level, within 0.001 in fraction units on a synthetic three-component mixture
with no mass above 1.0, and within 0.005 on a synthetic mixture with 5% of its mass above 1.0, at
sigma 0.03, 0.08, and 0.10; a stored table scaled by 1.001 passes the identity tolerance after the
file 666 rescaling and fails without it, and one scaled by 1.02 fails on its capacity ratio; and a
synthetic farm whose true capacity is 1.1 times `capacity_before` shows arm B's cap and arm A's
margin moving the right way. If a quadrature check fails, the node count rises to 41 and the compute
estimate is redone before the full run.

**The smoke test runs every arm on the real files and the real device (CPU) before the full run.**
The smoke test uses two PM30 seeds of refit 1 and one farm, writes to `.claude/scratch/`, and reads
no observed power from a test month: the R-po identity check compares predicted quantiles only, and
the scorer is exercised on origins before 2025-11-01 that the refit-1 neural networks trained on,
which checks the code path and decides nothing. The smoke test could not run the file identity check
of "The stored forecasts and the rows", because the private query file is absent. The identity
question was settled outside the run: the maintainer's plotted q50 values match experiment 666's
stored solar file and its calibrated copy, and do not match experiment 745's files. The values, the
series, and the dates stay private. The phases script skips the `file_identity` phase in the full
run with a logged line whenever the query file is absent, and the headline stays on the experiment
745 files. The three guards of the skill are in the code: a test that every imported attribute
exists, a failure record holding the message and the traceback, and an exit code that differs from
the launcher's GPU-busy refusal.

**The run needs no GPU.** Predict-only covers 90 neural networks each of PM30 and C30 and 9 each of
IX and 666 (refits 1 to 3), on about 125,000 to 185,000 rows per network and refit. The estimate is
about 3 seconds of bisection per neural network for R-po and B. The smoke test measured 21 seconds
per 14,700 rows for one run of arm C on one core, so about 228 seconds per run at 155,000 rows. Arm
C runs at the pre-registered sigma on all 30 seeds of PM30 and of C30 (90 networks each) and on all
seeds of IX and 666 (9 each): 198 runs. The three descriptive sigma values run on PM30 only, on the
10 lowest seed ids, 100 to 109, at 3 refits: 90 runs. The total is 288 runs of arm C, about 18
CPU-core-hours, run as at most 5 single-thread workers on cores 8 to 15.

**The descriptive sigma grid was cut to 10 PM30 seeds before any real-data number was seen.** The
full grid (the 3 values on all 30 seeds of PM30 and of C30, beside the 198 runs at the
pre-registered sigma) would have been 738 runs, about 47 CPU-core-hours (range 38 to 57) at the
measured time per run, more than twice the stop line. The cut leaves the nine deciding intervals
unchanged, because the headline contrasts use only the pre-registered sigma.

**The stop line stays at 20 CPU-core-hours, and the manager approved the cut and kept that line.**
The worker sends the manager a "jobs starting" line with the job count, the projected
CPU-core-hours, the memory cap, and the cores, and a message at 15 CPU-core-hours. At 20 the code
stops before the next job and the worker asks the manager; a higher line that the manager agrees is
a one-line change to `CORE_HOURS_STOP`, re-checked like any other edit to reviewed code. The
per-phase time log records each job's device, start, and end.

**Every predict phase runs in its own systemd scope capped at 14 GB with no swap, every other phase
at 12 GB, and the cap never rises above 14 GB without asking the manager.** The smoke test's largest
process peaked at 2.06 GB. The full run uses 5 workers (`E775_WORKERS`, default 5, ceiling 8), so
the 5 workers take about 10 GB of the 14 GB scope, and the other phases stay under 4 GB. A phase
starts only when `free -g` shows at least 25 GB available and the 1-minute load average in
`/proc/loadavg` is at most 24: the script re-checks every 5 minutes for up to 2 hours, prints one
line per check, and then refuses to start. A predict-only worker scans one farm's inputs at a time
with only the 22 columns the network reads, so it never holds a whole input file, and holds about
185,000 rows by 18 inputs (about 30 MB), the mixture's 9 parameters per row (about 13 MB), and arm
C's quadrature in chunks of 20,000 rows by 21 nodes by 3 components (about 10 MB per array). Serving
runs after the workers exit, and holds 30 seeds' per-seed tables of one refit, about 185,000 rows by
18 columns each, about 1 GB together. A served file's headline rows hold about 435,000 rows by 11
quantiles in float64, about 40 MB, and the bootstrap's loss frame about 435,000 rows per arm.
Scoring streams one file at a time, and the measured peak goes on the page.

### Limitations and open questions

**The stored 666 forecasts of one farm were built with a capacity 0.04% to 0.11% below the current
record's.** The cleaned power record was rewritten after the stored 666 fits were made, so the R-po
identity check rescales the stored 666 tables by the capacity ratio. Every arm is paired with R0,
which the experiment's code rebuilds, so the arm comparisons are unaffected, and the headline files
PM30 and C30 are unaffected.

**The sigma grid uses 10 of the 30 PM30 seeds, so its rows carry more retraining noise than the
headline.** Each grid row is compared only with R0 served from the same 10 seeds, and the page shows
the grid as a description of the response shape, never as a test.

**Whether to move the headline to the 666 file is the maintainer's decision.** The maintainer's
plotted q50 values match experiment 666's stored solar file and its calibrated copy, and the
headline stays on the 745 files until that decision is made. The plan prints the 666 and 666cal rows
beside PM30's so that the decision has the numbers.

### Order of work and reviews

**The order follows the skill's exploratory-series loop, with every review by Opus under the
maintainer's standing rule.** A first Sonnet agent writes the code. A fresh Opus agent reviews the
code against this plan (look-ahead, the parameter windows, the predict-only path, arm C's
quadrature, the export match with experiments 666, 742, and 745, and the scoring) before the first
predict-only run, and a second fresh Opus agent reviews the fixed code if the first review finds
many problems. A third Sonnet agent runs the smoke test and then the phases behind their review
markers, and a fourth Sonnet agent writes the result. A fresh Opus agent checks the write-up against
the printed report, and another fresh Opus agent runs the prose review. Any audit trigger gets a
fresh Opus audit agent.

### Standing practices and earlier advice

**Standing practices followed:** cleaned data everywhere, through `studies.power.scan_power`; stored
predictions reused as controls before anything is fitted; tails and coverage at q01, q05, q95, and
q99; a day-ahead gallery and one 14-day horizon; the origin-time test; scoring streamed one file at
a time with the peak memory stated; a per-phase time log; review markers before each phase; an
anonymisation check before the pull request leaves draft; and the normalised MAE of the median
beside every contrast.

**Departures, with reasons:** no refit, so no monthly refit, no saved model, and no loss plot; no
four-month screen, because post-hoc arms cost minutes and the scored year is already stored; no
load-shift scenarios, because the farms are generators; no curtailment cost, which no solar
experiment on these files has computed; and no climatology refit, because experiment 745's scorer
builds the climatology row.

**Earlier advice followed:** clip a quantile at the largest earlier output, not at 1.0 (experiment
451, arm B); do not use a farm's maximum for solar (experiment 453, the third-highest half-hour in
arm B); judge a share limit by an interval, not a point (experiment 505, the K4 and arm intervals);
interpolate the ENS weather with production's method (experiment 742, the PM30 headline); expect
retraining noise of about 0.04 points per refit period (experiment 742, the reason part 1 refits
nothing); and check tail calibration month by month (experiment 468, the month slice). **Earlier
advice departed from:** experiment 453's advice to set capacity at the 99.9th percentile is the
starting point that arms A and C question, and experiment 499's two-constant tail widening is not
repeated, because experiment 659 found that the widening roughly doubled the solar share above q99.

### Part 2, sketched

**Part 2 runs only if part 1's verdict is `supported` or `partly supported`, and refits the solar
network with the winning capacity rule inside training.** The arms would be the PM30 recipe with
seeds 100 to 129: a control refit, the training target divided by the part-1 rule's capacity (a
margin or a raised cap), and, if arm C wins, a per-farm log-scale term whose spread starts at part
1's sigma and is integrated out of the training loss by the same quadrature, so the network learns
the spread jointly with the forecast. At about 1 minute per seed per refit (experiment 609), 3 arms,
30 seeds, and 3 refits take about 4.5 GPU-process-hours, inside a weekend's free workstation GPU.
Part 2 would test whether a capacity rule inside training beats the same rule applied after the
fact; a training-path change has retraining noise, which the 30 seeds and a seed-resampling interval
(experiment 745's method) cover. If part 1 finds the cap binding on fewer than 20% of the failing
farm-days, part 2 instead targets the shape of the clear-day tail, for example a widening of the
upper quantiles conditioned on K_ens and fitted on earlier months.

### Files (planned)

- **Code**, in `ml-experiments/00775-solar-effective-capacity-part-1/`:
    - `e00775_common.py`: the paths, files, arms, rows, and private labels; the attribute-existence
      check; the failure record and exit code.
    - `e00775_parameters.py`: computes `capacity_before`, m_r, c_f,r, and sigma_f,r per farm and
      refit from cleaned power before each refit, asserts the latest timestamp read, and prints the
      parameter table.
    - `e00775_predict.py`: predict-only for R-po, B, and C on the stored state files and inputs of
      experiments 666, 742, and 745, using experiment 666's network code; writes per-seed tables and
      the served forecast per file and arm.
    - `e00775_known_answer.py`: the R-po identity checks, the quadrature checks against Monte Carlo,
      the synthetic-capacity check, and the check that the sigma grid runs on PM30's 10 lowest seeds
      only, for 288 runs of arm C in all.
    - `e00775_file_identity.py`: the check of which stored file the user read, from the private q50
      values and q99 peaks; prints to the private report only.
    - `e00775_score.py`: the slices, K_ens, the metrics, the nine deciding intervals and K4, the
      verdict mapping, and the descriptive rows, printed to `scores/score_report.txt`.
    - `e00775_charts.py`: Figures 1 to 6.
- **Data (private)**, under `data/ml-experiments/00775-solar-effective-capacity-part-1/`:
  `parameters.parquet`, `predict/<file>/<arm>/` (per-seed tables and the served forecast),
  `scores/`, `charts/`, `time_log.csv`, and `private/labels.json`.
- **Read:** experiment 745's `export/PM30/`, `export/C30/`, and `export/PMw10/`, its `models/`,
  `fits/`, and `solar_inputs/`; experiment 742's `export/IX/`, `models/IX/`, and `solar_inputs/IX/`;
  experiment 666's `models/`, `fits/solar/`, and `solar_inputs/`; experiment 668's
  `e00668_clamp_fixes.py` (the night clamp of the 666 file); and the shared backtest folder's
  `solar.parquet`, `solar_calibrated.parquet` (built by experiment 689's
  `e00689_make_calibrated_supply_and_solar.py`), `ground_truth_solar.parquet`, and
  `series_capacity.parquet`.

## Files

- **Code, in `ml-experiments/00775-solar-effective-capacity-part-1/`:** each script names the
  experiment's folders on `PYTHONPATH`, as `e00775_phases.sh` sets it.
    - `e00775_common.py`: the paths, the five files and their arms, the labels path, the code-hash
      stamp guard, the failure record and exit codes, and the attribute-existence check.
    - `e00775_parameters.py`: computes `capacity_before`, the margin m, the clip c, and the spread
      sigma per farm and refit from cleaned power before each refit, asserts the latest timestamp
      read, and writes `parameters.parquet`.
    - `e00775_predict.py`: predict-only runs of the stored networks for R-po, arm B, and arm C, the
      identity check against the stored per-seed tables (with the plan's rescale of file 666), and
      the served forecasts of every arm and file; writes `predict/` and `served/`, `job_log.csv`,
      and `controls.json`.
    - `e00775_known_answer.py`: the synthetic known-answer checks (null settings, quadrature against
      Monte Carlo, the synthetic farm, look-ahead, the rescale, and the sigma-grid seed count).
    - `e00775_file_identity.py`: compares the private query file with the stored files. The script
      did not run, because the private query file is absent, and the phases script skips it.
    - `e00775_rows.py`: builds the headline rows, K_ens, the farm-days, and the per-row losses of
      every arm, and asserts the origin-time weather.
    - `e00775_score.py`: the data look, the slices, the nine deciding intervals, K4, the descriptive
      rows, the verdict, and the printed report.
    - `e00775_charts.py`: Figures 1 to 6 under the anonymous labels.
    - `e00775_phases.sh`: runs the phases behind the review markers, with the memory caps, the load
      check, and the per-phase time log.
    - `e00775_writeup_checks.py`: the read-only queries that this page quotes in "Checks" (median
      minus approximate mean, leave-one-farm-out, R against R0, zero ties, and the observed-clear
      and cloudy slices); rescored nothing.
- **Earlier experiments' code that this experiment imports:** [experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md) (`e00666_common.py`,
  `e00666_network.py`, `e00666_solar_fit.py`: the network, the mixture quantiles, the capacity
  function, and the refit list), [experiment
  668](../00668-documentation-of-the-one-year-backtest-files-models-training-and-performance/result.md)
  (`e00668_clamp_fixes.py`: the night clamp of file 666), [experiment
  742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) (`e00742_common.py`,
  `e00742_score.py`, `e00742_charts.py`: the paths, the climatology, the lead bands, and the loss
  function), and [experiment
  745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) (`e00745_common.py`,
  `e00745_export.py`: the paths, the code-hash stamp, and the export of the served forecast). The
  charts also use `plotting.ocf_theme`, and the scoring uses `studies.bootstrap` and
  `studies.experiment_store`.
- **Data this experiment read** (never committed): the CAMS clear-sky table
  `data/ml-experiments/00218-metered-solar-farm-plant-fit/farm_rows_cams.parquet` (the observed-
  clear slice), the cleaned power of the six farms read through `studies.power.scan_power` (the
  truth and every capacity parameter), experiment 745's `export/PM30/`, `export/C30/`, and
  `export/PMw10/` forecasts with its `models/`, `fits/`, and `solar_inputs/`; experiment 742's
  `export/IX/`, `models/IX/`, and `solar_inputs/IX/`; experiment 666's `models/`, `fits/solar/`, and
  `solar_inputs/`; and the shared backtest folder's `solar.parquet`, `solar_calibrated.parquet`
  (built by experiment 689's `e00689_make_calibrated_supply_and_solar.py`),
  `ground_truth_solar.parquet`, and `series_capacity.parquet`.
- **Data this experiment wrote**, under `data/ml-experiments/00775-solar-effective-capacity-part-1/`
  (private, never committed):
    - `parameters.parquet`: one row per farm and refit with `capacity_before_mw`, the margin, the
      clip, the spread, and the latest power timestamp read.
    - `predict/<file>/<arm>/` and `served/<file>/`: the per-seed predict-only tables and the served
      forecasts (columns `time_series_id`, `valid_time`, `nwp_init_time`, `power_fcst_init_time`,
      and `q01` to `q99`).
    - `scores/`: `base_rows.parquet`, `rows_<file>.parquet`, `days_<file>.parquet`,
      `farm_days.parquet`, `data_look.parquet`, `contrasts.parquet`, `verdict.json`,
      `score_report.txt`, `data_look_report.txt`, `notes.json` (the clear-slice counts that the page
      quotes), and `writeup_checks.txt`.
    - `controls.json`, `time_log.csv`, `job_log.csv`, `run_log.txt`, `failures/`, `review_markers/`,
      and `charts/` (Figures 1 to 6 as SVG and PNG).
    - `private/labels.json`: the map from `time_series_id` to the anonymous farm label. Never
      published.
- **Figures on this page:** `charts/fig1_raw_data.svg`, `charts/fig2_gallery_PM30.svg`,
  `charts/fig3_upper_tail.svg`, and `charts/fig6_horizon.svg` in this page's folder, optimised with
  `svgo`. Figure 4 on this page is the plan's Figure 6. The plan's Figure 4 (the response curves),
  Figure 5 (the clip-binding histogram), and the C30 gallery stay in the private charts folder, and
  their numbers are in the tables above.
