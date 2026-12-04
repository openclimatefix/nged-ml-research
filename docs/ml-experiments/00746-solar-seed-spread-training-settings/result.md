---
id: "00746"
slug: solar-seed-spread-training-settings
title: >-
  Do a decaying learning rate or an average of the weights make retrained solar networks agree more
  closely, without making the forecast worse?
theme: generator-forecasting
also_relevant_to:
  - retraining-and-training-history
status: finished
kind: other
date: 2026-12-04
size: >-
  Anything else. (1) Stores private per-seed quantile tables, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the
  hypothesis (stochastic weight averaging in place of an exponential moving average of the
  weights, a linear in place of a cosine decay, a full factorial design); this plan records several
  arms from each training run and tests three primary arms. (3) Imports experiment 742's and
  experiment 666's solar code, and copies experiment 745's step statistic; spans no code whose
  callers need a search. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract. Reviews, all Opus as the brief asks: a plan review, a code review, a second code review
  of the fixed code before the full run, a smoke test, a review of the write-up against the printed
  report, an audit if a trigger fires, and a prose review.
hypothesis: >-
  The seed-to-seed spread of the solar network PLP's daylight CRPS comes mostly from two features
  of the current recipe: the learning rate stays at 2e-3 to the last step, so the final weights
  keep moving, and the stored weights are those of the epoch with the lowest loss on a 61-day
  stopping window, whose loss changes by 0.02 to 0.04 nats from one epoch to the next. A learning
  rate that decays to near zero, an exponential moving average of the weights, or both, shrink the
  standard deviation across seeds of single-seed daylight CRPS, and make the seeds' forecasts
  agree more closely, without making the forecast worse.
prediction: >-
  Written before any fit. Arm B (the current recipe) has a seed standard deviation of single-seed
  daylight CRPS of about 0.03 points of capacity, as experiment 743's arm I had (0.031 over ten
  seeds). Ratios R of each primary arm's seed standard deviation to arm B's: E (moving average,
  best epoch) about 0.7 (0.5 to 1.0); CL (cosine decay, last epoch) about 0.7 (0.5 to 1.0); K
  (cosine decay and moving average, last epoch) about 0.5 (0.3 to 0.8). The disagreement ratio Q
  (mean across rows of the seeds' standard deviation of q50, over arm B's) is about 0.6 for E and
  CL and 0.4 for K. Changes D in the twenty-seed served daylight CRPS against arm B: D_E about 0.00
  (-0.01 to +0.01), D_CL about +0.01 (-0.01 to +0.03), D_K about 0.00 (-0.02 to +0.02); the changes
  in mean single-seed CRPS are about 0.01 lower than these, because a narrower spread of seeds
  leaves less for averaging to remove. Descriptive arms: L (last epoch, constant rate) R about 1.1;
  S8 (8-epoch cosine) R about 0.6; G (batch 8,192) R about 0.9. The window-edge step statistic of
  the served forecast moves by less than 0.05 points of capacity in every arm. Power, stated
  before the run: with forty unpaired seeds the standard error of log R is about 0.16, so a 99.2%
  interval excludes 1 only when the observed R is below about 0.67; pairing the arms by seed
  narrows the interval by the correlation of the arms' per-seed CRPS, which is unknown. Predicted
  verdict: `supported` through arm K, with `partly supported` (the disagreement ratio Q shrinks but
  the interval of R includes 1) about as likely.
decision_rule: >-
  Headline rows: daylight half-hours (sun above the horizon at the half-hour's midpoint) with valid
  time from 2025-11-01 to before 2026-07-01, forecast by the refits of 2025-11-01, 2026-02-01, and
  2026-05-01. Seeds 0 to 39 for the two primary training runs, 0 to 19 for the others, all at each
  refit. A seed's forecast is its three refits' quantiles, sorted within the row, with the night
  set to zero. Primary arms: E, CL, and K, each compared with arm B. R_a is the standard deviation
  (ddof 1) across seeds of single-seed daylight CRPS on the headline rows, arm a over arm B. Q_a is
  the root-mean-square seed standard deviation of q50 (the square root of the mean over headline
  rows of the variance across seeds, ddof 1, of q50), arm a over arm B; the root-mean-square form
  can be rebuilt in each resample from per-block sums, and the ratio of plain mean standard
  deviations is printed beside it without an interval. D_a
  is the daylight CRPS of arm a's twenty-seed served forecast (seeds 0 to 19; mean of the seeds'
  quantiles, level by level, sorted, night zero) minus arm B's; d_a is the same change in mean
  single-seed daylight CRPS. Intervals: 20,000 resamples, each drawing 14-day blocks of origins
  with replacement and one set of seed indices (from seeds 0 to 39) with replacement, the same
  blocks and the same seed indices for every arm, because seed k gives every arm the same initial
  weights and batch order; per-seed and per-block loss sums are computed once, and each resample
  combines them. For D_a, 2,000 draws of twenty seed indices from seeds 0 to 19, the same indices in
  arm a and arm B, are averaged into served forecasts once, and each block resample is paired with
  one of those draws at random, as in experiment 745. Intervals are bias-corrected and accelerated
  (BCa, with the acceleration from a jackknife over the seeds each statistic uses),
  on the log scale for R_a and Q_a, two-sided at 1 - 0.05/3 (Bonferroni over the three primary
  arms). An arm shrinks the spread when the upper end of R_a's interval is below 1. An arm is not
  worse when the upper ends of both D_a's and d_a's intervals are below +0.03 points of capacity
  (M, the margin the maintainer chose for this network in experiment 745). The smallest spread
  reduction worth porting is any reduction whose interval excludes no change, because a
  learning-rate schedule or a weight average is a few lines in the training loop and adds no
  model, input, or pipeline step. The verdict is the first match: (a) `supported` if at least one
  primary arm shrinks the spread and is not worse; (b) `partly supported` if at least one primary
  arm shrinks the spread but is not shown not worse, or is not worse and has the upper end of
  Q_a's interval below 1; (c) `refuted` if, for every primary arm, the lower ends of both R_a's
  and Q_a's intervals are 0.8 or more; (d) `inconclusive` otherwise. A primary arm whose R_a
  interval lies wholly above 1 is reported as increasing the spread. Descriptive arms (L, EL, C,
  S8, LR5, G), the 3-seed served forecast (seeds 0 to 2, the count the solar backtest ships), the
  5-seed served forecasts, the Pitman-Morgan test of equal variance in paired samples, and the step
  statistic decide nothing and are reported beside the decision.
benchmark: >-
  Arm B: experiment 742's arm IX recipe and inputs (experiment 666's network PLP, AdamW at a
  constant learning rate of 2e-3, weight decay 1e-4, batch 2,048, 20 epochs, the epoch with the
  lowest stopping-window loss kept), refitted here with seeds 0 to 39. Seeds 0 to 2 must reproduce
  experiment 742's stored arm IX fits (the reproducibility gate in "Design"). The climatology of
  experiment 742's scorer, repeated once per seed, for the skill score and as the reference row.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Seed standard deviation of single-seed daylight CRPS (points of capacity), the seeds' mean
  standard deviation of q50, the mean single-seed daylight CRPS, the daylight CRPS of the 3-seed,
  5-seed, and 20-seed served forecasts, the normalised MAE of the median (single-seed mean and
  standard deviation, and served), q01, q05, q95, and q99 coverage and pinball loss of the served
  forecast, the skill score against climatology, and experiment 745's window-edge step statistic
  at q50.
verdict: partly supported
best_arm: >-
  Of the three primary arms, the one with the lowest spread ratio is CL (cosine decay to 2e-5, last
  epoch kept, 40 seeds, R 0.38; K is equal within error and has the smaller change in served CRPS):
  its seed standard deviation of single-seed daylight CRPS is 0.382 [0.200, 0.595] times arm B's
  (98.33% BCa interval), but its single-seed CRPS is +0.0267 [+0.0003, +0.0524] points of capacity
  worse, so it is not shown to be as accurate. Arm K (cosine decay and moving average) is
  indistinguishable from CL (R 0.381). The post hoc best arms are the descriptive arms S8 (8-epoch
  cosine decay, 20 seeds: seed standard deviation 0.0140, 20-seed served CRPS 3.0830 against 3.1028
  for B) and LR5 (constant rate 5e-4, best epoch, 20 seeds: 0.0186 and 3.0836), which were not
  pre-registered as a contrast.
headline: >-
  The pre-registered verdict is `partly supported`, by rule (b): arms CL and K shrink the seed
  spread but are not shown to be as accurate as arm B. Against arm B (current recipe, 40 seeds, seed
  standard deviation 0.0400 points of capacity), the ratio R of the seed standard deviation of
  single-seed daylight CRPS is 0.904 [0.603, 1.362] for E (moving average), 0.382 [0.200, 0.595] for
  CL, and 0.381 [0.196, 0.601] for K (98.33% BCa intervals over 14-day blocks and seeds). The change
  D in the 20-seed served CRPS is +0.0173 [-0.0102, +0.0495] for E, +0.0403 [+0.0131, +0.0701] for
  CL, and +0.0375 [+0.0110, +0.0672] for K, where the limit for "not worse" is an upper end below
  +0.03 points of capacity. Descriptive arms S8 (8-epoch cosine decay) and LR5 (constant rate 5e-4)
  cut the seed standard deviation by 68% and 57% and lowered the 20-seed served CRPS by 0.020 and
  0.019 points of capacity, a post hoc lead that needs its own pre-registered test.
lessons: >-
  The seed-to-seed spread of one solar network's score fell by about 62% when the learning rate
  decayed to near zero (R 0.382), while the moving average alone did almost nothing (R 0.904 [0.603,
  1.362]). The spread of the seeds' median forecasts fell by only 17% to 19% (Q 0.83 and 0.81).
  Keeping the last of 20 epochs, which a decayed schedule invites, made each network 0.032 points of
  capacity worse (C to CL); a post hoc check points to this, not the decay, as the cause of the
  accuracy loss, because the stopping-window loss is lowest well before epoch 20 (the median kept
  epoch of arm B is 8, 9, and 6 at the three refits). The two arms S8 (8-epoch cosine decay) and LR5
  (constant rate 5e-4, best epoch) cut the spread by 57% to 68% and lowered the CRPS, but only post
  hoc. The training settings did not move the window-edge step statistic by more than 0.05 points of
  capacity in any arm except LR5 at 6-hour windows (+0.051), so the settings are not a route to
  smoother forecasts. Arm B's served CRPS was 3.1455 for one seed, 3.0999 for the first 3 seeds,
  3.1100 on average over four 5-seed sets (3.1022 to 3.1268), and 3.1028 for 20 seeds, so one 3-seed
  draw is not evidence of how many seeds suffice.
take_home_message: >-
  Letting the learning rate of the solar forecasting network fall to nearly zero made the average
  error of its daylight forecast about 0.04 points of capacity (about 1%) worse, and the experiment
  could not rule out a loss of up to 0.07. The standard deviation of the score across networks
  retrained from different random starts fell by about 60%, but the spread of their median forecasts
  fell by only 17% to 19%. A post hoc check points to keeping the last of 20 training epochs, not the
  falling rate, as the cause of the loss. An 8-epoch cosine decay and a constant learning rate of
  5e-4 lowered the error by about 0.02 points of capacity and cut the spread by 57% to 68%. They are
  a lead for a pre-registered follow-up on the Primary substation demand network and at a later
  refit date.
advice:
  - >-
    Do not add a moving average of the weights alone to the solar network's training: it did not
    shrink the spread detectably (R 0.904 [0.603, 1.362]) and the single-seed CRPS change, +0.0157
    [-0.0077, +0.0475] points of capacity, has an interval that includes zero (primary table).
  - >-
    End any decaying learning-rate schedule where the stopping-window loss flattens, not after 20
    epochs: keeping the last of 20 epochs made the single-seed CRPS 0.032 points of capacity worse
    under a cosine decay (C to CL) and 0.103 worse under a constant rate (B to L), and a post hoc
    check points to the last epoch, not the decay, as the cause (per-arm table, Checks).
  - >-
    Test an 8-epoch cosine decay (S8) and a constant rate of 5e-4 (LR5) in a pre-registered
    experiment before adopting either: post hoc they cut the seed standard deviation by 68% and 57%
    and lowered the 20-seed served CRPS by about 0.02 points of capacity (per-arm table, Figure 2).
  - >-
    Expect no gain from a batch of 8,192 at 80 epochs: its seed standard deviation was 0.0555
    against 0.0400 for arm B (descriptive, 20 seeds, Pitman-Morgan p 0.31), and one of the three
    plotted seeds had both losses spike near epochs 46 to 52 (per-arm table, Figure 1).
  - >-
    Do not choose the number of seeds to ship from one 3-seed draw: arm B's served CRPS was 3.0999
    for seeds 0 to 2, 3.1022 to 3.1268 over four 5-seed sets (mean 3.1100), 3.1028 for 20 seeds, and
    3.1455 for a single seed (per-arm table and its notes).
production_status: not-for-production
adopted_in: none
---
**Letting the learning rate of the solar forecasting network fall to nearly zero made its daylight
forecast about 0.04 points of capacity worse on the continuous ranked probability score (CRPS),
about 1% of the current recipe's 3.10, so the experiment could not show the forecast to be as
accurate as the current recipe.** The same change made the scores of networks retrained from
different random starts spread about 60% less. The falling-rate run also kept the weights from the
last of its 20 training epochs, and a check not planned in advance points to that choice, not the
falling rate, as the cause of the loss in accuracy. The spread of the networks' median forecasts
fell by only 17% to 19% (it was 0.83 and 0.81 times the current recipe's, with and without a moving
average of the weights). Two settings, an 8-epoch cosine decay and a constant learning rate of 5e-4,
cut the score spread by 57% to 68% and lowered the error by about 0.02 points of capacity, but they
were chosen after the scores were seen (post hoc), so they are a lead for a follow-up and not a
finding. The next experiment should test both settings, pre-registered (that is, fixing the
comparison and its pass mark before the run), on the Primary substation demand network and at a
later refit date.

**We asked whether a different way of training the solar forecasting network makes networks that
start from different random seeds agree more closely, without making the forecast worse.** A seed is
the number that sets a network's initial weights and the order of its training batches, so two
networks trained with different seeds on the same data differ only by chance. The CRPS is the
average error of a probabilistic forecast, here over daylight half-hours and in points of capacity
(percentage points of each farm's effective capacity). The seed standard deviation, which we call
the spread, is the standard deviation across seeds of each seed's CRPS. A served forecast is the
average of several seeds' forecasts, quantile by quantile, as the solar backtest does. The network
forecasts the output of six metered solar farms up to 14 days ahead, as in [experiment
666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md).
[Experiment 743](../00743-solar-backtest-with-mean-preserving-spline-cloudiness/result.md) found
that retraining the network moves its score by about as much as the recipe changes we test. The same
holds for the Primary substation demand network, whose 8 seeds in [experiment
699](../00699-injection-in-every-training-stage-of-the-candidate-demand-network/result.md) had a
seed standard deviation of 0.0315 points of capacity against a CRPS of about 4.13. The experiment
trained the network 420 times: five training runs of 20 or 40 seeds, each refitted at three dates
(Method). Each run stores one or more arms, each arm a rule for which weights to keep; the arm
letters are listed under Method.

**The pre-registered verdict is `partly supported`, by rule (b).** Rule (b) applies when at least
one primary arm shrinks the seed spread but is not shown to be as accurate as arm B, the current
recipe. An arm shrinks the spread when the upper end of the 98.33% interval of R, its seed standard
deviation over arm B's, is below 1. An arm is not worse when the upper ends of the intervals of both
D (the change in the 20-seed served CRPS) and d (the change in mean single-seed CRPS) are below
+0.03 points of capacity. Arms CL (cosine decay, last epoch) and K (cosine decay with a moving
average, last epoch) shrank the spread, with R near 0.38, and their D and d intervals reach above
+0.03. Arm E (moving average, best epoch) did not shrink the spread. Arm B had a seed standard
deviation of 0.0400 points of capacity, a mean single-seed CRPS of 3.1455, and a 20-seed served CRPS
of 3.1028, against 3.5709 for climatology.

| Primary arm against B | R: seed SD ratio | Q: ratio of q50 disagreement | D: 20-seed served CRPS | d: mean single-seed CRPS |
|---|---|---|---|---|
| E: moving average, best epoch | 0.904 [0.603, 1.362] | 0.993 [0.889, 1.117] | +0.0173 [-0.0102, +0.0495] | +0.0157 [-0.0077, +0.0475] |
| CL: cosine decay, last epoch | 0.382 [0.200, 0.595] | 0.831 [0.732, 0.928] | +0.0403 [+0.0131, +0.0701] | +0.0267 [+0.0003, +0.0524] |
| K: cosine decay and moving average, last epoch | 0.381 [0.196, 0.601] | 0.810 [0.714, 0.906] | +0.0375 [+0.0110, +0.0672] | +0.0225 [-0.0035, +0.0483] |

Intervals are BCa (bias-corrected and accelerated) at 98.33%, the Bonferroni level for three primary
arms. Q is the root-mean-square seed standard deviation of the median forecast (q50), arm over arm
B. D and d are in points of capacity, and positive means worse than arm B.

**Several predictions made before the run failed.** Arm B's seed standard deviation was 0.040
against 0.03 predicted. Q for E, CL, and K was 0.99, 0.83, and 0.81 against 0.6, 0.6, and 0.4. CL's
R of 0.38 was below its predicted range of 0.5 to 1.0. D for CL and K was +0.0403 and +0.0375
against the +0.01 and 0.00 predicted. R of arm L (constant rate, last epoch), arm S8 (8-epoch cosine
decay), and arm G (batch 8,192) was 0.77, 0.32, and 1.27 against 1.1, 0.6, and 0.9. The window-edge
step statistic (defined below) of arm LR5 (constant rate 5e-4) moved by +0.051 points of capacity,
not under 0.05.

**Every arm, with the descriptive arms marked.** Arms L, EL, C, S8, LR5, and G were pre-registered
as descriptive and decide nothing. S8 and LR5 carry 20 seeds, have no intervals, and their
differences from arm B in the text below use arm B's seeds 0 to 19. Those comparisons were not
pre-registered, so they are post hoc readings.

| Arm | What it keeps | Role | Seeds | Mean single-seed CRPS | Seed SD | 20-seed served CRPS | 3-seed served CRPS | nMAE of served median | Kept epoch, median at each refit |
|---|---|---|---|---|---|---|---|---|---|
| B | constant rate 2e-3, raw weights, best epoch | benchmark | 40 | 3.1455 | 0.0400 | 3.1028 | 3.0999 | 11.92 | 8, 9, 6 |
| E | constant rate, moving average, best epoch | primary | 40 | 3.1612 | 0.0362 | 3.1201 | 3.1321 | 12.01 | 16.5, 18.5, 9 |
| CL | cosine decay, raw weights, last epoch | primary | 40 | 3.1723 | 0.0153 | 3.1431 | 3.1475 | 12.13 | 20, 20, 20 |
| K | cosine decay, moving average, last epoch | primary | 40 | 3.1680 | 0.0152 | 3.1403 | 3.1455 | 12.12 | 20, 20, 20 |
| L | constant rate, raw weights, last epoch | descriptive | 40 | 3.2488 | 0.0310 | 3.1809 | 3.1712 | 12.26 | 20, 20, 20 |
| EL | constant rate, moving average, last epoch | descriptive | 40 | 3.2147 | 0.0213 | 3.1746 | 3.1934 | 12.25 | 20, 20, 20 |
| C | cosine decay, raw weights, best epoch | descriptive | 40 | 3.1407 | 0.0231 | 3.1090 | 3.1148 | 11.95 | 15, 13.5, 7 |
| S8 | 8-epoch cosine decay, raw weights, last epoch | descriptive (post hoc lead) | 20 | 3.0990 | 0.0140 | 3.0830 | 3.0847 | 11.80 | 8, 8, 8 |
| LR5 | constant rate 5e-4, raw weights, best epoch | descriptive (post hoc lead) | 20 | 3.1011 | 0.0186 | 3.0836 | 3.0804 | 11.80 | 17, 15.5, 15 |
| G | batch 8,192, rate 4e-3, 80 epochs, raw weights, best epoch | descriptive | 20 | 3.1519 | 0.0555 | 3.1070 | 3.1530 | 11.96 | 30.5, 25, 26 |

CRPS and nMAE (normalised mean absolute error) are in points of capacity, over 434,600 daylight
half-hours. The kept epoch is the one whose weights were stored, at the 2025-11-01, 2026-02-01, and
2026-05-01 refits. On seeds 0 to 19, arm S8 has a seed standard deviation 0.32 times arm B's and a
mean single-seed CRPS 0.049 lower, and arm LR5 has 0.43 times and 0.047 lower. The 20-seed served
CRPS of arms S8 and LR5 is 0.020 and 0.019 lower than arm B's. Arm C (R 0.576, d -0.0048) also
lowered both the spread and the mean single-seed CRPS, but its 20-seed served CRPS is 0.006 above
arm B's. Arms S8 and LR5 lowered both the spread and the 20-seed served CRPS, and they are the lead
for the next experiment. Arms S8 and LR5 are post hoc, carry 20 seeds, have no intervals, and are no
part of the verdict, so adopting either needs a replication with pre-registered intervals. Arm G
runs 80 epochs.

**One 3-seed draw says little about how many seeds suffice.** At 3 seeds, the count the solar
backtest ships, the served CRPS is 3.0999 for B, 3.1475 for CL, 3.1455 for K, 3.0847 for S8, and
3.0804 for LR5, so CL is about 0.048 worse than B, while S8 and LR5 are about 0.015 to 0.020 better.
The four 5-seed served sets of arm B score 3.1022 to 3.1268, with a mean of 3.1100 (CL's four 5-seed
sets average 3.1482), against 3.1028 for 20 seeds.

**The step statistic did not separate the arms.** Experiment 745's window-edge step statistic is the
extra size of the step in the median forecast between half-hours at the edges of the ensemble's
3-hour and 6-hour weather windows, compared with other clock times, in points of capacity. Its
value for the served median ran from 0.106 to 0.218 across arms, at 3-hour and 6-hour windows. The
largest move from arm B was +0.051 at 6-hour windows in arm LR5, just over the 0.05 that the plan
predicted, and every other move was smaller. The served-minus-observed difference at 6-hour windows
runs from 0.96 to 1.02 points of capacity, because the observed-power step excess is -0.80 points of
capacity there. The 6-hour difference is large, unexplained, identical across arms, and decides
nothing.

![Figure 1: training and stopping-window loss per epoch for each training run.](losses.svg)

Figure 1 shows the training loss and the stopping-window loss per epoch for seeds 0 to 2 at the
2026-02-01 refit. In arm G (batch 8,192), one of the three seeds has both losses spike near epochs
46 to 52.

![Figure 2: each seed's daylight CRPS, by arm.](seed_crps.svg)

Figure 2 plots every seed's CRPS by arm, so the narrower strips of arms CL, K, S8, and LR5 and the
strips of arms L and EL, shifted to higher CRPS, can be seen directly.

![Figure 3: the seeds' median forecasts over one day, by arm.](q50_fan.svg)

Figure 3 draws the day-ahead median forecast of each of 20 seeds for one day at Solar A, so the
fan's width is the seeds' disagreement.

![Figure 4: day-ahead served forecast of four arms.](day_ahead_example.svg)

Figure 4 shows the day-ahead forecast made from the average of 20 seeds, for arms B, E, CL, and K,
against observed power at Solar A.

![Figure 5: the same served forecast over 14 days.](fourteen_day_example.svg)

Figure 5 shows the same forecast over its whole 14-day horizon, where the four arms are hard to tell
apart by eye. The vertical axis stops at 1.0, so observed power above 1.0 is drawn flat at 1.0.

**The tails of the served forecast differ little between arms.** The table gives the share of
daylight half-hours with observed power below q01 and q05 and above q95 and q99 (a calibrated
forecast would give 1%, 5%, 5%, and 1%), and the pinball loss of each of those quantiles, for the
20-seed served forecast.

| Arm | Below q01 | Below q05 | Above q95 | Above q99 | Pinball q01 | Pinball q05 | Pinball q95 | Pinball q99 |
|---|---|---|---|---|---|---|---|---|
| B | 2.32% | 6.40% | 5.38% | 1.23% | 0.2975 | 1.3252 | 1.2231 | 0.2847 |
| CL | 2.46% | 6.55% | 6.09% | 1.50% | 0.2967 | 1.3255 | 1.2287 | 0.2856 |
| K | 2.44% | 6.54% | 6.02% | 1.47% | 0.2967 | 1.3253 | 1.2275 | 0.2853 |
| S8 | 2.08% | 6.05% | 5.31% | 1.23% | 0.2982 | 1.3269 | 1.2187 | 0.2841 |

Every pinball loss is within 0.006 points of capacity of arm B's.

## Checks

- **Median minus mean forecast, per site.** Not computed. The scorer stores quantiles and no mean, and
  a question about the spread across seeds does not need it.
- **Error of the median beside each quantile-score contrast.** The nMAE of the 20-seed served median
  moves in the same direction as the served CRPS in every arm. Against arm B (11.92): E +0.09, CL
  +0.21, K +0.19, S8 -0.12, and LR5 -0.12.
- **Reproducibility gate.** Arm B's seeds 0 to 2 matched experiment 742's stored arm IX forecasts
  at all 9 pairs of refit and seed, with a largest difference of exactly 0 MW over 185,472,
  251,346, and 334,512 rows. The gate passed, so the new training loop repeats the old recipe.
- **Tested explanation of D for CL (post hoc, from stored data).** CL is worse than B at every refit
  (single-seed CRPS +0.020, +0.018, and +0.044, so the 2026-05-01 refit contributes most). The
  cosine run's last epoch has a stopping-window loss 0.018 nats worse (mean over 40 seeds) than its
  best epoch at 2026-05-01, against 0.004 and 0.008 at the other refits. Arm C, the same cosine run
  with its best epoch kept, has d of -0.005 and a 20-seed served CRPS 0.006 above B's. Arm L has d
  of +0.103, mostly at 2026-02-01 (+0.164) and 2026-05-01 (+0.104). The check points to keeping the
  last of 20 epochs, not the decay, as the cause. The last epoch of S8 has a stopping-window loss
  within 0.001 (mean over 20 seeds) of its best, so it shows no late overfitting. In arm E the kept
  epoch moves later (median 16 to 18 at the first two refits), which is consistent with this
  explanation but untested.
- **The spread comes mostly from one refit.** Arm B's seed standard deviation at the three refits is
  0.041, 0.081, and 0.039, so 2026-02-01 dominates, and B's kept epoch there ranges from 2 to 20.
  CL's seed standard deviations at the three refits are 0.035, 0.029, and 0.030.
- **Interval method.** The conclusion that CL shrinks the spread also holds under a plain percentile
  interval: [0.267, 0.884] with 2,000 resamples, against BCa [0.200, 0.595]. The bootstrap median,
  0.445, sits above the point estimate of 0.38.
- **Paired variance test.** The Pitman-Morgan test of equal variance on all 40 seeds gives a
  variance ratio of 0.82 for E (p = 0.53), 0.15 for CL, and 0.15 for K (p below 0.0001 for both).
  The test decides nothing. The per-seed CRPS of CL and K correlate at 0.98 over seeds 0 to 19,
  because the two arms share one training run.
- **Seed pairing.** The per-seed CRPS of B and CL correlate at -0.26 over seeds 0 to 19. Sharing a
  seed's initial weights and batch order did not make the pairs agree, as experiment 743 found for
  arms with different inputs.
- **Audit.** The audit triggers are the seven conditions in the `ml-experiment` skill's "Audit
  before merge" section, such as a failed control, a result contradicting its own prediction, and a
  nested arm beating the arm that contains it. An independent results review re-derived the headline
  numbers from the stored fits with separate code, agreed with the scorer to four decimals, and ran
  the seven triggers. The review is the audit of triggers 2 and 5 and is saved at
  `data/ml-experiments/briefs/746_results_audit.md` (a private folder). Each of its findings was
  accepted and is in this page: the verdict mapping, the percentile interval, the tested
  explanation, the one-refit spread, the post hoc labels, the 3-seed and 5-seed CRPS, the seed
  pairing, and the unexplained 6-hour step.
- **Triggers.** Trigger 2 fired: D for CL and K (+0.0403 and +0.0375) lies outside the predicted
  ranges; Q for CL, K, and E is 0.83, 0.81, and 0.99 against 0.6, 0.4, and 0.6; CL's R of 0.38 is
  below its predicted range of 0.5 to 1.0; arm B's seed standard deviation is 0.040 against 0.03
  predicted, mostly because of the row set (0.0346 on experiment 743's all-flagged rows); and the
  6-hour step of LR5 is 0.051 above B's against under 0.05 predicted. The tested explanation above
  covers D. Trigger 5 fired: S8 beats CL by 0.073 in single-seed CRPS, and E is worse than B (d
  +0.016). Trigger 1 (a control fails) did not fire, because the reproducibility gate passed.
  Trigger 3 did not fire, because the nMAE moves the same way as the CRPS for every arm. Trigger 4
  did not fire, because leaving out each of the six farms in turn changed no sign: CL's R stays
  between 0.375 and 0.395 and D for CL between +0.037 and +0.043. Trigger 6 was not evaluated,
  because no sister interval (the interval of the same contrast in a closely related experiment) is
  available. Trigger 7 would fire if a later experiment builds on S8 or LR5 before a replication.

## Method

### Architecture

- **Network.** The network is the solar network PLP of [experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), a pooled network with
  two hidden layers of 64 units, no farm column, and no calendar column.
- **Output.** The network outputs a three-component Gaussian mixture over power as a share of
  capacity, centred on the fixed physics-lite power, from which 11 quantiles (q01 to q99) are read.
- **Inputs.** The 18 inputs are those of arm IX of [experiment
  742](../00742-solar-backtest-with-interpolated-cloudiness/result.md), read from that experiment's
  stored files: ensemble statistics of shortwave radiation, air temperature, 10 m wind speed,
  relative humidity, longwave radiation, precipitation, and surface pressure, the physics-lite power
  and the Faiman cell temperature, the sun's elevation and azimuth, and the lead.
- **Leakage.** Every input comes from the 00 UTC European Centre for Medium-Range Weather Forecasts
  (ECMWF) ensemble (ENS) run of the origin's own day, and the fit script asserts that no training or
  stopping-window row has a valid time at or after the refit. The leakage self-test is
  `e00746_fit.py --selftest`.

### Training regime

- **Loss.** The loss is the negative log-likelihood of the mixture, as in experiment 666.
- **Data.** The training rows are the daylight half-hours of the six farms, from the 00 UTC runs of
  2024-04-01 to before each refit, with a lead of 12 h to under 348 h and all 18 inputs. The fits
  have 1,450,464, 1,641,969, and 1,813,245 training rows at the three refits, and 132,131, 116,620,
  and 128,209 rows in the stopping window. Training rows, the standardisation, the 61-day stopping
  window held out before each refit, the effective capacity, and the cleaned power target are those
  of experiment 742's fit code.
- **Optimiser.** AdamW with weight decay 1e-4 and batch 2,048, except where the run table says
  otherwise. Arm B is the current recipe: a constant learning rate of 2e-3 for 20 epochs, keeping the
  epoch with the lowest stopping-window loss.
- **Runs and arms.** Five training runs each store one or more arms, which share the training
  trajectory of each seed and so differ only in the weights kept.

| Run | Learning rate | Batch | Epochs | Seeds | Arms recorded |
|---|---|---|---|---|---|
| Constant | 2e-3, constant | 2,048 | 20 | 0 to 39 | B (raw weights, best epoch), L (raw, last), E (averaged, best), EL (averaged, last) |
| Cosine | cosine decay per step from 2e-3 to 2e-5 | 2,048 | 20 | 0 to 39 | C (raw, best), CL (raw, last), K (averaged, last) |
| Short cosine | the same decay over 8 epochs | 2,048 | 8 | 0 to 19 | S8 (raw, last) |
| Low rate | 5e-4, constant | 2,048 | 20 | 0 to 19 | LR5 (raw, best) |
| Large batch | 4e-3, constant | 8,192 | 80 | 0 to 19 | G (raw, best) |

- **Moving average.** The exponential moving average of the weights has a decay of 0.9995 per step
  and starts from the weights at the end of epoch 1, so the initial weights never enter it. At 709
  to 886 steps per epoch, the average spans about 2.3 to 2.8 epochs. The network has no
  batch-normalisation buffers, so the weights are the whole state. The average runs over the weights
  along one training trajectory, as in [Polyak and Juditsky (1992)](https://doi.org/10.1137/0330046)
  and [Izmailov et al. (2018)](https://doi.org/10.48550/arXiv.1803.05407).
- **Cosine decay.** The decay follows [Loshchilov and Hutter
  (2017)](https://doi.org/10.48550/arXiv.1608.03983) without restarts. It is applied per optimiser
  step and ends at 2e-5 at the last step. The 8-epoch run ends where the stopping-window loss
  flattens, and the large-batch run matches arm B's number of optimiser steps with a 4e-3 rate
  (square-root scaling).
- **Refits and fits.** The refits are 2025-11-01, 2026-02-01, and 2026-05-01, as in experiments 666,
  742, and 743. The 420 fits are 120 each for the constant and cosine runs and 60 each for the other
  three. The refit of 2026-08-01 is left out because it forecasts only origins after the headline
  rows end.
- **Compute.** The fits took 15 to 88 s each on the GPU (the 8-epoch run was shortest) and 5.65
  GPU-process-hours in all, by `time_log.csv`, run as two processes.

### Measurement

- **Rows.** The headline rows are 434,600 daylight half-hours (sun above the horizon at the
  half-hour's midpoint) with valid time from 2025-11-01 to before 2026-07-01, in 18 blocks of 14
  days. A seed's forecast is its three refits' quantiles, sorted within the row, with the night set
  to zero. Observed power is the cleaned power, in points of capacity.
- **Scores.** CRPS is experiment 742's 11-level quantile score. The page also reports the nMAE of
  the median and the skill score against experiment 742's climatology, whose CRPS is 3.5709.
- **Contrasts.** R is the standard deviation (ddof 1) across seeds of single-seed CRPS, arm over arm
  B. Q is the square root of the mean over rows of the variance across seeds of q50, arm over arm B.
  D is the CRPS of the mean of seeds 0 to 19's quantiles, level by level and sorted, minus arm B's.
  d is the same change in the mean single-seed CRPS.
- **Intervals.** The intervals are bias-corrected and accelerated (BCa) intervals ([Efron
  (1987)](https://doi.org/10.1080/01621459.1987.10478410)) from 20,000 resamples of 14-day blocks and
  of seed indices, with the same indices for every arm, because seed k gives every arm the same
  initial weights and batch order. The level is 98.33%, a Bonferroni correction over the three
  primary arms. D uses 2,000 pre-drawn sets of 20 seeds from seeds 0 to 19.
- **Leads.** The scored rows pool leads from 12 hours to under 348 hours (0.5 to 14.5 days).
- **Checks script.** `e00746_checks.py` prints the per-refit changes and seed standard deviations,
  the per-refit last-epoch minus best-epoch stopping-window loss, a percentile interval for CL's R,
  the leave-one-farm-out range of R and D, and the seed standard deviation of experiment 699's
  per-seed scores, to `scores/checks_report.txt`.
- **Margin.** An arm is not worse when the upper ends of D and d are below +0.03 points of capacity,
  the margin the maintainer chose for this network in experiment 745.
- **Verdict.** The ordered rule is in the front matter. The descriptive arms, the 3-seed and 5-seed
  served forecasts, the Pitman-Morgan test, and the step statistic decide nothing.
- **Step statistic.** The step statistic is experiment 745's window-edge step excess at q50, copied
  from its `e00745_kinks.py` at commit `2a8cc12f2`, for the 20-seed served forecast and single
  seeds.

## Deviations

- **The GPU stop was raised from 6 to 7.5 GPU-process-hours.** The gate's fits took 49 to 76 s each,
  which projected 6.8 GPU-process-hours, and the ML experiment manager agreed to the higher stop.
  The run used 5.65 hours, so the change affected no result.
- **Q was defined as a root-mean-square.** The plan's first draft used the mean seed standard
  deviation. The plan was amended before any fit, and the ratio of mean standard deviations is
  printed beside Q (E 0.959, CL 0.826, K 0.806) without an interval.
- **The step grid ends at each trajectory's first and last forecast row.** The step statistic
  therefore uses slightly fewer knots than experiment 745 does.
- **D uses 20 seeds and R, Q, and d use 40.** D's seed draws are 2,000 sets of 20 from seeds 0 to
  19, because the other arms carry 20 seeds, while R, Q, and d use all 40.
- **The plan estimated about 4 GPU-process-hours, and the run used 5.65.** The fits took longer than
  experiment 743's, which the plan's estimate was based on.
- **The gate passed with a difference of exactly 0,** against a tolerance of 1e-5 of capacity.
- **Reviews.** A smoke test ran every phase before the full run. Two Opus code reviews and a re-check
  of the diff found problems that were fixed before the fits; two nits were deferred and none was rejected.

## Files

- `ml-experiments/00746-solar-seed-spread-training-settings/e00746_common.py`: the runs, arms, paths,
  and constants shared by the other scripts.
- `e00746_fit.py`: trains one run's fits and stores each arm's forecasts, network states, and
  per-epoch loss histories.
- `e00746_gate.py`: compares arm B's seeds 0 to 2 with experiment 742's stored arm IX forecasts and
  writes `gate.json`.
- `e00746_checks.py`: reads the fits and the history files, and writes `scores/checks_report.txt`
  with the numbers in the Checks list that the score report does not print.
- `e00746_steps.py`: experiment 745's window-edge step statistic, copied and extended.
- `e00746_score.py`: scores every arm and writes the score tables and the printed report.
- `e00746_charts.py`: draws the five figures.
- Experiment 742's modules `e00742_common`, `e00742_solar_fit`, `e00742_score`, `e00742_charts`, and
  `e00742_export`, imported and read only; see [experiment
  742](../00742-solar-backtest-with-interpolated-cloudiness/result.md).
- `run_e00746.sh`: runs the phases in order, each after its review marker exists.
- `data/ml-experiments/00746-solar-seed-spread-training-settings/fits/<arm>/`: one quantile table
  per refit and seed (written here).
- `.../models/<arm>/`: one network state file and its standardiser per fit (written here).
- `.../gate.json`: the gate's result, with the fingerprint of the constant run's fits (written here).
- `.../scores/`: `score_report.txt`, `primary.csv`, `absolute.csv`, `seed_scores.csv`,
  `best_epochs.csv`, `correlations.csv`, and `verdict.txt` (written here).
- `.../fits/<arm>/*.json`: one per-epoch loss history per fit (training and stopping-window losses,
  kept epoch).
- `.../logs/` and `.../review_markers/`: each phase's log, and one marker file per reviewed phase.
- `.../time_log.csv`, `.../run_log.txt`, and `.../charts/`: the phase log, the run log, and PNG
  renders of the figures (written here).
- `data/ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/solar_inputs/IX/` and
  `.../fits/IX/`: arm IX's inputs and stored fits, read only.
- Experiment 666's network code is imported from its folder under `ml-experiments/`, read only.
