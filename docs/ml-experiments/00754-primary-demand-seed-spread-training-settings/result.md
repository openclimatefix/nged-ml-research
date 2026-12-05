---
id: "00754"
slug: primary-demand-seed-spread-training-settings
title: >-
  Does a cosine learning-rate decay or a lower constant learning rate in pre-training make retrained
  copies of Primary substation neural net v1 agree more closely, and forecast demand better?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
status: finished
kind: other
protocol: demand-v2
date: 2026-12-04
size: >-
  Anything else. (1) Stores private per-seed quantile tables, network state files of all three
  training stages, and per-epoch loss histories in the data folder only, about 4 GB. (2) More than
  one design would test the hypothesis: the settings could act in pre-training, in the second stage,
  or in the fine-tune, and the brief's constant rate of 5e-4 is already the pre-training rate, so
  the plan fixes one translation of each setting and names the others. (3) Patches the training
  loop of experiment 574 inside the step-5 chain of experiments 677 and 704, whose callers cannot be
  named without searching. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract. Reviews, all Opus (maintainer rule of 2026-12-04): a plan review, a code review, a
  second code review of the fixed code if the first finds many problems, a smoke test, a results
  review that re-derives the headline numbers, a review of the write-up against the printed report,
  an audit if a trigger fires, and a prose review. Sonnet writes the code and the write-up.
hypothesis: >-
  Most of the seed-to-seed spread of Primary substation neural net v1 (experiment 677's step-5
  network with the two CAMS columns set to zero, as experiment 704's arm B and production PR 1707
  serve it) comes from its first training stage, which pre-trains every layer on ERA5 and CAMS rows
  at a constant learning rate of 5e-4 and keeps the epoch with the lowest validation loss. Replacing
  that constant rate, in pre-training only, by a cosine decay to 1% of the rate over the same 60
  epochs (arm CD, keeping the last epoch), or by a constant rate a quarter as large (arm LQ, 1.25e-4,
  keeping the best epoch), shrinks the standard deviation across seeds of single-seed CRPS within a
  monthly refit, without making the forecast worse, and improves CRPS.
prediction: >-
  Written before any fit. The control's within-refit seed standard deviation of single-seed CRPS is
  about 0.08 points of capacity at the six signed-MW Primaries (0.04 to 0.13) and 0.07 at the eight
  MVA-only Primaries (0.04 to 0.12). Ratios R of each arm's within-refit seed standard deviation to
  the control's, at each group: CD about 0.7 (0.45 to 1.0); LQ about 1.0 (0.7 to 1.4). Changes in
  mean single-seed CRPS, d: CD about -0.02 (-0.06 to +0.02); LQ about +0.05 (0.00 to +0.12),
  because a quarter rate leaves pre-training further from convergence within the same 60 epochs.
  Changes in the 20-seed served CRPS, D20: CD about -0.01 (-0.04 to +0.02); LQ about +0.04 (0.00 to
  +0.10). The last-epoch stage-1 validation loss of CD is below the control's best-epoch loss by
  0.002 to 0.010 nats; LQ's best-epoch loss is above the control's by 0.01 to 0.03 nats. The
  descriptive arm PF (pre-training fixed at the control's seed 0, later stages seeded) has R about
  0.4 (0.2 to 0.7), so most of the spread sits in pre-training. The window-edge step statistic of
  the served median moves by less than 0.05 points of capacity in every arm. The held-out 2026-08
  refit gives R and d of the same sign as the held-in refits for CD. Power, stated before the run: with
  20 seeds at 4 refits (76 degrees of freedom per arm), the 98.75% interval of R excludes 1 only when
  the observed R is below about 0.75 (0.69 if the seed scores are heavy-tailed), and the 98.75%
  half-width of d is about 0.05 points of capacity per group. Predicted verdict: `partly supported`
  through arm CD (spread shrinks at one group or both and the forecast is not worse), with
  `inconclusive` about as likely.
decision_rule: >-
  Headline rows: the half-hours with valid time before 2026-07-01 forecast by the monthly refits of
  2025-11-01, 2026-02-01, 2026-04-01, and 2026-06-01 (daily 12:00 UTC contract origins of the refit's
  own month, 672 half-hours of lead), read separately for the six signed-MW Primaries and the eight
  MVA-only Primaries; D15 and D18 are reported only. Seeds 0 to 19 for every arm at every held-in
  refit. A seed's single-seed CRPS at a refit is its mean 11-level quantile score over that refit's
  headline rows of the group. R_a,g is the square root of the mean over the 4 refits of the
  across-seed variance (ddof 1) of single-seed CRPS, arm a over the control, at group g. d_a,g is the
  change in mean single-seed CRPS (all headline rows of the group, pooled by rows). D20_a,g is the
  change in the CRPS of the 20-seed served forecast (the mean of seeds 0 to 19's quantiles, level by
  level, sorted within the row). Intervals: 20,000 resamples, each drawing 7-day blocks of origin
  days with replacement within each refit's month and 20 seed indices with replacement at each
  refit, with the same blocks and seed indices for every arm, because seed k gives every arm the
  same initial weights, lag-dropout masks, and first batch order. D20 pairs each block resample
  with one of 1,000 pre-drawn sets of 20 seed indices per refit, the same set in every arm.
  Intervals are bias-corrected and accelerated (BCa; acceleration from a jackknife over the 80
  refit-and-seed cells), on the log scale for R, two-sided at 98.75% (Bonferroni over 2 arms times
  2 groups). An arm shrinks the spread at a group when the upper end of R's interval is below 1. An
  arm is not worse at a group when the upper ends of the intervals of both d and D20 are below +0.05
  points of capacity (M). An arm improves CRPS at a group when the upper ends of both d and D20 are
  below 0 and the refit-level d is negative in at least 3 of the 4 refits. The smallest gain
  worth porting is any gain whose interval excludes zero, because the change is one learning-rate
  setting in the research training loop and adds no model, input, or pipeline step to production.
  M is 1.7% of the control's CRPS at the six and 1.3% at the eight, and about half the control's
  estimated within-refit seed standard deviation, so a loss inside M is smaller than the change a
  single monthly retraining already makes. Verdict, the first rule that applies: (a) `supported` if
  one candidate arm shrinks the spread at both groups, is not worse at both groups, and improves
  CRPS at one group or both; (b) `partly supported` if one candidate arm is not worse at both groups
  and either shrinks the spread or improves CRPS at one group or more, or if one candidate arm
  shrinks the spread at both groups without being shown not worse; (c) `refuted` if, for each
  candidate arm, the spread is shown to grow at a group (the lower end of R above 1) or the
  forecast is shown worse at a group (the lower end of d or of D20 above 0); (d) `not supported` if,
  for both candidate arms at both groups, R's interval lies within 0.8 to 1.25 and the intervals of d
  and D20 lie within -M to +M; (e) `inconclusive` otherwise. The 2026-08 refit (valid times
  2026-08-01 to 2026-09-14) is a held-out readout at 95%, labelled as such, and decides nothing. The
  pooled readings over the 14 Primaries, the 3-seed and 5-seed served CRPS, arm PF, the
  Pitman-Morgan test, the step statistic, the tails, and the winter and cold-night rows are
  descriptive and decide nothing.
benchmark: >-
  Arm C (control): Primary substation neural net v1 as trained by experiment 704's arm B (`drop`)
  chain, constant pre-training rate 5e-4, best epoch of at most 60, seeds 0 to 19. Seeds 0 to 2 at
  the four held-in refits are experiment 704's stored forecasts, if the replay gate passes; every
  other control seed is fitted here with the same code. Climatology and the manual heuristic of
  experiment 704's scorer, repeated once per seed, as reference rows.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  Within-refit seed standard deviation of single-seed CRPS, mean single-seed CRPS, CRPS of the
  3-seed, 5-seed, and 20-seed served forecasts, normalised MAE of the median, q01, q05, q95, and q99
  coverage and pinball loss, the root-mean-square seed standard deviation of q50, and the
  window-edge step statistic at q50, all in points of effective capacity, per group, at leads of
  0.5 hours to 14 days.
verdict: inconclusive
best_arm: >-
  No arm is shown better than the control. Arm CD (cosine decay of the pre-training rate from 5e-4 to
  5e-6 over 60 epochs, last epoch kept) is the only arm shown not worse than the control at both
  groups of Primaries: its 20-seed served CRPS differs from arm C's by -0.0003 [-0.0217, +0.0147]
  points of capacity at the six signed-MW Primaries and by -0.0016 [-0.0247, +0.0313] at the eight
  MVA-only Primaries (98.75% BCa intervals, 20 seeds, 4 refits). Arm C (constant 5e-4, best epoch)
  stays the recipe.
headline: >-
  The pre-registered verdict is `inconclusive`. Against the control (constant 5e-4), the ratio R of
  the within-refit seed standard deviation of single-seed CRPS is 0.921 [0.664, 1.138] (CD, a cosine
  decay from 5e-4 to 5e-6) and 0.710 [0.432, 1.223] (LQ, constant 1.25e-4) at the six signed-MW
  Primaries, and 1.176 [0.861, 1.965] (CD) and 1.110 [0.821, 1.814] (LQ) at the eight MVA-only
  Primaries (98.75% BCa intervals, 20 seeds per arm at each of 4 monthly refits). The change D20 in
  the CRPS of the 20-seed served forecast (lower is better) is -0.0003 [-0.0217, +0.0147] (CD) and
  +0.0032 [-0.0297, +0.0342] (LQ) at the six, and -0.0016 [-0.0247, +0.0313] (CD) and +0.0273
  [-0.0173, +0.1015] (LQ) at the eight, in points of capacity, against a control of 2.8439 and
  3.7556. The held-out 2026-08 refit (10 seeds, 95% intervals) decides nothing; it agrees with the
  held-in refits in direction for CD's spread ratio at both groups and for CD's CRPS change at the
  six only.
lessons: >-
  The cosine decay is as accurate as the constant rate and may be marginally better (single-seed d
  -0.0072 and -0.0076), but the experiment cannot tell it from no change in the seed spread (R 0.921
  and 1.176). A cut as large as the solar neural network's (R about 0.3 to 0.4) is ruled out for CD,
  and a ratio between about 0.6 and 1 is not resolved. The control's seed spread sits mostly in one
  refit (the within-refit standard deviation is 0.1128 at 2025-11 and 0.0206 at 2026-06 at the six)
  and in one or two Primaries within it, so each ratio reads a few heavy cells and the plan's 76
  degrees of freedom overstate the information. The constant 1.25e-4 rate left stage-1 validation
  loss 0.037 to 0.038 nats above the control's and raised CRPS at the 2025-11 refit by 0.1318 points
  at the eight, in every seed. Seeds 0 to 2, the three seeds production serves, are a lucky draw for
  the control: on seeds 0 to 2 CD and LQ are worse by 0.0085 and 0.0293 at the six, while over
  random 3-seed subsets CD and LQ are 0.0022 and 0.0017 better. Stages 2 and 3 carry 9% of the
  control's seed variance at the six and 40% at the eight (arm PF), so a pre-training change can
  only shrink part of the spread at the eight.
take_home_message: >-
  Changing the learning rate used to pre-train the demand neural network did not measurably change
  how closely copies retrained from different random starts agree, and it moved the forecast error
  by no more than about 0.03 percentage points of a substation's capacity for the cosine decay,
  while the lower constant rate could not be shown harmless at the eight substations metered only in
  MVA. The experiment rules out, for the cosine decay, a cut in the disagreement as large as the
  solar neural network's but cannot see a smaller cut, because most of the disagreement sits in one
  retraining month and one or two substations. Production keeps its recipe.
advice:
  - >-
    Do not expect a pre-training learning-rate change to shrink the demand network's seed spread as
    it did the solar network's: the cosine decay's ratio is 0.921 [0.664, 1.138] at the six and
    1.176 [0.861, 1.965] at the eight (headline-contrasts table, Figure 1).
  - >-
    Lead with the expected 3-seed served CRPS, the mean over random 3-seed subsets, and label seeds
    0 to 2 as one draw: on seeds 0 to 2 the cosine decay is 0.0085 worse at the six, and over random
    subsets it is 0.0022 better (absolute-scores table; audit finding 6).
  - >-
    Add refit months before adding seeds when measuring a seed spread: the control's within-refit
    standard deviation is 0.1128 at 2025-11 and 0.0206 at 2026-06 at the six, so a few
    seed-Primary-refit cells decide each ratio, and a 40-seed top-up of about 8 GPU-process-hours
    would very likely stay inconclusive (Checks, the concentration of the spread).
  - >-
    Do not lower the constant pre-training rate to 1.25e-4: stage-1 validation loss is 0.037 to
    0.038 nats above the control's, and CRPS at the 2025-11 refit is 0.1318 points worse at the
    eight in every seed (Checks, LQ at 2025-11).
  - >-
    Before scoring any demand-network forecast of valid times after 2026-07-01 at the signed-MW
    Primaries, inspect the lower tail of the Primary labelled D14: in the held-out refit 58% of its
    observed half-hours lie below q01 in every arm (Checks, the held-out lower tail).
  - >-
    Expect the seed spread at the eight MVA-only Primaries to survive any change to pre-training
    alone: with pre-training fixed at one seed, stages 2 and 3 still carry 40% of the seed variance
    there, against 9% at the six (Checks, arm PF).
production_status: not-for-production
adopted_in: none
---
**Changing the learning rate used to pre-train Primary substation neural net v1, the demand neural
network production serves, did not measurably change how much retrained copies of that neural
network disagree. A cosine decay of the rate from 5e-4 to 5e-6 changed the forecast error by no more
than about 0.03 points of capacity either way, and a constant rate of 1.25e-4, a quarter of
production's 5e-4, could not be shown harmless at the eight MVA-only Primaries.** A point of
capacity is 1% of a Primary substation's effective capacity. The experiment rules out, for the
cosine decay, a cut in the disagreement as large as the cut that the same change gave the solar
neural network in [experiment 746](../00746-solar-seed-spread-training-settings/result.md), where
the ratio of the spread to the spread of the unchanged recipe was about 0.3 to 0.4. The experiment
cannot resolve a spread ratio between about 0.6 and 1 for the cosine decay, or between about 0.43
and 1 for the lower constant rate at the six signed-MW Primaries, because most of the control's
disagreement sits in one retraining month and one or two substations. The verdict is `inconclusive`.
Production keeps its recipe, and nothing changes now.

**We asked whether two learning-rate settings for the first training stage make retrained copies of
Primary substation neural net v1 agree more closely, and forecast demand better.** Primary
substation neural net v1 is the neural network that production serves for 16 Primary substations,
and its first stage pre-trains every layer on estimates of past weather (ERA5 and CAMS). A seed is
the number that sets a network's initial weights, its dropout masks, and the order of its training
batches. Two copies trained with different seeds on the same data forecast differently by chance,
and the size of that difference is the seed spread. The control (arm C) pre-trains at a constant
learning rate of 5e-4 and keeps the epoch with the lowest validation loss. Arm CD decays the rate
from 5e-4 to 5e-6 over the same 60 epochs and keeps the last epoch, as the cosine schedule of
[Loshchilov and Hutter (2017)](https://doi.org/10.48550/arXiv.1608.03983) does. Arm LQ holds the
rate constant at 1.25e-4, a quarter of the control's.

**We retrained each arm with 20 seeds at each of 4 monthly refits, measured the spread and the
accuracy with intervals, and checked a fifth refit whose forecasts lie in the held-out period.** The
accuracy measure is the continuous ranked probability score (CRPS), the error of a probabilistic
forecast, in points of capacity, where a lower number is better. The spread measure is R, the ratio
of an arm's seed standard deviation of single-seed CRPS to the control's, pooled over the four
refits (a value below 1 means the copies agree more closely). The six signed-MW Primaries are the
Primaries that NGED meters in signed active power, in megawatts (MW), apart from D15 and D18, which
are reported only. The eight MVA-only Primaries are metered only in apparent power, in
megavolt-amperes (MVA). The two groups are read separately, and the Method section defines every
other term.

**The pre-registered verdict is `inconclusive`, by rule (e) of the pre-registered decision rule,
which applies when no earlier rule does.** Arm CD is shown not worse than the control at both groups
(the upper ends of the intervals of the change in single-seed CRPS d and of the change D20 in the
20-seed served CRPS are below +0.05 points of capacity), but it neither shrinks the spread (the
upper ends of R's intervals are 1.138 and 1.965) nor improves CRPS (the upper ends of the intervals
of d are above 0). Arm LQ fails the not-worse test at the eight, because the upper ends of its
intervals of d and D20 are +0.0927 and +0.1015. No arm is shown worse, and no interval of R lies
above 1. The predicted verdict was `partly supported` through arm CD, with `inconclusive` about as
likely.

## What the experiment rules out and what it cannot resolve

- **Rules out:** a cut in the seed spread by the cosine decay as large as the cut in the solar
  neural network's seed spread. The interval of R for CD reaches down only to 0.664 at the six and
  to 0.861 at the eight.
- **Cannot resolve:** a spread ratio between about 0.6 and 1 for CD (about 0.43 and 1 for LQ at the
  six), and a CRPS change smaller than about 0.03 points of capacity at the six (and about 0.06 at
  the eight for LQ). The plan's power statement said an observed R below about 0.75 would exclude 1,
  and LQ's R of 0.710 at the six still has an upper end of 1.223.
- **Seeds 0 to 2 are a lucky draw for the control.** Production serves the mean of seeds 0, 1, and
  2. On those seeds the control's served CRPS is lower than CD's and LQ's at both groups. Over
  random 3-seed subsets, CD's expected served CRPS is lower than the control's at both groups, and
  so is LQ's at the six (the absolute-scores table below).
- **A top-up would not settle the verdict.** The audit's simulation puts a top-up to 40 seeds per
  arm per refit, about 240 fits and 8 GPU-process-hours, very likely still `inconclusive`. More
  refit months would add more information than more seeds, because the spread concentrates in single
  refits.
- **What the next experiment should answer:** whether any pre-training change shrinks the demand
  network's seed spread when measured over more refit months, such as 2025-12, 2026-01, 2026-03, and
  2026-05 at 20 seeds, and whether the stages after pre-training (40% of the variance at the eight)
  need a change of their own.

## The headline contrasts

![Figure 1: spread ratio and CRPS change of each arm against the control.](intervals.svg)

**Figure 1 shows every interval reaching across no change, so no contrast resolves.** Orange bars
are the four held-in refits (98.75% interval); blue bars are the held-out 2026-08 refit (95%
interval, 10 seeds). The first two panels are R, the middle two are d, and the last two are D20. The
table gives the held-in numbers with the refit-level d, which counts the refits in which the arm
lowered mean single-seed CRPS.

| Arm | Group | R, spread ratio (below 1: copies agree more) | d, change in mean single-seed CRPS | D20, change in 20-seed served CRPS | d at each refit (2025-11, 2026-02, 2026-04, 2026-06) |
|---|---|---|---|---|---|
| CD | six signed-MW | 0.921 [0.664, 1.138] | -0.0072 [-0.0282, +0.0071] | -0.0003 [-0.0217, +0.0147] | -0.0171, -0.0003, -0.0056, -0.0047 |
| CD | eight MVA-only | 1.176 [0.861, 1.965] | -0.0076 [-0.0325, +0.0302] | -0.0016 [-0.0247, +0.0313] | -0.0164, -0.0089, -0.0077, +0.0055 |
| LQ | six signed-MW | 0.710 [0.432, 1.223] | -0.0096 [-0.0437, +0.0192] | +0.0032 [-0.0297, +0.0342] | -0.0304, -0.0093, -0.0018, +0.0068 |
| LQ | eight MVA-only | 1.110 [0.821, 1.814] | +0.0141 [-0.0315, +0.0927] | +0.0273 [-0.0173, +0.1015] | +0.1318, -0.0323, -0.0604, +0.0139 |

**Held-out readout, labelled as such: every scored valid time of the 2026-08 refit lies after
2026-07-01, the period the project keeps for a finalist, so these rows decide nothing.** The
intervals are at 95%, with 10 seeds at one refit. Numbers are in the same units and read R, d, and
D (the same change as D20, here over 10 seeds):

- **CD, six:** R 0.677 [0.304, 2.096], d -0.0128 [-0.0758, +0.0475], D -0.0086 [-0.0739, +0.0527].
- **CD, eight:** R 1.082 [0.681, 1.742], d +0.0095 [-0.0144, +0.0338], D +0.0117 [-0.0118, +0.0359].
- **LQ, six:** R 0.838 [0.270, 3.215], d +0.0404 [-0.0527, +0.1160], D +0.0473 [-0.0460, +0.1253].
- **LQ, eight:** R 0.885 [0.443, 1.785], d +0.0046 [-0.0350, +0.0522], D +0.0095 [-0.0296, +0.0534].
- **Agreement with the held-in refits:** the sign of CD's R matches at both groups, and the sign of
  CD's d matches at the six only. The prediction that CD's R and d would share the held-in sign
  therefore holds for R and half-holds for d.

## Absolute scores

**Every arm's CRPS is about 2.8 to 2.9 points at the six and about 3.75 to 3.85 at the eight, and
averaging more seeds lowers the score by far more than any arm changes it.** The table gives the
mean CRPS over the held-in headline rows (447,109 half-hours at the six and 596,143 at the eight,
from `per_arm.csv`), of a single seed, of the expected served forecast over random subsets of 3, 5,
and 10 seeds from seeds 0 to 19, and of all 20 seeds. The "seeds 0 to 2" column is the served
forecast the production bundle's three seeds give.

| Group | Arm | 1 seed | Seeds 0 to 2 (one draw) | 3 seeds, expected | 5 seeds, expected | 10 seeds, expected | 20 seeds |
|---|---|---|---|---|---|---|---|
| six | C | 2.9157 | 2.8540 | 2.8664 | 2.8558 | 2.8496 | 2.8439 |
| six | CD | 2.9085 | 2.8625 | 2.8642 | 2.8539 | 2.8482 | 2.8437 |
| six | LQ | 2.9060 | 2.8833 | 2.8647 | 2.8564 | 2.8501 | 2.8471 |
| eight | C | 3.8502 | 3.7693 | 3.7846 | 3.7721 | 3.7587 | 3.7556 |
| eight | CD | 3.8426 | 3.7964 | 3.7804 | 3.7692 | 3.7551 | 3.7540 |
| eight | LQ | 3.8643 | 3.7979 | 3.8059 | 3.7978 | 3.7836 | 3.7829 |

**The normalised mean absolute error of the median forecast moves in the same direction as CRPS in
every contrast.** For the single-seed mean at the six the normalised MAE is 5.2198 (C), 5.2108 (CD),
and 5.2075 (LQ), and at the eight 6.9297, 6.9171, and 6.9731. For the 20-seed served median the
normalised MAE is 5.1175, 5.1154, and 5.1202 at the six, and 6.7724, 6.7662, and 6.8340 at the eight
(points of capacity).

**The seed spread of each arm, in points of capacity, is the root mean square over the 4 refits of
the standard deviation across 20 seeds of single-seed CRPS.**

| Group | Arm | Within-refit seed SD (root mean square over 4 refits) | The same, pooled over refits as experiment 746 did | Root-mean-square seed SD of q50 |
|---|---|---|---|---|
| six | C | 0.0671 | 0.0396 | 1.410 |
| six | CD | 0.0618 | 0.0326 | 1.361 |
| six | LQ | 0.0477 | 0.0224 | 1.309 |
| eight | C | 0.0811 | 0.0392 | 2.628 |
| eight | CD | 0.0954 | 0.0476 | 2.553 |
| eight | LQ | 0.0899 | 0.0502 | 2.613 |

**The control beats both reference forecasts at every refit.** Climatology and the manual heuristic
come from experiment 704's scorer. The table gives the mean single-seed CRPS over 20 seeds of the
control, and each reference's CRPS.

| Refit | six: C | six: climatology | six: manual heuristic | eight: C | eight: climatology | eight: manual heuristic |
|---|---|---|---|---|---|---|
| 2025-11 | 2.9979 | 4.2244 | 4.2083 | 3.6458 | 5.1095 | 4.8036 |
| 2026-02 | 3.1327 | 4.1702 | 3.6626 | 3.7571 | 5.0203 | 4.3151 |
| 2026-04 | 3.0035 | 4.4820 | 3.5751 | 4.4810 | 6.0947 | 5.1673 |
| 2026-06 | 2.4299 | 3.5565 | 3.0135 | 3.4087 | 5.2953 | 4.0247 |

## Where the seed spread sits

![Figure 2: each seed's single-seed CRPS, by arm and refit.](seed_crps.svg)

**Figure 2 shows that the 2025-11 refit holds the widest spread, and that arm LQ sits above the
others at the eight in that refit.** Each dot is one seed's mean CRPS over the refit's headline
rows. The control's within-refit seed standard deviation at the six is 0.1128, 0.0520, 0.0466, and
0.0206 points at the four refits, and at the eight 0.1329, 0.0462, 0.0696, and 0.0405.

![Figure 3: the 20 seeds' day-ahead median forecasts of each arm on one winter day and one summer day.](q50_fan.svg)

**Figure 3 shows the 20 seeds' medians on one winter day and one summer day at one signed-MW
Primary, and the seeds agree closely in every arm.** The Primaries labelled D9 (winter) and D5
(summer) and the days were chosen from arm C alone, as the Primary-and-day pair whose day-ahead CRPS
is closest to the median day-ahead CRPS of all such pairs, so the choice cannot favour an arm. The
width of each fan is the seed disagreement. A difference in width between arms is hard to see by
eye.

![Figure 4: the day-ahead forecast of the 20-seed average of each arm, with the observed power.](day_ahead.svg)

**Figure 4 shows the served day-ahead forecast of each arm for the same two days, against observed
power.** The line is the median, the dark band is the 50% interval, and the light band is the 90%
interval. The three arms' forecasts look alike.

![Figure 5: the 14-day forecast of the 20-seed average of each arm, with the observed power.](horizon.svg)

**Figure 5 shows one summer forecast over its whole 14-day horizon, where the bands widen with the
lead and the three arms are hard to tell apart.**

![Figure 6: the CRPS of the served forecast against the number of seeds averaged.](served_vs_seeds.svg)

**Figure 6 shows that averaging seeds lowers CRPS faster than any arm does.** At the six, averaging
20 seeds instead of 1 lowers the control's CRPS from 2.9157 to 2.8439 (0.0718 points). At the eight,
LQ stays above the other two arms at every number of seeds.

![Figure 7: arm PF's seed spread beside arm C's at the two refits where arm PF ran.](pf_spread.svg)

**Figure 7 shows that fixing the pre-training weights removes most of the spread at the six and
about a third of the standard deviation at the eight.** Arm PF (descriptive) starts every seed from
arm C's seed-0 pre-trained weights, so its spread is what stages 2 and 3 add alone. Over seeds 0 to
9 at 2025-11 and 2026-04, the PF standard deviation is 0.0295 at the six against 0.0977 for arm C
(ratio 0.302, so stages 2 and 3 carry 0.091 of the variance), and 0.0792 against 0.1247 at the eight
(ratio 0.635, so stages 2 and 3 carry 0.403).

![Figure 8: training and validation loss per epoch, by stage.](losses.svg)

**Figure 8 shows the training and validation loss per epoch, stages 1 to 3 for arms C and CD and
stage 1 for arm LQ, for seeds 0 to 2 at the 2026-04 refit.** The orange dot marks the epoch kept.
Arm C keeps an epoch near the 60-epoch cap in stage 1, arm CD ends on the last epoch by design, and
arm LQ's validation loss is nearly flat by epoch 60 and runs all 60 epochs. In stage 3 the
validation loss is lowest within the first few epochs.

## Tails, the median, and the slices

**The 20-seed served forecast is too narrow in the tails in every arm, and the arms differ little.**
The held-in table gives the share of headline half-hours below q01 and q05 and above q95 and q99 (a
calibrated forecast gives 1%, 5%, 5%, and 1%) and the pinball loss of each of those quantiles, in
points of capacity.

| Group | Arm | Below q01 | Below q05 | Above q95 | Above q99 | Pinball q01 | Pinball q05 | Pinball q95 | Pinball q99 |
|---|---|---|---|---|---|---|---|---|---|
| six | C | 2.01% | 7.94% | 6.46% | 1.49% | 0.1716 | 0.6340 | 0.7287 | 0.1931 |
| six | CD | 2.04% | 7.88% | 6.29% | 1.46% | 0.1722 | 0.6341 | 0.7299 | 0.1940 |
| six | LQ | 2.15% | 7.74% | 6.36% | 1.54% | 0.1747 | 0.6330 | 0.7336 | 0.1960 |
| eight | C | 2.07% | 7.90% | 7.37% | 2.07% | 0.2185 | 0.8244 | 0.9738 | 0.2637 |
| eight | CD | 2.17% | 8.02% | 7.13% | 1.92% | 0.2189 | 0.8275 | 0.9687 | 0.2594 |
| eight | LQ | 2.44% | 8.39% | 6.88% | 1.81% | 0.2204 | 0.8346 | 0.9692 | 0.2598 |

**The avoidable-curtailment cost at the six signed-MW Primaries, from the 3-seed served forecast
(seeds 0 to 2, a limit of 0.9 of the scaled capacity), is £539,892 for C, £576,811 for CD, and
£662,946 for LQ.** The cost uses 5,616 half-hours per Primary (5,607 at one Primary). The Primary
labelled D14 contributes £128,332, £151,993, and £229,316. The cost rests on seeds 0 to 2, which are
one draw for the control (above), so it is descriptive.

![Figure 9: CRPS change against the control on winter and cold-night rows.](slices.svg)

**Figure 9 shows that both candidate arms score lower on cold nights, with a larger change at the
eight, and that the winter rows move less.** The winter rows are the valid times in local December
to February (112,896 half-hours at the six and 150,528 at the eight). The cold-night rows are the
half-hours with the sun more than 5 degrees below the horizon and an ERA5 temperature of 3 degrees
Celsius or below (20,831 and 19,770 half-hours). The table gives the change against the control, in
points of capacity (negative is better), for the mean single seed and for the 20-seed served
forecast.

| Group | Rows | CD single seed | CD served | LQ single seed | LQ served |
|---|---|---|---|---|---|
| six | winter | -0.0042 | +0.0055 | +0.0023 | +0.0186 |
| six | cold nights | -0.0190 | -0.0107 | -0.0460 | -0.0265 |
| eight | winter | -0.0208 | -0.0100 | -0.0203 | +0.0022 |
| eight | cold nights | -0.0783 | -0.0601 | -0.0818 | -0.0439 |

**Arm LQ is worse at the eight in the first week of lead.** The change in the 20-seed served CRPS at
the eight is +0.0603 at leads of 0 to 1 days, +0.0554 at 1 to 3 days, +0.0377 at 3 to 7 days,
+0.0167 at 7 to 10 days, and -0.0003 at 10 to 14 days. Arm CD's change at the eight is +0.0166,
+0.0139, +0.0064, -0.0079, and -0.0187 over the same bands.

![Figure 10: the window-edge step of the median forecast, by arm, over the held-in rows.](steps.svg)

**Figure 10 shows that no arm changes the step at the edges of the forecast windows by more than
0.024 points of capacity.** The step statistic, from experiment 745, measures the extra kink in q50
at the clock times where the ensemble weather forecast's 3-hour steps (up to 144 hours after the
run) or 6-hour steps begin and end, beyond the kink at the clock times in between, which are not
step edges. Each 3-hour or 6-hour step is one window. The pre-registered bound was 0.05 points. The
largest difference from arm C is 0.0233 (LQ, mean over single seeds, 6-hour windows at the eight).

## Checks

- **Median minus mean forecast, per Primary.** The median minus the mean of the 20-seed served
  forecast runs from -0.083 to -1.518 points of capacity across the 14 headline Primaries of arm C.
  The two other arms differ from arm C by at most 0.12 points at any Primary. The gaps are nearly
  identical across arms, so no arm shifts the median relative to the mean. The Primaries with the
  largest gaps (about -1.5 points) have right-skewed quantile distributions.
- **Error of the median beside the quantile-score contrasts.** The normalised MAE of the median
  moves in the same direction as CRPS in every contrast, for example CD at the six -0.0090 for the
  single-seed mean (5.2108 against 5.2198) beside CRPS -0.0072, and LQ at the eight +0.0434 (6.9731
  against 6.9297) beside +0.0141. The audit trigger for a quantile score and a median error that
  disagree did not fire.
- **Replay gate (disclosed in Deviations).** The gate failed on the quantile tolerance only, so arm
  C refitted seeds 0 to 2 at all four held-in refits, and the refitted control reproduces experiment
  704's stored 3-seed served CRPS (`score/scores_long.csv` of experiment 704: 2.8540 and 3.7693).
- **Dropped half-hours.** The contract rows without cleaned truth were 0 (0.00%), 29 (0.01%), 811
  (0.25%), and 196 (0.08%) at the four refits, and 40,320, 37,632, 40,320, and 30,912 rows of D15
  and D18, which are reported only, were left out of the headline rows.
- **Stage-1 validation loss against the prediction.** The plan predicted that CD's last-epoch loss
  would lie 0.002 to 0.010 nats below the control's best-epoch loss. CD's last-epoch loss lies
  0.0074 to 0.0087 nats above the control's at the four held-in refits (0.0106 at the held-out
  2026-08 refit; for example 0.25496 against 0.24760 at 2025-11), yet CD's CRPS is equal or slightly
  better. LQ's best-epoch loss is 0.037 to 0.038 nats above the control's at the four held-in
  refits, against a predicted 0.01 to 0.03. The control's last epoch is 0.00282 to 0.00350 nats
  worse than its best at the held-in refits.
- **Arm PF.** The ratios 0.302 and 0.635 lie inside the predicted 0.2 to 0.7, so most of the spread
  sits in pre-training at the six, and 40% of the variance sits in stages 2 and 3 at the eight.
- **Pairing of the arms' seeds.** The plan assumed no gain from pairing, after a correlation of
  -0.26 in experiment 746. The within-refit correlation of per-seed CRPS with the control is +0.761
  (CD, six), +0.708 (CD, eight), +0.353 (LQ, six), and +0.531 (LQ, eight). The Pitman-Morgan test of
  equal variance (descriptive) gives p 0.265, 0.045, 0.001, and 0.281. LQ's p of 0.001 at the six
  sits beside a 7-day-block interval for R of [0.432, 1.223], so the seed-only test and the interval
  that also resamples days disagree. The audit finds that the day-block part of the resample adds
  the width.
- **Leave-one-Primary-out.** R crosses 1 in all four arm-and-group cells when one Primary is left
  out. For CD at the six, R rises from 0.921 to 1.050 with D10 left out and to 1.012 with D11 left
  out. For CD at the eight, R falls from 1.176 to 0.794 with D22 left out. For LQ at the six, R
  rises from 0.710 to 1.139 with D10 left out. The checks report prints Primaries by position, and
  the D labels here come from the audit.
- **Interval method.** The 14-day-block BCa intervals and the percentile intervals agree with the
  7-day BCa intervals to within about 0.35 at the upper end of R, and none changes a reading (for
  example CD at the eight, R upper end: 7-day BCa 1.9652, percentile 1.6167, 14-day BCa 1.9937).
- **Held-out lower tail at D14.** At 2026-08 the six-group served q01 coverage is 13.9% (C), 13.4%
  (CD), and 13.9% (LQ), and q05 coverage 27.1%, 26.7%, and 27.3%, against 1% and 5% nominal. The
  audit traces this to the Primary labelled D14: 58% of its observed half-hours lie below q01 and
  the median bias is -8.8 points of capacity, every week from 2026-07-27 to 2026-09-14, which
  suggests a change of level or configuration after the training window. The break is shared by
  every arm, so no contrast moves, and the held-out six-group readout is dominated by the D14 break.
  The D14 tail is a check, not a contrast.

### Triggers and the audit

**One audit trigger fired fully and two partly, and an Opus audit re-derived every headline number
with its own code and agrees that `inconclusive` is the right verdict.** The audit report is
`data/ml-experiments/briefs/754_results_audit.md`. The scorer's functions were not used. The
triggers: the control did not fail (no); the result contradicts its prediction (partly: CD's R at
the eight is 1.176 against a predicted 0.45 to 1.0, and CD's stage-1 loss moved the wrong way); the
quantile score and the median error disagree (no); a leave-one-Primary-out sign flips (yes, above);
a nested arm beats its container (does not apply); the interval widths differ from a sister
experiment (partly, in line with experiment 746 but 1.7 to 1.9 times as wide as the plan's power
statement assumed); a later design depends on the result (low). Findings and triage:

- **1, the concentration of the spread (accepted, written up).** The 2025-11 refit carries 71% (six)
  and 67% (eight) of the control's pooled seed variance, and leaving it out moves LQ's R at the six
  from 0.71 to 1.11, LQ's at the eight from 1.11 to 0.74, and CD's at the six from 0.92 to 1.08. The
  control's seed SD of CRPS within 2025-11 is dominated by D10 at the six (0.58 points) and D22 at
  the eight (0.95). Each ratio therefore reads a few heavy seed-Primary-refit cells.
- **2, the optimistic power statement (accepted).** The 98.75% intervals reach further from R than
  the plan's 0.75 rule assumed, because of the concentration in finding 1 and heavier tails.
- **3, paired seeds (accepted).** The correlations above contradict the plan's assumption. The
  scorer pairs seeds across arms, so its intervals are valid.
- **4, the stage-1 loss prediction (accepted).** Reported above.
- **5, LQ's refit-level d of +0.1318 at the eight and 2025-11 (accepted).** The shift is common to
  every seed: the median difference is +0.130, and removing the worst seed leaves +0.116. The shift
  comes from D4 (+0.60 points, in every seed) and D19 (+0.45), while LQ is better at D2, D8, and
  D21. More seeds would not remove the shift, and the shift is why LQ fails the not-worse test at
  the eight.
- **6, seeds 0 to 2 are a lucky draw (accepted; the absolute-scores table labels seeds 0 to 2 as one
  draw).** On seeds 0 to 2, CD is worse than C by +0.0085 (six) and +0.0271 (eight) and LQ by
  +0.0293 and +0.0286. Over random 3-seed subsets CD's change is -0.0022 and -0.0042, and LQ's is
  -0.0017 and +0.0213.
- **7, the held-out D14 tail (accepted, in Checks).** The audit flagged the D14 tail to the ML
  experiment manager.
- **8, the replay gate (accepted as a nit).** Seed 1's largest quantile difference was 1.06e-3 of
  capacity against 5e-4, and its CRPS difference 7.8e-6 points against 1e-4. No contrast depends on
  the stored files.
- **9, labelling nits (accepted).** The page uses D labels where the audit supplied them. The checks
  report prints a +0.000 median-minus-mean for D15 and D18, which are not headline rows. The
  curtailment file also carries a 0.5 limit, which the plan does not use, and the page quotes 0.9
  only.

## What production would change if a candidate had won

**A win would have changed the research training recipe and the weights of the next bundle, and no
production code. Nothing changes now, and `production_status` is `not-for-production`.** Production
computes the forecast from an exported bundle and never trains. Had arm CD won, stage 1 of each
monthly refit in the research chain (experiments 704 and 705) would have used a per-step cosine
decay from 5e-4 to 5e-6 over 60 epochs of 20% of the rows, with no early stopping and the last epoch
kept. The next bundle export would then have carried new weights for seeds 0, 1, and 2. The inputs,
the architecture, stages 2 and 3, the seed count, the bundle format, and production's
`substation_demand_forecaster` package would have stayed as they are.

## Method

### Architecture

- **The network is Primary substation neural net v1:** [experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md)'s step-5
  network with its two CAMS columns set to zero, as [experiment
  704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md)'s arm B (`drop`) and
  production serve it. It forecasts the 11 quantiles q01 to q99 of 16 Primaries, up to 14 days
  ahead.
- **Inputs, unchanged in every arm:** the ensemble means and spreads of 7 variables from the 00 UTC
  ECMWF ensemble run of the origin's day; the day lag and the week lag of cleaned power; the 12 live
  thermal-lag and solar-gain columns of [experiment
  437](../00437-neural-demand-thermal-lag-solar-gain-and-tariff-feature-bundles/result.md); and
  calendar columns. The two CAMS columns are 0 in every row and every stage.
- **Training stages, as in experiment 574's recipe:** all with AdamW (weight decay 1e-3), batches of
  8,192 rows, 20% of the rows per epoch, gradient clipping at 1.0, at most 60 epochs, and early
  stopping with patience 8 on held-out weeks. Stage 1 pre-trains every layer on ERA5 and CAMS rows
  (7.7 million rows at the 2026-04 refit). Stage 2 freezes the weather and date-time encoders and
  trains a fresh mixer whose initial weights come from seed 12345 for every seed, at 5e-4 for the
  mixer and 2e-4 for the lag encoder and the output offset. Stage 3 fine-tunes from the stage-2
  weights at 2e-4 with 90-day recency weights and the injected load shifts of [experiment
  581](../00581-robust-multiweek-lag-encoder-x3/result.md). [Experiment
  731](../00731-step-5-recency-and-injection-ablations-monthly-refits/result.md) found that early
  stopping keeps epoch 1 in 72% of the fine-tunes, which is why no arm changes stage 3.
- **No look-ahead:** every input with a valid time is known at the 09:00 UTC native origin. The
  ECMWF ensemble run is issued at least 9 hours before the origin, the power lags are at least 24
  hours older, and a test copied from experiment 731 asserts the run time from the ensemble summary
  files for every origin of the five refits. Pre-training rows (ERA5 and CAMS) are training data
  only, and `pretrain_wt` asserts that their latest valid time is at least 3.5 hours before the
  refit.
- **The arms differ only in stage 1:** arm C (control) uses a constant 5e-4, best epoch of at most
  60. Arm CD decays the rate per optimiser step from 5e-4 to 5e-6 over 60 epochs, with no early
  stopping, and keeps epoch 60. Arm LQ uses a constant 1.25e-4, best epoch of at most 60, patience
  8. Arm PF (descriptive) copies arm C's seed-0 stage-1 weights under every seed's name and runs
  stages 2 and 3 with seeds 0 to 9.

### Training regime

- **Training data:** the 16 Primaries' cleaned power, with the `substation_zero` half-hours dropped
  and every D15 and D18 row before 2025-03-01 cut in training, lags, inference, and scoring.
- **Refits:** monthly, with the cut-off at 00:00 UTC on the first day of the month. The four held-in
  refits are 2025-11, 2026-02, 2026-04, and 2026-06, the refits at which experiment 704 stored the
  production recipe's forecasts. The held-out refit is 2026-08.
- **Seeds:** 0 to 19 for every arm at every held-in refit, 0 to 9 for every arm at 2026-08, and 0 to
  9 for arm PF at 2025-11 and 2026-04. Seed k gives every arm the same initial weights, lag-dropout
  masks, and first batch order.
- **Compute:** every fit used a GPU process, with 12.37 GPU-process-hours summed from the `GPU`
  lines of `time_log.csv`, against a stop line of 14 hours (Deviations). The plan ran each process
  under a 16 GB memory cap with one BLAS thread.
- **Code:** a copy of experiment 574's `train` adds a schedule (constant or cosine per optimiser
  step), a keep rule (best or last), and a per-epoch history, and a self-test shows that the
  constant, best-epoch setting returns weights bit-identical to experiment 574's. Every fitted
  network of all three stages is saved with its loss history.

### Measurement

- **Headline rows:** the half-hours with valid time before 2026-07-01 forecast by the four held-in
  refits, from the daily 12:00 UTC contract origins of each refit's month, at 672 half-hours of lead
  (14 days). The six signed-MW and the eight MVA-only Primaries are read separately. D15 and D18 are
  reported only. The row set is `backtest_year_2025_11_to_2026_10_daily_12utc`, with 447,109 and
  596,143 rows at the two groups.
- **Metrics:** CRPS as the mean 11-level quantile score, in points of capacity, per seed and per
  refit; R, the square root of the mean over the 4 refits of the across-seed variance (ddof 1) of
  single-seed CRPS, arm over control; d, the change in mean single-seed CRPS; D20, the change in the
  CRPS of the 20-seed served forecast (the mean of seeds 0 to 19's quantiles, level by level, sorted
  within the row). The normalised MAE of the median, tail coverage and pinball loss, the winter and
  cold-night slices, and experiment 745's window-edge step statistic (adapted to demand) are
  descriptive.
- **Intervals:** 20,000 resamples, each drawing 7-day blocks of origin days with replacement within
  each refit's month and 20 seed indices with replacement at each refit, the same for every arm.
  D20 pairs each block resample with one of 1,000 pre-drawn sets of 20 seed indices per refit.
  Intervals are bias-corrected and accelerated, on the log scale for R, two-sided at 98.75%
  (Bonferroni over 2 arms times 2 groups). The held-out refit uses 95%.
- **Decision rule:** an arm shrinks the spread when the upper end of R's interval is below 1; it is
  not worse when the upper ends of d's and D20's intervals are below +0.05 points of capacity (1.7%
  of the control's CRPS at the six and 1.3% at the eight); it improves CRPS when both upper ends are
  below 0 and d is negative in at least 3 of the 4 refits. The smallest gain worth porting is any
  gain whose interval excludes zero, because the change is one learning-rate setting. The verdict is
  the first rule that applies in the front matter.
- **References:** climatology and the manual heuristic of experiment 704's scorer.
- **Not reported:** the four load-shift scenarios, because no arm changes the injected shifts or the
  lag inputs. The few-fold screen was not run, because the four held-in refits are already the
  smallest set of refits that has a stored control.

### Reviews

- **Opus reviews ran in this order:** a plan review through a planning agent; a code review with 14
  findings, of which 13 were fixed and 1 was partly rejected; a re-check of the fixes, which cleared
  the code after finding A was fixed; a smoke review, which cleared the gate phase; and the results
  audit above. A review of this write-up against the printed report and a prose review follow in the
  pull request.

## Deviations

- **Arm LQ is a constant 1.25e-4, a factor of 4 below the control's 5e-4, because the demand
  network's pre-training rate is already 5e-4.** The brief's constant rate of 5e-4 would have been
  the control itself. The factor of 4 is the ratio experiment 746 tested (2e-3 to 5e-4). The literal
  reading, 5e-4 in stages 2 and 3, is not run.
- **The replay gate failed on the quantile tolerance only.** Seed 1's largest quantile difference
  from experiment 704's stored forecast was 1.06e-3 of capacity, against a tolerance of 5e-4, and
  its CRPS difference was 7.8e-6 points, against 1e-4. As pre-registered, arm C refitted seeds 0 to
  2 at all four held-in refits, and the stored files are a reference row.
- **The GPU stop line was raised from 10.5 to 14 hours.** The measured stage-1 time was 101 seconds
  per seed, against 77 seconds in experiment 704, and the smoke review flagged the estimate. The run
  used 12.37 GPU-process-hours.
- **Twenty seeds per arm.** The ML experiment manager declined the brief's 40 seeds.
- **The 2026-08 refit is a held-out readout.** All its scored valid times lie after 2026-07-01, so
  its numbers carry the label "held-out", use 95% intervals, and inform no choice.
- **One phases script bug was found and fixed before the fits.** The chain put every experiment
  folder on `PYTHONPATH`, and its child processes did not start (exit 126), so a commit put only the
  imported folders on the path. The smoke run's first attempt failed on that bug, and the fits ran
  on the fixed code. The charts phase failed once on an origin dtype and was fixed and re-run.
- **The plan's Primary labels in the checks report are positions.** The audit supplied the D labels.

## Files

- `ml-experiments/00754-primary-demand-seed-spread-training-settings/e00754_common.py`: the arms,
  refits, seeds, paths, tolerances, level, margin, and exit codes shared by the other scripts.
- `e00754_train.py`: a copy of experiment 574's training loop with the schedule, keep rule, and
  per-epoch history, and its `--selftest`.
- `e00754_run.py`: runs experiment 677's chain with the arm's stage-1 setting installed.
- `e00754_chain.sh`: the per-arm chain for arms C, CD, LQ, and PF, with the time-log lines and the
  GPU stop line.
- `e00754_gate.py`: compares arm C's seeds 0 to 2 at 2026-04 with experiment 704's stored files.
- `e00754_score.py` and `e00754_stats.py`: stream one arm and one refit at a time, and compute R, d,
  D20, the tails, the slices, the curtailment cost, and the verdict.
- `e00754_steps.py`: experiment 745's window-edge step statistic adapted to demand.
- `e00754_checks.py`: the per-refit seed standard deviations, stage-1 losses, arm PF, leave-one-out,
  alternative intervals, correlations, dropped rows, and median minus mean.
- `e00754_charts.py`: the ten figures.
- `e00754_tests.py`: the known-answer, look-ahead, and chain tests.
- `run_e00754.sh`: the phases in order, each after its review marker exists.
- `data/ml-experiments/00754-primary-demand-seed-spread-training-settings/`: written here. It holds
  `arms/<arm>/` (chains, fits with the 11 quantiles per row, state files, and loss histories),
  `gate.json`, `scores/` (`score_report.txt`, `checks_report.txt`, `per_arm.csv`, `per_primary.csv`,
  `primary.csv`, `seed_scores.csv`, `slices.csv`, `curtailment.csv`, `verdict.txt`), `charts/`,
  `logs/`, `review_markers/`, `failures/`, `run_log.txt`, and `time_log.csv`.
- `data/ml-experiments/00704-cams-free-inference-for-the-primaries-step-5-network/arms/drop/` and
  `.../inputs/trailing437_drop/`: experiment 704's stored control fits and input tables, read only.
- Code imported, read only: experiments 677, 704, 574, 667, and the modules they import; copied:
  experiment 746's interval functions and learning-rate schedule, and experiment 731's look-ahead
  test. See [experiment 746](../00746-solar-seed-spread-training-settings/result.md).
- Review and audit files, private: `data/ml-experiments/briefs/754_code_review.md`,
  `754_code_recheck.md`, `754_smoke_review.md`, and `754_results_audit.md`.
