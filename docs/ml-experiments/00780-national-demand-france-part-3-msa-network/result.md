---
id: "00780"
slug: national-demand-france-part-3-msa-network
title: >-
  Does an axial-attention neural network that reads France's last 14 days as a grid forecast the
  next day's national demand better than the adapted K1 neural network?
theme: hierarchy-and-pooling
also_relevant_to: [lagged-power-and-error-correction]
status: finished
date: 2026-12-12
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: 250 two-step training chains (3 arms, 24
  folds, and 3 seeds, plus a full placebo on the 4 screen folds with 3 seeds, a calendar control
  on the 4 screen folds with 1 seed, and one arm of the daily temperature ablation on 6 winter
  folds with 3 seeds), their forecasts,
  attention weights for one fold, and the scores, all private.
  (2) More than one defensible design: yes (the row layout across clock changes, the history
  depth, the placebo's draw), so each choice is fixed in this plan. (3) Spans code whose callers
  cannot be named without searching: yes; the network classes come from experiment 713's folder,
  imported and not edited. New fit code, so the full review tier.
hypothesis: >-
  An axial-attention neural network that reads a grid of the target day and the last 14 days of
  demand, weather, and calendar (experiment 713's design, rebuilt for France and its 12 regions)
  forecasts the next French calendar day's hourly national demand, issued at 08:00 UTC on the day
  before, with a lower mean absolute error (MAE) of its median than experiment 779's K1 neural
  network, by at least 2% of K1's MAE, over the 24 development months July 2024 to June 2026; and
  the gain comes from choosing similar past days, because the same network given the real day
  before and week before but 12 random other past days does worse.
prediction: >-
  Written before any fit. C1 (`M` against 0.98 times K1): `M`'s MAE 1% to 5% below K1's. C2 (`M`
  minus the placebo `Q`): -1% to -4% of `Q`'s MAE. The full placebo `P` is 3% to 10% worse than
  `M` on the screen months. C3 (`M` minus the read-out without attention `K`): within 2%, because in
  experiment 713 the read-out came within 0.06 points of capacity of the full network.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of whole calendar months of target days and the seeds 0, 1, and 2 through
  `studies.bootstrap.bootstrap_difference_at_level`, with arms paired on the seed and a t-test over
  the 24 monthly differences required to agree in sign at the same level. C1 is the per-row loss of
  `M` minus 0.98 times the per-row loss of K1, C2 is `M`'s MAE minus `Q`'s, and C3 is `M`'s MAE
  minus `K`'s; losses are absolute errors in MW. Supported: C1's upper bound and C2's upper bound
  are below zero. Small gain: C1's upper bound is not below zero, the plain difference of `M`'s
  MAE and K1's has an upper bound below zero, and C2's upper bound is below zero. Partly supported:
  C1's
  upper bound, or the plain difference's, is below zero and C2's interval contains zero. Refuted:
  the plain difference's lower bound is above zero. Inconclusive otherwise. C3 credits the
  attention layers only when C3's upper bound is below zero. The 2% threshold is set by the cost of
  adopting the network: the axial-attention network is slower to train and to serve than K1.
benchmark: >-
  Experiment 779's K1 network, experiment 778's additive model with a Kalman filter (`GK`), RTE's
  day-ahead forecast, the debiased RTE forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
verdict: inconclusive
best_arm: >-
  M, the axial-attention network: mean absolute error (MAE) 849 MW over 17,514 hours, against 854
  MW for K1; plain difference -4.8 MW, 98.33% interval -92.0 to +91.6 MW; C1 (M minus 0.98 times
  K1) +12.3 MW, 98.33% interval -73.9 to +108.8 MW. Attention is not credited: C3 (M minus the
  read-out without attention) -18.5 MW, interval -84.9 to +56.1 MW.
headline: >-
  The axial-attention neural network, which reads the last 14 days as a grid, has the same average
  error as the K1 neural network of experiment 779 on French national demand (mean absolute error,
  MAE, 849 MW against 854 MW, a difference of -4.8 MW with a 98.33% interval of -92 to +92 MW), so
  the experiment cannot say that either is better. The same network with its attention layers
  removed scores 868 MW, and the same network with 12 of its 14 history days replaced by random days
  15 to 365 days older scores 1,020 MW, so the recent days matter and nothing here credits the
  attention. RTE's day-ahead forecast corrected for its recent error scores 817 MW, below the mean of
  the per-seed MAEs of every neural network; the three-seed average of the attention network scores
  794 MW (not a planned contrast, no interval).
lessons: >-
  The paired 98.33% interval of the plain difference between M and K1 runs from -92 MW to +92 MW,
  so a gain of 2% cannot be resolved on 24 months of one country's demand. The placebo that keeps
  the day before and the week before but draws the other 12 history rows from random days 15 to 365
  days older, in place of M's 14 most recent days, scores 1,020 MW, higher than M's by 170 MW (C2,
  interval -299 to -56 MW). C2 removes the recency of the days and the recent demand level as well
  as the choice of days, and cannot tell them apart. Removing the attention layers changes the MAE
  by -18.5 MW (M better), inside an interval of -84.9 to +56.1 MW, so the attention is not
  credited, and C3 stays negative whichever season is left out (-2.1 to -25.5 MW, post hoc). M's
  mean error of +30.6 MW against +7.0 MW for K1 is a caveat and not a strength: the mean error of M
  by month and seed has a standard deviation of 337.6 MW, so the average is the sum of large monthly
  errors that partly cancel, and K1's small average hides larger swings (standard deviation 479.7
  MW). The near-tie with K1 depends on the season (post hoc): M beats K1 by 177.5 MW in summer and
  loses by 112.5 MW in winter. Only 1 of 250 chains reached its epoch cap, so the cap on epochs that
  may have limited experiment 779 did not limit this experiment. The MAE of the median averaged
  over the three seeds is 794 MW for M and 840 MW for K1, against 849 MW and 854 MW for the means of
  the per-seed MAEs, and later experiments must say which they use. M's seeds disagree about twice
  as much as K1's (522 MW against 272 MW mean gap between two seeds' medians), which is why
  averaging seeds helps M more.
take_home_message: >-
  Looking back over the last 14 days with attention did not forecast France's next-day demand better
  than experiment 779's simpler neural network: the two score 849 MW and 854 MW on average error,
  and the uncertainty range of the difference runs from -92 to +92 MW. The result rules out a gain
  larger than about 92 MW and shows that the recent days matter, because a network given 12 random
  days that are 15 to 365 days older in place of its 12 most recent days scores 170 MW worse, but the
  attention layers are not credited, since the same network without them scores within 18.5 MW.
  Averaging seeds, widening the network's uncertainty bands, or improving the simpler network with
  the daily level correction that experiment 779 proposed are suggestions for later experiments, not
  commitments.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Expect paired 98.33% intervals of about ±92 MW for one neural network against
    another on French national demand over 24 monthly folds, and set no threshold finer than that
    (plain M minus K1, C1).
  - >-
    Do not adopt the axial-attention network for French national demand on this evidence: it
    cannot be told apart from K1 (849 MW against 854 MW), nor from the same network without
    attention (849 MW against 868 MW), and it is slower to train and to serve (C1, C3).
  - >-
    Keep the most recent days in the history grid: replacing 12 of M's 14 most recent days with
    random days 15 to 365 days older raised the MAE from 849 MW to 1,020 MW (C2), and the full
    placebo with 14 random rows scored 1,234 MW against 863 MW for M on the 4 screen months
    (interim, C2, screen). C2 cannot separate recency from the recent demand level.
  - >-
    Treat M's mean error (+30.6 MW against +7.0 MW for K1) as a caveat and not a strength: its mean
    error by month and seed has a standard deviation of 337.6 MW (post hoc, mean error by month and
    seed). Test M's lower error in summer, on public holidays, and on bridge days with slices fixed
    in advance, because M loses to K1 on ordinary winter weekdays (exploratory slices).
  - >-
    State which MAE a comparison with K1 uses: the mean of the per-seed MAEs (849 MW for M, 854 MW
    for K1) or the MAE of the seed-averaged median (794 MW for M, 840 MW for K1), and plan any
    seed-averaged arm with an interval, because M's seeds disagree about twice as much as K1's
    (522 MW against 272 MW) (post hoc, seed disagreement).
  - >-
    Let the fine-tune step keep the state it started from when no epoch improves on it, because the
    current rule kept a worse state in 61% of M chains and 88% of Q chains (post hoc, fine-tune
    epoch rule).
  - >-
    Check the width of M's uncertainty bands before using them: the 5% and 95% quantiles cover 8% and
    91% of hours, against 6% and 96% for K1 (trigger 3, CRPS M minus K1 +1.5 MW).
---
**We asked whether a neural network that looks back across the last 14 days of French electricity
demand forecasts the next day's demand better than a simpler neural network that reads only
yesterday morning and the same day last week.** A neural network is a computer program that learns
patterns from past data. The look-back network uses attention, a mechanism that lets the network
weight the past days whose weather and day of the week resemble the day being forecast. Axial
attention applies the attention within each day and then across the days. The look-back network
follows the design of [experiment 713 (an axial-attention demand
network)](../00713-msa-axial-attention-demand-network-part-1/result.md), which forecast six NGED
(National Grid Electricity Distribution) substations slightly better than NGED's production
forecasting network, and is rebuilt here for the whole of France. The simpler network is "K1" of
[experiment 779 (national demand France part 2: the K1 neural network on France and its
regions)](../00779-national-demand-france-part-2-k1-network/result.md).

**We trained both networks the same way on French demand and the same weather forecasts, and scored
their forecasts for every hour from 1 July 2024 to 30 June 2026.** Each forecast covers the next
French calendar day and is issued at 08:00 UTC (Coordinated Universal Time) on the day before. We
scored each forecast against the actual load that ENTSO-E (the European Network of Transmission
System Operators for Electricity) publishes for France. We also tested two changes to the look-back
network: replacing 12 of the 14 most recent days with random days that are 15 to 365 days older, and
removing the attention.

**The two networks forecast about equally well, and the experiment could not tell them apart.** The
look-back network's average error was 849 megawatts (MW) against 854 MW for the simpler network. The
uncertainty on that difference of -4.8 MW (-92 MW to +92 MW) is far wider than any gain we would act
on, and a negative difference means the look-back network was better. Replacing 12 of the 14 most
recent days with random older days made the look-back network clearly worse (1,020 MW), so the
network does use the recent days. That change removes the days' recency and the recent demand level
as well as the choice of days, and the experiment cannot tell the choice of days, their recency, and
the recent demand level apart. Removing the attention changed the error by only -18.5 MW (the
network with attention was better), well within the noise, so we cannot credit the attention itself.
RTE's (Réseau de Transport d'Électricité, which runs France's high-voltage electricity network)
day-ahead forecast, corrected for its own recent error, scored 817 MW, below the average error of
every neural network over its three training runs (each starts from a different random seed). We
thank RTE for publishing its forecast.

**The result rules out a gain larger than about 92 MW from reading the last 14 days with attention,
and it narrows the next step to cheaper changes.** The look-back network is slower to train and to
serve than K1, and the experiment found no gain to justify that. Improving the cheaper K1 network,
for example by replacing its flat monthly offsets with the daily level correction that experiment
779 proposed, is a suggestion and not a commitment. The verdict is **inconclusive**.

## Arms and terms

- **`M`, the axial-attention network:** experiment 713's network, rebuilt for France. It reads a
  grid whose first row is the target day and whose next 14 rows are the 14 most recent days before
  it. Attention runs within each day and then across the days.
- **K1:** experiment 779's network, which reads only the day before (up to 06:00 UTC) and the same
  day last week. K1's forecasts are the stored forecasts of experiment 779.
- **`Q`, the placebo:** `M` with history rows 1 and 7 (the day before and the week before) kept and
  the other 12 history rows drawn at random from days 15 to 365 days older, where `M` reads its 14
  most recent days. Both the rows `M` reads and the rows `Q` draws are real days. `Q` holds the
  information K1 has, so `M` against `Q` removes the choice of days, the recency of the days, and
  the recent demand level together, and cannot tell them apart.
- **`P`, the full placebo:** `M` with all 14 history rows drawn at random from days 15 to 365 days
  older, run on the 4 screen months only.
- **`K`, the read-out without attention:** `M` without the attention layers, so the forecast is the
  learned weighted copy of the 14 history days. `K` is the arm named `K` in experiment 713, and is
  not experiment 779's K1.
- **`m-no-doy`:** `M` without the day-of-year columns, a calendar control on the screen months with
  one seed.
- **`m-t-mean`:** `M` with its daily minimum and maximum temperature columns replaced by the daily
  mean temperature (the mean replaces the two columns and is not added to them), the ablation arm on
  6 winter months.
- **`GK` and `G`:** the additive model with a Kalman filter, and without one, from [experiment 778
  (national demand France part 1: data, benchmarks, and a GAM with a Kalman
  filter)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md), which
  re-implements [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527) and [de
  Vilmarest and Goude (2021)](https://arxiv.org/abs/2110.00334).
- **RTE and RTE debiased:** RTE's published day-ahead forecast, and the same forecast with its mean
  error at each hour over the previous 28 days subtracted.
- **C1, C2, and C3:** the three planned contrasts. C1 is `M` minus 0.98 times K1, C2 is `M` minus
  `Q`, and C3 is `M` minus `K`, each in MAE, so a negative value means `M` has the lower error
  (a negative C1 means `M` beats K1 by more than 2%).
- **Post hoc:** a reading added after the scores were seen.
- **MAE:** the mean absolute error of the median forecast against ENTSO-E's actual load, in
  megawatts (MW), over 17,514 hours. **Mean error** is the mean of actual minus median forecast, so
  a positive mean error means the forecast is too low on average.
- **Fold, chain, and seed:** a fold is one refit of the network on the first day of a month, so 24
  folds cover July 2024 to June 2026. A chain is one training run of one arm for one fold and one
  seed, and a seed is the random starting point of a run. The networks run with seeds 0, 1, and 2.
- **Screen months:** 2025-07, 2025-10, 2026-01, and 2026-04, scored first, and every number from
  them is labelled interim.
- **Interval:** a 98.33% interval is the range of a difference that 98.33% of 20,000 resamples of
  whole calendar months of target days fall in; 98.33% is 95% corrected for three planned contrasts.
  Each interval is paired by seed, and a t interval over the 24 monthly differences must agree in
  sign.

## Verdict

**The verdict is inconclusive, and attention is not credited.** The plan's decision rule has four
other verdicts, and none of the four holds. "Supported" needs C1's upper bound below zero, and it is
+108.8 MW. "Small gain" needs the plain difference's upper bound below zero, and it is +91.6 MW.
"Partly supported" needs C1's or the plain difference's upper bound below zero together with an
interval of C2 that contains zero, and neither holds. "Refuted" needs the plain difference's lower
bound above zero, and it is -92.0 MW. The plain difference of `M` and K1 has an interval that spans
zero on both sides. C3 credits the attention only when its upper bound is below zero, and C3's upper
bound is +56.1 MW (C3 is the plan's contrast of `M` minus `K`, so attention is not credited).

| Contrast | Estimate (MW) | Share of the reference MAE | 98.33% bootstrap interval (MW) | Bootstrap half-width (MW) | t interval over 24 months (MW) |
|---|---|---|---|---|---|
| C1: `M` minus 0.98 times K1 | +12.3 | +1.46% of 0.98 times K1 | -73.9 to +108.8 | 91.4 | -68.9 to +97.3 |
| C2: `M` minus the placebo `Q` | -170.4 | -16.71% of `Q` | -299.2 to -56.1 | 121.5 | -252.4 to -85.6 |
| C3: `M` minus the read-out without attention `K` | -18.5 | -2.13% of `K` | -84.9 to +56.1 | 70.5 | -76.8 to +41.9 |
| Plain: `M` minus K1 | -4.8 | -0.56% of K1 | -92.0 to +91.6 | 91.8 | -86.3 to +80.5 |

**Only C2 resolves.** The look-back network beats the placebo by 170 MW, and the interval's upper
bound is below zero, so the 12 most recent days carry information that 12 random older days do not.
C2 does not say which of the choice of days, their recency, or the recent demand level carries it.
C1, C3, and the plain difference all span zero.

**C2's size may be somewhat too large, and its sign is safe (post hoc).** The fine-tune step keeps
its best held-out epoch, and always keeps at least one epoch. In 61% of `M` chains (44 of 72), 72%
of `K` chains (52 of 72), and 88% of `Q` chains (63 of 72), the kept state has a worse held-out
negative log-likelihood than the state before the fine-tune. The share is 50% (54 of 108) for K1 in
experiment 779. The rule therefore hurts `Q` more than `M`, and C2 may be somewhat too large. C2's
upper bound of -56.1 MW is far enough below zero that the rule cannot change C2's sign, and the rule
is the same for K1, so the rule does not bias C1.

### Scores of every arm

| System | MAE (MW) | Mean error (MW) | Quantile score, CRPS (MW) |
|---|---|---|---|
| RTE debiased | 817 | +3.4 | not available |
| `M` | 849 | +30.6 | 481 |
| K1 | 854 | +7.0 | 479 |
| `K` | 868 | +99.6 | 491 |
| RTE | 884 | -44.4 | not available |
| `GK` | 885 | -2.9 | not available |
| `Q` | 1,020 | +156.7 | 586 |
| `G` | 1,023 | +466.8 | not available |
| Same hour last week | 3,452 | +58.4 | not available |
| Month-by-hour climatology | 3,978 | -2,718.8 | not available |

The CRPS (continuous ranked probability score) is approximated from 11 quantiles, as twice the mean
pinball loss, and exists only for the three networks with quantile output and `Q`. The MAE of `M`
and of K1 is the mean of the three per-seed MAEs, and the RTE debiased MAE of 817 MW is below that
mean for every neural network. The MAE of the median averaged over the three seeds is 794 MW for
`M` and 840 MW for K1, which is a different statistic: a statistic of an average of three forecasts
rather than the average of three errors. The three-seed average of `M` scores 794 MW, below RTE
debiased. The 794 MW against 840 MW comparison is not one of the planned contrasts and has no
interval. `M`'s seeds disagree about twice as much as K1's: the mean gap between the medians of two
seeds is 522 MW for `M` and 272 MW for K1 (post hoc), which is why averaging the seeds helps `M`
more.

**`M`'s forecast is too low on average by 30.6 MW, against 7.0 MW for K1, and that is a caveat.**
The mean error is actual minus median, so a positive value means a forecast that is too low. The
mean error of `M` by month and seed has a standard deviation of 337.6 MW, with a minimum of -678
MW (2025-12, seed 1) and a maximum of +1343 MW (2026-02, seed 2), so the average of +30.6 MW is the
sum of large monthly errors that partly cancel. K1's small average hides larger swings: its standard
deviation is 479.7 MW. A small mean error is therefore not evidence of a better forecast (post hoc).

### Pre-registered predictions

- **C1 predicted `M`'s MAE 1% to 5% below K1's.** The plain difference is -4.8 MW (-0.56% of K1),
  less than the predicted range, and C1 is +12.3 MW (+1.46% of 0.98 times K1).
- **C2 predicted -1% to -4% of `Q`'s MAE.** The observed -170.4 MW is -16.71% of `Q`'s MAE, much
  larger than the predicted range, so the placebo is worse than predicted.
- **The full placebo `P` was predicted 3% to 10% worse than `M` on the screen months.** On the
  screen months `P` scored 1,234 MW against 863 MW for `M` (interim), so `P` is much worse than the
  prediction.
- **C3 predicted a difference "within 2%" (the plan's wording).** The observed difference is -18.5
  MW, which is -2.13% of `K`'s MAE, just outside the predicted 2%, and the interval spans zero.

### Interim screen

**On the 4 screen months, `M` scored 863 MW and K1 scored 880 MW, so `M` advanced under the plan's
limit of 1.2 times K1.** The ratio of `M`'s MAE to K1's was 0.981 (interim). On the same months `K`
scored 840 MW and `Q` scored 976 MW, against RTE's 815 MW and the debiased forecast's 795 MW.
Against `M`, with 95% intervals over 20 ISO weeks (interim): `Q` +112.7 MW (-73.7 to +318.6), `K`
-23.7 MW (-136.9 to +106.0), and `P` +371.1 MW (+116.6 to +631.2). `K` beating `M` on the screen is
an interim reading that reversed on the full year (C3).

**The reversal is consistent with noise (post hoc).** On the screen months `K` is ahead of `M` by
23.7 MW. Of the 10,626 possible sets of 4 months out of 24, 19.6% give a gap at least that large
with `K` ahead, and 36.2% give `K` ahead at all. On the 20 months outside the screen, `M` scores
846.4 MW and `K` scores 873.5 MW.

### Controls (interim)

**The calendar control `m-no-doy`, on the 4 screen months with seed 0, scored 844 MW against 802 MW
for `M`, 5.3% above.** The 95% interval over 20 ISO weeks is -37.4 to +133.9 MW (t interval -76.4 to
+114.3 MW), so the difference is not distinguishable from zero, but it exceeds the plan's 5%
threshold and sets the audit flag. The control is interim and sets no verdict. The audit cleared the
flag: the control's 844 MW lies inside `M`'s own spread across its three seeds on the screen months,
and K1 reads the same day-of-year columns.

### Daily temperature ablation (exploratory)

**Replacing `M`'s daily minimum and maximum temperature with the daily mean temperature (`m-t-mean`)
changed the MAE by no amount that the data can separate from zero.** The four 95% intervals over ISO
weeks all straddle zero, and the ablation sets no verdict.

| Scope | `m-t-mean` minus `M` (MW) | 95% bootstrap interval (MW) | Weeks |
|---|---|---|---|
| Ordinary winter weekdays, all hours | -53.4 | -189.9 to +89.5 | 22 |
| Ordinary winter weekdays, midday | -65.3 | -262.4 to +124.6 | 22 |
| Coldest tenth of days, all hours | -43.2 | -289.6 to +190.2 | 7 |
| Coldest tenth of days, midday | +76.8 | -540.0 to +430.5 | 7 |

### Where `M` wins and loses (exploratory, post hoc, no intervals)

**The slices below are post hoc readings of a finished score table, with no intervals.** `M`'s MAE
is below K1's in summer (649 MW against 826 MW), on public holidays (1,212 MW against 1,327 MW), on
bridge days (938 MW against 1,118 MW, 192 hours), and on the coldest tenth of days (1,317 MW against
1,448 MW). `M`'s MAE is above K1's on ordinary winter weekdays (1,070 MW against 926 MW) and in
spring (861 MW against 807 MW). RTE debiased beats every neural network on the coldest tenth of days
(1,145 MW).

**The near-tie of `M` and K1 depends on the season (post hoc).** `M` beats K1 by 177.5 MW in summer
and loses by 112.5 MW in winter. C1's point estimate is -27.4 MW when winter is left out and +70.7
MW when summer is left out, so a different mix of seasons would change the sign of C1. C3 stays
negative whichever season is left out, from -2.1 MW to -25.5 MW, though its size is not resolved.

**`M`'s mean error by season is not a strength.** The mean error of `M` by season runs from +3 MW
(autumn) to +56 MW (spring), and K1's runs from -414 MW (spring) to +287 MW (autumn). A seasonal
average of large monthly errors of both signs says little about either forecast, because the
month-by-seed standard deviation of `M`'s mean error is 337.6 MW.

**`M`'s 5% to 95% band is too narrow.** `M`'s 5% and 95% quantiles cover 8% and 91% of hours,
against 6% and 96% for K1 (rounded in the printout), and the CRPS of `M` minus K1 is +1.5 MW (95%
interval -37.8 to +46.3 MW, post hoc), while the MAE difference is -4.8 MW.

### Read-out weights and attention

**`M`'s read-out weighs the day two days before, the same weekday last week, and the day before
most.** Over 730 national samples (seed 0), the mean read-out weight of history rows 1 to 14 is
0.13, 0.204, 0.1, 0.076, 0.055, 0.076, 0.154, 0.038, 0.011, 0.013, 0.014, 0.01, 0.035, and 0.084.
Row 7 is the same weekday a week earlier, and row 14 is two weeks earlier. The across-day attention
of the last block, target row first, is spread nearly evenly, from 0.05 to 0.089 across the 15 rows,
so the attention weights alone do not pick out a few days.

## Figures

![The training and held-out loss of each arm, for two training steps](losses.svg)

**The figure draws the training loss and the held-out loss of each arm for seed 0 and the test
month July 2025, with the kept epoch marked.** The `m-t-mean` arm has no July 2025 chain, so it
shows December 2024. Only 1 of the 250 chains stopped at an epoch cap.

![Winter and summer weeks of demand and four forecasts](forecast_weeks.svg)

**The figure draws measured demand, `M` with its 10% to 90% band, K1, and RTE's forecast for the
week from 12 January 2026 and the week from 7 July 2025.** All forecasts are issued at 08:00 UTC on
the day before, and `M` and K1 are seed 0.

![Mean absolute error by local hour and by month](error_by_hour_and_month.svg)

**The figure draws the MAE of `M`, K1, RTE, and the additive model with a Kalman filter by local
hour of the day (top) and by target month (bottom).** For `M` and K1, each point is the mean of the
per-seed MAEs, and the hourly comparison has no intervals.

![Attention weights across the 15 grid rows for three target days](attention_days.svg)

**The figure draws `M`'s across-day attention weight, by hour, for a public holiday (14 July 2024,
which fell on a Sunday), a bridge day (16 August 2024), and the coldest day (5 January 2026).** The
rows are the target day and the 14 days before it, newest first. Each panel has its own colour
scale, so a colour in one panel does not stand for the same weight as the same colour in another.

![Mean read-out weight of each history day, by target day type](readout_weights.svg)

**The figure draws how much of each history day `M`'s read-out copies, averaged over the target
day's hours, for five types of target day.** The weights of one hour sum to 1, and the figure is
seed 0.

## Checks

- **Median forecast minus mean forecast:** the mean forecast is approximate, integrated from the 11
  stored quantiles by the trapezoid rule over the quantile levels, with linear tails extending the
  outermost segments to levels 0 and 1. The median minus this approximate mean, averaged over hours
  and seeds (52,542 rows per arm), is +1.5 MW for `M`, -6.7 MW for `K`, -6.5 MW for K1, and -0.3 MW
  for `Q`, so no spread shifts a forecast by more than about 7 MW. The mean error of the median
  against the measured load (actual minus median) is a separate check: +30.6 MW for `M` against +7.0
  MW for K1, +99.6 MW for `K`, and +156.7 MW for `Q`. Only France is scored, so there is no table by
  site.
- **Error of the median forecast beside every quantile-score contrast:** the planned contrasts are
  on the MAE of the median, and the CRPS is approximated from 11 quantiles, so it is a crude
  measure of the whole distribution. `M`'s CRPS is 481 MW against 479 MW for K1, and `K`'s is
  491 MW, so `M` minus K1 is +1.5 MW on the CRPS (95% interval -37.8 to +46.3 MW, post hoc) against
  -4.8 MW on the MAE. `Q`'s CRPS of 586 MW is the worst, in line with C2.
- **Look-ahead test:** `e00780_lookahead.py` ran on 12 December 2026, after the fits and after
  scoring, and not before them as the standing practice requires, so the fits ran without it. It
  found 649,896 ENS target rows that pass every rule. The history tokens that pass, per draw, are
  9,070,152 for `M`, 9,020,362 for `Q`, and 9,005,321 for `P`. The poison test passes for all 27,079
  samples of each draw, and 40,000 weather values
  (20,000 own-day tokens and 20,000 row-1 tokens) were compared with the ENS table, with a largest
  difference of 0.0.
- **Audit:** the audit of 12 December 2026 is a private file,
  `data/ml-experiments/briefs/780_audit_2026-12-12.md`. The audit re-derived every score from the
  raw chain predictions, found that no finding invalidates the verdict or changes a headline number,
  and left five caveats, all on this page. Triage, one line per finding:
    1. **Re-derived contrasts:** no issue, nothing to change.
    2. **`K` ahead of `M` on the screen months:** noise, so the page keeps its wording that the
       reading reversed and adds that 19.6% of 4-month sets show a gap that large.
    3. **Calendar control:** the flag is cleared, because the control's 844 MW lies inside `M`'s own
       seed spread and K1 reads the same day-of-year columns.
    4. **`M`'s mean error of +30.6 MW:** no method fault, so the page states it as a caveat, with
       the monthly standard deviation and the seed disagreement.
    5. **Look-ahead:** the audit found no input read after the origin and noted that
       `e00780_lookahead.py` had not run on the real data, so we ran it and added its counts above.
    6. **K1 reference rows:** no issue, nothing to change.
    7. **Leave-one-season-out signs:** a caveat, so the page adds the season dependence of C1 and
       the stable sign of C3.
    8. **CRPS against MAE:** a caveat, so the page records that trigger 3 fires in sign only and
       that `M`'s bands are too narrow.
    9. **The fine-tune keeps one epoch:** a caveat, so the page adds the note under C2.
- **Audit triggers that fired:**
    - **Trigger 2 (a result contradicts its prediction):** C1, C2, `P`, and C3 differ from their
      predictions in size. C1 predicted a gain of 1% to 5% and observed none (-0.56% of K1 on the
      plain difference), C2 and `P` were much larger than predicted, and C3 is -2.13% of `K`, just
      outside the predicted "within 2%". The audit found no method error, and the fine-tune rule
      that hurts `Q` most is a recorded explanation for the size of C2.
    - **Trigger 3 (the CRPS contrast and the MAE contrast point in different directions) fires in
      sign only:** the CRPS of `M` minus K1 is +1.5 MW (95% interval -37.8 to +46.3 MW, post hoc)
      against -4.8 MW on the MAE. `M`'s bands are too narrow: its q05 and q95 cover 8% and 91% of
      hours, against 6% and 96% for K1.
    - **Trigger 5 (a nested arm beats the arm that contains it), on the screen:** `K` was ahead of
      `M` by 23.7 MW on the 4 screen months, 19.6% of 4-month sets show a gap at least that large,
      and on the 20 other months `M` scores 846.4 MW against 873.5 MW for `K`. The reversal is
      explained as noise.
    - **Trigger 6 does not fire:** the plain difference's 98.33% bootstrap half-width is 91.8 MW, of
      the same order as the intervals on the page of
      [experiment 779](../00779-national-demand-france-part-2-k1-network/result.md).
- **Calendar control:** `m-no-doy` is 5.3% above `M` on the screen months, past the plan's 5%
  threshold (interim, seed 0), and the audit cleared the flag (see finding 3).
- **Training length:** 1 of 250 chains hit an epoch cap in at least one step (1 in the first step
  and none in the fine-tuning step), so the cap on epochs did not limit the arms here.
- **Review markers:** the report confirms that the review markers `code_review`,
  `fixed_code_review`, and `smoke_review` exist and that 13 script hashes match.
- **Failures:** 15 chains were killed (7 in the screen phase and 8 in the main phase) when launcher
  restarts stopped their processes, and each was rerun. At one point two screen launchers
  overlapped and one chain trained twice. The kept output was the copy that finished, and the
  staging of each chain's output plus an atomic rename made the overlap safe. The 250 chains of the
  scored phases all finished.

## Method

### Architecture

- **The grid:** one sample is one series and one origin. Row 0 is the target day and rows 1 to 14
  are the 14 French calendar days before it, newest first. Each row has 25 columns, one per hour of
  the French day in order; column 25 exists only on the day the clocks go back, and the missing
  hour on the day the clocks go forward is masked. Row 1 (the day before the target) is visible
  only up to 06:00 UTC, 2 hours before the origin.
- **Weather block, 9 columns:** the population-weighted means of the 8 variables of the 51-member
  ensemble forecast (ENS) of the European Centre for Medium-Range Weather Forecasts (ECMWF), plus
  the inversion `t925_minus_t2m_mean` (the 925 hPa temperature minus the 2 m temperature). History
  rows read the same 9 columns.
- **Temperature-history block, 11 columns on the target row:** the smoothed temperature at 12, 36,
  and 96 hours; the heating and cooling degree-hours over 24 and 72 hours; `day_min_temperature`;
  `day_max_temperature`; `day_mean_temperature_change`; and `short_wave_mean_24h`.
- **Date-time block, 22 columns:** among them the hour of the day, the weekday, public-holiday and
  bridge-day flags, the school-holiday share, the clock-change flags, the day of year, and the
  three Tempo tariff colours with `tariff_red_days_left_scaled`.
- **Mixer block, 9 columns:** the member spreads of the 8 ENS variables, plus `lead_scaled`.
- **Which run each row reads:** the target row reads the 00:00 UTC ENS run of two days before the
  target day. Rows 2 to 14 read the first 24 hours of the same day's own 00:00 UTC run. Row 1 reads
  the 00:00 UTC run of two days before the target day at leads 24 to 47 hours, because the run of
  the day before is published at about 09:00 UTC, after the origin. A missing run falls back to the
  newest older run that reaches the hour. Every history row also reads the date-time columns and the
  series' standardised demand. Each region is rescaled to ENTSO-E's basis by experiment 778's
  trailing ratio.
- **Network:** width 64, experiment 713's weather and date-time encoders, an embedding per series,
  a learned hour-of-day embedding, an age embedding per history row, two axial blocks (attention
  within each day, then across days at each hour, 4 heads each), and experiment 713's similar-day
  read-out with a day-type table extended to French public holidays and bridge days. A bridge day
  attending to another bridge day gets the same-type prior. The output is a mixture of three
  Gaussian components read as 11 quantiles.
- **Series:** France and its 12 regions, as in experiment 779; only France is scored.
- **No look-ahead:** every run a row reads is known at the origin, so every history row can be built
  live. The target row and the history rows read one weather product, unlike experiment 713, whose
  history rows used weather analyses published days later. The look-ahead test ran after the fits
  (see Checks).
- **`Q` differs:** rows 1 and 7 are kept and the other 12 history rows are drawn at random without
  repeats from days 15 to 365 before the origin, with a fixed seed per origin, only from days with a
  complete row. Each drawn row takes the age embedding of the row position it fills, so the age
  embedding does not reveal which rows are drawn.
- **`P` differs:** all 14 history rows are drawn the same way as `Q`'s random rows.
- **`K` differs:** the attention layers of the two axial blocks are removed, and the blocks keep
  their transition layers, so the forecast is the learned similar-day read-out over the 14 history
  rows.
- **`m-t-mean` differs:** the arm reads the daily mean temperature (`T-mean`) in place of `M`'s
  daily minimum and maximum temperature columns, and does not add the mean to them. [Experiment
  779's ablation](../00779-national-demand-france-part-2-k1-network/result.md) ranked `T-mm` best of
  the four daily summaries, so the plan picked `T-mean`, and the launcher refuses any other ablation
  arm.
- **`m-no-doy` differs:** the `doy_sin` and `doy_cos` columns are removed from every row.

### Training regime

- **Training data:** ENS forecasts from 15 October 2020 to the fold's training end, the training
  rows of experiment 779, with the three COVID-19 lockdowns dropped. Demand is standardised by each
  series' mean and standard deviation, as in experiment 779.
- **Loss:** the weighted negative log-likelihood of the three-component Gaussian mixture on the
  standardised demand, `(w * nll).sum() / w.sum()` over every target token, where `w` is the
  sample's weight.
- **Optimiser:** AdamW with weight decay 1e-3 and gradient clipping at norm 1.0, 256 samples per
  batch (experiment 713's batch size, because one sample is a grid of 375 tokens).
- **Step 1:** learning rate 5e-4, at most 60 epochs, patience 6, and a 3-day embargo, on all ENS
  history.
- **Fine-tune:** learning rate 2e-4, at most 40 epochs, patience 6, a 730-day window, a 90-day
  half-life, a 7-day embargo, and half weight on the next 7 days. The fine-tune always keeps at
  least one epoch, as in experiment 779. Both steps are those of [experiment
  779](../00779-national-demand-france-part-2-k1-network/result.md) (experiment 710's recipe for
  training on ENS forecasts alone). Neither step has a knot penalty, because `M` has no monthly
  offset knots.
- **Early stopping:** on one held week in 12, grouped by valid time. The held weeks reach
  neighbouring samples through the 14 history rows, which affects only when training stops.
- **Folds and seeds:** 24 monthly refits from July 2024, seeds 0, 1, and 2, for each of `M`, `Q`,
  and `K`, at the 08:00 UTC origin. `P` runs on the 4 screen months with 3 seeds, `m-no-doy` on the
  4 screen months with seed 0, and `m-t-mean` on 6 winter months with 3 seeds, 250 chains in all
  (screen 52, main 180, ablation 18).
- **Compute:** the pipeline logged 23.28 graphics-processing-unit (GPU) process-hours over 265
  processes, where a GPU-process-hour is one hour of one process using a GPU, against a plan of
  about 60 with a stop line of 75. By phase: measure 0.10, screen 4.36 (51 chains) plus 0.38 in 7
  killed chains, main 16.08 (180 chains) plus 0.48 in 8 killed chains, and ablation 1.88 (18
  chains). The total already includes the 0.86 hours in the 15 killed chains, which were stopped by
  launcher restarts and rerun.
- **Reused code:** the network classes come from experiment 713's folder and the two-step recipe
  from experiment 779, imported and not edited. The grid is built for France in this experiment.

### Measurement

- **Rows:** the 17,514 hours of experiment 778's tables where ENTSO-E's actual load and RTE's
  forecast both exist, at the 08:00 UTC origin, from 1 July 2024 to 30 June 2026. Every arm
  forecasts every row.
- **Metrics:** the MAE of the median against ENTSO-E's actual load, the mean absolute percentage
  error, the MAE normalised by mean load, the mean error, the CRPS over 11 quantiles, and the
  coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles.
- **Benchmarks:** K1, `G`, `GK`, RTE, RTE debiased, the same hour last week, and the month-by-hour
  climatology.
- **Intervals:** the three planned contrasts and the plain difference at 98.33% (Bonferroni across
  three), from 20,000 resamples of whole calendar months through
  `studies.bootstrap.bootstrap_difference_at_level`, with arms paired on the seed, and a t interval
  over the 24 monthly differences required to agree in sign. The controls and the ablation use 95%
  intervals over whole ISO weeks.
- **Decision rule:** supported when C1's and C2's upper bounds are below zero; small gain when C1's
  upper bound is not below zero, the plain difference's upper bound is below zero, and C2's is below
  zero; partly supported when C1's or the plain difference's upper bound is below zero and C2's
  interval contains zero; refuted when the plain difference's lower bound is above zero;
  inconclusive otherwise. C3 credits the attention only when its upper bound is below zero. The 2%
  threshold is set by the cost of adopting a network that is slower to train and to serve than K1.
- **Vetoes and controls:** the screen advances unless `M`'s screen MAE is more than 1.2 times K1's,
  and the calendar control raises an audit flag when it differs from `M` by more than 5%.
- **Post hoc readings:** the percentages of the reference MAE, the season readings, the seed
  disagreement, the mean error by month and seed, the CRPS contrast, the screen-reversal count, and
  the fine-tune epoch counts were added after the scores were seen, and each is labelled post hoc.
- **Sealed block:** no forecast from 1 July 2026 is scored here.
- **Lead:** the next French calendar day, 24 hours from one origin at 08:00 UTC, with no 09:00 UTC
  twin. A 09:00 UTC arm would need the look-ahead test to pass at 09:00 UTC first.

### Amendments before the first fit

**These departures from the plan were written after a code review and before any network was
fitted.**

- **The "small gain" branch needs C1's upper bound not below zero,** and not C1's interval
  containing zero, following experiment 779's scorer.
- **A calendar control, `m-no-doy`, joined the screen,** so the chains rose from 246 to 250.
- **C1 pairs `M` with K1 seed by seed,** and K1's MAE in C1 is the mean of the per-seed MAEs, 854
  MW, the figure experiment 779 reports. `Q`'s contrast against K1 pairs seed s with K1's seed s the
  same way.
- **The ablation arm is `m-t-mean`,** from experiment 779's ranking of the daily temperature
  summaries.
- **History weather is held on the device as 16-bit floats** to fit the grid in GPU memory, and the
  tests allow an error of 2e-3 for the rounding.
- **`Q` draws only from days with a complete row,** so no drawn row is empty. Early in the training
  data the pool is small, and `Q` draws 321,750 ages against 324,948 nominal.
- **Attention weights are stored for every seed-0 chain's test month,** so the figure days could be
  chosen after the fits.
- **The launcher and the scorer take a smoke-only `--limit-days` cap,** so a CPU smoke run stays
  small.

The other departures (standardised demand, the batch of 256 samples, no knot penalty, `K`'s
transition layers, row 1's weather run, `Q`'s age embedding, the fine-tune keeping at least one
epoch, and the bridge-day prior) appear in the bullets above.

## Files

- **`ml-experiments/00780-national-demand-france-part-3-msa-network/e00780_settings.py` and
  `e00780_paths.py`:** the arms, the grid's shape, the chains of each phase, and the paths of the
  data folder.
- **`e00780_world.py`:** builds the grid samples of the 13 series from experiment 778's tables.
- **`e00780_model.py` and `e00780_train.py`:** adapt experiment 713's network and train one step.
- **`e00780_chain.py`:** runs one chain's two steps, writes its forecasts, and stores the attention
  weights of every seed-0 chain.
- **`e00780_launch.py` and `e00780_gate.py`:** run a phase's chains, log their hours, hold the stop
  line, and check the review markers and script hashes.
- **`e00780_lookahead.py`:** checks that every input is known at the origin.
- **`e00780_score.py` and `e00780_report.py`:** score every arm, print every number on this page,
  and draw the five figures.
- **`test_e00780_world.py` and `test_e00780_network.py`:** the tests of the grid, the network, and
  the tooling.
- **Read:** experiment 778's tables and benchmark forecasts, experiment 779's K1 forecasts, and the
  network classes of [experiment 713](../00713-msa-axial-attention-demand-network-part-1/result.md).
- **Written, under `data/ml-experiments/00780-national-demand-france-part-3-msa-network/`:**
    - `chains/<arm>/<month>/s<seed>/`: the forecasts, the fitted networks, and the loss history of
      each chain;
    - `scores/`: `verdict.json`, `final.json`, `screen.json`, `controls.json`, `ablation.json`,
      `slices.parquet`, `temperature_deciles.parquet`, and `rows.parquet`;
    - `lookahead/08utc.json` and `logs/lookahead.log`: the look-ahead test's counts and printout;
    - `figures/`: the five figures on this page;
    - `logs/`: `report.log` (every number on this page), `pipeline.log`, `time_log.jsonl`, and the
      log of each chain;
    - `review/`: the review markers.
