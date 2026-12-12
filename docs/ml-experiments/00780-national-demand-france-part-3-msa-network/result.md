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
  removed scores 868 MW, and the same network fed 12 random past days instead of 12 chosen ones
  scores 1,020 MW, so the 14 history days help only when they are the real days, and nothing here
  credits the attention. RTE's day-ahead forecast corrected for its recent error scores 817 MW, below
  every neural network.
lessons: >-
  The paired 98.33% interval of the plain difference between M and K1 runs from -92 MW to +92 MW,
  so a gain of 2% cannot be resolved on 24 months of one country's demand. The 14 history rows help
  only when they are real days: the placebo that keeps the day before and the week before but draws
  the other 12 rows at random scores 1,020 MW, higher than M's by 170 MW (C2, interval -299 to -56
  MW). Removing the attention layers changes the MAE by -18.5 MW (M better),
  inside an interval of -84.9 to +56.1 MW, so the attention is not credited. M's mean error by season
  stays between +3 MW and +56 MW, where K1's runs from -414 MW to +287 MW (exploratory slices, no
  intervals), but M is worse than K1 on ordinary winter weekdays (1,070 MW against 926 MW), so the
  two effects cancel in the all-hours MAE. Only 1 of 250 chains reached its epoch cap, so the cap on
  epochs that may have limited experiment 779 did not limit this experiment. The MAE of the median
  averaged over the three seeds is 794 MW for M and 840 MW for K1, against 849 MW and 854 MW for the
  means of the per-seed MAEs reported on this page, and later experiments must say which they use.
take_home_message: >-
  Looking back over the last 14 days with attention does not forecast France's next-day demand
  measurably better than experiment 779's simpler neural network: the two score 849 MW and 854 MW,
  and the experiment cannot separate them, because its 98.33% interval for the difference is -92 to
  +92 MW. The result rules out a gain larger than about 92 MW and shows that the history days help
  only when they are the real days, because 12 random days make the forecast 170 MW worse, but the
  attention layers add nothing detectable, since the same network without them scores within
  18.5 MW. The next step is therefore the cheaper K1 network with the daily level correction that experiment
  779 proposed, not the attention network.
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
    Never fill a history row with a random past day: the placebo with 12 random rows scores 1,020
    MW, worse than K1's 854 MW, which reads only two history days, and the full placebo with 14
    random rows scored 1,234 MW against 863 MW for M on the 4 screen months (interim) (C2, screen).
  - >-
    Test M's lower mean error by season (+3 to +56 MW, against -414 to +287 MW for K1) and its
    lower error on public holidays, bridge days, and summer days on months it has not seen, with
    the slices fixed in advance, before reading them as a gain: they are exploratory slices with no
    intervals, and M loses to K1 on ordinary winter weekdays (exploratory slices).
  - >-
    State which MAE a comparison with K1 uses: the mean of the per-seed MAEs (849 MW for M, 854 MW
    for K1) or the MAE of the seed-averaged median (794 MW for M, 840 MW for K1) (two ways of
    scoring the same forecasts).
---
**We asked whether a neural network that looks back across the last 14 days of French electricity
demand forecasts the next day's demand better than a simpler neural network that reads only
yesterday morning and the same day last week.** A neural network is a computer program that learns
patterns from past data. The look-back network uses attention, a mechanism that lets the network
weight the past days whose weather and day of the week resemble the day being forecast. It is the
design of [experiment 713 (an axial-attention demand network)](../00713-msa-axial-attention-demand-network-part-1/result.md),
which forecast six NGED (National Grid Electricity Distribution) substations slightly better than
the production network, rebuilt here for the whole of France. The simpler network is "K1" of
[experiment 779 (national demand France part 2: the K1 neural network on France and its
regions)](../00779-national-demand-france-part-2-k1-network/result.md).

**We trained both networks the same way on French demand and the same weather forecasts, and scored
their forecasts for every hour from 1 July 2024 to 30 June 2026.** Each forecast covers the next
French calendar day and is issued at 08:00 UTC (Coordinated Universal Time) on the day before. We
scored each forecast against the actual load that ENTSO-E (the European Network of Transmission
System Operators for Electricity) publishes for France. We also tested two changes to the look-back
network: replacing 12 of the 14 days with random past days, and removing the attention.

**The two networks forecast about equally well, and the experiment could not tell them apart.** The
look-back network's average error was 849 MW against 854 MW for the simpler network, and the
uncertainty on that difference of -4.8 MW (-92 MW to +92 MW) is far wider than any gain we would act
on. Replacing 12 of the 14 days with random days made the look-back network clearly worse (1,020
MW), so the network does use the content of the past days. Removing the attention changed the error
by only -18.5 MW (the network with attention was better), well within the noise, so we cannot credit
the attention itself. RTE's (Réseau de Transport d'Électricité, which runs France's high-voltage
electricity network) day-ahead forecast, corrected for its own recent error, scored 817 MW and
beat every neural network. We thank RTE for publishing its forecast.

**The result rules out a gain larger than about 92 MW from reading the last 14 days with attention,
and it narrows the next step to the cheaper network.** The look-back network is slower to train and
to serve than K1, and it has not earned that cost. The next step is to improve the cheaper K1
network, for example with the daily level correction that experiment 779 proposed, and not to adopt
the attention network. The verdict is **inconclusive**.

## Arms and terms

- **`M`, the axial-attention network:** experiment 713's network, rebuilt for France. It reads a
  grid whose first row is the target day and whose next 14 rows are the 14 days before it. Attention
  runs within each day and then across the days.
- **K1:** experiment 779's network, which reads only the day before (up to 06:00 UTC) and the same
  day last week. K1's forecasts are the stored forecasts of experiment 779.
- **`Q`, the placebo:** `M` with the day before and the week before kept and the other 12 history
  rows drawn at random from days 15 to 365 days earlier. `Q` holds the information K1 has, so `M`
  against `Q` credits the choice of similar days alone.
- **`P`, the full placebo:** `M` with all 14 history rows drawn at random, run on the 4 screen
  months only.
- **`K`, the read-out without attention:** `M` without the attention layers, so the forecast is the
  learned weighted copy of the 14 history days. `K` is the arm named `K` in experiment 713, and is
  not experiment 779's K1.
- **`m-no-doy`:** `M` without the day-of-year columns, a calendar control on the screen months with
  one seed.
- **`m-t-mean`:** `M` fed the daily mean temperature, the ablation arm on 6 winter months.
- **`GK` and `G`:** the additive model with a Kalman filter, and without one, from [experiment 778
  (national demand France part 1: data, benchmarks, and a GAM with a Kalman
  filter)](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md), which
  re-implements [Obst, de Vilmarest, and Goude (2020)](https://arxiv.org/abs/2009.06527) and [de
  Vilmarest and Goude (2021)](https://arxiv.org/abs/2110.00334).
- **RTE and RTE debiased:** RTE's published day-ahead forecast, and the same forecast with its mean
  error at each hour over the previous 28 days subtracted.
- **MAE:** the mean absolute error of the median forecast against ENTSO-E's actual load, in
  megawatts (MW), over 17,514 hours. **Mean error** is the mean of actual minus forecast.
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

**The verdict is inconclusive, and attention is not credited.** The plan's decision rule needs
C1's upper bound below zero for "supported", the plain difference's upper bound below zero for
"small gain", and the plain difference's lower bound above zero for "refuted". None of the three
holds, because the plain difference of `M` and K1 has an interval that spans zero on both sides. C3
credits the attention only when its upper bound is below zero, and C3's upper bound is +56.1 MW.

| Contrast | Estimate (MW) | 98.33% bootstrap interval (MW) | t interval over 24 months (MW) |
|---|---|---|---|
| C1: `M` minus 0.98 times K1 | +12.3 | -73.9 to +108.8 | -68.9 to +97.3 |
| C2: `M` minus the placebo `Q` | -170.4 | -299.2 to -56.1 | -252.4 to -85.6 |
| C3: `M` minus the read-out without attention `K` | -18.5 | -84.9 to +56.1 | -76.8 to +41.9 |
| Plain: `M` minus K1 | -4.8 | -92.0 to +91.6 | -86.3 to +80.5 |

**Only C2 resolves.** The look-back network beats the placebo by 170 MW, and the interval's upper
bound is below zero, so the network does use the content of the past days. C1, C3, and the plain
difference all span zero.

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
and of K1 is the mean of the three per-seed MAEs. The MAE of the median averaged over the three
seeds is 794 MW for `M` and 840 MW for K1, which is a different statistic: a statistic of an
average of three forecasts rather than the average of three errors. The 794 MW against 840 MW
comparison is not one of the planned contrasts and has no interval.

### Pre-registered predictions

- **C1 predicted `M`'s MAE 1% to 5% below K1's.** The plain difference is -4.8 MW, which is less
  than the predicted range, and C1 is +12.3 MW.
- **C2 predicted -1% to -4% of `Q`'s MAE.** The observed -170.4 MW is much larger than the predicted
  range, so the placebo is worse than predicted.
- **The full placebo `P` was predicted 3% to 10% worse than `M` on the screen months.** On the
  screen months `P` scored 1,234 MW against 863 MW for `M` (interim), so `P` is much worse than the
  prediction.
- **C3 predicted a difference within 2%.** The observed difference is -18.5 MW, and the interval
  spans zero.

### Interim screen

**On the 4 screen months, `M` scored 863 MW and K1 scored 880 MW, so `M` advanced under the plan's
limit of 1.2 times K1.** The ratio of `M`'s MAE to K1's was 0.981 (interim). On the same months `K`
scored 840 MW and `Q` scored 976 MW, against RTE's 815 MW and the debiased forecast's 795 MW. Against
`M`, with 95% intervals over 20 ISO weeks (interim): `Q` +112.7 MW (-73.7 to +318.6), `K` -23.7 MW
(-136.9 to +106.0), and `P` +371.1 MW (+116.6 to +631.2). `K` beating `M` on the screen is an
interim reading that reversed on the full year (C3).

### Controls (interim)

**The calendar control `m-no-doy`, on the 4 screen months with seed 0, scored 844 MW against 802 MW
for `M`, 5.3% above.** The 95% interval over 20 ISO weeks is -37.4 to +133.9 MW (t interval -76.4 to
+114.3 MW), so the difference is not distinguishable from zero, but it exceeds the plan's 5%
threshold and sets the audit flag. The control is interim and sets no verdict.

### Daily temperature ablation (exploratory)

**Feeding `M` the daily mean temperature (`m-t-mean`) changed the MAE by no amount that the data
can separate from zero.** The four 95% intervals over ISO weeks all straddle zero, and the
ablation sets no verdict.

| Scope | `m-t-mean` minus `M` (MW) | 95% bootstrap interval (MW) | Weeks |
|---|---|---|---|
| Ordinary winter weekdays, all hours | -53.4 | -189.9 to +89.5 | 22 |
| Ordinary winter weekdays, midday | -65.3 | -262.4 to +124.6 | 22 |
| Coldest tenth of days, all hours | -43.2 | -289.6 to +190.2 | 7 |
| Coldest tenth of days, midday | +76.8 | -540.0 to +430.5 | 7 |

### Where `M` wins and loses (exploratory, post hoc, no intervals)

**The slices below are post hoc readings of a finished score table, with no intervals.** `M`'s MAE
is below K1's in summer (649 MW against 826 MW), on public holidays (1,212 MW against 1,327 MW),
on bridge days (938 MW against 1,118 MW, 192 hours), and on the coldest tenth of days (1,318 MW
against 1,448 MW). `M` is above K1's on ordinary winter weekdays (1,070 MW against 926 MW) and in
spring (861 MW against 807 MW). RTE debiased beats every neural network on the coldest tenth of
days (1,145 MW). `M`'s mean error by season runs from +3 MW (autumn) to +56 MW (spring), while K1's
runs from -414 MW (spring) to +287 MW (autumn). A level error that moves less from season to
season is consistent with `M` having no monthly offset knots to hold the previous month's level,
the mechanism that [experiment 779](../00779-national-demand-france-part-2-k1-network/result.md)
traced K1's swings to. We did not test that mechanism here.

### Read-out weights and attention

**`M`'s read-out weighs the day before, the day two before, and the same weekday last week most.**
Over 730 national samples (seed 0), the mean read-out weight of history rows 1 to 14 is 0.13,
0.20, 0.10, 0.08, 0.06, 0.08, 0.15, 0.04, 0.01, 0.01, 0.01, 0.01, 0.04, and 0.08. Row 7 is the same
weekday a week earlier, and row 14 is two weeks earlier. The across-day attention of the last
block, target row first, is spread nearly evenly, from 0.050 to 0.089 across the 15 rows, so the
attention weights alone do not pick out a few days.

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
hour of the day (top) and by target month (bottom).** `M` and K1 are averaged over their seeds,
and the hourly comparison has no intervals.

![Attention weights across the 15 grid rows for three target days](attention_days.svg)

**The figure draws `M`'s across-day attention weight, by hour, for a public holiday (14 July 2024),
a bridge day (16 August 2024), and the coldest day (5 January 2026).** The rows are the target day
and the 14 days before it, newest first.

![Mean read-out weight of each history day, by target day type](readout_weights.svg)

**The figure draws how much of each history day `M`'s read-out copies, averaged over the target
day's hours, for five types of target day.** The weights of one hour sum to 1, and the figure is
seed 0.

## Checks

- **Median forecast minus mean forecast:** TODO(number not printed: the median forecast minus the
  mean forecast of each arm). The report prints the mean error of the median against the measured
  load (actual minus median), which is +30.6 MW for `M` against +7.0 MW for K1, +99.6 MW for `K`,
  and +156.7 MW for `Q`. Only France is scored, so there is no table by site.
- **Error of the median forecast beside every quantile-score contrast:** the planned contrasts are
  on the MAE of the median, and the CRPS is approximated from 11 quantiles, so it is a crude
  measure of the whole distribution. `M`'s CRPS is 481 MW against 479 MW for K1, and `K`'s is
  491 MW. `M` is therefore slightly better than K1 on the MAE of the median (-4.8 MW) and slightly
  worse on the CRPS, a sign disagreement of a few MW with no interval on the CRPS. `Q`'s CRPS of
  586 MW is the worst, in line with C2. `M`'s 5% and 95% quantiles cover 8% and 91% of hours, against
  6% and 96% for K1 (rounded in the printout).
- **Audit triggers that fired or are candidates:** the audit has not run, so the list below names
  candidates and the audit's own findings are pending.
    - **Trigger 5 (a nested arm beats the arm that contains it):** `K` beat `M` on the 4 screen
      months (840 MW against 863 MW, interim, interval -136.9 to +106.0 MW), and then lost on the
      full year (868 MW against 849 MW, C3).
    - **The calendar-control flag:** `m-no-doy` is 5.3% above `M` on the screen months, past the
      plan's 5% threshold (interim, seed 0).
    - **The mean error:** `M`'s mean error is +30.6 MW against K1's +7.0 MW, and the sign of
      `M`'s mean error by season is positive in every season.
    - **Trigger 2 (a result contradicts its prediction):** C1 predicted a gain of 1% to 5% and
      observed none, and C2 and `P` were much larger than predicted.
    - **Trigger 6 does not fire:** the plain difference's 98.33% interval is -92.0 to +91.6 MW, about
      the 165 MW width that experiment 779 reports for its 98.75% intervals.
- **Audit:** pending, findings to be triaged in this PR.
- **Training length:** 1 of 250 chains hit an epoch cap in at least one step (1 in the first step
  and none in the fine-tuning step), so the cap on epochs did not limit the arms here.
- **Review markers:** the report confirms that the review markers `code_review`,
  `fixed_code_review`, and `smoke_review` exist and that 13 script hashes match.
- **Look-ahead test:** TODO(number not printed: the row counts of the look-ahead test, which the
  report does not print).
- **Failures:** the pipeline log shows launches stopped by a signal in the screen and main phases,
  and the chains they killed were discarded and rerun (see Compute). The 250 chains of the scored
  phases all finished.

## Method

### Architecture

- **The grid:** one sample is one series and one origin. Row 0 is the target day and rows 1 to 14
  are the 14 French calendar days before it, newest first. Each row has 25 columns, one per hour of
  the French day in order; column 25 exists only on the day the clocks go back, and the missing
  hour on the day the clocks go forward is masked. Row 1 (the day before the target) is visible
  only up to 06:00 UTC, 2 hours before the origin.
- **Weather inputs:** the target row reads the population-weighted mean and member spread of the
  8 variables of ECMWF's 51-member ensemble forecast (ENS) from the 00:00 UTC run of two days before
  the target day, and the date-time columns. Rows 2 to 14 read the population-weighted ENS mean of
  the 8 variables from the first 24 hours of the same day's own 00:00 UTC run. Row 1 reads the
  00:00 UTC run of two days before the target day at leads 24 to 47 hours, because the run of the
  day before is published at about 09:00 UTC, after the origin. A missing run falls back to the
  newest older run that reaches the hour. Every history row also reads the date-time columns and
  the series' standardised demand. Each region is rescaled to ENTSO-E's basis by experiment 778's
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
  history rows used weather analyses published days later.
- **`Q` differs:** rows 1 and 7 are kept and the other 12 history rows are drawn at random without
  repeats from days 15 to 365 before the origin, with a fixed seed per origin, only from days with a
  complete row. Each drawn row takes the age embedding of the row position it fills, so the network
  cannot tell a drawn row from its embedding.
- **`P` differs:** all 14 history rows are drawn the same way as `Q`'s random rows.
- **`K` differs:** the attention layers of the two axial blocks are removed, and the blocks keep their
  transition layers, so the forecast is the learned similar-day read-out over the 14 history rows.
- **`m-t-mean` differs:** the arm reads the daily mean temperature (`T-mean`). [Experiment
  779's ablation](../00779-national-demand-france-part-2-k1-network/result.md) ranked `T-mm` best
  of the four daily summaries, so the plan picked `T-mean`, and the launcher refuses any other
  ablation arm.
- **`m-no-doy` differs:** the `doy_sin` and `doy_cos` columns are removed from every row.

### Training regime

- **Training data:** ENS forecasts from 15 October 2020 to the fold's training end, the training
  rows of experiment 779, with the three COVID-19 lockdowns dropped. Demand is standardised by each
  series' mean and standard deviation, as in experiment 779.
- **Two steps:** the two steps of [experiment 779](../00779-national-demand-france-part-2-k1-network/result.md)
  (experiment 710's recipe for training on ENS forecasts alone): a first step on all ENS history
  and a fine-tune at a lower learning rate with a 90-day half-life, a 7-day embargo, and half weight
  on the next 7 days. Neither step has a knot penalty, because `M` has no monthly offset knots.
- **Optimiser and batch:** AdamW, 256 samples per batch (experiment 713's batch size, because one
  sample is a grid of 375 tokens), and early stopping on one held week in 12 grouped by valid time.
  The held weeks reach neighbouring samples through the 14 history rows, which affects only when
  training stops. The fine-tune always keeps at least one epoch, as in experiment 779.
- **Folds and seeds:** 24 monthly refits from July 2024, seeds 0, 1, and 2, for each of `M`, `Q`,
  and `K`, at the 08:00 UTC origin. `P` runs on the 4 screen months with 3 seeds, `m-no-doy` on the
  4 screen months with seed 0, and `m-t-mean` on 6 winter months with 3 seeds, 250 chains in all
  (screen 52, main 180, ablation 18).
- **Compute:** the pipeline logged 23.28 GPU-process-hours (main phase 21.41, ablation 1.87), where
  a GPU-process-hour is one hour of one process using a graphics processing unit (GPU), against a
  plan of about 60 with a stop line of 75. In addition, about 0.6 GPU-process-hours went to chains
  killed when a launch with 5 workers tripped the slowdown rule and was restarted with 3 workers; the
  outputs of those chains were discarded and the chains were rerun. The single `M` chain of the
  measure phase took 6.8 seconds per epoch in the first step.
- **Reused code:** the network classes come from experiment 713's folder and the two-step recipe from
  experiment 779, imported and not edited. The grid is built for France in this experiment.

### Measurement

- **Rows:** the 17,514 hours of experiment 778's tables where ENTSO-E's actual load and RTE's
  forecast both exist, at the 08:00 UTC origin, from 1 July 2024 to 30 June 2026. Every arm forecasts
  every row.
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
  interval contains zero; refuted when the plain difference's lower bound is above zero; inconclusive
  otherwise. C3 credits the attention only when its upper bound is below zero. The 2% threshold is
  set by the cost of adopting a network that is slower to train and to serve than K1.
- **Vetoes and controls:** the screen advances unless `M`'s screen MAE is more than 1.2 times K1's,
  and the calendar control raises an audit flag when it differs from `M` by more than 5%.
- **Sealed block:** no forecast from 1 July 2026 is scored here.
- **Lead:** the next French calendar day, 24 hours from one origin at 08:00 UTC, with no 09:00 UTC
  twin. A 09:00 UTC arm would need the look-ahead test to pass at 09:00 UTC first.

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
    - `figures/`: the five figures on this page;
    - `logs/`: `report.log` (every number on this page), `pipeline.log`, `time_log.jsonl`, and the
      log of each chain;
    - `review/`: the review markers.
