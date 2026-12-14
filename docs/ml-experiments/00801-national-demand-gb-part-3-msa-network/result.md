---
id: "00801"
slug: national-demand-gb-part-3-msa-network
title: >-
  Does an axial-attention neural network that reads Great Britain's last 14 days as a grid forecast
  the next day's national demand better than the K1 neural network?
theme: hierarchy-and-pooling
also_relevant_to: [lagged-power-and-error-correction]
status: finished
date: 2026-12-14
kind: other
size: >-
  Anything else (not simple), exploratory. (1) What gets stored: 369 chains (36 in the screen stage
  with 3 arms, 4 months, and 3 seeds, 111 further chains of the main arm, and 222 chains of the two
  comparison arms), each of 2 steps, their forecasts for Great Britain and its 14 grid supply point
  (GSP) groups, the stored attention weights of seed 0, and the scores, all private. (2) More than
  one defensible design: yes (the grid's regional rows, the day types, the history rows that are not
  yet published), so the plan fixed each choice. (3) Spans code whose callers cannot be named
  without searching: yes; the network classes come from experiment 713, and the data code from
  experiment 799. New fit code, so the full review tier.
hypothesis: >-
  An axial-attention neural network that reads a grid of the target day and the last 14 days of
  demand, weather, and calendar (experiment 713's design, rebuilt for Great Britain's national
  series and its 14 GSP groups as experiment 780 rebuilt it for France) forecasts the next British
  calendar day's hourly national demand, issued at 09:00 UTC on the day before, with a lower mean
  absolute error (MAE) of its median than experiment 799's K1 neural network, by at least 2% of
  K1's MAE, over the 41 development months January 2023 to May 2026; and the gain comes from the
  choice of recent days, because the same network given the real day before and week before but 12
  random older days does worse. The experiment is exploratory.
prediction: >-
  Written before any fit. Experiment 780 found the same network level with K1 on France (849 MW
  against 854 MW), so the prediction for Great Britain is a tie. C1 (`M` against 0.98 times K1):
  `M`'s MAE between 3% below and 3% above K1's, so C1 is inconclusive; a result outside that range
  falsifies the prediction. C2 (`M` minus the placebo `Q`): -8% to -20% of `Q`'s MAE (France: -16.7%).
  C3 (`M` minus the read-out without attention `K`): within 3% of `K`'s MAE (France: -2.1%), so
  attention is not credited. `M`'s MAE on the 4 screen months is at most 1.2 times K1's.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of whole calendar months of target days, with the seeds 0, 1, and 2 paired, through
  `studies.bootstrap.bootstrap_difference_at_level`, and a t-test over the 41 monthly differences
  that must agree in sign at the same level. C1 is the per-row absolute error of `M` minus 0.98
  times that of K1, C2 is `M` minus `Q`, and C3 is `M` minus `K`. Supported: C1's upper bound and
  C2's upper bound are below zero. Small gain: C1's upper bound is not below zero, the plain
  difference of `M`'s MAE and K1's has an upper bound below zero, and C2's upper bound is below
  zero. Partly supported: C1's upper bound or the plain difference's is below zero and C2's
  interval contains zero, or C2 was not run. Refuted: the plain difference's lower bound is above
  zero. Inconclusive otherwise. C3 credits the attention only when its upper bound is below zero.
  The 2% threshold is set by the cost of adopting the network, which is slower to train and to
  serve than K1; it is not copied from France.
benchmark: >-
  Experiment 799's K1 (stored forecasts, 3 seeds), experiment 793's additive model with a Kalman
  filter (`GK`), NESO's National Demand Forecast at 09:00 UTC, the debiased NESO forecast, the same
  hour of last week, and the month-by-hour climatology, on experiment 799's rows.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the MAPE, the MAE normalised by mean
  demand, the 11-quantile score, and the coverage and pinball loss at the 1%, 5%, 95%, and 99%
  quantiles beside it, sliced as in experiment 799.
verdict: inconclusive
best_arm: >-
  K1 of experiment 799 has the lowest mean absolute error (MAE) of the neural networks, 752 MW over
  29,925 hours; M, the axial-attention network, scores 770 MW. Plain difference M minus K1 +18.2
  MW, 98.33% interval -50.3 to +94.8 MW; C1 (M minus 0.98 times K1) +33.3 MW, interval -34.1 to
  +109.4 MW. Attention is not credited: C3 (M minus the read-out without attention) -28.9 MW,
  interval -78.5 to +42.1 MW.
headline: >-
  The axial-attention neural network, which reads the last 14 days as a grid, has no better average
  error than the K1 neural network of experiment 799 on Great Britain's national demand (MAE 770 MW
  against 752 MW, a difference of +18 MW with a 98.33% interval of -50 to +95 MW), so the experiment
  cannot say that either is better. Replacing 12 of its 14 history days with random days 15 to 365
  days older makes the error 64 MW higher than M's (C2, M minus the placebo, interval -125 to -17
  MW), so the recent days matter. The same network without attention scores 799 MW, and the interval
  of the difference (-78 to +42 MW) contains zero, so nothing here credits the attention. NESO's
  day-ahead forecast scores 650 MW, better than every neural network here, and the attention
  network's 5% to 95% band holds the demand in 80% of hours, not 90%.
lessons: >-
  The paired 98.33% interval of the plain difference between M and K1 runs from -50 MW to +95 MW,
  so a gain of 2% of K1's MAE (15 MW) cannot be resolved on 41 months of national demand. The
  placebo that keeps the day before and the week before but draws the other 12 history rows from
  random days 15 to 365 days older scores 834 MW against M's 770 MW (C2, interval -125 to -17 MW),
  so the recent days carry information; C2 cannot separate the choice of days from their recency
  and from the recent demand level. M's seeds disagree more than K1's, so the three-seed average
  of M's median (728 MW) beats K1's (733 MW) although the planned contrast, on the mean of the
  per-seed MAEs, does not (post hoc, no interval). The forecasts of M sit 86 MW above the demand on
  average and its quantile bands are too narrow. A history row of a grid supply point group is
  usually hidden for 6 to 8 days by Elexon's publication delay, so a grid must mask each token by
  its own publication time.
take_home_message: >-
  Reading the last 14 days of Great Britain's electricity demand as a grid with attention did not
  forecast the next day's national demand better than the simpler K1 network, and the experiment
  could not tell the two apart (770 MW against 752 MW average error, with an interval for the
  difference of -50 MW to +95 MW). The recent days do matter, because random older days made the
  forecast worse, but nothing here shows that attention helps, and NESO's own forecast (650 MW) is better
  than both networks. The result narrows the next step to cheaper changes to K1 and to its inputs,
  not a bigger network.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Do not build a 14-day axial-attention network for national demand to gain accuracy over K1,
    because the plain difference from K1 was +18 MW with an interval of -50 to +95 MW (verdict section).
  - >-
    Keep the most recent days in the inputs of a national-demand network, because replacing 12 of
    the 14 history days with random older days raised the MAE by 64 MW (C2).
  - >-
    Score a read-out without attention before crediting attention, because the same network without
    attention was within noise of the full network (C3, -29 MW, interval -78 to +42 MW).
  - >-
    Compare every national-demand network with NESO's day-ahead forecast first, because it scored
    650 MW against 752 MW for K1 and 770 MW for the attention network (scores of every arm).
  - >-
    Read the MAE of the seed-averaged median beside the mean of the per-seed MAEs when a network
    has seed-to-seed spread, because they differ by 43 MW for the attention network and 19 MW for K1
    (verdict section).
  - >-
    Mask each history token of a regional series by the publication time of its newest settlement
    run at the sample's own origin, because Elexon's regional values reach the public 5 to 10 days
    after the settlement day (visibility figure).
  - >-
    Check the 5% and 95% quantile coverage of a mixture-density network and widen its bands before
    reading its quantile score, because the attention network's 5% to 95% band held the demand in
    80% of hours (calibration figure).
---

**We asked whether a neural network that looks back across the last 14 days of Great Britain's
electricity demand forecasts the next day's national demand better than a simpler neural network.**
We call the look-back network `M`. The simpler network is "K1" of [experiment 799 (national demand
GB part 2: the K1 neural network on Great
Britain)](../00799-national-demand-gb-part-2-k1-network/result.md). K1 reads only yesterday morning
and the same day of last week.

**`M` uses attention, a mechanism that lets the network weight the past days whose weather and day
of the week resemble the day being forecast.** Axial attention applies the attention within each day
and then across the days. `M` follows the design of [experiment 713 (an axial-attention demand
network)](../00713-msa-axial-attention-demand-network-part-1/result.md), which forecast six
substations of National Grid Electricity Distribution (NGED) slightly better than a reference
forecast, as rebuilt for France in [experiment 780 (national demand France part 3: the
axial-attention network)](../00780-national-demand-france-part-3-msa-network/result.md). We thank
the National Energy System Operator (NESO) and Elexon for publishing the demand, forecast, and
settlement data that this experiment reads.

**We trained `M` as K1 was trained, on the same weather forecasts, and scored both for every hour
from 1 January 2023 to 31 May 2026.** K1's forecasts are those stored by experiment 799. Each
forecast covers the next British calendar day and is issued at 09:00 UTC (Coordinated Universal
Time) on the day before. We scored each forecast against the national demand that NESO measures in
real time, which Elexon publishes as "INDO" (the initial national demand outturn). We also tested
two changes to `M`: replacing 12 of the 14 most recent days with random days that are 15 to 365 days
older, and removing the attention.

**The two networks forecast about equally well, and the experiment could not tell them apart.** The
error is the mean absolute error (MAE) of the median hourly forecast. `M`'s average MAE was 770
megawatts (MW) against 752 MW for K1. The difference of +18 MW has a 98.33% interval of -50 to +95
MW, which is the range that 98.33% of resamples of whole calendar months give, and a positive
difference means `M` was worse. Replacing 12 of the 14 most recent days with random older days made
`M` worse by 64 MW (interval -125 to -17 MW), so the recent days carry information that older random
days do not. Removing the attention changed the error by -29 MW (interval -78 to +42 MW). That
interval includes zero, so we cannot credit the attention itself. NESO's own day-ahead forecast
scored 650 MW, better than every neural network here. `M`'s forecast band between its 5% and 95%
quantiles held the measured demand in 80% of hours, where a calibrated band holds 90%, against 87%
for K1.

**The interval rules out a gain larger than about 50 MW from reading the last 14 days with
attention, and it narrows the next step to changes that are cheaper than a new network.** The
maintainer asked for this experiment although the series plan said to run it only if the French
experiment 780 had succeeded, so the experiment is exploratory. `M` is slower to train and to serve
than K1, and the experiment found no gain to justify the extra work. The verdict is
**inconclusive**.

## Terms used on this page

- **Chain:** one training run of one arm, for one monthly fold and one seed, in two steps.
- **GB:** Great Britain. **ECMWF:** the European Centre for Medium-Range Weather Forecasts.
  **BMRS:** Elexon's Balancing Mechanism Reporting Service.
- **Token:** one hour of one series on one day of the grid, holding that hour's demand, weather, and
  calendar values.
- **Grid:** the table that one forecast reads, with 25 hour columns and 15 day rows. Row 0 is the
  target day, and rows 1 to 14 are the 14 days before it, newest first.
- **Measured cutoff:** the latest hour whose demand a forecaster has at the origin, here one hour
  before the origin.
- **Settlement run (vintage):** one published version of Elexon's regional values; later runs
  replace earlier ones.
- **ENS:** the 51-member ensemble weather forecast of the European Centre for Medium-Range Weather
  Forecasts. **INDO:** the initial national demand outturn that Elexon publishes. **AGV:** Elexon's
  regional demand for a grid supply point (GSP) group, one of the 14 areas that the electricity
  distribution licences divide Great Britain into. **MAE:** the mean absolute error of the median
  forecast. **MAPE:** the mean absolute percentage error. **Quantile score:** the mean pinball loss
  over the 11 stored quantiles, in MW.
- **`M`** is the axial-attention network. **K1** is experiment 799's network. **`Q`** is `M` with 12
  of its 14 history days drawn at random from days 15 to 365 older (the placebo). **`K`** is `M`
  with its attention layers removed, so the forecast is a learned weighted copy of the 14 history
  days.
- **`G` and `GK`:** the additive model without and with a Kalman filter of [experiment 793 (national
  demand GB part 1: data, benchmarks, and the additive
  model)](../00793-national-demand-gb-part-1-data-benchmarks-and-gam/result.md). **NESO** is NESO's
  National Demand Forecast at 09:00 UTC, and **NESO debiased** is the same forecast with its mean
  error over the previous 28 days removed.
- **C1, C2, and C3:** the three planned contrasts. C1 is `M` minus 0.98 times K1, C2 is `M` minus
  `Q`, and C3 is `M` minus `K`. A negative difference means `M` is better.
- **Post hoc:** a reading added after the scores were seen.
- **Interval:** a 98.33% interval is the range of a difference that 98.33% of 20,000 resamples of
  whole calendar months of target days produce, with the seeds paired. The level is 95% corrected
  for three planned contrasts.
- **Screen months:** 2025-01, 2025-04, 2025-07, and 2025-10, scored first, with every number from
  them interim.

## Verdict

**The verdict is inconclusive, and attention is not credited.** The plan's decision rule has four
other verdicts, and none of the four holds. "Supported" needs C1's upper bound below zero, and it is
+109.4 MW. "Small gain" needs the plain difference's upper bound below zero, and it is +94.8 MW.
"Partly supported" needs C1's or the plain difference's upper bound below zero, and neither is.
"Refuted" needs the plain difference's lower bound above zero, and it is -50.3 MW. The plain
difference of `M` and K1 spans zero. C3 credits the attention only when its upper bound is below
zero, and it is +42.1 MW.

| Contrast | Estimate (MW) | Share of the reference MAE | 98.33% bootstrap interval (MW) | t interval over 41 months (MW) | Months within season (MW) | 3-month blocks (MW) |
|---|---|---|---|---|---|---|
| C1: `M` minus 0.98 times K1 | +33.3 | +4.5% of 0.98 times K1 | -34.1 to +109.4 | -13.2 to +82.0 | -8.1 to +78.8 | -7.8 to +72.6 |
| C2: `M` minus the placebo `Q` | -63.5 | -7.6% of `Q` | -125.0 to -17.2 | -110.8 to -18.2 | -105.6 to -26.7 | -108.8 to -24.2 |
| C3: `M` minus the read-out without attention `K` | -28.9 | -3.6% of `K` | -78.5 to +42.1 | -74.4 to +17.8 | -66.5 to +15.3 | -68.8 to +14.0 |
| Plain: `M` minus K1 | +18.2 | +2.4% of K1 | -50.3 to +94.8 | -28.7 to +67.4 | -24.2 to +64.2 | -23.7 to +57.5 |

**Only C2 resolves, and its sign is the finding.** The look-back network beats the placebo by 64 MW
and `M` was better in 29 of the 41 months, so the recent days carry information that 12 random
older days do not. C2 cannot say whether the choice of days, their recency, or the recent demand
level carries it. C1, C3, and the plain difference all span zero, and the two sensitivity
resamplings (whole months resampled within each season, and moving blocks of 3 months) change no
verdict. The half-width of the plain difference's interval is 72.6 MW (9.7% of K1's MAE), so a gain
of 2% of K1's MAE (15 MW) could not have been resolved.

**The fine-tune rule does not explain C2 (post hoc).** The fine-tune step always keeps at least one
epoch, so its kept state can be worse than the state before the fine-tune. That happened in 42.3% of
`M` chains (52 of 123), 54.5% of `Q` chains (67 of 123), and 48.8% of `K` chains (60 of 123). The
audit tested whether the rule costs error: within each month, chains that kept a worse state score
no worse on the test MAE (-38.6 ± 23.8 MW for `M`, +1.7 ± 27.7 MW for `Q`, and -47.3 ± 25.2 MW for
`K`), and C2 stays negative in every subset of chain pairs. The rule therefore shows no loss of
accuracy. The gap is smaller than in experiment 780 (61% of `M` chains against 88% of `Q` chains),
and C2's upper bound of -17.2 MW sits below zero in every resampling. The `Q` arm also shows the GSP
groups older visible demand than `M` does, because the groups' newest history rows are usually still
hidden (see Visibility under Checks), but only the national series is scored, and its rows are
almost always visible, so the difference acts on the scored forecast only through the training of
the pooled groups.

**On the three-seed average of the median, `M` is 5.6 MW ahead of K1 (post hoc, no interval).** The
planned contrasts use the mean of the per-seed MAEs, which is 770.4 MW for `M` and 752.2 MW for K1.
The MAE of the mean of the three seeds' medians is 727.6 MW for `M` and 733.2 MW for K1. The three
`M` seeds disagree more than the three K1 seeds, so averaging them lowers the MAE more (by 43 MW
against 19 MW), and a deployment that averaged seeds would see a smaller gap than the planned
contrast does. The gap of 5.6 MW is far inside the interval of the plain difference.

### Scores of every arm

The table gives the 29,925 hours of the 41 scored months. The mean error is the measured demand
minus the median forecast, so a negative value means the forecast is above the demand on average.

| System | MAE (MW) | MAPE (%) | Mean error (MW) | Quantile score (MW) | q05 and q95 coverage (%) |
|---|---|---|---|---|---|
| NESO | 649.6 | 2.5 | -2.2 | not available | not available |
| NESO debiased | 656.1 | 2.6 | +2.6 | not available | not available |
| K1 | 752.2 | 2.9 | -24.4 | 214.1 | 7.3 and 94.5 |
| `M` | 770.4 | 3.0 | -86.0 | 219.1 | 11.0 and 91.4 |
| `K` | 799.3 | 3.1 | -112.6 | 228.4 | 11.6 and 92.2 |
| `Q` | 833.9 | 3.2 | -50.8 | 240.5 | 11.1 and 90.4 |
| `GK` | 870.0 | 3.4 | +36.0 | not available | not available |
| `G` | 910.0 | 3.6 | +35.1 | not available | not available |
| Same hour last week | 2,103.3 | 8.1 | -20.8 | not available | not available |
| Month-by-hour climatology | 2,933.9 | 12.0 | -2,592.2 | not available | not available |

The MAE normalised by mean demand is 2.9% for `M` and K1, 3.0% for `K`, 3.2% for `Q`, and 2.5% for
the two NESO forecasts. **NESO's forecast beats every neural network by 100 MW or more, and the
debiased NESO forecast is no better than the raw one.** NESO's inputs are not fully published, so
the comparison does not say why its forecast is better. `M`'s tails: the pinball loss at the 1% and
5% quantiles is lower than K1's (40.0 and 119.7 MW against 43.5 and 122.5 MW), and at the 95% and
99% quantiles it is higher (103.6 and 29.4 MW against 95.7 and 25.5 MW). `M`'s bands are too narrow:
its 1% quantile lies above the demand in 3.9% of hours (K1: 2.8%), and its 99% quantile lies below
the demand in 2.7% of hours (K1: 1.3%).

### Temperature deciles

**The decile table is exploratory, with no intervals.** `M` is ahead of K1 in only 2 of the 10
deciles (the second and the fourth coldest) and behind it in the other 8, by 58 MW in the eighth.

| Decile of daily mean temperature (days) | Range (°C) | `M` | K1 | NESO |
|---|---|---|---|---|
| 1 (125) | -1.5 to 4.3 | 879 | 870 | 703 |
| 2 (125) | 4.3 to 6.5 | 824 | 842 | 676 |
| 3 (125) | 6.5 to 7.9 | 844 | 761 | 719 |
| 4 (124) | 8.0 to 9.3 | 819 | 835 | 680 |
| 5 (125) | 9.3 to 10.5 | 937 | 904 | 693 |
| 6 (125) | 10.5 to 12.1 | 774 | 754 | 659 |
| 7 (124) | 12.1 to 13.6 | 700 | 695 | 632 |
| 8 (125) | 13.6 to 15.5 | 672 | 614 | 596 |
| 9 (125) | 15.5 to 17.4 | 617 | 612 | 564 |
| 10 (124) | 17.4 to 22.2 | 638 | 634 | 573 |

### Pre-registered predictions

- **C1 predicted `M`'s MAE within 3% of K1's.** The plain difference is +2.4% of K1, inside the
  range, so the prediction holds and C1 is inconclusive as predicted.
- **C2 predicted -8% to -20% of `Q`'s MAE.** The observed -7.6% is just outside the range, in the
  direction predicted and 0.4 percentage points short of the smallest predicted effect. The smaller
  size than on France is not explained by the fine-tune rule (see C2 above), and the experiment did
  not find another cause.
- **C3 predicted a difference within 3% of `K`'s MAE.** The observed -3.6% misses the predicted
  range by 0.6 points, and the interval of -78.5 to +42.1 MW contains the predicted range.
- **`M`'s MAE on the 4 screen months was predicted at most 1.2 times K1's.** The observed ratio is
  1.055 (720.8 MW against 682.9 MW).

### Interim screen

**The screen months do not predict the full window, and the full window sets the verdict.** On the 4
screen months (interim, 3 seeds, 2,953 hours) the MAEs are 682.9 MW for K1, 712.6 MW for `Q`, 715.9
MW for `K`, and 720.8 MW for `M`. `M` is behind all three on the screen, and `Q` and `K` are within
9 MW of `M`. Over 41 months `M` is ahead of `Q` and `K`. The futility gate advanced on the ratio of
1.055, and no chain failed.

### Where `M` wins and loses (exploratory, post hoc, no intervals)

| Slice (hours) | `M` | K1 | NESO | NESO debiased | `GK` |
|---|---|---|---|---|---|
| Whole window (29,925) | 770 | 752 | 650 | 656 | 870 |
| Summer, June to August (6,623) | 627 | 611 | 555 | 560 | 764 |
| Winter weekdays, no bank holiday (5,447) | 822 | 871 | 671 | 681 | 903 |
| Evening peak, 17:00 local time (1,247) | 877 | 921 | 741 | 759 | 970 |
| Coldest tenth of days (3,024) | 882 | 872 | 703 | 702 | 855 |
| Days below 0 °C (264) | 930 | 1,040 | 483 | 477 | 829 |
| England and Wales bank holidays (720) | 1,256 | 1,215 | 805 | 844 | 1,251 |
| 24 December to 1 January (671) | 1,457 | 2,162 | 805 | 835 | 1,670 |
| Sunniest tenth of summer middays (84) | 954 | 792 | 745 | 646 | 804 |

**`M` is ahead of K1 on winter weekdays, on the evening peak, below 0 °C, and over Christmas, and
behind it in summer, on bank holidays, on the coldest tenth of days, and on the sunniest middays.**
By season `M` and K1 score 913 and 881 MW in winter, 750 and 721 MW in spring, 627 and 611 MW in
summer, and 769 and 782 MW in autumn. These are point estimates of one network over one window, with
no interval. `M`'s largest single-day error (seed 0) is Monday 25 December 2023 (4,047 MW, against
2,850 MW for K1 and 1,106 MW for NESO), a day on which every network and the additive model forecast
poorly. The scores of the 14 GSP groups are not published here, because Elexon's open settlement
data names no licence for re-publication.

### Read-out weights and attention

**The read-out copies the day a week before the target day most, and the day type changes which
weeks it weights most.** On a Tuesday to Friday target the largest weight is on row 7 (0.149), and
on a Sunday it is 0.311, with a second peak on row 14 (0.232), two weeks back. On bank holidays, the
day after one, and the Christmas period, the largest weight falls on row 8 (0.173). The attention
maps of five target days show the largest cell at 0.17 to 0.29, on a history row 3 to 14 days before
the target day in every panel, and the mean weight on the target row itself is 0.02 to 0.03. Both
figures are seed 0 and describe where this network looks, not that looking helps: C3 gives no credit
to the attention.

## Figures

![The training and held-out loss of each arm, for two training steps](losses.svg)

**The figure draws the training loss and the held-out loss of each arm for seed 0 and the test month
July 2025, with the kept epoch marked.** `M` stopped its first step at epoch 25 of 32 and its
fine-tune at epoch 3 of 10. `K`'s fine-tune kept epoch 0, the state after its first trained epoch.
No chain stopped at an epoch cap.

![Winter and summer weeks and six single days of demand and three forecasts](forecast_weeks.svg)

**The figure draws measured demand, `M` with its 10% to 90% band, K1, and NESO's forecast for a
cold winter week (6 to 12 January 2025) and a sunny summer week (12 to 18 June 2023), and for six
single days.** The `M`, K1, and NESO MAEs are 780, 1,224, and 708 MW in the winter week and 616,
541, and 519 MW in the summer week. All forecasts are issued at 09:00 UTC on the day before and
cover the next calendar day, and `M` and K1 are seed 0. The forecasts follow the demand's daily
shape, and each is drawn from the stored hourly values with no flat hold.

![Mean absolute error by local hour and by month](error_by_hour_and_month.svg)

**The figure draws the MAE of `M`, K1, NESO, NESO debiased, and `GK` by local hour of the day (top)
and by target month (bottom).** `M`, K1, and NESO are worst at hour 13, where `M` reaches 1,119 MW.
`M`'s monthly MAE runs from 539 MW (August 2025) to 1,652 MW (February 2024).

![Attention weights across the 15 grid rows for five target days](attention_days.svg)

**The figure draws `M`'s across-day attention weight, by hour, for a winter weekday, a bank holiday,
a Christmas-period day, a summer Sunday, and the coldest day.** The rows are the target day and the
14 days before it, newest first. Each panel has its own colour scale, so a colour in one panel does
not stand for the same weight in another.

![Mean read-out weight of each history day, by target day type](readout_weights.svg)

**The figure draws how much of each history day `M`'s read-out copies, averaged over the target
day's hours, for five types of target day.** The weights of one hour sum to 1. Seed 0, 1,247 target
days in all.

![The 41 monthly differences of each planned contrast](monthly_differences.svg)

**The figure draws the 41 monthly differences of C1, C2, C3, and the plain difference.** The mean
of the monthly differences is +34.4 MW for C1, -64.5 MW for C2, -28.3 MW for C3, and +19.4 MW for
the plain difference. `M` is better than K1 in 17 of the 41 months and better than `Q` in 29.

![Coverage of the 11 quantiles of `M` and K1](calibration.svg)

**The figure draws the share of hours below each of the 11 quantiles, minus the quantile's level,
for `M` and K1.** At the lower quantiles `M`'s coverage exceeds the level by up to 7.5 points, and
at the upper quantiles it falls short by up to 4.0 points. K1's coverage is within 2.3 points of the
level at every quantile.

![The visibility of the history rows of the national series and of the GSP groups](visibility.svg)

**The figure draws the first history row whose demand a forecaster can fully see at the origin,
for the national series and for the GSP groups.** The national series sees its demand from row 2 in
97.1% of 448 samples. The GSP groups see theirs from row 6 in 38.6%, row 7 in 14.3%, row 8 in 37.3%,
and row 9 in 4.9% of 6,272 samples, because Elexon's regional values reach the public 5 to 10 days
after the settlement day.

![MAE by slice](slices.svg)

**The figure draws the slice table above as bars.** It carries no intervals.

## Checks

- **Median forecast minus mean forecast:** the mean forecast is approximate, integrated from the 11
  stored quantiles by the trapezoid rule over the quantile levels, with linear tails extending the
  outermost segments to levels 0 and 1. The median minus this mean, averaged over the 29,925 hours
  and the seeds, is +4.6 MW for `M`, +4.4 MW for `K`, +6.6 MW for `Q`, and +1.4 MW for K1, so the
  average spread shift is at most about 7 MW. The mean error of the median against the measured
  demand (measured minus median) is separate: -86.0 MW for `M`, against -24.4 MW for K1. `M`'s
  forecasts sit above the demand on average, which is a bias that a later correction could remove.
  Only the national series is scored, so there is no table by site.
- **Error of the median forecast beside every quantile-score contrast:** the planned contrasts are
  on the MAE of the median, and the quantile score is the mean pinball loss over 11 quantiles. `M`'s
  quantile score is 219.1 MW against 214.1 MW for K1 (+5.0 MW), `K`'s is 228.4 MW, and `Q`'s is
  240.5 MW. The quantile-score contrast of `M` and K1 has the same sign as the MAE contrast (+18.2
  MW), and `Q` is worse than `M` on both measures, in line with C2.
- **Look-ahead test:** `e00801_lookahead.py` ran on the full window on 13 December 2026, before any
  fit, and its report is part of the launcher's gate. It found 739,440 ENS target rows over 448
  target days that pass every rule. For the 6,720 samples, `M`'s history holds 2,251,695 tokens, of
  which 1,285,998 carry visible demand, and 255 history rows are absent. Under the placebo the
  history holds 2,246,880 tokens, of which 2,018,914 carry visible demand, and 465 rows are absent.
  The poison test passes for all 6,720 samples of each draw. The test compared 4,000 weather values
  with the ENS files and 19,193 demand values with the vintage tables, and found no difference.
- **Anonymisation:** no NGED generator or substation series enters this experiment, so no
  anonymisation applies. Every series is public.
- **Visibility:** the history rows of the GSP groups are mostly hidden for a week, as the visibility
  figure shows, and the code masks each token by its own publication time. The national series' rows
  are visible from row 2 in 97.1% of samples.
- **Late ENS runs:** no ENS run before June 2026 was committed more than 9 hours after its
  initialisation, so the rule that drops a history row whose run was committed after the origin
  drops no row of any scored fold. The 15 runs of November 2026 that are later all share one commit
  time in the commit table and lie in the sealed block, which no script reads.
- **Failures and kills:** 0 of the 369 chains failed, and none was killed and rerun, because the
  time log holds exactly one entry per chain. Every planned chain finished (36 in the screen, 111 in
  the main stage, and 222 in the comparison).
- **Epoch caps:** no chain reached the 60-epoch cap of the first step or the 40-epoch cap of the
  fine-tune.
- **Fine-tune kept-worse share:** 42.3% for `M`, 54.5% for `Q`, and 48.8% for `K` (see C2 above).
- **Review markers:** the report confirms that the review markers `code_review`,
  `fixed_code_review`, and `smoke_review` exist and that 18 script hashes match. The look-ahead
  report is current for the code, and the pinned hashes of 14 imported files of experiments 799,
  778, 713, 559, and 397 match their commit `66ce4d657`.
- **Edit after the runs:** after all 369 chains finished, `test_e00801_code.py` lost one test (a
  check for a workstation path, which the repository's own `tests/test_no_absolute_home_paths.py`
  already makes), so the file's hash differs from the one the review markers record. No script a
  chain runs changed, and the chain fingerprint in each `done.json` still matches.
- **Compute:** the time log sums to 11.48 GPU-process-hours (screen 1.35, main 4.00, comparison
  6.13) against a plan of 38.2, and no stop line was reached. `M`'s first chain took 0.039
  GPU-process-hours against the 0.114 the plan estimated, because the plan scaled experiment 780's
  rates measured while three chains shared the GPU. The host memory peak of the screen stage's unit
  was 4.4 GB, the scorer's peak was 1.9 GB (465 MB for the screen), and the peak GPU memory in the
  smoke test was 2,230 MiB for `M` and `Q` and 1,240 MiB for `K`.
- **Audit triggers that fired:** see "Audit and triage" below.

### Input bugs and how they were found

**No bug in a stored input changed a published number, and the bugs that existed were found by
review before any fit.** Each line gives the bug, how it was detected, and how it was corrected.

- **Regional demand values hidden by their publication time.** Elexon's regional values reach the
  public 5 to 10 days after the settlement day, so a GSP group's newest history rows are unknown at
  the origin. The plan found it in the vintage table of experiment 799, and the world builder masks
  each history token by the publication time of its newest settlement run, at each sample's own
  origin. The first fully visible row of a GSP group is 6 to 8, and experiment 780's single cutoff
  per region does not apply here.
- **A single cutoff per region would have shown unpublished values.** The code that the world
  builder copied from experiment 780 gave every region one cutoff, which on GB data lets a regional
  value into the grid that a forecaster did not yet have. The Opus review of the plan found it, and
  the builder now holds visibility per token and the copied `assert_history_known` checks each
  token's publication time.
- **Published runs after the origin counted as present.** `has_demand` counted a day's demand as
  complete when a run existed, even a run published after the origin, and a missing INDO hour could
  drop a whole history row. The first code review found it, and the world now holds the second at
  which every token of a day had a run (`demand_complete_second`), compared with each sample's
  origin, and a history row needs only its weather.
- **A hidden NaN multiplied by zero stayed NaN.** The read-out multiplied a hidden token's value by
  a zero mask. A NaN in a hidden token would have turned the forecast into NaN. The code review
  found it, `torch.where` now replaces the hidden tokens, and a test poisons them with NaN.
- **A NaN run survived `drop_nulls`, and a time up to 1 second after the origin counted as
  visible.** The code review found both. A NaN value is dropped when the index is built, and seconds
  round up.
- **The cache of ENS means was never invalidated.** A stale cache would have survived a change in
  the ENS files. The code review found it, and the cache is rebuilt when its number of runs differs
  from the number of run files.
- **The look-ahead check sampled columns 0 to 23 and missed column 24.** Column 24 exists only on
  the day the clocks go back. The review found it, and the check samples 0 to 24.
- **The placebo check promised a lockdown check it did not make.** It now fails on a drawn row that
  is a lockdown day, has incomplete weather, or had an unpublished demand token at the origin.
- **The plan's count of 88 late ENS runs could not be reproduced.** The count of late runs came from
  the implementer's note. We measured the real count, none before June 2026, and wrote it into the
  plan.
- **Stale records and fingerprints.** The launcher refused no stale look-ahead report, a failure
  record survived a rerun, and the chain fingerprint hashed only some of the files a chain runs. The
  code review found each, and the launcher, the report, and the fingerprint now check them.

### Audit and triage

**The audit re-derived every headline number from the raw stored forecasts by its own code, and
nothing changed the verdict or the sign of a planned contrast.** The report is the private file
`data/ml-experiments/briefs/801_audit_2026-12-14.md`. It found the same 29,925 hours for every arm
and no crossing quantile, and it reproduced the MAEs, the t intervals to 0.01 MW, and the bootstrap
bounds within about 1 MW. Leaving out any one month flips no contrast's sign. Triage, one line per
finding:

1. **Trigger 2 (a result contradicts its prediction) fires, in size only:** C2 is -7.6% against a
    predicted -8% to -20%, and C3 is -3.6% against a prediction within 3%. The first explanation,
    the fine-tune rule, had been asserted and not tested. The audit tested it and found no loss of
    accuracy, so the rule does not explain C2, and no other cause was found.
2. **The quantile score was labelled CRPS:** it is the mean pinball loss over the 11 quantiles,
    about half a CRPS approximated from them. The label is now "quantile score". Rankings and signs
    are unchanged.
3. **"Median of the three seeds' forecasts" is the mean of the seeds' medians:** the label is now
    correct. The true median gives 731.7 MW for `M` and 737.3 MW for K1, the same gap of 5.6 MW.
4. **Seed pairing between `M` and K1 is arbitrary,** because the two networks share nothing. The
    published pairing gives the widest of the 6 possible intervals (half-widths 59 to 72 MW), and
    all 6 contain zero. C2's pairing is real, and C2 excludes zero by the two methods that do not
    depend on pairing. No change to the verdict.
5. **Trigger 7 partly fires:** the GB series plan drops `M` as a finalist because the result is
    inconclusive. That means "not shown better", not "worse", and the seed-averaged median puts `M`
    5.6 MW ahead of K1 (post hoc, interval -50 to +43 MW). The verdict section says this.
6. **Triggers 3, 5, and 6 do not fire:** the quantile-score contrasts have the signs of the MAE
    contrasts (`M` minus K1 +5.0 MW, C2 -21.3 MW, C3 -9.2 MW), `K` does not beat `M` over the 41
    months, and the plain interval's half-width of 72.6 MW is 0.79 times experiment 780's and 1.16
    times experiment 799's same-rows pair of networks (62.4 MW).

### Data sources and licences

The series plan's [data and licences
section](../national-demand-gb-plan.md#the-data-and-their-licences) and its [download
appendix](../national-demand-gb-plan.md#appendix-downloading-the-data) hold the sources, licences,
and snippets for replication, and [experiment
793](../00793-national-demand-gb-part-1-data-benchmarks-and-gam/result.md#data-sources-and-licences)
lists each source again. This experiment reads these sources:

- **Elexon's INDO and the national demand forecast:** the [BMRS data
  licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/),
  with the attribution "Contains BMRS data © Elexon Limited copyright and database right 2026."
- **Elexon's AGV, the regional demand:** the [open settlement data
  page](https://elexon.co.uk/data/open-settlement-data) states no licence, only that the data is
  provided "to download and use as part of ad hoc analysis". For that reason the page publishes no
  table of GSP groups.
- **NESO's historic demand data and embedded solar and wind forecasts:** NESO's [historic demand
  data](https://www.neso.energy/data-portal/historic-demand-data) and [embedded wind and solar
  forecasts](https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts), under the [NESO
  Open Data Licence v1.0](https://www.neso.energy/data-portal/neso-open-licence), with the
  attribution "Supported by National Energy System Operator Open Data."
- **ECMWF ENS:** Dynamical's [copy of the ECMWF IFS
  ENS](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/), under CC BY 4.0,
  with the attribution "ECMWF IFS ENS forecast data processed by dynamical.org from ECMWF Open
  Data."
- **Bank holidays:** GOV.UK's [bank holidays](https://www.gov.uk/bank-holidays.json) feed, under the
  Open Government Licence v3.0.
- **Population weights of the weather:** the Office for National Statistics' census 2021 and
  National Records of Scotland's census 2022 usual residents, under the Open Government Licence
  v3.0, and NESO's outlines of the 14 licence areas under the NESO Open Data Licence.

## Method

### Architecture

- **The grid:** one sample is one series and one origin. Row 0 is the target day and rows 1 to 14
  are the 14 British calendar days before it, newest first. Each row has 25 columns, one per hour
  of the British day in order. Column 24 exists only on the day the clocks go back, and the missing
  hour on the day the clocks go forward is masked.
- **Weather block, 13 columns:** the population-weighted means of 10 variables of the ENS forecast
  (2 m temperature, 2 m dew point, downward short-wave and long-wave radiation, the 10 m and 100 m
  wind components, precipitation, and the 925 hPa temperature), the inversion `t925_minus_t2m_mean`,
  and two products of the forecast with the embedded solar and wind capacity. History rows read the
  same 13 columns.
- **Temperature-history block, 11 columns on the target row:** the temperature smoothed over 12,
  36, and 96 hours; the heating and cooling degree-hours over 24 and 72 hours; the day's minimum
  and maximum temperature; the day-to-day change of the mean temperature; and the 24-hour mean of
  the short-wave radiation.
- **Date-time block, 19 columns:** among them the hour of the day, the weekday, a bank-holiday flag,
  the school-holiday share, the days from Christmas, the clock-change flags, the sun height, the day
  of year, and NESO's embedded solar and wind capacity as known at the origin.
- **Mixer block, 12 columns:** the member spreads of the ENS variables, `lead_scaled`, and a flag
  that marks a fallback to last week's lag.
- **Which run each row reads:** the target row reads the newest ENS run that experiment 793's
  commit-time table says was committed by the origin. Rows 2 to 14 read the first 24 hours of the
  same day's own 00:00 UTC run, and a row whose run was committed after the origin does not exist
  for that sample. Row 1 reads the target row's run when its own run is newer. Every history row
  also reads the date-time columns and the series' standardised demand, masked token by token by
  the publication time of its newest settlement run.
- **Network:** width 64, experiment 713's weather and date-time encoders, an embedding per series,
  a learned hour-of-day embedding, an age embedding per history row, two axial blocks (attention
  within each day, then across days at each hour, 4 heads each), and experiment 713's similar-day
  read-out with a day-type table extended to British day types. The output is a mixture of three
  Gaussian components read as 11 quantiles.
- **Day types:** weekday, Saturday, Sunday, bank holiday (England and Wales, or Scotland for the
  GSP groups `_N` and `_P`), the day after a bank holiday, and the Christmas period. A day-type
  prior tells a bank-holiday target to attend to bank-holiday history days.
- **Series:** Great Britain (INDO) and the 14 GSP groups, pooled as in experiment 799, so 15
  series. Only Great Britain is scored.
- **No look-ahead:** every run a row reads is known at the origin, as the look-ahead test checks.
  The history weather is the day's own 00:00 UTC ENS run, not a later analysis.
- **`Q` differs:** rows 1 and 7 are kept and the other 12 history rows are drawn at random without
  repeats from days 15 to 365 before the target day, with a fixed seed per target day, only from
  days with a complete row. Each drawn row takes the age embedding of the row position it fills.
- **`K` differs:** the attention layers of the two axial blocks are removed, and the blocks keep
  their transition layers, so the forecast is the learned similar-day read-out over the 14 history
  rows.

### Training regime

- **Training data:** the ENS forecasts and demand of experiment 799's training rows, up to each
  fold's training cutoff, with the lockdown days and the rows without a target dropped. Demand is
  standardised by each series' mean and standard deviation. Training targets are the newest
  settlement run published by each fold's cutoff, and the history tokens are the newest run
  published by each sample's own origin.
- **Loss:** the weighted negative log-likelihood of the three-component Gaussian mixture on the
  standardised demand, over every target token.
- **Optimiser:** AdamW with weight decay 1e-3 and gradient clipping at norm 1.0, 256 samples per
  batch.
- **Step 1:** learning rate 5e-4, at most 60 epochs, patience 6, and a 3-day embargo, on all ENS
  history. Experiment 799's K1 uses a cap of 100 epochs, and no chain here reached 60.
- **Fine-tune:** learning rate 2e-4, at most 40 epochs, patience 6, a 730-day window, a 90-day
  half-life, a 7-day embargo, and half weight on the next 7 days. The fine-tune always keeps at
  least one epoch, as in experiment 799. Both steps are those of experiment 710's recipe for
  training on ENS forecasts alone, as experiment 780 ran them.
- **Early stopping:** on one held week in 12, grouped by valid time.
- **Folds and seeds:** 41 monthly refits from January 2023 to May 2026, seeds 0, 1, and 2, for each
  of `M`, `Q`, and `K`, at the 09:00 UTC origin, so 369 chains of two steps each. The months from
  June 2026 are sealed and never read.
- **Compute:** one GPU process at a time on cores 8 to 13 in a `systemd-run --user` unit with
  `MemoryMax=12G`, one-thread BLAS, torch 2.15.0, 11.48 GPU-process-hours in all.
- **Reused code:** the network classes come from experiment 713's folder and the data code from
  experiment 799, imported and not edited. The world builder, the training loop, the launcher, the
  gate, and the scorer are copies of experiment 780's, adapted to British data. The adaptation is
  larger than a constant change, because the world holds demand and visibility per sample.

### Measurement

- **Rows:** the 29,925 hours of the 41 scored months at the 09:00 UTC origin that experiment 799's
  row set `gb_national_d1_09utc_hourly_2023_01_to_2026_05` holds. Every arm forecasts every row.
- **Metrics:** the MAE of the median against INDO, the MAPE, the MAE normalised by mean demand, the
  mean error, the quantile score over 11 quantiles, and the coverage and pinball loss at the 1%, 5%,
  95%, and 99% quantiles.
- **Benchmarks:** K1 (experiment 799's stored chains), `G`, `GK`, NESO, NESO debiased, the same hour
  last week, and the month-by-hour climatology.
- **Intervals:** the three planned contrasts and the plain difference at 98.33% (Bonferroni across
  three), from 20,000 resamples of whole calendar months through
  `studies.bootstrap.bootstrap_difference_at_level`, with arms paired on the seed, and a t interval
  over the 41 monthly differences required to agree in sign. The two sensitivity resamplings use
  months within each season and moving blocks of 3 months. The interim screen uses 95% intervals
  over weeks.
- **Verdict:** the rule in the front matter. Every number printed before the final scoring is
  labelled interim.

## What the next experiment should answer

**The next experiment should ask whether K1's inputs, and not its architecture, hold the remaining
gap to NESO's forecast.** NESO scores 650 MW against 752 MW for K1 and 770 MW for `M`, and the two
networks cover too few hours at the tails. Experiment 801 shows that a network reading 14 days
with attention does not close the gap, so a cheaper candidate is a correction of K1's recent bias
and a calibration of its bands, which this page suggests and does not commit.

## Files

- `ml-experiments/00801-national-demand-gb-part-3-msa-network/`: the experiment's code, each file
  named `e00801_*.py`. `e00801_settings.py` and `e00801_paths.py` hold the arms, stages, and stop
  lines. `e00801_world.py` builds the dense world with per-token visibility. `e00801_model.py`,
  `e00801_train.py`, and `e00801_chain.py` hold the network, the training loop, and one chain.
  `e00801_launch.py` runs the stages with the time log and stop lines, `e00801_gate.py` checks
  the review markers and the pinned hashes, and `e00801_lookahead.py` runs the look-ahead test.
  `e00801_score.py` and `e00801_report.py` score and print the results. The tests are
  `test_e00801_*.py`, and `HANDOVER.md` and `REVIEW_TRIAGE.md` record the state and the triage.
- `ml-experiments/00801-national-demand-gb-part-3-msa-figures/`: `e00801_figures.py` draws the nine
  figures and `figure_numbers.txt` records their numbers, and `e00801_checks.py` prints the checks.
  They live outside the code folder so that the review markers' hashes stay valid.
- `docs/ml-experiments/00801-national-demand-gb-part-3-msa-network/*.svg`: the nine figures.
- `data/ml-experiments/00799-national-demand-gb-part-2-k1-network/` (read): `chains/k1/` forecasts
  (the reference K1), `tables/` (the vintage and embedded tables and `rows_09utc/`), and `scores/`.
- `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/` (read): the
  benchmark forecasts, the origins tables, and the ENS hourly tables.
- `data/ml-experiments/00801-national-demand-gb-part-3-msa-network/` (written): `chains/{m,q,k}/`
  with each chain's networks (`model_ens.pt` and `model_finetune.pt`), loss histories, forecasts
  for Great Britain and the 14 GSP groups, and the attention weights of seed 0; `scores/` with
  `final.json`, `screen.json`, `verdict.json`, `slices.parquet`, `temperature_deciles.parquet`,
  `regional.parquet`, and `rows.parquet`; `logs/` with the time log and stage files; `review/` with
  the three markers; `lookahead/09utc.json`; and `approvals/comparison.json`.
