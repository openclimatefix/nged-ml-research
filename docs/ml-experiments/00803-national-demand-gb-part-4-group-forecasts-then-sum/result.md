---
id: "00803"
slug: national-demand-gb-part-4-group-forecasts-then-sum
title: >-
  Does forecasting Great Britain's 14 grid supply point groups first, and then learning how to sum
  their forecasts, beat a neural network that forecasts national demand directly?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs]
status: finished
date: 2026-12-14
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: about 1,000 short chains (111 full-run pairs
  of month and seed, each with 5 stage 1 fits for H1 and H2, 5 for H1-all15, 3 stage 2 fits, and a
  ridge fit, plus the 12 screen pairs), their forecasts for the 14 groups and Great Britain, the
  model state files, and the scores, all private. (2) More than one defensible design: yes (how
  the stage 2 training forecasts are made out of fold, what the summation network reads, how the
  encoders are trained), so each choice is fixed below with its reason. (3) Spans code whose
  callers cannot be named without searching: yes, it imports experiment 799's world builder,
  network, trainer, and scorer. New fit code, so the full review tier.
hypothesis: >-
  A neural network that sums the forecasts of Great Britain's 14 grid supply point (GSP) groups,
  with the forecasts of each group made by experiment 799's K1 network trained on the 14 groups
  alone, and with NESO's embedded solar forecast as an input to the group networks and to the
  summation network, forecasts the next British calendar day's hourly national demand, issued at
  09:00 UTC on the day before, with a lower mean absolute error (MAE) of its median than
  experiment 802's `K1-Ns` (experiment 799's K1 given the same NESO solar forecast, which
  forecasts the national series directly), over the 41 development months January 2023 to May
  2026.
prediction: >-
  Written before any fit. Experiment 802's `K1-Ns` scored 661.4 MW on the 4 screen months against
  682.9 MW for experiment 799's K1 (3.1% lower), so the plan expects `K1-Ns` to score 700 to 735
  MW over the 41 months against K1's 752 MW. C1 (`H1` minus `K1-Ns`): `H1`'s MAE between 3% below
  and 6% above `K1-Ns`'s; the most likely result is a difference inside the interval's half-width
  of 62 to 100 MW. C2 (`H2` minus `K1-Ns`): 0% to 7% above. C3 (`H1-all15` minus `K1-Ns`) and C4
  (`H1-all15` minus `H1`) were added after the screen, in which `H1-all15` scored 6.4% below
  `K1-Ns` (interim): C3 expects 6% below to 3% above, and C4 expects 0% to 4% below `H1`. C5 (`H1`
  minus `H2`): 0% to 3% below. D1 (`K1-Ns` minus K1, descriptive): 2% to 7% below. D2 (`H1` minus
  K1, descriptive): 6% below to 3% above. The plain sum of the 14 group medians has an MAE 8% to
  20% above K1's, because the groups are netted AGV demand and the national series is INDO. On the
  4 screen months, `H1-ins` scores 2% to 10% above `H1`, and `H1-held` scores 0% to 8% above `H1`.
  The direction of the bias that the out-of-fold forecasts carry is not predicted; the plan
  measures it. Stage 1's group MAE is within 3% of K1-Ns's group MAE.
decision_rule: >-
  Exploratory family of 5 contrasts (C1 to C5), each with a 99% interval (Bonferroni across 5)
  from 20,000 resamples of whole calendar months of target days over the seeds 0, 1, and 2,
  through `studies.bootstrap.bootstrap_difference_at_level`, and a t interval over the 41 monthly
  differences that must agree in sign at the same level. The verdict reads C1 as experiment 799's
  C1 does, with `H1`'s MAE against 0.98 times `K1-Ns`'s: supported when the upper bound is below
  zero and the t interval agrees; small gain when that interval contains zero and the plain
  difference's upper bound is below zero; refuted when the plain difference's lower bound is above
  zero; inconclusive otherwise. C1 answers the practical question (does the two-stage system beat
  K1) and cannot attribute a difference to the route, because stage 1 trains on different rows
  from K1 (C4, `H1-all15` minus `H1`, separates the two). A verdict of supported needs a gain of
  roughly 10% to 15% (the 2% margin plus the half-width), because the interval's half-width is 62
  to 100 MW (8% to 13% of `K1-Ns`'s MAE), while the smallest gain worth adopting is 2%. The 2%
  threshold is set by the cost of adopting two networks (stage 1 and stage 2) and a GPU refit of 5
  stage 1 fits each month, where K1 needs one network. C3 reads the same rule with `H1-all15` in
  place of `H1` and carries its own label; C2, C4, and C5 set no verdict, and each reports its
  interval and its sign. The screen-only controls (`H1-ins`, `H1-held`) and the `H1-P` arm sit
  outside the family and use a 95% interval.
benchmark: >-
  Experiment 802's `K1-Ns` (stored forecasts, same folds, seeds, and origin) is the comparator,
  and experiment 799's `K1` is the second reference. Experiment 793's stored `GK`, NESO's
  day-ahead forecast, the debiased NESO forecast, and the climatology are descriptive references.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the 11-quantile score, and the
  coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it, as in experiment 799;
  for each group, the MAE of the median against the group's settled take.
verdict: inconclusive
best_arm: >-
  `H1-all15` (stage 1 also trained on the national series): MAE 713.9 MW over 29,925 hours, against
  736.9 MW for `K1-Ns`; C3 -23.0 MW, 99% bootstrap interval -63.9 to +21.0 MW (post hoc). The
  verdict arm `H1` scored 734.3 MW; C1 -2.6 MW, interval -52.9 to +70.5 MW.
headline: >-
  A small second neural network that sums the forecasts of Great Britain's 14 grid supply point
  groups scored an MAE of 734 MW for the next day's hourly national demand, against 737 MW for the
  direct national network `K1-Ns` (C1 -2.6 MW, 99% interval -52.9 to +70.5 MW), so the verdict is
  inconclusive. Training the group networks on the national series as well scored 714 MW (C3 -23.0
  MW, interval -63.9 to +21.0 MW, post hoc). The 11-quantile score of `H1` is 5.4 MW worse than
  `K1-Ns`'s and its tails are too narrow.
lessons: >-
  The 41-month paired interval is about +/-60 MW (8% of the MAE), so the 2% threshold for
  adopting two networks cannot be resolved and a verdict needs a gain of about 10%. Stage 1's
  group MAE is 0.3% to 3.1% worse than `K1-Ns`'s in 13 of 14 groups, so better group forecasts
  do not explain the national difference (no interval was computed). The national weather and
  calendar columns in stage 2 lowered the MAE by 9.0 MW (C5, interval -31.0 to +12.0 MW,
  unresolved). The monthly differences of `H1` from `K1-Ns` run from -125 to +498 MW, and the
  three worst months are in 2023. A joint fine-tune of both stages (`H3`) kept `H1`'s weights in
  12 of 12 screen pairs, and the cause is not known, so that idea is untested.
take_home_message: >-
  Forecasting each of Great Britain's 14 regions first and then summing the 14 forecasts with a
  small neural network gave about the same next-day national forecast as a neural network trained
  on the national series directly (average error 734 MW against 737 MW), and 41 months cannot show
  that either route is better. Training the regional networks on the national series as well did
  best (714 MW) but not by a resolved margin, so the choice between the routes should rest on what
  the regional forecasts are for, such as the GSP forecasts that NESO has asked to see, not on
  national accuracy.
advice:
  - >-
    Do not choose a regions-first route to improve national MAE: it scored 734 MW against 737 MW
    for the direct network, with a 99% interval of -52.9 to +70.5 MW (C1).
  - >-
    Expect a paired 99% interval of about +/-60 MW on a 41-month comparison of two national
    networks, and set no adoption threshold finer than about 10% (C1, `H1` minus `K1-Ns`, and C3,
    `H1-all15` minus `K1-Ns`).
  - >-
    Test training stage 1 on the national series as well as the 14 group series if a summation
    network is used, because that arm may be better: it was 23 MW lower than `K1-Ns` and 20 MW lower
    than `H1`, with intervals spanning zero (C3, `H1-all15` minus `K1-Ns`, and C4, `H1-all15` minus
    `H1`; post hoc).
  - >-
    Widen the tails of a summation network's output before using its intervals: `H1` covers 92.5%
    and 96.9% at the 95% and 99% quantiles, against 94.5% and 98.7% for `K1-Ns` (Checks).
  - >-
    Debug the joint fine-tune of both stages before testing it again: it kept the starting weights
    in 12 of 12 screen pairs and tested nothing (Departures from the plan).
production_status: not-for-production
adopted_in: none
---
**Forecasting Great Britain's 14 regions first and then summing them with a small neural network
forecast national demand about as well as one neural network trained on the national series
directly. The experiment cannot say which route is better.** We asked whether it is better to
forecast the demand of each of the 14 regions (the grid supply point, or GSP, groups) and then
train a small second neural network to combine the 14 forecasts into one national forecast, or to
train one neural network on the national series. We tested the first route over 41 months, January
2023 to May 2026, each time forecasting the next calendar day's hourly demand from 09:00 UTC on
the day before. The system in which the 14 regional networks are trained first and then fixed
(`H1`) had a mean absolute error (MAE) of 734 MW, against 737 MW for the neural network trained
directly on the national series (`K1-Ns`). The difference in MAE, `H1` minus `K1-Ns`, is -2.6 MW,
and its 99% interval of -52.9 to +70.5 MW contains zero, so the verdict is **inconclusive**. A
variant whose regional networks also train on the national series (`H1-all15`) scored 714 MW, 23
MW below `K1-Ns`, but its interval (-63.9 to +21.0 MW) also contains zero. NESO is the National
Energy System Operator.

## Take-home message

**Summing 14 regional forecasts and forecasting the national total directly gave no resolved
difference in national error, and 41 months of one national series cannot show a difference smaller
than about 60 MW.** The two routes give nearly the same national error, so a choice between them should
rest on what else the regional forecasts are for, such as the GSP forecasts that NESO has asked to
see, not on national accuracy. Training the regional networks on the national series as well
helped most (-23 MW, not resolved), which may point to the training rows rather than the route as
the lever. The verdict rule asks for a gain of at least 2% over the direct network. Resolving that
on this data needs a gain of about 10%, so smaller gains stay unproven.

## Result

- **The arms, in plain words.** `H1` is the verdict arm: 14 regional networks, one per group, each
  trained on the 14 group series only, and a small second network that reads their forecasts, the
  national demand one day and one week earlier, and the national weather and calendar. `H2` is
  `H1` without the national weather and calendar, so the second network sees only the 14 forecasts
  and the lags. `H1-all15` is `H1` with the regional networks also trained on the national series
  (15 series), which makes it the direct network plus a summation, not a regions-first system. The
  comparator `K1-Ns` is experiment 802's stored forecast (the same series, adding NESO's embedded
  solar forecast) of [experiment 799's K1
  network](../00799-national-demand-gb-part-2-k1-network/result.md). K1 alone, without the solar
  input, is the second reference.
- **What the score measures.** MAE of the median forecast against INDO, NESO's initial national
  demand outturn, in megawatts over 29,925 forecast hours, mean of 3 seeds; lower is better. A
  value of 734 MW means the median forecast is on average 734 MW from what happened, about 2.8% of
  the national demand.
- **The family has 5 contrasts at the 99% level** (Bonferroni over 5, month-block bootstrap over
  41 calendar months, with a t interval over the monthly differences that must agree in sign).

| Contrast | Treatment minus reference | Estimate (MW) | 99% bootstrap interval (MW) | 99% t interval (MW) |
|---|---|---|---|---|
| C1 (verdict) | `H1` minus `K1-Ns` | -2.6 | -52.9 to +70.5 | -50.4 to +46.2 |
| C2 | `H2` minus `K1-Ns` | +6.5 | -43.2 to +81.3 | -41.9 to +55.2 |
| C3 (post hoc) | `H1-all15` minus `K1-Ns` | -23.0 | -63.9 to +21.0 | -53.1 to +7.6 |
| C4 (post hoc) | `H1-all15` minus `H1` | -20.4 | -84.9 to +21.1 | -60.6 to +19.4 |
| C5 | `H1` minus `H2` | -9.0 | -31.0 to +12.0 | -21.2 to +3.6 |
| D1 (descriptive, 95%) | `K1-Ns` minus K1 | -15.3 | -47.7 to +9.7 | -29.5 to -0.9 |
| D2 (descriptive, 95%) | `H1` minus K1 | -17.9 | -63.6 to +46.3 | -61.4 to +26.8 |

- **The verdict rule gives inconclusive for both arms that carry it.** C1 reads `H1`'s MAE
  against 0.98 times `K1-Ns`'s, which asks for a gain of at least 2%: the estimate is +12.2 MW with
  a 99% bootstrap interval of -37.5 to +85.1 MW. C3 reads `H1-all15` the same way and gives -8.2 MW
  (-49.1 to +35.8 MW). With a threshold of zero instead of 2%, every contrast is still
  inconclusive.
- **Absolute scores.** MAE in MW, with the share of the national demand in brackets: `H1` 734
  (2.79%), `H2` 743 (2.83%), `H1-all15` 714 (2.72%), `K1-Ns` 737 (2.80%), K1 752 (2.86%), NESO's own
  day-ahead forecast 650, experiment 793's additive model with a Kalman filter (`GK`) 870, and a
  month-by-half-hour climatology 2,934. The plain sum of the 14 group medians scores 1,946 MW,
  because the group series are netted settlement demand and INDO is a different quantity; a
  ridge regression on the 14 means and the lags (`H0`) scores 726 MW, so the linear sum
  scores about the same as the summation neural network (no interval was computed for that
  difference). NESO's day-ahead forecast, issued at 09:00 UTC as the arms are, has an MAE 9.0%
  below `H1-all15`'s, 11.5% below `H1`'s, 11.8% below `K1-Ns`'s, 12.6% below `H2`'s, and 13.6% below
  K1's.
- **Individual months differ far more than the averages.** `H1` is below `K1-Ns` in 22 of 41
  months and `H1-all15` in 25 of 41. The largest gaps in `H1`'s favour and against it are
  a few months each: `H1` is 498 MW above `K1-Ns` in June 2023, its worst month, and 125 MW
  below in June 2024, its best. `H1`'s three worst months are all in 2023.

![Each test month's MAE of H1 and H1-all15 minus K1-Ns's, 41 months](fig_monthly_differences.svg)

*Figure 1. Month by month, each arm's MAE minus `K1-Ns`'s. The dashed line marks "same MAE as
`K1-Ns`"; points below it are months in which the arm was better.*

![H1's national forecast and INDO for four winter days and four summer days](fig_forecast_examples.svg)

*Figure 2. `H1`'s median forecast (line) and its 5% to 95% band (shaded) against INDO, seed 0. The
two 4-day windows (12 to 15 January 2026 and 14 to 17 July 2025) were chosen by calendar, not by
score or by how typical the days are.*

![Stage 2 loss by epoch for H1, H2, and H1-all15, fold of January 2025](fig_stage2_losses.svg)

*Figure 3. The summation network's loss by epoch for one fold and one seed. The held-out loss of
`H1` and `H1-all15` stops improving after about 10 to 20 epochs. Over all 123 pairs the median
kept epoch is 17 for `H1`, 16 for `H1-all15`, and 36 for `H2`, and training stops 10 epochs after
the kept epoch (patience 10). `H2` ends with a higher held-out loss.*

![Ridge coefficients of each group's forecast mean, mean over folds and seeds](fig_ridge_coefficients.svg)

*Figure 4. The ridge offset that `H1` adds to the summation network, per group. The largest
coefficients sit on groups E, A, C, L, and J. Groups are labelled by Elexon group ID (A Eastern, B
East Midlands, C London, D Merseyside and North Wales, E West Midlands, F North East, G North
West, H Southern, J South East, K South Wales, L South West, M Yorkshire, N South Scotland, P
North Scotland). The coefficients sum to 1.10 on average, so the offset moves national demand by
about one standardised unit per standardised unit of the group forecasts. Only the ridge offset is
plotted, not the summation network's full response.*

## Checks

- **The group forecasters are as accurate as the direct network's group forecasts.** Across the 14
  groups the mean MAE is 84.9 MW for stage 1, 83.7 MW for `K1-Ns`, and 83.9 MW for K1 (table
  below). Stage 1 is worse than `K1-Ns` in 13 of 14 groups, by 0.3% to 3.1%, so the -2.6 MW national
  difference does not come from better group forecasts (no interval was computed for the group
  differences).
- **Tails and cost.** `H1` is too narrow in the tails. Against a nominal 1%, 5%, 95%, and 99%, its
  q01, q05, q95, and q99 coverage is 4.1%, 9.0%, 92.5%, and 96.9%; `K1-Ns`'s is 2.8%, 7.5%, 94.5%,
  and 98.7%. Pinball loss at q01, q05, q95, and q99 is 49.5, 124.0, 106.8, and 33.8 MW for `H1`,
  against 40.2, 118.2, 93.3, and 24.8 MW for `K1-Ns`. The 11-quantile score is 214.4 MW for `H1`,
  207.4 for `H1-all15`, 209.0 for `K1-Ns`, and 214.1 for K1. Cold winter nights and the
  avoidable-curtailment cost were not scored, because the plan did not ask for them.
- **Mean error of the median.** `H1` -53.8 MW, `H1-all15` -85.9 MW, `K1-Ns` -33.3 MW, K1 -24.4
  MW: all four forecasts are too high on average (the error is actual minus forecast, so a negative
  value means the forecast is too high). The median minus the mean forecast was not computed, because
  the stored forecasts keep quantiles and not the mixture's mean.
- **Which audit triggers fired.** Trigger 3 fires on C1's point estimate: `H1` has a lower MAE
  than `K1-Ns` (-2.6 MW) and a worse 11-quantile score (+5.4 MW). The MAE interval contains zero,
  and no interval was computed for the 11-quantile score. No audit was run. No nested arm beat the
  arm that contains it (`H1` beat `H2` by 9.0 MW, C5). The plan's predictions missed twice on the
  full run. The plain sum of the 14 group medians was predicted to be 8% to 20% above K1's MAE and
  scored 1,946 MW against K1's 752 MW, 159% above. `K1-Ns` was predicted at 700 to 735 MW and
  scored 736.9 MW. On the screen months (interim), the two controls missed their predictions:
  `H1-ins` (stage 2 trained on in-sample forecasts) scored 632.7 MW, 0.3% above `H1`'s 630.6 MW
  against a predicted 2% to 10%, and `H1-held` (stage 2 trained on held-out weeks only) scored
  794.7 MW, 26% above against a predicted 0% to 8%.
- **Look-ahead.** Block checks on every input class (205 checks, 0 violations) and a canary that
  replaces the test month's targets with random values (0 MW change in every stored forecast)
  both passed, stamped with the code fingerprint that the review markers carry.
- **Input data bugs found: none.** Code defects were found in review before the full run (a
  stage 2 width bug, the ladder of out-of-fold groups, and the joint arms' held-week rows); each
  was fixed before any quoted number was produced.
- **Departures from the plan.** (1) `H3a` and `H3b`, the joint fine-tune of both stages, were
  dropped after the screen because they kept `H1`'s weights in 12 of 12 pairs; the cause is not
  known and three suspects are untested (learning rates of 2e-5 and 1e-4, in-sample group
  forecasts in the joint rows, and clamped held weeks), so the idea of fine-tuning with the national
  loss remains untested. (2) `H1-all15`, C3, and C4 were added after the screen and are post hoc.
  (3) The plan's figure of the derivative of the national median with respect to each group's
  forecast was not drawn, because the stage 2 test inputs were not stored; Figure 4 plots the
  ridge coefficients instead. (4) January 2023 used 5 out-of-fold groups instead of 4 (3 pairs),
  because 4 left an out-of-fold network under 10,000 hours.

| Group (Elexon group ID and region) | Stage 1 MAE (MW) | `K1-Ns` MAE (MW) | K1 MAE (MW) | Stage 1 mean error (MW) | `K1-Ns` mean error (MW) |
|---|---|---|---|---|---|
| A (Eastern) | 128.8 | 126.3 | 127.3 | +2.6 | -2.7 |
| B (East Midlands) | 115.1 | 114.0 | 115.3 | -11.4 | -15.5 |
| C (London) | 59.6 | 57.8 | 57.1 | +3.8 | +0.1 |
| D (Merseyside and North Wales) | 68.2 | 67.6 | 67.0 | -0.6 | -1.7 |
| E (West Midlands) | 72.4 | 70.3 | 71.8 | -4.1 | -6.4 |
| F (North East) | 64.6 | 63.5 | 62.9 | +2.3 | +1.7 |
| G (North West) | 85.9 | 83.9 | 83.8 | -3.3 | -7.1 |
| H (Southern) | 116.5 | 114.9 | 116.5 | +13.7 | +8.8 |
| J (South East) | 68.3 | 66.9 | 67.4 | -0.5 | -3.2 |
| K (South Wales) | 63.6 | 63.4 | 63.3 | -2.1 | -3.2 |
| L (South West) | 68.9 | 68.0 | 68.2 | +1.8 | -3.6 |
| M (Yorkshire) | 88.8 | 87.7 | 86.6 | -4.4 | -7.3 |
| N (South Scotland) | 96.5 | 96.0 | 95.2 | -6.0 | -7.7 |
| P (North Scotland) | 91.8 | 92.2 | 91.9 | +2.0 | +0.8 |

*Group scores against each group's settled demand over the 41 months. The mean error is actual
minus forecast, so a negative value means the forecast is too high. Group demand: Elexon,
settlement data for the 14 GSP groups (the GSP group take of each settlement run), from [Elexon's
open settlement data](https://elexon.co.uk/data/open-settlement-data). The page states no licence.
With the maintainer's agreement of 2026-12-14, this page publishes only performance statistics
derived from the data, the mean absolute error and mean error of each group, and no Elexon time
series. We thank Elexon for publishing the data.*

## What the next experiment should answer

**The national error does not separate the routes, so a next experiment could score the group
forecasts themselves, which NESO has asked to see.** A second question is whether a pre-trained
stage 1 (experiment 799's pre-trained variant of K1, `K1-P`) lowers `H1-all15`'s error, since the
national rows helped most.

## Method

### Architecture

- **Stage 1 (every `H` arm)** is [experiment 799's](../00799-national-demand-gb-part-2-k1-network/result.md)
  `GbK1` network on a mixture of 3 Gaussians, trained on the 14 group series only (all 15 series
  for `H1-all15`), reading the weather means and spreads, the embedded-capacity columns, the
  temperature history, the lead, the calendar columns, and NESO's embedded solar forecast (a
  national value repeated on every group row).
- **Stage 2 (`SummationNet`)** reads 42 inputs from stage 1 (per group, the mixture's mean, the
  logarithm of its standard deviation, and its skewness limited to -5 to 5; these do not depend on
  how the three components are ordered), the national lags, and, in `H1` and `H1-all15`, a fresh
  weather encoder and a fresh date-time encoder with K1's widths and K1's two-layer mixer; its
  output is a national mixture of 3 Gaussians plus a fixed ridge offset fitted on the 14 means.
- **`H2`** drops the weather and date-time encoders and the other national columns; the lags and the
  ridge offset stay.
- **Look-ahead:** every input is known at the 09:00 UTC origin, as in experiment 799.

### Training regime

- **Data:** experiment 799's cleaned tables, training window from 29 October 2020, the 14 group
  series from Elexon's settlement runs, INDO from NESO, ensemble weather forecasts from the
  European Centre for Medium-Range Weather Forecasts (ECMWF ENS), NESO's embedded forecasts.
- **Stage 2's training forecasts are out of fold:** the training weeks split into 4 groups of
  28-day blocks with a 3-day embargo; 4 stage 1 networks each forecast their held-out group, and one
  network trained on every row forecasts the test month. A ladder of 4, 5, 6, 7, or 8 groups is
  used until every network has at least 10,000 training hours (120 pairs used 4 groups; the 3 pairs
  of January 2023 used 5).
- **Stage 2:** AdamW, learning rate 5e-4, weight decay 1e-3, batches of 2,048 rows, at most 200
  epochs, patience 10, held-out weeks (one in 12) for early stopping.
- **Seeds, folds, refits:** 3 seeds, 41 development folds with a monthly refit.
- **Compute:** about 5.7 GPU-process-hours (the screen 1.16, the full run 4.52) of the 20 allowed;
  stage 2 fits run on the CPU.

### Measurement

- **Scored rows:** the 29,925 hours of the 41 months' target days, as in experiment 799.
- **Metrics:** MAE of the median against INDO, the 11-quantile score, and coverage and pinball
  loss at the 1%, 5%, 95%, and 99% quantiles; for each group, the MAE and mean error against the
  settled take (settlement run SF).
- **Intervals:** 20,000 bootstrap resamples of whole calendar months, through
  `studies.bootstrap.bootstrap_difference_at_level`, 99% for C1 to C5 and 95% for D1 and D2.
- **Decision rule:** C1 reads `H1`'s MAE against 0.98 times `K1-Ns`'s: supported when the upper
  bound is below zero and the t interval agrees, small gain when that interval contains zero and the
  plain difference's upper bound is below zero, refuted when the plain difference's lower bound is
  above zero, inconclusive otherwise. C3 reads `H1-all15` by the same rule.
- **Screen:** 4 months and 3 seeds gave interim numbers only (`H1` 630.6 MW, `H2` 639.8,
  `H1-all15` 614.0, `K1-Ns` 661.4, K1 682.9); they supported no claim and cleared the futility
  gate.

## Sources and licences

- NESO's INDO and day-ahead forecast and embedded forecasts under the [NESO Open Data Licence
  v1.0](https://www.neso.energy/data-portal/neso-open-licence), attributed "Supported by National
  Energy System Operator Open Data".
- The Balancing Mechanism Reporting Service (BMRS) national demand outturn under [Elexon's BMRS
  licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/).
- [ECMWF ENS forecasts](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/)
  processed by dynamical.org under CC BY 4.0 and [ECMWF's terms of
  use](https://apps.ecmwf.int/datasets/licences/general/).
- Population weights from the [2021 and 2022 Census output
  areas](https://www.nomisweb.co.uk/sources/census_2021) and [GOV.UK bank
  holidays](https://www.gov.uk/bank-holidays) under the Open Government Licence v3.0.

## Files

- `ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum/e00803_settings.py`:
  arms, contrasts, the ladder of out-of-fold groups, and the stop lines.
- `e00803_oof.py`: the out-of-fold split with the embargo and the knot clamp.
- `e00803_stage2.py`: the summation network, the mixture moments, and the ridge offset.
- `e00803_chain.py`: one pair (month and seed) from stage 1 to the stored forecasts.
- `e00803_launch.py`, `e00803_gate.py`: the launcher and the review-marker gate.
- `e00803_score.py`: scoring, the five contrasts, and the verdict.
- `e00803_lookahead.py`: the block checks and the canary.
- `test_e00803_code.py`: the unit tests; `HANDOVER.md` and `PLAN_REVIEW_TRIAGE.md`: the handover and
  the plan review's triage.
- `figures/e00803_figures.py`: the four figures and the numbers printed under them.
- Imported unedited from `ml-experiments/00799-national-demand-gb-part-2-k1-network/`: the world,
  model, train, and score modules.
- `data/ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum/pairs/<month>/s<seed>/`
  (written): `predictions.parquet` per arm (series, time, `row_kind`, `target_mw`, q01 to q99),
  `stage2.pt`, `summary.json`, `losses.json`, `diagnostics.json`, and `stage1/`; `scores/final.json`
  and `scores/screen.json`; `logs/phases.jsonl`; `lookahead/`.
- Read, not written: experiment 799's tables and stored chains, experiment 802's stored `K1-Ns`
  forecasts, and experiment 793's stored `GK`.
