---
id: "00752"
slug: temperature-history-features-for-primary-demand-in-cold-snaps
title: >-
  Do 16 new features of the recent temperature history, given to the Primary substation demand
  neural network v1 in every training stage, lower its error on cold nights and in winter?
theme: demand-inputs
also_relevant_to:
  - production-reference-and-best-guess
status: planned
kind: change
protocol: demand-v2
size: >-
  Anything else. (1) It stores 198 fitted neural networks (3 arms; 9 seeds at each of 5 monthly
  refits and 3 seeds at each of 3 refits, plus 3 seeds at each of 4 replicate refits) with their
  weights, loss histories, and per-row forecasts, plus a table of the 16 new columns per Primary
  and the longer ENS window's input caches, about 7 GB, all private. (2) More than one
  design defensibly tests the hypothesis
  (weather encoder in all three stages or mixer only; one bundle or one arm per feature family), so
  the plan fixes one and names the others. (3) It patches code of experiments 735 part 2, 677, 574,
  569, and 437, whose callers cannot be named without searching. (4) It touches no serving path or
  degradation rule here; a win would need a production serving change, which stops at the
  maintainer. Reviews are listed under "Review gates".
hypothesis: >-
  The Primary substation demand neural network v1 (the step-5 neural network of experiment 677 with
  the two previous-day CAMS columns set to zero, experiment 704's arm B) reads the temperature
  means of the last 3, 6, and 24 hours, the changes over 3 and 6 hours, the minimum and maximum of
  the local day, and `t_cold_snap_days` (the days since the 24-hour mean last exceeded 5 degrees C,
  up to 10 days back). Sixteen new columns add what that version lacks: windows of 3 to 28 days,
  anomalies against a month-by-half-hour climatology, and season-so-far coldness (3-day and 7-day
  means and heating-degree sums, exponentially weighted means with half-lives of 6 hours to 7 days,
  a 72-hour minimum, day-on-day changes, and the anomaly and cold-day count since 1 September). Fed
  to the weather encoder in all three training stages with identical definitions, they lower the
  CRPS on cold nights and in winter at both metering groups, and a shuffled-day placebo of the same
  16 columns does not.
prediction: >-
  Written before any fit. CRPS, arm minus reference, in points of capacity (a point is 1% of a
  Primary's capacity), days 1 to 10, 8 refit months, 9 seeds at refits 2025-11 to 2026-03 and 3
  seeds at refits 2026-04 to 2026-06. P1 (C1, TH minus R1 on cold nights): -0.02 to -0.10 at the six
  signed-MW Primaries and -0.03 to -0.10 at the eight MVA-only Primaries. P2 (C2, TH minus THP on
  cold nights): -0.02 to -0.08 at both groups. P3 (C3, TH minus R1 on all rows of December to
  February): 0.00 to -0.04 at both groups. P4: TH minus R1 on all rows of the 8 months lies within
  -0.02 to +0.02. P5: THP minus R1 on cold nights lies within -0.04 to +0.04. P6: a replay fit
  of R1 on network v1's own 730-day window reproduces experiment 704's stored arm-B forecasts in
  2026-02 within 1e-5 of capacity. R1 on the longer window of this experiment is not replayable.
  The likeliest misses
  are P1 and P2, because neural network v1 already reads three trailing temperature means and a
  cold-run counter, and experiment 574's P6 arm (72-hour mean added to the same family of neural
  network) added nothing. At a true effect of 0.10 the cold-night power is about 55 to 65%, and
  most of the range predicted for P1 (-0.02 to -0.10) lies below the minimum detectable effect, so
  a real gain inside that range would probably read as `inconclusive`. The likeliest verdict is
  `inconclusive` or `not supported`.
decision_rule: >-
  Six readings form the family, each a paired CRPS difference at days 1 to 10 over the 8 refit
  months (2025-11 to 2026-06, valid times before 2026-07-01), pooled over the seeds of each refit
  (seeds 0 to 8 at 2025-11 to 2026-03, seeds 0 to 2 at 2026-04 to 2026-06): C1 (TH minus R1, cold
  nights), C2 (TH minus THP, cold nights), and C3 (TH minus R1, all rows with valid times in
  December to February), each at the six signed-MW and the eight MVA-only Primaries. Cold nights
  are the demand-v2 slice of `studies.eval_protocol` (sun more than 5 degrees below the horizon,
  ERA5 temperature at 3 degrees C or below). Interval: experiment 735's two-level bootstrap (20,000
  draws: refit months, then seeds inside a month, then 7-day blocks of valid dates), read at 99.17%
  (95% Bonferroni over 6). A reading is a gain when its interval lies wholly below zero, its
  estimate is at most -0.02 (the demand-v2 minimum gain for a new input), and the seed-mean
  difference is negative in at least two thirds of the refit months that hold the slice and in at
  least two thirds of the fits. A reading wholly above zero is harm. No-harm condition per group
  (used in the verdict): TH minus R1 on all rows of the 8 months, read with the same two-level
  bootstrap (refit months, then seeds, then 7-day blocks) at 95%, interval not wholly above zero.
  This reading does not use demand-v2's month-block bootstrap, because that bootstrap resamples
  months only and treats each month's seed mean as one fixed forecast. Retraining noise of about
  0.05 points is as large as the effect sought, so an interval that ignores it would be too narrow
  and would grant no-harm too easily. The protocol's stricter test (one-sided 95% upper bound at
  most +0.02, with the q01 and q99 pinball tails within +0.05) is left for the adoption step,
  because a truly neutral TH would pass it only about 35% of the time with this plan's noise and
  about 23% of the time with the seed noise of experiment 735's SKE-R1 contrast. Placebo: THP minus
  R1 on cold nights at 95%, which fails when the interval lies wholly below zero. A failed placebo
  blocks the cold-night claim, as it did in experiment 735, and C2 then reports how much of the
  effect the placebo shares. Cold-night claim at a group: C1 and C2 are gains there, the no-harm
  condition holds there, and the placebo does not fail. Verdict, first rule that applies: (1)
  `refuted` when C1 is harm at either group, or C3 is harm at both groups; (2) `supported` when the
  cold-night claim holds at both groups; (3) `partly supported` when the cold-night claim holds at
  one group, or C3 is a gain at a group whose no-harm condition holds, provided that C3 is not harm
  at that group and that THP minus R1 on the December to February rows is not a gain at that group
  (by the gain definition above); (4) `small gain` when C1 or C3 has an interval wholly below zero
  with an estimate between 0 and -0.02; (5) `not supported` when every C1 and C3 interval includes
  zero and lies inside -0.09 to +0.09, which rules out a gain as large as the 0.093 and 0.104 that
  trailing windows gave other demand neural networks at the eight Primaries (experiments 526 and
  550); (6) `inconclusive` otherwise. Adoption follows demand-v2's six conditions and is not decided
  here, because a win needs a serving change.
benchmark: >-
  R1, the control (Primary substation demand neural network v1 re-pre-trained through this
  experiment's code with the new columns absent, and its ENS stages trained on the longer window);
  experiment 704's stored arm-B (`drop`) forecasts as the reference row `stored` and, through one
  small replay fit on network v1's own 730-day window, as the replay gate in 2026-02;
  experiment 677's stored `k1_5w_sp1` forecasts as a descriptive row; the manual heuristic,
  climatology, and BG2 from experiment 677's joint pass on shared rows.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS (headline) and normalised MAE of the median, in points of capacity, with twCRPS, the signed
  error of the median, q01, q05, q95, and q99 coverage and pinball loss, q05-to-q95 coverage, the
  median minus the mean forecast, and a smoothness measure, by demand-v2 lead band (days 1 to 10
  headline), group, Primary, cold nights, winter, cold-snap onset, long cold snaps, unusually cold
  days, and the load-shift scenarios; avoidable-curtailment cost at the six signed-MW Primaries.
---

**We ask whether the demand forecast for the 16 Primary substations gets better on cold nights and
in winter when its neural network is told more about the recent temperature history.** The neural
network in production (Primary substation demand neural network v1) reads the forecast temperature
at each half-hour, the average temperature over the 3, 6, and 24 hours before it, the changes over 3
and 6 hours, the minimum and maximum of the local day, and the number of days since the 24-hour mean
last exceeded 5 degrees C (up to 10 days back). Its input columns carry no measure of whether the
coming night is cold for the time of year, no average over more than 24 hours, and no measure of how
cold the season has been so far. We hypothesise that buildings take hours to days to cool, and that
people switch their heating on late in the first cold spell, so that a forecast given the longer
history could follow demand better. We add 16 columns that describe the history, train the neural
network with them from the first training stage on 6 winters of past weather, and compare it with
the same neural network without them and with a copy whose new columns come from a randomly chosen
other day.

## Earlier work on the idea

**Trailing temperature windows have helped other demand neural networks on cold nights by about
0.1 points of capacity, but none of the experiments in the table has shown them to help the neural
network that neural network v1 grew from.** The table lists the experiments that tested temperature
history in a demand model, in id order.

| Experiment | What it tested | Verdict |
|---|---|---|
| [94](../00094-explicit-heating-offset-primary-demand/result.md) | An explicit heating term in XGBoost | small gain (-0.143 in cold hours) |
| [279](../00279-dp-heating-curve-monotone-lagged-temperature-and-wind/result.md) | Lagged temperatures in the convex demand model | not supported |
| [437](../00437-neural-demand-thermal-lag-solar-gain-and-tariff-feature-bundles/result.md) | The thermal-lag bundle (now in network v1's 14 B1 columns) | not supported |
| [441](../00441-difficult-row-rescore-of-the-neural-demand-input-bundles/result.md) | 437's bundles on cold nights | inconclusive (MDE 0.12 to 0.26) |
| [442](../00442-thermal-lag-cold-night-test-on-six-winter-folds/result.md) | Thermal lag on six winter folds | not supported (-0.086, -0.014) |
| [515](../00515-lagless-demand-network-trailing-weather-window-features/result.md) | 6, 24, and 72-hour means (W-T), lag-free network | inconclusive |
| [516](../00516-lagless-demand-network-learned-weather-window-cnn/result.md) | A learned convolution over the weather window, lag-free neural network | not supported |
| [526](../00526-lagless-demand-network-trailing-weather-window-placebo-repeat/result.md) | W-T against a shuffled-day placebo, 11 seeds | partly supported (-0.093 at the eight) |
| [548](../00548-lag-free-release-candidate-assembly-with-trailing-temperature-windows/result.md) | Lag-free release candidate with W-T assembled | partly supported |
| [550](../00550-lag-light-network-trailing-temperature-windows-with-placebo/result.md) | W-T beside the day and week lags | supported (-0.104 at the eight) |
| [553](../00553-lag-light-release-candidate-lag-dropout-with-trailing-temperature-windows/result.md) | Lag-light release candidate with lag dropout and W-T | partly supported |
| [562](../00562-modular-lag-free-network-null-input-retry-with-placebos/result.md) | B1 against a shuffled-day placebo | not supported (-0.231 on cold nights at the six) |
| [569](../00569-modular-network-inputs-through-matching-encoders-in-pretraining-and-fine-tuning-run-1/result.md) | B1 through the weather encoder in pre-training | not supported (one seed) |
| [574](../00574-part-d-primaries-only-modular-recipe-lag-encoder-offset-and-add-one-arms/result.md) | W-T added to B1 (arm P6) | partly supported; P6 added nothing, and on cold winter nights at the eight MVA-only Primaries P6 was 0.106 worse than P5 |
| [622](../00622-bsp-gsp-lagged-against-lag-free-matched-d5-thermal-lag-rematch/result.md) | Thermal lag at the bulk and grid supply points | partly supported |

**The stop rule for blind alleys counts two experiments on this idea now, not three.** Experiments
279, 437, and 442 were three `not supported` results, so the rule fired after 442. Experiment 550's
`supported` reset the count to zero, and 562 and 569 bring it to two. Experiments 516 (`not
supported`), 548 (`partly supported`), and 553 (`partly supported`) leave the count unchanged.
Experiments 419 (a row-weight half-life) and 192 (ensemble members through a heating term) test
other ideas and are not counted. The maintainer asked for this experiment by name, so the rule's
approval holds either way, and every Primary is scored with no screening arm, as the rule requires.

## What network v1 already reads, and what is new

**Network v1's weather encoder reads 7 ensemble-mean weather columns, 7 spread columns, and 14 B1
columns, of which 8 describe temperature.** The 8 temperature columns are the means over the last 3,
6, and 24 hours (`t_mean_3h`, `t_mean_6h`, `t_mean_24h`), the changes over 3 and 6 hours, the
minimum and maximum of the local day, and `t_cold_snap_days`, the days since the 24-hour mean last
exceeded 5 degrees C, capped at 10. The other 6 B1 columns describe sunshine, and network v1 sets
the 2 CAMS columns among them to zero. The production bundle of experiment 705 lists the same 14
columns. Network v1 reads no W-T column.

**The new bundle, TH, adds 16 columns, all built from one half-hourly temperature series `h`.**
Climatology `C` is the mean ERA5 2 m temperature by Primary, calendar month, and half-hour over
2019-09-01 to 2024-03-31. It is built once, as a frozen table that every fold, stage, arm, and test
reads. The table ends before every ENS-stage row and every scored month. Stage 1 rows from
2019-09-17 to 2024-03-31 lie inside the table's window, so `C` is in-sample for stage 1. That is
harmless, because `C` is a function of the date alone and ends before every row of stages 2 and 3
and before every scored month.

- `t_anom`: `h` at the valid time minus `C`, the signal for a night that is cold for the season.
- `t_anom_mean_24h`: the mean of that anomaly over the last 24 hours.
- `t_mean_3d` and `t_mean_7d`: the means over the last 72 and 168 hours.
- `hdd_3d` and `hdd_7d`: heating-degree sums, `max(15.5 - h, 0)` summed over 72 and 168 hours,
  in degree-days (15.5 degrees C is the heating base of experiment 437).
- `ewma_6h`, `ewma_1d`, `ewma_3d`, and `ewma_7d`: exponentially weighted means with half-lives of
  6, 24, 72, and 168 hours over the last 28 days, a simple model of a building's thermal mass.
- `t_min_72h`: the minimum over the last 72 hours.
- `t_change_24h` and `t_mean_24h_change`: `h` minus its value 24 hours earlier, and the 24-hour
  mean minus the 24-hour mean a day earlier.
- `season_anom`: the mean anomaly since 1 September of the current heating season.
- `season_cold_days`: the count of completed local days since 1 September with a daily mean at or
  below 3 degrees C, capped at 30, so that the first cold spell of a season reads 0.
- `days_since_cold`: days since the last such day, capped at 60.

**The length of the current cold run is already in network v1 as `t_cold_snap_days`, so TH does not
add a second copy.** TH is one bundle, not one arm per feature family, because one well-powered
contrast costs the whole GPU budget. A win is followed by a separate experiment that drops one
family at a time.

## Where each feature's values come from

**Every stage computes the 16 columns with the same code and the same definitions, and only the
source of `h` differs.** The new columns enter the weather encoder beside the B1 columns, through
the route that experiment 574's P6 arm used for its 3 extra columns, in every call of the encoder.
At a lag's own time the new slots read 0, the standardised mean, as the B1 slots do.

| Stage | Rows | Source of `h` |
|---|---|---|
| 1, pre-training (encoders learn) | ERA5 and CAMS pseudo-runs from 2019-09-17 to the refit | ERA5 at every half-hour |
| 2, mixer on ENS (encoders frozen) | ENS runs within the ENS window of the refit (next section but one) | Analysis proxy before the origin, the run's own forecast after |
| 3, fine-tune (encoders frozen) | As stage 2, with recency weights and injected load shifts | As stage 2 |
| Scoring and production | Each 00Z ENS run, origin 09:00 UTC | As stage 2 |

**The analysis proxy fills each half-hour before the origin with the ensemble mean of the freshest
run that was published by the origin and covers it,** which is the previous run's first day (leads
of about 9 to 33 hours), the rule experiment 437 uses for B1. The proxy is chained back to
2020-10-15 through experiment 707's back-fill of the ENS archive (1,263 of 1,264 runs to
2024-03-31) and experiment 397's run summaries from 2024-04-01. Every fine-tuning row therefore has
a full 28-day window and the history back to its season start. When a run is missing, the
day it would have supplied is filled from day 2 of the previous run, so no day is skipped.

**At lead L hours, a trailing window of W hours holds max(W - L, 0) hours of proxy and min(W, L)
hours of the run's own forecast.** At day 1 a 7-day mean is six-sevenths proxy. From day 7 every
72-hour and 7-day window is forecast only. `t_anom` is forecast at every lead. The season columns
hold months of proxy plus the forecast days between the origin and the valid time.

**Stage 1 builds `h` from ERA5 at every half-hour, before and after the pseudo-origin, as B1 does in
pre-training.** ERA5 reaches the forecast about 5 days late, so no ENS-stage or production row
reads it. The encoder thus learns the 16 columns on reanalysis and is then fed forecasts, the same
mismatch B1 carries. Experiment 111 measured an ENS-minus-ERA5 temperature shift of -1.15 to +2.05
K, which moves `t_anom` by an amount comparable to the anomaly itself.

**A pre-fit diagnostic measures that shift and reports it before any fit.** For each calendar month
it reports the bias of the analysis-proxy temperature against ERA5 (2020-10 to 2024-03, every
Primary), and the mean anomaly of both sources. It also fits a second climatology from the
proxy's run summaries, `C_proxy`, and reports the difference between `C_proxy` and `C` by month.
The report goes to the manager before the fits start. The plan keeps `C` for every stage, and the
diagnostic decides nothing except whether the manager asks for a change before the fits.

**Two sources on disk cover the history back to 2019 and 2020, and the plan uses no other.** ERA5
covers 2019-09-01 to 2026-07-31 at every Primary, so the first stage 1 rows, from 2019-09-17, have
16 days of history and read their 28-day windows from what exists. The ENS archive covers
2020-10-15 onwards, through the back-fill to 2024-03-31 and the main store from 2024-04-01. The
other forecast products on disk (the Integrated Forecasting System single runs, AIFS, GEFS, and
Open-Meteo's archives) are not used, because the network v1 serving path reads ENS alone.

**Each fold standardises the 16 columns with the mean and standard deviation of its stage 1 rows,**
as experiment 569's `Extras.fit` does for B1, and a missing value reads 0 after standardising.

**A leakage test runs before any fit and must pass bit for bit.** Both parts read the same frozen
climatology table `C`, which neither part rebuilds. For 10,000 random rows of the ENS stages, from
runs between 2022-11-01 and 2026-06-30 and spread over every fold, the first part rebuilds the 16
columns after deleting every run initialised after the row's run and all ERA5, and requires
identical values. For 10,000 stage 1 rows, the second
part sets ERA5 after the valid time to missing and requires identical values. The test also asserts
that the climatology window ends on 2024-03-31 and that the feature module reads no power.

## Winters and cold snaps that each stage sees

**Stage 1 sees 6 complete winters and 17 cold snaps before the first refit, while the ENS stages
see 2 winters.** A cold snap here is a run of at least 3 days whose ERA5 daily mean,
averaged over the 16 Primaries, is at or below 3 degrees C, and a long snap lasts at least 5 days.
The cold-night census counts half-hours from 19:00 to 06:00 local time at or below 3 degrees C.

| Season (September to August) | Cold snaps | Long snaps | Cold-night half-hours per Primary |
|---|---|---|---|
| 2019-20 (from 2019-09) | 0 | 0 | 462 |
| 2020-21 | 6 | 2 | 1,071 |
| 2021-22 | 1 | 0 | 639 |
| 2022-23 | 4 | 3 | 802 |
| 2023-24 | 2 | 2 | 424 |
| 2024-25 | 4 | 2 | 836 |
| 2025-26 (to 2026-06) | 2 | 1 | 544 |

| Refit | Stage 1 winters, snaps | ENS-stage winters, snaps | Scored month's snaps |
|---|---|---|---|
| 2025-11 | 6, 17 | 2 (2023-24 and 2024-25), 6 | 0 |
| 2025-12 | 6 plus November 2025, 17 | 2 plus November 2025, 6 | 0 |
| 2026-01 | 6 plus November to December, 17 | 2 plus November to December, 6 | 2 (from 2026-01-02, 5 days; from 2026-01-08, 3 days) |
| 2026-02 | 6 plus November to January, 19 | 2 plus November to January, 8 | 0 |
| 2026-03 to 2026-06 | 7, 19 | 2, 6 | 0 |

**The scored months hold one cold spell, in early January 2026, so the cold-snap slices are
descriptive.** At the Primary level, 210 Primary-days had a daily mean at or below 3 degrees C and
25 runs of at least 3 such days, all in January 2026. The verdict therefore rests on cold nights
and on winter rows, which occur in every month from November to March.

**Every arm trains its ENS stages on a longer window than network v1's 730 days for the refits
2025-11 to 2026-02.** The window starts on 2023-09-01 for those four refits (792, 822, 853, and 884
days before the refit) and is filled from experiment 707's back-fill of the ENS archive, which adds
winter 2023-24 (2 long cold snaps) to the ENS stages. The refits 2026-03 to 2026-06 keep network
v1's 730-day window and its own rows. The replicate refits 2024-12 to 2025-03 use the 730 days
before the refit, which reach back into the back-fill as well. The back-fill rows have the 46
columns of the main rows, and the 14 B1 columns of those rows come from experiment 437's tables,
which this experiment rebuilds for the longer window with the two CAMS columns at zero. The refits
that keep the 730-day window and the replay gate read experiment 704's `drop` tables (also CAMS at
zero), and the pre-training rows of every arm carry 0.0 in both columns, as experiment 704's `drop`
arm does. Stage 1 asserts that its B1 statistics equal the ones experiment 704 stored for the
months it stored them (2025-11, 2026-02, 2026-04, and 2026-06).

**R1 on the longer window is not a replay of network v1, so the control is R1 and the replay gate is
a separate small fit.** Experiment 707 found window-length effects of 0.03 to 0.08 points, the size
of the effect sought, so every arm shares the window and only the contrasts between arms are read.
The stored forecasts of experiment 704 cannot be compared with R1 on the longer window. The replay
gate therefore trains R1 once on network v1's own 730-day window and inputs at 2026-02, seed 0, and
compares it with experiment 704's stored forecast.

## Arms

| Arm | Weather encoder extras | Role |
|---|---|---|
| R1 | The 14 B1 columns, CAMS columns at zero in every stage | Control: network v1 re-pre-trained through this code, on the longer ENS window |
| TH | B1 plus the 16 TH columns | Network v1 plus temperature history |
| THP | B1 plus the 16 TH columns taken from a donor day | Shuffled-day placebo of the same width |

**THP draws each donor day by this plan's own rule, seeded 752, which differs from experiment
515's.** Each local day takes a donor day from the same calendar month in a different season-year,
or, where no such day exists, from the same calendar month at least 14 days away. Every row moves
its origin and valid time by the whole-day shift, in all three stages. THP keeps the columns'
season and spread and breaks their link to the day's own weather. Experiments 515 and 526 found
that a placebo gains part of a real window's effect, which is why C2 compares TH with THP. The smoke
test reports the correlation between TH and THP for each of the 16 columns.

**The three arms of one seed share the initial weights of every original input, as in experiment
735 part 2,** and the first-layer weights of the 16 new columns come from a generator seeded 752,
shared by TH and THP. Every arm trains its own stage 1.

**The mixer-only design is not tested.** Columns added to the mixer in stages 2 and 3 alone would
learn from ENS rows only, which hold 1 to 2 winters and 4 to 6 cold snaps. Experiment 735 part 1
found that a mixer-only input learned from the ENS rows could not show its effect, and the
maintainer asked for the features in every stage.

## Scoring, seeds, and power

**Seeds are 9 per refit at refits 2025-11 to 2026-03 and 3 per refit at refits 2026-04 to 2026-06.**
The 9-seed refits score November to March, so they hold every December to February row and the
cold nights of those months. The 3-seed refits score April to June, which count only in the
all-rows no-harm reading.

**The rows are experiment 735's: daily 12:00 UTC origins of
`backtest_year_2025_11_to_2026_10_daily_12utc` for refits 2025-11 to 2026-06, all 16 Primaries,
leads 0.5 hours to 14 days, valid times before 2026-07-01, against cleaned actuals.** The rows
depart from demand-v2's scored year (2025-07 to 2026-06), because the step-5 reference forecasts
start in 2025-11.

**The design is planned on the larger of two noise sources, which gives a minimum detectable effect
of 0.11 to 0.19 points on the winter and cold-night slices.** Both sources come from experiment 735
part 2's stored cells, two arms that each re-pre-train and differ in nothing that moves the score.
The first (SKE-CP minus SKE) is its permuted-coast arm minus its real-coast arm. The second (SKE
minus R1) is its real-coast arm minus its reference arm. The table gives the effect that 6
readings at 99.17% detect with 80% power, at 6 seeds per refit, under a two-level variance (months,
and seeds inside a month). The month standard deviation clips to 0.000 in 7 of the 10 cells of the
first source, which makes that source optimistic. The plan therefore uses the second source's MDE,
and the winter and cold-night slices lie almost wholly in the 9-seed refits, which detect smaller
effects than the table shows.

| Slice (days 1 to 10) | MDE, 6 seeds, SKE-CP minus SKE (six / eight) | MDE, 6 seeds, SKE minus R1 (six / eight) |
|---|---|---|
| All rows | 0.056 / 0.043 | not computed |
| December to February (C3) | 0.112 / 0.064 | 0.186 / 0.132 |
| Days with ERA5 minimum at or below 3 degrees C | 0.083 / 0.080 | 0.127 / 0.111 |
| Days at least 3 K below climatology | 0.070 / 0.060 | not computed |

The '3 K below climatology' slice in the table uses a daily-mean-by-month climatology to 2025-06,
not the half-hourly `C` of the features.

**The cold-night MDE is nearer 0.11 to 0.13 than 0.08.** The stored cells hold days, not
half-hours, so the cold-minimum days stand in for cold nights and include daytime rows. Experiment
526 measured 0.14 on cold nights at 5 seeds. At a true effect of 0.10, the cold-night power is about
55 to 65%. Most of the range that P1 predicts (-0.02 to -0.10) therefore lies below the MDE, and the
design can resolve a gain only as large as the 0.09 to 0.10 that trailing windows gave other demand
neural networks. It cannot resolve a marginal gain of 0.02 to 0.05 beyond what B1 already gives. The
`not supported` margin of 0.09 is the smaller of those two gains rounded down, and an interval that
narrow is unlikely under the second noise source, so `inconclusive` is the likelier verdict than
`not supported`. Eleven seeds at every refit would cost about 14 GPU-process-hours.

**The winter 2024-25 replicate is a pre-registered secondary readout, outside the verdict.** The
three arms are refitted at the refits 2024-12 to 2025-03 with 3 seeds each (36 fits), and the same
contrasts are read at 95% as descriptive numbers. The replicate adds one winter of scored rows (4
cold snaps in the ERA5 census) to the single winter of the primary readings. With 3 seeds at 4
refits its minimum detectable effect is larger than the primary readings', roughly by the factor
that the MDE table gives between 6 and 3 seeds (about 1.2), so a replicate that agrees in sign with
the primary readings is evidence of direction only. The replicate cannot change the verdict.

**Pre-registered descriptive readings decide nothing:** cold-snap onset (the first 3 days of a run
of at least 3 days with a Primary's ERA5 daily mean at or below 3 degrees C), long cold snaps (all
days of such runs of at least 5 days), unusually cold days (a daily mean at least 3 K below `C`),
every lead band, each Primary with its 95% interval, two leave-one-out contrasts per group, D8 with
and without, and D15 and D18. Each slice shows its half-hour count and is labelled thin under 20
dates. Every metric table adds q01, q05, q95, and q99 coverage and pinball loss, q05-to-q95
coverage, twCRPS, the avoidable-curtailment cost at the six signed-MW Primaries, and the four
load-shift scenarios that demand-v2 requires.

**Three of those metrics need a definition.** The twCRPS is the quantile score after raising the
actual value and every forecast quantile to a threshold from below, as `studies.eval_protocol`
defines it. The threshold is each Primary's 95th percentile of its own cleaned power before the
first refit month, and it is missing for D15 and D18, which have under 12 months of cleaned power.
The window-edge step is the excess jump of the median forecast across an edge of an ECMWF ensemble
(ENS) window over the mean jump across the two neighbouring half-hours. An edge is the step from a
half-hour stamped on a multiple of 3 hours UTC to the next half-hour, counted at leads up to 135
hours, where the windows are 3 hours wide. A second statistic, the second difference, is the absolute
difference between the jump across an edge and the jump into the previous half-hour; the write-up
compares its mean at edges with its mean at steps away from edges. The avoidable-curtailment cost
is summed over the Primaries within each fit, averaged over a month's seeds, and then summed over
the months, so that a 9-seed month and a 3-seed month weigh alike. Primaries with a null cost
are counted and reported, not dropped silently.

**The write-up shows many cold-weather forecasts against the readings.** It plots the January 2026
cold spell at 8 Primaries (both groups) for R1, TH, and THP, day-ahead and at day 5, with medians
and 50% and 90% bands, plus a winter and a summer 14-day forecast, the loss curves of one fold and
seed per arm, and the stage 1 validation loss of every arm. A smoothness measure (the mean absolute
half-hour change of the median, against the readings' own) and a window-edge step statistic are
reported per arm, together with the median minus the mean forecast per Primary.

## What production would have to compute

**A win ships as weights plus a feature definition, and it needs a serving change.** Production
would have to keep each Primary's analysis-proxy temperature (each run's first day) for up to about
10 months, back to the start of the heating season, where B1 needs 12 days. It would also ship the
16-by-12-by-48 climatology table in the bundle and compute the 16 columns. No new data source is
needed. The change stops at the maintainer.

## Compute, disk, and memory

**The plan needs about 12.0 GPU-process-hours including the replicate, the replay fit, and the smoke
test, and the stop line is 13.0.** Experiment 735 part 2 ran 96 full three-stage fits in 4.78
GPU-process-hours, 3.0 minutes per fit. The wider encoder input and the column build add about 6%,
and the longer ENS window adds about 0.2 minutes to each fit of the four refits that use it, which
gives 3.5 minutes per fit on average. The 162 primary fits take 9.5 hours, the 36 replicate fits
2.1 hours, the replay fit 0.06 hours, and the smoke test about 0.3 hours (the manager's estimate
for the replicate alone was 2.6 hours). The estimate is 12.0 hours, and the phase runner stops at
13.0 hours (the estimate plus 8%) and asks. No stored fit is reused, because every arm
re-pre-trains.

- **GPU slot request:** two GPU processes at once, each capped at 12 GB of GPU memory, on cores 24
  to 29, for about 6 hours of wall time. Each process runs under `systemd-run --user --scope -p
  MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue`, with one BLAS thread and `taskset`.
- **Disk:** about 7 GB in the experiment's data folder, of the 155 GB free on a disk that is 92%
  full. The 198 fits and the replay fit take 2.7 GB (13.5 MB per fit, measured on experiment 735
  part 2), the feature tables 1.7 GB (the run tables are 1.6 GB, not the 0.2 GB that an earlier
  draft stated), experiment 437's trailing tables for the longer window 1.1 GB, the expected-input
  cache of the longer window about 1 GB (not yet measured), and the score cells 0.3 GB. Stored
  files stay lean: one parquet of forecasts and one set of weights per fit, loss histories as small
  JSON files, and no copy of the merged raw rows (a reader merges the two sources on the fly).
- **Peak memory:** 7 GB per fit process (experiment 731 measured 6.8 GB) and about 3 GB for the
  scorer, which streams one fit at a time. The column build runs on the CPU first, under a 16 GB
  cap.

## Standing practices

refits monthly, drops and counts the `substation_zero` half-hours per fold (the count is 0 for the
replicate months by construction, because the ground-truth file covers only 2025-11 to 2026-10 and
holds 23 such half-hours), cuts D15 and D18 before 2025-03-01, and saves every fitted network with
its loss history. It reports the tails, cold nights,
2025-03-01, and saves every fitted network with its loss history. It reports the tails, cold nights,
and curtailment cost, and plots example forecasts and loss curves. It runs the leakage test above,
streams the scoring, sends the manager the "fits starting" line, and keeps a per-phase time log, the
GPU-hours stop line, review markers, and script hashes. The full 8 months replace a few-fold screen,
as the stop rule requires. No data is simulated, and no generator is shown.

**Stored predictions reused:** experiment 704's arm-B forecasts (`arms/drop`, refits 2025-11,
2026-02, 2026-04, and 2026-06, seeds 0 to 2) for the replay gate (2026-02, seed 0) and the `stored` row;
experiment
677's `k1_5w_sp1` forecasts; the manual heuristic, climatology, and BG2 rows of experiment 677's
joint pass; experiment 735 part 2's score cells for the power calculation only.

## Advice from earlier experiments

**Followed:** a shuffled-day placebo of exactly the same columns (526, 562); judging temperature
windows on cold nights, not on all rows (550); each slice's MDE beside its claim, and no test on
fewer than 20 dates (441); several seeds and leave-one-out readings for a step-5 input change, and a
replay tolerance of 1e-5, tighter than 704's 5e-4 because experiment 735 part 2 reached 2e-6; the
stage 1 validation loss beside the CRPS (735 part 2); frozen
encoders in fine-tuning and no spread columns in the mixer (574); the 90-day recency weights and
injected load shifts (731); monthly refits (677); every lead band reported, to find cold-hour error
at long leads (94).

**Departed from:** 526 asks for 11 seeds on cold nights at the eight, and 9 seeds at the winter
refits and 3 elsewhere fit the budget;
442 and 279 ask for at least 10 winter months, or two winters, of cold nights in the scored rows,
and the 8 refit months hold one winter. The page states the larger MDE that follows from both.

## Review gates and the smoke test

**The phase runner refuses each phase until the marker of its review exists.** The order is: Opus
plan review; Sonnet writes the code; Opus code review, then a second Opus review of the fixed code;
the leakage test; the smoke test; the fits; an Opus results review that re-derives the six readings
from the stored forecasts and runs the seven audit triggers; the Sonnet write-up; the Opus write-up
review; and the Opus prose review. The pull request stays a draft for the manager.

**The smoke test runs one epoch of each stage for each arm in refit 2026-01, seed 0, on the GPU and
the real files, writing to `.claude/scratch/e752_smoke/`.** It checks each of the 16 columns for
finite values in every stage, `t_anom` below -3 K on the January 2026 rows, `season_cold_days` at 0
on the first cold day of 2025-26, and THP's columns differing from TH's. It prints one example row
per stage, scores the validation week only, and times a fit for the GPU-hours check.

**The replay gate compares a fit of R1 on network v1's own window with experiment 704's stored
arm-B forecast in 2026-02 at a tolerance of 1e-5 of capacity.** The gate fit uses seed 0, the
730-day window, and experiment 677's own inputs, and writes under the experiment's `gate` folder.
The arms of the long run skip the gate, because they cannot reproduce a stored forecast by design.
If the gate fit misses the tolerance, the runner stops, a session diagnoses the difference between
the two code paths, and no fit of the long run starts until the gate fit reproduces the stored
forecast or the manager approves a looser tolerance with the reason written down.

## Open questions for the manager

1. **GPU slot:** 12.0 GPU-process-hours, two processes, stop line 13.0.
   **Changed during the run (2026-12-04, manager):** the launcher's guard on other agents' GPU
   processes was raised from 2 to 5, because the GPU held 4 processes using 7 GB of 49 GB.
   Experiment 752 keeps its own limit of 2 processes at 12 GB each on cores 24 to 27. The stop line
   was raised from 13.0 to 16.0 GPU-process-hours on 2026-12-04 (manager and maintainer), because the
   primary fits and the replicate together project to about 12.5 hours on a shared GPU. Fits that share
   the GPU may run slower, which does not change any score.
2. **Decided and applied:** the longer ENS window for every arm, the replay fit on network v1's own
   window, and the winter 2024-25 replicate as a secondary readout.
