---
id: "00802"
slug: national-demand-gb-part-2b-pvlive-oracle
title: >-
  If we hand the K1 demand neural network the solar generation that actually happened, how much of
  its error in forecasting Great Britain's national demand disappears?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: finished
date: 2026-12-14
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: about 258 training chains of a neural network (2
  arms at 3 seeds on 41 months, and a 12-chain placebo on the 4 screen months), each of 2 steps,
  their forecasts for Great Britain and its 14 grid supply point (GSP) groups, the new PV_Live
  table, and the scores, all private. (2) More than one defensible design: yes (which half-hours
  form an hour, whether to give the regional rows their own regional solar, how correlated the noise
  of the realistic arm is), so each choice is fixed below. (3) Spans code whose callers cannot be
  named without searching: yes; the code imports experiment 799's world builder, chain, and scorer.
  New fit code (one added input column), so the full review tier.
hypothesis: >-
  K1 (experiment 799's network, which forecasts Great Britain's next-day national demand at 09:00
  UTC on the day before) is held back mainly by not knowing the next day's embedded solar
  generation. If K1 is given Sheffield Solar's PV_Live estimate of the solar generation that
  actually happened in each target hour (an oracle, so never a forecast), the MAE of its median
  falls by at least 51 MW, half of K1's measured gap to the National Energy System Operator's
  (NESO's) own forecast. The gap is a yardstick only: NESO's forecast does not know the next day's
  solar either, so the oracle measures how much of K1's error comes from solar, not why K1 trails
  NESO.
prediction: >-
  Written before any fit. Experiment 799 measured K1's MAE at 752 MW and NESO's 09:00 UTC forecast
  at 650 MW, a gap of 102 MW. Prediction for `K1-O`: MAE 660 to 715 MW, which is 5% to 12% below
  K1's, so the oracle closes 36% to 90% of the 102 MW gap, with the best guess near 60%. The gain
  sits in the hours from 08:00 to 17:59 UTC, the sunniest tenth of days shows a larger gain than all
  days, and the evening peak (the 17:00 local-time hour, as in experiment 799) shows a gain under
  3%. `K1-Ns` (NESO's real solar forecast) closes 15% to 40% of the gap. The placebo (the PV_Live
  column taken from another year's same day of the month) moves K1's MAE by less than 2%. `K1-Ns`,
  K1 plus NESO's real embedded solar forecast, cuts K1's MAE by 3% to 8%: experiment 799's
  `neso-embedded` control (NESO's solar and wind forecasts together, four screen months) cut it by
  47 MW, about 7%, with an interval of -90 to -3.5 MW.
decision_rule: >-
  Three planned contrasts share a 98.33% interval (Bonferroni across 3), from 20,000 resamples of
  whole calendar months of target days and the seeds 0, 1, and 2, through
  `studies.bootstrap.bootstrap_difference_at_level`. C1 is `K1-O` minus K1, C2 is `K1-O` minus
  NESO's 09:00 UTC forecast, C3 is `K1-Ns` minus K1. The verdict reads C1 in MW against two lines
  fixed before any fit, at half and at one fifth of the 102 MW gap that experiment 799 measured (so
  the lines do not move with the bootstrap of the gap): `supported` when C1's upper bound is below
  -51 MW, `refuted` when C1's lower bound is above -20 MW (each bound is the bootstrap's and the t
  interval's, and both must clear the line), `partly supported` when neither holds and the point
  estimate lies from -51 to -20 MW, and `inconclusive` otherwise. The share (K1 - `K1-O`) / 102 MW
  is printed for the national row, with C1's interval scaled by 102 MW, and the page also gives the
  gain as a share of K1's own MAE over the daylight hours. The thresholds are the maintainer's, from
  the brief; the experiment gates no production change, because the oracle is never a candidate.
benchmark: >-
  K1 (experiment 799's chains `k1`, same folds and seeds), K1-L (experiment 799's level-corrected
  arm), NESO's National Demand Forecast at 09:00 UTC, and the `GK` additive model of experiment 793
  (GB part 1: data, benchmarks, and GAM), all read from stored files.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the MAPE, the MAE normalised by mean
  demand, the 11-quantile score, and the coverage and pinball loss at the 1%, 5%, 95%, and 99%
  quantiles beside it, as in experiment 799.
verdict: supported
best_arm: >-
  K1-O (K1 given PV_Live's solar generation for the target hour, an oracle): MAE 662 MW over 29,925
  hours, against 752 MW for K1 and 650 MW for NESO's day-ahead forecast. C1 (`K1-O` minus K1) is
  -90.2 MW, 98.33% bootstrap interval -137.8 to -53.5 MW, t interval -122.5 to -57.2 MW.
headline: >-
  Given the solar generation that actually happened, K1's mean absolute error falls from 752 MW to
  662 MW (12.0%), which closes 88% of its 102.5 MW gap to NESO's forecast (52% to 135% across the
  interval). Both intervals of C1 lie below the pre-registered -51 MW line, so the verdict is
  supported. The fall is concentrated in the daylight hours (-210.5 MW, 21% of K1's daylight error)
  and is largest in spring (112 MW) and autumn (109 MW) and smallest in winter (52 MW); in winter
  K1-O is still 161 MW worse than NESO. Giving K1 NESO's own solar forecast lowers its error by 15.3
  MW (interval -57.1 to +15.0 MW).
lessons: >-
  Solar generation is a main part of K1's error, but not the whole gap to NESO. The oracle removes
  no error at night (hours 0 to 3 UTC: K1 489 to 503 MW, K1-O 492 to 514 MW, NESO 393 to 413 MW),
  and in winter K1-O scores 829 MW against NESO's 667 MW, so K1 trails NESO for reasons that solar
  does not explain. The gain was larger on the dullest third of days (-111.5 MW) than on the
  sunniest third (-72.2 MW). October 2023's own C1 is -484 MW, and dropping that month moves the
  mean over the 41 months from -89.9 MW to -80.0 MW. The oracle measures the error that solar
  causes, not why K1 trails NESO, because NESO's forecast does not know the next day's solar either.
take_home_message: >-
  If the neural network is told how much solar power was actually generated, its average error in
  forecasting next-day national demand falls by about 90 MW (12%), from 752 MW to 662 MW, which is
  nearly all of the 102 MW by which it trails the system operator's forecast. So solar is a main
  part of the network's error in spring, summer, and autumn. The system operator's own forecast does
  not know the next day's solar either, so this does not show that solar is why the network trails
  it. Giving the network the system operator's own solar forecast instead lowers its error by about
  15 MW, a gain too small to tell from none, so this experiment does not show whether a more
  accurate solar forecast would help. Even with the actual solar generation, the neural network is
  still about 100 MW worse than the system operator at night and 161 MW worse in winter, so the
  remaining gap lies there, not in solar.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Look for the rest of K1's gap to NESO in winter and at night, not in solar: with PV_Live's
    actual solar, K1-O scores 829 MW in winter against NESO's 667 MW and 492 to 514 MW at hours 0 to
    3 UTC against NESO's 393 to 413 MW (the slice table in "Where the gain sits").
  - >-
    In this experiment, NESO's own solar forecast gave K1 a gain too small to resolve: K1 scored
    15.3 MW lower with a 98.33% interval of -57.1 to +15.0 MW, and was still 87.2 MW worse than NESO
    (C3).
  - >-
    Test any new solar input on the dullest third of days as well as the sunniest third: the oracle
    gained 111.5 MW on the dullest third and 72.2 MW on the sunniest ("Checks").
  - >-
    Run a leave-one-month-out check for a change scored over 41 monthly folds: October 2023's own C1
    is -484 MW, and dropping that month moves the mean over 41 months from -89.9 MW to -80.0 MW
    ("Checks").
  - >-
    Never let a placebo borrow a date within the same month when the network reads lag slots up to
    15 days back; take the same day of another year, and count rows whose lag slot reads the row's
    own target hour ("Data bugs found and corrected").
---

**We asked how much of the error in a neural network's forecast of Great Britain's next-day
electricity demand comes from not knowing how much solar power will be generated.** K1 is the neural
network that [experiment 799 (GB part 2: the K1
network)](../00799-national-demand-gb-part-2-k1-network/result.md) trained on the demand of Great
Britain and of its 14 grid supply point (GSP) groups, using the same design as our substation demand
forecast. A GSP group is one of the 14 regions into which Great Britain's electricity transmission
is split. K1 issues its forecast for each hour of the next calendar day at 09:00 UTC (Coordinated
Universal Time) on the day before. Over the 41 months scored, K1's mean absolute error was 752
megawatts (MW), which is 102 MW more than the 650 MW of the day-ahead forecast that the National
Energy System Operator (NESO) publishes. Solar panels connected to the local distribution networks
lower the demand that the transmission network sees. The hypothesis is that K1 is held back mainly
by not knowing how much solar power will be generated the next day.

**We tested the hypothesis with an oracle: a rerun given information that no real forecast could
have.** We reran K1 with two extra inputs: the solar generation that Sheffield Solar's PV_Live
service estimates actually happened in each hour of the forecast day, in megawatts and as a share of
DC capacity. No forecast can know these values at 09:00 UTC on the day before, so the rerun is an
oracle and never a forecast. PV_Live is itself an estimate of solar generation, not a metered
value, so the oracle input carries the estimate's own error, and the oracle may not be a true upper
bound on what a perfect solar input would give. If the whole interval for `K1-O` minus K1 lies
below -51 MW (half of K1's gap to NESO), solar generation is a main part of K1's error. We also gave K1 NESO's own
forecast of embedded solar generation, to show how much a realistic solar forecast improves K1, and
we gave K1 PV_Live values borrowed from another year as a control. We thank Sheffield Solar, NESO,
and Elexon for publishing the solar, forecast, and demand data that this experiment reads.

**Given the actual solar generation, K1's average error fell from 752 MW to 662 MW (12.0%), which
closes 88% of the gap to NESO.** The verdict is `supported`. The oracle measures the error that
solar causes. It does not say why K1 trails NESO, because NESO's forecast does not know the next
day's solar either. The fall is concentrated in the daylight hours and in spring, summer, and
autumn. K1 given the oracle is still worse than NESO at night and in winter, so solar explains only
part of the gap.

## Take-home message

**If K1 is told how much solar power was actually generated, its average error falls by about 90 MW
(12%), which is nearly all of the 102 MW by which it trails NESO.** Solar is therefore a main part
of K1's error in spring, summer, and autumn. The experiment does not show that solar is why K1
trails NESO, because NESO does not know the next day's solar either.

**A realistic solar forecast helps K1 much less than the oracle does.** K1 given NESO's own forecast
of embedded solar generation (`K1-Ns`) lowered its error by 15.3 MW (2.0%), and the 98.33% interval
runs from a fall of 57.1 MW to a rise of 15.0 MW. A gain of this size cannot be told apart from no
gain, and `K1-Ns` stays 87.2 MW worse than NESO. Experiment 804 (a follow-up on solar inputs) reuses
this experiment's stage B chains for `K1-Ns`, so the same reading applies there.

**The remaining gap lies in winter and at night, not in solar.** With the oracle, K1 scores 829 MW
in winter against NESO's 667 MW, and 492 to 514 MW in hours 0 to 3 UTC against NESO's 393 to 413 MW.

## Arms and terms

- **MAE** is the mean absolute error of the median forecast, in megawatts (MW), against the initial
  national demand outturn (INDO) that Elexon publishes. Smaller is better. A change of 100 MW is
  about 0.38% of Great Britain's mean demand of 26.3 gigawatts (GW).
- **K1** is experiment 799's K1 chains, read as stored (3 seeds, 41 monthly folds from January 2023
  to May 2026).
- **`K1-O`** is K1 plus PV_Live's generation and load factor for the target hour (the oracle).
- **`K1-Ns`** is K1 plus NESO's forecast of embedded solar generation for the target hour, from the
  newest issue at or before 09:00 UTC. `K1-Ns` is the realistic counterpart of the oracle.
- **`K1-Op`** is the placebo: `K1-O` with each date's PV_Live values replaced by those of the same
  day of the month in another year. It ran on the 4 screen months only (January, April, July, and
  October).
- **`K1-L`** is experiment 799's level-corrected K1, shown as a second reference.
- **NESO** is NESO's day-ahead National Demand Forecast, in its newest issue published by 09:00 UTC
  on the day before. Experiment 799 also scores the newest issue by 09:30 UTC as a sensitivity row,
  and this page does not use that row.
- **C1, C2, and C3** are the planned contrasts. C1 is `K1-O` minus K1, C2 is `K1-O` minus NESO, and
  C3 is `K1-Ns` minus K1. A negative number means the first arm has the smaller error.

## Verdict

**The verdict is `supported`, because C1's bootstrap and t intervals both lie below the
pre-registered -51 MW line.** The line is half of the 102 MW gap that experiment 799 measured, and
the second line, at -20 MW, is the refuting line (one fifth of the gap). All intervals are 98.33%
intervals (Bonferroni across the 3 planned contrasts), from 20,000 resamples of whole calendar
months of target days over 3 seeds, with a t interval over the 41 monthly differences beside each.

| Contrast | Estimate (MW) | Bootstrap interval (MW) | t interval (MW) |
|---|---|---|---|
| C1: `K1-O` minus K1 | -90.2 | -137.8 to -53.5 | -122.5 to -57.2 |
| C2: `K1-O` minus NESO | +12.3 | -64.2 to +98.9 | -71.6 to +95.5 |
| C3: `K1-Ns` minus K1 | -15.3 | -57.1 to +15.0 | -32.9 to +2.5 |
| `K1-Ns` minus NESO | +87.2 | +16.9 to +171.7 | +8.0 to +165.2 |
| K1 minus NESO | +102.5 | +24.4 to +199.9 | +14.4 to +189.2 |
| `K1-O` minus `K1-L` | -94.1 | -146.9 to -49.0 | -137.2 to -49.9 |
| C1 over the daylight hours (08:00 to 17:59 UTC) | -210.5 | -287.5 to -146.0 | -270.4 to -149.7 |

**C1 closes 88% of the measured gap to NESO, with an interval of 52% to 135%.** The share is (K1
minus `K1-O`) divided by the plan's 102 MW. C2's interval contains zero, so this experiment cannot
tell `K1-O` from NESO over all hours, where `K1-O`'s MAE is 12.3 MW higher. Over the daylight hours
`K1-O` is 98 MW better (782 MW against 880 MW). C1 over the daylight hours is 21.2% of K1's daylight
MAE of 992.8 MW. The 3 seeds agree: C1 is -84.0, -94.5, and -92.3 MW for seeds 0, 1, and 2. C1 was
below zero in 38 of the 41 monthly folds, and below -51 MW in 28.

### Scores of the four systems

| System | MAE (MW) | MAE as % of mean demand | 11-quantile score (MW) | q05 coverage | q95 coverage |
|---|---|---|---|---|---|
| K1 | 752.2 | 2.86 | 214.1 | 7.3% | 94.5% |
| `K1-O` | 661.9 | 2.52 | 188.5 | 6.6% | 94.5% |
| `K1-Ns` | 736.9 | 2.80 | 209.0 | 7.5% | 94.6% |
| NESO | 649.6 | 2.47 | not issued | not issued | not issued |

The scores are over 29,925 hours (3 seeds for the three K1 arms). A quantile that is well calibrated
has a coverage equal to its level (5% and 95%). `K1-O` improves the 11-quantile score by 12.0%, the
same share as its MAE.

### Predictions, written before any fit, against the result

- **`K1-O` MAE of 660 to 715 MW:** 661.9 MW, at the lower edge of the range.
- **5% to 12% below K1's:** 12.0%, at the upper edge.
- **Closes 36% to 90% of the 102 MW gap, best guess near 60%:** 88%, near the top of the range.
- **The gain sits in the hours from 08:00 to 17:59 UTC:** yes (-210.5 MW over those hours, and no
  gain at night).
- **The sunniest tenth of days shows a larger gain than all days:** no. The sunniest tenth of days
  gained 71.4 MW (783.1 to 711.7 MW), against 90.2 MW (C1) over all days. The explanation is under
  "Checks" (the two slices tested).
- **The evening peak shows a gain under 3%:** no. The 17:00 local hour gained 11.3% (921.0 to 816.9
  MW). The explanation is under "Checks" (the two slices tested).
- **`K1-Ns` closes 15% to 40% of the gap, and cuts K1's MAE by 3% to 8%:** `K1-Ns` closes 15% of the
  gap and cuts K1's MAE by 2.0%, below the predicted 3% to 8%.
- **The placebo moves K1's MAE by less than 2%:** -1.8% on the 4 screen months (interim).

## Where the gain sits

**The gain is in the daylight hours, and is largest in spring (112 MW) and autumn (109 MW) and
smallest in winter (52 MW).** The table gives the MAE in MW for 11 slices of the scored hours. The
seasons are the meteorological ones: spring is March to May, summer June to August, and autumn
September to November.

| Slice | Hours | K1 | `K1-O` | `K1-Ns` | NESO |
|---|---|---|---|---|---|
| All hours | 29,925 | 752.2 | 661.9 | 736.9 | 649.6 |
| Daylight hours (08:00 to 17:59 UTC) | 12,470 | 992.8 | 782.2 | 961.5 | 880.2 |
| Winter (December to February) | 7,919 | 880.6 | 828.9 | 861.2 | 667.5 |
| Spring | 8,828 | 720.9 | 609.0 | 705.5 | 736.8 |
| Summer | 6,623 | 611.0 | 521.8 | 629.6 | 555.0 |
| Autumn | 6,555 | 781.8 | 673.1 | 737.3 | 606.3 |
| Evening peak (17:00 local) | 1,247 | 921.0 | 816.9 | 896.0 | 741.1 |
| Sunniest tenth of days | 3,934 | 783.1 | 711.7 | 766.8 | 683.7 |
| Coldest tenth of days | 3,024 | 871.9 | 820.4 | 851.5 | 703.2 |
| Days below 0 °C | 264 | 1,040.3 | 1,070.9 | 990.3 | 483.1 |
| 24 December to 1 January | 671 | 2,161.9 | 2,156.6 | 2,125.3 | 804.9 |

**In spring and summer `K1-O` beats NESO, and in winter and autumn `K1-O` does not.** `K1-O` is 17%
below NESO in spring (609.0 MW against 736.8 MW) and 6% below in summer, and 24% above in winter and
11% above in autumn. The oracle gains nothing on days below 0 °C (`K1-O` is 30.6 MW worse than K1)
or over Christmas (5.3 MW better), where K1's error is largest.

**The oracle removes no error at night.** In hours 0 to 3 UTC the MAE is 489 to 503 MW for K1, 492
to 514 MW for `K1-O`, and 393 to 413 MW for NESO.

**The scores of the 14 GSP groups are withheld.** Experiment 799 withheld them until Elexon's terms
for its open settlement data (the source of the group targets) have been checked, and this page
follows that decision. The oracle's gain is therefore reported for the national row only.

## Figures

![Planned contrasts](contrasts.svg)

![Error by hour of the day](error_by_hour.svg)

![A sunny week and a cloudy week](solar_weeks.svg)

![Training and validation loss](losses.svg)

**The weeks drawn are the sunniest and the cloudiest full weeks from May to August in the scored
months** by PV_Live's total generation: the week from Monday 25 May 2026 (805 GWh) and the week from
Monday 31 July 2023 (298 GWh). National demand is public data, so the dates are shown.

## Checks

- **The mean error of the median forecast is under 5% of the MAE for every arm.** K1 outputs 11
  quantiles and no mean, so the check reads the mean error of the median forecast instead. The mean
  of INDO minus the median forecast over 29,925 hours is -24.4 MW for K1, -13.2 MW for `K1-O`, -33.3
  MW for `K1-Ns`, and -2.2 MW for NESO. Each is under 5% of the MAE.
- **The MAE and the 11-quantile score fall by the same share.** The MAE falls 12.0% and the
  11-quantile score falls 12.0% from K1 to `K1-O`, so the two agree in direction and size.
- **Leave one month out.** October 2023 alone has a C1 of -483.8 MW, and the mean of the 41 months
  is -89.9 MW. Without October 2023 the mean is -80.0 MW, which is still below the -51 MW line. The
  three months with the smallest effect are December 2024 (+2.3 MW), June 2023 (+4.0 MW), and
  November 2023 (+42.2 MW).
- **The two slices that went against the prediction, tested.** The evening-peak gain is -136.5 MW
  from April to September (K1 785.6 MW to `K1-O` 649.2 MW) and -73.0 MW from October to March,
  because 17:00 local time is 16:00 UTC in summer, when the sun is still up. The prediction of under
  3% came from reading the peak as dark. The sunniest tenth of days gained less than all days
  because the gain falls as the day gets sunnier. Ranking each day by PV_Live's energy within its
  month, the gain is -111.5 MW on the dullest third of days, -88.2 MW on the middle third, and -72.2
  MW on the sunniest third (national row, 3 seeds).
- **The positive control passed.** Over the 4 screen months, `K1-O`'s daylight MAE was 655 MW
  against K1's 912 MW, and `K1-O` was below K1 in April (568 against 800 MW) and in July (606
  against 886 MW), as the plan required. In January `K1-O` was 889 MW against 988 MW, and in October
  556 MW against 972 MW. All numbers are interim.
- **The placebo passed.** `K1-Op` (3 seeds, 4 screen months, interim) moved K1's MAE by -12.5 MW,
  which is -1.8% of K1's MAE and under the 5% limit. The 95% bootstrap interval is -61.8 to +41.1
  MW, and the t interval is -28.6 to +8.6 MW, and both contain zero.
- **The look-ahead audit.** The only inputs dated after 09:00 UTC on the day before in `K1-O` rows
  are `pv_live_generation_mw` and `pv_live_load_factor`. Every other column of the oracle rows
  equals experiment 799's row, the lag slots end by the measured cutoff, and no placebo row with
  non-zero PV_Live generation has a lag slot that reads its own target hour (0 rows for each of the
  3 seeds, in both lag slots).
- **One condition that calls for an audit agent fired, and no audit agent ran.** Two slices
  contradicted the prediction, and the session tested an explanation for each (above). No other
  condition fired: no control failed, the MAE and the 11-quantile score agree, the
  leave-one-month-out check did not flip the sign or the verdict, no nested arm beat the arm
  containing it, and the intervals have no sister experiment to compare with.
- **The chains trained for about 78 to 82 epochs on average and took 2.48 GPU-process-hours.** The
  mean stored epoch of the first step is 82.3 for `K1-O`, 78.7 for `K1-Ns`, and 78.3 for K1, and of
  fine-tuning 2.7, 2.1, and 1.6. The 258 chains took 2.48 GPU-process-hours (stage A 0.39, stage B
  2.09), against the plan's estimate of 2.9, and none failed. The launcher's peak was 3.6 GB, and
  the scorer's own peak memory was not measured separately.

## Data bugs found and corrected

- **The placebo leaked the true PV_Live through the lag slots (code review 1, before any fit).** The
  first placebo borrowed another date in the same month, and the day lag and the week lag read back
  1 to 15 days, so 2.6% of rows with non-zero PV_Live generation read their own true generation
  through the day lag and 2.7% through the week lag. The reviewer measured the leak on the real
  rows. The corrected placebo borrows the same day of another year, so a donor is never in the row's
  own year, and the look-ahead check now counts leaking rows and requires zero (0 for each seed).
- **A first leak check counted coincidences.** The first version compared the values of the two
  slots, and found 1 to 2 rows per lag column whose values were equal by chance (12.765 MW in one
  group at two different dates). The check now compares the source time of the lag slot, not the
  value.
- **The placebo's donor fell before the PV_Live download starts.** The look-ahead run on the real
  rows found 15 rows (one hour of each series) whose donor fell before the first downloaded
  half-hour. That donor was the local day starting at 23:00 UTC on 30 September in summer time,
  which falls on 30 September 2020. The donor function now takes the range of dates whose whole
  local day the download covers, and skips to the next year in the month's order when a donor falls
  outside.
- **PV_Live's values at hour 3 UTC in May to July are not night.** The first validation run flagged
  non-zero values at hour 3 UTC (at most 1.9 MW), which is dawn, so the check's night hours became
  22:00 to 02:59 UTC. The final download has 0 non-zero night rows, 0 negative rows, 0 missing
  half-hours, and 0 duplicate keys in 1,489,680 rows.
- **`updated_at` cannot date PV_Live's revisions.** All values of the download carry an `updated_at`
  between 2026-11-23 16:18:29 and 16:19:16 UTC, so the whole table was re-estimated within one
  minute, and the column cannot say when each half-hour was first estimated. The download holds the
  latest revision of every value.
- **The 14 groups do not add up to the national series.** The sum of the 14 groups' PV_Live
  generation, divided by the national series, has a median of 1.025 over the 35,564 half-hours with
  generation, and ranges from 0.38 to 1.57. The oracle reads each series' own licence area and does
  not rescale.
- **The scorer of the smoke run (a short test fit before the real runs) ignores `--mode`.** With
  `--smoke`, `e00802_score.py` always scores the held-out rows of the smoke chains, whatever
  `--mode` says. The real runs are not affected, and the script was not edited, because an edit
  would have voided the review markers.
- **The time-zone convention is a trap, not a bug found.** PV_Live labels each half-hour by its end,
  so the code subtracts 30 minutes before it joins, as the [data-processing
  page](../data-processing.md) says. The download's hour profile peaks at 12:00 UTC in June, which
  confirms the shift.

## Data sources and licences

- **Sheffield Solar PV_Live**, for the solar generation of Great Britain and of its 14 GSP licence
  areas, half-hourly from 2020-10-01 to 2026-05-31: [CC BY
  4.0](https://www.solar.sheffield.ac.uk/pvlive/) (page read on 2026-12-13), with the attribution
  "Sheffield Solar PV_Live".
- **[Elexon's initial national demand outturn and NESO's day-ahead demand
  forecast](https://bmrs.elexon.co.uk/demand-outturn)** from the Balancing Mechanism Reporting
  Service: [Elexon's BMRS
  licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/),
  with the attribution "Contains BMRS data © Elexon Limited copyright and database right 2026".
- **NESO's [historic demand data](https://www.neso.energy/data-portal/historic-demand-data) and
  [embedded wind and solar
  forecasts](https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts)**: [NESO Open
  Data Licence v1.0](https://www.neso.energy/data-portal/neso-open-licence), with the attribution
  "Supported by National Energy System Operator Open Data".
- **[Elexon's open settlement data](https://elexon.co.uk/data/open-settlement-data)** (aggregated
  GSP group take): the page states no licence, so this page withholds the GSP-group scores.
- **The ECMWF ensemble forecasts, population weights, and bank holidays** are experiment 799's
  inputs and are unchanged; their licences are listed on [experiment 799's
  page](../00799-national-demand-gb-part-2-k1-network/result.md).

## Departures from the plan

- **`K1-Of`, a daylight-only version of `K1-O`, was dropped, as the plan said**: PV_Live is exactly
  zero at night, so the arm would repeat `K1-O`.
- **The placebo borrows another year's day, not another day of the same month**, because of the lag
  leak above. The plan page was changed before any fit.
- **The smoke scorer's `--mode` was left as it is** ("Data bugs found and corrected").
- **There is no hourly comparison of NESO's embedded solar forecast against PV_Live**, which the
  plan listed. The page reports only how much `K1-Ns` gains.
- **`K1-L` is missing from the error-by-hour figure and the slice table.** The page shows `K1-L`
  only in the contrast `K1-O` minus `K1-L`.
- **The page reports a contrast `K1-O` minus `K1-L`**, although the plan said `K1-L` would appear in
  no contrast.
- **Both planned stages ran**: stage A (36 chains) passed its gate, and stage B (222 chains) ran in
  full.

## What this experiment did not test

- **This experiment did not mask the lagged PV_Live values**, so the results cannot say whether the
  gain comes from the target hour's solar or from the same hour of the previous days.
- **This experiment did not test a forecast of solar built from PV_Live's own history**, only NESO's
  forecast.
- **This experiment did not test an oracle for wind, temperature, or demand lags**, which would
  answer the same question for the other inputs.

## What the next experiment should answer

**Why K1 is 213 MW worse than NESO in winter and about 100 MW worse at night.** The oracle changes
nothing at night and recovers 52 MW of the winter gap. Options are to give K1 the actual demand lags
of the target day's neighbours (an oracle for the demand lags and the calendar), or to compare K1's
and NESO's errors over the coldest tenth of days (K1's error is 1.24 times NESO's) and over
Christmas (2.7 times).

## Method

### Architecture

- **The base network is experiment 799's K1**, one pooled network over the national series and 14
  GSP groups. It reads ECMWF ensemble weather forecasts (population-weighted), a British calendar,
  NESO's embedded-capacity columns, and day and week demand lags, and it outputs 11 quantiles of the
  hourly demand.
- **`K1-O` adds two inputs to the weather encoder**: `pv_live_generation_mw` (the generation of the
  row's own area, the national series for the Great Britain row and the GSP group's licence area for
  a group row, averaged over the two half-hours of the target hour) and `pv_live_load_factor` (that
  generation divided by the area's `capacity_mwp`).
- **The PV_Live columns also reach the lag slots**: the expected-input table gives each lag slot the
  column's value at the lag's own hour, a day and a week earlier. Those hours precede the origin, so
  the lag slots carry no look-ahead.
- **`K1-Ns` adds NESO's embedded solar forecast column** (`embedded_solar_forecast_gw`, solar only)
  for the target hour, from the newest issue at or before 09:00 UTC. `K1-Op` is `K1-O` with every
  date's PV_Live values taken from the same day of the month in another year, the same donor year
  for all 15 series, with a separate shuffle of the donor years for each seed.
- **No weights are carried over from an earlier fit.** Only K1's reference scores come from
  experiment 799's stored chains.

### Training regime

- **Training data:** experiment 799's rows for the national series and 14 GSP groups from October
  2020, with the ensemble forecasts as weather, and PV_Live's values of the same hour in every
  training row (an oracle in training as in testing).
- **Recipe:** experiment 799's two steps (ensemble pre-training of at most 100 epochs, then
  fine-tuning of at most 40 epochs), the same loss, optimiser, and early stopping, 3 seeds (0, 1,
  and 2), and a monthly refit for each of the 41 test months from January 2023 to May 2026.
- **Compute:** 258 chains (`K1-O` and `K1-Ns` on 41 months at 3 seeds, and `K1-Op` on 4 months at 3
  seeds) took 2.48 GPU-process-hours on one GPU process, with cores 14 to 19, one-thread BLAS, and a
  12 GB memory cap. The fitted networks and their loss histories are stored under `data/`.

### Measurement

- **Rows scored:** the hours of the next British calendar day, issued at 09:00 UTC on the day
  before, from 1 January 2023 to 31 May 2026 (29,925 hours), for the national row, scored against
  INDO. No row of 1 June 2026 or later is scored.
- **Metrics:** the MAE of the median forecast (with the MAPE and the MAE as a share of mean demand),
  the 11-quantile score, and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles.
- **Intervals:** `studies.bootstrap.bootstrap_difference_at_level` at 98.33% (Bonferroni across 3
  contrasts) with 20,000 resamples of whole calendar months over the 3 seeds, plus a t interval over
  the 41 monthly differences; a verdict needs both to clear the line.
- **Baselines:** K1, `K1-L`, and NESO's day-ahead forecast.
- **Decision rule:** `supported` if C1's upper bounds are below -51 MW, `refuted` if its lower
  bounds are above -20 MW, `partly supported` if neither holds and the estimate is from -51 to -20
  MW, and `inconclusive` otherwise. The share of the gap is (K1 minus `K1-O`) divided by 102 MW.
- **Gates before stage B:** the positive control (daylight MAE of `K1-O` below K1 pooled, in April,
  and in July), a placebo that moves K1's MAE by at most 5%, and at most 5% failed chains.

## Appendix: downloading PV_Live

**The download is one request per area and calendar month, 15 areas by 68 months.** The script
`e00802_fetch_pv_live.py` makes the requests with a small thread pool, writes each month to its own
file, and skips months already on disk. The sketch below fetches one area and one month. PV_Live
labels each half-hour by its end, so the sketch subtracts 30 minutes. Area 0 is Great Britain, and
areas 10 to 23 are the 14 GSP groups.

```python
from datetime import timedelta

import polars as pl
import requests

URL = "https://api.pvlive.uk/pvlive/api/v4/pes/{pes_id}"  # also: .../pes_list
params = {
    "start": "2025-07-01T00:30:00Z",  # first half-hour of the month, labelled by its end
    "end": "2025-08-01T00:00:00Z",
    "extra_fields": "installedcapacity_mwp,capacity_mwp,updated_gmt",
    "data_format": "json",
}
body = requests.get(URL.format(pes_id=0), params=params, timeout=60).json()
frame = pl.DataFrame(body["data"], schema=dict.fromkeys(body["meta"], pl.String), orient="row")
frame = frame.select(
    time=pl.col("datetime_gmt").str.to_datetime(format="%Y-%m-%dT%H:%M:%SZ", time_zone="UTC")
    - timedelta(minutes=30),
    generation_mw=pl.col("generation_mw").cast(pl.Float64),
    capacity_mwp=pl.col("capacity_mwp").cast(pl.Float64),
)
```

The licence is [CC BY 4.0](https://www.solar.sheffield.ac.uk/pvlive/), and the attribution is
"Sheffield Solar PV_Live". The script also checks the half-hour count of every month and checks
`pes_list` against its own area table, and `e00802_validate_pv_live.py` runs the checks that the
"Data bugs found and corrected" section describes.

## Files

- `ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/`:
    - `e00802_fetch_pv_live.py` downloads PV_Live's 15 areas, and `e00802_validate_pv_live.py` runs
      the data-validation checks on the download.
    - `e00802_settings.py` holds the arms, stages, and verdict lines. `e00802_paths.py` and
      `e00802_gate.py` hold the import folders, the review markers, and the pin of experiment 799's
      files.
    - `e00802_inputs.py` builds the oracle columns and the placebo donors, and audits the oracle
      rows. `e00802_lookahead.py` runs the audit on the real rows and counts leaking lag slots.
    - `e00802_chain.py` fits one chain, `e00802_launch.py` runs a stage, and `e00802_score.py`
      scores the screen and the full window.
    - `test_e00802_code.py` holds the CPU tests, and `HANDOVER.md` the state of the run.
    - `post/e00802_report.py` prints every number of this page and draws its four figures.
- `ml-experiments/00799-national-demand-gb-part-2-k1-network/` (imported, not edited): the world
  builder, network, chain, launcher, scorer, and look-ahead script of [experiment
  799](../00799-national-demand-gb-part-2-k1-network/result.md). The gate pins each imported file to
  its hash on the main branch.
- `data/ml-experiments/00799-national-demand-gb-part-2-k1-network/` (read): `chains/k1/`, `tables/`,
  and `scores/final.json`.
- `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/` (read): the NESO
  forecast tables and the embedded-forecast archive.
- `data/ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/` (written): `inputs/pv_live/`
  (the download with its README, lineage note, and validation), `chains/` (fitted networks, loss
  histories, and predictions), `lookahead/pv_live.json`, `review/` (the three review markers),
  `logs/` (the time log), and `scores/` (the printed tables, `final.json`, `verdict.json`, and
  `screen.json`).
