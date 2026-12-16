---
id: "00798"
slug: france-era5-cams-pretraining-of-k1
title: >-
  Does pre-training the K1 demand neural network on ERA5 and 15-minute CAMS weather lower its error
  on French national demand, and is any gain due to the weather or only to extra training?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: finished
date: 2026-12-14
kind: other
size: >-
  Anything else (not simple), because it adds a training step and a data source. (1) What gets
  stored: 219 training chains (216 scored chains of the three new arms and 3 control-check refits of
  K1), each with its model, loss history, `summary.json`, and forecasts, under `data/`. (2) More
  than one defensible design: yes (a narrow encoder as in the station control, a longer ENS step, a
  placebo); the plan fixed the wide-encoder design and named the narrow one as the first follow-up.
  (3) Spans code whose callers cannot be named without searching: the experiment imports
  experiment 779's modules and edits none of them. Full review tier, Opus code review.
hypothesis: >-
  Pre-training K1 on 2015-onward ERA5 and CAMS weather lowers K1's 24-month mean absolute error on
  French national demand beyond what more epochs on the ENS rows give.
prediction: >-
  Written before any fit. P lowers K1's 24-month MAE by 30 to 60 MW, about half of the station
  control's interim 107 MW. L (K1 with the ENS-step cap raised to 120 epochs) lowers it by less
  than 17 MW. C3 (P minus the shuffled-year placebo) is at or below -17 MW.
decision_rule: >-
  Four contrasts at 98.75% from month-level resampling (the wider of the bootstrap and t
  intervals): C1 P minus K1, C2 P minus L, C3 P minus placebo, C4 L minus K1. The ordered
  six-outcome rule of the plan decides the verdict. Outcome 1 needs C1's and C2's and C3's upper
  bounds below zero, C1's estimate at or below -17 MW, and the lower bound of placebo minus K1 at or
  below zero; outcome 2 needs the same C1 and C2 conditions with C3's upper bound at or above zero
  or that lower bound above zero. The threshold is 17 MW (2% of K1's MAE), because pre-training adds
  a step and a data source to production.
benchmark: >-
  K1 as stored by experiment 779 (08:00 UTC origin, 24 folds, 3 seeds).
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  CRPS over 11 quantiles and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles
  beside it.
verdict: partly supported
best_arm: "P (pre-trained on ERA5 and CAMS), MAE 778.1 MW against K1's 854.1 MW"
headline: >-
  Pre-training lowered the mean absolute error of K1's median forecast by 76.0 MW (98.75% interval
  -125.0 to -27.6 MW), but a placebo pre-trained on the wrong years' weather was 112.3 MW worse than
  K1, so the gain is not shown to come through the weather.
take_home_message: >-
  Training the French demand network first on past weather from 2015 onward lowered its error by
  about 9%, and more training on the weather forecasts alone did not give that gain. A control that
  trained on weather from the wrong years made the forecast worse than the untrained network, so the
  experiment cannot say whether the gain comes from learning the link between weather and demand or
  from a better starting point for the network. Pre-training is worth testing for Great Britain,
  with the same wrong-years control beside it.
lessons: >-
  The placebo decides what a pre-training gain means, and it must be read against the untrained arm
  as well as against the pre-trained arm. Raising the ENS-step cap to 120 epochs gained 10.8 MW,
  below the 17 MW threshold, on chains that ran under different code from K1's stored chains. P's
  first step stopped at the epoch limit in every chain, and its best held-out epoch was 55 or
  later, so P was probably still improving when that step ended.
advice:
  - >-
    Pre-train K1-like demand networks on ERA5 and 15-minute CAMS weather before the ENS step, and
    score the gain against the untrained arm and a derangement-of-years placebo (C1, C3).
  - >-
    Do not credit a pre-training gain to the weather-demand link while the placebo is worse than
    the untrained arm (placebo minus K1, +112.3 MW).
  - >-
    Do not raise K1's ENS-step cap from 60 to 120 epochs for accuracy, because the gain was 10.8 MW
    with an interval that contains zero, although L ran under newer code than K1's stored chains
    (C4,
    control check).
  - >-
    Raise the epoch cap of the pre-training step above 60 in a follow-up, because P stopped at the
    epoch limit in every chain (epoch-limit shares).
production_status: not-for-production
adopted_in: none
---

**We asked whether training a demand-forecasting neural network on years of past weather first
makes its forecasts of French national electricity demand more accurate.** The network is called K1
([experiment 779](../00779-national-demand-france-part-2-k1-network/result.md)). K1 forecasts the
next day's hourly demand for the whole of France from ensemble weather forecasts (ENS) of the
European Centre for Medium-Range Weather Forecasts, issued at 08:00 UTC on the day before. K1 can
learn from only 3.7 to 5.7 years of those forecasts, depending on the test month, because the
forecast archive starts in October 2020. We gave one copy of K1 a first training step on weather
from 2015 onward, paired with the demand measured at the same hours. The weather came from two
reanalysis products. A reanalysis is a weather model re-run over past years with the observations
folded in. We used ERA5, the European Centre's reanalysis, for temperature, wind, humidity, and
rain,
and the 15-minute solar radiation product of the Copernicus Atmosphere Monitoring Service (CAMS) for
sunshine.

**The pre-trained network had a mean error 76.0 MW smaller than K1's, but a control trained on the
wrong years' weather means we cannot yet say why.** The measure is the mean absolute error (MAE) of
the middle of each forecast range (the median
forecast), in megawatts, over 24 months of test days from July 2024 to June 2026. K1's MAE is 854.1
MW, about 1.7% of France's average demand of about 50,000 MW. The pre-trained network's MAE was
76.0 MW (9%) smaller. The test days are scored against the actual load that ENTSO-E (the European
body of electricity transmission operators) publishes for France, with RTE, France's transmission
operator, as data owner. A second copy of K1 was allowed up to twice as many passes over its
training
data (epochs), to check that the gain is not just extra training, and gained only 10.8 MW. A
placebo then took the same first step with weather from the wrong years, so that the weather no
longer belonged to the demand. The placebo was 112.3 MW worse than K1. The experiment therefore
cannot separate "the network learned how weather drives demand" from "the first step gave the
network a better starting point of some other kind".

## The four arms

The experiment compares four arms, each defined by what its network was trained on. A chain is
one training run of one arm for one test month and one seed, and the experiment ran 216 chains of
L, P, and the placebo beside K1's 72 stored chains. The ENS step trains on the ensemble weather
forecasts, the only weather that K1 sees at forecast time.

- **K1:** experiment 779's stored chains, trained on the ENS forecasts only.
- **L:** K1 with the ENS step allowed up to 120 epochs instead of 60.
- **P:** K1 with a first step (step 0) on ERA5 and CAMS weather from 2015 onward, then the ENS step
  and a last fine-tuning step on recent days weighted towards the latest, with the weather and
  date-time encoders frozen after step 0.
- **Placebo:** the same recipe as P, but each demand day's weather comes from the same ISO week and
  weekday of another year, chosen by a derangement of years (a shuffle in which no year keeps its
  own weather), so the weather no longer belongs to the demand.

## Verdict

**Verdict: partly supported.** The plan fixed six ordered outcomes before any fit, and the result is
outcome 2, "pre-training helps, cause not attributed". P's estimates beat K1 and L by more than the
17 MW threshold, both intervals exclude zero, and P beat the placebo by 188.3 MW.

**The placebo is why the cause is not attributed.** Outcome 1 would also have needed the lower
bound of placebo minus K1 to be at or below zero, and that bound is +41.4 MW. Outcome 2's own C3
condition does not hold, because P beat the placebo. The plan's manager decision S3 sends a failed
placebo-minus-K1 condition to outcome 2.

**The prediction failed for P and held for L and C3.** The plan expected P to gain 30 to 60 MW, and
P gained 76.0 MW. L gained less than 17 MW, and C3 is at or below -17 MW, as predicted. The placebo
raised the error, which the plan did not expect. The verdict covers the wide-encoder design only,
in which the weather encoder reads 9 weather columns and 11 temperature-history columns.

| Arm | MAE of the median (MW) | CRPS (MW) | Mean error (MW) | Coldest-tenth MAE (MW) |
|---|---|---|---|---|
| K1 | 854.1 | 479.3 | 7.0 | 1,448.3 |
| L | 843.3 | 472.3 | 14.0 | 1,469.4 |
| P | 778.1 | 436.4 | -13.4 | 1,272.0 |
| Placebo | 966.4 | 539.9 | 0.6 | 1,626.0 |

**Smaller is better in the MAE and CRPS columns.** The CRPS (continuous ranked probability score)
scores the whole forecast range, here approximated from the 11 forecast quantiles as twice the mean
pinball loss. The mean error is measured minus forecast, so a positive value means the forecast was
too low. The columns cover 17,514 test hours and 3 seeds. The coldest tenth is the 10% of days
with the lowest daily temperature (1,775 hours).

| Contrast | Estimate (MW) | 98.75% bootstrap interval (MW) | 98.75% t interval (MW) |
|---|---|---|---|
| C1: P minus K1 | -76.0 | -125.0 to -27.6 | -116.8 to -34.7 |
| C2: P minus L | -65.2 | -113.6 to -16.3 | -108.3 to -21.2 |
| C3: P minus placebo | -188.3 | -271.4 to -112.6 | -250.9 to -125.7 |
| C4: L minus K1 | -10.8 | -30.5 to +8.6 | -23.4 to +1.4 |
| Placebo minus K1 | +112.3 | +41.4 to +192.8 | +43.2 to +182.1 |

**Every interval resamples whole calendar months,** so each of the 24 months counts once. The plan
reads the wider of the two intervals at each end, and the bootstrap interval is the wider at both
ends in every row. On the 20 months that the first screen did not use, C1 is -67.4 MW (bootstrap
-109.3 to -22.8 MW), so the four screen months did not drive the result.

![Each arm's error and each planned contrast](arms_and_contrasts.svg)

**P was better than K1 in 20 of the 24 months and never more than 48.7 MW worse (March 2026).** The
largest gains were in January 2026 (-242.2 MW), July 2025 (-194.7 MW), and November 2025
(-160.1 MW). P was better than L in 19 months and never more than 59.2 MW worse (October 2025).
P was better than the placebo in all 24 months, and the placebo was worse than K1 in 19 months.

![The monthly difference between P and K1 and between P and L](monthly_difference.svg)

**Each arm's monthly mean error ranges from about -900 MW to +1,100 MW, and all four arms share
its sign in 19 of the 24 months.** The swings are not a feature of one arm.

![Mean error by month and arm](monthly_mean_error.svg)

**In the plotted chain (2025-07, seed 0), P's step 0 reached the epoch limit while its held-out
loss was still falling.** The training loss is solid and the held-out loss is dashed. The held-out
loss is the loss on the held-out weeks of the fold's training window, so no test month enters it.

![Training and held-out loss against the epoch](losses.svg)

**The forecast figures show the day-ahead forecasts.** K1 forecasts the 24 hours of the next
French calendar day from the 08:00 UTC origin, so the figures show one day and one week of those
forecasts, picked by hand in January 2025 and not chosen on error.

![One day of national demand and the day-ahead forecasts](forecast_day.svg)

![A week of national demand and the day-ahead forecasts](forecast_week.svg)

## Checks

- **Median minus mean forecast.** The median forecast is 7.1 to 11.4 MW below the mean of the 11
  quantiles in every arm (K1 -11.4, L -7.9, P -8.1, placebo -7.1 MW). The MAE of the mean of the
  quantiles is within 1 MW of the MAE of the median for every arm, so the spread does not move the
  MAE.
- **The error of the mean forecast beside the quantile contrasts.** The contrasts on the mean of
  the quantiles point the same way as the contrasts on the median: C1 -75.3 MW, C2 -64.2 MW, C3
  -187.2 MW, and C4 -11.1 MW, against -76.0, -65.2, -188.3, and -10.8 MW. The CRPS contrasts also
  agree: C1 -42.9 MW, C2 -35.9 MW, C3 -103.5 MW, and C4 -7.0 MW, with P's CRPS at 436.4 MW against
  K1's 479.3 MW.
- **Tails.** P's 5% and 95% quantiles cover 6.1% and 95.8% of hours (K1: 5.8% and 95.9%), and its
  1% and 99% quantiles cover 1.6% and 99.2% (K1: 1.5% and 99.3%). P's pinball loss is lower than
  K1's at all four quantiles (q01 32.6 against 36.3 MW, q05 114.4 against 125.3 MW, q95 100.7
  against 110.8 MW, q99 27.0 against 29.5 MW). On the coldest tenth of days P's MAE is 1,272.0 MW
  against K1's 1,448.3 MW, but every arm forecasts too low on those days (mean error +560.7 MW for
  P and +753.0 MW for K1).
- **Audit triggers and the audit.** A fresh Opus agent audited the result, re-derived the contrasts
  from the stored forecasts with its own code, and wrote its report to the private briefs folder
  (`e00798_audit.md`). Three triggers fired. Trigger 2 fired, because P's gain of 76.0 MW is
  outside the predicted 30 to 60 MW and the placebo raised the error where the plan expected a
  smaller gain than P's. Trigger 5 fired, because the placebo, a control that should leave the score
  at K1's, moved it by 112.3 MW, more than the half-width of its own interval (75.7 MW). Trigger 7
  fired, because the plan for experiment 799 (the Great Britain follow-on) depends on C1's sign and
  no replication of it exists in this repository. Trigger 1 (a failed placebo control) is arguably
  met by the same
  placebo result and is treated as fired. Trigger 3 did not fire (the contrasts on the mean forecast
  and the CRPS agree), trigger 4 does not apply to a single national series, and trigger 6 did not
  fire: C4's interval has the width that the plan's power statement gave for two K1 variants, and
  C1's is wider (half-width 48.7 MW) because P and K1 differ more from month to month (the 24
  monthly differences have a standard deviation of 74.2 MW) than two K1 variants do.
- **What the audit found.** It reproduced every contrast and the t interval of C1 (-116.8 to -34.7
  MW), and found no bug in the placebo. Leaving out any one month keeps C1 between -81.1 and -68.5
  MW with an upper bound of -30.1 MW at most, and keeps the lower bound of placebo minus K1 at +35.4
  MW or more. The verdict stays outcome 2 when any one month or any one seed is left out. The audit
  rebuilt the 2025-07 fold only: the placebo and P keep the same rows, and all 51 columns that are
  not weather (target, demand lags, calendar) are identical, while every weather and history column
  of the placebo equals the donor hour's value. The correlation between temperature anomaly and
  demand anomaly is -0.43 for P and +0.04 for the placebo. The audit also found that the mean
  error's sign had been
  described backwards, and the page states it as measured minus forecast.
- **Recipe confound.** C1 measures P's whole recipe, not step 0 alone. After step 0, P freezes the
  weather and date-time encoders, uses a learning rate of 2e-4 for most weights, and stops after 8
  epochs without improvement, where K1 trains every weight at 5e-4 and stops after 6. The
  experiment has no arm that runs the frozen-encoder recipe without step 0.
- **Epoch-limit shares** (share of chains whose step ended at its epoch cap). K1's ENS step stopped
  at the cap in 97% of chains, and L's ENS step, with the cap raised to 120, in 11% (L used 93
  epochs on average, between 52 and 120). P's step 0 stopped at the cap in 100% of chains, with its
  best held-out epoch at 55 or later in every chain, and the placebo's step 0 in 31%. P's ENS step
  stopped at the cap in 54% of chains and the placebo's in 100%. P's step 0 may therefore have been
  cut short, and the placebo's ENS step may be under-trained.
- **Held-out loss at the start of the ENS step.** The held-out loss after the first epoch of the
  ENS step, averaged over chains, is 1.249 for P, 1.243 for the placebo, and 1.346 for L. The
  held-out loss at epoch zero of the ENS step (`initial_val`) cannot show transfer, because the
  new mixer's output layer starts at zero, so every arm starts at about 1.437. The first-epoch
  figures show that both pre-trained arms start the ENS step about 0.1 lower than L, whatever
  weather they saw.
- **ERA5 minus ENS.** Over 2020-10-15 to 2024-06-30, the national ERA5 2 m temperature is 0.35 °C
  above the ENS mean, the dew point 0.37 °C above, and the 925 hPa temperature 0.25 °C above. The
  step-0 standardiser carries ERA5 statistics into the ENS step by design.
- **Rows per fold.** Step 0 trains on 0.92 to 1.12 million rows per fold (13 series × the hours
  from 2015-01-15 to the step-0 cut-off), against 0.36 to 0.56 million for the ENS step. ERA5 and
  CAMS cover the same 13 series × 104,592 hours in the table that step 0 read, which matches
  experiment 789's validation. The lockdown days that every arm drops are 101 days in 2020 and 30
  days in 2021 (3,144 hours). Hours dropped for a null or filled target are not tabulated.
- **No look-ahead.** Each chain's `summary.json` records the latest weather time and the latest
  demand time that step 0 used. In the 2025-07 fold the cut-off is 2025-04-01, and P's latest
  weather time and latest demand time are both 2025-03-30 21:00. The placebo's latest weather
  time is 2024-12-29 22:00, because its weather comes from a donor year. The report asserts that
  both times are before the cut-off for every chain of P, and the audit found none that is not.
- **Control check.** The check re-fitted K1 for one fold (2025-07, 3 seeds) under the new code. Its
  3-seed mean MAE was 887.8 MW against 865.1 MW stored, a difference of +22.7 MW against a limit of
  25 MW, so the K1 arm uses experiment 779's stored chains. All three new seeds (886 to 889 MW)
  lay above all three stored seeds (854 to 871 MW). The audit found the stored K1, the refit, and L
  to have identical losses after the first epoch and to part within 4 to 6 epochs, and L minus K1 is
  -11.0 MW on the audit's rebuild, so it read the offset as run-to-run noise on the GPU. K1 and L
  therefore differ by code version as well as by recipe, and C4 is read with that caveat.
- **GPU hours.** The time log holds 219 jobs, all on the GPU, for 3.86 GPU-process-hours, plus 0.03
  hours of smoke tests added by hand (3.89 in all). Every job exited with code 0.

## Data bugs and departures

**Input bugs found, how each was found, and how each was corrected:**

- **The first ERA5 table doubled 2015.** Stale pilot chunks of experiment 789 gave 15.76 million
  rows instead of 1.36 million. The row-count check against 13 series × the expected hours found
  it. The build refuses duplicate keys, and the table used here has 1,359,696 rows (13 series ×
  104,592 hours).
- **ERA5 instantaneous values were half an hour early.** The first Opus code review found that an
  ENS hourly row labelled `t` is centred on `t + 30 min`. The mean absolute difference from the ENS
  value fell from 0.685 K (the stamp alone) to 0.581 K (the mean of the stamps at `t` and `t + 1
  h`).
  The code takes that mean (`ColumnSource.mean_of_bounding_stamps`). ERA5 accumulations
  (long-wave radiation and precipitation) and the CAMS hourly mean keep the label of stamp minus one
  hour, which gave the lowest difference from the ENS value for long-wave (4.70 W/m²) and CAMS
  short-wave (14.7 W/m²) radiation.
- **CAMS hourly means were grouped 15 minutes off (experiment 789).** The hourly value is the mean
  of the four 15-minute values stamped `t - 45 min` to `t`, in W/m². Experiment 789's own
  checks found the error, and a test checks the arithmetic.
- **ENTSO-E stamps are one hour late in two windows.** From 21 July to 31 October 2023 and from
  1 February to 30 March 2024 (31 March is set to null), the actual load is stamped one hour late.
  Experiment 778 found it from the hourly changes of the load, and confirmed it by reading 778's
  code at gate 1. Experiment 778 shifts the values one hour earlier, and step 0 reads the corrected
  table.

**Departures from the plan and disclosures:**

- **Commit order.** The code's first commit (`ddbc82aae`) came before the commit that added the
  planned `result.md` (`97d4ceef6`). The hypothesis, prediction, and decision rule are in the plan
  brief (`france_pretraining_era5_cams_brief_2026-12-13.md`), which three Opus plan reviews passed
  before any fit.
- **ISO year 2015 never donates weather,** because step 0 starts on 2015-01-15, so 2015 is a
  partial year in every fold and receives a donor year but does not give one.
- **The last local day before each cut-off is unusable in step 0.** That day's lags need weather
  from the day after it.
- **The history warm-up is 14 days in step 0 and 16 days in the ENS steps.**
- **Imported code is not hash-protected.** The review markers hash the 798 folder's own
  scripts only. The gate first hashed every imported file as well, so the control check refused to
  start, and the gate was narrowed to match experiment 779's. The imported files matched `main` at
  commit `133d31f79`. The `CODE_DIR` docstring in `e00798_gate.py` still says the markers hash "the
  imported ones", and is stale. Editing it would void the markers.
- **The report script was added after the markers.** `e00798_report.py` holds no fit or scoring
  code.
- **A test gap found by the independent review.** No test would have failed if the placebo had read
  the demand date's weather instead of the donor date's. A test asserts the donor date, and
  mutating the code makes it fail.
- **Narrow P was not run.** The plan named a P whose encoder reads only 2 m temperature and dew
  point, as the station control of experiment 779 did, as a follow-up (about 72 chains, 2.5
  GPU-process-hours). It is wanted here because the placebo was worse than K1.

## What the next experiment should answer

**The placebo's score needs explaining before the gain is credited to the weather link.** Two
explanations are untested. The placebo's weather encoder learned little in step 0 (its best
held-out loss was -0.26 against P's -0.83) and then stayed frozen, which may have left the network
worse placed than no step 0. Alternatively, the placebo's ENS step, which stopped at the epoch cap
in every chain with its encoders frozen, may be under-trained.

**Two experiments would separate these explanations.** The first is the narrow-encoder P that the
plan named as a follow-up, with a step 0 allowed up to 120 epochs, because P's step 0 stopped at
the epoch cap in every chain. The second is an arm that runs the frozen-encoder recipe without
step 0.

## Method

### Architecture

- **Network.** K1 is experiment 779's neural network for French demand. It has a weather encoder
  over 9 weather means and 11 temperature-history columns, a date-time encoder over 22 calendar
  columns, a lag encoder shared by the previous day's and previous week's demand (83 inputs, 64
  hidden units, 32 outputs), a mixer over 8 weather spreads and the lead, an 8-wide series
  embedding, and one monthly offset knot per month from October 2020 (58 in the 2025-07 fold) that
  corrects slow drift. The encoders have 64 hidden units, and dropout is 0.1. The output is a
  mixture of three Gaussian components, from which the 11 quantiles are read, for France and 12
  French regions.
- **P and the placebo.** Step 0 trains the encoders and the embedding alone, with no mixer, because
  ERA5 has no spread and no lead. The ENS step and the fine-tune then freeze the weather and
  date-time encoders and train a new mixer, the lag encoder, and the series embedding. K1 and L
  train every weight in every step. The monthly knots freeze after the ENS step in every arm.
- **Weather columns.** The 9 means are 2 m temperature, dew point, wind u and v, precipitation
  (ERA5 `tp`), long-wave radiation (ERA5 `strd`), the 925 hPa temperature, the difference between
  the 925 hPa and 2 m temperatures, and short-wave radiation from CAMS `ghi` in place of ERA5
  `ssrd`, because [experiment 794](../00794-surface-irradiance-drift-of-ens-and-cams/result.md)
  found the ENS and CAMS irradiance drifting against ground stations.
- **No look-ahead.** Step 0's rows end before the cut-off, which is the fold's first day minus 3
  calendar months, because production would have had final ERA5 only up to then. The ENS step and
  the fine-tune keep experiment 779's 3-day and 7-day embargoes.

### Training regime

- **Step 0 data.** Experiment 789 (the ERA5 and CAMS download for pre-training) built the
  population-weighted ERA5 and 15-minute CAMS tables for France and 12 regions from 2015-01-01.
  The target is ENTSO-E's actual load for France and, for the regions, RTE éCO2mix rescaled by
  experiment 778's monthly regional ratio. Each fold's step 0 trains on 0.92 to 1.12 million rows.
- **Hour labels.** An instantaneous ERA5 variable is the mean of its stamps at `t` and `t + 1 h`.
  An ERA5 accumulation (long-wave radiation, precipitation) is the value stamped `t + 1 h`, which
  covers the hour from `t` to `t + 1 h`. The CAMS hourly value is the mean of the four 15-minute
  W/m² values stamped from `t + 15 min` to `t + 1 h`.
- **Loss and optimiser.** The weighted negative log-likelihood of the mixture plus the knot
  penalty, with AdamW (weight decay 1e-3) and batches of 16,384 rows, as in experiment 779.
- **Step 0 and later steps.** Step 0 uses a learning rate of 5e-4, up to 60 epochs, patience 8.
  P's ENS step uses 5e-4 for the new mixer and 2e-4 for the rest, up to 60 epochs, patience 8. P's
  fine-tune uses 2e-4, up to 60 epochs, patience 8, a 90-day half-life, a 7-day embargo, and a
  730-day window. K1's ENS step uses 5e-4, up to 60 epochs, patience 6 (up to 120 for L), and its
  fine-tune up to 40 epochs, patience 6, at 2e-4.
- **Placebo.** Per fold, a derangement of the full ISO years before the cut-off gives each demand
  day the weather of the same ISO week and weekday of another year, and the history columns come
  from the donor year's own weather path. The permutation is fixed per fold, shared by the 3 seeds,
  and stored in each chain's `summary.json`.
- **Folds and seeds.** 24 monthly folds (July 2024 to June 2026), seeds 0, 1, and 2, the 08:00 UTC
  origin. L, P, and the placebo make 216 chains (3 arms × 24 months × 3 seeds), with the 36 screen
  chains among them, and K1's 72 chains are experiment 779's. The control check re-fitted 3
  further K1 chains.
- **Compute.** Torch 2.15.0, one GPU, at most two processes at once, 3.86 GPU-process-hours.

### Measurement

- **Rows and truth.** 17,514 hourly rows per arm and seed over the 24 test months, scored against
  ENTSO-E's actual load for France, with the lockdown days and the filled hours dropped as in
  experiment 779.
- **Metrics.** MAE of the median forecast, mean error (measured minus forecast), CRPS from 11
  quantiles, and coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles.
- **Intervals.** 20,000 resamples of whole calendar months at the 98.75% level (a Bonferroni
  correction across four contrasts) through `studies.bootstrap.bootstrap_difference_at_level`, with
  a t interval over the 24 monthly differences beside it. The verdict uses the wider at each end.
- **Verdict rule.** Outcome 1, "supported", needs C1's upper bound below zero, C1's estimate at or
  below -17 MW, C2's and C3's upper bounds below zero, and the lower bound of placebo minus K1 at or
  below zero. Outcome 2 needs the first three of those conditions with C2's upper bound below zero,
  and either C3's upper bound at or above zero or the lower bound of placebo minus K1 above zero.
  Outcomes 3 to 6 are "no gain beyond extra training of the threshold's size", "small gain", "not
  supported", and "inconclusive". The threshold is 17 MW, 2% of K1's MAE.
- **Screen.** Four months (2025-07, 2025-10, 2026-01, 2026-04) ran first. P's MAE over them was
  760.8 MW against K1's 879.1 MW (interim, -118.3 MW), far from the plan's futility limit (P worse
  by more than 50 MW).

## Sources and licences

- **ERA5.** [Hersbach et al. (2020)](https://doi.org/10.1002/qj.3803); hourly data on
  [single levels](https://doi.org/10.24381/cds.adbb2d47) and
  [pressure levels](https://doi.org/10.24381/cds.bd0915c6) from the Copernicus Climate Change
  Service, under the
  [Licence to Use Copernicus Products](https://cds.climate.copernicus.eu/licences/licence-to-use-copernicus-products).
- **CAMS solar radiation time series.** The
  [Copernicus Atmosphere Monitoring Service dataset](https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries)
  at 15-minute steps, under the same Licence to Use Copernicus Products.
- **ENS forecasts.** The European Centre for Medium-Range Weather Forecasts' ensemble forecasts,
  stored by
  [experiment 778](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md), with
  the licence that page records.
- **Demand.** Actual total load for France from the
  [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) (data owner RTE), kept in the
  private data store, and the regional series from RTE's
  [éCO2mix](https://www.rte-france.com/en/eco2mix), under the
  [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).

## Files

- `ml-experiments/00798-france-era5-cams-pretraining-of-k1/e00798_settings.py`: the arms, the
  steps, the layouts, and the jobs.
- `ml-experiments/00798-france-era5-cams-pretraining-of-k1/e00798_world.py`: reads the ERA5 and CAMS
  tables, builds step 0's rows, the placebo's donor weather, and the column map.
- `ml-experiments/00798-france-era5-cams-pretraining-of-k1/e00798_chain.py`: runs one chain (step 0,
  ENS step, fine-tune) and writes the model, the loss history, and `summary.json`.
- `ml-experiments/00798-france-era5-cams-pretraining-of-k1/e00798_gate.py` and `e00798_launch.py`:
  the review markers and the launcher.
- `ml-experiments/00798-france-era5-cams-pretraining-of-k1/e00798_score.py`: scores the control
  check, the screen, and the final 24 months.
- `ml-experiments/00798-france-era5-cams-pretraining-of-k1/e00798_report.py`: prints the numbers
  this page quotes and draws the figures.
- `ml-experiments/00798-france-era5-cams-pretraining-of-k1/e00798_paths.py`,
  `test_e00798_world.py`, and `test_e00798_launch_and_score.py`: the import path and the tests.
- `data/ml-experiments/00798-france-era5-cams-pretraining-of-k1/chains/`: the chains (written,
  private).
- `data/ml-experiments/00798-france-era5-cams-pretraining-of-k1/scores/`: `final.json` and
  `verdict.json`; `metrics.parquet` (per arm: hours, seeds, MAE, mean error, CRPS, pinball loss,
  and coverage); `monthly_mae.parquet` (per arm, month, and seed: MAE and mean error); and the
  other score tables (written, private). The `gates/gates_resolved.md` file beside them records
  the four gates.
- `data/ml-experiments/00789-france-era5-cams-for-pretraining/`: the ERA5 and CAMS tables that
  step 0 read (read).
- Experiment 778's stored tables (read): the ENS forecast table and `national_hourly`, the hourly
  ENTSO-E actual load for France, described in
  [its write-up](../00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md).
- `data/ml-experiments/00779-national-demand-france-part-2-k1-network/chains/`: K1's chains (read).
