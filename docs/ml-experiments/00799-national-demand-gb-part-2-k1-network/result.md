---
id: "00799"
slug: national-demand-gb-part-2-k1-network
title: >-
  Does the K1 demand neural network, trained on Great Britain and its 14 grid supply point groups,
  forecast the next day's national demand better than a published additive model with a Kalman
  filter?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned
date: 2026-12-13
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: about 564 training chains of a neural network
  (41 monthly folds at 3 seeds for each of 4 full-window arms, a screen of 4 months for 7 further
  arms, and 12 earlier folds), each of 2 or 3 steps, their forecasts for Great Britain and its 14
  grid supply point (GSP) groups, the pre-training tables, and the scores, all private. (2) More
  than one defensible design: yes (the origins, the weather columns, the pre-training start, the
  level-following rule), so each choice is fixed in the series plan and below. (3) Spans code whose
  callers cannot be named without searching: yes; the code adapts experiment 779's chain, world
  builder, and scorer, which import the network classes of experiments 559, 560, 574, 591, 677, and
  702. New fit code, so the full review tier.
hypothesis: >-
  The K1 architecture of experiment 702's global arm, trained from scratch with experiment 710's
  two-step recipe on ECMWF ENS forecasts, on Great Britain and its 14 GSP groups with
  population-weighted ENS weather, a British calendar, NESO's embedded-capacity columns, and demand
  lags, forecasts the next British calendar day's hourly national demand, issued at 09:00 UTC on the
  day before, with a lower mean absolute error (MAE) of its median than experiment 793's additive
  model with a Kalman filter (arm `GK`), by at least 2% of `GK`'s MAE, over the 41 development
  months January 2023 to May 2026.
prediction: >-
  Written before any fit. C1 (K1 against 0.98 times `GK`): K1's MAE 0% to 8% below `GK`'s, that is
  800 to 870 MW against `GK`'s 870 MW. C2 (K1 minus NESO's forecast, 09:00 UTC): K1's MAE 23% to
  34% above NESO's 650 MW. C3 (K1 minus the debiased NESO forecast): 22% to 33% above 656 MW. C4
  (`K1-12` minus NESO's 12:00 UTC forecast): 29% to 41% above 619 MW. C5 (`K1-P` minus K1): 0% to
  6% below. C6 (`K1-L` minus K1): 0% to 4% below. C7 (`K1-P01` minus `K1-P`): 0% to 3% below. Each
  control's prediction is in the controls table. All three NESO contrasts rest on one predicted K1
  MAE of 800 to 870 MW, so C2 is 23% to 34% above NESO's 650 MW, C3 is 22% to 33% above 656 MW,
  and C4 is 29% to 41% above NESO's 619 MW at 12:00 UTC (the series plan's 0% to 15% was written
  before experiment 793 measured the GAM's gap). The gap to NESO is the larger risk: experiment
  793 refuted its own gate, with `GK` at 1.34 times NESO's MAE.
decision_rule: >-
  Seven planned contrasts share a 99.29% interval (Bonferroni across 7), from 20,000 resamples of
  whole calendar months of target days and the seeds 0, 1, and 2, through
  `studies.bootstrap.bootstrap_difference_at_level`, with a t-test over the 41 monthly differences
  that must agree in sign at the same level. C1 is the per-row absolute error of K1 minus 0.98
  times that of `GK`. The verdict reads C1 and the plain difference of K1's MAE and `GK`'s:
  supported when C1's upper bound is below zero and the t-test agrees; small gain when C1's interval
  contains zero and the plain difference's upper bound is below zero; refuted when the plain
  difference's lower bound is above zero; inconclusive otherwise. C2 to C7 set no verdict and
  each has a decision below. The 2% threshold is set by the cost of adopting the network, not copied
  from France: K1 needs a GPU to refit each month, three steps per refit, the vintage-aware regional
  tables, and a full review tier for each change, where `GK` needs INDO, ENS, and ERA5 temperature
  and refits on a CPU in minutes. The threshold of C5, C6, and C7 is zero, because each change is
  already a step of the production recipe or costs no pipeline step.
benchmark: >-
  Experiment 793's `GK`, `G`, NESO's National Demand Forecast at each origin, the debiased NESO
  forecast, the same hour of last week, and the month-by-hour climatology, read from its stored
  scores and forecasts.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the MAPE, the MAE normalised by mean
  demand, the 11-quantile score, and the coverage and pinball loss at the 1%, 5%, 95%, and 99%
  quantiles beside it, sliced as in the series plan.
---

**This page is the plan of GB part 2 of the GB national demand series, written before any fit.** We
ask whether K1, the neural network behind our Primary substation demand
forecast, forecasts the next day's national electricity demand of Great Britain more accurately than
a published statistical model, when both read only what is known at 09:00 UTC on the day before.
The statistical model is the generalised additive model (GAM) of [Obst, de Vilmarest, and Goude
(2020)](https://arxiv.org/abs/2009.06527), which [experiment 793 (GB part 1: data, benchmarks,
GAM)](https://github.com/openclimatefix/nged-ml-research/tree/national-demand-gb-part-1)
fitted with a Kalman filter that re-weights it each day. That experiment found the GAM's MAE was 870
MW against 650 MW for the National Energy System Operator's (NESO's) own day-ahead forecast. K1
therefore needs an MAE below 853 MW to count as better than the GAM by 2%. We thank NESO and Elexon
for publishing the demand, forecast, and settlement data this experiment reads.

## Plan

### What is forecast, and what K1 reads

- **Target:** national demand (ND) as NESO measures it in real time, published by Elexon as the
  initial national demand outturn (INDO), one row per local hour. K1 also forecasts the 14 GSP
  groups, scored on Elexon's final settlement run (SF); the national series and the groups are 15
  series in one pooled network, as [experiment 702 (global against per-substation
training)](../00702-per-substation-versus-global-training-of-the-modular-demand-network/result.md)
  advises, and as experiment 779 did for France.
- **Rows, origins, and folds:** the rows, the 09:00 UTC origin (headline) and 12:00 UTC origin
  (twin), the 41 monthly folds from January 2023 to May 2026, and the training cutoffs are those of
  experiment 793, read from its tables `origins_09utc.parquet` and `origins_12utc.parquet` and its
  row-set ids. The months from June 2026 are sealed and every script refuses them without
  `--sealed`.
- **Inputs:** population-weighted ECMWF ENS weather per GSP group from experiment 793's
  `ens_hourly/` (each run read only if committed by the origin, else the previous run), the 925 hPa
  temperature, the history columns of experiment 779 (smoothed temperatures, degree-hours, daily
  minimum and maximum), a British calendar (bank holidays of England and Wales, school-holiday
  rule, clock changes, the day of year), the day and week demand lags with their age and missing
  flags, and NESO's embedded solar and wind capacity as known on each day (new in GB). Day-lag
  regional inputs are the newest settlement run published before the origin.

### Arms

- **`K1`:** experiment 710's two-step recipe (every weight from scratch on every ENS row, then a
  fine-tune on the last 730 days with a 90-day half-life and experiment 677's 7-day embargo), 15
  series, 09:00 UTC, 3 seeds, 41 folds. The first step's cap is 100 epochs, because 210 of 214
  first-step chains of experiment 779 ran all 60.
- **`K1-12`:** the same at 12:00 UTC, which reads NESO's 11:47 local issue and the fresher ENS run.
- **`K1-L`:** `K1`'s stored forecasts minus their mean error at each local hour over the 28 days
  ending 2 days before the target day. No fit. The 28-day window holds the stored forecasts of
whichever fold forecast each day, so the
  first 28 days of a fold use the previous fold's network, which is what a monthly refit would have
  available; the December 2022 fold (stage B) supplies January 2023's window. The audit of
experiment 779 traced the swing in
  K1's monthly mean error (from -719 to +901 MW) to K1's monthly offset knots, and this arm
  tests whether a level correction of that size is enough.
- **`K1-P`:** the date-time and weather encoders pre-trained on ERA5 and 15-minute CAMS irradiance
  from 1 January 2015, with NESO's settlement-based ND as the national target, then K1's ENS and
  fine-tune steps (the three-step schedule of experiment 702, with the weather and date-time
  encoders frozen in both, as in experiment 779's station control), 3 seeds, 41 folds, 09:00 UTC.
This
  is the British counterpart of experiment 798 (France: ERA5 and CAMS pre-training of K1),
  and the plan reads 798's verdict before `K1-P` starts.
- **`K1-P01`:** `K1-P` with pre-training from 1 January 2001. CAMS starts in February 2004, so
  the CAMS columns of the first 37 months are missing with an indicator column, and those rows read
  ERA5's short-wave radiation alone; from February 2004 the two arms read the same columns.
- **Both pre-trained arms** treat rows before 5 May 2018, the first settlement day in Elexon's
  regional files, as national only: the regional targets carry no loss and the regional inputs are
  marked missing.
- **`K1-S`:** pre-trained on MIDAS Open station weather, 3 seeds, the 4 screen months. It runs only
  when the MIDAS download is validated.
- **Six controls, 1 seed on the 4 screen months,** each a K1 with one input removed or added; see
  the table below.
- **Earlier folds for GB part 4:** `K1` on the 12 months of 2022, 3 seeds, so that a summation
  network could train on regional forecasts made without seeing their own month. These folds are
  never scored as a result. They run last, and only if the maintainer revisits GB part 4, whose gate
  the French summation network did not pass.

### Contrasts, thresholds, and decisions

| Contrast | Difference | Threshold | Prediction | Decision |
|---|---|---|---|---|
| C1 (verdict) | K1 minus 0.98 times `GK` | 2% | K1's MAE 0% to 8% below `GK`'s | Supported or small gain makes K1 a candidate to replace the GAM for Great Britain; otherwise the GAM stays the reference |
| C2 | K1 minus NESO's forecast, 09:00 UTC | Zero | 23% to 34% above | Headline comparison; gates nothing |
| C3 | K1 minus the debiased NESO forecast | Zero | 22% to 33% above | Headline comparison; gates nothing |
| C4 | `K1-12` minus NESO's forecast, 12:00 UTC | Zero | 29% to 41% above | Headline comparison; gates nothing |
| C5 | `K1-P` minus K1 | Zero | 0% to 6% below | Supported makes `K1-P` a finalist and the recipe of GB parts 3 and 4 |
| C6 | `K1-L` minus K1 | Zero (post hoc, from the audit of experiment 779) | 0% to 4% below | Supported makes `K1-L` a finalist and moves a Kalman filter on K1's last layer into the next plan |
| C7 | `K1-P01` minus `K1-P` | Zero | 0% to 3% below | Supported makes the 2001 start the pre-training recipe; otherwise the 2015 start stays, at half the compute |

Each contrast is also scored at the 09:30 UTC row where NESO's forecast is the benchmark, and with
the two sensitivity resamplings of the series plan (months within season, moving blocks of 3
months), neither of which changes a verdict. **The planned contrasts detect only large
differences.** Experiment 793 measured the 97.5% half-width of an unlike pair (`GK` against 1.25
times NESO) at
about ±46 MW, 5.3% of 870 MW, which scales to about ±6.5% at 99.29% and a minimum detectable effect
of about 8.5%. C1's predicted gain is below that, so inconclusive is the likely result even if K1
is better. The measured half-width of a like pair (`GK` against `G`) is ±15 MW, 1.8%, so C5 to C7,
which compare variants of K1, may resolve effects near 3%, and the write-up prints their measured
widths. The benchmarks have no seed and repeat once per seed, as the series plan states.

### Controls on the screen months

The screen months are 2025-01, 2025-04, 2025-07, and 2025-10. The controls are exploratory, outside
the Bonferroni family, and a control that moves the MAE by more than 5% triggers an audit of that
input before the write-up is drafted.

| Control | Prediction |
|---|---|
| No day-of-year columns | MAE rises by 0% to 2% |
| No 925 hPa columns | MAE rises by 0% to 2% |
| No temperature-history columns | MAE rises by 1% to 4% |
| No embedded-capacity columns | MAE rises by 0% to 3% |
| NESO's embedded forecasts added | MAE falls by 0% to 2% |
| Counterfactual live GSP lags ("not issuable today") | National MAE falls by 0% to 2%, regional MAE by 3% to 15% |

`K1-S` is read through a t interval over the 4 monthly differences of seed means against K1. A
full-window `K1-S` is proposed, not run, if the mean difference is below -2% of K1's MAE and 3 of 4
months are negative.

### Verdict mapping

The verdict is C1's, by the rule in the front matter. The take-home message states, in plain terms,
whether K1 is within reach of NESO's own forecast, which C2 and C3 read, and which of C5, C6, and
C7 improves K1. Every number printed before the final scoring is labelled interim.

### Stages, stop lines, and GPU-process-hours

**The work runs in five stages, each with its own stop line, and the whole part stops at 42
GPU-process-hours.** The estimate is 0.03 per chain for 15 series and a 100-epoch cap (experiment
779's 0.012 per chain, scaled), 0.06 for a chain pre-trained from 2015, and 0.12 for a chain
pre-trained from 2001. The first step of each stage measures one chain and compares it with the
estimate before the rest start.

| Stage | Content | Chains | Estimate | Stop line | Starts when |
|---|---|---|---|---|---|
| A, screen | `K1` and `K1-12` on the 4 screen months; the six controls; `K1-S` if MIDAS is ready | 24 + 24 + 12 | 2.2 | 3 | Plan reviewed, code reviewed, smoke test passed |
| B, full window, ENS only | `K1` and `K1-12` on the other 37 months, and `K1` on December 2022 | 225 | 6.8 | 9 | Stage A passes its futility gate |
| C, level following | `K1-L` from stage B's forecasts | 0 | 0 | 0 | Stage B finishes |
| D1, pre-training from 2015 | `K1-P`, 41 folds | 123 | 7.4 | 10 | Experiment 789's GB tables validated; verdict of 798 read |
| D2, pre-training from 2001 | `K1-P01`, 41 folds | 123 | 14.8 | 20 | D1 finishes; the 2001 ERA5 and NESO capacity tables validated |
| E, earlier folds | `K1` on the other 11 months of 2022 | 33 | 1.0 | 2 | Last; only if GB part 4 is revisited |

The estimates sum to 32.2 GPU-process-hours, and the stage stop lines sum to 44, so the part's
stop line of 42 wins and ends stage E early. **The futility gate of stage A** advances unless
`K1`'s mean MAE over the 4 months exceeds `GK`'s mean MAE over the same months (986 MW, against
NESO's
676 MW, read from experiment 793's stored forecasts), or more than 5% of chains fail. The gate stops
a part whose network is far off
before it spends the full-window budget. `K1-P` and `K1-P01` need Great Britain's ERA5 (from 2001)
and 15-minute CAMS (from 2004), which experiment 789's session is downloading; the plan resolves the
stage ordering as follows: stages A to C need experiment 793's data, and its raw
`inputs/neso_embedded` files for the wind
capacity and NESO's embedded forecasts (a build step in this experiment, each with a look-ahead
test), and run now, and D1 and
D2 start only when the manager confirms the data are validated. The chains of one stage run at most
2 at a time while experiment 798 runs, on cores the manager assigns, each in a `systemd-run
--user` unit with `MemoryMax`, single-threaded BLAS, `.venv/bin/python`, and `taskset` for pinning.
Peak memory is under 8 GB per fit, and the scorer streams one fold at a time.

### Look-ahead rules, each asserted row by row by a test

- **INDO and NESO's forecasts:** each lag's and each issue's publish time is at or before the
  origin; each embedded forecast's `Forecast_Datetime`, converted from London time to UTC, likewise.
- **ENS:** each run read was committed by the origin, else the previous run is read, using
  experiment 793's commit-time table and its 9-hour assumption for older runs.
- **Regional inputs and targets:** inputs from a settlement run published before the origin;
  training targets from a run published before the fold's training cutoff.
- **ERA5 and CAMS pre-training rows:** valid at least 7 days before the fold's first day.
- **Declared exceptions:** the fixed PV_Live group shares of 1 January 2020 are time-invariant, and
  NESO's capacity as stated today read for rows before its forecast archive begins is used in
  pre-training rows only.

### Standing practices

The experiment follows the `ml-experiment` skill's standing practices, with the five departures of
the series plan (draft PR 526).
It saves every fitted network and its loss history, writes a per-phase time log with each job's
device, and plots training and validation loss against epoch for one fold and seed per arm. It
sends the manager a "fits starting" line before each stage. Peak scoring memory is estimated at 2 GB
(one fold, 11 quantiles, 3 seeds, 15 series, 744 hours), and the write-up records the measured
peak. Every phase refuses to start without its review marker (`code_review`, `fixed_code_review`,
`smoke_review`).

**The series follows experiment 779's code, copied into this experiment's folder where it needs
an edit.** Experiments 778 and 779 stay unedited and are named in the Files section; a test asserts
that every attribute imported from them exists. GB-specific code is a `CountrySettings` and adapters
for experiment 793's tables, the 100-epoch first step, the capacity columns, the level-following
arm, regional masking in pre-training rows, and the vintage-aware regional lags.

**Prior advice.** The plan follows experiment 702 (one network across series), experiment 710 (the
90-day recency weight), experiment 778 (compare with the operator's debiased forecast), experiment
779 (give K1 a way to follow the level; raise the first step's cap). It departs from experiment
751's
advice to test a longer ENS history, because we know of no shorter ENS history for Great Britain
that would make a fair test.

### Reviews

- A fresh Opus agent reviews this plan before any code runs, and the manager runs the Opus code
  review, the fixed-code review, and the smoke-test review, recording the markers.
- A real-environment smoke test runs one epoch of every arm on the GPU and the real files, with
  outputs in a scratch folder, before stage A.
- After the results: a review of the write-up against the printed report, an audit if a trigger of
  the skill fires, and a prose review.

### The write-up lists

Every input bug found, how it was detected, and how it was corrected; every data source with its
licence; the monthly differences of each planned contrast; examples of a winter week and a summer
week of K1 against INDO and NESO's forecast, with smoothly interpolated weather and no flat holds;
and the median-minus-mean and mean-error checks of the skill.

## Files

- `ml-experiments/00799-national-demand-gb-part-2-k1-network/` (planned): the settings, world
  builder, chain, launcher, scorer, and report scripts, each named `e00799_*.py`, copied from
  [experiment 779](../00779-national-demand-france-part-2-k1-network/result.md) and adapted to
  experiment 793's tables.
- `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/` (read): `tables/`
  (`ens_hourly/`, `origins_<origin>.parquet`, `national_hourly.parquet`, `regional_hourly.parquet`,
  the NDF tables), `benchmarks/`, and `scores/` from [experiment
793](https://github.com/openclimatefix/nged-ml-research/tree/national-demand-gb-part-1).
- `data/ml-experiments/00799-national-demand-gb-part-2-k1-network/` (written): chains with
  models, loss histories, and predictions, and the scores.
