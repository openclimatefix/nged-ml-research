---
id: "00791"
slug: solar-network-trained-on-cams-and-era5-autumn-bias
title: >-
  Does a solar neural network trained on estimates of past weather (CAMS irradiance and ERA5), with
  no ensemble forecast in training, show the same autumn under-forecast as the ENS-trained network?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: finished
kind: other
date: 2026-12-12
size: >-
  Anything else, full tier. (1) Stores private Parquet input tables (analysis weather at the six
  metered solar farms), quantile tables per refit and seed, fitted network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the
  hypothesis; the plan fits two sets of networks (trained on analysis weather, and trained on ENS
  weather with the same reduced inputs) and scores the analysis-trained set on two input sources,
  because that separates "the weather inputs" from "the network and the farms". (3) Spans code
  from experiments 666, 742, 745, 782, and 788, whose fit loop, input tables, and scoring
  functions this folder imports; the callers are listed in those experiments' Files sections. (4)
  Touches no serving path, no degradation rule, and no production package. (5) Changes no
  contract. Reviews: a fresh Opus review of this plan, then the full tier (markers `code_review`,
  `smoke_review`, and `fixed_code_review`, each by a fresh Opus agent), an Opus review of the
  write-up against the printed report, and a Sonnet prose review.
hypothesis: >-
  The autumn under-forecast of the solar network's median is caused by the ENS weather inputs.
  A network trained on CAMS irradiance and ERA5 weather, and fed the same estimates of past
  weather at forecast time, has a second-autumn error at least half the size of the error of the same
  network trained and fed on ENS weather (arm E0), at the six metered solar farms. If the autumn
  error stays, the cause lies in the farms' observed power, the cleaning rule, the stored capacity,
  or the network, and not in the ENS inputs.
prediction: >-
  Written before any fit of this experiment. The reference R is experiment 788's monthly-refit
  forecast (experiment 782's family N0, 20 seeds, age 0), whose pooled mean error of the median in
  points of capacity was -3.37 and -2.13 in September and October of the first autumn and -7.02 and
  -9.96 in the second (means -2.75 and -8.49). (1) Arm E0 (the 10-input network trained and fed on
  ENS weather) has a second-autumn mean error within 1.5 points of R's. (2) Arm A1 (analysis-
  trained, analysis-fed) has a second-autumn mean error between -6 and -2 points, so it removes
  30% to 75% of E0's error, and a first-autumn mean error between -3 and +1. (3) Arm A2 (analysis-
  trained, ENS-fed) is descriptive; it is predicted to lie between A1 and E0. (4) Predicted verdict:
  `partly supported` (the ENS inputs explain about half of the autumn error).
decision_rule: >-
  Written before any fit. Rows: the daylight half-hours (sun at least 5 degrees above the horizon
  at the half-hour's midpoint) of the six metered solar farms on the 00 UTC runs, at every lead
  from 12 to 347.5 hours, origin months 2025-09 to 2026-10, the rows of experiment 788 cut to valid
  times up to 2026-10-31 23:00 (the end of the stored CAMS and ERA5 data; the cut applies to every
  arm). Error: 100 times (q50 minus observed power) over the farm's stored effective capacity,
  positive when the median is too high, pooled by origin month, E(y, m), from the seed-averaged q50
  (arms A1, A2, and E0: seeds 300 to 309; R: its 20 stored seeds 300 to 319). The deciding
  quantity is M(arm, y), the mean of E(y, September) and E(y, October) for autumn y in {2025,
  2026}. Two deciding intervals, so each is two-sided at 97.5%: M(A1, 2026) minus M(E0, 2026), and
  the step [M(A1, 2026) - M(A1, 2025)] minus [M(E0, 2026) - M(E0, 2025)]. Both arms share the
  network and the 11 input columns and differ only in the weather source of training and scoring.
  Intervals come from 20,000 resamples of 7-day blocks of origins within each origin month, with
  the same draws for every arm. Verdict, first match: (a) a control fails (R recomputed from the
  stored fits on the cut rows reproduces experiment 788's printed monthly errors within 0.05
  points in every month except 2026-10, where the cut allows 0.3; the look-ahead assertions; the
  known-answer check of the weather join; or fewer than 3 non-empty blocks in an origin month):
  `inconclusive`; (b) M(A1, 2026) is closer to zero than M(E0, 2026) by at least half of
  |M(E0, 2026)|, with the first interval excluding zero in that direction, and the step interval
  excludes zero in the same direction: `supported` (the ENS weather is the cause, because the same
  network is fed analysis weather); (c) the first interval excludes zero in that direction but the
  half-size margin or the step condition fails: `partly supported`; (d) the first interval
  includes zero or lies in the opposite direction: `refuted` (the cause is not the ENS weather).
  Arm A1 uses weather valid after the forecast origin by construction (an analysis-fed hindcast),
  so its scores answer the bias question only and are never forecast skill. Arm A2 is out of
  distribution (a network trained on sharp hourly analysis weather, fed smooth ensemble means) and
  decides nothing. R against E0 is a control that tells how much the dropped columns changed the
  error. A no-GPU step before any fit prints the physics-lite power computed on CAMS and ERA5
  weather against the observed power by month and autumn year, which shows whether observed output
  fell relative to irradiance in the second autumn (a farm cause). No threshold or month changes
  after the first score; a change after it is post hoc and labelled so. The smallest gain worth
  porting is not applicable: the experiment changes nothing in production.
benchmark: >-
  Experiment 788's stored errors of reference R (experiment 782's family N0 at refit age 0,
  seeds 300 to 319), and a month-by-half-hour climatology scored on the same rows.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Pooled mean error of the median, E(y, m), in points of stored effective capacity, by origin month
  and year, from 7-day block resamples of origins; the normalised MAE of the median; the daylight
  CRPS as a descriptive check only.
verdict: supported
best_arm: >-
  A1 (analysis-trained, analysis-fed): second-autumn mean error -1.83 points of capacity, against
  -8.40 for the ENS-trained network on the same inputs (E0).
headline: >-
  A solar neural network trained and fed on estimates of past weather under-forecasts the second
  autumn by 1.8 points of capacity, against 8.4 for the same network trained and fed on ensemble
  weather forecasts (difference 6.6 points, 97.5% interval 3.4 to 9.2).
lessons: >-
  At the six metered solar farms, most of the second-autumn under-forecast comes from the ensemble
  weather forecasts (ENS, from the European Centre for Medium-Range Weather Forecasts) that the
  neural network learns from and reads. A farm-side drop of about 3.8 points relative to
  irradiance also appears in the second autumn, and arm A1 (trained and fed on CAMS and ERA5
  estimates of past weather) still under-forecasts by 1.83 points. Arm A2 (A1's networks fed ENS
  inputs, descriptive) lost most of the bias in the second autumn (-1.65, interval -3.39 to
  +0.26) but over-forecast by 2.31 points in the first. Training on analysis weather and
  forecasting with ENS is therefore a recipe to test, not a result.
take_home_message: >-
  At the six metered solar farms, most of the solar forecast's second-autumn under-forecast comes
  from the ensemble weather forecast that the neural network is trained on and reads. The same
  neural network, trained and fed on estimates of past weather, under-forecasts by 1.8 points of
  capacity instead of 8.4. On the mean forecast the gap is 4.0 points, not 6.6, and the test of the
  year-on-year step is marginal. The farms' output also fell relative to irradiance by about 3.8
  points, so a smaller farm-side cause remains. Training on past-weather estimates and forecasting
  with the ensemble is a recipe worth testing.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Test a network trained on CAMS and ERA5 estimates of past weather and fed the ENS forecast at
    forecast time, with the same 11 inputs, as a production candidate for the solar farms (A2, which
    over-forecasts by 2.3 points in the first autumn and is descriptive).
  - >-
    Do not read the analysis-fed arm A1 as forecast skill: it reads weather valid after the origin,
    so use it only to separate weather-input causes from farm causes (arm A1 against E0).
  - >-
    Keep the pre-fit check of the physics-lite power on analysis weather in any autumn-bias
    experiment, because it shows the raw bias without a fitted network (checks, physics-lite figure).
  - >-
    When the remaining 1.8 points of autumn error matter, test a farm-side cause (capacity, panel
    degradation, soiling) against analysis weather, not against ENS weather (A1 step of -2.38).
---

## A solar network trained on estimates of past weather has a much smaller autumn under-forecast

**Training the solar neural network on estimates of past weather cut its second-autumn
under-forecast from 8.4 to 1.8 percentage points of capacity.** We asked why the neural network that
forecasts the power of six metered solar farms is too low in September and October. Its median
forecast was too low by about 3 percentage points of the farms' capacity in the first autumn of the
test period and by about 8 in the second. We trained the same neural network again on estimates of
past weather (CAMS irradiance and ERA5 weather, called analysis weather below) instead of on
ensemble weather forecasts, and gave it those estimates at forecast time too. In the second autumn
the under-forecast fell from 8.4 to 1.8 percentage points. At these six farms, in these two
autumns, the ensemble weather forecast is therefore the main cause. A smaller cause at the farms
may remain, because the farms' output also fell relative to the sunlight (irradiance) between the
two autumns.

## Verdict: supported

**The pre-registered rule gives `supported`, and every control passed.** The rule asked for the
analysis-trained network to remove at least half of the ENS-trained network's second-autumn error,
with both deciding intervals excluding zero. Error is 100 times (median forecast minus observed
power) over the farm's stored effective capacity, so a negative value means the median was too low.

- **Arms.** ENS means the ensemble forecast from the European Centre for Medium-Range Weather
  Forecasts. CAMS is the Copernicus Atmosphere Monitoring Service's estimate of irradiance, and
  ERA5 is the European Centre's reanalysis, which estimates the past weather.
    - **R** is experiment 782's (a monthly refit of the solar network) reference network with 18
      inputs, trained and fed on ENS weather. It is stored and was not refitted.
    - **E0** is the same network with only the 11 inputs that CAMS and ERA5 can also supply, trained
      and fed on ENS weather.
    - **A1** is the 11-input network trained on CAMS and ERA5 weather and fed CAMS and ERA5 weather
      at forecast time. It reads weather valid after the forecast origin, so it is a hindcast that
      isolates the weather source. It is never forecast skill.
    - **A2** is A1's fitted networks fed E0's ENS inputs. It is out of distribution (sharp analysis
      weather in training, smooth ensemble means at scoring) and is descriptive only.
- **Metric.** M(arm, year) is the mean error in September and October of the first autumn (year 1)
  or the second autumn (year 2), pooled over the six farms and over every lead from 12 to 347.5
  hours, in points of capacity. Intervals resample 7-day blocks of origins within each month, with
  the same draws for every arm.

| Arm | Year 1 autumn, M (95% interval) | Year 2 autumn, M (95% interval) |
|---|---|---|
| R (782's network, ENS) | -2.75 (-3.96 to -1.80) | -8.49 (-10.80 to -5.85) |
| E0 (ENS, 11 inputs) | -2.39 (-3.28 to -1.69) | -8.40 (-10.90 to -5.44) |
| A1 (analysis, hindcast) | +0.56 (-0.02 to 1.16) | -1.83 (-2.21 to -1.55) |
| A2 (A1 networks, ENS-fed, descriptive) | +2.31 (0.68 to 4.22) | -1.65 (-3.39 to 0.26) |

- **C1: A1 minus E0 in year 2 is +6.57 points (97.5% interval 3.36 to 9.22).** The analysis-trained
  network's error is 78% smaller than E0's. The rule required at least half of E0's 8.40 points,
  which is 4.2 points, and the gap of 6.57 points exceeds it.
- **C2: the step is smaller on analysis weather.** The step is year 2 minus year 1. The step of A1
  is -2.38 and the step of E0 is -6.01, so C2 is +3.63 points (97.5% interval 0.16 to 6.47).
- **Control: E0 minus R in year 2 is +0.09 points (-0.30 to 0.50).** Dropping the seven ENS-only
  inputs changed the year-2 error by less than the interval's width, so the two arms are
  comparable.
- **A2 minus E0 in year 2 is +6.75 points (5.37 to 8.18), descriptive.** Both arms are scored on
  ENS inputs and differ only in the weather used for training, so the contrast isolates the
  training weather. A2 is out of distribution, so the reading is descriptive. A network trained on
  analysis weather loses most of the bias in year 2 even when fed ENS inputs. In year 1 the same
  networks over-forecast by 2.31 points (interval 0.68 to 4.22).
- **Caveat.** The 1.8-point remainder on analysis weather (CAMS and ERA5 only) is not explained,
  so a farm-side drift of about 2 points is not excluded. A1's year 1 mean error is +0.56, so the
  remainder is new in year 2.

## Figures

![Mean error of the median by origin month, for each arm. Months are labelled year 1 and year 2.](error-by-month.svg)

![Mean error in the two autumns, for each arm, with 95% intervals.](autumn-error.svg)

![Error of the physics-lite power on analysis weather by month, before any network is fitted.](physics-lite-on-analysis-weather.svg)

## Checks

- **The physics-lite power under-forecasts the observed power more in the second autumn than in
  the first.** The physics-lite power is a closed-form photovoltaic power equation computed from
  CAMS and ERA5, with no fitted neural network. Its error in September and October was -4.1 and
  -4.7 points in year 0 (the autumn before the test period), -6.0 and -4.9 in year 1 (first
  autumn), and -7.5 and -10.9 in year 2 (second autumn). The autumn mean falls from -5.4 to -9.2
  points, so the farms' observed output fell about 3.8 points relative to irradiance. This check
  scores every valid time, whereas the neural-network scores group rows by origin month and lead,
  so the physics-lite error and A1's -1.83 are not a contrast.
- **The verdict rests on a thin step margin.** The audit's own bootstrap gives C2 as 0.12 to 6.52.
  A small-sample correction for the four blocks per month (days 1 to 7, 8 to 14, 15 to 21, and 22 to
  month end, inherited from experiment 788) widens C2 to -0.42 to 6.96, which would give `partly
  supported`. C1 survives the same correction (2.87 to 9.66). The `supported` verdict is as
  registered, and the safer reading is that A1's error is clearly smaller (C1) while the step
  difference is uncertain.
- **Mean forecast instead of median.** C1 on the mean forecast is +3.96, not +6.57. In year 2, E0's
  median sits 1.7 points below its own mean, so about 2.6 of the 6.6 points come from the shape of
  the forecast distribution and not its centre. The pooled median-minus-mean figures below hide
  this, because they pool all months.
- **Median minus mean, pooled.** The seed-averaged median minus the seed-averaged mean forecast is
  0.23 points for E0, 1.16 for A1, and 0.36 for A2. A1's gap is larger, and the mean error of A1 is
  more negative than its median error by that amount. The deciding contrast uses the median, as
  registered.
- **Quantile scores were not computed.** The deciding contrast is on the error of the median
  forecast, and no contrast on the continuous ranked probability score (CRPS) or the pinball loss
  exists to disagree with it.
- **Leave-one-farm-out.** Dropping any one of the six farms leaves C1 between +6.25 and +6.85
  points. No farm flips the sign.
- **Look-ahead.** E0 and A2 read arm PM's stored files directly. The assertions (leads 12 to 347.5
  hours, 00 UTC runs only, analysis inputs identical across the runs that contain a half-hour, no
  valid time after 2026-10-31 23:00 UTC) passed on 447,752 rows of two farms with origins to
  2025-12. A1 is labelled a hindcast throughout.
- **Loader and known answers.** The scorer reproduces 782's stored quantiles to a maximum
  difference of 1.3e-5 points. At one farm, the two half-hours of each of 7,186 sunny hours average
  to the CAMS hourly irradiance (a share of 1.0). No hand-computed CAMS value was checked.
- **Audit triggers.** An Opus audit re-derived every printed number from the stored tables and
  confirmed the leakage claims; its report is in the private briefs folder. Trigger 2 (a result
  contradicts its prediction) fired. We predicted `partly
  supported`, with A1 between -6 and -2 points in year 2 and removing 30% to 75% of E0's error, and
  A2 between A1 and E0. The result is `supported`, A1 is -1.83 (just outside the range) and
  removes 78%, and A2 lies between A1 and E0 in neither autumn. The A2 contrast above and the
  physics-lite check are the explanations tested. Triggers 1, 3, 4, 5, 6, and 7 did not fire:
  the controls passed, no quantile contrast exists, the leave-one-farm-out range holds, and the
  nested arm R matches E0.

## Data bugs found and how they were corrected

- **Pressure units.** Open-Meteo gives hPa and the ensemble gives Pa. A units check found the ratio
  0.9996 after multiplying by 100.
- **Precipitation units.** Open-Meteo gives mm per hour and the ensemble gives kg m-2 s-1. The
  ratio is 0.96 after dividing by 3,600.
- **Night-time irradiance.** 2,498 rows (counted during the input build; no stored file holds the
  count) had irradiance where the hour's mean cosine of the zenith was under 0.02. The build sets
  those to zero.
- **Missing CAMS hour.** CAMS has no 2026-11-01 00:00 hour, so scoring stops at valid time
  2026-10-31 23:00 UTC.
- **CAMS is hourly.** No 15-minute CAMS exists for the six farms, so the plan used the hourly
  product.
- **ERA5 variables.** The stored ERA5 files end on 2026-07-31, so dew point, pressure,
  precipitation, and wind came from Open-Meteo's ERA5 archive for the 20 public grid cells.
  Hours after 2026-07 may be preliminary (ERA5T). The comparison of A1 with and without those hours
  is not computed.

## What was not done

- The dawn and dusk rule for night-time zeros is only partly implemented.
- The look-ahead and units checks cover two farms to 2025-12 only.
- The climatology benchmark, CRPS, and the A1 run without preliminary ERA5 hours are not computed.
- The analysis tables carry no code stamp, and the A2 table is overwritten without a claim.

## What a production version would need

**Nothing in production changes, because A1 is a hindcast.** A production
candidate needs a training table of CAMS and ERA5 weather at the production solar farms' half-hours
(the build is `e00791_inputs.py`), the 11-column design, and the same capacity rule as experiment
777's. A possible next experiment is to fit "train on analysis weather, forecast with ENS" with 15-minute
CAMS and score it as skill on the origin-time weather.

## Previous experiments that trained on estimates of past weather

**Earlier experiments trained on estimates of past weather and fed ENS, with a different recipe and
different rows.** They used the staged recipe (an XGBoost model per series, called stage 1a) and
scored 53 Tuesday runs with valid times from July 2025 to June 2026, so their rows cover the first
autumn but not the second. This experiment uses the mixture-density neural network of experiment
745 (the production solar recipe) and scores September and October of both autumns.

- [Experiment 1 (ERA5-trained stage 1a against ENS-trained, solar and wind)](../00001-era5-trained-stage1a-vs-ens-trained/result.md):
  trained on ERA5 and CAMS, fed ENS members, mean absolute error of the member average fell by
  0.57 points for solar (-0.83 to -0.32), supported up to day 6.
- [Experiment 12 (stage 1a inputs, CAMS and training start)](../00012-solar-wind-stage1a-inputs-cams-and-training-start/result.md):
  CAMS-trained against ERA5-trained, solar -0.140 (99.5% interval -0.277 to -0.044), just short of
  the planned -0.15, verdict inconclusive.
- [Experiment 20 (solar and wind stack with CAMS, stage 0, spread, margin)](../00020-solar-wind-stack-cams-stage0-spread-margin/result.md):
  the full stack for solar was +0.035 (-0.075 to +0.116), no detectable change.
- Experiments 3 (ERA5-trained against ENS-trained, demand), 9 (CAMS-trained, demand), 14 (stage 0
  correction, demand), and 22 (ERA5 weather at serving time, demand) cover demand, not solar farms.

None of them scored the autumn bias, so A2 here adds a neural-network test that covers the second
autumn.

## Method

- **Architecture.** The network is experiment 745's mixture-density network: two hidden layers of 64
  units, 3 Gaussian components around the physics-lite power, and 11 quantiles.
- **Architecture (inputs).** The 11 columns are irradiance, 2 m temperature, 10 m wind speed,
  relative humidity, precipitation, surface pressure, the physics-lite power, the Faiman cell
  temperature, the sun's elevation, and the sine and cosine of its azimuth. R has 18 inputs,
  which add the five ensemble spread columns, the lead time, and longwave radiation.
- **Training regime.** Fitting follows experiment 782: AdamW, the negative log-likelihood loss, 20
  epochs, a 61-day stopping window, a 1-day refit gap, and the capacity scale of experiment 666.
- **Training schedule.** The experiment has 14 monthly refits from 2025-09-01 to 2026-10-01 and 10
  seeds (300 to 309). Arms A1 and E0 together are 280 fits and took 1.8 GPU-process-hours.
- **Half-hourly CAMS.** CAMS labels the hour ending at its time. Each half-hour takes the hour's mean
  irradiance scaled by the half-hour's cosine of the zenith, capped at clear sky.
- **Measurement.** Scored rows are the daylight half-hours (sun at least 5 degrees above the horizon)
  of the six farms on 00 UTC runs, 672,845 rows, up to valid time 2026-10-31 23:00 UTC. Truth is
  the farm's observed power. Intervals are 97.5% for the two deciding contrasts and 95% elsewhere,
  with 20,000 resamples.

## Files

- `ml-experiments/00791-solar-network-trained-on-cams-and-era5-autumn-bias/e00791_common.py`: paths,
  column lists, and constants.
- `e00791_fetch_era5.py`: resumable download of the ERA5 extras for the 20 grid cells.
- `e00791_inputs.py`: builds the analysis-weather tables per farm; `e00791_validate_inputs.py` runs
  the data checks.
- `e00791_solar_fit.py`: fits arms A1 and E0 with experiment 742's loop; `e00791_phases.sh` runs the
  chain.
- `e00791_checks.py`: look-ahead, units, loader, and physics-lite checks.
- `e00791_score.py`: scoring, intervals, and the verdict; `post/e00791_charts.py` draws the figures.
- Data (never committed): `data/ml-experiments/00791-solar-network-trained-on-cams-and-era5-autumn-bias/`
  holds `inputs/`, `fits/`, `models/`, `scores/facts.json`, `checks.json`, and `time_log.csv`.
  Experiment 782's (monthly-refit solar network) stored networks and experiment 745's (the solar
  network's input files) PM tables are read, not written.
