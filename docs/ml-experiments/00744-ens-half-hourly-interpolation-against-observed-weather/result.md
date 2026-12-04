---
id: "00744"
slug: ens-half-hourly-interpolation-against-observed-weather
title: >-
  Which way of turning each ECMWF ENS weather variable from its native 3-hourly or 6-hourly steps
  into half-hours is most like real weather, judged against observed weather alone?
theme: weather-products-and-blending
also_relevant_to:
  - production-reference-and-best-guess
  - generator-forecasting
  - demand-inputs
status: planned
kind: other
date: 2026-12-04
size: >-
  Anything else. (1) Stores private Parquet tables of per-day and per-run error sums, a sample of
  interpolated half-hourly series, and one fitted diurnal temperature template, in the data folder
  only; no neural network or XGBoost model is fitted. (2) More than one design would test the
  hypothesis (a different truth per variable, different smoothness statistics, a learned
  interpolator), so the truths, statistics, and gates are fixed below before any method is run on
  data. (3) Spans production's resampler in the pinned `ml_core` and experiment 743's
  mean-preserving spline, which this folder imports, and a new tested module in `src/studies/`
  that steps 2 and 3 of the agreed sequence will import; that module lands in its own reviewed pull
  request first. (4) Touches no serving path and no degradation rule. (5) Changes no contract.
hypothesis: >-
  For every group of ECMWF ENS variables that the shipping forecasts read (shortwave, longwave,
  precipitation, 2 m temperature, 2 m dew point, wind at 10 m, wind at 100 m, and surface
  pressure), at least one interpolation method from native steps to half-hours passes four gates
  fixed below: the method puts no step or kink at the points where its pieces join (G1), its error
  against observed or reanalysed weather is within 1% of production's method's (G2), the method
  breaks no physical bound (G3), and, for a period mean, the method keeps each native window's mean
  (G4). For shortwave the passing method is not production's, because production's per-window
  rescale leaves a step at every window edge.
prediction: >-
  Written before any method is run on data. (1) Shortwave: production's method fails G1 (the step
  excess S1 above 0.10 at 3-hourly window edges in daylight); experiment 743's mean-preserving
  spline of the clear-sky index (SW-S) passes all four gates, with a mean absolute error against
  CAMS hourly and SARAH-3 half-hourly within -3% to +1% of production's (best guess -1%); the
  smooth rescale (SW-R) also passes; linear and PCHIP clear-sky index without a rescale fail G4.
  (2) Longwave: production's PCHIP through window midpoints passes all four gates and stays the
  recipe; linear through midpoints fails G1 at the midpoints (S2 above 0.25). (3) Precipitation:
  production's end-anchored linear rate fails G4 and shows a timing shift of about +90 minutes at
  3-hourly steps; the non-negative mean-preserving curve (PR-M) passes all four gates and keeps
  dry windows dry, with a mean absolute error 5% to 15% below production's against ERA5 hourly
  precipitation. (4) Temperature, dew point, wind components, and surface pressure: production's
  linear interpolation fails G1 at every stamp (curvature only at the stamps), and PCHIP and
  modified Akima both pass, within ±1% of linear's error at 3-hourly steps and 0% to 3% better at
  6-hourly steps; at 6-hourly steps the diurnal-template temperature method (T-D) is 5% to 15%
  better than linear. (5) The predicted verdict is `supported`.
decision_rule: >-
  Fixed before any method is run on data. Every method is scored on Test 1 (observed or reanalysed
  weather averaged or sampled into windows exactly as ENS reports the variable, then rebuilt) and on
  Test 2 (real ENS runs from 2024-04-01, valid times before 2026-07-01). Four gates decide whether a
  method may be a group's recipe. G1, smoothness, uses point estimates: the normalised step excess
  S1 is at most 0.10 and the normalised kink excess S2 at most 0.25, at every knot set of the method
  (window edges, stamps, and window midpoints), on Test 2's half-hourly ensemble mean and member 0
  in both step regimes (3-hourly to 144 h, 6-hourly beyond), and on Test 1 at half-hour resolution
  where a half-hourly truth exists (shortwave only); and the roughness ratio R at each truth's own
  resolution is at most 1.0. Where a truth's own S1 or S2 exceeds a threshold, the threshold becomes
  the truth's value plus that threshold. G2, accuracy, uses intervals: on Test 1, against each
  primary truth of the group and in each step regime, the upper end of the Bonferroni interval of
  the method's mean absolute error minus production's is below +1% of production's mean absolute
  error. G3, physical bounds: no more half-hours outside a hard bound than production has, and fewer
  than 0.01% of half-hours; the share of daylight half-hours with a clear-sky index above 1.5 no
  more than 0.1 percentage points above production's. G4, mean keeping (period means only): the
  root-mean-square difference between a rebuilt window's mean and the native mean is at most 0.5% of
  the mean native window value (daylight windows for shortwave, wet windows for precipitation, all
  windows for longwave). The recipe of a group is chosen as follows. If production's method passes
  all four gates, production's method stays, unless another passing method's upper interval end is
  below -1% (better by more than 1% with confidence). Otherwise the recipe is the passing method
  with the lowest Test 1 mean absolute error, summed over the two regimes, on the group's first
  primary truth; methods whose paired interval against that method includes zero are tied, and a tie
  goes to the simpler method in the order linear, PCHIP, modified Akima, smooth rescale,
  mean-preserving spline. The diurnal temperature template (T-D) needs a fitted table that
  production would have to ship, so T-D is the recipe only if T-D beats the best template-free
  passing method by at least 5% of that method's error (upper interval end below -5%). If no method
  passes, the group's recipe is "none found" and production's method is kept for step 2. Test 2
  confirms: at leads 12 to 84 h (3-hourly) and 150 to 198 h (6-hourly), if the lower end of the
  Bonferroni interval of the recipe's mean absolute error minus production's is above +1% of
  production's against the group's first primary truth, the group is marked "conflict" and its
  recipe goes to the maintainer. Primary truths: shortwave, CAMS hourly and SARAH-3 half-hourly
  (15-minute CAMS replaces SARAH-3 as the half-hourly truth if the optional download lands before
  the run, and SARAH-3 becomes secondary); longwave, ERA5 hourly; precipitation, ERA5 hourly;
  temperature and dew point, MIDAS Open hourly stations; 10 m wind speed, MIDAS Open hourly
  stations; 100 m wind speed, ERA5 hourly; surface pressure, ERA5 hourly. The planned contrasts are
  each candidate minus production, mean absolute error, Test 1, per primary truth and regime:
  shortwave 4 methods x 2 regimes x 2 truths (16), longwave 1 x 2 (2), precipitation 2 x 2 (4),
  temperature 2 x 2 plus T-D at 6-hourly (5), dew point 2 x 2 (4), 10 m wind speed 2 x 2 (4), 100 m
  wind speed 2 x 2 (4), and surface pressure 2 x 2 (4): 43 contrasts, each interval at 99.884%
  (Bonferroni, 100 x (1 - 0.05 / 43)) with 100,000 resamples. Test 2 repeats the same 43 contrasts
  at its two short-lead bands as a second family at the same level. Every interval resamples whole
  7-day blocks of calendar days (Test 1) or of run dates (Test 2), with all points of a block drawn
  together, so serial correlation within a week and spatial correlation between points are kept;
  14-day blocks are a sensitivity row outside the family. The verdict is the first match in this
  ordered list. (a) A method read truth from the scored period, or a run's interpolation read
  another run: `invalid`. (b) No shortwave method, production's included, passes all four gates:
  `refuted`. (c) All eight groups have a recipe that passes all four gates and none is marked
  "conflict": `supported`. (d) Every other case: `partly supported`, with the groups that failed and
  why. The verdict names each group's recipe.
benchmark: >-
  Production's upsampler in the pinned `ml_core` (`_upsample_nwp_to_half_hourly` with
  `_resample_radiation`), run unchanged on the same windows: the clear-sky index linear between
  window midpoints then rescaled per window for shortwave, PCHIP through window midpoints for
  longwave, linear between stamps (end-anchored) for precipitation and every instantaneous variable,
  and forward fill for precipitation type. A step-hold reference (each window's value held flat, as
  experiment 666 held its four extra inputs) is scored beside production's method to show that the
  smoothness statistics detect a step.
row_set_id: none
metric: >-
  Mean absolute error and root-mean-square error against each truth at the truth's own resolution
  (W/m2, mm/h, degrees C, %, m/s, hPa); window-mean error (same units, and as a share of the mean
  window value); counts of half-hours outside physical bounds; the roughness ratio R; the
  normalised step excess S1 and kink excess S2 at each knot set; the timing shift that minimises
  the error (minutes); and, for precipitation, the share of half-hours in dry windows given rain.
  Test 1 by step regime; Test 2 by lead band (0 to 12, 12 to 36, 36 to 84, 84 to 144, 144 to 240,
  and 240 to 360 h).
---
**Status: planned. No method has been run on data yet; this page is the plan.**

**We ask which way of turning the European Centre for Medium-Range Weather Forecasts (ECMWF)
ensemble's 3-hourly and 6-hourly weather values into half-hourly values looks most like real
weather, separately for each weather variable that our forecasts read.** The ensemble, ENS, reports
sunshine, rain, and other weather every 3 hours for the first 6 days of a forecast and every 6 hours
after. Our forecasts need a value every half-hour, so every value between two ensemble steps is made
up by an interpolation method. We will test each method in two ways. First, we will take observed
weather and weather from a reanalysis (a reconstruction of past weather from observations), average
or sample it into 3-hour and 6-hour windows exactly as ENS reports each variable, rebuild the
half-hours or hours with each method, and measure how far the rebuilt series is from the real one
and whether the rebuilt series has steps or sharp corners that real weather does not have. Second,
we will apply each method to real ENS forecasts and compare the results with the same observed
weather. No energy forecast is made or scored. The result is a recipe of one method per variable,
which a following experiment will feed to each shipping forecast to check that the forecasts lose no
skill.

## Why this experiment

**Production's half-hourly weather has small steps and corners at the ensemble's step times, and
expert readers of our forecasts see them.** [Experiment
742](../00742-solar-backtest-with-interpolated-cloudiness/result.md) found that holding weather
inputs flat inside each ENS window put visible steps in the one-year solar backtest at 09, 12, and
15 UTC, and that interpolating every input in time removed 93.5% of the excess jump at those times.
[Experiment 743](../00743-solar-backtest-with-mean-preserving-spline-cloudiness/result.md) found
that production's shortwave method still leaves a small step at each window edge, because
production's method rescales each window on its own, and that a mean-preserving spline removes the
step from the shortwave input. Neither experiment could tell whether the smoother inputs changed the
solar forecast's skill, because retraining noise was larger than the effect.

**The maintainer wants every forecast that ships before mid-December free of non-physical steps
and corners, with no loss of skill.** The shipping forecasts are Primary substation neural net v1,
then the solar, wind, Grid Supply Point (GSP), and Bulk Supply Point (BSP) forecasts that
[the final-models page](../final-models.md) describes. The agreed sequence has four steps:

1. This experiment picks the most realistic interpolation for each variable, against weather alone.
2. One retrain of each shipping forecast compares that recipe with production's method.
3. An experiment trains only on interpolated ENS.
4. Learned interpolation comes later.

**Judging realism against weather, not against a forecast's skill, separates the two questions.**
A solar or demand forecast's error cannot resolve the effect of an interpolation method, as
experiments 742 and 743 showed, but a rebuilt weather series can be compared with the observed
series directly, on years of data and dozens of places. Step 2 then only has to confirm that the
recipe costs no skill.

## What production does now

**Production treats each variable by its kind, and three of the five rules leave a step or a corner
at the ensemble's step times.** The rules are in
`ml_core.features._nwp._upsample_nwp_to_half_hourly` and
`ml_core.features._radiation._resample_radiation`, in the `ml_core` that `pyproject.toml` pins. ENS
reports a period mean (shortwave, longwave, precipitation) as the mean over the window that ends at
its stamp, and every other variable as the value at its stamp.

| Variable kind | Production's rule | Where a step or corner appears |
|---|---|---|
| Shortwave | Clear-sky index (shortwave over Haurwitz clear-sky shortwave) linear between window midpoints, times the half-hour's clear-sky shortwave; then each window rescaled to keep its own mean | A step at each window edge, from the per-window rescale |
| Longwave | PCHIP (piecewise cubic Hermite interpolating polynomial) through the window means placed at the window midpoints; means not kept | None expected |
| Precipitation | Linear between stamps, as if the period mean were a value at the window's end | A corner at each stamp, a timing shift of half a window, and means not kept |
| Temperature, dew point, wind components, pressures, cloud cover, geopotential | Linear between stamps | A corner (change of slope) at each stamp |
| Precipitation type | Forward fill | A step at each stamp, by design for a category |

## The variables

**The shipping forecasts read 10 ENS columns, and this experiment covers all 10 as eight groups.**
The final-models page lists each forecast's inputs: the Primary, BSP, and GSP forecasts read the
51-member mean and standard deviation of shortwave, longwave, 2 m temperature, 2 m dew point,
surface pressure, precipitation, and 10 m wind speed; the wind forecast reads 10 m and 100 m wind
speed, 100 m wind direction, and 2 m temperature; and the solar forecast reads shortwave,
temperature, and 10 m wind speed, and the ensemble means of relative humidity (derived from
temperature and dew point), longwave, precipitation, and surface pressure. Wind is interpolated as
its eastward (u) and northward (v) components, and speed and direction are derived from the
interpolated components, as the [wind-interpolation
study](../../studies/forecasts/wind-interpolation.md)
did.

| Group | `Nwp` columns | Kind | Read by |
|---|---|---|---|
| Shortwave | `downward_short_wave_radiation_flux_surface` | Period mean | Primary, BSP, GSP, solar |
| Longwave | `downward_long_wave_radiation_flux_surface` | Period mean | Primary, BSP, GSP, solar |
| Precipitation | `precipitation_surface` | Period mean | Primary, BSP, GSP, solar |
| Temperature | `temperature_2m` | Instantaneous | All five |
| Dew point | `dew_point_temperature_2m` | Instantaneous | Primary, BSP, GSP, solar (as relative humidity) |
| Wind at 10 m | `wind_u_10m`, `wind_v_10m` | Instantaneous | Primary, BSP, GSP, wind, solar |
| Wind at 100 m | `wind_u_100m`, `wind_v_100m` | Instantaneous | Wind |
| Surface pressure | `pressure_surface` | Instantaneous | Primary, BSP, GSP, solar |

**Four further ENS columns are read by no shipping forecast, so those four columns are scored as
exploratory rows outside the gates.** The four are mean sea-level pressure and total cloud cover
(instantaneous, with ERA5 and MIDAS Open truths), geopotential height at 500 hPa (instantaneous,
with no truth on disk except ENS itself in Test 1B), and precipitation type (categorical, with
ERA5's precipitation type as truth). Relative humidity is derived from interpolated temperature and
dew point per member with the Magnus formula (constants 17.625 and 243.04, as the solar inputs use),
scored against MIDAS Open humidity, and checked against the 0 to 100% bound. ENS on disk has no beam
or diffuse shortwave column, and no shipping forecast reads one, so beam and diffuse are not
interpolated separately.

## The candidate methods

**Every group compares production's method with two to four alternatives, and every method is scored
on identical windows.** Each method runs on one run's stamps of one ensemble member at a time, so
nothing from another run or another member enters. A step-hold reference (each window's value held
flat inside the window) is scored beside every period-mean group, and the smoothness statistics must
flag the step-hold as having steps, or the statistics are not fit for the gate.

- **Shortwave.** All five methods work on the clear-sky index, with production's Haurwitz half-hour
  clear-sky shortwave, so the methods differ only in how the index is spread.
    - **SW-P**, production: linear index between window midpoints, then a per-window rescale.
    - **SW-L**: linear index between window midpoints, with no rescale.
    - **SW-H**: PCHIP index through window midpoints, with no rescale.
    - **SW-S**: experiment 743's mean-preserving spline of the index
      (`ml-experiments/00743-*/e00743_spline.py`), after [Ruiz-Arias
      (2022)](https://doi.org/10.1016/j.solener.2022.10.038), with the index bounded at zero by a
      minimum-curvature quadratic programme where the spline dips below zero.
    - **SW-R**, a smooth rescale: SW-L's shape times a correction factor that is itself linear
      between window midpoints, refined by 20 fixed-point iterations so that each window's mean is
      matched; the iterations stop early once every window's mean is within 0.1%.
- **Longwave.** **LW-P**, production's PCHIP through window midpoints; **LW-L**, linear through
  window midpoints.
- **Precipitation.** **PR-P**, production's linear rate between stamps, anchored at the window's
  end; **PR-L**, linear rate through window midpoints; **PR-M**, the least-curved non-negative curve
  that keeps every window's mean exactly, solved with experiment 743's minimum-curvature programme
  given equal weights. A window with zero precipitation stays dry under PR-M, because its
  half-hours must average to zero and none may be negative.
- **Instantaneous variables.** **IN-L**, production's linear interpolation between stamps;
  **IN-H**, PCHIP; **IN-A**, modified Akima interpolation (`scipy.interpolate.Akima1DInterpolator`
  with `method="makima"`), both through the stamps.
- **Temperature at 6-hourly steps.** **T-D**, a diurnal-template method: the departure of
  temperature from a month-by-half-hour climatological diurnal cycle is interpolated linearly
  between stamps, and the cycle is added back. The cycle is fitted per point on ERA5 hourly 2 m
  temperature from 2019-09-01 to 2024-03-31, which ends before every scored day of Test 2 and is
  excluded from Test 1's scored days, so no scored truth enters the template. The method is
  justified because the 6-hourly stamps (00, 06, 12, and 18 UTC) miss the daily maximum at about
  14 to 15 UTC and the minimum near dawn, which a straight line between stamps cannot recover. T-D
  is planned at 6-hourly steps and exploratory at 3-hourly steps and for dew point.
- **Precipitation type (exploratory).** Production's forward fill; nearest stamp in time; and
  nearest stamp with type 0 (no precipitation) wherever the recipe's precipitation rate is zero,
  which keeps type and rate consistent.

**The run's first step and the switch from 3-hourly to 6-hourly steps at 144 h are handled
explicitly, and scored in their own lead bands.** Every method takes the real stamp times, so the
uneven spacing at the switch (window midpoints 4.5 hours apart, from 142.5 h to 147 h) needs no
special case. Before the first window midpoint (1.5 h) and after the last, every midpoint method
holds the nearest value flat, as production does, and the mean-preserving methods (SW-P, SW-S,
SW-R, PR-M) cover the first window from its own mean. The first window carries no period mean at
lead 0, which every method treats as absent. Test 2 scores the first 12 hours of lead and the leads
138 to 156 h as separate bands, outside the headline bands, and Test 1 builds pseudo-runs with
ENS's exact step grid, once a week, to show the switch and the first step on observed weather.

## Test 1: rebuilding known weather

**Test 1 averages or samples observed and reanalysed weather into windows exactly as ENS reports
each variable, rebuilds the series with each method, and scores the rebuilt series against the
original.** A period mean becomes the mean over each window ending at the stamp, and an
instantaneous variable becomes the value at the stamp. Windows follow ENS's UTC grid: 3-hour
windows ending at 00, 03, ..., 21 UTC, and 6-hour windows ending at 00, 06, 12, and 18 UTC. Every
day of every truth is built twice, once as the 3-hourly regime and once as the 6-hourly regime,
and the two regimes are scored separately. The windowed values come from the truth itself, so
Test 1 measures only the interpolation error, with no forecast error mixed in.

**A truth can test only the shape that its own resolution can see, so each method is scored at each
truth's own resolution.** An hourly truth shows whether a method rebuilds the three hourly values
inside a 3-hour window, but an hourly truth cannot show anything about the two half-hours inside an
hour. A half-hourly truth is needed for that, and only shortwave has one on disk.

| Truth | Variables | Resolution and convention | Points and span | What the truth can test | What the truth cannot test |
|---|---|---|---|---|---|
| CAMS radiation service, at the six solar farms | Shortwave (global, beam, and diffuse) | Hourly means, stamped at the hour's end (checked: every file holds 1-hour steps) | Farms A to F, 2019-09-01 to 2026-10-31 | 3-hour and 6-hour windows rebuilt as hourly means | Half-hour shape |
| CAMS radiation service, at the demand points | Shortwave (global only) | Hourly means, stamped at the hour's end (checked: every file holds 1-hour steps) | Points D1 to D22, 2019-09-01 to 2026-10-31 | As above | Half-hour shape |
| SARAH-3 (CM SAF satellite record) | Shortwave | Half-hourly instantaneous slots, 0.05-degree grid over the UK | The 28 farm and demand points, the 10 MIDAS Open radiation stations, and 200 land points drawn once at random across Great Britain, 2021-01-01 to 2026-09-21 | Windows rebuilt as half-hours | Anything finer than a half-hour |
| MIDAS Open radiation stations | Shortwave | Hourly totals, stamped at the hour's end | 10 stations, 2017 to 2025 | As for CAMS, on a pyranometer | Half-hour shape |
| ERA5 (`stage1_box`, ARCO-ERA5) | Every group except geopotential | Hourly; accumulations over the hour ending at the stamp, every other variable at the stamp | 121 cells of 0.25 degrees around the trial area, 2019-09-01 to 2026-07-31 | 2 hidden hourly values per 3-hour step and 5 per 6-hour step | The :30 value of an instantaneous variable |
| MIDAS Open hourly weather stations | Temperature, dew point, humidity, 10 m wind, mean sea-level pressure, cloud | Hourly; wind is a 10-minute mean ending 10 minutes before the stamp | 30 hourly stations (18 with wind, 16 with pressure), 2017 to 2025 | As for ERA5, on measured weather | The :30 value |
| CAMS at 15 minutes (optional, below) | Shortwave | 15-minute means | The 28 farm and demand points, 2024-04-01 to 2026-10-31 | Half-hour means exactly, and the shape inside a half-hour | Nothing finer than 15 minutes |

**CAMS ranks above SARAH-3 as a description of past sunshine, but SARAH-3 is the only half-hourly
shortwave truth on disk.** The [past-weather solar
study](../../studies/past-weather/solar.md) found
that an XGBoost model given CAMS had a mean absolute error of 5.09% of capacity at the six solar
farms, against 5.49% given SARAH-3. Both are therefore primary truths for shortwave, CAMS at hourly
resolution and SARAH-3 at half-hourly resolution. A SARAH-3 slot is an instantaneous snapshot, and
the SARAH-3 README found that the slots 60 and 30 minutes before an hour-ending CAMS label match
CAMS best, so the slot stamped `t - 30 min` stands for the half-hour ending at `t`. The build checks
that convention with a lag scan against CAMS before Test 1 uses the convention.

**ERA5 is the only truth for longwave, precipitation, 100 m wind, and surface pressure.** ERA5 is a
weather model constrained by observations, so its hourly shape is realistic but smoother than a
point measurement. A method that wins against ERA5 has rebuilt ERA5's physics, which is close to
the physics of ENS, since both come from ECMWF's Integrated Forecasting System. MIDAS Open has no
precipitation in the files on disk; a small download of MIDAS Open hourly rain is an open question
for the maintainer.

## Test 1B: rebuilding ENS's own withheld steps

**Test 1B hides every second 3-hourly step of real ENS runs, rebuilds the hidden steps from the
6-hourly steps that remain, and scores against ENS's own values.** At leads up to 144 h the hidden
instantaneous value is the value at the hidden stamp, and the hidden 3-hour window mean is each half
of the 6-hour mean. The test covers every variable, geopotential and precipitation type included, at
every member and every cell, and Test 1B tests the 6-hourly regime on ENS's own physics. Test 1B
cannot test any shape finer than 3 hours. The wind-interpolation study used the same check on wind;
its result (PCHIP and modified Akima rebuilt hidden wind slightly better than linear) is the
comparison.

## Test 2: real forecasts

**Test 2 interpolates real ENS runs with each method, member by member, and scores the ensemble mean
against the same truths by lead band.** Each of the 51 members is interpolated before the members
are averaged, and wind speed is derived per member, as the advice of [experiment
705](../00705-production-export-bundle-for-the-primaries-step-5-network/result.md) requires.
Forecast error is far larger than interpolation error at long leads, so Test 2 confirms Test 1
mainly at the short lead bands (12 to 84 h for the 3-hourly regime, 150 to 198 h for the 6-hourly
regime), and its smoothness statistics are the main evidence for G1 on the forecasts the models will
read.

- **Runs.** Every 00Z run from 2024-04-01, with valid times before 2026-07-01, which this
  repository keeps for a finalist: about 800 runs. The ENS store's H3 resolution-5 cells are read
  as experiments 666 and 742 read them (`pl.scan_delta` on `NWP` under `DATA_PATH_INTERNAL`, one
  cell at a time). A member with a missing value is dropped from its run, and a run whose control
  member is incomplete is skipped, as `studies.dp_ens_weather` does.
- **Points.** The H3 cell that holds each of the 28 farm and demand points, the 10 radiation
  stations, and the 30 hourly weather stations, and 36 of ERA5's 121 cells (every second cell in
  each direction): about 100 cells, fewer where points share a cell. Each truth is scored at its own
  cell.
- **Spread.** The standard deviation over the 51 members, which every shipping forecast reads, gets
  the same smoothness statistics as the mean.

## Metrics

**Every metric is fixed here with its unit and its better direction.** "Knot" means a time where a
method's pieces join: a window edge, a stamp, or a window midpoint. Every smoothness statistic is
computed at each of the three knot sets and the largest value is used, so a method cannot pass by
hiding its kinks at a set that is not checked.

| Metric | Definition | Unit | Better |
|---|---|---|---|
| Error | Mean absolute error and root-mean-square error of the rebuilt series against the truth, at the truth's resolution (a half-hourly series is averaged to an hourly mean, or sampled at the hour, to meet an hourly truth) | W/m², mm/h, °C, %, m/s, hPa | Lower |
| Window-mean error | Rebuilt window mean minus native window mean, as a root-mean-square value and as a share of the mean native window value | Variable's unit, and % | Nearer zero |
| Bounds | Count of half-hours with shortwave, longwave, or precipitation below zero, relative humidity above 100% (dew point more than 0.05 °C above temperature), or cloud cover outside 0 to 100%; share of daylight half-hours with a clear-sky index above 1.5 | Count, % | Lower |
| Roughness ratio R | Mean absolute second difference of the rebuilt series over the same quantity of the truth, at the truth's resolution | Ratio | Not above 1.0; values well below 1.0 mean the method smooths away detail, which the error metric then shows |
| Step excess S1 | At each knot, the absolute change across the knot minus the mean absolute change one step before and one step after, averaged over knots and divided by that neighbouring mean; the statistic of experiment 742, normalised | Ratio | Nearer zero |
| Kink excess S2 | The same as S1 for the absolute second difference centred on the knot | Ratio | Nearer zero |
| Timing shift | The shift, from -180 to +180 minutes in half-hours, that minimises the mean absolute error between the rebuilt series and the truth | Minutes | Nearer zero |
| Dry-window leakage | Share of half-hours in a window with zero native precipitation that the method gives rain | % | Lower |

**S1 and S2 need no truth, so they apply to forecasts as well as to rebuilt observations.** Each
compares a knot with its own neighbours, so a slow trend such as the daily rise of sunshine cancels,
and only structure tied to the knot remains. A linear method has zero curvature away from its knots,
so its S2 is reported as unbounded and the linear method fails G1. Each truth's own S1 and S2 at the
same times are printed beside every method's, because real weather has no reason to change at 09:00
UTC and a truth's value is the floor an interpolation can reach.

## Inference and the decision rule

**Each group's recipe must pass four gates, and the full rule, with every threshold, is in the
`decision_rule` field above.** In short:

- **G1, smoothness:** S1 at most 0.10 and S2 at most 0.25 at every knot set, and R at most 1.0.
- **G2, accuracy:** on Test 1, against each primary truth and in each regime, the method is not
  worse than production's by 1% of production's mean absolute error, judged by the upper end of a
  Bonferroni interval.
- **G3, physical bounds:** no more violations than production, and fewer than 0.01% of half-hours.
- **G4, mean keeping:** for period means, the window means are kept to within 0.5% in
  root-mean-square terms.

**Production's method stays wherever production's method passes all four gates, unless an
alternative is better by more than 1% with confidence.** The rule keeps the step 2 retrain from
changing a variable for no reason. Among passing methods, the lowest error wins, ties go to the
simpler method, and the diurnal template needs a 5% margin because production would have to ship its
fitted table.

**Intervals are paired block bootstraps, which keep serial and spatial correlation.** Each row of
the loss table is one point and one UTC day (Test 1) or one point and one run (Test 2), holding the
sums of each method's absolute and squared errors. A resample draws whole 7-day blocks of days or
run dates with every point of the block, through `studies.bootstrap.bootstrap_difference_at_level`
with the block number as the `month` grouping and a single seed of 0, because no method is random.
A difference in mean absolute error is a relative change once divided by production's point
estimate, which the rule treats as fixed. The 43 planned contrasts give a Bonferroni level of
99.884%, with 100,000 resamples, so that each tail holds about 58 draws. The roughness ratio is a
ratio of sums, so its interval comes from a block bootstrap of the two sums in this folder's code,
and the code review checks that bootstrap against the shared one on a difference of means.

**The verdict mapping is fixed before the run.** In order: `invalid` if a method read truth from the
scored period or another run; `refuted` if no shortwave method, production's included, passes all
four gates; `supported` if all eight groups have a passing recipe and no group is in conflict with
Test 2; `partly supported` otherwise. Every number computed before the final scoring, such as the
smoke test's, is labelled interim.

## What this experiment hands to step 2

**Step 2 receives a recipe table, a tested module that implements it, and the diagnostics to check
its own inputs and forecasts with.**

- **The recipe.** One row per `Nwp` column: the method, its parameters, its knot set, the
  first-step and 144-hour rules, the gap rule (no interpolation across a missing window), and the
  Test 1 and Test 2 numbers that chose the method.
- **`src/studies/ens_interpolation.py`.** Every method of this page, production's included as the
  reference, as functions of one run's `(stamps, members)` array, with tests, landed in its own
  reviewed pull request before the first run. Steps 2 and 3 import the module; production code
  never does.
- **The diagnostics.** S1, S2, R, window-mean error, bound counts, and timing shift in the same
  module, so step 2 measures the same statistics on its half-hourly inputs and, as experiment 742
  did, the step excess of each forecast's median.
- **Fixtures.** For 5 runs at 3 cells, each method's input and output arrays, so a port to
  production can show it reproduces the recipe exactly.

## The optional 15-minute CAMS download

**A 15-minute CAMS download at the 28 farm and demand points would be the best half-hourly
shortwave truth, and it waits for the maintainer's approval.** Every CAMS file on disk holds
1-hour steps; the service also offers 15-minute and 1-minute steps. The download would follow the
`data-download` and `data-validation` skills.

- **Size.** 28 points over 2024-04-01 to 2026-10-31 (944 days) at 96 values a day: about 2.5
  million rows, about 300 MB of raw CSV, and about 40 MB as Parquet.
- **Requests.** One request per point per calendar year, as the existing hourly fetches make: 84
  requests, three at a time, using the Atmosphere Data Store account and the CAMS licence that the
  existing CAMS fetches already use. The script measures one request before the rest, and a fresh
  agent reviews the script before its first run.
- **Checks.** 96 rows a day at every point; the four 15-minute values of each hour summing to the
  stored hourly value within rounding (the service recomputes old data, so a small difference is
  recorded, not hidden); and no value above the service's clear-sky value.
- **Where.** The download is small point time series, not a gridded archive, so it can run on the
  workstation.

## Practicalities

**The run is CPU-only and needs a few hours on 8 cores.** Every Python command runs under a
memory-capped `systemd-run --user --scope` with one BLAS thread per worker, as the
`ml-experiment-manager` skill's "Compute slots" section describes, after a check-in with the
manager.

- **Reading.** One cell of ENS, all variables, for one month of runs is about 130,000 rows and 9 MB
  in memory and reads in under a second (measured once, read-only, while planning), so about 100
  cells over 27 months read in about 30 minutes of one core.
- **Compute.** Linear, PCHIP, and modified Akima run vectorised over the 51 members. The
  mean-preserving spline and the precipitation programme solve small systems per member and
  segment. The estimate is 5 to 10 CPU-hours for Tests 1B and 2 and under 1 CPU-hour for Test 1,
  about 2 to 3 hours of wall time on 8 workers. The smoke test measures one cell and one month
  first, and the estimate is revised before the full run.
- **Memory.** One worker holds one cell's runs one at a time, well under 2 GB; 8 workers run in a
  scope capped at 24 GB. The measured peak is recorded.
- **Storage.** Per-(point, day) and per-(point, run, lead band) sums of every metric, plus the full
  half-hourly series of every method for one run a week, for plots: under 5 GB in
  `data/ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/`.
- **Look-ahead.** A method sees one run's stamps only, all of which are published together with the
  run, so the half-hour at a valid time may use the run's next stamp. A test asserts that each
  method's output for a run is unchanged when every other run's array and every truth array is
  altered. The diurnal template reads ERA5 before 2024-04-01 only, and Test 1 scores no day before
  2024-04-01 for T-D.
- **Anonymisation.** Weather at the solar farms is shown under the labels A to F, and at the
  demand points under D1 to D22, with no coordinates. No power is read.
- **Reviews.** A plan review, a code review of the module and the scripts before any number is
  produced, a real-environment smoke test on one cell and one month, a review of the write-up
  against the printed report, an audit if a trigger in the `ml-experiment` skill fires, and a prose
  review.

## Advice and background followed

**The plan follows the earlier advice on interpolation, and departs from one item where this
experiment's question is that item.**

- Followed: interpolate each member before averaging and derive wind speed per member (experiment
  705); interpolate every window-held input in time and measure steps with the edge excess
  (experiment 742); interpolate irradiance in clear-sky-index space ([experiment
  53](../00053-ukv-vs-ens-solar-anomaly/result.md)); keep the CAMS and ENS stamps at the period end
  with no time shift ([experiment
  661](../00661-pv-ens-time-resolution-shortwave-interpolation-audit-and-bias-adapter/result.md));
  treat shortwave as a 6-hour mean after 144 h ([experiment
  310](../00310-metered-farm-long-lead-scoring/result.md)); drop a member with a missing value
  (`studies.dp_ens_weather`); do not read ERA5's half-hourly file, whose :30 values are interpolated
  ([experiment 104](../00104-differentiable-physics-2-simple-structural-model/result.md)).
- Tested rather than followed: "keep production's window-mean resampler for ensemble shortwave"
  (experiment 661) and "upsample ENS shortwave with production's `_resample_radiation`" (experiment
  742). Experiment 661 rebuilt windows of known sunshine on sunny days and found production's
  method far better than linear flux or step-holding; this experiment repeats that test against
  alternatives that keep the window mean without a per-window rescale.
- Not applicable: experiment 743's advice on seeds, and every standing practice about refits,
  power cleaning, forecast tails, load-shift events, and loss curves, because this experiment fits
  no forecast and reads no power. The diurnal template is the one fitted object, and it is saved
  in the data folder.

## Planned figures

**The figures show the data and the methods before any contrast.**

1. Real days of each truth, with each method's rebuilt series and the windows it was built from:
   a clear day, a broken-cloud day, and an overcast day for shortwave, a rainy day for
   precipitation, and a front passing for temperature and wind.
2. The step and kink statistics, S1 and S2, of every method at each knot set, beside the truth's own
   values.
3. The error of each method against each primary truth, per group and regime, with intervals,
   relative to production.
4. A 15-day ENS run interpolated by each method at one farm, ensemble mean and spread, around the
   switch at 144 h.
5. The timing shift and dry-window leakage of the precipitation methods.

## Method

**Methods (no model is trained).**

- The arms are the methods of "The candidate methods" above, each implemented once in
  `src/studies/ens_interpolation.py` and run per run and per member.
- Production's method is called through `ml_core.features._nwp._upsample_nwp_to_half_hourly` on
  the same native frames, so the benchmark is production's code, not a copy.
- Experiment 743's mean-preserving spline is imported from its folder, with that folder on
  `PYTHONPATH`.

**Data.**

- Test 1: CAMS hourly at the six farms and the 22 demand points, SARAH-3 half-hourly, ERA5 hourly
  (`stage1_box`), and MIDAS Open hourly stations, each windowed into 3-hourly and 6-hourly regimes
  on ENS's UTC grid; the optional 15-minute CAMS if it is approved and lands before the run.
- Test 1B: ENS runs from 2024-04-01 with every second 3-hourly step hidden, at leads up to 144 h.
- Test 2: ENS 00Z runs from 2024-04-01 with valid times before 2026-07-01, 51 members, about 100 H3
  cells.

**Measurement.**

- The metrics, gates, planned contrasts, intervals, and verdict mapping are those of the front
  matter and the sections above, fixed before any method runs on data.
- Leads are banded at 0 to 12, 12 to 36, 36 to 84, 84 to 144, 144 to 240, and 240 to 360 h, with
  the switch band 138 to 156 h reported separately.

## Files

- `docs/ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/result.md`:
  this plan, then the write-up.
- `src/studies/ens_interpolation.py` (planned, in its own pull request): the methods and the
  diagnostics, with tests in `src/studies/`.
- `ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/` (planned):
  `e00744_truth.py` builds the windowed truths, `e00744_test1.py` and `e00744_test2.py` score the
  methods, `e00744_report.py` prints the report and runs the bootstraps, and `e00744_charts.py`
  draws the figures.
- `data/ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/` (written):
  the error sums, the sampled half-hourly series, the diurnal template, and the report.
- Read: `NWP` (ENS, `nwp_model_id=ECMWF_ENS_0_25_degree`), `studies/weather/CAMS/site_points/`,
  `studies/weather/CAMS/demand_points/`, `studies/weather/SARAH-3/SIS/`,
  `studies/weather/ERA5/stage1_box/`, and `studies/weather/MIDAS-OPEN/`, all under
  `DATA_PATH_INTERNAL`.
