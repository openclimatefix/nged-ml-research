---
id: "00745"
slug: ens-interpolation-fast-path-for-shipping-models
title: >-
  Do the five forecasts that ship to production before mid-December read ECMWF ENS weather that is
  interpolated in time by production's own methods, with nothing held flat inside a weather window,
  and can the solar forecast be moved onto those methods without losing skill or showing visible
  kinks?
theme: production-reference-and-best-guess
also_relevant_to:
  - generator-forecasting
status: planned
kind: other
date: 2026-12-04
size: >-
  Anything else. (1) Stores private Parquet inputs, forecasts, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the solar
  hypothesis: production's methods exactly (chosen), or experiment 742's arm IX, whose longwave and
  precipitation follow other rules; a secondary arm separates the one change that is not an
  interpolation (the daylight rule). (3) Spans code from experiments 666, 742, 743, 48, 397, 415,
  and 633, and production's `ml_core` at the pinned commit. (4) Touches no serving path and no
  degradation rule. (5) Changes no contract. Reviews: an Opus plan review (the result decides what
  ships), a Sonnet code review and a smoke test before the first fit, a Sonnet review of the
  write-up against the printed reports, an audit if a trigger fires, and a Sonnet prose review.
hypothesis: >-
  Four of the five shipping forecasts (Primary substation neural net v1, the BSP and GSP lag
  networks, and wind network S) already read ENS weather interpolated by production's
  `ml_core.features._nwp._upsample_nwp_to_half_hourly`, so their stored backtests show no step at
  the weather-window edges beyond what observed power shows. Solar network PLP holds five inputs
  and its daylight rule flat inside each window; rebuilding every input with production's
  upsampler, with the daylight rule set at each half-hour's own sun position, and refitting with
  ten seeds removes the window-edge steps from the served ten-seed mean forecast without a loss of
  daylight CRPS larger than the retraining noise of a ten-seed served forecast.
prediction: >-
  Written before any solar fit. (1) Classification: the four forecasts are class (a), the solar
  forecast class (b); the pre-plan input check and step measurement below already support the
  first half. (2) Smoothness: arm PM's ten-seed export passes the step gate at q05, q50, and q95 in
  both lead regimes, with a q50 edge excess at 09, 12, and 15 UTC of about 0.1 to 0.2 points of
  capacity against 3.49 for experiment 666's stored file. Corners remain at the knots of
  production's linear interpolation, with a corner excess of the same order as wind network S's
  (about 0.3 to 0.6 points of capacity at the worst knot hour). (3) Skill: the export-level change
  in overall daylight CRPS, PM10 minus C10A, is about -0.01 points of capacity (range -0.04 to
  +0.02), the margin M comes out near 0.025 points of capacity, and the upper end U of its 99.75%
  interval lies below M. The normalised MAE of the median moves by a similar amount with the same
  sign. (4) The placebo, C10B minus C10A, lies within its own interval of zero, at under 0.02
  points of capacity. (5) Predicted verdict: `supported`.
decision_rule: >-
  Headline rows are daylight half-hours (sun above the horizon at the half-hour's midpoint) with a
  valid time from 2025-11-01 to before 2026-07-01. The estimand is the served forecast: the mean of
  ten seeds' quantiles, level by level, then the night clamp, exported in the layout of
  `solar.parquet`. Arms: C10A (experiment 666's recipe, seeds 100 to 109), C10B (the same recipe,
  seeds 200 to 209, the placebo), PM10 (production's methods, seeds 100 to 109; the headline), and
  PMw10 (production's interpolation with experiment 666's window-mean daylight rule, seeds 100 to
  109; secondary). Margin M, from the measured retraining noise and the placebo: sigma10 is the
  standard deviation of the overall daylight CRPS of a ten-seed mean drawn without replacement from
  the 20 fits of C10A and C10B (2,000 draws), times sqrt(19/10) to undo the finite-population
  shrinkage; M = max(1.96 x sqrt(2) x sigma10, |C10B - C10A|), the larger of the 95% range of the
  difference between two independent served refits of one recipe and the difference the placebo
  actually drew. M_MAE is built the same way from the normalised MAE of the median. Intervals:
  each draw resamples 14-day blocks of origins with replacement and pairs them with one of 2,000
  seed draws per arm (ten seeds with replacement, re-averaged into a served forecast), so the
  interval holds both the weather and the retraining noise; 40,000 draws; Bonferroni over 20
  planned contrasts (PM10 and PMw10 each against C10A, each on {daylight CRPS, normalised MAE of
  the median} x {all rows, days 1, 2-3, 4-7, 8-14}), so each interval is 99.75%. [L, U] is the
  interval of PM10 minus C10A in overall daylight CRPS. Step gate: for each of q05, q50, and q95 and
  each lead regime (3-hourly up to 144 h from the ENS run, 6-hourly after), PM10's mean step excess
  over the window-edge clock times may exceed observed power's by at most 10% of C10A's excess over
  observed power, and PM10's largest forecast-minus-observed step excess at any one edge clock time
  may be at most 10% of C10A's. Verdict, first match: (a) the step gate fails: `refuted`. (b) The
  placebo interval (C10B minus C10A) excludes zero: `inconclusive`, because the interval method
  then understates retraining noise. (c) L is M or more: `refuted` (a loss larger than retraining
  noise). (d) U is M or more and U - L is more than 2M: the interval is too wide to exclude a loss;
  run the one pre-registered extension (ten more seeds for C10A and PM10, 0.8 GPU-process-hours)
  and re-apply (c) to (f) once; if (d) holds again, `inconclusive`, the page says that a loss as
  large as U is not excluded, and the shipping decision goes to the maintainer with the numbers.
  (e) U is M or more: `not supported`. (f) U is below M: `supported` if the MAE contrast's upper
  end is below M_MAE and no lead band's lower end is M or more; otherwise `partly supported`, with
  the failing metric or band named. PMw10 decides nothing; it shows whether the daylight rule or
  the interpolation moves the score. The deliverable is PM10's export if the verdict is `supported`
  or `partly supported`; otherwise experiment 742's arm IX file stays the smooth copy and the
  maintainer decides. Months 2026-07 to 2026-10 (by origin) are fitted and exported but descriptive
  only. Every number before the final scoring is interim.
benchmark: >-
  Arm C10A (experiment 666's recipe refitted with ten fresh seeds on inputs rebuilt from today's
  ENS store) and its placebo twin C10B; experiment 666's stored `solar.parquet` and experiment 742's
  arm IX file (`solar_smooth_weather_inputs.parquet`) as references; and the climatology that
  experiment 742's scorer builds, for the skill score of every file. For the four class (a)
  forecasts, the benchmark of the step measurement is observed power at the same clock times.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median, in points of capacity,
  by lead band (days 1, 2-3, 4-7, 8-14); q05-q95 coverage; tail shares above q99 and below q01;
  skill score against climatology; the step excess J and the corner excess K of q05, q50, and q95
  by knot clock time and lead regime, beside observed power's.
---

**Status: planned.** We are asking whether the five forecasts that ship to production before
mid-December read their weather forecast in a way that has no artificial jumps. The weather forecast
is the ensemble of the European Centre for Medium-Range Weather Forecasts (ECMWF ENS), which gives
each weather variable once every 3 hours up to 144 hours ahead and once every 6 hours after. Each
forecast needs weather for every half-hour, so the 3-hourly figures have to be spread over the
half-hours. Holding each figure flat over its 3-hour window makes the power forecast jump where two
windows meet, which an expert reader sees at once and does not believe. Production has its own way of
spreading the figures, which interpolates every variable in time. This plan checks which of the five
forecasts already use production's way, measures the jumps and bends in all five stored backtests,
and plans a refit of the one forecast that does not, the solar forecast, with enough repeated
training runs to show whether its accuracy changes. Two checks that fit nothing have run already:
four of the five forecasts read weather identical, to the last bit, to a rebuild with production's
code, and only the solar forecast shows jumps at the window edges larger than observed power's.

## Which forecasts already use production's interpolation

**Four of the five shipping forecasts read weather built by production's upsampler, and only the
solar forecast holds inputs flat inside a window.** Production's upsampler is
`ml_core.features._nwp._upsample_nwp_to_half_hourly`, which this page calls "production's methods".
It treats each variable by its kind: shortwave keeps each window's mean with a clear-sky index that is
linear between window midpoints (`_resample_radiation`); longwave follows a piecewise cubic Hermite
interpolating polynomial (PCHIP) through the window midpoints; every other numeric field is linear
between the 3-hourly or 6-hourly stamps, with precipitation placed at the end of its window; and the
categorical precipitation type is carried forward. Each of the 51 ensemble members is interpolated on
its own before any mean or standard deviation is taken. The classes are (a) production's methods
throughout, (b) partly held flat, and (c) wholly held flat.

| Forecast | Ships | Class | How its weather is built | Evidence |
|---|---|---|---|---|
| Primary substation neural net v1 (16 Primaries) | Production PR merging now | (a) | Member mean and standard deviation of 7 variables from `e00048_build_frames._half_hourly_rows`, which calls production's upsampler with the Primaries' coordinates; the bundle's `manifest.json` pins `ml_core` at `2c1bb51fe` | Rebuilt bit for bit at today's pin (below) |
| BSP and GSP lag networks (2 BSPs, 2 GSPs) | Before mid-December | (a) | The same functions, for the four nodes (`e00415_prep.py`, `e00633_nodes.py`) | Rebuilt bit for bit at today's pin (below) |
| Wind network S (3 wind farms) | Before mid-December | (a) | Member rows from production's `TabularFeatureEngineer`, which calls the upsampler; reads only wind speed, wind direction, and temperature, which the upsampler interpolates linearly | Code read; a rebuild check is phase W0 |
| Solar network PLP (6 solar farms) | Before mid-December | (b) | Experiment 666's own spreading: the clear-sky index flat inside each window, and longwave, precipitation, humidity, and surface pressure held at the window's stamp value; temperature and wind speed linear; the daylight rule set by the window's mean sun height | Final-models page and experiment 742 |

**The weather tables of the Primary, BSP, and GSP forecasts equal a rebuild with today's `ml_core`
to the last bit.** `e00745_input_identity.py` rebuilt three ENS runs (one built from the archive in
October, one from a frame stored in October, and one built in November) at the 16 Primaries and the
4 nodes, with the `ml_core` that `pyproject.toml` pins today (`f9dcd2277`). Every one of the 157,248
value pairs per Primary run and 39,312 per node run was identical, and no key was missing on either
side (`input_identity_report.txt`). The only change to the upsampler between the bundle's pin and
today's is a check that refuses unrecognised columns, which leaves the numbers alone. The final-models
page's open question on how the 3-hourly steps of the Primary forecast become half-hourly columns is
therefore answered: by production's upsampler.

**Wind network S is class (a) on the code alone.** The final-models page says its weather is
"interpolated as in experiments 310 and 430", whose `extra_weather` held the extra variables flat.
Wind network S reads none of those extras: `e00666_wind_features.py` imports neither module, and its
member rows come from production's feature engineer.

**The ENS store was rewritten on 2026-11-18, and the old builder no longer finds its folders.**
The back-fill to 2020-10-15 renamed each run's folder from `init_time=<date>%2000%3A00%3A00.000000` to
`init_time=<date>T00%3A00%3A00.000000Z`, so `e00048_build_frames.partition_path` points at folders
that no longer exist. `e00745_input_identity.py` patches the function inside its own process. The
rewritten store gave identical numbers for the three runs checked.

## Where the stored forecasts jump or bend

**Only the solar forecast jumps at the weather-window edges by more than observed power does; every
forecast built with production's methods bends at the interpolation's knots.** The measurement
generalises experiment 742's statistic. A knot is a clock time at which the interpolation's pieces
meet, and it lies between the half-hour ending at the knot and the half-hour ending 30 minutes later.

- **Step excess J** is the absolute change of the forecast across the knot, minus the mean absolute
  change across the neighbouring half-hour boundary on each side. A jump in the forecast gives a
  positive J. A change of slope gives a smaller J, half the difference of the two slopes.
- **Corner excess K** is the mean absolute second difference of the two half-hours either side of
  the knot, minus the same quantity one half-hour further out on each side. A change of slope gives a
  positive K.
- **Units and grouping.** Both are divided by the series' capacity in `series_capacity.parquet` and
  given in points of capacity (percent). Each forecast's value at one clock time is the mean over
  series, forecast origins, and days, on valid times before 2026-07-01. The lead regime is 3-hourly
  when the knot is at most 144 hours after the ENS run and 6-hourly after it. Edges are the clock
  times that are multiples of the step (00:00, 03:00, and so on), midpoints are halfway between, and
  every other half-hour boundary is a control.
- **Checks.** A self-test on synthetic series gives J = 1 for a unit step, J = K = 0.5 for a change
  of slope from 0 to 1, and J = K = 0 for a straight line. The script reproduces experiment 742's
  numbers for the solar files exactly: an excess of 3.489 points of capacity at the 09, 12, and 15
  UTC edges for experiment 666's q50 and 0.229 for arm IX.

**These numbers are pre-plan descriptive: `e00745_kinks.py` printed them before this plan was
written, and its code has not yet had its review.** The table gives the mean step excess over the
edge clock times, and the mean corner excess over the edge clock times, for q50 in the 3-hourly
regime, from `kinks_report.txt`.

| Forecast (q50) | Mean step excess J at edges | Observed power's J at the same edges | Mean corner excess K at edges | Observed power's K |
|---|---:|---:|---:|---:|
| Primary substation neural net v1 (3-seed mean) | 0.107 | 0.057 | 0.125 | 0.001 |
| BSP lag network | 0.087 | 0.113 | 0.123 | 0.034 |
| GSP lag network | -0.130 | 0.067 | 0.313 | 0.142 |
| Wind network S | 0.015 | 0.106 | 0.443 | 0.130 |
| Solar network PLP, experiment 666 | 1.384 | 0.065 | 1.574 | -0.031 |
| Solar network PLP, experiment 742 arm IX | 0.079 | 0.065 | 0.136 | -0.031 |

- **Steps.** No class (a) forecast has a mean step excess more than 0.16 points of capacity above
  observed power's, in either regime and at any of the three bands, and the GSP and wind forecasts
  stay below observed power's everywhere. Experiment 666's solar file is about 1.3
  points of capacity above observed power in the mean and 4.4 at its worst clock time (12:00 UTC).
- **The largest step excess of the demand forecasts is at midnight, and it comes from real demand.**
  At the 00:00 UTC knot, Primary substation neural net v1's q50 sits 0.84 points of capacity above
  observed power. In winter, observed demand jumps by 4.59 points of capacity at the 00:30 UTC
  knot, probably when night-rate heating switches on, and the forecast follows with 2.61. The excess
  at 00:00 is the smaller forecast jump next door, not a weather-window step. Observed power's own J
  at 00:00 is -1.77 and the forecast's -0.79.
- **Corners.** Every forecast built with production's methods has a corner excess at the stamps
  above observed power's. At the worst edge clock time, q50's corner excess exceeds observed power's
  by 0.49 points of capacity at the Primaries (09:00 UTC), 0.60 at the BSPs, 0.95 at the GSPs, and
  0.70 at the wind farms (12:00 UTC). The wind figure is 76% of the wind forecast's mean half-hourly
  change of 0.92 points, so the corners in the wind forecast are probably visible on a chart; the
  Primary figure is 26% of a mean change of 1.91. Arm IX's q95 bends at the 10:30 UTC window midpoint
  by 0.78 points above observed power, where the clear-sky index of production's shortwave rule
  changes slope.
- **What the fast path can and cannot fix.** Production's methods remove the steps but keep these
  corners, because linear interpolation changes slope at every stamp. Removing the corners needs a
  smoother method, which [experiment 744](../00744-ens-half-hourly-interpolation-against-observed-weather/result.md)
  (choosing an interpolation per variable against observed weather) is planned to pick. This plan
  reports the corners and gates only the steps.

**Arm IX of experiment 742 would fail this plan's step gate at q05 beyond 144 hours.** Its q05 step
excess there is 0.082 points of capacity against a limit of 0.061 (observed power's 0.014 plus 10% of
experiment 666's excess of 0.467 over observed power), and its largest step at one clock time falls
at 06:00 UTC. A step at dawn fits the one element that arm IX still held per window: the daylight
rule, which forecasts a half-hour only when the mean sun height over its 3-hour or 6-hour window is
positive.

## The plan for the solar forecast

**The fast path rebuilds every solar input with production's upsampler and sets the daylight rule at
each half-hour's own sun position.** Arm IX is not "production's methods", although its shortwave
is. Arm IX interpolates longwave and precipitation linearly through the window midpoints, where
production fits PCHIP through the midpoints for longwave and places precipitation at the window's
end. Arm IX also evaluates temperature and wind at the half-hour's midpoint, where production
evaluates every instantaneous variable at the half-hour's end label. Porting arm IX would mean
writing research-only interpolation code into production. The recipe of arm PM needs no new
interpolation code in production, because its inputs are the upsampler's own output.

- **Arm PM (headline).** For each run, the 51 members at the farm's H3 cell pass through
  `_upsample_nwp_to_half_hourly` with the farm's coordinates. Shortwave, temperature, 10 m wind speed
  (from the interpolated wind components), the physics-lite power, and the Faiman cell temperature
  are computed per member and summarised as mean and standard deviation. Relative humidity comes from
  the ensemble-mean temperature and dew point with the Magnus formula, as in experiment 666, so that
  only the interpolation changes. Longwave, precipitation, and surface pressure are ensemble means of
  the upsampler's output. A half-hour is a daylight half-hour, for training and for the gate inside
  the neural network, when the cosine of the solar zenith at its midpoint is positive.
- **Arm PMw (secondary).** Arm PM's inputs with experiment 666's daylight rule (the window's mean
  cosine). PMw minus PM shows how much of any change comes from the daylight rule rather than from
  the interpolation.
- **Arms C10A and C10B.** Experiment 666's recipe, rebuilt from today's ENS store with experiment
  666's code, with two disjoint sets of ten seeds. C10A is the comparison; C10B is the placebo that
  measures retraining noise directly. Experiment 743 found that pairing seed k of one arm with seed
  k of another carries no information, so no arm is paired seed by seed.
- **Unchanged in every arm.** Experiment 666's network PLP (two layers of 64 units, a 3-component
  Gaussian mixture centred on the mean physics-lite power), its 4 quarterly refits, its 61-day
  early-stopping window and 20 epochs, its optimiser, and its night clamp at each half-hour's own sun
  position. Every arm computes the capacity divisor from today's cleaned power, so all four arms share
  it; the plan prints it beside experiment 666's stored divisor.

**The first step feeds production-method inputs through stored networks, which shows the change in
the jumps with no retraining noise.** Phase S2 runs the arm PM and arm PMw inputs through experiment
743's ten stored arm I networks (shortwave already from production's upsampler) and experiment 742's
three stored arm IX networks, without refitting, as experiment 743's audit did. It reports J and K at
q05, q50, and q95 and the daylight CRPS. The numbers decide nothing. If arm PM's inputs through the
stored networks fail the step gate, the session stops and finds the input that steps, with
experiment 742's input edge table, before any fit.

### Skill, and what "no skill loss" means here

**"No skill loss" is read as no loss larger than the noise of retraining the served forecast.** A
refit of experiment 666's recipe with new seeds already moves the served forecast's daylight CRPS,
so no change can be shown to be exactly zero. The margin M is the smallest loss this experiment can
tell apart from retraining. M comes from the 20 fits of arms C10A and C10B: sigma10, the spread of
the overall daylight CRPS of a ten-seed served forecast, comes from 2,000 draws of ten of the 20
seeds without replacement, corrected for drawing from a finite set. M is the larger of 1.96 x
sqrt(2) x sigma10 (the 95% range of the gap between two independent ten-seed refits of one recipe)
and the gap that the placebo actually drew. Experiment 743 measured a single seed's spread at about
0.03 points of capacity, which predicts M of about 0.025 points of capacity, roughly 1% of a daylight
CRPS of 2.7.

**Every interval holds both the weather's noise and the retraining noise.** Each of 40,000 draws
resamples 14-day blocks of forecast origins with replacement and draws, for each arm, ten seeds with
replacement, which are averaged into a served forecast and night-clamped. To keep the cost down, the
scorer first builds 2,000 seed draws per arm and stores each draw's CRPS sums per block, and each of
the 40,000 block draws then takes one of the stored seed draws at random. The 20 planned contrasts
(arms PM and PMw against C10A, on daylight CRPS and the normalised MAE of the median, over all rows
and 4 lead bands) share a Bonferroni level of 99.75%. Each tail of an interval rests on 50 draws.

**The decision rule in the front matter states the verdict for every outcome, including an interval
too wide to exclude a loss.** That case triggers one pre-registered extension of ten more seeds for
arms C10A and PM. If the interval is still too wide, the verdict is `inconclusive`, the page states
the largest loss not excluded, and the shipping decision goes to the maintainer with the numbers.

**The step gate follows experiment 744's input gate, applied to the forecast.** At each of q05, q50,
and q95, and in each lead regime, arm PM's mean step excess at the edges may keep at most 10% of
arm C10A's excess over observed power, and so may its largest excess at any one edge clock time. The
corner excess is reported at every knot, beside observed power's and the forecast's mean half-hourly
change, and gates nothing, for the reason given above.

### Standing practices this experiment follows

- **Cleaned data:** training targets and scoring truth drop the half-hours that `substation_zero`
  flags, with the count per refit reported.
- **The D15 and D18 cut** applies to Primary scoring only, and no Primary forecast is scored here.
- **The load-shift four-scenario rule** applies to experiments that score demand forecasts, and none
  is scored or refitted here. A later demand refit for corners, after experiment 744, would score
  the four scenarios.
- **Saved models:** every fitted network's state file and per-epoch loss history go to
  `data/ml-experiments/00745-*/fits/<arm>/`, never to git.
- **Held-out months:** no valid time on or after 2026-07-01 enters a score; the fourth refit is fitted
  for the deliverable export only.
- **Origin-time weather:** the solar inputs come from the 00Z run of the origin day, which the
  scripts assert row by row, with leads from 12 to 347.5 hours.
- **Losses:** one plot per arm of the training and stopping-window losses, second refit, seed 100.
- **Forecast plots:** day-ahead forecasts on four days chosen by experiment 742's rule, and one
  14-day forecast, for arms C10A and PM; Solar farm labels anonymised, with no dates.
- **Tails and cost:** q01, q05, q95, and q99 coverage and pinball loss are reported; the
  avoidable-curtailment cost is not, because no curtailment rule exists for the metered solar farms.
- **Advice followed:** ten seeds per arm with seeds resampled jointly with 14-day blocks
  (experiment 743), the export-level estimand beside the per-seed one, no seed-k pairing, every
  window-held input interpolated (experiments 742 and 743), and the input edge table before any
  refit (experiment 742). One departure: experiment 742's placebo mixed a capacity drift into
  retraining noise, so every arm here shares one freshly computed divisor.

## Wind, Primaries, BSPs, and GSPs: measurement only

**The four class (a) forecasts need no retrain on the fast path, because their inputs are already
production's and their stored backtests show no excess step.** Primary substation neural net v1
ships today, so its measurement above is this experiment's whole answer for that forecast: no step
beyond observed power's, and corners at the stamps of about a quarter of the forecast's mean
half-hourly change. Wind network S gets phase W0, a rebuild of three runs of its member rows with
today's `ml_core`, compared with the stored rows, before its result is final. None of the four is
refitted unless experiment 744 picks a smoother method that changes their inputs, which would be a
later experiment.

## Order, compute, and schedule

**The phases run in shipping order, one GPU process at a time on cores 0 to 7.** The solar figures
come from the time logs of experiment 742 (37.7 seconds per fit for 12 fits) and experiment 743 (34.7
seconds per fit for 40 fits). The conditional rows give the cost of a refit with the same design if
experiment 744 later asks for one; they come from experiments 666, 669, and 677 and are rough.

| Phase | Forecast | Work | Device | Estimate |
|---|---|---|---|---|
| Done | Primaries, BSPs, GSPs | Input identity check, step and corner measurement | CPU | Done |
| W0 | Wind | Rebuild 3 runs of member rows, compare with stored rows | CPU | About 10 minutes |
| S0 | Solar | Rebuild arm C inputs from today's store, compare with experiment 666's stored inputs to 1e-6; build arm PM and PMw inputs; plot the inputs on example days | CPU | About 20 minutes |
| S1 | Solar | Code review, then a one-epoch smoke test of every arm on the real files | GPU | About 0.05 GPU-process-hours |
| S2 | Solar | Prediction-only check through 13 stored networks | GPU | About 0.02 GPU-process-hours |
| S3 | Solar | Fits: 4 arms x 4 refits x 10 seeds = 160 fits | GPU | About 1.6 GPU-process-hours |
| S4 | Solar | Exports, scoring with the joint bootstrap, J and K, charts | CPU | About 40 minutes |
| S5 (if rule (d)) | Solar | 10 more seeds for C10A and PM | GPU | About 0.8 GPU-process-hours |
| Conditional | Wind | 3 arms x 12 refits x 10 seeds | GPU | About 9 GPU-process-hours |
| Conditional | BSPs and GSPs | 3 arms x 10 seeds, both groups | GPU | About 30 GPU-process-hours |
| Conditional | Primaries | 3 arms x 12 monthly refits x 10 seeds | GPU | About 25 GPU-process-hours |

**The stop line is 3 GPU-process-hours for this experiment.** The plan needs about 1.7, or 2.5 with
the extension. Each phase writes its device, start, and end to `time_log.csv`, and the session sends
the manager a "fits starting" line before phase S3.

## Deliverables

- **Solar export.** `solar_production_interp.parquet`, in the layout of `solar.parquet` (the same
  columns, types, row order, and 1,471,680 rows, quantiles in MW, night clamp applied), written to the
  backtest folder with a notes file like experiment 742's, only if the verdict is `supported` or
  `partly supported`. A calibrated copy is rebuilt with experiment 683's walk-forward script.
- **Recipe for production, per forecast.**
    - **Primary substation neural net v1, and the BSP and GSP networks:** call
      `_upsample_nwp_to_half_hourly` on each member with the series' coordinates, derive 10 m wind
      speed per member from the interpolated components, then take the mean and the population
      standard deviation. The bundle README of experiment 727, which production PR 1707 reads, already
      states this recipe for the Primaries.
    - **Wind network S:** the member rows of production's `TabularFeatureEngineer`, summarised as
      mean and standard deviation over members.
    - **Solar network PLP:** arm PM's recipe above, if the verdict allows it.
- **Production changes each forecast would need, named here and made only in
  `nged-substation-forecast` under human review.**
    - **Primaries, BSPs, GSPs, and wind:** none to the interpolation.
    - **Solar:** no interpolation code. The port needs a solar feature step that runs on the
      upsampler's member output and computes, per member, the physics-lite power and the Faiman cell
      temperature, and from the ensemble means the Magnus relative humidity. It also needs the sun's
      elevation and azimuth at the half-hour's midpoint, the daylight rule at each half-hour's own
      sun position, the member summaries, and the network. The research code reads the H3 cell whose
      centre is nearest the farm, where production attaches the cell that holds the farm; the port
      must pick one rule.

## Open risks

- **Corners stay.** Production's linear interpolation bends every forecast at the stamps, and in the
  wind forecast the bend is about three quarters of the mean half-hourly change. The maintainer may
  judge those corners visible; only experiment 744 and a later refit can remove them.
- **The daylight rule confounds arm PM.** Arm PM changes the rows the network trains on at dawn and
  dusk as well as the interpolation. Arm PMw separates the two, but arm PMw is secondary, and a loss
  that only arm PM shows would point at the daylight rule.
- **The margin may be wide.** If sigma10 is near experiment 743's estimate, M is about 0.025 points
  of capacity, and a loss smaller than M cannot be excluded by design.
- **Precipitation placed at the window's end shifts it half a window late.** Precipitation is a weak
  input to the solar forecast, but experiment 744 may change the rule.
- **The ENS store was rewritten.** Arm C's inputs are rebuilt from today's store and compared with
  experiment 666's; any difference makes the rebuilt inputs the control for every arm, and the page
  reports it.
- **The step and corner statistics have not had their code review.** `e00745_kinks.py` goes through
  the same Sonnet review as the fit code, and the numbers above are re-printed after any fix.
- **The demand corner figures rest on a 3-seed backtest.** Primary substation neural net v1's
  backtest averages three seeds, where production averages more; a mean of more seeds may bend less
  or more.

## Method

- **Architecture.** Solar network PLP of [experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), unchanged: 18 inputs
  (the member mean and standard deviation of shortwave, air temperature, 10 m wind speed, the
  physics-lite power, and the Faiman cell temperature; the ensemble means of relative humidity,
  longwave, precipitation, and surface pressure; the sun's elevation and the sine and cosine of its
  azimuth; and the lead from the 00Z run), two hidden layers of 64 GELU units, and a 3-component
  Gaussian mixture over power as a fraction of capacity, centred on the mean physics-lite power, with
  11 quantiles read by 40 bisection steps, clamped, and sorted. The neural network forecasts only
  daylight half-hours. Every weather value comes from the 00Z ENS run of the origin day.
- **Arm differences.** Arm C: experiment 666's spreading and window-mean daylight rule. Arm PM:
  production's upsampler for every input and a half-hour daylight rule. Arm PMw: production's
  upsampler with the window-mean daylight rule.
- **Training regime.** Quarterly refits on 2025-11-01, 2026-02-01, 2026-05-01, and 2026-08-01, on the
  6 metered solar farms pooled, with ENS runs from 2024-04-01. Valid times before the day before each
  refit train the network, and the last 61 days serve for early stopping. AdamW, learning rate 0.002,
  batch 2,048, weight decay 0.0001, 20 epochs, and the epoch with the lowest stopping-window
  negative log-likelihood kept. Ten seeds per arm; 160 fits; about 1.6 GPU-process-hours. No
  pre-training and no synthetic data.
- **Measurement.** Daylight half-hours with valid times from 2025-11-01 to before 2026-07-01, against
  cleaned observed power divided by the production effective capacity. Daylight CRPS over the 11
  quantiles and the normalised MAE of the median, in points of capacity, by lead band; the ten-seed
  served forecast as the estimand; intervals from 40,000 joint draws of 14-day origin blocks and
  seeds at 99.75%; the margin M from the placebo; the step gate on J at q05, q50, and q95 in both lead
  regimes; climatology as experiment 742 builds it.

## Files

- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_kinks.py`: measures
  the step excess J and the corner excess K of q05, q50, and q95 in every stored backtest file and
  in observed power, by clock time and lead regime, with a self-test; pre-plan descriptive. Reads
  the backtest folder and experiment 677's `backtests/step5w_with_injected_sp1.parquet`; writes
  `kinks/kink_summary.csv`, `kinks/kink_profiles.csv`, and `kinks/day_boundary.csv`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_input_identity.py`:
  rebuilds three ENS runs of the Primary and node weather summaries with today's `ml_core` and
  compares them with the stored tables of experiments 607 and 633. Imports experiments 48, 87, 397,
  and 415.
- `data/ml-experiments/backtest_year_2025-11_to_2026-10/`: the five backtest files, experiment
  742's `solar_smooth_weather_inputs.parquet`, the ground-truth files, and
  `series_capacity.parquet`; read only.
- `data/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/kinks_report.txt` and
  `input_identity_report.txt`: the printed reports that this page quotes.
- Planned: `e00745_solar_inputs.py` (phase S0), `e00745_predict_only.py` (S2), `e00745_solar_fit.py`
  (S3, built on experiment 742's fit code), `e00745_export.py`, `e00745_score.py` (S4), and
  `e00745_charts.py`, with their outputs under `data/ml-experiments/00745-*/`.
