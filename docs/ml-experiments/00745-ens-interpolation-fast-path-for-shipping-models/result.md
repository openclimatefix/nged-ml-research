---
id: "00745"
slug: ens-interpolation-fast-path-for-shipping-models
title: >-
  Do the five forecasts that ship to production before mid-December read ECMWF ENS weather that is
  interpolated in time by production's own methods, with nothing held flat inside a weather window,
  can the solar forecast be moved onto those methods without losing skill or showing visible
  steps, and can a smooth interpolation of the wind components remove the wind forecast's corners
  without losing skill?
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
  and 633, and production's `ml_core` at the pinned commit; adds a wind refit with a new
  interpolation of the wind components. (4) Touches no serving path and no
  degradation rule. (5) Changes no contract. Reviews: an Opus plan review (the result decides what
  ships), a second Opus review of the revised plan, a Sonnet code review and a smoke test before
  the first fit, a Sonnet review of the write-up against the printed reports, an audit if a trigger
  fires, and a Sonnet prose review.
hypothesis: >-
  Four of the five shipping forecasts (Primary substation neural net v1, the BSP and GSP lag
  networks, and wind network S) already read ENS weather interpolated by production's
  `ml_core.features._nwp._upsample_nwp_to_half_hourly`, so their stored backtests show no step at
  the weather-window edges above a visibility floor. Solar network PLP holds five inputs and its
  daylight rule flat inside each window; rebuilding every input with production's upsampler, with
  the daylight rule set at each half-hour's own sun position, and refitting with twenty seeds
  removes the window-edge steps from the served twenty-seed mean forecast without a loss of
  daylight CRPS of M or more, where M = 0.03 points of capacity, fixed before any fit. Wind
  network S bends at every ENS stamp because production interpolates the wind components linearly;
  rebuilding its member inputs with a piecewise cubic Hermite interpolating polynomial (PCHIP) of
  each member's wind components through the stamps, wind speed derived after, removes the corners
  at the stamps without a loss of CRPS of M or more.
prediction: >-
  Written before any solar fit. (1) Classification: the four forecasts are class (a), the solar
  forecast class (b); the input checks and the step measurement below already support the first
  half. (2) Smoothness: arm PM20's edge step excess (step statistic S at the window-edge clock
  times, minus its mean at the control clock times) is about 0.1 to 0.2 points of capacity at q50
  in the 3-hourly regime, against 2.58 for arm C20 if C20 matches experiment 666's stored file,
  with the largest single clock time at 12:00 or 15:00 UTC near 0.3 to 0.5 points, as arm IX
  shows; PM20 passes the step gate in all six band-and-regime cells. If a cell fails, the failing
  clock time is 12:00 UTC and phase S2 attributes the step to production's shortwave rescale.
  Corners remain at the knots of production's linear interpolation. (3) Skill: PM20 minus C20 in
  overall daylight CRPS is about -0.01 points of capacity (range -0.04 to +0.02), with a one-sided
  95% half-width near 0.018 points. (4) The placebo (C20's seeds 100 to 109 against 110 to 119)
  lies within its own interval of zero. (5) Predicted verdict: `supported` if the maintainer picks
  M = 0.03 or 0.05 points of capacity; `inconclusive` is about as likely as `supported` if M =
  0.02. Written after the maintainer chose M = 0.03, before any fit: (6) Wind: WS20 minus WC20 in
  overall CRPS is about 0.00 points of capacity (range -0.03 to +0.02); WS20's corner excess Ef_K at
  the stamps at q50, 3-hourly, falls from about 0.56 points to below 0.1, its step excess stays
  below the visibility floor, and the predicted verdict is `supported`. (7) Seed count: the CRPS
  gain from 5 to 20 seeds is under 0.01 points of capacity for both technologies, and its interval
  includes zero, so the recommended seed count is 3 or 5.
decision_rule: >-
  Headline rows are daylight half-hours (sun above the horizon at the half-hour's midpoint) with a
  valid time from 2025-11-01 to before 2026-07-01. The estimand is the served forecast: the mean of
  the seeds' quantiles, level by level, sorted, then the night clamp, exported in the layout of
  `solar.parquet`. Arms: C20 (experiment 666's recipe, seeds 100 to 119), PM20 (production's
  methods, seeds 100 to 119; the headline), and PMw10 (production's interpolation with experiment
  666's window-mean daylight rule, seeds 100 to 109; secondary). Margin: M = 0.03 points of
  capacity of overall daylight CRPS, absolute, chosen by the maintainer on 2026-12-04 before any
  fit. Deciding contrast: D = PM20 - C20 in
  overall daylight CRPS, tested alone and one-sided at 95%. Interval: 2,000 seed draws, each taking
  twenty seed indices with replacement, the same indices in both arms, and averaging each arm's
  drawn seeds into a served forecast; per-block CRPS sums stored per draw; 40,000 resamples, each
  pairing one stored seed draw at random with a draw of 14-day blocks of origins with replacement.
  The interval is centred on the point estimate: U = D + (95th percentile of the resamples - their
  mean), and L = D - (their mean - 5th percentile). Secondary contrasts, which only separate
  `supported` from `partly supported`: PM20 - C20 in normalised MAE of the median overall, and in
  daylight CRPS in each lead band (days 1, 2-3, 4-7, 8-14); five contrasts, each with a two-sided
  99% interval (Bonferroni over the five), and each compared with M scaled by C20's own ratio of
  that metric to its overall daylight CRPS. PMw10 - C20 and PM20 - PMw10 are reported with 95%
  intervals and decide nothing. Placebo: C20's seeds 100 to 109 against seeds 110 to 119, two
  ten-seed served forecasts, with a two-sided 95% interval from the same machinery. Step gate, on
  the knots that `e00745_kinks.py` keeps (forecast and observed power on the same rows, stencil
  inside one lead regime, solar knots with the sun up an hour before and an hour after): for each
  of q05, q50, and q95 and each lead regime (3-hourly when the stencil lies at or before 144 hours
  after the 00Z run, 6-hourly at or after), PM20's edge step excess Ef_S_edge may be at most 10% of
  C20's plus a floor, and PM20's largest Ef_S at one edge clock time at most 10% of C20's largest
  plus the same floor. The floor is the largest of 0.1 points of capacity (the visibility floor),
  the half-width of PM20's 95% origin-day interval, and the difference in Ef_S_edge between C20's
  two ten-seed halves. Attribution, fixed now: a failing cell whose failing clock times all lose
  their excess below the limit when phase S2 replaces only the shortwave input with experiment
  743's mean-preserving spline is attributed to production's shortwave rescale; a failing clock
  time within one hour of sunrise or sunset at any farm is attributed to the night clamp. Verdict,
  first match: (a) the gate fails in a cell not wholly attributed as above: `refuted`. (b) The
  placebo interval excludes zero: `inconclusive`, because the interval method understates
  retraining noise. (c) L is M or more: `refuted` (a loss of at least M). (d) U is M or more:
  `inconclusive`; the page states the largest loss not excluded (U), and the shipping decision goes
  to the maintainer with the numbers. (e) U is below M: `supported`, unless a secondary contrast's
  lower end is at or above its scaled margin, which gives `partly supported` with the metric or
  band named. A gate failure wholly attributed to production's shortwave rescale or to the night
  clamp is not a refutation: it is reported as a production finding, and the verdict continues at
  (b). No extension: twenty seeds per deciding arm from the start replace the earlier conditional
  extension, so the decision has one look. The deliverable is PM20's export if the verdict is
  `supported` or `partly supported`; otherwise experiment 742's arm IX file stays the smooth copy
  and the maintainer decides. Months 2026-07 to 2026-10 (by origin) are fitted and exported but
  descriptive only. Every number before the final scoring is interim. WIND, the same machinery with
  these differences: arms WC20 (experiment 666's wind recipe, member inputs rebuilt with
  production's upsampler, seeds 100 to 119) and WS20 (the same with each member's 10 m and 100 m
  wind components interpolated by PCHIP through the stamps, speed and direction derived after,
  seeds 100 to 119); experiment 666's 12 monthly refits; headline rows are every half-hour with a
  valid time from 2025-11-01 to before 2026-07-01, with experiment 210's idle mask, as experiment
  666 scores wind; deciding contrast WS20 - WC20 in overall CRPS, one-sided 95%, against the same
  M = 0.03 points of capacity, unscaled because wind is scored in the same unit (points of
  capacity); secondary contrasts and placebo as for solar. Wind corner gate, for each of q05, q50,
  and q95 and each lead regime: WS20's edge corner excess Ef_K_edge at most 25% of WC20's plus the
  floor, and its largest Ef_K at one stamp at most 25% of WC20's largest plus the floor; and WS20's
  edge step excess Ef_S_edge at most WC20's plus the floor (the smooth arm may not add steps). The
  floor is built as for solar. The verdict mapping is solar's, with the corner gate in place of the
  step gate and no attribution clause. SEED COUNT, descriptive, no new fits: for each arm with
  twenty seeds, the CRPS of the k-seed served forecast for k = 1, 3, 5, 10, and 20, each k below 20
  averaged over 50 random subsets of k positions within each of the 2,000 seed draws, with the
  14-day block resampling of the deciding contrast; the gain from k to the next size up with a
  two-sided 95% interval; and Ef_S_edge and Ef_K_edge per k. Rule, per technology, on the arm that
  would ship: twenty seeds are recommended only if the gain from 5 to 20 seeds has an interval that
  excludes zero on the better side; otherwise the recommendation is the smallest k in (1, 3, 5, 10)
  whose gain from k to the next size up has an interval that includes zero.
benchmark: >-
  Arm C20 (experiment 666's recipe refitted with twenty fresh seeds on inputs rebuilt from today's
  ENS store); experiment 666's stored `solar.parquet` and experiment 742's arm IX file
  (`solar_smooth_weather_inputs.parquet`) as references; and the climatology that experiment 742's
  scorer builds, for the skill score of every file. For the four class (a) forecasts, the benchmark
  of the step measurement is the forecast's own control clock times, with observed power on the
  same rows beside it. For wind, arm WC20, with experiment 666's stored `wind.parquet` as a
  reference.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median, in points of capacity,
  by lead band (days 1, 2-3, 4-7, 8-14); q05-q95 coverage; tail shares above q99 and below q01;
  skill score against climatology; the step statistic S, experiment 742's step excess J, and the
  corner excess K of q05, q50, and q95 by knot clock time and lead regime, each as an excess over
  the control clock times, beside observed power's. Wind: overall CRPS over all half-hours, by
  lead band, with the same tails, coverage, and statistics.
---

**Status: planned; the maintainer's decisions are recorded, and fits wait for the script review.**
We are asking whether the five forecasts that ship to production before mid-December read their
weather forecast in a way that has no artificial jumps. The weather forecast is the ensemble of the
European Centre for Medium-Range Weather Forecasts (ECMWF ENS), which gives each weather variable
once every 3 hours up to 144 hours ahead and once every 6 hours after. Each forecast needs weather
for every half-hour, so the 3-hourly figures have to be spread over the half-hours. Holding each
figure flat over its 3-hour window makes the power forecast jump where two windows meet, which an
expert reader sees at once and does not believe. Production has its own way of spreading the
figures, which interpolates every variable in time. This plan checks which of the five forecasts
already use production's way, measures the jumps and bends in all five stored backtests, and plans a
refit of the one forecast that does not, the solar forecast. A second refit smooths the wind
forecast, whose bends at the ENS stamps the maintainer judged not acceptable for the first release.
Three checks that fit nothing have run already. Four of the five forecasts read weather identical,
to the last bit, to a rebuild with production's code. Only the solar forecast steps at the window
edges by more than 0.1 points of capacity on average. And the band calibration of the calibrated
backtest copies adds steps of its own where its lead bands change.

## Decisions made before any fit

**The maintainer made four decisions on 2026-12-04, before any fit, and this plan is amended to
carry them out.** Every fit still waits for the Opus review of the scripts and its fixes.

1. **Margin.** M = 0.03 points of capacity of overall daylight CRPS, absolute, for the solar
   contrast. With twenty seeds per arm, a solar forecast whose skill is truly unchanged comes out
   `supported` with probability 0.86 and `inconclusive` with probability 0.14.
2. **Visibility floor.** 0.1 points of capacity, accepted as proposed.
3. **Seed count.** Production serves twenty seeds for solar only if twenty clearly beat fewer. A
   seed-count curve, from the twenty seeds each arm already has, decides the recommendation by the
   rule in the front matter. The section on the seed-count curve below gives the method.
4. **Wind corners.** The corners of wind network S are not acceptable for the first release. A wind
   arm that interpolates each member's wind components smoothly through the stamps is added, and it
   faces the same margin M = 0.03.

**Example time series plots are part of the write-up, with the example days chosen by a rule
written now.** The maintainer asked for enough plots that a reader can judge by eye how smooth each
recipe's forecast is against observed power. The section on example plots below gives the rule and
the set of plots.

## The plan for the wind forecast

**Arm WS20 interpolates each ensemble member's wind components with a monotone cubic through the
stamps, then derives speed and direction.** Production interpolates the wind components linearly
between stamps, so the slope of every member's wind speed changes at each stamp, and the slope of
the forecast power changes with it. A piecewise cubic Hermite interpolating polynomial (PCHIP) has a
continuous first derivative, so the slope does not change at a stamp, and PCHIP does not overshoot
between two stamps. The steps of the wind arm are:

- **Stamp values.** For each run and member, the stamp values of the 10 m and 100 m wind speed and
  direction come from the stored member rows, where the half-hourly value at a stamp equals the
  ENS value. They are converted to the components u = speed x sin(direction) and v = speed x
  cos(direction). Experiment 615's member folder is empty, so the runs from 2025-06-17 to
  2026-06-15 are rebuilt from the ENS store with experiment 666's `build_run` first.
- **Interpolation.** One function, `interpolate_components`, takes one member's stamp times and
  component values and returns the half-hourly values. Arm WS20 implements the function with PCHIP;
  arm WC20 implements it with production's linear rule. If [experiment
  744](../00744-ens-half-hourly-interpolation-against-observed-weather/result.md) (choosing an
  interpolation per variable against observed weather) picks another method for wind, a third
  implementation of that one function is the only code that changes.
- **The 144-hour switch.** The stamps are 3-hourly to 144 hours after the 00Z run and 6-hourly
  after. PCHIP runs over the whole uneven stamp grid of a run at once, so the curve stays smooth
  through the switch, and its slope at each stamp is set from the actual spacing on each side.
- **Derived inputs.** Speed is the length of the interpolated (u, v), and direction comes from its
  angle; the physics-lite power and the member summaries follow as in experiment 666. Temperature
  stays on production's linear rule, so the two arms differ only in the wind components.
- **Unchanged.** Experiment 666's wind network S, its 12 monthly refits, 40 epochs, 62-day stopping
  window, optimiser, and idle mask.

**Arm WC20 rebuilds experiment 666's inputs with the same code path, so the two arms share every
step but the interpolation.** Phase W1 checks that WC20's rebuilt summaries equal experiment 666's
stored summaries to 1e-6, as phase W0 did for three runs.

**The wind margin is the solar margin unscaled, because both are scored in points of capacity.**
Wind's overall CRPS is about 4.36 points of capacity, so M = 0.03 is 0.7% of it, against 1.1% of
solar's daylight CRPS. The wind test is therefore stricter in relative terms.

**Twenty seeds per wind arm give a chance of `supported` similar to solar's, by a rough sizing.**
No stored wind contrast exists, so `e00745_wind_power.py` measured the seed noise of each recipe's
three-seed export from experiment 666's three stored seeds (all 27 ordered draws), then scaled the
wind figure by the ratio between experiment 743's measured solar standard error and the same
three-seed estimate for solar (a factor of 2.37, which carries the block part). The seed standard
deviation of the three-seed export's CRPS is 0.0076 points for wind and 0.0078 for solar. Three
seeds give that variance only two degrees of freedom, so the table is a sizing, not a measurement
(`wind_power_report.txt`).

| Seeds per wind arm | Standard error | One-sided 95% half-width | P(supported), true change 0 | P(supported), true change +0.01 |
|---:|---:|---:|---:|---:|
| 10 | 0.0139 | 0.0229 | 0.69 | 0.42 |
| 20 | 0.0099 | 0.0162 | 0.92 | 0.65 |
| 30 | 0.0080 | 0.0132 | 0.98 | 0.80 |

**The wind gate tests corners, and also checks that the smooth arm adds no steps.** WS20's corner
excess Ef_K at the stamps may keep at most 25% of WC20's plus the floor, at q05, q50, and q95 in
each regime, and so may its largest corner at one stamp. A limit of 25%, looser than solar's 10%,
allows for the slope changes that real weather puts at some stamps. WS20's step excess may not
exceed WC20's by more than the floor. The page also reports the change of slope against the mean
half-hourly change (2K/L), which is 1.74 for experiment 666's wind file in the 3-hourly regime.

## The seed-count curve

**Each arm's twenty seeds give the curve of skill against seed count with no new fits.** For each
of the 2,000 seed draws of the deciding interval, the scorer averages 50 random subsets of k
positions of the drawn indices into k-seed served forecasts, for k = 1, 3, 5, and 10, and keeps the
mean per-block CRPS sums; k = 20 is the draw itself. Pairing each seed draw with the 14-day block
draws gives a two-sided 95% interval on the gain from each size to the next. The page reports the
curve for every twenty-seed arm (C20, PM20, WC20, and WS20), with the step excess Ef_S_edge and the
corner excess Ef_K_edge of each k-seed forecast, because averaging fewer seeds may leave a forecast
rougher.

**The recommendation applies to the arm that would ship, by a rule fixed now.** Twenty seeds are
recommended only if the gain from 5 to 20 seeds has an interval wholly on the side of twenty.
Otherwise the recommendation is the smallest k in 1, 3, 5, and 10 whose gain from k to the next
size up has an interval that includes zero: adding seeds beyond that k is not shown to help.

## Example plots

**The example days are chosen by a rule written before any fit, from observed power and the ENS
forecast only.** `e00745_example_days.py` applies the rule and writes the chosen farm-days to a
private file. Only farm-days with every half-hour observed, and for wind none in experiment 210's
idle mask, are eligible, from 2025-11-01 to 2026-10-31. Seasons are December to February, March to
May, June to August, and September to November. Ties go to the earliest day, and a farm-day already
chosen is skipped in favour of the next candidate.

- **Solar, 12 days.** For each season, one clear day (the highest daily clear-sky index, which is
  observed energy over pvlib's clear-sky energy at the farm), one cloudy day (the lowest clear-sky
  index of at least 0.05, to leave out outages), and one broken-cloud day (the largest mean absolute
  half-hourly change in daylight, among days with a clear-sky index from 0.3 to 0.7).
- **Wind, 8 days.** One ramp up and one ramp down (the largest rise and fall of the 6-hour rolling
  mean of observed power within a day); one frontal passage (the largest 6-hour change in the
  ensemble-mean 100 m wind direction at leads of 24 to 48 hours, with an ensemble-mean 100 m speed
  of at least 6 m/s); one calm spell (the lowest daily mean of observed power); and, for each
  season, the day whose daily mean of observed power is closest to that season's median.

**Every example shows each arm's forecast and observed power at half-hourly resolution.**

- **Example days.** For each example day, the day-ahead forecast (the 12:00 UTC origin of the day
  before) of every arm: q50 as a line, the q10 to q90 band as a shade, and observed power as a black
  line. Solar shows arms C20, PM20, and PMw10, with experiment 666's stored file; wind shows arms
  WC20 and WS20.
- **Zoomed panels.** For each example day, 12 hours around 12:00 UTC (which holds the 09:00,
  12:00, and 15:00 UTC edges for solar and five stamps for wind), with the stamps marked and every
  half-hour drawn as a point. For wind, one more zoomed panel lies in the 6-hourly regime.
- **Full horizon.** One forecast per technology over all 14 days, from the origin of the first solar
  clear day and of the wind frontal passage, with the 144-hour switch marked.
- **Weather inputs.** For solar, the ensemble-mean shortwave of arm C (clear-sky index held flat)
  beside arm PM's (production's upsampler) on the clear and broken-cloud days of one season. For
  wind, the ensemble-mean 100 m speed of arm WC (linear components) beside arm WS's (PCHIP) on the
  frontal-passage day.

**The plots identify no generator.** The solar farms are labelled A to F and the wind farms A to C,
by a private mapping. Power is per unit of capacity. The axes carry hours of the day or days after
the origin, never a calendar date, and the surrounding text names only the season, month, and year.
Every mark sets `aria=False`. Colours come from `plotting.ocf_theme` and are checked with the
`dataviz` skill's palette check. Every SVG is run through `npx svgo@4 --multipass --precision=1
--final-newline`.

## Which forecasts already use production's interpolation

**Four of the five shipping forecasts read weather built by production's upsampler, and only the
solar forecast holds inputs flat inside a window.** Production's upsampler is
`ml_core.features._nwp._upsample_nwp_to_half_hourly`, which this page calls "production's methods".
The upsampler treats each variable by its kind. Shortwave keeps each window's mean with a clear-sky
index that is linear between window midpoints (`_resample_radiation`). Longwave follows a piecewise
cubic Hermite interpolating polynomial (PCHIP) through the window midpoints. Every other numeric
field is linear between the 3-hourly or 6-hourly stamps, with precipitation placed at the end of its
window, and the categorical precipitation type is carried forward. Each of the 51 ensemble members is
interpolated on its own before any mean or standard deviation is taken. The classes are (a)
production's methods throughout, (b) partly held flat, and (c) wholly held flat.

| Forecast | Ships | Class | How its weather is built | Evidence |
|---|---|---|---|---|
| Primary substation neural net v1 (16 Primaries) | Production PR 1707 (serve the v1 forecast), open | (a) | Member mean and standard deviation of 7 variables from `e00048_build_frames._half_hourly_rows`, which calls production's upsampler with the Primaries' coordinates; the bundle's `manifest.json` pins `ml_core` at `2c1bb51fe` | Rebuilt bit for bit at today's pin (below) |
| BSP and GSP lag networks (2 BSPs, 2 GSPs) | Before mid-December | (a) | The same functions, for the four nodes (`e00415_prep.py`, `e00633_nodes.py`) | Rebuilt bit for bit at today's pin (below) |
| Wind network S (3 wind farms) | Before mid-December | (a) | Member rows from production's `TabularFeatureEngineer`, which calls the upsampler; reads only wind speed, wind direction, and temperature, which the upsampler interpolates linearly | Summaries rebuilt bit for bit at today's pin (phase W0, below) |
| Solar network PLP (6 solar farms) | Before mid-December | (b) | Experiment 666's own spreading: the clear-sky index flat inside each window, and longwave, precipitation, humidity, and surface pressure held at the window's stamp value; temperature and wind speed linear; the daylight rule set by the window's mean sun height | Final-models page and experiment 742 |

**The weather tables of the Primary, BSP, and GSP forecasts equal a rebuild with today's `ml_core`
to the last bit.** `e00745_input_identity.py` rebuilt three ENS runs (one built from the archive in
October, one from a frame stored in October, and one built in November) at the 16 Primaries and the
4 nodes, with the `ml_core` that `pyproject.toml` pins today (`f9dcd2277`). Every one of the 157,248
value pairs per Primary run and 39,312 per node run was identical, and no key was missing on either
side (`input_identity_report.txt`). The final-models page's open question on how the 3-hourly steps
of the Primary forecast become half-hourly columns is therefore answered: by production's
upsampler.

**The pins and the build dates rule out a different upsampler in the stored frames.** Between the
bundle's pin (`2c1bb51fe`) and today's (`f9dcd2277`), `_nwp.py` changed only by adding
`_RESAMPLE_KEY_COLUMNS` and the check that refuses unrecognised columns (commit `84609f50d`), and by
docstrings; neither change moves a number. The radiation resampler merged into production on
2026-10-13 (production PR 1166), and the stored Primary and node frames were built on 2026-10-14
and 2026-10-16, after the merge. The rebuild agreeing to the last bit confirms the reading.

**The identity check covers research's strict radiation schedule, and the serving path is looser.**
The research builders call the upsampler with `strict_radiation_schedule` left at its default,
`True`, which raises on any radiation row at a lead time outside the ENS schedule, so every run the
check rebuilt had a full schedule. Production's `ens_summary.py` passes `False`, which logs the
fault and leaves that window's radiation null. The two paths agree on every run with a full
schedule and differ only on an off-schedule run, which the check does not exercise.

**Wind network S reads weather equal to a rebuild with today's `ml_core` to the last bit (phase
W0).** The final-models page says its weather is "interpolated as in experiments 310 and 430", whose
`extra_weather` held the extra variables flat; wind network S reads none of those extras. Experiment
615's member folder is empty, so `e00745_wind_identity.py` compares member summaries rather than
member rows. The script rebuilt one run from each era of member files (experiment 259's hindcast,
2025-03-03; experiment 615's members, 2026-01-05; and experiment 666's rebuilt members, 2026-08-03)
with experiment 666's `build_run`, summarised the members with experiment 666's `run_features`, and
compared the summaries with experiment 659's and experiment 666's stored `wind_features`. All 702
cases per farm and run matched, and the largest difference over 8,424 values per farm, run, and
store was zero (`wind_identity_report.txt`).

**The ENS store was rewritten on 2026-11-18, and the old builder no longer finds its folders.** The
back-fill to 2020-10-15 renamed each run's folder from `init_time=<date>%2000%3A00%3A00.000000` to
`init_time=<date>T00%3A00%3A00.000000Z`, so `e00048_build_frames.partition_path` points at folders
that no longer exist. `e00745_input_identity.py` replaces that function inside its own process. The
replacement names only 00Z runs, changes nothing on disk or for any other process, and leaves every
other builder that imports `partition_path` broken until the function itself is fixed. The
rewritten store gave identical numbers for the three runs checked.

## Where the stored forecasts jump or bend

**Only the solar forecast steps at the weather-window edges by more than 0.1 points of capacity on
average; every forecast built with production's methods bends at the interpolation's knots.** A
knot is a clock time at which the interpolation's pieces meet. A knot lies between the half-hour
ending at the knot and the half-hour ending 30 minutes later. `e00745_kinks.py` measures three
statistics at every knot of every forecast trajectory, and the same three on observed power at the
same series and valid times.

- **Step statistic S** ignores changes of slope. It extrapolates a straight line through the two
  half-hours before the knot and another through the two after, and asks whether each line misses
  the far side in opposite directions. A step of height h gives S = h. A change of slope at either
  half-hour next to the knot, a straight line, and a parabola give S = 0.
- **Step excess J** is experiment 742's statistic: the absolute change across the knot minus the
  mean absolute change across the neighbouring boundaries. A change of slope gives J of half the
  change, so J mixes steps with corners.
- **Corner excess K** is the mean absolute second difference of the two half-hours either side of
  the knot, minus the same one half-hour further out. A change of slope of c gives K = c/2.
- **Excess over the control clock times.** Each statistic is averaged over series, origins, and days
  at each clock time, and the mean over the control clock times is subtracted. The result, Ef for
  the forecast and Eo for observed power, shows what a clock time adds beyond an ordinary knot.
  Observed power cannot serve as the baseline of S directly, because its half-hourly noise gives
  S of about 3 points of capacity at every knot.
- **Units, rows, and regimes.** Values are divided by the series' capacity in
  `series_capacity.parquet` and given in points of capacity (percent), on valid times before
  2026-07-01. A knot is kept only where all six half-hours around it are present in both the
  forecast and observed power. The lead regime is 3-hourly when the whole stencil lies at or before
  144 hours after the 00Z run and 6-hourly when it lies at or after; the 18,788 Primary knots per
  output whose stencil straddles 144 hours are left out. Edges are the clock times that are
  multiples of the step, midpoints are halfway between, and every other half-hour boundary is a
  control. For the solar files, a knot is kept only when the sun is above the horizon both an hour
  before and an hour after it, which leaves out the knots near sunrise and sunset and the night
  (340,156 of 679,099 knots of arm IX).
- **Intervals and checks.** Intervals are 95% percentile intervals from 2,000 draws of origin days
  with replacement. A self-test gives S = J = 1 for a unit step; S = 0 and J = K = 0.5 for a change
  of slope at the knot; S = 0 for a change of slope 30 minutes either side; and S = J = K = 0 for a
  straight line, with S = K = 0 for a parabola.

**These numbers are pre-plan descriptive: `e00745_kinks.py` printed them before any fit, and its
revised code has not yet had its review.** The table gives the edge step excess Ef_S_edge (the mean
over the edge clock times) and the largest Ef_S at one edge clock time, for q50 in the 3-hourly
regime, from `kinks_report.txt`.

| Forecast (q50, 3-hourly) | Edge step excess Ef_S_edge [95% interval] | Largest at one edge clock time | Observed power's Eo_S there |
|---|---:|---:|---:|
| Primary substation neural net v1 (3-seed mean) | 0.039 [0.027, 0.050] | 0.390 at 09:00 | 0.474 |
| BSP lag network | 0.076 [0.059, 0.093] | 0.509 at 12:00 | 1.330 |
| GSP lag network | 0.057 [0.031, 0.081] | 0.293 at 09:00 | 0.076 |
| Wind network S | 0.083 [0.077, 0.088] | 0.117 at 15:00 | 0.330 |
| Solar network PLP, experiment 666 | 2.582 [2.370, 2.797] | 4.602 at 12:00 | 2.760 |
| Solar network PLP, experiment 742 arm IX | 0.155 [0.130, 0.181] | 0.302 at 15:00 | 1.509 |

- **Steps.** No class (a) forecast has an edge step excess above 0.1 points of capacity at q50 in
  either regime; the largest at any band is wind network S's q95 in the 3-hourly regime, 0.201
  [0.192, 0.211]. Experiment 666's solar file steps by 2.58 points on average at the edges and by
  4.60 at 12:00 UTC. Arm IX is at 0.155 in the 3-hourly regime and 0.089 in the 6-hourly regime,
  with its largest single clock time at 12:00 UTC in the 6-hourly regime (0.458).
- **The demand forecasts' largest steps are not at window edges.** Every clock time whose interval
  of Ef_S lies above zero and whose Ef_S reaches 0.1 points is listed in the report; the scan
  covers all 48 knots in both regimes. The features of the demand forecasts sit at 00:30 UTC,
  09:00 UTC, 05:30 UTC (GSPs only), and 22:30 and 23:30 UTC. None of the four is a weather window
  edge in both regimes, so none comes from the weather interpolation. The next paragraphs name each.
- **00:30 UTC is real demand.** In winter, observed Primary demand steps at the 00:30 UTC knot (S of
  4.28 points of capacity, J of 4.62), probably when night-rate heating switches on, and Primary
  substation neural net v1 follows with S of 2.12 and J of 2.61. The forecast's step there is
  smaller than observed power's in every demand file.
- **09:00 UTC is the age of the newest power lag.** The neural networks run at a native 09:00 UTC
  origin, and Primary substation neural net v1's newest lag is the 09:00 reading of the day before
  the origin day; the age of each lag therefore changes at the 09:00 clock time. The step at 09:00
  appears in the 6-hourly regime too, where 09:00 is a midpoint, so it is not a window edge. At the
  Primaries, observed power's own excess at 09:00 (0.47) is as large as the forecast's (0.39 to
  0.45), so the step is not shown to be an artefact there; at the GSPs, observed power shows 0.08
  against the forecast's 0.29.
- **05:30 UTC at the GSPs is the lag cap.** The BSP and GSP networks read lags up to a 3.5-hour cap
  before the 09:00 origin, so the newest power is the 05:30 reading of the origin day. The GSP
  forecast steps by 1.26 points at 05:30 UTC (3-hourly) and 1.16 (6-hourly), where observed power
  shows -0.69: an artefact of the lag cap, not of the weather.
- **22:30 and 23:30 UTC are the change of calendar date.** Primary substation neural net v1 reads a
  one-hot day of week, three Christmas columns, and three bank-holiday columns, which switch at the
  local date. If the date is taken from the end label of each half-hour, the first half-hour of a
  new local date ends at 23:00 UTC in summer and 00:00 UTC in winter, which puts the switch at the
  22:30 and 23:30 UTC knots. Experiment 741's v1 bundle sets its two previous-day CAMS irradiance
  columns to zero, and the measured file (experiment 677's
  `backtests/step5w_with_injected_sp1.parquet`) reads them. Both columns are constant over a day, so
  zeroing them can change a step only at the day boundary, never at a window edge. At the 00:00 UTC
  knot in winter, the forecast's mean absolute change is 2.22 points of capacity against observed
  power's 2.61, and its S is 0.07 against 0.35.
- **Wind network S has small steps at every 3-hourly stamp half-hour.** Its q95 shows an excess S
  of 0.13 to 0.28 points at each edge and at the knot 30 minutes before it, the signature of a
  one-half-hour spike at the stamp itself rather than a step. The size is between a tenth and a fifth
  of the forecast's mean half-hourly change at q95 (1.35 points). A probable cause is that the
  member wind speeds and the spread across members are not linear between stamps, although the wind
  components are; the measurement cannot show it.

**Every forecast built with production's methods bends at the stamps, and wind network S bends
most.** The corner excess Ef_K at the edges, q50 and 3-hourly, is 0.145 points of capacity for
Primary substation neural net v1, 0.140 for the BSPs, 0.368 for the GSPs, 0.564 for wind network S,
and 0.364 for arm IX. Twice the largest corner excess at one clock time is the change of slope; set
against the mean absolute half-hourly change next to the knot, the change of slope is 0.37 of it at
the Primaries, 0.32 at the BSPs, 0.55 at the GSPs, 0.23 for arm IX, and 1.74 for wind network S
(2.22 in the 6-hourly regime). At wind network S, 15.1% of edge knots (3-hourly) and 38.2% (6-hourly)
bend more sharply than the 95th percentile of its own control knots, against about 5% for observed
power; at the Primaries the share is 6.2%. Production's methods remove the steps but keep these
corners, because linear interpolation changes slope at every stamp. Removing the corners needs a
smoother method, which [experiment
744](../00744-ens-half-hourly-interpolation-against-observed-weather/result.md) (choosing an
interpolation per variable against observed weather) is planned to pick. This plan reports the
corners and gates only the steps. The private example charts in `kinks/example_plots/` show the
wind corners at the stamps and the Primary dip at 09:00 UTC on two origins.

**The calibrated copies add steps where experiment 683's lead bands change.** The walk-forward band
scale multiplies each quantile's distance from q50 by one factor per lead band (days 0 to 1, 1 to 3,
3 to 7, and 7 to 14), so q05 and q95 jump at leads of 24, 72, and 168 hours from the 12:00 UTC
origin; q50 is unchanged. The table gives the forecast's mean S at the knot before each boundary,
against the same clock time on the other days of the trajectory.

| Calibrated copy, band | S at 23.5 h | S at 71.5 h | S at 167.5 h | S at the same clock time, other days | Uncalibrated, largest of the three |
|---|---:|---:|---:|---:|---:|
| GSPs, q95 | 1.153 | 2.509 | 1.766 | 0.278 | 0.423 |
| GSPs, q05 | 1.056 | 2.350 | 1.150 | 0.215 | 0.452 |
| BSPs, q95 | 0.426 | 0.990 | 0.835 | 0.303 | 0.344 |
| Prevailing Primaries, q95 | 0.646 | 0.843 | 1.372 | 0.184 | 0.217 |
| Solar, q05 | 0.312 | 0.858 | 0.571 | 0.064 | 0.159 |
| Solar, q95 | 0.245 | 0.521 | 0.149 | 0.071 | 0.229 |

**Production applies no band calibration to any forecast today, so the steps are a risk for a port,
not a fault in production.** A read-only search of `nged-substation-forecast` at `343285dc3` found
no calibration or band-scaling code outside a docstring in `contracts/ml_schemas.py`; the one
forecasting package for these forecasts, `substation_demand_forecaster`, serves Primary substation
neural net v1, which the backtest leaves uncalibrated. The final-models page says the same. A port
of experiment 683's per-band scale would bring these steps into the served forecast.

**Under the earlier gate, arm IX would fail in all six cells, and the cause was the statistic, not
the daylight rule.** The earlier draft of this plan blamed arm IX's failure on its window-mean
daylight rule. That rule only adds dawn and dusk half-hours, which the night clamp then sets to
zero, so the rule cannot cause a step after sunrise. On the corrected rows, the earlier gate (J of
the forecast minus J of observed power, against 10% of experiment 666's) fails every band and
regime of arm IX on its largest single clock time, which is 06:00 UTC in all six cells: 0.29 and
0.66 points of capacity at q05 (3-hourly and 6-hourly), 0.83 and 1.03 at q50, and 0.69 and 0.80 at
q95, against limits of 0.13 to 0.44. The q50 6-hourly cell also fails on its mean (0.247 against
0.195). The 06:00 knots that remain lie on the morning ramp, where J counts the curvature of the
ramp as half a step. The step statistic finds no excess at 06:00 above the floor, and under the new
gate below arm IX passes all six cells.

## The plan for the solar forecast

**The fast path rebuilds every solar input with production's upsampler and sets the daylight rule at
each half-hour's own sun position.** Arm IX is not "production's methods", although its shortwave
is. Arm IX interpolates longwave and precipitation linearly through the window midpoints, where
production fits PCHIP through the midpoints for longwave and places precipitation at the window's
end. Arm IX also evaluates temperature and wind at the half-hour's midpoint, where production
evaluates every instantaneous variable at the half-hour's end label. Porting arm IX would mean
writing research-only interpolation code into production. The recipe of arm PM needs no new
interpolation code in production, because its inputs are the upsampler's own output.

- **Arm PM20 (headline).** For each run, the 51 members at the farm's H3 cell pass through
  `_upsample_nwp_to_half_hourly` with the farm's coordinates. Shortwave, temperature, 10 m wind speed
  (from the interpolated wind components), the physics-lite power, and the Faiman cell temperature
  are computed per member and summarised as mean and standard deviation. Relative humidity comes
  from the ensemble-mean temperature and dew point with the Magnus formula, as in experiment 666, so
  that only the interpolation changes. Longwave, precipitation, and surface pressure are ensemble
  means of the upsampler's output. A half-hour is a daylight half-hour, for training and for the
  gate inside the neural network, when the cosine of the solar zenith at its midpoint is positive.
  Twenty seeds, 100 to 119.
- **Arm PMw10 (secondary).** Arm PM's inputs with experiment 666's daylight rule (the window's mean
  cosine), seeds 100 to 109. PMw10 against PM20 shows how much of any change comes from the daylight
  rule rather than from the interpolation.
- **Arm C20.** Experiment 666's recipe, rebuilt from today's ENS store with experiment 666's code,
  seeds 100 to 119. Its two halves, seeds 100 to 109 and 110 to 119, form the placebo, which checks
  that the interval method holds the retraining noise. Arms PM20 and C20 share seed numbers, and the
  bootstrap draws the same seed indices in both, which is the design the margin's power analysis
  assumed.
- **Unchanged in every arm.** Experiment 666's network PLP (two layers of 64 units, a 3-component
  Gaussian mixture centred on the mean physics-lite power), its 4 quarterly refits, its 61-day
  early-stopping window and 20 epochs, its optimiser, and its night clamp at each half-hour's own sun
  position. Every arm computes the capacity divisor from today's cleaned power, so all three arms
  share it; the plan prints it beside experiment 666's stored divisor.

**The first step feeds production-method inputs through stored networks, which shows the change in
the steps with no retraining noise.** Phase S2 runs the arm PM and arm PMw inputs through experiment
743's ten stored arm I networks (shortwave already from production's upsampler) and experiment 742's
three stored arm IX networks, without refitting, as experiment 743's audit did. It reports S, J, and
K at q05, q50, and q95 by clock time, and the daylight CRPS. Phase S2 also runs the attribution that
the decision rule fixes: the arm PM inputs with shortwave alone replaced by experiment 743's
mean-preserving spline (`e00743_solar_inputs.py`), through the same networks. A step that falls
below the gate's limit when only shortwave changes comes from production's shortwave rescale, which
experiment 743 found leaves a bend in the clear-sky index at every window edge. The numbers of phase
S2 decide nothing else. If arm PM's inputs through the stored networks leave a step that the
attribution does not explain, the session stops and finds the input that steps, with experiment
742's input edge table, before any fit.

### Skill, and what "no skill loss" means here

**"No skill loss" needs a margin, because no experiment can show a change of exactly zero; the
maintainer chose M = 0.03 points of capacity from the three options below.** A refit of experiment
666's recipe with new seeds already moves the served forecast's daylight CRPS. The margin is
absolute, in points of capacity of overall daylight CRPS, and is written into the decision rule
before any fit. Only the deciding contrast, PM20 minus C20 in overall daylight CRPS, sets the
verdict, so it is tested alone and one-sided at 95%.

**Experiment 743's stored arms give the expected interval: a one-sided 95% half-width of 0.024
points of capacity with ten seeds per arm and 0.018 with twenty.** `e00745_power.py` fitted nothing.
It read experiment 743's ten seeds of arm I (production's shortwave, other inputs held flat) and of
arm S (a spline of the clear-sky index), recomputed the served ten-seed forecasts on the 502,266
headline daylight rows, and bootstrapped S10 minus I10 as the plan's scorer will (400 seed draws
with the same indices in both arms, paired with 40,000 draws of the 18 blocks of 14 days). The
recomputed change is +0.0034 points of capacity, equal to the stored exports', and the bootstrap
mean is +0.0037. Most of the noise is retraining: the block part has a standard deviation of
0.0058 points and the seed part 0.0132 (corrected by n/(n-1) for drawing with replacement). Halving
the seed variance for twenty seeds gives the table (`power_report.txt`). Drawing the two arms' seeds
independently widens each half-width by about 0.001 points.

| Seeds per arm | Standard error | One-sided 95% half-width | Two-sided 95% half-width |
|---:|---:|---:|---:|
| 10 | 0.0144 | 0.0237 | 0.0283 |
| 20 | 0.0110 | 0.0181 | 0.0216 |

**The three margin options differ mainly in how often a truly unchanged forecast comes out
`inconclusive`.** The probabilities assume a normal sampling distribution with the standard errors
above, and they hold only as far as arm PM's retraining noise matches experiment 743's arms, which
changed shortwave alone. For scale, the overall daylight CRPS is about 2.7 points of capacity, and
experiment 743's guard against a loss was 0.02 points.

| Margin M | Share of daylight CRPS | True change 0: P(supported), P(inconclusive), P(refuted) | True change +0.01: P(supported), P(inconclusive), P(refuted) | P(supported) at true 0 with ten seeds |
|---:|---:|---|---|---:|
| 0.02 | 0.7% | 0.57, 0.43, 0.00 | 0.23, 0.76, 0.005 | 0.40 |
| 0.03 | 1.1% | 0.86, 0.14, 0.00 | 0.57, 0.43, 0.00 | 0.67 |
| 0.05 | 1.9% | 1.00, 0.002, 0.00 | 0.98, 0.02, 0.00 | 0.97 |

**Twenty seeds per deciding arm replace the earlier conditional extension.** The extension added
ten seeds only when the first interval was too wide, which is a second look at the data with no
correction for it. Fitting twenty seeds for arms PM and C from the start gives one look, a one-sided
5% error rate that holds, and the narrower interval in the table, for 0.8 GPU-process-hours more
than ten seeds.

**The secondary contrasts sit outside the deciding test and only separate `supported` from `partly
supported`.** The normalised MAE of the median overall and the daylight CRPS in each of the 4 lead
bands each get a two-sided 99% interval (Bonferroni over the five). Each is compared with M scaled
by arm C20's own ratio of that metric to its overall daylight CRPS, so a band whose CRPS is twice
the average gets twice the margin. PMw10's contrasts and the placebo decide nothing beyond rule
(b).

**Every interval is centred on the point estimate.** Drawing seeds with replacement repeats some
seeds in a draw, which makes a drawn served forecast slightly less averaged than the real one, so
the mean of the resamples can sit off the point estimate (+0.0037 against +0.0034 above). The scorer
reports the resamples' mean and builds each end from the point estimate plus the distance of the
percentile from that mean.

**The step gate measures each forecast against its own control clock times, with two floors.** At
each of q05, q50, and q95, and in each lead regime, arm PM20's edge step excess may keep at most 10%
of arm C20's plus a floor, and so may its largest excess at one edge clock time. The floor is the
largest of three quantities.

- **Visibility floor, 0.1 points of capacity.** A mean step of 0.1 points is about 2% of the
  4.6-point step that experiment 666's file shows at 12:00 UTC, and about 2% of the solar forecast's
  mean half-hourly change at the edges (4.4 points at q50). The value is a judgement, and the
  maintainer may set another.
- **Origin noise.** The half-width of arm PM20's own 95% interval from origin-day draws.
- **Seed noise.** The difference in edge step excess between arm C20's two ten-seed halves.

**A step that remains only because of production's own shortwave rescale or the night clamp is a
production finding, not a refutation.** The attribution rule in the front matter fixes the test
before any fit: phase S2 replaces only shortwave with experiment 743's spline, and a failing clock
time near sunrise or sunset at any farm is put down to the clamp. The corner excess is reported at
every knot and gates nothing.

### Standing practices this experiment follows

- **Cleaned data:** training targets and scoring truth drop the half-hours that `substation_zero`
  flags, with the count per refit reported.
- **The D15 and D18 cut** applies to Primary scoring only, and no Primary forecast is scored here.
- **The load-shift four-scenario rule** applies to experiments that score demand forecasts, and none
  is scored or refitted here. A later demand refit for corners, after experiment 744, would score
  the four scenarios.
- **Saved models:** every fitted network's state file and per-epoch loss history go to
  `data/ml-experiments/00745-*/fits/<arm>/`, never to git.
- **Held-out months:** no valid time on or after 2026-07-01 enters a score; the fourth refit is
  fitted for the deliverable export only.
- **Origin-time weather:** the solar inputs come from the 00Z run of the origin day, which the
  scripts assert row by row, with leads from 12 to 347.5 hours.
- **Losses:** one plot per arm of the training and stopping-window losses, second refit, seed 100.
- **Forecast plots:** the example plots set out above, with farm labels anonymised and no dates.
- **Tails and cost:** q01, q05, q95, and q99 coverage and pinball loss are reported; the
  avoidable-curtailment cost is not, because no curtailment rule exists for the metered solar farms.
- **Advice followed:** seeds resampled jointly with 14-day blocks (experiment 743), the export-level
  estimand, every window-held input interpolated (experiments 742 and 743), and the input edge table
  before any refit (experiment 742). One departure: experiment 742's placebo mixed a capacity drift
  into retraining noise, so every arm here shares one freshly computed divisor.

## Primaries, BSPs, and GSPs: measurement only

**The three class (a) demand forecasts need no retrain on the fast path, because their inputs are
already production's and their stored backtests show no window-edge step above the visibility
floor.**
Primary substation neural net v1 ships today, so its measurement above is this experiment's whole
answer for that forecast: steps at 00:30, 09:00, and the change of date, none from the weather, and
corners at the stamps of about a third of the forecast's mean half-hourly change. None of the
three is refitted unless experiment 744 picks a smoother method that changes their inputs, which
would be a later experiment. Wind network S, whose inputs are also production's, bends at the
stamps by more than its mean half-hourly change, and the wind plan above refits it.

## Order, compute, and schedule

**The phases run in shipping order, one GPU process at a time on cores 0 to 7.** The solar figures
come from the time logs of experiment 742 (37.7 seconds per fit for 12 fits) and experiment 743 (34.7
seconds per fit for 40 fits). The wind figures come from experiment 666's wind logs (36 fits, about
44 seconds per fit). The conditional rows give the cost of a refit with the same design if
experiment 744 later asks for one; they come from experiments 666, 669, and 677 and are rough.

| Phase | Forecast | Work | Device | Estimate |
|---|---|---|---|---|
| Done | Primaries, BSPs, GSPs | Input identity check, step and corner measurement | CPU | Done |
| Done (W0) | Wind | Rebuild 3 runs, compare member summaries with experiments 659 and 666 | CPU | Done |
| Done | Solar | Power analysis on experiment 743's stored arms | CPU | Done |
| S0 | Solar | Rebuild arm C inputs from today's store, compare with experiment 666's stored inputs to 1e-6; build arm PM and PMw inputs; plot the inputs on example days | CPU | About 20 minutes |
| S1 | Solar | Code review, then a one-epoch smoke test of every arm on the real files | GPU | About 0.05 GPU-process-hours |
| S2 | Solar | Prediction-only check and shortwave attribution through 13 stored networks | GPU | About 0.03 GPU-process-hours |
| S3 | Solar | Fits: (20 + 20 + 10 seeds) x 4 refits = 200 fits | GPU | About 2.0 GPU-process-hours |
| S4 | Solar | Exports, scoring with the joint bootstrap and the seed-count curve, S, J, and K, charts | CPU | About 1 hour |
| Done | Wind | Seed sizing from experiment 666's three stored seeds | CPU | Done |
| W1 | Wind | Rebuild experiment 615's runs from the ENS store; build WC and WS member summaries; check WC against experiment 666's stored summaries to 1e-6; plot the inputs | CPU | To be timed on one month first |
| W2 | Wind | Code review, then a one-epoch smoke test of both arms | GPU | About 0.05 GPU-process-hours |
| W3 | Wind | Fits: (20 + 20 seeds) x 12 refits = 480 fits | GPU | About 5.9 GPU-process-hours |
| W4 | Wind | Exports, scoring, the seed-count curve, S and K, charts | CPU | About 1 hour |
| Done | Both | Example days chosen by the rule, before any fit | CPU | Minutes |
| Conditional | BSPs and GSPs | 3 arms x 10 seeds, both groups | GPU | About 30 GPU-process-hours |
| Conditional | Primaries | 3 arms x 12 monthly refits x 10 seeds | GPU | About 25 GPU-process-hours |

**The plan needs about 8.0 GPU-process-hours, 2.1 for solar and 5.9 for wind, and the stop line
is 10.** Running solar and wind as two GPU processes at once would take about 6 hours of wall time.
Each phase writes its device, start, and end to `time_log.csv`. The session sends the manager a
"fits starting" line before phases S3 and W3, and starts no fit until the Opus script review is back
and its fixes are applied.

**The scorer fits in memory without chunking rows.** One arm's per-seed quantiles on the headline
rows take 20 seeds x 502,266 rows x 11 levels in 64-bit floats, about 0.9 GB, so the three arms take
about 2.7 GB. The power analysis held two ten-seed arms at about 2.4 GB resident. The scorer
computes one of its 2,000 seed draws at a time, keeps only that draw's per-block sums, and runs
under `systemd-run` with a 16 GB cap and no swap.

## Deliverables

- **Solar export.** `solar_production_interp.parquet`, in the layout of `solar.parquet` (the same
  columns, types, row order, and 1,471,680 rows, quantiles in MW, night clamp applied), written to
  the backtest folder with a notes file like experiment 742's, only if the verdict is `supported` or
  `partly supported`.
- **Wind export.** `wind_smooth_components.parquet`, arm WS20's served forecast in the layout of
  experiment 666's `wind.parquet`, with a notes file, only if the wind verdict is `supported` or
  `partly supported`.
- **Seed-count recommendation.** For each technology, the seed count that the rule recommends, with
  the curve, its intervals, and the step and corner excess per seed count.
- **No calibrated solar copy with experiment 683's per-band scale.** A calibrated copy ships only if
  its band scale varies smoothly with lead. One option, not built here, makes the scale linear in
  lead between the band centres (12, 48, 120, and 252 hours from the origin) and constant outside
  them, which removes the steps at 24, 72, and 168 hours.
- **Recipe for production, per forecast.**
    - **Primary substation neural net v1, and the BSP and GSP networks:** call
      `_upsample_nwp_to_half_hourly` on each member with the series' coordinates, derive 10 m wind
      speed per member from the interpolated components, then take the mean and the population
      standard deviation. The bundle README of experiment 727, which production PR 1707 reads,
      already states this recipe for the Primaries.
    - **Wind network S:** if the verdict allows it, arm WS's recipe: each member's wind components
      interpolated by `interpolate_components` (PCHIP through the stamps), speed and direction
      derived after, and the mean and standard deviation over members. Otherwise the member rows of
      production's `TabularFeatureEngineer`, summarised the same way.
    - **Solar network PLP:** arm PM's recipe above, if the verdict allows it.
- **Production changes each forecast would need, named here and made only in
  `nged-substation-forecast` under human review.**
    - **Wind:** a PCHIP interpolation of the wind components in place of production's linear rule,
      for wind only, if the verdict allows it. The change sits in the wind feature step, not in
      `_upsample_nwp_to_half_hourly`, so the demand forecasts keep their inputs.
    - **Primaries, BSPs, and GSPs:** none to the interpolation. A port of experiment 683's
      band calibration to any of them would add the steps measured above; a smooth-in-lead scale
      would not.
    - **Solar:** no interpolation code. The port needs a solar feature step that runs on the
      upsampler's member output and computes, per member, the physics-lite power and the Faiman cell
      temperature, and from the ensemble means the Magnus relative humidity. It also needs the sun's
      elevation and azimuth at the half-hour's midpoint, the daylight rule at each half-hour's own
      sun position, the member summaries, and the network.
    - **One sun-position function for solar.** Production computes the sun's position twice:
      `ml_core.features._radiation._half_hour_clear_sky` uses an approximate formula (declination
      and equation of time from a Fourier series, no refraction, two samples 7.5 and 22.5 minutes
      before the end label), and `substation_demand_forecaster.features.sun_columns` uses pvlib's
      solar position algorithm with refraction at the half-hour's midpoint. Research's night clamp
      and daylight rule use pvlib's apparent zenith. Near sunrise and sunset the two can disagree on
      whether the sun is up, so the clear-sky shape of the shortwave input and the daylight rule can
      disagree. The solar port should use one function for the shortwave clear-sky shape, the sun
      inputs, the daylight rule, and the night clamp.

## Open risks

- **Corners stay in the demand forecasts and the solar forecast.** Production's linear
  interpolation bends every forecast at the stamps. Only the wind arm removes the bends here; for
  the others, only experiment 744 and a later refit can remove them.
- **The wind sizing is rough.** It rests on three seeds per recipe and a calibration factor borrowed
  from solar. If the wind arms' retraining noise is larger, `inconclusive` becomes more likely, and
  the placebo shows it.
- **A smooth wind curve can move the forecast between stamps.** PCHIP keeps every stamp value, but
  between stamps the member speeds differ from the linear arm's, most where the wind turns quickly.
  The CRPS contrast tests whether that difference loses skill.
- **Fewer seeds may look rougher.** The seed-count curve reports the step and corner excess per seed
  count, so a recommendation of fewer seeds comes with its smoothness.
- **The power analysis rests on another experiment's arms.** Experiment 743's arms changed only
  shortwave. If arm PM's retraining noise is larger, the interval is wider than the table says, and
  the placebo shows it.
- **The daylight rule confounds arm PM.** Arm PM changes the rows the network trains on at dawn and
  dusk as well as the interpolation. Arm PMw separates the two, but arm PMw is secondary.
- **Production's shortwave rescale may leave a step.** Arm IX, whose shortwave is production's,
  still steps by 0.46 points of capacity at 12:00 UTC in the 6-hourly regime at q50, below its gate
  limit of 0.49. Arm PM may show the same; the attribution in phase S2 decides whether such a step
  is a production finding.
- **Precipitation placed at the window's end shifts it half a window late.** Precipitation is a weak
  input to the solar forecast, but experiment 744 may change the rule.
- **The ENS store was rewritten.** Arm C's inputs are rebuilt from today's store and compared with
  experiment 666's; any difference makes the rebuilt inputs the control for every arm, and the page
  reports it.
- **The step and corner statistics have not had their code review.** `e00745_kinks.py` goes through
  the same Sonnet review as the fit code, and the numbers above are re-printed after any fix.
- **The demand corner figures rest on a 3-seed backtest.** Primary substation neural net v1's
  backtest averages three seeds, as its production bundle does. The solar backtest of experiment
  666 averages three seeds (0, 1, and 2); production has no solar forecaster yet, and the
  seed-count curve sets the recommendation.

## Method

- **Architecture.** Solar network PLP of [experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md), unchanged: 18 inputs
  (the member mean and standard deviation of shortwave, air temperature, 10 m wind speed, the
  physics-lite power, and the Faiman cell temperature; the ensemble means of relative humidity,
  longwave, precipitation, and surface pressure; the sun's elevation and the sine and cosine of its
  azimuth; and the lead from the 00Z run), two hidden layers of 64 GELU units, and a 3-component
  Gaussian mixture over power as a fraction of capacity, centred on the mean physics-lite power,
  with 11 quantiles read by 40 bisection steps, clamped, and sorted. The neural network forecasts
  only daylight half-hours. Every weather value comes from the 00Z ENS run of the origin day.
- **Arm differences.** Arm C: experiment 666's spreading and window-mean daylight rule. Arm PM:
  production's upsampler for every input and a half-hour daylight rule. Arm PMw: production's
  upsampler with the window-mean daylight rule.
- **Training regime.** Quarterly refits on 2025-11-01, 2026-02-01, 2026-05-01, and 2026-08-01, on
  the 6 metered solar farms pooled, with ENS runs from 2024-04-01. Valid times before the day before
  each refit train the network, and the last 61 days serve for early stopping. AdamW, learning rate
  0.002, batch 2,048, weight decay 0.0001, 20 epochs, and the epoch with the lowest stopping-window
  negative log-likelihood kept. Twenty seeds for arms C and PM and ten for arm PMw; 200 fits; about
  2.0 GPU-process-hours. No pre-training and no synthetic data.
- **Measurement.** Daylight half-hours with valid times from 2025-11-01 to before 2026-07-01,
  against cleaned observed power divided by the production effective capacity. Daylight CRPS over
  the 11 quantiles and the normalised MAE of the median, in points of capacity, by lead band; the
  twenty-seed served forecast as the estimand; the deciding contrast one-sided at 95% from 40,000
  joint draws of 14-day origin blocks and seeds, centred on the point estimate; the absolute margin
  M; the step gate on S at q05, q50, and q95 in both lead regimes; climatology as experiment 742
  builds it.
- **Wind.** Wind network S of experiment 666, unchanged: the member mean and standard deviation of
  the 10 m and 100 m wind speed, the sine and cosine of the 100 m direction, air temperature, and
  the physics-lite power (a cubic power curve of the 100 m speed between cut-in at 3 m/s and rated
  at 12 m/s, zero from 25 m/s), with the lead; 12 monthly refits from 2025-11-01, 40 epochs, a
  62-day stopping window, and experiment 210's idle mask. Arm WC: production's linear components.
  Arm WS: PCHIP components through the stamps. Twenty seeds per arm; 480 fits; about 5.9
  GPU-process-hours. Measurement on every half-hour with a valid time from 2025-11-01 to before
  2026-07-01, the margin M = 0.03, and the corner gate on K.

## Files

- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_kinks.py`: measures
  the step statistic S, the step excess J, and the corner excess K of q05, q50, and q95 in every
  stored backtest file, the calibrated copies included, and in observed power on the same rows, by
  clock time and lead regime, with origin-day intervals, the lead-band boundary table, the corner
  shares, the gate check on arm IX, and a self-test; pre-plan descriptive. Reads the backtest folder
  and experiment 677's `backtests/step5w_with_injected_sp1.parquet`; writes `kinks/kink_summary.csv`,
  `kinks/kink_profiles.csv`, `kinks/corner_shares.csv`, `kinks/band_boundaries.csv`, and
  `kinks/day_boundary.csv`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_example_plots.py`:
  draws q05, q50, q95, and observed power for the first series of six forecasts on two origins, with
  the stamps marked, as private PNG files in `kinks/example_plots/`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_power.py`: the power
  analysis of the deciding contrast on experiment 743's stored ten-seed arms. Imports experiments
  666, 742, and 743.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_input_identity.py`:
  rebuilds three ENS runs of the Primary and node weather summaries with today's `ml_core` and
  compares them with the stored tables of experiments 607 and 633. Imports experiments 48, 87, 397,
  and 415.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_wind_identity.py`:
  rebuilds three runs of the wind member rows with today's `ml_core` and compares their summaries
  with experiments 659's and 666's `wind_features` (phase W0). Imports experiment 666.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_wind_power.py`: sizes
  the wind arms' seed count from experiment 666's three stored wind and solar seeds, calibrated to
  experiment 743's measured solar standard error. Imports experiment 666.
- `data/ml-experiments/backtest_year_2025-11_to_2026-10/`: the five backtest files, the four
  calibrated copies, experiment 742's `solar_smooth_weather_inputs.parquet`, the ground-truth files,
  and `series_capacity.parquet`; read only.
- `data/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/`: `kinks_report.txt`,
  `power_report.txt`, `wind_power_report.txt`, `input_identity_report.txt`, and
  `wind_identity_report.txt`, the printed
  reports that this page quotes.
- Planned: `e00745_solar_inputs.py` (phase S0), `e00745_predict_only.py` (S2),
  `e00745_solar_fit.py` (S3, built on experiment 742's fit code), `e00745_export.py`,
  `e00745_score.py` (S4 and W4, with the seed-count curve), `e00745_example_days.py` (the example
  days, before any fit), `e00745_wind_inputs.py` (W1, holding `interpolate_components`),
  `e00745_wind_fit.py` (W3, built on experiment 666's wind fit code), and `e00745_charts.py`, with
  their outputs under
  `data/ml-experiments/00745-*/`.
