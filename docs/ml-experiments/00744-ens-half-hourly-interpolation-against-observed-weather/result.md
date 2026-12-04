---
id: "00744"
slug: ens-half-hourly-interpolation-against-observed-weather
title: >-
  Which way of turning each ECMWF ENS weather variable from its native 3-hourly or 6-hourly steps
  into half-hours is most like real weather, judged against observed and reanalysed weather alone?
theme: weather-products-and-blending
also_relevant_to:
  - production-reference-and-best-guess
  - generator-forecasting
  - demand-inputs
status: finished
kind: other
date: 2026-12-04
size: >-
  Anything else. (1) Stores private Parquet tables of per-day and per-run error sums and a sample
  of interpolated half-hourly series in the data folder only; no neural network, XGBoost model, or
  other table is fitted. (2) More than one design would test the hypothesis (a different truth per
  variable, different smoothness statistics, a learned interpolator), so the truths, statistics,
  gates, and references are fixed below before any method is run on data. (3) Spans production's
  resampler in the pinned `ml_core` and experiment 743's mean-preserving spline, which this folder
  imports; the methods and diagnostics live in this folder (`e00744_interp.py`), which steps 2 and
  3 of the agreed sequence import with this folder on `PYTHONPATH`. (4) Touches no serving path and
  no degradation rule. (5) Changes no contract. Reviews: an Opus plan review (done), a fresh Opus
  code review before the first number, an Opus check of the shortwave result, a write-up review,
  and a prose review.
hypothesis: >-
  For every group of ECMWF ENS variables that the shipping forecasts read (shortwave, longwave,
  precipitation, 2 m temperature, 2 m dew point, wind at 10 m, wind at 100 m, and surface
  pressure), at least one interpolation method from native steps to half-hours passes four gates
  fixed below: the method puts no step and no corner at the times where its pieces join (G1), the
  method's error against observed or reanalysed weather is within 1% of production's (G2), the
  method breaks no physical bound (G3), and, for a period mean, the method keeps each native
  window's mean (G4).
prediction: >-
  Written before any method is run on data. (1) Shortwave: production's method (SW-P) fails G1 on
  the corner statistic S2, because its clear-sky index is linear between window midpoints, while
  its step statistic S1 is small (experiment 743 measured its input step excess at 0.78% of the
  daylight standard deviation). The mean-preserving spline (SW-S) and the smooth rescale (SW-R)
  pass all four gates, with a mean absolute error against CAMS hourly and SARAH-3 half-hourly
  within -3% to +1% of production's (best guess -1%). PCHIP of the index with no rescale (SW-H)
  fails G4. (2) Longwave: production's PCHIP (LW-P) passes all four gates and stays the recipe;
  the mean-preserving spline on raw longwave (LW-S) also passes and is within ±1% of LW-P. (3)
  Precipitation: production's end-anchored linear rate (PR-P) fails G1 and G4 and shows a timing
  shift of about +90 minutes at 3-hourly steps and +180 minutes at 6-hourly steps; the
  non-negative mean-keeping curve (PR-M) passes all four gates and keeps dry windows dry, with a
  mean absolute error 5% to 15% below production's against ERA5 hourly precipitation. (4)
  Temperature, dew point, wind, and surface pressure: production's linear interpolation fails G1
  on S2 by construction; PCHIP (IN-H) and modified Akima (IN-A) pass G1; their mean absolute error
  is within ±1% of linear's at 3-hourly steps and between -2% and +1% at 6-hourly steps, so
  neither is reliably more accurate (the wind-interpolation study's station check found linear
  slightly better at day 7). IN-H is the recipe for these groups, because IN-A can overshoot and
  break the dew-point bound. (5) The predicted verdict is `supported`.
decision_rule: >-
  Fixed before any method is run on data; G1, the instantaneous candidates, and the recipe rule
  amended on 2026-12-04, after smoke-test numbers and before any number of the full run (see
  "Amendments made after the smoke tests", "G1 pooled against pooled", and "Deviations from the
  plan"). GATES. G1, smoothness
  (point estimates, in each step regime): S1, the step excess, and S2, the corner excess, are each a
  method's mean excess per knot over the truth's mean excess at the same knots, in the variable's
  unit. The allowance is 10% of the step-hold reference's S1, or 25% of the linear reference's S2,
  each pooled over every knot of the reference's own knot set (the hold's window edges; the linear
  reference's joins), per truth (Test 1) or series (Test 2), group, and regime. A method passes when
  its S1 and S2, each pooled over its gated knot hours (the knot hours of the method's own joins
  and of production's joins that hold at least 200 knots, weighted by knots), are at most the
  allowance in every cell (truth or series, group, regime, statistic) (the pooled rule, amended on
  2026-12-04 after the smoke numbers had been seen: it replaces a comparison of every single knot
  hour with the pooled allowance). The worst single knot hour's excess over allowance is printed for
  every method as a diagnostic and gates nothing. Other knot hours are reported, not gated. G1 is
  checked on Test 1 at each truth's own resolution, and on Test 2's half-hourly ensemble mean,
  ensemble standard deviation, and member 0, where the truth's excess is taken as zero. Every method
  is gated, the two references included. A cell (truth or series, group, regime, statistic) is
  gated only if the reference's pooled excess is positive and its 95% block-bootstrap interval
  excludes zero (blocks of calendar months in Test 1, whose stored sums are monthly, and of 14 days
  in Test 2). Otherwise the reference shows no feature beyond the truth's own to remove, so the
  cell is not gated, is counted as not applicable, and is printed in its own table with each
  method's excess; G1 then needs at least one gated cell per truth or series and regime across the
  remaining statistics (amended on 2026-12-04, after the smoke value was seen). Where Test 1 and
  Test 2 disagree on G1, Test 2, which uses real forecasts, decides, and the report prints both
  results and which one decided. Shortwave's S1 and S2 are gated on the clear-sky index, at
  knots where the sun is at least 10 degrees above the horizon at every half-hour of the knot's
  stencil; shortwave in W/m2 is reported, not gated, in daylight (window clear-sky mean at least 20
  W/m2). Precipitation is checked only at knots inside wet stretches (runs of windows each with a
  native mean of at least 0.05 mm/h). G2, accuracy (intervals): on Test 1, against each primary
  truth of the group and in each step regime, the upper end of the Bonferroni interval of the
  method's mean absolute error minus production's is below +1% of production's mean absolute error.
  G3, physical bounds: no more half-hours outside a hard bound than production has, and fewer than
  0.01% of half-hours; for shortwave, the share of daylight half-hours with a clear-sky index above
  1.5 no more than 0.1 percentage points above production's. G4, mean keeping (period means only):
  the root-mean-square difference between a rebuilt window's mean and the native mean is at most
  0.5% of the mean native window value (daylight windows for shortwave, wet windows for
  precipitation, all windows for longwave). The roughness ratio R is reported and not gated.
  CONTRASTS. Each candidate minus production, mean absolute error, Test 1, per primary truth and
  step regime: shortwave SW-H, SW-S, and SW-R x 2 regimes x 2 truths (12); longwave LW-S x 2 (2);
  precipitation PR-M x 2 (2); temperature, dew point, 10 m wind speed, 100 m wind speed, and surface
  pressure, each IN-H, IN-A, and IN-C x 2 (6 each, 30): 46 contrasts, each interval at 99.891%
  (Bonferroni, 100 x (1 - 0.05 / 46)) with 100,000 resamples. Methods that fail a gate by
  construction (SW-L, LW-L, PR-L) are descriptive rows outside the family. Test 2 repeats the 46
  contrasts at its short-lead bands (12 to 84 h, and 150 to 198 h) as a second family at the same
  level. Intervals resample whole blocks (7 days in Test 1, 4 consecutive weekly runs in Test 2)
  with every point of a block drawn together, from block totals of the paired difference and block
  row counts; 14-day and 8-run blocks are a sensitivity row outside the family. RECIPE CHOICE. A
  group's recipe passes all four gates. If production's method passes all four, production's method
  stays unless another passing method's upper interval end is below -1%. Otherwise the recipe is the
  passing method with the lowest Test 1 mean absolute error, summed over the two regimes, on the
  group's first primary truth; methods whose paired interval against that method includes zero are
  tied, and a tie goes to the simpler method in the order linear, PCHIP, modified Akima, cubic
  spline or smooth rescale, mean-preserving spline. For precipitation, G4 decides: among methods
  passing G1, G2, and G3, the method with the smallest window-mean error wins. Temperature and dew
  point take one method between them, applied to temperature and to the dew-point depression, and
  that method must pass the gates of both groups. If no method passes all four gates, the
  recommended method is the one passing G2, G3, and G4 with the smallest pooled G1 excess over
  allowance, reported with the factor by which it fails G1 (for the temperature and dew-point pair,
  the maximum over the two groups), and the group caps the verdict at partly supported; if no
  candidate passes G2, G3, and G4, or none has a smaller factor than production's, production's
  method is kept for step 2 and no factor is printed. Test 2 confirms: if the lower end of the
  Bonferroni interval of the recipe's mean absolute error minus production's, at either short-lead
  band, is above +1% of
  production's against the group's first primary truth, the group is marked "conflict" and goes to
  the maintainer. Primary truths: shortwave, CAMS hourly and SARAH-3 half-hourly (15-minute CAMS
  replaces SARAH-3 if it lands before the run, and SARAH-3 becomes secondary); longwave,
  precipitation, 100 m wind, and surface pressure, ERA5 hourly; temperature, dew point, and 10 m
  wind speed, MIDAS Open hourly stations. VERDICT MAPPING, first match: (a) a method read truth from
  the scored period, or a run's interpolation read another run: `invalid`; (b) no shortwave method,
  production's included, passes all four gates: `refuted`; (c) all eight groups have a recipe
  passing all four gates and none is marked "conflict": `supported`; (d) every other case: `partly
  supported`, with the groups that failed and why. The verdict names each group's recipe.
benchmark: >-
  Production's upsampler in the pinned `ml_core` (`_upsample_nwp_to_half_hourly` with
  `_resample_radiation`), run unchanged on the same windows. Three descriptive rows sit beside it:
  the step-hold reference (each window's value held flat) and the linear reference of each kind,
  which anchor G1; and the input recipes the shipping networks were trained on (solar network PLP's
  cosine-zenith shortwave with stamp-held longwave, precipitation, pressure, and humidity; wind
  network S's production-linear wind and temperature; and the Primary, BSP, and GSP summaries built
  with production's upsampler at the build-time `ml_core`).
row_set_id: none
metric: >-
  Mean absolute error and root-mean-square error against each truth at the truth's own resolution
  (W/m2, mm/h, degrees C, m/s, hPa); window-mean error; counts of values outside physical bounds;
  the step excess S1 and corner excess S2 by knot hour; the roughness ratio R (reported, not
  gated); the timing shift that minimises the error (minutes); and, for precipitation, the share of
  half-hours in dry windows given rain. Test 1 by step regime; Test 2 by lead band (0 to 12, 12 to
  36, 36 to 84, 84 to 144, 144 to 240, and 240 to 360 h).
verdict: refuted
best_arm: >-
  IN-C (not-a-knot cubic spline through the stamps) for 100 m wind speed and surface pressure,
  which passed all four gates, and for 2 m temperature alone: MAE against ERA5 -2.81% (6-hourly)
  to -3.99% (3-hourly) of production's for 100 m wind speed and -10.40% to -11.26% for surface
  pressure, against MIDAS Open -4.60% (3-hourly) and -9.17% (6-hourly) for temperature (99.891%
  intervals, all excluding zero). No shortwave method passed all four gates.
headline: >-
  No shortwave method passed all four gates, so the pre-registered mapping gives "refuted" and no
  shortwave recipe goes to step 2. Production's shortwave method fails the smoothness gate (G1) by a
  factor of 16.7; the smooth rescale SW-R keeps production's accuracy (-0.44% of production's mean
  absolute error against 15-minute CAMS at 3-hourly windows, interval -0.84% to -0.05%) but fails G1
  by a factor of 4.41; the mean-preserving spline SW-S fails by a factor of 1.25 and is 1.3% to 1.9%
  less accurate. A cubic spline (IN-C) passed all four gates for 100 m wind speed and surface
  pressure and, for temperature, was 4.6% (3-hourly) to 9.2% (6-hourly) more accurate than
  production's linear method against MIDAS Open stations. Fallbacks for longwave (LW-S),
  precipitation (PR-M), and temperature with dew point (IN-H) are more accurate than production's
  methods but fail G1 by factors of 1.38, 2.85, and 1.75, and production's linear method stays for
  10 m wind speed. Forecast skill was not measured.
lessons: >-
  The smoothness gate is in effect a test for a continuous second derivative, so only the cubic
  spline passed it at 3-hourly steps, while PCHIP, modified Akima, and the midpoint-PCHIP inside
  SW-R failed. The ensemble-spread allowance is about a quarter of the allowance for the mean, so
  the spread decides most fallbacks. Four methods pass on the mean and fail on the spread. The
  gain of PR-M against ERA5's own windows (-43.6% to -37.9%) shrinks to about -6.3% at 12 to 84 h
  and about zero at 150 to 198 h on real forecasts, so a rebuild test overstates the gain. For
  noisy variables the answer depends on the truth: post hoc, a cubic spline was better against ERA5
  and worse against MIDAS Open stations for 10 m wind speed and the dew point, a difference that
  this experiment did not explain. No truth covers the :30 value of an instantaneous variable.
take_home_message: >-
  This experiment scored weather, not forecast skill, so whether smoother inputs change a power
  forecast is still unknown; experiment 745 and a later refit are the places to measure it. No way
  of interpolating ECMWF's 3-hourly shortwave radiation to half-hours is both smooth and as accurate
  as production's method, so production's shortwave method stays and the sunshine inputs still carry
  some steps and corners. A cubic spline through the stamps (the times at which the ensemble
  reports a value) removed the corners for 100 m wind speed, surface pressure, and 2 m temperature
  without losing accuracy. For the temperature and dew-point pair, the pre-registered rule picks
  PCHIP (IN-H), a smoother fallback that still carries small corners.
advice:
  - >-
    Test a cubic spline (IN-C) through the ENS stamps for 100 m wind speed and surface pressure in
    the shipping neural networks; IN-C passed all four gates against ERA5 (gate table; contrasts).
  - >-
    Keep production's shortwave method until a method is found that is smoother and no less accurate
    than SW-R; SW-R fails the smoothness gate by a factor of 4.41 and SW-S is 1.3% to 1.9% less
    accurate (gate table; shortwave section).
  - >-
    Do not interpolate the dew point with a cubic spline or modified Akima; the cubic spline puts
    the dew point above the temperature in 0.58% of half-hours and modified Akima in 0.12%, so use
    PCHIP on the dew-point depression or a measured hybrid (G3 table).
  - >-
    Treat LW-S, PR-M, and IN-H as smoother fallbacks to test, not as fixes; each fails the
    smoothness gate by a factor of 1.38 to 2.85 on Test 2's ensemble spread (gate table).
  - >-
    Do not quote PR-M's -43.6% against ERA5 as a forecast gain; on real runs it is about -6.3% at
    12 to 84 h and about zero at 150 to 198 h (Test 2 short-lead table).
  - >-
    Score ensemble spread, not only the mean, when judging an interpolation method for smoothness;
    the spread fails four methods that pass on the mean (G1 table, Test 1 against Test 2).
  - >-
    Score noisy variables, such as 10 m wind speed and the dew point, against both stations and
    ERA5 before choosing a method; the sign of the contrast changed with the truth (exploratory
    post hoc comparison).
  - >-
    Measure the effect of any interpolation change on forecast skill with prediction-only checks
    first and with many seeds in a refit, because this experiment scored weather only (verdict
    mapping; experiment 745).
production_status: not-for-production
adopted_in: none
---
**We asked how the European Centre for Medium-Range Weather Forecasts (ECMWF) ensemble's 3-hourly
and 6-hourly weather values should be turned into half-hourly values so that the half-hours look
like real weather.** The ensemble, ENS, is 51 forecasts (members) of the same weather, and reports
each weather variable every 3 hours for the first 6 days of a forecast and every 6 hours after. Each
time at which ENS reports a value is a stamp. ENS reports a period mean (shortwave, longwave, and
precipitation) as the mean over the window that ends at its stamp, and reports every other variable,
an instantaneous variable, as the value at its stamp. Our forecasts need a value every half-hour. In
Test 1, we took observed and reanalysed weather, averaged or sampled it into 3-hour and 6-hour
windows exactly as ENS reports each variable, rebuilt the half-hours with each interpolation method,
and measured two qualities. The weather came from three data sets: satellite-derived sunshine from
the Copernicus Atmosphere Monitoring Service (CAMS), ERA5 (ECMWF's fifth-generation reanalysis, a
reconstruction of past weather from observations and a weather model), and the weather stations of
the Met Office Integrated Data Archive System (MIDAS) Open. The first quality is accuracy: how far
the rebuilt series lies from the real series. The second quality is smoothness: whether the rebuilt
series has jumps or changes of slope at the times where its pieces join, which real weather does not
have. In Test 2, we then ran the same smoothness measurements, and scored accuracy at short leads, on
121 real weekly ENS forecasts, member by member. No power or energy forecast was made or scored,
so this page says nothing about forecast skill.

**Status: finished. Verdict: refuted by the pre-registered mapping, which is narrower than it
sounds. No shortwave method passed all four gates, so no shortwave recipe goes to step 2, the
retrain that tests each recipe in the shipping forecasts. The result does not say that interpolation
fails to help.**

**Take-home message: no way of interpolating ENS shortwave is both smooth and accurate, but a
smoother method loses no accuracy for 100 m wind speed, surface pressure, and 2 m temperature.** A
cubic spline through the stamps (IN-C) passed all four gates for 100 m wind speed, surface pressure,
and 2 m temperature (temperature on its own, without the dew point), and was more accurate than
production's linear method against ERA5 (100 m wind speed and surface pressure) and against weather
stations (temperature). Production's shortwave method is the least smooth of the shortwave methods,
failing the smoothness allowance by a factor of 16.7. Every alternative that keeps production's
accuracy is still 4.4 times too rough at its worst. The alternative that is nearly smooth enough
(1.25 times) is 1.3% to 1.9% less accurate. Longwave, precipitation, and the dew point have fallback
methods that are more accurate and smoother than production's but still fail the smoothness gate by
factors of 1.38 to 2.85. For 10 m wind speed, the evidence is split, and the stations favour
production's linear method. Whether any of these methods helps a power forecast is unmeasured.
Experiment 745 (an audit of the steps and corners in production's half-hourly inputs and shipped
power forecasts) and a later refit are the places to measure the effect on a power forecast.

## The methods, in plain words

**Each group of variables has production's method and one to three alternatives; the table gives the
names used on this page.** Every method is scored on identical windows. The "step hold" holds each
window's value flat, and the "linear reference" of each kind (SW-L, LW-L, PR-L, and, for the
instantaneous variables, production's own IN-L) joins the window values with straight lines. Both
references anchor the smoothness gate and are not candidates. The Method section gives the full
definitions.

| Group | Production's method | Alternatives |
|---|---|---|
| Shortwave (sunshine) | SW-P: clear-sky index (shortwave divided by its clear-sky value) linear between window midpoints, then each window rescaled to keep its mean | SW-H: smooth (PCHIP, piecewise cubic Hermite interpolating polynomial) curve of the clear-sky index, no rescale; SW-S: mean-preserving spline of the index; SW-R: smooth curve with a smooth rescale |
| Longwave | LW-P: smooth (PCHIP) curve through the window means | LW-S: mean-preserving spline |
| Precipitation | PR-P: straight lines between the stamps | PR-M: least-curved non-negative curve that keeps every window's mean |
| Temperature, dew point, wind, pressure | IN-L: straight lines between the stamps | IN-H: PCHIP; IN-A: modified Akima; IN-C: cubic spline |

**The four gates are the pre-registered pass marks.** G1 asks that the method leave no step (S1) and
no corner (S2) at the times where its pieces join (the knots), beyond what real weather has, within
an allowance. The allowance is 10% of the step hold's step for S1 and 25% of the linear reference's
corner for S2. G2 asks that the method's mean absolute error (MAE) against observed or reanalysed
weather exceed production's by less than 1% of production's error. G3 asks that the method break no
physical bound, such as negative sunshine or a dew point above the temperature. G4 asks that a
period-mean variable keep each native window's mean to within 0.5%.

## Verdict

**The verdict is `refuted`, because rule (b) of the pre-registered verdict mapping applies: no
shortwave method, production's included, passes all four gates.** The mapping was written before any
method ran. The mapping orders the rules so that a failed shortwave group decides the verdict
whatever the other seven groups show. The word "refuted" refers to the hypothesis that every group
has a method passing all four gates. The verdict does not refute interpolation: the sections below
show which methods improve on production and by how much.

**For shortwave, no recipe goes to step 2, and production's method stays.** SW-R is the best-ranked
fallback and is offered for the maintainer's decision only. Two pre-registered rules conflict here:
the general fallback amendment (listed under Caveats) recommends the best-ranked method for every
group, and the specific rule for a refuted verdict hands step 2 no shortwave recipe. The specific
rule governs.

**Eight groups, two regimes of step width, and two tests gave this gate table.** The table lists
each candidate and each production method. "Worst pooled excess over allowance" is the factor by
which a method fails G1 in its worst cell, where a cell is one truth or forecast series, one step
regime, and one statistic. A value above 1.00 fails, and the linear methods read 4.00 by
construction, because their allowance is a quarter of their own corner. Test 2, which uses real
forecasts, decides G1 where Test 1 and Test 2 disagree. Dew point and temperature share a method, so
a method must pass the gates of both groups. G4 applies only to period means.

| Group | Method | G1 (decided by Test 2) | Test 1 G1 | Test 2 G1 | Worst pooled excess over allowance | G2 | G3 | G4 | Passes all four |
|---|---|---|---|---|---|---|---|---|---|
| Shortwave | SW-H | fail | fail | fail | 2.31 | fail | pass | fail | no |
| Shortwave | SW-L | fail | fail | fail | 2.24 | fail | pass | fail | no |
| Shortwave | SW-P | fail | fail | fail | 16.74 | pass | pass | pass | no |
| Shortwave | SW-R | fail | fail | fail | 4.41 | pass | pass | pass | no |
| Shortwave | SW-S | fail | fail | fail | 1.25 | fail | pass | pass | no |
| Longwave | LW-L | fail | fail | fail | 4.00 | fail | pass | fail | no |
| Longwave | LW-P | fail | fail | fail | 2.70 | pass | pass | fail | no |
| Longwave | LW-S | fail | pass | fail | 1.38 | pass | pass | pass | no |
| Precipitation | PR-L | fail | pass | fail | 2.62 | pass | pass | fail | no |
| Precipitation | PR-M | fail | pass | fail | 2.85 | pass | pass | pass | no |
| Precipitation | PR-P | fail | fail | fail | 6.09 | pass | pass | fail | no |
| 2 m temperature | IN-A | fail | fail | fail | 1.28 | pass | pass | n/a | no |
| 2 m temperature | IN-C | pass | pass | pass | 0.74 | pass | pass | n/a | yes |
| 2 m temperature | IN-H | fail | fail | fail | 1.42 | pass | pass | n/a | no |
| 2 m temperature | IN-L | fail | fail | fail | 4.00 | pass | pass | n/a | no |
| 2 m dew point | IN-A | fail | fail | fail | 1.65 | pass | fail | n/a | no |
| 2 m dew point | IN-C | pass | pass | pass | 0.75 | fail | fail | n/a | no |
| 2 m dew point | IN-H | fail | fail | fail | 1.75 | pass | pass | n/a | no |
| 2 m dew point | IN-L | fail | fail | fail | 4.00 | pass | pass | n/a | no |
| 10 m wind speed | IN-A | fail | fail | fail | 1.79 | fail | pass | n/a | no |
| 10 m wind speed | IN-C | pass | pass | pass | 0.62 | fail | pass | n/a | no |
| 10 m wind speed | IN-H | fail | fail | fail | 1.95 | fail | pass | n/a | no |
| 10 m wind speed | IN-L | fail | fail | fail | 4.00 | pass | pass | n/a | no |
| 100 m wind speed | IN-A | fail | fail | fail | 1.79 | pass | pass | n/a | no |
| 100 m wind speed | IN-C | pass | pass | pass | 0.63 | pass | pass | n/a | yes |
| 100 m wind speed | IN-H | fail | fail | fail | 1.97 | pass | pass | n/a | no |
| 100 m wind speed | IN-L | fail | fail | fail | 4.00 | pass | pass | n/a | no |
| Surface pressure | IN-A | fail | pass | fail | 1.10 | pass | pass | n/a | no |
| Surface pressure | IN-C | pass | pass | pass | 0.62 | pass | pass | n/a | yes |
| Surface pressure | IN-H | fail | fail | fail | 1.12 | pass | pass | n/a | no |
| Surface pressure | IN-L | fail | fail | fail | 4.00 | pass | pass | n/a | no |

**Test 1 and Test 2 disagree about G1 for four methods, and the disagreement is not a
contradiction.** LW-S, PR-M, PR-L, and IN-A (for surface pressure) pass G1 on Test 1 and fail it on
Test 2. Test 1 rebuilds a single weather series, so it has no ensemble spread. Test 2 also checks
the spread of the 51 members. The spread's smoothness allowance is about a quarter of the allowance
for the ensemble mean, so the spread decides most of the fallbacks.

## Result per variable

### Shortwave: production is the roughest method, and no alternative is both smooth and accurate

**Production's shortwave method (SW-P) fails the smoothness gate by a factor of 16.7, the worst of
any shortwave method.** The factor comes from the ensemble spread in Test 2 (figure K4 under
"Smoothness on real forecasts"), the cell in which SW-P is furthest above its allowance. The figure
below shows Test 1's step excess (S1) and corner excess (S2) by knot hour on the first primary truth
of each group, with the gate as the dashed rule.

![Test 1 steps and corners by knot hour, one panel per group and statistic, against the dashed
allowance.](figures/K1.svg)

**SW-R keeps production's accuracy with about a quarter of production's smoothness excess, but still
fails G1 by a factor of 4.41.** SW-R's MAE against CAMS 15-minute data is 0.44% below production's
at 3-hourly windows (99.891% interval from -0.84% to -0.05%). Against CAMS hourly data, SW-R's MAE
is 0.25% below (-0.79% to +0.28%), so the hourly interval includes zero. At 6-hourly windows the
15-minute interval ends just below zero (-0.60%, -1.20% to -0.01%). A sensitivity analysis with
14-day blocks puts the upper end of that interval at +0.07%. Only the 3-hourly 15-minute contrast
excludes zero under both block lengths. On real ENS runs, SW-R is within 0.32% of production's error
in every lead band.

**SW-S is nearly smooth enough (1.25 times the allowance) but is 1.3% to 1.9% less accurate.**
SW-S's MAE exceeds production's by 1.33% against CAMS 15-minute data and 1.91% against CAMS hourly
data (interval +1.02% to +2.85%) at 3-hourly windows, so SW-S fails G2 against both truths. SW-S
also puts a visible bump in the ensemble spread of the shortwave near 39 h in one example run (the
spread figure under "Smoothness on real forecasts").

**SW-H (smooth curve, no rescale) is 5.2% to 7.8% less accurate and fails G4, because it does not
keep the window means.** The root-mean-square window-mean error is 4.3% (3-hourly) and 6.0%
(6-hourly) of the mean native window value, against the 0.5% limit.

**SW-R slightly overshoots the clear-sky index, and the margin is thin.** In Test 1, SW-R's
clear-sky index exceeds 1.5 in 6,312 of 6.53 million daylight half-hours, where production's index
exceeds 1.5 in 10. That is 0.0965 percentage points above production's (6,312 minus 10, over 6.53
million), against the 0.1 limit. SW-S's index exceeds 1.5 in 5,336. On real ENS runs, SW-R's index
exceeds 1.5 in 13,522 of 70.58 million daylight half-hours (0.019%), against 57 for production. The
count sums the stored Test 2 bounds tables over every run and point and has no interval, and the
post hoc block of `e00744_report.py` prints it.

**Examples: a clear summer day, a cloudy summer day, a broken-cloud day, a winter day, a spring day,
and an autumn day at a demand point, rebuilt from 3-hourly windows.** Each panel set also shows 12
hours centred on a window edge and on a window midpoint, drawn from the first day. The methods
differ little on the clear day and more on the cloudy and broken-cloud days. No method reproduces
the half-hourly wiggles of the real sunshine, which no method can see, so the roughness ratio R (the
rebuilt series' mean absolute second difference over the truth's) of every rebuilt shortwave series
against 15-minute CAMS data is between 0.17 and 0.30 at 3-hourly and 6-hourly windows.

![Shortwave at a demand point, 3-hourly windows, six days in six weather categories, against
15-minute CAMS data.](figures/examples_shortwave_demand.svg)

![Shortwave at a demand point, 6-hourly windows, the same six
categories.](figures/examples_shortwave_demand_6h.svg)

![Shortwave at an ERA5 grid cell, 3-hourly windows, two random
days.](figures/examples_shortwave_era5.svg)

![Shortwave at an ERA5 grid cell, 6-hourly windows.](figures/examples_shortwave_era5_6h.svg)

![Shortwave at a MIDAS Open radiation station, 3-hourly windows, two random
days.](figures/examples_shortwave_station.svg)

![Shortwave at a MIDAS Open radiation station, 6-hourly
windows.](figures/examples_shortwave_station_6h.svg)

### Longwave: LW-S is 4% to 7% more accurate, with small corners left in the spread

**LW-S, the mean-preserving spline, has an MAE against ERA5 that is 4.41% below production's at
3-hourly windows and 6.61% below at 6-hourly windows (intervals -4.78% to -4.05% and -7.18% to
-6.06%).** It keeps every window's mean exactly and passes G1 on Test 1. It fails G1 on Test 2, by a
factor of 1.38 in its worst pooled cell, which is the ensemble spread. Production's PCHIP (LW-P)
fails G4, with a window-mean error of 0.55% (3-hourly) and 0.86% (6-hourly) of the mean native
window value, and fails G1 by a factor of 2.70.

![Longwave against ERA5, 3-hourly windows, three random days. The four methods differ by less than
the width of the line.](figures/examples_longwave_era5.svg)

![Longwave against ERA5, 6-hourly windows.](figures/examples_longwave_era5_6h.svg)

### Precipitation: PR-M fixes production's timing lag and the rain put into dry windows

**Production's precipitation method (PR-P) places rain 60 minutes late at 3-hourly windows and 180
minutes late at 6-hourly windows, and gives rain to 16.9% (3-hourly) and 28.3% (6-hourly) of the
half-hours in windows where ENS reports none.** PR-M has zero lateness and zero dry-window leakage,
and keeps the window totals exactly. Against ERA5 hourly precipitation, PR-M's MAE is 43.61% below
production's at 3-hourly windows and 37.85% below at 6-hourly windows (intervals -49.51% to -37.98%
and -43.30% to -32.66%). That large gain comes from rebuilding ERA5's own windows. The real
forecasts show less, as the section on accuracy on real forecasts reports. PR-M fails G1 on Test 2
by a factor of 2.85, so it is a fallback.

![Precipitation: error against timing shift for each method, and the share of dry-window half-hours
given rain.](figures/precipitation.svg)

![Precipitation against ERA5, 3-hourly windows, a showery day, a day of long rain, and a random
day.](figures/examples_precipitation_era5.svg)

![Precipitation against ERA5, 6-hourly windows.](figures/examples_precipitation_era5_6h.svg)

### Temperature and dew point: IN-C passes for temperature, and IN-H is the dew-point fallback

**The cubic spline (IN-C) passes all four gates for 2 m temperature.** Its MAE against MIDAS Open
stations is 4.60% below production's at 3-hourly windows and 9.17% below at 6-hourly windows
(intervals -5.27% to -3.96% and -10.69% to -7.74%), and its worst pooled smoothness excess is 0.74
times the allowance.

**IN-C overshoots the dew point, so the dew point needs a different method.** IN-C's dew-point MAE
is 2.52% above production's at 3-hourly windows (interval +2.18% to +2.86%), which fails G2, and
0.58% of its half-hours in Test 2 have a dew point above the temperature, against a G3 limit of
0.01%. The modified Akima method (IN-A) has the same fault on 0.12% of half-hours. PCHIP (IN-H)
never overshoots: IN-H passes G2 and G3, with a dew-point MAE within 0.4% of production's, but IN-H
fails G1 by factors of 1.75 for the dew point and 1.42 for temperature. IN-H is the fallback for the
pair, and its temperature MAE is 4.79% below production's at 3-hourly windows.

![2 m temperature against MIDAS Open, 3-hourly windows, three random
days.](figures/examples_temperature_midas.svg)

![2 m temperature against MIDAS Open, 6-hourly windows.](figures/examples_temperature_midas_6h.svg)

![2 m temperature against ERA5, 3-hourly windows.](figures/examples_temperature_era5.svg)

![2 m temperature against ERA5, 6-hourly windows.](figures/examples_temperature_era5_6h.svg)

![2 m dew point against MIDAS Open, 3-hourly windows.](figures/examples_dew_point_midas.svg)

![2 m dew point against MIDAS Open, 6-hourly windows.](figures/examples_dew_point_midas_6h.svg)

![2 m dew point against ERA5, 3-hourly windows.](figures/examples_dew_point_era5.svg)

![2 m dew point against ERA5, 6-hourly windows.](figures/examples_dew_point_era5_6h.svg)

### 10 m wind speed: production's linear method stays, and the evidence is split

**Against MIDAS Open stations, every candidate is worse than production's linear method at
3-hourly windows.** At 3-hourly windows, IN-H is 1.27% worse (interval +1.13% to +1.41%), IN-A is
1.55% worse, and IN-C is 5.12% worse. At 6-hourly windows, IN-H is 0.17% worse with an interval
that includes zero (-0.05% to +0.38%). The pre-registered recipe rule therefore keeps production's
method.

**On real ENS runs scored against ERA5, all three candidates are better than production's linear
method at 12 to 84 h, which is the main evidence that the question is split.** IN-H is 0.65% better
(interval -1.06% to -0.24%), IN-A is 0.69% better (-1.14% to -0.22%), and IN-C is 0.83% better
(-1.52% to -0.09%), and every interval excludes zero. At 150 to 198 h, the intervals of IN-C and
IN-H reach zero, and that of IN-A ends just below it. Test 2's truth for 10 m wind speed is ERA5,
not the pre-registered MIDAS Open stations, and the post hoc block of `e00744_report.py` prints the
same contrasts. The stations and ERA5 disagree, as the exploratory comparison in "Exploratory post
hoc findings" shows.

![10 m wind speed against MIDAS Open, 3-hourly windows, a frontal passage and two random days, with
the u and v components.](figures/examples_wind_10m_midas.svg)

![10 m wind speed against MIDAS Open, 6-hourly windows.](figures/examples_wind_10m_midas_6h.svg)

![10 m wind speed against ERA5, 3-hourly windows.](figures/examples_wind_10m_era5.svg)

![10 m wind speed against ERA5, 6-hourly windows.](figures/examples_wind_10m_era5_6h.svg)

### 100 m wind speed and surface pressure: IN-C passes every gate

**IN-C passes all four gates for 100 m wind speed and for surface pressure.** Against ERA5, its MAE
is 3.99% below production's at 3-hourly windows and 2.81% below at 6-hourly windows for 100 m
wind speed (intervals -4.73% to -3.27% and -3.66% to -1.99%), and 11.26% and 10.40% below for
surface pressure. Its worst pooled smoothness excess is 0.63 times the allowance for 100 m wind
speed and 0.62 for surface pressure. On real ENS runs, IN-C's error for 100 m wind speed is about
1% below production's at 12 to 84 h (-1.03%, -1.80% to -0.23%) and at 150 to 198 h (-0.93%, with an
interval of -2.01% to +0.15% that includes zero), and for surface pressure it is equal to
production's.

![100 m wind speed against ERA5, 3-hourly windows.](figures/examples_wind_100m_era5.svg)

![100 m wind speed against ERA5, 6-hourly windows.](figures/examples_wind_100m_era5_6h.svg)

![Surface pressure against ERA5, 3-hourly windows, a frontal passage and two random
days.](figures/examples_surface_pressure_era5.svg)

![Surface pressure against ERA5, 6-hourly windows.](figures/examples_surface_pressure_era5_6h.svg)

## Accuracy (G2) in full

**Every planned contrast, with its 99.891% interval, is below.** Each interval resamples whole
7-day blocks, and the level is a Bonferroni correction across the 46 planned contrasts. The figure
shows the same intervals against the dashed no-difference rule and the dotted +1% margin.

| Group | Truth | Method | 3-hourly windows: share of production's error (99.891% interval) | 6-hourly windows |
|---|---|---|---|---|
| Shortwave | CAMS hourly | SW-H | +7.77% [+6.90, +8.68] | +7.85% [+6.85, +8.89] |
| Shortwave | CAMS 15-minute | SW-H | +5.23% [+4.64, +5.85] | +6.17% [+5.39, +6.98] |
| Shortwave | CAMS hourly | SW-R | -0.25% [-0.79, +0.28] | -0.59% [-1.30, +0.12] |
| Shortwave | CAMS 15-minute | SW-R | -0.44% [-0.84, -0.05] | -0.60% [-1.20, -0.01] |
| Shortwave | CAMS hourly | SW-S | +1.91% [+1.02, +2.85] | +1.06% [-0.01, +2.17] |
| Shortwave | CAMS 15-minute | SW-S | +1.33% [+0.66, +2.01] | +0.76% [-0.15, +1.67] |
| Longwave | ERA5 | LW-S | -4.41% [-4.78, -4.05] | -6.61% [-7.18, -6.06] |
| Precipitation | ERA5 | PR-M | -43.61% [-49.51, -37.98] | -37.85% [-43.30, -32.66] |
| 2 m temperature | MIDAS Open | IN-A | -6.01% [-6.61, -5.45] | -9.16% [-10.39, -8.00] |
| 2 m temperature | MIDAS Open | IN-C | -4.60% [-5.27, -3.96] | -9.17% [-10.69, -7.74] |
| 2 m temperature | MIDAS Open | IN-H | -4.79% [-5.49, -4.14] | -4.15% [-4.68, -3.66] |
| 2 m dew point | MIDAS Open | IN-A | -0.68% [-0.92, -0.45] | -0.26% [-0.57, +0.03] |
| 2 m dew point | MIDAS Open | IN-C | +2.52% [+2.18, +2.86] | +2.50% [+2.06, +2.94] |
| 2 m dew point | MIDAS Open | IN-H | -0.34% [-0.60, -0.08] | +0.00% [-0.26, +0.27] |
| 10 m wind speed | MIDAS Open | IN-A | +1.55% [+1.41, +1.69] | +0.24% [+0.01, +0.47] |
| 10 m wind speed | MIDAS Open | IN-C | +5.12% [+4.91, +5.33] | +2.72% [+2.35, +3.10] |
| 10 m wind speed | MIDAS Open | IN-H | +1.27% [+1.13, +1.41] | +0.17% [-0.05, +0.38] |
| 100 m wind speed | ERA5 | IN-A | -6.03% [-6.59, -5.48] | -5.88% [-6.54, -5.24] |
| 100 m wind speed | ERA5 | IN-C | -3.99% [-4.73, -3.26] | -2.81% [-3.66, -1.99] |
| 100 m wind speed | ERA5 | IN-H | -4.88% [-5.37, -4.40] | -5.07% [-5.68, -4.48] |
| Surface pressure | ERA5 | IN-A | -9.70% [-11.04, -8.47] | -9.10% [-10.91, -7.41] |
| Surface pressure | ERA5 | IN-C | -11.26% [-12.85, -9.77] | -10.40% [-12.61, -8.31] |
| Surface pressure | ERA5 | IN-H | -7.56% [-8.62, -6.57] | -6.76% [-8.28, -5.33] |

![Each candidate's Test 1 error against production's, per group and regime, with intervals. Dashed:
no difference. Dotted: the +1% margin of G2.](figures/contrasts.svg)

## Smoothness on real forecasts

**The smoothness figures for Test 2 repeat Test 1's picture on real forecasts.** The 121 weekly 00
UTC
runs from 2024-04-02 to 2026-07-21 at 31 points give the same ranking: production's linear methods
show a corner at every knot, and IN-C stays inside the allowance for all five instantaneous groups.
The first figure shows the ensemble mean by knot hour, and the second shows the ensemble standard
deviation.

![Test 2 steps and corners of the ensemble mean by knot hour.](figures/K2.svg)

![Test 2 steps and corners of the ensemble standard deviation by knot hour. The allowance is about a
quarter of the mean's.](figures/K4.svg)

**The ensemble spread is where a smooth method is most likely to fail, and the next figure shows
the spread of one real run.** The panels show the standard deviation over the 51 members, around a
3-hourly knot and around the switch at 144 h. SW-S bends upward near 39 h in the shortwave spread.

![The ensemble spread that each method interpolates, for one random run, shortwave and
temperature.](figures/spread_example.svg)

**There is no spike at the switch from 3-hourly to 6-hourly steps at 144 h.** The step and corner
excesses of the ensemble mean at exact leads of 141, 144, and 147 h are no larger than at the
neighbouring knots for any candidate method. Production's SW-P shows larger values at 135 h (corner
excess
0.0104 in the clear-sky index) and 156 h (0.0195), which are not at the switch. The next two
figures show the ensemble mean at leads 132 to 156 h, and the figures after them show the same
excesses by exact lead for the mean and the spread.

![The switch at 144 h, run 1: shortwave and temperature, ensemble mean.](figures/switch_1.svg)

![The switch at 144 h, run 2.](figures/switch_2.svg)

![Test 2 steps and corners of the ensemble mean by exact lead, 132 to 156 h.](figures/K3.svg)

![Test 2 steps and corners of the ensemble standard deviation by exact lead, 132 to 156
h.](figures/K5.svg)

**Whole-horizon figures show one run from 0 to 360 h with the ensemble mean and 3 members for each
method.** The figures show that every method follows the members through the 3-hourly and
6-hourly parts, and that the step hold is the only method with visible edges.

![Shortwave over one whole ENS run, one panel per method, with the ensemble mean and 3
members.](figures/horizon_1_shortwave.svg)

![2 m temperature over the same whole ENS run.](figures/horizon_1_temperature.svg)

![Shortwave over a second whole ENS run.](figures/horizon_2_shortwave.svg)

![2 m temperature over a second whole ENS run.](figures/horizon_2_temperature.svg)

## Accuracy on real forecasts is smaller than on rebuilt weather

**On real ENS runs, the differences between methods are far smaller than in Test 1, because
forecast error dominates interpolation error.** The table shows the second family of
contrasts (the report prints 20 contrasts at each of two bands), at the short-lead bands where
interpolation error is not swamped (12 to 84 h in the
3-hourly regime, and 150 to 198 h in the 6-hourly regime). Test 2's truth for temperature, dew
point, and 10 m wind speed is ERA5, not the pre-registered MIDAS Open stations.

| Group | Method | 12 to 84 h (3-hourly steps) | 150 to 198 h (6-hourly steps) |
|---|---|---|---|
| Shortwave against CAMS hourly | SW-H | +0.08% [-0.25, +0.43] | +0.18% [-0.32, +0.71] |
| Shortwave against CAMS hourly | SW-R | -0.06% [-0.19, +0.06] | -0.02% [-0.20, +0.14] |
| Shortwave against CAMS hourly | SW-S | -0.02% [-0.22, +0.18] | +0.03% [-0.30, +0.28] |
| Longwave against ERA5 | LW-S | -0.42% [-0.84, +0.04] | -0.37% [-0.71, -0.03] |
| Precipitation against ERA5 | PR-M | -6.34% [-9.86, -3.24] | +0.13% [-1.76, +1.89] |
| 2 m temperature against ERA5 | IN-A | -0.12% [-0.92, +0.65] | -0.71% [-1.84, +0.37] |
| 2 m temperature against ERA5 | IN-C | +0.26% [-0.78, +1.29] | -0.89% [-2.64, +0.79] |
| 2 m temperature against ERA5 | IN-H | -0.15% [-0.88, +0.50] | -0.31% [-0.96, +0.34] |
| 2 m dew point against ERA5 | IN-A | +0.06% [-0.24, +0.41] | +0.03% [-0.21, +0.27] |
| 2 m dew point against ERA5 | IN-C | +0.24% [-0.14, +0.69] | +0.09% [-0.27, +0.44] |
| 2 m dew point against ERA5 | IN-H | +0.07% [-0.18, +0.38] | -0.01% [-0.19, +0.16] |
| 10 m wind speed against ERA5 | IN-A | -0.69% [-1.14, -0.22] | -0.62% [-1.28, -0.01] |
| 10 m wind speed against ERA5 | IN-C | -0.83% [-1.52, -0.09] | -0.93% [-1.95, +0.02] |
| 10 m wind speed against ERA5 | IN-H | -0.65% [-1.06, -0.24] | -0.56% [-1.16, +0.00] |
| 100 m wind speed against ERA5 | IN-A | -0.85% [-1.36, -0.34] | -0.67% [-1.38, +0.04] |
| 100 m wind speed against ERA5 | IN-C | -1.03% [-1.80, -0.23] | -0.93% [-2.01, +0.15] |
| 100 m wind speed against ERA5 | IN-H | -0.76% [-1.23, -0.30] | -0.62% [-1.26, +0.03] |
| Surface pressure against ERA5 | IN-A | -0.01% [-0.13, +0.11] | -0.00% [-0.10, +0.12] |
| Surface pressure against ERA5 | IN-C | -0.01% [-0.15, +0.13] | +0.01% [-0.11, +0.16] |
| Surface pressure against ERA5 | IN-H | -0.01% [-0.12, +0.11] | -0.00% [-0.10, +0.11] |

**PR-M's gain on real forecasts is about -6.3% (interval -9.9% to -3.2%) at 12 to 84 h and about
zero at 150 to 198 h, against -43.6% in the rebuild test.** The two numbers answer different
questions, and the page does not quote the rebuild test as a forecast improvement. IN-C improves
100 m wind speed by about 1% in both bands, although the 150 to 198 h interval includes zero.
Surface pressure, temperature, and the dew point change by about zero. SW-R changes shortwave
error by no more than 0.06% in either band.

**At leads 0 to 12 h, which hold the first step of each run, LW-S's error is 2.4% above
production's, and the temperature methods IN-H and IN-C are 1.6% and 1.8% above.** The first
window has no period mean at lead 0, so every method treats it as absent. This page makes no claim
about the first step, because Test 1 has no first-step diagnostic.

## Exploratory post hoc findings

**The two findings below are post hoc: they were not planned and were chosen after the scores were
seen.** Neither enters the verdict.

**The answer for noisy variables depends on the truth.** At 3-hourly windows, scored against ERA5
and against MIDAS Open stations, the 10 m wind-speed contrast for IN-C is -2.84% against ERA5 and
+5.12% against MIDAS Open, IN-H is -4.27% against ERA5 and +1.27% against MIDAS Open, and the
dew-point contrast for IN-C is -7.82% against ERA5 and +2.52% against MIDAS Open. IN-C's 2 m
temperature is 20.7% more accurate than production's against ERA5 and 4.60% more accurate against
MIDAS Open. These are point shares of production's error on the rows both methods score, with no
interval. The post hoc block of `e00744_report.py` prints them, and the printed report
(`report_out.txt`) holds them. A possible mechanism, which was not tested, is that station values
are noisy at the knots and a spline amplifies the noise, while real ENS stamp values are smooth.
Test 2's ERA5 result for 10 m wind speed (the 10 m wind section above) is the main evidence that
the question is split. Keeping production's linear method for 10 m wind speed therefore rests on a
station truth that may favour linear interpolation, and the question is unresolved.

**A hybrid is possible: IN-C for temperature and IN-H for the dew-point depression.** IN-C passes
all four gates for temperature and IN-H passes G2 and G3 for the dew point, but the combination was
not measured.

## What this means for the maintainer's goal

**The maintainer's goal is smooth, believable forecasts that keep their skill.** The results
sort the groups into three sets.

- **Candidates to test in the shipping neural networks now.** IN-C for 100 m wind speed and surface
  pressure, which passed every gate against ERA5.
- **Smoother fallbacks to test.** LW-S for longwave, PR-M for precipitation, and IN-H for the
  temperature and dew-point pair. Each fails G1 by a factor of 1.38 to 2.85, so none removes the
  corners, and each is more accurate or equally accurate on rebuilt weather.
- **Open questions.** Shortwave, where SW-R is the best-ranked fallback and still fails G1 by a
  factor of 4.41, and 10 m wind speed, where the stations and ERA5 disagree.

**The effect on forecast skill is unknown.** No power was scored. Experiment 745 and a later refit
are the places to measure the effect.

## Predictions scored

**Most of the plan's predictions were wrong, and the gains were far larger than predicted.** The
table scores each prediction in the plan's `prediction` field.

| Prediction | Outcome |
|---|---|
| (1) SW-P fails G1 on the corner statistic | Right: SW-P fails G1 by 16.7 |
| (1) SW-S and SW-R pass all four gates, with a shortwave MAE within -3% to +1% of production's | Wrong: SW-S fails G1 (1.25) and G2 (+1.3% to +1.9%); SW-R fails G1 (4.41), with an MAE -0.25% to -0.60% from production's |
| (1) SW-H fails G4 | Right: window-mean error 4.3% and 6.0% |
| (2) LW-P passes all four gates and stays the recipe | Wrong: LW-P fails G1 (2.70) and G4 (0.55% at 3-hourly windows) |
| (2) LW-S passes and is within ±1% of LW-P | Wrong: LW-S fails G1 on Test 2 (1.38) and is 4.4% to 6.6% more accurate |
| (3) PR-P fails G1 and G4, and runs about 90 minutes late at 3-hourly and 180 at 6-hourly windows | Partly right: it fails both gates; the lag is 60 minutes (3-hourly) and 180 (6-hourly) |
| (3) PR-M passes all four gates, keeps dry windows dry, and is 5% to 15% more accurate | Wrong on gates and size: PR-M fails G1 on Test 2 (2.85) and is 43.6% (3-hourly) and 37.9% (6-hourly) more accurate; right on dry windows |
| (4) Production's linear method fails G1 on the corner statistic | Right |
| (4) IN-H and IN-A pass G1 | Wrong: both fail (IN-H 1.12 to 1.97, IN-A 1.10 to 1.79) |
| (4) IN-H and IN-A are within ±1% of linear at 3-hourly steps and between -2% and +1% at 6-hourly steps | Wrong for temperature (-4% to -9%), 100 m wind speed, and surface pressure, and for 10 m wind speed against MIDAS Open (IN-H +1.27%, IN-A +1.55% at 3-hourly steps); right for the dew point |
| (4) IN-A can break the dew-point bound | Right: 0.12% of half-hours |
| (5) The verdict is `supported` | Wrong: `refuted` |

## Checks

- **The median minus the mean forecast, per site:** not applicable, because no forecast of power was
  made.
- **The error of the mean or median forecast beside each quantile contrast:** not applicable, for
  the same reason. Every contrast here is on the MAE of a weather variable.
- **Triggers fired:** trigger 2 of the `ml-experiment` skill's "Audit before merge" fired, because
  the result contradicts the plan's own predictions (see "Predictions scored"). An Opus result
  review (a review by a fresh agent running the Opus language model, which did not write the
  experiment) on 2026-12-04 re-derived the headline numbers from the stored tables by its own code
  and found them to agree, and the page's numbers match the printed report. Its findings and how
  each was triaged are in `data/ml-experiments/briefs/744_result_review_findings.md`.
- **Trigger 7 arguably fires,** because step 2 (the retrain that tests each recipe in the shipping
  forecasts) and experiment 745 (an audit of the steps and corners in production's half-hourly
  inputs and shipped power forecasts) depend on this result, and nothing has replicated it. The
  Opus result review above re-derived the headline numbers but did not replicate the experiment.
- **The CPU-hours in the Method section come from the run logs,** under the data folder's `logs/`,
  and not from the printed report: about 11 CPU-hours for Test 1 and 1.76 CPU-hours for Test 2.
- **The two tests disagree on G1 for four methods, and Test 2 decides:** Test 1 passes and Test 2
  fails G1 for LW-S, PR-L, PR-M, and IN-A (surface pressure). The cause is that Test 1 has no
  ensemble spread. The two tests agree on every other G1 result.
- **The block length changes only the intervals that end near zero:** 14-day blocks in Test 1 and
  8-run blocks in Test 2 move the intervals by up to about 0.6 percentage points in Test 1 (the
  lower end of PR-M's 3-hourly interval moves from -49.51% to -50.13%, and that of IN-C's 6-hourly
  temperature interval from -10.69% to -11.16%) and a few tenths in Test 2. The 6-hourly SW-R
  contrast against CAMS 15-minute data in Test 1 no longer excludes zero, and some 100 m and 10 m wind-speed intervals in Test 2
  cross zero.
- **The ERA5 smoothness results hold without the knots at 06, 09, 18, and 21 UTC:** the sensitivity
  table drops those knots, where ERA5's own forecast and analysis segments join. IN-C still passes
  both statistics for 100 m wind speed and surface pressure.
- **The CAMS "reliable" variant,** which drops every window that holds an hour with a reliability
  flag below 0.9, leaves the shortwave ranking unchanged: SW-R remains 0.75% to 1.43% more accurate
  than production against CAMS, and SW-S's 6-hourly intervals include zero.
- **The lag scan against SARAH-3**, a satellite-derived sunshine data set, found the smallest
  difference at the convention's lag of 0 minutes.
- **Bounds:** no method produced a negative shortwave, longwave, or precipitation value, and the
  dew-point depression, floored at zero, leaves no half-hour with the dew point above the
  temperature.

## Caveats

**Several rules were amended after the smoke-test numbers were seen, and each amendment is
labelled here.** The rules were fixed before any number of the full run, and the "Amendments made
after the smoke tests" and "G1 pooled against pooled" sections of the Method give the reasons.

- **IN-C was added as a fourth instantaneous method (2026-12-04),** after the smoke test showed
  IN-H and IN-A failing the corner gate. The family of contrasts grew from 36 to 46.
- **The fallback rule was added (2026-12-04),** so that a group with no passing method gets the
  best-ranked method and the factor by which it fails G1.
- **G1 was pooled against pooled (2026-12-04),** replacing a comparison of every single knot hour
  with the pooled allowance.
- **A cell whose reference excess is at or below zero is not gated (2026-12-04),** after the smoke
  value showed a negative allowance for shortwave.
- **Test 2 decides G1 where the tests disagree (2026-12-04).**

**Test 2 used 121 weekly runs, extending to the 2026-07-21 run, and used weather only.** No power
value was read. Test 1's reference intervals for G1 use calendar-month blocks, because the stored
sums are monthly, and G2 uses 7-day blocks (a 14-day sensitivity agrees).

**ERA5 is the only truth for longwave, precipitation, 100 m wind speed, and surface pressure, and
its limits apply to every result for those groups.** ERA5 is smooth output of the same Integrated
Forecasting System that produces ENS. That smoothness favours smooth methods, and ERA5 is a weak
truth for the timing of precipitation. MIDAS Open values are noisy at the knots, and MIDAS quality
flags were not used. An hourly truth cannot see half-hour corners, and CAMS is a satellite-derived
estimate. Test 2's G2 truth for temperature, dew point, and 10 m wind speed is ERA5, not the
pre-registered first truth (MIDAS Open).

**G1 in practice tests for a continuous second derivative, and the 1% margin of G2 is on rebuilt
weather, not forecast skill.** Slope-continuous methods (PCHIP, modified Akima, and the midpoint
PCHIP inside SW-R) cannot pass G1 at 3-hourly steps, and only the cubic spline passed. The G3 margin
for SW-R is thin: 0.0965 percentage points above production's (6,312 minus 10, over 6.53
million) against the 0.1 limit in Test 1. The dew-point bound is
counted on Test 2 only. There are no Test 1 diagnostics at 144 h or at the first step, because
Test 1 rebuilds a chunked series with no lead time.

**A timing disclosure applies to the pooled G1 rule.** Commit 9c15df832 (15:42Z), which pooled G1,
landed 8 minutes after the full-run jobs started (15:34Z). No report ran before 21:12Z, and the
commit changed only `e00744_report.py`, which no job reads. `e00744_report.py` is not in the code
stamp. ERA5 shortwave and longwave ran twice at once, with identical atomic writes.

## Lessons

**The smoothness gate is a test of a continuous second derivative, so only a cubic spline passes it
at 3-hourly steps.** PCHIP and modified Akima keep the slope continuous but leave a corner in the
curvature that is larger than a quarter of the linear method's corner. The mean-keeping methods for
period variables here (LW-S and PR-M) pass on the ensemble mean and fail on the ensemble spread.

**Accuracy and smoothness did not conflict in this experiment for 2 m temperature, 100 m wind
speed, and surface pressure.** The cubic spline was more accurate than production's linear method
for all three (temperature scored against MIDAS Open, the other two against ERA5), and the smoothest.
It was the least accurate of the three candidates for 100 m wind speed (-3.99%, against -6.03% for
IN-A and -4.88% for IN-H) and at 3-hourly windows for temperature (-4.60%, against -6.01% and
-4.79%). The cubic spline lost accuracy for the dew point and the 10 m wind speed against stations,
where the truth is noisy.

**In this experiment, the rebuild test exaggerated the gain for precipitation.** PR-M's -43.6% on
ERA5's own windows became -6.3% on real forecasts at 12 to 84 h and about zero at 150 to 198 h.

**No truth covers the :30 value of an instantaneous variable, so no method is shown to be "most like
real weather" at the half-hour.** The recipe rests on the hourly tests and the smoothness gate.

## What the next experiment should answer

**The next experiment should measure whether the candidates change a forecast's skill.** The first
check is a prediction-only pass of 100 m wind speed and surface pressure with IN-C through the
stored neural networks, which experiment 745 and a later refit can run. Three questions stay open.
The shortwave recipe needs a method that is both smoother and no less accurate than SW-R, the right
truth for 10 m wind speed is unresolved, and the IN-C and IN-H hybrid for temperature and the dew
point is unmeasured.

## Method

**This Method section is the plan as committed before any method ran on data, with the dated
amendments that the plan itself records.** The plan's tenses are the plan's own ("will test"). Its
amendments of 2026-12-04, made after the smoke-test numbers were seen and before any number of the
full run, are labelled where they stand and in "Caveats" above. The gates and the decision rule
were last changed in commit 9c15df832, before any full-run table was read. The commit before this
write-up added disclosures (the deviation notes on block length, timing, and the ERA5 truth) and
changed no gate. Headings are one level deeper than in the plan, and the plan's status line is
removed. The full run took about 11 CPU-hours for Test 1 and 1.76 CPU-hours for Test 2.

### The plan's opening

**We ask which way of turning the European Centre for Medium-Range Weather Forecasts (ECMWF)
ensemble's 3-hourly and 6-hourly weather values into half-hourly values looks most like real
weather, separately for each weather variable that our forecasts read.** The ensemble, ENS,
reports sunshine, rain, and other weather every 3 hours for the first 6 days of a forecast and
every 6 hours after. Our forecasts need a value every half-hour, so every value between two
ensemble steps comes from an interpolation method. We will test each method in two ways. First, we
will take observed weather and weather from a reanalysis (a reconstruction of past weather from
observations), average or sample the weather into 3-hour and 6-hour windows exactly as ENS reports
each variable, rebuild the half-hours or hours with each method, and measure how far the rebuilt
series is from the real series and whether the rebuilt series has steps or corners that real
weather does not have. Second, we will apply each method to real ENS forecasts and check the same
steps and corners. No energy forecast is made or scored. The result is a recipe of one method per
variable, which a following experiment will feed to each shipping forecast to check that the
forecasts lose no skill.

### Why this experiment

**Experiment 742 showed that weather inputs held flat inside each ENS window put steps into the
solar forecast, and that interpolating every input in time removed nearly all of them.** In the
one-year solar backtest of [experiment
742](../00742-solar-backtest-with-interpolated-cloudiness/result.md), the excess jump of the median
forecast at the window edges (the jump at 09:30, 12:30, and 15:30 UTC minus the mean jump at the
neighbouring half-hours) was 3.49 points of capacity with experiment 666's inputs. Interpolating
all five inputs in time brought the excess down to 0.229 points, against 0.116 points for observed
power. [Experiment 743](../00743-solar-backtest-with-mean-preserving-spline-cloudiness/result.md)
measured the step that production's shortwave method itself leaves in the input: 0.78% of the
input's daylight standard deviation. Neither experiment could tell whether the smoother inputs
changed the solar forecast's skill, because retraining noise was larger than the effect.

**The maintainer wants every forecast that ships before mid-December free of non-physical steps
and corners, with no loss of skill.** The shipping forecasts are Primary substation neural net v1,
then the solar, wind, Grid Supply Point (GSP), and Bulk Supply Point (BSP) forecasts that [the
final-models page](../final-models.md) describes. The agreed sequence has four steps:

1. This experiment picks the most realistic interpolation for each variable, against weather alone.
2. One retrain of each shipping forecast compares that recipe with each forecast's own control.
3. An experiment trains only on interpolated ENS.
4. Learned interpolation comes later.

**Judging realism against weather, not against a forecast's skill, separates the two questions.**
A solar or demand forecast's error cannot resolve the effect of an interpolation method, as
experiments 742 and 743 showed, but a rebuilt weather series can be compared with an observed series
directly, on years of data and dozens of places. Step 2 then has to confirm only that the recipe
loses no skill.

### What production and the shipping networks do now

**Production treats each variable by its kind, and three of its four rules leave a step or a corner
at the ensemble's step times.** The rules are in
`ml_core.features._nwp._upsample_nwp_to_half_hourly` and
`ml_core.features._radiation._resample_radiation`, in the `ml_core` that `pyproject.toml` pins.
ENS reports a period mean (shortwave, longwave, precipitation) as the mean over the window that
ends at its stamp, and every other variable as the value at its stamp.

| Variable kind | Production's rule | Where a step or corner appears |
|---|---|---|
| Shortwave | Clear-sky index (shortwave over Haurwitz clear-sky shortwave) linear between window midpoints, times the half-hour's clear-sky shortwave; then each window rescaled to keep its own mean | A corner in the index at each window midpoint, and a small step at each window edge from the rescale |
| Longwave | PCHIP (piecewise cubic Hermite interpolating polynomial) through the window means placed at the window midpoints; means not kept | None expected |
| Precipitation | Linear between stamps, as if the period mean were a value at the window's end | A corner at each stamp, a timing shift of half a window, and means not kept |
| Temperature, dew point, wind components, surface pressure | Linear between stamps, evaluated at the half-hour's end label | A corner (change of slope) at each stamp |

**The shipping networks were not all trained on production's half-hourly weather, so each network's
own input recipe is scored as a benchmark row, and step 2 compares the recipe with that control.**

- **Primary substation neural net v1, and the BSP and GSP networks.** Their ensemble summaries
  (`00607-*/work/ens_summary/`, `00633-*/inputs/ens_summary_nodes/`) were built by
  `e00048_build_frames._half_hourly_rows`, which calls production's `_upsample_nwp_to_half_hourly`.
  The upsampler behind every stored summary is the upsampler in the pinned `ml_core`, as "Which
  `ml_core` built the stored summaries" below shows. Step 2's control is the stored summaries.
- **Solar network PLP.** [Experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md) spread shortwave over
  each window in proportion to the cosine of the solar zenith (a clear-sky index held flat inside
  the window), interpolated temperature and 10 m wind speed linearly to the half-hour's midpoint,
  and held longwave, precipitation, surface pressure, and humidity at the window's stamp value.
  Humidity comes from the ensemble-mean temperature and dew point. Step 2's control is experiment
  666's stored inputs; experiment 742's arm IX is an intermediate reference.
- **Wind network S.** The member rows were built by production's feature engineer, so wind and
  temperature are production's linear interpolation between stamps, at the `ml_core` of the
  experiment 259, 615, and 666 builds. Step 2's control is experiment 666's stored wind summaries.

### The variables

**The shipping forecasts read 10 ENS columns, and this experiment covers all 10 as eight groups.**
The final-models page lists each forecast's inputs: the Primary, BSP, and GSP forecasts read the
51-member mean and standard deviation of shortwave, longwave, 2 m temperature, 2 m dew point,
surface pressure, precipitation, and 10 m wind speed; the wind forecast reads 10 m and 100 m wind
speed, 100 m wind direction, and 2 m temperature; and the solar forecast reads shortwave,
temperature, and 10 m wind speed, and the ensemble means of relative humidity, longwave,
precipitation, and surface pressure. Wind is interpolated as its eastward (u) and northward (v)
components, and speed and direction are derived from the interpolated components, as the
[wind-interpolation study](../../studies/forecasts/wind-interpolation.md) did.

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

**Mean sea-level pressure, total cloud cover, geopotential height, and precipitation type are not
covered, because no shipping forecast reads them.** ENS on disk has no beam or diffuse shortwave
column, and no shipping forecast reads one, so beam and diffuse are not interpolated separately.

**Dew point is interpolated as the dew-point depression, with the same method as temperature, so
that the dew point can never rise above the temperature.** The depression is temperature minus dew
point, floored at zero; the interpolated dew point is the interpolated temperature minus the
interpolated depression. Relative humidity is derived per member with the Magnus formula (constants
17.625 and 243.04, as the solar inputs use) and then averaged over the members, because the formula
is non-linear and the mean of the members' humidity is the humidity the ensemble describes. Solar
network PLP's control derives humidity from the ensemble means instead, and step 2 keeps that
control as it was trained.

### The candidate methods

**Every group compares production's method with one to three alternatives, and every method is
scored on identical windows.** Each method runs on one run's stamps of one ensemble member at a
time, so nothing from another run or another member enters. Two references are scored in every group
to anchor the smoothness gate: the step-hold reference (each window's value held flat inside the
window, and for shortwave the window's clear-sky index), which has a step at every edge, and the
linear reference of the group's kind, which has a corner at every knot.

- **Shortwave.** Every method works on the clear-sky index, with production's Haurwitz half-hour
  clear-sky shortwave, so the methods differ only in how the index is spread.
    - **SW-P**, production: linear index between window midpoints, then a per-window rescale.
    - **SW-L**, the linear reference: linear index between window midpoints, with no rescale.
    - **SW-H**: PCHIP index through window midpoints, with no rescale.
    - **SW-S**: experiment 743's mean-preserving spline of the index
      (`ml-experiments/00743-*/e00743_spline.py`), after [Ruiz-Arias
      (2022)](https://doi.org/10.1016/j.solener.2022.10.038), with the index bounded at zero by a
      minimum-curvature quadratic programme where the spline dips below zero.
    - **SW-R**, a smooth rescale: SW-H's shape times a correction factor that is itself PCHIP
      through window midpoints, refined by fixed-point iterations until every window's mean is
      within 0.1% of its native mean, or 20 iterations. Both factors are smooth, so the product has
      no corner at the midpoints.
- **Longwave.** **LW-P**, production's PCHIP through window midpoints; **LW-L**, the linear
  reference through window midpoints; **LW-S**, experiment 743's mean-preserving spline applied to
  raw longwave with a constant weight, which keeps every window's mean exactly.
- **Precipitation.** **PR-P**, production's linear rate between stamps, anchored at the window's
  end; **PR-L**, the linear reference through window midpoints; **PR-M**, the least-curved
  non-negative curve that keeps every window's mean exactly, solved with experiment 743's
  minimum-curvature programme given equal weights. A window with zero precipitation stays dry under
  PR-M, because its half-hours must average to zero and none may be negative.
- **Instantaneous variables.** **IN-L**, production's linear interpolation between stamps, which is
  also the linear reference; **IN-H**, PCHIP; **IN-A**, modified Akima interpolation
  (`scipy.interpolate.Akima1DInterpolator` with `method="makima"`); and **IN-C**, a not-a-knot
  cubic spline (`scipy.interpolate.CubicSpline`), all three through the stamps. IN-C is the only
  method here whose second derivative is continuous, so the only one with no corner at the stamps.
  IN-C was added on 2026-12-04; "Amendments made after the smoke tests" says why.

**Some gate outcomes are fixed by the algebra of a method, so those methods are descriptive rows
and not planned contrasts.** The table states what each method guarantees before any data are read.
"Measured" means the data decide.

| Method | G1 (steps and corners) | G3 (bounds) | G4 (window means) |
|---|---|---|---|
| Step-hold | Fails S1: a jump at every window edge | Passes | Passes exactly |
| SW-P | Expected to fail S2: its index has SW-L's corners at every midpoint, scaled per window | Measured (index above 1.5) | Passes exactly |
| SW-L | Fails S2: it is the reference | Passes: index at least 0 | Measured; not kept in general |
| SW-H | Measured: slope continuous | Passes: PCHIP does not overshoot its knots | Measured; not kept in general |
| SW-S | Measured: slope continuous where the bound does not bind | Passes: index at least 0 | Passes exactly |
| SW-R | Measured: slope continuous | Passes: both factors at least 0 | Passes: within 0.1% by construction |
| LW-P | Measured: slope continuous | Passes | Measured; not kept in general |
| LW-L | Fails S2: it is the reference | Passes | Measured |
| LW-S | Measured: slope continuous | Measured | Passes exactly |
| PR-P | Fails S2: linear between stamps | Passes | Fails in general: half a window late |
| PR-L | Fails S2: it is the reference | Passes | Fails in general, and rains into dry windows |
| PR-M | Measured on wet stretches | Passes: at least 0 by constraint | Passes exactly |
| IN-L | Fails S2: it is the reference | Passes: the depression stays at least 0 | Not applicable |
| IN-H | Measured: slope continuous | Passes: PCHIP keeps the depression at least 0 | Not applicable |
| IN-A | Measured: slope continuous | Measured: can overshoot below a zero depression | Not applicable |
| IN-C | Measured: slope and curvature continuous | Measured: can overshoot below a zero depression | Not applicable |

**Every method is a continuous function of time, and each test samples that function where the
test needs a value.** Test 1 samples each method at the truth's own instants (the hour, for an
hourly instantaneous truth) or averages the method over the truth's own periods (the hour or the
half-hour ending at the stamp, for a period-mean truth). The recipe hands step 2 a half-hour's
instantaneous value at the half-hour's midpoint, 15 minutes before its end label, to match the
half-hour means of period variables and of power. Production evaluates at the end label, and
solar network PLP at the midpoint, so step 2 reproduces each control's own convention.

**The run's first step and the switch from 3-hourly to 6-hourly steps at 144 h are handled
explicitly.** Every method takes the real stamp times, so the uneven spacing at the switch (window
midpoints 4.5 hours apart, from 142.5 h to 147 h) needs no special case. Before the first window
midpoint (1.5 h) and after the last, every midpoint method holds the nearest value flat, as
production does, and the mean-keeping methods cover the first window from its own mean. The first
window carries no period mean at lead 0, which every method treats as absent.

### Test 1: rebuilding known weather

**Test 1 averages or samples observed and reanalysed weather into windows exactly as ENS reports
each variable, rebuilds the series with each method, and scores the rebuilt series against the
original.** A period mean becomes the mean over each window ending at the stamp, and an
instantaneous variable becomes the value at the stamp. The windowed values come from the truth
itself, so Test 1 measures only the interpolation error, with no forecast error mixed in. Test 1
scores valid times before 2026-07-01, and adds later weather only under the rule in "The
maintainer's decisions" below.

**Each truth day is rebuilt inside two pseudo-runs, one per step regime, built on ENS's exact step
grid.** A pseudo-run starts at 00 UTC on its initialisation day and has ENS's 85 stamps: every 3
hours to 144 h, then every 6 hours to 360 h. A truth day D is scored from the pseudo-run
initialised at 00 UTC on D minus 2 days (leads 48 to 72 h, 3-hourly windows ending at 00, 03, ...,
21 UTC) and from the pseudo-run initialised at 00 UTC on D minus 7 days (leads 168 to 192 h,
6-hourly windows ending at 00, 06, 12, and 18 UTC). Every day of every truth is scored in both
regimes. The first and last windows of every pseudo-run are never scored, so a global method such
as the mean-preserving spline is always scored away from its ends. Two diagnostics outside the
gates use the same construction: the switch, from the pseudo-run initialised at D minus 6 days
(the 12 hours either side of lead 144 h), and the first step, from the pseudo-run initialised on D
(leads 0 to 12 h).

**A truth can test only the shape that its own resolution can see, so each method is scored at
each truth's own resolution, and "most like real weather" means only what each truth can show.**
An hourly truth shows whether a method rebuilds the three hourly values inside a 3-hour window, but
an hourly truth cannot show anything about the two half-hours inside an hour. Only shortwave has a
half-hourly truth. No truth on disk tests the :30 value of an instantaneous variable, so the
recipe's half-hourly values of temperature, dew point, wind, and pressure rest on the hourly tests
and on the smoothness gate.

| Truth | Variables | Resolution and convention | Points and span | What the truth can test | What the truth cannot test |
|---|---|---|---|---|---|
| CAMS radiation service, at the six solar farms and the 22 demand points | Shortwave | Hourly means, stamped at the hour's end (checked: every file holds 1-hour steps) | Farms A to F and points D1 to D22, 2019-09-01 to 2026-06-30 | 3-hour and 6-hour windows rebuilt as hourly means | Anything inside an hour |
| SARAH-3 (CM SAF satellite record) | Shortwave | Half-hourly instantaneous snapshots, 0.05-degree grid over the UK | The 28 farm and demand points, the 10 MIDAS Open radiation stations, and 200 points drawn once at random from the ENS store's cells, 2021-01-01 to 2026-06-30 | Windows rebuilt as half-hours, with a snapshot standing in for a half-hour mean | Anything finer than a half-hour; a snapshot adds cloud noise that a mean would not have |
| CAMS at 15 minutes (optional, below) | Shortwave | 15-minute means | The 28 farm and demand points, 2024-04-01 to 2026-06-30 | Half-hour means exactly | Anything finer than 15 minutes |
| MIDAS Open radiation stations | Shortwave | Hourly totals, stamped at the hour's end | 10 stations, 2017 to 2025 | As for CAMS hourly, on a pyranometer | Anything inside an hour |
| ERA5 (`stage1_box`, ARCO-ERA5) | Every group | Hourly; accumulations over the hour ending at the stamp, every other variable at the stamp | 121 cells of 0.25 degrees around the trial area, 2019-09-01 to 2026-06-30 | 2 hidden hourly values per 3-hour step and 5 per 6-hour step | The :30 value of an instantaneous variable |
| MIDAS Open hourly weather stations | Temperature, dew point, 10 m wind | Hourly; wind is a 10-minute mean ending 10 minutes before the stamp | 30 hourly stations (18 with wind), 2017 to 2025 | As for ERA5, on measured weather | The :30 value |

**CAMS ranks above SARAH-3 as a description of past sunshine, but SARAH-3 is the only half-hourly
shortwave truth on disk.** The [past-weather solar study](../../studies/past-weather/solar.md) found
that an XGBoost model given CAMS had a mean absolute error of 5.09% of capacity at the six solar
farms, against 5.49% given SARAH-3. Both are therefore primary truths for shortwave, CAMS at hourly
resolution and SARAH-3 at half-hourly resolution. The SARAH-3 README found that the slots 60 and 30
minutes before an hour-ending CAMS label match CAMS best, so the slot stamped 30 minutes before a
half-hour's end label stands for that half-hour. The SARAH-3 build checks that convention with a
lag scan against CAMS hourly at the points the two truths share, and stops unless the convention's
lag gives the smallest mean absolute difference. On the smoke test's SARAH-3 extract (about
100,000 hours), the convention's lag gave 16.1 W/m², against 26.7 W/m² with the slots moved 30
minutes earlier and 29.3 W/m² with the slots moved 30 minutes later.

**15-minute CAMS replaces SARAH-3 as a primary truth for shortwave whenever the 15-minute file is
on disk, and SARAH-3 becomes secondary.** `e00744_truth.primary_truths` makes the switch. The
download's README and validation record confirm the two conventions that Test 1 relies on: each
value is the service's 15-minute irradiation (Wh/m² per 15 minutes) multiplied by 4, a mean
irradiance in W/m², and each value is labelled at the end of its 15 minutes. The four 15-minute
values of each hour average to the hourly CAMS file's value within 0.00023 W/m² at all 28 points.
Test 1 makes each half-hour from the two 15-minute values ending at and 15 minutes before the
half-hour's end, and gives the half-hour the lower of their two reliability flags.

**Every CAMS result is reported twice, in every table of both tests: with every hour, which
decides the gates, and as a "reliable" variant.** The reliable variant drops every ENS window that
holds an hour with CAMS's reliability flag below 0.9, and every knot that touches such a window.
About 10% of CAMS hours have a reliability below 0.9, almost all at dawn and dusk. A 3-hour or
6-hour window is dropped whole when one of its hours is unreliable, so the reliable variant drops
about 40% of Test 2's CAMS hours.

**Every method is scored on the same samples.** Within each series, a sample is scored only where
the truth and every method are finite, and a knot only where every sample the knot statistics
read is finite for the truth and every method. A MIDAS Open station is scored only where at least
80% of the hours between its first and last complete hour in the scored span hold a value, so a
station that opened or closed part-way is kept for the years it reported, and the report prints
how many stations each group scores.

**ERA5 is the only truth for longwave, precipitation, 100 m wind, and surface pressure, and ERA5
has joins of its own.** ERA5 is a weather model constrained by observations, so its hourly shape is
realistic but smoother than a point measurement, and a method that wins against ERA5 has rebuilt
the physics of ECMWF's Integrated Forecasting System, which ENS also runs. ERA5's accumulations come
from forecasts started at 06 and 18 UTC and its analyses from 12-hour assimilation windows that
join at 09 and 21 UTC, so ERA5's own S1 and S2 are reported by knot hour, and every ERA5 smoothness
result has a sensitivity row without the knots at 06, 09, 18, and 21 UTC. MIDAS Open has no
precipitation in the files on disk, and none is fetched.

### Test 2: real forecasts

**Test 2 interpolates real ENS runs with each method, member by member, and its main job is the
smoothness gate on the half-hourly series the networks will read.** Each of the 51 members is
interpolated before the members are averaged, and wind speed and humidity are derived per member,
as the advice of [experiment
705](../00705-production-export-bundle-for-the-primaries-step-5-network/result.md) requires. For a
linear method the ensemble mean of a variable is interpolated directly, because averaging and
linear interpolation commute; the spread, speed, and humidity still need the members. G1 is
checked on the ensemble mean, the ensemble standard deviation, and member 0. Forecast error is far
larger than interpolation error at long leads, so Test 2's error contrasts confirm Test 1 only at
the short lead bands (12 to 84 h in the 3-hourly regime, 150 to 198 h in the 6-hourly regime).

- **Runs.** Up to one 00Z run a week from 2024-04-02 (about 115 runs) with valid times before
  2026-07-01, at the size that "Sizing Test 2 from the smoke test" below sets. The ENS store's H3
  resolution-5 cells are read as experiments 666 and 742 read them (`pl.scan_delta` on `NWP` under
  `DATA_PATH_INTERNAL`, one cell at a time). A member with a missing value is dropped from its run,
  and a run whose control member is incomplete is skipped, as `studies.dp_ens_weather` does.
- **Cells.** The H3 cells that hold the six solar farms, the three wind farms, and the 22 demand
  points: about 30 cells, fewer where points share a cell.
- **Truths.** CAMS hourly and SARAH-3 for shortwave at the farm and demand points, and ERA5 hourly
  at the ERA5 cell that holds each point for every other group. Test 2 reads SARAH-3 from an
  extract made once at Test 2's points, and refuses to run without the extract.
- **The switch at 144 h.** Every knot at a lead from 132 h to 156 h keeps its exact lead, and the
  error table holds a separate row for leads from 132 h to 156 h, so the report can show any step
  or error change at the switch from 3-hourly to 6-hourly steps.

### Metrics

**Every metric is fixed here with its unit and its better direction.** A "knot" is a time where a
method's pieces join: a window edge, a stamp, or a window midpoint. The smoothness statistics are
computed at all three knot sets and reported by knot hour (such as 09:00 or 10:30 UTC); G1 gates
the knot hours of each method's own joins and of production's joins, as "Inference and the
decision rule" sets out.

| Metric | Definition | Unit | Better |
|---|---|---|---|
| Error | Mean absolute error and root-mean-square error of the rebuilt series against the truth, at the truth's resolution | W/m², mm/h, °C, m/s, hPa | Lower |
| Window-mean error | Rebuilt window mean minus native window mean, as a root-mean-square value and as a share of the mean native window value | Variable's unit, and % | Nearer zero |
| Bounds | Count of half-hours with shortwave, longwave, or precipitation below zero, or a dew point above the temperature; share of daylight half-hours with a clear-sky index above 1.5 | Count, % | Lower |
| Step excess S1 | Mean over the knots at one knot hour of the absolute change across the knot minus the mean absolute change one sample before and one sample after, minus the same quantity for the truth at the same knots (zero in Test 2); Test 1 also reports the summed excess over the truth's summed neighbouring change at the same knots, as a ratio | Variable's unit (ratio reported) | Lower |
| Corner excess S2 | As S1 for the absolute second difference | Variable's unit (ratio reported) | Lower |
| Roughness ratio R | Mean absolute second difference of the rebuilt series over the same quantity of the truth, at the truth's resolution; reported, not gated | Ratio | Read with the error: well below 1 means detail smoothed away |
| Timing shift | The shift, in half-hours from -360 to +360 minutes for precipitation and -180 to +180 minutes for the other groups, that minimises the mean absolute error against the truth; a positive shift moves the rebuilt series later, so a method that runs late is best at a negative shift, and the report gives each method's lateness as the negative of its best shift | Minutes | Nearer zero |
| Dry-window leakage | Share of half-hours in a window with zero native precipitation that the method gives rain | % | Lower |

**Where a knot falls between two samples, the change across the knot is the difference of those
two samples; where a knot falls on a sample, the change across the knot is the larger of the two
differences that touch the sample.** The second difference at a knot is the mean of the second
differences at the two samples nearest the knot. At half-hour resolution with values at half-hour
midpoints, every stamp, edge, and midpoint (on the hour or at hh:30) falls between two samples. At
an hourly instantaneous truth, a stamp falls on a sample. S1 and S2 are compared with the
allowance in the variable's unit, so no denominator enters G1. Test 2 has no truth at the
half-hours it gates, so the truth's own S1 and S2 are taken as zero there, and Test 2 reports no
ratio.

**A strongly negative S1 is flagged, not passed silently.** PCHIP sets its slope to zero at a local
peak or trough, so a PCHIP series can change less across a knot than at its neighbours. Any knot
hour where a method's S1 is below minus the S1 allowance is reported as flattening, with an
example day.

**A 1% margin on the rebuilt weather is conservative for the forecasts.** Test 2 will show how small
the interpolation error is beside the forecast error at every lead, and a method within 1% of
production's rebuilt-weather error changes a forecast's input by far less than the forecast's own
error. The input gates do not measure steps or corners in a forecast's power output; step 2 gates on
those.

### Inference and the decision rule

**Each group's recipe must pass four gates, and the full rule, with every threshold, is in the
`decision_rule` field above.**

- **G1, smoothness.** S1, pooled over the method's gated knot hours, is at most 10% of the
  step-hold reference's excess over the truth, and S2 at most 25% of the linear reference's, each
  reference's excess pooled over the reference's own joins ("G1 pooled against pooled" gives the
  rule). A cell whose reference excess is at or below zero, or whose 95% interval includes zero,
  is not gated. Test 2 checks the ensemble mean, the ensemble spread, and member 0, and decides G1
  where it disagrees with Test 1.
- **G2, accuracy.** On Test 1, against each primary truth and in each regime, the method is not
  worse than production's by 1% of production's mean absolute error, judged by the upper end of a
  Bonferroni interval.
- **G3, physical bounds.** No more violations than production, and fewer than 0.01% of half-hours.
  The count of half-hours with a dew point above the temperature comes from Test 2 only, because
  only Test 2 holds the half-hourly temperature and dew point that a network reads together.
- **G4, mean keeping.** For period means, the window means are kept to within 0.5% in
  root-mean-square terms.

#### G1 as amended before any number

**G1 was amended on 2026-12-04, after the code review and before any number of the full run: each
allowance now comes from the reference's own knot set, and only the knot hours where a method or
production joins its pieces are gated.** The plan as first written set the allowance knot hour by
knot hour, from the reference's excess at that knot hour. At a knot hour where the reference does
not join its pieces, such as a window midpoint for the hold, the reference's excess is close to
zero, so the allowance there was close to zero, and any method would fail on noise.

- **The allowance.** For S1, 10% of the hold's mean excess per knot over the truth's, pooled over
  every window edge; for S2, 25% of the linear reference's, pooled over the linear reference's
  joins (window midpoints for SW-L, LW-L, and PR-L; stamps, which are the window edges, for IN-L).
  One allowance is computed per truth (Test 1) or series (Test 2), per group, and per regime.
- **The gated knot hours.** Every knot hour of the method's own joins and of production's joins:
  window edges for the hold, SW-S, LW-S, PR-P, PR-M, IN-L, IN-H, IN-A, and IN-C; window midpoints
for
  SW-L, SW-H, SW-R, LW-P, LW-L, and PR-L; both for SW-P. Every method is therefore gated where
  production joins, so a recipe cannot pass by being smooth at its own joins while keeping a step
  where production had one. PR-P joins at the stamps, which are window edges, so its stamp
  corners are gated. Knot hours outside those sets are reported, not gated.
- **The minimum count.** A knot hour is gated only if it holds at least 200 knots. A knot hour at
  the edge of daylight or of a wet stretch can hold a handful of knots, where one unusual day
  decides the mean; 200 knots is more than half a year of daily knots at one point, and every
  knot hour of a full truth's span or of Test 2's 121 runs at 31 points that is not at such an
  edge holds far more.
- **The comparison.** In the variable's unit, as excess over the truth's excess at the same knots
  (Test 2 takes the truth's excess as zero). Dividing both sides by the truth's neighbouring
  change, as the first plan did, cannot change a pass or a fail, so the ratio is reported only.

**Shortwave's S1 and S2 are gated on the clear-sky index, at knots where the sun is high, because
in W/m² the linear reference's S2 allowance can be negative.** SW-L is linear in the clear-sky
index, so its half-hourly shortwave takes the curvature of the clear sky. At SW-L's 6-hourly joins
(03:00, 09:00, 15:00, and 21:00 UTC) the neighbouring half-hours near sunrise and sunset bend more
than the join itself does. In the first smoke test the linear reference's pooled S2 in W/m² was
therefore below zero on Test 2's ensemble mean and member 0, and no method could pass there. The
maintainer decided on 2026-12-04, before any number of the full run, how the rule reads:

- **The space.** Shortwave's S1, S2, and allowances are computed on the clear-sky index, the space
  every shortwave method interpolates in. The clear sky's own curvature then leaves the statistic.
- **The sun gate.** A knot counts only if the sun is at least 10 degrees above the horizon at the
  start and the end of every half-hour of the knot's stencil: the samples two before to three after
  a knot between samples, and two before to two after a knot on a sample. Near sunrise and sunset
  the clear-sky index divides by a small number, so the index is noisy there.
- **No clamp.** An allowance at or below zero is not raised to zero; the cell is not gated, as "The
  no-clamp case" below says. In the second smoke test none of Test 2's 1,998 gated statistics had
  an allowance at or below zero. In Test 1, against 15-minute CAMS
  in the 6-hourly regime, the S2 allowance on the clear-sky index was below zero (interim, 3
  months): the truth's own corner excess at SW-L's joins exceeded SW-L's. "The no-clamp case" below
  gives the rule the maintainer's delegate fixed for it.
- **The W/m² version.** S1 and S2 in W/m² are still computed in daylight and reported, not gated.
  The `space` column of the knot tables says which version a row holds (`unit` or
  `clear_sky_index`).

**The two references are gated like every other method.** The hold fails S1 and the linear reference
fails S2 by construction, because each reference's allowance is a fraction of the reference's own
pooled excess: 10% for the hold and 25% for the linear reference.
An earlier version of `e00744_report.py` exempted the linear reference from S2. IN-L is both
production's instantaneous method and that group's linear reference, so the exemption let IN-L pass
S2 unexamined, and the first smoke report recommended IN-L for five groups on that ground alone.

**The no-clamp case: a cell whose reference excess is at or below zero is not gated.** On
2026-12-04, before any number of the full run, the maintainer's delegate fixed the rule for the case
above. The smoke value had been seen: in Test 1 against 15-minute CAMS, 6-hourly regime, shortwave
S2 on the clear-sky index, the truth bends more at SW-L's joins (09:00 and 15:00 UTC) than SW-L
does, the allowance was -0.0012, and every method's G1 factor was infinite, so the fallback tied
all methods.

- **The rule.** Where a reference's pooled excess for a cell (truth or series, group, regime,
  statistic) is at or below zero, the reference shows no feature beyond the truth's own to remove.
  The cell is not gated for that statistic, so no gated row has an allowance that is not positive
  and no factor is infinite.
- **Not a failure.** A cell excluded by the rule is not applicable. It fails no method, and a method
  is not counted as untested there. G1 needs at least one gated cell per truth or series and regime,
  across the statistics that remain. A truth with no gated cell at all for a group and regime fails
  G1 for every method, and the report prints that case loudly.
- **Reported.** `e00744_report.py` prints each excluded cell in its own table, "ungated: reference
  excess <= 0", with each method's pooled excess.

#### Amendments made after the smoke tests

**On 2026-12-04 the maintainer added a fourth instantaneous method, IN-C, and a fallback recipe
rule, after the second code review and before any number of the full run.** The smoke-test numbers
had been seen: in the 3-hourly regime IN-H and IN-A failed S2, the corner gate, for the
instantaneous groups. The reviewer's synthetic test explained why. On smooth random signals sampled
every 3 hours, IN-H's corner excess was 1.14 times the S2 allowance and IN-A's 1.05 times, while a
cubic spline's was 0.60 times. PCHIP and modified Akima keep the slope continuous at a stamp but not
the curvature, and the S2 allowance, a quarter of the linear reference's corner excess, is tighter
than the corner a slope-continuous method leaves. The plan's prediction (4) that IN-H and IN-A pass
G1 stays as written, and the plan makes no prediction for IN-C.

- **IN-C.** A not-a-knot cubic spline through the stamps, run member by member before averaging,
  with dew point interpolated as the dew-point depression and wind as its u and v components, as
  for the other instantaneous methods. IN-C joins at the stamps, ranks after modified Akima in the
  tie order, and adds 10 contrasts, so the family holds 46 and each interval is at 99.891%.
- **No new longwave method.** A mean-preserving method with a continuous second derivative for
  longwave would be SW-S's construction applied to longwave, and LW-S is already that construction.
- **The fallback.** If no method passes all four gates in a group, the recommended method is the one
  passing G2, G3, and G4 with the smallest pooled G1 excess over allowance, and the report gives the
  factor by which that method fails G1. The verdict is then at most partly supported. Where the
  fallback is production, or no candidate passes G2, G3, and G4, the report prints "production kept"
  with its reason and no factor.
- **No method passes G1 untested.** A method passes G1 only if every primary truth of Test 1 and
  every series of Test 2 holds at least one gated knot hour in each regime, across the statistics
  whose cells are gated (see "The no-clamp case"). Without this condition, a method whose knot
  hours all fell below 200 knots would pass by default.

#### G1 pooled against pooled

**On 2026-12-04, before any number of the full run and after the smoke numbers had been seen, the
maintainer's delegate changed the G1 test from "every gated knot hour is at most the allowance" to
"the excess pooled over the gated knot hours is at most the allowance".** The third Opus code review
found that the earlier test compares a single knot hour's excess with an allowance that is a mean
over every knot hour of the reference, so a method fails if it is bad at one hour even when it is
good on average. The review's check: IN-C's S2 excess is at most 0.31 of IN-L's at every knot hour,
yet IN-C fails at its worst hour, because that hour lies above the pooled mean that sets the
allowance. The smoke numbers (interim, 3 months of Test 1 and 12 runs of Test 2) had been seen when
the decision was made, and the rule was fixed before the full run's tables were read.

- **The pooled test.** For each method, truth or series, group, regime, and statistic, the method's
  excess is the knot-weighted mean over its gated knot hours (those of its own joins and of
  production's joins that hold at least 200 knots). The method passes the cell if the pooled excess
  is at most the allowance, 10% of the hold's pooled S1 or 25% of the linear reference's pooled S2.
  A method passes G1 in a test if it passes every cell and holds no untested truth or series and
  regime.
- **The worst knot hour.** The largest single knot hour's excess over allowance is printed for every
  method as a diagnostic, `worst_hour`, and gates nothing. The fallback's factor is the largest
  pooled excess over allowance, the same quantity the gate uses.
- **A continuous ungated rule.** A cell is gated for a statistic only if the reference's pooled
  excess is positive and its 95% block-bootstrap interval excludes zero. Test 1's stored sums are
  monthly, so its blocks are calendar months, the finest block that the stored sums allow; Test 2's
  blocks are 14 days (two weekly runs). Each interval uses 10,000 resamples of the block totals
  with the same routine as the planned contrasts. A cell that fails the rule is reported in the
  ungated table with the reference's pooled excess and interval, and counts as not applicable.
- **Test 2 decides.** Test 2 uses real forecasts and needs no truth, so it decides G1 where it
  disagrees with Test 1. The report prints each method's G1 in both tests, lists the methods on
  which they disagree, and prints on each recipe line both results and which test decided.
- **The dew point above the temperature.** A method whose interpolant can overshoot (a cubic spline
  or modified Akima, unlike PCHIP) can take the dew-point depression below zero between stamps, and
  so put the dew point above the temperature. G3 for the dew point therefore fails by construction
  for any such non-monotone method. The report also prints, outside the gates, the
  bound with the interpolated depression floored at zero, which leaves no half-hour with the dew
  point above the temperature. The floor's effect on the dew point's errors and on S1 and S2 is not
  stored, so the variant is not gated.

**The planned contrasts are the 46 comparisons of a candidate with production that the algebra has
not already settled.** Shortwave has 12 (SW-H, SW-S, and SW-R, in two regimes, against two truths),
longwave 2, precipitation 2, and temperature, dew point, 10 m wind, 100 m wind, and surface pressure
6 each (IN-H, IN-A, and IN-C, in two regimes). SW-L, LW-L, and PR-L fail G1 by construction and are
descriptive rows. Each interval is at 99.891% (Bonferroni over 46), with 100,000 resamples, so each
tail holds 54 draws. Test 2 repeats the 46 contrasts at its two short-lead bands as a second family.

**Recipe choice.** Production's method stays wherever production's method passes all four gates,
unless an alternative is better by more than 1% with confidence; the rule keeps the step 2 retrain
from changing a variable for no reason. Among passing methods, the lowest Test 1 error wins, and a
tie goes to the simpler method. For precipitation, the smallest window-mean error wins among the
methods passing G1, G2, and G3, because ERA5's hourly precipitation is a weak truth for timing and
keeping the window totals is what the native value guarantees. Temperature and dew point share one
method. Where no method passes all four gates, the fallback in "Amendments made after the smoke
tests" names a method and the factor by which the method fails G1.

**Intervals are block bootstraps of block totals, which keep serial and spatial correlation and
weight each row by its count.** Each row of the loss table is one point and one UTC day (Test 1) or
one point, one run, and one lead band (Test 2), holding the sums of each method's absolute and
squared errors and the row count. Rows are totalled per block (7 consecutive days in Test 1, 4
consecutive weekly runs in Test 2, every point of the block together), and a resample draws whole
blocks and divides the drawn total of the paired difference by the drawn count, as
`studies.bootstrap.bootstrap_month_totals` does. That function fixes 2,000 resamples, so this
folder's copy takes the resample count as an argument, and `e00744_report.py` checks, every time
it runs, that the copy returns `bootstrap_month_totals`'s bounds exactly at 2,000 resamples and
95%. A difference in mean
absolute error is read as a share of production's point estimate, which the rule treats as fixed.

**The verdict mapping is fixed before the run.** In order: `invalid` if a method read truth from the
scored period or another run; `refuted` if no shortwave method, production's included, passes all
four gates; `supported` if all eight groups have a recipe passing all four gates and no group is
in conflict with Test 2; `partly supported` otherwise, which includes every group whose recipe
comes from the fallback. Every number computed before the final scoring, such as the
smoke test's, is labelled interim.

### What this experiment hands to step 2

**Step 2 receives a recipe table, the module that implements it, the diagnostics to check its own
inputs and forecasts with, and fixtures for a port.**

- **The recipe.** One row per `Nwp` column: the method, its parameters, its knot set, the
  first-step and 144-hour rules, the gap rule (no interpolation across a missing window), the
  evaluation point (the half-hour's midpoint), and the Test 1 and Test 2 numbers that chose the
  method.
- **`e00744_interp.py`.** Every method of this page, production's included as the reference, as
  functions of one run's `(stamps, members)` array, in this experiment's folder. Steps 2 and 3
  import the module with this folder on `PYTHONPATH`; production code never does.
- **The diagnostics.** S1, S2, R, window-mean error, bound counts, and timing shift in the same
  module, so step 2 measures the same statistics on its half-hourly inputs.
- **Fixtures.** This experiment stores no fixture arrays. Every method in `e00744_interp.py` is a
  deterministic function of one run's arrays, so a port to production can draw its own fixtures
  from any stored ENS run and show that the port reproduces the recipe.
- **When the verdict is refuted, or a group's recipe came from the fallback.** If no shortwave
  method passes all four gates, the verdict is refuted, and step 2 receives the diagnostics, the
  module, and the table of every method's gate results, but no recommended shortwave recipe;
  production's shortwave method stays, and the maintainer decides what follows. For a group whose
  recipe came from the fallback, step 2 receives the method with its G1 factor and the gates it
  passed, labelled as a fallback, and for a group where production was kept, production's method
  with the reason. Step 2 treats a fallback recipe as a candidate to test, not as a finding that the
  steps are removed. The general fallback amendment ("Amendments made after the smoke tests"), which
  recommends the best-ranked method for every group, and this specific rule for a refuted verdict
  conflict for shortwave. The specific rule governs: when the verdict is refuted, the report prints
  the best-ranked shortwave method as a fallback for the maintainer's decision, and production's
  shortwave method stays.
- **What step 2 must fix before it fits anything.** Its non-inferiority margin on each forecast's
  skill, its seed count (experiment 743 found ten seeds per arm the minimum for solar network PLP),
  and its output-level step statistic: experiment 742's edge excess, on the median and on the q05
  and q95 bands.

**Step 2 has a fast path, which the maintainer approved as a separate experiment; the fast path
does not change this experiment.** The
path is production's methods applied to every input, with no input held flat inside a window, plus a
prediction-only check that feeds the new inputs through the stored networks and measures the edge
excess of their output, as experiment 743's audit did for solar network PLP. The fast path would
show quickly whether the steps go; only a retrain shows the skill.

### The 15-minute CAMS download

**A 15-minute CAMS download at the 28 farm and demand points would be the best half-hourly shortwave
truth; the maintainer approved the download, which does not hold up the run.** Every CAMS file on
disk holds 1-hour steps; the service also offers 15-minute and 1-minute steps. The download follows
the `data-download` and `data-validation` skills. The download for 2024-04-01 to 2026-06-30 has
landed and passed its validation: 2,206,848 rows, one for every 15 minutes at every point, with no
null value. A second fetch, extending the file back to 2019-09-01, is running. The maintainer
decided on 2026-12-04, before any number, that Test 1 scores 15-minute CAMS over the whole fetched
span from 2019-09-01 to 2026-06-30, once the extension lands and passes its validation. If the
extension is not ready when the other Test 1 jobs are, those jobs run first and the 15-minute CAMS
job runs afterwards as a job of its own (`E00744_CAMS15=1 e00744_launch_test1.sh`).

- **Size.** 28 points over 2024-04-01 to 2026-06-30 (821 days) at 96 values a day: about 2.2
  million rows, about 260 MB of raw CSV, and about 35 MB as Parquet.
- **Requests.** One request per point per calendar year, as the existing hourly fetches make: 84
  requests, three at a time, using the Atmosphere Data Store account and the CAMS licence that the
  existing CAMS fetches already use. No money is spent. The script measures one request before
  the rest, and a fresh agent reviews the script before its first run.
- **Checks.** 96 rows a day at every point; the four 15-minute values of each hour averaging to the
  stored hourly value within rounding (the service recomputes old data, so a small difference is
  recorded, not hidden); and no value above the service's clear-sky value.
- **Where.** The download is small point time series, not a gridded archive, so it can run on the
  workstation.

### The maintainer's decisions

**The maintainer approved the plan on 2026-12-04 and answered each open question.**

- **The 15-minute CAMS download is approved.** A separate session fetches the data into
  `data/studies/weather/CAMS/fifteen_minute/` with `e00744_fetch_cams15.py` in this experiment's
  folder.
- **The gate thresholds are approved:** S1 at 10% of the step-hold reference's excess, S2 at 25%
  of the linear reference's excess, G2 at 1% of production's mean absolute error, and G4 at 0.5%.
- **The scope is approved.** Mean sea-level pressure, total cloud cover, geopotential height, and
  precipitation type stay uncovered, dew point follows temperature's method through the dew-point
  depression, and no MIDAS Open rain is fetched.
- **Weather after 2026-06-30 may be used, because this experiment scores weather and reads no
  power value.** The hold-out from 2026-07-01 protects power forecasts, and no power enters any test
  here. The site-list helpers in `studies.pv_dataset`, which return the farms' points, scan the
  power table for row counts only. Weather after 2026-06-30 is added only where a test needs the
  rows: Test 2 extends past 2026-06-30 only if the sizing rule below asks for more runs than the
  weeks before 2026-07-01 hold, and Test 1 extends a truth only if the truth has fewer than 365
  days before 2026-07-01. Every such use is listed under "Deviations from the plan".
- **`e00744_interp.py` stays in this experiment's folder.**
- **Step 2's fast path is approved as a separate experiment.**

**Experiment 745 measured production's corners in the shipped power forecasts, and the corner gate
S2 on the instantaneous variables is the gate most likely to matter downstream.** The figures below
are descriptive and change no gate. On the median forecast, the worst corner at a window edge
exceeds observed power by 0.49 percentage points of capacity at the Primaries, 0.60 at the BSPs,
0.95 at the GSPs, and 0.70 at the wind farms, where 0.70 points is 76% of wind's typical
half-hourly change. The wind network reads only wind speed, wind direction, and temperature,
through `TabularFeatureEngineer`, and production interpolates all three linearly between stamps.
The pre-registered gates stand unchanged.

### Which `ml_core` built the stored summaries

**Every stored Primary, BSP, and GSP summary was built after production's radiation resampler
reached `main`, by code whose upsampler matches the pinned `ml_core`.** The production repository
records no build commit, so the commit was found from the files' modification times and the
production repository's history.

- **The Primary summaries.** `00607-*/work/ens_summary/` holds 944 daily runs. The 821 runs from
  2024-04-01 to 2026-06-30 are hard links to experiment 397's files, written on 2026-10-30. Of
  those 821 runs, 365 were summarised from stored member frames, not from the ENS store: the 73
  frames of the stage 1 pilot, written on 2026-10-14, and the 292 frames of experiment 48, written
  on 2026-10-16. The 123 runs from 2026-07-01 to 2026-10-31 were written on 2026-11-06 by
  experiment 607 through experiment 561's builder.
- **The BSP and GSP summaries.** `00633-*/inputs/ens_summary_nodes/` links the 821 files that
  experiment 415 wrote on 2026-10-30 and adds 123 runs written on 2026-11-07.
- **Every builder calls production's `_upsample_nwp_to_half_hourly`**, either through
  `e00048_build_frames._half_hourly_rows` or through `studies/stage1_pilot/demand_build_ens.py`.
- **The commits on the production repository's `main` at the build times** are 4cdacee09
  (2026-10-14), b1b6afb6e (2026-10-16), ef8555b96 (2026-10-30), and 4a6ebcbd3 (2026-11-06 and
  2026-11-07). The radiation resampler reached `main` on 2026-10-13 (merge 53d2ee853 of PR 1166),
  before every build.
- **Between each of those four commits and the pinned f9dcd2277,** `_radiation.py` is unchanged,
  and `_nwp.py` changes only in how the upsampler picks its grouping columns (commit 84609f50d,
  PR 1705). That change gives identical output for the builders' columns. No other commit on any
  branch of the production repository touches either file between 2026-10-13 and 2026-11-18, so
  the result does not depend on which branch a build ran on.
- **The equivalence check** rebuilds 5 runs at 3 cells with the pinned `ml_core`
  (`e00744_check_summaries.py`) and compares the rebuilt summaries with the stored ones to 1e-5,
  as [experiment
  661](../00661-pv-ens-time-resolution-shortwave-interpolation-audit-and-bias-adapter/result.md)
  did on 15 runs. The runs cover the four builds: 2024-06-18 (built from the ENS store on
  2026-10-30), 2025-07-01 (a stage 1 pilot frame), 2025-07-02 (an experiment 48 frame), and
  2026-08-18 (built on 2026-11-06) for the Primary summaries, and 2026-08-18 for the BSP and GSP
  summaries.

**The rebuilt summaries match the stored summaries bit for bit on all 5 runs.** The largest
absolute difference over every mean and standard-deviation column of the 5 runs at 3 series each
is 0, and every stored row has a rebuilt row (7 CPU seconds, 742 MB peak). Experiment 745 (an
audit of steps and corners in production's half-hourly inputs, not yet published) found the same
match on 3 ENS runs of the Primary, BSP, and GSP summaries against the pin f9dcd2277. The
manifest of the Primary bundle pins `ml_core` at 2c1bb51fe (2026-10-28), and 2c1bb51fe has the
same upsampler: its `_radiation.py` is identical to the pin's, and its `_nwp.py` differs only by
the grouping-column change of commit 84609f50d. The stored summaries are therefore production's
methods as the pin f9dcd2277 and the bundle's 2c1bb51fe both run them, and step 2 compares
against those methods.

### Sizing Test 2 from the smoke test

**Test 2's number of runs and cells is set from the smoke test by a rule fixed here, before the
smoke test runs.** The smoke test runs Test 2 on 12 runs spread evenly from 2024-04-02 to
2026-06-23, at 6 cells: 2 solar-farm cells, 1 wind-farm cell, and 3 demand cells.

- **For each gated smoothness statistic** (S1 and S2, per method, knot hour, step regime, and
  series: the ensemble mean, the ensemble spread, and member 0), the per-run values give a
  between-run standard deviation. The runs needed are the fewest for which 3.27 standard errors
  are at most a quarter of the gate's allowance at that knot hour. The allowance is 10% of the
  step-hold reference's S1, or 25% of the linear reference's S2, and 3.27 is the two-sided normal
  quantile at the plan's Bonferroni level of 99.891% (3.20 at 99.861% before IN-C was added).
- **For each short-lead error contrast**, the runs needed are the fewest for which 3.27 standard
  errors of the paired difference are at most 0.5% of production's mean absolute error, half the
  1% margin.
- **Test 2's run count** is the largest of those counts, rounded up to a multiple of 4 (the
  bootstrap block), and at least 26 runs. Fewer runs than 115 are spread evenly over the weeks
  from 2024-04-02, never taken as consecutive weeks. A count above 115 extends the runs past
  2026-06-30, to the last week for which the truths exist.
- **Every cell of the plan is kept** unless the smoke test's measured cost projects the full run
  above the 15 CPU-hour stop rule. Demand cells are then dropped first, in the order D22 down to
  D1, and farm cells last.
- **The chosen size is written below as a smoke-test sizing, with the numbers that set it,
  before the full run.** The smoke test's numbers are interim and the write-up quotes none of
  them.

#### The smoke-test sizing: 121 weekly runs at all 31 points

**The rule asks for far more runs than exist, so Test 2 takes every weekly run that the rule's cap
allows: 121 runs from 2024-04-02 to 2026-07-21, at all 31 points.** Every number in this
subsection is interim and comes from the smoke test's 12 runs at 6 points (A, B, W1, D1, D2, and
D3), scored with `e00744_size.py` under the amended G1 rule.

- **How the statistics were read.** Each gated statistic is a method's mean excess per knot at one
  knot hour of the method's own joins or production's joins, in the variable's unit, against an
  allowance pooled over the reference's own joins. The sizing skips the hold's S1 and the linear
  reference's S2, which fail by construction. The smoke test holds about a tenth of the full run's
  knots, so the sizing does not apply the 200-knot minimum, and the smoke test gives 1,998 gated
  statistics, IN-C's included and shortwave's on the clear-sky index. None of the 1,998 has an
  allowance at or below zero.
- **Smoothness.** The largest count is 19,486 runs, for SW-P's shortwave corner excess on member 0
  at the 12:00 UTC window edge in the 6-hourly regime. There SW-P's excess is about 33 times the
  allowance, so the gate's verdict is not in doubt, but the rule asks for a standard error a
  quarter of the allowance whatever the distance from the gate. The weeks before 2026-07-01 hold
  far fewer runs than 19,486.
- **Error contrasts.** The largest count is 11,238 runs, for PR-M against PR-P in the 3-hourly
  band; temperature's contrasts need 286 to 1,204 runs, 100 m wind's 119 to 683, 10 m wind's 107
  to 600, and every other group's contrasts at most 159.
- **What 121 runs resolve.** With 121 runs, the excess of 1,859 of the 1,998 gated smoothness
  statistics lies more than 3.27 standard errors from the allowance, so their pass or fail is
  settled. The 139 unsettled statistics are 137 S2 statistics, spread over every group (dew point
  20, longwave 19, precipitation 10, shortwave 8, surface pressure 15, temperature 18, 100 m wind
  24, and 10 m wind 23), and 2 precipitation S1 statistics. Of the 46 short-lead contrasts, 27
  have a Bonferroni interval whose half-width is below 0.5% of production's error. The wider are
  SW-H in the 3-hourly band (0.57%), wind (0.50% to 1.19%), temperature (0.77% to 1.58%), and
  precipitation (1.6% and 4.8%). Test 2's contrasts are the second family that checks Test 1, and
  G2 itself is judged on Test 1.
- **Cells.** All 31 points are kept, because the measured cost below projects the whole experiment
  under the 15 CPU-hour stop rule. The 31 points fall in 9 ENS cells; each point is scored
  separately, because shortwave's clear sky and the truths are read at the point.
- **Measured cost.** Test 2 took 9.0 CPU seconds per run at 6 points (1.5 CPU seconds per point
  and run) and a 3.6 GB peak, so 121 runs at 31 points need about 1.6 CPU-hours. Test 1 ran 3
  months (2025-04-01 to 2025-06-30) at every point of every truth in 1,405 CPU seconds; scaled to
  each truth's full span (CAMS, 15-minute CAMS, and ERA5 from 2019-09-01, SARAH-3 from 2021-01-01,
  and MIDAS Open from 2017-01-01), its full run needs about 10 CPU-hours, and the whole experiment
  about 12 CPU-hours.
- **A larger size the stop rule would allow.** All 821 daily runs before 2026-07-01 at all 31
  points would take about 10 CPU-hours for Test 2 alone, so the whole experiment would exceed the
  stop rule. The rule fixes weekly runs, so this sizing takes no daily runs.

### Deviations from the plan

**These changes were made before any method ran on data.**

- **The shortwave step-hold reference holds the clear-sky index flat, not the shortwave.** A flat
  shortwave value would put the whole diurnal cycle into the reference's steps, so S1's allowance
  would no longer measure a step that a forecast's input could carry. A clear-sky index held flat
  is solar network PLP's shortwave input.
- **Test 1 rebuilds each truth as one continuous series per step regime, cut into chunks of 10
  scored days with 2 days of windows on each side, not as pseudo-runs started at D minus 2 and D
  minus 7 days.** The windows in the 3-hourly regime end at 00, 03, ..., 21 UTC and in the
  6-hourly regime at 00, 06, 12, and 18 UTC, the clock times of ENS's windows for a 00Z run, so
  every day is scored in both regimes as the plan requires. Every method except the longwave
  spline (LW-S) is local to a few windows, and PR-M to one wet stretch, so a chunk gives the same
  values as one long series. The smoke test measured the margin: with 5 days instead of 2, LW-S's
  daily mean absolute error changed by at most 1e-4 W/m², and PR-M's and LW-P's did not change.
  The third code review measured the same margin for IN-C, whose spline is global within a chunk:
  with 5 days instead of 2, IN-C's rebuilt temperature changed by at most 1.1e-5 °C.
  The chunked series has no lead time, so the two diagnostics outside the gates that the plan built
  from pseudo-runs (the switch at 144 h and the first step from lead 0) are not computed in Test 1.
  Test 2 reports the first step in its 0 to 12 h lead band, from real runs.
- **MIDAS Open values are not filtered on their quality-control flags.** Flag 6 is on 99% of the
  radiation rows and 95% of the air-temperature rows, and the MIDAS Open README found that flag 106
  marks whole stations whose values agree with ERA5 and that flag 6006 does not single out the bad
  hours. An hourly radiation total below zero (3 rows) is dropped.
- **Test 2 uses 121 weekly runs, from 2024-04-02 to 2026-07-21, whose valid times reach
  2026-08-05.** The sizing rule below asked for more runs than the weeks before 2026-07-01 hold, so
  the runs extend past 2026-06-30 to the last weekly run whose short-lead bands end before ERA5's
  last hour on disk, as the maintainer's decision above allows. No power is read. The long-lead
  bands of the last two runs have no ERA5 or CAMS truth; the smoothness gate needs no truth.
- **SARAH-3's 200 random points are drawn from the ENS store's 1,671 cells, which cover the
  electricity network area, not from the whole of Great Britain.** No land mask of Great Britain
  is on disk, and every cell of the ENS store is on land.
- **G1's allowance comes from each reference's own knot set, pooled per truth or series, group,
  and regime, and only the knot hours of a method's own joins and of production's joins are
  gated, at 200 knots or more.** The plan set the allowance per knot hour, which put a near-zero
  allowance at every knot hour where the reference does not join. "G1 as amended before any
  number" gives the rule and its reasons.
- **G1 compares excesses in the variable's unit, and Test 2 has no denominator.** The plan
  divided S1 and S2 by the truth's neighbouring change and, in Test 2, by Test 1's value at the
  same point, month, and hour. Dividing both sides of the gate by one positive number cannot
  change a pass or a fail, and Test 1's value from other months and other points would only add
  noise, so Test 1 reports the ratio and Test 2 reports none.
- **The sizing rule's 5% floor is dropped.** The first sizing excluded every knot hour whose
  allowance was below 5% of the largest allowance in its group, regime, and series, on the stated
  ground that the gate could not fail there by more than the floor. That ground was wrong: a tiny
  allowance makes the gate easier to fail, not harder. Under the amended G1 every gated knot hour
  shares one pooled allowance, so no knot hour has a tiny allowance of its own and no floor is
  needed.
- **Production's method is a re-implementation checked against `ml_core`, not a call into
  `ml_core`.** The plan called `_upsample_nwp_to_half_hourly` directly. `e00744_interp.py`
  re-implements SW-P, LW-P, PR-P, and IN-L, so that every method runs on the same window arrays,
  and `e00744_check.py` checks the re-implementation against `ml_core` to 1e-6 of each variable's
  scale before any score.
- **IN-L floors the dew-point depression at zero, so IN-L's bound row differs from
  production's.** Every instantaneous method interpolates the temperature and the dew-point
  depression, with the depression floored at zero at the stamps. Production interpolates the dew
  point itself, so a stamp where ENS has the dew point above the temperature gives production
  bound violations that IN-L does not have. G3 compares each candidate with IN-L's row.
- **A precipitation window counts as dry when its native mean is below 1e-4 mm/h,** because
  ERA5's de-accumulated hourly precipitation is rarely exactly zero. PR-M holds a dry window at
  zero.
- **Shortwave's G1 is gated on the clear-sky index at knots where the sun is at least 10 degrees
  up, and S1 and S2 in W/m² are reported only.** The plan gated shortwave in W/m² in daylight,
  where the linear reference's S2 allowance can be negative. The maintainer decided the rule on
  2026-12-04, before any number of the full run; "G1 as amended before any number" gives it.
- **The two references are gated, and fail their own statistic by construction.** The plan did not
  say whether a reference is gated on its own statistic, and the first version of the report
  exempted the linear reference from S2, which let IN-L pass S2 unexamined.
- **15-minute CAMS is scored from 2019-09-01, not from 2024-04-01,** once the extended download
  passes its validation, as the maintainer decided on 2026-12-04, before any number.
- **A fourth instantaneous method, IN-C, a cubic spline through the stamps, joins the candidates,
  so the family holds 46 contrasts at 99.891%, not 36 at 99.861%.** The maintainer added IN-C on
  2026-12-04, after the smoke test showed IN-H and IN-A failing S2 and before any number of the
  full run; "Amendments made after the smoke tests" gives the reasons.
- **A group with no method passing all four gates gets a fallback recommendation, not "none
  found".** The fallback names the method passing G2, G3, and G4 with the smallest pooled G1 excess
  over allowance, and caps the verdict at partly supported. The plan kept production's method in
  that case.
- **G1 compares the excess pooled over a method's gated knot hours with the allowance, not every
  knot hour with it, and Test 2 decides where the tests disagree.** The maintainer's delegate
  decided this on 2026-12-04, before any number of the full run and after the smoke numbers had
  been seen, because a worst-hour test fails any method that is above average at one hour. The
  worst hour is printed as a diagnostic. A cell is also gated only if the reference's pooled excess
  is positive with a 95% block-bootstrap interval that excludes zero (calendar-month blocks in
  Test 1, whose stored sums are monthly, and 14-day blocks in Test 2). The dew point's bound with
  the depression floored at zero is reported outside the gates. "G1 pooled against pooled" gives
  the rule.
- **Test 1's G1 reference intervals use calendar-month blocks.** Test 1's stored sums are monthly,
so
  14-day blocks were not available. The maintainer accepted calendar-month blocks on 2026-12-04.
- **The pooled-G1 commit landed after the full-run jobs started.** Commit 9c15df832 (15:42Z, 8
  minutes after the full-run jobs started at 15:34Z) changed only `e00744_report.py`, which no job
  reads, and no report was run on the full tables before 21:12Z. Test 1's and Test 2's stored sums
  do not depend on that commit.
- **ERA5 shortwave and longwave ran twice at once.** The launcher and a parallel stream both ran the
  two jobs between 18:09Z and 18:57Z. Every part file is written atomically and each job is
  deterministic, so the two runs wrote identical files.
- **Test 2's G2 truth for temperature, dew point, and 10 m wind is ERA5, not MIDAS Open.** Test 2's
  accuracy contrasts for those three groups are read against ERA5 at each point.
- **A method passes G1 only if every primary truth and series holds a gated knot hour in each
  regime, across the statistics that are gated.** The plan did not say what a method with no gated
  knot hour scores.
- **A cell whose reference excess is at or below zero is not gated, and counts as not
  applicable.** The plan set no rule for a non-positive allowance. The maintainer's delegate fixed
  the rule on 2026-12-04, before any number of the full run and after the smoke value (the S2
  allowance of -0.0012 against 15-minute CAMS, 6-hourly regime, on the clear-sky index) had been
  seen; "G1 as amended before any number" gives the rule.

### Practicalities

**The run is CPU-only and, from the smoke test's measured cost, is expected to need about 12
CPU-hours.** Every Python command runs under a
memory-capped `systemd-run --user --scope` with one BLAS thread per worker, as the
`ml-experiment-manager` skill's "Compute slots" section describes, after a check-in with the
manager.

- **Reading.** One cell of ENS, all variables, for one month of runs is about 130,000 rows and 9 MB
  in memory and reads in under a second (measured once, read-only, while planning), so 30 cells
  over 27 months read in a few minutes. SARAH-3's 2,000 daily files are read once to extract the
  238 points, in about 15 minutes.
- **Compute.** Linear, PCHIP, modified Akima, and the cubic spline run vectorised over the 51
  members. The mean-preserving spline and the precipitation programme solve small systems per
  member and segment. "The smoke-test sizing" below projects about 10 CPU-hours for Test 1 and
  about 1.6 CPU-hours for Test 2.
- **Stop rule.** The smoke test runs every stage, Test 1 on 3 months at every point and Test 2 on
  12 runs at 6 points, and measures the CPU time. If the projected total
  exceeds 15 CPU-hours, Test 2 drops to one run every two weeks, and
  then to the farm cells only, until the projection is under 15 CPU-hours; the write-up states the
  cut.
- **Memory.** Test 1 writes one part file per series and combines the parts at the end, so a
  job holds one series at a time and a crash loses one series. Every Test 1 job runs alone in a
  scope capped at 8 GB with no swap; the maintainer allowed up to 32 GB, which the measured peak
  does not need. On 20 ERA5 dew-point series over 2025, the job peaked at 1.9 GB (1,896,928 KB of
  resident memory) in 63 CPU seconds, and a rerun skipped all 20 series, whose part files carried
  the current code stamp, in 25 CPU seconds. Test 2 runs in a scope capped at 8 GB.
- **Restarts.** Every table and part file carries a stamp of the code that wrote it, and a job
  skips work only where the stamp matches. Test 1 refuses to overwrite final tables written by
  other code unless asked to replace them, and writes its error table last, so a table that
  exists is complete. A failed series or run writes a failure record with its traceback, and the
  job exits 3. `e00744_launch_test1.sh` runs every truth and group over each truth's span on disk
  (MIDAS Open from 2017, SARAH-3 from 2021, CAMS and ERA5 from 2019-09-01). The 15-minute CAMS
  job, from 2019-09-01, runs afterwards as a job of its own, and the launcher refuses it while
  the fetch is running or before the extended file has passed its validation.
- **Storage.** Per-(point, day) and per-(point, run, lead band) sums of every metric, under 1 GB,
  in
  `data/ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/`.
- **Look-ahead.** A method sees one run's stamps only, all of which are published together with the
  run, so the half-hour at a valid time may use the run's next stamp. A test asserts that each
  method's output for a run is unchanged when every other run's array and every truth array is
  altered. No method is fitted on any truth.
- **Anonymisation.** Weather at the solar farms is shown under the labels A to F, at the wind farms
  under W1 to W3, and at the demand points under D1 to D22, with no coordinates. No power value is
  read; `studies.pv_dataset`'s site-list helpers scan the power table for row counts only.
- **Reviews.** The Opus review of this plan is the plan review. A fresh Opus agent reviews the code
  before the first number, a real-environment smoke test runs on a few points and months, an Opus
  agent checks the shortwave result, a review checks the write-up against the printed report, an
  audit runs if a trigger in the `ml-experiment` skill fires, and a prose review closes.

### Advice and background followed

**The plan follows the earlier advice on interpolation, and tests two items rather than following
them, because this experiment's question is those items.**

- Followed: interpolate each member before averaging and derive wind speed per member (experiment
  705); interpolate every window-held input in time and measure steps with the edge excess
  (experiment 742); interpolate irradiance in clear-sky-index space ([experiment
  53](../00053-ukv-vs-ens-solar-anomaly/result.md)); keep the CAMS and ENS stamps at the period end
  with no time shift (experiment 661); treat shortwave as a 6-hour mean after 144 h ([experiment
  310](../00310-metered-farm-long-lead-scoring/result.md)); drop a member with a missing value
  (`studies.dp_ens_weather`); do not read ERA5's half-hourly file, whose :30 values are
  interpolated ([experiment
  104](../00104-differentiable-physics-2-simple-structural-model/result.md)).
- Tested rather than followed: "keep production's window-mean resampler for ensemble shortwave"
  (experiment 661) and "upsample ENS shortwave with production's `_resample_radiation`" (experiment
  742). Experiment 661 rebuilt windows of known sunshine on sunny days and found production's
  method far better than linear flux or step-holding; this experiment repeats that test against
  alternatives that keep the window mean without a per-window rescale.
- Built on: the wind-interpolation study, which kept linear u/v. Its reconstruction of withheld ENS
  steps favoured PCHIP and modified Akima slightly (1.158 and 1.153 m/s against 1.174 m/s), and its
  check against measured MIDAS Open station winds favoured linear at day 7 (PCHIP +0.0059 m/s, 95%
  interval 0.0013 to 0.0105). This experiment adds the smoothness gate, which the study did not
  have, and judges accuracy by non-inferiority.
- Not applicable: experiment 743's advice on seeds (carried to step 2), and every standing practice
  about refits, power cleaning, forecast tails, load-shift events, saved models, and loss curves,
  because this experiment fits nothing and reads no power.

### Planned figures

**The figures show the data and the methods before any contrast, with many example days, and the
example days are chosen by a rule fixed here, before any result is seen.** The maintainer asked
for these figures on 2026-12-04. Every example plot draws each method as its own line, the truth
as a line of its own, and each native ENS window value as a horizontal segment across its window
(for a period mean) or as a point at its stamp (for an instantaneous value).

1. **Shortwave, Test 1.** At least 6 days at a demand point against 15-minute CAMS, or SARAH-3
   if 15-minute CAMS has not landed: a clear summer day, a cloudy summer day, a broken-cloud day,
   a winter day, a spring day, and an autumn day. Also 2 days at an ERA5 cell and 2 days at a
   MIDAS Open radiation station.
2. **The other groups, Test 1.** At least 3 days each of longwave, temperature, dew point, wind
   speed with its u and v components, surface pressure, relative humidity, and precipitation,
   against ERA5 and, where MIDAS Open measures the variable, against a MIDAS Open station. The
   wind and pressure days include a frontal passage; the precipitation days include a showery day
   and a day of long rain.
3. **Zoomed panels.** For each group, 12 hours centred on a window edge, on a stamp, and on a
   window midpoint, taken from the example days.
4. **The switch at 144 h.** At least 2 Test 2 runs at leads 132 to 156 h, and S1 and S2 by exact
   lead across the switch.
5. **Test 2's whole horizon.** At least 2 runs from 0 to 360 h, with the ensemble mean and 3
   members for each method.
6. **The statistics.** S1 and S2 of every method by knot hour, beside the truth's own values and
   the two references; the error of each method against each primary truth, per group and regime,
   with intervals, relative to production; and the timing shift and dry-window leakage of the
   precipitation methods.

**The example days and runs are drawn at random within weather categories defined from the truth
alone.** `e00744_charts.py` uses `numpy.random.default_rng(744)` and draws once, in the order
listed, before it reads any method's output.

- **Shortwave categories,** from the truth's daily clear-sky index (the day's irradiation over the
  clear-sky irradiation) at the drawn point: clear summer, May to August with an index of at least
  0.8; cloudy summer, May to August with an index below 0.3; broken cloud, April to September with
  an index from 0.4 to 0.7 and a standard deviation of the half-hourly index, at half-hours with the
  sun at least 10 degrees up, in the top quarter of such days; winter, December to February;
  spring, March and April; autumn, September to November.
  The demand point, the ERA5 cell, and the MIDAS Open station are each drawn at random once.
- **A frontal passage** is a day whose ERA5 surface pressure falls by at least 8 hPa within 12
  hours and whose 10 m wind direction turns by at least 60 degrees in the same 12 hours.
- **A showery day** has an ERA5 daily total of at least 2 mm in at least 3 separate wet spells
  (hours of at least 0.1 mm/h, separated by dry hours) with no wet spell longer than 3 hours. **A
  day of long rain** has a wet spell of at least 8 consecutive hours of at least 0.5 mm/h.
- **Every other example day** is drawn at random from all days of the truth's span, and each Test
  2 run from the 121 runs. Members are drawn at random from the 51.
- **The zoomed knots** are the window edge and the window midpoint nearest 12:00 UTC on each
  group's first example day. ENS's windows end at its stamps, so the window edge is also a stamp.

**The figures show no power, and no metered solar or wind farm appears in them.** The example
points are demand points (D1 to D22), ERA5 cells, and MIDAS Open stations, which may be labelled.
The charts follow the `dataviz` skill, and every SVG goes through `svgo` before it is committed.

**`e00744_charts.py` draws every figure above and ran end to end on the smoke test's tables.** The
smoke test drew 24 figures, with a candidate day in every weather category. A chart never prints an
ERA5 grid cell's coordinates: the cell is labelled "a random ERA5 grid cell". Test 2's switch and
whole-horizon
figures are drawn for shortwave and temperature: the switch figures show the ensemble mean of every
method, and each whole-horizon figure shows one group of one run, with a panel per method holding
the ensemble mean and 3 members. The statistics figures are K1, each method's S1 and S2 excess over
the truth's by knot hour on Test 1's first primary truth; K2, the same excess on Test 2's ensemble
mean; K3, Test 2's ensemble mean by exact lead from 132 to 156 h; C1, each method's error relative
to production with its interval; and P1, the precipitation methods' timing curves and dry-window
leakage. K1 to K3 draw the G1 allowance as a dashed rule and leave out the step hold, whose S1 is
ten times the allowance by construction. Each candidate keeps one colour and one dash pattern in
every figure, so two candidates of a group never share a colour.

### Method in brief

**Methods (no model is trained).**

- The arms are the methods of "The candidate methods" above, each implemented once in
  `e00744_interp.py` and run per run and per member.
- Production's method is re-implemented in `e00744_interp.py` (SW-P, LW-P, PR-P, and IN-L), so
  that it runs on the same window arrays as every other method. `e00744_check.py` checks the
  re-implementation against `ml_core.features._nwp._upsample_nwp_to_half_hourly` to 1e-6 of each
  variable's scale, on a synthetic run with missing windows and on a stored ENS run at 3 cells.
- Experiment 743's mean-preserving spline is imported from its folder, with that folder on
  `PYTHONPATH`.

**Data.**

- Test 1: CAMS hourly at the six farms and the 22 demand points, SARAH-3 half-hourly, ERA5 hourly
  (`stage1_box`), and MIDAS Open hourly stations, each rebuilt as one continuous series per step
  regime in chunks of 10 scored days, as "Deviations from the plan" records; the 15-minute CAMS if
  it lands before the run. Valid times before 2026-07-01, extended only under the rule in "The
  maintainer's decisions".
- Test 2: ENS 00Z runs from 2024-04-02, 51 members, about 30 H3 cells, at the size that "Sizing
  Test 2 from the smoke test" sets.

**Measurement.**

- The metrics, gates, planned contrasts, intervals, and verdict mapping are those of the front
  matter and the sections above, fixed before any method ran on data and amended on 2026-12-04,
  before any number of the full run.
- Leads are banded at 0 to 12, 12 to 36, 36 to 84, 84 to 144, 144 to 240, and 240 to 360 h, with
  the switch band 132 to 156 h reported separately.

## Files

- `docs/ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/result.md`:
  this page, the plan first and the write-up second, with the 40 figures in its `figures/` folder.
- `ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/`:
    - `e00744_interp.py` holds the methods and the diagnostics, and imports experiment 743's
      mean-preserving spline ([experiment
      743](../00743-solar-backtest-with-mean-preserving-spline-cloudiness/result.md)) from its
      folder.
    - `e00744_truth.py` reads and windows the truths and extracts SARAH-3 at Test 2's points.
    - `e00744_test1.py` and `e00744_test2.py` score the methods on rebuilt weather and on real
      forecasts, and write the per-point and per-run sums.
    - `e00744_check.py` runs the known-answer, production-match, and look-ahead checks.
      `e00744_check_summaries.py` checks that the stored summaries match the pinned `ml_core`.
    - `e00744_size.py` sizes Test 2 from the smoke test.
    - `e00744_report.py` prints the report and runs the bootstraps. `report_out.txt` is its printed
      output on the full tables, the source of every number on this page.
    - `e00744_charts.py` draws the figures, and `charts_out.txt` records the days and runs it drew.
    - `e00744_run.sh` runs one script in a memory-capped scope. `e00744_launch_test1.sh` runs every
      Test 1 job, and runs the 15-minute CAMS job only with `E00744_CAMS15=1`.
      `e00744_launch_test2.sh` extracts SARAH-3 once and runs Test 2 on the 121 weekly runs.
    - `e00744_fetch_cams15.py` and `e00744_validate_cams15.py` fetch and validate the 15-minute
      CAMS data.
    - `checks.json` holds the check record.
- `data/ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/` (written;
  private): the tables of error and knot sums per point and day (Test 1) and per point, run, and
  lead band (Test 2), the SARAH-3 extract, the check record, and the chart sources.
- Read: `NWP` (ENS, `nwp_model_id=ECMWF_ENS_0_25_degree`), `studies/weather/CAMS/site_points/`,
  `studies/weather/CAMS/demand_points/`, `studies/weather/CAMS/fifteen_minute/`,
  `studies/weather/SARAH-3/SIS/`, `studies/weather/ERA5/stage1_box/`, and
  `studies/weather/MIDAS-OPEN/`, all under `DATA_PATH_INTERNAL`; and, for the controls, the stored
  inputs of experiments 607, 633, and 666.
