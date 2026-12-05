---
id: "00745"
slug: ens-interpolation-fast-path-for-shipping-models
title: >-
  Do the five forecasts that ship to production before mid-December read ECMWF ENS weather that is
  interpolated in time by production's own methods, with nothing held flat inside a weather window,
  can the solar forecast be moved onto those methods without losing skill or showing visible steps,
  and can a smooth interpolation of the wind components remove the wind forecast's corners without
  losing skill?
theme: production-reference-and-best-guess
also_relevant_to:
  - generator-forecasting
status: finished
kind: other
date: 2026-12-04
size: >-
  Anything else. (1) Stores private Parquet inputs, forecasts, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the solar
  hypothesis: production's methods exactly (chosen), or experiment 742's arm IX, whose longwave and
  precipitation follow other rules; a secondary arm separates the one change that is not an
  interpolation (the daylight rule). (3) Spans code from experiments 666, 742, 743, 48, 397, 415,
  and 633, and production's `ml_core` at the pinned commit; adds a wind refit with a new
  interpolation of the wind components. (4) Touches no serving path and no degradation rule. (5)
  Changes no contract. Reviews: an Opus plan review (the result decides what ships), a second Opus
  review of the revised plan, a Sonnet code review and a smoke test before the first fit, a Sonnet
  review of the write-up against the printed reports, an audit if a trigger fires, and a Sonnet
  prose review.
hypothesis: >-
  Four of the five shipping forecasts (Primary substation neural net v1, the BSP and GSP lag
  networks, and wind network S) already read ENS weather interpolated by production's
  `ml_core.features._nwp._upsample_nwp_to_half_hourly`, so their stored backtests show no step at
  the weather-window edges above a visibility floor. Solar network PLP holds five inputs and its
  daylight rule flat inside each window; rebuilding every input with production's upsampler, with
  the daylight rule set at each half-hour's own sun position, and refitting with thirty seeds
  removes the window-edge steps from the served thirty-seed mean forecast without a loss of daylight
  CRPS of M or more, where M = 0.03 points of capacity, fixed before any fit. Wind network S bends
  at every ENS stamp because production interpolates the wind components linearly; rebuilding its
  member inputs with a piecewise cubic Hermite interpolating polynomial (PCHIP) of each member's
  wind components through the stamps, wind speed derived after, removes the corners at the stamps
  without a loss of CRPS of M or more.
prediction: >-
  Written before any solar fit. (1) Classification: the four forecasts are class (a), the solar
  forecast class (b); the input checks and the step measurement below already support the first
  half. (2) Smoothness: arm PM30's edge step excess (step statistic S at the window-edge clock
  times, minus its mean at the control clock times) is about 0.1 to 0.2 points of capacity at q50 in
  the 3-hourly regime, against 2.58 for arm C30 if C30 matches experiment 666's stored file, with
  the largest single clock time at 12:00 or 15:00 UTC near 0.3 to 0.5 points, as arm IX shows; PM30
  passes the step gate in all six band-and-regime cells. If a cell fails, the failing clock time is
  12:00 UTC and phase S2 attributes the step to production's shortwave rescale. Corners remain at
  the knots of production's linear interpolation. (3) Skill: PM30 minus C30 in overall daylight CRPS
  is about -0.01 points of capacity (range -0.04 to +0.02), with a one-sided 95% half-width near
  0.018 points. (4) The placebo (C30's seeds 100 to 114 against 115 to 129) lies within its own
  interval of zero. (5) Predicted verdict: `supported` if the maintainer picks M = 0.03 or 0.05
  points of capacity; `inconclusive` is about as likely as `supported` if M = 0.02. Written after
  the maintainer chose M = 0.03, before any fit: (6) Wind: WS20 minus WC20 in overall CRPS is about
  0.00 points of capacity (range -0.03 to +0.02); WS20's corner excess Ef_K at the stamps at q50,
  3-hourly, falls from about 0.56 points to below 0.1, its step excess stays below the visibility
  floor, and the predicted verdict is `supported`. (7) Seed count: the CRPS gain from 5 to 20 seeds
  is under 0.01 points of capacity for both technologies, and its interval includes zero, so the
  recommended seed count is 3 or 5. Written after the Opus script review, before any fit, once the
  step gate moved to the root-mean-square step R: (8) PM30's edge R at q50 in the 3-hourly regime is
  about 0.9 to 1.2 points of capacity, near arm IX's 1.10, against about 6.5 for C30, so PM30 fails
  the reviewer's form of the R gate in at least one q50 cell, as arm IX does, unless the second
  review changes the gate. (9) At twenty seeds, a solar forecast whose skill is truly unchanged
  comes out `supported` with probability about 0.78, and at thirty seeds about 0.85. Written after
  the gate moved to the paired form against arm IX, before any fit: (10) PM30 passes the paired step
  gate in all six band-and-regime cells, with its edge R within 0.2 points of arm IX's in each cell.
  (11) Wind: WS20's 2K/L at q50, 3-hourly, falls from about 2.5 to below 1, and its share of edge
  knots bending beyond the controls' 95th percentile falls from about 34% to below 10%. Written
  after the gate moved to the paired difference of the jumps and after its calibration, before any
  fit: (12) seed noise alone fails the paired-difference gate in the calibration, so PM30 fails it
  in at least one of the six cells, with an R_delta of about 0.9 to 1.0 points of capacity at q50,
  unless the gate's seed term is changed before the fits. (13) With the placebo rule folded in, a
  forecast whose skill is truly unchanged comes out `supported` with probability about 0.81 for
  solar at thirty seeds and about 0.76 for wind at twenty. Written after decisions 8 and 9 and the
  matched calibration, before any fit: (14) PM30 fails the paired gate against IX30 in at least one
  of the six cells from seed noise alone, with the matched seed term as written, because a null pair
  failed in 7 of 12 cells. (15) WS20 passes the one-sided step check in all six cells. Written after
  decision 10 and the permutation calibration, before any fit: (16) PM30 passes the paired gate
  against IX30 in at least five of the six cells with the permutation seed term, and the seed term
  at thirty seeds per arm is about 0.4 times the five-seed term of the calibration in each cell,
  between about 0.25 and 0.9 points of capacity.
decision_rule: >-
  Headline rows are daylight half-hours (sun above the horizon at the half-hour's midpoint) with a
  valid time from 2025-11-01 to before 2026-07-01. The estimand is the served forecast: the mean of
  the seeds' quantiles, level by level, sorted, then the night clamp, exported in the layout of
  `solar.parquet`. Arms: C30 (experiment 666's recipe, seeds 100 to 129), PM30 (production's
  methods, seeds 100 to 129; the headline), PMw10 (production's interpolation with experiment 666's
  window-mean daylight rule, seeds 100 to 109; secondary), and IX30 (experiment 742's arm IX recipe
  on its stored inputs, refitted with seeds 100 to 129; the step gate's reference). Margin: M = 0.03
  points of capacity of overall daylight CRPS, absolute, chosen by the maintainer on 2026-12-04
  before any fit. Deciding contrast: D = PM30 - C30 in overall daylight CRPS, tested alone and
  one-sided at 95%. Interval: 2,000 seed draws, each taking as many seed indices as the arm has
  seeds (thirty for solar), with replacement, the same indices in both arms, and averaging each
  arm's drawn seeds into a served forecast; per-block CRPS sums stored per draw; 40,000 resamples,
  each pairing one stored seed draw at random with a draw of 14-day blocks of origins with
  replacement. The interval is centred on the point estimate: U = D + (95th percentile of the
  resamples - their mean), and L = D - (their mean - 5th percentile). Secondary contrasts, which
  only separate `supported` from `partly supported`: PM30 - C30 in normalised MAE of the median
  overall, and in daylight CRPS in each lead band (days 1, 2-3, 4-7, 8-14); five contrasts, each
  with a two-sided 99% interval (Bonferroni over the five), and each compared with M scaled by C30's
  own ratio of that metric to its overall daylight CRPS. PMw10 - C30 and PM30 - PMw10 are reported
  with 95% intervals and decide nothing. Placebo: C30's seeds 100 to 114 against seeds 115 to 129,
  two fifteen-seed served forecasts, with a two-sided 95% interval from the same machinery. Step
  gate, on the knots that `e00745_kinks.py` keeps (forecast and observed power on the same rows, all
  six half-hours of the stencil present, the stencil inside one lead regime, solar knots with the
  sun up 90 minutes before and 90 minutes after): the jump H at a knot is the value at the knot of a
  least-squares line through the three half-hours after it minus that of a line through the three
  half-hours before, so a step of height h gives H = h. For each of q05, q50, and q95 and each lead
  regime (3-hourly when the stencil lies at or before 144 hours after the 00Z run, 6-hourly at or
  after), the gate reads the paired difference of the jumps, delta H = H of PM30 minus H of IX30, on
  the knots both files share. R_delta is the signed square root of the unweighted mean over the edge
  clock times of the mean of delta H squared, minus the same over the control clock times (every
  clock time except the edges, the midpoints, and the knot 30 minutes before each). A cell passes
  when R_delta is at most the R floor and the largest absolute mean signed delta H at one edge clock
  time is at most the edge floor. The R floor, in points of capacity of step height, is the largest
  of 0.1 (the visibility floor), the half-width of R_delta's 95% interval from 14-day blocks of
  origins, and the R seed term. The edge floor is the largest of 0.1, the largest half-width over
  the edge clock times of the 95% block intervals of the mean signed delta H, and the edge seed
  term. Both seed terms come from one joint threshold over 200 random matched splits of PM30's and
  IX30's sixty seeds, drawn with numpy's default_rng(745), each split comparing the served mean of
  fifteen PM30 seeds and fifteen IX30 seeds with that of the other fifteen of each. In each split,
  R_delta and the largest absolute mean signed delta H at one edge clock time are divided, in each
  of the six cells, by their median over the splits (the scale); the split's score is the largest of
  these twelve ratios; T is the 95th percentile of the scores; and each seed term is T times its
  scale. Printed and gating nothing, a positive control: C30 against IX30 with PM30's and IX30's
  seed terms, which should fail in every 3-hourly cell. Also printed and gating nothing: first the
  10% form (PM30's own R_edge below 10% of C30's plus the floor), then PM30 against experiment 742's
  stored three-seed arm IX file with no seed term, and PM30's ten disjoint three-seed subsets
  against that file; S, J, and K are reported and gate nothing. The paired-difference form was fixed
  on 2026-12-04, after the second Opus review and before PM30 runs, with arm IX's R and the
  calibration below already known; arm IX30 and the matched seed term were added the same day,
  before any real fit, after the first calibration and the smoke tests had been seen. The
  permutation seed term replaced the single matched split the same day, before any real fit, after
  the matched calibration had been seen; its 99th percentile was chosen after the permutation
  calibration below. The edge seed term was added the same day, before any real fit, after that
  calibration had shown a seed-noise outlier in arm I's q95 cell in the 6-hourly regime. The joint
  threshold replaced the per-cell percentiles the same day, before any fit was scored, after the
  family-wise false-fail rates of 0.11 to 0.16 had been seen. PM30 - IX30 in overall daylight CRPS
  is reported with a two-sided 95% interval from paired seeds and decides nothing. Attribution,
  fixed now: a failing cell that fails when phase S2 feeds arm PM's inputs through arm IX's three
  stored networks, and passes when it feeds arm PMS's inputs (arm PM with only the shortwave
  replaced by experiment 743's mean-preserving spline) through the same networks, both against arm
  IX's file, is attributed to production's shortwave rescale. Verdict, first match: (a) the gate
  fails in a cell not wholly attributed as above: `refuted`. (b) The placebo interval excludes zero:
  `inconclusive`, because the interval method understates retraining noise. (c) L is M or more:
  `refuted` (a loss of at least M). (d) U is M or more: `inconclusive`; the page states the largest
  loss not excluded (U), and the shipping decision goes to the maintainer with the numbers. (e) U is
  below M: `supported`, unless a secondary contrast's lower end is at or above its scaled margin,
  which gives `partly supported` with the metric or band named. A gate failure wholly attributed to
  production's shortwave rescale is not a refutation: it is reported as a production finding, and
  the verdict continues at (b). No extension: thirty seeds per solar deciding arm from the start
  replace the earlier conditional extension, so the decision has one look. The deliverable is PM30's
  export if the verdict is `supported` or `partly supported`; otherwise experiment 742's arm IX file
  stays the smooth copy and the maintainer decides. Months 2026-07 to 2026-10 (by origin) are fitted
  and exported but descriptive only. Every number before the final scoring is interim. WIND, the
  same machinery with these differences: arms WC20 (experiment 666's wind recipe, member inputs
  rebuilt with production's upsampler, seeds 100 to 119) and WS20 (the same with each member's 10 m
  and 100 m wind components interpolated by PCHIP through the stamps, speed and direction derived
  after, seeds 100 to 119); experiment 666's 12 monthly refits; headline rows are every half-hour
  with a valid time from 2025-11-01 to before 2026-07-01, with experiment 210's idle mask, as
  experiment 666 scores wind; deciding contrast WS20 - WC20 in overall CRPS, one-sided 95%, against
  the same M = 0.03 points of capacity, unscaled because wind is scored in the same unit (points of
  capacity); secondary contrasts and placebo as for solar. Wind corner gate, for each of q05, q50,
  and q95 and each lead regime: WS20's edge corner excess Ef_K_edge at most 25% of WC20's plus the
  floor, and its largest Ef_K at one stamp at most 25% of WC20's largest plus the floor; and the
  one-sided step check: WS20's own R_edge at most WC20's own R_edge plus the floor, in every cell
  (the smooth arm may not add steps). The paired form, delta H = H of WS20 minus H of WC20, is
  printed with its mean signed delta H at each edge clock time and gates nothing, because H counts
  every corner WS20 removes as a step (the smoke test showed it). The headline smoothness measures
  for wind, reported beside the gate, are 2K/L and the share of edge knots whose K exceeds the 95th
  percentile of the control knots. The corner floor, in K units (points of capacity of change of
  slope over the knot's stencil), is the largest of 0.1, the half-width of WS20's 95% interval of
  Ef_K_edge from 14-day blocks of origins, and the difference in Ef_K_edge between WC20's two
  ten-seed halves (seeds 100 to 109 against 110 to 119). The step check's floor is the largest of
  0.1, the half-width of WS20's own R_edge's 95% block interval, and R_delta between WS20's two
  ten-seed halves. The verdict mapping is solar's, with the corner gate and the step check in place
  of the step gate and no attribution clause. For both technologies, the outcome of rules (c) to (e)
  alone, without rule (b), is printed beside the verdict and decides nothing. SEED COUNT,
  descriptive, no new fits: for each arm with twenty or thirty seeds, the CRPS of the k-seed served
  forecast for k = 1, 3, 5, 10, 20, and, for solar, 30. The point for each k is the mean CRPS of the
  served k-seed forecast over 20 random subsets of k of the arm's real seeds, drawn without
  replacement. The two-sided 95% interval on the gain from each k to the next size up comes from 500
  draws, each resampling the seeds and the 14-day blocks of origins with replacement and taking 20
  subsets of k positions without replacement within the drawn seeds; the draws give the intervals
  only. R_edge and Ef_K_edge are reported per k. Rule, per technology, on the arm that would ship:
  twenty seeds are recommended only if the gain from 5 to 20 seeds has an interval that excludes
  zero on the better side; otherwise the recommendation is the smallest k in (1, 3, 5, 10) whose
  gain from k to the next size up has an interval that includes zero.
benchmark: >-
  Arm C30 (experiment 666's recipe refitted with thirty fresh seeds on inputs rebuilt from today's
  ENS store); experiment 666's stored `solar.parquet` and experiment 742's arm IX file
  (`solar_smooth_weather_inputs.parquet`) as references; and the climatology that experiment 742's
  scorer builds, for the skill score of every file. For the four class (a) forecasts, the benchmark
  of the step measurement is the forecast's own control clock times, with observed power on the same
  rows beside it. For wind, arm WC20, with experiment 666's stored `wind.parquet` as a reference.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Daylight CRPS (11-level quantile score) and normalised MAE of the median, in points of capacity,
  by lead band (days 1, 2-3, 4-7, 8-14); q05-q95 coverage; tail shares above q99 and below q01;
  skill score against climatology; the jump H and the root-mean-square step R, the step statistic S,
  experiment 742's step excess J, and the corner excess K of q05, q50, and q95 by knot clock time
  and lead regime, each as an excess over the control clock times, beside observed power's. Wind:
  overall CRPS over all half-hours, by lead band, with the same tails, coverage, and statistics.
verdict: partly supported
best_arm: >-
  Wind: arm WS20 (PCHIP wind components), overall CRPS 4.3616 points of capacity, -0.0007 [-0.0059,
  +0.0047] against arm WC20, at the three metered wind farms. Solar: arm PM30 fails the pre-registered
  step gate; it scores 3.1032 points of daylight CRPS, -0.0110 [-0.0254, +0.0025] against arm C30.
headline: >-
  Solar: training the shipping solar network on production's smooth interpolation of the ECMWF ENS
  weather, instead of holding the inputs flat inside each weather window (arm PM30 against arm C30),
  cut the steps at the 3-hour window edges from 3.6 to 6.5 points of capacity down to 0.5 to 1.1 at
  q05 and q50 (q95 shows no edge excess) and lost no skill: the daylight CRPS changed by -0.0110
  [-0.0254, +0.0025] points of capacity, so a loss of 0.03 (the margin M) or more is excluded. The
  pre-registered solar verdict stays `refuted (a)`, because the stricter step gate against
  experiment 742's own smooth arm refitted with 30 seeds (IX30) failed in the three 3-hourly cells:
  the jumps of PM30 differ from those of IX30 by 0.32 to 0.44 points of capacity (R_delta in the
  failing cells is 0.316 to 0.414, and the largest edge mean 0.376 to 0.440), and PM30's own steps
  exceed IX30's in those cells. Production's interpolation is therefore not quite as smooth as
  experiment 742's, and part of the leftover comes from the training-row rule (the q05 3-hourly
  edge gap of -0.440 splits into -0.335 for the interpolation rules and -0.105 for the daylight rule
  that sets the training rows). The printed outcome of rules (c) to (e) alone, which is not the
  pre-registered verdict, is `supported (e)`. Wind: replacing the linear interpolation of each
  ensemble member's wind components by a PCHIP curve through the stamps (arm WS20) left the overall
  CRPS unchanged, -0.0007 points of capacity with a one-sided 95% interval of [-0.0059, +0.0047]
  against arm WC20 and a margin M of 0.03, and passed the pre-registered corner gate and step check
  in all six band-and-regime cells, so the wind verdict is `supported`. The corner excess of q50 at
  the 3-hourly stamps fell from 0.908 to 0.124 points of capacity. The wind result covers the three
  metered wind farms. The 20-seed forecast is the recommended size for all four arms by the
  pre-registered seed-count rule, which rests on CRPS only.
lessons: >-
  Production's own interpolation caused no measurable loss of skill in the solar forecast and
  removed most of the window-edge steps (PM30's own root-mean-square edge step R_edge at the
  3-hourly stamps is +0.54 at q05 and +1.08 at q50, and -0.70 at q95, which means no edge excess,
  against +3.6, +6.5, and +4.8 for C30). Production's interpolation did not match arm IX's
  smoothness: the jumps of PM30 and IX30 differ by 0.32 to 0.44 points of capacity in three
  3-hourly cells, and PM30 steps more than IX30 in those cells (R_edge +0.540 against +0.306 at
  q05, +1.082 against +0.956 at q50, and -0.701 against -0.787 at q95). No failing cell is
  attributed to production's shortwave rescale. The audit split the PM30 - IX30 difference into the
  interpolation rules (PMw10 - IX30, which fails 1 of 6 cells) and the daylight rule (PM30 - PMw10,
  which fails 2 of 6 cells), so neither difference alone accounts for the three failing cells.
  Phase S2's check of the same cells with the three stored arm IX networks gave different R_delta
  values for q05 and q95 (-0.276 against +0.414, and +0.166 against +0.316). Retraining noise in
  R_delta accounts for the q05 difference, and an input effect plus retraining noise is a plausible
  account of the q95 difference, but the stored files cannot say how much of it is systematic. A PCHIP
  curve through the stamps removed nearly all of the wind forecast's corners. The paired jump H
  counts every removed corner as a step, so a gate on H would have failed the smooth wind forecast;
  the pre-registered one-sided check on the step size avoided that. The experiment did not need 30
  seeds to measure the CRPS contrast (the standard error of the solar contrast was 0.0085 against
  0.0112 projected), and the gain from 5 to 20 seeds is +0.0116 [+0.0057, +0.0184] for PM30 and
  +0.0043 [+0.0019, +0.0067] for WS20, so 20 seeds improve the served forecast by a small,
  measurable amount.
take_home_message: >-
  Training the shipping solar forecast on production's smooth weather interpolation, instead of
  holding the weather flat inside each 3-hour window, cut the steps at the window edges from 3.6 to
  6.5 down to 0.5 to 1.1 points of capacity and lost no accuracy. It still missed the stricter
  smoothness rule set against experiment 742's own smooth file, by 0.32 to 0.44 points of capacity
  in three 3-hourly cells, so production's interpolation is not quite as smooth as experiment 742's,
  and part of the gap comes from which rows the network trains on. Smoothing the wind forecast's
  weather input removes almost all of the corners at the 3-hour weather stamps, with no change in
  accuracy at the three metered wind farms, so that change is a candidate for the next release (the
  audit found no change to a headline number). Experiment 742's file stays the smooth copy of the
  solar forecast until the maintainer decides. The solar and wind forecasts improve slightly up to 20
  networks per forecast.
advice:
  - >-
    Treat wind network S with each ensemble member's wind components interpolated by PCHIP through
    the stamps, and a 20-seed mean, as the candidate for wind network S, for the corner removal and
    no loss of CRPS at the three metered wind farms (wind verdict and corner gate).
  - >-
    Gate a smoother wind input on the corner excess K and on the arm's own step R, not on the paired
    jump H, because H counts every corner a smoother input removes as a step (wind paired step
    check).
  - >-
    Keep experiment 742's arm IX file as the smooth solar copy, and do not ship PM30's inputs as
    they stand, because the jumps of PM30 and IX30 differ by 0.32 to 0.44 points of capacity in the
    three 3-hourly cells, and PM30 steps more than IX30 in those cells (solar step gate; audit).
  - >-
    Before refitting the solar forecast again, separate the two differences between PM30 and arm IX
    (the other inputs' interpolation rules, and the half-hour daylight rule) in one run, because
    this experiment did not (solar step gate; PMw10 contrasts).
  - >-
    Compare a daylight rule set per half-hour with the window-mean rule at 10 or more seeds per arm,
    because PMw10 scored 0.0305 points of capacity better than C30 and 0.0195 better than PM30, with
    95% intervals of [-0.0592, -0.0049] and [-0.0041, +0.0452] (PMw10 contrasts, which decide
    nothing).
  - >-
    Fit and serve 20 seeds for solar network PLP and wind network S, not 5, because the gain from 5
    to 20 seeds has an interval that excludes zero on the better side in every arm, although
    R_edge and Ef_K_edge do not change with the seed count (seed-count curve; audit).
  - >-
    Size a solar contrast on 30 seeds per arm for a 0.03-point margin, because the standard error
    of the deciding contrast was 0.0085 (the power table).
  - >-
    Do not read a prediction-only check of one arm's inputs through another arm's three stored
    networks as the result of a refit, because phase S2 and the 30-seed gate differ in R_delta by
    0.69 points of capacity at q05 in the 3-hourly regime, with a change of sign that retraining
    noise accounts for (attribution section; audit).
production_status: candidate
adopted_in: none
---

**Status: finished.** **Training the shipping solar forecast on production's smooth interpolation of
the weather, instead of holding the weather flat inside each 3-hour window, cut the steps at the
window edges from 3.6 to 6.5 down to 0.5 to 1.1 points of capacity and lost no skill.** The
daylight CRPS (continuous ranked probability score) of the production-interpolation arm PM30 minus
that of the flat-hold arm C30 is -0.0110 [-0.0254, +0.0025] points of capacity, against a margin of
0.03.

**The pre-registered solar verdict stays `refuted (a)`, because production's interpolation is not
quite as smooth as experiment 742's.** The stricter step gate compares PM30 with experiment 742's
own smooth arm (IX30), and the gate failed in three 3-hourly cells by 0.32 to 0.44 points of
capacity. Part of the leftover comes from the training-row rule: the audit splits the q05 3-hourly
gap of -0.440 into -0.335 for the interpolation rules and -0.105 for the daylight rule, which sets
which rows the network trains on.

**For wind, smoothing the weather input passes every gate at the three metered wind farms.** The
pre-registered verdict is `supported` for the wind forecast and `refuted (a)` for the solar
forecast. The experiment-wide `verdict: partly supported` in the front matter is a summary label
outside the pre-registered per-technology mapping (solar `refuted (a)`, wind `supported (e)`). The
front matter's `production_status: candidate` refers to the wind PCHIP change (arm WS20 with 20
seeds) only; the solar arm PM30 is not a candidate.

We asked whether the forecasts that ship to production before mid-December read their weather
forecast in a way that leaves no artificial jumps or bends. The weather forecast is the ensemble of
the European Centre for Medium-Range Weather Forecasts (ECMWF ENS), which gives each weather
variable once every 3 hours up to 144 hours ahead and once every 6 hours beyond 144 hours. Each
power forecast needs weather for every half-hour, so the 3-hourly figures have to be spread over the
half-hours. Holding each figure flat over its 3-hour window makes the power forecast jump where two
windows meet, which an expert reader sees at once and does not believe. Production has its own way
of spreading the figures, which interpolates every variable in time. Before any fit, we checked
which of the five forecasts already use production's way, measured the jumps and bends in all five
stored backtests (four forecasts already use production's way), and then refitted the two forecasts
that do not: the solar forecast on inputs rebuilt with production's interpolation, and the wind
forecast on inputs whose wind components follow a smooth curve through the 3-hourly figures (a
piecewise cubic Hermite interpolating polynomial, PCHIP).

**The wind forecast lost no accuracy and lost nearly all of its corners.** The wind forecast with
smooth inputs (arm WS20) scored an overall continuous ranked probability score (CRPS) 0.0007 points
of capacity lower than the same forecast with linear inputs (arm WC20), with a one-sided 95%
interval of [-0.0059, +0.0047] against a margin of 0.03 points. At the median, the corner excess at
the 3-hourly stamps fell from 0.908 to 0.124 points of capacity, and the forecast passed the corner
gate and the step check in all six cells (q05, q50, and q95, each in the 3-hourly and the 6-hourly
lead regime). The wind result covers the three metered wind farms.

**The solar forecast lost no accuracy and kept some steps.** The solar forecast on production's
inputs (arm PM30) scored a daylight CRPS 0.0110 points of capacity lower than the forecast on
experiment 666's inputs (arm C30), with a one-sided 95% interval of [-0.0254, +0.0025], so a loss
of 0.03 points or more is excluded. Its root-mean-square step at the window edges, R_edge, is +0.54
at q05 and +1.08 at q50 at the 3-hourly stamps, and -0.70 at q95 (no edge excess), against +3.6,
+6.5, and +4.8 for arm C30. The pre-registered paired step gate compares the jumps of arm PM30 with
those of experiment 742's smooth arm IX refitted with 30 seeds (arm IX30). The jumps differ by 0.32
to 0.44 points of capacity in the three 3-hourly cells, and the gate fails. In those three cells,
PM30's own steps are also larger than IX30's.

**An audit ran, and it changed no headline number.** Five of the 16 pre-registered predictions were
not matched (2, 5, 7, 10, and 16) and three matched in part (6, 11, and 12; see "Predictions
against outcomes"), which fires audit trigger 2. A fresh agent re-derived the two deciding contrasts
with its own code and ran the checks for triggers 4, 6, and 7, the median-minus-mean check, and the
seed-count check of R_edge and Ef_K_edge. The "Audit" section gives each finding and how this page
triaged it. The pre-registered plan below is kept in full, and every number it quotes from before
the final scoring is interim. Every number outside the plan comes from a printed report of a
committed script: the scorer's reports, or `audit_report.txt` of `e00745_audit.py`.

## Solar verdict: refuted (a), with no loss of skill

**The solar verdict is `refuted (a)`: the pre-registered step gate fails in three cells.** The three
cells are q05, q50, and q95 in the 3-hourly regime, each read as PM30 against IX30. The gate
measures whether the jumps of PM30 differ from the jumps of IX30, so it counts a cell as failed
when PM30 steps more or less than IX30. PM30 is the
solar network fitted on inputs rebuilt with production's interpolation, and IX30 is experiment
742's arm IX refitted with 30 seeds. The three 6-hourly cells pass. The scorer prints the
verdict `refuted (a): the gate fails`, and the tables below give every number behind it.

**Rebuilding the solar inputs with production's interpolation removes most of the window-edge steps
and loses no skill, but the jumps of PM30 and IX30 still differ by 0.32 to 0.44 points of capacity
at the 3-hourly window edges.** In the 3-hourly regime, PM30's own R_edge is +0.54 at q05 and +1.08
at q50, and -0.70 at q95 (no edge excess), against +3.6, +6.5, and +4.8 for C30. In the three
failing cells, R_delta is 0.316 to 0.414 and the largest edge mean is 0.376 to 0.440. The audit
printed each arm's own R_edge, and PM30 steps more than IX30 in the three failing cells (+0.540
against +0.306 at q05, +1.082 against +0.956 at q50, and -0.701 against -0.787 at q95) and in q05
6-hourly (+0.505 against +0.477). PM30 steps less than IX30 in q50 6-hourly (+1.007 against +1.203)
and q95 6-hourly (-1.224 against -1.194). The result settles two other questions. Production's
interpolation does not lose skill, and none of the failing cells is attributed to production's
shortwave rescale (the section on attribution below). PM30 and IX30 differ in two ways: the
longwave, humidity, precipitation, and surface pressure inputs follow other interpolation rules,
and the daylight rule is set at each half-hour in PM30 and held over the window in IX30. The
audit separated the two differences with arm PMw10 (the Audit section below).

**The printed outcome of rules (c) to (e) alone is `supported (e)`, and it is not the pre-registered
verdict.** The plan requires the scorer to print the outcome of rules (c) to (e) without the step
gate (rule a) and the placebo (rule b), and to decide nothing with it. On that reading, the upper
end of the deciding interval is below M = 0.03, so a loss of skill of M or more is excluded. The
experiment does not pass its pre-registered gate, and this page does not rely on the reading. The
placebo passes (see below), so the placebo is not what moves the verdict.

### The step gate fails in three 3-hourly cells

**A cell passes only when both R_delta and the largest edge mean are at or below their floors, and
the three 3-hourly cells each fail at least one test.** R_delta is the signed root-mean-square
paired difference of the jumps, PM30 minus IX30, at the edge clock times, less the same at the
control clock times. The largest edge mean is the largest absolute mean signed paired difference at
one edge clock time. Both are in points of capacity of step height, and the table gives the scorer's
numbers.

| Cell | R_delta | R floor | Largest edge mean | Edge floor | Result | Failing test |
|---|---|---|---|---|---|---|
| q05, 3-hourly | 0.414 | 0.421 | 0.440 (15:00 UTC) | 0.299 | fail | edge mean |
| q05, 6-hourly | 0.265 | 0.311 | 0.196 (12:00 UTC) | 0.288 | pass | |
| q50, 3-hourly | 0.396 | 0.108 | 0.388 (12:00 UTC) | 0.277 | fail | R_delta and edge mean |
| q50, 6-hourly | 0.138 | 0.634 | 0.324 (18:00 UTC) | 0.344 | pass | |
| q95, 3-hourly | 0.316 | 0.314 | 0.376 (09:00 UTC) | 0.275 | fail | R_delta (by 0.002) and edge mean |
| q95, 6-hourly | 0.102 | 0.141 | 0.225 (18:00 UTC) | 0.271 | pass | |

**One criterion used a fallback scale, and the fallback decides nothing.** The seed term of R_delta
in the q50 6-hourly cell used the fallback of decision 12b, because the median of that criterion
over the 200 matched splits was not above zero. The fallback scale is the median of the absolute
values, and it gives the floor 0.634. The R_delta of that cell, 0.138, passes by a wide margin
against the fallback floor, and without the seed term it would still pass against the block
half-width, 0.290. The largest edge mean of the same cell passes narrowly: 0.324 against 0.344, a
margin of 0.020. No other cell or criterion used a fallback. The joint threshold is T = 3.603 times
each scale.

**The seed term sets the R floor in all six cells.** The seed terms at 30 seeds per arm are
0.108 to 0.634 for R_delta and 0.271 to 0.344 for the largest edge mean. In the q05 3-hourly cell,
R_delta passes by 0.007 and the edge mean fails by 0.141. The q95 3-hourly R_delta fails by 0.002,
a margin far smaller than the seed noise that the floor describes.

**The failing 3-hourly cells name a different clock time at each quantile.** The largest edge mean
sits at 15:00 UTC for q05, at 12:00 UTC for q50, and at 09:00 UTC for q95. Pre-registered prediction
(2) named 12:00 UTC as the failing clock time, which holds for q50 only.

### Positive control and the size of the failures

**The positive control fails all six cells, so the gate can see steps of this kind.** The control is
C30 against IX30 with the same seed terms, and C30 has none of the interpolation. The scorer's own
count line covers the three 3-hourly cells only, and the printed R_delta and floors show that the
three 6-hourly cells fail too. Its R_delta is
3.024, 1.136, 5.409, 2.721, 3.845, and 1.497 points of capacity in the order of the gate table's
cells, and its largest edge means are 1.840, 0.777, 3.339, 2.518, 2.190, and 1.484. The
pre-registered requirement was that every 3-hourly cell fails, which holds, and the 6-hourly cells
fail too.

**PM30's own steps are a fraction of C30's, and the 10% form holds in three of six cells.** The
reported 10% form, which gates nothing, compares PM30's own R_edge with 10% of C30's plus the
floor. The three cells above the limit are q05 6-hourly, q50 3-hourly, and q50 6-hourly, so
prediction (8)'s 10% form fails in both q50 cells.

| Cell | PM30 R_edge | C30 R_edge | Limit (10% of C30 + floor) | Result |
|---|---|---|---|---|
| q05, 3-hourly | +0.540 | +3.582 | 0.907 | below |
| q05, 6-hourly | +0.505 | +1.483 | 0.304 | above |
| q50, 3-hourly | +1.082 | +6.465 | 0.921 | above |
| q50, 6-hourly | +1.007 | +3.624 | 0.692 | above |
| q95, 3-hourly | -0.701 | +4.805 | 0.855 | below |
| q95, 6-hourly | -1.224 | +1.680 | 0.563 | below |

**PM30's R_edge is a signed root.** A negative value means that the mean squared jump at the edge
clock times is below the mean at the control clock times, so q95 has no edge excess at all.

**PM30 against experiment 742's stored three-seed arm IX file, which carries no seed term, fails
four of six cells.** Its R_delta values are +0.377, +0.405, +0.457, -0.554, +0.383, and +0.007, and
only q05 3-hourly and q50 6-hourly pass. The reading is reported and gates nothing, because 3 seeds
of arm IX carry more seed noise than 30. PM30's 10 disjoint 3-seed subsets against the same file
give median R_delta of +0.452, +0.436, +0.474, -0.672, +0.410, and -0.064 in the same order.

### Attribution: none of the failing cells is attributed to the shortwave rescale

**No failing cell is attributed to production's shortwave rescale.** Phase S2 fed arm PM's inputs
and arm PMS's inputs (arm PM with only the shortwave replaced by experiment 743's mean-preserving
spline) through arm IX's three stored networks. A cell is attributed when it fails with arm PM and
passes with arm PMS. The table gives phase S2's result in the three cells that fail in the
scored fits.

| Cell | R_delta with arm PM | Passes | R_delta with arm PMS | Passes | Attributed |
|---|---|---|---|---|---|
| q05, 3-hourly | -0.276 | yes | +0.157 | yes | no |
| q50, 3-hourly | +0.397 | no | +0.676 | no | no |
| q95, 3-hourly | +0.166 | no | +0.736 | no | no |

**Phase S2 and the scored fits differ in R_delta at q05 and q95 in the 3-hourly regime, and
retraining noise in R_delta explains the q05 difference.** Phase S2 predicts with the three stored
networks of experiment 742's arm IX, fed with arm PM's inputs, and compares the result with
experiment 742's stored three-seed arm IX file. The scored gate compares the 30 fitted PM30
networks, which learned from arm PM's inputs, with the 30 IX30 networks. The q50 3-hourly value of
arm PM in phase S2, +0.397, agrees with PM30's +0.396. The q05 and q95 3-hourly values differ:
phase S2 gives -0.276 against PM30's +0.414 at q05, and +0.166 against +0.316 at q95. The audit
decomposed the differences with stored-file pairs (the Audit section below). Its account is that
the edge means of S2 and the scored gate agree in sign and size at q05, and that the difference sits
in R_delta, which retraining noise moves. We did not run a computation that separates the networks,
the seed count, and the reference file, so how much of the q95 gap is systematic is not known. In
`predict_only/attribution.json`, all six cells are `false`. Arm PMS gave a larger R_delta than arm PM
in all six cells, so replacing the shortwave by the spline did not remove the steps. Because the
attribution rule needs a cell to fail with arm PM and pass with arm PMS, the disagreement does not
change the verdict: the failing cells would stay unattributed whichever values phase S2 gave for q05
and q95.

### Skill: no loss of daylight CRPS of 0.03 points or more

**PM30 minus C30 in overall daylight CRPS is -0.0110 points of capacity, with a one-sided 95%
interval of [-0.0254, +0.0025].** The upper end, 0.0025, is below M = 0.03, so the experiment
excludes a loss of skill of M or more. The point is negative, so PM30's served forecast scores
slightly better than C30's, and the interval includes zero. This page reports the skill result
separately from the step gate, as the pre-registered rules require.

**PM30 trains on fewer rows than C30, PMw10, and IX30, so PM30 - C30 measures production's
interpolation and the half-hour daylight rule together, as the plan defines the contrast.** In the
2026-02-01 refit, PM30 trains on 1,326,615 rows and each of the other three arms on 1,758,589
(the stored fit histories, which the audit rebuilt exactly). PM30's rows are a strict subset of the
others'. The 431,974 rows that PM30 lacks are half-hours that the window-mean rule counts as
daylight and that the per-half-hour rule drops because the sun is not above the horizon at the
half-hour's midpoint. The scorer never scores such a half-hour. PMw10 - C30 is -0.0305 [-0.0592,
-0.0049] and isolates the interpolation, and PM30 - PMw10 is +0.0195 [-0.0041, +0.0452] and
isolates the row rule. Both are pre-registered contrasts that decide nothing.

| Arm | Seeds | Daylight CRPS | MAE of the median | q05-q95 coverage | Above q99 | Below q01 | Skill vs climatology |
|---|---|---|---|---|---|---|---|
| PM30 | 30 | 3.1032 | 11.912 | 0.8788 | 0.0135 | 0.0249 | 0.1310 |
| C30 | 30 | 3.1141 | 11.966 | 0.8796 | 0.0133 | 0.0246 | 0.1279 |
| PMw10 | 10 | 3.0836 | 11.818 | 0.8829 | 0.0134 | 0.0204 | 0.1364 |
| IX30 | 30 | 3.1064 | 11.928 | 0.8827 | 0.0121 | 0.0255 | 0.1301 |
| IX (experiment 742, stored) | 3 | 3.0999 | 11.875 | 0.8830 | 0.0135 | 0.0172 | 0.1319 |
| Experiment 666 (stored) | 3 | 3.1141 | 11.949 | 0.8826 | 0.0143 | 0.0175 | 0.1279 |
| Climatology | | 3.5709 | 13.745 | 0.9079 | 0.0178 | 0.0132 | 0.0000 |

CRPS and the mean absolute error (MAE) of the median forecast are in points of capacity. The
scores are over 434,600 daylight rows with valid times from 2025-11-01 to before 2026-07-01.

**Four contrasts decide nothing, and each is reported with its interval.**

| Contrast | Metric | Point | Interval | Level |
|---|---|---|---|---|
| Placebo, C30 seeds 100-114 against 115-129 | CRPS | -0.0068 | [-0.0336, +0.0183] | two-sided 95% |
| PMw10 - C30 | CRPS | -0.0305 | [-0.0592, -0.0049] | two-sided 95% |
| PM30 - PMw10 | CRPS | +0.0195 | [-0.0041, +0.0452] | two-sided 95% |
| PM30 - IX30 | CRPS | -0.0033 | [-0.0245, +0.0169] | two-sided 95% |

The placebo interval includes zero, so rule (b) does not fire. The PMw10 - C30 interval excludes
zero on the better side for PMw10, which has 10 seeds. PM30 - PMw10 includes zero overall. Its days
4 to 7 band, an exploratory breakdown that the plan did not register, is +0.0297 with a 95% interval
of [+0.0003, +0.0627].

**The five secondary contrasts, PM30 minus C30, each stay clear of their scaled margins.** The
intervals are two-sided 99%, and none has a lower end at or above its scaled margin, so none
changes `supported` to `partly supported` on the reading of rules (c) to (e) alone.

| Metric | Point | Interval | Scaled margin |
|---|---|---|---|
| MAE of the median, overall | -0.0546 | [-0.1771, +0.0569] | 0.1153 |
| CRPS, day 1 | -0.0396 | [-0.0601, -0.0193] | 0.0216 |
| CRPS, days 2 to 3 | -0.0273 | [-0.0539, -0.0035] | 0.0237 |
| CRPS, days 4 to 7 | -0.0102 | [-0.0406, +0.0180] | 0.0296 |
| CRPS, days 8 to 14 | -0.0024 | [-0.0366, +0.0278] | 0.0333 |

**The intervals for day 1 and days 2 to 3 exclude zero on the side of PM30.** The intervals for
days 4 to 7 and days 8 to 14 include zero.

**The plan's power table, which projected the width of the deciding interval, held.** The standard
deviation of single-seed CRPS over seeds is 0.0328 for PM30, 0.0314 for C30, 0.0261 for PMw10 (10
seeds), and 0.0407 for IX30. The standard error of the deciding contrast's resamples is 0.0085
against 0.0112 projected, so the deciding interval is narrower than the plan expected.

## Wind result

**The wind verdict is `supported (e)`: smoothing the wind components removes the corners, and the
experiment excludes a loss of CRPS of 0.03 points of capacity or more.** The corner gate and the
one-sided step check pass in all six cells, so rule (a) does not fire. The placebo interval includes
zero, so rule (b) does not fire. The upper end of the deciding interval, +0.0047, is below M = 0.03,
so rule (e) gives `supported`. No secondary contrast has a lower end at or above its scaled margin,
so the verdict is not `partly supported`. The scorer prints the same outcome for rules (c) to (e)
alone. All wind scores are over 464,982 half-hours with valid times from 2025-11-01 to before
2026-07-01, on experiment 210's idle mask.

| Arm | Seeds | CRPS | MAE of the median | q05-q95 coverage | Above q99 | Below q01 | Skill vs climatology |
|---|---|---|---|---|---|---|---|
| WS20 | 20 | 4.3616 | 16.132 | 0.9009 | 0.0209 | 0.0067 | 0.1648 |
| WC20 | 20 | 4.3623 | 16.140 | 0.8965 | 0.0206 | 0.0067 | 0.1647 |
| Experiment 666 (stored) | 3 | 4.3645 | 16.146 | 0.9086 | 0.0210 | 0.0062 | 0.1642 |
| Climatology | | 5.2222 | 19.572 | 0.9392 | 0.0130 | 0.0025 | 0.0000 |

CRPS and the mean absolute error of the median forecast are in points of capacity. The cube's
served CRPS agrees with the export's to six decimals for both arms.

**The deciding contrast WS20 minus WC20 is -0.0007 points of capacity, with a one-sided 95% interval
of [-0.0059, +0.0047].** The placebo, WC20's seeds 100 to 109 against 110 to 119, is -0.0002 with a
two-sided 95% interval of [-0.0177, +0.0184]. The five secondary contrasts each have a two-sided
99% interval that includes zero.

| Metric | Point | Interval | Scaled margin |
|---|---|---|---|
| MAE of the median, overall | -0.0075 | [-0.0498, +0.0259] | 0.1110 |
| CRPS, day 1 | -0.0044 | [-0.0186, +0.0086] | 0.0169 |
| CRPS, days 2 to 3 | -0.0051 | [-0.0193, +0.0073] | 0.0201 |
| CRPS, days 4 to 7 | +0.0021 | [-0.0096, +0.0134] | 0.0285 |
| CRPS, days 8 to 14 | -0.0006 | [-0.0125, +0.0126] | 0.0358 |

**The power table held: the standard error of the deciding contrast was 0.0033 against 0.0120
projected.** The standard deviation of single-seed CRPS over seeds is 0.0116 for WS20 and 0.0138
for WC20.

### The corner gate passes in all six cells

**WS20's corner excess at the stamps is 7% to 18% of WC20's in the 3-hourly regime, and every cell
passes both parts of the corner gate.** K is the change of slope of the forecast across a knot, in
points of capacity. Ef_K_edge is K at the edge clock times minus K at the control clock times. A
cell passes when WS20's Ef_K_edge is at most 25% of WC20's plus a floor of 0.100, and WS20's largest
Ef_K at one stamp is at most 25% of WC20's largest plus the floor. The limits in the table are
computed from the printed figures.

| Cell | Ef_K_edge WS20 | Ef_K_edge WC20 | Limit | Largest WS20 | Largest WC20 | Limit | Result |
|---|---|---|---|---|---|---|---|
| q05, 3-hourly | 0.024 | 0.337 | 0.184 | 0.055 | 0.407 | 0.202 | pass |
| q05, 6-hourly | 0.002 | 0.016 | 0.104 | 0.005 | 0.021 | 0.105 | pass |
| q50, 3-hourly | 0.124 | 0.908 | 0.327 | 0.264 | 1.165 | 0.391 | pass |
| q50, 6-hourly | 0.063 | 0.421 | 0.205 | 0.079 | 0.520 | 0.230 | pass |
| q95, 3-hourly | 0.272 | 1.504 | 0.476 | 0.467 | 1.849 | 0.562 | pass |
| q95, 6-hourly | 0.095 | 0.694 | 0.274 | 0.110 | 0.991 | 0.348 | pass |

**The two headline smoothness measures also fall.** 2K/L is twice the corner K divided by the
forecast's level, and the edge share is the share of edge knots whose K exceeds the 95th percentile
of the control knots.

| Cell | 2K/L WS20 | 2K/L WC20 | Edge share WS20 | Edge share WC20 |
|---|---|---|---|---|
| q05, 3-hourly | 0.31 | 2.07 | 0.075 | 0.527 |
| q05, 6-hourly | 0.55 | 1.85 | 0.093 | 0.247 |
| q50, 3-hourly | 0.63 | 2.47 | 0.123 | 0.812 |
| q50, 6-hourly | 0.54 | 2.38 | 0.207 | 0.870 |
| q95, 3-hourly | 0.81 | 2.73 | 0.192 | 0.824 |
| q95, 6-hourly | 0.32 | 2.21 | 0.151 | 0.803 |

### The one-sided step check passes, and the paired jump counts removed corners as steps

**WS20 has no step excess at the edges: its own R_edge is below WC20's in every cell.** The check
passes when WS20's own R_edge is at most WC20's plus the floor of 0.100. A negative R_edge means
that the mean squared jump at the edge clock times is below the mean at the control clock times.

| Cell | WS20 R_edge | WC20 R_edge | Result |
|---|---|---|---|
| q05, 3-hourly | -0.141 | +0.250 | pass |
| q05, 6-hourly | -0.014 | +0.058 | pass |
| q50, 3-hourly | -0.365 | +0.483 | pass |
| q50, 6-hourly | -0.073 | +0.468 | pass |
| q95, 3-hourly | -0.687 | +0.813 | pass |
| q95, 6-hourly | -0.130 | +0.786 | pass |

**The paired jump gives positive R_delta values of +0.049 to +0.938, which gate nothing, because H
counts every corner that WS20 removes as a step.** The scorer prints the paired form beside the
gate: R_delta of WS20 minus WC20 is +0.314, +0.049, +0.639, +0.419, +0.938, and +0.702 in the order
of the table above, each with an interval that excludes zero. The smoke test showed this behaviour,
and the plan gated on the one-sided check instead. A reader who applies the solar paired gate to the
wind arms would call WS20 a failure.

**Prediction (11) is met in part.** In the 3-hourly regime at q50, WS20's 2K/L is 0.63, below 1, but
its edge share is 12.3%, not below 10%. Prediction (6) is also met in part: WS20's Ef_K_edge at q50
in the 3-hourly regime is 0.124, not below 0.1, although the verdict and the CRPS contrast match.

## Seed-count curve

**The pre-registered rule recommends 20 seeds for every arm, because the gain from 5 to 20
seeds has an interval that excludes zero on the better side.** The point for each k is the mean
CRPS of the served k-seed forecast over 20 random subsets of the arm's seeds, in points of
capacity. The scorer prints the curve of PM30, C30, WS20, and WC20 (500 draws each).

| Seeds k | PM30 | C30 | WS20 | WC20 |
|---|---|---|---|---|
| 1 | 3.1445 | 3.1539 | 4.3804 | 4.3799 |
| 3 | 3.1156 | 3.1315 | 4.3701 | 4.3709 |
| 5 | 3.1151 | 3.1240 | 4.3658 | 4.3656 |
| 10 | 3.1076 | 3.1164 | 4.3633 | 4.3642 |
| 20 | 3.1035 | 3.1135 | 4.3616 | 4.3623 |
| 30 | 3.1032 | 3.1141 | | |

**The largest gain is from 1 to 3 seeds, and no step from 10 seeds upward gains more than +0.0041
points of capacity.** The gains do not shrink at every step: for PM30, the step from 3 to 5 seeds
gains +0.0005 and the step from 5 to 10 seeds gains +0.0075. Each cell gives the gain in CRPS from
the smaller to the larger seed count, with its two-sided 95% interval.

| Step | PM30 | C30 | WS20 | WC20 |
|---|---|---|---|---|
| 1 to 3 | +0.0289 [+0.0110, +0.0510] | +0.0224 [+0.0060, +0.0441] | +0.0103 [+0.0029, +0.0173] | +0.0090 [+0.0005, +0.0182] |
| 3 to 5 | +0.0005 [-0.0101, +0.0122] | +0.0075 [-0.0019, +0.0187] | +0.0042 [+0.0002, +0.0082] | +0.0054 [+0.0003, +0.0101] |
| 5 to 10 | +0.0075 [+0.0002, +0.0151] | +0.0076 [+0.0010, +0.0154] | +0.0025 [-0.0003, +0.0057] | +0.0014 [-0.0018, +0.0048] |
| 10 to 20 | +0.0041 [-0.0002, +0.0086] | +0.0030 [-0.0011, +0.0071] | +0.0017 [+0.0003, +0.0031] | +0.0019 [+0.0002, +0.0036] |
| 20 to 30 | +0.0003 [-0.0016, +0.0021] | -0.0007 [-0.0028, +0.0012] | | |
| 5 to 20 | +0.0116 [+0.0057, +0.0184] | +0.0106 [+0.0049, +0.0181] | +0.0043 [+0.0019, +0.0067] | +0.0033 [+0.0002, +0.0064] |

**Prediction (7) is not matched.** The prediction was a gain from 5 to 20 seeds under 0.01 points of
capacity, with an interval that includes zero, and a recommendation of 3 or 5 seeds. The wind gains
are under 0.01 but their intervals exclude zero, and the solar gains are over 0.01 for both solar
arms. The scorer prints the recommendation 20 for all four arms. The pre-registered plan also called
for R_edge and Ef_K_edge at each k, and the scorer does not print them. The audit printed them
(item 8 of the Audit section below): they do not change with the seed count, so the 20-seed advice
rests on CRPS only.

## Figures

**The figures are drawn from the stored forecasts and the printed reports, and they identify no
generator.** Every chart follows the anonymisation rules of the plan's example-plot section: farm
letters only, power as a fraction of capacity, hours of the day or days after the origin on the x
axis, and no calendar date in a title, a caption, or a file name. The page shows 9 charts in
line and links the other 86. The charts are drawn by `e00745_charts.py`, `e00745_charts_more.py`,
and `e00745_example_plots.py`.

### Training and validation losses

**The wind networks reach their lowest stopping-window loss at epoch 1 or 2 and overfit afterwards,
and the solar networks of this fit stop at epochs 3 to 14.** Each chart shows the training loss
(dashed) and the stopping-window loss (solid) per epoch, for seed 100 of the second refit of each
arm: solar 2026-02-01 and wind 2025-12-01. The diamond marks the epoch of the stored network, which
is the epoch with the lowest stopping-window loss. The wind training loss falls for all 40 epochs
while the stopping-window loss rises after the first epoch, in both arms alike. The levels of loss
do not compare between arms in the solar chart: arm PM30 sets its daylight flag per half-hour and
trains on 1,326,615 rows with a stopping window of 185,166 rows, while the other three arms set it
per window and train on 1,758,589 rows with 251,346 stopping rows (the stored fit histories). PM30's
curves lie about 0.5 above theirs in negative log-likelihood. Each chart shows one seed of one
refit, and the fit histories of all the other seeds are stored beside the models.

![Solar losses](charts/solar/losses.svg)

![Wind losses](charts/wind/losses.svg)

### Full horizon and weather inputs

**One 14-day forecast per technology shows the bands widening with the lead.** The solar chart
starts at the origin before the first solar clear day (S1) and the wind chart at the origin before
the wind frontal-passage day (W3). Each arm has its own panel, and the grey rule marks 144 hours
after the 00Z run, which is 5.5 days after the origin, where the ENS step widens from 3 to 6 hours.

![Solar full horizon](charts/solar/horizon.svg)

![Wind full horizon](charts/wind/horizon.svg)

**The weather-input charts show what each recipe does to the ensemble-mean input.** The solar
charts (`charts/solar/input_clear.svg` and `charts/solar/input_broken.svg`) show the ensemble-mean
shortwave of arm C beside arm PM on the clear day S1 and the broken-cloud day S3, and the wind
chart shows the ensemble-mean 100 m wind speed of arm WC beside arm WS on the frontal-passage day
W3.

![Wind input](charts/wind/input_frontal.svg)

### Step charts: example days and zoomed panels

**Each example day has a full-day chart, a zoomed chart, and an edge chart that shows the step at
the 12:00 UTC window edge.** The full-day chart shows q50 as a line, the q10 to q90 band as a shade,
and observed power as a black dashed line, for the day-ahead forecast from the 12:00 UTC origin of
the day before. The zoomed chart covers 06:00 to 18:00 UTC with every half-hour drawn as a point and
the stamps marked. The edge chart covers 10:30 to 13:30 UTC, draws q50 only, and fits the y axis to
the q50 lines, so that a step of a few hundredths of the capacity is visible. Solar shows arms C30,
PM30, PMw10, IX30, and experiment 666's stored file, and wind shows WC20 and WS20. The 20 farm-days
are the ones the plan's rule chose.

![Solar full day of S1](charts/solar/example_00.svg)

![Solar edge chart of S1](charts/solar/example_00_edge.svg)

**On the clear winter day S1, arm C30 and experiment 666's file are flat across the 12:00 UTC stamp
and kink there, and PM30, PMw10, and IX30 are smooth.** The edge chart of the broken-cloud winter
day, S3 (`charts/solar/example_02_edge.svg`), shows the same pattern in smaller steps.

**Solar, 12 days.**

| Slot | Criterion | Season | Farm | Full day | Zoomed, 06:00 to 18:00 | Edge, 10:30 to 13:30 |
|---|---|---|---|---|---|---|
| S1 | Clear | Winter | D | [chart](charts/solar/example_00.svg) | [chart](charts/solar/example_00_zoom.svg) | [chart](charts/solar/example_00_edge.svg) |
| S2 | Cloudy | Winter | E | [chart](charts/solar/example_01.svg) | [chart](charts/solar/example_01_zoom.svg) | [chart](charts/solar/example_01_edge.svg) |
| S3 | Broken cloud | Winter | C | [chart](charts/solar/example_02.svg) | [chart](charts/solar/example_02_zoom.svg) | [chart](charts/solar/example_02_edge.svg) |
| S4 | Clear | Spring | F | [chart](charts/solar/example_03.svg) | [chart](charts/solar/example_03_zoom.svg) | [chart](charts/solar/example_03_edge.svg) |
| S5 | Cloudy | Spring | C | [chart](charts/solar/example_04.svg) | [chart](charts/solar/example_04_zoom.svg) | [chart](charts/solar/example_04_edge.svg) |
| S6 | Broken cloud | Spring | B | [chart](charts/solar/example_05.svg) | [chart](charts/solar/example_05_zoom.svg) | [chart](charts/solar/example_05_edge.svg) |
| S7 | Clear | Summer | B | [chart](charts/solar/example_06.svg) | [chart](charts/solar/example_06_zoom.svg) | [chart](charts/solar/example_06_edge.svg) |
| S8 | Cloudy | Summer | B | [chart](charts/solar/example_07.svg) | [chart](charts/solar/example_07_zoom.svg) | [chart](charts/solar/example_07_edge.svg) |
| S9 | Broken cloud | Summer | D | [chart](charts/solar/example_08.svg) | [chart](charts/solar/example_08_zoom.svg) | [chart](charts/solar/example_08_edge.svg) |
| S10 | Clear | Autumn | C | [chart](charts/solar/example_09.svg) | [chart](charts/solar/example_09_zoom.svg) | [chart](charts/solar/example_09_edge.svg) |
| S11 | Cloudy | Autumn | E | [chart](charts/solar/example_10.svg) | [chart](charts/solar/example_10_zoom.svg) | [chart](charts/solar/example_10_edge.svg) |
| S12 | Broken cloud | Autumn | F | [chart](charts/solar/example_11.svg) | [chart](charts/solar/example_11_zoom.svg) | [chart](charts/solar/example_11_edge.svg) |

**Wind, 8 days, each with two further charts in the 6-hourly regime.** The 6-hourly charts show the
forecast from 8 days before, whose valid times lie beyond 144 hours after the 00Z run.

![Wind full day of W3](charts/wind/example_02.svg)

![Wind edge chart of W3](charts/wind/example_02_edge.svg)

**On the frontal-passage day W3, arm WC20 peaks at a point at the 12:00 UTC stamp, and arm WS20
rounds the peak.** The 6-hourly edge chart (`charts/wind/example_02_edge_6h.svg`) shows the same
pattern in the 6-hourly regime.

| Slot | Criterion | Season | Farm | Full day | Zoomed | Edge | Zoomed, 6-hourly regime | Edge, 6-hourly regime |
|---|---|---|---|---|---|---|---|---|
| W1 | Ramp up | Spring | B | [chart](charts/wind/example_00.svg) | [chart](charts/wind/example_00_zoom.svg) | [chart](charts/wind/example_00_edge.svg) | [chart](charts/wind/example_00_zoom_6h.svg) | [chart](charts/wind/example_00_edge_6h.svg) |
| W2 | Ramp down | Spring | A | [chart](charts/wind/example_01.svg) | [chart](charts/wind/example_01_zoom.svg) | [chart](charts/wind/example_01_edge.svg) | [chart](charts/wind/example_01_zoom_6h.svg) | [chart](charts/wind/example_01_edge_6h.svg) |
| W3 | Frontal passage | Spring | A | [chart](charts/wind/example_02.svg) | [chart](charts/wind/example_02_zoom.svg) | [chart](charts/wind/example_02_edge.svg) | [chart](charts/wind/example_02_zoom_6h.svg) | [chart](charts/wind/example_02_edge_6h.svg) |
| W4 | Calm | Spring | A | [chart](charts/wind/example_03.svg) | [chart](charts/wind/example_03_zoom.svg) | [chart](charts/wind/example_03_edge.svg) | [chart](charts/wind/example_03_zoom_6h.svg) | [chart](charts/wind/example_03_edge_6h.svg) |
| W5 | Typical | Winter | B | [chart](charts/wind/example_04.svg) | [chart](charts/wind/example_04_zoom.svg) | [chart](charts/wind/example_04_edge.svg) | [chart](charts/wind/example_04_zoom_6h.svg) | [chart](charts/wind/example_04_edge_6h.svg) |
| W6 | Typical | Spring | B | [chart](charts/wind/example_05.svg) | [chart](charts/wind/example_05_zoom.svg) | [chart](charts/wind/example_05_edge.svg) | [chart](charts/wind/example_05_zoom_6h.svg) | [chart](charts/wind/example_05_edge_6h.svg) |
| W7 | Typical | Summer | B | [chart](charts/wind/example_06.svg) | [chart](charts/wind/example_06_zoom.svg) | [chart](charts/wind/example_06_edge.svg) | [chart](charts/wind/example_06_zoom_6h.svg) | [chart](charts/wind/example_06_edge_6h.svg) |
| W8 | Typical | Autumn | B | [chart](charts/wind/example_07.svg) | [chart](charts/wind/example_07_zoom.svg) | [chart](charts/wind/example_07_edge.svg) | [chart](charts/wind/example_07_zoom_6h.svg) | [chart](charts/wind/example_07_edge_6h.svg) |

### Example forecast trajectories from the descriptive script

**`e00745_example_plots.py` draws six stored forecasts on two origins, and the plan's own rule does
not choose its origins.** Each chart shows q05, q50, q95, and observed power over the first 72
hours for the first series of one stored forecast file, with the 3-hourly stamps marked. The
origins are called A and B in the file names, and the charts carry neither a date nor a farm letter.
Two origins give 12 charts: the five stored backtests and arm IX, each on the origins A and B.

| Slot | Origin | Forecast | Chart |
|---|---|---|---|
| E1 | A | Primary neural network v1 (experiment 677 step 5w, monthly, 3-seed mean) | [chart](charts/trajectories/e1_origin_A.svg) |
| E2 | A | Bulk supply point (BSP) lag network (experiment 669) | [chart](charts/trajectories/e2_origin_A.svg) |
| E3 | A | Grid supply point (GSP) lag network (experiment 669) | [chart](charts/trajectories/e3_origin_A.svg) |
| E4 | A | Wind network S (experiment 666) | [chart](charts/trajectories/e4_origin_A.svg) |
| E5 | A | Solar network PLP (experiment 666) | [chart](charts/trajectories/e5_origin_A.svg) |
| E6 | A | Solar network PLP, arm IX (experiment 742) | [chart](charts/trajectories/e6_origin_A.svg) |
| E7 | B | Primary neural network v1 (experiment 677 step 5w, monthly, 3-seed mean) | [chart](charts/trajectories/e7_origin_B.svg) |
| E8 | B | BSP lag network (experiment 669) | [chart](charts/trajectories/e8_origin_B.svg) |
| E9 | B | GSP lag network (experiment 669) | [chart](charts/trajectories/e9_origin_B.svg) |
| E10 | B | Wind network S (experiment 666) | [chart](charts/trajectories/e10_origin_B.svg) |
| E11 | B | Solar network PLP (experiment 666) | [chart](charts/trajectories/e11_origin_B.svg) |
| E12 | B | Solar network PLP, arm IX (experiment 742) | [chart](charts/trajectories/e12_origin_B.svg) |

## Predictions against outcomes

**The scores settle 12 of the 16 pre-registered predictions, wholly or in part.** Four predictions
match (3, 4, 8, and 15), three match in part (6, 11, and 12), and five do not match (2, 5, 7, 10,
and 16). Prediction (14) was superseded by decisions made before any fit, predictions (9) and (13)
are probabilities that one run cannot settle, and the scores do not touch prediction (1). The table
repeats each prediction in short form.

| # | Prediction in short | Outcome | Status |
|---|---|---|---|
| 1 | The four forecasts are class (a), and the solar forecast is class (b) | Not touched by the solar scores; the input checks in the plan stand | Unchanged |
| 2 | PM30 passes the step gate in all six cells, and a failure is at 12:00 UTC and attributed to the shortwave rescale | Three 3-hourly cells fail, at 15:00, 12:00, and 09:00 UTC for q05, q50, and q95, and none is attributed | Not matched |
| 3 | PM30 - C30 in overall daylight CRPS is about -0.01 (range -0.04 to +0.02), one-sided half-width near 0.018 | -0.0110, one-sided half-width 0.0134 (lower side 0.0144) | Matched |
| 4 | The placebo lies within its own interval of zero | -0.0068 with [-0.0336, +0.0183] | Matched |
| 5 | Verdict `supported` for M = 0.03 | `refuted (a)`; `supported (e)` on the reading of rules (c) to (e) alone | Not matched |
| 6 | Wind: WS20 - WC20 about 0.00 (range -0.03 to +0.02), Ef_K at q50, 3-hourly, falls from about 0.56 to below 0.1, step excess below the visibility floor, `supported` | -0.0007; Ef_K_edge 0.124 against 0.908 for WC20; WS20's R_edge is negative in every cell; `supported` | Partly matched |
| 7 | Seed count: gain from 5 to 20 seeds under 0.01, interval includes zero, recommend 3 or 5 | Solar +0.0116 (PM30) and +0.0106 (C30); wind +0.0043 (WS20) and +0.0033 (WC20); every interval excludes zero; recommendation 20 | Not matched |
| 8 | PM30's q50 3-hourly edge R is about 0.9 to 1.2, against about 6.5 for C30, and fails the 10% form in at least one q50 cell | 1.082 against 6.465, and the 10% form fails in both q50 cells | Matched |
| 9 | A truly unchanged solar forecast comes out `supported` with probability about 0.78 at 20 seeds and 0.85 at 30 | A probability, not settled by one run | Not testable |
| 10 | PM30 passes the paired gate in all six cells, with its edge R within 0.2 of arm IX's | Three of six cells fail | Not matched |
| 11 | Wind: WS20's 2K/L at q50 3-hourly falls from about 2.5 to below 1, and the share of bending knots from about 34% to below 10% | 2K/L 0.63 against 2.47; edge share 12.3% against 81.2% | Partly matched |
| 12 | PM30 fails the paired gate in at least one cell, with an R_delta of about 0.9 to 1.0 at q50 | Fails in three cells; the q50 3-hourly R_delta is 0.396 | Partly matched |
| 13 | With the placebo rule folded in, a truly unchanged forecast comes out `supported` with probability about 0.81 (solar, 30 seeds) and 0.76 (wind, 20) | A probability, not settled by one run | Not testable |
| 14 | PM30 fails the paired gate in at least one cell from seed noise alone, with the matched seed term | The seed term changed (decisions 10 to 12) before any fit; with the final term PM30 fails three cells | Superseded |
| 15 | WS20 passes the one-sided step check in all six cells | Passes in all six cells | Matched |
| 16 | PM30 passes in at least five of six cells, and the 30-seed term is about 0.4 times the 5-seed term, between about 0.25 and 0.9 | Three of six cells pass; the 30-seed terms are 0.108 to 0.634 for R_delta and 0.271 to 0.344 for the edge mean | Not matched |

**Prediction (12) is right about the direction and wrong about the size.** The prediction named an
R_delta of about 0.9 to 1.0 at q50. The observed q50 3-hourly R_delta is 0.396 against a floor of
0.108.

## Audit

**An audit ran after the write-up review, because trigger 2 fired, and it changed no headline number.**
A fresh agent re-derived the two deciding contrasts with its own code and ran the checks that this
page had not computed. The code is `e00745_audit.py` and the printed report is `audit_report.txt`.
Every number in this section comes from that report. The audit decides nothing: the verdicts above
stay as the scorer printed them. Each of the eight findings is accepted, and none is rejected. The
findings changed the wording of this page where an earlier sentence said more than the numbers do.

**The independent re-derivation reproduces both deciding contrasts.** The audit's own code gives the
served CRPS of PM30 as 3.103156, of C30 as 3.114148, of WS20 as 4.361575, and of WC20 as 4.362316,
each equal to the scorer's to six decimals. The contrasts are PM30 - C30 -0.010992 and WS20 - WC20
-0.000741. With seeds and 14-day blocks of origins resampled together, the one-sided 95% intervals
are [-0.0259, +0.0030] for solar and [-0.0058, +0.0045] for wind, against the scorer's [-0.0254,
+0.0025] and [-0.0059, +0.0047]. With the seeds held fixed, the solar interval is [-0.0172, -0.0047],
which excludes zero, so the retraining noise of 30 seeds lifts the upper end above zero. The wind
observation is the scorer's masked `actual` (experiment 210's idle mask), so the wind re-derivation
is independent in the loss and the bootstrap only.

**Each arm's own R_edge shows that PM30 steps more than IX30 in the three failing cells, and C30
steps far more than either.** The gate reads the difference between the jumps of two arms, so the
audit also printed each arm's own R_edge, in points of capacity, with a negative value meaning no
edge excess.

| Cell | C30 | PM30 | PMw10 | IX30 |
|---|---|---|---|---|
| q05, 3-hourly | +3.582 | +0.540 | +0.619 | +0.306 |
| q05, 6-hourly | +1.483 | +0.505 | +0.564 | +0.477 |
| q50, 3-hourly | +6.465 | +1.082 | +1.225 | +0.956 |
| q50, 6-hourly | +3.624 | +1.007 | +1.376 | +1.203 |
| q95, 3-hourly | +4.805 | -0.701 | -0.595 | -0.787 |
| q95, 6-hourly | +1.680 | -1.224 | -1.160 | -1.194 |

PM30 steps more than IX30 in the three failing 3-hourly cells (by +0.234, +0.126, and +0.086) and
in q05 6-hourly (by +0.028). PM30 steps less than IX30 in q50 6-hourly and q95 6-hourly. C30's own
R_edge is positive in every cell and at least 2.9 times as large as PM30's or IX30's wherever theirs
is positive. In every interpolated arm, the signed edge means are positive at 06:00 UTC and mostly
negative at 12:00 and 15:00 UTC, and they are 2 to 6 times as large for C30.

**Neither the interpolation rules nor the daylight rule alone accounts for the three failing
cells.** The audit scored PMw10 (production's interpolation with the window-mean daylight rule, 10
seeds) against IX30, and PM30 against PMw10, with the scorer's statistics and the permutation seed
terms of each pair. PMw10 - IX30, which isolates the interpolation rules, fails 1 of 6 cells (q50
3-hourly, R_delta 0.308 against 0.155). PM30 - PMw10, which isolates the daylight rule, fails 2 of 6
cells (q50 3-hourly, R_delta 0.291 against 0.291, and q95 3-hourly, largest edge mean 0.384 against
0.325). The signed edge means add exactly: the q05 3-hourly edge mean at 15:00 UTC, -0.440, splits
into -0.335 for the interpolation rules and -0.105 for the daylight rule, and the q95 3-hourly edge
mean at 09:00 UTC, +0.376, splits into +0.191 and +0.185. The floors here are wider than the scored
gate's, because PMw10 has 10 seeds. These are the pre-registered contrasts of the plan, read through
the gate, and they decide nothing.

**Retraining noise in R_delta explains the sign difference between phase S2 and the scored gate at
q05, and an input effect plus retraining noise is a plausible account of the q95 gap.** Phase S2's
edge means at q05 3-hourly (+0.100, -0.259, -0.253, -0.330, and -0.015 at 06:00 to 18:00 UTC) have
the same signs and size as the scored gate's (-0.222, -0.221, -0.205, -0.440, and +0.297) at 09:00
to 15:00 UTC. The disagreement is in R_delta, a root-mean-square excess that retraining noise moves.
A null pair, IX30 against experiment 742's stored three-seed arm IX file (same recipe, same inputs),
gives R_delta of -0.335 [-0.825, +0.437] at q05 3-hourly and +0.153 [-0.065, +0.248] at q95
3-hourly. The values of S2 (-0.276) and of the scored gate (+0.414) both lie inside that noise at
q05. At q95, S2 with fixed networks gives +0.166, retraining alone gives +0.153, and the scored gate
gives +0.316. The sum of the input effect and the noise fits that value, but the stored files cannot
say how much of the q95 gap is systematic. Three further stored-file pairs agree (PM30 against
IX3_PM, +0.295, +0.318, and +0.420; IX3_PM against IX30, +0.224, +0.361, and +0.306, in the order
q05, q50, q95).

**Leaving out one farm leaves the solar results in place, and the wind point changes sign when
wind farm A or B is dropped.** For solar PM30 - C30, the point stays between -0.0102 and -0.0127
and the upper end is at most +0.0033, always below M = 0.03. The three failing 3-hourly cells fail
with every farm dropped, with R_delta changing by at most +0.019 (farm C, q05 3-hourly). The q50
6-hourly cell, which passes, would fail when farm D is dropped, because its largest edge mean
becomes 0.346 against the floor 0.344, a margin of 0.002. For wind WS20 - WC20, the point changes
from -0.0007 to +0.0015 without wind farm A and to +0.0020 without wind farm B, and to -0.0057
[-0.0121, +0.0004] without wind farm C. Every upper end is at most +0.0092, below M, so the verdict
does not change, but the contrast is indistinguishable from zero at three farms.

**The solar interval is narrower than the sister experiments' intervals mostly because it has 30
seeds where they had 3.** The audit read the stored exports of experiments 742 and 743, because
neither holds predictions in `experiment_store`. At one-sided 95% with the seeds held fixed, the
width of PM30 - C30 is 0.0126, against 0.0365 for experiment 742's arm I - 666, 0.0495 for its arm
IX - 666 (3 seeds each), and 0.0222 for experiment 743's S - I10 (10 seeds). The ratios are 0.34,
0.25, and 0.56. The scorer's own interval, which also resamples seeds, is 0.0278 wide, 0.76 of
experiment 742's arm I width and 1.25 of experiment 743's blocks-only width. All 434,600 headline
rows of this experiment are covered by the stored exports, so the comparison uses these rows for
every contrast.

**The median forecast sits above the approximate mean forecast in solar and below it in wind, by
the same amount in every arm of one technology.** The mean is approximated by integrating the
11-quantile function with flat tails, so the sizes are approximate. The median minus the mean, in
points of capacity, is +0.862 for PM30, +0.823 for C30, +0.705 for PMw10, and +0.903 for IX30 over
all solar rows, each between +0.6 and +1.04 at every farm. For wind it is -4.961 for WS20 and
-5.004 for WC20, between -4.2 and -5.6 at the three farms. No arm's spread shifts its median
relative to the others (the largest solar difference between arms is 0.2, and the wind difference is
0.04).

**The training-row subset claim holds, and the night clamp changes no scored row.** The rebuilt
2026-02-01 training rows equal the stored fit histories: 1,326,615 for PM30 and 1,758,589 for C30,
PMw10, and IX30. PM30's rows are a strict subset of each other arm's, and the other arms have
431,974 more rows, which are window-rule half-hours with the sun not above the horizon at the
midpoint. None of the 434,600 scored rows is a night row, and none is dark under any arm's own
daylight flag. One C30 row and 76 PMw10 rows have a q50 of exactly 0 from the network itself.

**R_edge and Ef_K_edge do not change with the seed count.** For PM30 at q05 3-hourly, R_edge is
+0.521, +0.530, +0.515, and +0.540 and Ef_K_edge is +0.465, +0.461, +0.458, and +0.452 at k = 5, 10,
20, and 30 seeds. The spread across subsets narrows as k grows, but the mean has no trend, and the
values at k = 30 equal this page's. C30, WS20, and WC20 are equally flat. The 20-seed advice
therefore rests on CRPS only, and averaging seeds neither smooths nor sharpens the steps and
corners.

## Checks

**The checks list shows what the printed reports settle and what is not computed.** Every item
that gives a number comes from `score_solar_report.txt`, `score_wind_report.txt`, or
`audit_report.txt`.

- **Median minus mean forecast, per site.** Computed in the audit from the 11 quantiles: solar
  +0.71 to +0.90 over all rows and wind -4.96 and -5.00, with the same offset in every arm of one
  technology (the Audit section, item 6).
- **The error of the median beside every quantile-score contrast.** Solar: the MAE of the median
  for PM30 - C30 is -0.0546 with a 99% interval of [-0.1771, +0.0569], and the overall CRPS
  contrast is -0.0110, so both contrasts point to PM30 doing no worse. The MAE of the median for
  PM30 - IX30 is -0.0163 with [-0.1272, +0.0935], and for PM30 - PMw10 it is +0.0936 with [-0.0357,
  +0.2326]. Wind: the MAE of the median for WS20 - WC20 is -0.0075 with [-0.0498, +0.0259] against a
  CRPS contrast of -0.0007, so both point to WS20 doing no worse.
- **Which audit triggers fired.** The audit report is `audit_report.txt`, and the Audit section
  above triages every finding.

    - **Trigger 1** (a control fails) did not fire: the solar positive control fails every cell as
      pre-registered, and both placebo intervals include zero.
    - **Trigger 2** (a result contradicts its own prediction) fired for predictions (2), (5), (7),
      (10), and (16), which were not matched, and the audit ran.
    - **Trigger 3** (the CRPS and MAE contrasts point in different directions) did not fire,
      because the MAE and CRPS points have the same sign in every pair above.
    - **Trigger 4** (leaving one farm out flips a contrast) fired in wording for wind: dropping wind
      farm A or B changes the sign of the CRPS point, and every interval still includes zero and
      every upper end is at most +0.0092, below M. The solar point keeps its sign, and the three
      failing cells fail with every farm dropped.
    - **Trigger 5** (a nested arm beats the arm that contains it) does not apply: PMw10 differs from
      PM30 in its daylight rule and is not nested in it, and the PMw10 - C30 and PM30 - PMw10
      contrasts are pre-registered contrasts that decide nothing.
    - **Trigger 6** (an interval less than half as wide as a sister experiment's) fired in the
      blocks-only comparison, with ratios 0.34 and 0.25 against experiment 742's arms and 0.56
      against experiment 743's. The audit attributes the low ratios to 30 seeds against 3, and the
      scorer's own interval is 0.76 of experiment 742's arm I.
    - **Trigger 7** (a later design depends on this result's headline, and the result has not been
      replicated) is recorded: the production port of the wind PCHIP change depends on the wind
      headline, which no second experiment has replicated. That headline, a CRPS difference of
      -0.0007, changes sign when wind farm A or B is dropped.
- **Cube and export agree.** The scorer prints the cube's served CRPS beside the export's for each
  of the six arms, and the two agree to six decimals.
- **Run log.** `run_all.log` and `time_log.csv` hold the run: 400 solar fits (C30 taking 4,473 s,
  PM30 3,537 s, IX30 4,396 s, and PMw10 1,507 s), 480 wind fits (WC20 12,368 s and WS20 10,211 s),
  and phase S2's 1,468 s, every step exiting with 0. The GPU steps add up to 37,960 s, or 10.5
  GPU-process-hours, of the 12 GPU-process-hours that the plan set. The scorer ran for 9,474 s on
  solar and 4,551 s on wind, with the seed-count curves taking most of it.
- **Unlogged-event caveat.** Not applicable: the experiment scores no load-shift event.

## The pre-registered plan

**The sections below are the plan as it was written before any fit, with the decisions that the
maintainer and the reviews added before the first scored fit.** They are kept unchanged, and they
describe the experiment's design, so a reader who wants the reasoning behind a gate or a floor
finds it here.

## Decisions made before any fit

**The maintainer made four decisions on 2026-12-04, before any fit, and this plan is amended to
carry them out.** Every fit still waits for a fresh review of the fit and scoring code.

1. **Margin.** M = 0.03 points of capacity of overall daylight CRPS, absolute, for the solar
   contrast. With twenty seeds per arm, a solar forecast whose skill is truly unchanged comes out
   `supported` with probability 0.86 by the first power table, and 0.78 by the table re-projected
   after the script review; thirty seeds per deciding arm restore about 0.85, and decision 6 below
   adopts thirty.
2. **Visibility floor.** 0.1 points of capacity, accepted as proposed.
3. **Seed count.** Production serves twenty seeds for solar only if twenty clearly beat fewer. A
   seed-count curve, from the seeds each arm already has (thirty per solar deciding arm, twenty per
   wind arm), decides the recommendation by the rule in the front matter. The section on the
   seed-count curve below gives the method.
4. **Wind corners.** The corners of wind network S are not acceptable for the first release. A wind
   arm that interpolates each member's wind components smoothly through the stamps is added, and it
   faces the same margin M = 0.03.

**Eight more decisions were made on 2026-12-04, after the first Opus script review and before any
real fit; the second Opus review amended decision 5, decisions 8 and 9 followed the gate calibration
and the smoke tests, decision 10 followed the matched calibration, decision 11 followed the
permutation calibration, and decision 12 followed the edge-term calibration, whose numbers had all
been seen.** Arm IX's root-mean-square step R was already known when decision 5 was made.

- **Decision 5: Step gate, paired against arm IX (amended by decision 8).** The fast path exists to
  remove the edges where inputs are held flat, not to remove the corners of production's own
  shortwave interpolation, which is experiment 744's question. The second Opus review moved the gate
  onto the paired difference of the jumps on the same knots, delta H = H of PM30 minus H of arm IX,
  so that the features the two forecasts share cancel; the section on the step gate below gives the
  rule and its calibration. Whether PM30 also falls below 10% of C30's R plus the floor is reported
  and gates nothing. The wind arm's step check is the same gate against arm WC20, and its headline
  smoothness measures are 2K/L and the share of edge knots that bend beyond the controls' 95th
  percentile.
- **Decision 6: Seeds.** Thirty seeds for each solar deciding arm, so the solar arms are C30 and
  PM30 (seeds 100 to 129), and twenty for each wind arm; decision 8 later added arm IX30. Thirty
  wind seeds would need 720 wind fits at about 44 seconds each, 8.8 hours, which with the 2.8 hours
  of solar fits made 11.6 hours, over the stop line of 10 that held when wind's seed count was set,
  so wind keeps twenty seeds.
- **Decision 7: Seed-count rule.** Accepted as written in the front matter.
- **Decision 8: A thirty-seed reference for the solar gate.** The first calibration showed that
  stored arm IX's three seeds, not the gate, made the gate fail on seed noise. Arm IX30 refits
  experiment 742's arm IX recipe on its stored inputs with seeds 100 to 129, in this experiment's
  folder. The gate compares PM30 with IX30 on the same knots, and its seed term comes from matched
  mixes of the two arms' seeds, in the form decision 10 gives. PM30 against the stored three-seed
  file stays as a reported line. IX30 adds 120 fits, about 1.2 to 1.4 GPU-process-hours, and the
  stop line rises from 10 to 12.
- **Decision 9: A one-sided wind step check.** WS20's own R_edge may be at most WC20's own R_edge
  plus the floor, in every cell, beside the corner gate as written. The paired form was rejected
  because H counts the corners that WS20 removes as steps, which the wind smoke test showed; its
  mean signed delta H at each edge clock time is printed and gates nothing.
- **Decision 10: A permutation seed term at the 99th percentile.** A seed term from one matched
  split is one draw of the seed noise, so the matched calibration's null pairs failed in 7 of 12
  cells. The seed term is now the 99th percentile of R_delta over 200 random matched splits of the
  sixty seeds, each mix holding fifteen PM30 seeds and fifteen IX30 seeds, with the splits drawn by
  numpy's `default_rng(745)`. The floor stays the largest of 0.1, the block half-width, and the seed
  term. The decision named the 95th percentile, with the 99th if the six cells together falsely
  failed a null pair far more often than 5 to 10% of the time; the permutation calibration found
  about 20% at the 95th, so the term is the 99th.
- **Decision 11: An edge seed term for the edge-mean test.** The third Opus review found that the
  edge-mean test used the floor built for R_delta, though the largest absolute mean signed delta H
  at one edge has its own seed noise. Over the same 200 matched splits, the gate now also takes the
  99th percentile of the largest absolute mean signed delta H at one edge clock time. The edge floor
  is the largest of 0.1, the largest half-width of the edge means' 95% block intervals, and that
  edge seed term, and a cell fails when R_delta exceeds the R floor or the largest edge mean exceeds
  the edge floor. The decision was made with one seed-noise outlier already seen: in arm I's q95
  cell in the 6-hourly regime, the split of seeds 0 to 4 against 5 to 9 has a mean signed delta H
  of 0.85 points of capacity at 06:00 UTC, and its R_delta ranks 122nd of the 126 splits.
- **Decision 12: One joint threshold for both seed terms in all six cells.** Decision 11's two
  tests per cell, each at its own 99th percentile, falsely failed a five-seed null pair in 11% to
  16% of held-out splits, and the decision was made with those rates seen. In each of the 200
  matched splits, each cell's R_delta and largest absolute edge mean are divided by their median
  over the splits, and the split's score is the largest of the twelve ratios. T is the 95th
  percentile of the scores, and each seed term is T times its median, so a pair of seed groups with
  no true difference fails at least one cell in about 5% of splits by construction. The floors keep
  their 0.1 minimum and their block half-widths. The 97.5th percentile would replace the 95th if
  the calibrated family-wise false-fail rate had exceeded about 10%; it did not.
- **Decision 12b: A fallback scale where a cell's median is not above zero.** Made on 2026-12-04
  before any fit is scored, after the two-seed scorer smoke test had shown a median R_delta of
  -0.055 in the q50 cell of the 6-hourly regime. R_delta is signed, so a cell with little seed noise
  can have a median at or below zero, which would make its ratios meaningless. When a cell's median
  of a criterion over the splits is at most zero, the scale is the median of the absolute values of
  that criterion, and when that is at most 1e-6 the scale is the 0.1 visibility floor. The code
  never raises for a non-positive scale, and the scorer and the calibration print every cell and
  criterion that used a fallback. A self-test (`e00745_gate.py --calibrate --self-test`) checks the
  rule.
  The calibration on the stored five-seed nulls of arms S and I, rerun with the rule, used no
  fallback scale and gave the same multipliers and false-fail rates as before.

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

**Twenty seeds per wind arm give a chance of `supported` of about 0.80, or about 0.76 with the
placebo rule, by a rough sizing.** No stored wind contrast exists, so `e00745_wind_power.py`
measured the seed noise of each recipe's three-seed export from experiment 666's three stored seeds
(all 27 ordered draws). It scaled the wind figure at ten seeds by the ratio between experiment 743's
measured solar standard error at ten seeds, 0.0155 points projected from the joint resamples, and
the same three-seed estimate for solar, 0.0061 points. The ratio, 2.55, carries the block part and
the effect of pairing. At other seed counts the wind standard error follows the solar power table's
projected ratios, SE(n) / SE(10), because the block part of the error does not shrink with more
seeds. The seed standard deviation of the three-seed export's CRPS is 0.0076 points for wind and
0.0078 for solar. Three seeds give that variance only two degrees of freedom, so the table is a
sizing, not a measurement (`wind_power_report.txt`). The last column multiplies by 0.95, the chance
that the placebo interval includes zero when the two halves truly match.

| Seeds per wind arm | Standard error | One-sided 95% half-width | P(supported), true change 0 | P(supported), true change +0.01 | P(supported), true change 0, with the placebo rule |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.0150 | 0.0247 | 0.64 | 0.38 | 0.61 |
| 20 | 0.0120 | 0.0197 | 0.80 | 0.51 | 0.76 |
| 25 | 0.0113 | 0.0186 | 0.84 | 0.55 | 0.80 |
| 30 | 0.0108 | 0.0178 | 0.87 | 0.58 | 0.83 |

**Wind keeps twenty seeds per arm, below the 0.8 the plan aims for once the placebo rule is
counted.** Thirty seeds would raise P(supported) to about 0.87 (0.83 with the placebo rule), but 720
wind fits at about 44 seconds each take 8.8 GPU-process-hours, and with the 2.8 hours of solar fits
the plan would need 11.6, over the stop line of 10.

**The wind gate tests corners, and also checks that the smooth arm adds no steps.** WS20's corner
excess Ef_K at the stamps may keep at most 25% of WC20's plus the floor, at q05, q50, and q95 in
each regime, and so may its largest corner at one stamp. A limit of 25%, looser than solar's paired
gate, allows for the slope changes that real weather puts at some stamps. The corner floor is in K
units, points of capacity of change of slope over the knot's stencil: the largest of 0.1, the
half-width of WS20's 95% interval of Ef_K_edge from 14-day blocks of origins, and the difference in
Ef_K_edge between WC20's two ten-seed halves. The step check is one-sided: in every cell, WS20's own
R_edge may be at most WC20's own R_edge plus a floor, the largest of 0.1, the half-width of WS20's
own R_edge's 95% block interval, and R_delta between WS20's two ten-seed halves. K also responds to
steps, so the step check guards against a smooth arm that trades corners for steps.

**The paired form of the step check was rejected for wind, because H counts every corner that WS20
removes as a step.** H responds to a corner at half the corner's size, so where WC20 bends at a
stamp and WS20 does not, delta H is about half of WC20's corner, whichever arm has the step. In the
one-epoch wind smoke test on November 2025, WS20 passed the corner gate in five of six cells and
failed the paired check in five, with R_delta of 0.21 to 0.79 points of capacity, while WS20's own
R_edge was below WC20's in every cell. The scorer prints the paired form with the mean signed delta
H at each edge clock time, and the paired form gates nothing.

**The one-sided check lets a wind step of about 0.3 to 3 points of capacity through before it fails,
because R adds an injected step in quadrature to the steps already there.** On the rough proxy pair,
experiment 666's wind seed 0 against the mean of its seeds 1 and 2, the check passes in all six
cells, and an injected step or bump makes a cell fail from 0.3 to 0.75 points at q05, 0.5 to 1.5 at
q50, and 0.3 to 3 at q95 (`gate_calibration_matched_report.txt`). A one-sided form of the root mean
square cannot see a step much smaller than the steps WC20 already has at the stamps, which are 0.06
to 0.81 points on the proxy. The corner gate and the printed mean signed delta H carry the rest of
the evidence.

**The headline smoothness measures for wind are 2K/L and the share of edge knots that bend beyond
the controls.** 2K/L is twice the largest corner at one stamp over the mean half-hourly change at
the edges; it is 2.47 for experiment 666's wind file in the 3-hourly regime. The share counts the
edge knots whose K exceeds the 95th percentile of the wind forecast's own control knots; it is 33.8%
(3-hourly) and 65.0% (6-hourly) for experiment 666's file, against about 5% for observed power.

## The seed-count curve

**Each arm's seeds give the curve of skill against seed count with no new fits.** The point for each
k (1, 3, 5, 10, 20, and for solar 30) is the mean CRPS of the served k-seed forecast over 20 random
subsets of k of the arm's real seeds, drawn without replacement; the arm's full set gives the last
point. The intervals come from 500 draws. Each draw resamples the seeds and the 14-day blocks of
origins with replacement and takes 20 subsets of k positions without replacement within the drawn
seeds, and the 2.5th and 97.5th percentiles of the gain from each size to the next, centred on the
point's gain, give a two-sided 95% interval. The draws give the intervals only, never the points.
Eight worker processes on cores 0 to 7 run the draws. One draw of experiment 743's ten-seed arm S,
for k = 1, 3, 5, and 10, took 18.2 seconds on the workstation (`e00745_score.py --time-curve`), so
500 draws of a thirty-seed arm on eight workers take about 31 minutes, and the four arms about 2
hours. Each worker holds its own copy of the arm's per-seed quantiles, about 1.3 GB for a
thirty-seed arm. The page reports the curve for C30, PM30, WC20, and WS20, with the root-mean-square
step R_edge and the corner excess Ef_K_edge of each k-seed forecast, because averaging fewer seeds
may leave a forecast rougher.

**The recommendation applies to the arm that would ship, by a rule fixed now.** Twenty seeds are
recommended only if the gain from 5 to 20 seeds has an interval wholly on the side of twenty.
Otherwise the recommendation is the smallest k in 1, 3, 5, and 10 whose gain from k to the next
size up has an interval that includes zero: adding seeds beyond that k is not shown to help.

## Example plots

**The example days are chosen by a rule written before any fit, from observed power and the ENS
forecast only.** `e00745_example_days.py` applies the rule and writes the chosen farm-days to a
private file. A wind farm-day is eligible when every half-hour is observed and none lies in
experiment 210's idle mask. Seasons are December to February, March to May, June to August, and
September to November. Ties go to the earliest day, and a farm-day already chosen is skipped in
favour of the next candidate.

**Two amendments to the rule were made on 2026-12-04, before any fit and before the rule was run.**

- **Eligible dates.** Eligible days run from 2025-11-02, the first day with a day-ahead forecast
  from the 12:00 UTC origin of the day before, to 2026-06-30, because no valid time from 2026-07-01
  may be looked at before a finalist is scored. June stands for summer and November for autumn.
- **Solar eligibility.** The ground truth of the solar farms leaves most night half-hours empty from
  April onwards, so a solar farm-day is eligible when every half-hour with the sun up at its
  midpoint is observed. Without the amendment, no solar day from April to October would be
  eligible. Clear-sky energy uses the Haurwitz clear-sky shortwave, as pvlib defines it, at each
  half-hour's midpoint.

- **Solar, 12 days.** For each season, one clear day (the highest daily clear-sky index, which is
  observed energy over pvlib's clear-sky energy at the farm), one cloudy day (the lowest clear-sky
  index of at least 0.05, to leave out outages), and one broken-cloud day (the largest mean absolute
  half-hourly change in daylight, among days with a clear-sky index from 0.3 to 0.7).
- **Wind, 8 days.** One ramp up and one ramp down (the largest rise and fall of the 6-hour rolling
  mean of observed power within a day); one frontal passage (the largest 6-hour change in the
  ensemble-mean 100 m wind direction at leads of 24 to 48 hours, with an ensemble-mean 100 m speed
  of at least 6 m/s); one calm spell (the lowest daily mean of observed power); and, for each
  season, the day whose daily mean of observed power is closest to that season's median.

**The rule has run, before any fit, and chose these farm-days** (`example_days_report.txt`; the
private file `example_days.parquet` has SHA-256
`2e31d8e393ca0c29e74dedea3032094916d94534735b53258d2baf239a2c2bc7`). Solar farms carry experiment
742's private letters A to F, and wind farms letters A to C drawn once with the operating system's
random source and kept in the private `wind_labels.json`.

| Technology | Criterion | Season | Farm | Month |
|---|---|---|---|---|
| Solar | Clear | Winter | D | January 2026 |
| Solar | Cloudy | Winter | E | January 2026 |
| Solar | Broken cloud | Winter | C | February 2026 |
| Solar | Clear | Spring | F | March 2026 |
| Solar | Cloudy | Spring | C | March 2026 |
| Solar | Broken cloud | Spring | B | May 2026 |
| Solar | Clear | Summer | B | June 2026 |
| Solar | Cloudy | Summer | B | June 2026 |
| Solar | Broken cloud | Summer | D | June 2026 |
| Solar | Clear | Autumn | C | November 2025 |
| Solar | Cloudy | Autumn | E | November 2025 |
| Solar | Broken cloud | Autumn | F | November 2025 |
| Wind | Ramp up | Spring | B | April 2026 |
| Wind | Ramp down | Spring | A | April 2026 |
| Wind | Frontal passage | Spring | A | May 2026 |
| Wind | Calm | Spring | A | March 2026 |
| Wind | Typical | Winter | B | February 2026 |
| Wind | Typical | Spring | B | April 2026 |
| Wind | Typical | Summer | B | June 2026 |
| Wind | Typical | Autumn | B | November 2025 |

**Every example shows each arm's forecast and observed power at half-hourly resolution.**

- **Example days.** For each example day, the day-ahead forecast (the 12:00 UTC origin of the day
  before) of every arm: q50 as a line, the q10 to q90 band as a shade, and observed power as a black
  line. Solar shows arms C30, PM30, and PMw10, with experiment 666's stored file; wind shows arms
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
window, and the categorical precipitation type is carried forward. Each of the 51 ensemble members
is interpolated on its own before any mean or standard deviation is taken. The classes are (a)
production's methods throughout, (b) partly held flat, and (c) wholly held flat.

| Forecast | Ships | Class | How its weather is built | Evidence |
|---|---|---|---|---|
| Primary substation neural net v1 (16 Primaries) | Production PR 1707 (serve the v1 forecast), open | (a) | Member mean and standard deviation of 7 variables from `e00048_build_frames._half_hourly_rows`, which calls production's upsampler with the Primaries' coordinates; the bundle's `manifest.json` pins `ml_core` at `2c1bb51fe` | Rebuilt bit for bit at today's pin (below) |
| BSP and GSP lag networks (2 BSPs, 2 GSPs) | Before mid-December | (a) | The same functions, for the four nodes (`e00415_prep.py`, `e00633_nodes.py`) | Rebuilt bit for bit at today's pin (below) |
| Wind network S (3 wind farms) | Before mid-December | (a) | Member rows from production's `TabularFeatureEngineer`, which calls the upsampler; reads only wind speed, wind direction, and temperature, which the upsampler interpolates linearly | Summaries rebuilt bit for bit at today's pin (phase W0, below) |
| Solar network PLP (6 solar farms) | Before mid-December | (b) | Experiment 666's own spreading: the clear-sky index flat inside each window, and longwave, precipitation, humidity, and surface pressure held at the window's stamp value; temperature and wind speed linear; the daylight rule set by the window's mean sun height | Final-models page and experiment 742 |

**The weather tables of the Primary, BSP, and GSP forecasts equal a rebuild with today's `ml_core`
to the last bit.** `e00745_input_identity.py` rebuilt three ENS runs (the Primary summaries of the
runs of 2024-06-03 and 2025-12-01, written on 2026-10-30; the Primary summaries of the run of
2026-08-03, written on 2026-11-06; and the node summaries of all three runs, written on 2026-11-07)
at the 16 Primaries and the 4 nodes, with the `ml_core` that `pyproject.toml` pins today
(`f9dcd2277`). The check reads the archive through its Delta log, compares values so that two NaNs
count as equal, and fails if any stored value lacks a rebuilt partner. Every one of the 157,248
value pairs per Primary run and 39,312 per node run was identical, and no key was missing on either
side (`input_identity_report.txt`). The final-models page's open question on how the 3-hourly steps
of the Primary forecast become half-hourly columns is therefore answered: by production's upsampler.

**The pins and the build dates rule out a different upsampler in the stored frames.** Between the
bundle's pin (`2c1bb51fe`) and today's (`f9dcd2277`), `_nwp.py` changed only by adding
`_RESAMPLE_KEY_COLUMNS` and the check that refuses unrecognised columns (commit `84609f50d`), and by
docstrings; neither change moves a number. The radiation resampler merged into production on
2026-10-13 (production PR 1166), and the stored Primary and node summaries were written on
2026-10-30, 2026-11-06, and 2026-11-07, after the merge. The rebuild agreeing to the last bit
confirms the reading.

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

**On these stored files, no clock-time statistic resolves a solar step much below half a point of
capacity, and experiment 666's solar forecast steps far above that, by about 6.5 points in root mean
square at the edges.** A knot is a clock time at which the interpolation's pieces meet. A knot lies
between the half-hour ending at the knot and the half-hour ending 30 minutes later.
`e00745_kinks.py` measures every statistic below at every knot of every forecast trajectory, and the
same on observed power at the same series and valid times.

- **Jump H, the statistic of the step gate.** A straight line is fitted to the three half-hours
  before the knot and another to the three after, and H is the right line's value at the knot minus
  the left line's. A step of height h gives H = h, and a straight line or any parabola gives H = 0.
- **Root-mean-square step R.** At each clock time, R is the signed square root of the mean of H²
  there minus its mean at the control clock times. A step of height h at every edge adds h² to the
  mean square, so R grows in proportion to the step.
- **Step statistic S**, kept as a secondary diagnostic. S compares a line through the two half-hours
  before the knot with a line through the two after, and counts a step only where the two lines miss
  in opposite directions. S hides small steps on real trajectories: on a parabola with noise of
  standard deviation 0.3, a step of 0.5 points raises S by only 0.12, where H recovers 0.497.
- **Corner excess K** is the mean absolute second difference of the two half-hours either side of
  the knot, minus the same one half-hour further out. An isolated change of slope c gives K = c/2,
  but a step of height h gives K = h, so K mixes steps and corners.
- **Classes of knot.** Edges are the clock times that are multiples of the step (3 or 6 hours),
  midpoints are halfway between, and the controls are every other knot except the knot 30 minutes
  before each edge and each midpoint. The means over a class are unweighted over its clock times, so
  a solar control near dawn with few knots counts as much as one at noon.
- **Units, rows, and regimes.** Values are in points of capacity (percent of
  `series_capacity.parquet`), on valid times before 2026-07-01. A knot is kept only where all six
  half-hours around it are present in both the forecast and observed power. The lead regime is
  3-hourly when the stencil lies at or before 144 hours after the 00Z run and 6-hourly when it lies
  at or after; the 18,788 Primary knots per output that straddle 144 hours are left out. A solar
  knot is kept only when the sun is up 90 minutes before and 90 minutes after it, which leaves
  306,683 of 679,099 knots.
- **Intervals.** 95% percentile intervals from 2,000 draws of 14-day blocks of origins, with one
  random generator per source.

**H cannot tell a step from a corner at the half-hour next to the knot, and no statistic on
half-hourly samples can.** On half-hourly samples, a step is exactly a pair of opposite changes of
slope at the half-hours ending at the knot and 30 minutes after it. A change of slope c at the
half-hour ending at the knot gives H = c/2, the same as J. Production's linear interpolation puts
its changes of slope exactly there, because each stamp is the end label of a half-hour. R therefore
counts the corners of production's interpolation at half their size.

**The self-tests and a reproduction check the code before any file is read.** The noise-free checks
give H = S = J = K = 1 for a unit step, H = 0.5 and S = 0 for a change of slope of 1 at the knot,
and H = S = K = 0 for a straight line and a parabola. An end-to-end run of the bootstrap on a
periodic staircase recovers R = 0.389 [0.372, 0.408] for a step of 0.4 at every edge. The analytic
value is 0.382, because in the 3-hourly regime the stencil of every control knot reaches an edge,
and a step h at every edge puts 13h²/144 into the control mean. The script also recomputes
experiment 742's window-edge excess of q50 on experiment 742's own rows, 3.4890 and 0.2285 against
the 3.489 and 0.229 published, and asserts the match.

**Known steps added to the stored forecasts show which statistics can be trusted.** The calibration
adds a step of 0.1, 0.3, 0.5, or 1.0 points to the q50 trajectories of experiment 666's solar file
and of arm IX: up at the 09:30 UTC knot and down at 14:00 UTC, both control clock times.

- **The mean signed H moves by exactly the step at both knots**, because H is linear in the
  forecast.
- **R and the mean |H| do not.** The mean square already carries the diurnal shape of the solar
  forecast, so the square root of its change was 0.19 for an added 0.1 at 09:30 in experiment 666's
  file and 0.00 at 14:00, where the added step opposes the existing jump. The mean |H| moved by
  -0.01 to 0.02 for a step of 0.1 and by 0.16 to 0.49 for a step of 1.0.
- **S moved by 0.01 to 0.03 for a step of 0.1** and by 0.27 to 0.41 for a step of 1.0.
- **The clock-time profile of a solar forecast varies by more than any small step.** Experiment
  666's mean signed H runs from +1.7 points at 06:00 UTC to -3.6 at 15:00 UTC, and arm IX's from
  +1.5 to -1.4, mostly from the diurnal shape that observed power shares.

**The calibration tables give the change in the mean signed H and the mean |H| at the two knots
that carry the added step, at q50, from `kinks/calibration.csv`.** The signed change equals the
added step to the last digit in every row, so only the up-step at 09:30 UTC is shown for it.

| File | Regime | Added step | Signed H change, 09:30 up | &#124;H&#124; change, 09:30 up | &#124;H&#124; change, 14:00 down |
|---|---|---:|---:|---:|---:|
| Experiment 666 | 3-hourly | 0.1 | +0.10 | +0.009 | -0.004 |
| Experiment 666 | 3-hourly | 0.3 | +0.30 | +0.050 | +0.008 |
| Experiment 666 | 3-hourly | 0.5 | +0.50 | +0.128 | +0.037 |
| Experiment 666 | 3-hourly | 1.0 | +1.00 | +0.448 | +0.157 |
| Experiment 666 | 6-hourly | 0.1 | +0.10 | -0.003 | +0.009 |
| Experiment 666 | 6-hourly | 0.3 | +0.30 | +0.025 | +0.045 |
| Experiment 666 | 6-hourly | 0.5 | +0.50 | +0.092 | +0.114 |
| Experiment 666 | 6-hourly | 1.0 | +1.00 | +0.397 | +0.423 |
| Arm IX | 3-hourly | 0.1 | +0.10 | +0.020 | +0.013 |
| Arm IX | 3-hourly | 0.3 | +0.30 | +0.082 | +0.058 |
| Arm IX | 3-hourly | 0.5 | +0.50 | +0.171 | +0.122 |
| Arm IX | 3-hourly | 1.0 | +1.00 | +0.488 | +0.367 |
| Arm IX | 6-hourly | 0.1 | +0.10 | -0.007 | +0.006 |
| Arm IX | 6-hourly | 0.3 | +0.30 | -0.002 | +0.040 |
| Arm IX | 6-hourly | 0.5 | +0.50 | +0.035 | +0.108 |
| Arm IX | 6-hourly | 1.0 | +1.00 | +0.267 | +0.411 |

**The stored files' root-mean-square edge steps, from `kinks_report.txt`, are below.** R is the
gate's statistic; S and K are diagnostics. All values are for q50 in the 3-hourly regime, in points
of capacity.

| Forecast (q50, 3-hourly) | R at the edges [95% interval] | Largest R at one edge | S at the edges [95% interval] | K at the edges |
|---|---:|---:|---:|---:|
| Primary substation neural net v1 (3-seed mean) | 0.23 [-0.82, 0.93] | 1.92 at 06:00 | -0.006 [-0.053, 0.038] | 0.21 |
| BSP lag network | 0.78 [0.50, 1.00] | 1.76 at 12:00 | 0.060 [0.016, 0.106] | 0.29 |
| GSP lag network | 0.70 [-0.74, 1.29] | 1.76 at 21:00 | 0.124 [0.096, 0.154] | 0.72 |
| Wind network S | 0.48 [0.44, 0.53] | 1.08 at 15:00 | 0.112 [0.100, 0.124] | 0.91 |
| Solar network PLP, experiment 666 | 6.48 [5.46, 7.43] | 8.85 at 12:00 | 2.801 [2.257, 3.367] | 4.15 |
| Solar network PLP, experiment 742 arm IX | 1.10 [0.72, 1.31] | 1.43 at 15:00 | 0.163 [0.101, 0.229] | 0.54 |

- **Steps.** Experiment 666's solar file steps at every edge: R of 6.48 points and S of 2.80 in the
  3-hourly regime, with the largest steps at 12:00 UTC (R 8.85, S 4.54). In the 6-hourly regime the
  values are R 4.05 and S 1.63. Arm IX is at R 1.10 and S 0.16 in the 3-hourly regime, and R 0.96
  and S 0.08 in the 6-hourly regime.
- **The other files' R mixes corners, the demand features, and noise.** The demand forecasts' R
  intervals run below zero in several cells, and their largest R at one edge, 1.8 to 1.9 points,
  falls at 06:00 or 12:00 UTC, where observed power's R is larger (4.1 at the Primaries, 7.6 at the
  BSPs at 12:00).
- **The demand forecasts' largest features are not at window edges.** The report lists every clock
  time whose mean-square excess has an interval above zero and whose R reaches 0.1 points, over all
  48 knots in both regimes. The attributions below hold under R as they did under S.
- **00:30 UTC is real demand.** The Primary forecast's R there is 4.09 [3.08, 5.00], against
  observed power's 4.45, probably when night-rate heating switches on. In winter, the forecast's S
  is 2.12 against observed power's 4.28.
- **09:00 UTC is the age of the newest power lag.** The neural networks run at a native 09:00 UTC
  origin, and Primary substation neural net v1's newest lag is the 09:00 reading of the day before
  the origin day. The Primary forecast's R at 09:00 is 1.52, against observed power's 4.14.
- **05:30 UTC at the GSPs is the lag cap.** The BSP and GSP networks read lags up to a 3.5-hour cap
  before the 09:00 origin, so the newest power is the 05:30 reading of the origin day. The GSP
  forecast's R at 05:30 is 5.27 [3.39, 7.03], against observed power's -5.71: an artefact of the lag
  cap, not of the weather.
- **22:30 and 23:30 UTC are probably the change of calendar date.** Primary substation neural net v1
  reads a one-hot day of week, three Christmas columns, and three bank-holiday columns, which switch
  at the local date. Taking the date from the end label of each half-hour puts the switch at the
  22:30 UTC knot in summer and 23:30 UTC in winter. The two previous-day CAMS irradiance columns of
  experiment 741's v1 bundle are zero, and the measured file (experiment 677's
  `backtests/step5w_with_injected_sp1.parquet`) reads them. Each CAMS value is constant over a day,
  so zeroing the columns can change a step only at the day boundary, never at a window edge.
- **Wind network S's signed H is negative at every stamp**, -0.26 to -0.63 points at q50, while its
  midpoints sit within 0.05 of zero. A consistent signed H at the stamps alone is the signature of
  corners in production's linear interpolation, through H = c/2.

**Every forecast built with production's methods bends at the stamps, and wind network S bends
most.** K mixes steps and corners, so a ratio 2K/L, twice the largest K at one edge over the mean
absolute half-hourly change at the edges, equals the change of slope over the local slope only where
the knot has no step. For the forecasts without window steps, the ratio is 0.44 at the Primaries,
0.43 at the BSPs, 0.78 at the GSPs, 0.34 for arm IX, and 2.47 for wind network S (2.45 in the
6-hourly regime). At wind network S, 33.8% of edge knots (3-hourly) and 65.0% (6-hourly) bend more
sharply than the 95th percentile of its own control knots, against about 5% for observed power; at
the Primaries the share is 6.8%. The private example charts in `kinks/example_plots/` show the wind
corners at the stamps and the Primary dip at 09:00 UTC.

**The calibrated copies jump where experiment 683's lead bands change, and pairing each calibrated
copy with its uncalibrated file on the same knots shows the jump cleanly.** The walk-forward band
scale multiplies each quantile's distance from q50 by one factor per lead band (days 0 to 1, 1 to 3,
3 to 7, and 7 to 14), so q05 and q95 jump at leads of 24, 72, and 168 hours from the 12:00 UTC
origin; q50 is unchanged. The table gives the root-mean-square change in H, calibrated minus
uncalibrated on the same knots, at each boundary and at the same clock time on the other days.

| Calibrated copy, band | At 23.5 h | At 71.5 h | At 167.5 h | Same clock time, other days |
|---|---:|---:|---:|---:|
| GSPs, q95 | 2.11 | 4.27 | 2.86 | 0.11 |
| GSPs, q05 | 2.12 | 4.42 | 2.79 | 0.16 |
| BSPs, q95 | 0.66 | 1.84 | 1.39 | 0.08 |
| Prevailing Primaries, q95 | 1.41 | 1.98 | 3.40 | 0.13 |
| Solar, q05 | 0.78 | 2.00 | 1.15 | 0.08 |
| Solar, q95 | 0.64 | 1.63 | 1.19 | 0.09 |

**Production applies no band calibration to any forecast today, so the jumps are a risk for a port,
not a fault in production.** A read-only search of `nged-substation-forecast` at `343285dc3` found
no calibration or band-scaling code outside a docstring in `contracts/ml_schemas.py`. The one
forecasting package for these forecasts, `substation_demand_forecaster`, serves Primary substation
neural net v1, which the backtest leaves uncalibrated. The final-models page says the same. A port
of experiment 683's per-band scale would bring these jumps into the served forecast.

**The gate statistic and its floor were changed after arm IX's numbers were seen.** The earlier
draft of this plan gated on S with a floor of 0.1 points, chosen after the S and J values of arm IX
had been printed. Under that rule arm IX passed every cell. The review found that S hides steps
below about a point on real trajectories, so the gate now uses R. R and the visibility floor are
fixed in the decision rule before arm PM30 runs. Arm IX's numbers under R were already known when
the gate was moved, on 2026-12-04, to the paired form against arm IX, which decision 8 then put
against arm IX30, the thirty-seed refit of arm IX's recipe that the decision rule now states.

**Under the reviewer's form of the R gate, arm IX fails three of the six cells.** That form allows
at most 10% of experiment 666's R plus the floor. Arm IX passes q05 in the 3-hourly regime and q95
in both regimes. It fails q05 in the 6-hourly regime (0.64 against a limit of 0.35), and q50 in both
regimes (1.10 against 0.94 in the 3-hourly regime, and 0.96 against 0.95 in the 6-hourly regime).
Its corners count in R at half their size, through H = c/2, and the solar diurnal shape makes its
floor 0.3 points or more. That form is therefore reported for PM30 and gates nothing; the section on
the step gate below gives the paired gate that decides.

## The plan for the solar forecast

**The fast path rebuilds every solar input with production's upsampler and sets the daylight rule at
each half-hour's own sun position.** Arm IX is not "production's methods", although its shortwave
is. Arm IX interpolates longwave and precipitation linearly through the window midpoints, where
production fits PCHIP through the midpoints for longwave and places precipitation at the window's
end. Arm IX also evaluates temperature and wind at the half-hour's midpoint, where production
evaluates every instantaneous variable at the half-hour's end label. Porting arm IX would mean
writing research-only interpolation code into production. The recipe of arm PM needs no new
interpolation code in production, because its inputs are the upsampler's own output.

- **Arm PM30 (headline).** For each run, the 51 members at the farm's H3 cell pass through
  `_upsample_nwp_to_half_hourly` with the farm's coordinates. Shortwave, temperature, 10 m wind
  speed (from the interpolated wind components), the physics-lite power, and the Faiman cell
  temperature are computed per member and summarised as mean and standard deviation. Relative
  humidity comes from the ensemble-mean temperature and dew point with the Magnus formula, as in
  experiment 666, so that only the interpolation changes. Longwave, precipitation, and surface
  pressure are ensemble means of the upsampler's output. A half-hour is a daylight half-hour, for
  training and for the gate inside the neural network, when the cosine of the solar zenith at its
  midpoint is positive. Thirty seeds, 100 to 129.
- **Arm PMw10 (secondary).** Arm PM's inputs with experiment 666's daylight rule (the window's mean
  cosine), seeds 100 to 109. PMw10 against PM30 shows how much of any change comes from the daylight
  rule rather than from the interpolation.
- **Arm C30.** Experiment 666's recipe, rebuilt from today's ENS store with experiment 666's code,
  seeds 100 to 129. Its two halves, seeds 100 to 114 and 115 to 129, form the placebo, which checks
  that the interval method holds the retraining noise. Arms PM30 and C30 share seed numbers, and the
  bootstrap draws the same seed indices in both, which is the design the margin's power analysis
  assumed.
- **Unchanged in every arm.** Experiment 666's network PLP (two layers of 64 units, a 3-component
  Gaussian mixture centred on the mean physics-lite power), its 4 quarterly refits, its 61-day
  early-stopping window and 20 epochs, its optimiser, and its night clamp at each half-hour's own
  sun position. Every arm computes the capacity divisor from today's cleaned power, so all three
  arms share it; the plan prints it beside experiment 666's stored divisor.

**The first step feeds production-method inputs through stored networks, which shows the change in
the steps with no retraining noise.** Phase S2 runs the arm PM and arm PMw inputs through experiment
743's ten stored arm I networks (shortwave already from production's upsampler) and experiment 742's
three stored arm IX networks, without refitting, as experiment 743's audit did. It reports H, R, S,
J, and K at q05, q50, and q95 by clock time, and the daylight CRPS. Phase S2 also runs the
attribution that the decision rule fixes: the arm PM inputs with shortwave alone replaced by
experiment 743's mean-preserving spline (`e00743_solar_inputs.py`), through the same networks. A
step that falls below the gate's limit when only shortwave changes comes from production's shortwave
rescale, which experiment 743 found leaves a bend in the clear-sky index at every window edge. The
numbers of phase S2 decide nothing else. If arm PM's inputs through the stored networks leave a step
that the attribution does not explain, the session stops and finds the input that steps, with
experiment 742's input edge table, before any fit.

### Skill, and what "no skill loss" means here

**"No skill loss" needs a margin, because no experiment can show a change of exactly zero; the
maintainer chose M = 0.03 points of capacity from the three options below.** A refit of experiment
666's recipe with new seeds already moves the served forecast's daylight CRPS. The margin is
absolute, in points of capacity of overall daylight CRPS, and is written into the decision rule
before any fit. Only the deciding contrast, PM30 minus C30 in overall daylight CRPS, sets the
verdict, so it is tested alone and one-sided at 95%.

**Experiment 743's stored arms give the expected interval: a one-sided 95% half-width of 0.026
points of capacity with ten seeds per arm and 0.020 with twenty.** `e00745_power.py` fitted nothing.
It read experiment 743's ten seeds of arm I (production's shortwave, other inputs held flat) and of
arm S (a spline of the clear-sky index), recomputed the served ten-seed forecasts on the 502,266
headline daylight rows, and bootstrapped S10 minus I10 as the plan's scorer will (400 seed draws
with the same indices in both arms, paired with 40,000 draws of the 18 blocks of 14 days). The
recomputed change is +0.0034 points of capacity, equal to the stored exports' to 1e-9, which the
script asserts, and the bootstrap mean is +0.0037. The joint resamples have a standard deviation of
0.0149 points; the block part alone has 0.0058 and the seed part 0.0132.

**The table projects the joint resamples, not the sum of the two parts.** For n seeds per arm, the
projected variance is the joint variance with its raw seed part replaced by the seed part scaled to
n: V(n) = V_joint - V_seed + V_seed x (10/9) x (10/n). The factor 10/9, n/(n-1) for ten seeds,
corrects the seed part for drawing with replacement, and the scorer applies the same correction by
inflating each resample's seed deviation by sqrt(n/(n-1)), sqrt(30/29) for solar and sqrt(20/19) for
wind. Adding the two parts, as the first draft of this plan did, gave 0.0110 at twenty seeds, below
the 0.0124 projected (`power_report.txt`). Drawing the two arms' seeds independently widens each
half-width by about 0.001 points.

| Seeds per arm | Standard error | One-sided 95% half-width | Two-sided 95% half-width | P(supported) at M = 0.03, true change 0 | Same, true change +0.01 |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.0155 | 0.0255 | 0.0304 | 0.61 | 0.36 |
| 20 | 0.0124 | 0.0204 | 0.0243 | 0.78 | 0.49 |
| 25 | 0.0117 | 0.0192 | 0.0229 | 0.82 | 0.53 |
| 30 | 0.0112 | 0.0184 | 0.0219 | 0.85 | 0.56 |

**At M = 0.03, twenty seeds per deciding arm give P(supported) of 0.78 when the skill is truly
unchanged, below the 0.8 the plan aimed for, and thirty seeds restore 0.85.** The probabilities
assume a normal sampling distribution with the standard errors above, and they hold only as far as
arm PM's retraining noise matches experiment 743's arms, which changed shortwave alone. Rules (a)
and (b) of the verdict only lower P(supported) further, because a gate failure or a placebo interval
that excludes zero turns a `supported` into another verdict. The placebo's two-sided 95% interval
includes zero with probability 0.95 when the halves truly match, so with the placebo rule folded in
P(supported) at thirty seeds is about 0.85 x 0.95 = 0.81, before any chance of a gate failure.
Thirty seeds for arms C and PM, with PMw at ten, make 280 solar fits, about 2.8 GPU-process-hours
against 2.0 for twenty; the plan uses thirty, decided on 2026-12-04 before any fit. The ten-seed
estimate of the seed part is itself uncertain: with ten seeds per arm, its standard error is about a
quarter of its value, so the true P(supported) at twenty seeds could lie anywhere from about 0.7 to
0.85. For scale, the overall daylight CRPS is about 2.7 points of capacity, and experiment 743's
guard against a loss was 0.02 points.

**After the fits, the page reports how well the power table held.** For each arm, the scorer prints
the seed standard deviation of daylight CRPS across single-seed forecasts, PM30's beside C30's, and
the standard error of the deciding contrast from the joint resamples beside the 0.0112 projected
here for thirty seeds.

**Thirty seeds per deciding arm replace the earlier conditional extension.** The extension added ten
seeds only when the first interval was too wide, which is a second look at the data with no
correction for it. Fitting thirty seeds for arms PM and C from the start gives one look, a one-sided
5% error rate that holds, and the narrower interval in the table, for about 1.6 GPU-process-hours
more than ten seeds.

**The secondary contrasts sit outside the deciding test and only separate `supported` from `partly
supported`.** The normalised MAE of the median overall and the daylight CRPS in each of the 4 lead
bands each get a two-sided 99% interval (Bonferroni over the five). Each is compared with M scaled
by arm C30's own ratio of that metric to its overall daylight CRPS, so a band whose CRPS is twice
the average gets twice the margin. PMw10's contrasts and the placebo decide nothing beyond rule
(b).

**Every interval is centred on the point estimate.** Drawing seeds with replacement repeats some
seeds in a draw, which makes a drawn served forecast slightly less averaged than the real one, so
the mean of the resamples can sit off the point estimate (+0.0037 against +0.0034 above). The scorer
reports the resamples' mean and builds each end from the point estimate plus the distance of the
percentile from that mean.

**The step gate asks whether PM30's jumps differ from arm IX30's on the same knots by more than a
floor in units of step height.** Arm IX30 refits experiment 742's arm IX recipe, the smooth copy
that stays in use if PM30 does not ship, with PM30's thirty seeds. At each knot the gate takes the
paired difference of the jumps, delta H = H of PM30 minus H of IX30, so that the features the two
forecasts share, the diurnal shape and production's own shortwave corners among them, cancel.
R_delta is the signed root of the unweighted mean of delta H squared over the edge clock times
minus the same over the control clock times. At each of q05, q50, and q95, and in each lead regime,
a cell passes when R_delta is at most the R floor and the largest absolute mean signed delta H at
one edge clock time is at most the edge floor. The second measure catches a step of one sign that
sits at a single edge. The R floor is the largest of three quantities, and the edge floor is built
the same way from the edge means.

- **Visibility floor, 0.1 points of capacity of step height.** A step of 0.1 points is about 2% of
  the 6.5-point root-mean-square step that experiment 666's file shows at the edges, and about 2% of
  the solar forecast's mean half-hourly change at the edges (4.4 points at q50). The value is a
  judgement, and the maintainer accepted it.
- **Origin noise.** The half-width of R_delta's 95% interval from 14-day blocks of origins.
- **Seed noise.** Both seed terms come from 200 random matched splits of the sixty seeds, drawn by
  numpy's `default_rng(745)`. Each split compares the served mean of fifteen PM30 seeds and fifteen
  IX30 seeds with that of the other fifteen of each, so the difference of the two mixes has the seed
  noise of PM30 minus IX30 and none of its systematic part. In each split, each cell's R_delta and
  largest absolute edge mean are divided by their median over the splits, and the split's score is
  the largest of the twelve ratios. T is the 95th percentile of the scores, and each seed term is T
  times its median. Each seed's quantiles are sorted and zero on the same night rows, so the H of a
  mix is the weighted sum of the seeds' own H, which the smoke test confirmed to 1e-6; 200 splits
  take seconds. The edge floor's origin noise is the largest half-width of the edge means' 95% block
  intervals.

**The scorer prints a positive control and three readings that gate nothing.** The positive control
is C30 against IX30 with PM30's and IX30's seed terms; C30 holds its inputs flat over each weather
window, so the control should fail in every 3-hourly cell, and a pass there would mean the gate
cannot see the steps it exists to catch. The readings come in this order, the 10% form first. The
10% form asks whether PM30's own R_edge is below 10% of C30's plus the floor. PM30 is then compared
with experiment 742's stored three-seed arm IX file without a seed term, and each of PM30's ten
disjoint three-seed subsets with that file, so the page shows how much of the stored file's
difference from PM30 comes from its three seeds.

**The first calibration found that seed noise alone fails a gate against the stored three-seed arm
IX, which decision 8 answered with arm IX30.** `e00745_gate.py` calibrated the gate before any fit
on stored forecasts. H is linear in the forecast, so adding h times a pattern g of clock time to one
file adds h times a fixed sum to each knot's H, and the scorer's cell sums give every injected
height exactly. The calibration injected steps at 12:00 and 15:00 UTC and bumps from 09:00 to 12:00
and from 12:00 to 15:00 UTC, in both signs, at heights from 0.05 to 3 points of capacity
(`gate_calibration_report.txt`). With the seed term from the new arm's own halves, every solar base
pair failed before any step was added.

| Pair of files | Seeds | R_delta at the edges, six cells (points of capacity) | Smallest injected height the measurement resolves |
|---|---|---:|---:|
| Experiment 743's arm S against arm IX | 10 against 3 | 1.35 to 2.08 | 0.2 to 0.5 (3-hourly), 0.5 to 1.0 (6-hourly) |
| Arm S, seeds 0 to 4 against 5 to 9 (null pair) | 5 against 5 | 0.39 to 1.51 | 0.2 to 0.75 (3-hourly), 0.1 to 0.3 (6-hourly) |
| Arm S, seeds 0 to 2 against 3 to 5 (null pair) | 3 against 3 | 0.47 to 1.67 | 0.2 to 0.75 (3-hourly), 0.1 to 0.5 (6-hourly) |

"Resolves" means the injected step moves R_delta outside the base pair's own 95% interval. A step at
15:00 UTC in the 6-hourly regime is resolved only at 2 points or more, because 15:00 is not an edge
there; the 6-hourly ranges leave it out. The two null pairs share every input and differ only in
seeds, yet their R_delta at the edges is far above the 0.1 floor, and a gate against a three-seed
file carries about 2.75 times the seed variance of a seed term from the new arm's own halves.

**The second calibration shows that the matched seed term lets a null pair pass only about half the
time, because the term and the null R_delta have the same expected size.** No stored solar arm has
thirty seeds, so `e00745_gate.py --calibrate` checked the matched term on the largest null pairs the
stored seeds allow: five seeds against five, with the matched mixes {0, 1, 5, 6, 7} and {2, 3, 4,
8, 9} (`gate_calibration_matched_report.txt`). A thirty-seed pair has about 0.4 times the seed
noise in R_delta of a five-seed pair, so both the null R_delta and the matched term shrink by about
that factor.

| Pair of files | Seeds | R_delta at the edges (points of capacity) | Matched seed term | Cells passing | Smallest injected height that fails, cells that passed |
|---|---|---:|---:|---:|---:|
| Arm S, seeds 0 to 4 against 5 to 9 (null pair) | 5 against 5 | 0.39 to 1.51 | 0.52 to 1.77 | 5 of 6 | 1 to 3 (3-hourly), 0.5 to 2 (6-hourly) |
| Arm I, seeds 0 to 4 against 5 to 9 (null pair) | 5 against 5 | 0.69 to 1.35 | 0.50 to 1.26 | 0 of 6 | not applicable |
| Arm S against arm I, mixes S 0-4 and I 0-4 against S 5-9 and I 5-9 | 10 against 10 | 0.56 to 1.09 | 0.39 to 1.03 | 0 of 6 | not applicable |

Arm I is experiment 742's arm I with experiment 743's extra seeds, ten seeds in all, and arms S and
I differ in the shortwave interpolation, so the third pair need not pass. On the null pairs, R_delta
exceeded the matched term in 7 of 12 cells. A single matched split is one draw of the seed noise,
like the gate's own R_delta, so the comparison is close to a coin toss. Decision 10 replaced the
single split with a permutation form.

**The third calibration sets the seed term at the 99th percentile, because at the 95th the six cells
together falsely failed a null pair about one time in five.** Ten stored seeds per arm allow only
126 distinct five-against-five matched splits, not 200, so `e00745_gate.py --calibrate
--permutation` shuffled them with `default_rng(745)`, set the term in each cell from 63 splits, and
counted false fails on the other 63, held out (`gate_calibration_permutation_report.txt`). A false
fail is a held-out null split that fails the gate in a cell; the family-wise rate counts a held-out
split that fails in any of the six cells. The smallest failing heights come from steps and bumps
injected into the split of seeds 0 to 4 against seeds 5 to 9, with the 6-hourly step at 15:00 UTC
left out as before.

| Null arm, five seeds against five | Percentile | Seed term, six cells (points of capacity) | False-fail rate per cell, held out | Family-wise false-fail rate, held out | Smallest injected height that fails (points of capacity) |
|---|---:|---:|---:|---:|---:|
| Arm S | 95th | 0.61 to 1.94 | 0.00 to 0.06 | 0.19 | 0.75 to 3 |
| Arm S | 99th | 0.71 to 2.19 | 0.00 to 0.02 | 0.03 | 0.75 to 3 |
| Arm I | 95th | 0.64 to 1.81 | 0.02 to 0.08 | 0.22 | 0.05 to 3 |
| Arm I | 99th | 0.68 to 2.05 | 0.00 to 0.05 | 0.11 | 0.05 to above 3 |

At the 99th percentile, arm I's family-wise rate of 0.11 is still above 5%. In arm I's q95 cell in
the 6-hourly regime every injected pattern fails at 0.05 points, the smallest height tried, which
suggests that the split of seeds 0 to 4 against 5 to 9 already sits at or near its term there. The
held-out rates rest on 63 splits that share seeds with each other and with the 63 calibration
splits, so a rate of 0.02 is one split and none of the rates is precise. At thirty seeds per arm,
the null R_delta and the term both shrink by about 0.4 times, so the smallest failing step should
shrink to about 0.3 to 1.2 points of capacity.

**The fourth calibration adds the edge seed term of decision 11, which makes the gate see smaller
steps and raises the family-wise false-fail rate to 0.11 to 0.16 at the 99th percentile.** The same
126 splits, the same 63 calibration and 63 held-out splits, and the same injections were rerun
with both seed terms (`gate_calibration_permutation_edge_report.txt`). A held-out split fails a
cell when R_delta exceeds the R floor or the largest edge mean exceeds the edge floor.

| Null arm, five seeds against five | Percentile | Edge seed term, six cells (points of capacity) | False-fail rate per cell, held out | Family-wise false-fail rate, held out | Smallest injected height that fails (points of capacity) |
|---|---:|---:|---:|---:|---:|
| Arm S | 95th | 0.48 to 1.24 | 0.02 to 0.18 | 0.38 | 0.5 to 2 |
| Arm S | 99th | 0.63 to 1.39 | 0.00 to 0.05 | 0.11 | 0.5 to 2 |
| Arm I | 95th | 0.44 to 1.18 | 0.06 to 0.13 | 0.40 | 0.05 to 3 |
| Arm I | 99th | 0.50 to 1.42 | 0.00 to 0.05 | 0.16 | 0.05 to 3 |

The R seed terms are unchanged from the third calibration. Each cell now runs two tests, each at its
own 99th percentile, so the family-wise rate at the 99th rose from 0.03 to 0.11 (arm S) and from
0.11 to 0.16 (arm I), above the 5 to 10% target. The smallest failing step fell from 0.75 to 3
points to 0.5 to 2 points on arm S. Arm I's q95 cell in the 6-hourly regime still fails at the
smallest height tried, 0.05 points, because the split of seeds 0 to 4 against 5 to 9 holds the
outlier that decision 11 names. Decision 12 replaced the two per-cell percentiles with one joint
threshold.

**The fifth calibration, of the joint threshold, falsely fails a null pair in 0 of 63 held-out
splits on arm S and 1 of 63 on arm I, so T stays at the 95th percentile.** The same 126 splits, the
same 63 calibration and 63 held-out splits, and the same injections were rerun with the joint
threshold (`gate_calibration_permutation_joint_report.txt`).

| Null arm, five seeds against five | Percentile of the split scores | T | R seed term, six cells (points of capacity) | Edge seed term, six cells (points of capacity) | Family-wise false-fail rate, held out | Smallest injected height that fails (points of capacity) |
|---|---:|---:|---:|---:|---:|---:|
| Arm S | 95th | 2.59 | 1.11 to 3.88 | 0.82 to 1.25 | 0.00 | 0.75 to 2 |
| Arm S | 97.5th | 2.73 | 1.17 to 4.09 | 0.86 to 1.32 | 0.00 | 0.75 to 2 |
| Arm I | 95th | 2.79 | 1.28 to 3.64 | 0.75 to 1.18 | 0.02 | 0.05 to 3 |
| Arm I | 97.5th | 3.03 | 1.39 to 3.95 | 0.81 to 1.28 | 0.02 | 0.2 to 3 |

The held-out rates sit below the 5% the construction aims at, which 63 overlapping splits cannot
separate from 5%: with a true rate of 5%, no false fail in 63 independent splits has a probability
of about 4%. The joint threshold is less sensitive than decision 11's per-cell terms, whose
smallest failing step on arm S was 0.5 to 2 points. The one arm I failure at 0.05 points is in the
q50 cell in the 6-hourly regime, where the split of seeds 0 to 4 against 5 to 9 sits just above its
floor and three injected patterns tip it; that cell also holds the one held-out false fail. At
thirty seeds per arm, the null statistics and the terms both shrink by about 0.4 times, so the
smallest failing step should shrink to about 0.3 to 0.8 points of capacity.

**A step that remains only because of production's own shortwave rescale is a production finding,
not a refutation.** The attribution rule in the front matter fixes the test before any fit: phase S2
feeds arm PM's and arm PMS's inputs through arm IX's three stored networks, against arm IX's stored
file, so no retraining noise enters, and a cell that fails with arm PM's inputs and passes with arm
PMS's is put down to the rescale. S, J, and the corner excess are reported at every knot and gate
nothing.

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
- **Overwrite refusal:** every output, the score files `scores/<technology>.json` included, is
  claimed against a code stamp before any work, and an output with a different stamp or none is
  refused. `write_fit` renames a finished table into place and then writes its stamp, so a crash
  between the two leaves an unstamped table, which `claim` refuses with exit 3 until it is deleted
  by hand.
- **Launcher:** `e00745_run_all.sh` runs the phases in order under the 12-hour GPU budget, logs each
  step to `run_all.log` and `time_log.csv`, writes any failure with its traceback to `failures.log`,
  and exits non-zero on a failure or a budget stop.

## Primaries, BSPs, and GSPs: measurement only

**The three class (a) demand forecasts need no retrain on the fast path, because their inputs are
already production's and their stored backtests show no step at the window edges like the solar
forecast's.** Their edge R of 0.2 to 0.8 points is what the corners of production's interpolation
give, counted at half their size by H, together with the demand features at 00:30 and 09:00 UTC.
Primary substation neural net v1 ships today, so its measurement above is this experiment's whole
answer for that forecast: steps at 00:30, 09:00, and the change of date, none from the weather, and
corners at the stamps whose change of slope is about 0.44 of the forecast's mean half-hourly change.
None of the three is refitted unless experiment 744 picks a smoother method that changes their
inputs, which would be a later experiment. Wind network S, whose inputs are also production's, bends
at the stamps by more than twice its mean half-hourly change, and the wind plan above refits it.

## Order, compute, and schedule

**The phases run in shipping order, one GPU process at a time on cores 0 to 7.** The solar figures
come from the time logs of experiment 742 (37.7 seconds per fit for 12 fits) and experiment 743
(34.7 seconds per fit for 40 fits). The wind figures come from experiment 666's wind logs (36 fits,
about 44 seconds per fit). The conditional rows give the cost of a refit with the same design if
experiment 744 later asks for one; they come from experiments 666, 669, and 677 and are rough.

| Phase | Forecast | Work | Device | Estimate |
|---|---|---|---|---|
| Done | Primaries, BSPs, GSPs | Input identity check, step and corner measurement | CPU | Done |
| Done (W0) | Wind | Rebuild 3 runs, compare member summaries with experiments 659 and 666 | CPU | Done |
| Done | Solar | Power analysis on experiment 743's stored arms | CPU | Done |
| S0 | Solar | Rebuild arm C inputs from today's store, compare with experiment 666's stored inputs to 1e-6; build arm PM and PMw inputs; plot the inputs on example days | CPU | About 20 minutes |
| S1 | Solar | One-epoch smoke test of every arm on the real files (done, in a scratch folder), then a fresh review of the fit and scoring code | GPU | Smoke done; review pending |
| S2 | Solar | Prediction-only check and shortwave attribution through 13 stored networks (smoke done on one farm-week) | GPU | About 0.03 GPU-process-hours |
| S3 | Solar | Fits: (30 + 30 + 10 + 30 seeds) x 4 refits = 400 fits, arm IX30 included | GPU | About 4.0 to 4.2 GPU-process-hours |
| S4 | Solar | Exports, scoring with the joint bootstrap and the seed-count curve, H, R, S, J, and K, charts | CPU | About 1 hour |
| Done | Wind | Seed sizing from experiment 666's three stored seeds | CPU | Done |
| W1 | Wind | Rebuild experiment 615's runs from the ENS store; build WC and WS member summaries; check WC against experiment 666's stored summaries to 1e-6; plot the inputs | CPU | To be timed on one month first |
| W2 | Wind | One-epoch smoke test of both arms (done, in a scratch folder), then a fresh review of the fit and scoring code | GPU | Smoke done; review pending |
| W3 | Wind | Fits: (20 + 20 seeds) x 12 refits = 480 fits | GPU | About 5.9 GPU-process-hours |
| W4 | Wind | Exports, scoring, the seed-count curve, H, R, S, and K, charts | CPU | About 1 hour |
| Done | Both | Example days chosen by the rule, before any fit | CPU | Minutes |
| Conditional | BSPs and GSPs | 3 arms x 10 seeds, both groups | GPU | About 30 GPU-process-hours |
| Conditional | Primaries | 3 arms x 12 monthly refits x 10 seeds | GPU | About 25 GPU-process-hours |

**The plan needs about 10.1 GPU-process-hours, 4.2 for solar and 5.9 for wind, and the stop line is
12.** The ML manager's slot allows one GPU process at a time on cores 0 to 7, capped at 12 GB of GPU
memory, so solar and wind run one after the other and the wall time equals the GPU-process-hours.
Each smoke test measures the peak GPU memory of one fit process and the session stops if it exceeds
12 GB. Each phase writes its device, start, and end to `time_log.csv`. The session tells the
coordinator the moment the fits of phases S3 and W3 start and the moment they finish, adds a line to
the shared `SLOTS.md` when fits start, and starts no fit until a fresh review of the fit and scoring
code passes.

**The scorer fits in memory without chunking rows.** One arm's per-seed quantiles on the headline
rows take 30 seeds x 502,266 rows x 11 levels in 64-bit floats, about 1.3 GB, so the four solar
arms (100 seeds) take about 4.4 GB. The power analysis held two ten-seed arms at about 2.4 GB
resident. The scorer computes one of its 2,000 seed draws at a time, keeps only that draw's
per-block sums, and runs under `systemd-run` with a 32 GB cap, no swap, and one BLAS thread, because
the eight seed-curve workers each hold one arm's quantiles.
`e00745_kinks.py` runs under a 48 GB cap.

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

- **Corners stay in the demand forecasts and the solar forecast.** Production's linear interpolation
  bends every forecast at the stamps. Only the wind arm removes the bends here; for the others, only
  experiment 744 and a later refit can remove them.
- **The wind sizing is rough, and twenty wind seeds fall short of the 0.8 aim.** The sizing rests on
  three seeds per recipe, a calibration factor borrowed from solar, and solar's projected ratios
  across seed counts. Twenty seeds give P(supported) of about 0.80, or 0.76 with the placebo rule,
  and thirty would exceed the stop line. If the wind arms' retraining noise is larger,
  `inconclusive` becomes more likely, and the placebo shows it.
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
- **Production's shortwave rescale may leave a step.** Arm IX, whose shortwave is production's, has
  a root-mean-square step of 1.43 points of capacity at 15:00 UTC in the 3-hourly regime at q50. The
  paired gate allows PM30 the same, so a step of that size passes; experiment 744 and a refit are
  where the remaining corners can be removed.
- **Precipitation placed at the window's end shifts it half a window late.** Precipitation is a weak
  input to the solar forecast, but experiment 744 may change the rule.
- **The ENS store was rewritten.** Arm C's inputs are rebuilt from today's store and compared with
  experiment 666's; any difference makes the rebuilt inputs the control for every arm, and the page
  reports it.
- **The wind step check is coarse.** The one-sided check lets an injected wind step of 0.3 to 3
  points of capacity through on the proxy pair; the corner gate and the printed signed delta H carry
  the rest.
- **The solar gate cannot see a small step.** On stored forecasts the paired difference resolves a
  solar step of 0.2 to 0.75 points of capacity in the 3-hourly regime, not the 0.1-point floor. With
  the joint threshold, the smallest step that fails a five-seed null pair is 0.75 to 2 points on arm
  S, and about 0.3 to 0.8 points is expected at thirty seeds. Two five-seed forecasts that differ
  only in seeds fail in at least one cell in 0 (arm S) and 1 (arm I) of 63 held-out splits.
- **The demand corner figures rest on a 3-seed backtest.** Primary substation neural net v1's
  backtest averages three seeds, as its production bundle does. The solar backtest of experiment 666
  averages three seeds (0, 1, and 2); production has no solar forecaster yet, and the seed-count
  curve sets the recommendation.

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
  upsampler with the window-mean daylight rule. Arm IX30: experiment 742's stored arm IX inputs
  (production's shortwave; humidity, longwave, precipitation, and surface pressure linear inside
  each run) with the window-mean daylight rule.
- **Training regime.** Quarterly refits on 2025-11-01, 2026-02-01, 2026-05-01, and 2026-08-01, on
  the 6 metered solar farms pooled, with ENS runs from 2024-04-01. Valid times before the day before
  each refit train the network, and the last 61 days serve for early stopping. AdamW, learning rate
  0.002, batch 2,048, weight decay 0.0001, 20 epochs, and the epoch with the lowest stopping-window
  negative log-likelihood kept. Thirty seeds for arms C, PM, and IX30 and ten for arm PMw; 400 fits;
  3.9 GPU-process-hours (13,913 s). No pre-training and no synthetic data.
- **Measurement.** Daylight half-hours with valid times from 2025-11-01 to before 2026-07-01,
  against cleaned observed power divided by the production effective capacity. Daylight CRPS over
  the 11 quantiles and the normalised MAE of the median, in points of capacity, by lead band; the
  thirty-seed served forecast as the estimand; the deciding contrast one-sided at 95% from 40,000
  joint draws of 14-day origin blocks and seeds, centred on the point estimate; the absolute margin
  M; the step gate on R at q05, q50, and q95 in both lead regimes, paired against arm IX30 on the
  same knots, with seed terms from one joint threshold over 200 random matched splits of the two arms'
  seeds; climatology as experiment 742 builds it.
- **Wind.** Wind network S of experiment 666, unchanged: the member mean and standard deviation of
  the 10 m and 100 m wind speed, the sine and cosine of the 100 m direction, air temperature, and
  the physics-lite power (a cubic power curve of the 100 m speed between cut-in at 3 m/s and rated
  at 12 m/s, zero from 25 m/s), with the lead; 12 monthly refits from 2025-11-01, 40 epochs, a
  62-day stopping window, and experiment 210's idle mask. Arm WC: production's linear components.
  Arm WS: PCHIP components through the stamps. Twenty seeds per arm; 480 fits; 6.3
  GPU-process-hours (22,579 s). Measurement on every half-hour with a valid time from 2025-11-01 to before
  2026-07-01, the margin M = 0.03, the corner gate on K, and 2K/L and the corner share as the
  headline smoothness measures.

## Files

- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_kinks.py`: measures
  the jump H, the root-mean-square step R, the step statistic S, the step excess J, and the corner
  excess K of q05, q50, and q95 in every stored backtest file, the calibrated copies included, and
  in observed power on the same rows, by clock time and lead regime, with intervals from 14-day
  blocks of origins; adds known steps to two solar files to calibrate the statistics; prints the
  lead-band boundary table, the paired calibrated-minus-uncalibrated table, the corner shares, and
  the gate check on arm IX; runs three self-tests and asserts the reproduction of experiment 742's
  3.489 and 0.229; pre-plan descriptive. Reads the backtest folder and experiment 677's
  `backtests/step5w_with_injected_sp1.parquet`; writes `kinks/kink_summary.csv`,
  `kinks/kink_profiles.csv`, `kinks/corner_shares.csv`, `kinks/band_boundaries.csv`,
  `kinks/paired_boundaries.csv`, `kinks/calibration.csv`, and `kinks/day_boundary.csv`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_example_plots.py`:
  draws q05, q50, q95, and observed power for the first series of six forecasts on two origins, with
  the stamps marked, as optimised SVG files named `e1_origin_A.svg` to `e12_origin_B.svg` in
  `kinks/example_plots/`; the page copies them to `charts/trajectories/`.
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
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_common.py`: the
  paths, arms, and seeds; the code-hash stamp that refuses to overwrite an output written by other
  code or options; the check that every attribute taken from an imported module exists; and the
  guard that writes a failure record with the traceback and exits with code 3 (8 when a time budget
  stops a run).
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_fitting.py`: shared
  fit helpers: writes a state file only where none exists, then the history, table, and stamp;
  checks the GPU peak against 12 GB.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_solar_inputs.py`:
  phase S0, the arm C, PM, PMw, and PMS inputs per farm, built per ENS member with production's
  upsampler and then averaged; asserts origin-time weather.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_solar_fit.py`: phase
  S3, fits arms C30, PM30, PMw10, and IX30 (on experiment 742's stored arm IX inputs); asserts
  that training stops before each refit; writes models under `models/<arm>/` of experiment 745's
  data folder.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_wind_inputs.py`:
  phase W1, holds `interpolate_components` (production's linear rule or PCHIP per member on u and v
  through the uneven stamp grid, across the 144-hour switch); checks the linear path against
  production's member rows and arm WC against experiment 666's summaries.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_wind_fit.py`: phase
  W3, fits arms WC20 and WS20 by experiment 666's recipe.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_export.py`: averages
  each arm's seeds into the served forecast and checks the layout.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_gate.py`: the
  paired-difference step gate with its permutation seed term, the one-sided wind step check, and
  their calibration by injected steps and bumps; `--calibrate --joint` writes
  `gate_calibration_permutation_joint.json` and `gate_calibration_permutation_joint_report.txt`,
  `--calibrate --permutation` writes
  `gate_calibration_permutation.json` and `gate_calibration_permutation_report.txt`, and
  `--calibrate` writes `gate_calibration_matched.json` and `gate_calibration_matched_report.txt`
  (the first calibration, with the new arm's own halves for the seed term, wrote
  `gate_calibration.json` and `gate_calibration_report.txt`).
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_predict_only.py`:
  phase S2, the prediction-only check and the shortwave attribution; writes
  `predict_only/attribution.json`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_score.py`: phases S4
  and W4, the verdict, the gates, and the seed-count curve; `--time-curve` times the curve.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_example_days.py`:
  chooses the example days; writes `example_days.parquet`, `wind_labels.json`, and
  `example_days_report.txt`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_charts.py`: the
  example-day, zoomed, edge, and loss charts of one technology, under `charts/<technology>/` of
  experiment 745's data folder; the page copies them to `charts/` beside `result.md`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_charts_more.py`: the
  full-horizon chart of S1 and W3 and the weather-input charts (`input_clear.svg`,
  `input_broken.svg`, and `input_frontal.svg`), reading arm C and PM inputs from `solar_inputs/` and
  arm WC and WS inputs from `wind_features/`.
- `data/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/`: `kinks_report.txt`,
  `power_report.txt`, `wind_power_report.txt`, `input_identity_report.txt`,
  `wind_identity_report.txt`, `gate_calibration_report.txt`, `gate_calibration_matched_report.txt`,
  and `example_days_report.txt`, the
  printed reports that this page quotes.
- `data/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/`, wind results:
  `score_wind_report.txt` (the scorer's printed output, which the wind result and the seed-count
  tables quote), `scores/wind.json`, `charts_wind_report.txt`, and the 240 fits per wind arm (a
  loss history, a forecast table, and a stamp each) under `fits/WC20/` and `fits/WS20/`, with
  `export/WC20/` and `export/WS20/` holding the served forecasts. Written by `e00745_score.py`,
  `e00745_wind_fit.py`, and `e00745_export.py`.
- `data/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/`, solar results:
  `score_solar_report.txt` (the scorer's printed output, which the solar result and the seed-count
  tables quote), `scores/solar.json`, `score_chain.log` (the start and end of each scorer and chart
  run),
  `predict_only/attribution.json` (per cell, whether phase S2 attributes a failing cell to the
  shortwave rescale), `run_all.log` and `time_log.csv` (the start and end of every step of the run),
  and `gate_calibration_permutation_joint_report.txt` (the calibration of the joint seed threshold).
  Written by `e00745_score.py`, `e00745_predict_only.py`, `e00745_run_all.sh`, and `e00745_gate.py`.
- `ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_audit.py`: the audit
  computations, which decide nothing: the independent re-derivation of the two deciding contrasts,
  each arm's own R_edge, PMw10 against IX30 and PM30 against PMw10 through the scorer's gate, the
  stored-file decomposition of phase S2's disagreement, the leave-one-farm-out checks, the interval
  widths against experiments 742 and 743, the median minus the approximate mean, the training-row
  subset check, and R_edge and Ef_K_edge by seed count. Reads the exports, fits, and scores of this
  experiment and the stored `export/<arm>/solar.parquet` of experiments 742 and 743; writes
  `audit_report.txt` and `audit_work/`.
- `data/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/audit_report.txt`: the
  printed audit report, which the Audit section quotes. Written by `e00745_audit.py`.
