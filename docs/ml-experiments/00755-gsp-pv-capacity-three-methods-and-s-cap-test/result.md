---
id: "00755"
slug: gsp-pv-capacity-three-methods-and-s-cap-test
title: >-
  Do three estimates of the solar capacity behind the two grid supply points agree, and does
  multiplying the solar input of experiment 753's grid supply point neural network by any of them
  lower the forecast error (continuous ranked probability score, CRPS) at Bicker Fen?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores three S-cap arms of 120 fine-tuned neural networks each,
  plus capacity paths and recovery tables; (2) more than one design is defensible (the probe cannot
  run as a season-year path on a stored grid supply point neural network, so a surrogate probe is
  used); (3) it runs experiment 753's reviewed scripts through a subclass, and the import closure
  cannot be named without searching; (4) it touches no serving path and no degradation rule; (5) it
  changes no contract. The manager's brief sets the reviews: Opus for the plan, the code, a second
  review of the fixed code, the results, the write-up, and the prose.
hypothesis: >-
  A forecast of series 28 (Bicker Fen 132kV, D1) from experiment 753's arm S (the lag-enabled
  mixture-density neural network with a clipped solar column) improves at days 0 to 5 if its solar
  column is multiplied by an estimate of the solar capacity behind the grid supply point that
  changes over time, because the unmetered solar there grew (PV_Live's capacity at that point rose
  from 113 to 297 MWp (megawatts peak, DC) between 2022 and 2026) and the neural network otherwise
  has to infer the growth from its power lags. The three estimates are a surrogate for the donor-day
  probe, the convex fit on irradiance from the Copernicus Atmosphere Monitoring Service (CAMS) and
  the ERA5 reanalysis, and PV_Live's capacity_mwp.
prediction: >-
  Written before any fit. At series 28, leads 0 to 5 days, valid times before 2026-07-01, at least
  one capacity path lowers the 13-level CRPS by at least 0.05 points of capacity against arm S's
  stored 10 seeds. A flat path (the ratio held at 1, which is arm S itself) does not. The
  experiment expects an inconclusive verdict, because a 0.05-point gain is below the noise floor of
  about 0.12 points that experiment 750 measured for 10 seeds against 10; the sharing of arm S's
  pre-trained weights and seeds should narrow the interval, and the page prints the measured
  half-width and the minimum detectable effect.
decision_rule: >-
  Three contrasts, each the 13-level CRPS of an S-cap arm's 10-seed quantile average minus arm S's,
  at series 28, leads above 0 and up to 120 hours, valid times before 2026-07-01 (8 origin-month
  blocks): CP (surrogate probe), CV (convex fit), CL (PV_Live). The interval is the point plus or
  minus 2.394 times the square root of the data variance (a month-block bootstrap, 20,000
  resamples) plus the seed variance (delete-one-seed jackknife of the contrast itself, leaving
  seed i
  out of both arms, because the arms share seeds and pre-trained weights), a 98.33% interval
  (Bonferroni over 3), reported beside a t interval with 7 degrees of freedom over the 8 blocks.
  A path that fails the recovery gate leaves the set, and z is reset before
  any fit. Per contrast, supported if the upper bound is below 0 and at least 7 of 10 seed pairs
  are below 0, refuted if the lower bound is at or above 0, inconclusive otherwise. The size
  prediction is met if any path's upper bound is at or below -0.05 and failed if every path's lower
  bound is above -0.05. The experiment is supported if CP or CV is supported and the same path meets
  the size, small gain if CP or CV is supported without it, partly supported if only CL is
  supported (PV_Live
  looks ahead, because the download holds its latest revision), refuted if every entering contrast
  is refuted or, with no contrast supported, every lower bound is above -0.05, and inconclusive
  otherwise. No seeds are added after the scores are read. A path that
  would add a model and a data feed to production needs a gain of 0.05 points, which is the
  threshold, because the paths add a pipeline step.
benchmark: >-
  Experiment 753's stored arm S, seeds 0 to 9, 12 folds, 13 levels (not refitted). Climatology and
  the manual heuristic as 753 stored them.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels, plus the normalised MAE of the median,
  tail coverage and pinball loss, and the capacity estimates in MW.
date: 2026-12-05
verdict: small gain
best_arm: >-
  Arm SP (experiment 753's arm S with its solar column multiplied by the surrogate probe's capacity
  path) scored 9.950 points of capacity at series 28 (Bicker Fen 132kV, D1), against 10.043 for the
  control (experiment 753's arm S), on the primary rows. The contrast CP is -0.0934 (97.5% interval
  -0.1461 to -0.0408, 10 of 10 seed pairs below zero). The stale-path arm SQ gained more (-0.1317),
  so the gain cannot be credited to the capacity estimate.
headline: >-
  At series 28 (Bicker Fen 132kV, D1), leads above 0 and up to 120 hours, valid times before
  2026-07-01, the surrogate-probe path (CP) lowered the 13-level CRPS by 0.0934 points of capacity
  (97.5% interval -0.1461 to -0.0408, 10 of 10 seed pairs below zero): supported, with the predicted
  size (a gain of at least 0.05 points) not shown. The PV_Live path (CL) was -0.0460 (-0.0979 to
  +0.0060, 9 of 10 pairs below zero): inconclusive. The convex path failed its placebo gate and did
  not enter. The experiment verdict is small gain. At series 27 (Walpole 132kV, D6) CP was +0.0226
  (-0.0313 to +0.0765) and CL was -0.0178 (-0.0993 to +0.0636). The stale arm SQ (the PV_Live path
  moved 12 months late, a deliberately wrong timing) scored -0.1317 at series 28 (data-only 95%
  interval -0.2729 to -0.0039; pre-registered interval -0.287 to +0.023), as large a gain as CP, so
  the gain cannot be credited to a correct capacity.
lessons: >-
  The gain tracks a daytime downward shift of the median forecast, not the accuracy of the capacity
  path. Post hoc (audit): rows from 09:00 to 15:30 UTC (29% of rows) carry 69% of CP's gain, 93% of
  CL's, and 86% of SQ's. The three arms lower the solar-hours median by 2.8 MW (SP), 1.3 MW (SL),
  and 3.9 MW (SQ), against a control over-forecast of 18.7 MW in solar hours, and the CRPS gain
  ranks the same way (SQ, SP, SL). Shifting the control's median by each arm's mean shift per
  half-hour reproduces 44% (SP), 36% (SL), and 50% (SQ) of the gain, so about half the gain is level
  and half is shape. The most likely mechanism (post hoc) is that a rising capacity ratio below 1 on
  the training history raises the solar response the neural network learns, which any rising path
  would do, the stale one included. At series 27 the control already under-forecasts in solar hours
  (-11.4 MW). The same push makes that worse, and CP is +0.0226. The three estimates do not agree as
  capacities. The surrogate probe and PV_Live's AC capacity agree in 6 of 7 season-years at Bicker
  Fen and 1 of 7 at Walpole. The probe's Walpole level (288 to 385 MW from 2022/23) is not credible.
  The convex fit failed its placebo gate (95th percentile 0.68 and 0.69 against a limit of 0.40).
  The AC:DC knee is identified mainly at Bicker Fen by the probe and PV_Live (DC:AC 1.11 to 1.25),
  beside arm S's fitted 0.836 (DC:AC 1.20).
take_home_message: >-
  Multiplying the solar inputs of the grid supply point neural network by a growing estimate of
  solar capacity lowered the forecast error at Bicker Fen by about 0.09 points of capacity (0.09% of
  the substation's capacity) and changed nothing at Walpole. A deliberately wrong-timed capacity
  path lowered the error as much or more, so the gain cannot be credited to knowing how much solar
  capacity there is; the most likely explanation, read after the scores, is a stronger learned
  response to sunshine. The next experiment should rescale the solar column by a constant, with no
  capacity information, to measure that response directly.
advice:
  - >-
    Do not credit a forecast gain to a capacity estimate until a control with no capacity
    information (a constant scaling of the solar column, or a daytime bias correction of the
    median) has been run beside it, because the stale PV_Live path gained -0.1317 against CP's
    -0.0934 at series 28 (Verdict, What the gain is).
  - >-
    Recommend a constant scaling of arm S's solar column as the next S-cap control for series 28,
    because the gain follows a daytime downward shift of the median and about half the CRPS gain is
    a level shift (What the gain is, post hoc).
  - >-
    Report the AC:DC knee at Bicker Fen from the surrogate probe and PV_Live only (DC:AC 1.11 to
    1.25, identified in 4 and 3 of 7 season-years), and read it beside arm S's fitted clip level of
    0.836 and 0.870 as the starting point for the solar clip level (Knee table).
  - >-
    Never publish or use the surrogate probe's level at Walpole as a capacity: it is 288 to 385 MW
    from 2022/23, 1.7 to 3.7 times PV_Live's AC capacity, and the recovery divisor of 0.58 inflates
    it (Agreement table).
  - >-
    Exclude the convex fit at the grid supply points: its placebo 95th percentile is 0.68 at series
    28 and 0.69 at series 27 against a limit of 0.40, so it recovers any daytime-shaped load, and 3
    monthly knots are non-positive (Gate).
  - >-
    Plan paired arms that share seeds and pre-trained weights with a paired seed jackknife, and
    expect a half-width of about 0.05 points and a minimum detectable effect of about 0.07 at
    series 28 (Verdict, CP).
  - >-
    Do not use PV_Live's `capacity_mwp` as an as-of input: the download holds its latest revision,
    so the path looks ahead, and SL and SQ share that revision (Caveats).
production_status: not-for-production
adopted_in: none
---

**We estimated the solar capacity behind two grid supply points three ways, and tested whether
scaling the forecast's solar inputs by those estimates helps: the estimates disagree, and the
forecast gain does not come from the capacity.** A grid supply point is a substation where the
transmission grid feeds an electricity distribution network. Bicker Fen (series 28) and Walpole
(series 27) are the two that experiment 753's neural network forecasts. Most of the solar panels
behind them are unmetered, so nobody tells us how much solar capacity there is. First, we estimated
that capacity three ways and checked whether the three estimates agree. The ways are a surrogate
donor-day probe (a small neural network of electricity demand, given the weather of similar sunny
days and read for how much demand falls per unit of solar output, a method taken from [experiment
616](../00616-lag-free-network-pv-capacity-probe-on-stored-weights/result.md) (a capacity probe on
stored neural-network weights)), a convex fit (a least-squares fit of the readings on a solar shape,
with the capacity held non-negative, taken from [experiment
474](../00474-pv-capacity-placebo-gated-ladder-and-per-primary-intervals/result.md) (placebo-gated
capacity fits at Primaries)), and the capacity that PV_Live (Sheffield Solar's published estimate of
solar generation in Great Britain) reports for each region. Second, we multiplied the solar inputs
of [experiment 753](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md)'s best
neural network (its arm S, which feeds the neural network an explicit clipped solar column) by each
estimate's growth over time, refitted the neural network, and asked whether the forecast improved.
We call the three refitted arms S-cap: SP (the probe path), SL (the PV_Live path), and SQ (the
PV_Live path 12 months late, a deliberately wrong timing).

**The three estimates agree at Bicker Fen only roughly, and not at Walpole. None of them is the true
capacity.** At Bicker Fen the probe and PV_Live's alternating-current (AC) capacity (its
direct-current (DC) capacity divided by a DC:AC ratio of 1.25) have overlapping 80% intervals in 6
of 7 season-years (a season-year runs from September). At Walpole they overlap in 1 of 7, and the
probe's level there (288 to 385 MW from the 2022/23 season-year) is not credible as a capacity. The
convex fit failed its placebo test (it also "found" capacity in a farm profile with the weather link
broken), so it appears in the tables but did not enter the forecast test.

**Multiplying the solar inputs by the probe's capacity path lowered the forecast error at Bicker Fen
by 0.0934 points of capacity, but a deliberately wrong capacity path did at least as well.** A point
of capacity is 1% of the substation's capacity, so the gain is 0.09% of 170.9 MW, about 0.16 MW. The
wrong path was PV_Live's capacity moved 12 months late. The gain at Bicker Fen therefore cannot be
credited to knowing the capacity, and the next experiment needs a control that rescales the solar
inputs by a constant.

## Verdict

**Take-home.** Multiplying the solar inputs of the grid supply point neural network by a growing
estimate of solar capacity lowered the forecast error at Bicker Fen by about 0.09 points of capacity
and changed nothing at Walpole. A wrong-timed capacity path lowered the error as much or more, so
the gain cannot be credited to the capacity estimate, and the most likely explanation is a stronger
learned response to sunshine. A constant rescaling of the solar column is the missing control. The
experiment verdict under the pre-registered rule is **small gain**, and the experiment is not for
production.

- **CP (the surrogate-probe path) is supported at series 28.** CP is the 13-level CRPS (continuous
  ranked probability score, the error of the forecast's whole range of quantiles) of arm SP's
  10-seed quantile average minus the control's, where the control is experiment 753's stored arm S.
  CP is -0.0934 points of capacity, 97.5% interval -0.1461 to -0.0408 (the Bonferroni level for 2
  contrasts, z = 2.2414), with 10 of 10 seed pairs below zero, on 57,470 primary rows (leads above 0
  and up to 120 hours, valid times before 2026-07-01, 8 origin-month blocks). A t interval with 7
  degrees of freedom is -0.1629 to -0.0240. The data standard error is 0.0182, and the paired seed
  standard error is 0.0149 (0.0345 if the seeds were treated as unpaired).
- **The size prediction (a gain of at least 0.05 points) is not shown.** The upper bound of -0.0408
  is above -0.05, and the lower bound of -0.1461 is below -0.05. The minimum detectable effect at
  80% power is 0.0724, and the point must reach -0.1027 for the upper bound to fall to -0.05, so the
  0.05-point production threshold is not met.
- **CL (the PV_Live path) is inconclusive at series 28.** CL is -0.0460, interval -0.0979 to +0.0060
  (t interval -0.1132 to +0.0213), with 9 of 10 seed pairs below zero. The PV_Live path looks ahead
  of the origin, because the download holds PV_Live's latest revision, so CL is an optimistic bound.
- **CV (the convex path) was not run.** The convex path failed its pre-registered placebo gate
  before any fit, so the Bonferroni level was reset from z = 2.394 (3 contrasts) to z = 2.2414 (2
  contrasts), and the path file was frozen with that value before the first fit.
- **Series 27 shows no gain.** CP is +0.0226 (-0.0313 to +0.0765, 2 of 10 pairs below zero), and CL
  is -0.0178 (-0.0993 to +0.0636, 6 of 10 pairs below zero). Series 27 is descriptive only.
- **The prediction expected an inconclusive verdict, and the result is a small gain.** The
  prediction was that a 0.05-point gain is below the 0.12-point noise floor that [experiment
  750](../00750-gsp-lag-network-ten-seeds/result.md) measured for 10 seeds against 10. CP's
  half-width of 0.0527 is narrower than that floor because the arms share seeds and arm S's
  pre-trained weights, which cuts the seed standard error from 0.0345 to 0.0149. The known-answer
  gate (arm S1, the S-cap code with the ratio held at 1) reproduced arm S's seed 0 to 3.4e-06 of
  capacity against a tolerance of 1e-3, so the pairing is legitimate.
- **The stale arm SQ gained as much as CP or more.** SQ is the PV_Live path moved 12 months late,
  which keeps the size of each capacity step and puts it at the wrong time. SQ minus the control is
  -0.1317 at series 28 on the primary rows. Its data-only 95% interval is -0.2729 to -0.0039. The
  pre-registered interval, which adds the seed variance, is -0.287 to +0.023 and includes zero. SP
  minus SQ is +0.0382 (-0.0920 to +0.1827). **The page therefore does not say that SQ beats SP, and
  it does not say that a correctly timed capacity path helps.**
- **All three arms beat climatology and the manual heuristic by a wide margin at series 28.** The
  table below holds the primary rows.

| Series | Forecast | CRPS | Normalised mean absolute error (nMAE) of the median (%) | Mean absolute error (MAE) of the median (MW) | Mean error of the median (MW) |
|---|---|---|---|---|---|
| 28 | Control (experiment 753's arm S) | 10.043 | 22.293 | 38.109 | +10.614 |
| 28 | SL (PV_Live path) | 9.997 | 22.176 | 37.909 | +10.147 |
| 28 | SP (surrogate-probe path) | 9.950 | 22.004 | 37.616 | +9.744 |
| 28 | SQ (PV_Live path, 12 months late) | 9.912 | 21.937 | 37.501 | +9.081 |
| 28 | Climatology | 14.759 | 35.637 | 60.922 | +30.434 |
| 28 | Manual heuristic | 15.552 | 35.180 | 60.140 | +22.625 |
| 27 | Control (experiment 753's arm S) | 10.881 | 24.014 | 92.276 | -0.053 |
| 27 | SL (PV_Live path) | 10.863 | 23.945 | 92.013 | -0.477 |
| 27 | SP (surrogate-probe path) | 10.904 | 24.083 | 92.542 | -1.519 |
| 27 | SQ (PV_Live path, 12 months late) | 10.879 | 23.955 | 92.050 | -2.283 |
| 27 | Climatology | 12.286 | 27.496 | 105.657 | -22.611 |
| 27 | Manual heuristic | 12.807 | 28.482 | 109.445 | -17.523 |

- **The gain holds at every lead band at series 28, with data-only 95% intervals.** SP minus the
  control is -0.1091 at days 0 to 1, -0.1006 at days 1 to 3, -0.0828 at days 3 to 7, -0.1056 at days
  7 to 10, and -0.1192 at days 10 to 14, all on the selection months and all leads, and -0.1024 over
  all leads (-0.1532 to -0.0492). On all 12 months, SP minus the control is -0.0544 (-0.1175 to
  +0.0175), so the interval over all 12 months includes zero.
- **The gain is concentrated in solar hours.** On valid times from 09:00 to 15:30 UTC, SP minus the
  control is -0.2200 (-0.3606 to -0.0844), SL is -0.1461 (-0.2299 to -0.0669), and SQ is -0.3903
  (-0.7190 to -0.0955).

## What the gain is

**The gain follows a daytime downward shift of the median, not the accuracy of the capacity path.**
The sections below are post hoc: an audit and a further analysis of stored files, chosen after the
scores were seen, and every number is labelled by its source.

- **A solar-hours effect (audit).** Rows from 09:00 to 15:30 UTC are 29% of the rows and carry 69%
  of SP's gain, 93% of SL's, and 86% of SQ's. SP's hourly mean gain peaks at -0.27 points at 12:00
  to 13:00 UTC and is -0.02 to -0.03 at night. SL and SQ are slightly worse at night (+0.011 and
  +0.032).
- **A median shift (audit).** The control over-forecasts series 28 by +18.7 MW in solar hours (+7.3
  MW at other hours). The arms lower the solar-hours median by 2.8 MW (SP), 1.3 MW (SL), and 3.9 MW
  (SQ), and the CRPS gain ranks the same way (SQ, SP, SL), at about 0.09 to 0.11 points per MW of
  overall mean-error reduction for all three arms. Per origin, the gain correlates with the median
  shift (r = 0.39, 0.75, and 0.66 for SP, SL, and SQ).
- **About half the gain is level and half is shape (audit).** Shifting the control's median by each
  arm's mean shift per half-hour reproduces 44% (SP), 36% (SL), and 50% (SQ) of the gain. A single
  global shift reproduces 9% to 16%. After an oracle de-bias of both forecasts per half-hour, the
  contrasts are still negative (-0.047, -0.026, and -0.066).
- **Post hoc: the gain sits in the sunniest rows.** The table splits the primary rows at series 28
  (valid times before 2026-07-01) into night rows and 10 equal-count deciles of PV_Live's daytime
  load factor. The columns give each arm's CRPS contrast against the control, and the mean error of
  the median in MW (forecast minus reading). The analysis was chosen after the scores were seen, so
  it explains the gain and does not test the hypothesis. The script wrote its tables to the data
  folder.

| Rows | PV_Live load factor (mean) | SP | SL | SQ | Error, control (MW) | Error, SP | Error, SL | Error, SQ |
|---|---|---|---|---|---|---|---|---|
| Night | 0.000 | -0.032 | +0.011 | +0.034 | +5.40 | +5.55 | +5.47 | +5.52 |
| Day decile 1 | 0.001 | -0.022 | -0.003 | +0.001 | +2.10 | +2.19 | +2.08 | +2.15 |
| Day decile 2 | 0.012 | -0.017 | -0.002 | -0.000 | +3.40 | +2.87 | +3.23 | +3.41 |
| Day decile 3 | 0.031 | +0.032 | +0.015 | +0.016 | -0.31 | -1.34 | -0.67 | -0.63 |
| Day decile 4 | 0.056 | +0.091 | +0.030 | +0.041 | +0.27 | -1.28 | -0.24 | -0.64 |
| Day decile 5 | 0.095 | +0.141 | +0.053 | +0.166 | +1.97 | -0.31 | +1.28 | +0.34 |
| Day decile 6 | 0.154 | -0.126 | -0.036 | -0.021 | +15.02 | +12.74 | +14.04 | +12.08 |
| Day decile 7 | 0.232 | -0.240 | -0.108 | -0.165 | +19.24 | +16.53 | +17.94 | +14.81 |
| Day decile 8 | 0.323 | -0.408 | -0.213 | -0.437 | +29.52 | +26.57 | +27.86 | +23.87 |
| Day decile 9 | 0.439 | -0.429 | -0.325 | -0.980 | +39.69 | +37.01 | +37.66 | +32.23 |
| Day decile 10 | 0.609 | -0.615 | -0.479 | -1.711 | +50.61 | +47.00 | +47.96 | +40.90 |

- **Post hoc: the fitted clip level did not move.** The median fitted `k_g` after fine-tuning at
  series 28 is 0.836 for the control, 0.837 for SP, 0.836 for SL, and 0.836 for SQ, and the same
  flatness holds at series 27, so no arm changed the clip.
- **Post hoc: the mean ratio over a fold's training rows does not explain the monthly contrasts.**
  Across the 8 decision folds the Pearson correlation between a fold's mean `r` and its contrast is
  +0.46 for SP, -0.77 for SL, and +0.78 for SQ. The signs disagree between arms, so a single
  mechanism through the mean ratio is not supported. The mean `r` uses one origin per day over the
  730 days before the refit, an approximation.
- **The most likely mechanism is a stronger learned solar response.** A capacity ratio below 1 on
  the training history scales down the solar columns of older rows, so the step-2 and fine-tuning
  heads learn a larger gain on the solar columns. Any rising path does this, the stale one included,
  and SQ keeps `r` low on more rows, which fits its larger gain. The ratio is also an extra input
  column that equals 1 on every test row, so it may act as a recency flag. The page words the result
  as "consistent with correcting the daytime over-forecast at series 28", and not as "a better
  capacity estimate helps".
- **Series 27 is counter-evidence.** The control already under-forecasts series 27 in solar hours
  (-11.4 MW). The same push makes that worse (SP -14.5 MW, SQ -17.8 MW), and CP is +0.0226 there. In
  the top decile of PV_Live's load factor at series 27, SL and SQ still help (-0.1116 and -0.4213
  CRPS), so the mechanism is present but too small to move the average.

## Figures

![The primary contrasts](headline_contrast.svg)

*The 13-level CRPS of each S-cap arm's 10-seed average minus the control's, at series 28 (top) and
series 27 (bottom), with the 97.5% interval that adds the paired seed variance (z = 2.2414). The
predicted -0.05 is dashed.*

![Seed pairs](seed_pairs.svg)

*At series 28, each seed's CRPS of CP's arm (SP) and CL's arm (SL) minus the control's CRPS of the
same seed. A dot below the rule is a gain. The legend also lists CV, the convex path, which did not
enter and has no dots.*

![Ratios of the capacity estimates](ratio_panels.svg)

*The ratio of the probe's median to the convex fit's median (upper line) and to PV_Live's AC
capacity (lower line), per season-year (starting in September), at series 28 and series 27. The
surrogate probe is calibrated. The dashed line marks equal estimates.*

![Placebo recovery](placebo_recovery.svg)

*The recovery of a placebo (a farm profile with the weather link broken, which keeps the season and
the time of day) for the surrogate probe and the convex fit, at each series. A placebo should
recover near 0. The dashed lines mark the two limits for its 95th percentile, 0.20 and 0.40.*

![Binned response](binned_response.svg)

*The convex fit's mean solar-attributable load reduction in 20 equal-count bins of the plant's
plane-of-array irradiance, with the fitted capacity times the soft minimum at the best knee, for one
uninjected season-year per series.*

![The ratio r over a fold window at series 28](ratio_over_fold_window_28.svg)

*The S-cap ratio r over the window of three folds (refits in 2025-12, 2026-03, and 2026-06) at
series 28, for the surrogate probe, the convex fit, PV_Live (AC at a DC:AC ratio of 1.25), PV_Live
12 months late, and the lag-masked probe of experiment 750. The ratio is 1 on every test row.*

![The ratio r over a fold window at series 27](ratio_over_fold_window_27.svg)

*The same three folds at series 27.*

![A sunny day](sunny_day_series_28.svg)

*The first day of the forecast from 12:00 UTC on 10 June 2026 at series 28, for the control, SP, SL,
and SQ.*

![A cloudy day](cloudy_day_series_28.svg)

*The same four forecasts from 12:00 UTC on 12 May 2026.*

![Fine-tuning loss histories](loss_histories.svg)

*The training and validation negative log-likelihood of the 2026-03 fold's fine-tuning stage, one
line per seed (10 seeds), for SP, SL, and SQ.*

![The three capacity paths at series 28](capacity_paths_28.svg)

*The monthly as-of capacity estimate of the surrogate probe, the convex fit, and PV_Live, at series
28, with the season-year bars and intervals.*

![The three capacity paths at series 27](capacity_paths_27.svg)

*The same three paths at series 27.*

![Agreement by season-year](season_year_agreement.svg)

*A dot and interval per method for each season-year, one panel per series.*

![Knee profiles](knee_profiles.svg)

*The residual sum of squares against the AC:DC knee, per method, so a reader can see how sharp each
minimum is.*

![The probe's response](probe_response.svg)

*The surrogate probe's response against the fleet's AC output per MW (minus the cell's mean)
for one summer, season-year 2024/25, at each series.*

![CRPS by lead band](crps_by_lead.svg)

*The 13-level CRPS by lead band for the control and every arm.*

![CRPS by origin month](crps_by_month.svg)

*The 13-level CRPS by origin-month block for the control and every arm. Months after June 2026 are included.*

![Forecast examples at series 28](forecast_examples_series_28.svg)

*A day-ahead and a 14-day forecast from a winter origin and a summer origin at series 28, with the
medians of the control and every arm.*

![Forecast examples at series 27](forecast_examples_series_27.svg)

*The same examples at series 27.*

![Error in the top decile of load factor](top_decile_error.svg)

*The mean reading minus the median forecast in the top decile of PV_Live's load factor, for the
control and every arm.*

![Clip level by arm](kg_by_arm.svg)

*The median fitted clip level of each arm's fine-tuned neural networks.*

**CRPS contrast by origin month, series 28 (Bicker Fen 132kV, D1).** Each cell is an arm's
13-level CRPS minus the control's, in points of capacity, on the primary rows of one origin-month
block (leads above 0 and up to 120 hours, valid times before 2026-07-01). A negative cell is a gain.
The blocks are the 8 that decide the verdict.

| Origin month | SP (surrogate-probe path) | SL (PV_Live path) | SQ (PV_Live path, 12 months late) |
|---|---|---|---|
| 2025-11 | -0.1028 | -0.0024 | +0.0381 |
| 2025-12 | -0.1084 | +0.0262 | +0.1145 |
| 2026-01 | -0.0707 | -0.0140 | -0.0215 |
| 2026-02 | -0.1053 | -0.0423 | -0.0208 |
| 2026-03 | -0.1010 | -0.0697 | -0.1562 |
| 2026-04 | -0.2005 | -0.1079 | -0.4118 |
| 2026-05 | -0.0269 | -0.1140 | -0.4424 |
| 2026-06 | -0.0293 | -0.0435 | -0.1479 |

**CRPS contrast by lead band, series 28 (Bicker Fen 132kV, D1).** Each cell is an arm's 13-level
CRPS minus the control's, in points of capacity, with a month-block 95% interval that uses the data
variance only, on the selection months at all leads in the band. A negative cell is a gain.

| Lead band | Rows | SP | SL | SQ |
|---|---|---|---|---|
| Days 0 to 1 | 11,591 | -0.1091 (-0.1483 to -0.0697) | -0.0452 (-0.0784 to -0.0099) | -0.1406 (-0.2850 to -0.0038) |
| Days 1 to 3 | 23,038 | -0.1006 (-0.1418 to -0.0649) | -0.0459 (-0.0799 to -0.0110) | -0.1388 (-0.2807 to -0.0060) |
| Days 3 to 7 | 45,500 | -0.0828 (-0.1242 to -0.0435) | -0.0532 (-0.0836 to -0.0218) | -0.1243 (-0.2633 to -0.0050) |
| Days 7 to 10 | 33,621 | -0.1056 (-0.1775 to -0.0357) | -0.0745 (-0.1296 to -0.0325) | -0.1513 (-0.2700 to -0.0391) |
| Days 10 to 14 | 44,156 | -0.1192 (-0.2099 to -0.0323) | -0.0845 (-0.1431 to -0.0281) | -0.1670 (-0.2856 to -0.0568) |
| All leads | 157,906 | -0.1024 (-0.1532 to -0.0492) | -0.0648 (-0.0979 to -0.0316) | -0.1453 (-0.2662 to -0.0323) |

**The chart of recovery by injected size is not published.** It would reveal the sizes of the
injected metered farms. The tables on this page carry the pooled recoveries.

## The three capacity estimates

**The three estimates do not agree well enough to call any of them the capacity.** Each estimate is
a season-year value in MW of AC capacity (PV_Live's DC capacity divided by a DC:AC ratio of 1.25,
with a range for ratios from 1.1 to 1.5, an assumption taken from experiment 474). The probe and the
convex fit are divided by their recovery divisors (below), and their intervals are an 80% spread
over seeds, bootstrap resamples, and farms. The PV_Live interval is the DC:AC range, not a
statistical interval. Two estimates "agree" when their 80% intervals overlap.

- **At series 28, the probe and PV_Live's AC capacity agree in 6 of 7 season-years, the probe and
  the convex fit in 7 of 7, and the convex fit and PV_Live in 5 of 7.** The exception for the probe
  and PV_Live is 2023/24, when the probe falls to 79 MW from 118 MW while PV_Live rises from 186 to
  216 MWp. That fall is not monotone, and the page leaves it unexplained. The probe sits at 0.77 to
  0.99 of PV_Live's AC capacity in the other 6 years. The convex fit is at 58 to 69 MW through
  2023/24 and then jumps to 159 MW in 2024/25.
- **At series 27, the probe and PV_Live agree in 1 of 7 season-years, the probe and the convex fit
  in 4 of 7, and the convex fit and PV_Live in 5 of 7.** The probe's Walpole level is 288 to 385 MW
  from 2022/23, which is 1.7 to 3.7 times PV_Live's AC capacity and about equal to the whole
  effective capacity of series 27 (384.3 MW). The probe's monthly path runs 156, 217, 230, 263, and
  157 MW from the 2022-08 knot to the 2022-12 knot while PV_Live is flat at 118 to 119 MWp. The
  likely cause is daytime demand that the probe absorbs into its solar term, and the recovery
  divisor of 0.58 inflates the value. **The surrogate probe's series 27 level is not a credible
  capacity, and no figure in this experiment should be read as one.**
- **The lag-masked probe of experiment 750's stored neural networks has no recovery divisor, and it
  roughly agrees with the uncalibrated surrogate.** Its median at series 28 rises over the 12 refits
  from 94 to about 145 MW (calibrated surrogate: 186 MW in 2025/26, about 130 MW before the divisor
  of 0.70; PV_Live's AC capacity: 236 MW). At series 27 it is 204 MW in 2025/26, against 385 MW
  calibrated and about 224 MW before the divisor of 0.58. The divisor drives most of the
  disagreement between the probes.

**Agreement table, series 28 (Bicker Fen 132kV, D1).** The cells give the median with the 10th to
90th percentile. The convex fit failed its pre-registered placebo gate, so its column is shown and
did not enter S-cap. The season-year starts in September, and 2025/26 is cut at 2026-06-30.

| Season-year | Surrogate probe, MW | Convex fit, MW (failed its gate) | PV_Live capacity, MWp (mean) | PV_Live AC, MW | Probe over convex | Probe over PV_Live AC |
|---|---|---|---|---|---|---|
| 2019/20 | 69 (51 to 88) | 65 (33 to 97) | 113 | 90 (75 to 103) | 1.06 | 0.77 |
| 2020/21 | 89 (71 to 108) | 69 (47 to 92) | 112 | 90 (75 to 102) | 1.29 | 0.99 |
| 2021/22 | 71 (54 to 87) | 67 (49 to 85) | 113 | 91 (76 to 103) | 1.05 | 0.78 |
| 2022/23 | 118 (92 to 144) | 61 (29 to 93) | 156 | 125 (104 to 141) | 1.93 | 0.95 |
| 2023/24 | 79 (48 to 109) | 58 (27 to 88) | 208 | 166 (138 to 189) | 1.37 | 0.47 |
| 2024/25 | 165 (130 to 200) | 159 (124 to 193) | 260 | 208 (173 to 236) | 1.04 | 0.79 |
| 2025/26 | 186 (138 to 234) | 192 (157 to 227) | 295 | 236 (197 to 268) | 0.97 | 0.79 |

**Agreement table, series 27 (Walpole 132kV, D6).** The surrogate probe's level here is not credible
as a capacity, as the text above explains.

| Season-year | Surrogate probe, MW | Convex fit, MW (failed its gate) | PV_Live capacity, MWp (mean) | PV_Live AC, MW | Probe over convex | Probe over PV_Live AC |
|---|---|---|---|---|---|---|
| 2019/20 | 177 (134 to 220) | 252 (172 to 332) | 116 | 93 (78 to 106) | 0.70 | 1.90 |
| 2020/21 | 145 (122 to 168) | 128 (80 to 176) | 116 | 93 (78 to 106) | 1.13 | 1.56 |
| 2021/22 | 240 (161 to 319) | 123 (42 to 204) | 117 | 94 (78 to 106) | 1.95 | 2.56 |
| 2022/23 | 359 (307 to 412) | 136 (18 to 255) | 120 | 96 (80 to 109) | 2.64 | 3.73 |
| 2023/24 | 379 (266 to 492) | 206 (145 to 266) | 140 | 112 (93 to 127) | 1.84 | 3.39 |
| 2024/25 | 288 (149 to 427) | 176 (128 to 224) | 209 | 167 (139 to 190) | 1.63 | 1.72 |
| 2025/26 | 385 (329 to 442) | 179 (100 to 258) | 218 | 175 (146 to 199) | 2.16 | 2.21 |

**The recovery calibration shows what each method does with a known solar farm, and it is the reason
the probe and the convex fit differ.** Each method's recovery is the capacity change that an added
farm produces over the farm's added output. We injected the output of four unnamed metered farms
into the readings of each series, at two injected sizes and in two season-years, and refitted. The
page publishes pooled scalars only.

| Method | Series | Median recovery (the divisor) | Spread across farms (largest over smallest) | Placebo 95th percentile (limit 0.40) | Median energy recovery |
|---|---|---|---|---|---|
| Surrogate probe | 28 | 0.700 | 1.375 | 0.218 | 0.796 |
| Surrogate probe | 27 | 0.582 | 1.214 | 0.391 | 0.673 |
| Convex fit | 28 | 0.923 | 1.124 | 0.684 | 1.032 |
| Convex fit | 27 | 0.926 | 1.102 | 0.694 | 1.051 |

- **The probe passed the gate, and only just at series 27.** The gate for a path to enter S-cap is a
  farm spread under 2.0 and a placebo 95th percentile under 0.40. The probe's series 27 placebo is
  0.391. The recovery divisor cancels in the ratio r, so it does not decide entry. The divisor sets
  the level of the agreement table.
- **The convex fit failed the placebo gate, so it recovers any daytime-shaped load and not only
  solar.** The per-farm recoveries are 0.86 to 0.96 at series 28 and 0.86 to 0.95 at series 27,
  which looks good, but a farm profile with its weather link broken recovers 0.68 and 0.69. The gate
  also reports a positivity failure: 3 monthly knots of its path have a non-positive or non-finite
  capacity. Excluding the convex path is correct.
- **The stricter placebo limit of 0.20 used at Primaries is failed by the probe at both series.**
  The probe's placebo 95th percentile is 0.218 at series 28 and 0.391 at series 27, so the 0.40
  screening line is the one that applied. The convex fit fails both limits.

## The AC:DC clipping knee

**The knee is identified mainly at Bicker Fen, and by the probe and PV_Live only.** The knee is the
level `k*` of a soft clip on the plant's load factor, found by profiling `C * softmin(u_dc, k)` over
a grid with a step of 0.05, and the implied DC:AC ratio is `1 / k*`. A knee is "identified" when its
80% interval stops short of "no clip" and the profile's drop is at least 1% of the residual sum of
squares. Arm S's fitted clip level `k_g` (experiment 753) is 0.836 at series 28 (DC:AC about 1.20)
and 0.870 at series 27 (about 1.15), and it is the input to the next experiment on the solar clip
level.

| Method | Series | Season-years identified | `k*` and DC:AC ratio where identified | Arm S's `k_g` |
|---|---|---|---|---|
| Surrogate probe | 28 | 4 of 7 | 0.85 (1.18), 0.80 (1.25), 0.80 (1.25), 0.85 (1.18) in 2020/21, 2021/22, 2024/25, 2025/26 | 0.836 |
| PV_Live | 28 | 3 of 7 | 0.90 (1.11), 0.85 (1.18), 0.90 (1.11) in 2020/21, 2021/22, 2024/25 | 0.836 |
| Convex fit | 28 | 0 of 7 | none | 0.836 |
| Surrogate probe | 27 | 2 of 7 | 0.90 (1.11), 0.95 (1.05) in 2021/22, 2024/25 | 0.870 |
| PV_Live | 27 | 1 of 7 | 0.85 (1.18) in 2021/22 | 0.870 |
| Convex fit | 27 | 0 of 7 | none | 0.870 |

- **At Bicker Fen the probe's knee (0.80 to 0.85, DC:AC 1.18 to 1.25) brackets arm S's fitted
  0.836.** PV_Live's knee (0.85 to 0.90) sits a little higher. PV_Live's knee is the knee of its
  upscaled sample, not of the meter.
- **At Walpole the knee is identified in only 3 of the 14 probe and PV_Live season-years (the convex
  fit identifies none) and ranges from 0.85 to 0.95, so the data do not pin it.** The grid step is
  0.05, so a difference of one step is not resolved.

## Checks

- **Median minus mean, per series (selection months, all leads, points of capacity).** At series 28,
  the median minus the stored mean is +3.6197 for the control, +3.5045 for SP, +3.5272 for SL, and
  +3.4740 for SQ. At series 27 it is +3.0149, +2.9287, +3.0028, and +3.0452. The shift is shared by
  all arms and the arms leave it nearly unchanged, so the contrasts do not come from a spread that
  shifts the forecast.
- **The error of the median beside each CRPS contrast (audit trigger 3).** The mean absolute error
  of the median, arm minus control, on the primary rows with data-only 95% intervals: at series 28,
  SP is -0.2882 (-0.4157 to -0.1800) beside a CRPS contrast of -0.0934, SL is -0.1167 (-0.2260 to
  -0.0166) beside -0.0460, and SQ is -0.3554 (-0.7499 to +0.0048) beside -0.1317. At series 27, SP
  is +0.0691 (-0.0354 to +0.1829) beside +0.0226, SL is -0.0685 (-0.1945 to +0.0520) beside -0.0178,
  and SQ is -0.0588 (-0.3497 to +0.2490) beside -0.0022. Every sign agrees, so trigger 3 does not
  fire.
- **Which audit triggers fired, and how each was triaged.** A fresh Opus audit re-derived the
  headline contrasts from the stored forecasts with its own code and matched them: SP minus the
  control is -0.0934 (-0.1458 to -0.0411 against the printed -0.1461 to -0.0408), and the seed pairs
  and standard errors match. It found no blocker. Trigger 1 (a control fails) fired in spirit,
  because the stale path SQ did as well as the capacity paths and so fails as a control for capacity
  accuracy, and the convex placebo failed (the gate handled that case). Trigger 2 (a result
  contradicts its prediction) fired, because the prediction was inconclusive and the result is a
  small gain. Trigger 4 (a leave-one-out flip) fired for series 27, whose sign for SP is positive.
  Trigger 5 (a control that should change nothing moves the score by more than its own half-width)
  was counted by the results review for SQ on all leads (-0.145 against about 0.12) and judged not
  to apply by the audit, because SQ is a placebo for timing and not a control that should change
  nothing, so the page treats it as fired. Trigger 6 (a headline interval under half as wide as a
  sister experiment's) fired, because the half-width of 0.0527 is under half of experiment 750's
  0.12, and the pairing explains it. Trigger 3 did not fire, and trigger 7 applies to any follow-up
  that builds on CP's sign or size. The triage is the "What the gain is" section: the audit's
  findings on the median shift were tested on the stored forecasts and recorded, and the wording was
  changed from "a better capacity estimate helps" to "consistent with correcting the daytime
  over-forecast". The Opus results review accepted the verdict with caveats and required the same
  changes.
- **No month, origin, or seed carries the gain (audit).** SP improves 86% of the 242 origins, and
  the top 10 origins give 17% of the gain, so dropping them leaves -0.078. All 8 month blocks are
  negative (April is the largest, at -0.20). Leaving one month out gives -0.10 to -0.078 for SP (SL
  -0.057 to -0.036; SQ -0.168 to -0.086), and leaving one seed out gives -0.099 to -0.085. No sign
  flips.
- **The control is comparable (audit).** All arms and seeds hold 57,470 identical keys, and a
  key-joined average equals the scorer's sorted-order average to 4 decimals. The control files
  predate experiment 755, and the gate reproduced the control's seed 0 to 3.4e-06.
- **Top-decile error (all leads, selection months).** In the top decile of PV_Live's load factor at
  series 28 (7,182 rows, load factor above 0.520), reading minus median is -35.539 points for the
  control (-60.753 MW), -33.707 for SP, -34.025 for SL, and -30.331 for SQ. The CRPS contrasts there
  are -0.5319 (-1.1576 to -0.0001) for SP, -0.4531 (-0.5806 to -0.3219) for SL, and -1.5746 (-1.8836
  to -1.2272) for SQ. At series 27 (7,196 rows, load factor above 0.528) the values are -12.240,
  -12.135, -11.475, and -8.807 points, and the CRPS contrasts are +0.0541, -0.1116, and -0.4213. The
  median stays about 30 to 36 points of capacity too low in the sunniest tenth of half-hours at
  series 28 whatever the arm, which is the largest anomaly and is arm S's own under-forecast at high
  solar.
- **Clip level.** After fine-tuning, the median `k_g` is 0.836 to 0.837 at series 28 (DC:AC 1.19 to
  1.20) and 0.869 to 0.872 at series 27 (1.15) for every S-cap arm, the same as arm S in
  experiment 753. The share of daylight test rows where `u` exceeds `k_g` is a median of 0.002 at
  series 28 and 0.000 at series 27, so the clip almost never acts in any arm.
- **Error slope on the shortwave anomaly.** The slope of the median's error on the ensemble-mean
  shortwave anomaly at series 28 is -0.07701 MW per W/m2 for the control, -0.06890 for SP, -0.06962
  for SL, and -0.06069 for SQ, flattening in the same order as the gains (SQ most, SL least).
- **Tails (selection months, all leads, percent).** The q05 to q95 coverage at series 28 is 86.869
  for the control, 87.054 for SP, 86.888 for SL, and 86.869 for SQ, against 90 nominal. At series 27
  it is 87.682, 87.438, 87.462, and 87.453, with the share above q95 at 7.97, 8.145, 8.124, and
  8.365. The pinball losses at q01, q05, q95, and q99 at series 28 are 0.797, 3.290, 2.970, and
  0.672 for the control, and 0.782, 3.253, 2.967, and 0.673 for SP. The 90% band width barely
  changes (audit: SP -0.04 points).
- **Window edges and smoothness.** The window-edge excess of the median at series 28 is +0.246 for
  the control, +0.243 for SP, +0.252 for SL, and +0.246 for SQ, and at series 27 it is -0.044,
  -0.059, -0.050, and -0.041. The mean absolute second difference of the median at series 28 is
  2.3354 for the control, 2.3504 for SP, 2.2714 for SL, and 2.2908 for SQ. The share of origins with
  a step above 2 points is 100% for every forecast, the readings included, so the statistic carries
  no information and is not used.
- **The avoidable-curtailment cost was not scored,** because both series are grid supply points
  ([experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md)
  reports none for them).
- **Data checks.** The 15-minute irradiance from the Copernicus Atmosphere Monitoring Service (CAMS)
  has no gaps, duplicate keys, nulls, or NaNs, a maximum global irradiance of 913.5 W/m2 (so the
  conversion from Wh/m2 per 15 minutes by a factor of 4 is applied), beam plus diffuse equals global
  to 4e-4 W/m2, a summer hour-of-day profile symmetric about 12:00 UTC, and a seam with [experiment
  751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md)'s file at 2026-07-01 with no
  overlap and a 15-minute step. The correlation test cannot tell a start, midpoint, or end stamp
  apart (0.995 to 0.996), so the end-labelled convention is read from the file's documentation.
- **Origin-time checks passed.** Every arm's origin test of the ratio column exited with code 0, and
  the path file's hash was frozen with z = 2.2414 before the first fit. Each knot's value reads data
  at least 7 days old (48 hours for PV_Live).

## Caveats

- **The gain cannot be credited to capacity timing or to a better capacity estimate.** SQ gained at
  least as much as SP and SL, and the arms' gains rank by how much each lowers the daytime median.
- **The result rests on one series.** Series 28 decides the verdict, and series 27 shows no gain,
  with CP at +0.0226.
- **The ratio r is an input feature, so S-cap confounds rescaling with a recency flag.** The ratio r
  equals 1 on the test rows and on the latest training months.
- **The weather encoder is frozen, so only the step-2 and fine-tuning heads adapt to the scaled
  columns.**
- **SQ's intervals are data-only in the printed table.** The pre-registered interval for SQ, which
  includes the seed variance, includes zero.
- **PV_Live is the latest revision in SL and SQ alike.** Every row was updated from 2026-05-09 on,
  so the path looks ahead of the origin and no vintage file exists.
- **The probe's recovery divisors are 0.70 (series 28) and 0.58 (series 27).** The divisor drives
  most of the disagreement between probes, and the series 27 probe level is not credible.
- **The convex path was excluded after it failed its placebo gate.** The convex path appears in the
  agreement table and in the paths only.
- **The size prediction was not shown,** so the 0.05-point production threshold (the paths add a
  capacity-estimation model and a PV_Live data feed) is not met. Nothing is adopted.
- **The post hoc analyses were chosen after the scores were seen,** and the page labels each one.

## What the next experiment should answer

**The next experiment should ask whether a constant rescaling of the solar column, with no capacity
information, gives the same gain at Bicker Fen.** Run two arms against arm S with 10 seeds: a solar
column multiplied by a constant below 1 on the training history (so that older rows' solar columns
are scaled down by the same amount in every month), and a pure time ramp in `r` that carries recency
but no capacity. If either reproduces CP's -0.09 points, the capacity estimates added nothing. If
neither does, the timing of capacity steps matters after all, and the stale arm's gain needs a
second explanation. A daytime bias correction of the median is a cheaper control that needs no
refit, and it should be run first.

**A second experiment should examine arm S's under-forecast at high solar at Bicker Fen,** which the
top-decile checks show is about 30 to 36 points of capacity in every arm. The clip level should
start at the knee evidence above (a DC:AC ratio of 1.18 to 1.25 at Bicker Fen from the probe, 1.11
to 1.18 from PV_Live, against arm S's fitted 1.20).

## Method

### Architecture

- **The neural network is experiment 753's arm S, the lag-enabled mixture-density neural network of
  [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md),
  trained with series 28's sign repaired ([experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)).** Series 27 and 28 share one
  neural network whose weights are common except for a series embedding and the output offset. The
  neural network reads 37 lag-free columns from the European Centre for Medium-Range Weather
  Forecasts (ECMWF) ensemble (the mean and standard deviation of 7 variables at the series' H3
  hexagonal grid cell, plus 21 calendar columns and 2 lead columns), 8 lag columns with a cap of 3.5
  hours, and the thermal-lag and solar-gain columns of experiment 753.
- **Arm S adds two solar columns to the weather encoder.** The first is `u`, the solar load factor
  from the ensemble-mean shortwave radiation, and the second is `softmin(u, k_g)`, a soft clip with
  a learnable level `k_g` per grid supply point starting at 0.769.
- **The S-cap arms multiply the two solar columns by a capacity ratio.** The ratio is `r(o) =
  C(month_start(o)) / C(refit)`, where `C` is a capacity path's value at the start of the row's
  origin month and `C(refit)` is its value at the fold's refit month. Because `r` is 1 on every test
  row, the forecast inputs equal arm S's at test time, and any difference comes from training rows
  whose solar columns are scaled by the capacity growth since then. `r` is an appended column that
  the neural network multiplies in with no weight of its own, so arm S's pre-trained states load
  with `strict=True`.
- **The three paths are monthly as-of capacity paths, and each knot reads only data known at the
  origin.** A path's value at the knot for month `m` uses data at or before `m - 7 days` (the probe
  and the convex fit) or `m - 48 hours` (PV_Live), so it is known at the origin of any row in month
  `m`. A row earlier than a method's first knot holds the first knot's value.
- **The surrogate probe is a lag-free multilayer perceptron fitted on CPU, one per window, read by
  the donor-day regression.** The perceptron has 2 hidden layers of 64 units and a Gaussian negative
  log-likelihood output. It reads ERA5 reanalysis temperature (and its 24-hour and 72-hour trailing
  means), half-hourly CAMS global irradiance and the clear-sky index, sine and cosine of the
  half-hour and day of year, day type, and a holiday flag. Early stopping uses a 10% day-block
  holdout, and each window fits 3 seeds. The donor-day readout follows [experiment
  616](../00616-lag-free-network-pv-capacity-probe-on-stored-weights/result.md): the probe dates are
  every Tuesday from April to September, the weather comes from donors on the same half-hour within
  21 days of the day of year with the donor's clear-sky index rescaled to the probe date's sun, and
  the capacity is minus the slope on the fleet's AC output per MW. The probe is a surrogate because
  no stored grid supply point neural network gives a capacity path over time: the neural networks of
  experiments 750 and 753 read power lags and carry no time input, so a probe of one returns a
  single level for the whole pre-training window. The surrogate therefore tests the donor-day
  readout, not the forecasting neural network. The probe ran monthly, at 3.78 seconds per fit over
  438 fits, under the pre-registered 3-hour limit that would have forced quarterly knots.
- **The convex fit is experiment 474's rung R4 with the cloud terms, refitted at the grid supply
  point.** It is a least-squares fit of the readings (MW) on half-hour-by-day-type intercepts,
  smooth temperature terms, two cloud terms, and `-C * s_ac` with `C >= 0`, where `s_ac` is the unit
  AC shape of experiment 269 (solar plant shape) driven by the mean of ERA5 and CAMS irradiance. The
  interval is a month-block bootstrap widened by the spread of recovery across farms ([experiment
  241](../00241-pv-capacity-calibrated-interval/result.md), calibrated capacity intervals).
- **The PV_Live path is `capacity_mwp` at the latest half-hour at or before the knot minus 48
  hours.** The download holds each register's latest revision (every row was updated from 2026-05-09
  on), so the path looks ahead of its publication. PV_Live is not calibrated.
- **The stale path SQ is the PV_Live path moved 12 months later.** It keeps the size of every step
  and puts the step a year late, using only real, origin-legal information.
- **The recovery calibration injects the output of four unnamed metered farms.** Each injection
  subtracts the farm's output (power over its 99th percentile, from the farm loader of [experiment
  405](../00405-mdn-explicit-pv-term-learned-capacity-known-answer/result.md) (explicit PV term))
  scaled by an injected size from the readings, at 2 sizes, in 2 season-years, at each series.
  Half-hours where the farm has a gap are dropped from the injected run and its uninjected twin.
  Recovery is the capacity change over the injected size, and the divisor is the median over farms
  and sizes. A placebo (a farm profile with the weather link broken) was fitted 20 times for the
  convex fit and 3 times for the probe. Energy recovery follows [experiment
  634](../00634-pv-probe-capacity-step-world-and-energy-recovery/result.md) (energy recovery).
- **The knee** is profiled over a grid of 0.50 to 1.00 in steps of 0.05, plus "no clip", for `C *
  softmin(u_dc, k)` computed at 15 minutes (where `u_dc` is the plane-of-array irradiance of a
  south-facing 35-degree panel over 1000 W/m2) and averaged to the half-hour. PV_Live's knee
  regresses its generation over its capacity on the same shape.

### Training regime

- **Pre-training is reused from experiment 753.** Each S-cap arm copies arm S's 120 stored
  pre-trained states (12 folds, 10 seeds), checks their hashes against experiment 753's, and runs
  step 2, fine-tuning, assembly, and readout. S-cap therefore acts in step 2 and fine-tuning only.
  The weather encoder is frozen after pre-training, so the scaled columns pass through encoder
  weights learned on unscaled `u`.
- **The recipe is experiment 669's.** Step 2 uses a fresh mixer and frozen encoders, and the
  fine-tune uses a 90-day half-life on the 730 days before the cut-off, with targets ending 3.5
  hours before it, a 3-day embargo, 30% lag dropout, and an L2-SP penalty. Every stage uses AdamW,
  at most 40 epochs, and early stopping after 6 epochs without improvement.
- **Folds and seeds.** Experiment 669's 12 monthly folds (2025-11 to 2026-10), refitted on the first
  of each month, with daily origins at 12:00 UTC and a 14-day horizon, and seeds 0 to 9. Each arm
  has 120 step-2 fits and 120 fine-tunes. The control is not refitted, because it is experiment
  753's stored arm S forecasts, seeds 0 to 9.
- **Training data and weather.** Readings are the cleaned readings of experiment 398 (reading
  cleaning) with series 28's sign repaired. Weather is the ECMWF ensemble run issued before the
  origin, with ERA5 and CAMS pseudo-runs in pre-training. The CAMS irradiance for the capacity paths
  is the 15-minute product (main file to 2026-07-01 joined to experiment 751's file from 2026-07-01
  00:15), end-labelled and converted from Wh/m2 per 15 minutes to W/m2 by a factor of 4. ERA5 gives
  the temperature.
- **Cleaned data and standing practices.** The experiment follows monthly refits, cleaned data,
  saved models, reuse of stored predictions, origin-time guards by test, streamed scoring, and a
  per-phase time log. It does not apply the Primary D15 and D18 cut, because those are Primaries.
- **Compute.** The run used 1.30 GPU-process-hours (the pre-registered stop line was 4.0), and the
  CPU stages added 0.27 hours of wall time, including the probe of experiment 750's stored neural
  networks. The outputs take 6.0 GB in the data folder. The scoring and checks stages peaked at
  1,280 MB of resident memory. Every phase ran in a memory-capped `systemd-run` scope pinned to
  cores 8 to 15, and the per-phase time log is in the data folder.
- **The donor-day probe ran as a CPU surrogate** because no stored neural network gives a capacity
  path over time (see the architecture bullet) and re-pre-training per season-year on the GPU was
  outside the brief, which reserved the GPU for S-cap.

### Measurement

- **Rows and truth.** The primary rows are series 28's and series 27's valid times before 2026-07-01
  at leads above 0 and up to 120 hours from the 12:00 UTC relabelled origin (57,470 rows per series,
  8 origin-month blocks). The all-leads rows are 157,906 per series, and the 12-month rows are
  243,437. The truth is the cleaned readings with experiment 398's flags dropped and series 28
  right-signed.
- **Contrasts and intervals.** CP and CL are the 13-level CRPS of an arm's 10-seed quantile average
  minus the control's. Each interval is the point plus or minus z times the square root of the data
  variance (a month-block bootstrap of the per-row contrast, 20,000 resamples) plus the seed
  variance. The seed variance is the delete-one-seed jackknife of the contrast itself, leaving seed
  i out of both arms, because the arms share seeds and pre-trained weights. z was reset from 2.394
  (3 contrasts) to 2.2414 (2 contrasts) before any fit, because the convex path failed its placebo
  gate. A t interval with 7 degrees of freedom is reported beside it.
- **Verdict map.** A contrast is supported if its upper bound is below 0 and at least 7 of 10 seed
  pairs are below 0, refuted if its lower bound is at or above 0, and inconclusive otherwise. The
  size is met if a path's upper bound is at or below -0.05 and failed if every path's lower bound is
  above -0.05. The experiment is supported if CP or CV is supported and the same path meets the
  size, small gain if CP or CV is supported without it, partly supported if only CL is supported,
  refuted if every entering contrast is refuted or, with no contrast supported, every lower bound is
  above -0.05, and inconclusive otherwise. The threshold is 0.05 points, because the paths add a
  pipeline step.
- **Metrics and baselines.** CRPS (2 times the mean pinball loss over NGED's 13 delivery levels, in
  points of effective capacity: series 27 is 384.3 MW and series 28 is 170.9 MW), the normalised MAE
  of the median, the MAE and mean error of the median in MW, q05 to q95 coverage, and q01, q05, q95,
  and q99 coverage and pinball loss. The baselines are month-by-half-hour climatology and the
  production manual heuristic, as experiment 753 stored them.
- **Gates.** Arm S1 (the S-cap code with `r` fixed at 1, seed 0, folds 2025-12 and 2026-06) must
  reproduce experiment 753's stored arm S to within 1e-3 of capacity (loose above 1e-4). A path
  enters S-cap if its farm spread is under 2.0 and its placebo 95th percentile is under 0.40 (the
  0.20 line of experiment 474 is also reported). The median recovery band of 0.40 to 1.60 applies to
  the agreement table only.
- **Seed variance is a paired jackknife.** Experiment 750's 0.12-point noise floor is for 10 seeds
  against 10 independent seeds, so pairing narrows the interval here, and the page prints the
  measured half-width and the minimum detectable effect.
- **Reviews that ran.** An Opus plan review, an Opus code review, an Opus re-review of the fixed
  code, an Opus smoke and pre-long-run review, an Opus results review, and an Opus audit (triggers
  fired), each with its findings triaged. The audit is stored in the private data folder.
- **Not applicable:** load-shift scenarios, a gallery of simulated generators (nothing is
  simulated), and a plot of every arm's tail, because the tail table is in the Checks list. No
  metered generator's series is published.

## Files

- **`ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test/e00755_common.py`**: the
  constants and helpers that the capacity scripts share, including the season-year window.
- **`e00755_inputs.py`**: builds the shared inputs once on CPU (the cleaned readings through
  experiment 753's loader, CAMS and ERA5 irradiance and temperature, the plant shapes `u_dc` and
  `s_ac`, and PV_Live's generation and capacity).
- **`e00755_convex.py`**: the convex fit and its knee profile.
- **`e00755_probe.py`**: the surrogate probe and its donor-day readout.
- **`e00755_probe750.py`**: the lag-masked probe of experiment 750's stored fine-tuned neural
  networks, a cross-check outside the verdict.
- **`e00755_inject.py`**: the recovery calibration by farm injection and the placebo. It writes
  scalars only.
- **`e00755_paths.py`**: builds the monthly as-of capacity paths, applies the recovery gate, and
  writes the frozen-path marker.
- **`e00755_table.py`**: builds the agreement table and the knee table.
- **`e00755_capacity_figures.py`**: draws the capacity charts.
- **`e00755_scap_common.py`**: the constants, paths, review markers, and the capacity-ratio column
  of the S-cap arms.
- **`e00755_model.py`**: experiment 753's arm S neural network with the ratio multiplied into its
  solar columns.
- **`e00755_fit.py`**: the per-arm fit wrapper (step 2, fine-tuning, assembly, and readout) of arms
  S1, SP, SL, and SQ.
- **`e00755_gate.py`**: the known-answer gate of arm S1 against experiment 753's arm S.
- **`e00755_score.py`**: the per-row losses and seed-jackknife sums of the control and the S-cap
  arms.
- **`e00755_report.py`**: prints every number the page quotes, and writes the headline numbers.
- **`e00755_checks.py`**: experiment 753's checks, run on the control and the S-cap arms.
- **`e00755_figures.py`**: draws the S-cap charts.
- **`e00755_posthoc.py`**: the post hoc split of the contrasts by load-factor decile, and the mean
  ratio `r` of each refit against that refit's contrast.
- **`e00755_audit_audit.py`, `e00755_audit_analyse.py`, and `e00755_audit_bias.py`**: the
  independent audit. The first re-derives the contrasts from the raw stored predictions and writes
  `audit/`, the second decomposes the contrasts, and the third analyses the bias of the median. The
  committed copies of these three scripts were tidied for the linters after the numbers were
  produced, and were not run again.
- **`gpu.sh`, `run_capacity.sh`, `run_fits.sh`, and `run_score.sh`**: the launcher and the chains
  for the capacity stage, the fits, and the scoring.
- **`test_e00755_capacity_guards.py` and `test_e00755_guards.py`**: guard tests of the capacity
  scripts and of the S-cap arms.
- **`data/ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test/`**: written by the
  experiment. It holds one folder per arm (`S1`, `SP`, `SL`, `SQ`) with the fitted neural networks,
  forecasts, and checks, and `capacity/` (the agreement and knee tables, the pooled recoveries, the
  paths, and per-farm recoveries that stay private), `inputs/` (the shared inputs, the gate record,
  and the validation record), `scores/`, `logs/` (`report.txt`, `checks_stdout.txt`,
  `phase_times.tsv`), `posthoc/`, `probe750/`, `reviews/` (the review markers), and
`figures_held_back/` (the unpublished recovery-by-injected-size chart, and draft copies of the
  published charts). The metered-generator data enter only as pooled scalars: no label, size, date,
  or series of an individual generator is in any published file.
- **`data/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/`**: read, arm
  S's 120 pre-trained states and its stored forecasts (the control), from [experiment
  753](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md).
- **`data/ml-experiments/00750-gsp-lag-network-ten-seeds/`**: read, the stored fine-tuned neural
  networks for the cross-check probe ([experiment
  750](../00750-gsp-lag-network-ten-seeds/result.md)).
- **`data/studies/downloads/market/pv_live_gsp/pv_live_gsp.parquet`**: read, PV_Live's half-hourly
  generation and `capacity_mwp` for grid supply points 24 and 298.
