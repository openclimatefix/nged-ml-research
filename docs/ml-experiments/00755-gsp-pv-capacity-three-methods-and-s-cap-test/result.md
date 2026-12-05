---
id: "00755"
slug: gsp-pv-capacity-three-methods-and-s-cap-test
title: >-
  Do three estimates of the solar capacity behind the two grid supply points agree, and does
  multiplying experiment 753's solar column by any of them lower the forecast's CRPS at Bicker Fen?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores three S-cap arms of 120 fine-tuned networks each, plus
  capacity paths and recovery tables; (2) more than one design is defensible (the probe cannot run
  as a season-year path on a stored grid supply point network, so a surrogate probe is used); (3) it
  runs experiment 753's reviewed scripts through a subclass, and the import closure cannot be named
  without searching; (4) it touches no serving path and no degradation rule; (5) it changes no
  contract. The manager's brief sets the reviews: Opus for the plan, the code, a second review of
  the fixed code, the results, the write-up, and the prose.
hypothesis: >-
  A forecast of series 28 (Bicker Fen 132kV, D1) from experiment 753's arm S (the lag-enabled
  mixture-density neural network with a clipped solar column) improves at days 0 to 5 if its solar
  column is multiplied by an estimate of the solar capacity behind the grid supply point that
  changes over time, because the unmetered solar there grew (PV_Live's capacity at that point rose
  from 113 to 297 MWp between 2022 and 2026) and the network otherwise has to infer the growth from
  its power lags. The three estimates are a surrogate for the donor-day probe, the convex fit on
  CAMS and ERA5 irradiance, and PV_Live's capacity_mwp.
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
  minus z times the square root of the data variance (a month-block bootstrap, 20,000 resamples)
  plus the seed variance (delete-one-seed jackknife of the contrast itself, leaving seed i out of
  both arms, because the arms share seeds and pre-trained weights), a Bonferroni-corrected
  interval (z = 2.394 was planned for 3 contrasts and was reset to 2.2414 for 2 contrasts before
  any fit, because the convex path failed its placebo gate), reported beside a t interval with 7
  degrees of freedom over the 8 blocks. A path that fails the recovery gate leaves the set, and z
  is reset before any fit. Per contrast, supported if the upper bound is below 0 and at least 7 of
  10 seed pairs are below 0, refuted if the lower bound is at or above 0, inconclusive otherwise.
  The size prediction is met if any path's upper bound is at or below -0.05 and failed if every
  path's lower bound is above -0.05. The experiment is supported if CP or CV is supported and the
  same path meets the size, small gain if CP or CV is supported without it, partly supported if
  only CL is supported (PV_Live looks ahead, because the download holds its latest revision),
  refuted if every entering contrast is refuted or, with no contrast supported, every lower bound
  is above -0.05, and inconclusive otherwise. No seeds are added after the scores are read. A path
  that would add a model and a data feed to production needs a gain of 0.05 points, which is the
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
production_status: not-for-production
adopted_in: none
---

## Plan overview

**This page is the plan, committed before any number exists.** The full plan is the Opus plan of
2026-12-05; the sections below hold the commitments that decide the verdict.

## Three limits stated before the run

- **The donor-day probe runs as a CPU surrogate.** No stored grid supply point network gives a
  capacity path over time, because the networks read power lags and carry no time input. The probe
  therefore reads a small lag-free multilayer perceptron fitted per window, and every table labels
  it "surrogate probe". The 0.68 recovery of experiment 621 does not transfer, so the recovery is
  re-measured at each grid supply point by injecting an anonymised metered farm.
- **PV_Live's capacity_mwp is its latest revision.** Every row was updated on or after 2026-05-09,
so
  the PV_Live path looks ahead and is an optimistic bound.
- **A 0.05-point gain is below the noise floor.** The expected verdict is inconclusive.

## Paths and the S-cap column

- Each path is evaluated at monthly knots from data at least 7 days old (48 hours for PV_Live). The
  surrogate probe falls back to quarterly knots if its measured time exceeds 3 hours on 8 workers.
- The S-cap column is arm S's two solar columns multiplied by r = C(origin) / C(refit), so r is 1 on
  every test row, and the pre-trained arm S networks are reused unchanged. S-cap acts in step 2 and
  fine-tuning only.
- Recovery is measured by injecting four metered farms at 20 and 40 MW into series 27 and 28
  (season-years 2023/24 and 2024/25), with a profile placebo. The recovery divisor cancels in the
  ratio r, so a path enters S-cap on its farm spread (under 2.0) and its placebo 95th percentile
  (under 0.40) only; the median recovery band of 0.40 to 1.60 applies to the agreement table. The
  page publishes scalar recoveries only: any series from an injected run would expose the farm.

## Required cross-check

A CPU probe of experiment 750's stored fine-tuned arm R networks with the power lags marked
missing, at the 12 refits, gives a lag-free capacity level per refit beside the surrogate. It is
the only check on the probe method the brief named, so it is required.

## Compute and stop rules

- About 2.1 GPU-process-hours (smoke, a gate that reproduces arm S seed 0, three arms at about 0.6
  each); a mandatory stale-path arm (PV_Live path lagged 12 months, which is information known
  at the
  origin) adds about 0.6, for about 2.7 in total. Stop at 4.0 and ask the manager. Cores 8 to
  15, one GPU process,
  under 6 GB on disk.
- Stop if the gate fails 1e-3 of capacity against experiment 753's arm S seed 0, if any guard test
  fails, or if any fit's loss is NaN.

## Standing practices

The experiment follows monthly refits, cleaned data, the series 28 sign repair, saved models, reuse
of stored predictions, origin-time guards by test, streamed scoring, and a per-phase time log. It
does not apply the Primary D15 and D18 cut, because those are Primaries.
