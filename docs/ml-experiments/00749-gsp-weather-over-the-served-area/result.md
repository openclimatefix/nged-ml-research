---
id: "00749"
slug: gsp-weather-over-the-served-area
title: >-
  Does the grid supply point neural network forecast better when it also reads the weather forecast
  averaged over the area each grid supply point serves?
theme: production-reference-and-best-guess
also_relevant_to:
  - weather-products-and-blending
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores area-weight tables, area-mean weather tables built from
  data already on disk (the ECMWF ENS archive and the ERA5 box of experiment 607), and 2 arms x 12
  folds x 5 seeds of fitted networks and forecasts; (2) more than one design could test the idea
  (extra columns beside the single cell, or swapping the single cell for the area mean), and this
  experiment tests the first, which the maintainer agreed in outline, with a same-column-count
  placebo control; (3) it spans experiment 740's import closure (the chain of experiment 669),
  whose callers cannot be named without searching; (4) it touches no serving path and no
  degradation rule; (5) it changes no contract. Opus plan review, Opus code review, a second Opus
  review of the fixed code, a smoke test, an Opus review of the write-up against the printed
  report, an Opus prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 740's arm R, the lag-enabled mixture-density neural network for the 2 grid supply
  points (GSPs), reads the ECMWF ENS weather forecast at one cell: the H3 resolution-5 cell holding
  the GSP's own map point. That point lies outside the area the GSP serves, 34 km from the area's
  centre at Walpole (series 27) and 38 km at Bicker Fen (series 28), and the area is the union of
  the polygons of the Primaries each GSP feeds. Adding the ENS mean shortwave irradiance,
  temperature, and wind speed averaged over the served area, beside the single-cell columns, lowers
  the network's CRPS at both GSPs, most at midday, because embedded solar output and demand respond
  to the weather where the customers are.
prediction: >-
  Written before any fit. Arm A (area-mean columns) has a lower CRPS over NGED's 13 delivery levels
  than arm P (placebo columns, same count) at series 28 and at series 27, each by at least 0.10
  points of capacity, with the gain larger in the 09:00 to 15:00 UTC valid-time band than over the
  whole day. At series 28 arm A also moves the share of readings below the median toward 50% and
  shrinks the midday mean error of the median (experiment 748 found 54.7% below the median and a
  midday median that is too high). The prediction can fail: an ENS cell already spans about 250
  km², the served areas are 640 to 710 km², and the weather 35 km away may be close enough.
decision_rule: >-
  Threshold 0.10 points of CRPS (about 1% of arm R's CRPS at either GSP), because the change adds a
  pipeline step to production: an area-weight table per GSP and three area-mean columns built from
  ENS cells production already ingests. Contrasts, each arm A minus arm P, CRPS over the 13 delivery
  levels, all 12 folds, all leads, 5 seeds per arm paired by seed: C1 series 28 (Bicker Fen, D1);
  C2 series 27 (Walpole, D6). Intervals: two-sided 97.5% (Bonferroni over 2) paired month-block
  bootstrap over the 12 monthly blocks from `studies.bootstrap`, fed per-seed losses. Per contrast:
  a gain if the interval lies wholly below zero and the point estimate is at most -0.10; a small
  gain if the interval lies wholly below zero and the point estimate is above -0.10; a loss if the
  interval lies wholly above zero; inconclusive otherwise. Verdict map: supported if C1 and C2 are
  both gains; partly supported if one is a gain and the other is not a loss; small gain if neither
  is a gain, at least one is a small gain, and neither is a loss; refuted if either is a loss and
  neither is a gain; inconclusive otherwise. Placebo check (an audit trigger, not a verdict input):
  arm P minus stored arm R seeds 0 and 1 should move CRPS by less than the 0.18-point seed-noise
  margin of experiment 740. Reported but not in the verdict: the midday (09:00 to 15:00 UTC valid
  time) contrasts, contrasts by lead day, the share of readings below the median, and the mean
  error of the median in MW at series 28.
benchmark: >-
  Arm P, the same-column-count placebo (arm R's recipe plus three duplicated single-cell columns),
  refitted on the same folds and seeds. References: experiment 740's stored arm R forecasts (seeds
  0 and 1), month-by-half-hour climatology, and the production manual heuristic, as stored by
  experiment 740.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (D6 384.3 MW, D1 170.9 MW), as 2 times the mean pinball
  loss over NGED's 13 delivery quantile levels; the normalised MAE of the median (percent of
  capacity); the MAE and mean error of the median in MW; the share of readings below the median;
  q05 to q95 coverage; and q01, q05, q95, and q99 coverage and pinball loss, by series, arm, lead
  day, valid-time band, and month.
protocol: none
date: 2026-12-04
---

**Plan.** This page is the plan of experiment 749, written before any fit. It becomes the write-up
when the experiment finishes.

**We ask whether the grid supply point neural network forecasts better when it can see the weather
where the customers are.** The network forecasts the power flow at two grid supply points (GSPs),
the substations where the transmission grid feeds NGED's distribution network: Bicker Fen 132kV
(series 28) and Walpole 132kV (series 27). It reads the ECMWF ensemble weather forecast (ENS) at a
single cell, the one over the GSP's own map point. Each GSP's map point lies outside the area of the
Primaries it feeds, 38 km from the area's centre at Bicker Fen and 34 km at Walpole. [Experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md) found that the median
forecast at Bicker Fen is too high at midday, and that midday export there grew from 30 MW in spring
2024 to 113 MW in spring 2026 as embedded solar spread. A cell 38 km from the solar panels cannot see
the clouds over them.

## Design

**Two arms, refitted on the same 12 monthly folds with 5 seeds each.**

- **Arm A (area):** experiment 740's arm R recipe plus three columns: the ENS ensemble-mean
  shortwave irradiance, 2-metre temperature, and 10-metre wind speed, each averaged over the GSP's
  served area. Pre-training rows get the same three columns from ERA5, averaged over the same area,
  as arm R's pre-training rows get their single-cell weather from ERA5.
- **Arm P (placebo):** arm R's recipe plus three columns that duplicate the single-cell shortwave,
  temperature, and wind speed (ENS in fine-tuning and testing, ERA5 in pre-training). Arm P has the
  same column count as arm A and carries no new information.
- **References:** experiment 740's stored arm R forecasts (seeds 0 and 1), month-by-half-hour
  climatology, and the manual heuristic.

**The served area of a GSP is the union of the area polygons of the Primaries it feeds.** The
polygons are in `NGED/metadata.parquet` (`area_wkt`), and the hierarchy in
`NGED/substation_hierarchy_2026-10-15/Substations.csv` maps each Primary to its GSP. All 30
substations in the hierarchy are in the metadata. Each ENS H3 resolution-5 cell gets a weight equal
to the share of the served area that falls in it, computed by filling the area with H3 resolution-9
cells and counting them per parent cell. Each ERA5 0.25-degree grid point gets the share of the
served area in its grid box. The weights sum to 1 per GSP.

**The three area columns enter through the existing B1 path of the network.** B1 is the block of
14 trailing-weather columns that arm R already feeds to its weather encoder. The new columns are
appended to B1 in pre-training, fine-tuning, and testing, and the encoder's input width grows by 3.
At the lag times the B1 slots read zero, as they do in arm R.

**Every weather value is known at the forecast origin.** The ENS area means come from the 00:00 UTC
run of the origin day, the run arm R's single-cell columns use, published before the 09:00 UTC
native origin. A test asserts that every test row's ENS init time is at or before its origin.
ERA5 enters pre-training only, as in arm R. A missing ENS run fails the build, as in arm R, and no
fallback is needed on the backtest year, where every run is present; production's fallback to the
latest available run applies unchanged.

## Standing practices

- **Followed:** monthly refits on arm R's schedule; cleaned data with `substation_zero` half-hours
  dropped (counts reported per fold); saved networks and loss histories; reuse of stored arm R
  forecasts as a reference; the tail table; example forecasts (a day-ahead and a full 14-day
  horizon, winter and summer, at both GSPs); training and validation loss plots; per-phase time
  log; review gates checked by the phases script.
- **Departed from:** the four-month screen, because the full year costs about 1.5 GPU-process-hours
  for both arms, so a screen would save under an hour; the D15 and D18 cut, which does not apply to
  GSPs.
- **Not applicable:** load-shift scenarios, the synthetic world gallery, generator anonymisation
  (both series are substations).

## Compute

- Arm R took about 0.25 GPU-process-hours for 12 folds x 2 seeds in experiment 740, so 2 arms x 12
  folds x 5 seeds is about 1.3 GPU-process-hours; the stop line is 2.5 GPU-process-hours.
- Building the area-mean tables reads about 12 ENS cells per daily run over 944 runs and the ERA5
  box, on cores 30-31 under a 16 GB memory cap.

## Files

To be written when the experiment finishes.
