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
  folds x 10 seeds of fitted networks and forecasts; (2) more than one design could test the idea
  (extra columns beside the single cell, swapping the single cell for the area mean in the lag-time
  weather as well, or a control area away from the customers), and this experiment tests only the
  first, which the maintainer agreed in outline, with a same-column-count placebo control, so a null
  result covers only appended columns; (3) it spans experiment 740's import closure (the chain of
  experiment 669), whose callers cannot be named without searching; (4) it touches no serving path
  and no degradation rule; (5) it changes no contract. Opus plan review, Opus code review, a second
  Opus review of the fixed code, a smoke test, an Opus review of the write-up against the printed
  report, an Opus prose review, and an audit if a trigger fires.
hypothesis: >-
  Experiment 740's arm R, the lag-enabled mixture-density neural network for the 2 grid supply
  points (GSPs), reads the ECMWF ENS weather forecast at one cell: the H3 resolution-5 cell holding
  the GSP's own map point. That point lies outside the GSP's region in NESO's GSP boundary map, about
  26 km from the region's centre at Walpole (series 27) and 16 km at Bicker Fen (series 28), and
  outside the Primaries each GSP feeds. Appending three columns to the network's trailing-weather
  block (B1), holding the ENS mean shortwave irradiance, temperature, and wind speed averaged over
  the NESO region, lowers the network's CRPS at the GSPs, most at midday. The experiment does not
  test why: a gain could come from where the customers are or from smoothing the ENS over a larger
  area.
prediction: >-
  Written before any fit. Arm A (area-mean columns) has a lower CRPS over NGED's 13 delivery levels
  than arm P (placebo columns, same count), by at least 0.10 points of capacity pooled over both
  GSPs, and at each GSP. Outside the verdict, the gain is larger in the 09:00 to 15:00 UTC valid-
  time band than over the whole day, and at series 28 arm A moves the share of readings below the
  median toward 50% and shrinks the midday mean error of the median (experiment 748 found 54.7%
  below the median and a midday median that is too high). The prediction can fail: the NESO regions
  cover about 1,830 to 1,960 square km against about 250 square km for one ENS cell, the region may
  span only a few distinct ENS grid points, and the weather 16 to 26 km away may be close enough.
decision_rule: >-
  Threshold 0.10 points of CRPS (about 1% of arm R's CRPS at either GSP), because the change adds a
  pipeline step to production: an area-weight table per GSP and three area-mean columns built from
  ENS cells production already ingests. Pre-fit stop rule: if the served area's ENS weights fall on
  the same 0.25-degree source points as the home cell, or the correlation of area-mean and home-cell
  midday (09:00 to 15:00 UTC) ENS shortwave exceeds 0.995 at both GSPs, stop before fitting and
  report the descriptive check. Primary contrast C0: arm A minus arm P, CRPS over the 13 delivery
  levels averaged over the two GSPs with equal weight, all 12 folds, all leads, 10 seeds per arm
  paired by seed (seed s gives both arms the same initial weights and batch order). Interval: two-
  sided 95% paired month-block bootstrap over the 12 monthly blocks from `studies.bootstrap`, on the
  mean over the 10 seed pairs. Secondary contrasts C1 (series 28, Bicker Fen, D1) and C2 (series 27,
  Walpole, D6), the same at 97.5% (Bonferroni over 2). Seed rule: A beats P in at least 8 of the 10
  seed pairs on C0. Map: supported if C0's interval lies wholly below zero, its point estimate is at
  most -0.10, the seed rule holds, and neither C1 nor C2 has an interval wholly above zero; partly
  supported if C0 meets those conditions except that C1 or C2 has an interval wholly above zero (a
  loss at one GSP), which also triggers an audit; small gain if C0's interval lies wholly below zero
  and the seed rule holds but the point estimate is above -0.10; not supported if C0's interval lies
  inside plus or minus 0.10; refuted if C0's interval lies wholly above zero; inconclusive
  otherwise. Placebo check (audit trigger 5): arm P minus experiment 740's stored arm R seeds 0 and
  1 should move CRPS by no more than the half-width of its own paired interval. The midday
  contrasts, contrasts by lead day, the share of readings below the median, and the mean error of
  the median in MW at series 28 are reported and are not in the verdict.
benchmark: >-
  Arm P, the same-column-count placebo: arm R's recipe plus three columns holding the home cell's
  shortwave, temperature, and wind speed built by the same code path as arm A's columns with weight
  1 on the home cell (ENS in fine-tuning and testing, ERA5 in pre-training), refitted on the same
  folds and seeds. References: experiment 740's stored arm R forecasts (seeds 0 and 1), month-by-
  half-hour climatology, and the production manual heuristic, as stored by experiment 740.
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
single cell, the one over the GSP's own map point. Each GSP's map point lies outside the GSP's
region in NESO's boundary map and outside the area of the Primaries it feeds: 38 km from the
centre of the Primaries' area at Bicker Fen and 34 km at Walpole. [Experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md) found that the median
forecast at Bicker Fen is too high at midday, and that midday export there grew from 30 MW in spring
2024 to 113 MW in spring 2026 as embedded solar spread. A cell 38 km from the solar panels cannot see
the clouds over them.

## Design

**Two arms, refitted on the same 12 monthly folds with 10 seeds each.**

- **Arm A (area):** experiment 740's arm R recipe plus three columns appended to its
  trailing-weather block (B1): shortwave irradiance, 2-metre temperature, and 10-metre wind speed,
  each averaged over the GSP's served area. Fine-tuning and test rows take the ENS ensemble mean;
  pre-training rows take ERA5 from the 0.25-degree box of [experiment
  607](../00607-bakeoff-extend-cached-inputs-to-2026-10-31/result.md).
- **Arm P (placebo):** arm R's recipe plus three columns built by the same code with weight 1 on the
  GSP's home cell, so both arms' new columns come from ERA5 in pre-training and from ENS afterwards.
  Arm P has the same column count and parameter shapes as arm A and carries no new information.
  Arm R's own pre-training shortwave is CAMS, so the placebo is not a plain copy of arm R's columns.
- **References:** experiment 740's stored arm R forecasts (seeds 0 and 1), month-by-half-hour
  climatology, and the manual heuristic.

**What a null result covers.** At each lag's own time the network reads the single-cell weather and
the B1 slots read zero, as in arm R, so arm A shows the area weather on the target side only. A
null result therefore rules out appended columns, not area weather in general. A swap arm (area
means in place of the single-cell columns, at the lag times too) is the next step if arm A shows a
gain or a null.

**The served area of a GSP is its region in NESO's GSP boundary map.** NESO publishes [GIS
boundaries for GB grid supply points](https://www.neso.energy/data-portal/gis-boundaries-gb-grid-supply-points)
under the NESO Open Data Licence. The release used is GSP Regions 20260209, whose regions are
approximate Thiessen polygons around the lowest-level electricity network assets, each assigned to a
GSP. Series 27 takes region `WALP_B`, the East Midlands side of Walpole, and series 28 takes region
`BICF_1`. The file stays in the private data folder.

**The NESO regions contain the areas of the Primaries each GSP feeds, and are 2.6 to 2.9 times
larger.** The union of the Primary polygons in `NGED/metadata.parquet` (`area_wkt`), with
`NGED/substation_hierarchy_2026-10-15/Substations.csv` mapping each Primary to its GSP, covers
about 630 square km at Walpole and 700 square km at Bicker Fen. The NESO regions cover about 1,960
and 1,830 square km, and each holds 99.8% of its Primary union. Neither NESO region contains its
GSP's map point: Walpole's point lies in `WALP_1`, the side of Walpole that UK Power Networks
serves, and Bicker Fen's point lies in `WALP_B`. Arm P's home cell stays the cell over the map
point, the cell arm R reads. The descriptive check reports both areas, and only the NESO region
enters the fits. Each GSP also feeds EHV and HV customers that have a map point and no polygon: 5
at Bicker Fen and 8 at Walpole. The write-up says how many of them fall inside the NESO region.

**Weights.** The served area is filled with H3 resolution-9 cells, each counted by its centroid.
Each ENS H3 resolution-5 cell gets the share of resolution-9 cells whose parent it is. Each ERA5
0.25-degree point gets the share whose centroid lies nearest to it. Weights sum to 1 per GSP. The
code asserts that the ERA5 box covers every centroid, that every weighted ENS cell has all 51
members in every run used, and that every new column is finite.

**Units and time conventions match the single-cell columns.** A known-answer test runs the area code
with weight 1 on the home cell and must reproduce the `mean_*` columns of experiment 633's ENS
summaries and the ERA5 features of the pre-training rows to within 1e-5. ENS cells are upsampled to
half-hours with the existing routine before weighting; wind speed is computed per member from its
two components before the ensemble mean. ERA5 shortwave is converted from an hourly accumulation in
J per square metre to W per square metre, temperature from K to degrees C, and the ERA5T rows
(`expver` 0005, 2026-10 only) are kept explicitly.

**Every weather value is known at the forecast origin.** The ENS area means come from the 00:00 UTC
run of the origin day, the run arm R's single-cell columns use, published before the 09:00 UTC
native origin. Fine-tuning and test rows join through arm R's existing run lookup. A test asserts
every test row's ENS init time is at or before its origin, and experiment 740's hidden-data gate is
rerun with the new columns. ERA5 enters pre-training only, as in arm R. A missing ENS run fails the
build, as in arm R; every run is present in the backtest year, and production's fallback to the
latest available run applies unchanged.

**A descriptive check runs before any fit.** It reports, per GSP, the weighted ENS cells and the
distinct 0.25-degree points behind them, maps of the served area, the cells, and the GSP's point,
and the correlation and root-mean-square difference between the area mean and the home cell for
midday shortwave, temperature, and wind speed, in ENS and in ERA5. The stop rule in the decision
rule applies to it.

## Part B: do PV_Live's solar estimates explain arm R's daytime errors?

**Part B is a read-only diagnostic on experiment 740's stored arm R forecasts, run on the CPU before
any fit.** It adds no arm and no verdict, and every number from it is labelled interim. The
maintainer named the source.

**The source is Sheffield Solar's [PV_Live](https://www.solar.sheffield.ac.uk/pvlive/) estimate of
solar generation per GSP region.** PV_Live's region names match NESO's: `BICF_1` is PV_Live
`gsp_id` 24 (series 28) and `WALP_B` is `gsp_id` 298 (series 27), both in the East Midlands
(PV_Live `pes_id` 11). The fetch holds half-hourly generation in MW, installed capacity in MWp, and
the time of the latest revision, from 2024-01-01 to 2026-12-01; `datetime_gmt` marks the end of
each half-hour. The values are the revision current at fetch time, so they are ex post.

**The diagnostic regresses the daytime error of arm R's median on the PV_Live estimate.** The
error is the reading minus the median forecast in MW, on the half-hours ending 09:00 to 15:30 UTC
(experiment 748's midday block), both seeds, by GSP, month, and lead day. Experiment 748 stored the
opposite sign, and its numbers are negated for comparison. Three fits, each in MW:

- **Generation:** the error on PV_Live generation. Season and time of day confound this slope, so it
  partly measures the daily shape of the error.
- **Generation within the half-hour of day:** the same, after removing each half-hour-of-day mean
  from both sides.
- **Anomaly:** the error on the PV_Live load factor minus its month-by-half-hour mean over the
  backtest year, times capacity, which isolates sunnier- or cloudier-than-usual half-hours. The
  anomaly averages to zero within each month, so this fit cannot explain a bias that lasts a month;
  it tests only misses at the scale of half-hours and days.

**The load factor uses PV_Live's `capacity_mwp` column.** PV_Live also publishes
`installedcapacity_mwp`, which is a few percent higher.

**Outputs:** each slope (MW of error per MW of PV_Live generation) with a 95% month-block interval,
R² by month and lead day, the midday mean error with the MW the fit explains, and experiment 748's
bias tables as the baseline (series 28 only, the series 748 diagnosed). A slope near -1 on the
anomaly would mean the network misses embedded solar output nearly one for one. Only valid times
before 2026-07-01 may inform any later choice of input; the backtest year to 2026-10 is reported
for description.

**Whether PV_Live is knowable at the origin decides any later input proposal.** PV_Live publishes
an initial estimate shortly after each half-hour and revises it later; the fetched table holds only
the latest revision. The write-up states the publication lag and revision size from PV_Live's
documentation before any proposal to use PV_Live as an input, and an input experiment would need
the initial estimates.

## Power

**Seed noise alone allows a 97.5% half-width of about 0.065 points per GSP with 10 seed pairs.** The
estimate comes from the monthly CRPS gap between arm R's two seeds in experiment 740 (0.21 points
for one pair), scaled by the square root of the pair count; the pooled contrast's 95% half-width is
about 0.04 points. Month-to-month variation in the true effect widens both.

## Standing practices

- **Followed:** monthly refits on arm R's schedule; cleaned data with `substation_zero` half-hours
  dropped (counts reported per fold); saved networks and loss histories; reuse of stored arm R
  forecasts as a reference; the tail table (q01, q05, q95, and q99 coverage and pinball loss) and
  cold winter nights; example forecasts (a day-ahead and a full 14-day horizon, winter and summer,
  at both GSPs); training and validation loss plots; per-phase time log; review gates checked by
  the phases script; a "fits starting" line to the manager; every job in a memory-capped
  `systemd-run` scope with 1 BLAS thread.
- **Advice followed:** experiment 740's advice to compare retrained networks with several seeds and
  a seed-noise estimate from more than one seed pair; arm P's spread over 10 seeds is reported as
  the new estimate.
- **Departed from:** the four-month screen, because the full year costs about 2.5
  GPU-process-hours for both arms; the D15 and D18 cut, which does not apply to GSPs; the
  avoidable-curtailment cost, because no generator forecasts are fitted.
- **Not applicable:** load-shift scenarios, the synthetic world gallery, generator anonymisation
  (both series are substations).

## Compute

- Arm R took about 0.25 GPU-process-hours for 12 folds x 2 seeds in experiment 740, so 2 arms x 12
  folds x 10 seeds is about 2.5 GPU-process-hours; the stop line is 4 GPU-process-hours.
- Building the area-mean tables reads about 12 ENS cells per daily run over 944 runs and the ERA5
  box, on cores 30-31 under a 16 GB memory cap. The scorer streams one fold at a time; its expected
  peak is under 3 GB (740's scorer peaked at about 2.6 GB with 2 seeds), and the measured peak is
  recorded.

## Files

To be written when the experiment finishes.
