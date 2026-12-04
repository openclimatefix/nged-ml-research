---
id: "00749"
slug: gsp-weather-over-the-served-area
title: >-
  Does the grid supply point neural network forecast better when it also reads the weather forecast
  averaged over the area each grid supply point serves?
theme: production-reference-and-best-guess
also_relevant_to:
  - weather-products-and-blending
status: finished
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
  GSPs, and at each GSP. Outside the verdict, the gain is larger in the 09:00 to 15:00 UTC
  valid-time band than over the whole day, and at series 28 arm A moves the share of readings below the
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
  paired by seed (seed s gives both arms the same initial weights and batch order).
  Interval: two-sided 95% paired month-block bootstrap over the 12 monthly blocks from
  `studies.bootstrap`, on the mean over the 10 seed pairs. Secondary contrasts C1 (series 28, Bicker Fen, D1) and C2 (series 27,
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
  folds and seeds. References: experiment 740's stored arm R forecasts (seeds 0 and 1),
  month-by-half-hour climatology, and the production manual heuristic, as stored by experiment 740.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (D6 384.3 MW, D1 170.9 MW), as 2 times the mean pinball
  loss over NGED's 13 delivery quantile levels; the normalised MAE of the median (percent of
  capacity); the MAE and mean error of the median in MW; the share of readings below the median;
  q05 to q95 coverage; and q01, q05, q95, and q99 coverage and pinball loss, by series, arm, lead
  day, valid-time band, and month.
protocol: none
date: 2026-12-04
verdict: not supported
best_arm: >-
  None. No neural network was fitted: the stop rule written before the run fired, because the
  ECMWF ensemble-mean weather averaged over each GSP's NESO region was almost identical to the
  weather at the cell over the GSP's map point (the home cell).
headline: >-
  Midday ENS ensemble-mean shortwave averaged over the NESO region correlated 0.9995 with the home
  cell at Bicker Fen (series 28) and 0.9991 at Walpole (series 27), above the pre-registered 0.995
  stop limit, so arms A and P were not fitted. Post hoc, after removing the month-by-half-hour
  cycle, the correlation was still 0.995 to 0.999 on lead days 0, 1, 2, and 3 onwards, and the
  area mean tracked Sheffield Solar's PV_Live solar anomaly about as well as the home cell (0.800
  against 0.798 at Bicker Fen, 0.801 against 0.791 at Walpole, on lead day 0). Interim, with
  PV_Live values known only after the event: arm R's midday error moved by -0.75 MW (95% interval
  -0.91 to -0.62) at Bicker Fen and -1.61 MW (-1.82 to -1.39) at Walpole per MW of unusual solar
  output, on valid times before 2026-07-01.
lessons: >-
  At these two GSPs, averaging the ECMWF ensemble-mean shortwave over a region of about 1,900
  square km added almost no information beyond the home cell 16 to 26 km away. Arm R nevertheless
  misses a large share of day-to-day changes in embedded solar output at Bicker Fen: about half on
  lead day 0, about three quarters from lead day 4, and 88% on lead day 13. The miss is not caused
  by where the ENS is sampled; whether it comes from the ENS's skill or from how the network uses
  the ENS was not tested. The anomaly regression cannot explain experiment 748's month-long
  offsets, because the anomaly averages to zero within each month.
take_home_message: >-
  Averaging the ECMWF ensemble weather forecast over the whole area a grid supply point serves gives
  almost exactly the same numbers as the single grid cell the grid supply point forecast already
  reads, so the experiment stopped before training any neural network. The grid supply point
  forecast does miss much of the day-to-day swing in output from solar panels inside the
  distribution network, but where the weather forecast is sampled is not the cause.
advice:
  - >-
    Do not average the ECMWF ENS ensemble mean over a GSP's area to sharpen the weather input: over
    regions of about 1,900 square km at Bicker Fen and Walpole the midday shortwave anomaly
    correlated 0.995 to 0.999 with the GSP's home cell (post hoc check in the Verdict).
  - >-
    State a similarity stop rule on anomalies with the daily and seasonal cycle removed, not on raw
    values, which carry the cycle and overstate how alike two weather series are (Verdict).
  - >-
    Expect the GSP network's midday error to follow unusual solar output: about -0.75 MW per MW at
    Bicker Fen and -1.6 MW per MW at Walpole, steeper at long leads, on ex-post PV_Live estimates
    (Part B).
  - >-
    Map a GSP to PV_Live or NESO regions by the region's code (BICF_1 is PV_Live gsp_id 24, WALP_B
    is 298): the GSP's own map point lies outside its region at both GSPs (Verdict table and
    Method).
  - >-
    Check PV_Live's publication lag and revision size before proposing it as a forecast input: this
    experiment used only the latest revision (Part B).
production_status: not-for-production
adopted_in: none
---

**Take-home.** Averaging the European Centre for Medium-Range Weather Forecasts (ECMWF) ensemble
weather forecast (ENS) over the whole area a grid supply point serves gives almost the same numbers
as the single grid cell, about 250 square km, that the grid supply point forecast already reads.
The experiment therefore stopped before training any neural network. The grid supply point forecast
does miss much of the day-to-day swing in output from solar panels connected inside the
distribution network (embedded solar): at Bicker Fen it misses about half of an unusual swing on
the first forecast day. Where the weather forecast is sampled is not the cause. The verdict is "not
supported".

**We asked whether the neural network that forecasts the grid supply points forecasts better when
it can see the weather where their customers are.** A grid supply point (GSP) is a substation where
the transmission grid feeds NGED's distribution network. The network forecasts two GSPs, Bicker Fen
132kV (our series 28) and Walpole 132kV (our series 27); it is arm R of [experiment
740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (the retrain after series 28's
sign repair), which production will serve. The network reads the ENS at the grid cell over each
GSP's map point, the coordinates in NGED's site list, and that point lies outside the region the
GSP serves at both GSPs. We built the ENS averaged over each GSP's region in the National Energy
System Operator's (NESO's) boundary map. We planned to train the network with those averages and
with a placebo of three columns from the cell over the map point. A rule written before any
training stopped the experiment if the two midday sunshine forecasts correlated above 0.995.

**The rule fired.** The averaged midday sunshine forecast moved almost exactly with the single
cell's at both GSPs, even after removing the daily and seasonal cycles. A second part, which trained
nothing, compared arm R's stored forecasts with Sheffield Solar's PV_Live estimates of solar output
in each GSP's region (estimates published after the event, valid times before 2026-07-01). When
solar output was higher than usual for the month and time of day, arm R's median forecast was too
high by about three quarters of the extra output at Bicker Fen, averaged over all forecast days, and
by more than the extra output at Walpole.

## Verdict

**Not supported: the stop rule fired before any network was trained.** The rule stopped the
experiment if the correlation between the area-mean and home-cell midday (09:00 to 15:00 UTC) ENS
shortwave exceeded 0.995 at both GSPs; the home cell is the ENS cell over the GSP's map point. The
correlation was 0.9995 at Bicker Fen and 0.9991 at Walpole, over 944 daily runs. The two regions
draw on 22 and 20 distinct 0.25-degree ENS grid points, so the similarity does not come from a
shared grid point. Arm A (arm R plus three area-mean columns) and arm P (arm R plus the same columns
at the home cell, a placebo) were not fitted, so no continuous ranked probability score (CRPS)
contrast exists and the hypothesis's claim of a larger gain at midday was not tested. The decision
rule gave no verdict for a fired stop rule. We chose "not supported" after the stop, because the
stop rule was the pre-registered test of whether the two arms' inputs could differ enough to
matter, and "inconclusive" would suggest the data could not decide that.

| | Bicker Fen (series 28) | Walpole (series 27) |
|---|---|---|
| NESO region (area) | `BICF_1` (1,831 square km) | `WALP_B` (1,976 square km) |
| Region centre to GSP map point | 16 km | 26 km |
| Distinct ENS grid points in the region | 22 | 20 |
| Midday ENS correlation with home cell: shortwave, temperature, wind | 0.9995, 0.9995, 0.995 | 0.9991, 0.9995, 0.994 |
| Midday shortwave root-mean-square gap | 6.7 W per square metre | 8.8 W per square metre |

**Post hoc, the similarity survives removing the cycles.** The raw correlation carries the daily
and seasonal cycle, which overstates how alike the two series are. A check written after the rule
fired removes each GSP's month-by-half-hour mean. On forecasts issued from 2025-11 onwards and valid
before 2026-07-01, the anomaly correlation was 0.995 to 0.999 on lead days 0, 1, 2, and 3 onwards
pooled. The root-mean-square gap was 4 to 13 W per square metre, against an anomaly standard
deviation of 60 to 115 W per square metre. Against PV_Live's solar anomaly on lead day 0, the area
mean correlated 0.800 and the home cell 0.798 at Bicker Fen. At Walpole the figures were 0.801 and
0.791. The rule was not loosened. The first figure's row set, lead day 0 only, gives 0.994 at
Walpole.

![Area-mean against home-cell midday shortwave anomaly](area_vs_home_shortwave.svg)

![Example days of area-mean and home-cell shortwave](area_vs_home_example_days.svg)

![The NESO regions, the Primaries' areas, the ENS cells, and each GSP's map point](served_area_map.svg)

## Part B: arm R misses much of the day-to-day swing in solar output

**Arm R's midday forecast runs too high when solar output is unusually high (interim, on PV_Live
values known only after the event).** The error is the reading minus arm R's median forecast in MW,
on half-hours ending 09:00 to 15:30 UTC, seeds 0 and 1. The PV anomaly is PV_Live's output minus
its month-by-half-hour mean, in MW. A slope of -1 means the forecast misses the extra solar output
one for one. Intervals are 95%, resampling whole months.

| Valid times before 2026-07-01 | Bicker Fen (series 28) | Walpole (series 27) |
|---|---|---|
| Midday mean error | -24.8 MW | +20.7 MW |
| Slope on PV anomaly | -0.75 (-0.91 to -0.62) | -1.61 (-1.82 to -1.39) |
| R² on PV anomaly (range by month) | 0.19 (0.04 to 0.36) | 0.11 (0.04 to 0.41) |
| Slope on PV output within each half-hour of day | -0.38 (-0.63 to -0.16) | -0.89 (-1.54 to -0.40) |
| Slope on PV anomaly, lead days 0, 4, and 13 | -0.53, -0.74, -0.88 | -0.97, -1.47, -2.03 |

**The miss grows with lead time.** At Bicker Fen the forecast misses about half of an unusual
solar swing on lead day 0 and 88% of it on lead day 13. The growth is consistent with the home
cell's correlation with PV_Live's anomaly falling from 0.80 on lead day 0 to 0.41 to 0.43 from lead
day 3. At Walpole the slope is steeper than -1, so the reading falls by more than PV_Live's extra
output. Possible causes include PV_Live undercounting solar in `WALP_B`, sunny days also lowering
demand, and flows the GSP shares with its neighbours; this diagnostic does not separate them. The PV
anomaly averages to zero within each month, so it cannot explain the month-long offsets of
[experiment 748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md) (the
diagnosis of series 28's high median). This part reproduces experiment 748's monthly midday errors
at Bicker Fen exactly for 2025-11 to 2026-09.

![Bicker Fen midday error against PV anomaly](pvlive_error_vs_anomaly_series_28.svg)

![Walpole midday error against PV anomaly](pvlive_error_vs_anomaly_series_27.svg)

**Whether PV_Live is known at a forecast origin is open.** The fetched table holds only the latest
revision of each estimate. PV_Live's publication lag and revision size were not checked, so this
page does not propose PV_Live as an input.

**One next experiment follows, not agreed: a weather product with finer resolution than the ENS
at short leads.** Candidates are the German Weather Service's ICON-D2 and the Met Office's UK
Variable-resolution forecast (UKV).

## Checks

- **Median minus mean forecast, per site:** no new forecasts were made. Experiment 748 (the
  diagnosis of series 28's high median) reports arm R's median 6.4 MW above its mean at Bicker Fen,
  and did not report Walpole.
- **Error of the median beside each quantile-score contrast:** no CRPS contrast exists; Part B
  reports only errors of the median.
- **Triggers:** none fired. Trigger 2 (a result against its prediction) does not apply, because the
  stop came from a pre-registered rule, and the post hoc check above tested its explanation.
- **Known answers:** with weight 1 on the home cell, the area code reproduced the ENS summaries of
  [experiment 633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md) (the
  bake-off's final test) and the pre-training ERA5 features with a gap of 0.0.
- **Time alignment:** PV_Live's time stamp and the reading's `valid_time` both mark the end of the
  half-hour. The correlation peaks at zero shift, though weakly at Walpole: the correlation at a
  one-half-hour shift was within 0.0014 of the unshifted correlation.
- **Not shown:** example forecasts and training-loss plots, because no network was trained.

## Method

**Architecture (planned, not run).**

- Arm A was arm R (the lag-enabled mixture-density neural network shared by both GSPs) plus three
  columns appended to its 14-column trailing-weather block (B1): ENS ensemble-mean shortwave
  irradiance, 2-metre temperature, and 10-metre wind speed, averaged over the GSP's NESO region.
- Arm P had the same three columns at the home cell, built by the same code with weight 1, so both
  arms had the same column count and parameter shapes.
- Every ENS value came from the 00:00 UTC run of the origin day, 9 hours before the forecast's
  09:00 UTC origin; a test refuses a run issued after the origin.

**Training regime (planned, not run).**

- Monthly refits for 2025-11 to 2026-10 on arm R's recipe, 10 seeds per arm, pre-training on ERA5
  averaged the same way, fine-tuning and testing on ENS.
- No GPU time was used.

**Measurement.**

- **Served area:** NESO's [GIS boundaries for GB grid supply
  points](https://www.neso.energy/data-portal/gis-boundaries-gb-grid-supply-points), release GSP
  Regions 20260209, under the NESO Open Data Licence. Series 28 takes region `BICF_1` and series 27
  `WALP_B`; each region holds 99.8% of the union of the areas of the primary substations its GSP
  feeds (700 and 635 square km). Of the 13 extra-high-voltage and high-voltage customers fed
  directly from the two GSPs, 12 lie inside their NESO region and one lies 1 km outside it.
- **Weights:** each ENS H3 resolution-5 cell weighted by its share of the region's H3
  resolution-9 cells; each ERA5 0.25-degree point by the share of resolution-9 centroids nearest to
  it; weights sum to 1.
- **Stop rule:** the correlation of raw midday area-mean and home-cell ENS shortwave over all 944
  runs from 2024-04-01 to 2026-10-31, at a limit of 0.995 at both GSPs.
- **Post hoc check:** forecasts issued from 2025-11-01 and valid before 2026-07-01, half-hours
  ending 09:00 to 15:30 UTC; lead day is the whole days after 12:00 UTC on the origin day, with lead
  days of 3 and more pooled; anomalies remove each GSP's month-by-half-hour mean.
- **Part B:** arm R's stored forecasts, seeds 0 and 1, from the 12 monthly folds of the backtest
  year to 2026-10-31. [PV_Live](https://www.solar.sheffield.ac.uk/pvlive/) regional estimates
  (`gsp_id` 24 for `BICF_1`, 298 for `WALP_B`) from 2024-01 to 2026-11, with the load factor on
  PV_Live's `capacity_mwp`. Ordinary least squares of the error on each regressor, with the
  month-block bootstrap of `studies.bootstrap`. Valid times from 2026-07-01 are reported only for
  description, because those months are held back from any later choice of input.

## Files

- `ml-experiments/00749-gsp-weather-over-the-served-area/e00749_common.py`: constants, review-gate
  markers, and the hook that points experiment 740's code at this experiment.
- `e00749_area.py`: builds the region weights and the area-mean and home-cell ENS and ERA5 tables;
  run once.
- `e00749_describe.py`: the descriptive check, the stop rule, and `served_area_map.svg`.
- `e00749_posthoc_anomaly.py`: the post hoc anomaly correlations.
- `e00749_stop_figures.py`: `area_vs_home_shortwave.svg` and `area_vs_home_example_days.svg`.
- `e00749_fetch_pvlive.py`: fetches the PV_Live estimates, one cached file per region and quarter.
- `e00749_pvlive_diagnostic.py`: Part B's regressions and figures.
- `e00749_lookup.py`, `e00749_fit.py`, `e00749_score.py`, `e00749_report.py`,
  `e00749_figures.py`, `gpu.sh`, `run_all.sh`, `test_e00749_guards.py`: the fit, scoring, and
  report chain for arms A and P, with its tests; the tests ran and passed, the fits did not run.
- `data/NWP/`: the ECMWF ENS archive (read).
- `data/ml-experiments/00607-bakeoff-extend-cached-inputs-to-2026-10-31/work/era5_stage1_box_extended/`:
  the ERA5 0.25-degree box of [experiment
  607](../00607-bakeoff-extend-cached-inputs-to-2026-10-31/result.md) (read).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/neso/`: NESO's GSP region files
  (read; private copy).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/inputs/`: the weights and the
  area-mean and home-cell tables (written).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/logs/`: the area build's log
  (written).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/describe/`: `describe.json` and
  `posthoc_anomaly.parquet` (written).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/pvlive/`: the PV_Live estimates
  (written).
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/pvlive_diag/`: Part B's tables and
  run log (written).
- `data/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/arm_R/`: arm R's stored
  forecasts and readings from [experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md) (read).
