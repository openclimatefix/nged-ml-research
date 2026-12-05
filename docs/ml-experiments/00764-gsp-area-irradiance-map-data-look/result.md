---
id: "00764"
slug: gsp-area-irradiance-map-data-look
title: >-
  Does satellite sunshine over a grid supply point's whole area explain the grid supply point's
  sunny half-hours better than the sunshine at one pixel, and can a map of where the solar panels
  are be learned?
theme: production-reference-and-best-guess
also_relevant_to:
  - solar-disaggregation
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores a pixel table of about 100 satellite pixels per region and
  small fitted weight maps, all derived from files on disk; (2) more than one design could test the
  idea, and this plan fixes one: a linear model with non-negative per-pixel weights, fitted with
  each month held out; (3) it imports no earlier experiment's code beyond reading stored inputs; (4)
  it touches no serving path; (5) it changes no contract. Opus plan review, Sonnet code review, a
  smoke test, Opus results review, Sonnet write-up review, Sonnet prose review.
hypothesis: >-
  At the two grid supply points (GSPs) Bicker Fen 132kV (series 28) and Walpole 132kV (series 27),
  with hindsight allowed (no forecast, no look-ahead), a model that reads the satellite-estimated
  surface sunshine at every 0.05-degree pixel inside the GSP's NESO region explains the GSP's power
  better in the sunniest half-hours than a model that reads one pixel, and weights learned per
  pixel put the weight where large solar farms are.
prediction: >-
  Written before any fit. In the sunny half-hours defined by the input (top decile of the region-mean
  clear-sky index), the root-mean-square error (RMSE) of the area-mean model is at least 10% below
  the single-pixel model's at both GSPs, the learned map lowers it by a further 5% or more, and the
  season-year map lowers it by a further 3% or more. The prediction can fail: experiment 749 found
  the ECMWF ensemble-mean weather over the region almost identical to the home cell (correlation
  0.995 to 0.999), and satellite sunshine is smooth over 1,900 square km on most days.
decision_rule: >-
  No production change follows, so the threshold is an interval that excludes zero, plus a floor:
  a difference under 2% of the comparison model's RMSE counts as "small gain". Planned contrasts,
  all on the same rows, RMSE in MW in the input-defined sunny stratum, pooled squared errors of the
  drawn months in each bootstrap draw, paired month-block bootstrap over the 12 scored months at
  98.75% (Bonferroni over 4 verdict intervals): C1 area-mean minus single-pixel and C2 learned map
  minus area-mean, at each GSP. C3 (season-year map minus learned map), the same contrasts over all
  daylight half-hours, the oracle minus the learned map, and the same contrasts in two further
  strata are reported at 95% and carry no verdict. Verdict: supported if the C1 and C2 intervals lie
  wholly below zero at both GSPs by at least 2%; partly supported if C1 does at both GSPs and C2 does
  at one or neither, or C1 and C2 both do at one GSP only; small gain if the intervals lie below
  zero by under 2%; not supported if C1's interval includes zero at both GSPs, the expected result
  in the input-defined stratum, where a clear region makes every pixel look alike, so the further
  strata carry the question; refuted if C1's interval lies wholly above zero at both GSPs; and
  inconclusive otherwise, including opposite signs at the two GSPs. A map model worse than the
  area mean (C2 wholly above zero) is reported as such. The old stratum (top decile of PV_Live's load
  factor) is reported beside the input-defined one and carries no verdict, because selecting on the
  outcome builds in a bias that no model can remove.
benchmark: >-
  The single-pixel model: the same calendar and weather terms plus the satellite sunshine at the
  pixel nearest the GSP's map point. Other rows: calendar and weather terms with ERA5 shortwave
  only, and the oracle with PV_Live's estimate of the GSP's solar generation.
row_set_id: gsp_area_irradiance_2025-10_to_2026-09_halfhourly
metric: >-
  RMSE and mean absolute error (MAE) of the fitted mean in MW, MAE normalised as a percentage of the
  GSP's effective capacity (D6 384.3 MW, D1 170.9 MW), in the sunny stratum and over all daylight
  half-hours, by GSP and model.
protocol: none
date: 2026-12-05
---

**Take-home.** Not yet known; this page is the plan.

## Question

**We ask whether the sunshine over a GSP's whole area explains the GSP's power better than the
sunshine at one point.** Large solar farms sit at a few places inside each region, and one pixel can
miss a cloud over a farm elsewhere in the region. The maintainer's wording asked for CAMS pixels.

## Deviation: SARAH-3 stands in for CAMS pixels

**No gridded CAMS is on disk, so the pixel source is SARAH-3.** The CAMS radiation service on disk
is a point service: six solar farms, 29 public points (18 on a coarse GB grid, none inside the two
regions), and the 28 points of experiment 744. Fetching about 100 pixels per region for 5 years
would be a new download. SARAH-3 is on disk (`data/studies/downloads/observations/SARAH-3/SIS`):
the CM SAF satellite retrieval of surface shortwave irradiance on a 0.05-degree grid (about 3.5 by
5.5 km), every half-hour from 2021-01-01 to 2026-09-21, a relative of the Heliosat approach behind
CAMS, with a correlation of 0.98 with CAMS at the six solar farms (README validation). Its values
are instantaneous at the slot, and the GSP's `valid_time` marks the end of the half-hour, so
the timing rule is checked before any fit (Method). The data end on 2026-09-21, so the scored window
ends there. The plan checks SARAH-3 against CAMS at the GB grid points nearest to the regions before
any fit.

## Method

- **Regions:** NESO's GSP region polygons `BICF_1` (series 28, 98 pixel centres inside) and `WALP_B`
  (series 27, 104), the polygons of experiment 749. A 0.1-degree ring of pixels around each
  polygon is stored for a sensitivity model.
- **Target:** the cleaned GSP power in MW from experiment 740's `observed.parquet`, negative for
  net export. A check before any fit confirms series 28's sign: mean midday power in summer must be
  below its night value at both GSPs.
- **Daylight:** half-hours whose midpoint solar elevation, from pvlib at the GSP's map point, is
  above 0 degrees for fitting and above 10 degrees for the sunny strata.
- **Satellite timing, checked before any fit on months before 2025-10:** the snapshot-to-half-hour
  rule of experiment 744 (the snapshot stamped t stands for the half-hour ending t plus 30
  minutes) is compared with two shifts by correlation with hourly CAMS at the two nearest grid
  points and with PV_Live. The best rule is adopted and the choice is written down.
- **Models.** Every model is `power = calendar and weather terms - sum of weight x sunshine`, with
  non-negative weights, so net demand falls as sunshine rises. The calendar and weather terms are
  intercepts by month-of-year and half-hour, a weekend flag, a level per season-year (1 November to
  31 October), the ERA5 region-mean temperature (hinges at 5, 12, and 18 degrees Celsius) and wind
  speed. Every sunshine model has its own slope per season-year, so capacity growth is in every
  model and not only in the last:
    - `era5`: ERA5 region-mean shortwave;
    - `pixel`: SARAH-3 at the pixel nearest the GSP's map point; `centroid`: the pixel nearest the
      region's centroid (the map point lies 16 km and 26 km from the centres);
    - `area`: SARAH-3 averaged over the region's pixels;
    - `map`: a weight per pixel, each pulled toward the area model's uniform weight by a ridge
      penalty, so that `area` is the limit of a large penalty. The season-year factor is the area
      model's slope for that year divided by its mean. The penalty is chosen from six values, a
      factor of 10 apart, by six-fold validation inside the training months, each fold holding out
      every sixth month (leave-one-season-year-out would leave a season-year's slope unfitted);
      the chosen penalty is reported;
    - `map_year`: a weight per pixel per season-year, each pulled toward the all-years map by a
      second penalty;
    - `map_ring`: `map` with the ring pixels included;
    - `oracle`: PV_Live's GSP generation estimate with a slope per season-year.
- **Rows:** every model is fitted and scored on the same rows, from 2024-01-01, where PV_Live
  starts, to 2026-09-21: half-hours with a power reading, ERA5, every pixel, and PV_Live all
  present. The counts per model and month are printed. A sensitivity fits the models that do not
  need PV_Live from 2021-01-01.
- **Hold-out:** each of the 12 scored months (2025-10 to 2026-09, the last ending on 2026-09-21) is
  scored by a model fitted on every other month of the window, 3 days dropped each side. Future
  months train past ones because no forecast is made, so the scores are interpolation. The fit
  uses the cross-product matrices of each month, so a month is held out by subtraction.
- **Strata, each a top decile over the scored daylight rows, set per GSP:** the primary
  stratum is the top decile of the region-mean clear-sky index (region-mean SARAH-3 divided by
  its envelope, the 98th percentile of the region mean at the same half-hour of the day within 15
  days of the same day of the year, over all years, about 180 values; undefined below 20 W per
  square metre). Two further strata test where a map could help: high spread of the clear-sky index
  across pixels (broken cloud), and the top decile of ERA5's own region-mean clear-sky index, which
  no SARAH-3 model reads. The old stratum is the top decile of PV_Live's load factor. The sunny
  rows per month and stratum are printed.
- **Metrics:** RMSE and MAE of the fitted mean in MW, MAE as a percentage of effective capacity (D6
  384.3 MW, D1 170.9 MW), in each stratum and over all daylight half-hours. The fits are least
  squares, so the MAE is of the fitted mean, not of a median. A clipping diagnostic compares
  residuals against sunshine in the primary stratum, where the linear model is weakest.
- **Is the map learnable?** Three checks. (a) A known-answer test: a synthetic target made of the
  real residual of the `area` fit minus sunshine weighted by Renewable Energy Planning Database
  solar capacity per pixel (public register on disk, installed capacity of operational solar sites
  inside each region), refitted through the whole pipeline; the rank correlation of the
  recovered weights with the planted map is reported, and the same test with a uniform planted
  map shows how much structure the fit invents. (b) Stability: rank correlation of `map_year`'s
  per-season-year maps, against a null of maps fitted on odd against even months of one
  season-year. (c) Match to known farms: rank correlation of the real map, after one-pixel
  smoothing, with register capacity per pixel, against a permutation null, plus the share of weight
  in the ring. No NGED metered generator is marked or named.
- **Intervals:** month-block bootstrap of paired differences, 12 blocks, pooled squared errors per
  draw.
- **Standing practices:** cleaned readings only. No forecast is made, so refit cadence,
  origin-time weather, and the leaderboard do not apply. The data-validation checklist is run on the
  SARAH-3 crop and the CAMS read, with a pass rule written before the check: correlation with CAMS
  hourly at least 0.95 and mean difference within 15 W per square metre, else stop.
- **Plain-terms summary** for the maintainer at the end of the write-up. The brief's "slow time
  trend" is replaced by a slope per season-year in every model.

## Limits

**Descriptive data look.** The fit is linear in sunshine, so inverter clipping and panel temperature
are not modelled. The region polygons are approximate Thiessen polygons. The held-out month is
fitted from neighbouring months, so the scores are interpolation, not forecast skill. Satellite
parallax shifts a cloud's shadow by several kilometres from where the satellite places it, so the
map is blurred by about a pixel.
