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
  No production change follows, so the threshold is an interval that excludes zero. Planned
  contrasts, all on the same rows, RMSE in MW in the input-defined sunny stratum, paired
  month-block bootstrap over the 12 scored months, 98.3% intervals (Bonferroni over 3): C1 area-mean
  minus single-pixel; C2 learned map minus area-mean; C3 season-year map minus learned map. The
  oracle (PV_Live as regressor) minus the learned map is reported and is not a contrast. Verdict:
  supported if C1 and C2 intervals lie wholly below zero at both GSPs; partly supported if they do
  so at one GSP, or C1 only; not supported if C1's interval includes zero at both; refuted if C1's
  interval lies wholly above zero at both. C3 and the map's stability and match to known farms are
  reported without a verdict. The old stratum (top decile of PV_Live's load factor) is reported
  beside the input-defined one and does not enter the verdict, because selecting on the outcome
  builds in a bias that no model can remove.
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
are instantaneous at the slot, and the GSP's `valid_time` marks the end of the half-hour, so the
model reads the mean of the slots stamped 30 minutes before and at `valid_time`. The data end on 2026-09-21, so the scored window ends there. The plan checks
SARAH-3 against CAMS at the GB grid points nearest to the regions before any fit.

## Method

- **Regions:** NESO's GSP region polygons `BICF_1` (series 28, 98 pixel centres inside) and `WALP_B`
  (series 27, 104 pixel centres inside), the polygons experiment 749 used.
- **Target:** the cleaned GSP power in MW from experiment 740's `observed.parquet` (series 28's sign
  repaired; negative power is net export), daylight half-hours only (clear-sky irradiance above 0).
- **Models (all linear in MW, fitted on daylight rows of the training months):** each has calendar
  terms (month-of-year by half-hour intercepts, a weekend flag, a season-year level), ERA5 area-mean
  temperature and wind speed (experiment 749's tables), and one sunshine term:
    - `era5`: ERA5 area-mean shortwave;
    - `pixel`: SARAH-3 at the pixel nearest the GSP's map point;
    - `area`: SARAH-3 averaged over the region's pixels;
    - `map`: a non-negative weight per pixel, ridge-penalised, penalty chosen by month-block
      cross-validation inside the training months;
    - `map_year`: a non-negative weight per pixel per season-year (1 November to 31 October),
      each pulled toward the all-years map by a second ridge penalty;
    - `oracle`: PV_Live's GSP generation estimate (experiment 749's fetch), a non-negative weight.
- **Hold-out:** each of the 12 scored months (2025-10 to 2026-09, the last ending on 2026-09-21) is
  scored by a model fitted on every other month from 2021-01, with 3 days dropped each side of the
  held-out month. Future months train past ones because no forecast is made.
- **Sunny strata:** the input-defined stratum is the top decile of the region-mean clear-sky index
  (region-mean SARAH-3 divided by its half-hour-of-year envelope, the 98th percentile of the same
  half-hour of year over 2021 to 2026) on daylight half-hours with the sun above 10 degrees. The old
  stratum is the top decile of PV_Live's load factor, as experiments 753 and 755 used.
- **Intervals:** 12-block month bootstrap of paired differences, 98.3% for the three contrasts.
- **Maps:** the weights are drawn on the region outline; the map is compared across season-years by
  rank correlation and against the Renewable Energy Planning Database solar sites on disk (public
  data under `studies/per_study/solar_bmu_census/inputs/raw`). No NGED metered generator is marked or
  named.
- **Standing practices:** cleaned readings only; no forecast is made, so refit cadence, origin-time
  weather and the leaderboard do not apply; the models are linear least squares, so fitted means are
  scored and no CRPS is reported.

## Limits

**Descriptive data look.** The fit is linear in sunshine, so inverter clipping and panel temperature
are not modelled. The region polygons are approximate Thiessen polygons. The held-out month is
fitted from neighbouring years, so the scores are interpolation, not forecast skill.
