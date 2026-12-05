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
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores a pixel table of about 100 satellite pixels per region
  and small fitted weight maps, all derived from files on disk; (2) more than one design could test
  the idea, and this plan fixes one: a linear model with non-negative per-pixel weights, fitted with
  each month held out; (3) it imports no earlier experiment's code beyond reading stored inputs; (4)
  it touches no serving path; (5) it changes no contract. Opus plan review, Sonnet code review, a
  smoke test, Opus results review, Sonnet write-up review, Sonnet prose review.
hypothesis: >-
  At the two grid supply points (GSPs) Bicker Fen 132kV (series 28) and Walpole 132kV (series 27),
  with hindsight allowed (no forecast, no look-ahead), a model that reads the satellite-estimated
  surface sunshine at every 0.05-degree pixel inside the GSP's NESO region explains the GSP's power
  better in the sunniest half-hours than a model that reads one pixel, and weights learned per pixel
  put the weight where large solar farms are.
prediction: >-
  Written before any fit. In the sunny half-hours defined by the input (top decile of the
  region-mean clear-sky index), the root-mean-square error (RMSE) of the area-mean model is at least
  10% below the single-pixel model's at both GSPs, the learned map lowers it by a further 5% or
  more, and the season-year map lowers it by a further 3% or more. The prediction can fail:
  experiment 749 found the ECMWF ensemble-mean weather over the region almost identical to the home
  cell (correlation 0.995 to 0.999), and satellite sunshine is smooth over 1,900 square km on most
  days.
decision_rule: >-
  No production change follows, so the threshold is an interval that excludes zero, plus a floor: a
  difference under 2% of the comparison model's RMSE counts as "small gain". Planned contrasts, all
  on the same rows, RMSE in MW in the input-defined sunny stratum, pooled squared errors of the
  drawn months in each bootstrap draw, paired month-block bootstrap over the 12 scored months at
  98.75% (Bonferroni over four verdict intervals): C1 area-mean minus single-pixel and C2 learned
  map minus area-mean, at each GSP. C3 (season-year map minus learned map), the same contrasts over
  all daylight half-hours, the oracle minus the learned map, and the same contrasts in two further
  strata are reported at 95% and carry no verdict. Verdict: supported if the C1 and C2 intervals lie
  wholly below zero at both GSPs by at least 2%; partly supported if C1 does at both GSPs and C2
  does at one or neither, or C1 and C2 both do at one GSP only; small gain if the intervals lie
  below zero by under 2%; not supported if C1's interval includes zero at both GSPs, the expected
  result in the input-defined stratum, where a clear region makes every pixel look alike, so the
  further strata carry the question; refuted if C1's interval lies wholly above zero at both GSPs;
  and inconclusive otherwise, including opposite signs at the two GSPs. A map model worse than the
  area mean (C2 wholly above zero) is reported as such. The old stratum (top decile of PV_Live's
  load factor) is reported beside the input-defined one and carries no verdict, because selecting on
  the outcome builds in a bias that no model can remove.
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
verdict: not supported
best_arm: >-
  None separates from the others. In the primary sunny stratum (top decile of the satellite's
  clear-sky index) the area-mean model's RMSE is 6.2% above the one-pixel model's at Bicker Fen and
  7.3% below it at Walpole, and the interval includes zero at both.
headline: >-
  With hindsight allowed, satellite sunshine averaged over each GSP's whole region did not explain
  the GSP's sunniest half-hours better than one pixel (area mean minus one pixel: +6.2% of RMSE,
  98.75% interval -13.4 to +13.9, at Bicker Fen; -7.3%, -13.0 to +4.9, at Walpole), and a learned
  weight per pixel did not beat the area mean (-0.1% and less than 0.05% below it). Over all
  daylight half-hours the area mean beat one pixel at both GSPs (-4.0%, 95% interval -8.5 to -0.6, at Bicker Fen;
  -2.0%, -5.8 to -0.2, at Walpole).
  A planted capacity map was recovered only weakly (rank correlation 0.33 and 0.25), so a map of
  where the panels are was not learned from 2.7 years of data, and the test cannot rule out such a
  map.
lessons: >-
  The sunny half-hours fall in six months of one summer (April to September 2026), and at Bicker Fen
  a straight-line sunshine term misfits them: the model's residual moves by about 40 MW across the
  top sunshine levels. The known-answer test shows the pipeline would gain only 0.3% and 0.5% from a
  planted farm map, so the null result for the learned map does not rule out a concentrated map.
take_home_message: >-
  Averaging satellite sunshine over a grid supply point's whole region did not predict the sunniest
  half-hours better than one pixel at two grid supply points, and a learned map of where the solar
  panels are did nothing beyond the plain area average. The test cannot rule out such a map, because
  a farm map planted in the data was recovered only weakly, so saying more needs more years of data,
  or a model of how solar farms clip at high sunshine.
advice:
  - >-
    Do not add a learned per-pixel sunshine map to the GSP forecast on this evidence: it matched the
    area mean to within 0.4% of RMSE in the primary and all-daylight strata at both GSPs, and gained
    1.1% only in the broken-cloud stratum at Bicker Fen (contrasts figure).
  - >-
    Plant a known map and recover it before reading a null result for a learned map: a map
    concentrated on the register's farms was recovered with rank correlation 0.33 and 0.25 (Is the
    map learnable).
  - >-
    Model clipping of solar output at high sunshine before comparing sunshine inputs in the sunny
    stratum: the mean residual moves by about 40 MW across sunshine quintiles at Bicker Fen
    (clipping figure).
  - >-
    Use SARAH-3 (half-hourly, 0.05 degrees, on disk) with the snapshot stamped t standing for the
    half-hour ending t plus 30 minutes: that rule had the highest correlation with PV_Live and with
    hourly CAMS (Method).
production_status: not-for-production
adopted_in: none
---

**Take-home.** Averaging satellite sunshine over the whole region of a grid supply point (GSP) did
not explain the GSP's sunniest half-hours better than the sunshine at one pixel, at either of two
GSPs. A learned weight per pixel, meant to find where the solar farms are, did no better than the
plain area average. The test is weak, though: a farm map planted in the data was recovered only
partly, so the experiment cannot say that no useful map exists. The verdict is "not supported".

**We asked whether a map of the sunshine over a GSP's whole area explains the GSP's power better
than one point does.** A GSP is a substation where the transmission grid feeds the distribution
network of National Grid Electricity Distribution (NGED). We took two, Bicker Fen 132kV (series 28)
and Walpole 132kV (series 27). For each, we fitted the power it carries, in MW, from the calendar,
the temperature and wind of ERA5 (the European Centre for Medium-Range Weather Forecasts' weather
reanalysis), and the satellite-estimated sunshine at each of the 98 or 104 pixels of 0.05 degrees
(about 3.5 by 5.5 km) inside the GSP's region in the National Energy System Operator's (NESO's) GSP
region map. No forecast was made: the model reads the sunshine at the time of the reading, and
each month was held out of the fit that scores it.

**The pixels come from SARAH-3, not from CAMS.** CAMS is the Copernicus Atmosphere Monitoring
Service's radiation product. No gridded CAMS is on disk, so we used SARAH-3, the satellite
sunshine record of the EUMETSAT Climate Monitoring Satellite Application Facility, which is on disk.
SARAH-3 correlates 0.97 to 0.98 with hourly CAMS at the two GB grid points nearest the regions, with
a mean difference of 5.6 and 6.0 W per square metre, inside the pass rule written before the check.
PV_Live, used below, is Sheffield Solar's estimate of the solar generation in each GSP's region.

## Verdict

**Not supported: the area mean was not reliably better than one pixel in the sunniest half-hours.**
The decision rule, written before any fit, gives "not supported" when the interval of the first
contrast includes zero at both GSPs, as here.
The primary stratum is the top decile of the region-mean clear-sky index (the satellite sunshine
over its seasonal ceiling), 674 half-hours at Bicker Fen and 675 at Walpole, all from April to
September 2026. The error is the root-mean-square error (RMSE) of the fitted mean on held-out
months, in MW; below zero favours the first model.

| Contrast, primary stratum | Bicker Fen | Walpole |
|---|---|---|
| Area mean minus one pixel (C1) | +6.2% (-13.4 to +13.9) | -7.3% (-13.0 to +4.9) |
| Learned map minus area mean (C2) | -0.1% (-0.2 to +0.2) | -0.0% (-0.1 to -0.0) |
| Map per season-year minus learned map (C3, no verdict) | -0.1% (-0.7 to +0.3) | +1.9% (-9.9 to +5.6) |
| PV_Live (known after the event) minus learned map | -0.5% (-7.4 to +33.4) | +15.9% (-0.1 to +24.9) |
| RMSE of the one-pixel model, MW | 54.1 | 86.8 |
| Mean absolute error of the one-pixel model, % of capacity | 24.2 | 16.7 |

Intervals are 98.75% for C1 and C2 and 95% for the others, from resampling whole months (7 months
at Bicker Fen and 6 at Walpole hold sunny half-hours, and the one extra Bicker Fen month holds a
single row; empty months are not resampled).

**The area mean helps over all daylight half-hours at both GSPs, by 4.0% and 2.0%.** Over all
daylight half-hours (8,585 and 8,586), area mean minus one pixel is -4.0% (95% interval -8.5 to
-0.6) at Bicker Fen and -2.0% (-5.8 to -0.2) at Walpole. The learned map matches the area mean
within 0.2% at both GSPs. The same strata from the sunniest half-hours by ERA5, by PV_Live's load
factor, and the broken-cloud stratum (top decile of the spread of sunshine across pixels) are in the
figure. In the broken-cloud stratum the area mean beats one pixel by 10.7% (-20.0 to -3.2) at Bicker
Fen, and the learned map beats the area mean by 1.1% (-2.0 to -0.3), the only stratum in which the
map gains with an interval that excludes zero. A sensitivity fitting from 2021-01-01 gives the same
signs and sizes (area minus pixel in the primary stratum +6.5% and -3.8%).

![RMSE differences by stratum](contrasts.svg)

![RMSE of every model](rmse_by_model.svg)

![Example days at Bicker Fen](example_days_series_28.svg)

![Example days at Walpole](example_days_series_27.svg)

## Is the map learnable?

**Not from these data: a planted map was recovered only weakly.** We removed the fitted sunshine
term from the real power, planted a sunshine term whose weight per pixel is proportional to the
public planning register's operational solar capacity (7 pixels with capacity at Bicker Fen, 11 at
Walpole), and ran the whole pipeline again. The rank correlation of the recovered weights with the
planted ones was 0.33 at Bicker Fen and 0.25 at Walpole, and the learned map lowered RMSE by 0.3%
and 0.5% against the area mean. The planted-uniform version of the test keeps the real residual, so
it returns the real map (coefficient of variation of the weights 0.40 at Bicker Fen and 0.06 at
Walpole, as for the real map) and is no null for spurious structure. The null for the map's
stability is the odd-and-even-month split below.

**The real maps agree with the register's farms more than chance, and agree weakly across years at
Bicker Fen.** After one-pixel smoothing the rank correlation of the real map with register capacity
is 0.44 at Bicker Fen (95th percentile of the permutation null 0.17, 7 sites) and 0.31 at Walpole
(null 0.16, 11 sites). The maps for different season-years correlate 0.07 to 0.47 at Bicker Fen and
0.99 at Walpole, where the map is nearly uniform and `map_year` pulls each year toward the
all-years map. Maps fitted on odd and on even months correlate 0.26 at Bicker Fen and 0.78 at
Walpole. The ring of pixels outside each region takes 8.7% and 8.0% of the weight.

![Learned maps at Bicker Fen](maps_series_28.svg)

![Learned maps at Walpole](maps_series_27.svg)

![Residual by sunshine level](clipping.svg)

## Checks

- **Median forecast minus mean forecast, per site:** not applicable; the fits are least squares, so
  the fitted mean is scored and no median or quantile exists. The normalised MAE of the fitted mean
  is in every table of `fits/main/score.json`.
- **Error of the mean beside the quantile-score contrast:** no quantile score exists.
- **Audit triggers:** the trigger for a result that contradicts its own prediction fired, because
  the prediction was a 10% gain from the area mean. The explanation was tested here: the clipping
  figure and the known-answer test above. No audit was run, because the headline is a null at an
  interval that includes zero, and no later experiment depends on it.
- **Clipping:** at Bicker Fen the mean residual of the map model is -17.6, +4.0, +1.2, -15.5, and
  -34.8 MW across the five sunshine quintiles of the primary stratum, so the straight-line sunshine
  term misfits the sunniest rows. - **Sign of the readings at both GSPs:** in June and July from
  2025, mean power at 11:00 to 13:00 UTC is -86 MW at Bicker Fen and +69 MW at Walpole, against +24
  MW and +209 MW at night, so midday export lowers the reading at both GSPs, as the sign rule
  requires.
- **Data checks:** the pixel table has 100,320 regular half-hours, 0.13% void slots, no night-time
  value, a maximum of 948 W per square metre; SARAH-3 against CAMS and the timing rule are in
  `validation.json` and `timing.json`.

## Method

- **Architecture:** each model is power = calendar and weather terms minus a sum of non-negative
  weights times sunshine, fitted by penalised least squares on half-hours with the sun above the
  horizon.
- **Calendar and weather terms:** intercepts by month-of-year and half-hour, a weekend flag, a
  level per season-year (1 November to 31 October), ERA5 region-mean temperature with hinges at
  5, 12, and 18 degrees Celsius, and ERA5 region-mean wind speed (experiment 749's tables).
- **Sunshine terms, each with a slope per season-year:** `none` (no sunshine); `era5` (ERA5
  region-mean shortwave); `pixel` (SARAH-3 at the pixel nearest the GSP's map point); `centroid`
  (the pixel nearest the region's centre); `area` (SARAH-3 averaged over the region's pixels);
  `oracle` (PV_Live's GSP generation, known only after the event). - **Map models:** `map` has a
  weight per pixel scaled by the season-year factor of the `area` fit and pulled toward the uniform
  weight by a ridge penalty, so `area` is its large-penalty limit; `map_ring` adds the 0.1-degree
  ring of pixels outside the region; `map_year` has a weight per pixel per season-year, pulled
  toward the all-years weights. The penalty is one of six values a factor of 10 apart, chosen by
  six-fold validation inside the training months, each fold holding out every sixth month.
- **Training regime:** all models are fitted on the same half-hours from 2024-01-01 (where PV_Live
  starts) to 2026-09-21 with every input present: 23,693 rows at Bicker Fen and 24,601 at Walpole.
  Each of the 12 months from 2025-10 to 2026-09 is held out in turn with 3 days dropped either side,
  and the other months train the fit, past and future alike, so the scores are interpolation. A
  sensitivity fits all models except `oracle` from 2021-01-01. The fits use CPU only.
- **Satellite timing:** a SARAH-3 snapshot stamped t stands for the half-hour ending t plus 30
    minutes (the rule of experiment 744, the choice of how to interpolate ensemble weather to
  half-hours). On months before 2025-10 it had the highest correlation with PV_Live (0.920 and
  0.902) among shifts of plus or minus 2 half-hours, and with hourly CAMS.
- **Measurement:** scored rows are the held-out half-hours. The strata are top deciles set per GSP
  over the scored rows with the sun above 10 degrees: the clear-sky index of the region-mean
  sunshine (its seasonal ceiling is the 98th percentile of the same half-hour within 15 days of the
  day of year, over all years); the across-pixel spread of sunshine; ERA5's own clear-sky index; and
  PV_Live's load factor, the old definition. The metrics are the RMSE and mean absolute error of the
  fitted mean in MW, and the mean absolute error as a percentage of effective capacity (384.3 MW
  at Walpole, 170.9 MW at Bicker Fen).
- **Intervals:** the paired difference of pooled RMSE in 20,000 resamples of whole months, drawn
  among the months that hold the stratum's rows. The verdict rule is in the front matter.
- **Plan changes:** the satellite pixels replace CAMS pixels; the inner validation uses interleaved
  months instead of season-years; empty months are not resampled.
- **Reviews:** an Opus plan review, a Sonnet code review (one bug fixed in the `map_year`
  penalty), an Opus results review, and a Sonnet prose review.

## Plain-terms summary

**Does the sunshine over the whole region explain the sunny half-hours better than one pixel?** Not
reliably. In the sunniest tenth of half-hours the area average was 6% worse than one pixel at
Bicker Fen and 7% better at Walpole, and both ranges include zero. Over all daylight half-hours the
area average was 2% to 4% better.

**Is a map of where the panels are learnable?** Not from 2.7 years of data. A map of known farm
locations planted into the data was recovered only weakly, and the learned map gave no gain over the
area average. Of the errors in the sunny half-hours, the part that comes from how solar output
flattens at high sunshine is visible at Bicker Fen, and this experiment did not model it.

## Files

- `ml-experiments/00764-gsp-area-irradiance-map-data-look/e00764_common.py`: paths and the region
  polygons.
- `e00764_pixels.py`: cuts each region's SARAH-3 pixels out of the daily files (step 1).
- `e00764_validate.py`: validates the pixel table and compares it with CAMS (step 2).
- `e00764_tables.py`: builds each series' half-hourly table (step 3).
- `e00764_timing.py`: chooses the half-hour timing rule (step 4).
- `e00764_fit.py`: fits every model with each month held out (step 5).
- `e00764_score.py`: scores by stratum with bootstrap intervals (step 6).
- `e00764_repd.py`: the register's operational solar capacity per pixel (step 7).
- `e00764_known.py`: the known-answer test (step 8); `e00764_checks.py`: map stability and the match
  to the register (step 9); `e00764_figures.py`: the figures (step 10).
- `data/ml-experiments/00764-gsp-area-irradiance-map-data-look/`: `pixels/sis.npz` (SARAH-3 pixels,
  written), `tables/`, `fits/main/` and `fits/from2021/` (held-out fitted values, weights, and
  `score.json`), `known_*.json`, `checks.json`, `validation.json`, and `timing.json`, all written
  here. It reads the SARAH-3 files under `data/studies/downloads/observations/SARAH-3/SIS`, the
  CAMS public points, experiment 740's cleaned GSP power, and experiment 749's ERA5 tables, NESO
  region polygons, and PV_Live fetch.
