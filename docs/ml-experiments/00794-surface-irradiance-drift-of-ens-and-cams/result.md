---
id: "00794"
slug: surface-irradiance-drift-of-ens-and-cams
title: >-
  Did the ECMWF ensemble's sunshine forecast drift, or did the CAMS satellite estimate drift,
  when read against ground-measured irradiance?
theme: weather-products-and-blending
also_relevant_to:
  - generator-forecasting
  - metered-solar-farms
status: finished
kind: other
date: 2026-12-12
size: >-
  Anything else, light tier. (1) Stores private Parquet tables of matched station and product
  irradiance in the data folder only; fits no model. (2) One design is defensible, because the
  comparison is a paired bias of each product against the same station hours. (3) Spans code from
  experiment 744 (station matching, units, ENS reader), which this folder imports. (4) Touches no
  serving path, no degradation rule, and no production package. (5) Downloads one small public
  CAMS extract at the 10 radiation stations. Reviews: a fresh Opus plan review, a fresh Opus code
  review (verdict file ending PASS), an Opus review of the write-up, and a Sonnet prose review.
hypothesis: >-
  The fall in the ratio of ENS to CAMS irradiance for April to October (1.088 in 2024, 1.040 in
  2025, 1.009 in 2026; experiment 792) is mainly a change in the ENS forecast, not in CAMS: against
  ground-measured global horizontal irradiance at the Met Office's radiation stations, the ENS
  day-ahead bias falls from 2024 to 2025 by more than CAMS's bias changes.
prediction: >-
  Written before any product is compared with a station. (1) Gate: the ENS-to-CAMS ratio on the
  matched station windows, April to October, falls from 2024 to 2025 by 3% to 5% (the ratio of
  experiment 792 fell 4.4% at other points). (2) At the 10 stations, 2025 minus 2024: the ENS bias
  (ENS minus station, W/m2 on matched daytime windows) falls by 5 to 15 W/m2 (about 2% to 5% of mean
  daytime irradiance); CAMS's bias changes by less than 3 W/m2 in absolute value; SARAH-3's by less
  than 3 W/m2; ERA5's by less than 5 W/m2. ERA5 and SARAH-3 serve as controls for station drift and
  for the weather year, and a shift common to all products is read as station drift, not product
  drift. (3) The ENS bias is positive in 2024 (ENS too bright) and below 3 W/m2 in absolute value
  in 2025. (4) The change-point is a step at IFS cycle 49r1 (12 November 2024) or later, so the
  wording is "changed", not "drifted gradually". (5) Predicted verdict: `ENS changed`. (6) No free
  2026 ground truth exists for the 10 stations, because MIDAS Open's newest version (202607) stops
  on 2025-12-31.
decision_rule: >-
  Fixed before the comparison. Unit: the bias of product p (ENS, CAMS, SARAH-3, ERA5) at a station,
  on matched daytime rows: a row is a 3-hour ENS window of the day-ahead run (00 UTC run, valid 24
  to 48 hours after it, ensemble mean) with all three MIDAS hours present, and a row is kept only
  if every product has a value (sun at least 5 degrees up at the window centre, the same for every
  product). Station-months get equal weight. Rows with `ob_hour_count` not 1 or a negative total are
  dropped, with counts by MIDAS flag code reported; the sensitivity keeps flag 6 only. D_p is the
  mean over April to October of bias in 2025 minus 2024, in W/m2 and as a percentage of the pooled
  2024 and 2025 matched station mean, the same denominator for every product. The primary D_p is
  regime-adjusted: windows are binned into 5 bins of the station clear-sky index (Haurwitz clear
  sky from experiment 744), each product's bias change is taken in each bin, and the bins are
  reweighted to the pooled 2024 and 2025 distribution. The raw D_p is reported beside it. The raw
  verdict is the verdict that the same rule gives with the raw estimator and the raw gate.
  Intervals resample 7-day blocks of days
  20,000 times at 95%, jointly across stations (stations are spatially correlated), separately for
  each year. GATE: the ratio of mean ENS to mean CAMS on the matched windows must fall 2025 against
  2024 with an interval that excludes zero; otherwise the verdict is `stations do not show the
  effect; cannot attribute`. Floor: F is 1% of the pooled 2024 and 2025 matched station mean of
  daytime irradiance (about 3
  W/m2), the same denominator as D_p. "Beyond the floor" means the point estimate of D_p has the
  needed sign (D_ENS negative, D_CAMS positive) and magnitude at least F. "Within the floor" means
  the point estimate has magnitude below F, in either direction. The gate uses the regime-adjusted
  ratio, and every bootstrap resample repeats the regime reweighting. The 5 clear-sky-index bins
  have fixed edges 0 to 0.2, 0.2 to 0.4, 0.4 to 0.6, 0.6 to 0.8, and 0.8 and above. First match
  wins, in this order, after the gate. Estimator: within bin b and year y, the bias is the mean
  over station-months of each station-month's bin mean, and a station-month with no rows in bin b
  drops out of that bin. D_p = sum over bins of w_b times (bias in 2025 minus bias in 2024), where
  w_b is the pooled 2024 and 2025 share of rows in bin b. The gate ratio is the ratio of the
  bin-reweighted means of ENS and CAMS, and every bootstrap resample repeats all of this. The raw
  D_p and the raw gate use the same estimator with one bin. (d1) `a product moved against the
  hypothesised direction; cannot attribute (possible station drift)`: the interval of D_ENS lies
  above zero with a point estimate of at least F, or the interval of D_CAMS lies below zero with a
  point estimate of at most minus F. (d2) `arithmetic check failed`: D_ENS minus D_CAMS differs by
  more than 0.01 W/m2 from the change
  in the bin-reweighted mean of (ENS minus CAMS) on the same rows. (d2) is tested first, every
  time, and if it fires the code is debugged before any verdict is reported. The gate's fall in
  percent is printed beside (D_CAMS minus D_ENS) as a percentage of the pooled matched station
  mean, and decides nothing. F is printed to 0.1 W/m2. (a) `ENS changed`: the interval of D_ENS lies
  below zero, D_ENS is beyond the floor,
  and the signed point estimate of D_CAMS is below F. (b) `CAMS changed`: the interval of D_CAMS
  lies above zero, D_CAMS is beyond the floor, and the signed point estimate of D_ENS is above
  minus F. (c) `both changed`: both intervals exclude zero on the needed side and both are beyond
  the floor. (e) `cannot say`: everything else. SARAH-3 and ERA5 enter only the controls below,
  not the verdicts. Two overrides apply to a regime-adjusted verdict of (a), (b), or (c) only: the
  verdict
  becomes `cannot say` when removing any one station gives a different verdict
  (leave-one-station-out), or when the raw verdict is anything else, a raw gate failure
  included. A gate failure and (d1) are otherwise reported as they stand. Station drift check: a
  station is flagged when ERA5, SARAH-3,
  CAMS, and ENS all have a station-level regime-adjusted D_p of the same sign and magnitude above
  the network-wide F. When 1 or 2 stations are flagged, the verdict is the one from the rule rerun
  with those stations dropped, including a fresh leave-one-station-out and a fresh
  raw-versus-adjusted comparison, and the verdict with all
  stations is reported beside it. When 3 or more are flagged, which takes precedence over every
  verdict except (d2), the verdict is `cannot say: possible
  network-wide station drift`. D_p minus D_ERA5 is reported
  as a sensitivity. The 2026
  part runs the same rule for 2026 against 2025 if a free ground truth is found. If none is, the
  2026 part reports the changes of ENS and CAMS against SARAH-3 and ERA5 only, with verdicts limited
  to `consistent with an ENS change` or `consistent with a CAMS change or shared-sensor drift`,
  never `ENS changed`. ERA5
  and SARAH-3 are the 2026 references. SARAH-3 and CAMS share the Meteosat SEVIRI sensor, so a
  move of ENS against SARAH-3 is either an ENS change or a shared-sensor drift, and the verdict
  says so; SARAH-3 can detect only a CAMS-only algorithm change, as a move of CAMS against SARAH-3.
  ERA5 is the sensor-independent reference, with the caveat of the weather year. The page lists
  the licensed products that would settle 2026 (full MIDAS under the CEDA licence and Met Office
  commercial data). The CAMS version of the new fetch is recorded, and 2 or 3 stored farm points are
  refetched to confirm that the new fetch agrees with the stored CAMS; the hour-end label is checked
  with a lag scan against MIDAS; CAMS hours with reliability below 1 are kept in the primary run and
  dropped in a sensitivity.
benchmark: >-
  The bias of each product against the same station windows in 2024; no earlier experiment is
  beaten.
row_set_id: not applicable (no forecasts of power are scored)
metric: >-
  Bias in W/m2 and in percent of mean daytime irradiance, by month and year, with 95% block
  bootstrap intervals over 7-day blocks of days.
verdict: inconclusive
best_arm: >-
  None. The experiment fits no arm. At the 10 stations, the pre-registered gate fails: the
  ENS-to-CAMS ratio, adjusted for cloudiness, rose by 1.0% (95% interval: a rise of 4.3% to a fall
  of 2.3%) from 2024 to 2025, against the fall of 3% to 5% that the prediction expected.
headline: >-
  The ground stations cannot say which product drifted. The ratio of mean ensemble to mean CAMS
  irradiance falls from 1.064 (2024) to 1.036 (2025) to 1.021 (2026) at the 10 stations, in the
  direction experiment 792 found at its own points (1.088, 1.040, 1.009). After the windows are
  grouped by cloudiness, the 2024-to-2025 change of the ratio is -1.0% (-4.3% to +2.3%), and the 95%
  interval of each product's change in bias against the stations includes zero: ensemble +1.1 W/m2
  (-9.9 to +11.5), CAMS -2.0 W/m2 (-5.4 to +1.3), which are 0.4% and -0.6% of the stations' mean
  daytime irradiance of 313.7 W/m2. We found no free ground-measured irradiance for 2026.
lessons: >-
  The ensemble's bias against the stations depends on the sky: about +80 W/m2 under cloud and -47
  W/m2 under a clear sky, so a sunnier year lowers the ensemble's raw bias with no change in the
  forecast. The raw 2025-minus-2024 change of the ensemble's bias is -11.1 W/m2 (-22.8 to -0.5), and
  splitting the pooled change into the part caused by the mix of cloudiness groups and the part
  caused by change within each group attributes -11.7 W/m2 to the mix and +0.1 W/m2 to change within
  groups. A weather-year effect of this kind may explain part of experiment 792's ratio fall, a
  hypothesis this experiment could not test at experiment 792's points. For 2026, SARAH-3 is the
  only satellite reference, and CAMS rose against it by 8.8 W/m2 (4.1 to 13.1) from April to August
  2025 to the same months of 2026, while the ensemble rose by 12.4 W/m2 (-1.4 to +26.6).
take_home_message: >-
  The ground stations do not show the ensemble's sunshine forecast, or the CAMS satellite estimate,
  drifting between 2024 and 2025. The ratio of the two falls at the stations too, but a cloudier or
  sunnier year moves the ensemble's error by about as much as the whole fall in the ratio, so the
  data cannot name the product that moved. The free ground measurements we found stop at the end of
  2025, so the 2026 part of the question may need a licensed Met Office record.
advice:
  - >-
    Group irradiance windows by clear-sky index (five bins) before comparing the bias of a weather
    product between two years, because the ensemble's bias is about +80 W/m2 under cloud and -47
    W/m2 under a clear sky and a sunnier year lowers the raw bias (section "Results", fig. 2).
  - >-
    Do not read a fall in the ensemble-to-CAMS ratio between two summers as a change in the ensemble
    forecast before checking the cloudiness mix of both summers, because the stations' raw ensemble
    bias change is -11.7 W/m2 from the mix and +0.1 W/m2 from within-group change (section
    "Results", paragraph on the cloudiness mix).
  - >-
    Use SARAH-3 only to detect a CAMS-only change, and say that SARAH-3 and CAMS both derive from
    the Meteosat SEVIRI sensor (Spinning Enhanced Visible and InfraRed Imager), because a drift of
    that sensor moves both of them (2026 comparison against SARAH-3).
  - >-
    For a 2026 answer, get licensed Met Office radiation observations (full MIDAS or Camborne and
    Lerwick records), because none of the free pyranometer records we checked covers 2026 (section
    "Free 2026 ground truth").
production_status: not-for-production
adopted_in: none
---

**The ground-measured irradiance at 10 Met Office stations does not settle whether the ECMWF
ensemble's irradiance forecast or the CAMS irradiance estimate moved between 2024 and 2025.**
[Experiment 792](../00792-solar-network-extra-ens-weather-inputs/result.md) (extra ensemble weather
inputs for the solar neural network) found that the ratio of the mean day-ahead irradiance forecast
of the ECMWF (European Centre for Medium-Range Weather Forecasts) ensemble to the mean irradiance
estimate of CAMS (the Copernicus Atmosphere Monitoring Service, a satellite product) fell from 1.088
in 2024 to 1.040 in 2025 and 1.009 in 2026, from April to October, at its solar-farm points. We
asked which product moved: the ensemble toward the irradiance the ground measures, CAMS away from
it, or neither. We compared both products, and two more (SARAH-3, a second satellite estimate, and
ERA5, the ECMWF reanalysis), with the hourly global irradiation that 10 Met Office radiation
stations measured from April to October of 2024 and 2025. The change in each product's bias against
the stations is smaller than the 95% interval around it. We found no free ground measurements for
2026.

**Verdict: `inconclusive`. The gate, a test written down before the run, failed, so the decision
rule's own verdict is "stations do not show the effect; cannot attribute".** The gate asks that the
ratio of mean ensemble to mean CAMS irradiance, with windows grouped by cloudiness, falls from 2024
to 2025 with an interval that excludes zero. The ratio rose by 1.0% (95% interval: a rise of 4.3% to
a fall of 2.3%), where the prediction expected a fall of 3% to 5%. Without the cloudiness grouping
(the raw estimate) the ratio fell by 2.6% (95% interval: a rise of 1.2% to a fall of 6.8%), an
interval that also includes zero. The decision rule is the `decision_rule` field of this page's
front matter, and no part of it changed after the numbers were seen.

## Results

**Terms.** A window is a 3-hour daytime stretch (the sun at least 5 degrees up at its centre) at one
station. A product's bias is the product's mean irradiance minus the station's, in W/m2, and D is
the bias in April to October of 2025 minus the bias in 2024. Positive D means the product became
brighter against the station. The cloudiness-adjusted D groups windows into five bins by clear-sky
index (the station's irradiance divided by the clear-sky irradiance, so 1 is a clear sky), averages
each bin, and weights the bins by their share of all windows of both years. The mean daytime station
irradiance is 313.7 W/m2, so the floor F, 1% of it, is 3.1 W/m2. Every column of the table below
uses the same 8,975 windows in 2024 and 8,970 in 2025.

| Product | D, cloudiness-adjusted (W/m2) | as % of station mean | D, raw (W/m2) |
|---|---|---|---|
| ECMWF ensemble, day ahead | +1.1 (-9.9 to +11.5) | +0.4 (-3.2 to +3.7) | -11.1 (-22.8 to -0.5) |
| CAMS | -2.0 (-5.4 to +1.3) | -0.6 (-1.7 to +0.4) | -4.3 (-6.9 to -1.4) |
| SARAH-3 | +0.2 (-3.8 to +4.3) | +0.1 (-1.2 to +1.4) | -2.2 (-5.4 to +1.1) |
| ERA5 | +10.3 (-1.8 to +21.9) | +3.3 (-0.6 to +7.0) | -0.4 (-11.9 to +10.2) |

**The ensemble's raw bias fell with the cloudiness mix, not with the forecast.** The year 2025 had
more clear windows than 2024: the share of windows with a clear-sky index of 0.8 or more rose from
25.7% to 34.2%, and the share below 0.2 fell from 7.8% to 3.9%. The ensemble is about 80 W/m2 too
bright when the clear-sky index is below 0.4 and about 47 W/m2 too dark at 0.8 or more. A split of
the raw change into the effect of the bin mix and the change within bins gives -11.7 and +0.1 W/m2.
The split pools windows rather than averaging station-months, so its total (-11.6) differs slightly
from the raw change in the table (-11.1). The raw CAMS fall of 4.3 W/m2 is also partly mix (1.97 of
4.40 W/m2 in the same pooled split), and its adjusted D lies inside the floor.

**The ratio falls at the stations too.** Over all daytime windows the mean ensemble divided by the
mean CAMS is 1.064 (1.035 to 1.097) in 2024, 1.036 (1.006 to 1.069) in 2025, and 1.021 (1.004 to
1.038) in 2026, and the ratio falls at every one of the 10 stations in both steps (figure 3). The
2025-to-2026 step cannot be attributed, because the stations' record ends in 2025.

**A satellite reference shows CAMS moving in 2026, but a shared sensor limits what that shows.**
From April to August 2025 to the same months of 2026, against SARAH-3, CAMS rose by +8.8 W/m2 (+4.1
to +13.1; 2.3% of the SARAH-3 mean for those months, 1.1% to 3.4%) and the ensemble by +12.4 W/m2
(-1.4 to +26.6; 3.2%, -0.4% to 6.9%). The ensemble-to-CAMS ratio moved by -0.8% (-4.8% to +2.9%) in
those months. SARAH-3 and CAMS both derive from the Meteosat SEVIRI sensor, so a drift of that
sensor would move both and cancel in this comparison. A rise of CAMS against SARAH-3 therefore
points to a CAMS-only change (a new algorithm version or input), and the ensemble's rise against
SARAH-3 is not distinguishable from zero. Against ERA5, from April to July 2025 to the same months
of 2026, CAMS rose by +10.8 W/m2 (-6.4 to +24.5) and the ensemble by +11.9 W/m2 (-0.7 to +23.4).

![Monthly bias of each product against the stations](fig1_monthly_bias.svg)

![Change of each product's bias from 2024 to 2025](fig2_change_of_bias.svg)

![Ratio of the ensemble to CAMS at the stations and in experiment
792](fig3_ensemble_to_cams_ratio.svg)

**What the result does not show.** The 10 stations all lie in eastern and central England (latitudes
52.2 to 53.9), so the result need not hold at every point of experiment 792. The ensemble's interval
for D is 21 W/m2 wide (6.8% of the stations' mean), so the stations cannot rule out a change of the
size the prediction expected (5 to 15 W/m2). The ERA5 control moved by +10.3 W/m2 (prediction: under
5). That control result suggests the cloudiness grouping, defined by the station's own irradiance,
also moves the within-bin bias of a product that is computed for a grid cell rather than at the
station. The ensemble minus ERA5 change (-9.2, -17.7 to -1.8) and the CAMS minus ERA5 change (-12.4,
-23.4 to -0.6) should therefore not be read as a product change.

**Free 2026 ground truth: none found.** The sources that were checked are below. Sources that could
not be opened are marked unverified.

| Source | Licence and access | Latest data seen | Verdict |
|---|---|---|---|
| [Met Office MIDAS Open](https://help.ceda.ac.uk/article/4982-midas-open-user-guide), dataset-version 202607 (newest of 9 versions) | Open Government Licence; CEDA login for download | 31 December 2025; next version expected about July 2027 | No 2026 |
| [BSRN](https://bsrn.awi.de/) stations Camborne and Lerwick | BSRN data release guidelines (terms unverified) | Unverified; delivery lags by months | Unlikely before 2027 |
| University of Reading Atmospheric Observatory, [database](https://metdata.reading.ac.uk/ext/) | Token on request; publication needs written consent | Updated daily, last date unverified | Not open |
| [Chilbolton radiometer archive](https://data.ceda.ac.uk/badc/chilbolton/data/radiometer-visible) on CEDA | Open Government Licence v3.0; CEDA login | 2020 | No 2026 |
| Met Office DataHub, WOW, other pyranometer sets | Not checked | Not checked | Not found, not excluded |

The licensed products that would settle 2026 are the full MIDAS archive under a Met Office licence,
Camborne and Lerwick records from the Met Office, and a data-sharing request to the Reading
observatory.

## Checks

- **Median minus mean:** not applicable. The ensemble value is the mean of 51 members, and no median
  or quantile forecast is scored.
- **Error of the mean beside the quantile score:** not applicable, because no quantile score is
  used.
- **Two conditions that require an audit were met:** A control failed (the ERA5 control moved by
  +10.3 W/m2 where the prediction said under 5), and the result contradicts an earlier finding (the
  adjusted ratio fall that experiment 792 found). An audit by a separate Claude Opus session
  re-derived every headline number from the stored matched table with its own code and found no
  discrepancy (all points agree to 3 decimal places, all intervals within 0.15 W/m2 with 5,000
  resamples against 20,000). Its leave-one-station-out, alternative binning (3 bins and 10 quantile
  bins), and nine-cell ensemble variant checks left the verdict unchanged (private audit report
  `data/ml-experiments/briefs/794_audit_2026-12-12.md`, last line PASS).
- **Explanation tested for the contradiction:** the audit's shift-share split and the post hoc
  script `e00794_explain.py` show that the raw ratio does fall at all 10 stations, and that the
  cloudiness mix explains the raw ensemble bias change.
- **Other checks:** the arithmetic check D_ENS minus D_CAMS against the change of the mean ensemble
  minus CAMS agrees to 4e-16 W/m2. Dropping any one station still fails the gate. One station,
  flagged by the station-drift check, shifts the same way in all four products. A rerun without that
  station gives a gate fall of -1.3% (-4.5% to +2.1%) and the same verdict. Keeping only flag 6
  hours (8,960 and 8,950 windows) or only hours with CAMS reliability of 1, the service's own
  quality field (7,107 and 7,202 windows), leaves the verdict unchanged.
- **Plan reviews and departures:** four plan reviews by Claude Opus sessions each returned FAIL on
  wording of the decision rule, and the last edits (the exact arithmetic check, one override rule,
  one order of precedence) were not re-reviewed before the run. The plan to refetch 2 or 3 stored
  CAMS farm points to check that the new extract agrees was dropped, because the farm coordinates
  are private. The CAMS extract was checked against the stations instead.

## Data bugs

- **CAMS was not on disk at the stations.** The stored CAMS covers farm, demand, and public points.
  We fetched hourly CAMS Radiation Service v4.6 at the 10 stations (255,600 rows, no gap, no
  duplicate, no night-time value, nothing above the service's own clear-sky value, correlation with
  the stations 0.962 at lag 0 and 0.85 and 0.88 at lags of -1 and +1 hour).
- **MIDAS flags.** The MIDAS quality-flag counts are 6 (766,702 rows), 6006 (5,077), 1006 (293),
  2006 (20), and 1550 (1). The primary run drops none of them, because an earlier validation of the
  MIDAS Open radiation file found the unusual codes ordinary. The sensitivity keeps flag 6 only. We
  drop 3 negative totals and no row with an `ob_hour_count` other than 1.
- **No MIDAS rows in 2026.** 26,969 of the 85,040 matched windows have no station value (all of 2026
  and gaps), and 5,840 have no SARAH-3 value (after 21 September 2026).
- **The ERA5 download ends on 31 July 2026**, and at 4 stations on the edge of the ERA5 box (the 3
  by 3 mean is a 2 by 3 mean there).
- **The ensemble's "3 by 3" is nine cells at 0.25-degree offsets**, not nine adjacent grid cells; it
  matters only for the sensitivity, which agrees with the nearest cell (D of +1.6 W/m2 for adjusted
  and -10.9 W/m2 for raw).
- **Time-stamp conventions were checked, not assumed.** SARAH-3 slots are moved forward 30 minutes,
  and the correlation of CAMS and of the ensemble with the stations peaks at a window offset of 0
  (CAMS 0.977, ensemble 0.911, against 0.49 to 0.56 at offsets of 3 hours).

## Method

**Architecture.** No weather model or neural network is fitted.

- The ensemble product is the mean over 51 members of the stored ECMWF ensemble's downward shortwave
  flux at the surface, from the 00 UTC run, taking the 3-hour windows that end 27 to 48 hours after
  the run (valid times 03, 06, ..., 24 UTC of the next day), at the ensemble cell nearest each
  station. Each value is the mean over the 3 hours before its time stamp, as experiment 744
  documents.
- The other products are averaged over the same windows. Station hours are MIDAS Open hourly global
  irradiation (kJ/m2 divided by 3.6, hour ending at the label), and a window needs all three hours.
  CAMS and ERA5 (`ssrd` divided by 3600) are hourly, hour ending. SARAH-3 is instantaneous and
  half-hourly, so the slot stamped s stands for the half-hour ending at s plus 30 minutes and a
  window needs all six half-hour slots.
- Every ensemble value was known at the 00 UTC run time, before its window began. The stations,
  CAMS, SARAH-3, and ERA5 are observations of the window itself and enter only as comparators.

**Training regime.** There is none: no fitting, no seed, no GPU. The run used cores 18 to 23, under
1 CPU-process-hour for the matching and 40 minutes for the analysis, at under 8 GB.

**Measurement.**

- The unit is a window with every product present. The primary estimate averages each station-month
  within each of the five clear-sky-index bins (edges 0.2, 0.4, 0.6, 0.8), then weights the bins by
  their pooled share of windows. Intervals resample 7-day blocks of days 20,000 times at 95%,
  separately for each year and jointly across stations, repeating the whole estimate in each
  resample.
- The decision rule (gate, clauses (d1), (a), (b), (c), (e), the arithmetic check,
  leave-one-station-out, the station-drift check, and the 1% floor) is the front matter's, and
  `e00794_analyse.py` implements it. The light-tier code review (two code reviews by Claude Opus
  sessions, the second ending PASS at commit 2b1f3ca61, private notes
  `data/ml-experiments/briefs/794_code_review*_2026-12-12.md`) came before the run.
- The 2026 comparison uses the same estimator with SARAH-3 or ERA5 standing where the station
  stands, and reports changes without a verdict.

## Files

- `ml-experiments/00794-surface-irradiance-drift-of-ens-and-cams/e00794_fetch_cams_stations.py`:
  fetches CAMS hourly irradiance at the 10 stations (adapted from `studies/weather_downloads/
  fetch_cams_public_points.py`).
- `e00794_validate_cams_stations.py`: the `data-validation` checklist on the CAMS extract.
- `e00794_match.py`: builds the matched table of windows. It imports `e00744_common.py` from
  [experiment 744](../00744-ens-half-hourly-interpolation-against-observed-weather/result.md)
  (ensemble reader, clear sky, solar elevation, station list).
- `e00794_analyse.py`: the estimator, bootstrap, gate, clauses, checks, 2026 comparison, and monthly
  table.
- `e00794_explain.py`: the post hoc ratio by year, month, and station.
- `e00794_charts.py`: the three figures.
- `data/studies/downloads/observations/CAMS-at-MIDAS-stations/`: the CAMS extract (read; its README,
  `lineage.json`, and `validation.json` describe it).
- `data/ml-experiments/00794-surface-irradiance-drift-of-ens-and-cams/`: `matched.parquet` (one row
  per station window), `analysis_report.json`, `explain_report.json`, `monthly_bias.parquet`, and
  `match_report.json`.
- Inputs read: the MIDAS Open radiation file, SARAH-3, ERA5 `stage1_box`, and the production
  ensemble store.

## Sources and licences

- [Met Office MIDAS Open](https://help.ceda.ac.uk/article/4982-midas-open-user-guide) under the Open
  Government Licence.
- [SARAH-3](https://doi.org/10.5676/EUM_SAF_CM/SARAH/V003) from the EUMETSAT CM SAF, under CM SAF's
  free data policy.
- [CAMS solar radiation
  time-series](https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries) from
  the Atmosphere Data Store, under the Copernicus licence; the method is [Qu et al.
  (2017)](https://doi.org/10.1127/metz/2016/0781).
- [ERA5 hourly data on single levels](https://doi.org/10.24381/cds.adbb2d47) under the Copernicus
  licence.
- The ECMWF ensemble from the production store, which holds ECMWF forecasts under ECMWF's open data
  licence (CC BY 4.0).

## What the next experiment should answer

**The next experiment should apply the cloudiness grouping at experiment 792's own points.** The
open question is whether the ensemble-to-CAMS ratio fall at those points is also a weather-year
effect. The grouping can be built from CAMS clear-sky values, so the test needs no ground truth at
those points. A licensed 2026 station record would settle the 2026 question.

---
