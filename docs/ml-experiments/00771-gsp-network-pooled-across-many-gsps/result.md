---
id: "00771"
slug: gsp-network-pooled-across-many-gsps
title: >-
  Does one neural network trained on many grid supply points forecast Walpole and Bicker Fen better
  than a network trained on those two alone?
theme: hierarchy-and-pooling
also_relevant_to:
  - production-reference-and-best-guess
  - weather-products-and-blending
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores per-GSP ensemble weather summaries built from the
  production Delta table, a GSP admission table, 3 arms x 25 folds of fitted networks, and their
  forecasts; (2) more than one design would test the idea (pooling over neighbours only, over all
  GSPs, or over all GSPs with a per-GSP normalised target), and this experiment tests the first two
  and keeps the third conditional; (3) it spans experiment 740's import closure, whose callers
  cannot be named without searching; (4) it touches no serving path; (5) it changes no contract.
  Opus plan review, Opus code review, a second Opus review of the fixed code, an Opus results
  review, and an Opus prose review.
hypothesis: >-
  Experiment 740's arm R trains one lag-enabled mixture-density neural network on Walpole (series
  27) and Bicker Fen (series 28), the 2 GSPs that NGED meters, and reaches 11.95 and 11.68 points of
  CRPS on experiment 760's development months. Training the same kind of network on the settled
  power of many GSPs at once (pooling), with one learned embedding per GSP, lowers the CRPS at
  series 27 and series 28, because the extra GSPs add 20 to 30 times more training rows of weather
  and demand pairs and let the network learn the shared weather response from more regions. The
  experiment does not test why: a gain could come from more rows, more weather regimes, or more
  regions with similar demand.
prediction: >-
  Written before any fit. Pooling over all admitted GSPs (arm PA) scores a lower CRPS than the
  two-GSP control with the same inputs (arm O2) by at least 0.20 points of capacity at series 28 and
  by at least 0.10 at series 27, on the 20 development months. Pooling over the neighbours only (arm
  PN) lands between O2 and PA. The prediction can fail: the two NGED series are large 132 kV supply
  points with solar and wind embedded behind them, and the Elexon GSPs are mostly demand-only
  points, so the extra rows may teach a demand response that does not transfer, and one network may
  fit the other GSPs and neglect the two it is scored on.
decision_rule: >-
  Threshold zero for the sign and 0.10 points of CRPS for porting, because pooling adds a data
  source (the public Elexon GSP series) and a series-admission step to the pipeline. Counted
  contrasts, each at 98.75% (Bonferroni over 4): C1 = PA minus O2 at series 28, C2 = PA minus O2 at
  series 27, C3 = PN minus O2 at series 28, C4 = PN minus O2 at series 27; CRPS over NGED's 13
  delivery levels, all leads, the 20 development folds 2024-11 to 2026-06, 5 seeds paired by seed
  index, month-block bootstrap with the seed jackknife as in experiment 760. Supported if C1 and C2
  have upper bounds below 0 and point estimates at or below -0.10; partly supported if one of them
  does; small gain if the intervals are below 0 with points between -0.10 and 0; refuted if an
  interval lies wholly above 0; otherwise inconclusive. The sealed block (2026-07 to 2026-11) is
  scored once, after the development verdict is committed, and can only veto a port.
benchmark: >-
  Arm O2 (the same network trained on series 27 and 28 only, ENS inputs only, smooth interpolation)
  is the paired control. Arm R (experiment 760's stored 10-seed forecasts) is the production
  reference and is reported beside every contrast, labelled not comparable (see "Inputs").
row_set_id: gsp_extended_folds_2024_11_to_2026_11_daily_12utc
metric: >-
  CRPS over NGED's 13 delivery levels in points of capacity (1 point is 1% of the series'
  capacity); normalised mean absolute error of the median forecast; q05 and q95 coverage.
---

**This page is the plan, committed before any fit.** We ask whether a single neural network trained
on the settled power of many grid supply points (GSPs) forecasts the two GSPs that NGED meters,
Walpole (series 27) and Bicker Fen (series 28), better than a network trained on those two alone.
We will fit the same network on three sets of GSPs, with ensemble weather forecasts as the only
weather input, score all three on NGED's own telemetry at the two NGED GSPs, and report how well the
pooled network forecasts the other GSPs against the public series. The maintainer asked for this
experiment because NESO may later want forecasts for every GB GSP, so the design avoids anything
that exists only for 2 GSPs. Every finding about series 27 and 28 rests on 2 GSPs.

## Inventory of the inputs on disk (2026-12-05)

- **Power for other GSPs.** `data/ml-experiments/00768-gsp-level-shift-drivers-part-1/gsp_power.parquet`
  holds 77 Elexon GSP identifiers, half-hourly from 2018-05 to 2026-12-01, 11.4 million rows, with
  the settlement run rank. No fetch is needed.
- **ECMWF ensemble (ENS) forecasts for every GSP.** The production Delta table
  `<DATA_PATH_INTERNAL>/NWP` holds 1,671 H3 resolution-5 cells covering 49.65 to 61.06 degrees north
  and 8.89 degrees west to 1.98 degrees east, every 00Z run from 2020-10-15 (about 383 GB), with 11
  weather columns per member. This covers every GSP. The 77 identifiers match polygons in NESO's
  GSP region map (`00749-.../neso/unzipped`, 362 regions) for all but 5 (FERRB1, CLT03, SALL1,
  BRFO_1, NORM_1), and each of those 5 is excluded below for another reason.
- **Past weather estimates (ERA5) and satellite irradiance (CAMS).** The ERA5 stage-1 box of
  experiment 607 covers only 51.75 to 54.25 degrees north and 1.25 degrees west to 1.25 degrees east
  (11 by 11 cells of 0.25 degrees, 2019-09 to 2026-10). CAMS at 15 minutes exists for the two sites
  D1 and D6 only. **Neither exists for the other GSPs.** A fetch would need 7 ERA5 single-level
  variables and CAMS irradiance at about 55 region points over 2019-09 to 2026-11, from the
  Copernicus Climate and Atmosphere Data Stores (free). The ERA5 half is roughly 2 to 4 GB; the CAMS
  half has not been sized. This plan needs neither: **it uses no ERA5 and no CAMS, so nothing is
  fetched.**
- **Capacity.** NGED's effective capacity exists for the two series only (384.3 and 170.9 MW,
  experiment 760's `capacity.json`). The other GSPs get a capacity defined below.

## Design

**All arms use ensemble forecasts as the only weather input, because that is the weather the other
GSPs have.** Experiment 751 found the ENS-only network (its arm O) 0.13 points of CRPS better than
arm R at series 28 at lead days 0 to 5 on 8 months, with an interval from 0.69 better to 0.42 worse,
so dropping ERA5 and CAMS pre-training does not visibly cost skill at the two GSPs. This experiment
therefore adds a control that has also dropped them, instead of comparing the pooled network
directly with arm R.

**Arms.** Each arm is experiment 740's lag-enabled mixture-density network with the ENS stage (stage
2) and the 90-day-half-life fine-tune (stage 3) of arm R, and no stage 1.

- **O2 (control):** trained on series 27 and 28 only.
- **PN (neighbours):** trained on series 27 and 28 plus the 10 admitted GSPs whose region centroids
  lie nearest to the centroids of series 27 and series 28 (5 nearest to each, without repeats).
- **PA (all admitted):** trained on series 27 and 28 plus every admitted GSP (about 55).
- **PZ (conditional):** PA with each GSP's target normalised by its own trailing mean and standard
  deviation instead of its capacity. Fitted only if PA's measured cost is under 3.0 GPU-process-hours
  after the smoke test; otherwise dropped, and the page says so.
- **R (reference, no fit):** experiment 760's stored arm R forecasts (10 seeds, 25 folds).

**Every arm has a learned embedding per GSP, which is how the one network tells GSPs apart.** The
network already carries a series embedding, so the pooled arms reuse it with more entries.

**Admission rule, fixed before any score is read.** A public Elexon GSP enters the pooled arms if,
over 2022-11-01 to 2026-11-30, it has at least 99% of its half-hours, no run of more than 48
identical half-hours, no more than 2% of half-hours below zero, a mean above 10% of its 99th
percentile, a single NESO region polygon, and no identifier that sums several GSPs. A preliminary
count on 2026-12-05 gave 55 of 77 admitted. The 22 rejected include the Elexon identifiers of
Walpole and Bicker Fen themselves (WALP_1, WALP_B, BICF_1), whose signed flows are dominated by
embedded generation; the NGED telemetry replaces them. The code writes the admission table with
the reason for each rejection, and the page prints it.

**Capacity of a public GSP.** Capacity is the 99.5th percentile of the settled power over the 730
days before each fold's cut-off (the training-time scale, with no look-ahead). Scores of the public
GSPs use a single fixed scoring capacity, the 99.5th percentile over 2022-11-01 to 2026-06-30, so
that points of capacity are comparable across folds. Series 27 and 28 keep NGED's effective
capacity.

**Inputs and the smooth-ENS rule.** The per-GSP ENS summaries are built from the Delta table at the
H3 cell holding each region's representative point (the point inside the polygon nearest its
centroid), with production's half-hourly interpolation (`_upsample_nwp_to_half_hourly` and
`_resample_radiation`) applied per ensemble member before the mean and spread. **Arm R, and
experiment 751's long cache, read ENS summaries that are held flat over the 3-hour and 6-hour step
windows, so the contrast of any pooled arm with arm R changes three things at once: the weather
steps, the missing pre-training, and the pooling. The contrast with arm R is therefore labelled not
comparable and reported for reference only.** The clean pooling contrasts are PA minus O2 and PN
minus O2, which share the smooth inputs and the missing pre-training. Experiment 745 found that
smoothing leaves the skill of the solar forecast unchanged at the Primaries. For series 27 and 28
the cell of arm R's home point is used, so that O2's weather location is arm R's.

**No look-ahead.** Each origin reads the 00Z ENS run at or before 09:00 UTC of the origin day, as
arm R does, and the lag-time weather at each lag time comes from the earliest-lead row of an ENS
run issued at or before that time. A test asserts both on every scored row, and the hidden-power
gate of experiment 760 (every reading from the cut-off on set to missing) is rerun at fold 2024-11
for O2 and PA.

**Targets and scoring truth.** Series 27 and 28 train and score on NGED's cleaned telemetry (with
experiment 398's `substation_zero` flags dropped, and series 28's corrected sign). The public GSPs
train and score on the Elexon settled series, labelled as settlement data and not telemetry. The
settled power of recent months is a first reconciliation and may differ from final settlement.

## Folds, seeds, and scoring

- **Folds:** experiment 760's 25 monthly folds. Development: 2024-11 to 2026-06 (20 folds). Sealed:
  2026-07 to 2026-11 (5 folds), scored once after `scores/verdict.json` is committed and a marker
  file holds that commit's hash.
- **Seeds:** 5 seeds (0 to 4) for O2, PN, and PA, paired by seed index. Arm R reports its 10 seeds.
- **Refit:** monthly, as the standing practice requires.
- **Metrics:** CRPS over the 13 delivery levels in points of capacity; the normalised mean absolute
  error of the median; q01, q05, q95, q99 coverage and pinball loss; every metric by lead band.
  Scores for the public GSPs are CRPS in points of scoring capacity, against Elexon settled power,
  for the 20 development folds, in one table with one row per GSP, labelled "settlement data".
- **Intervals:** the month-block bootstrap of `studies.bootstrap` (20 blocks) with the seed
  jackknife, as experiment 760 did.
- **Noise floor:** experiment 760's 10-against-10-seed half-width of 0.07 at 98.75% on 20 months
  scales to about 0.10 for 5 seeds; any contrast within ±0.10 reads as no detectable difference.
- **Climatology and manual heuristic** rows are included, from experiment 760's baseline code.
- **Plots:** day-ahead and 14-day forecasts at both NGED GSPs for a winter and a summer month; at
  least 8 public GSPs of different size and region, with calendar dates (GSPs are not generators, so
  names are fine); the GSP map coloured by CRPS; the learned embeddings projected to 2 dimensions;
  training and validation loss against the epoch for one fold and one seed per arm.

## Cost, stop rules, and the standing practices

- **Fit counts:** O2 25 folds x 5 seeds, PN 25 x 5, PA 25 x 5, PZ 25 x 5 (conditional). Arm R's
  chains took about 0.009 GPU-process-hours each (experiment 760: 2.3 GPU-process-hours for 250
  chains of 3 stages at 2 series). A chain without stage 1 should cost about 0.006 for O2, so O2
  costs about 0.75. The cost of PN and PA scales with the number of training rows (about 6 and 28
  times O2's) and less than linearly in time, so **the projection is PN about 2.5 and PA about 5.0
  GPU-process-hours, 8.3 in all, with the exact figure fixed only after the smoke test measures one
  chain of each arm.** If the measured projection exceeds 9.0, PA drops to 3 seeds (0 to 2, still
  paired with O2 and PN) before any score is read. The stop line is 9.0 GPU-process-hours.
- **Stop rules:** stop and report, with no verdict, if the hidden-power gate fails above 1e-5 of
  capacity, if the origin-time test fails, if any arm scores worse than month-by-half-hour
  climatology on a development fold at series 27 or 28, or if the GPU-process-hours reach 9.0.
- **Memory and compute:** cores 16-23, one GPU process of at most 12 GB, `systemd-run` scope with
  `MemoryMax=32G`, `MemorySwapMax=0`, one BLAS thread. The scorer streams one fold and one seed at a
  time; the peak is estimated at 6 GB and recorded after the run.
- **Standing practices followed:** monthly refits; cleaned data (the `substation_zero` flags drop
  out, counted per fold); fitted networks saved under the experiment's data folder; stored
  predictions reused (arm R); a month-block interval; tails and coverage reported; forecast
  examples and loss plots; draft pull request; per-phase time log; review markers before each
  phase; the new smooth-ENS rule. The Primary short-history cut does not apply. Experiment 760's
  advice is followed: paired seeds, 20 development months, and a sealed block that can only veto.
- **Departures:** no ERA5 or CAMS pre-training (to keep every GSP's inputs identical), and the
  weather is smooth where arm R's is step-held.

## Method

- **Architecture:** to be filled in with the finished write-up.

## Files

- `ml-experiments/00771-gsp-network-pooled-across-many-gsps/` holds the code, to be listed with the
  finished write-up.
- `data/ml-experiments/00771-gsp-network-pooled-across-many-gsps/` holds the private inputs, fits,
  and forecasts.
