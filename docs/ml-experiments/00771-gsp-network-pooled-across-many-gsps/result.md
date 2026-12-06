---
id: "00771"
slug: gsp-network-pooled-across-many-gsps
title: >-
  Does one neural network trained on many grid supply points forecast Walpole and Bicker Fen
  better than a neural network trained on those two alone?
theme: hierarchy-and-pooling
also_relevant_to:
  - production-reference-and-best-guess
  - weather-products-and-blending
status: finished
kind: other
size: >-
  Anything else, not simple. (1) It stores per-GSP ensemble weather summaries built from the
  production Delta table, a GSP admission table, 3 arms x 25 folds of fitted networks (and a
  fourth arm and a free ERA5 and CAMS fetch if its cost gate passes), and their forecasts; (2)
  more than one design would test the idea (pooling over neighbours only, over all GSPs, or over
  all GSPs with a per-GSP normalised target), and this experiment tests the first two and keeps
  the third conditional; (3) it spans experiment 740's import closure, whose callers cannot be
  named without searching; (4) it touches no serving path; (5) it changes no contract. Opus plan
  review, Opus code review, a second Opus review of the fixed code, an Opus results review, and an
  Opus prose review.
hypothesis: >-
  Experiment 740's arm R trains one lag-enabled mixture-density neural network on Walpole (series
  27) and Bicker Fen (series 28), the two GSPs that NGED meters, and reaches 11.95 and 11.68 points
  of CRPS on experiment 760's development months. Training the same kind of neural network on the
  settled power of many GSPs at once (pooling), with one learned embedding per GSP, lowers the CRPS
  at series 27 and series 28, because the extra GSPs add 20 to 30 times more training rows of
  weather and demand pairs and let the neural network learn the shared weather response from more
  regions. The
  experiment does not test why: a gain could come from more rows, more weather regimes, or more
  regions with similar demand.
prediction: >-
  Written before any fit. Judged on point estimates, pooling over all admitted GSPs (arm PA)
  scores a lower CRPS than the two-GSP control with the same inputs (arm O2) by at least 0.20
  points of capacity at series 28 and by at least 0.10 at series 27, on the 20 development months.
  Pooling over the neighbours only (arm PN) lands between O2 and PA. The prediction can fail: the
  two NGED series are large 132 kV supply points with solar and wind embedded behind them, and the
  Elexon GSPs are mostly demand-only points, so the extra rows may teach a demand response that
  does not transfer, and one neural network may fit the other GSPs and neglect the two GSPs it is
  scored on.
decision_rule: >-
  Threshold zero for the sign and 0.10 points of CRPS for porting, because pooling adds a data
  source (the public Elexon GSP series) and a series-admission step. Counted contrasts, each at
  98.75% (Bonferroni over 4): C1 = PA minus O2 at series 28, C2 = PA minus O2 at series 27, C3 =
  PN minus O2 at series 28, C4 = PN minus O2 at series 27; CRPS over NGED's 13 delivery levels,
  all leads, the 20 development folds 2024-11 to 2026-06, 3 seeds per arm, month-block bootstrap
  over 20 blocks with an independent seed jackknife per arm (the arms share no fitted stage, so
  seeds are not paired and the two arms' seed variances add). Verdict, read in this order.
  Supported: C1 and C2 both have upper bounds below 0 and point estimates at or below -0.10.
  Refuted: C1 or C2 has a lower bound above 0. Partly supported: one of C1 and C2 meets the
  supported condition and the other has an interval containing 0. Small gain: C1 and C2 have upper
  bounds below 0 and a point above -0.10. Otherwise inconclusive. C3 and C4 decide nothing; they
  are read as the dose-response check "PN lies between O2 and PA", which holds if both PN points
  lie between the O2 and PA points. The sealed block (2026-07 to 2026-11) is scored once, after
  the development verdict is committed; a supported or small-gain verdict is ported only if PA
  minus O2 has a negative point estimate at both series on the sealed block. Power: with 3
  unpaired seeds and 20 month blocks the 98.75% half-width is expected to be 0.2 or more
  (experiment 760's recipe contrasts: 0.19 at series 28 and 0.22 at series 27), so a true effect
  of -0.20 reaches "supported" about half the time and an effect of -0.10 is not detectable; the
  page states this.
benchmark: >-
  Arm O2 (the same network trained on series 27 and 28 only, ENS inputs only, smooth
  interpolation) is the paired control. Arm R (experiment 760's stored forecasts, a 3-seed reference
  row of its seeds 0 to 2) is the production reference and is reported beside every contrast,
  labelled not comparable (see "Inputs and the smooth-ENS rule" under "Design").
row_set_id: gsp_extended_folds_2024_11_to_2026_11_daily_12utc
metric: >-
  CRPS over NGED's 13 delivery levels in points of capacity (1 point is 1% of the series'
  capacity); normalised mean absolute error of the median forecast; q05 and q95 coverage.
verdict: inconclusive
best_arm: >-
  None. At Bicker Fen (series 28) the 10-nearest-GSP arm PN scored 11.885 points of CRPS against
  11.905 for the two-GSP control O2; at Walpole (series 27) PN scored 11.953 against 12.053.
headline: >-
  Training one neural network on 50 public GSPs as well as the two NGED GSPs changed the CRPS at
  Bicker Fen by +0.25 points (worse) and at Walpole by +0.03, and the 98.75% intervals (about plus
  or minus 0.35 and 0.49) contain zero, so the experiment cannot say whether pooling helps.
lessons: >-
  Pooling over all 50 admitted public GSPs did not beat the two-GSP control at either NGED GSP, and
  the 10-nearest-GSP arm was level with the control. The contrasts resolve effects of about 0.3 to
  0.5 points only, so a gain of 0.1 to 0.2 points would not have been seen. The sealed months split
  by series (pooling better at Bicker Fen, worse at Walpole). The pooled neural network forecasts
  the other 50 public GSPs with CRPS between 1.2 and 7.2 points of scoring capacity, against
  settlement data and with lag inputs that are not available in operation.
take_home_message: >-
  Training one neural network on many grid supply points did not make the forecasts for the two NGED
  grid supply points measurably better or worse. The intervals rule out a gain larger than 0.1
  points at Bicker Fen or 0.45 points at Walpole, but not a smaller gain. The same neural network
  forecasts 50 public grid supply points with errors of 1.2 to 7.2% of each GSP's scoring capacity.
  Those public scores use lag inputs built from readings 3.5 h old, and Elexon publishes its data
  later than that, so those lag inputs are not available in operation. The public scores therefore
  do not yet show that one neural network could forecast every GB grid supply point.
advice:
  - >-
    Pooling all 50 public GSPs did not measurably improve the CRPS at Walpole or Bicker Fen; the
    intervals exclude a gain larger than 0.10 points at Bicker Fen and 0.45 points at Walpole, and
    cannot exclude a smaller gain (C1, C2).
  - >-
    Treat the public-GSP scores (1.2 to 7.2 points of scoring capacity) as an upper bound on skill,
    because their lag inputs use readings 3.5 h old, and Elexon's data arrives later than that, so
    the lags are not available in operation (public GSPs section).
  - >-
    Score a pooled neural network on more than two telemetered GSPs before porting it; two series
    leave interval half-widths of 0.3 to 0.5 points (C1 to C4).
production_status: not-for-production
adopted_in: none
---
**This page asks whether one neural network trained on the settled power of many grid supply points
(GSPs) forecasts the two GSPs that NGED meters better than a neural network trained on those two
alone.** The two GSPs are Walpole (series 27) and Bicker Fen (series 28). The experiment fits the
same neural network on three sets of GSPs, with ensemble weather forecasts as the only weather
input, scores all three on NGED's own telemetry at the two NGED GSPs, and reports how well the
pooled neural network forecasts the other GSPs against the public series. The Result section comes
first and the plan sections follow it, as they were committed before any fit. The maintainer asked
for this experiment because the National Energy System Operator (NESO) may later want forecasts
for every GB GSP, so the design avoids
anything that exists only for two GSPs. Every finding about series 27 and 28 rests on two GSPs.

## Result

**Pooling did not measurably help either NGED GSP, so the verdict is inconclusive.** The experiment
trains the same mixture-density neural network three ways: on Walpole and Bicker Fen only (arm O2,
the control), on those two plus the 10 nearest public GSPs (arm PN), and on those two plus all 50
admitted public GSPs (arm PA). All arms read ensemble weather summaries only. Each arm has three
seeds and 20 development months (2024-11 to 2026-06), and each is scored on NGED's own telemetry.
The score is the CRPS (continuous ranked probability score, smaller is better) in points of
capacity, where 1 point is 1% of the series' capacity: a CRPS of 12 means the forecast distribution
misses the reading by about 12% of capacity on average.

**Every counted contrast has an interval that contains zero.** Each contrast is the pooled arm's
CRPS minus the control's, so a negative number means pooling helped. The intervals are 98.75%
intervals from resampling whole months, widened by the spread across seeds.

| Contrast | Arms | Series | Point | 98.75% interval |
|---|---|---|---|---|
| C1 | PA minus O2 | Bicker Fen (28) | +0.25 | -0.10 to +0.59 |
| C2 | PA minus O2 | Walpole (27) | +0.03 | -0.45 to +0.52 |
| C3 | PN minus O2 | Bicker Fen (28) | -0.02 | -0.30 to +0.26 |
| C4 | PN minus O2 | Walpole (27) | -0.10 | -0.46 to +0.26 |

**Arm PN does not lie between arms O2 and PA, so the dose-response check fails.** At Bicker Fen, PN
scores 11.885, O2 11.905, and PA 12.152. At Walpole, PN scores 11.953, O2 12.053, and PA 12.087. At
both series PN scores lower than both other arms, by amounts inside the noise.

**The stored forecasts of experiment 760 (extended folds for the lag-enabled neural network) are a
reference, not a contrast.** Experiment 760's arm R, trained on the two NGED GSPs and scored on its
seeds 0 to 2, scores 11.659 at Bicker Fen and 11.960 at Walpole. Arm R differs from arm O2 in its
weather summaries and in the fit recipe, so the gap between arm R and arm O2 is not a pooling
result. At Bicker Fen and Walpole, climatology scores 13.571 and 12.617, and a manual heuristic
14.4 and 13.4, so every neural-network arm beats both baselines.

**Four caveats limit the findings.** The first two limit every finding, and the third and fourth
limit the public-GSP scores only. First, all four contrasts rest on two GSPs, so nothing here says
how pooling behaves at a GSP that NGED does not meter. Second, each interval has a half-width of 0.3
to 0.5 points, so a true gain of 0.1 to 0.2 points would not be detected. The arms share no fitted
stage, so their seeds are not paired, and unpaired seeds widen the intervals. Third, the lag inputs
of every public GSP use readings 3.5 h old, and Elexon's published data arrives later than that.
Those lag inputs are therefore not available in operation, and the public-GSP scores are an upper
bound on operational skill. Fourth,
NGED's series 27 telemetry disagrees with Elexon's settled flows at Walpole in places (see
[experiment 769 (Walpole series 27 step versus
Elexon)](../00769-walpole-series-27-step-versus-elexon/result.md)), so the public series is not the
same quantity as the telemetry the NGED contrasts use.

**The five sealed months split by series.** The sealed block (2026-07 to 2026-11) is scored once,
after the verdict is committed. Its point estimates are negative (pooling better) at Bicker Fen
for PA and PN, and positive (pooling worse) at Walpole for both. A port needs the sealed point of PA
minus O2 to be negative at both series, and the sealed point is positive at Walpole, so the block
vetoes a port.
The block cannot change an inconclusive verdict.

**Arms PP and PAF have no results.** Arm PP (PA with the pre-training stage on past weather
estimates and satellite irradiance) was not run and nothing was fetched: the plan expected PP to
fail its cost gate, and no measurement of PP's cost was made. Arm PAF (PA's stage 2 network
fine-tuned on series 27 and 28 only) was not implemented.

### Lead time

| CRPS, points of capacity | Series | O2 | PN | PA | R |
|---|---|---|---|---|---|
| Day 0 to 1 | 28 | 9.396 | 9.068 | 9.513 | 8.851 |
| Day 0 to 1 | 27 | 11.059 | 10.778 | 10.839 | 10.698 |
| Day 2 to 6 | 28 | 11.218 | 11.077 | 11.354 | 10.926 |
| Day 2 to 6 | 27 | 11.867 | 11.732 | 11.855 | 11.753 |
| Day 7 to 13 | 28 | 13.131 | 13.287 | 13.494 | 13.005 |
| Day 7 to 13 | 27 | 12.475 | 12.453 | 12.617 | 12.477 |

**Arm PN scores lowest of the three arms trained here on days 0 to 6 at both series, and arm PA
scores highest at day 7 to 13.** These bands are descriptive, not counted contrasts.

### Tails

**Every row's central 90% interval holds 84.5% to 88.6% of readings, so every row's interval is a
little too narrow.** The rows are
the three arms trained here, arm R, and climatology. The share of readings below the 1% quantile is
1.4% to 2.4%, and the share above the 99% quantile is 0.5% to 3.5%.

### The public GSPs

**The pooled neural network forecasts the other GSPs with CRPS between 1.2 and 7.2 points of
scoring capacity.** These scores are against the public settlement data, not NGED telemetry, and
the lag inputs they use are not available in operation (the readings are 3.5 h old, and Elexon's
data arrives later). Arm PA's lowest scores are at SHEC_3 (1.23), NORL_3 (1.26), and NEEP_3 (1.28),
and its highest at SALT_1 (7.22), TILBB_1 (6.57), and CREB_1 (5.55). Arm PN trains on 10 of these
GSPs, and scores within 0.3 points of arm PA on all 10 (GRIW_1 is 0.30 worse). The per-GSP table is
in `scores/dev/tables.md` in the private data folder.

### Figures

![Four contrasts with their 98.75% intervals](contrasts.svg)

**Figure 1: the four counted contrasts.** Each dot is the pooled arm's CRPS minus the control's, in
points of capacity (negative means pooling helped), and each line is the 98.75% interval. Every
line crosses zero. Arms PN and PA train on 10 and 50 public GSPs plus the two NGED GSPs.

![Day-ahead forecasts at the two NGED GSPs](forecasts_day_ahead.svg)

**Figure 2: day-ahead forecasts at Bicker Fen and Walpole.** One forecast origin (09:00 UTC on the
9th of December 2025 and of June 2025) per panel, in per cent of capacity. Black is NGED's
telemetry, the blue line is the median of arm O2, the purple line is the median of arm PA, and the
band is PA's 5% to 95% quantiles. Both medians are 3-seed averages.
Bicker Fen's power goes negative (reverse flow) at times.

![14-day forecasts at the two NGED GSPs](forecasts_14_day.svg)

**Figure 3: the same origins over the full 14-day horizon.** The bands widen with lead time at both
GSPs, and the medians of O2 and PA stay close to each other. At Bicker Fen in June, the deepest
negative dips of the telemetry lie outside PA's 5% to 95% band.

![Arm PA at eight public GSPs in winter](public_gsps_winter.svg)

**Figure 4: arm PA at eight public GSPs in December 2025.** The GSPs span the range of scoring
capacity (11 to 534 MW), and power is in per cent of scoring capacity. Black is Elexon's settlement
data. The forecast's lag inputs are not available in operation (readings 3.5 h old, with Elexon's
data arriving later). The forecast follows the daily cycle at every GSP, and the band is widest at
SALT_1, whose CRPS is the highest of the 50.

![Arm PA at eight public GSPs in summer](public_gsps_summer.svg)

**Figure 5: the same eight GSPs in June 2025.** The units, colours, and caveat are those of Figure
4.

![Arm PA's CRPS by GSP position](gsp_map.svg)

**Figure 6: arm PA's CRPS at each of the 50 public GSPs, by position.** Colour is the CRPS in points
of scoring capacity, and circle size is scoring capacity. Longitude is scaled by the cosine of 54
degrees north so that distances look right. The 50 GSPs lie in a few NESO regions, not all of GB.

![Arm PA's GSP embeddings](embeddings.svg)

**Figure 7: arm PA's learned embedding of each series, projected to two dimensions.** Each point is
one series (fold 2026-06, seed 0), and the axes are the first two principal components, with their
shares of the variance. Walpole and Bicker Fen (orange) sit at the lower left, apart from most
public GSPs. The embedding is an 8-dimensional learned vector per series, which is how the one
neural network tells the series apart.

![Stage A's training and validation loss](loss_curves.svg)

**Figure 8: stage A's training and validation loss for one fold (2025-03) and one seed.** The loss
is the negative log-likelihood per row (lower is better). The validation rows differ between arms
(O2 and PA stop on the two NGED series, PN on its 12 series), so the validation curves are not
comparable across arms.

## Inventory of the inputs on disk (2026-12-05)

- **Power for other GSPs.**
  `data/ml-experiments/00768-gsp-level-shift-drivers-part-1/gsp_power.parquet`
  holds 77 Elexon GSP identifiers, half-hourly from 2018-05 to 2026-12-01, 11.4 million rows, with
  the settlement run rank. No fetch is needed.
- **European Centre for Medium-Range Weather Forecasts (ECMWF) ensemble (ENS) forecasts for every
  GSP.** The production Delta table `<DATA_PATH_INTERNAL>/NWP` holds 1,671 H3 resolution-5 cells
  covering 49.65 to 61.06 degrees north and 8.89 degrees west to 1.98 degrees east, every 00Z run
  from 2020-10-15 (about 383 GB), with 11 weather columns per member. The ENS table therefore covers
  every GSP. The 77 identifiers match polygons in NESO's GSP
  region map (`00749-.../neso/unzipped`, 362 regions) for all but 5 (FERRB1, CLT03, SALL1, BRFO_1,
  NORM_1), and each of those 5 is excluded below for another reason.
- **Past weather estimates (ERA5) and satellite irradiance (CAMS).** The ERA5 stage-1 box of
  experiment 607 covers only 51.75 to 54.25 degrees north and 1.25 degrees west to 1.25 degrees east
  (11 by 11 cells of 0.25 degrees, 2019-09 to 2026-10). CAMS at 15 minutes exists for the two sites
  D1 and D6 only. **Neither exists for the other GSPs.** A fetch would need the ERA5 single-level
  variables and CAMS irradiance at the region points of the admitted GSPs over 2019-09 to 2026-11,
  from the Copernicus Climate and Atmosphere Data Stores (free). A fetch over the whole of Great
  Britain would be about 2 to 4 GB for ERA5, and a box over the admitted GSPs would be under 1 GB;
  the CAMS half has not been sized. The arms O2, PN, and PA need neither. **The conditional arm PP
  below needs both, so the plan includes a free fetch of under 5 GB (section "Fetch for arm PP").**
- **Capacity.** NGED's effective capacity exists for the two series only (384.3 and 170.9 MW,
  experiment 760's `capacity.json`). The other GSPs get a capacity defined below.

## Design

**Arms O2, PN, and PA use ensemble forecasts as the only weather input, because ensemble forecasts
are the only weather the other GSPs have on disk.** Experiment 751 found that pre-training on ERA5
and CAMS helped when the ENS history was held equal (its contrast C3, arm O minus R3L, was +0.33
points, with an interval from +0.02 to +0.64), so the neural network without pre-training (O2) is
probably weaker than arm R.
**Pooling may therefore only replace the missing pre-training, and a supported verdict says nothing
about the production recipe, which has stage 1.** Arm PP, the pre-trained pooled arm, was not run.
The paired control for this experiment is O2, not arm R.

**Recipe common to arms O2, PN, and PA.** There is no stage 1. Stage 2 starts from random
weights with every part trainable (experiment 751's arm O), trains on the ENS rows of the 730 days
before the cut-off (arm R's window, from experiment 751's long cache for series 27 and 28 and from
the new per-GSP summaries for the others), and stage 3 is the 90-day-half-life fine-tune. The two
previous-day CAMS columns are set to zero in every arm, in training and in scoring, as experiment
760's arm RZ does, because the other GSPs have no CAMS. Rows carry equal weight, so series 27 and 28
are about 3.5% of the rows of PA. Equal row weights are a deliberate choice, and no arm tests that
choice (arm PAF, which would have tested it, was not implemented).

- **O2 (control):** stages 2 and 3 on series 27 and 28 only.
- **PN (neighbours):** stages 2 and 3 on series 27 and 28 plus the 10 admitted GSPs whose region
  centroids lie nearest to the centroids of series 27 and series 28 (5 nearest to each, without
  repeats). Early stopping uses the validation rows of all its series.
- **PA (all admitted):** stages 2 and 3 on series 27 and 28 plus every admitted GSP (50).
  Early stopping uses the validation rows of series 27 and 28 only, so the stored epoch follows the
  two scored series.
- **PAF (not implemented):** the plan described PA's stage 2 network followed by a stage 3 fine-tune
  on series 27 and 28 only, as a test of pooling as transfer. Arm PAF was not implemented, and no
  result depends on it.
- **PP (conditional, pre-trained pooled):** PA with stage 1, the production recipe's pre-training on
  ERA5 and CAMS pseudo-runs of every pooled series, before stages 2 and 3, with stage 1 rows cut at
  each fold's cut-off as arm R's are. The CAMS columns are real in stage 1 and zero in stages 2 and
  3 (as in arm RZ), a train-time mismatch the page states. Seeds 0 to 2, 25 folds, unpaired
  jackknife as for the other arms. **Gate, decided before any fetch and before any score is read:**
  after the smoke test of O2, PN, and PA and the application of the fallback ladder, PP's cost is
  projected as PA's measured chain plus stage 1 scaled from experiment 760's measured stage 1 (about
  0.031 GPU-process-hours per fold of 10 seeds at 2 series) by PA's row count. PP is fetched for and
  fitted only if the projected total of O2, PN, PA, and PP is under 9.0; PP never displaces PN or
  PA. Because PA alone is projected at 5 to 8, PP is expected to fail the gate. In that case nothing
  is fetched and PP is not run. Contrasts, if fitted, are reported and not counted (the Bonferroni
  count stays 4): PP minus PA, and PP minus arm R, which is labelled not comparable (the CAMS
  columns are zeroed in stages 2 and 3 and pooling differs).
- **R (reference, no fit):** experiment 760's stored arm R forecasts (a 3-seed reference row: its
  seeds 0 to 2 of 10, 25 folds).

**Every arm has a learned embedding per GSP, which is how the one neural network tells GSPs
apart.** Experiment 740's neural network already carries a series embedding, so the pooled arms
reuse that embedding with more entries.

**Admission rule, fixed before any score is read.** A public Elexon GSP enters the pooled arms if,
over 2022-11-01 to 2026-06-30 (the development window, so the rule reads no sealed month), it has at
least 99% of its half-hours, no run of more than 48 identical half-hours, no more than 2% of
half-hours below zero, a mean above 10% of its 99th percentile, a single NESO region polygon, and no
identifier that sums several GSPs. The first count on 2026-12-05 omitted the polygon test and gave
55 of 77 admitted. Enforcing the polygon test before any score was read removes 5 GSPs (BISW_1,
BRIM_1, CELL_1, ECLA_1, and HAMHC1, each with 2 polygons) and leaves 50 of 77 admitted. GREN_1 also
has 2 polygons but is one of arm PN's neighbours, so GREN_1 stays admitted and the admission table
flags it. The 27 rejected GSPs include the Elexon identifiers of Walpole and Bicker Fen themselves
(WALP_1, WALP_B, BICF_1), whose signed flows are dominated by embedded generation. The NGED
telemetry replaces those three identifiers. The rule picks demand-dominated GSPs on purpose,
because the demand-dominated GSPs are the majority of the GSPs NESO may want forecast. The admitted
GSPs lie in a few NESO distribution-network groups, not all of GB. The code writes the admission
table, with the reason for each rejection, to the private data folder.

**The neighbours of arm PN are the 5 GSPs nearest to each NGED GSP among the GSPs that pass every
check except the polygon test, measured between NESO region centroids.**

**Upstream stamps were written by hand.** The admission table and the ENS summaries carry a stamp of
the code that built them. The scripts write their own stamp when they build, but the stamps on
disk were written by hand at 05:53 on 2026-12-06, after the summary build at 02:04 and after the
polygon-rule edit, which changed no summary identifier, so the stored summaries are the ones the
current code would build.

**Elexon time labels.** Elexon labels a settlement period by its start, and the grid of NGED's
telemetry labels each half-hour by its end. The public GSPs' power is shifted 30 minutes later
before it is placed on the grid. Over 2024, the Elexon sum of WALP_1 and WALP_B correlates 0.9725
with series 27 unshifted and 0.99995 shifted.

**Capacity of a public GSP.** Capacity is one fixed number per GSP: the 99.5th percentile of the
absolute settled power over 2022-11-01 to 2026-06-30. The fits and the scores both divide the
public GSP's power by this number, so points of capacity are comparable across folds and the
training target needs no per-fold rescaling. A fixed number computed from data up to 2026-06 gives
the early folds a scale that is slightly informed by later months. The scale shifts a GSP's
standardised target by a constant, so the effect is a rescaling and not a forecast signal. Series
27 and 28 keep NGED's effective capacity.

**Inputs and the smooth-ENS rule.** The per-GSP ENS summaries are built from the Delta table at the
H3 cell holding each region's representative point (the point inside the polygon nearest its
centroid), with production's half-hourly interpolation (`_upsample_nwp_to_half_hourly` and
`_resample_radiation`) applied per ensemble member before the mean and spread. For series 27 and
28 the cell of arm R's home point is used, so that O2's weather location is arm R's, while the
public GSPs use the region's representative point. The ENS table has one missing run, about
2024-01-01 to 2024-01-03. Rows that need the missing run fall back to the latest earlier run.

**Arm R's ENS summaries, including experiment 751's long cache, are already smooth.** Their
builders (experiments 48, 633, and 707) call production's `_upsample_nwp_to_half_hourly` per
ensemble member before the mean and spread. A read of the stored summaries of series 28 on
2026-12-05 shows temperature linearly interpolated and shortwave radiation interpolated by
piecewise cubic Hermite interpolation (PCHIP) inside each 3-hour and 6-hour window. The new
per-GSP summaries use the same function, so the inputs of O2, PN, PA, and arm R match in form.
Experiment 745 found that smoothing leaves the skill of the solar forecast unchanged at the primary
substations. The contrast with arm R still differs in pre-training, the zeroed CAMS columns, and
pooling, so the contrast with arm R is labelled not comparable. The clean pooling contrasts are PA
minus O2 and PN minus O2, which share the smooth inputs and the missing pre-training.

**No look-ahead.** Each origin reads the 00Z ENS run at or before 09:00 UTC of the origin day, as
arm R does, and the lag-time weather at each lag time comes from the earliest-lead row of an ENS run
issued at or before that time. A test asserts both on every scored row, and the hidden-power gate of
experiment 760 (every reading, of the NGED series and of the public GSPs, from the cut-off on set to
missing) is rerun at fold 2024-11 for O2 and PA.

**Targets and scoring truth.** Series 27 and 28 train and score on NGED's cleaned telemetry (with
experiment 398's `substation_zero` flags dropped, and series 28's corrected sign). The public GSPs
train and score on the Elexon settled series, labelled as settlement data and not telemetry. The
settled power of recent months is a first reconciliation and may differ from final settlement. Lags
of the public GSPs use the latest settlement run, read 3.5 hours after the settlement period.
Elexon's data arrives later than that, so the public GSPs' scores are labelled "lags not available
in operation".

## Folds, seeds, and scoring

- **Folds:** experiment 760's 25 monthly folds. Development: 2024-11 to 2026-06 (20 folds). Sealed:
  2026-07 to 2026-11 (5 folds), scored once after `scores/verdict.json` is committed and a marker
  file holds that commit's hash.
- **Seeds:** 3 seeds (0 to 2) for O2, PN, and PA, the same for every arm and not paired in the
  interval (the plan began with 5; see "Cost and the fallback ladder"). Arm R is a 3-seed reference
  row (seeds 0 to 2 of its 10).
- **Refit:** monthly, as the standing practice requires.
- **Metrics:** CRPS over the 13 delivery levels in points of capacity; the normalised mean absolute
  error of the median; q01, q05, q95, q99 coverage and pinball loss; every metric by lead band.
  Scores for the public GSPs are CRPS in points of scoring capacity, against Elexon settled power,
  for the 20 development folds, in one table with one row per GSP, labelled "settlement data".
- **Intervals:** the month-block bootstrap of `studies.bootstrap` (20 blocks) with the seed
  jackknife, as experiment 760 did.
- **Noise floor:** the expected 98.75% half-width is 0.2 or more (see the decision rule), so a
  contrast inside that band reads as no detectable difference.
- **Climatology and manual heuristic** rows are included, from experiment 760's baseline code.
- **Plots:** day-ahead and 14-day forecasts at both NGED GSPs for a winter and a summer month; at
  least 8 public GSPs of different size and region, with calendar dates (GSPs are not generators, so
  names are fine); the GSP map coloured by CRPS; the learned embeddings projected to 2 dimensions;
  training and validation loss against the epoch for one fold and one seed per arm.

## Fetch for arm PP

**The fetch runs only if arm PP passes its gate above, is free, resumable, and capped at 5 GB; the
plan stops and asks the manager if the measured size exceeds the 5 GB cap.** The fetch script gets
a fresh adversarial review before its first real run, as the `data-download` skill requires. The
fetch script follows the `data-download` skill (measure one chunk first, check the provider's real
parameter names, write each chunk to disk as it arrives, skip cached chunks) and the
`data-validation` checklist afterwards.

- **ERA5:** the single-level variables that `stage1_pilot.demand_inputs.era5_features` reads
  (surface solar and thermal radiation downwards, 2 m temperature and dew point, surface pressure,
  total precipitation, and the 10 m wind components; plus mean sea-level pressure, the 100 m wind
  components, and no precipitation-type field, which the Climate Data Store lacks, as experiment 607
  found), hourly, 2019-09-01 to 2026-11-30, in monthly chunks (about 87 requests) over the
  0.25-degree box that covers the admitted GSPs' region points (about 3 by 5 degrees, roughly 270
  cells), with the ERA5T provisional months flagged. The projected size is about 0.5 GB.
- **CAMS:** the 15-minute time series at each admitted GSP's region point, 2019-09 to 2026-11, in
  yearly chunks as experiment 744's script chunked them (one request per point and year).
  Raw CSVs are about 1.8 GB and the Parquet output under 0.5 GB. Production's stage 1 reads hourly
  CAMS irradiance, with both half-hours taking the hour-ending value; PP averages the 15-minute
  values to that hourly value first, so its stage 1 matches production's. Series 27 and 28 reuse arm
  R's own sources (experiment 607's box and experiment 744's and 751's CAMS files) at their home
  points.
- **Validation:** gaps, duplicates, the hour-of-day profile, the valid-time convention, the exact
  row count, physical ranges, the orientation of the grid, an overlap check of the box against
  experiment 607's stored cells, and of the two NGED points against experiment 751's CAMS file.
- **Use:** ERA5 and CAMS enter only PP's stage 1, as pseudo-runs in the pre-training window up to
  each fold's cut-off, never at forecast time. The past-weather caveat does not apply to stage 2,
  stage 3, or scoring, which read ensemble weather and zeroed CAMS columns only. The thermal-lag and
  solar-gain bundles that use ERA5 and CAMS as stand-ins are checked by the origin-time test.
- **Admission window for PP:** PP's stage 1 reads the public GSPs from 2019-09, so the admission
  rule's quality checks are also run over 2019-09 to 2022-10, and a GSP failing them there enters
  PP's stage 1 only from 2022-11.

## Cost, stop rules, and the standing practices

- **Fit counts:** O2, PN, and PA, each 25 folds x 3 seeds, plus PP (conditional, gated in "Design").
  Experiment 760's log gives about 0.0055 GPU-process-hours per chain without stage 1, so O2 costs
  about 0.7. Phase time is mostly fixed overhead for 2 series, and training time grows roughly with
  the number of batches, so PN (about 6 times O2's rows) is projected at about 2.5 and PA (about 28
  times) at 5 to 8, with the sum fixed only after the smoke test measures one chain of each arm.
  **Fallback ladder, applied before any score is read if the projection exceeds 9.0:** (1) subsample
  each public GSP's training rows to every second day; (2) drop PAF (arm PAF was not implemented);
  (3) PA to 3 seeds (0 to 2); (4) drop PN. The stop line is 9.0 GPU-process-hours. The GPU holds the
  training matrix whole, so the PA matrix (about 28 million rows by about 60 columns in float32, 7
  GB) must fit the 12 GB cap with its activations; the smoke test measures the peak, and step (1)
  applies if it does not fit.
- **CPU build of the inputs:** summarising the ensemble cells of the 55 GSPs that have a summary
  rank over 2,242 runs reads the Delta table's 383 GB once, projected at 2 to 4 hours on 8 cores.
  The site-keyed hooks in the legacy closure must be generalised from the two sites D1 and D6:
  `e00611_pool.group_table` (asserts the sites), the cleaned-power arrays, `e00633_nodes.build_site`
  and the `e00437` trailing features (which need CAMS per site), the test-row matrices and
  `NODE_SITES`, the per-site origin test, experiment 740's D1-then-D6 and sign asserts, experiment
  751's scaler byte-equality check against arm R3, and experiment 398's flags. The code review
  checks each hook.
- **Stop rules:** stop and report, with no verdict, if the hidden-power gate
  fails above 1e-3 of capacity, if the origin-time test fails, if any arm scores worse than
  month-by-half-hour climatology over all development rows at series 27 or 28 (one fold doing so is
  reported and triggers an audit only, because arm R did so in 9 of 40 development series-folds in
  experiment 760), or if the GPU-process-hours reach 9.0.
- **Memory and compute:** cores 16-23, one
  GPU process of at most 12 GB, `systemd-run` scope with `MemoryMax=32G`, `MemorySwapMax=0`, one
  BLAS thread. The scorer streams one fold and one seed at a time; the peak is estimated at 6 GB and
  recorded after the run.
- **Standing practices followed:** monthly refits; cleaned data (the
  `substation_zero` flags drop out, counted per fold); fitted networks saved under the experiment's
  data folder; stored predictions reused (arm R); a month-block interval; tails and coverage
  reported; forecast examples and loss plots; draft pull request; per-phase time log; review markers
  before each phase; the new smooth-ENS rule. The Primary short-history cut does not apply.
  Experiment 760's advice is followed: the same seed list for every arm, 20 development months, and
  a sealed block that can only veto.
- **Departures:** no ERA5 or CAMS pre-training in O2, PN, and
  PA (to keep every GSP's inputs identical), and CAMS columns zeroed in every arm.

## Method

**Every arm trains one neural network from random weights, with no pre-training stage.** The neural
network is experiment 740's arm R neural network: a lag-enabled mixture-density neural network
with one learned embedding per series, reading the ECMWF ensemble summaries of its series' weather
cell, the two previous-day CAMS columns (zeroed in every stage), and the trailing-power lag
features. Each series has its own summary files, which apply the standing smooth-ENS rule
(half-hourly interpolation per member before the mean and spread).

- **Stage A (the plan's stage 2):** random weights, every part trainable, the 730 days before the
  fold's cut-off with flat weights, learning rate 5e-4, at most 60 epochs of 20% of the rows, early
  stopping with patience 8. The held-out weeks are the early-stopping rows. For arm PA, early
  stopping reads the held-out rows of series 27 and 28 only; for O2 and PN it reads all held-out
  rows of the arm's series.
- **Stage 3:** experiment 740's fine-tune with a 90-day half-life, run through `fit_arm`.
- **B1 scale:** the scale of the B1 columns (the thermal-lag and solar-gain columns of experiment
  622) is fitted on the fold's training rows with a valid time at or before the cut-off minus 3.5
  hours, in the first call of the fold.
- **Series:** O2 trains on series 28 and 27 (labels D1 and D6). PN adds the 10 admitted public GSPs
  nearest to them (the 5 nearest to each, measured between NESO region centroids). PA adds all 50
  admitted public GSPs. A public GSP's label is `G{summary_rank:02d}`, and its target is its Elexon
  settled power shifted by 30 minutes (Elexon labels a settlement period by its start, the grid
  labels each half-hour by its end) and divided by its fixed scoring capacity.
- **Process:** `chain` runs stage A and stage 3 for each fold in one process with one build of the
  fold; `readout` writes the 13-level and 11-level forecasts. Phases run under `gpu.sh`, which
  checks the review markers, the 9.0 GPU-process-hour line, and the GPU memory, and takes a lock so
  that one GPU process runs at a time.
- **Scoring:** `e00771_score.py` streams one fold at a time, and `e00771_stats.py` computes the
  contrasts and the verdict. The truth of series 28 and 27 is NGED's telemetry with the flagged
  half-hours dropped.

## Files

- `ml-experiments/00771-gsp-network-pooled-across-many-gsps/`: `e00771_common.py` (paths, constants,
  code-hash stamps), `e00771_control.py` (arms, folds, review markers, failure guard),
  `e00771_admit.py` (the admission rule), `e00771_summaries.py`, `e00771_sites.py`,
  `e00771_rows.py`, `e00771_testrows.py`, and `e00771_trailing.py` (inputs), `e00771_fit.py` (the
  fits and read-outs), `e00771_score.py`, `e00771_baselines.py`, `e00771_report.py`,
  `e00771_stats.py`, and `e00771_sealed.py` (scoring), `gpu.sh` and `run_fits.sh` (launchers), and
  `tests/` (guards).
- Reused: experiments 87, 397, 418, 422, 437, 560, 574, 611, 622, 633, 669, 707, 740, 751, and 760
  (the legacy closure), where experiment 669's fit script is run from an edited source copy.
- `data/ml-experiments/00771-gsp-network-pooled-across-many-gsps/` holds the private inputs (the
  admission table, the ENS summaries of the public GSPs, the rows), `arm_{O2,PN,PA}/` (networks and
  forecasts), `scores/`, `logs/`, and `reviews/` (markers).

## Cost and the fallback ladder

**The ladder is applied before any score is read: all three arms run 3 seeds, and step 1 is
skipped.** A timing chain on folds 2025-03 and 2025-04 with seeds 0 and 1 (4 chains per arm, run in the experiment's own data folder) took 76 s for O2, 249 s for PN, and 1,552 s for PA of GPU-process time. Stage A stopped after
14 to 23 epochs of about 3 s each. PA's cost is dominated by building the training matrix in each
process: about 215 s in step 2, 215 s in the fit, and 160 s in the readout per fold, against about
85 s per chain (57 s stage A, 22 s fine-tune, 6 s readout). With 5 seeds PA would need about 7.0
GPU-process-hours (25 folds x 590 s of build plus 125 chains x 85 s), O2 about 0.7, and PN about
2.2, which with the 0.79 hours already used exceeds the 9.0 stop line. Step 1 (every second day of
public-GSP rows) cuts only the 3 s epochs, so it is skipped. Step 2 does not apply (arm PAF was not
implemented). Step 3 cuts PA to 3 seeds, and the seeds of the other arms follow, so that every arm
has the same seed list; the counted contrasts treat the seeds as unpaired. With 3 seeds the
projection is O2 about 0.4, PN about 1.4, and PA about 5.9, so about 7.7 hours plus the 0.79 used,
which leaves about 0.5 hours for the hidden-power gate and reruns. Step 4 (drop PN) is not applied.

**One build per fold.** The command `chain` runs stage A and the fine-tune of each fold in one
process, so the fold's training matrix is built once, not twice. The measured build is about 215 s
per process and fold, so the saving is about 215 s x 25 folds = 1.5 hours for PA, 0.3 hours for PN,
and little for O2. The projection becomes O2 about 0.4, PN about 1.1, and PA about 4.4 hours, so
about 5.9 hours plus the 0.79 used, which leaves about 2.3 hours of margin. The test
`tests/test_e00771_chain.py` compares the weights and forecasts of `chain` with those of `step2`,
`fit`, and `readout` as three processes (arm O2, fold 2025-03, seed 0, smoke settings). The build
keeps its origin-time and B1 cut asserts, because `chain` calls the same `build_month` and the same
B1 scale function.

**Disk.** One chain writes about 12 MB for O2, 70 MB for PN, and 290 MB for PA (200 MB of fit
tables, 90 MB of seed forecasts). The window matrix is one shared cache of 0.8 GB for PA, not one
file per fold. After a fold's readout the run script deletes that fold's `fits/` tables. The readout
reads the saved networks under `models/`, not `fits/`, and the scorer reads `seed_preds13`. A rerun
of `fit` after the deletion would refit the deleted chains, so the run script never reruns a
read-out fold.

**GPU hours already used.** The real phase log holds 0.79 GPU-process-hours before the fits: the
timing chain (0.52), the smoke test (0.23), and the chain equality check (an estimate of 0.03,
because its scratch log was deleted). The launcher's 9.0 line counts all of them. The timing chain's
outputs are deleted before the fits, because their stamps predate the `chain` command.

**Resuming.** `run_fits.sh` passes only unfinished folds, in blocks of 5, because `fit_arm` rebuilds
every month it is given. The real fits need the `smoke_review` and the `fixed_code_review` markers.

**The hidden-power gate tolerance is 1e-3 of capacity (`HIDDEN_TOLERANCE`), as in experiment 740's
gate.** The plan first said 1e-5. The tolerance was loosened to 1e-3 before any score was read,
because the fits use no deterministic algorithms, and the 13-level forecasts of the same recipe
differed by 9.0e-5 (experiment 740, arm R), 3.6e-6 (arm W), and 7.3e-6 (experiment 760, arm R)
between two runs. A leak moves the quantiles by far more.

## Development verdict

development_verdict: inconclusive

**The development verdict is inconclusive: the 98.75% interval of every counted contrast contains
zero.** The verdict is read from `scores/verdict.json` (20 development months, three seeds, the
three stop rules clear). The numbers are CRPS differences in points of capacity, where a negative
number means the pooled arm is better. The dose-response check (PN between O2 and PA at both series)
does not hold.

| Contrast | Arms | Series | Point | 98.75% interval |
|---|---|---|---|---|
| C1 | PA minus O2 | Bicker Fen (series 28) | +0.25 | -0.10 to +0.59 |
| C2 | PA minus O2 | Walpole (series 27) | +0.03 | -0.45 to +0.52 |
| C3 | PN minus O2 | Bicker Fen (series 28) | -0.02 | -0.30 to +0.26 |
| C4 | PN minus O2 | Walpole (series 27) | -0.10 | -0.46 to +0.26 |

### Sealed block (2026-07 to 2026-11), scored once after the verdict commit

**The sealed block's point estimates split by series, and the positive point at Walpole vetoes a
port.** The block was scored once, after commit `919ca0a86`. The scorer reports signs only, with no
interval, and nothing was tuned on it. The development verdict is inconclusive, so the sealed block
cannot change it.

| Contrast | Arms | Series | Sign of the point |
|---|---|---|---|
| C1 | PA minus O2 | Bicker Fen (series 28) | negative (PA better) |
| C2 | PA minus O2 | Walpole (series 27) | positive (PA worse) |
| C3 | PN minus O2 | Bicker Fen (series 28) | negative (PN better) |
| C4 | PN minus O2 | Walpole (series 27) | positive (PN worse) |

At Bicker Fen the sealed sign of C1 (negative) is the opposite of its development sign
(positive). At Walpole the sealed sign of C4 (positive) is the opposite of its development sign
(negative).

## Scoring notes

**Arm R is a 3-seed reference row.** Experiment 760 stored 10 seeds of arm R per fold. The scorer
reads its seeds 0 to 2, so that the reference row averages as many seeds as the counted arms. Arm R
is a reference row and is in no counted contrast. Its block row counts equal the counted arms',
although experiment 760's D1 file lacks about 0.33% of the rows with valid times 2025-07-01 to
2025-07-15.

**The 9.0 GPU-process-hour stop line is enforced by `gpu.sh`, not by the stop rules of the
verdict.** The launcher refuses to start a phase once the log shows 9.0 hours and kills a running
phase at the line. The verdict's stop rules (`STOP_RULES`) are the hidden-power gate, the
origin-time test, and the climatology stop. The climatology (`CLIM`) is scored as a pseudo-arm by
the same scorer.

**The sealed block needs a line `development_verdict: <value>` in this page.** The sealed scorer
accepts a marker only if this page at the marked commit holds that line with a value equal to the
verdict in `scores/verdict.json`. The page therefore gets that line in the commit that records the
development verdict, and the sealed scorer runs after it.
