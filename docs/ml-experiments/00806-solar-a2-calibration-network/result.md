---
id: "00806"
slug: solar-a2-calibration-network
title: >-
  Can a small neural network, fed the forecast ranges of the solar network trained on CAMS and ERA5
  (arm A2), the ENS ensemble spread of the weather, and the forecast lead, output calibrated ranges
  whose CRPS is no worse than the ENS-trained network's (arm E0), while keeping A2's smaller autumn
  bias?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
status: finished
kind: other
date: 2026-12-14
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (quantile tables per refit, per
  calibrator candidate and seed), calibrator state files, and per-epoch loss histories in the data
  folder only. (2) Several designs would test the hypothesis (two deciding calibrators, C-med and
  C-all, and four ablations: without the month inputs for each, without the ENS spread inputs, and
  trained only on mature refits); all are fixed here before any score. (3) Spans code from
  experiments 666, 742, 745, 788, 791, 792,
  795, and 796, imported without edits. (4) Touches no serving path, no degradation rule, and no
  production package. (5) Changes no contract. About 0.9 GPU-process-hours (100 extra refits of
  A2) and about 5.5 CPU-process-hours (the calibrators, 330 fits). Reviews: a fresh Opus review of
  this plan,
  the manager's review markers for the new fit code (`code_review`, `smoke_review`,
  `fixed_code_review`), a fresh Opus review of the write-up, and a Sonnet prose review.
hypothesis: >-
  A small neural network (the calibrator, about 2,000 parameters) that reads the 11 quantiles of A2,
  the ENS ensemble spread of irradiance, temperature, wind, and the physics-lite power estimate, the
  lead, the sun elevation, and the month
  gives ranges whose daylight CRPS over the 14 origin months of block Y is no more than 0.10 points
  of capacity above E0's, with 85% to 95% of observations inside its 5th to 95th percentile band and
  at most 2.5% above its 99th percentile, while keeping A2's smaller autumn bias. The mechanism is
  that A2's ranges are too narrow because A2 trains on weather without forecast error, and the
  ENS spread and the lead tell the calibrator how uncertain the weather is on each day. Candidate
  C-med rescales A2's offsets from the median and leaves A2's median alone. Candidate C-all also
  shifts the median.
prediction: >-
  Written before any score. H_x is CRPS(x) minus CRPS(E0), in points of capacity, positive when x is
  worse. C-med: H over Y -0.02 (-0.20 to +0.15); H over D -0.05 (-0.35 to +0.30); inside90 over Y
  89% to 93%; share above q99 about 1.5%; C-med minus A2S over Y -0.05 (-0.15 to +0.05); bias B
  equals A2's to 1e-9; verdict `supported` or `partly supported`. C-all: H over Y -0.05 (-0.25 to
  +0.15); B over D 2.5 (1.7 to 4.0), so the median shift gives back part of A2's bias gain;
  inside90 89% to 93%. The month ablations differ from their candidates by under 0.05 points of CRPS
  over Y; C-med-nospread is 0.03 (-0.02 to +0.08) worse than C-med over Y, so the spread inputs help
  a little; C-med-late differs from C-med by under 0.05 over Y. The step check passes for both
  candidates, and fails for A2S at
  the 24-hour lead-band edges.
decision_rule: >-
  Written before any score. Rows, truth, and blocks are experiment 795's. Y: the 14 origin months
  2025-09 to 2026-10. Y10: the 10 months of Y outside D. D: origin months 2025-09, 2025-10, 2026-09,
  2026-10. K: runs 2026-11-01 to 2026-11-27, scored once, after the Y and D facts are committed.
  Candidates x in {C-med, C-all}. Deciding contrasts: H_x over Y (97.5% interval, Bonferroni across
  the two candidates, inflated by the square root of 4/3, 20,000 resamples of the four origin blocks
  of each month, one set of draws for every arm, RNG seed 806) against the margin +0.10 points of
  CRPS (kept from experiment 796: 1.4% of E0's 7.09 over Y, under a fifth of A2's harm of 0.56);
  and the bias gain B(E0) minus B(x) over D (97.5% interval) against the bar 1.0 point of capacity
  (experiment 795's bar). The mapping from results to a verdict is in "Verdict mapping" below, and
  the experiment's verdict is the better of the two candidates'. The 95% intervals of H_x over Y10,
  D, and K, of CRPS(x) minus CRPS(A2S) over Y, and of B over K are descriptive.
benchmark: >-
  Arm E0 (trained and fed on ENS), arm A2 (trained on CAMS and ERA5, fed ENS), and arm A2S (A2 with
  the trailing 28-day spread scaling of experiment 796, rebuilt by experiment 796's code). E0 and A2
  are experiment 795's stored quantile tables, seeds 310 to 319. Descriptive: arm E0B (E0 with a
  trailing 28-day bias correction) and the ablations C-med-nm and C-all-nm (without the two month
  inputs), C-med-nospread (without the four ENS spread inputs), and C-med-late (trained only on rows
  from refits with at least 10 months of history).
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight continuous ranked probability score (CRPS, twice the mean pinball loss over 11 quantile
  levels) in points of stored effective capacity; with the bias statistic B (the mean over months of
  the absolute monthly mean error of the median, in points of capacity), the mean absolute error
  (MAE) of the median, the q01, q05, q95, and q99 pinball losses, the share of observations above
  q99, inside90 (the share between the 5th and 95th percentiles), and the step statistics of the
  ranges between adjacent half-hours.
verdict: not supported
best_arm: >-
  C-med (A2's median with ranges rescaled by a calibrator network of 2,026 parameters, five seeds
  averaged): CRPS 7.10 points of capacity over the 14 origin months, against 7.09 for E0 and 7.65
  for A2.
headline: >-
  A calibrator network of about 2,000 parameters that rescales A2's forecast ranges brings A2's CRPS
  to 7.10, within 0.013 points of capacity of E0's 7.09 (97.5% interval -0.070 to +0.097), and keeps
  A2's smaller autumn bias (a gain over E0 of 3.77 points over the four autumn months and 2.63 in
  November 2026). The verdict is `not supported` because the 5% to 95% band holds 95.3% of the
  observations over the 14 months, 0.3 percentage points above the pre-registered window of 85% to
  95%. The interval for C-med's CRPS minus A2S's (A2S is experiment 796's recalibration) includes
  zero (-0.033, -0.125 to +0.053).
lessons: >-
  A second neural network on A2's quantiles removes A2's CRPS harm (A2 minus E0 is +0.56, C-med
  minus E0 is +0.013), but its 5% to 95% band holds about 5 percentage points more observations
  than the nominal 90% (95.3% over 14 months, 98% to 99% in the first autumn), where the trailing
  28-day scaling of experiment 796 (A2S) reaches the same CRPS with 93.4% of observations inside the
  band. The ENS spread
  inputs lower the CRPS by 0.026 (95% interval -0.048 to -0.007), the month inputs change nothing
  visible, and training only on refits with at least 10 months of history is 0.038 worse. A2S steps
  at the 24-hour lead edges (1.67 times A2's step statistic, limit 1.5), and the calibrators do
  not. The learning curve by fold is noisy: C-med's CRPS minus E0's correlates -0.62 with the number
  of training rows, but the first two autumns differ in sign (+0.29 and +0.50 in September and
  October of the first year, -0.31 and -0.40 in the second), so more history may help.
take_home_message: >-
  A small neural network can repair the forecast ranges of the solar forecast that learns from
  satellite and reanalysis weather: the repaired forecast scores as well as the forecast that
  learns from ensemble weather forecasts (within 0.013 points of capacity), and it keeps the smaller
  autumn bias. The repaired ranges are wider than they need to be, however, with 95.3% of
  observations inside a band that should hold 90%. The verdict is not supported because 95.3% is
  0.3 percentage points above the pre-registered window of 85% to 95%. A simple rescaling from the
  last 28 days of errors (experiment 796) scores within 0.03 points of capacity, with 93.4% of
  observations inside the band.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Train a calibrator on A2 with weights that favour recent refits, or only on refits made after
    the first months of ENS history, clean the daylight zero readings, or recalibrate on a trailing
    window, because the coverage gap came from the shift between the training months and the scored
    months, not from the loss (coverage table and the audit triage under Checks).
  - >-
    Compare any new recalibration of A2 against A2S (experiment 796's trailing 28-day rescaling)
    first, because the interval for C-med's CRPS minus A2S's includes zero (-0.033, -0.125 to
    +0.053).
  - >-
    Keep the ENS spread inputs and drop the month inputs of a calibrator on A2, because the spread
    inputs lower CRPS by 0.026 and dropping the month inputs lowers it by 0.017 to 0.048, within
    the intervals (ablation contrasts).
  - >-
    Do not restrict a calibrator's training rows to refits of A2 that had at least 10 months of
    history, because that gave a CRPS 0.038 points of capacity worse over 14 months (C-med-late
    contrast).
  - >-
    Read the coverage by month, not only over the block, before judging a calibrator, because the
    block figure hid 98% to 99% coverage in the first autumn (coverage-by-month table).
---

We asked whether a small neural network can repair the forecast ranges of a solar forecast after the
fact. The forecast is arm A2 of [experiment
795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md): a neural network
that trains on estimates of past weather (CAMS, the Copernicus Atmosphere Monitoring Service's
satellite-derived irradiance, and ERA5, the reanalysis that rebuilds past weather on a grid from
observations) and is fed the European Centre for Medium-Range Weather Forecasts' 51-member ensemble
forecast (ENS) when it forecasts. A2's median is closer to the observed power in September and
October than the median of arm E0, the same neural network trained on ENS (mean error 1.69 against
5.46 points of capacity, the percentage of a farm's capacity), but A2's ranges are too narrow. We
trained a calibrator, a neural network of about 2,000 parameters, that reads A2's 11 quantiles, the
spread of the ENS members, the lead, the sun's elevation, and the month, and outputs new quantiles.
We trained one calibrator per month on forecasts that A2 had made earlier, and scored each on the
next month's 00 UTC forecast runs. Success required a CRPS (the continuous ranked probability score,
a score for the whole forecast range; smaller is better) no more than 0.10 points of capacity above
E0's, the share of observations inside the 5% to 95% band within 85% to 95%, and the smaller autumn
bias kept. We tested two candidates: C-med, which leaves A2's median unchanged, and C-all, which can
also shift the median.

**The verdict is `not supported`: C-med's 5% to 95% band holds 95.3% of the observations over the 14
origin months (September 2025 to October 2026), and the pre-registered window was 85% to 95%.**
C-med's CRPS is within 0.013 points of E0's 7.09, and C-med keeps A2's smaller autumn bias. C-med
reaches E0's CRPS with coverage above nominal. C-med's mean 5% to 95% band over the 14 months is
56.1 points of capacity wide, against 50.3 for E0 and 52.8 for A2S. C-all's CRPS is 0.088 above E0's
(7.18) with a band that holds 95.2%. In November 2026, the final month, the band holds 92.2% (C-med)
and 92.5% (C-all) of the observations, inside the 85% to 95% window.

**Experiments 795 and 796 had already scored every block for A2 and E0, and A2S had been scored on
every block too, so the blocks are new only for the calibrator arms.** The idea of a calibrator on
A2 comes from those scores. The settings, the margin, and the verdict mapping were fixed in the plan
before any calibrator number existed. Nothing changed after the first score.

## Verdict

**The verdict is `not supported`: C-med misses the coverage window by 0.3 percentage points, and
C-all misses it by 0.2.** The score is the daylight CRPS in points of stored effective capacity (the
percentage of each farm's stored capacity). Scored rows are the daylight half-hours (sun at least 5
degrees up) of the six metered solar farms. They come from 00 UTC runs at leads of 12 to 347.5
hours. The arms are:

- **E0:** trained and fed on ENS (experiment 795's control).
- **A2:** trained on CAMS and ERA5, fed ENS (experiment 795's reference).
- **A2S:** A2 with its quantiles' offsets from A2's median multiplied by factors learned from A2's
  own last 28 days of errors ([experiment 796](../00796-solar-a2-band-recalibration/result.md)).
- **E0B:** E0 multiplied by its trailing 28-day bias ratio (the production-ready reference of
  experiment 795 that needs no new data).
- **C-med:** the calibrator, which rescales the offsets of A2's quantiles from A2's median and
  leaves A2's median unchanged. Five seeds, averaged.
- **C-all:** the calibrator, which also shifts the whole band, so A2's median moves. Five seeds,
  averaged.

The blocks are Y (14 origin months, 2025-09 to 2026-10, the deciding block), Y10 (the 10 months of Y
outside D), D (the four autumn months: September and October of 2025 and 2026), and K (November
2026). Cells show the CRPS with its 95% interval; smaller is better.

| Arm | Y (14 months) | Y10 (other 10 months) | D (4 autumn months) | K (Nov 2026) |
|---|---|---|---|---|
| E0 | 7.09 (6.88 to 7.29) | 6.76 (6.50 to 7.01) | 7.91 (7.57 to 8.27) | 6.65 (4.80 to 7.92) |
| E0B | 7.37 (7.13 to 7.62) | 7.14 (6.82 to 7.46) | 7.95 (7.65 to 8.27) | 6.71 (5.78 to 7.39) |
| A2 | 7.65 (7.39 to 7.92) | 7.29 (6.95 to 7.64) | 8.54 (8.21 to 8.92) | 7.59 (5.53 to 9.10) |
| A2S | 7.13 (6.93 to 7.34) | 6.83 (6.56 to 7.09) | 7.89 (7.65 to 8.19) | 6.73 (5.24 to 7.84) |
| C-med | 7.10 (6.91 to 7.28) | 6.77 (6.53 to 7.01) | 7.93 (7.67 to 8.20) | 6.59 (5.09 to 7.66) |
| C-all | 7.18 (6.98 to 7.37) | 6.85 (6.60 to 7.09) | 7.99 (7.73 to 8.28) | 6.61 (5.05 to 7.71) |

**Both point estimates are inside the +0.10 margin, and the interval for C-med's CRPS minus A2S's
includes zero.** H is the CRPS of the candidate minus the CRPS of E0, so a positive value means the
candidate is worse, and the margin is +0.10. Over Y (97.5% intervals, inflated by the square root of
4/3): C-med +0.013 (-0.070 to +0.097), C-all +0.088 (-0.003 to +0.177). Supporting readings (95%):
C-med over Y10 +0.010 (-0.069 to +0.087), over D +0.020 (-0.136 to +0.188), over K -0.055 (-0.254 to
+0.294); C-all over Y10 +0.089 (-0.012 to +0.183), over D +0.086 (-0.036 to +0.216), over K -0.035
(-0.209 to +0.254). Against A2S over Y (97.5%): C-med -0.033 (-0.125 to +0.053), C-all +0.043
(-0.081 to +0.160). Against E0B over Y (95%): C-med -0.274 (-0.461 to -0.102), C-all -0.198 (-0.403
to -0.014). Against A2 over Y (95%): C-med -0.548 (-0.677 to -0.424), C-all -0.472 (-0.629 to
-0.325).

**Coverage of the 5% to 95% band: the calibrators' bands hold about 5 percentage points more of the
observations than the nominal 90%.** "Inside90" is the percentage of scored half-hours where
observed power lies between the 5th and the 95th percentile of the forecast. The ideal is 90; a
smaller figure means the band is too narrow, and a larger figure means it is too wide. "Above q99"
is the percentage of observations above the 99th percentile; the ideal is 1. Each month's share is
taken first, and the block value is the equal-weight mean over the block's months.

| Arm | Inside90 Y | Inside90 D | Inside90 K | Above q99 Y | Above q99 D | Above q99 K |
|---|---|---|---|---|---|---|
| E0 | 88.9 | 88.2 | 86.1 | 1.31 | 1.55 | 4.81 |
| E0B | 87.4 | 91.1 | 98.4 | 4.21 | 1.75 | 0.00 |
| A2 | 71.6 | 69.0 | 69.8 | 5.85 | 5.85 | 15.55 |
| A2S | 93.4 | 93.6 | 91.1 | 0.76 | 0.82 | 1.05 |
| C-med | 95.3 | 96.5 | 92.2 | 0.62 | 0.44 | 2.01 |
| C-all | 95.2 | 96.7 | 92.5 | 0.57 | 0.35 | 1.77 |

**The pre-registered coverage window is 85% to 95% over Y, and C-med misses it by 0.3 percentage
points.** C-med holds 95.3% over Y and C-all 95.2%, against 88.9% for E0, 93.4% for A2S, and 71.6%
for A2. For both calibrators, the point estimates of H over Y and over D are under the margin, the
share above q99 is 0.62% (C-med) and 0.57% (C-all) against the 2.5% limit, and the step check
passes. The coverage condition fails for both. The miss is small against its noise: the 95% interval
of C-med's coverage over Y is 94.8% to 95.8%. The pre-registered rule reads the point estimate.
Clamping the quantiles at the stored capacity instead of at `new_mw` (the capacity A2's tables are
scaled by, see "Data bugs") would lower the coverage of every arm by 0.9 to 1.1 points (C-med
94.16%, inside the window). Both candidates fall to the catch-all row g of the [verdict
mapping](#verdict-mapping), which reads `not supported`. C-all would also miss `supported` on its
interval alone, because the upper bound of its H over Y is +0.177, above the margin. Over K the
bands hold 92.2% (C-med) and 92.5% (C-all) of the observations, inside the window, so a reader can
judge how much the miss over Y matters.

**The calibrators' bands are widest in the first autumn, and C-med's coverage is close to 90% in
spring.** Year 1 is September 2025 to August 2026, and year 2 begins in September 2026. The
calibrators of the first autumn trained on 11 to 13 months of A2 forecasts, which came from refits
that had themselves trained on only 6 to 16 months of history. C-med's coverage is 98% to 99% in
September to December of year 1, 91% to 92% in March to May, and 93% to 96% in summer. In year 2 the
coverage in the same months is 96% (September), 92% (October), and 92% (November). The table gives
each arm's coverage by origin month, except E0B, for the 14 months of Y and then November 2026.

| Origin month | Scored half-hours | E0 | A2 | A2S | C-med | C-all |
|---|---|---|---|---|---|---|
| Sep Y1 | 49,037 | 86.3 | 61.2 | 92.0 | 98.2 | 98.8 |
| Oct Y1 | 43,648 | 88.2 | 75.6 | 94.4 | 99.2 | 99.1 |
| Nov Y1 | 33,410 | 86.1 | 71.2 | 91.6 | 98.9 | 98.7 |
| Dec Y1 | 31,045 | 81.0 | 69.1 | 96.1 | 98.1 | 98.1 |
| Jan Y1 | 35,883 | 82.5 | 75.3 | 94.0 | 95.2 | 96.1 |
| Feb Y1 | 42,136 | 90.5 | 77.4 | 96.3 | 97.1 | 96.4 |
| Mar Y1 | 54,626 | 88.8 | 70.6 | 94.2 | 91.9 | 91.0 |
| Apr Y1 | 61,781 | 90.1 | 68.3 | 89.7 | 91.7 | 91.3 |
| May Y1 | 71,923 | 92.1 | 78.2 | 94.9 | 91.4 | 91.9 |
| Jun Y1 | 38,814 | 94.3 | 76.1 | 92.3 | 92.9 | 92.7 |
| Jul Y1 | 64,817 | 93.2 | 69.7 | 90.7 | 95.1 | 93.2 |
| Aug Y1 | 64,161 | 93.3 | 70.3 | 93.6 | 95.6 | 96.4 |
| Sep Y2 | 51,502 | 91.0 | 68.4 | 94.3 | 96.3 | 96.2 |
| Oct Y2 | 37,543 | 87.4 | 70.7 | 93.6 | 92.4 | 92.7 |
| Nov Y2 | 26,173 | 86.1 | 69.8 | 91.1 | 92.2 | 92.5 |

The next table groups the months by meteorological season. Autumn is September to November, so its
six months are September to November of year 1 and of year 2 (November of year 2 is K). Each month
has equal weight within a season.

| Season | E0 | A2 | A2S | C-med | C-all |
|---|---|---|---|---|---|
| Autumn (6 months) | 87.5 | 69.5 | 92.8 | 96.2 | 96.3 |
| Winter (3 months) | 84.7 | 73.9 | 95.4 | 96.8 | 96.9 |
| Spring (3 months) | 90.3 | 72.4 | 92.9 | 91.7 | 91.4 |
| Summer (3 months) | 93.6 | 72.0 | 92.2 | 94.5 | 94.1 |

**The autumn bias gain survives for C-med and shrinks for C-all.** B is the bias statistic: the mean
over the months of the absolute monthly mean error of the median, in points of capacity (smaller is
better). Over D, B is 5.46 for E0, 1.69 for A2 (and for A2S and C-med, which keep A2's median), and
3.51 for C-all. The bias gain, B(E0) minus B(x), over D (97.5% interval) is +3.77 (+0.89 to +5.09)
points for C-med and +1.95 (+0.50 to +2.79) for C-all. Over K (95%): C-med +2.63 (+0.74 to +4.53)
and C-all +0.73 (-0.79 to +2.26). C-all shifts the median, so it keeps only part of A2's bias gain,
as the plan predicted.

The signed error is the median minus the observed power, so a negative value means the forecast is
too low. Over D, E0's signed mean error is -5.46 points (a forecast too low in every
autumn month), A2's is +0.40 (months of both signs, which is why B is larger than the signed mean),
and C-all's is -3.51. Over Y the signed means are -1.68 (E0), +0.27 (A2, A2S, C-med), and -1.02
(C-all).

| Arm | B Y | B D | B K | MAE Y | MAE D | MAE K |
|---|---|---|---|---|---|---|
| E0 | 3.44 | 5.46 | 8.63 | 13.69 | 15.27 | 12.63 |
| E0B | 2.60 | 3.44 | 1.65 | 13.86 | 15.12 | 12.59 |
| A2 | 2.11 | 1.69 | 6.01 | 13.37 | 14.96 | 12.51 |
| A2S | 2.11 | 1.69 | 6.01 | 13.37 | 14.96 | 12.51 |
| C-med | 2.11 | 1.69 | 6.01 | 13.37 | 14.96 | 12.51 |
| C-all | 3.78 | 3.51 | 7.90 | 13.54 | 15.07 | 12.70 |

B and the mean absolute error (MAE) of the median are in points of capacity; smaller is better. A2S
and C-med have A2's median, so their B and MAE equal A2's to 1e-9.

**Against A2S, the existing recalibration, the calibrators show no CRPS gain, and their bands do not
step at the 24-hour lead edges.** The CRPS gap between C-med and A2S over Y is -0.033 (-0.125 to
+0.053), and the interval includes zero. A2S's bands hold 93.4% of the observations over Y, closer
to 90% than C-med's 95.3%. A2S's band widths step at the 24-hour edges of its lead bands: its step
ratio at the edges is 1.67 times A2's, and the pre-registered limit is 1.5. The ratio for C-med is
0.82. C-med's 99th-percentile width change between adjacent half-hours is 1.07 times A2's, against
0.99 for A2S, so C-med is slightly rougher on that measure. A2S needs the last 28 days of observed
power at each run, and the calibrators need none. A calibrator needs A2's forecasts from earlier
refits to train on, which took 100 extra A2 refits in this experiment.

| Arm | Tails over Y: q01 | q05 | q95 | q99 | Below q05 (%) |
|---|---|---|---|---|---|
| E0 | 0.32 | 1.44 | 1.43 | 0.33 | 4.94 |
| E0B | 0.32 | 1.44 | 1.79 | 0.60 | 5.01 |
| A2 | 0.34 | 1.84 | 2.01 | 0.58 | 12.57 |
| A2S | 0.32 | 1.48 | 1.59 | 0.40 | 2.22 |
| C-med | 0.32 | 1.46 | 1.54 | 0.37 | 1.99 |
| C-all | 0.32 | 1.47 | 1.56 | 0.37 | 2.05 |

The columns q01 to q99 are the pinball loss at that quantile level, in points of capacity (smaller
is better). "Below q05" is the percentage of observations below the 5th percentile; the ideal is 5.

**The ENS spread inputs lower the CRPS slightly, and the month inputs do not help.** The cells show
the CRPS (points of capacity) and inside90 (the percentage inside the band); compare them with C-med
and C-all above.

| Arm | CRPS Y | CRPS D | CRPS K | Inside90 Y | Inside90 K |
|---|---|---|---|---|---|
| C-med-nm (no month inputs) | 7.09 | 7.91 | 6.58 | 95.3 | 89.1 |
| C-all-nm (no month inputs) | 7.13 | 7.94 | 6.58 | 95.5 | 89.0 |
| C-med-nospread (no ENS spread inputs) | 7.13 | 7.96 | 6.57 | 95.2 | 90.2 |
| C-med-late (mature refits only) | 7.14 | 7.91 | 6.65 | 93.1 | 86.7 |

- **Dropping the month inputs does not raise the CRPS.** C-med-nm (the same arm without the two
  month inputs, three seeds) minus C-med over Y is -0.017 (-0.056 to +0.025), and C-all-nm minus
  C-all is -0.048 (-0.111 to +0.019). Both gaps are under the pre-registered cap of 0.10, so the
  month cap does not apply.
- **The ENS spread inputs help a little.** C-med (three seeds) minus C-med-nospread over Y is -0.026
  (-0.048 to -0.007) (95%), so the four spread inputs lower the CRPS by 0.026 points of capacity.
- **Training only on mature refits is worse.** C-med-late minus C-med (three seeds) over Y is +0.038
  (+0.009 to +0.067): dropping the training rows of the four earliest refits (2024-10 to 2025-01)
  raises the CRPS by 0.038 points.

**All five seeds put both calibrators slightly worse than E0.** H over Y of single seeds runs from
+0.027 to +0.045 for C-med (the average of the five tables is +0.013) and from +0.094 to +0.142 for
C-all (average +0.088), so averaging the seeds lowers the CRPS by about 0.02 to 0.03 points.

## Figures

Every figure shows at most four lines per panel. The loss and example figures draw one fit and one
run, chosen as the captions say.

![Reliability of E0, A2, and each calibrator over the 14 origin months](reliability.svg)

**Reliability: A2's quantiles sit far from the dashed line, and the calibrators' sit close to it, a
little low in the lower quantiles and a little high in the upper ones.** The vertical axis is the
share of observations below the quantile, so a line above the dashed line means that the quantile is
set too high.

![Each candidate's CRPS minus E0's by block of origin months, with intervals and the margin](contrasts.svg)

**Contrasts: both calibrators sit inside the margin of +0.10 as point estimates, and the
calibrators' intervals are wide (about 0.17 points of capacity over Y).** The dot is the estimate,
the bar the interval, and the dashed line the margin.

![Training and validation loss of one calibrator fit per candidate](loss-curves.svg)

**Loss: the validation loss (dashed) stops falling after epoch 3 or 4, and the stored neural network
is the one with the lowest validation loss.** The figure shows one fold (the calibrator for origin
month March 2026) and one seed (the first). Solid lines show the training loss, and dashed lines the
validation loss. The validation set is the last 61 days of the fold's training pool.

![Step check of the band width between adjacent half-hours](step-check.svg)

**Step check: the band widths of the two deciding calibrators change at most 1.09 times as fast as
A2's, and A2S steps at the 24-hour lead edges.**

![Example forecasts of A2, C-med, and C-all against observed power at one farm](example-forecasts.svg)

**Example forecasts: two 7-day panels for each candidate from one run, and A2's median overlaps
C-med's.** The farm carries a letter from P to U drawn at random, never one of the site labels A to
F that the repository uses elsewhere. The run starts in autumn 2025. At this farm the observed
power is near zero on days 4 to 7 while all the medians forecast 30% to 50% of capacity.

## Checks

- **Known answers: passed.** The code reproduces experiment 795's E0 and A2 figures over D and Y (B,
  MAE, and CRPS) and experiment 796's A2S figures (B, MAE, and CRPS over D and Y) to 0.001, and
  E0B's: 24 of 24 values match (A2S's CRPS is 7.8942 over D and 7.1332 over Y). The read of
  experiment 796's A2S tables bypassed its `load_arm`, which refuses the stored files because of a
  stale code stamp; the manager approved reading the Parquet files directly, and the known-answer
  match gates the verdict.
- **Median control: passed.** The largest gap between the median of C-med, C-med-nm, C-med-nospread,
  C-med-late, or C-med (three seeds) and A2's median is 1.8e-15 megawatts.
- **Synthetic checks: passed.** A calibrator trained on synthetic bands whose width grows with the
  spread input recovers the true factor to 1.2% (the lower third of the spread input) and 1.9% (the
  upper third) against the pre-registered tolerance of 10%. A calibrator trained on bands that are
  already right returns factors within 1.3% of 1, against 5%.
- **No look-ahead: passed.** The brute-force check built every fold's training rows with explicit
  filters (1,290,041 rows over 15 folds) and found no row with a run or a valid time after the
  fold's refit minus one day, and the stopping window is the last 61 days of every pool. The ENS
  spreads come from the row's own run.
- **Folder check: passed.** The contents of every file of experiments 795 and 796 were hashed before
  the first phase, before each scoring phase, and after the last, and did not change.
- **Step check: passed for both calibrators.** The table gives, for each arm, the 99th percentile of
  the relative width change between adjacent half-hours and the mean change at 24-hour lead edges,
  each as a ratio to A2's (pre-registered limit 1.5). A2S fails at the edges.

| Arm | 99th percentile of the width change, ratio to A2 | Change at the 24-hour edges, ratio to A2 | Check |
|---|---|---|---|
| A2 | 1.00 | 1.00 | pass |
| A2S | 0.99 | 1.67 | fail |
| E0 | 1.02 | 0.80 | pass |
| C-med | 1.07 | 0.82 | pass |
| C-all | 1.09 | 0.87 | pass |
| C-med-nm | 1.10 | 0.88 | pass |
| C-all-nm | 1.10 | 0.89 | pass |
| C-med-nospread | 1.07 | 0.91 | pass |
| C-med-late | 1.05 | 0.79 | pass |

- **Median minus mean, per farm: the median is above the mean at every farm.** The median of A2 (and
  so of C-med) is 0.29 to 0.71 points of capacity above the mean of the forecast distribution at the
  six farms, shown without farm names. C-all's gap is the same to two decimals.
- **Error of the median beside every CRPS contrast: against E0 the directions differ.** The MAE of
  the median is in the bias table above. Against E0 over Y, C-med is 0.013 worse on CRPS and 0.31
  better on MAE (13.37 against 13.69), C-all is 0.088 worse on CRPS and 0.15 better on MAE (13.54),
  and A2S is 0.04 worse on CRPS and 0.31 better on MAE.
- **Leave one farm out: removing the one farm that most lowers coverage turns C-med's verdict to
  `supported`.** H over Y with each farm removed (without refitting) runs from -0.011 to +0.054 for
  C-med and from +0.064 to +0.130 for C-all, so C-all's maximum is above the +0.10 margin. The sign
  of C-all's H never changes. C-med's H changes sign for the one farm that, removed, gives -0.011.
  The audit recomputed coverage too: C-med's coverage over Y runs from 94.91% to 95.66% across the
  six leave-one-out sets. With the farm that most lowers it removed, C-med's coverage is 94.91%, its
  H over Y is +0.004 (97.5% interval -0.081 to +0.092), and the row-d conditions the audit checked
  hold, so row d of the verdict mapping, the `supported` row, would apply (the step check was not
  re-run). The verdict is therefore close to the threshold: C-med's coverage over Y is 95.28%
  against a limit of 95.0%. The pre-registered rule reads the point estimate of coverage over all
  six farms, so `not supported` stands.
- **Calibrator fits.** Each deciding candidate has 75 fits (15 folds times 5 seeds). The mean best
  epoch is 3.0 (C-med) and 2.5 (C-all) of at most 30 epochs allowed, because training stops early on
  the validation set. On average 1.95% (C-med) and 1.52% (C-all) of rows have quantiles that cross
  before the sort. One C-med-nospread fit is degenerate: 91.9% of its rows cross, against a mean of
  5.3% for that arm. The degenerate fit affects only the descriptive C-med-nospread ablation. The
  training rows per fold run from 441,407 (September 2025) to 1,159,409 (November 2026). The mean
  factor that C-med multiplies A2's offsets by is 2.08, and C-all's is 2.04.
- **Audit triggers: four fired, and the audit has run.** The audit found no fault in the code. An
  Opus agent that did not write the experiment re-derived every number on the page from the raw
  stored tables with its own code, reproduced the stored calibrators' quantiles exactly, and found
  no look-ahead. The report is the private file
  `data/ml-experiments/briefs/audit_806_2026-12-14.md`.
    - **Trigger 3 (CRPS and median error point in different directions)** fired for C-med and C-all
      against E0 over Y. The opposite directions are expected: C-med's median is better than E0's
      (median pinball 6.687 against 6.844), and C-med's tails are worse (q95 pinball 1.538 against
      1.426).
    - **Trigger 2 (a result contradicts its own prediction)** fired for coverage: the plan predicted
      89% to 93% inside the band over Y, and the calibrators hold 95.3% and 95.2%. The audit traced
      the gap to two causes. First, the calibrators train on months in which A2's band held 48% to
      65% of observations, against 61% to 78% in the scored months, and C-med-late, trained without
      the earliest refits, holds 93.1% over Y. Second, the zero readings described under "Data bugs"
      teach the neural network to put the calibrator's 5% quantile at zero (C-med's q05 is exactly
      zero on 57% of the rows of Y). Coverage on the calibrators' own training rows is 91% to 94%.
    - **Trigger 4 (leaving one farm out flips a sign)** fired for C-med, whose H over Y is -0.011
      with one farm removed. The audit judged the value -0.011 to be noise. The audit also found the
      verdict change described under "Leave one farm out".
    - **Trigger 5 (a nested arm with less input beats its parent)** fired for the month inputs:
      C-med-nm has CRPS 7.087 against C-med's 7.104 (three seeds), and C-all-nm 7.133 against
      C-all's 7.180. The differences are inside the intervals. The audit reads the result as mild
      seasonal overfitting, because the month inputs let the calibrator carry the over-widening of a
      season in the early refits (in which A2's band held 48% to 65% of observations) into the same
      season later.
- **Audit findings.** F1 (the verdict is close to the coverage threshold) is under "Leave one farm
  out" and in the Verdict section. F2 (zero readings in daylight) is under "Data bugs". F3 (the
  coverage gap comes from the training months, not from the loss) is in the advice and in "What the
  next experiment should answer". F4 (the `new_mw` clamp) is in the Verdict section. F5 (band
  widths) is in the opening and under "Band width". F6 (the degenerate C-med-nospread fit) is under
  "Calibrator fits".

## Data bugs found and how they were corrected

- **Cloud-cover spread is NaN before 2025-11-21.** Found by the plan review, by reading experiment
  792's tables: `tcc_sd` is missing for every run before that date. The calibrator does not use the
  column, and the code asserts that no input holds a null or a NaN in any training or scored row.
- **The capacity that A2's tables are scaled by (`new_mw`) is 2% to 12% above the stored effective
  capacity at every farm, on 96.9% of rows.** Found by the plan review. A2's median exceeds the
  stored capacity on 1,264 rows of seed 310. The calibrator, like experiments 795 and 796, uses
  `new_mw` for its inputs, loss, and clip, and scoring is in points of the stored capacity.
- **The stored A2 table holds every half-hour of every run, not only the scored rows.** Found when
  the median check failed on its first real run (A2's table for September 2025 has 61,032 rows and
  the scored rows number 49,037). The check compared row counts of the whole table, so the check
  itself was wrong; the corrected check restricts A2's table to the scored rows and compares in both
  directions.
- **Experiment 796's loader refuses its own stored A2S tables.** Experiment 796's code stamp hashes
  files that have since changed. We read the Parquet files directly, and the known-answer match
  against 796's committed numbers gates the verdict.
- **Unflagged readings of exactly zero power in daylight.** The audit found these readings. With the
  sun at least 5 degrees up, 3% to 11% of the scored rows in every month up to March 2026, and 0.04%
  to 0.9% from April 2026 on, read exactly zero. One farm holds 66% of the zero readings. 27% of
  them fall in 100 farm-days on which at least 80% of the daylight half-hours read zero, and these
  farm-days look like unflagged outages. The cleaning rule did not flag them, so they are in the
  scored rows and in the calibrators' training rows. Without them E0's share of observations below
  its 5th percentile falls from 4.94% to 1.51%, and E0's coverage rises from 88.9% to 92.1%. The
  example figure's run shows one such stretch of zero readings. We did not investigate the cause, or
  whether the drop in April 2026 happened at the farm or in the data pipeline. We did not remove the
  zero readings.

## Compute used

The 100 extra A2 refits took 0.53 GPU-process-hours (the plan projected 0.83; the stop line was
1.5), with a host peak of 3.0 GB and a GPU peak of 0.43 GB. The 330 calibrator fits and the row
builds took 0.96 CPU-process-hours (the plan projected about 5.5; the stop line was 7.0), with a
peak of 2.8 GB (2.6 GiB) resident per worker. The smoke run projected 10.4 CPU-process-hours from
72,000 rows and 2 epochs, and the projection was an upper bound dominated by fixed overhead, as the
manager judged.

## What a production version would need

The production requirements are listed under [What a production port would
need](#what-a-production-port-would-need) in the Method section.

## What was not done

- **A seven-farm or all-farm test.** The score covers the six metered solar farms of the earlier
  experiments.
- **Longer ENS history.** The ENS tables begin in 2024-04; ENS exists from 2020, and the
  learning-curve reading below does not show that more months would help.
- **The learning curve is noisy, and its trend points to more history helping.** C-med's CRPS minus
  E0's, by fold, runs from -0.40 to +0.50 over 441,407 to 1,092,839 training rows (the 14 folds of
  Y), and the correlation with the number of training rows is -0.62. The same months differ between
  years: September and October of year 1 are +0.29 and +0.50, and of year 2 are -0.31 and -0.40.
  The season is the same in both pairs, so the gap between C-med and E0 narrows with more history in
  these months. A2's own MAE by refit month shows no trend (8.7 to 17.5 points of capacity), and
  the 10 extra refits give MAE 8.6 to 19.9.

## What the next experiment should answer

**Open question: how does a calibrator reach E0's CRPS with coverage near 90%?** C-med's CRPS is
within 0.013 points of E0's with 95.3% of observations inside the 5% to 95% band, and A2S reaches
7.13 with 93.4%. The calibrators' coverage on their own training rows is already near nominal (91%
to 94%). The coverage above 90% on the scored months comes from the shift between the training
months, in which A2's band held 48% to 65% of observations, and the scored months (61% to 78%), and
from the zero readings described under "Data bugs". The options are weights that favour recent
refits, dropping the early refits (C-med-late reaches 93.1% over Y), cleaning the zero readings, and
recalibrating on a trailing window. Each option can be scored against A2S and C-med.

**Band width.** The mean width of the 5% to 95% band over Y, in points of capacity, is 50.3 for E0,
34.6 for A2, 52.8 for A2S, 56.1 for C-med, and 56.6 for C-all. Over D it is 53.9, 37.1, 58.0, 64.8,
and 65.7, and over K it is 39.0, 28.4, 44.3, 44.1, and 44.3.

## Method

This section is the plan as it was pre-registered, with each setting stated in the present tense;
where the run departed from it, the departure is under "Standing practices followed and departed
from".

### Verdict mapping

Written before any score, for each candidate x in {C-med, C-all}; the first row that matches
decides.

| Row | Condition | Verdict for x |
|---|---|---|
| a | A leakage check (the look-ahead and training-window check), the environment assertion, or the folder check fails (applies to the whole experiment) | `invalid` |
| b | A control fails (applies to the whole experiment): the A2, E0, and A2S known answers, the C-med median control, the two synthetic controls, or a refit of A2 does not finish | `inconclusive` |
| c | The lower bound of the 97.5% interval of H_x over Y is above +0.10, or the bias gain B(E0) minus B(x) over D has a 97.5% upper bound below 0 | `refuted` |
| d | The point estimates of H_x over Y and over D are below +0.10, the upper bound of the 97.5% interval of H_x over Y is below +0.10, inside90 over Y is 85% to 95%, the share above q99 over Y is at most 2.5%, the bias gain over D is at least 1.0 with a 97.5% lower bound above 0, and the step check passes | `supported` |
| e | The point estimates of H_x over Y and over D are below +0.10, both calibration conditions hold, the bias gain over D is at least 1.0 with a 97.5% lower bound above 0, and the step check passes, but the upper bound of the interval of H_x is not below +0.10 | `partly supported` |
| f | Row d or row e holds apart from the bias condition | `small gain` if the 97.5% interval of H_x over Y lies wholly below 0, else `not supported` |
| g | Anything else | `not supported` |

Rows a and b apply to the whole experiment and are read first. For each candidate, the order is: the
first matching row c to g, then the K demotion, then the month cap. The month cap applies when the
point estimate of H over Y of the candidate's month ablation (C-med-nm or C-all-nm) differs from the
candidate's by more than 0.10 in either direction, and it caps the verdict at `partly supported`.
The experiment's verdict is the best of the two candidates' capped verdicts in the order
`supported`, `partly supported`, `small gain`, `not supported`, `refuted`, `inconclusive`,
`invalid`. K demotes `supported` to `partly supported` when the lower bound of the 95% interval of
H_x over K is above +0.10, as in experiment 796; otherwise K does not change a verdict. Experiment
796 already scored K for A2, E0, and A2S, so K is fresh only for the calibrator arms. The write-up
also states, separately from the verdict, whether CRPS(x) minus CRPS(A2S) over Y has a 97.5%
interval wholly below 0 ("better than A2S") or wholly above 0 ("worse than A2S"). A candidate that
passes row d but is not better than A2S is a candidate for production only if it is smoother than
A2S, because A2S needs no second neural network.

### Bias and statistical power, stated before any score

- **C-med's bias gain is known before the fit.** C-med's median is A2's, so B(E0) minus B(C-med)
  over D equals experiment 795's 3.77 points (97.5% interval 0.93 to 5.09). For C-med the verdict
  therefore rests on the CRPS contrast, the two calibration conditions, and the step check.
- **C-all can give the bias gain back.** C-all passes the bias condition while it keeps at least 1.0
  of the 3.77 points. The write-up also reports B(C-all) minus B(A2) over D (95% interval), so a
  reader sees how much of A2's gain survives.
- **Power.** Experiment 796's interval of A2S against E0 over Y runs about 0.12 each side at 95%,
  and the 97.5% interval is wider, so `supported` needs a point estimate of H near -0.03 or lower.
  The C-med prediction of -0.02 makes `partly supported` the likely verdict. The interval half-width
  of each candidate is printed beside the verdict.

### Arms

- **E0:** trained and fed on ENS (experiment 795's control). **A2:** trained on CAMS and ERA5, fed
  ENS (experiment 795's reference). Both are the seed-averaged stored quantile tables, seeds 310
  to 319.
- **A2S:** A2 with its offsets from the median multiplied by a factor for the lower half and one for
  the upper half, from A2's errors over the trailing 28 days, for each of 14 lead-day bands. It is
  read from experiment 796's stored arms with its `load_arm`, or rebuilt in-process by its `build()`
  writing to this experiment's own folder; the script `e00796_arms.py` is never run, because it
  rewrites 796's `arms/` folder and stamp. The 7.13 over Y must be reproduced to 0.001. Experiment
  796's smoke mode is never switched on.
- **C-med:** the calibrator rescales A2's offsets from the median and leaves A2's median unchanged.
- **C-all:** the calibrator rescales the offsets and also shifts the whole band, so A2's median
  moves.
- **C-all-nm:** C-all without the two month inputs.
- **C-med-nospread:** C-med without the four ENS spread inputs (15 inputs, 1,898 parameters).
- **C-med-nm:** C-med without the two month inputs. The no-calendar-memorisation rule asks for this
  control, because the calibrator trains on about 14 seasons of days at most and could learn which
  months were narrow.
- **C-med-late:** C-med trained only on rows from refits with at least 10 months of history
  (descriptive; see "The training rows are the binding limit").
- **E0B:** E0 multiplied by its trailing 28-day bias ratio (descriptive, from experiment 795).

### The training rows are the binding limit

**The stored A2 forecasts hold too few out-of-fold rows for the early folds, so the plan refits A2
on ten earlier origin months.** A calibrator must learn from forecasts that the forecasting network
did not train on. Experiment 795 stored such forecasts for 16 monthly refits, 2025-08-01 to
2026-11-01 (a refit at the first of a month forecasts the runs of that month; 00 UTC runs only,
valid times 12 to 347.5 hours ahead). Block Y starts in 2025-09, so the first fold would see only
the month of 2025-08, about 70,000 daylight rows from about 31 run-days at 6 farms. ENS tables exist
from 2024-04-01 (experiment 792's tables, 341,844 rows per farm and 6 farms). The plan therefore
adds A2 refits for 2024-10-01 to 2025-07-01 (ten months, each with at least six months of training
history), seeds 310 to 319, and E0 is not refitted.

- **Which rows.** The training rows are filtered as experiment 795's scored rows are
  (`e00792_score.base_rows`): sun at least 5 degrees up, the half-hours that the `substation_zero`
  rule flags dropped, finite observed power. The calibrator's inputs, loss, and clip use `new_mw`,
  the capacity that A2's tables are scaled by (2% to 12% above the stored effective capacity at
  every farm; A2's median exceeds the stored capacity on 1,264 rows of seed 310 and its q99 on about
  59,000), as experiments 795 and 796 do. Scoring is in points of stored effective capacity, as in
  experiment 795. Clipping at the stored capacity instead would move A2's median.
- **Rows per fold.** The calibrator of fold month m trains on out-of-fold A2 rows with a run in an
  earlier month and a valid time before the fold's refit minus one day. The first fold (2025-09) has
  11 months of rows (2024-10 to 2025-08), about 0.7 million daylight rows from about 330 run-days at
  6 farms; the last fold (2026-11, block K) has 25 months, about 1.6 million rows. The actual counts
  per fold are printed by the code and published, after the rows are built.
- **The independent information is the run-days.** The rows of one run-day share one weather
  situation, so 330 run-days at 6 farms is the sample size that bounds a calibrator of about 2,000
  parameters. The plan keeps the calibrator small, stops it early on the last 61 days of its
  training window, and adds weight decay.
- **Cost of the extra refits.** One A2 fit took 30 s in experiment 795 (161 fits, mean 29.8 s), so
  100 fits take about 0.83 GPU-process-hours. The stop line is 1.5 GPU-process-hours, the warn
  line 1.0, and the calibrators use CPU only.
- **Weaker early networks.** A2 refitted in 2024-10 trains on 6 months, where the networks in
  experiment 795's tables train on 16 months (the 2025-08 refit) to 31 months (the 2026-11 refit),
  so the early rows come from a weaker network. Each of those refits also holds back 61 days as its
  stopping window, so the 2024-10 refit fits on April to July 2024 only, and the first autumn folds
  learn their autumn rows from these weaker, summer-trained networks. The write-up reports A2's MAE
  and spread by refit month. A descriptive sensitivity arm, C-med-late, trains C-med only on rows
  from refits with at least 10 months of history (2025-02 onwards), and a fold with fewer than 6
  months of such rows is not scored for C-med-late. A learning-curve reading (CRPS of a fold against
  the months of training rows it had) is descriptive.
- **Isolation of the extra refits.** Experiment 795's fit script writes to its own data folder, and
  experiment 796's `code_stamp` hashes every file in 795's `fits/A2`, so new files there would void
  796's stored arms. The refits run with `E00795_DATA_DIR` pointing at a folder of this experiment
  (`a2_refits`) that holds a read-only symlink to 795's `inputs/analysis_half_hours`, with
  `--families A2`. A check asserts that 795's `fits/A2` still holds exactly 480 files afterwards.
- **No overwriting of earlier experiments.** Every process except the refit worker asserts that
  `E00795_DATA_DIR` and `E00796_DATA_DIR` are unset (a refit worker sets only `E00795_DATA_DIR`). A
  check hashes the contents of every file in experiment 795's and 796's data folders before the
  first phase and after the last, and fails on any difference.
- **Earlier finding.** The audit of experiment 795 found that A2's share above q99 rises with the
  lead, which is why the lead is an input.
- **Longer ENS history.** The maintainer notes that ENS exists since 2020. Rows from before 2024-04
  would need a new fetch and build of experiment 792's tables and are not in the plan. The
  learning-curve reading says whether the extra years would help.

### The calibrator

- **Inputs (19, each standardised on its training rows):** A2's median divided by `new_mw` (1); A2's
  10 offsets from the median, the other 10 quantiles minus the median, each divided by `new_mw`
  (10); the ENS member standard deviation of irradiance, temperature, wind, and the physics-lite
  power estimate (4; the columns `ghi_sd`, `temp_sd`, `wind_sd`, `pl_sd` of experiment 792's
  tables); the lead in hours divided by 348 (1); the sun elevation in degrees (1); and the sine and
  cosine of the day of the year (2). These are all known at the origin: A2's quantiles use the
  origin's ENS, the spreads are ENS members of the same run, and the lead and the sun need no data.
  **The plan leaves out cloud-cover spread**, because experiment 792's tables hold `tcc_sd` only for
  runs from 2025-11-21 onwards (`has_tcc` is 0 before, and `tcc_sd` is missing), so the input would
  be absent from most training rows and would act as a flag for the era. Cloud cover is not among
  A2's 11 inputs. The code asserts that no input holds a null or a NaN in any training or scored row
  (the missing cloud-cover spread is NaN, not null).
- **Layers:** two hidden layers of 32 units with SiLU activations. C-med's output has 10 values, one
  per quantile other than the median, and C-all's has one more. 2,026 parameters for C-med, 2,059
  for C-all, 1,962 for C-med-nm, 1,995 for C-all-nm, and 1,898 for C-med-nospread (counted by the
  code, asserted in the smoke test).
- **Outputs.** C-med: q_k' = q50 + s_k × (q_k - q50), where s_k = 2 to the power of 3 tanh(z_k), so
  that s_k lies between 0.125 and 8 and equals 1 at initialisation (the last layer starts at zero).
  C-all: the whole band also moves by 0.15 × `new_mw` × tanh(z_0). The result is sorted (as
  `e00795_score.served` does) and clipped to [0, `new_mw`], as experiments 795 and 796 clip.
- **Loss, optimiser, and stopping.** Mean pinball loss over the 11 quantile levels on observed power
  divided by `new_mw`, AdamW with a learning rate of 1e-3, weight decay 1e-4, batch 4,096, at most
  30 epochs, stopped on the last 61 days of the fold's training window (the same stopping window as
  experiment 795's networks). The validation rows are chosen by valid time. A run from up to 14 days
  before the window can have its long leads inside the window while its short leads train; the
  training cut keeps every such row before the fold's refit, so the overlap leaks nothing into the
  test month. Five seeds per fold for each deciding candidate and three for each ablation (the
  ablations' contrasts with a candidate use the candidate's first three seeds only, so that the seed
  count does not confound them); the five quantile tables are averaged quantile by quantile and
  sorted, as experiment 795 does for its ten seeds.
- **Smoothness.** The calibrator reads the lead as a continuous input, so its factors vary smoothly
  with the lead, where A2S's factors are constant inside each 24-hour band. The step check is
  pre-registered under "Checks".

### Consequences of the ablations, pre-registered

- **Month inputs.** If H over Y of C-med-nm or C-all-nm differs from its candidate's by more
  than 0.10 (point estimates, in either direction, on the candidate's first three seeds), the
  write-up says the result depends on the month inputs, and the candidate's verdict is capped at
  `partly supported`.
- **Spread inputs.** If the 95% interval of CRPS(C-med) minus CRPS(C-med-nospread) over Y includes
  0, the write-up says the ENS spread does not do the work, and states the claim as "A2's own
  quantiles and the lead suffice".

### Folds and scoring

- **Folds:** one calibrator per origin month from 2025-09 to 2026-11, 15 folds, trained only on rows
  before the fold, as above. Each calibrator scores the runs of its own month.
- **Rows, blocks, and intervals:** experiment 795's rows, blocks Y, Y10, D, and the confirmatory
  block K, and its `Contrasts` machinery (month-block bootstrap, RNG seed 806 for this experiment).
  K is scored once, after the facts of Y, Y10, and D are committed and pushed.
- **Metrics:** CRPS, B, MAE of the median, q01, q05, q95, and q99 pinball loss and coverage,
  inside90, and the share above q99, in points of capacity; B is reported with its direction (a
  signed monthly mean of forecast median minus observed) beside the absolute figure.

### Checks pre-registered before any score

- **No look-ahead.** A test builds every calibrator's training rows from stored rows with explicit
  filters and asserts that every row has a run and a valid time before the fold's refit minus one
  day, that the ENS spread columns come from the row's own run, and that the stopping window is the
  last 61 days of the training rows. The calibrator's inputs are listed in a constant and asserted
  against the table's columns.
- **Known answers.** The code reproduces experiment 795's E0 and A2 numbers over D and Y to 0.001
  and experiment 796's A2S numbers to 0.001. A synthetic known-answer test (A2 offsets that are too
  narrow by a known factor 2, and a calibrator fed a spread feature that signals the factor) must
  recover the factor to 10%. A control that must change nothing: a calibrator trained on A2 rows
  whose offsets already equal the empirical ones returns factors within 5% of 1.
- **Step check.** For each farm, run, and pair of adjacent half-hours with the sun at least 5
  degrees up in both and a mean width of at least 0.5 points of capacity, let d be the absolute
  change of the width q95 - q05 divided by the mean width of the pair, so that an arm that widens A2
  by a constant factor keeps the same d. The check passes for an arm when (i) its 99th percentile of
  d is at most 1.5 times A2's 99th percentile of d on the same pairs, and (ii) at each pair that
  crosses a 24-hour lead-band edge (35.5 to 36 hours, 59.5 to 60 hours, and so on), its mean d is at
  most 1.5 times the mean d of the two pairs just before and the two pairs just after the edge pair,
  in ratio to A2's same ratio. The edges fall at 12 UTC, where diurnal width changes are small, so
  the neighbour comparison is local. The share of rows where the quantiles cross before the sort is
  reported for every arm. A2S is scored on the same check for comparison; the prediction that A2S
  fails at the edges is a prediction, not a gate.
- **C-med's median equals A2's.** The largest difference between the median of C-med (and of
  C-med-nm, C-med-nospread, and C-med-late) and A2's median over all rows is at most 1e-9 points;
  this is a control, and a failure gives row b.
- **Median minus mean.** The median minus the mixture mean of each arm, per farm; and the MAE of the
  median beside every CRPS contrast.
- **Seeds.** The five calibrator seeds are scored separately; the verdict reads the averaged table,
  and the write-up reports the spread of H over Y between seeds.
- **Leave one farm out.** H over Y with each farm removed from scoring (the calibrators are not
  refitted).
- **Triggers.** The audit triggers of the `ml-experiment` skill are checked after the scoring, and
  an audit runs if one fires.

### Compute, memory, and review gates

- **Review tier: full.** The calibrator is new fit code, so the plan has markers `code_review`,
  `smoke_review`, and `fixed_code_review`, each from a fresh Opus agent and recorded by the manager,
  and a phase script refuses to start a phase without its marker. The 100 extra A2 refits reuse
  experiment 795's reviewed fit script unchanged; its commit and the diff against it are the subject
  of a read-only Opus check, as for experiment 797.
- **Slots and cores.** Cores 20 to 25, one GPU process at most. The A2 refits run as one worker
  pinned to core 25 with `OMP_NUM_THREADS=1` and a memory cap of 12 GB. The calibrators run on CPU,
  one process per seed on cores 20 to 24, each at one thread and capped at 6 GB.
- **Memory.** The scorer streams one fold at a time. A fold's table is at most 1.6 million rows of
  about 20 float32 columns (130 MB) for training, and about 60,000 rows of 11 quantiles per arm per
  fold for scoring. The expected peak is under 3 GB per process; the measured peak is recorded in
  the time log.
- **Stop lines.** GPU: warn at 1.0 and stop at 1.5 GPU-process-hours for the extra refits. CPU: the
  calibrators are 15 folds × (2 deciding candidates × 5 seeds + 4 ablations × 3 seeds) = 330 fits,
  at an assumed 60 s each, about 5.5 CPU-process-hours; the smoke test measures the real time, and
  the warn and stop lines are 6.0 and 7.0 CPU-process-hours. The build time of the fold tables
  counts. If the smoke test projects more than 7.0, the worker stops and asks the manager. On a stop
  line the worker asks the manager.
- **Time log and fits starting.** Each job writes its device, start, and end to `time_log.csv`, and
  the manager receives a "fits starting" line (fit count, projected hours, memory caps, cores) at
  the start of each fit phase.
- **Smoke test.** One epoch of every arm on the real device and input files, writing to a scratch
  folder, takes each stage once on validation rows only (the stopping window), without reading a
  fold's test months.

### Standing practices followed and departed from

- **Followed:** cleaned data (experiment 795's rows already drop the flagged half-hours);
  torch 2.15.0 for the calibrators; at most 4 lines per panel in every figure; monthly refits; reuse
  of stored predictions as the control and the reference; the tails and the MAE beside CRPS; plots
  of the forecasts (a day-ahead forecast and the 14-day horizon of one forecast split into two 7-day
  panels, each panel with at most 4 lines, with a random farm; the one example farm carries a letter
  from P to U, chosen at random and never one of the site labels A to F that the repository uses
  elsewhere); a loss plot of the calibrator (solid is the training loss, dashed is the validation
  loss on the held-out last 61 days); no calendar dates on a generator's time-series axis (days 1 to
  7).
- **Data bugs:** the write-up lists every input bug found. The plan reviews found two before any
  fit: cloud-cover spread is NaN before 2025-11-21 (see "The calibrator"), and `new_mw` is 2% to 12%
  above the stored effective capacity at every farm (see "The training rows").
- **Failed projection check in the smoke run.** The smoke run's CPU projection gave 10.4
  CPU-process-hours for the 330 calibrator fits against the 7.0 stop line, and the phase script
  stopped there. The projection multiplies a rate measured on 72,000 rows and 2 epochs, so each
  fit's fixed cost inflates it, and the plan's estimate of about 5.5 hours came from the measured
  epoch counts of experiment 795. The manager accepted the run on that reasoning. The real run keeps
  the live 7.0 stop line, which stops the fits between jobs (exit 8), and the page reports the
  measured hours. The look-ahead check and the scoring of validation rows ran afterwards as separate
  commands, outside the phase script, with the same environment.
- **Crossing share of the reference arms.** The crossing share of A2, A2S, and E0 in the descriptive
  facts is counted over every stored half-hour of their tables, which include half-hours that are
  not scored. The calibrators' crossing share counts the scored test rows only, so the two figures
  cover different rows. No verdict uses either.
- **Time log memory.** On a fit line of `time_log.csv`, `peak_rss_mib` is the peak memory of the
  worker process so far, not the peak of that one job.
- **Departures:** B over K is descriptive for C-med (its median is A2's, so the value is A2's and
  known). Experiment 796 already scored K for A2, E0, and A2S, and the design choices of this plan
  (the lead input, the spread inputs, the margin) were made knowing those K figures, so K is a
  confirmation only for the calibrator arms' parameters, which no K figure has touched. There is no
  synthetic data in the fits, so no synthetic-world gallery.
- **Departure in the synthetic check.** The code's known-answer test gives each row its own factor,
  which grows with the row's ENS spread (the true factor is the row's spread divided by 0.04, so it
  differs between rows), where the plan wrote one fixed factor of 2. The recovered mean factor is
  compared with the true mean factor in the lowest and in the highest third of the spread input. The
  pre-registered tolerances stay: 10% for the known answer and 5% for the null control.
- **Departure: CPU tests before the review markers.** Before the review markers existed, the worker
  ran short CPU tests of the calibrator code on development fold March 2026 and April 2026 (one
  farm, 1 to 3 epochs), inside block Y. Their outputs were not kept or quoted, and the real run
  rebuilt every fold. The first `score_confirm` run also exited after 2 seconds, before scoring
  November 2026, because the committed copy of `facts_dev.json` was missing. November 2026 was
  scored once, after the commit.
- **Departure: the audit ran after the first write-up.** Four triggers fired. An audit by an agent
  that did not write the experiment ran, as the `ml-experiment` skill requires. The audit report is
  private (`data/ml-experiments/briefs/audit_806_2026-12-14.md`), and the findings are triaged under
  "Checks".
- **Reading the folder check.** The folder check runs after the last scoring phase and writes its
  result to `checks.json`. The write-up reads `checks.json` after that last check, and sets the
  verdict to `invalid` by hand if the folder check failed.
- **Advice from earlier experiments.** This plan follows experiment 795's advice to add a spread
  correction and then retest CRPS over the 14 months (this experiment is that retest), and
  experiment 796's advice to compare with the trailing 28-day bias correction (E0B is reported), and
  its advice to expect wider factors at long leads (the lead is an input). It does not scale E0,
  following experiment 796's advice not to expect a gain there.

### What a production port would need

- **A2:** a solar network trained on CAMS and ERA5 and fed ENS, refitted monthly, as in
  experiment 795.
- **Out-of-fold A2 forecasts for training the calibrator:** at each refit, A2's forecasts from
  earlier refits for the months before the refit. Production would need to keep those forecasts, or
  to recompute them by the same monthly refits.
- **ENS spread in the serving path:** the standard deviation across the 51 members of irradiance,
  temperature, wind, and the physics-lite power estimate at each valid time. Production's checkout
  keeps one row per ENS member, so the spread can be computed from it. Production lacks a solar
  network, the physics-lite power per member, and the 15-minute CAMS training pipeline.
- **Portability.** No candidate can reach production within days: the calibrator sits on A2, which
  is not in production, and porting A2 first adds days of work for the calibrator.
- **At serve time the calibrator reads** A2's 11 quantiles for the half-hour, the four ENS standard
  deviations, the lead, the sun elevation, and the day of the year, and returns 11 quantiles. It
  needs no observed power, unlike A2S, which needs the last 28 days of telemetry, so a missing day
  of telemetry does not touch it.

### Reviews and order of work (as planned)

1. Opus review of this plan; findings triaged in the plan commit; the manager receives the plan PR
   number.
2. After the manager's markers: write the code, the Sonnet code reviews, the smoke test, then the
   100 extra A2 refits, the calibrator fits, the scoring of Y, Y10, and D, and the commit of those
   facts; then K once.
3. The write-up, an Opus review of the write-up, the prose review, and the manager's merge.

## Files

- `ml-experiments/00806-solar-a2-calibration-network/e00806_common.py`: paths, seeds, blocks,
  margin, stop lines, the arm table, the stamps, and the environment assertion.
- `e00806_rows.py`: builds the calibration rows (A2's quantiles joined to the scored rows and the
  ENS spreads) and splits a fold into training, stopping, and test rows.
- `e00806_calibrator.py`: the calibrator network, its loss, its fit, and its prediction.
- `e00806_fit.py`: fits every arm and seed for a fold month and writes the seed tables, the averaged
  table, the loss histories, and the network states; also keeps the time log.
- `e00806_score.py`: scores the arms with the registered contrasts and the verdict mapping (`--part
  dev`, `--part confirm`), including the step check and the descriptive facts.
- `e00806_checks.py`: parameter counts, synthetic known answer and null, median control,
  verdict-mapping cases, step oracle, the row-comparison check, the look-ahead check, the folder
  fingerprints, and the CPU projection.
- `e00806_phases.sh`: the launcher (capped memory scopes, the review gate, the GPU and CPU stop
  lines).
- `post/e00806_charts.py`: the five figures. `post/e00806_coverage.py`: the coverage by origin month
  and season (descriptive, run after the verdict from the stored tables).
- Read: experiment 795's stored quantile tables
  `data/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/fits/{E0,A2}/`
  and `scores/facts_dev.json`, experiment 796's stored A2S tables under
  `data/ml-experiments/00796-solar-a2-band-recalibration/arms/`, and experiment 792's input tables
  under `data/ml-experiments/00792-solar-network-extra-ens-weather-inputs/inputs/`.
- Written: `data/ml-experiments/00806-solar-a2-calibration-network/` with `a2_refits/fits/` (the 100
  extra A2 refits), `seed_tables/`, `arms/`, `losses/`, `models/`, `scores/facts_dev.json`,
  `scores/facts_confirm.json`, `scores/coverage_by_month.json`, `checks.json` (private),
  `time_log.csv`, `review/`, and `HANDOVER.md`.
- Committed beside this page: `facts_dev.json` (aggregates, committed before K was scored) and the
  five SVG figures.
- Reused code, unchanged: experiments 666, 742, 743, 744, 745, 775, 782, 788, 791, 792,
  [795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md), and
  [796](../00796-solar-a2-band-recalibration/result.md).
- **Sources and licences.** This experiment downloads no data. It reads tables built by experiments
  792 and 795 from ECMWF's ENS forecasts, CAMS irradiance, ERA5 reanalysis, and NGED's metered
  solar-farm power; neither earlier page lists licences, and this page publishes only aggregate
  scores, never source data or a farm's time series.
