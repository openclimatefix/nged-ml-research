---
id: "00797"
slug: solar-network-on-ens-irradiance-rescaled-to-cams
title: >-
  Does the 11-input solar network, trained and fed on ENS inputs whose irradiance is rescaled to the
  recent level of CAMS, have a smaller autumn bias than the same network on unscaled ENS inputs,
  without the CRPS harm of the network trained on CAMS, and by more than a trailing bias correction
  achieves?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - weather-products-and-blending
status: finished
kind: other
date: 2026-12-13
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (the rescaled input tables, the table
  of rho, quantile tables per refit and seed, network state files, and per-epoch loss histories) in
  the data folder only. (2) More than one design would test the hypothesis: the manager fixed the
  form of rho (pooled farms, lead-day bands, a 28-day window ending 2 days before the run, clipped
  to 0.70 to 1.30) before this plan, and the plan reviewer is asked to challenge it. (3) Spans code
  from experiments 666, 742, 745, 788, 791, 792, and 795, imported without edits. (4) Touches no
  serving path, no degradation rule, and no production package. (5) Changes no contract. Reviews: a
  fresh Opus review of this plan, of the reused code (a diff against the reviewed commit), and of
  the write-up; the full tier (markers `code_review`, `smoke_review`, and `fixed_code_review`, each
  by a fresh Opus agent, recorded by the manager); the manager's audit; and a Sonnet prose review.
hypothesis: >-
  The 11-input solar network of experiment 795, trained and fed on ENS inputs whose irradiance is
  multiplied by the recent ratio rho of CAMS to ENS irradiance (arm E0C), has a smaller autumn bias
  than the same network on unscaled ENS inputs (arm E0). It also keeps E0's calibrated forecast
  bands, so its continuous ranked probability score (CRPS) is no worse than E0's, and its bias is
  smaller than that of a trailing 28-day bias correction of E0 (arm E0B). The mechanism is that the
  ratio of ENS to CAMS irradiance fell from 1.088 (2024) to 1.040 (2025) to 1.009 (2026) at the six
  farms, a network trained when ENS overstated irradiance learns to scale ENS down, and removing the
  slowly drifting level difference before the network sees the inputs stops that learning without
  removing the forecast error that the network needs to see in order to learn wide enough bands.
prediction: >-
  Written before any fit; the first three lines copy the manager's brief. M(arm, y) is the mean
  error of the median over September and October of autumn y, in points of capacity (positive when
  too high). (1) rho at lead day 1 is 0.89 in autumn 2024, 0.94 in autumn 2025, and 0.99 in autumn
  2026 (the inputs table gives 0.92, 0.94, and 1.00 for the run months, which the page reports).
  (2) M(E0C, year 1) is -1 (-3 to +1.5) and M(E0C, year 2) is -3 (-6 to -1); M(E0, year 1) is -2.4
  and M(E0, year 2) is -8.4 (experiment 795). (3) The bias contrast on D, E0 minus E0C, is +3.0
  (+0.5 to +4.5). (4) The contrast on the mean absolute error on D is +0.3 (-0.3 to +0.9). (5) The
  CRPS of E0C minus that of E0 over Y is -0.1 (-0.3 to +0.15), so the harm guard passes, and
  inside90 (the share of observations between the 5% and 95% quantiles) is 87% to 89% for E0C
  against 88% to 89% for E0 and 68% to 71% for A2. (6) The control contrast on D, E0B minus E0C, is
  +1.1 (-1.0 to +3.0), and its CRPS contrast over Y is +0.1 (-0.1 to +0.3). (7) The per-autumn
  contrasts are +1.4 (-1 to +3) in year 1 and +5.4 (+2 to +7) in year 2, and 9 of 10 seeds are
  positive. (8) On K (November 2026) the built table gives rho of about 0.92 at lead days 7 and 14 and
  about 0.99 at lead day 1, so E0C scales long leads down in a month where E0 already
  under-forecasts: the bias contrast is 0.0 (-1.5 to +1.5), a loss on K is a real risk, and the
  CRPS contrast E0C minus E0 is 0.0 (-0.2 to +0.2). (9) CRPS(A2) minus CRPS(E0C)
  over Y is +0.5 (+0.2 to +0.8). (10) Verdict: `supported` or `partly supported`, the latter most
  likely because E0B gets as much of the bias gain as E0C, or because year 1 gains little.
decision_rule: >-
  Written before any fit. See the verdict mapping below, which is part of the decision rule. Rows
  are the daylight half-hours (sun at least 5 degrees up) of the six metered solar farms on 00 UTC
  runs, leads 12 to 347.5 hours, at refit age 0, in three blocks. D (development): origin months
  2025-09, 2025-10, 2026-09, and 2026-10. K (confirmatory): runs 2026-11-01 to 2026-11-27, scored
  once after the D facts are committed. Y (harm guard): the 14 origin months 2025-09 to 2026-10
  without experiment 788's data gap, and Y10, the 10 months of Y outside D. Intervals resample the
  four origin blocks of each month, 20,000 resamples, one set of draws for every arm, seed 797, and
  every deciding and control interval inflates each draw's deviation from the point estimate by the
  square root of 4/3 and prints the uninflated interval beside it. Deciding contrast (97.5%): the
  bias contrast on D, B(E0) minus B(E0C), with a bar of 1.0 points of capacity on the point
  estimate, plus an interval above zero. The bar is experiment 795's: E0C adds a daily input to
  forecast time, the 15-minute CAMS irradiance at the farms about 2 days behind real time, so its
  gain has to be large enough to justify a new production data source. No-harm limit on the mean absolute error:
  its contrast on D, MAE(E0) minus MAE(E0C), has a point estimate of at least -0.20 points. Harm guard
  (95%): CRPS(E0C) minus CRPS(E0) over Y and over Y10 fails if either interval lies wholly above
  zero. Control (95%): the bias contrast on D and the CRPS contrast over Y of E0B against E0C; E0C has
  to beat E0B on the bias contrast for `supported` (pre-fit decision of 2026-12-13, manager).
  Band comparison (95%): CRPS(A2) minus CRPS(E0C) over Y, and inside90 of each. Confirmatory (95%):
  the bias contrast and CRPS(E0C) minus CRPS(E0) on K. Per-autumn reading (95%): the mean over the
  autumn's two months of |E(E0, m)| minus |E(E0C, m)|. Per-seed reading: the D bias contrast of seed
  k of E0C against seed k of E0, k = 310 to 319.
benchmark: >-
  Arm E0 (experiment 795's stored 11-input network trained and fed on ENS, seeds 310 to 319), arm A2
  (experiment 795's stored network trained on CAMS and ERA5 and fed ENS, the reference for the
  bands), arm E0B (E0 with a trailing 28-day multiplicative bias correction, the control for a level
  effect), descriptive rows E0CB (E0C with the same correction) and a seed-split null of E0C, and a
  month-by-half-hour climatology on the same rows.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  The mean error of the median by origin month and the block statistic B (the mean over the block's
  months of the absolute monthly mean error), the mean absolute error of the median (MAE), and the
  daylight continuous ranked probability score (CRPS), each in points of stored effective capacity,
  with the q01, q05, q95, and q99 pinball losses, the share of observations above q99, and inside90.
verdict: partly supported
best_arm: >-
  E0C (trained and fed on ENS irradiance rescaled to CAMS): bias statistic B of 3.41 points of
  capacity over the four development autumn months, against 5.46 for E0 and 3.44 for E0B.
headline: >-
  Rescaling the ENS irradiance to the recent level of CAMS before the solar network sees it cuts
  the autumn bias by 2.06 points of capacity (97.5% interval 0.57 to 3.11) with no harm to the
  CRPS, but a trailing 28-day correction of the unscaled network cuts it as much (difference 0.03
  points, interval -0.86 to 0.52), and the mean absolute error of the median is 0.28 points worse.
lessons: >-
  Rescaling ENS irradiance by a trailing CAMS ratio removes about 40% of the autumn bias of the
  ENS-trained network and keeps its calibrated bands (89.5% of observations between q05 and q95
  over the 14 months, against 71.6% for the network trained on CAMS and ERA5).
  A power-based trailing correction of the same network removes as much bias without any CAMS
  input, but its tails are worse over the 14
  months (CRPS 0.26 points higher than E0C, interval 0.11 to 0.41, and 4.2% of observations above
  q99 against 1.1%). In November 2026 E0, E0C, and A2 still under-forecast by 6 to 9 points,
  so rescaling the ENS irradiance does not remove the whole bias. E0B's November bias is small, but
  its bands there are too wide (98.4% of observations inside q05 to q95).
take_home_message: >-
  Telling the solar forecast how far the ENS sunshine forecast has recently drifted from the CAMS
  estimate cuts the autumn under-forecast by about 2 points of capacity (from 5.5 to 3.4) and keeps
  the forecast ranges honest, which the network trained on CAMS and ERA5 did not. A simple
  correction that rescales the forecast by recent observed power does as well on bias without any
  CAMS data, so the extra data feed is not justified by bias alone, and the rescaled network's
  median is slightly less accurate. The verdict is partly supported. We do not recommend E0C for
  production, because the cheaper E0B ties it on bias with no new data.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Compare any new level correction of the solar network with the trailing 28-day power correction
    (arm E0B) on the same rows, because E0B matches E0C's bias gain and needs no new data (D contrast
    +0.03, -0.86 to +0.52).
  - >-
    Score a trailing power correction on the whole year and on the 99th percentile tail, not on the
    autumn alone, because E0B's CRPS over 14 months is 0.26 points above E0C's (Y control contrast).
  - >-
    Keep ensemble forecasts as the training inputs of the solar network when its bands matter,
    because training on weather without forecast error narrowed the bands (inside90 of 71.6% for A2
    against 89.5% for E0C, Y band comparison).
  - >-
    Expect a rescaling of the ENS irradiance to leave a large November under-forecast (6 to 9
    points for E0, E0C, and A2), and look for a cause that is not the ENS-to-CAMS level (K block).
  - >-
    Do not read the rescaling ratio rho as a product drift where it swings between 0.70 and 1.30 at
    long leads, because it also follows the weather regime (Checks, caveat of the review).
---

**Rescaling the sunshine forecast to recent observations removed about 40% of a solar forecast's
autumn under-forecast, but a simpler correction did as well.** We asked whether a solar forecast
can fix its autumn under-forecast by removing the slowly drifting level difference between two
sunshine products before the neural network sees them. The two products are the ECMWF (European
Centre for Medium-Range Weather Forecasts) ensemble forecast, ENS, which runs 51 weather forecasts
each day, and the Copernicus Atmosphere Monitoring Service estimate of past sunshine, CAMS. For
every forecast run and each of 14 lead days, we multiplied the ENS irradiance (sunlight power per
square metre) by rho, the ratio of CAMS irradiance to ENS irradiance over the six metered solar
farms, from the 30 days to 2 days before the run. We trained and ran the same small neural network
as in [experiment
795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md) on the rescaled
inputs; we call that arm E0C. The rescaling cut the autumn bias of the median forecast by 2.06
points of capacity (100 points are a farm's full capacity) against the same network on unscaled ENS
inputs, which we call arm E0. The 5% to 95% band of E0C still held 89.5% of observations over 14
months. E0C did not beat arm E0B, which is E0 with every forecast multiplied by the ratio of
observed power to forecast power over the previous 28 days, and E0C's median is 0.28 points of
capacity less accurate than E0's, so the verdict is `partly supported`.

## Verdict

**Take-home: rescaling ENS irradiance to CAMS removes about 40% of the autumn bias and leaves the
forecast bands intact, but a power-based correction with no CAMS input removes as much, so the
rescaling alone does not justify a new production data feed.** The verdict is `partly supported`.
The deciding contrast passes its 1.0 point bar, and two other conditions of `supported` fail: the
mean absolute error limit and the requirement that E0C beat E0B.

- **E0C** is the 11-input network of experiment 795, trained and run on ENS inputs whose irradiance
  (and the two columns derived from it) is multiplied by rho, with seeds 310 to 319.
- **E0** is the same network on unscaled ENS inputs, the control (experiment 795's stored fits).
- **A2** is the network trained on CAMS and ERA5 weather and run on ENS, the reference for the
  bands.
- **E0B** is E0 with every quantile multiplied by the ratio of observed power to E0's median over
  the previous 28 days, computed per farm and per run from daylight half-hours (sun at least 5
  degrees up) in a window that ends at least 1 day before the origin, with a minimum row count and a
  clip; rho, by contrast, is pooled over the six farms. E0B is the control for a level effect.
  **E0CB** is the same correction applied to E0C (descriptive).
- **The bias statistic B** is the mean over a block's origin months of the absolute monthly mean
  error of the median, in points of the stored effective capacity (100 points are the capacity). It
  is zero for a forecast that is right on average in every month. **MAE** is the mean absolute error
  of the median. **CRPS** is the continuous ranked probability score of the 11 quantiles (lower is
  better). **inside90** is the share of observations between the 5% and 95% quantiles (nominal 90).
- **The blocks.** D is the four development origin months (September and October of year 1 and of
  year 2); Y is the 14 origin months without experiment 788's data gap; Y10 is the 10 months of Y
  outside D; K is November 2026, scored once. Year 1 is September and October 2025, and year 2 is
  September and October 2026.

**Bias statistic B (points of capacity; smaller is better).**

| Arm | D | Year 1 | Year 2 | Y | Y10 | K |
|---|---|---|---|---|---|---|
| E0C | 3.41 (1.25 to 5.84) | 1.14 (0.08 to 3.20) | 5.68 (1.18 to 9.79) | 2.32 (1.80 to 3.53) | 1.89 (1.54 to 3.10) | 7.77 (4.29 to 9.88) |
| E0 | 5.46 (3.74 to 6.99) | 2.44 (1.51 to 3.74) | 8.48 (5.19 to 11.34) | 3.44 (2.90 to 4.34) | 2.63 (2.14 to 3.69) | 8.63 (4.62 to 11.72) |
| E0B | 3.44 (1.61 to 5.18) | 2.13 (0.93 to 3.34) | 4.75 (1.16 to 7.95) | 2.60 (2.17 to 3.94) | 2.26 (1.92 to 3.93) | 1.65 (-0.18 to 6.21) |
| A2 | 1.69 (1.05 to 3.34) | 2.09 (0.94 to 4.26) | 1.29 (0.46 to 3.54) | 2.11 (1.68 to 2.99) | 2.28 (1.63 to 3.23) | 6.01 (1.64 to 8.02) |
| E0CB | 2.45 (1.17 to 6.37) | 0.29 (0.21 to 3.96) | 4.61 (0.93 to 10.63) | 2.82 (2.35 to 4.62) | 2.97 (2.22 to 4.62) | 4.88 (0.30 to 7.68) |

**Mean absolute error of the median (points; smaller is better).**

| Arm | D | Year 1 | Year 2 | Y | Y10 | K |
|---|---|---|---|---|---|---|
| E0C | 15.55 (14.73 to 16.41) | 15.00 (14.00 to 16.26) | 16.10 (14.87 to 17.33) | 13.75 (13.30 to 14.19) | 13.03 (12.50 to 13.53) | 12.29 (8.66 to 14.72) |
| E0 | 15.27 (14.47 to 16.12) | 14.59 (13.48 to 15.90) | 15.94 (14.82 to 17.03) | 13.69 (13.20 to 14.17) | 13.06 (12.47 to 13.64) | 12.63 (8.64 to 15.41) |
| E0B | 15.12 (14.37 to 15.91) | 14.79 (13.80 to 15.95) | 15.45 (14.37 to 16.51) | 13.86 (13.35 to 14.36) | 13.35 (12.71 to 13.98) | 12.59 (9.93 to 14.54) |
| A2 | 14.96 (14.38 to 15.57) | 15.32 (14.28 to 16.43) | 14.60 (14.13 to 15.09) | 13.37 (12.92 to 13.81) | 12.74 (12.16 to 13.31) | 12.51 (9.46 to 14.77) |
| E0CB | 16.02 (14.99 to 17.25) | 15.29 (14.27 to 16.44) | 16.74 (15.01 to 18.94) | 14.07 (13.55 to 14.62) | 13.30 (12.70 to 13.88) | 11.96 (9.11 to 14.10) |

**CRPS (points; smaller is better).**

| Arm | D | Year 1 | Year 2 | Y | Y10 | K |
|---|---|---|---|---|---|---|
| E0C | 8.00 (7.66 to 8.36) | 7.85 (7.40 to 8.40) | 8.14 (7.64 to 8.62) | 7.11 (6.92 to 7.30) | 6.76 (6.52 to 6.98) | 6.45 (4.79 to 7.51) |
| E0 | 7.91 (7.57 to 8.27) | 7.67 (7.19 to 8.25) | 8.14 (7.68 to 8.58) | 7.09 (6.88 to 7.29) | 6.76 (6.50 to 7.01) | 6.65 (4.80 to 7.92) |
| E0B | 7.95 (7.65 to 8.28) | 7.91 (7.50 to 8.37) | 8.00 (7.56 to 8.44) | 7.37 (7.13 to 7.62) | 7.14 (6.82 to 7.46) | 6.71 (5.78 to 7.39) |
| A2 | 8.54 (8.20 to 8.92) | 8.75 (8.15 to 9.46) | 8.33 (8.05 to 8.62) | 7.65 (7.38 to 7.91) | 7.29 (6.95 to 7.63) | 7.59 (5.53 to 9.10) |
| E0CB | 8.34 (7.89 to 8.88) | 8.10 (7.62 to 8.63) | 8.58 (7.83 to 9.51) | 7.43 (7.18 to 7.68) | 7.06 (6.78 to 7.34) | 6.20 (5.18 to 6.97) |

**inside90 (% of observations between q05 and q95; nominal 90).**

| Arm | D | Year 1 | Year 2 | Y | Y10 | K |
|---|---|---|---|---|---|---|
| E0C | 88.66 (87.24 to 90.13) | 87.29 (85.12 to 89.60) | 90.04 (88.25 to 91.89) | 89.51 (88.76 to 90.28) | 89.85 (88.95 to 90.74) | 86.57 (83.38 to 91.98) |
| E0 | 88.22 (86.77 to 89.74) | 87.25 (84.98 to 89.63) | 89.20 (87.49 to 91.05) | 88.91 (88.15 to 89.72) | 89.19 (88.29 to 90.11) | 86.09 (82.46 to 91.78) |
| E0B | 91.11 (89.25 to 92.97) | 86.24 (82.75 to 89.76) | 95.97 (94.82 to 97.17) | 87.40 (86.01 to 88.68) | 85.91 (84.16 to 87.54) | 98.41 (97.51 to 99.27) |
| A2 | 68.95 (67.00 to 70.69) | 68.39 (64.95 to 71.32) | 69.51 (67.64 to 71.40) | 71.57 (70.36 to 72.79) | 72.62 (71.12 to 74.19) | 69.77 (62.89 to 80.84) |
| E0CB | 88.77 (86.64 to 90.96) | 86.86 (84.56 to 89.37) | 90.68 (87.17 to 94.30) | 87.29 (85.87 to 88.58) | 86.70 (84.92 to 88.27) | 95.86 (93.04 to 98.91) |

**Share of observations above q99 (%; nominal 1).**

| Arm | D | Year 1 | Year 2 | Y | Y10 | K |
|---|---|---|---|---|---|---|
| E0C | 1.38 (1.04 to 1.71) | 1.06 (0.61 to 1.49) | 1.71 (1.23 to 2.21) | 1.09 (0.92 to 1.24) | 0.98 (0.79 to 1.13) | 4.23 (2.14 to 5.77) |
| E0 | 1.55 (1.20 to 1.89) | 1.15 (0.63 to 1.62) | 1.95 (1.49 to 2.42) | 1.31 (1.11 to 1.50) | 1.22 (0.98 to 1.44) | 4.81 (2.48 to 6.52) |
| E0B | 1.75 (0.93 to 2.74) | 3.17 (1.56 to 5.12) | 0.32 (0.09 to 0.57) | 4.21 (3.13 to 5.40) | 5.19 (3.72 to 6.80) | 0.00 (0.00 to 0.00) |
| A2 | 5.85 (4.95 to 6.74) | 5.55 (3.99 to 7.10) | 6.16 (5.28 to 7.00) | 5.85 (5.20 to 6.56) | 5.85 (5.01 to 6.77) | 15.55 (9.40 to 18.83) |
| E0CB | 2.33 (1.39 to 3.29) | 2.34 (1.42 to 3.17) | 2.33 (0.68 to 3.98) | 3.60 (2.83 to 4.43) | 4.11 (3.10 to 5.20) | 0.15 (0.02 to 0.28) |

Each cell is the point estimate and its 95% interval, from 20,000 resamples of the four origin
blocks of each month, with the same inflation (by the square root of 4/3) that the contrasts below
carry.

**Registered contrasts** (positive favours E0C except where the row says otherwise; each of the
first four rows carries the interval inflated by the square root of 4/3, with the uninflated
interval beside it):

| Contrast | Level | Point | Interval (inflated) | Interval (uninflated) |
|---|---|---|---|---|
| Deciding: B(E0) - B(E0C), D | 97.5% | +2.06 | +0.57 to +3.11 | +0.77 to +2.97 |
| No-harm: MAE(E0) - MAE(E0C), D | 97.5% | -0.28 | -0.68 to +0.03 | -0.63 to -0.02 |
| Harm guard: CRPS(E0C) - CRPS(E0), Y | 95% | +0.03 | -0.04 to +0.10 | -0.03 to +0.09 |
| Harm guard: CRPS(E0C) - CRPS(E0), Y10 | 95% | +0.00 | -0.08 to +0.08 | -0.07 to +0.07 |
| Control: B(E0B) - B(E0C), D | 95% | +0.03 | -0.86 to +0.52 | -0.74 to +0.46 |
| Control: CRPS(E0B) - CRPS(E0C), Y | 95% | +0.26 | +0.11 to +0.41 | +0.13 to +0.39 |
| Bands: CRPS(A2) - CRPS(E0C), Y | 95% | +0.53 | +0.40 to +0.67 | +0.41 to +0.66 |
| Bands: inside90(E0C) - inside90(A2), Y | 95% | +17.94 | +16.96 to +18.90 | +17.09 to +18.77 |
| Confirmatory: B(E0) - B(E0C), K | 95% | +0.86 | +0.06 to +1.84 | +0.17 to +1.71 |
| Confirmatory: CRPS(E0C) - CRPS(E0), K | 95% | -0.19 | -0.39 to -0.02 | -0.36 to -0.04 |
| Autumn year 1: bias contrast | 95% | +1.31 | -0.58 to +2.39 | -0.33 to +2.24 |
| Autumn year 2: bias contrast | 95% | +2.80 | +1.26 to +4.36 | +1.47 to +4.15 |
| Descriptive: B(E0B) - B(E0CB), D | 95% | +0.98 | -3.33 to +1.60 | -2.75 to +1.52 |
| Null: B(E0C seeds 310-314) - B(E0C seeds 315-319), D | 97.5% | +0.41 | -0.34 to +0.82 | -0.24 to +0.76 |

- **Deciding contrast.** B(E0) - B(E0C) is +2.06 on D (97.5% interval +0.57 to +3.11), above the
  registered bar of 1.0. All six farms give a positive contrast when left out in turn (+1.84 to
  +2.25), and all 10 seeds are positive (+0.90 to +2.57).
- **Mean absolute error.** MAE(E0) - MAE(E0C) is -0.28 on D (-0.68 to +0.03), below the registered
  limit of -0.20, so E0C's median is slightly less accurate than E0's. Every farm left out (-0.35 to
  -0.24) and 9 of the 10 seeds (-0.41 to -0.21) are also at or beyond the limit; seed 313 is at
  -0.199.
- **Harm guard.** The CRPS of E0C is +0.03 above E0's over Y (-0.04 to +0.10) and +0.00 over Y10
  (-0.08 to +0.08), so the guard passes. Against A2, E0C's CRPS is lower by 0.53 over Y (0.40 to
  0.67) and inside90 is higher by 17.9 points (17.0 to 18.9).
- **Control.** E0C ties E0B on bias on D (+0.03, -0.86 to +0.52), so the requirement that E0C beat
  E0B fails. Over Y, E0C's CRPS is 0.26 lower than E0B's (0.11 to 0.41), and 1.1% of observations
  lie above q99 for E0C against 4.2% for E0B.
- **Per autumn.** The bias contrast is +1.31 in year 1 (-0.58 to +2.39) and +2.80 in year 2 (+1.26
  to +4.36); both are positive.
- **Confirmatory month.** On K, B(E0) - B(E0C) is +0.86 (+0.06 to +1.84), not a loss, and E0C's CRPS
  is 0.19 lower than E0's (-0.39 to -0.02). E0, E0C, and A2 still under-forecast by 6 to 9
  points in K (B of 8.63, 7.77, and 6.01); E0CB is at 4.88 and E0B at 1.65, though E0B's bands in K
  are too wide (98.4% inside q05 to q95, 0.00% above q99).

**Sign cases of the plan, filled in.**

| Case | Reading |
|---|---|
| E0C beats E0 on bias and passes the CRPS guard | Holds: B falls by 2.06 and the guard passes. Rescaling the level of the inputs accounts for about 40% of E0's autumn bias. We did not test why the rest remains: a level difference that a pooled, lagged rho misses and the weather-regime effect in the caveat of the review are both possible |
| E0C ties E0 on bias | Does not hold |
| E0C beats E0 in year 2 and loses in year 1 | Does not hold: both autumns gain, but the year 1 interval includes zero (+1.31, -0.58 to +2.39), so year 1 alone does not exclude a tie |
| E0C passes the guard but E0B ties it on bias | Holds on bias (+0.03). A power-based correction needs no CAMS, but over the 14 months it has worse tails than E0C (CRPS +0.26, share above q99 4.2% against 1.1%), so "prefer E0B" is right for the autumn bias and wrong for the whole year |
| E0C and A2 tie on bias, E0C better on CRPS | Holds: A2's B on D is 1.69 against E0C's 3.41 (A2 minus E0C -1.72, interval -3.62 to +1.12, a tie), and E0C's CRPS is 0.53 lower over Y. A2's MAE of the median is lower (-0.38 over Y, interval -0.59 to -0.16; -0.59 on D), so the two scores point in different directions |

**Verdict mapping, written before any fit.** The first matching row applies.

| Verdict | Condition |
|---|---|
| `invalid` | Leakage: a training or forecast row's rho reads CAMS valid less than 2 days before its run, or an ENS run at or after its run; a training row after the cutoff |
| `inconclusive` | A control fails (a look-ahead assertion, the rho = 1 known-answer refit), fewer than 3 non-empty blocks in a scored month, fewer than 3 finished seeds at a refit, or the stop line reached before every deciding fit exists |
| `refuted` | The D bias contrast is a loss (interval wholly below zero) |
| `supported` | The D bias contrast is a gain of at least 1.0 points; the D MAE contrast is at least -0.20; the harm guard passes; the bias contrast is positive in both autumns; the K bias contrast is not a loss; E0C beats E0B on the D bias contrast (the 95% inflated interval of B(E0B) minus B(E0C) lies above zero; a tie gives `partly supported`, a rule fixed on 2026-12-13 before any fit); the D bias contrast is positive in at least 8 of 10 seeds |
| `small gain` | Every condition of `supported` except the 1.0 bar |
| `partly supported` | A gain on the D bias contrast, another condition of `supported` fails, and K is not a loss; the page names each failed condition |
| `not supported` | The D bias contrast is not a gain, or a D gain is contradicted by a loss on the K bias contrast |

The conditions that failed are the MAE limit (-0.28 against -0.20) and the E0B requirement (+0.03,
-0.86 to +0.52), so the row is `partly supported`.

## Figures

![rho by month of the run for lead days 1, 4, 7, and 14](rho-by-month.svg)

**rho follows a drift and a weather regime together.** Year 1 (September and October 2025) has rho
near 0.94 at lead day 1 and year 2 (2026) near 1.00, against 0.92 in the same months of 2024. The
monthly means move by up to 0.21 between neighbouring months in the plotted bands, and 40 of the
13,447 run-bands with a full window reach a clip limit of 0.70 or 1.30.

![Error of the median by origin month for E0C, E0, E0B, and A2](error-by-month.svg)

**E0C moves the monthly error towards zero in 12 of the 14 months.** (In the chart, Y1 and Y2 are
the first and second year of origins, so Jan Y1 is January 2026.) The exceptions are January and
April 2026. In September and October of year 2 the mean error moves from -7.21 and -9.75 points for
E0 to -6.55 and -4.81 for E0C.

![Reliability diagram](reliability.svg)

**E0C keeps the bands of E0, and A2 does not.** Over the 14 months, at the 5% quantile the observed
share is 0.047 for E0C, 0.046 for E0, and 0.131 for A2. At the 95% quantile it is 0.946, 0.940, and
0.843.

![One run at one farm in each autumn and in November](example-forecast.svg)

**The example forecasts show the three arms' medians and 5% to 95% bands for one anonymised farm in
each of the two autumns and in November.** The panels show seed 310 only, not the average of the 10
seeds. The farm and the run are drawn at random for each panel
and never stored.

![Training and validation loss of E0C and E0](training-loss.svg)

**The plot shows the training and validation loss of E0C and E0.** It shows one refit and seed 310
for each arm; the vertical line marks the stored epoch.

## Checks

- **Look-ahead, every row.** Over every row of all six farms: each row's ENS inputs come from its
  own 00 UTC run, `lead_hours` equals the valid time minus the run and lies in 12 to 347.5, the
  eight columns other than `ghi_mean`, `pl_mean`, and `cell_mean` equal experiment 792's, and the
  three rescaled columns equal the formulas to within 1.4e-14. Every training row of every refit has
  a valid time before the refit minus 1 day and a run before the refit.
- **Look-ahead, rho.** The window of rho(R, d) reads valid times from 30 days to 2 days before R,
  and every ENS run it reads is before R. A second implementation, a plain row filter over the raw
  tables, reproduces rho and its row counts for 40 random runs to 3.5e-13. One example, for the
  first run of the first autumn month, lead 12 hours, lead day 1: the weather comes from that run;
  the window's first CAMS valid time is 29 days 18.5 hours before the run and its last is 2 days 5.5
  hours before the run.
- **The rho = 1 known-answer fit.** E0C's pipeline with rho forced to 1.0, refit 2025-09-01, seed
  310, reproduces experiment 795's stored E0 table: same 61,032 row keys, mean error difference 0.0
  points, largest row difference 0.0 points.
- **Input check.** rho has 971 runs by 14 bands with no gap and no null; 13,447 of the 13,594
  run-bands have a window of at least 200 rows, and the 147 in the first 17 runs (April 2024) take
  rho = 1.0. rho is at a clip limit in 40 run-bands. Its largest day-to-day step is
  0.157, in the second half of April 2024, when a window holds only 2 to 3 days of rows; after May
  2024 the largest step is 0.065 (January 2025). No step of the size that a unit or timestamp error
  would cause appears in the series.
- **Long-lead rho follows recent sunshine.** Over the 210 month-by-lead-day cells, E0C's shift in
  mean error correlates with rho at r = 0.52, so E0C can move the bias in either direction in a
  month whose weather departs from the previous four weeks, as in January and April 2026. The D gain
  does not rest on it, because rho is nearly flat across lead days in both autumns (audit finding
  5).
- **November under-forecast.** E0's November under-forecast is already present at lead day 1, where
  rho is 0.99, so the ENS-to-CAMS irradiance level is not its cause (audit finding 6).
- **Why A2's CRPS loses while its MAE wins.** Over Y, the CRPS of A2 minus E0C rises from 0.01 at
  lead day 1 to 0.85 at day 14, while the MAE gap stays between -0.20 and -0.45. That pattern fits
  narrow bands (audit finding 4); the cause is untested.
- **The caveat of the review.** At long leads, rho swings between 0.70 and 1.30 with the weather
  regime, so E0C partly follows cloudiness and not only the drift between the two products
  ([experiment 794](../00794-surface-irradiance-drift-of-ens-and-cams/result.md) gave the caution).
  We accepted the risk in the plan, and the year 1 interval that includes zero is consistent with
  it.
- **Seed-split null.** E0C's seeds 310 to 314 against 315 to 319 differ by +0.41 on B (97.5%
  interval -0.34 to +0.82), so seed noise at five seeds is about 0.4 points.
- **Audit.** An independent audit (findings in the private file
  `data/ml-experiments/briefs/797_audit_2026-12-13.md`) reproduced every point estimate and found no
  leakage; the window of rho ends 52.5 to 57.0 hours before each run.
- **Per seed.** 10 of 10 seeds have a positive bias contrast on D, and 9 of 10 have a MAE contrast
  at or below -0.20 (seed 313 is at -0.199).
- **Leave one farm out.** All six farms keep a positive bias contrast (+1.84 to +2.25) and a MAE
  contrast of -0.35 to -0.24.
- **The median minus the mean forecast.** The figures are pooled over the six farms (the figure is
  stored per arm, not per farm). Over D, -1.75 points for E0C, -2.19 for E0, -2.57 for E0B, and
  -0.07 for A2. Over the harm-guard block Y the figures are -0.30, -0.34, -0.60, and +0.24.
- **Error of the median beside the quantile score.** For E0C against E0, the contrast on the MAE
  (-0.28 on D) and the contrast on the CRPS (-0.09 on D) point the same way, and so do both on Y and
  on K. For E0C against E0B, on D the MAE of the median favours E0B (0.43 lower, -0.67 to -0.19) and
  the CRPS is a tie (-0.04, -0.16 to +0.08); over Y both favour E0C (MAE +0.10 in the table's sign,
  CRPS 0.26 lower), so the two scores do not disagree. For E0C against A2, CRPS favours E0C (+0.53
  over Y) while the MAE of the median favours A2 (-0.38 over Y, -0.59 on D), so the two scores
  disagree on the band contrast. We did not test the cause; A2's narrower bands (inside90 of 71.6%
  over Y) are the likely one, because the CRPS penalises bands that miss.
- **Intervals.** The deciding interval is +0.57 to +3.11 inflated and +0.77 to +2.97 uninflated; the
  other inflated and uninflated intervals are in the contrast table.
- **Climatology.** The month-by-half-hour climatology has a MAE of 16.29 points over the 14 months
  and 16.75 in the autumn months; E0C's MAE over D is 15.55.
- **Two look-ahead assertions carry no message** (the CAMS-lag check on the last full rho window
  and the lag check of the example forecast; both passed). If one of them had failed, the verdict
  would read `inconclusive` and not `invalid`, and no gain verdict would be possible.
- **Triggers that fired.** Trigger 2 (a result contradicts its prediction): the control contrast
  E0B minus E0C was predicted at +1.1 (-1.0 to +3.0) and is +0.03, and the MAE contrast was
  predicted at +0.3 (-0.3 to +0.9) and is -0.28. Both observed values lie inside their predicted
  intervals; what failed is the predicted direction of the MAE contrast and the size of the control
  contrast. The inside90 predictions over Y also missed slightly (E0C 89.5% against 87% to 89%, A2
  71.6% against 68% to 71%). We have not tested an explanation of either. Trigger 7 (a later
  experiment depends on this headline) also fires. Trigger 3 fired on the band contrast (E0C against
  A2, above). Triggers 1, 4, 5, and 6 did not fire.

## Data bugs found and how they were corrected

- **No bug was found in the input tables.** The check of 147 run-bands without a full window is a
  design property of the 200-row floor, not a bug.
- **Code defects found by the reviews before any fit:** the input checks ran on one farm only, the
  scorer could return a verdict with fewer than 10 finished seeds, the `invalid` verdict was
  unreachable, and the code stamp left out two files that change a fit. All four were fixed and
  re-reviewed before the first fit.

## What a production version would need

- **A new daily data feed.** E0C needs the 15-minute CAMS irradiance at the production solar farms
  about 2 days behind real time, a new data source, which needs the maintainer's approval of CAMS as
  a production input.
- **Two untested conditions on CAMS.** We have not checked that the 15-minute CAMS irradiance
  arrives before the forecast is issued (the window ends the evening three days before each run), or
  that its near-real-time values equal the archive used here.
- **rho computed per run.** One ratio per lead-day band (14 per run), from the previous 30 days to
  2 days of ENS irradiance and CAMS irradiance at the six farms' daylight half-hours.
- **The design.** The network here has 11 inputs; production's solar network has 18.

## What was not done

- **Arm E0F** (experiment 795's saved E0 networks fed E0C's inputs) was not run, because loading the
  saved networks does not fit the deadline; the plan lists the reason. The sign case that needs it
  is therefore undecided.
- **Alternative forms of rho** (one ratio per farm, one ratio for all leads, a 56-day window) were
  not tried; the manager fixed the form.
- **No origin month after November 2026** was scored.

## Method

### Architecture (arm E0C)

- The inputs are the 11 ENS ensemble-mean columns of experiment 792's tables (`ghi_mean`,
  `temp_mean`, `wind_mean`, `relative_humidity`, `precipitation`, `pressure_surface`, `pl_mean`,
  `cell_mean`, `elevation_deg`, `azimuth_sin`, `azimuth_cos`) with `ghi_mean` multiplied by rho,
  `pl_mean` multiplied by PL(rho x ghi) / PL(ghi) (rho where PL(ghi) is 0), and `cell_mean` plus
  cell(rho x ghi) minus cell(ghi), where PL and cell are experiment 666's physics-lite power and
  Faiman cell temperature on the row's ensemble-mean irradiance, temperature, and wind.
- The network is experiment 745's mixture-density network: two hidden layers of 64 units, 3 Gaussian
  components around the physics-lite power, 11 output quantiles, as in experiments 666, 742, 791,
  and 795. It never sees rho.
- Weather for each row comes from the 00 UTC run at or before the forecast origin; rho reads only
  CAMS valid at least 2 days before the run and ENS runs before the run.

### Training regime

- Training rows are the daylight half-hours of the six farms, lead below 348 hours, whose valid time
  is before the refit minus 1 day and whose run is before the refit; targets are cleaned observed
  power over the capacity scale of experiment 666 (the 99.9th percentile of the 730 days before each
  refit).
- AdamW, negative log-likelihood, 20 epochs, early stopping on the 61 days before the one-day gap,
  seeds 310 to 319, 16 monthly refits from 2025-08-01 to 2026-11-01, each forecasting the runs of
  its own month. 160 fits and one known-answer fit took 0.98 GPU-process-hours on 2 processes.
- E0 and A2 are experiment 795's stored fits (A2 trained on 15-minute CAMS and ERA5), E0B and E0CB
  multiply every quantile by the trailing 28-day ratio of observed to forecast power.

### Measurement

- Scored rows are experiment 792's daylight half-hours (sun at least 5 degrees up) of the six farms
  on 00 UTC runs at refit age 0, origin months 2025-09 to 2026-11 (`row_set_id`
  `solar_origins_2025-09_to_2026-11_v1`), leads 12 to 347.5 hours.
- Intervals resample the four origin blocks of each month 20,000 times with one set of draws for
  every arm (RNG seed 797); deciding and control intervals are inflated by the square root of 4/3.
- The quantile tables of the seeds are averaged and sorted. The truth is cleaned observed power over
  the stored effective capacity.

## Files

- `ml-experiments/00797-solar-network-on-ens-irradiance-rescaled-to-cams/e00797_common.py`: paths,
  seeds, refits, rho's constants, and the failure guard.
- `e00797_inputs.py`: builds the rescaled input tables and `rho.parquet` from experiment 792's
  tables and the 15-minute CAMS.
- `e00797_solar_fit.py`: the monthly fit driver (workers, budget, claim, time log).
- `e00797_checks.py`: the look-ahead assertions, input checks, known-answer comparison, and verdict
  test.
- `e00797_score.py`: the scorer for both blocks and the verdict mapping.
- `e00797_phases.sh`: the launcher with the marker checks, GPU guard, and scopes.
- `post/e00797_charts.py`, `post/e00797_report.py`, `post/e00797_tables.py`: the figures, the
  printed report of every quoted number, and the markdown tables.
- `facts_dev.json` (beside this page): the development facts; `facts_confirm.json` stays in the data
  folder.
- Data under `data/ml-experiments/00797-solar-network-on-ens-irradiance-rescaled-to-cams/`:
  `inputs/` (read and written: six tables and `rho.parquet`), `fits/E0C/` (written: 160 quantile
  tables and loss histories), `models/E0C/` (written: network states), `known_answer/` (written),
  `scores/` (written: the facts files), `checks.json`, `time_log.csv`, `printed_report.txt` (the
  output of `post/e00797_report.py`), `run_log.txt` and `logs/` (launcher and worker logs),
  `review/` (markers), and `HANDOVER.md`. `inputs/rho.parquet` holds `init_time`, `band`, `rho`,
  `rows`, `first_valid`, and `last_valid`; each of the six input tables holds experiment 792's
  columns with `ghi_mean`, `pl_mean`, and `cell_mean` rescaled; each `fits/E0C/` table holds the 11
  quantile columns per row key.
- Experiment 795's `fits/E0` and `fits/A2` (read only; see its
  [write-up](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md)) under
  `data/ml-experiments/00795-*/`, experiment 792's input tables (see its
  [write-up](../00792-solar-network-extra-ens-weather-inputs/result.md)) under
  `data/ml-experiments/00792-*/`, the 15-minute CAMS files of experiment 795, and the code of
  experiments 666, 742, 745, 788, 791, 792, and 795.
