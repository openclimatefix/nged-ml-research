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
status: planned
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
  gain has to pay for a new production data source. No-harm limit on the mean absolute error: its
  contrast on D, MAE(E0) minus MAE(E0C), has a point estimate of at least -0.20 points. Harm guard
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
---

*Plan, written before any fit. The sections of the finished write-up replace this text.*

## The question and the arms

**Experiment 795 left two arms that each fix half of the problem.** Arm A2 (trained on CAMS and
ERA5, fed ENS) cut the autumn bias but made the forecast bands too narrow. Arm E0B (E0 times a
trailing 28-day ratio of observed to forecast power) got about half of A2's bias gain with no new
data. This experiment tests a third design that keeps ENS inputs, so the network still sees the
forecast error of a 10-day ENS forecast, but removes the slowly drifting level difference between
ENS and CAMS before the network sees the inputs, in training and at forecast time.

- **E0C (candidate, new fits).** For every row of run R and lead-day band d, `ghi_mean` is
  multiplied by rho(R, d), the sum of CAMS half-hour irradiance over the sum of ENS `ghi_mean`, over
  the six farms' half-hours with the sun at least 5 degrees up whose lead-day band is d and whose
  valid time lies from 30 days to 2 days before R. rho is clipped to 0.70 to 1.30 and set to 1.0
  when the window holds under 200 rows. `pl_mean` and `cell_mean` are rescaled with experiment
  666's physics-lite function so the three columns stay consistent. The network never sees rho.
- **E0, A2, E0B (stored, from experiment 795).** The control, the reference for the bands, and the
  control for a level effect.
- **E0CB** (E0C with the 28-day correction) and the **seed-split null** are descriptive.

Every fitted arm uses experiment 795's network and training regime unchanged, with seeds 310 to 319
as in experiment 795's E0, so every contrast with E0 is paired by seed.

## Verdict mapping, written before any fit

The first matching row applies.

| Verdict | Condition |
|---|---|
| `invalid` | Leakage: a training or forecast row's rho reads CAMS valid less than 2 days before its run, or an ENS run at or after its run; a training row after the cutoff |
| `inconclusive` | A control fails (a look-ahead assertion, the rho = 1 known-answer refit), fewer than 3 non-empty blocks in a scored month, fewer than 3 finished seeds at a refit, or the stop line reached before every deciding fit exists |
| `refuted` | The D bias contrast is a loss (interval wholly below zero) |
| `supported` | The D bias contrast is a gain of at least 1.0 points; the D MAE contrast is at least -0.20; the harm guard passes; the bias contrast is positive (point) in both autumns; the K bias contrast is not a loss; E0C beats E0B on the D bias contrast (the 95% inflated interval of B(E0B) minus B(E0C) lies above zero); the D bias contrast is positive in at least 8 of 10 seeds |
| `small gain` | Every condition of `supported` except the 1.0 bar |
| `partly supported` | A gain on the D bias contrast, another condition of `supported` fails, and K is not a loss; the page names each failed condition |
| `not supported` | The D bias contrast is not a gain, or a D gain is contradicted by a loss on the K bias contrast |

The last row makes a D gain with a K loss `not supported`, so the K-loss test comes before `partly
supported` in the code, as in experiment 795's scorer.

| Sign case | Reading |
|---|---|
| E0C beats E0 on bias and passes the CRPS guard | The level drift, not the missing forecast error, was E0's autumn problem; E0C is the candidate to port in place of A2 |
| E0C ties E0 on bias | The network re-learns the old level from its training rows, or rho does not track the drift |
| E0C beats E0 in year 2 and loses in year 1 | rho tracks a weather regime rather than a product drift (experiment 794's caution) |
| E0C passes the guard but E0B ties it on bias | A power-based correction needs no CAMS; prefer E0B |
| E0C and A2 tie on bias, E0C better on CRPS | Port E0C ahead of A2 |

## Standing practices

The experiment follows every standing practice of the `ml-experiment` skill: cleaned data (the
inputs are experiment 792's), monthly refits, saved network states and loss histories, the
per-phase time log with a stop line, a real-device smoke test, the weather-at-origin-time
assertions of `e00797_checks.py` row by row with one printed example per block, the median minus the
mean forecast, tails and coverage, anonymised example forecasts, streamed scoring, and a draft
pull request. No synthetic data is simulated, so no synthetic-world gallery applies. The experiment
departs from none of the earlier `advice` items it read; it follows the items of experiments 791,
792, and 795 on the paired seeds, the 1.0 point bar, and the E0B control.

## Intervals, dropped arm, and diagnostics

- **Which intervals are inflated.** The deciding interval (97.5%) and the control intervals (95%)
  of the D contrasts are inflated by the square root of 4/3. The harm-guard, K, per-autumn, and band
  intervals are the 95% intervals of the same draws, also inflated, with the uninflated interval
  printed beside each. With four month-blocks per month the smallest bias gain the design can
  decide is about 2 points, so `small gain` is practically out of reach.
- **Pre-fit decision of 2026-12-13 (manager): E0C has to beat E0B.** The experiment claims that E0C
  cuts the bias more than E0B, so `supported` and `small gain` need the 95% inflated interval of
  B(E0B) minus B(E0C) on D to lie above zero. A tie with E0B reads `partly supported` ("gain, but
  E0B gets as much"), which matches the sign case "prefer E0B".
- **Arm E0F (E0's saved networks fed E0C's inputs) is not run.** Loading the saved network states
  would take engineering time that the 2026-12-14 deadline does not allow, and the brief allows
  dropping the arm; the sign case that needs E0F is therefore not decidable here.
- **Diagnostics.** rho by month for lead days 1, 4, 7, and 14; the bias of the median by lead-day
  band; the reliability diagram over Y; leave-one-farm-out ranges of the D bias contrast (counts and
  ranges only); the median minus the mean forecast; example forecasts for one anonymised farm.
- **Partial rho windows.** In April and May 2024 the 200-row floor leaves some training run-bands
  with rho = 1 or with a window of only a few days; the page reports their count.

## Compute

- **GPU:** 160 fits plus 1 known-answer fit at experiment 795's 21.8 s per E0 fit is about 1.0
  GPU-process-hour; the plan allows 1.2, warns at 2, and stops at 3. At most 2 fit processes run
  for this experiment, on cores 14-15 and 16-17 (the third slot, 18-19, stays free).
- **Memory:** each fit process runs in a scope capped at 12 GB; the scorer streams one refit at a
  time and runs in a scope capped at 12 GB (expected peak under 6 GB from the stored table widths).
- **CPU:** warn at 2 and stop at 3 CPU-process-hours; the inputs take under 1 CPU-minute and
  the checks about 1 minute; scoring is expected to
  take under 0.5 CPU-process-hours.
