---
id: "00796"
slug: solar-a2-band-recalibration
title: >-
  Can the forecast ranges of the solar network trained on CAMS and ERA5 and fed ENS (arm A2) be
  recalibrated so that its CRPS is no worse than the ENS-trained network's (arm E0), with A2's median
  and autumn bias gain unchanged?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
status: planned
kind: other
date: 2026-12-13
size: >-
  Anything else, light tier. (1) Stores private Parquet tables of recalibrated quantiles per refit
  and a facts file; fits no network and uses no GPU (0 GPU-process-hours; about 1 CPU-process-hour
  planned). (2) Two candidate designs test the hypothesis (a borrowed band shape, A2W, and a
  trailing spread scaling, A2S); both are fixed here before any number is computed. (3) Spans
  code from experiments 666, 788, 792, and 795, imported unchanged. (4) Touches no serving path, no
  degradation rule, and no production package. (5) Changes no contract. Reviews: a fresh Opus
  review of this plan, a fresh Opus light-tier review of the new code and the reused-code diff (a
  verdict file ending PASS, no markers), a fresh Opus review of the write-up, the manager's audit,
  and a Sonnet prose review.
hypothesis: >-
  Replacing the 11 quantiles of A2 by quantiles with A2's median and a recalibrated spread gives a
  forecast whose daylight CRPS over the 14 origin months of block Y is no more than 0.10 points of
  capacity above that of E0, while the median, and with it the bias gain of experiment 795 (3.77
  points of capacity over the four autumn months), is unchanged. Two recalibrations are tested. A2W
  puts E0's offsets from E0's median around A2's median. A2S widens A2's own offsets by a factor
  found from A2's errors over the trailing 28 days, separately for the lower and upper halves and
  for each of 14 lead-day bands. The mechanism is that A2 trains on weather without forecast error
  and so produces bands that are too narrow (68% to 71% of observations inside its 5th to 95th
  percentile band, against 88% to 89% for E0).
prediction: >-
  Written before any score. H_x is CRPS(x) minus CRPS(E0), in points of capacity, positive when x is
  worse. The predictions are the brief's own expectation, copied. A2W: H over Y -0.15 (-0.35 to
  +0.05); H over Y10 -0.15 (-0.40 to +0.10); H over D -0.10 (-0.50 to +0.30); H over K -0.20 (-0.60
  to +0.20); share inside the 5th to 95th percentile band (inside90) over Y 87% to 89%; share above
  q99 about 2%; verdict `supported`. A2S: H over Y +0.05 (-0.15 to +0.25); H over Y10 +0.05 (-0.20
  to +0.30); H over D +0.10 (-0.30 to +0.50); H over K -0.10 (-0.50 to +0.30); inside90 over Y 86%
  to 90%; share above q99 about 1.5%; verdict `partly supported` or `supported`. Bias B and mean
  absolute error of A2W and A2S equal A2's to 1e-9. E0R (the scaling applied to E0) improves E0's
  CRPS by less than A2S improves A2's.
decision_rule: >-
  Written before any score. Rows, truth, and blocks are experiment 795's. Y: the 14 origin months
  2025-09 to 2026-10 without experiment 788's data gap. Y10: the 10 months of Y outside D. D:
  origin months 2025-09, 2025-10, 2026-09, 2026-10. K: runs 2026-11-01 to 2026-11-27, scored once,
  after the Y and D facts are committed. Deciding contrast per candidate x in {A2W, A2S}: H_x over Y,
  97.5% interval (Bonferroni across the two candidates), inflated by the square root of 4/3, 20,000
  resamples of the four origin blocks of each month, one set of draws for every arm, RNG seed 796.
  Non-inferiority margin +0.10 points of CRPS (1.4% of E0's 7.09 over Y; under a fifth of A2's
  harm of 0.56), kept by the manager. The mapping from results to a verdict for x is in "Verdict
  mapping" below; the experiment's verdict is the better of the two candidates'. Calibration
  conditions over Y, on point estimates: inside90 between 85% and 95%, and share above q99 at most
  2.5%.
benchmark: >-
  Arm E0 (trained and fed on ENS), arm A2 (trained on CAMS and ERA5, fed ENS), arm E0B (E0 with a
  trailing 28-day bias correction), all from experiment 795's stored quantile tables, seeds 310 to
  319. Descriptive: E0R (E0 with A2S's procedure), A2W-B (A2W with A2's trailing bias ratio), and a
  seed-split null of A2W.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight continuous ranked probability score (CRPS, twice the mean pinball loss over 11
  quantile levels) in points of stored effective capacity; with the bias statistic B, the mean
  absolute error (MAE) of the median, the q01, q05, q95, and q99 pinball losses, the share of
  observations above q99, inside90, and the share below q05.
---

**This page is the plan; the write-up replaces it after the run.**

## Question

We ask whether the forecast ranges of arm A2 (a solar neural network trained on CAMS and ERA5
estimates of past weather and fed the ENS forecast) can be recalibrated after the fact, so that A2's
continuous ranked probability score (CRPS) is no worse than that of arm E0 (the same network trained
and fed on ENS), while A2's median forecast is untouched. [Experiment
795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md) found A2's
autumn bias 3.77 points of capacity smaller than E0's, but A2's CRPS 0.56 points higher over 14
origin months, because A2's ranges are too narrow. A recalibration needs no new fit: every quantile
of both arms is stored per refit and seed, so the experiment is a CPU-only rescoring.

**Every block except K was scored before for A2 and E0, and the idea of widening A2's bands comes
from that result.** The two candidates and every setting below are fixed before any number for A2W
or A2S is computed. Block K (November 2026) is fresh for A2W and A2S only.

## Arms

Every arm is built from experiment 795's stored quantile tables (seeds 310 to 319, refits 2025-08-01
to 2026-11-01), seed-averaged and sorted exactly as `e00795_score.served` does. No network is
fitted.

- **E0** (trained on ENS, forecasts with ENS) and **A2** (trained on CAMS and ERA5, forecasts with
  ENS) are experiment 795's arms, unchanged.
- **A2W** (A2's median with E0's band shape, no parameters). For every row, each quantile is A2's
  median plus E0's offset from E0's median: `q_k(A2W) = q50(A2) + (q_k(E0) - q50(E0))`, then
  sorted, then clipped to 0 and the farm's new capacity. The mixture mean is `q50(A2) +
  (mean(E0) - q50(E0))`.
- **A2S** (A2 with a trailing spread scaling). For each run R and each lead-day band d (14 bands of
  24 hours, from leads 12 to 35.5 hours up to 324 to 347.5 hours), a factor `s_lo(R, d)` multiplies
  the offsets of q01, q05, q10, q25, and q40 from q50, and `s_hi(R, d)` those of q60, q75, q90, q95,
  and q99. Each factor is chosen from the grid 0.50, 0.55, ..., 4.00 (71 values) to minimise the
  summed pinball loss, in points of capacity, of its five quantiles (after clipping to 0 and the new
  capacity) over the half-hours of the six farms with the sun at least 5 degrees up, in band d, whose
  valid time lies in the window, from every stored A2 forecast. The window is the valid times from 27
  whole 12:00-to-12:00 UTC days ending 1 day before the origin (origin = R + 12 h). A band with under
  200 rows in the window gets factor 1.0. The result is sorted and clipped. The median is never
  scaled, and the mixture mean is A2's own. **The fast form:** the pinball loss of a stored row at a
  grid value does not depend on the origin, so the code computes it once per row and grid value,
  sums it by (12:00-to-12:00 valid day, band, side, grid value), and takes rolling sums over whole
  days.
- **E0B**, experiment 795's trailing 28-day bias correction of E0, printed beside the arms as the best
  production-ready forecast without new data.
- **Descriptive arms, which decide nothing:** E0R (A2S's procedure applied to E0); A2W-B (A2W
  multiplied by A2's trailing bias ratio from experiment 795); and the seed-split null of A2W (seeds
  310 to 314 against 315 to 319, both A2 and E0 split the same way).

**One deliberate difference from E0B's window.** E0B's window is inclusive at both ends, so it holds
one extra half-hour at 12:00 UTC compared with 27 whole days; A2S uses 27 whole days so that its
window is a whole number of days (the brief's fast form needs it). The deviation is disclosed and
affects the window of both candidates equally.

## Verdict mapping

Per candidate x, first match:

| Verdict for x | Condition |
|---|---|
| `invalid` | A look-ahead assertion fails, or q50 of x differs from q50 of A2 on any row by more than 1e-9 |
| `inconclusive` | A control fails: fewer than 3 non-empty blocks in a scored month, a missing stored table, or a known-answer check fails |
| `supported, gain` | The upper bound of H_x over Y is below 0, H_x over D is at most +0.10 (point), and both calibration conditions hold |
| `supported` | The upper bound of H_x over Y is below +0.10, H_x over D is at most +0.10 (point), and both calibration conditions hold |
| `partly supported` | The point estimate of H_x over Y is below +0.10, but the interval, the D condition, or a calibration condition fails (each failed one is named) |
| `not supported` | The point estimate of H_x over Y is at least +0.10 and the lower bound is not above +0.10 |
| `refuted` | The lower bound of H_x over Y is above +0.10 |

The experiment's verdict is the better of the two candidates' verdicts, in the order of the table,
and `best_arm` is that candidate (the lower point H_x over Y if both tie). A loss on K (the 95%
interval of H_x over K wholly above +0.10) demotes `supported` to `partly supported`, with the
reading "the bands do not carry to November 2026". The bias gain is experiment 795's by
construction and is not re-tested.

**Sign cases, written before any score.**

| Case | Reading |
|---|---|
| A2W and A2S both supported | Port A2S if its point H_x is within 0.05 of A2W's (one network fewer); otherwise the lower |
| A2W supported, A2S not | E0's spread carries information A2's recent errors do not |
| A2S supported, A2W not | E0's band is shaped around E0's own biased median and does not fit A2's |
| Both pass Y but fail D | The autumn months still need wider bands than a 28-day window learns |
| E0R improves on E0 by as much as A2S improves on A2 | The machinery, not A2, earns the gain; say so |

## Contrasts and statistics

- **Deciding (97.5%):** H_x = CRPS(x) - CRPS(E0) over Y, for x in {A2W, A2S}.
- **Supporting (95%):** H_x over Y10, D, and K; CRPS(x) - CRPS(E0B) over Y; CRPS(x) - CRPS(A2) over
  Y; the seed-split null of A2W over Y.
- **Printed for every arm and block:** B, MAE, CRPS, the q01, q05, q95, and q99 pinball losses, the
  share above q99, inside90 (the share with q05 <= observed <= q95), and below05. B and MAE of A2W
  and A2S must equal A2's to 1e-9.
- **Intervals:** experiment 795's bootstrap, unchanged except for the RNG seed (796): the four origin
  blocks of each month, 20,000 resamples, one set of draws for every arm, each draw's deviation
  inflated by the square root of 4/3, the uninflated interval printed beside it.

**Partial windows at the start.** For origins in 2025-09, the stored forecasts begin on 2025-08-01,
so the window of a long-lead band holds fewer rows (those bands may fall under 200 rows and take
factor 1.0). The write-up discloses this.

**Port advice.** The supporting contrast against E0B (CRPS of x minus CRPS of E0B over Y) enters the
port advice as follows: a candidate that passes but does not beat E0B on CRPS over Y is reported as
such, because E0B is the production-ready alternative without new data.

## Weather and errors at origin time only

- Every scored row's quantiles come from the stored table of its own refit month.
- A2S and E0R: for run R, every window row has a valid time at most R + 12 h - 1 day and a run before
  R + 12 h. The check recomputes the factors of examples (several runs and bands per origin month) by
  brute force from the stored rows with explicit time filters, asserts they equal the fast form's, and
  records the first and last valid time, the row count, and the factors.
- A2W reads only E0's and A2's quantiles of the same row keys, never observed power.
- A synthetic known answer: forecasts from a normal distribution of spread 1 against 200,000
  observations of spread 2 give the factor 2 on both sides, within 0.05. The brute-force check
  compares the loss at the fast form's factor with the brute-force minimum loss (tolerance 1e-9
  relative), not the factors, and the lead band is computed in integer minutes.
- Known answers against experiment 795: rebuilding E0, A2, and E0B reproduces `facts_dev.json` B,
  MAE, and CRPS for D and Y to 0.001 points.

## Standing practices followed

New code passes `ty check` without a `# ty: ignore`; the folder joins the `ty` include list. No
fit, so no seeds, models, or loss plots (loss plot left out: no model is fitted). Cleaned data and
the D15 and D18 cut are inherited from experiment 795's rows. Example forecast charts use privately
drawn labels and no calendar dates. Per-phase time log, CPU-process-hours warn line 2 and stop line 3.
Expected peak memory: the stored rows are about 0.7 million per arm and refit month set; the scorer
loads one table set of about 12 tables of that size, under 8 GB, and runs in a scope capped at 16 GB.
No look-ahead other than the origin-time rules above.

## What was not done

No refit, no ENS-spread input to the network, and no prospective month beyond experiment 795's
November 2026 runs.
