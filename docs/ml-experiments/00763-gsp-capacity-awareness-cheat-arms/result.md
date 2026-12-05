---
id: "00763"
slug: gsp-capacity-awareness-cheat-arms
title: >-
  Does telling the grid supply point neural network how much solar capacity sits behind each grid
  supply point lower its forecast error, beyond what a plain time trend gives?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: planned
kind: other
size: >-
  Anything else, not simple. (1) It stores about 6 GB of fitted networks and forecasts; (2) more
  than one design is defensible (an input channel, a capacity-scaled solar branch, a longer
  window); (3) it patches experiment 753's and 755's reviewed training code, whose callers cannot be
  named without searching; (4) it touches no serving path and no degradation rule; (5) it changes no
  contract. The manager's brief sets the reviews: Opus for planning and every review, Sonnet for code
  and the write-up.
hypothesis: >-
  The lag-enabled mixture-density neural network of experiment 740 (arm R) forecasts net demand at
  Bicker Fen 132kV (series 28) better at leads up to 5 days when it receives the solar capacity
  behind the grid supply point as an input, because the unmetered solar there grew from about 113 to
  about 297 MWp (megawatts peak, DC) and the network otherwise infers the growth only from its power
  lags, its monthly output offsets, and its recency weighting. The first test is a "cheat": the
  capacity is PV_Live's latest revision, which looks ahead of every forecast origin.
prediction: >-
  Written before any fit. At series 28, leads above 0 and up to 120 hours, development months, the
  capacity input (arm Ca) lowers the 13-level CRPS by less than 0.05 points of capacity against its
  time-trend placebo (arm Ta), because the stage 1 monthly offsets and the power lags already carry
  most level shifts; the capacity-scaled solar branch (arm Cb) has a point estimate at or below its
  placebo's (arm Tb). The expected verdict is inconclusive or small gain. The minimum detectable
  effect is about 0.06 to 0.09 points, so a gain at the 0.05 threshold may be undetectable.
decision_rule: >-
  Two counted contrasts at series 28 (13-level CRPS of the 10-seed quantile average, points of
  capacity, leads above 0 and up to 120 hours, development months, paired by seed): Q1 = Ca minus Ta
  and Q2 = Cb minus Tb. Interval: point plus or minus 2.2414 times the square root of the
  month-block bootstrap variance plus the delete-one-seed jackknife variance (97.5%, Bonferroni
  over 2). A contrast is supported if its upper bound is below 0 and at least 7 of 10 seed pairs are
  below 0, and refuted if its lower bound is at or above 0. For an arm A in {Ca, Cb} with placebo T,
  G(A) = A minus RL at series 28 on the same rows (reported with the same interval, not counted).
  A cheat arm shows an IMPROVEMENT, which alone unlocks the as-of arm Cd and its fetch, if its
  placebo contrast (Q1 for Ca, Q2 for Cb) is supported and G(A) has a point estimate at or below
  -0.05 points. The threshold is 0.05 because adopting the capacity input in production adds a
  daily input and an as-of data feed. Cd is built on the improving arm (the arm with the lower
  G(A) if both improve) and its control is RL. Verdicts: supported if an improvement exists and
  Cd minus RL has an upper bound below 0 and a point estimate at or below half of G(A); partly
  supported if an improvement exists and Cd was not run or fails that condition; small gain if Q1 or
  Q2 is supported with no improvement; refuted if neither Q1 nor Q2 is supported, and both lower
  bounds are above -0.05; inconclusive otherwise. A gain at the 0.05 threshold is detectable only if
  it is near 0.08 or larger. Phase A numbers are interim and change no arm, threshold, or trigger
  of phase B. The sealed block (origins 2026-07 to 2026-11) is scored once after the development
  verdict is committed, and can veto a port but cannot create one.
benchmark: >-
  RL (experiment 751's R3L in the interim pilot, experiment 760's RL in the full design), plus
  month-by-half-hour climatology, the manual heuristic, and experiment 757's constant-scaling arm as
  context.
row_set_id: gsp_development_2025_11_to_2026_06_daily_12utc_interim
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels, plus the normalised MAE of the median,
  tail coverage and pinball loss, and strata defined by the forecast.
date: 2026-12-05
production_status: not-for-production
---

**This page is the plan, committed before any fit.** It will be rewritten as the write-up when the
fits finish.

## Question

**Does the forecast of net demand at the two grid supply points improve when the neural network is
told the solar capacity behind each point, beyond what a plain upward time trend gives?** Bicker
Fen 132kV (series 28) and Walpole 132kV (series 27) have large unmetered solar capacity that grew
in steps, for example +70 MWp at Bicker Fen on 2025-01-30. The experiment feeds PV_Live's
`capacity_mwp` (DC) to the network as an input, in addition to the substation-ID embedding.

## Cheat first

**Every number for arm Ca or Cb is an optimistic bound, because each capacity value is PV_Live's
latest revision, last updated between 2026-05-07 and 2026-10-15, so it looks ahead of every
forecast origin.** The page will say so wherever it quotes a
number. The look-ahead has four parts: the revision date, PV_Live's back-dated attribution of
steps, a step after the cut-off inside a test month (fold 2025-01), and no look-ahead in readings,
weather, or lags (experiment 740's origin test). The capacity is read at the origin, not the valid
time, and is held fixed over the 14-day horizon. The as-of arm Cd (the capacity first published at
or before each origin) runs only if a cheat arm shows an improvement; the free fetch is not made
otherwise.

## Arms and run order

- **RL:** the control, experiment 751's R3L (interim) and experiment 760's RL (full design).
- **Ca0:** known-answer gate; Ca's code with the capacity weights pinned to zero.
- **Ca (first to run):** the standardised capacity as one more input to the weather encoder, the
  date-time encoder, and the mixer, with zero-initialised weights held outside the frozen encoders.
- **Ta:** the placebo for Ca, a straight line in time from the capacity at the start of the stage 2
  window to the capacity at the cut-off. Ta has the same start and end capacity as Ca, so Q1 tests
  the timing and shape of the steps, not the level.
- **Cb and Tb:** a small solar branch (the capacity ratio times a function of forecast shortwave and
  cosine zenith, output layer starting at zero), and its endpoint-matched time-line placebo.
- **Longer history:** the maintainer's request for a window back to 2020 is answered by RL's own
  stage 2 window, which already starts on 2021-10-01. PV_Live shows both points flat until 2022-08,
  so a start in 2020 adds a flat stretch and no growth, and a start after 2021-10 would only shorten
  RL. The question of a history back to 2020-10-15, the first ensemble run, belongs to experiment 760
  (extended folds, arm R family), and is not tested here.
- **Cd:** the as-of arm, conditional as above. **Context only:** experiment 755's SL and SQ and
  experiment 757's constant scaling K are reported, not refitted.

## Phases

- **Phase A (interim pilot):** Ca and Ta on the stored stage 1 networks of experiment 750 (the
  10-seed arm R of the GSP network), 12 folds, scored on the 8 development months 2025-11 to
  2026-06, labelled interim. Control: experiment 751's R3L (arm R with stage 2 on the long ENS
  window); the stage 3 rows of R3L may truncate at folds 2025-11 to 2026-03, which the page
  checks. Phase A fits are reused in phase B only if experiment 760's stage 1 states are
  byte-identical to experiment 750's.
- **Phase B (after experiment 760 stores its arm R stage 1 states):** all arms on 25 folds
  (2024-11 to 2026-11); 20 development folds, 5 sealed. Readings end on 2026-11-06 and PV_Live on
  2026-10-14, so fold 2026-11 scores about 6 days and its capacity is a held value; the sealed
  block carries that limit.

## Weather input

Every arm reads the ensemble-mean and ensemble-spread weather summaries that experiments 750, 751,
and 760 built. Experiment 760 reports that these summaries are probably step-held (shortwave
unchanged between half-hours in 64% of rows), so every arm inherits step-held weather. The paired
contrasts share the same inputs, so the contrasts between arms are comparable. Absolute scores
against arms fitted on smooth inputs are not.

## Strata

**Sunny half-hours are defined by the forecast:** the top decile, per series, of the forecast
ENS-mean shortwave at the valid time, and the top decile of the forecast clear-sky index. The
thresholds are shared by every arm. The old stratum, the top decile of PV_Live's observed load
factor, is always reported beside them as descriptive. It is retired from later headlines if the
error of the median in the forecast stratum is under half of the error in the outcome stratum.

## Compute and storage

- Phase A used 1.15 GPU-process-hours. Phase B (Ca, Ta, Cb, Tb on 25 folds) is projected at about
  4.6, so about 5.8 in total, up to 7 with conditional arms; stop line 9.0.
- Phase A stored 3.8 GB. Phase B prunes the assembled variants and the 11-level forecasts after each
  readout, which leaves about 0.6 GB per arm; `/mnt/data` has about 165 GB free.
- One GPU process at 12 GB, cores 12 to 15, monthly refits, seeds 0 to 9, cleaned data.

## Reported measures

Beside CRPS the page reports the normalised MAE of the median, tail coverage and pinball loss, and
the threshold-weighted CRPS (twCRPS). The twCRPS clips below at each series' 90th percentile of the
cleaned readings of 2024-11-01 to 2025-11-01 (the upper, demand tail, counted as pre-registered), and
a reported-only lower-tail twCRPS clips above the 10th percentile. The lower tail is where solar
output lowers net demand.

## Controls and gates

Known-answer gate (Ca0 equals the control within 1e-3 of capacity), hidden-power gate (fails above
1e-3 and warns above 1e-5, because GPU run-to-run noise is not controlled), origin tests for every
input including the capacity lookup, a bug stop if the capacity weights stay zero, the climatology
rule, and a time-trend placebo.

A timing slice reads folds 2025-02 to 2025-06 against
2024-11 to 2025-01 around the 2025-01-30 step.

## Development verdict

**The development verdict is inconclusive: neither capacity-aware arm beat its placebo.** The
verdict covers the 20 development folds, 2024-11 to 2026-06, and was committed before the sealed
block (folds 2026-07 to 2026-11) was scored. CRPS is in points of effective capacity, and a
negative contrast means the capacity-aware arm is better.

| Contrast | Series 28 (Bicker Fen) | Series 27 (Walpole) |
|---|---|---|
| Q1: Ca minus Ta (capacity input against time-trend placebo) | -0.043 (-0.251 to +0.165) | +0.269 (-0.099 to +0.636) |
| Q2: Cb minus Tb (ratio correction against its placebo) | -0.002 (-0.030 to +0.026) | -0.001 (-0.008 to +0.006) |
| G_Ca: Ca minus RL (gap to the control) | +0.050 (-0.180 to +0.280) | +0.476 (-0.177 to +1.129) |
| G_Cb: Cb minus RL (gap to the control) | -0.047 (-0.116 to +0.022) | +0.017 (-0.036 to +0.069) |

Every interval spans zero, so no arm met the improvement rule (the placebo contrast supported and
G at or below -0.05). The as-of capacity arm Cd and its fetch therefore stay unrun.

## Method and Files

To be written with the results.
