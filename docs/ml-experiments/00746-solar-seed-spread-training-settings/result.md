---
id: "00746"
slug: solar-seed-spread-training-settings
title: >-
  Do a decaying learning rate or an average of the weights make retrained solar networks agree more
  closely, without making the forecast worse?
theme: generator-forecasting
also_relevant_to:
  - retraining-and-training-history
status: planned
kind: other
date: 2026-12-04
size: >-
  Anything else. (1) Stores private per-seed quantile tables, fitted-network state files, and
  per-epoch loss histories in the data folder only. (2) More than one design would test the
  hypothesis (stochastic weight averaging in place of an exponential moving average of the
  weights, a linear in place of a cosine decay, a full factorial design); this plan records several
  arms from each training run and tests three primary arms. (3) Imports experiment 742's and
  experiment 666's solar code, and copies experiment 745's step statistic; spans no code whose
  callers need a search. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract. Reviews, all Opus as the brief asks: a plan review, a code review, a second code review
  of the fixed code before the full run, a smoke test, a review of the write-up against the printed
  report, an audit if a trigger fires, and a prose review.
hypothesis: >-
  The seed-to-seed spread of the solar network PLP's daylight CRPS comes mostly from two features
  of the current recipe: the learning rate stays at 2e-3 to the last step, so the final weights
  keep moving, and the stored weights are those of the epoch with the lowest loss on a 61-day
  stopping window, whose loss changes by 0.02 to 0.04 nats from one epoch to the next. A learning
  rate that decays to near zero, an exponential moving average of the weights, or both, shrink the
  standard deviation across seeds of single-seed daylight CRPS, and make the seeds' forecasts
  agree more closely, without making the forecast worse.
prediction: >-
  Written before any fit. Arm B (the current recipe) has a seed standard deviation of single-seed
  daylight CRPS of about 0.03 points of capacity, as experiment 743's arm I had (0.031 over ten
  seeds). Ratios R of each primary arm's seed standard deviation to arm B's: E (moving average,
  best epoch) about 0.7 (0.5 to 1.0); CL (cosine decay, last epoch) about 0.7 (0.5 to 1.0); K
  (cosine decay and moving average, last epoch) about 0.5 (0.3 to 0.8). The disagreement ratio Q
  (mean across rows of the seeds' standard deviation of q50, over arm B's) is about 0.6 for E and
  CL and 0.4 for K. Changes D in the twenty-seed served daylight CRPS against arm B: D_E about 0.00
  (-0.01 to +0.01), D_CL about +0.01 (-0.01 to +0.03), D_K about 0.00 (-0.02 to +0.02); the changes
  in mean single-seed CRPS are about 0.01 lower than these, because a narrower spread of seeds
  leaves less for averaging to remove. Descriptive arms: L (last epoch, constant rate) R about 1.1;
  S8 (8-epoch cosine) R about 0.6; G (batch 8,192) R about 0.9. The window-edge step statistic of
  the served forecast moves by less than 0.05 points of capacity in every arm. Power, stated
  before the run: with forty unpaired seeds the standard error of log R is about 0.16, so a 99.2%
  interval excludes 1 only when the observed R is below about 0.67; pairing the arms by seed
  narrows the interval by the correlation of the arms' per-seed CRPS, which is unknown. Predicted
  verdict: `supported` through arm K, with `partly supported` (the disagreement ratio Q shrinks but
  the interval of R includes 1) about as likely.
decision_rule: >-
  Headline rows: daylight half-hours (sun above the horizon at the half-hour's midpoint) with valid
  time from 2025-11-01 to before 2026-07-01, forecast by the refits of 2025-11-01, 2026-02-01, and
  2026-05-01. Seeds 0 to 39 for the two primary training runs, 0 to 19 for the others, all at each
  refit. A seed's forecast is its three refits' quantiles, sorted within the row, with the night
  set to zero. Primary arms: E, CL, and K, each compared with arm B. R_a is the standard deviation
  (ddof 1) across seeds of single-seed daylight CRPS on the headline rows, arm a over arm B. Q_a is
  the root-mean-square seed standard deviation of q50 (the square root of the mean over headline
  rows of the variance across seeds, ddof 1, of q50), arm a over arm B; the root-mean-square form
  can be rebuilt in each resample from per-block sums, and the ratio of plain mean standard
  deviations is printed beside it without an interval. D_a
  is the daylight CRPS of arm a's twenty-seed served forecast (seeds 0 to 19; mean of the seeds'
  quantiles, level by level, sorted, night zero) minus arm B's; d_a is the same change in mean
  single-seed daylight CRPS. Intervals: 20,000 resamples, each drawing 14-day blocks of origins
  with replacement and one set of seed indices (from seeds 0 to 39) with replacement, the same
  blocks and the same seed indices for every arm, because seed k gives every arm the same initial
  weights and batch order; per-seed and per-block loss sums are computed once, and each resample
  combines them. For D_a, 2,000 draws of twenty seed indices from seeds 0 to 19, the same indices in
  arm a and arm B, are averaged into served forecasts once, and each block resample is paired with
  one of those draws at random, as in experiment 745. Intervals are bias-corrected and accelerated
  (BCa, with the acceleration from a jackknife over the seeds each statistic uses),
  on the log scale for R_a and Q_a, two-sided at 1 - 0.05/3 (Bonferroni over the three primary
  arms). An arm shrinks the spread when the upper end of R_a's interval is below 1. An arm is not
  worse when the upper ends of both D_a's and d_a's intervals are below +0.03 points of capacity
  (M, the margin the maintainer chose for this network in experiment 745). The smallest spread
  reduction worth porting is any reduction whose interval excludes no change, because a
  learning-rate schedule or a weight average is a few lines in the training loop and adds no
  model, input, or pipeline step. The verdict is the first match: (a) `supported` if at least one
  primary arm shrinks the spread and is not worse; (b) `partly supported` if at least one primary
  arm shrinks the spread but is not shown not worse, or is not worse and has the upper end of
  Q_a's interval below 1; (c) `refuted` if, for every primary arm, the lower ends of both R_a's
  and Q_a's intervals are 0.8 or more; (d) `inconclusive` otherwise. A primary arm whose R_a
  interval lies wholly above 1 is reported as increasing the spread. Descriptive arms (L, EL, C,
  S8, LR5, G), the 3-seed served forecast (seeds 0 to 2, the count the solar backtest ships), the
  5-seed served forecasts, the Pitman-Morgan test of equal variance in paired samples, and the step
  statistic decide nothing and are reported beside the decision.
benchmark: >-
  Arm B: experiment 742's arm IX recipe and inputs (experiment 666's network PLP, AdamW at a
  constant learning rate of 2e-3, weight decay 1e-4, batch 2,048, 20 epochs, the epoch with the
  lowest stopping-window loss kept), refitted here with seeds 0 to 39. Seeds 0 to 2 must reproduce
  experiment 742's stored arm IX fits (the reproducibility gate in "Design"). The climatology of
  experiment 742's scorer, repeated once per seed, for the skill score and as the reference row.
row_set_id: year_backtest_2025-11_to_2026-10_v1
metric: >-
  Seed standard deviation of single-seed daylight CRPS (points of capacity), the seeds' mean
  standard deviation of q50, the mean single-seed daylight CRPS, the daylight CRPS of the 3-seed,
  5-seed, and 20-seed served forecasts, the normalised MAE of the median (single-seed mean and
  standard deviation, and served), q01, q05, q95, and q99 coverage and pinball loss of the served
  forecast, the skill score against climatology, and experiment 745's window-edge step statistic
  at q50.
---

**Status: planned.** This page is the plan. The write-up replaces it when the run finishes.

## The question

**Retraining the solar network with a different random seed moves its score by about as much as the
recipe changes we try to test.** The solar network PLP forecasts six metered solar farms from the
European Centre for Medium-Range Weather Forecasts (ECMWF) 51-member ensemble (ENS). In [experiment
743](../00743-solar-backtest-with-mean-preserving-spline-cloudiness/result.md), one seed's daylight
continuous ranked probability score (CRPS) had a standard deviation of 0.031 points of capacity
across ten seeds, against a CRPS of about 2.69. A recipe change worth 0.02 points therefore needs
twenty seeds per arm before an interval can separate the change from retraining noise. This
experiment asks whether a different training procedure would make networks trained from different
seeds agree more closely, without making the forecast worse.

**The stored loss histories point at two causes.** In the ten-seed fits of experiment 743's arm I,
the training loss still falls at epoch 20, while the loss on the 61-day stopping window flattens by
epoch 3 to 6 and then changes by 0.02 to 0.04 nats from one epoch to the next. The kept epoch, the
one with the lowest stopping-window loss, ranged from 3 to 15 across seeds and refits. At the
2026-05-01 refit the stopping-window loss rises after epoch 6 to 10. The learning rate stays at 2e-3
throughout, so the final weights keep moving.

## Design

**Five training runs, each recorded as one or more arms.** Every run trains experiment 666's network
PLP on experiment 742's arm IX inputs, with the same rows, standardisation, stopping window, refits,
and seeds. A run that tracks a moving average of the weights stores up to four sets of weights per
fit: the raw weights at the best and at the last epoch, and the averaged weights at the best and at
the last epoch. Arms that share a run share the training trajectory of each seed, so their
differences measure only the weights kept.

| Run | Learning rate | Batch | Epochs | Seeds | Arms recorded |
|---|---|---|---|---|---|
| Constant | 2e-3, constant | 2,048 | 20 | 0 to 39 | B (raw, best epoch), L (raw, last), E (averaged, best), EL (averaged, last) |
| Cosine | Cosine decay per step from 2e-3 to 2e-5 at the last step | 2,048 | 20 | 0 to 39 | C (raw, best), CL (raw, last), K (averaged, last) |
| Short cosine | Cosine decay as above, over 8 epochs | 2,048 | 8 | 0 to 19 | S8 (raw, last) |
| Low rate | 5e-4, constant | 2,048 | 20 | 0 to 19 | LR5 (raw, best) |
| Large batch | 4e-3, constant (square-root scaling) | 8,192 | 80 | 0 to 19 | G (raw, best) |

- **Primary arms.** E, CL, and K, each against B, decide the verdict. They are the decay alone, the
  average alone, and both, each in the form a user of the setting would ship (a decayed schedule ends
  at its last epoch). Every other arm is descriptive.
- **The moving average.** The exponential moving average of the parameters has a decay of 0.9995 per
  step. About 710 to 890 steps make an epoch at batch 2,048 (1.45 to 1.81 million training rows,
  counted at the three refits), so the average spans about 2.3 to 2.8 epochs. It starts from the weights at the end of epoch 1, so the initial
  weights never enter it. The network has no batch-normalisation buffers, so the parameters are the
  whole state. Each epoch's stopping-window loss is computed on the raw and on the averaged weights.
- **Arm G** runs 80 epochs at batch 8,192, which matches arm B's number of optimiser steps, so the
  batch size changes the gradient noise without changing how long the network trains.
- **Why these settings.** A decaying learning rate ([Loshchilov and Hutter
  (2017)](https://doi.org/10.48550/arXiv.1608.03983)) and an average of the weights along the
  trajectory ([Polyak and Juditsky (1992)](https://doi.org/10.1137/0330046); [Izmailov et al.
  (2018)](https://doi.org/10.48550/arXiv.1803.05407)) both damp the final movement of the weights. The
  8-epoch cosine run ends where the stopping-window loss flattens, so it avoids the overfitting that
  a last-epoch arm of 20 epochs carries at the 2026-05-01 refit. The low-rate run tests a smaller
  step size without a schedule.
- **Not tested.** Longer training, because the stopping-window loss flattens by epoch 6. Dropout,
  because the network has none. Stochastic weight averaging, which the moving average stands for.

**Fits.** Three refits (2025-11-01, 2026-02-01, and 2026-05-01) make 420 fits: 120 each for the
constant and cosine runs, and 60 each for the other three. The refit of 2026-08-01 is left out,
because it forecasts only origins from 2026-08-01, after the headline rows end. That refit is also
where the stopping-window loss rose most and the best epoch was 3 to 5, so the last-epoch arms'
results may not carry over to it. Experiment 743's fits took 28 to 39 s each on the GPU, and the
8-epoch run is shorter, so the fits need about 4 GPU-process-hours. They run as two processes on the
manager's slot (cores 8 to 15, two GPU processes of at most 12 GB). The run stops between fits and
asks the manager if the time log passes 6 GPU-process-hours. Amended during the run, before any
score: the gate's fits took 50 to 76 s each, so the 420 fits project to about 6.8 GPU-process-hours,
and the manager raised the stop to 7.5 GPU-process-hours with the same two processes.

**Reproducibility gate.** The constant run, with seeds 0 to 2, must give experiment 742's stored arm
IX quantiles for arm B at the three refits to within 1e-5 of capacity at every row, or the
difference must be explained before any other fit runs. The gate runs with the moving-average
bookkeeping and the extra evaluations switched on, and that bookkeeping draws no random numbers, so
arm B's trajectory is the one the old loop followed. A failure means the new training loop is not
the recipe it claims to be.

**Scoring.** Each seed's forecast is scored with experiment 742's scorer functions on the headline
rows, against cleaned observed power, in points of capacity. The page reports, for every arm: the
standard deviation across seeds of single-seed CRPS and the seed standard deviation of q50 (with
intervals for the primary arms), the mean single-seed CRPS, the CRPS of the 3-seed, four 5-seed, and
the 20-seed served forecasts, the normalised mean absolute error (MAE) of the median, q01, q05, q95,
and q99 coverage and pinball loss, the skill score against climatology, the correlation of per-seed
CRPS between arms, and the Pitman-Morgan test as a sensitivity row. The step statistic is experiment
745's edge step excess `Ef_S_edge` at q50 (the forecast's step statistic at window-edge clock times
minus its mean at control clock times), reported beside the same excess of observed power on the
same knots and the difference of the two, copied from `e00745_kinks.py` at commit
`2a8cc12f2` with the source named in the copy, on each arm's 20-seed served forecast and on single
seeds.

**Standing practices.**

- **Refits.** The solar network refits every three months, as in experiments 666, 742, and 743, and
  every arm shares the schedule, so the monthly-refit rule does not apply.
- **Data.** The training target is experiment 666's stored cleaned power, as in experiment 742. No
  Primary is involved, so the D15 and D18 cut does not apply.
- **Leakage.** Every input comes from the 00 UTC ENS run of the origin's own day, as in experiment
  742. The new fit script asserts that no training or stopping-window row has a valid time at or
  after the refit, and a test checks that assertion on the new code path.
- **Storage.** Every fitted network is saved as a state file with its standardiser, and every fit's
  per-epoch training loss and stopping-window losses (raw and averaged) are saved beside it.
- **Memory and time.** Scoring streams one arm at a time; the expected peak is under 8 GB (forty
  seeds of about 500,000 headline rows and 11 quantiles in float32 is 0.9 GB per arm). Every phase
  writes a line to the time log with its device, start, and end.
- **Plots.** The page will show the training and stopping-window losses of one refit and three seeds
  per arm, with the stored epoch marked and both the raw and the averaged weights' losses for the
  averaged arms; a strip plot of per-seed CRPS per arm; a fan of the seeds' q50 over one day per arm;
  and a day-ahead forecast and a 14-day forecast against observed power. The six solar farms appear
  only as Solar A to F, with no name, identifier, capacity, or coordinate.
- **Not reported.** The avoidable-curtailment cost needs a node and its generators. This experiment
  asks about retraining noise of one generator network, so the page reports the tails instead.

**Advice followed.** Report the seed spread and an interval that includes refit noise (experiment
743, retraining noise). Pair seed k across arms that share its initial weights; experiment 743 found
that pairing carried no information, but its two arms had different inputs.

## Files

- `ml-experiments/00746-solar-seed-spread-training-settings/`: the code (to be written).
- `data/ml-experiments/00746-solar-seed-spread-training-settings/`: fits, network states, loss
  histories, scores, and the time log (private).
- `data/ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/solar_inputs/IX/`: arm IX
  inputs, read only.
