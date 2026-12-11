---
id: "00784"
slug: wind-idle-mask-monthly-refit-and-masked-training
title: >-
  Can the idle mask of the three metered wind farms be rebuilt at every monthly refit, and does
  training the wind forecast on masked power improve it?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
status: finished
kind: other
size: >-
  complex. Stored: a rebuilt ERA5 handover file, per-refit mask tables, one fitted network per refit,
  arm, and seed, and scored quantiles, all under
  data/ml-experiments/00784-wind-idle-mask-monthly-refit-and-masked-training/ only. Serving path:
  not touched. Degradation rule: not touched. Designs: more than one is defensible (set the idle
  target to zero, or drop the rows; which detector builds the mask), so the plan fixes the arms and
  the detector before any score is read. Callers: this folder's scripts, which import experiment
  666's and experiment 745's wind fit and experiment 210's and experiment 431's mask and texture
  code, and call no reviewed module beyond `studies.*`. The fit code is new, so the review gate is
  the full tier.
hypothesis: >-
  The maintainer prefers a wind forecast that gives zero power when the turbines are idle. H1: a
  wind network trained with idle half-hours set to zero (arm Z) scores better on the cleaned-zero
  rows than the same network trained on raw power (arm R), without scoring worse on the half-hours
  that are not idle. H2: an idle mask rebuilt at each monthly refit, from data available at that
  refit, flags the same half-hours as the mask built once on all the data, apart from the last 5
  days that ERA5 does not yet cover.
prediction: >-
  Written before any score. H1: arm Z beats arm R on the cleaned-zero rows by 0.02 to 0.05 points of
  capacity (experiment 429's arm trained on every row led its arm trained without idle rows by about
  0.03 on cleaned zeros, so a gain of that size is the largest the earlier evidence suggests),
  changes the unflagged rows by under 0.03 points in either direction, and scores 0.05 to 0.25 points
  worse than arm R on the raw rows, because arm R learns to forecast the idle noise. The interval of
  the gain on the cleaned-zero rows is likely to include zero, so the prediction can fail. Arm D
  (idle half-hours dropped) is predicted to score worse than arm R on the cleaned-zero rows, because
  experiment 429's drop arm lost to its arm trained on all rows by about 0.03. H2: at least 95% of
  the half-hours that the mask built on all the data flags are also flagged by the mask rebuilt at
  the refit, and the fallback for the last 5 days agrees with ERA5 on at least 90% of the half-hours
  where both exist, at each lead band that the fallback uses.
decision_rule: >-
  Fixed before any score is read. Row sets: raw (every half-hour), flagged (the half-hours that
  mask M_final flags), unflagged (all others), and cleaned-zero (the flagged half-hours whose
  reading is at or below the farm's idle-band 95% value get target 0, the `outage_suspected`
  half-hours are dropped, and every other half-hour keeps its reading, as in experiment 432). Six
  decision contrasts, each a paired difference of the quantile score (experiment 33's score, points
  of capacity, true days 1 to 10, averaged over seeds), resampled in blocks of one week of valid
  time and read at the level that a Bonferroni correction across the six contrasts sets (two-sided
  99.17% for each): C1 arm Z minus arm R and C2 arm D minus arm R on the cleaned-zero rows; C3 and C4
  the same two on the unflagged rows; C5 and C6 the same two on the raw rows. An arm succeeds if
  (a) its cleaned-zero contrast has an interval wholly below zero and a point estimate of at most
  -0.03 points, (b) its unflagged-row contrast has an upper interval end of at most +0.02 points
  (the wind-v1 tolerance), and (c) its raw-row contrast has an upper interval end of at most +0.25
  points (about 2.5% of the raw score; experiment 429 saw a loss of 0.16 to 0.20 points from
  training on the idle band, so a loss of that order is expected and larger is harm). The threshold
  in (a) is 0.03 and not zero because the change adds a monthly ERA5 download and a mask build to
  the refit. Harm guard: the one-sided 95% upper bound of the harm to the pooled q01 and q99
  pinball losses is at most 0.05 points each, and each farm's own value is reported. A cleaned-zero
  gain is partly a gain on flagged rows by construction (arm Z trains to the same target that
  cleaned-zero scores), so the page reports the split of each gain into its flagged and unflagged
  parts and calls a gain real output only where the unflagged-row contrast has an interval below
  zero. Verdict map, in this order, applied to the development screen and then once to the sealed
  block: `invalid` if the reproduction gate fails; `refuted` if an arm's unflagged-row contrast has
  an interval wholly above +0.02; `supported` if an arm succeeds on both and the guard holds on
  both; `partly supported` if an arm succeeds on the development screen and not on the sealed
  block, or if H1 holds and H2 fails; `small gain` if an arm's cleaned-zero interval is wholly below
  zero with a point estimate between 0 and -0.03; `inconclusive` for every other case with a
  cleaned-zero interval that includes zero and a failed condition (b) or (c); `not supported`
  otherwise. If both arms succeed, the arm with the lower cleaned-zero point estimate goes to the
  sealed block, with arm Z chosen on a tie. Arm ZT is exploratory, enters no contrast, and cannot
  set the verdict. When the verdict is `not supported`, the page says that the maintainer may still
  prefer arm Z for believability.
benchmark: >-
  Arm R, the network of experiment 745's arm WS20 refitted on raw observed power, with no mask.
  Reference rows, reported beside it: the stored forecast of experiment 745's arm WS20 (idle mask
  of experiment 210, 5 of its 20 seeds) on the development refits.
row_set_id: >-
  Development screen: the half-hours of the 3 wind farms with a valid time from 2025-11-01 to before
  2026-07-01 at the 8 monthly refits from 2025-11-01 to 2026-06-01, the rows of experiment 745's
  wind scoring. Sealed block: valid times from 2026-07-01 to before 2026-11-15 (the last valid time
  of experiment 666's feature tables is 2026-11-15 00:00), at the 4 refits from 2026-07-01 to
  2026-10-01. Not comparable with the leaderboard.
metric: >-
  Quantile score (points of capacity) and the mean absolute error of the median forecast, each on
  the raw, cleaned-zero, flagged, and unflagged row sets, with q01, q05, q95, and q99 pinball loss
  and coverage, and the largest forecast against the largest reading while the wind blows.
verdict: inconclusive
best_arm: >-
  None. Arm Z (flagged target set to zero) scored -0.0128 [-0.0331, +0.0060] points of capacity
  against arm R (raw power) on the cleaned-zero rows, which misses the -0.03 gate; arm D (flagged
  rows dropped) scored +0.0036 [-0.0466, +0.0522]. Both are on the development screen.
headline: >-
  Training the wind forecast on raw power (arm R), with the flagged idle half-hours set to zero
  (arm Z), or with them dropped (arm D) did not give a clear winner on the development screen of 8
  monthly refits, 5 seeds, and 301,194 scored rows (one per forecast run and valid time). Arm Z
  beat arm R on the cleaned-zero rows
  by 0.0128 points of capacity, with an interval that includes zero ([-0.0331, +0.0060]) and a
  point estimate short of the -0.03 gate. Almost all of the gain is on the flagged half-hours, which
  arm Z trains to the target that the cleaned-zero rows score (-0.33 on the flagged part of the
  cleaned-zero rows). On the
  unflagged rows arm Z scored +0.0114 [-0.0068, +0.0281], so condition (b) failed, and the
  pinball loss at q99 on raw rows rose by +0.0480 (one-sided 95% upper bound +0.0831, against a
  guard of 0.05), because the share of raw readings above q99 rose from 1.5% to 2.1%. Arm D scored
  better on the unflagged rows (-0.0469 [-0.0919, -0.0040]) and much worse on the flagged rows
  (+0.5487 [+0.4587, +0.6487] on the flagged rows against the reading), because arm D never sees
  an idle half-hour in training and forecasts generating-level power there. The verdict
  map gives `inconclusive` for arm Z and `not supported` for arm D, so no arm passes, and the sealed
  block (20 seeds, valid times 2026-07-01 to 2026-11-15) was not run. Part A rebuilt the idle mask
  as of any refit date: rule R0 refitted on the half-hours before the refit that ERA5 covers
  reproduces experiment 210's mask exactly at its own end, and no texture rule beat it on
  pseudo-labels.
lessons: >-
  Setting idle targets to zero mostly teaches the network to forecast zero where the mask says idle,
  which cleaned-zero scoring then rewards; the part that could be real output, the unflagged rows,
  is slightly worse (+0.0114) at the three metered wind farms, and one farm's unflagged rows are
  clearly worse (+0.0472 [+0.0180, +0.0768]). Dropping the idle rows helps the unflagged rows
  (-0.0469) but forecasts generating-level power on the flagged rows. Seed spread is large: arm Z's cleaned-zero
  difference runs from -0.0327 to +0.0146 over five seeds, so five seeds cannot settle a 0.03 gain.
  A hand-labelled set of idle spells, which this experiment did not have, is the missing evidence
  for whether flagged half-hours at moderate wind are idle turbines or errors in the ERA5 wind.
take_home_message: >-
  The wind forecast's choice between training on raw power and training on power with the idle
  half-hours set to zero is not settled by this data: the gain on the cleaned-zero rows is small
  (0.013 points of capacity), uncertain, and almost entirely on the half-hours the mask itself
  flags, while the unflagged half-hours get slightly worse and the top quantile is exceeded more
  often (2.1% of raw readings against 1.5%). The idle mask can now be rebuilt on the first day of
  any month from ERA5 up to 5 days earlier, so a refit never trains on a mask that stops before its
  training window ends.
advice:
  - >-
    Treat raw-power training and the shipping recipe (flagged targets set to zero, arm Z) as equal
    in skill until more seeds or hand labels separate them, because arm Z's cleaned-zero gain was
    -0.0128 [-0.0331, +0.0060] points of capacity and its seed spread was -0.0327 to +0.0146 over
    five seeds (C1; seed table).
  - >-
    Check the q99 exceedance of any wind arm trained with idle half-hours set to zero, because arm Z
    raised the share of raw readings above q99 from 1.5% to 2.1% (guard on q99 pinball; Checks).
  - >-
    Do not drop the idle half-hours from the wind forecast's training rows, because arm D forecast
    generating-level power on the flagged half-hours, scoring +0.5487 [+0.4587, +0.6487] points of
    capacity worse than arm R on the flagged rows (flagged-row split).
  - >-
    Rebuild the idle mask at each monthly refit with experiment 210's rule R0 fitted on the
    half-hours before the refit, stopping 5 days earlier, because it reproduces experiment 210's
    mask exactly and no texture rule beat it on experiment 444's pseudo-labels (Part A results).
  - >-
    Get a hand-labelled set of idle spells (300 farm-days, about 5 hours of work, plot script
    committed) before choosing a rule or an arm on the ground that flagged half-hours are idle
    (Part A, pseudo-label limits).
production_status: candidate
adopted_in: none
code: ml-experiments/00784-wind-idle-mask-monthly-refit-and-masked-training/
---
 **We asked whether the wind forecast improves when the idle half-hours of the three metered wind
farms are treated differently in training, and how the idle mask can be rebuilt at every monthly
refit.** A wind farm reports near-zero, noisy power while its turbines are idle. A wind-speed rule
flags those half-hours. We refitted the same wind neural network three ways: on the raw readings
(arm R), with the flagged half-hours' target set to zero (arm Z), and with the flagged half-hours
removed (arm D). We scored 8 monthly refits and 5 seeds each on 301,194 rows (one per forecast run
and valid time), and rebuilt the mask as of each refit date. **No arm passed the pre-registered
rule, so the choice between training on raw power and training on masked power is not settled by
this data, and the mask rebuild is the usable output.**

**Verdict: `inconclusive` for arm Z, `not supported` for arm D, so no arm passes.** The sealed block
(valid times 2026-07-01 to 2026-11-15, 20 seeds) was not run, because the plan opens it only after
a success on the development screen. Every score below is in points of capacity (100 times the
pinball loss over 11 quantile levels divided by the farm's capacity; smaller is better), as an arm
minus arm R, averaged over the 5 seeds, with a block-bootstrap interval over 36 weeks of valid time.
The six decision contrasts use 99.17% two-sided intervals (a Bonferroni level across six).

| Arm minus arm R | Cleaned-zero rows | Unflagged rows | Raw rows | Pinball at q99, raw rows (one-sided 95% upper bound) |
|---|---|---|---|---|
| Z (target set to zero) | -0.0128 [-0.0331, +0.0060] | +0.0114 [-0.0068, +0.0281] | +0.0051 [-0.0133, +0.0221] | +0.0480 (upper bound +0.0831) |
| D (rows dropped) | +0.0036 [-0.0466, +0.0522] | -0.0469 [-0.0919, -0.0040] | +0.0010 [-0.0467, +0.0474] | -0.0024 (upper bound +0.0060) |

**The row sets.** *Raw* rows are every half-hour, scored against the reading. *Flagged* rows are the
half-hours that mask M_final flags (rule R0 fitted on all ERA5 data), and *unflagged* rows are all
others. *Cleaned-zero* rows score flagged half-hours at or below the farm's idle-band 95% value
against 0, drop the `outage_suspected` half-hours, and keep every other reading, as in [experiment
432](../00432-wind-cleaned-zero-rescore/result.md). Arm R scores 3.850 on raw rows and 3.861 on
cleaned-zero rows.

**Arm Z's gain is almost all on the flagged half-hours, by construction.** Arm Z trains on the
target that the cleaned-zero rows score, so the flagged part of the cleaned-zero rows improves by
0.3311 [0.2569, 0.4049] points, and arm Z's score on the flagged rows against the reading is
-0.0672 [-0.1460, +0.0018]. The unflagged part, which could be real output, is slightly worse
(+0.0114). One farm's unflagged rows are clearly worse (+0.0472 [+0.0180, +0.0768]), and the other
two farms' intervals include zero. The share of flagged half-hours with a q05 near zero rises from
75% (arm R) to 95% (arm Z), and 44% in arm D.

**Arm Z raises the share of raw readings above q99 from 1.5% to 2.1%.** The plan's limit is 1.5%,
which arm R already exceeds (1.53%) ([experiment
429](../00429-unified-forecaster-wind-ablations/result.md)). Arm Z's pinball loss at q99 on raw rows
is +0.0480 above arm R's, with a one-sided 95% upper bound of +0.0831, so the harm guard (at most
0.05) fails. Arm D shows no q99 harm.

**Arm D forecasts generating-level power on the flagged half-hours.** Arm D never sees an idle
half-hour in training, so it forecasts generating-level power there and scores +0.5487 [+0.4587,
+0.6487] points of capacity worse than arm R on the flagged half-hours (+0.6701 [+0.5647, +0.7835]
on the flagged part of the cleaned-zero rows). Its unflagged rows improve (-0.0469 [-0.0919,
-0.0040]), which is the only one of the six decision contrasts whose interval excludes zero on the
better side for real output, and it does not pass the cleaned-zero gate.

**Five seeds do not settle a gain of 0.03 points.** Arm Z minus arm R on the cleaned-zero rows runs
from -0.0327 to +0.0146 over the five seeds (-0.0327, -0.0100, +0.0146, -0.0144, -0.0213 for seeds
100 to 104). The per-seed spread is as large as the gate.

![Contrasts](contrasts.svg)

![By farm](by_farm.svg)

![Example forecasts](example_forecasts.svg)

![Loss curves](loss_curves.svg)

## Part A results: the mask at any refit date

**The usable output is a mask that a refit rebuilds from the data it has.** Experiment 210's rule,
fitted only on half-hours before a refit date, reproduces experiment 210's `mask.parquet` exactly
when cut at its end (48,054 of 48,054 rows). The rebuilt mask stops 5 days before the refit, where
ERA5 ends. `e00784_masks.py --as-of <date>` writes the mask and the fitted thresholds, and the mask
as of 2026-12-01 ends at 2026-11-25 23:30 UTC. The production refit of 2026-12-01 therefore trains
on a mask that covers its whole 62-day stopping window apart from the last 5 days.

- **A stale mask costs flagged half-hours.** Experiment 210's mask stops on 2026-09-13 at 17:30 UTC.
  At the 2026-12-01 refit it leaves 226 flagged gradient half-hours unmasked (17 gradient days and
  all 62 stopping days), and at the 2027-01-01 refit 569.
- **H2 (agreement of the rebuilt mask with the mask on all the data).** The share of M_final's
  flagged half-hours that the as-of mask flags is 88.6% to 88.8% at the refits of 2025-11-01 to
  2026-03-01, rises to 93% by mid-2026, and reaches 100% from 2026-11-01. The prediction (at least
  95%) fails for 10 of 14 refits, because the fitted wind-speed threshold rises as data accumulate
  (one farm's threshold goes from 4.2 to 4.6 m/s), and every as-of mask is a subset of M_final.
- **The fallback for the last 5 days.** The ensemble mean wind speed from the latest run published
  before each half-hour (true leads of 9 to 33 hours) passed through the same threshold agrees with
  ERA5's flags on 92% to 95% of half-hours at every lead band and farm, which meets the 90%
  prediction. Cohen's kappa runs from 0.50 to 0.84, and the ensemble wind is slower than ERA5 by
  0.06 to 0.51 m/s. The fallback is not used in Part B.
- **No texture rule beat rule R0 on experiment 444's pseudo-labels.** On injected idle blocks, R0
  recovers 71% to 75% of the half-hours and the texture rule D4 59% to 72%, at the three farms. On
  sure-generating rows R0's false-drop rate is 0.0% to 8.9% and D4's 6.0% to 10.2%. R0's false-drop
  rate on synthetic low output is high (13% to 99%), because a wind rule drops low output at low
  wind by design. The production rule is therefore R0 as of the refit.
- **What pseudo-labels cannot show.** They cannot show whether a flagged half-hour at moderate or
  high wind is a whole-farm outage or an error in the ERA5 wind. A hand-labelled set would add that:
  `e00784_labels.py` draws 300 farm-days (four strata, no flags shown, no calendar date) that a
  person can label in about 5 hours.

## How the predictions came out

- **H1 gain on the cleaned-zero rows:** predicted 0.02 to 0.05 points for arm Z, measured 0.0128
  [-0.0331, +0.0060], so the gain is smaller than predicted and its interval includes zero.
- **Raw rows:** predicted 0.05 to 0.25 points worse for arm Z, measured +0.0051 [-0.0133, +0.0221],
  so the loss is smaller than predicted.
- **Arm D:** predicted worse than arm R on the cleaned-zero rows, measured +0.0036
  [-0.0466, +0.0522], the right direction with an interval that includes zero.
- **H2:** predicted at least 95% agreement and measured 88.6% to 100%, so the prediction failed for
  10 of 14 refits. The fallback prediction (at least 90% agreement) held.
- **Reproduction gate:** arm Z with experiment 210's mask (arm Z210) reproduces a same-day rerun of
  experiment 745's script exactly, and differs from experiment 745's stored file for the reason
  under the Checks list. The gate is therefore read against the rerun, and the verdict `invalid`
  does not apply.
- **One verdict for two arms:** the decision rule gives a verdict for each arm, and the page reports
  `inconclusive`, the verdict of the arm the maintainer prefers (arm Z), as the experiment's
  verdict.

## Checks

- **Median minus mean forecast.** The scorer does not compute the mean forecast, so the check is not
  made. The mean absolute error of the median on raw rows is 14.122 (arm R), 14.104 (arm Z), and
  14.112 (arm D), and arm Z minus arm R on the cleaned-zero rows is -0.0560 [upper bound -0.0049],
  the same direction as the quantile-score contrast.
- **Audit triggers.** Trigger 3 (the quantile-score contrast and the median-error contrast point in
  different directions) fired in three places, all with intervals that include zero: arm Z on raw
  rows (+0.0051 on the quantile score, -0.0186 on the median error), arm D on cleaned-zero rows
  (+0.0036, -0.0236), and arm D on raw rows (+0.0010, -0.0099). Trigger 2 (a result contradicts its
  own prediction) fired: the cleaned-zero gain of arm Z (0.0128) is below the predicted 0.02 to
  0.05, and H2 failed. Trigger 5 did not fire, and no control moved by more than its interval.
  Experiment 745's stored WS20 fit (arm Z with experiment 210's mask) scores -0.0105 [-0.0324,
  +0.0103] on the cleaned-zero rows, like arm Z. No audit was run, because every contrast that
  triggered 3 has an interval that includes zero and no later experiment depends on these numbers,
  and the page does not draw a conclusion from the three contrasts.
- **Reference to experiment 745's stored WS20 fit.** A same-day rerun of experiment 745's own script
  differs from its stored file by up to 10.8% of capacity (0.7% on average) at refit 2025-11-01,
  seed 100. Today's inputs give exactly the stored mean, standard deviation, and target constant,
  and the stored network reproduces the stored forecast to 4.5e-5 MW on today's inputs, so the
  inputs did not change. The lock upgrade on 2026-12-08 changed torch from 2.14.1 to 2.15.0 (CUDA
  build) and numpy from 2.5.4 to 2.5.5 after experiment 745 trained, and the cause is not isolated
  between them. Every fit of this experiment ran under torch 2.15.0, numpy 2.5.5, and polars 2.2.0,
  and a rerun of experiment 745's script under that stack is bit-identical to arm Z210 (experiment
  210's mask).
- **Data bugs found.** The stored power table lacks 4,320 half-hours per farm from 2019-09-17 to
  2019-12-16 (a production cleaning rule flags them), so the mask rebuilt on today's power differs
  from experiment 210's stored mask by 1,855 and 27 rows (detected by the reproduction gate; the
  gate uses experiment 210's own `joined.parquet`). Fixed: the ERA5 handover file had no builder,
  and `e00784_build_handover.py` rebuilds it to within 1.9e-6 m/s. The first as-of mask used ERA5
  from the 5 days before the refit that do not exist on the refit day (detected by the review;
  corrected, and the masks and H2 rerun). The fallback script omits the 09:00 UTC half-hour of each
  day (about 2% of half-hours; not corrected, because Part B does not use the fallback).
- **What was not done.** There is no climatology row, no mean-forecast check, and no largest
  forecast against largest reading comparison. The sealed block and the exploratory arm ZT were not
  run. The last 5 days before each refit stay unflagged in training.

## What the next experiment should answer

**Whether flagged half-hours at moderate wind are idle turbines or errors in the ERA5 wind.** A
hand-labelled set (300 farm-days) would give recall and false-drop rates for each rule on real
half-hours. If the maintainer prefers a forecast that gives zero in idle spells for believability,
arm Z is the arm to ship with a q99 check, and the cost is a slightly worse unflagged score.

## Method

**Architecture and inputs.**

- **Network.** Wind network S of [experiment
  666](../00666-one-year-backtest-of-simple-wind-and-solar-networks/result.md) as [experiment
  745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md) refitted it (arm WS20):
  one pooled neural network per refit, with a mixture output over 11 quantiles, 10 weather summaries
  (the mean and spread over the 51 ECMWF ensemble members of the 10 m and 100 m wind components,
  interpolated by PCHIP, with air temperature and power-curve summaries), lead terms, and a one-hot
  farm.
- **No look-ahead.** A refit trains on cases whose run stamp and valid time are both before the
  refit, and the script asserts it. The weather of each case is the run's own ensemble.
- **Reused code.** `e00784_wind_fit.py` calls experiment 745's `fit_and_predict` unedited (which
  uses experiments 666 and 742); only the training rows and their target differ by arm.

**Training regime.**

- **Arms.** Arm R trains on the raw reading, arm Z sets the target of flagged half-hours to zero and
  keeps the rows, and arm D removes flagged half-hours from the gradient rows and the stopping rows.
  The flags are rule R0 as of each refit (fitted on the half-hours before the refit that ERA5
  covers, stopping 5 days earlier). The `Z210` arm (Z with experiment 210's mask) is the
  reproduction gate.
- **Settings.** 40 epochs, the 62-day stopping window, experiment 666's capacity rule, monthly
  refits, seeds 100 to 104 on the development screen, 8 refits from 2025-11-01 to 2026-06-01. One
  fit took about 40 seconds. The 120 fits took about 1.4 GPU-process-hours on two workers, on cores
  16 to 23, under torch 2.15.0.
- **Review gate.** Full tier: an Opus code review, a smoke test of every arm for one epoch, and an
  Opus re-review of the fixed code, each recorded in a verdict file in the experiment's data folder,
  then the same for the scorer.

**Measurement.**

- **Rows and score.** The 3 farms' half-hours with a valid time before 2026-07-01, on true days 1 to
  10 (24 to 240 hours after the weather run's start), 301,194 rows per arm. The score is the mean
  pinball loss over 11 quantile levels in points of capacity.
- **Contrasts and intervals.** Six decision contrasts (arm Z and arm D minus arm R, on cleaned-zero,
  unflagged, and raw rows), resampled in blocks of one week of valid time, at the two-sided 99.17%
  level. The success rule, the harm guard, and the verdict map are in the front matter's
  `decision_rule`.
- **Reference rows.** Experiment 745's stored WS20 fits (experiment 210's mask, 5 of its 20 seeds)
  are scored beside the arms. No climatology row was scored.
- **Anonymisation.** Farm labels come from `studies.anonymise` with a private seed read from an
  environment variable and never committed. No axis carries a calendar date.

The remaining sections of this page are the plan as it stood before the first score, with the
changes listed below.

### Background from earlier pages

### What the earlier pages already say

**Five findings from earlier experiments set the design.**

- **Experiment 210's mask is a wind-speed threshold, built once, and `not supported` as a
  detector.** [Experiment 210](../00210-wind-idle-noise-mva-artefact/result.md) found that the
  threshold drops 8.9%, 9.9%, and 15.2% of the half-hours at the three farms and still misses about
  60% of the half-hours in the idle band (the 5% to 95% range of power at ERA5 wind below 2 m/s).
  Its data script reads `data/handover/era5_wind_at_nged_wind_farms_anonymised.parquet`.
- **The handover file has no builder in either repository.** The file holds hourly ERA5 10 m and 100
  m wind (speeds, directions, and components) at the ERA5 cell nearest each farm, 61,835 rows per
  farm from 2019-09-01 to 2026-09-20. Experiment 210 interpolates it in time to each half-hour's
  midpoint, not in space. Its README says it joins two ERA5 downloads at 2024-01-01.
  `studies/weather_downloads/fetch_era5_wind.py` (2024-01 to 2026-09) and
  `fetch_era5_wind_2019_2023.py` (2019-09 to 2023-12) fetch the downloads as 3 by 3 blocks of cells
  around each farm. No script combines them, picks the nearest cell, computes the speeds, drops the
  coordinates, and writes the anonymised file. We searched `studies/`, `ml-experiments/`, and `src/`
  of this repository, and `src/`, `scripts/`, `packages/`, `studies/`, and `ml-experiments/` of
  `nged-substation-forecast`, and ran `git log -S` for the file name in both repositories. Only
  experiment 210's script reads the file.
- **The recipe of experiments 666 and 745 already sets idle-mask rows to zero in training.**
  [Experiment 745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md)'s wind fit
  sets the training target to 0 on every mask row, so arm Z below is the shipping recipe with a
  current mask, and arm R is the new comparison. The shipping recipe zeroes every mask row,
  including `outage_suspected` rows and `low_wind_idle` rows whose reading exceeds the idle band,
  whereas the cleaned-zero scoring set keeps the reading on the first kind of row and drops the
  second. The training target and the scoring target therefore differ on those rows.
- **Texture rules did not beat the wind-speed mask.** [Experiment
  431](../00431-wind-idle-data-look/result.md) found a texture statistic with a level-matched area
  under the receiver operating characteristic curve (AUC) of 0.79 at Farm B and 0.76 at Farm C, and
  none testable at Farm A. [Experiment
  444](../00444-wind-idle-detectors-label-free-bake-off/result.md) built detectors on those
  statistics. The detectors found injected idle blocks of 12 hours or more (recall 0.74 to 0.90) and
  missed blocks of 3 hours (0.08 to 0.33). Experiment 210's mask recalled every injected block of 12
  hours or more, at false-drop rates of 0.07, 0.20, and 0.44. Neither family passed the gate, and
  experiment 444 says that only hand labels or outage records can settle the moderate-wind cases.
- **A stale mask costs little for the 2026-12-01 refit and more later.** A refit trains on rows
  whose run stamp and valid time precede the refit by at least 62 days (experiment 666's fit), so at
  the 2026-12-01 refit the gradient rows end on 2026-09-30, and 17 days of them lie after the mask
  ends. The 62 days of stopping rows are all unmasked. At the 2027-01-01 refit, 48 days of gradient
  rows are unmasked. Part A measures these shares.

### Does any earlier experiment show that idle noise hurts the forecast?

**We found no experiment that shows idle noise hurting the forecast on real output.** We found
several that show a gain on rows the mask keeps, and each of them is partly circular, because the
mask that defines the kept rows also decides which rows the winning arm trained on.

- [Experiment 336](../00336-wind-research-default-1-below-cut-in-zeroing/result.md): zeroing the
  training target below cut-in changed nothing (+0.001), and dropping low-wind training rows gained
  0.117 points on kept rows but only 0.048 on all half-hours (interval -0.100 to +0.005).
  [Experiment 340](../00340-wind-research-default-1-constant-shift-then-low-wind-drop/result.md)
  then found that a constant upward shift of the quantiles explains most of that gain: after the
  shift the gain fell to 0.036 and the idle rows scored 0.16 worse.
- [Experiment 429](../00429-unified-forecaster-wind-ablations/result.md): training on the idle band
  scored 0.16 to 0.20 points worse on kept rows, 1.74 points better on idle-band rows, and tied on
  all rows with idle half-hours scored as zero (+0.011 at true days 1 to 10).
- [Experiment 276](../00276-wind-xgboost-vs-physics-gap-diagnostics/result.md): training without the
  idle rows improved the ensemble-weather fits by 0.062 to 0.075 points on kept rows, and changed
  the ERA5 fits by under 0.015.
- [Experiment
  659](../00659-simple-shared-network-with-fixed-physics-lite-power-wind-and-solar/result.md): the
  simple wind network beat Wind farms research default 2 by 0.082 points on idle-zeroed rows but
  only 0.036 on all rows, which the page attributes mostly to the default scoring badly on idle
  readings set to zero.

The plan therefore decides on row sets that separate flagged rows from unflagged rows and puts a
guard on the raw rows (see the decision rule). We searched `docs/ml-experiments/*/result.md` for
"idle" and "mask" and read the pages of experiments 210, 276, 336, 340, 429, 431, 432, 444, 659,
666, and 745.

### Part A: the mask at any refit date

**Part A builds the handover file with a committed script, builds the mask as of each refit, and
scores candidate rules on hand-checked half-hours.** Part A needs no GPU, and Part B does not wait
for the hand labels.

- **A1. Handover file.** `e00784_build_handover.py` reads the two cached ERA5 tables, takes the cell
  nearest each farm, computes the 10 m and 100 m speeds, directions, and components, applies
  `studies.anonymise` for the identifiers, and writes the internal and the anonymised files. The
  gate is that it reproduces the stored file to 1e-6 m/s on 2019-09-01 to 2026-09-20 with exactly
  61,835 rows per farm. `fetch_era5_wind.py` stops at `LAST_DATE = (2026, 9)` and lives outside the
  folders that this experiment may edit, so a new `e00784_fetch_era5_extension.py` fetches the
  months after 2026-09-20 to 2026-12-05 for the same cells, under the `data-download` skill (a fresh
  review before its first run). ERA5 for the last months is preliminary (ERA5T) and can be revised,
  which the page states. The `data-validation` checklist runs on the result, including the join at
  2024-01-01.
- **A2. Candidate rules.** R0 is experiment 210's rule refitted at each refit date: the wind-speed
  threshold is refitted on half-hours before the refit, and the outage rule needs an unbroken
  in-band run of at least 12 hours at ERA5 above 1.5 times cut-in. D4 and D1 are experiment 444's
  texture rules, and D1 and D3 together are its low-false-drop flag. M_T is R0 together with D4.
  **M_final is R0 fitted on all the data to the end of each fold, and the training rule of Part B is
  R0 as of the refit.** Both are fixed before any score is read.
- **A3. The last 5 days.** ERA5 arrives about 5 days late, so a refit has no ERA5 for its final 5
  days. Those days lie inside the 62-day stopping window and never in a gradient step, so the gap
  affects only the stopping loss, and arm Z's stopping loss uses the target with flagged rows set to
  zero, so the fallback's flags do enter model selection. The fallback is the 100 m wind speed
  (`speed100_mean`, the mean of the 51 members' speeds) from the leads of the latest published 00
  UTC ensemble run published before each half-hour (true leads of 9 to 33 hours), passed through the
  same threshold. The same-day 00 UTC run (leads of 0 to 24 hours) is a possible alternative that A3
  does not score. Experiment 307 found the ensemble wind too slow by about 1.1 m/s from day 0,
  growing with lead, so the fallback flags too many half-hours. A3 measures, on every half-hour
  where both exist, the agreement of the fallback's flags with ERA5's (share and Cohen's kappa) per
  lead band. A3 also reports the share of gradient rows and of stopping rows that a stale mask
  leaves unmasked at the refits of 2026-12-01 and 2027-01-01.
- **A4. Pseudo-labels now, hand labels as an optional follow-up.** No hand-labelled set exists, and
  none is made in this experiment. Part A scores every rule on experiment 444's pseudo-labels
  (injected idle blocks, sure-generating rows, and synthetic low output) and on rule-based checks:
  each rule's flag rate by ERA5 wind bin, the agreement of each pair of rules, the flag rate of each
  rule on rows with power above 10% of capacity at ERA5 above 1.5 times cut-in (which should be near
  zero), and the flag rate by wind bin, which shows where in the wind range each rule flags.
  **Pseudo-labels alone cannot show whether a flagged half-hour at moderate or high wind is a
  whole-farm outage or an error in the ERA5 wind, and the verdict of Part A says so.** The optional
  hand-label task is 300 farm-days (100 per farm, the width that experiment 444 computed), in four
  strata: flagged by R0 only, flagged by a texture rule only, flagged by both, and flagged by
  neither. Each farm-day is a plot of power and ERA5 wind with no flags shown, so the labels are not
  anchored to the rules under test, with farm labels from `studies.anonymise` and the hours of the
  day on the axis and no calendar date. The labeller marks each idle span. One farm-day takes about
  1 minute, so the task takes about 5 hours. The labels would be private, and recall and false-drop
  estimates would reweight the strata by their sampling fractions. The plot-drawing script is
  committed so that the maintainer can pick the task up later. An outage record from the network
  operator would serve the same purpose.
- **A5. Scores and the production rule.** For each rule, Part A reports recall on injected idle
  blocks and the false-drop rate on sure-generating and synthetic low-output rows (experiment 444's
  definitions), with year-block bootstrap intervals, and the same shares on hand-checked half-hours
  if the optional labels exist. The production monthly refit runs R0 as of the refit unless another
  rule flags a larger share of injected idle blocks at no higher false-drop rate, with a paired
  interval that excludes zero. R0 stays the default even where its own false-drop rate exceeds 5%
  (experiment 444 measured 0.07 to 0.44), and the page reports that rate.
- **A6. A deliverable before the next refit.** A1 and R0 as of the refit are a deliverable of their
  own, ahead of Part B, so that a refit does not train on a mask that stops before its training
  window ends. The manager chooses the mask of the 2026-12-01 refit. The plan reports what a stale
  mask costs at each refit: 17 gradient days and all 62 stopping days unmasked at 2026-12-01, and 48
  gradient days at 2027-01-01.

### Part B: does training on masked power help?

**Part B refits the network of experiment 745's arm WS20 under three treatments of the idle
half-hours, with everything else identical.** The weather input is the arm WS20 feature table (the
10 m and 100 m wind components interpolated by PCHIP, summarised as the mean and spread over the 51
ensemble members, with air temperature and the power-curve summaries). The fit is experiment 666's
fit as experiment 745 reran it (40 epochs, the 62-day stopping window, the capacity rule, one
pooled network per refit). Each fit predicts the 672 half-hours from 12:00 UTC of each run of the
following month.

| Arm | Training target and stopping loss |
|---|---|
| R (control) | Raw observed power, idle half-hours included |
| Z (the maintainer's preference) | Idle half-hours' target set to zero; every row stays in training |
| D | Idle half-hours removed from training and from the stopping loss |
| ZT (development screen only, exploratory) | As Z, with the mask M_T of Part A; not run, because M_T is not built as of a refit |

- **Estimand.** Each seed is scored separately, and the contrasts use the score averaged over
  seeds, which estimates the mean score of one fit and not the score of the served 20-seed average.
- **Reproduction gate.** Arm Z with experiment 210's own mask reproduces experiment 745's stored
  WS20 quantiles for one refit and one seed. The tolerance is set from a same-seed rerun first,
  because the network sets no deterministic-algorithm flag, and the rerun's difference is reported.
- **Seeds and folds.** The development screen uses 5 seeds (100 to 104) over the 8 refits from
  2025-11-01 to 2026-06-01, with valid times before 2026-07-01. The sealed block holds the 4 refits
  from 2026-07-01 to 2026-10-01, with valid times from 2026-07-01 to before 2026-11-15. It is
  opened once, after the development verdict and the arms are frozen, for arm R and the arm or arms
  that the verdict map sends forward, at 20 seeds (100 to 119, the seeds of the shipped export).
  Intervals resample blocks of one week of valid time (about 35 blocks on the development screen and
  18 on the sealed block), because 4 monthly blocks would give an interval close to the minimum and
  maximum of 4 numbers. **The `ml-experiment` skill reserves valid times from 2026-07-01 for a
  finalist. The manager has waived that rule, on the maintainer's standing rule of 2026-12-05 that
  new experiments may score the months after July 2026.** The terms are: the arms and the success
  rule are fixed on this page before the first fit, the sealed block is scored once, nothing is
  tuned on it, and the write-up states the waiver and its reason. Experiments 782 and 783 score the
  same months for other questions (the solar seasonal bias and the solar cap), and experiment 784
  does not choose their quantities. Other experiments have scored those months too (the demand final
  test months and experiment 666's backtest), so "sealed" means unopened for this question.
- **Mask for scoring and for training.** Each refit trains on R0 as of that refit, and the scoring
  row sets use M_final, so every arm is scored on the same rows. Which half-hours M_final flags is
  not a hand-labelled truth, so every score is a score against that rule.
- **Reported beside the scores.** The upper tail (q95 and q99 coverage and pinball loss, against
  the 1.5% exceedance limit that [experiment
  429](../00429-unified-forecaster-wind-ablations/result.md) applied), the largest forecast
  quantile against the largest reading at wind above rated, the median forecast minus the mean
  forecast per farm, the mean absolute error of the median forecast, and a climatology row. The
  share of flagged half-hours with a q05 at or near zero is reported per arm (it was 97% for Wind
  farms research default 1, an XGBoost model, in experiment 432). Every guard is reported pooled and
  per farm.
- **Audit triggers likely to fire.** Trigger 3 (the quantile-score contrast and the median-error
  contrast point in different directions) is likely, because arm Z could beat arm R on the quantile
  score and lose on the error of the median. Trigger 5 (a nested arm beats the arm that contains
  it) could fire if arm D beats arm Z. Each is checked before the write-up, and an audit follows
  if one fires.

### Changes after the plan review, before any fit or score

- **The mask stops 5 days before each refit.** The first as-of mask used ERA5 up to the refit date,
  which does not exist on that day. The rebuilt masks and the H2 comparison were rerun with the lag.
- **Scoring uses true days 1 to 10 of the wind protocol:** valid times 24 to 240 hours after the
  weather run's own 00 UTC start.
- **The last 5 days before a refit stay unflagged in training.** Part B does not apply the ensemble
  fallback, so arm Z's stopping loss ignores the idle flags of those 5 days. Part A measures the
  fallback's agreement with ERA5 (9 to 33 hour leads) separately.
- **Arm ZT is not run, and no climatology row is scored in the first scoring run.** Experiment 745's
  stored WS20 fits are the reference row. The scorer also reports the flagged and unflagged parts of
  each cleaned-zero gain.
- **Part A has no hand labels and no wind-matched placebo.** The rules are scored on experiment
  444's pseudo-labels and by flag rate per wind bin. False-drop shares carry experiment 444's own
  year-block intervals only where that experiment stored them, and the scorer's memory peak was not
  recorded (it ran under an 8 GB cap).
- **The fallback's flags do not enter any Part B fit,** and the manager's choice of the mask for the
  2026-12-01 refit is not part of this page.
- **Scores need the whole block.** The scorer refuses to run unless every refit and seed of the
  block exists, and asserts that every arm is scored on identical rows.

### Compute, review gate, and stop line

- **GPU-process-hours.** Experiment 745's WS20 run took about 42.5 seconds per fit, prediction
  included. The development screen is 4 arms x 5 seeds x 8 refits = 160 fits, about 1.9
  GPU-process-hours. The sealed block is at most 3 arms x 20 seeds x 4 refits = 240 fits, about 2.8
  GPU-process-hours. The smoke test and the reproduction gate add about 0.1. The total is about
  4.8, and the stop line is 6.5 GPU-process-hours. The sealed block runs only after a success on
  the development screen and the waiver above.
- **CPU and memory.** Part A needs about 2 CPU-hours (the mask builds for 14 refits and the texture
  features) and one Climate Data Store download of about 3 months of 3 by 3 blocks of cells at the 3
  farms, at no cost and with no new licence (the same account and dataset as the existing fetch
  scripts). Part B's scorer streams one seed at a time, and its expected peak memory is about 4 GB
  (the quantile table of one arm and seed is about 1.5 million rows of 11 float32 quantiles), to be
  replaced by the measured peak.
- **Review gate: full tier.** The fit script is new code. Each phase checks its marker, and a fresh
  Opus reviews the fit code before the first fit. The smoke test (one epoch of every arm on the
  real device and real files, scratch output, validation rows only) runs after the code review.
- **Standing practices followed.** Cleaned data everywhere, apart from the idle treatment that the
  experiment tests; monthly refits; every network saved with its loss history, and a plot of
  training and validation losses for one fold and seed per arm; origin-time weather checked by the
  fit's own run-stamp rule, with a test; scoring streamed one seed at a time; a per-phase time log;
  the "fits starting" line to the manager; and a private anonymisation seed, drawn for this
  experiment and never committed (experiment 739's seeded labels were recoverable from the public
  repository). The screen is on 8 refits instead of the usual 4 months, because a wind fit takes
  under a minute.
- **Earlier advice followed.** Experiment 432: report wind scores on the raw and cleaned-zero rows
  together, use the masked row set only as a diagnostic, and compare a new mask with a placebo that
  matches the wind-speed bin (Part A reports the wind-matched placebo's flag rate beside each
  rule). Experiment 336: score a new wind rule on the idle rows and on all half-hours. Experiment
  444: keep experiment 210's mask until a detector beats it on hand labels. The plan departs from
  one item: M_final is built on all the data to the end of each fold, so every arm sees the same
  rows, and experiment 210 accepted the same look-ahead for a scoring mask.

## Files

- `ml-experiments/00784-wind-idle-mask-monthly-refit-and-masked-training/`:
    - `e00784_fetch_era5_extension.py` fetches ERA5 wind at each farm's nearest cell from the
      Climate Data Store for the months after the stored table (checkpointed, validated).
    - `e00784_build_handover.py` rebuilds the anonymised hourly ERA5 handover file, with a
      reproduction gate against the stored file.
    - `e00784_masks.py` builds experiment 210's mask as of a refit date and holds the gate against
      experiment 210's own mask; `e00784_h2.py` compares each refit's mask with M_final.
    - `e00784_fallback.py` and `e00784_pseudo.py` score the last-5-days fallback and experiment
      444's pseudo-labels; `e00784_labels.py` draws the optional hand-label task.
    - `e00784_wind_fit.py` refits arms R, Z, D, and Z210; `e00784_run_screen.sh` runs the
      development screen; `e00784_drift_check.py` explains the difference from experiment 745's
      stored file; `e00784_score.py` scores the arms; `e00784_charts.py` draws the figures.
- `data/ml-experiments/00784-wind-idle-mask-monthly-refit-and-masked-training/` (private, written by
  the scripts, never committed): `era5/` and `handover/` (the ERA5 extension and the rebuilt
  handover file), `masks/` (one mask and fit record per refit, `m_final/`, and
  `h2_agreement.parquet`), `fallback/`, `pseudo/`, `fits/<arm>/` (one table of 11 quantiles in MW
  and one loss history per refit and seed), `models/<arm>/` (network state files), `scores/` (the
  scorer's report), `time_log.csv`, and the review verdict files.
- Read, from earlier experiments: experiment 745's `wind_features/WS` and `fits/WS20`, experiment
  210's `mask.parquet` and `joined.parquet`, experiment 444's `gate.parquet` and
  `oof_flags_private.parquet`, and experiment 666's wind member files.
- `data/handover/era5_wind_at_nged_wind_farms_anonymised.parquet`: read, as the stored version of
  the rebuilt handover file.
