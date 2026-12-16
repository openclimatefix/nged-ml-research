---
id: "00804"
slug: national-demand-gb-part-5-k1-size-and-training-sweep
title: >-
  Does a larger or differently trained K1 demand neural network forecast Great Britain's next-day
  national demand better than K1 with NESO's solar forecast input?
theme: hierarchy-and-pooling
also_relevant_to: []
status: finished
date: 2026-12-14
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: about 168 screen chains (13 one-change arms and
  1 combined arm, 4 months, 3 seeds) and up to 222 confirmation chains (2 arms, 37 months, 3 seeds),
  each of 2 training steps, with their forecasts, saved networks, loss histories, and scores, all
  private. (2) More than one defensible design: yes (which settings, how far to move each, how to
  pick winners), fixed below. (3) Spans code whose callers cannot be named without searching: yes;
  the code imports experiment 799's world builder, trainer, chain, and scorer. New fit code (a
  subclass of the network), so the full review tier.
hypothesis: >-
  K1's hidden widths, depth, dropout, learning rate, weight decay, batch size, or series-embedding
  width limit its error on Great Britain's national demand, so that a K1 with one or more of these
  settings changed has a lower mean absolute error (MAE) of its median at 09:00 UTC than K1-Ns
  (K1 with NESO's embedded solar forecast of the target hour as one more weather input, the base
  network of experiment 802), over the 37 development months that the screen did not use.
prediction: >-
  Written before any fit. Screen: the best of the 13 one-change arms scores 5 to 40 MW below K1-Ns's
  screen MAE (about 1% to 6%), and most arms lie within ±20 MW of K1-Ns; the
  best arm's screen score is biased low by the choice of the best of 13. Confirmation: the
  confirmed arm's MAE is 0 to 25 MW below K1-Ns's on the 37 months (0% to 3.3%). The interval
  half-width is unknown until the K1-Ns rows are paired with the arm's (the 62 MW of experiment 799
  belongs to its contrast of K1-L against K1, not to two refitted networks); seed noise alone
  suggests about 20 MW, so a gain of 25 MW could clear zero. Both outcomes are plausible, and the
  plan makes no prediction of
  which. Experiment 447 (a sweep of the S1 demand neural network for Primary substations, the
  substations that feed the 11 kV network) found that network insensitive to the same settings,
  so the probability that any arm is supported is about 25%.
decision_rule: >-
  Screen advance rule (set before any fit): an arm advances when its MAE over the 4 screen months
  and 3 seeds is at least 20 MW (about 3% of K1's screen MAE of 683 MW in experiment 799) below
  K1-Ns's on the same rows and is below K1-Ns's in at least 3 of the 4 months (a seed's outlier in
  one month can carry a screen mean); the
  best
  advancing arm of each axis (width and depth, dropout, learning rate, weight decay, batch size,
  series embedding) is kept, and a combined arm applies the kept arms of 2 or more axes together;
  at most the best single arm and the combined arm are confirmed. Confirmation: each confirmed arm
  minus the stored K1-Ns chains of experiment 802 on the 37 non-screen months, seeds 0, 1, and 2,
  09:00 UTC, MAE of the median against INDO, a 97.5% interval
  (Bonferroni across the 2 contrasts) from 20,000 resamples of whole calendar months through
  `studies.bootstrap.bootstrap_difference_at_level`, and a t interval over the 37 monthly
  differences at the same level. Each confirmed arm is read on its own: it is better when both
  upper bounds are below its threshold, worse when both lower bounds are above 0 MW, and unresolved
  otherwise. The verdict is supported when at least one confirmed arm is better; inconclusive when
  no arm is better and at least one is unresolved; not supported when every confirmed arm is worse,
  or when no arm advanced from the screen (nothing is confirmed, and the screen alone cannot support
  anything). One chosen arm is one draw, so a worse arm does not refute the hypothesis for the other
  settings. The threshold is 0 MW, because a change of sizes or settings adds no pipeline step; an
  arm whose mean chain time exceeds 2 times K1-Ns's (taken from the time log of the folder that
  holds the reference chains) gets a threshold of -0.02 times K1-Ns's MAE instead. No small-gain
  verdict is defined.
benchmark: >-
  The stored K1-Ns of experiment 802 (arm `k1-ns`, 09:00 UTC, seeds 0, 1, and 2, commit
  `e611216e4` of its branch `ml-exp-pvlive-oracle-gb-part-2b`), as the reference of every
  contrast. The stored K1 of experiment 799 (arm `k1`) is a second, descriptive reference with no
  verdict, and so are 799's benchmarks (`GK` 870 MW, NESO's forecast 650 MW).
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the 11-quantile score, and coverage
  and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
verdict: inconclusive
best_arm: >-
  None. The best-screened arm, `all256` (every hidden layer 256 units wide), scored 760.3 MW on the
  37 confirmation months against 745.2 MW for K1-Ns: +15.2 MW, 97.5% bootstrap interval -40.1 to
  +74.3 MW, t interval -30.8 to +61.0 MW.
headline: >-
  A K1 with every hidden layer 256 units wide (`all256`) scored 30 MW below K1-Ns, the reference K1
  with NESO's solar forecast, on the 4 screen months, and 15 MW above it on the other 37 months
  (97.5% bootstrap interval -40 to +74 MW), so the interval cannot tell better from worse. Of the 13
  one-change arms, 2 (`all256` and `enc2`) passed the screen, and so did the combined arm that
  applies both. The two confirmed arms (`all256` and the combined arm) scored 15.2 and 14.3 MW above
  K1-Ns, and combining the two changes scored no better than the wider layers alone. Learning rate,
  weight decay, batch size, mixer depth, and mixer width moved the screen MAE by 14.2 MW or less.
lessons: >-
  The screen's gain was most likely selection from noise rather than a property of wider layers,
  although we did not test this. The screen scored 13 arms on 4 months, and the best of 13 noisy
  scores is biased low. Per-seed differences from K1-Ns on the screen ranged from -57.5 MW (`emb16`)
  to +123.0 MW (`drop20`), and those of the two confirmed arms on the confirmation months from -9.6
  to +29.0 MW. The 4 screen months were also easier than the rest: K1-Ns scored 661.4 MW there
  and 745.2 MW on the other 37 months. Dropout was the one setting with a clear effect, and the
  effect was harmful in both directions (dropout 0 gave +26.7 MW and dropout 0.2 gave +100.7 MW on
  the screen), so, of the three dropout values tried, 0.1 had the lowest screen MAE. The sweep found
  no sign that K1-Ns is too small
  or badly trained for national demand, but it could not rule out a gain of up to about 50 MW.
take_home_message: >-
  Making the demand neural network wider, or wider and deeper, did not lower its error in
  forecasting Great Britain's next-day national demand: an arm that looked 30 MW better on 4 test
  months was 15 MW worse on the other 37, and the combined arm did no better. Other learning rates,
  weight decays, and batch sizes were tried only on the 4 screen months and moved the error by 4 MW
  or less, so they were not worth confirming.
  with an interval wide enough to hide a gain or a loss of about 50 MW. So the sweep found no sign
  that the network's size or settings limit its error, but it could not rule out a gain of up to
  about 50 MW. The earlier finding that a better solar input removes most of the network's gap to
  the system operator's forecast is one place to look next.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Expect tuning K1-Ns's widths, depth, learning rate, weight decay, or batch size to give no gain
    that this sweep could detect (about 50 MW or more) for national demand, and note that only two
    arms were confirmed: on the screen, 9 of the 13 one-change arms were
    within 17 MW of K1-Ns, and the two arms confirmed on 37 other months scored 14 to 15 MW above
    K1-Ns, with intervals that include zero (table under "Verdict: inconclusive").
  - >-
    Keep dropout at 0.1: dropout 0 scored 26.7 MW and dropout 0.2 scored 100.7 MW above K1-Ns on
    the screen (table under "Screen: 13 one-change arms on 4 months").
  - >-
    Screen on more than 4 months, or discount a screen gain by the selection bias of the best of
    several arms: this screen's 30 MW gain became +15 MW on 37 other months ("Screen against
    confirmation").
  - >-
    Plan for a confirmation interval about 115 to 130 MW wide (half-widths of 57 to 65 MW) when two
    refitted
    K1 networks are compared over 37 months with 3 seeds; a gain under about 50 MW cannot be shown
    (Confirmation).
---

**We asked whether the size and the training settings of the neural network K1 limit how well it
forecasts Great Britain's next-day national electricity demand.** K1 is the network of [experiment
799 (GB part 2: the K1 network)](../00799-national-demand-gb-part-2-k1-network/result.md). Its
sizes and settings came unchanged from our forecast of the demand at substations. Its variant K1-Ns
also takes NESO's forecast of embedded solar output for the target hour as one more weather input,
as in [experiment 802 (GB part 2b: a PV_Live oracle for
K1)](../00802-national-demand-gb-part-2b-pvlive-oracle/result.md),
and is the reference in every comparison below. We changed one size or setting at a time in 13 arms
(variants of K1-Ns, defined under "Arms" below),
for example making every hidden layer 256 units wide, and scored the arms on 4 test months. We then
scored the best single arm that passed the screen (`all256`) and the combined arm on the 37 other
months, against K1-Ns's stored forecasts from experiment 802. The mean absolute error (MAE, in
megawatts, smaller is better) of
the median forecast against NESO's national demand outturn (INDO) did not improve: the width arm
that looked 30 MW better on the 4 screen months was 15 MW worse on the other 37, and the intervals
cannot tell better from worse.

## Verdict: inconclusive

**No confirmed arm beat K1-Ns, and the confirmation could not show a loss either.** The decision
rule (see the front matter) classifies each confirmed arm as better, worse, or unresolved. Both
confirmed
arms are unresolved, so the verdict is inconclusive. The sweep neither supports nor refutes the
hypothesis, because a gain or a loss of up to about 50 MW would not have been visible.

| Confirmed arm | What it is | MAE on 37 months | K1-Ns MAE | Difference | 97.5% bootstrap interval | 97.5% t interval | Reading |
|---|---|---|---|---|---|---|---|
| `all256` | every hidden layer 256 units wide | 760.3 MW | 745.2 MW | +15.2 MW | -40.1 to +74.3 MW | -30.8 to +61.0 MW | unresolved |
| `combined` | `all256` plus two-layer weather and date-time encoders | 759.4 MW | 745.2 MW | +14.3 MW | -41.9 to +88.0 MW | -34.4 to +62.4 MW | unresolved |

**The two changes do not add up.** On the screen, `all256` scored 30.4 MW below K1-Ns and `enc2`
(two-layer weather and date-time encoders) scored 25.9 MW below. The combined arm, which applies
both, scored 24.6 MW below, no better than either alone. On the 37 confirmation months the combined
arm scored the same as `all256`. An arm counted as better only if its interval's upper bound was
below 0 MW. The bar was not raised, because a change of sizes adds no step to the forecasting
pipeline, and neither arm's mean chain time (38 s and 46 s) reached twice K1-Ns's.

**Per-seed differences from K1-Ns on the 37 months ranged from -9.6 to +29.0 MW** (`all256`: +29.0,
-1.5, +18.0 MW for seeds 0, 1, and 2; `combined`: +26.6, -9.6, +25.8 MW). Arms that change a layer
size start from other initial weights than K1-Ns, so a per-seed difference mixes the effect of the
change with a different starting point. We report the per-seed differences without a verdict.

**The stored K1 of experiment 799 scored within 1 MW of both confirmed arms.** K1-Ns scored 14.6 MW
below that K1 on the same 37 months. That agrees with experiment 802's contrast of 15.3 MW, whose
interval was -57.1 to +15.0 MW. Neither difference has a verdict.

![Each confirmed arm's difference from K1-Ns on the screen and on the 37 confirmation months](screen_vs_confirmation.svg)

## Screen: 13 one-change arms on 4 months

**Only width and depth changes passed the screen.** **Dropout was the one setting whose change
clearly raised the MAE.** Each chain trains a network in 2 steps (step 1 from scratch, step 2
fine-tuning); a step stops at its epoch cap (100 epochs by default) or earlier, and the epoch with
the lowest held-out loss is kept. An arm advanced if it scored at least 20 MW below K1-Ns on the 4
screen months (2025-01,
2025-04, 2025-07, and 2025-10; 3 seeds) and below it in at least 3 of the 4 months. K1-Ns scored
661.4 MW on these months. The best arm's screen number is biased low, because it was picked as the
best of 13 arms.

| Arm | Change from K1-Ns | Screen MAE (MW) | Minus K1-Ns (MW) | Months below K1-Ns | Chains at epoch cap, step 1 | Median kept epoch, step 1 | Mean chain time (s) | Advanced |
|---|---|---|---|---|---|---|---|---|
| `enc128` | encoders 128 wide | 678.0 | +16.6 | 1 of 4 | 0 of 12 | 55.5 | 36 | no |
| `mix128` | mixer 128 wide | 647.1 | -14.2 | 4 of 4 | 1 of 12 | 71.0 | 37 | no |
| `all256` | every hidden layer 256 wide | 630.9 | -30.4 | 3 of 4 | 0 of 12 | 52.0 | 39 | yes |
| `mix3` | mixer with 3 hidden layers | 664.1 | +2.8 | 1 of 4 | 0 of 12 | 75.5 | 40 | no |
| `enc2` | weather and date-time encoders with 2 hidden layers | 635.5 | -25.9 | 4 of 4 | 2 of 12 | 78.0 | 44 | yes |
| `emb16` | series embedding 16 wide | 645.0 | -16.4 | 2 of 4 | 1 of 12 | 79.5 | 39 | no |
| `drop0` | no dropout | 688.1 | +26.7 | 2 of 4 | 0 of 12 | 59.5 | 34 | no |
| `drop20` | dropout 0.2 | 762.0 | +100.7 | 0 of 4 | 0 of 12 | 72.5 | 38 | no |
| `lr-up` | learning rates doubled | 659.5 | -1.9 | 2 of 4 | 0 of 12 | 56.5 | 34 | no |
| `lr-down` | learning rates halved, step 1 cap 200 epochs | 662.1 | +0.8 | 2 of 4 | 0 of 12 | 112.5 | 52 | no |
| `wd-up` | weight decay 1e-2 | 665.4 | +4.0 | 2 of 4 | 3 of 12 | 81.5 | 40 | no |
| `wd-down` | weight decay 1e-4 | 659.6 | -1.8 | 3 of 4 | 3 of 12 | 78.0 | 39 | no |
| `batch4k` | batch 4,096 | 657.9 | -3.4 | 3 of 4 | 0 of 12 | 35.0 | 68 | no |
| `combined` | `all256` and `enc2` together | 636.7 | -24.6 | 3 of 4 | 0 of 12 | 39.5 | 47 | yes |

![Each arm's screen MAE minus K1-Ns's, on the 4 screen months](sweep.svg)

**Learning rate, weight decay, and batch size (the six arms `lr-up` to `batch4k`) did not move the
screen MAE by more than 4 MW.**
Halving the learning rates (`lr-down`) took the step 1 cap to 200 epochs and still gave +0.8 MW, so
the 100-epoch cap did not limit K1-Ns. The step 2 (fine-tuning) cap was reached in 1 of 12 chains of
`mix3` and in no chain of any other arm. The two
weight-decay arms stopped at the cap in 3 of 12 chains each.

**Both a lower dropout (0) and a higher dropout (0.2) raised the screen MAE, so K1's 0.1 is the best
of the three values tried.** With no dropout the screen MAE rose by 26.7 MW, and with dropout 0.2 it
rose by 100.7 MW, and the January 2025 error alone rose from 775 MW to 1,100 MW with dropout 0.2.

**The screen advanced three arms, and selection from noise may explain the best one's gain.** The
best of 13 noisy scores is biased low, and the page does not estimate how much of the 30.4 MW is
selection. The confirmation, not the screen, is the test, and the confirmation did not repeat the
gain.

## Screen against confirmation

**The 4 screen months were easier than the other 37, and the gain did not carry over.** K1-Ns
scored 661.4 MW on the screen months and 745.2 MW on the confirmation months. The seed
differences of `all256` on the screen were -32.6, -8.3, and -50.3 MW, and on the confirmation
months +29.0, -1.5, and +18.0 MW. The difference of `all256` changes sign for seeds 0 and 2. We did
not run a further
test of what in the 4 months favoured wider layers, so selection is the explanation consistent with
the evidence, not a tested one.

## Training curves

**At one fold (2025-07) and one seed (0), the held-out loss flattened near the saved epoch in most
arms, and none of the arms showed a sharp rise.** The saved epoch is the held-out minimum by
construction, and each run stopped a few epochs after it. We did not check other folds or seeds. In
the chart, solid lines are the training loss and dashed lines are the held-out loss (the validation
weeks). In
step 2 (fine-tuning) the saved epoch was one of the first few in nearly every arm.

![Training and held-out loss of every arm at 2025-07, seed 0](loss_curves.svg)

## Checks

- **Median minus mean:** the plain average of the 11 stored quantiles stands in for the forecast
  mean (the mean is not stored). The gap for Great Britain was 2.0 MW for K1-Ns, 3.7 MW for
  `all256`, and 3.5 MW for the combined arm. The largest gap over every arm and series was 17.3 MW
  (`drop0`, Great Britain). The proxy is a skew indicator and understates the gap to the true mean.
- **Quantile score beside the MAE:** on the 37 months, the 11-quantile score was 211.8 for K1-Ns,
  221.5 for `all256`, and 222.1 for the combined arm, so the quantile score agrees with the MAE
  (both arms worse). Coverage of the 5% quantile was 8.0% for K1-Ns and 10.6% for both arms
  (coverage of the 95% quantile: 94.5% for K1-Ns and 92.4% to 92.6% for the two arms), so both wider
  networks were more over-confident in the
  lower tail. Pinball loss (the quantile score) at the 1%, 5%, 95%, and 99% quantiles: K1-Ns 42.1,
  121.1, 94.5, 25.1;
  `all256` 63.7, 144.0, 95.4, 25.5; combined 65.9, 146.0, 95.7, 26.2.
- **Audit triggers:** one of the conditions that call for an audit was met, because the result
  contradicts the prediction (0 to 25 MW
  below K1-Ns on the confirmation months, against 15 MW above). We recorded the selection
  explanation
  above and did not test it further. We leave the decision on an audit to the maintainer. No other
  trigger fired: the MAE and the quantile score agree, no nested arm beat the arm containing it,
  and no later experiment's design depends on this result.
- **Reproduction check:** a refit of K1-Ns on 2025-07, seed 0, matched experiment 802's stored
  chain on the layout, standardiser, target scale, knot count, and row counts. The epochs matched
  (68 in step 1 and 8 in step 2) and the test MAE was 639.8 MW against 638.9 MW stored (tolerance 15
  MW).
- **Provenance:** all 123 K1-Ns chains read from experiment 802's data folder carry the code
  fingerprint of its folder at the defining commit `e611216e4`.
- **Cost:** the sweep used 4.56 GPU-process-hours of the 15.55 allowed: reproduction check 0.01,
  screen step 1 1.81, screen step 2 0.16, and confirmation 2.58. A chain stopped by the operating
  system would have an understated time; none was stopped.

## Data bugs found and corrected

**We found no bug in the inputs.** The sweep changes no input: it reads experiment 799's row
tables, whose look-ahead reports (`09utc`, `12utc`, and the training targets, including the rule
that NESO's embedded solar forecast was issued before the origin) were clean at launch. The code
reviews found defects in this experiment's own scripts, all fixed before a chain ran: a report
command that read fields the chain did not write, a duplicated column in a Polars select, a hash
record that blocked a switch of the reference source, a launcher that counted a killed chain's
time up to the next launch, and a gate that let the first stage start before the reproduction
check passed.

## Limits

- **The confirmation could not rule out a loss or gain of up to about 50 MW.** The half-widths of
  the
  intervals were 57 and 65 MW, wider than the first guess of 20 MW, because the seed-to-seed
  variation of K1 networks is large (for each arm, the three per-seed differences span 30 MW or
  more).
- **Only 2 of the 3 arms that advanced were confirmed.** The rule confirms at most the best single
  arm (`all256`) and the combined arm of `all256` and `enc2`. Arms that failed the screen, such as
  `mix128` (14.2 MW below K1-Ns and below it in all 4 months, short of the 20 MW margin), were not
  tested further, and `enc2` alone was not confirmed. A real
  gain under the screen's 20 MW margin would have been missed.
- **The advance rule let an arm pass on 4 months of evidence.** The best arm's screen gain is biased
  low by picking the best of 13, and we did not estimate the size of that bias.
- **The scores cover one target and one issue time.** They are for Great Britain's national demand,
  forecast at 09:00 UTC for the next calendar day, from 2023 to 2026-05. The 14 grid supply point
  (GSP) group series were pooled only in training. The scores say nothing about substations or other
  targets.
- **The mixture size (3 components) and the epoch cap of step 2 were not varied.**

## Where a next gain might come from

**The sweep leaves dropout at 0.1 and finds no sign that K1-Ns is too small.** Experiment 802 found
that giving K1 the solar output that actually occurred removed 88% of K1's gap to NESO's own
forecast,
so one option is a better solar input rather than another size sweep. The choice belongs to the
roadmap.

## Arms

**Every arm except `combined` is K1-Ns with one change; `combined` makes two.** All arms issue their
forecast at 09:00 UTC, on the same inputs, rows, and two-step recipe; only sizes and training
settings differ. K1-Ns's values (those of K1) are: weather,
date-time, and lag encoders with one hidden layer of 64 units and 32 outputs; mixer with 2 hidden
layers of 64 units; series embedding 8 wide; dropout 0.1; step 1 learning rate 5e-4 and step 2
learning rate 2e-4; AdamW weight decay 1e-3; batch 16,384; 3 mixture components (not varied, because
447 found no effect and the mixture size is fixed inside the imported loss).

| Arm | Axis | Change from K1-Ns |
|---|---|---|
| `enc128` | width | the three encoders have 128 hidden units |
| `mix128` | width | the mixer has 128 hidden units |
| `all256` | width | every hidden layer has 256 units (the width that experiment 447's sweep of the Primary substation demand network hinted at) |
| `mix3` | depth | the mixer has 3 hidden layers |
| `enc2` | depth | each of the weather and date-time encoders has 2 hidden layers |
| `emb16` | embedding | the series embedding is 16 wide |
| `drop0` | dropout | no dropout |
| `drop20` | dropout | dropout 0.2 |
| `lr-up` | learning rate | both steps' rates doubled (1e-3 and 4e-4) |
| `lr-down` | learning rate | both steps' rates halved (2.5e-4 and 1e-4) |
| `wd-up` | weight decay | weight decay 1e-2 |
| `wd-down` | weight decay | weight decay 1e-4 |
| `batch4k` | batch | batch 4,096 (4 times as many updates per epoch) |
| `combined` | winners | the kept arm of each axis that advanced, together (`all256` and `enc2`) |

**Reference:** the stored `k1-ns` chains of experiment 802 on the 4 screen months and the other 37
months, seeds 0, 1, and 2, from `data/ml-experiments/00802-.../chains/k1-ns`. K1-Ns is not
refitted here. The stored `k1` chains of experiment 799 are a second, descriptive reference with no
verdict.
Experiment 802's commit `e611216e4` defines K1-Ns as the 799 arm `k1` with
`add_weather=("embedded_solar_forecast_gw",)`; the sweep builds that arm from 799's own `Arm` class,
and a check compares its layout with the layout stored in a K1-Ns chain's `summary.json`.

## Method

- **Architecture:** K1-Ns is K1 as in the Method section of experiment 799, with NESO's embedded
  solar forecast of the target hour (`embedded_solar_forecast_gw`) as one more weather-encoder
  input. Its sizes are set by `Gb804K1`, a subclass of 799's `GbK1` that rebuilds the three
  encoders, the lag encoder, both mixers, and the series embedding at the arm's widths and depths.
  Every arm trains on one `base_arm()`, so input columns, rows, and look-ahead rules are K1-Ns's
  (NESO's forecast is the one known at the origin, which 799's look-ahead test asserts for the
  column). A test compares the layout of `base_arm()` with K1-Ns's at each step.
- **Training regime:** experiment 710's two-step recipe as 799 runs it (step 1 trains on all
  ensemble-forecast rows and step 2 fine-tunes; experiment 710 asked whether the demand network can
  train on ECMWF ensemble forecasts alone), at 09:00 UTC, seeds 0, 1,
  and 2. The learning rates come from `dataclasses.replace` on 799's steps.
  `e00804_model.patched_training` sets `e00799_train.WEIGHT_DECAY` and `e00799_train.BATCH` (the
  trainer reads them as module constants) inside the chain's process, one arm per process, and the
  chain records the values the trainer read. Tests show that each setting takes effect, that an
  arm which keeps K1-Ns's layer sizes has the initial weights and outputs of `GbK1` for the same
  seed, and that `Gb804K1` loads a `GbK1` state dict. Resized arms start from other weights.
- **Measurement:** the MAE of the median against INDO at 09:00 UTC over the hours that experiment
  793 (GB part 1: data, benchmarks, and an additive model of national demand) scores, the
  11-quantile score, and coverage and pinball loss at the 1%, 5%, 95%, and 99%
  quantiles. Every arm mean is the mean over all hours and the 3 seeds. The intervals are a
  bootstrap over whole calendar months (20,000 resamples, `studies.bootstrap`) and a t interval
  over the 37 monthly differences, both at 97.5% (Bonferroni across 2 contrasts).
- **Reference:** the stored `k1-ns` chains of experiment 802 (commit `e611216e4` of its branch,
  now merged), seeds 0, 1, and 2, on all 41 months, read from its data folder. A reference chain is
  refused if it is unfinished, has a failure record, is from a smoke run, is capped in epochs or
  rows, or is of another arm. The screen and the confirmation record the sha256 of every reference
  chain they read and compare the records between steps. The stored K1 of experiment 799 is a
  descriptive second reference with no verdict.
- **Code:** the scorer, world builder, and trainer of 799 are imported unedited and pinned by
  sha256 (23 modules, the closure of the imports under `ml-experiments/`). The experiment owns its
  chain loop, which differs from 799's in the network class, the arm's steps, and the output root.
  The gate hashes the top-level scripts of this folder, so a chain finished under other code is
  refused at scoring.
- **Review gate (full tier):** two Opus plan reviews, four Opus code reviews (the last of the
  fixed code), and a real-device smoke test of one epoch of every arm, before the maintainer's
  manager session recorded the three review approvals (plan review, code review, smoke test) that
  every stage checks. Claude Opus ran the reviews.
- **Standing practices followed:** the data cleaning and look-ahead tests of 799 (no input
  changes), a time log with device for every chain, the loss history of every chain, model files
  saved in the data folder, a streamed scorer (peak memory of 3.4 GB measured for one chain
  process), the Checks list, and the loss-curve chart. The experiment uses no synthetic data, so it
  has no charts of synthetic generator output.

## Files

- `ml-experiments/00804-national-demand-gb-part-5-k1-size-and-training-sweep/e00804_settings.py`:
  the arm table, stages, and advance rule.
- `e00804_model.py`: `Gb804K1` and `patched_training`.
- `e00804_chain.py`, `e00804_launch.py`, `e00804_gate.py`, `e00804_pins.py`: the chain, the
  launcher with its refusals, stop lines, and signal handling, the review gate, and the pins.
- `e00804_report.py`: the screen, confirmation, reproduction, provenance, and checks commands.
- `e00804_figures.py` and `figures/e00804_write_figures.py`: the charts of this page.
- `test_e00804_code.py`, `test_e00804_torch.py`, `test_e00804_report.py`: the tests (the last runs
  the report end to end on synthetic chains and needs no `torch`).
- Imported unedited from `ml-experiments/00799-national-demand-gb-part-2-k1-network/`: the world
  builder, trainer, scorer, and paths.
- `data/ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/chains/k1-ns/`: read, the
  reference chains. `data/ml-experiments/00799-.../` holds the stored K1 chains and the row tables,
  read only.
- `data/ml-experiments/00804-.../`: written. `chains/<arm>/<month>/s<seed>/` holds each chain's
  `predictions.parquet`, `losses.json`, `summary.json`, `done.json`, and model files; `scores/`
  holds `screen.json`, `confirm.json`, `repro.json`, `median_minus_mean.json`, and the reference
  hash records; `logs/` holds the time log.
