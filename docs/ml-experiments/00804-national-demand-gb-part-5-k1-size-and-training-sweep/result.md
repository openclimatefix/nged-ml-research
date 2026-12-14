---
id: "00804"
slug: national-demand-gb-part-5-k1-size-and-training-sweep
title: >-
  Does a larger or differently trained K1 demand neural network forecast Great Britain's next-day
  national demand better than the K1 of experiment 799?
theme: hierarchy-and-pooling
also_relevant_to: []
status: planned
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
  settings changed has a lower mean absolute error (MAE) of its median at 09:00 UTC than the K1 of
  experiment 799, over the 37 development months that the screen did not use.
prediction: >-
  Written before any fit. Screen: the best of the 13 one-change arms scores 5 to 40 MW below K1's
  screen MAE (K1's screen MAE is 683 MW, so 1% to 6%), and most arms lie within ±20 MW of K1; the
  best arm's screen score is biased low by the choice of the best of 13. Confirmation: the
  confirmed arm's MAE is 0 to 25 MW below K1's on the 37 months (0% to 3.3%), and its interval
  contains zero. Experiment 447 found the Primary demand network insensitive to the same settings,
  so the most likely verdict is inconclusive or not supported.
decision_rule: >-
  Screen advance rule (set before any fit): an arm advances when its MAE over the 4 screen months
  and 3 seeds is at least 20 MW (about 3% of K1's 683 MW) below K1's on the same rows; the best
  advancing arm of each axis (width and depth, dropout, learning rate, weight decay, batch size,
  series embedding) is kept, and a combined arm applies the kept arms of 2 or more axes together;
  at most the best single arm and the combined arm are confirmed. Confirmation: each confirmed arm
  minus the stored 799 K1 on the 37 non-screen months, with the 41-month stored K1 rows restricted
  to those months, seeds 0, 1, and 2, 09:00 UTC, MAE of the median against INDO, a 97.5% interval
  (Bonferroni across the 2 contrasts) from 20,000 resamples of whole calendar months through
  `studies.bootstrap.bootstrap_difference_at_level`, and a t interval over the 37 monthly
  differences at the same level. Supported when both upper bounds are below 0 MW. The threshold is
  0 MW, because a change of sizes or settings adds no pipeline step; the refit time grows by at
  most the ratio reported, and an arm whose chain time exceeds 2 times K1's gets a threshold of
  -0.02 times K1's MAE instead. Refuted when both lower bounds are above 0 MW (the arm is worse).
  Inconclusive otherwise. No small-gain verdict is defined.
benchmark: >-
  The stored K1 of experiment 799 (arm `k1`, 09:00 UTC, seeds 0, 1, and 2), and its benchmarks
  (`GK` 870 MW, NESO's forecast 650 MW) read from experiment 799's stored scores.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the 11-quantile score, and coverage
  and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
---

**This page is the plan, written before any fit.** The first plain-language opening of the
write-up follows the results.

## Question and what is already known

**We ask whether K1's size and training settings limit its error on Great Britain's national
demand.** K1 is the demand neural network of [experiment
799](../00799-national-demand-gb-part-2-k1-network/result.md), which scored an MAE of 752 MW over
41 months at 09:00 UTC. Experiment 799 took K1's sizes and settings unchanged from Primary
substation demand in earlier experiments. Nobody has asked whether they suit national demand.

**What earlier sweeps found, and what this plan does not repeat.**

- **Experiment [447](../00447-demand-network-hyperparameter-sweep-on-the-s1-skeleton/result.md)**
  swept the hidden width, depth, Primary embedding, mixture components, dropout, weight decay,
  learning rate, schedule, batch size, and optimiser of the S1 network on Primary demand, on 3 folds
  and 2 seeds. No pre-registered change beat S1 by its margin. A width of 256 gained 0.042 points of
  CRPS on the screen and was a post hoc hint; its advice says not to adopt it on that evidence.
  S1 is a plain network without K1's lag encoder, so 447 does not settle K1.
- **Experiment [397](../00397-plain-and-attention-mixture-density-network-for-primary-demand/result.md)**
  chose width 64, 2 layers, 3 mixture components, and dropout 0.1 from a small grid, which is where
  K1's sizes come from. Experiment 443 swept a solar network, and no earlier page sweeps K1 itself.
- **Experiments [677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md)
  and [591](../00591-shared-lag-encoder-auxiliary-shift-depth-loss/result.md)** (the K1 ladder and
  the shared lag encoder) added components and tested no widths, dropout, or optimiser settings.
- **Experiments 779 to 781 (France)** tested only the epoch cap and weight decay of 0.001 (781's
  limitations section says only one weight decay ran). Experiment 779's advice asks for a higher
  cap on step 1 because 210 of 214 chains ran all 60 epochs. Experiment 799 raised the cap to 100,
  and its stage D1 plan includes K1 with 200 epochs, so this plan does not vary the cap.
- **Nothing was found** that sweeps the lag encoder's width, the series-embedding width, or the
  learning rate of K1 on any series.

**Advice followed.** Experiment 447's advice (look for gains in inputs and lag design before
tuning) predicts a flat result, so this sweep is deliberately small; the plan departs from it
only because national demand is a new target with 15 pooled series rather than 16 Primaries and
because the 799 K1 has never been tuned for it.

## Arms

**Every arm is K1 with one change, issued at 09:00 UTC, on the same inputs, rows, and two-step
recipe; only sizes and training settings differ.** K1's values are: weather, date-time, and lag
encoders with one hidden layer of 64 units and 32 outputs; mixer with 2 hidden layers of 64 units;
series embedding 8 wide; dropout 0.1; step 1 learning rate 5e-4 and step 2 learning rate 2e-4;
AdamW weight decay 1e-3; batch 16,384; 3 mixture components (not varied, because 447 found no
effect and the mixture size is fixed inside the imported loss).

| Arm | Axis | Change from K1 |
|---|---|---|
| `enc128` | width | the three encoders have 128 hidden units |
| `mix128` | width | the mixer has 128 hidden units |
| `all256` | width | every hidden layer has 256 units (the hint of 447) |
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
| `combined` | winners | the best advancing arm of each axis, together (run only if 2 or more axes advance) |

**Reference:** the stored K1 predictions of experiment 799 on the 4 screen months and the other 37
months, seeds 0, 1, and 2. K1 is not refitted.

## Stages, cost, and stop lines

| Stage | Content | Chains | Estimate (GPU-process-hours) | Stop line |
|---|---|---|---|---|
| S1 | the 13 one-change arms, 4 screen months (2025-01, 2025-04, 2025-07, 2025-10), 3 seeds | 156 | 3.3 | 5 |
| S2 | `combined`, 4 screen months, 3 seeds | 12 | 0.3 | 0.5 |
| C | the best single arm and `combined`, 37 other months, 3 seeds | up to 222 | 5.5 | 8 |

**Estimates use 799's measured 32 to 65 s a chain (mean about 50 s) times 1.5 for wider or deeper
networks.** Stage C runs only if an arm advances. The sweep has no stage D. Cores 26 to 31 and 1 GPU
process while the GPU is light; the chains run one at a time. A stop line is checked after each
chain; at the line the run stops and the manager decides.

## Selection, power, and bias

- **The screen ranks; it does not prove.** An arm's screen score is the best of 13 noisy numbers
  and is biased low, so no screen number is a finding, and every one is labelled interim.
- **The 20 MW advance margin is below the noise.** 799's paired intervals over 41 months have
  half-widths near 62 MW; on 4 months the half-width is larger, so the screen cannot tell a 20 MW
  difference from chance. The margin keeps the number of confirmed arms small. It does not
  establish a gain.
- **The confirmation can show only a large gain.** On 37 months the paired half-width is expected
  near 65 MW (about 8.6% of K1's MAE). A gain under about 65 MW is invisible, and the prediction
  of 0 to 25 MW means the most likely outcome is inconclusive. A no-gain result here does not show
  that K1's settings are optimal.

## Method

**These sections describe the plan and are filled in fully in the write-up.**

- **Architecture:** K1 as in experiment 799 (its Method section), with sizes set by `Gb804K1`, a
  subclass of 799's `GbK1` that rebuilds the encoders, the lag encoder, the mixer, and the series
  embedding at the arm's widths and depths. Input columns, rows, and look-ahead rules are the 799
  K1's, asserted by a test that compares each arm's column list with K1's.
- **Training regime:** experiment 710's two-step recipe as 799 runs it. Weight decay, batch size,
  and learning rate are set by `e00804_train.py`, which sets the settings of 799's `train_step`
  in the chain's own process (one arm per process) and has a test that K1's defaults reproduce 799's
  training loss on one fold to 1e-6. Seeds 0, 1, and 2.
- **Measurement:** as 799: MAE of the median against INDO at 09:00 UTC over the same hours, and
  CRPS over 11 quantiles, tail coverage and pinball loss. Intervals are month-block bootstrap and a
  t interval, as in "Decision rule". The scorer of 799 is imported unedited.
- **Standing practices followed:** the data cleaning and look-ahead tests of 799 (no input
  changes); a per-phase time log with device; the loss history saved for every chain, with a plot
  of one fold and one seed per arm; a streamed scorer (one seed at a time, peak memory under 4 GB,
  to be measured); model files saved in the data folder; a Checks list with the median-minus-mean
  forecast per series and the MAE beside every quantile-score contrast. There is no synthetic
  data, so no gallery is needed.
- **Review gate (full tier):** an Opus plan review; an Opus code review before any fit; an Opus
  review of the fixed code; a real-device smoke test (one epoch of every arm, on 2025-07 and
  seed 0, validation rows only, scratch folder); then the manager records the markers with
  `gate_record.py`. The phases script refuses a stage without its marker. The sha256 of every
  imported 799 file is pinned at launch, and the gate hashes the new folder's top-level `.py` files.

## Files

- `ml-experiments/00804-national-demand-gb-part-5-k1-size-and-training-sweep/e00804_settings.py`:
  the arm table and stages (to be written after the plan review).
- `e00804_model.py`: `Gb804K1`, the sized subclass of 799's `GbK1`.
- `e00804_train.py`: the training settings wrapper.
- `e00804_chain.py`, `e00804_launch.py`, `e00804_gate.py`, `e00804_report.py`: the chain, launcher
  with its phase and marker checks, and the report and figures.
- Imported unedited from `ml-experiments/00799-national-demand-gb-part-2-k1-network/`: the world
  builder, trainer, chain, scorer, and paths. Reads the stored K1 predictions and the 793 tables
  from `data/ml-experiments/`; writes `data/ml-experiments/00804-.../`.
