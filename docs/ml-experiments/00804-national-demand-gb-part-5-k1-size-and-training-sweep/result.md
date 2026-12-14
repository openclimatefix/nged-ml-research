---
id: "00804"
slug: national-demand-gb-part-5-k1-size-and-training-sweep
title: >-
  Does a larger or differently trained K1 demand neural network forecast Great Britain's next-day
  national demand better than K1 with NESO's solar forecast input?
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
  which. Experiment 447 found the Primary demand network insensitive to the same settings,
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
---

**This page is the plan, written before any fit.** The first plain-language opening of the
write-up follows the results.

## Question and what is already known

**We ask whether the size and training settings of K1 with NESO's solar forecast limit its error
on Great Britain's national demand.** K1 is the demand neural network of [experiment
799](../00799-national-demand-gb-part-2-k1-network/result.md), which scored an MAE of 752 MW over
41 months at 09:00 UTC. Experiment 799 took K1's sizes and settings unchanged from Primary
substation demand in earlier experiments. The maintainer decided on 2026-12-14 that every Great
Britain network takes NESO's embedded solar forecast as an input, so the base network of this sweep
is K1-Ns of experiment 802 (GB part 2b, the PV_Live oracle, whose page is not merged yet), which is
K1 plus the column `embedded_solar_forecast_gw` (NESO's forecast of embedded solar output in
gigawatts for the target hour) in the weather encoder. Nobody has asked whether K1's sizes and
settings suit national demand.

**What earlier sweeps found, and what this plan does not repeat.**

- **Experiment [447](../00447-demand-network-hyperparameter-sweep-on-the-s1-skeleton/result.md)**
  swept the hidden width, depth, Primary embedding, mixture components, dropout, weight decay,
  learning rate, schedule, batch size, and optimiser of the S1 network on Primary demand, on 3 folds
  and 2 seeds. No pre-registered change beat S1 by its margin. A width of 256 gained 0.042 points of
  CRPS on the screen and was a post hoc hint; its advice says not to adopt it on that evidence.
  S1 is a plain network without K1's lag encoder, so 447 does not settle K1.
- **Experiment
[397](../00397-plain-and-attention-mixture-density-network-for-primary-demand/result.md)**
  chose width 64, 2 layers, 3 mixture components, and dropout 0.1 from a small grid, which is where
  K1's sizes come from. Experiment 443 swept a solar network, and no earlier page sweeps K1 itself.
- **Experiments
[677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md)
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

**Every arm is K1-Ns with one change, issued at 09:00 UTC, on the same inputs, rows, and two-step
recipe; only sizes and training settings differ.** K1-Ns's values (those of K1) are: weather,
date-time, and lag
encoders with one hidden layer of 64 units and 32 outputs; mixer with 2 hidden layers of 64 units;
series embedding 8 wide; dropout 0.1; step 1 learning rate 5e-4 and step 2 learning rate 2e-4;
AdamW weight decay 1e-3; batch 16,384; 3 mixture components (not varied, because 447 found no
effect and the mixture size is fixed inside the imported loss).

| Arm | Axis | Change from K1-Ns |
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

**Reference:** the stored `k1-ns` chains of experiment 802 on the 4 screen months and the other 37
months, seeds 0, 1, and 2, from `data/ml-experiments/00802-.../chains/k1-ns`. K1-Ns is not
refitted, and the confirmation waits until experiment 802's stage B has produced all 41 months.
The stored `k1` chains of experiment 799 are a second, descriptive reference with no verdict.
Experiment 802's commit `e611216e4` defines K1-Ns as the 799 arm `k1` with
`add_weather=("embedded_solar_forecast_gw",)`; the sweep builds that arm from 799's own `Arm` class,
and a check compares its layout with the layout stored in a K1-Ns chain's `summary.json`.

## Reference chains, checks, and what happens if they do not arrive

- **Scoring the screen waits for experiment 802's 12 screen chains** (4 months, 3 seeds, arm
  `k1-ns`); stage S1 can run before them. The confirmation waits for all 111 chains of the 37 other
  months. Experiment 802's stage B is gated on its own screen and can stop early. If it stops
  without the 37 months, the reference is refitted here: stage R refits K1-Ns on all 41 months with
  3 seeds (123 chains, about 1.2 GPU-process-hours, stop line 2), after
  `scores/reference_source.json`
  names `804`. The screen is then scored against stage R's chains, and the 12 screen chains of
  experiment 802 are no longer used.
- **Before S1, one reproduction check.** Stage `repro` refits K1-Ns once (2025-07, seed 0) with this
  experiment's code, and `e00804_report.py repro` compares it with experiment 802's stored chain.
  The layout, the standardiser, the target scale, the number of knots, and the row counts must be
  equal; each step's epochs may differ by at most 3, and the test MAE by at most 15 MW (below the
  20 MW advance margin; GPU arithmetic is not exactly reproducible). The launcher refuses stage S1
  until `scores/repro.json` records a pass. A failure stops the sweep and goes to the manager.
  The stored chain is always experiment 802's, even after a switch to stage R.
- **Provenance.** `e00804_report.py provenance` compares the code fingerprint recorded in each
  reference chain's `done.json` with the fingerprint of experiment 802's folder at commit
  `e611216e4`, and the code review diffs the K1-Ns path of 802's chain script against 799's chain. A
  mismatch is disclosed on the page.
- **Reference chain checks.** A reference chain is refused if it is unfinished, has a failure record
  beside it, is from a smoke run, is capped in epochs or rows, or is not of the arm `k1-ns`. The
  screen records the sha256 of the 12 screen chains' `summary.json`, `predictions.parquet`, and
  `done.json`, and the confirmation records them for all 111 chains and compares the 12 screen
  chains with the screen's record. Records are kept per reference source (802 or 804), so a recorded
  switch to stage R starts new records. The score files also store the code fingerprints of the
  reference chains that were read.
- **Descriptive contrast.** Beside each confirmed contrast, the page reports the arm's MAE minus
  the stored K1's of experiment 799 and K1-Ns minus K1 (experiment 802's contrast C3 reports the
  same difference with an interval), with no verdict. The per-seed differences of the arms that
  change a layer size are descriptive, because those arms start from other initial weights.
- **Where K1-Ns's chain time comes from.** The mean chain time of K1-Ns is read from the time log
  of the folder that holds the reference chains.

## Stages, cost, and stop lines

| Stage | Content | Chains | Estimate (GPU-process-hours) | Stop line |
|---|---|---|---|---|
| S1 | the 13 one-change arms, 4 screen months (2025-01, 2025-04, 2025-07, 2025-10), 3 seeds | 156 | 3.3 | 5 |
| S2 | `combined`, 4 screen months, 3 seeds | 12 | 0.3 | 0.5 |
| C | the best single arm and `combined`, 37 other months, 3 seeds | up to 222 | 5.5 | 8 |
| repro | K1-Ns refitted once (2025-07, seed 0) | 1 | 0.01 | 0.05 |
| R | K1-Ns on all 41 months, 3 seeds, only if experiment 802's chains never arrive | 123 | 1.2 | 2 |

**Estimates use 799's measured 32 to 65 s a chain (mean about 50 s) times 1.5 for wider or deeper
networks.** Stage C runs only if an arm advances. The sweep stops at 15.55 GPU-process-hours in all.
Cores 26 to 31 and 1 GPU
process while the GPU is light; the chains run one at a time. A stop line is checked after each
chain; at the line the run stops and the manager decides.

## Selection, power, and bias

- **The screen ranks; it does not prove.** An arm's screen score is the best of 13 noisy numbers
  and is biased low, so no screen number is a finding, and every one is labelled interim.
- **The screen advances do-nothing arms by chance.** With 13 arms, 3 seeds, and 4 months, the
  chance that an arm with no true effect passes the 20 MW rule is about 45% to 55% before the
  3-of-4-months rule, and the best of 13 do-nothing arms sits about 17 MW below K1 by chance. The
  3-of-4-months rule cuts that chance; the stage-C confirmation, not the screen, decides.
- **The confirmation resolution is not yet known.** The 62 MW half-width of experiment 799 belongs
  to its contrast of K1-L against K1. Two refitted networks share rows and differ by seed noise, for
  which about 20 MW is a first guess. The measured half-width of the K1-Ns pair is read from the
  screen arms against K1-Ns, and the stage-C report states the half-width of each confirmed
  contrast. A gain under that width cannot be shown.
- **Arms that keep K1-Ns's layer sizes start from K1-Ns's initial weights for the same seed.** The
`lr`,
  `wd`, `drop`, and `batch` arms differ from K1 only in the training settings. The width, depth,
  and embedding arms change the weight shapes and cannot share K1-Ns's start, so the report lists
  each
  arm's per-seed differences from K1-Ns beside the pooled difference.
- **`lr-down` mostly tests the epoch cap.** 33 of 126 K1 chains hit the 100-epoch cap of step 1, so
  a halved learning rate would be stopped before it converges. `lr-down` raises the step 1 cap to
  200 epochs, which makes it a test of both settings together, and the report gives the count of
  chains at their cap for every arm and step.

## Method

**These sections describe the plan and are filled in fully in the write-up.**

- **Architecture:** K1-Ns, which is K1 as in experiment 799 (its Method section) with NESO's
  embedded solar forecast of the target hour as one more weather-encoder input, with sizes set by
  `Gb804K1`, a
  subclass of 799's `GbK1` that rebuilds the encoders, the lag encoder, the mixer, and the series
  embedding at the arm's widths and depths. Input columns, rows, and look-ahead rules are K1-Ns's
  (NESO's forecast is the one known at
  the origin, which 799's look-ahead test asserts for the column), and every arm trains on the one
  `base_arm()` (K1-Ns's columns), which a test compares with K1-Ns's layout at each step
  (`test_the_shared_base_arm_has_k1_ns_columns_at_every_step`).
- **Training regime:** experiment 710's two-step recipe as 799 runs it. The learning rates come
  from `dataclasses.replace` on 799's steps. `e00804_model.patched_training` sets
  `e00799_train.WEIGHT_DECAY`
  and `e00799_train.BATCH` (the trainer reads them from its own module) in the chain's own process,
  one arm per process. Tests prove that each setting takes effect (AdamW's weight decay matches, and
  `batch4k` runs 4 times the optimiser steps per epoch), that the unchanged network has the initial
  weights and outputs of `GbK1` for the same seed, and
  that `Gb804K1` loads a `GbK1` state dict. Seeds 0, 1, and 2.
- **Measurement:** as 799: MAE of the median against INDO at 09:00 UTC over the same hours, and
  CRPS over 11 quantiles, tail coverage and pinball loss. Intervals are month-block bootstrap and a
  t interval, as in "Decision rule". The scorer of 799 is imported unedited; the 799 chain loop is
  not, because it names `GbK1`, `arm.steps`, 799's data folder, and 799's gate. The experiment owns
  its chain loop
  (`e00804_chain.py`), its output root under `data/ml-experiments/00804-.../`, and a fingerprint of
  the 804 folder plus the pinned sha256 of every imported file. 799's row tables are read only, and
  their hash is recorded at launch. Experiment 802 is not merged, so no file of 802 is imported;
  its commit `e611216e4` is recorded as the definition of K1-Ns, and the stored K1-Ns chains are
  read from its data folder, whose chain files are hashed at the confirmation.
- **Standing practices followed:** the data cleaning and look-ahead tests of 799 (no input
  changes); a per-phase time log with device (a chain killed by SIGKILL gets a line whose seconds
  are a lower bound, so the GPU-hours the page quotes are then a lower bound too); the loss history
  saved for every chain, with a plot of one fold and one seed per arm; a streamed scorer (one seed at a time, peak memory under 4 GB,
  to be measured); model files saved in the data folder; a Checks list with the median-minus-mean
  forecast per series (the median minus the plain average of the 11 stored quantiles, a skew
  indicator that understates the gap between the median and the true mean, because the average
  weights the centre heavily) for every arm and for K1-Ns, and the MAE beside every quantile-score
  contrast. There is no synthetic
  data, so no gallery is needed.
- **Selection files are recomputed.** The confirmation recomputes the choice of arms from the screen
  scores instead of trusting `scores/screen.json`; a combined chain finished under another
  `combined_arm.json` counts as unfinished; stage C is refused until the combined arm's screen is
  scored; and a chain finished under another code fingerprint is refused at scoring.
- **Outputs of the report code:** each arm's MAE, its per-seed differences from K1-Ns, the count of
  chains at their epoch cap for each step, the median kept epoch, the mean chain time, the
  11-quantile
  score (CRPS), coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles, and the median
  minus the mean of the 11 stored quantiles per series. The figure code draws a chart of the sweep
  and
  the loss curves of one fold and one seed per arm.
- **Write-up contents:** a table of every setting against its screen MAE, a chart of the sweep,
  plain-word definitions of every arm, each arm's mean chain time and count of chains at their
  epoch cap, a list of every input bug found with how it was detected and corrected, and a
  statement of what the sweep does not show.
- **Pins.** Only the modules that the 804 scripts import at run time are pinned (the closure of
  their imports under `ml-experiments/`), not every file of the imported folders.
- **Review gate (full tier):** an Opus plan review; an Opus code review before any fit; an Opus
  review of the fixed code; a real-device smoke test (one epoch of every arm, on 2025-07 and
  seed 0, validation rows only, scratch folder); then the manager records the markers with
  `gate_record.py`. The phases script refuses a stage without its marker. The sha256 of every
  imported 799 file is pinned at launch, and the gate hashes the new folder's top-level `.py` files.

## Files

- `ml-experiments/00804-national-demand-gb-part-5-k1-size-and-training-sweep/e00804_settings.py`:
  the arm table, stages, and advance rule.
- `e00804_model.py`: `Gb804K1`, the sized subclass of 799's `GbK1`.
- `e00804_chain.py`, `e00804_launch.py`, `e00804_gate.py`, `e00804_report.py`,
  `e00804_figures.py`, `e00804_pins.py`: the chain, the launcher with its phase and marker checks,
  the scoring, checks, provenance, and reproduction report, the sweep chart and loss curves, and
  the pins of the imported modules.
- Imported unedited from `ml-experiments/00799-national-demand-gb-part-2-k1-network/`: the world
  builder, trainer, scorer, and paths. Reads the stored K1-Ns chains of experiment 802, the stored
  K1 chains and row tables of experiment 799, and the 793 tables from `data/ml-experiments/`;
  writes `data/ml-experiments/00804-.../`.
