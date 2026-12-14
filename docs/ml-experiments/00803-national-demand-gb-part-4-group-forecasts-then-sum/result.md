---
id: "00803"
slug: national-demand-gb-part-4-group-forecasts-then-sum
title: >-
  Does forecasting Great Britain's 14 grid supply point groups first, and then learning how to sum
  their forecasts, beat a neural network that forecasts national demand directly?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs]
status: planned
date: 2026-12-14
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: about 2,500 short chains (stage 1 fits, stage 2
  fits, fine-tunes), their forecasts for the 14 groups and Great Britain, the model state files,
  and the scores, all private. (2) More than one defensible design: yes (how the stage 2 training
  forecasts are made out of fold, what the summation network reads, whether the encoders are
  frozen copies), so each choice is fixed below with its reason. (3) Spans code whose callers
  cannot be named without searching: yes, it imports experiment 799's world builder, network,
  trainer, and scorer. New fit code, so the full review tier.
hypothesis: >-
  A neural network that sums the forecasts of Great Britain's 14 grid supply point (GSP) groups,
  with the forecasts of each group made by experiment 799's K1 network trained on the 14 groups
  alone, forecasts the next British calendar day's hourly national demand, issued at 09:00 UTC on
  the day before, with a lower mean absolute error (MAE) of its median than experiment 799's `K1`
  (which forecasts the national series directly), over the 41 development months January 2023 to
  May 2026.
prediction: >-
  Written before any fit. Experiment 799's K1 scored 752 MW over the 41 months. C1 (`H1` minus K1):
  `H1`'s MAE between 3% below and 6% above K1's, so 730 to 800 MW; the most likely result is a
  difference inside the interval's half-width of about 62 MW. C2 (`H2` minus K1): 0% to 7% above.
  C3 (`H3a` minus K1) and C4 (`H3b` minus K1): 4% below to 5% above. C5 (`H3a` minus `H1`) and C6
  (`H3b` minus `H1`): 0% to 4% below. C7 (`H1` minus `H2`): 0% to 3% below. The plain sum of the 14
  group medians has an MAE 8% to 20% above K1's, because the groups are netted AGV demand and the
  national series is INDO. On the 4 screen months, the control whose stage 2 reads in-sample group
  forecasts (`H1-ins`) scores 2% to 10% above `H1`. The group MAE of stage 1 is within 3% of
  K1's group MAE.
decision_rule: >-
  Exploratory family of 7 contrasts (C1 to C7), each with a 99.29% interval (Bonferroni across 7)
  from 20,000 resamples of whole calendar months of target days over the seeds 0, 1, and 2, through
  `studies.bootstrap.bootstrap_difference_at_level`, and a t interval over the 41 monthly
  differences that must agree in sign at the same level. The verdict reads C1 as experiment 799's
  C1 does, with `H1`'s MAE against 0.98 times K1's: supported when the upper bound is below zero
  and the t interval agrees; small gain when that interval contains zero and the plain
  difference's upper bound is below zero; refuted when the plain difference's lower bound is above
  zero; inconclusive otherwise. The 2% threshold is set by the cost of adopting two networks
  (stage 1 and stage 2) and a GPU refit of 5 stage 1 fits each month, where K1 needs one network.
  C2 to C7 set no verdict, and each reports its interval and its sign. The `H1-ins` and `H1-held`
  controls are outside the family and use a 95% interval.
benchmark: >-
  Experiment 799's `K1` (stored forecasts, same folds, seeds, and origin), and experiment 793's
  stored `GK`, NESO's day-ahead forecast, the debiased NESO forecast, and the climatology, as
  descriptive references.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the 11-quantile score, and the
  coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it, as in experiment 799;
  for each group, the MAE of the median against the group's settled take.
verdict: null
---

**Status: plan, awaiting the Opus plan review. No code has run and no number exists.**

## The question in plain words

Great Britain's national demand is the sum of the demand in 14 regions, the grid supply point (GSP)
groups. [Experiment 799](../00799-national-demand-gb-part-2-k1-network/result.md) trained one neural
network, K1, on the national series and the 14 groups together, and read off the national forecast.
This experiment asks whether a different route does better: first forecast each of the 14 groups,
then train a second, small neural network that reads the 14 group forecasts and outputs the national
forecast. A further arm lets the national task adjust the 14 group forecasters.

## Arms

- **`K1` (reference):** experiment 799's stored chains, unchanged, plus experiment 793's stored GAM
  with a Kalman filter (`GK`) and NESO's stored forecasts.
- **Stage 1 (shared by every `H` arm):** one K1 network (experiment 799's `GbK1`, the same two-step
  recipe) trained on the 14 group series only, with no national rows. It forecasts each group's
  hourly demand as a mixture of three Gaussians. Stage 1 differs from K1 in that its training
  rows hold no national series, so `H1` minus K1 changes the route and the training rows together.
- **`H1` (two stages, frozen group forecasters):** stage 2 is a summation network that reads (a)
  for each of the 14 groups, five quantiles of its forecast (q05, q25, q50, q75, q95), standardised
  with the group's training mean and standard deviation (70 inputs); (b) the lag block of
  experiment 799's national row (the national demand one day and one week earlier, as known at
  09:00 UTC, with the same vintage rules); and (c) the national population-weighted weather and the
  British calendar columns of experiment 799's national row, read by a fresh weather encoder and a
  fresh date-time encoder with K1's widths. The encoders are not copies of stage 1's: stage 1's
  encoders take a group embedding as an input, and no national embedding exists because stage 1
  has no national rows. The mixer is K1's two-layer mixer. The output is the national mixture of 3
  Gaussians, and the three means add the prediction of a ridge regression of the standardised
  national target on the 14 group medians, fitted on the stage 2 training rows only.
- **`H2` (summation sees only the 14 forecasts):** `H1` without the weather and date-time encoders.
  The ridge offset and the national lag block stay, because the 14 groups are netted AGV demand
  and the national series is INDO, so the summation needs the national level to learn the mapping.
  `H1` minus `H2` therefore asks whether the national weather and calendar add anything beyond the
  group forecasts and the national lags.
- **`H3a` and `H3b` (fine-tuned by the national task):** start from `H1`, unfreeze the stage 1
  network, and train stage 1 and stage 2 together on the national negative log-likelihood, with the
  group negative log-likelihood added at weight 0 (`H3a`) or 1 (`H3b`). Both run, because the cost
  is about one stage 1 fit each.
- **Descriptive references, not arms:** the plain sum of the 14 group medians against INDO, and a
  ridge regression of INDO on the 14 group medians and the national lags (`H0`), fitted on the
  stage 2 training rows.
- **Controls on the 4 screen months only:** `H1-ins` (stage 2 trained on stage 1's in-sample
  forecasts of its own training rows) shows the size of the training-data trap; `H1-held` (stage 2
  trained only on the one week in 12 that stage 1 held out for early stopping) tests the cheap
  alternative to the out-of-fold forecasts.

## Design choices that the plan fixes

- **Stage 2's training forecasts are out of fold.** For each fold and seed, the training weeks
  split into 4 interleaved groups of 4-week blocks (block number modulo 4), with a 3-day embargo
  on each side of a block. For each group, a stage 1 network trains on the other three groups (with
  experiment 799's held weeks for early stopping and its two steps) and forecasts the held group.
  The 4 sets of forecasts together cover every stage 2 training row, and a fifth stage 1 network,
  trained on all the training rows, forecasts the test month. The out-of-fold networks see 75% of
  the rows, so their forecasts are slightly worse than the test month's, and stage 2 trusts the
  group forecasts slightly too little. The cost is 5 stage 1 fits per fold and seed. `H1-ins` and
  `H1-held` test that the choice matters.
- **Training window.** The first ECMWF ensemble run on file (15 October 2020) binds, not the
  regional targets (from 10 August 2020) or the regional lags (from about 3 September 2020), so
  stage 1's window equals experiment 799's. Lockdown days are dropped as in 799. The first fold,
  January 2023, has about 14,000 national hours of out-of-fold forecasts for stage 2. The plan
  stops if any fold has fewer than 10,000 hours, and the page prints the count per fold.
- **Targets and lags.** Every training target is its value as of the fold's training cutoff
  (experiment 799's `apply_training_targets`). Group lags are the vintage-aware settlement runs of
  799.
- **Look-ahead.** Every input is known at the 09:00 UTC origin, exactly as in 799, and the new code
  adds three checks to 799's `assert_known_at_origin` and look-ahead script: (a) no out-of-fold
  network's training rows touch the held block or its embargo; (b) every row's stage 2 input comes
  from a network that did not train on that row's target day; (c) a canary run replaces the test
  month's targets with random values and checks that every stored test forecast is unchanged.
- **Folds, seeds, scorer.** The same 41 folds, 3 seeds, origin, scored rows, and metric as 799,
  through 799's scorer functions imported unedited. Seeds pair stage 1 seed to stage 2 seed.
- **Screen, and the hold on the full run.** The screen runs on experiment 799's plain K1 recipe,
  with no pre-training. The full 41-fold run is held until the verdict of experiment 799's pre-
  training stage (D1) is known. If the pre-trained K1 (`K1-P`) wins, it becomes one extra arm. The 4
  screen months of 799 with 3 seeds run first. The futility gate stops the experiment when `H1`'s
  screen MAE exceeds K1's screen MAE (683 MW) by more than 8%, or when more than 5% of chains fail.
  799 showed a 4-month screen understated K1's gap to NESO, so the screen gates futility only and
  supports no claim.
- **Power.** Experiment 799's like-for-like paired intervals (the same network on the same rows) were
  about ±62 MW wide, 8% of K1's MAE, so a 2% gain (15 MW) cannot be resolved on 41 months of one
  national series. The prediction above says so before any fit.

## Group-level and structure outputs

- **Group scores:** the MAE of each group's median forecast from stage 1 against the group's settled
  take, beside K1's stored group forecasts, as a table and a chart. Elexon's open settlement data
  page states no licence. The maintainer agreed on 2026-12-14 that performance statistics derived
  from Elexon data may be published, so the page attributes the source to Elexon and publishes
  statistics only, with no raw Elexon series.
- **What the summation learned:** the network has no attention, so the page plots the average
  derivative of the national median with respect to each group's median (over the test rows, per
  fold, with the spread over folds), the `H0` ridge coefficients beside them, and the same
  derivative at the hours of the day.
- **Plots:** the 14 group forecasts and the national forecast against actuals for four winter days
  and four summer days, the losses of
  stage 1, stage 2, and `H3` for one fold and seed per arm, the monthly differences of each
  contrast, and a list of every input bug found.

## Compute

- **Slots:** cores 26 to 31, one GPU process while the GPU is light, `systemd-run --user`,
  `.venv/bin/python` (no `uv run` inside the unit), torch 2.15.0, `taskset`, one BLAS thread,
  `MemoryMax=12G`.
- **Estimate:** experiment 799's chains took 0.0094 to 0.046 GPU-process-hours each. The screen
  holds 12 (month, seed) pairs of 5 stage 1 fits, 12 × 2 `H3` fine-tunes, and the stage 2 fits (on
  the CPU), about 1.5 to 3 GPU-process-hours. The other 37 months hold 111 pairs, about 7 to 14
  GPU-process-hours, with 4 to 8 for the `H3` fine-tunes. The stop line is 25 GPU-process-hours for
  the whole experiment. If the first full chain projects above that, the plan drops the out-of-fold
  folds from 4 to 3 and asks the manager first.
- **Memory:** the scorer streams one fold and one seed at a time, as 799's does. The stage 2 rows
  are about 14,000 to 40,000 rows of 90 inputs, so peak memory stays under the 12 GB cap.
- **Review gate:** full tier. Opus plan review, Opus code review, a fixed-code review, a real-device
  smoke test, and markers recorded by the manager, in `gate_record` format. The gate hashes the new
  folder's top-level `.py` files and checks the imported 799 files against pinned sha256 values,
  recorded at launch.

## Standing practices

Followed: cleaned data (799's tables), monthly refits, saved models, stored predictions as
references, a screen first, tails and pinball loss, plots of the forecasts, loss plots, origin-time
inputs by test, streamed scoring, a per-phase time log, a draft pull request, and a handover file.
Not applicable: load-shift scenarios, synthetic data, and NGED generator data (none is involved).
Prior advice followed: expect paired intervals of about ±62 MW and set no finer threshold; judge a
network against NESO on all 41 months, not the screen; run a control on 3 seeds before reading it.

## Files

Planned, in `ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum/`: `e00803_settings.py`
(arms, stages, contrasts), `e00803_oof.py` (the 4-fold split with the embargo), `e00803_stage2.py`
(summation network and ridge offset), `e00803_chain.py`, `e00803_launch.py`, `e00803_score.py`
(wrapper over 799's scorer), `e00803_lookahead.py`, and `e00803_gate.py`. Imported unedited from
`ml-experiments/00799-national-demand-gb-part-2-k1-network/`: the world, model, train, and score
modules. Inputs: experiment 799's tables and stored chains and experiment 793's benchmarks, read only,
under `DATA_PATH_INTERNAL`. Outputs: `data/ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum/`.
