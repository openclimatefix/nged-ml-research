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
  Anything else (not simple). (1) What gets stored: about 1,000 short chains (111 full-run pairs
  of month and seed, each with 5 stage 1 fits for H1 and H2, 5 for H1-all15, 3 stage 2 fits, and a
  ridge fit, plus the 12 screen pairs), their forecasts for the 14 groups and Great Britain, the
  model state files, and the scores, all private. (2) More than one defensible design: yes (how
  the stage 2 training forecasts are made out of fold, what the summation network reads, how the
  encoders are trained), so each choice is fixed below with its reason. (3) Spans code whose
  callers cannot be named without searching: yes, it imports experiment 799's world builder,
  network, trainer, and scorer. New fit code, so the full review tier.
hypothesis: >-
  A neural network that sums the forecasts of Great Britain's 14 grid supply point (GSP) groups,
  with the forecasts of each group made by experiment 799's K1 network trained on the 14 groups
  alone, and with NESO's embedded solar forecast as an input to the group networks and to the
  summation network, forecasts the next British calendar day's hourly national demand, issued at
  09:00 UTC on the day before, with a lower mean absolute error (MAE) of its median than
  experiment 802's `K1-Ns` (experiment 799's K1 given the same NESO solar forecast, which
  forecasts the national series directly), over the 41 development months January 2023 to May
  2026.
prediction: >-
  Written before any fit. Experiment 802's `K1-Ns` scored 661.4 MW on the 4 screen months against
  682.9 MW for experiment 799's K1 (3.1% lower), so the plan expects `K1-Ns` to score 700 to 735
  MW over the 41 months against K1's 752 MW. C1 (`H1` minus `K1-Ns`): `H1`'s MAE between 3% below
  and 6% above `K1-Ns`'s; the most likely result is a difference inside the interval's half-width
  of 62 to 100 MW. C2 (`H2` minus `K1-Ns`): 0% to 7% above. C3 (`H1-all15` minus `K1-Ns`) and C4
  (`H1-all15` minus `H1`) were added after the screen, in which `H1-all15` scored 6.4% below
  `K1-Ns` (interim): C3 expects 6% below to 3% above, and C4 expects 0% to 4% below `H1`. C5 (`H1`
  minus `H2`): 0% to 3% below. D1 (`K1-Ns` minus K1, descriptive): 2% to 7% below. D2 (`H1` minus
  K1, descriptive): 6% below to 3% above. The plain sum of the 14 group medians has an MAE 8% to
  20% above K1's, because the groups are netted AGV demand and the national series is INDO. On the
  4 screen months, `H1-ins` scores 2% to 10% above `H1`, and `H1-held` scores 0% to 8% above `H1`.
  The direction of the bias that the out-of-fold forecasts carry is not predicted; the plan
  measures it. Stage 1's group MAE is within 3% of K1-Ns's group MAE.
decision_rule: >-
  Exploratory family of 5 contrasts (C1 to C5), each with a 99% interval (Bonferroni across 5)
  from 20,000 resamples of whole calendar months of target days over the seeds 0, 1, and 2,
  through `studies.bootstrap.bootstrap_difference_at_level`, and a t interval over the 41 monthly
  differences that must agree in sign at the same level. The verdict reads C1 as experiment 799's
  C1 does, with `H1`'s MAE against 0.98 times `K1-Ns`'s: supported when the upper bound is below
  zero and the t interval agrees; small gain when that interval contains zero and the plain
  difference's upper bound is below zero; refuted when the plain difference's lower bound is above
  zero; inconclusive otherwise. C1 answers the practical question (does the two-stage system beat
  K1) and cannot attribute a difference to the route, because stage 1 trains on different rows
  from K1 (C4, `H1-all15` minus `H1`, separates the two). A verdict of supported needs a gain of
  roughly 10% to 15% (the 2% margin plus the half-width), because the interval's half-width is 62
  to 100 MW (8% to 13% of `K1-Ns`'s MAE), while the smallest gain worth adopting is 2%. The 2%
  threshold is set by the cost of adopting two networks (stage 1 and stage 2) and a GPU refit of 5
  stage 1 fits each month, where K1 needs one network. C3 reads the same rule with `H1-all15` in
  place of `H1` and carries its own label; C2, C4, and C5 set no verdict, and each reports its
  interval and its sign. The screen-only controls (`H1-ins`, `H1-held`) and the `H1-P` arm sit
  outside the family and use a 95% interval.
benchmark: >-
  Experiment 802's `K1-Ns` (stored forecasts, same folds, seeds, and origin) is the comparator,
  and experiment 799's `K1` is the second reference. Experiment 793's stored `GK`, NESO's
  day-ahead forecast, the debiased NESO forecast, and the climatology are descriptive references.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the 11-quantile score, and the
  coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it, as in experiment 799;
  for each group, the MAE of the median against the group's settled take.
verdict: null
---
**Status: plan, revised after the first Opus plan review (4 blocking findings, 10 to fix, 6 nits;
each answer is in `PLAN_REVIEW_TRIAGE.md` beside the code folder). Revised on 2026-12-14
after the screen, which dropped the `H3` arms from the full run (see "Revision after the screen").**

## Revision after the screen

**The full run drops `H3a` and `H3b`, because the screen showed that they equal `H1`.** On the 4
screen months and 3 seeds (12 pairs, interim, supporting no claim), the MAE of the median national
forecast was 634.9 MW for `H1`, 642.4 for `H2`, 632.0 for `H1-ins`, 791.2 for `H1-held`, 618.7 for
`H1-all15`, 661.4 for `K1-Ns`, and 682.9 for K1. The futility gate advanced.

- **`H3` kept `H1`'s weights in all 12 pairs.** `joint_kept_stage1` is true for `H3a` and for `H3b`
  in 12 of 12 pairs, so both arms forecast exactly what `H1` forecasts. In the pairs read, the
  joint training loss fell in every epoch while the held-week loss rose after the first epoch, so
  no epoch beat the starting point and the trainer's fallback fired. The cause is not known. Three
  suspects are untested: the learning rates (2e-5 for stage 1, 1e-4 for stage 2), the in-sample
  stage 1 forecasts in the joint training rows, and the clamped held weeks. `H3` therefore stays
  untested: nothing in the screen says whether a joint fine-tune can help.
- **`H1-all15` joins the family as a fourth arm; `H1` stays the verdict arm.** `H1-all15` trains
  stage 1 on the national series too, so it is K1's national forecaster plus a summation, not a
  group-first system. Its lower error says that the national rows help stage 1.
- **The full run:** 37 development months outside the screen, 3 seeds, arms `H1`, `H2`, and
  `H1-all15`, with `K1-Ns` and K1 as stored comparators. The family is C1 `H1` minus `K1-Ns`, C2
  `H2` minus `K1-Ns`, C3 `H1-all15` minus `K1-Ns`, C4 `H1-all15` minus `H1`, and C5 `H1` minus `H2`.
  C3 and C4 and their predictions were written after the screen, so the page labels them post hoc.
  D1 and D2 stay descriptive. The full run projects to about 5.2 GPU-process-hours (the screen
  measured 174 s per pair with both stage 1 bundles), and the whole experiment to about 5.8 of the
  20.

## The question in plain words

Great Britain's national demand is the sum of the demand in 14 regions, the grid supply point (GSP)
groups. [Experiment 799](../00799-national-demand-gb-part-2-k1-network/result.md) trained one neural
network, K1, on the national series and the 14 groups together, and read off the national forecast.
This experiment asks whether a different route does better: first forecast each of the 14 groups,
then train a second, small neural network that reads the 14 group forecasts and outputs the national
forecast. A further arm lets the national task adjust the 14 group forecasters.

## Arms

- **`K1-Ns` (comparator):** experiment 802's stored chains of experiment 799's K1 given NESO's
  embedded solar forecast for the target hour as one more weather column (41 months, 3 seeds, once
  experiment 802's stage B finishes). **`K1` (second reference):** experiment 799's stored chains,
  unchanged, plus experiment 793's stored `GK` and NESO's stored forecasts.
- **NESO's embedded solar forecast as an input (maintainer decision of 2026-12-14):** every stage 1
  network, including `H1-all15`'s K1, reads `embedded_solar_forecast_gw` as one more column of the
  weather block, as `K1-Ns` does. NESO publishes this forecast for Great Britain only, with no
  regional breakdown, so each group row carries the same national value, a nationwide solar signal
  and not a regional forecast. Stage 2 reads the column on the national row where it reads the
  national weather (`H1`, `H3a`, `H3b`, and the controls); `H2` has no weather encoder, so its only
  route to the forecast is through stage 1.
- **Stage 1 (shared by every `H` arm):** experiment 799's `GbK1` trained on the 14 group series
  only, with no national rows, through `e00799_train.train_step` unedited. Stage 1 therefore keeps
  799's behaviour of keeping the fine-tuned weights even when the held-out loss rose, for
  comparability with K1. It forecasts each group's hourly demand as a mixture of three Gaussians.
  `H1` minus K1 changes the route and the training rows together.
- **What stage 2 reads from stage 1:** for each group, the mean of the mixture (already in the
  group's standardised units), the logarithm of its standard deviation, and its skewness limited to
  the range -5 to 5, computed in closed form from the mixture's weights, means, and standard
  deviations. Each of the three is then standardised with its own mean and standard deviation over
  the stage 2 training rows (42 inputs for the 14 groups). Three reasons set this choice. The three
  Gaussian components have no fixed order, so two stage 1 networks (the 4 out-of-fold ones and the
  all-rows one) label them differently, and raw component parameters would mean different things in
  training and in the test month. The three moments do not depend on the labels. The moments are
  also differentiable, so the national loss reaches stage 1 in `H3`, which quantiles found by
  bisection do not allow. The group medians that the page scores still come from the quantiles.
- **`H1` (two stages, frozen group forecasters):** stage 2 reads the 42 moment inputs; the lag block
  of experiment 799's national row (the national demand one day and one week earlier as known at
  09:00 UTC, with the same vintage rules); and every other column that K1 reads for the national row
  (the weather means and spreads, the embedded-capacity columns, the temperature-history columns,
  the lead column, and the British calendar columns), through a fresh weather encoder and a fresh
  date-time encoder with K1's widths, and K1's two-layer mixer. The encoders are not copies of stage
  1's, because stage 1's encoders take a group embedding and no national embedding exists. The
  output is the national mixture of 3 Gaussians. The three means add the prediction of a ridge
  regression of the standardised national target on the 14 mixture means, fitted on the stage 2
  training rows only. The national series is used only for stage 2's targets, its lag block, and its
  weather and calendar columns; no K1 network output enters stage 2.
- **Stage 2's training recipe (`H1`, `H2`):** the rows are the national hours that have out-of-fold
  forecasts; 799's held weeks (one in 12) are the early-stopping rows; one step with flat weights
  and no recency weighting; AdamW with learning rate 5e-4 and weight decay 1e-3 (799's `BASE_LR` and
  `WEIGHT_DECAY`), batches of 2,048 rows, at most 200 epochs, patience 10, 799's gradient clipping
  and minimum improvement. Stage 2 has no monthly offset knots of its own; the national lags and the
  ridge offset carry the level. 799 showed that level error dominates K1's error, so this is a
  stated risk of the design.
- **`H2` (summation sees only the 14 forecasts and the lags):** `H1` without the weather and
  date-time encoders and without the other national-row columns. The ridge offset and the national
  lag block stay, because the groups are netted AGV demand and the national series is INDO, so the
  summation needs the national level to learn the mapping. `H1` minus `H2` asks whether the national
  weather and calendar columns add anything beyond the group forecasts and the national lags.
- **`H3a` and `H3b` (fine-tuned by the national task; screen only, dropped from the full run):**
  start from `H1`'s stage 2 and the all-rows stage 1 network, the network that forecasts the test
  month, because a fine-tuned out-of-fold network would not be the network that forecasts the test
  month. Stage 1 and stage 2 then train together on the national negative log-likelihood, with the
  group negative log-likelihood added at weight 0 (`H3a`) or 1 (`H3b`). The learning rate is 2e-5
  for stage 1 and 1e-4 for stage 2, at most 15 epochs, patience 3. The early-stopping rows are 799's
  held weeks, which the all-rows stage 1 network never trained on, so their group forecasts are out
  of sample. The trainer keeps `H1`'s weights when no epoch lowers the held-out loss, so `H3` then
  equals `H1`. Each pair's `summary.json` records `joint_kept_stage1` for `H3a` and `H3b`, and the
  page reports the rate per arm. On a pair where the flag is set, `H3` equals `H1`. The ridge offset
  stays fixed at its `H1` fit. Each `H3` chain logs its best epoch, whether the fallback to `H1`
  fired, and the gap between the joint-training loss and the held-week loss. The joint training rows
  carry in-sample stage 1 forecasts (the `H1-ins` condition), and the held weeks are the only guard
  against that; the page says so. A unit test checks that the national loss gives a non-zero
  gradient on stage 1's weights in `H3a`.
- **Descriptive references, not arms:** the plain sum of the 14 group medians against INDO, and a
  ridge regression of INDO on the 14 mixture means and the national lags (`H0`), fitted on the stage
  2 training rows.
- **Controls on the 4 screen months only:** `H1-ins` (stage 2 trained on stage 1's in-sample
  forecasts of its own training rows) shows the size of the training-data trap; `H1-held` (stage 2
  trained only on the one week in 12 that stage 1 held out for early stopping) tests the cheap
  alternative to the out-of-fold forecasts (it trains on the held weeks of even index and stops
  early on those of odd index); these two controls run on the screen only. `H1-all15` is a full-run
  arm: stage 1 is K1 trained on all 15 series, national rows kept, and stage 2 reads the 14 group
  outputs, the national lags, and the national weather columns like `H1`. `H1-all15` minus `H1` (C4)
  separates the training rows from the route.
- **`H1-P` (descriptive, outside the family):** `H1` with a stage 1 pre-trained as experiment 799's
  `K1-P`, run only when experiment 799's pre-training stage (D1) supports `K1-P` by 2026-12-19. If
  D1 has not reported by then, the full run goes ahead on plain K1 and `H1-P` is dropped. The family
  has 5 contrasts. Prediction: `H1-P` within 3% of `H1`. Its cost is not in the 20-hour line
  below and needs the manager's agreement.

## Design choices that the plan fixes

- **Stage 2's training forecasts are out of fold.** For each fold and seed, the training weeks split
  into 4 groups of blocks of 4 weeks (block number modulo 4), with a 3-day embargo on each side of a
  block. For each group, a stage 1 network trains on the other three groups (with 799's held weeks
  for early stopping, and both of 799's steps, including step 2's weights over the last 730 days
  with a 90-day half-life) and forecasts the held group. A fifth stage 1 network, trained on all the
  training rows, forecasts the test month. Every out-of-fold network reuses the fold's standardiser
  and target scale, so stage 2's inputs sit on one scale; the held block adds only a small amount of
  information to that scale (14 means and standard deviations over about 2 years of rows), which is
  acceptable.
- **The 3-day embargo.** A held block's targets appear as lag inputs of training rows up to 14 days
  after the block, because the group day lag searches up to 14 days back. Those targets are inputs
  there and not labels, so the embargo does not protect against target leakage. The material channel
  is the level of neighbouring days, which the knot rule below and the diagnostic address better
  than a longer embargo. The embargo is 3 days, as 799's embargo before the fold's cutoff.
- **K1's monthly offset knots can leak the held block's level.** An out-of-fold network fits the
  knots of the held block's months from rows on both sides of the block, so the held rows would read
  an interpolated level that a test month never has. The held block's rows therefore read the value
  of the last knot before the block (the code clamps `knot_position`). The same clamp applies to the
  held weeks that the all-rows network forecasts for `H3`'s early stop and for `H1-held`, because
  each held week sits between training weeks of its month and would otherwise read an interpolated
  level. The clamp reduces the leak and does not remove it, because that knot is still fitted with
  rows after the block in the same month. The page therefore prints, per fold, stage 1's group MAE
  and the spread of the monthly mean errors on the out-of-fold rows beside the same figures on the
  test month, and by year, because step 2's 730-day weights make blocks near the cutoff differ from
  blocks in 2020 and 2021. The futility gate prints this comparison. Whether the out-of-fold
  forecasts are better or worse than the test month's, and so whether stage 2 weights the group
  forecasts too much or too little, is not predicted; the comparison, `H1-ins`, and `H1-held`
  measure it.
- **Training window.** The first ECMWF ensemble run on file (15 October 2020) binds, not the
  regional targets (from 10 August 2020) or the regional lags (from about 3 September 2020), so
  stage 1's window equals experiment 799's. Experiment 799 drops the first two weeks after 15
  October 2020 for the temperature history, so target days start about 29 October 2020. January 2023
  has target days to about 28 December 2022, which is about 790 days, minus the lockdown days that
  799 drops (about 90, to be printed), so about 700 days or 16,800 hours, less the embargo hours.
  The page prints the exact count per fold. The 10,000-hour rule applies to the training rows of an
  out-of-fold network, which is the binding case: for January 2023 an out-of-fold network trains on
  three of four block groups (75%), loses 6 embargo days per held block, and loses one week in 12 to
  early stopping, about 10,700 hours. The page prints that count per fold. If a fold falls below
  10,000 hours, the code tries more out-of-fold groups. The rule is deterministic and applied per
  stage 1 mode from the fold's training hours: take the first count in 4, 5, 6, 7, 8 for which every
  out-of-fold network has at least 10,000 hours, and stop with exit code 10, for the manager to
  decide, if none does. Only January 2023 changes among the scored folds, to 5 groups (smallest
  network 10,033 hours in the smoke run), and the page flags it. Each pair's `summary.json` records
  the count as `folds_used`, and each pair's `diagnostics.json` records it as `oof_groups`, with the
  out-of-fold training hours of every network; the score files do not name the months. Each
  out-of-fold network's own held block is excluded from its early-stopping rows, so the held weeks
  inside block g, which reach stage 2 through network g, did not select network g's epoch. `H1-held`
  trains on about 1,400 hours in that fold and is exempt from the rule.
- **Targets and lags.** Every training target is its value as of the fold's training cutoff (799's
  `apply_training_targets`). Group lags are the vintage-aware settlement runs of 799. Group scores
  use the SF settlement run, as 799 does.
- **Look-ahead.** Every input is known at the 09:00 UTC origin, exactly as in 799, and the new code
  adds three checks to 799's `assert_known_at_origin` and look-ahead script: (a) no out-of-fold
  network's training rows touch the held block or its embargo; (b) every row's stage 2 input comes
  from a network that did not train on that row's target day (except in `H3` and `H1-ins`, which
  state it); (c) a canary run replaces the test month's targets with random values and checks that
  every stored test forecast is unchanged.
- **Folds, seeds, scorer.** The same 41 folds, 3 seeds, origin, scored rows, and metric as 799,
  through 799's scorer functions imported unedited. Stage 1 seed pairs with stage 2 seed.
- **Screen and the hold on the full run.** The screen runs on 799's plain K1 recipe, with no
  pre-training, on the 4 screen months with 3 seeds. The futility gate compares `H1`'s 3-seed mean
  MAE with `K1-Ns`'s 3-seed mean on the same rows (the comparator of C1, about 3% stricter than K1
  would be) and stops the experiment when `H1` is more than 8%
  above, or when more than 5% of chains fail. 799 showed a 4-month screen understated K1's gap to
  NESO, so the screen gates futility and supports no claim. The screen-only controls are
  descriptive. Four months give 4 resampling units (a t interval with 3 degrees of freedom) and
  paired half-widths about 3.2 times those of 41 months, so `H1-ins`, `H1-held`, and `H1-all15`
  against `H1` have half-widths of roughly 200 to 300 MW. They are point estimates with very wide
  intervals, `H1-all15` can flag a route or training-row effect only above about 30%, and no
  adoption decision rests on them. `H1-all15` minus `K1-Ns` isolates the route (the same 15-series
  network, summed against read off directly), and `H1` minus `H1-all15` isolates the training rows.
  The plain full run waits for experiment 799's pre-training verdict (D1) or 2026-12-19, as the
  manager ordered, and not for the `H1-P` arm, which runs afterwards if D1 supports `K1-P`.
- **Power.** The ±62 MW of 799's K1-L minus K1 is the narrowest figure available, because K1-L is a
  post-processing of K1's own forecasts. `H1` and K1 are different networks trained on different
  rows, so their paired interval sits between ±62 MW and the ±90 to ±100 MW of 799's K1 against `GK`
  and NESO, which is 8% to 13% of K1's MAE. A verdict of supported needs a gain of roughly 10% to
  15%, and a 2% gain (15 MW) cannot be resolved on 41 months of one national series.

## Group-level and structure outputs

- **Effect of the NESO input on the plan:** the contrasts C1 to C3 read against `K1-Ns` (so each
  tests the route and the stage 1 training rows, with the input held equal), and D1 (`K1-Ns` minus
  K1) and D2 (`H1` minus K1) are descriptive contrasts outside the family at the 95% interval. The
  family has 5 contrasts. The power is unchanged at 62 to 100 MW, and may be a little narrower
  because the two systems read the same input. The cost is unchanged, because the input is one more
  column and `K1-Ns`'s chains are stored.
- **Group scores (published):** for each group, the MAE and
  the mean error of stage 1's median forecast against the group's settled take (the SF run), beside
  the group forecasts of `K1-Ns` (experiment 802) and K1, as a table and a chart of those
  statistics. The page states: "Group demand: Elexon, settlement data for the 14 GSP groups (the GSP
  group take of each settlement run), from [Elexon's open settlement
  data](https://elexon.co.uk/data/open-settlement-data), read on [date]. The page states no licence.
  With the maintainer's agreement of 2026-12-14, this page publishes only performance statistics
  derived from the data, the mean absolute error and mean error of each group, and no Elexon time
  series. We thank Elexon for publishing the data."
- **Group time series (private):** the plots of the 14 group forecasts against the group actuals
  stay in the private report folder, because a forecast plotted against its actuals discloses them.
  The page publishes the national panel (INDO is NESO data) and the group statistics only.
- **What the summation learned:** the network has no attention, so the page plots the average
  derivative of the national median with respect to each group's mixture mean (over the test rows,
  per fold, with the spread over folds), the `H0` ridge coefficients beside them, and the same
  derivative at each hour of the day. Every pair stores each arm's stage 2 network (`stage2.pt`) and
  the fine-tuned stage 1 of `H3a` and `H3b` (`stage1_finetuned.pt`), so the figure needs no refit.
  The figure's code lives in a separate folder (`ml-experiments/00803-.../figures/`), so writing it
  changes no hashed top-level script and no finished pair becomes stale. `H3` stores held-week
  (`val`) rows from its fine-tuned stage 1, like every other arm.
- **Plots:** the national forecast against INDO for four winter days and four summer days, the
  losses of stage 1, stage 2, and `H3` for one fold and seed per arm, the monthly differences of
  each contrast, and the out-of-fold against test-month diagnostics. The write-up lists every input
  bug found, how each was detected, and how it was corrected.
- **Sources and licences:** NESO's INDO and day-ahead forecast and embedded forecasts under the
  [NESO Open Data Licence v1.0](https://www.neso.energy/data-portal/neso-open-licence), attributed
  "Supported by National Energy System Operator Open Data"; the BMRS national demand outturn under
  [Elexon's BMRS
  licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/);
  [ECMWF ENS forecasts](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/)
  processed by dynamical.org under CC BY 4.0 and [ECMWF's terms of
  use](https://apps.ecmwf.int/datasets/licences/general/); the population weights from the [2021 and
  2022 Census output areas](https://www.nomisweb.co.uk/sources/census_2021) and [GOV.UK bank
  holidays](https://www.gov.uk/bank-holidays) under the Open Government Licence v3.0.

## Compute

- **Slots:** cores 26 to 31, one GPU process while the GPU is light, `systemd-run --user`,
  `.venv/bin/python` (no `uv run` inside the unit), torch 2.15.0, `taskset`, one BLAS thread,
  `MemoryMax=12G`.
- **Budget:** experiment 803 has its own line of at most 20 GPU-process-hours in total (screen and
  full run), set by the manager, and draws nothing from experiment 799's part.
- **Per-fit figures:** 799's chains took 0.0094 GPU-process-hours each over 273 chains (15 series,
  all rows, two steps). An out-of-fold stage 1 fit has 14 series and 75% of the rows, so about
  0.0066 hours, and the all-rows fit about 0.0088. The plan uses 0.0094 as the central figure and
  0.02 as the upper figure, and replaces both by the mean wall time of the screen's 12 measured
  stage 1 bundles, which hold the 60 fits (each bundle builds the fold, fits 5 networks, and makes
  every forecast), before the full run
  starts. An `H3` fine-tune runs at most 15 epochs of two networks, about
  0.005 hours centrally and 0.01 at most. Stage 2 fits run on the CPU.
- **Sums:** the screen took 0.58 GPU-process-hours (12 pairs, 60 stage 1 fits, 60 `H1-all15` fits,
  and 24 fine-tunes). The full run has 111 pairs with 555 stage 1 fits and 555 `H1-all15` fits,
  about 5.2 hours at the screen's measured 174 s per pair, and the whole experiment about 5.8 hours.
- **Known limit of the screen scorer's projection:** `projected_full_stage1_hours` measures only the
  `groups` stage 1 bundle, so the re-run screen will report about 2.7 GPU-process-hours for the full
  run's stage 1, where the real figure with both bundles (`groups` and `all15`) is about 5.2. The
  12-hour stop line still holds.
- **Stop lines:** 4 GPU-process-hours for the screen, 12 for the stage 1 fits of the full run, and
  20 in all (the fine-tune line of 3 is unused). The screen's measured mean time per fit projects
  the 555 full-run fits; if the projection exceeds the 12-hour line, the plan asks the manager
  before the full run starts. Dropping from 4 to 3 out-of-fold groups saves a fifth of the fits and
  cuts the out-of-fold training rows to two thirds, which worsens the 10,000-hour count, so it is an
  option and not the default.
- **Memory:** the scorer streams one fold and one seed at a time, as 799's does. The stage 2 rows
  are about 17,000 to 40,000 rows of a few hundred inputs, so peak memory stays under the 12 GB cap;
  the run records the measured peak.
- **Review gate:** full tier. Opus plan review, Opus code review, a fixed-code review, a real-device
  smoke test, and markers recorded by the manager, in `gate_record` format. The gate hashes the new
  folder's top-level `.py` files and checks the imported 799 files against pinned sha256 values,
  recorded at launch.

## Standing practices

Followed: cleaned data (799's tables), monthly refits, saved models, stored predictions as
references, a screen first, tails and pinball loss, plots of the forecasts, loss plots, origin-time
inputs by test, streamed scoring, a per-phase time log, a draft pull request, and a handover file.
Not applicable: load-shift scenarios, synthetic data, and NGED generator data (none is involved).
Prior advice followed: expect paired intervals of 62 to 100 MW and set no finer threshold; judge a
network against NESO on all 41 months, not the screen; run a control on 3 seeds before reading it.

## Files

Planned, in `ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum/`:
`e00803_settings.py` (arms, stages, contrasts), `e00803_oof.py` (the 4-fold split with the embargo
and the knot clamp), `e00803_stage2.py` (summation network, mixture moments, and ridge offset),
`e00803_chain.py`, `e00803_launch.py`, `e00803_score.py` (wrapper over 799's scorer),
`e00803_lookahead.py`, `e00803_gate.py`, and `test_e00803_code.py` (the gradient test, the canary,
that every attribute imported from 799 exists, that a failure record keeps the traceback, and that
the exit codes differ). Imported unedited from
`ml-experiments/00799-national-demand-gb-part-2-k1-network/`: the world, model, train, and score
modules. Inputs: experiment 799's tables and stored chains and experiment 793's benchmarks, read
only, under `DATA_PATH_INTERNAL`. Outputs:
`data/ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum/`.
