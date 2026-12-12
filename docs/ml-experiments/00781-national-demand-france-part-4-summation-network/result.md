---
id: "00781"
slug: national-demand-france-part-4-summation-network
title: >-
  Does a small neural network that reads the 12 regional demand forecasts give a better forecast
  of French national demand than the national series' own forecast?
theme: hierarchy-and-pooling
also_relevant_to: [weather-products-and-blending]
status: planned
kind: other
size: >-
  Anything else (not simple). (1) What gets stored: 216 small fits (24 folds, 3 seeds, 3 arms),
  their national forecasts, and the scores, all private. (2) More than one defensible design: yes
  (the inputs of the summation network, its width, the training window of stored forecasts), so
  each choice is fixed in this plan. (3) Spans code whose callers cannot be named without
  searching: no; the code is new and reads experiment 779's stored forecasts. A new fit, so the
  full review tier.
hypothesis: >-
  A small neural network that reads experiment 779's forecasts for the 12 French regions and for
  France, all made without seeing their own month, forecasts the next French calendar day's hourly
  national demand, issued at 08:00 UTC on the day before, with a lower mean absolute error (MAE) of
  its median than experiment 779's forecast for the France series, by at least 1% of that MAE,
  over the 24 development months July 2024 to June 2026; and the regional forecasts carry the
  gain, because the same network given only the France forecast does worse.
prediction: >-
  Written before any fit. C1 (the summation network `N` against 0.99 times K1's France forecast):
  `N`'s MAE 1% to 4% below K1's. C2 (`N` minus the same network given only the France forecast,
  arm `F`): -0.5% to -3% of `F`'s MAE. C3 (`N` minus the scaled sum of the regional medians, arm
  `S`): -2% to -6% of `S`'s MAE.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of whole calendar months of target days and the seeds 0, 1, and 2 through
  `studies.bootstrap.bootstrap_difference_at_level`, with each seed of `N`, `F`, and `S` paired
  with the same seed of experiment 779's forecasts and a t-test over the 24 monthly differences
  required to agree in sign at the same level. C1 is the per-row loss of `N` minus 0.99 times the
  per-row loss of K1's France forecast, C2 is `N`'s MAE minus `F`'s, and C3 is `N`'s MAE minus
  `S`'s; losses are absolute errors in MW. Supported: C1's and C2's upper bounds are below zero.
  Small gain: C1's interval contains zero, the plain difference of `N`'s MAE and K1's has an upper
  bound below zero, and C2's upper bound is below zero. Partly supported: C1's upper bound, or the
  plain difference's, is below zero and C2's interval contains zero (the gain is recalibration,
  not the regions). Refuted: the plain difference's lower bound is above zero. Inconclusive
  otherwise. The 1% threshold is set by the cost of adopting the summation network: it trains in
  minutes on stored forecasts and adds no new data, but it adds a stage to the forecast. C3 sets
  no verdict.
benchmark: >-
  Experiment 779's forecast for the France series (K1), the France-only twin (`F`), the scaled sum
  of the regional medians (`S`), experiment 778's additive model with a Kalman filter (`GK`), RTE's
  day-ahead forecast, the debiased RTE forecast, and the month-by-hour climatology, on the same
  rows.
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  mean absolute percentage error, the MAE normalised by mean load, the quantile score (CRPS over 11
  quantiles), and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles beside it.
---

**This experiment is planned and has not run, and runs only after experiment 779 (national demand
France part 2: the K1 neural network on France and its regions) has a verdict.** The series plan,
with the data, the basis, the origin time, the folds, and the finalist rule shared by all four
parts, is on the [national demand plan page](../national-demand-france-plan.md).

**We will ask whether the national forecast improves when a small neural network combines the 12
regional forecasts, instead of taking the national series' own forecast or adding up the regions.**
[Experiment 779 (national demand France part 2: the K1 neural network on France and its
regions)](../00779-national-demand-france-part-2-k1-network/result.md) trains one neural network
on France and its 12 regions together, and stores a forecast for every series. Weather-forecast
errors are correlated across neighbouring regions, so a plain sum of the 12 regional medians adds
up 12 correlated errors, and the sum of 12 medians is not the median of the sum. In Great Britain,
the national solar forecast improved when the forecasts of the grid supply points were passed
through a learned summation network instead of being added up. This experiment tests the same idea
on French demand.

## The arms

- **`N`, the summation network:** a small neural network that reads the 11 quantiles of the 12
  regional forecasts and of the France forecast, and outputs the national forecast.
- **`F`, the France-only twin:** `N` with the 12 regional forecasts removed, so `F` reads only the
  France forecast's quantiles, the hour, the day type, and the temperature. `F` learns the same
  recalibration on past errors as `N`, so `N` against `F` credits the regions alone.
- **`S`, the scaled sum:** the sum of the 12 regional medians, mapped to ENTSO-E's basis by a
  straight line fitted per hour of the French day on the same training forecasts. The line carries
  any difference left between the rescaled regional series and ENTSO-E's national load.
- **K1:** experiment 779's own forecast for the France series, the benchmark the hypothesis names.

## Amendments before the first fit

**The code departs from the plan above in the ways listed here, each written before any fit or
score existed.** The planned text above is left as it was, so the commit order still shows what
was planned first.

- **The loss is the negative log-likelihood of the three-Gaussian mixture, not a quantile loss.**
  K1 trains on that likelihood (`e00779_train.py` in [experiment
  779](../00779-national-demand-france-part-2-k1-network/result.md)), and the plan asks for K1's
  loss, so "quantile loss" in the plan was a slip.
- **Each input column is standardised by its own training mean and standard deviation, and the
  target by the training mean and standard deviation of France's actual load.** K1 standardises
  its target the same way. The plan's division of every quantile by the France series' training
  mean puts the 12 regional columns on scales about 5 to 20 times smaller than the France columns, so
  per-column standardisation gives every input the same scale at the first gradient step. The
  stored quantiles are already in MW on ENTSO-E's basis, so no input is multiplied back to MW.
- **The networks run on the CPU, and the stop line of 3 process-hours counts every device.** Each
  network has about 15,000 weights and trains on 8,000 to 24,000 rows, so reading the stored
  forecasts takes longer than the fit, and the GPU is shared with other experiments. A `measure`
  phase times one chain of each arm before the screen and projects the whole run; `--device cuda`
  stays available.
- **Four hyperparameters the plan leaves open are fixed here:** AdamW's weight decay 0.001 (K1's
  value), 1,024 rows per gradient step, a gradient-norm clip of 1.0, and an improvement of more
  than 0.00001 in the held-out loss to reset the patience count.
- **The scaled sum `S` gives a median only, and its 24 hourly lines are fitted on the training and
  held-out rows together.** A closed-form line needs no early stopping. `S` therefore enters C3
  and the MAE tables, and has no CRPS, coverage, or pinball loss.
- **A training row must have a known actual load that experiment 778 did not fill, lie outside
  every lockdown, and have a temperature.** The plan names only the 3-day embargo.
- **Each stored month is accepted only if its chain is finished, is not a smoke run, has no epoch
  cap, covers the whole month for all 13 series, and held out no day on or after its own month's
  first day.** The look-ahead test repeats the last condition on every training, held-out, and
  test row.
- **The verdict mapping treats a C2 interval above zero beside a gain over K1 as inconclusive.**
  The plan's mapping does not name that case.
- **`small gain` also covers a C1 interval above zero, not only one containing zero, when the
  plain contrast and C2 are both below zero.** C1 above zero with the plain contrast below zero
  means `N` beats K1 by a margin decisively under 1%. Under the plan's wording that case, with the
  regions shown to carry the gain (C2 below zero), fell to `inconclusive`, while the same intervals
  with C2 merely containing zero gave `partly supported`: a stronger result received a weaker
  verdict. A test checks every pair of interval positions that C1 and the plain contrast can take
  together, and finds no other case where moving an interval in `N`'s favour weakens the verdict.
- **A bound counts as below or above zero only when the bootstrap bound and the t bound agree.**
  The plan requires the two to agree in sign; an interval where they disagree counts as
  containing zero.
- **The scorer also prints the MAE of the seed-averaged median of every seeded system.** The
  planned contrasts keep the per-seed pairing, as experiment 779 asks later experiments to state.
- **The reference rows add experiment 778's additive model without a Kalman filter (`G`) and the
  same-hour-last-week forecast** to the benchmarks the plan names.
- **No 09:00 UTC twin of `N` is fitted, because experiment 779's stored 09:00 UTC twin forecasts
  start in July 2024.** A twin of `N` trained on twin forecasts would have none for July 2023 to
  June 2024, so its first folds could not meet the 12-month minimum. The series plan asks every
  part to score a twin. A possible exploratory follow-up, outside the planned contrasts, applies
  each fold's 08:00 UTC-trained `N` to the twin's test forecasts and the temperature of the run of
  the day before, with no new fit. That follow-up needs a second set of test rows, a look-ahead
  rule for the later ENS run, and twin benchmarks in the scorer, so this experiment leaves it out.
- **The figures add a single day-ahead forecast with its 1% to 99% and 10% to 90% bands, the error
  by hour of the French day and by month, and `N`'s attributions by input group.** An attribution
  is the absolute gradient of the mixture mean times each standardised input, summed over a group
  (France, each region, hour, day type, temperature) and shown as a share. The day-ahead forecast
  is the whole horizon of one forecast, since every forecast covers one French day.
- **Each network chain also writes `attributions.json`, and the look-ahead test writes
  `lookahead/counts.json`.**

## Known limits of the code

The two code reviews left these findings, which the code does not fix:

- **The look-ahead test's check on the training end is weak.** The test compares each source
  chain's newest held-out day with the target month, but held weeks are one in 12, so that day
  falls weeks before the month (for the June 2026 chain, 19 April 2026). The check could miss a
  chain that trained into its own month. Experiment 779's own look-ahead test makes the full check
  on the stored forecasts this experiment reads.
- **The look-ahead test uses experiment 778's fixed 9-hour ENS publication delay, not Dynamical's
  commit times.** Every forecast reads the 00:00 UTC ENS run of two days before the target day and
  is issued at 08:00 UTC on the day before, so the margin is about 23 hours and the result does not
  change. The fall-back to an earlier run on a late day comes from experiment 778's weather table.
- **The scaled sum `S` is exported with the quantile kind but holds only the 0.5 quantile.** `S`
  is a median forecast, so it has no CRPS, coverage, or pinball loss.
- **No code checks that experiment 779 has a verdict before this experiment runs.** The manager's
  gate makes that check.
- **The launcher does not check its own CPU affinity.** Only the `systemd-run` command in
  `HANDOVER.md` holds the run to cores 24 to 29 and a 16 GB memory cap.
- **`--max-epochs` on a real run is refused with exit code 6 (a failed chain) rather than 9 (refused
  arguments).** The run is still refused.
- **`verdict.json` holds C1 and C2 but not the plain contrast of `N` against K1**, which decides the
  "small gain" and "refuted" verdicts. `final.json` holds the plain contrast.
- **Some functions return or take a bare `dict` rather than a typed dictionary.**

## Method (planned)

### Architecture

- **Inputs of `N`:** for each target hour, the 11 quantiles of each of the 12 regional forecasts
  and of the France forecast, each multiplied back to MW by its series' training mean and divided
  by the France series' training mean; the hour of the French day; the day type (weekday,
  Saturday, Sunday, public holiday, bridge day); and the national population-weighted ENS mean
  2 m temperature from the run of two days before.
- **Network:** two hidden layers of width 64 with GELU activations, and an output of a mixture of
  three Gaussian components read as 11 quantiles, the output layer of K1.
- **Origin time:** every input is a stored forecast issued at 08:00 UTC on the day before, or a
  column of experiment 779 that experiment 778's look-ahead test covers.

### Training regime

- **Training rows:** for each test month, experiment 779's stored forecasts of every month from July
  2023 to the month before the test month (at least 12 months), each made by the fold whose test
  month it is, so no training forecast saw its own month. Training ends at the test month's first
  day minus 3 days.
- **Target:** ENTSO-E's actual load for France, divided by the France series' training mean.
- **Fit:** the quantile loss of K1, AdamW at learning rate 0.001, up to 200 epochs, patience 20,
  early stopping on one held week in 12, grouped by valid time.
- **Folds and seeds:** the 24 monthly folds from July 2024, seeds 0, 1, and 2, each seed of `N`,
  `F`, and `S` reading the same seed of experiment 779's forecasts.
- **Compute:** under 2 GPU-process-hours, stop line 3. Every fitted network and its loss history is
  saved.

### Measurement

- **Rows, metrics, and screen:** as in experiment 779. The screen months advance unless `N`'s
  screen MAE is more than 10% above K1's.
- **Sealed block:** no forecast from 1 July 2026 is scored here; the series plan's finalist rule
  decides what is scored there.
- **Regional basis:** the regional forecasts sit on ENTSO-E's basis only through experiment 778's
  trailing rescaling, which removes the level difference between the consolidated and real-time
  regional series but not a difference in their shape within a day.
- **Figures:** a winter week of `N`, `S`, K1, and RTE against measured demand; the correlation of
  the regional errors across regions; and the training and validation losses of one fold and
  seed per arm.

## Method (draft)

**This draft describes the code as written; the numbers it promises are filled in after the
run.**

### Architecture

- **Inputs of `N` (173 columns):** the 11 quantiles (1% to 99%) of experiment 779's K1 forecast for
  France and for each of the 12 regions, in MW on ENTSO-E's basis; 24 one-hot columns for the hour
  of the French day; 5 one-hot columns for the day type (weekday, Saturday, Sunday, public holiday,
  bridge day, where a holiday overrides a bridge day); and the national population-weighted mean
  2 m temperature of the ENS 00:00 UTC run of two days before, from experiment 778's
  `weather_08utc` table.
- **Inputs of `F` (41 columns):** the same, without the 12 regional forecasts.
- **Network:** experiment 397's multi-layer perceptron as K1 uses it, with two hidden layers of
  width 64 and GELU activations, and a head giving a mixture of three Gaussian components, with
  the log standard deviation clamped to between -3 and 3. The 11 quantiles are read from the
  mixture by bisection and sorted.
- **`S`:** for each hour of the French day, an ordinary least-squares line from the sum of the 12
  regional medians to ENTSO-E's actual load.
- **Origin time:** every stored forecast was issued at 08:00 UTC on the day before its target day
  by the K1 fold whose test month is the forecast's own month. The look-ahead test refuses any
  training or held-out row from the test month or later, any row whose stored forecast came from a
  chain that trained into the row's own month, any training row less than 3 days before the test
  month, any test row outside the test month, and any test row that carries an actual load.

### Training regime

- **Training rows:** for each test month, every stored month from July 2023 to the month before
  the test month (12 to 35 months), with the last 3 days before the test month removed. Rows with
  a missing or filled actual load, a lockdown, or no temperature are dropped.
- **Early stopping:** one week in 12, by experiment 779's held-week rule, is held out; every hour
  of a held week is held together.
- **Fit:** the mixture's negative log-likelihood, AdamW at learning rate 0.001 and weight decay
  0.001, batches of 1,024 rows, a gradient-norm clip of 1.0, up to 200 epochs, and patience 20.
  The kept state is the epoch with the lowest held-out loss.
- **Folds and seeds:** 24 monthly folds, July 2024 to June 2026, and seeds 0, 1, and 2. Seed `s`
  of each arm reads seed `s` of experiment 779's forecasts. 4 screen months (36 chains) run first,
  and the other 20 months (180 chains) run only if `N`'s screen MAE is within 10% of K1's.
- **Compute:** CPU, one thread per chain, with a stop line of 3 process-hours. Every fitted
  network, its loss history, and its attributions are saved in the data folder.

### Measurement

- **Rows:** every national hour that experiment 778 scores in the 24 development months, at the
  08:00 UTC origin. No forecast from 1 July 2026 is read.
- **Metrics:** the MAE of the median in MW, the MAE normalised by mean load, the mean absolute
  percentage error, the CRPS approximated from 11 quantiles, and coverage and pinball loss at the
  1%, 5%, 95%, and 99% quantiles, against ENTSO-E's actual load for France.
- **Intervals:** each planned contrast at 98.33% from 20,000 resamples of whole target months and
  the three seeds, with each seed of an arm paired with the same seed of K1, through
  `studies.bootstrap.bootstrap_difference_at_level`; a t interval over the 24 monthly differences
  at the same level must agree.
- **Reference rows:** K1, experiment 778's `GK` and `G`, RTE's day-ahead forecast, the debiased
  RTE forecast, the same hour last week, and the month-by-hour climatology.

## Files (planned)

- **`e00781_rows.py`:** builds the training and test rows from experiment 779's stored forecasts.
- **`e00781_fit.py`:** fits `N` and `S` for each fold and seed and writes their forecasts.
- **`e00781_score.py` and `e00781_report.py`:** score every arm and print every number the page
  will quote.
- **Read:** experiment 779's forecasts and experiment 778's tables.
- **Written:** `data/ml-experiments/00781-national-demand-france-part-4-summation-network/`.
