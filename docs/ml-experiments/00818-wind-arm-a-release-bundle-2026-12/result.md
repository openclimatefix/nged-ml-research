---
id: "00818"
slug: wind-arm-a-release-bundle-2026-12
title: >-
  Can the wind neural network trained with missing weather (arm A of experiment 814, a fixed fill
  value plus a missing-indicator input) be released as a bundle whose 5-95% band holds about 90% of
  readings when the weather is missing?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
status: finished
kind: other
date: 2026-12-16
size: >-
  Anything else, full tier. (1) Stores 40 development fits, 20 release fits, scored quantile tables,
  and a bundle folder, all private under the data folder; the held-out scores re-read the 100 stored
  arm A fits of experiment 814. (2) The fit recipe is fixed by the maintainer's decision, so one
  design is defensible for the fits; the widening rule for masked rows is the one open design, and
  this plan fixes it before any fit. (3) Callers: this folder's scripts, which import experiments
  666, 742, 745, 811, and 814 and production's `contracts`. (4) Touches no serving path and no
  degradation rule. (5) Changes no contract. Reviews: an Opus plan review by the manager, an Opus
  code review, an Opus review of the fixed code, a smoke review, a review of the write-up against
  the printed report, and a prose review.
hypothesis: >-
  H1: one widening constant k for rows whose weather is masked, chosen on development refits alone,
  brings the 5-95% band to about 90% of readings (within 2 points, after the seed-count shift) on
  rows whose whole run's weather is missing, with at least 88% in every lead band and in each of
  three cut-off scenarios, at most 1.5% of readings below q01 (the 1st-percentile forecast), and at
  most 1.0% above q99 (the 99th-percentile forecast). H2: the 20 release fits export as a bundle
  whose numpy-only reference check reproduces the central processing unit (CPU) torch read-out of
  the saved states to 1e-5 (in fractions of the capacity scale) on a full-weather run, on a run with
  the leads past 72 hours masked, and on a fully masked run. H3: on the held-out months of
  experiment 814, the released neural network keeps full-weather skill (at most 0.01 points of
  capacity worse than experiment 811's neural network) and ties the per-farm power climatology on
  whole-run-missing rows.
prediction: >-
  Written before any fit. Arm A at k = 1.20 holds 96.9% of readings on whole-run-missing held-out
  rows (experiment 814), so the chosen k is between 0.90 and 1.10. At the chosen k, held-out
  whole-run-missing coverage is 87% to 93%, and the likeliest failure is coverage above 93%, because
  experiment 811's k = 1.20 gave 93.1% on its development block and 95.1% on its held-out block. The
  score gaps repeat experiment 814's (full weather -0.001 points of capacity against experiment
  811's neural network; whole-run-missing +0.044 against the fallback), because k does not change
  the median. The reference check passes at 1e-5.
decision_rule: >-
  Fixed before any fit. Step 1 picks k_masked on development refits (see Method). The verdict is
  `supported` when the reference check passes and all five held-out lines pass: (1) full weather
  loses at most 0.01 points of capacity against experiment 811's neural network (upper end of the
  95% interval), with the coverage and q99 differences of experiment 814's line P4; (2)
  whole-run-missing rows score at most +0.50 points against the power climatology (upper end of the
  95% interval); (3) on whole-run-missing rows at most 1.5% of readings fall below q01 and at most
  1.0% above q99; (4) at least 88% of readings fall inside the band in every lead band of the
  whole-run-missing rows and in each cut-off scenario (every lead past 24, 72, or 144 hours masked);
  (5) pooled whole-run-missing coverage is 87% to 93%. It is `partly supported` when the reference
  check passes and only line 5 fails, which is the expected failure mode, a band that is too wide
  but holds 88% or more in every lead band. Two or more failed lines give `not supported`. A failed
  reference check gives `failed`. No k that meets the development rule gives `not supported` and the
  series stops for the manager.
benchmark: >-
  Experiment 811's stored "widened" forecast on full-weather rows, and the per-farm
  month-by-half-hour power climatology on masked rows, on the 289,569 held-out rows of experiment
  814.
row_set_id: >-
  The 289,569 rows of `scored/rows.parquet` in experiment 811 (the 3 metered wind farms, the 5
  held-out refits of 2026-07-01 to 2026-11-01), as in experiment 814. The development block, for
  choosing k, is the 8 refits of 2025-11-01 to 2026-06-01 with valid times before 2026-07-01.
metric: >-
  Quantile score at the 13 delivery levels (points of capacity), share of readings inside the 5-95%
  band, below q01, and above q99, by scenario and lead band, pooled over farms.
verdict: partly supported
best_arm: >-
  Arm A at k_masked = 1.175 for masked rows and k = 1.20 for the others, 20 seeds. On the 289,569
  held-out rows, full-weather rows score 2.810 points of capacity (experiment 811's neural network:
  2.811), and whole-run-masked rows score 3.559 points, with 96.7% of readings inside the 5-95%
  band.
headline: >-
  The wind neural network trained with missing weather is exported as the release candidate bundle
  `wind/2026-12-missing-weather`, and its reference check passes. On the held-out months its band
  holds 96.7% of readings when the whole run's weather is missing, where a calibrated 90% band would
  hold 90%. The band is too wide, not too narrow, and it holds at least 96.6% in every lead band and
  cut-off scenario. Four of the five pre-registered held-out lines pass. The pre-registered rule
  found no k, which maps to `not supported`, so the verdict `partly supported` rests on a k rule
  that the research manager session amended after the development results were seen.
lessons: >-
  Under the pre-registered decision rule, no k meeting the development rule maps to `not supported`.
  The development rule for k, the widening constant, found no k, because the 1.0% limit on readings
  above q99 needs k of at least 1.175 while the 2-point window around 90% needs k of at most 1.10.
  The verdict `partly supported` rests on the one-sided amended rule, which the research manager
  session approved on 2026-12-16 after the development results were seen. On the held-out months the
  chosen k = 1.175 is too wide by 6.7 points, as experiment 814's k = 1.20 (96.9%) already showed,
  so the held-out block did not test the choice blind. Masked rows score 0.042 points of capacity
  worse than the power climatology (95% interval -0.060 to +0.149), a tie within the pre-registered
  limit of +0.50. The validation loss of every release fit is lowest at epochs 1 to 3 and rises
  afterwards while the training loss keeps falling.
take_home_message: >-
  The wind forecast can now be released with a rule for missing weather: when the weather forecast
  is missing, the neural network treats the weather as average and widens its uncertainty band. On
  the 5 months we held back, this band was too wide rather than too narrow. It held 96.7% of the
  readings where a calibrated 90% band would hold 90%, in every lead band, so it errs on the safe
  side. When the weather is missing, the forecast is about as accurate as the long-run average for
  the time of year, and with full weather nothing is lost. The held-back months hold no winter, so
  the width should be re-checked on winter data.
advice:
  - >-
    Release the wind neural network at k = 1.20 for full-weather rows and k = 1.175 for masked rows,
    and narrow k_masked only after a winter month has been held out, because the held-out block was
    not blind for this choice (Amendment, Results).
  - >-
    Do not pre-register a two-sided window and an upper-tail limit together for one widening
    constant: on development rows they did not overlap (k of 1.175 or more against 1.10 or less), so
    state which condition decides before the run (Amendment).
  - >-
    Look at the validation loss before the next wind refit, because it is lowest at epochs 1 to 3
    for every release fit and rises afterwards, which suggests the stopping window of 62 days is
    unlike the training rows (Loss figure).
  - >-
    Standardise all seeds of one bundle with one set of means and standard deviations, or fold each
    seed's standardisation into its first layer, because masks drawn per seed give each seed its own
    (Results, export).
production_status: candidate
adopted_in: none
---

We asked whether the wind forecast can be released with a rule for the days when part of the
weather forecast is missing, and whether its 5-95% uncertainty band still holds about 90% of
readings on those days. The released neural network was trained with the weather of some rows
masked: a masked row gets a fixed average weather value and a flag that says the weather is missing
(arm A of [experiment 814](../00814-wind-network-with-missing-weather/result.md), the wind neural
network trained with missing weather). The band is widened by multiplying each quantile's distance
from the median by a constant k. We chose k for masked rows using development months only. We then
fitted 20 seeds of the neural network on data to 2026-12-01 and exported them as the bundle
`wind/2026-12-missing-weather`. The held-out scores come from experiment 814's stored fits of the
same design, scored with the chosen k on 5 held-out months from which the choice of k read no rows.
Experiment 814 had already scored arm A on those months at k = 1.20, and the amendment that chose k
was written with that score known. The bundle's standalone reference check reproduced the saved
states' outputs to within 4e-6 of the capacity scale. The band holds 96.7% of the readings when the
weather is missing for the whole run, against a nominal 90%, so it is too wide rather than too
narrow.

**Verdict: partly supported, on a rule amended after the development results.** The pre-registered
decision rule maps "no k meets the development rule" to `not supported` and stops the series for the
manager. The development rule found no k (`k_choice.json` holds `k` = null). The verdict `partly
supported` therefore rests on the amended k rule. The research manager session approved the
amendment on 2026-12-16, after the development results were seen and before any held-out row was
read. No reviewer of the held-out data approved it (see the
[Amendment](#amendment-of-2026-12-16-the-k-rule-after-the-development-results)), so `k_masked` =
1.175 is a post hoc choice. With that k, four of the five pre-registered held-out lines pass and the
reference check passes. Only line 5 fails: the pooled share of readings inside the band, on rows
whose whole run is masked, is 96.7% against a pre-registered window of 87% to 93%. The failing
direction is the direction the plan predicted and mapped to the verdict `partly supported`.

**The held-out block did not test the choice blind.** Experiment 814 had already scored arm A at k =
1.20 on these rows and found 96.9% inside the band. The held-out months also hold no winter month.

## Results

The five held-out lines, are shown for the 289,569 held-out rows of experiment 814 (3 metered wind
farms, 5 refits). A score is the quantile score at 13 delivery levels, in points of capacity;
smaller is better. "Inside the band" is the share of readings between the q05 and q95 forecasts (the
5th- and 95th-percentile forecasts), nominal 90%. q01 and q99 are the 1st- and 99th-percentile
forecasts.

| Line | What it asks | Result | Passes |
|---|---|---|---|
| 1 | Full-weather rows lose at most 0.01 points against experiment 811's neural network | 2.810 against 2.811; difference -0.001 (95% interval -0.007 to +0.006); inside the band 95.1% against 95.1%; above q99 0.62% against 0.61% | yes |
| 2 | Whole-run-masked rows score at most +0.50 points against the power climatology | +0.042 (95% interval -0.060 to +0.149) | yes |
| 3 | On masked rows, at most 1.5% below q01 and at most 1.0% above q99 | 0.00% below q01, 0.29% above q99 | yes |
| 4 | At least 88% inside the band in every lead band and cut-off scenario | lowest share 96.6% across the lead bands and the three cut-off scenarios | yes |
| 5 | Pooled whole-run-missing coverage is 87% to 93% | 96.7% | no |

The table below shows the share of readings inside the band as more of each run is masked. The first
figure shows the 0%, 25%, 50%, 75%, and 100% scenarios. "Masked rows" are the rows whose weather is
masked in the scenario. In the cut-off scenarios, every run is masked from the cut-off lead onward.
In the 25%, 50%, and 75% scenarios, that share of runs is masked whole.

| Scenario | Rows masked | Masked rows: inside the band | Masked rows: score | Power climatology on the same rows: score |
|---|---|---|---|---|
| None (full weather) | 0% | not applicable | not applicable | not applicable |
| 25% of runs masked | 23% | 96.0% | 3.683 | 3.642 |
| 50% of runs masked | 54% | 95.8% | 3.730 | 3.719 |
| 75% of runs masked | 76% | 96.2% | 3.654 | 3.624 |
| Every lead past 144 h masked | 60% | 96.6% | 3.551 | 3.527 |
| Every lead past 72 h masked | 82% | 96.7% | 3.551 | 3.514 |
| Every lead past 24 h masked | 96% | 96.7% | 3.554 | 3.511 |
| Whole run masked | 100% | 96.7% | 3.559 | 3.517 |

**Full-weather rows are unchanged by the release.** They hold 95.1% of readings inside the band and
0.62% above q99, as experiment 811's neural network does (95.1% and 0.61%).

**The band is wide at every lead.** On whole-run-masked rows the share inside the band is 96.8%,
96.8%, 96.7%, and 96.6% in the four lead bands (to 36 h, 36 to 84 h, 84 to 168 h, and beyond 168 h,
from the run's 00:00 coordinated universal time (UTC) start), and between 96.6% and 96.8% on each of
the 14 days of lead.

![Held-out share inside the 5-95% band, by the share of rows with masked
weather](coverage_by_share_masked.svg)

![Development refits: whole-run-masked shares by widening constant k](k_choice.svg)

![Training and validation loss of one release fit (seed 100)](loss_curves.svg)

**The validation loss is lowest at epoch 1, 2, or 3 in every one of the 20 release fits.** The
stored epoch is the epoch with the lowest loss on the 62-day stopping window, and the loss on that
window rises afterwards while the training loss keeps falling (figure above, seed 100). The neural
network is therefore stored after very few epochs. The rows of the 62-day stopping window may be
unlike the training rows. This experiment did not investigate the cause.

**The export needed one change, which was found during the export itself.** The 20 release fits did
not share one input standardiser, because each seed drew its own training masks. The export folded
each seed's own standardisation into its first layer (see "Caveats"). The fold changes no held-out
score.

## Checks

- **Median forecast minus mean forecast, per farm:** not computed. The neural networks give 13
  quantiles and no mean, so there is no mean forecast to compare with.
- **Error of the median forecast beside the quantile score:** not computed. No committed script
  scores the median forecast's mean absolute error, so the page quotes no such figure, and whether
  the two measures agree on the direction of every contrast is untested.
- **Audit triggers:** trigger 2 (a result contradicts its own prediction) fired, and the audit was
  not run. Two predictions failed. The chosen k was predicted to lie between 0.90 and 1.10, and it
  is 1.175. The development table explains that failure: the window around the target and the 1.0%
  limit above q99 admit no common k. Held-out coverage was predicted to lie between 87% and 93%, and
  it is 96.7%. That failure is unexplained: development coverage at the chosen k is 92.9%, and the
  held-out coverage is 96.7%. Season and the number of seeds are possible causes, and neither was
  tested. Trigger 3 is untested, because the error of the median forecast was not computed. No
  leave-one-farm-out check was run, because 3 farms are too few to leave one out. No control failed.
- **Stop line:** the ledger of graphics processing unit (GPU) jobs holds 1.51 GPU-process-hours
  (stop line 3.0).

## Answers for the wind production session

These definitions are fixed now, and the bundle's `README.md` and manifest repeat them.

- **Which half-hours count as missing.** A row (one farm, one valid time, one run) is masked unless
  all 10 weather summaries are computed from the full ensemble of the run in use. An absent run, a
  lead past the run's last step, a missing member, and a missing grid cell all set the indicator.
  Experiment 814 trained and tested only two patterns: the whole run masked, and every lead past a
  cut-off masked.
- **A gap inside a run.** Mask every row from the first missing step to the end of the run. A gap
  with later steps present is not a training pattern.
- **An older run used as the fallback.** Production's rule of using the latest available run applies
  first. Measure the lead terms from the run actually used (the valid time minus that run's 09:00
  UTC stamp). A half-hour more than 347.5 hours after the run's 00 UTC start is a masked row, and
  the neural network still serves it. The limit rises to 371.5 hours when the run is a day old. The
  lead terms of such a row are measured from the 09:00 UTC stamp of the 00 UTC run of the contract
  origin's day. The lead terms therefore move by the run's age in whole days, and they stay between
  3.5 and 338.5 hours (315.0 to 338.5 hours for the day-old run in the `stale_run` fixture). Rows
  past 347.5 hours are untested for calibration. So are runs more than one day old. The held-out
  rows of experiment 814 use the run of their own day, and no experiment in this series has scored
  the neural network beyond 347.5 hours. The contract file's `lead_hours` stays the valid time minus
  the run's 09:00 UTC stamp.
- **A missing member.** The rule above masks the whole row, which discards the members that are
  present. Masking the whole row loses skill: with all 10 summaries present the neural networks
  score about 2.8 points of capacity, and masked rows score about 3.5, the same as the power
  climatology. Using the members that are present, with a stated minimum count, is a different
  design that no experiment in this series has tested.
- **The run's edges.** Rows after the last available step are masked. Rows before it use the
  one-sided slopes of the piecewise cubic Hermite interpolation (PCHIP) of the training inputs,
  which the reference check recomputes at the first and last stamps of every fixture run.
- **The fill values.** `components/wind_s/columns.json` lists `fill_values`, one per weather
  summary, in the order of its `weather_columns`: the mean of the column over the release refit's
  fit rows. A masked row takes `fill_values[i]` in summary `i`.
- **The indicator input.** The input vector is experiment 666's design (10 summaries, the lead
  terms, the farm one-hot), then one `masked` column (1.0 on a masked row, else 0.0). The lead terms
  and the farm one-hot are never masked. `masked` and the filled summaries are standardised with the
  stored mean and standard deviation of `standardisers.json`, after the fill.
- **No climatology table.** The bundle holds no power-climatology table, by the maintainer's
  decision of 2026-12-16 (relayed by the wind production session). A farm with no weather cell at
  all is not covered by this bundle.
- **The manifest keys.** The manifest keys follow experiment 817 (bundle library pins; data folder
  only). `components.wind_s.kind` is the new kind `wind_farm_nn_v2`: the input list and fill rule
  change, so an old loader fails loudly instead of reading the wrong inputs. The other keys are
  `shared_files`, `libraries_not_applicable`, and `research_git.commit`. The manifest adds
  `components.wind_s.missing_weather` (the rule above and the two widening constants), and
  `config.json` holds `k_full_weather` (1.20, from experiment 811) and `k_masked`.
- **`columns.json`.** Lists every input column in order, including `masked`, and carries
  `fill_values` and a `fill_rule` entry. The production loader reads its input list from this file.

## Method

**Architecture and training (reused from experiment 814, arm A, without edits).**

- The neural network is experiment 811's (the wind neural network released with full weather) arm
  WS: experiment 666's (the one-year backtest of simple wind and solar neural networks) mixture of
  three Gaussians, PCHIP wind inputs, 40 epochs, a 62-day stopping window, and one pooled neural
  network per refit and seed. It reads one more input, the indicator.
- Every training row appeared once unmasked and once with a mask drawn per run. A run was masked
  whole with probability 0.25, else every lead past a cut-off drawn from 12 to 336 hours. A masked
  row's 10 weather summaries were the mean of each column over the fit rows.
- The weather at each valid time was the ensemble summary of a run stamped before the forecast
  origin, and the fill used only fit rows before the refit. The design read nothing from the target.

**Step 1: choosing k_masked.**

- We fitted arm A at the 8 development refits (2025-11-01 to 2026-06-01) with seeds 100 to 104: 40
  fits, about 0.85 GPU-process-hours. These refits have 1.6 to 2.2 years of weather, against 2.7
  years at the release.
- We measured the seed-count shift from two stored sets of development fits: experiment 811's (20
  seeds per refit) and experiment 784's `models/R` (seeds 100 to 104). The shift is the share of
  readings inside the band on full-weather rows at k = 1.20, from all 20 seeds minus from the first
  5. The target for the development choice was 90% minus that shift.
- For every k from 0.800 to 1.300 in steps of 0.025, we read the 5-seed mean (each seed clamped to
  [0, 1.025] and sorted, averaged, clamped and sorted again, as in experiment 811) on every
  development row with valid time before 2026-07-01, with the whole run masked (S1) and with every
  lead past 24, 72, and 144 hours masked (S2). The scenarios with 25%, 50%, and 75% of runs masked
  were scored and reported and did not choose k.
- The pre-registered rule picked the k whose S1 share inside the band was closest to the target,
  among the k that met every condition: S1 within 2 points of the target; S1 below q01 at most 1.5%
  and above q99 at most 1.0%; and at least 88% minus the shift inside the band in each of S1's four
  lead bands and in each S2 scenario. No held-out row was read. `k_choice.json` was written once,
  before any held-out or release step, and it also records arm A's full-weather development coverage
  at k = 1.20.
- Full-weather rows keep k = 1.20. At serving time, `k_masked` applies to every row whose indicator
  is set, including the rows of a run masked past a cut-off, and `k_full_weather` applies to the
  rest.

**Step 2: release fits.** We ran 20 fits (seeds 100 to 119) of arm A at 2026-12-01, which took 0.63
GPU-process-hours (0.312 and 0.316 in the two processes). Experiment 814's own fit driver ran them,
with its data folder redirected to this experiment's folder.

**Step 3: bundle.** The bundle `wind/2026-12-missing-weather` follows experiment 811's format 2
layout plus the additions described above. A copy of `e00811_export_bundle.py` under this folder
built it. The export script read the 20 states, `k_choice.json`, and the fill stored in every state
(all 20 had to agree). The script refuses to run on uncommitted code. The `data/bundles/` symlinks
were never touched. The manager received the bundle path and manifest format from the smoke test's
scratch bundle before the release fits ended. Production's `scripts/deploy/verify_bundle.py` was not
run here (see the Caveats).

**Step 4: reference check.** The experiment's own checks named the CPU torch read-out of the saved
`.pt` states (experiment 811's `readout.forecast`) as the reference, because experiment 814's driver
stores no quantiles of its fits. The bundle's numpy-only `reference_check.py` rebuilds every input
from the fixtures and must reproduce the same 13 quantiles to 1e-5, in fractions of the capacity
scale. The contract megawatt column multiplies by the capacity scale, so it is checked to a looser
1e-3 MW. The manifest records both tolerances. The check ran on three kinds of fixture run: full
weather, every lead past 72 hours masked (with rows on both sides of the cut-off, so both widening
constants appear in one run), and the whole run masked. The per-row split of k is implemented
separately in the numpy reference and in the torch reference. Each fixture holds the first and last
stamps of its run, so the one-sided PCHIP slopes are checked.

**Step 5: scoring.** An experiment 818 scorer, `e00818_score.py`, re-read the 100 stored held-out
arm A fits of experiment 814 (5 held-out refits times 20 seeds), applying k per row (`k_masked`
where the indicator is set, 1.20 elsewhere). The scores are full-weather loss against experiment
811's neural network, whole-run-masked score against the power climatology, and coverage by share of
weather masked (0%, 25%, 50%, 75%, 100% of runs) and by lead band. The held-out rows were read once,
after `k_choice.json` existed. The scorer first reproduced experiment 814's stored masked-row
forecast at k = 1.20 to 1e-6. Only aggregate figures are shown: no chart shows a farm's time series
or a date, and farms are W1 to W3 where a farm must be named.

**Compute and safety.** The jobs used torch 2.15.0, `uv run --no-sync` (fits through
`.venv/bin/python`), cores 8 to 13, one linear-algebra library (BLAS) thread, and a `systemd-run`
scope with `MemoryMax=16G` (experiment 814's cap) for every job. Two GPU processes ran at once. The
GPU ledger is `time_log.csv`, with one row per job holding its device, start, end, seconds, and exit
status. It counts the smoke test, the development fits, the release fits, and failed jobs. The
phases script warns at 2.5 and refuses to start at 3.0 GPU-process-hours. The projected total was
1.9, and the ledger's total was 1.51 GPU-process-hours. Scoring streams one refit at a time, and its
peak is under 3 GB. The GPU guard exits at 3 or more GPU compute processes. The phases script
refuses to start a phase unless the `code_review`, `fixed_code_review`, and `smoke_review` markers
match the hash of every `*.py` of this folder.

**Standing practices.** The fits saved their state files and loss histories, and the write-up plots
training against validation loss for one refit and seed of the release. No simulated data is used,
so there is no synthetic gallery. The write-up shows no per-farm time series, because the generator
rule allows aggregates only.

## Caveats

- **The held-out block is not blind for calibration.** Experiment 814 had already scored arm A at k
  = 1.20 on these rows and found 96.9% inside the band. The amendment that chose k was written with
  that score known, so the held-out check of k = 1.175 is a check of a k chosen with the held-out
  result in view.
- **The released fits were never scored on held-out rows.** The held-out evidence comes from
  experiment 814's stored fits of the same design (one refit per held-out month), not from the 20
  release fits.
- **Only 3 wind farms (W1 to W3) were scored.**
- **The held-out months (July to November 2026) hold no winter month,** as in experiment 811.
- **Half-hours more than 347.5 h after the run's 00 UTC start, and runs more than one day old, are
  untested for calibration.** So are stale-run, member-subset, and mid-run-gap rows.
- **Experiment 814's training masks used two-sided PCHIP slopes at the cut-off,** while serving uses
  one-sided slopes. The truncated-run fixture (`-cutoff-72h`) tests the serving side only.
- **Each seed's own input standardisation is folded into its first layer, and all seeds share seed
  100's `standardisers.json`.** The fold is a post hoc detail of the export. Each seed drew its own
  training masks and so standardised with slightly different means and standard deviations. The fold
  is exact algebra, done in float64 and cast to float32, and the export's check against the saved
  states holds it to 1e-5. The fold has no effect on the held-out scores, which were produced from
  the unfolded fits.
- **The scorer's reproduction check against experiment 814's stored forecasts covers only the first
  held-out refit.**
- **Production's `scripts/deploy/verify_bundle.py` was not run here.** The script runs in the
  production image and needs a wind entry in its registry, so the wind production session runs it.
  The export phase repeats its manifest SHA-256 check.
- **The `.sh` files are not hashed by the review markers.** The reuse check script
  `e00818_reuse_check.sh` prints their SHA-256 for the handover record.

## Amendment of 2026-12-16: the k rule after the development results

**The pre-registered rule found no k on the development refits, so the rule is amended, after the
development results were seen and before any held-out row was read.** The pre-registered outcome
stays on record: `k_choice.json` holds `k` = null and the status "no k meets the development rule".
The seed-count shift measured on experiment 811's stored fits is -0.19 points, so the target is
90.19% of readings inside the 5-95% band and the floor is 88.19%. The table shows the development
shares by k, for rows of whole runs masked (S1), and for the lowest of the four S1 lead bands and of
the three cut-off scenarios. The lower tail is 0 for every k at or above 0.90.

| k | S1 inside the 5-95% band | S1 above q99 | S1 below q01 | lowest S1 lead band | lowest cut-off scenario |
|---|---|---|---|---|---|
| 0.800 | 84.7% | 4.07% | 0.28% | 84.6% | 84.6% |
| 0.900 | 87.0% | 2.99% | 0.00% | 86.8% | 86.9% |
| 1.000 | 89.3% | 2.04% | 0.00% | 89.2% | 89.2% |
| 1.050 | 90.5% | 1.63% | 0.00% | 90.4% | 90.4% |
| 1.100 | 91.7% | 1.29% | 0.00% | 91.5% | 91.6% |
| 1.150 | 92.6% | 1.06% | 0.00% | 92.5% | 92.5% |
| 1.175 | 92.9% | 0.97% | 0.00% | 92.8% | 92.8% |
| 1.200 | 93.2% | 0.89% | 0.00% | 93.0% | 93.1% |
| 1.250 | 93.6% | 0.77% | 0.00% | 93.5% | 93.6% |
| 1.300 | 94.0% | 0.64% | 0.00% | 93.9% | 93.9% |

**The two conditions that the pre-registered rule joined cannot both hold.** The window of 2 points
around the target admits k from 0.975 to 1.100. The limit of 1.0% of readings above q99 admits only
k of 1.175 or more, because masked-row forecasts are too narrow in their upper tail while already
too wide in the middle. No k meets both.

**The amended rule is one-sided and picks the smallest k that meets it.** S1 inside the band must be
at least the target minus 2 points (88.19%), the share above q99 at most 1.0%, the share below q01
at most 1.5%, and every S1 lead band and every cut-off scenario at least the floor. The smallest k
on the grid that meets the amended rule is 1.175 (0.97% above q99; 92.9% inside the band). **Treat
`k_masked` as chosen post hoc.** The amendment used development results only, and the held-out block
was not read. The decision rule's verdict map for the five held-out lines and the reference check is
unchanged. The amendment replaces the pre-registered "no k" branch, which maps to `not supported`
and stops the series for the manager. The research manager session approved the amendment on
2026-12-16. No reviewer of the held-out data approved it.

**Held-out coverage is predicted to be above the 90% target.** Experiment 814 scored arm A at k =
1.20 on the held-out rows and found 96.9% inside the band, so a result that is too wide on held-out
rows is the predicted direction. The decision rule already maps that case: line 5 alone failing
gives `partly supported`.

## Reviews and process notes

- **Reviews held:** the manager's Opus plan review, an Opus code review (three delta checks, each
  followed by fixes), a smoke review, the reuse verdict for experiment 814's and 811's files, an
  Opus write-up review against `report.json`, an Opus prose review, and the manager's Opus review of
  the pull request. The write-up and prose reviews found unsourced median-error figures (removed),
  an audit-trigger claim that was wrong (corrected), and wording faults (mostly applied).
- **The k rule was amended after the development results** (Amendment above). The pre-registered
  outcome is "no k meets the rule", which maps to `not supported`.
- **A verdict for exactly one failed held-out line other than line 5 is `not supported`.** Line 5
  alone failing gives `partly supported`, and a failed reference check gives `failed`. The decision
  rule states this only by implication.
- **The maintainer's decision of 2026-12-16 dropped the power-climatology table** after the plan was
  reviewed. The code review, the markers, and the smoke test were redone for the change.
- **The release phase script's exit code is 2** in `phases_2.log`, because `e00818_phases.sh` was
  edited (a wording fix) while the phase ran, after all 20 fits and their ledger rows were written.
  The 20 states are complete.
- **Two failed export attempts left two failure records** in experiment 811's `failures/` folder
  (the export reuses 811's failure handler). Both records were deleted.
- **The development fits ran in two processes,** and so did the release fits.

## Files

- `ml-experiments/00818-wind-arm-a-release-bundle-2026-12/`:
    - `e00818_common.py` holds the constants, paths, and the fill; `e00818_seed_shift.py` measures
      the seed-count shift on experiment 811's and 784's stored development fits.
    - `e00818_choose_k.py` fits the 40 development neural networks (stage `fit`), scores every k
      (stage `choose`, writing `k_choice.json`), and applies the amended rule (stage `amend`,
      writing `k_choice_amended.json`).
    - `e00818_score.py` recomputes the masked-row forecast at the chosen k from experiment 814's
      stored held-out fits (stage `forecast`) and scores the five lines (stage `report`).
    - `e00818_export_bundle.py` writes the bundle, and `e00818_bundle_reference_check.py` is the
      numpy-only check copied into it; `e00818_charts.py` draws the three figures.
    - `e00818_phases.sh` runs the phases behind the review markers, `e00818_smoke.sh` is the smoke
      test, `e00818_reuse_check.sh` checks the reused files, and `e00818_selfcheck.py` holds the CPU
      checks. `HANDOVER.md` is the working note.
- Experiment 814's folder (`e00814_fit.py` fits the 20 release neural networks; its stored held-out
  arm A fits give the masked-row forecasts) and experiment 811's folder (bundle code, the
  full-weather control, and the stored development fits), both read without edits.
- Private, under `data/ml-experiments/00818-wind-arm-a-release-bundle-2026-12/`: `dev/` (40
  development fits with loss histories), `release/` (20 release fits with loss histories),
  `seed_shift.json`, `k_choice.json` (the pre-registered outcome and the development table),
  `k_choice_amended.json`, `scored/` (the masked-row forecast), `report.json` (the five held-out
  lines and the scenario table), `bundle/wind/2026-12-missing-weather/` (the bundle), `logs/`,
  `phase_ok/`, `phases_1.log` to `phases_5.log`, and `run_log.txt` (the run's logs and phase
  records), `time_log.csv` (the GPU ledger), and `review/` (the review markers).
