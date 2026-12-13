---
id: "00801"
slug: national-demand-gb-part-3-msa-network
title: >-
  Does an axial-attention neural network that reads Great Britain's last 14 days as a grid forecast
  the next day's national demand better than the K1 neural network?
theme: hierarchy-and-pooling
also_relevant_to: [lagged-power-and-error-correction]
status: planned
date: 2026-12-13
kind: other
size: >-
  Anything else (not simple), exploratory. (1) What gets stored: 36 chains in the screen stage
  (3 arms, 4 months, 3 seeds), 111 further chains of the main arm in stage B, and up to 222 chains
  of the two comparison arms in stage C if the manager approves it, each of 2 steps, their
  forecasts for Great Britain and its 14 grid supply point (GSP) groups, the stored attention
  weights of seed 0, and the scores, all private. (2) More than one defensible design: yes (the
  grid's regional rows, the day types, the history rows that are not yet published), so each choice
  is fixed in this plan. (3) Spans code whose callers cannot be named without searching: yes; the
  network classes come from experiment 713, and the data code from experiment 799. New fit code,
  so the full review tier.
hypothesis: >-
  An axial-attention neural network that reads a grid of the target day and the last 14 days of
  demand, weather, and calendar (experiment 713's design, rebuilt for Great Britain's national
  series and its 14 GSP groups as experiment 780 rebuilt it for France) forecasts the next British
  calendar day's hourly national demand, issued at 09:00 UTC on the day before, with a lower mean
  absolute error (MAE) of its median than experiment 799's K1 neural network, by at least 2% of
  K1's MAE, over the 41 development months January 2023 to May 2026; and the gain comes from the
  choice of recent days, because the same network given the real day before and week before but 12
  random older days does worse. The experiment is exploratory.
prediction: >-
  Written before any fit. Experiment 780 found the same network level with K1 on France (849 MW
  against 854 MW), so the prediction for Great Britain is a tie. C1 (`M` against 0.98 times K1):
  `M`'s MAE between 3% below and 3% above K1's, so C1 is inconclusive; a result outside that range
  falsifies the prediction. C2 (`M` minus the placebo `Q`): -8% to -20% of `Q`'s MAE (France: -16.7%).
  C3 (`M` minus the read-out without attention `K`): within 3% of `K`'s MAE (France: -2.1%), so
  attention is not credited. `M`'s MAE on the 4 screen months is at most 1.2 times K1's.
decision_rule: >-
  Three planned contrasts, each read through a 98.33% interval (Bonferroni across three) from
  20,000 resamples of whole calendar months of target days, with the seeds 0, 1, and 2 paired, through
  `studies.bootstrap.bootstrap_difference_at_level`, and a t-test over the 41 monthly differences
  that must agree in sign at the same level. C1 is the per-row absolute error of `M` minus 0.98
  times that of K1, C2 is `M` minus `Q`, and C3 is `M` minus `K`. Supported: C1's upper bound and
  C2's upper bound are below zero. Small gain: C1's upper bound is not below zero, the plain
  difference of `M`'s MAE and K1's has an upper bound below zero, and C2's upper bound is below
  zero. Partly supported: C1's upper bound or the plain difference's is below zero and C2's
  interval contains zero, or C2 was not run. Refuted: the plain difference's lower bound is above
  zero. Inconclusive otherwise. C3 credits the attention only when its upper bound is below zero.
  The 2% threshold is set by the cost of adopting the network, which is slower to train and to
  serve than K1; it is not copied from France.
benchmark: >-
  Experiment 799's K1 (stored forecasts, 3 seeds), experiment 793's additive model with a Kalman
  filter (`GK`), NESO's National Demand Forecast at 09:00 UTC, the debiased NESO forecast, the same
  hour of last week, and the month-by-hour climatology, on experiment 799's rows.
row_set_id: gb_national_d1_09utc_hourly_2023_01_to_2026_05
metric: >-
  MAE of the median forecast in MW against INDO, hourly, with the MAPE, the MAE normalised by mean
  demand, the 11-quantile score, and the coverage and pinball loss at the 1%, 5%, 95%, and 99%
  quantiles beside it, sliced as in experiment 799.
---

**This page is the plan of GB part 3 of the GB national demand series, written before any fit.** We
ask whether a neural network that looks back across the last 14 days of Great Britain's electricity
demand forecasts the next day's national demand better than K1, the simpler neural network behind
our Primary substation forecast, which reads only yesterday morning and the same day last week. The
look-back network uses attention, a mechanism that lets the network weight the past days whose
weather and day of the week resemble the day being forecast. Both networks read only what is known
at 09:00 UTC on the day before, and both are scored against the national demand that the National
Energy System Operator (NESO) measures in real time, which Elexon publishes as INDO. We thank NESO
and Elexon for publishing the demand, forecast, and settlement data this experiment reads.

**This experiment runs because the maintainer asked for it, and the series plan's gate is
overridden.** The [GB plan](../national-demand-gb-plan.md) says GB part 3 runs only if the French
experiment's verdict is supported or a small gain. [Experiment 780 (France part 3: the
axial-attention network)](../00780-national-demand-france-part-3-msa-network/result.md) ended
inconclusive: 849 MW against 854 MW for K1, and a difference whose 98.33% interval ran from -92 to
+92 MW. The maintainer's request of 13 December 2026 overrides the gate, and the experiment is
labelled exploratory. The same commit adds this reason to the GB plan.

## Terms used on this page

- **Token:** one hour of one series on one day of the grid, holding that hour's demand, weather, and
  calendar values.
- **Age embedding:** a learned vector that tells the network how many days before the target day a
  history row lies.
- **Measured cutoff:** the latest hour whose demand a forecaster has at the origin, here one hour
  before the origin.
- **Settlement run (vintage):** one published version of Elexon's regional values; later runs
  replace earlier ones.
- **ENS:** the 51-member ensemble weather forecast of the European Centre for Medium-Range Weather
  Forecasts. **INDO:** the initial national demand outturn that Elexon publishes. **AGV:** Elexon's
  regional demand for a GSP group. **MAPE:** the mean absolute percentage error. **CRPS:** the
  continuous ranked probability score, here approximated from 11 quantiles.
- **Screen months:** 2025-01, 2025-04, 2025-07, and 2025-10, scored first, with every number
  interim.
- **Experiment 713** is the axial-attention network for Primary substations; **experiment 780**
  is its French rebuild; **experiment 799** is the K1 network on Great Britain; **experiment 793**
  built Great Britain's data tables and the additive model with a Kalman filter.

## Plan

### What the experiment carries over from experiment 780

- **Attention is not credited.** On France the same network without attention scored 868 MW against
  849 MW (C3, interval -85 to +56 MW). Here C3 is a planned contrast again, and the page credits the
  attention only if C3's upper bound is below zero.
- **Recent days matter.** On France, replacing 12 of the 14 most recent days with random days 15 to
  365 days older raised the MAE from 849 MW to 1,020 MW. The placebo `Q` repeats that design. The
  contrast cannot separate the recency of the days from the recent demand level, and the page says
  so. Its size on France was partly an effect of the fine-tune rule, which kept a worse state in 88%
  of `Q` chains against 61% of `M` chains, so the page treats C2's size with caution and its sign
  as the finding.
- **The audit's notes are plan items.** The page states which MAE each comparison with K1 uses (the
  mean of the per-seed MAEs for the planned contrasts, the MAE of the seed-averaged median as a post
  hoc line). It reports the coverage of the 5% and 95% quantiles, because `M`'s bands on France were
  too narrow. It stores, for every fine-tune, whether the kept state is worse than the state before
  the fine-tune (post hoc, no change to the rule, so that K1 and `M` train under one rule). It fixes
  its seasonal and calendar slices below, before any score exists. The audit's other notes (the mean
  error by month and seed, the CRPS contrast beside the MAE contrast, and the screen reversal)
  become checks in the write-up.
- **The recipe is that of experiment 780 and of K1.** The two training steps, the learning rates,
  the 730-day fine-tune window, and the 90-day half-life are those of experiment 710's recipe as
  experiment 780 ran them. The first step's epoch cap is 60, as in experiment 780, where 1 of 250
  chains reached it; K1 in experiment 799 uses 100, and the page notes the difference and the share
  of `M` chains at the cap.

### Arms

- **`M`:** experiment 713's axial-attention network, rebuilt for Great Britain. A grid has one row
  for the target day and 14 history rows for the 14 most recent days. Attention runs within each
  day and then across the days. Series: Great Britain (national, INDO) and the 14 GSP groups, pooled
  as in experiment 799, so 15 series. Only the national series is scored for the verdict, and the
  groups are scored as in experiment 799. 09:00 UTC origin, 3 seeds.
- **`Q`, the placebo:** `M` with history rows 1 and 7 kept (the day before and the week before) and
  the other 12 history rows drawn at random from days 15 to 365 older, with the age embedding of the
  filled row position, as in experiment 780.
- **`K`, the read-out without attention:** `M` without the attention layers, so the forecast is the
  learned weighted copy of the 14 history days.
- **K1:** the stored forecasts of experiment 799's arm `K1`, read from its chain files
  (`chains/k1/<month>/s<seed>/predictions.parquet`) the way 799's `read_chain` does, because 799
  does not write a prediction set. K1 is the reference and is not refit.
- **`P`, the full placebo, is not run.** `Q` is the placebo of the planned contrast C2, and `P` only
  adds a second reading of the same question on the screen months.

### Rows, folds, and the inputs the grid reads

- **Rows and folds are experiment 799's.** The 41 monthly folds from January 2023 to May 2026, the
  training cutoffs, the 09:00 UTC origin, the hourly rows, and the row-set id are read from
  experiment 799 (which reads experiment 793's tables). The months from June 2026 are sealed, and
  every script refuses them without `--sealed`, which this experiment never passes. There is no
  12:00 UTC twin.
- **The target row** reads experiment 799's rows: the ENS means and spreads of the population-weighted
  weather at the 09:00 UTC origin, the temperature-history columns, the embedded-capacity columns,
  and the date-time columns.
- **The 14 history rows** carry the series' demand, the weather, and the date-time columns of each
  day. Weather for history row `r` is the first 24 hours of that day's own 00:00 UTC ENS run, and
  the target row reads the newest run that experiment 793's commit-time table says was committed by
  the origin, else the previous run, as in experiment 799's `known_at_origin_rules`. A history row
  from rows 2 to 14 whose own run was committed after the origin does not exist for that sample and
  is not substituted by the previous run. Row 1 reads the target row's run whenever its own run is
  newer, so it never needs the rule. The rule affects no development fold: experiment 793's
  commit-time table holds 2,249 runs, and the 2,054 runs initialised before June 2026 were each
  committed at most 9 hours after initialisation, while a row 2 own run is late only if it is
  committed more than 33 hours after initialisation. The only runs committed later than 9 hours
  are 15 runs initialised in November 2026, 14 of them more than 33 hours late, because the
  table records one commit time, 17 November 2026, for all of them. Those runs lie in the sealed
  months, so the rule drops no history row of any scored fold.
- **The history demand reads the vintage tables, token by token.** Every history token, in training
  samples and test samples alike, is the value of the newest settlement run (a published version of
  the values) that `vintage_lookup` of experiment 799 finds with its publication time at or before
  that sample's own origin. `newest_by_cutoff` sets only the training targets, so a training sample
  never sees a regional value that the same sample at test time would not. A token is visible only if
  its hour ends at or before the measured cutoff (one hour before the origin) and its publication
  time is at or before the origin. INDO is never revised and is published at least 60 minutes after
  each hour, so every national token that ends by the cutoff is visible. Elexon's regional runs reach
  the public about 5 to 10 days after the settlement day. In experiment 799's vintage table from 2023
  onwards, the first fully visible regional history row is row 5 on 240 days, row 6 on 428, row 7 on
  363, row 8 on 343, and row 9 or 10 on 63, so a GSP group's rows 1 to 6 or 1 to 7 are usually
  hidden, and row 7 (the week before, which `Q` keeps) is hidden on about 28% of days. The mask of
  experiment 780 hides those tokens, and the page reports the distribution. `Q` therefore shows the
  groups older visible demand than `M` does, and the page says so beside C2. Experiment 780 gave
  every region one cutoff, so the per-token visibility departs from it. The copied
  `assert_history_known` of experiment 780 is extended to check each token's publication time.
  Experiment 793's rule that a run is available 9 hours after its start means a run is admitted when
  its availability time is at or before the origin, equality included. History rows that fall inside
  a lockdown window are masked, as the training rows are.
- **The day types are British.** The day-type table of experiment 780 (French public holidays and
  bridge days) is replaced by weekday, Saturday, Sunday, bank holiday (England and Wales, or Scotland
  for groups `_N` and `_P`), the day after a bank holiday, and the Christmas period, from experiment
  799's bank-holiday sets. A day-type prior still tells a bank-holiday target to attend to bank-holiday
  history days, and the bridge-day prior goes.
- **The embedded-capacity columns** are NESO's solar and wind capacity as known at the origin, as in
  experiment 799. They enter the grid as target-row columns and as columns of each history row,
  using the capacity as known at the origin and not at that day.
- **Every input with a time is asserted against the origin** row by row, with a look-ahead test that
  runs before any fit (not after, as in experiment 780), and a poison test of the history rows.

### Contrasts, thresholds, and decisions

| Contrast | Difference | Threshold | Prediction | Decision |
|---|---|---|---|---|
| C1 (verdict) | `M` minus 0.98 times K1 | 2% | `M`'s MAE within ±3% of K1's | Supported or small gain makes `M` eligible as finalist of the series plan |
| C2 | `M` minus `Q` | Zero | -8% to -20% of `Q`'s MAE | Says whether the recent days carry the information |
| C3 | `M` minus `K` | Zero | Within 3% of `K`'s MAE | Credits the attention only if the upper bound is below zero |

The plain difference of `M`'s MAE and K1's is also read, for the verdict mapping. Each contrast is
read through a 98.33% interval, with the series plan's two sensitivity resamplings (months within
season, and moving blocks of 3 months), neither of which changes a verdict. **The planned contrasts
detect only large differences.** Experiment 780's paired interval on France was about ±92 MW (11% of
K1's MAE) over 24 months. Experiment 799's measured interval for an unlike pair implies about ±79
MW at 98.33% (about 10% of K1's MAE of 752 MW), so a 2% gain cannot be resolved if it exists. A
tie is therefore the likely result, and the page says what the interval rules out.

**The verdict mapping is fixed now.** Supported, small gain, partly supported, refuted, and
inconclusive follow the decision rule in the front matter. Stage B runs `M` alone, so C1 and the
plain difference exist after stage B and C2 and C3 exist only on the 4 screen months (interim). If
stage C does not run, the verdict is at most partly supported, `M` cannot become the series plan's
finalist (which needs supported or a small gain), and the page says that C2 and C3 are interim.
Requiring C2 for supported, and the label "partly supported", depart from the series plan's GB part
3 rule, which reads C1 alone; they follow experiment 780. A C1 below zero with C2's lower bound
above zero is inconclusive. Every number printed before the final scoring is labelled interim.

### Slices fixed in advance

The slices are the whole window, summer months (June to August), winter weekdays outside bank
holidays, England and Wales bank holidays, the Christmas period (24 December to 1 January, as in
experiment 799), days with a national mean temperature below 0 °C, the temperature-decile table, the
evening peak (17:00 to 18:00 local time), the coldest tenth of target days, and the sunniest tenth
of summer middays, with experiment 799's slice definitions. Experiment 780 found `M` ahead of K1 in
summer and behind it on ordinary winter weekdays, so the page reads the slices as point estimates
with no intervals and labels them exploratory.

### Stages, stop lines, and GPU-process-hours

**The work runs in three stages, each with its own stop line, on 1 GPU process at a time.** The
estimates scale experiment 780's measured rates per chain (0.099 GPU-process-hours for `M`, 0.129
for `Q`, 0.041 for `K`, from the time log of that experiment) by 15/13 for the 15 series. The first
chain of each stage is measured and compared with the estimate before the rest start.

| Stage | Content | Chains | Estimate (GPU-process-hours) | Stop line | Starts when |
|---|---|---|---|---|---|
| A, screen | `M`, `Q`, and `K` on 2025-01, 2025-04, 2025-07, and 2025-10, 3 seeds each | 36 | 3.7 | 5 | Plan reviewed, code reviewed, smoke test passed |
| B, full window, main arm | `M` on the other 37 months, 3 seeds | 111 | 12.7 | 15 (cumulative 18) | Stage A passes its futility gate |
| C, comparison arms | `Q` and `K` on the other 37 months, 3 seeds | 222 | 21.8 | 26 | The manager approves, after reading stage B |

The cumulative cost of stages A and B is about 16.6 GPU-process-hours (`M` alone, 14), with a stop
line of 18 for the two together, which the brief set. Stage B's own stop line of 15 binds if stage A
overruns. **Stage C
is not part of the approved budget.** It runs only if the manager approves after stage B, and
the plan recommends it only if the plain difference of `M` and K1 is negative at its point estimate,
because C2 and C3 matter only if `M` is worth keeping, and without stage C `M` cannot become the
finalist. The estimates rest on
experiment 780's measured rates, which came from chains that mostly ran 3 at a time, so per-process
times are inflated and the estimates are conservative. The series plan's figure of 0.24 per chain,
written before experiment 780 ran, is not used; at the measured rate, 54 finalist chains cost about
6.2 GPU-process-hours.

**The futility gate of stage A** advances unless `M`'s mean MAE over the 4 screen months exceeds 1.2
times K1's mean MAE over the same months (K1's is about 683 MW in experiment 799's screen, so the
limit is about 820 MW; K1's full-window MAE is 752 MW), or more than 5% of chains still fail after
one rerun. A chain killed by a launcher restart is rerun and is not a failure; in experiment 780, 15
of 265 processes were killed that way. The screen numbers are interim and set no verdict. A stage
that reaches its stop line stops and waits for the manager.

**Compute settings.** One GPU process on cores 8 to 13, in a `systemd-run --user` unit with
`MemoryMax=12G`, `.venv/bin/python` and not `uv run`, one-thread BLAS, pinned with `taskset`, with
torch 2.15.0 from `uv sync --group gpu`. Experiment 799's stage D waits for Great Britain's ERA5 and
leaves the GPU free for this experiment. Each fit's peak memory is measured in the smoke test; the
history weather is held on the device as 16-bit floats, as in experiment 780. The scorer streams one
fold and one seed at a time, and its expected peak is about 2 GB (11 quantiles, 3 seeds, 15 series,
744 hours), which the write-up replaces with the measured peak.

### Review gates

- **Plan review:** a fresh Opus agent reviews this plan before any code runs. The plan is complete when
  the manager has the Opus verdict.
- **Code review, tier and markers:** full tier, because the fit code is new. The manager runs the
  code review, the review of the fixed code, and the smoke-test review, and records the markers
  `code_review`, `fixed_code_review`, and `smoke_review`. Every phase script refuses to start
  without its marker and without matching hashes of the files this experiment adds.
- **No GPU use before the markers.** The plan commit and the code tests on CPU come first; nothing
  runs on the GPU before the manager records the markers.
- **Real-environment smoke test:** one epoch of every arm on the real device and the real files,
  with output in a scratch folder, then every later stage on validation rows only. Each smoke chain
  also runs the code path of a test month (the row set of kind `test`, its finite check, and the
  attention record) on the held-out validation rows of its last step, which all lie before the
  fold's first day, and it refuses any row on or after that day, so the smoke test never reads a
  test month. Three guards stay
  in the code: a test that every attribute taken from an imported module exists, a failure record
  that stores the exception message and traceback, and a distinct non-zero exit code for a failed
  chain.
- **After the results:** a review of the write-up against the printed report, an audit if a trigger
  of the `ml-experiment` skill fires, and a prose review. A mid-day-onset test does not apply,
  because the experiment injects no events.

### Code, imports, and the departures from "imported, not edited"

**The data side imports experiment 799, and the network side imports experiment 713.** From
experiment 799 (`e00799_*`): `settings` (the run settings, the arms table, the fold and cutoff
functions), `world` (`read_rows`, `build_grid`, `select_rows`, `vintage_lookup`,
`newest_by_cutoff`, `apply_training_targets`, `fit_standardiser`, `fit_target_scale`,
`known_at_origin_rules`, `assert_known_at_origin`, the school-holiday and bank-holiday sets), `score`
(the scorer, the slices, the benchmark rows, the interval machinery), and `gate` (the months check,
the sealed-block refusal). From experiment 713: the network classes (`e00713_model`) and the
modules they import (`e00559_model`, `e00397_models`).

**Experiment 780's `world`, `settings`, `model`, `train`, `chain`, `launch`, `gate`, `lookahead`,
`score`, and `report` cannot be imported as they stand,** because they import experiment 778's and
779's France modules (`e00778_gate`, `e00779_gate`, `e00779_world`, `e00779_settings`,
`e00779_launch`, `e00779_score`), a French day-type table, and a 13-series layout. The plan copies
each into this experiment's folder as `e00801_*.py` and records in the write-up a diff list against
the original. Where experiment 799 has the equivalent (`chain_dir`, `write_atomic`, `TargetScale`,
`GRAD_CLIP`, `Step`, `QUANTILE_LEVELS`, the gate's months check), the copies import 799's.
Experiment 799's `build_grid` is the hourly date-time grid and not the attention grid, which the
copied world builder makes. The edits are larger than a constant change: the world holds demand and
visibility per sample (experiment 780 holds one value per series, day, and hour with one cutoff
per target day), the day type is per series (Scottish holidays for groups `_N` and `_P`), the
model's day-type prior takes British types, and the scorer's contrasts are 801's C1 to C3, whose
verdict needs C2, and not 799's. The network layers, the loss, the quantile read-out, the training
loop, and the placebo draw are copied unchanged. The manager's brief asked for imports, and the
copy is the one departure.

**The experiment depends on experiment 799's code, which is in an open pull request** ([PR #538
(Experiment 799: GB part 2, the K1 network on Great Britain
(plan))](https://github.com/openclimatefix/nged-ml-research/pull/538)). The code branch starts from
that pull request's branch, or waits for it to merge, so the imports resolve. The code review pins
the commit of experiment 799 that this experiment imports (now `66ce4d657`) and diffs every imported
file against it before each stage. K1's stored forecasts and the vintage tables exist on disk
already.

### Standing practices, and which this plan follows

The experiment follows the `ml-experiment` skill's standing practices, with these notes:

- **Cleaned data:** the training rows, the history rows, and the scoring actuals drop what experiment
  799 drops (the lockdown days, rows with a null target, and rows before the first ENS day), and the
  page reports the count per fold. The short-history Primary cut
  does not apply to national series.
- **Refits monthly,** as experiment 799 does. A `HANDOVER.md` in the experiment's folder is updated
  after each phase, and the new code passes `ty check` with no `# ty: ignore`.
- **Every fit saves its network** (`model_ens.pt` and `model_finetune.pt`) and its loss history, and
  the page plots the training and validation loss against the epoch for one fold and one seed per
  arm, with the kept epoch marked.
- **Per-phase time log** with each job's device, start, and end, summed into GPU-process-hours after
  each phase. A "fits starting" line goes to the manager before each stage.
- **Calendar memorisation:** the date-time encoder reads the day of year, as K1 does. A control
  without the day-of-year columns (seed 0, screen months, about 0.5 GPU-process-hours) is not run,
  which departs from the skill's rule. Experiment 780's control moved the MAE by 5.3% and its audit
  cleared the flag, because K1 reads the same columns. Stage A can add the control if the manager
  asks.
- **The climatology row and the debiased NESO row** come from experiment 799's benchmarks.
- **Tails and cost:** the page gives q01, q05, q95, and q99 coverage and pinball loss. The avoidable-curtailment
  cost does not apply to national demand.
- **No synthetic data,** so the synthetic-world gallery and the mid-day-onset test do not apply.
- **No NGED generator is involved,** so the anonymisation rule is not triggered.
- **Prior advice followed:** experiment 713 (score the read-out without attention before crediting
  attention), experiment 778 (compare with the operator's debiased forecast), and experiment 780
  (set no threshold finer than the interval can resolve, keep the recent days in the grid, state
  which MAE a comparison uses, report band widths, and fix slices in advance). **Departures:**
  experiment 780's advice to let the fine-tune keep its starting state when no epoch improves is not
  applied, because K1's stored forecasts were fitted under the current rule, so the page records the
  share instead.

### The write-up

The write-up opens with a plain take-home message, lists every input bug found, how it was detected,
and how it was corrected, links every data source with its licence, and uses a collegial tone toward
NESO and Elexon. The sources are those of the series plan: Elexon's BMRS demand outturn under the
[BMRS data licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/),
NESO's forecasts and embedded capacity under the [NESO Open Data
Licence](https://www.neso.energy/data-portal/ngeso-open-licence), Elexon's open settlement data
(AGV), whose page names no licence, and ECMWF ENS through
[Dynamical](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) under CC BY
4.0 and ECMWF's terms, the bank holidays from GOV.UK and the census populations and licence-area
polygons that weight the weather under the Open Government Licence v3.0 and the NESO Open Data
Licence, as listed in the series plan, which also holds the download appendix.

**The write-up has many figures, and the forecast figures must look believable.** The write-up has:

- **Attention maps** for several kinds of target day (a winter weekday, a bank holiday, the
  Christmas period, a summer Sunday, and the coldest day), by hour, from the stored seed-0 weights,
  and the mean read-out weight of each history day by day type.
- **Prediction time series against actuals:** a winter week and a summer week of `M`, K1, NESO's
  forecast, and INDO, with `M`'s 10% to 90% band, and a day-ahead panel for at least four more days.
  The forecast covers only the next calendar day, so the series plan's 14-day horizon plot does not apply.
  Every figure reads the stored hourly forecasts, so no flat hold of a 3-hour weather window can
  appear, and the weather inputs interpolate as experiment 793 does.
- **The 41 monthly differences** of each planned contrast, the error by hour and by month, the loss
  curves, and the slice table.
- **Checks:** the median forecast minus the mean forecast, the error of the median beside every
  quantile-score contrast, the triggers that fired, and the review markers.

## Files

- `ml-experiments/00801-national-demand-gb-part-3-msa-network/` (planned): the settings, world
  builder, network, training, chain, launcher, gate, look-ahead test, scorer, and report scripts,
  each named `e00801_*.py`, copied from [experiment
  780](../00780-national-demand-france-part-3-msa-network/result.md) and adapted to experiment
  799's tables.
- `data/ml-experiments/00799-national-demand-gb-part-2-k1-network/` (read): `chains/k1/` forecasts
  (the reference K1), `tables/` (the vintage and embedded tables, `rows_09utc/`), and `scores/`.
- `data/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/` (read): the
  benchmark forecasts, the origins tables, and the ENS hourly tables.
- `data/ml-experiments/00801-national-demand-gb-part-3-msa-network/` (written): chains with
  networks, loss histories, attention weights, and forecasts, the scores, the logs, and the review
  markers.
