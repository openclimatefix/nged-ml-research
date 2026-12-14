---
id: "00806"
slug: solar-a2-calibration-network
title: >-
  Can a small neural network, fed the forecast ranges of the solar network trained on CAMS and ERA5
  (arm A2), the ENS ensemble spread of the weather, and the forecast lead, output calibrated ranges
  whose CRPS is no worse than the ENS-trained network's (arm E0), while keeping A2's smaller autumn
  bias?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
status: planned
kind: other
date: 2026-12-14
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (quantile tables per refit, per
  calibrator candidate and seed), calibrator state files, and per-epoch loss histories in the data
  folder only. (2) Several designs would test the hypothesis (two deciding calibrators, C-med and
  C-all, and four ablations: without the month inputs for each, without the ENS spread inputs, and
  trained only on mature refits); all are fixed here before any score. (3) Spans code from
  experiments 666, 742, 745, 788, 791, 792,
  795, and 796, imported without edits. (4) Touches no serving path, no degradation rule, and no
  production package. (5) Changes no contract. About 0.9 GPU-process-hours (100 extra refits of
  A2) and about 5.5 CPU-process-hours (the calibrators, 330 fits). Reviews: a fresh Opus review of
  this plan,
  the manager's review markers for the new fit code (`code_review`, `smoke_review`,
  `fixed_code_review`), a fresh Opus review of the write-up, and a Sonnet prose review.
hypothesis: >-
  A small neural network (the calibrator, about 2,000 parameters) that reads the 11 quantiles of A2,
  the ENS ensemble spread of irradiance, temperature, wind, and the physics-lite power estimate, the
  lead, the sun elevation, and the month
  gives ranges whose daylight CRPS over the 14 origin months of block Y is no more than 0.10 points
  of capacity above E0's, with 85% to 95% of observations inside its 5th to 95th percentile band and
  at most 2.5% above its 99th percentile, while keeping A2's smaller autumn bias. The mechanism is
  that A2's ranges are too narrow because A2 trains on weather without forecast error, and the
  ENS spread and the lead tell the calibrator how uncertain the weather is on each day. Candidate
  C-med rescales A2's offsets from the median and leaves A2's median alone. Candidate C-all also
  shifts the median.
prediction: >-
  Written before any score. H_x is CRPS(x) minus CRPS(E0), in points of capacity, positive when x is
  worse. C-med: H over Y -0.02 (-0.20 to +0.15); H over D -0.05 (-0.35 to +0.30); inside90 over Y
  89% to 93%; share above q99 about 1.5%; C-med minus A2S over Y -0.05 (-0.15 to +0.05); bias B
  equals A2's to 1e-9; verdict `supported` or `partly supported`. C-all: H over Y -0.05 (-0.25 to
  +0.15); B over D 2.5 (1.7 to 4.0), so the median shift gives back part of A2's bias gain;
  inside90 89% to 93%. The month ablations differ from their candidates by under 0.05 points of CRPS
  over Y; C-med-nospread is 0.03 (-0.02 to +0.08) worse than C-med over Y, so the spread inputs help
  a little; C-med-late differs from C-med by under 0.05 over Y. The step check passes for both
  candidates, and fails for A2S at
  the 24-hour lead-band edges.
decision_rule: >-
  Written before any score. Rows, truth, and blocks are experiment 795's. Y: the 14 origin months
  2025-09 to 2026-10. Y10: the 10 months of Y outside D. D: origin months 2025-09, 2025-10, 2026-09,
  2026-10. K: runs 2026-11-01 to 2026-11-27, scored once, after the Y and D facts are committed.
  Candidates x in {C-med, C-all}. Deciding contrasts: H_x over Y (97.5% interval, Bonferroni across
  the two candidates, inflated by the square root of 4/3, 20,000 resamples of the four origin blocks
  of each month, one set of draws for every arm, RNG seed 806) against the margin +0.10 points of
  CRPS (kept from experiment 796: 1.4% of E0's 7.09 over Y, under a fifth of A2's harm of 0.56);
  and the bias gain B(E0) minus B(x) over D (97.5% interval) against the bar 1.0 point of capacity
  (experiment 795's bar). The mapping from results to a verdict is in "Verdict mapping" below, and
  the experiment's verdict is the better of the two candidates'. The 95% intervals of H_x over Y10,
  D, and K, of CRPS(x) minus CRPS(A2S) over Y, and of B over K are descriptive.
benchmark: >-
  Arm E0 (trained and fed on ENS), arm A2 (trained on CAMS and ERA5, fed ENS), and arm A2S (A2 with
  the trailing 28-day spread scaling of experiment 796, rebuilt by experiment 796's code). E0 and A2
  are experiment 795's stored quantile tables, seeds 310 to 319. Descriptive: arm E0B (E0 with a
  trailing 28-day bias correction) and the ablations C-med-nm and C-all-nm (without the two month
  inputs), C-med-nospread (without the four ENS spread inputs), and C-med-late (trained only on rows
  from refits with at least 10 months of history).
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight continuous ranked probability score (CRPS, twice the mean pinball loss over 11 quantile
  levels) in points of stored effective capacity; with the bias statistic B (the mean over months of
  the absolute monthly mean error of the median, in points of capacity), the mean absolute error
  (MAE) of the median, the q01, q05, q95, and q99 pinball losses, the share of observations above
  q99, inside90 (the share between the 5th and 95th percentiles), and the step statistics of the
  ranges between adjacent half-hours.
---

We ask whether a small neural network can repair the forecast ranges of a solar forecast after the
fact. The forecast is arm A2 of [experiment
795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md): a neural network
that trains on estimates of past weather and is fed ECMWF's 51-member ensemble forecast (ENS) when
it forecasts. A2 forecasts the middle of the power range with a smaller autumn bias than arm E0, the
same network trained on ENS, but its ranges are too narrow: 5.85% of observations lie above its
99th percentile (E0: 1.55%), and its continuous ranked probability score (CRPS, a score for the
whole forecast range; smaller is better) is 0.56 points of capacity worse than E0's over 14 months.
[Experiment 796](../00796-solar-a2-band-recalibration/result.md) widened A2's ranges by factors
learned from A2's last 28 days of errors (A2S), reaching +0.045 (interval -0.071 to +0.166) against
E0, which does not rule out harm beyond +0.10 and may step at the edges of the lead bands. This
experiment trains a calibrator, a neural network of about 2,000 parameters, that reads A2's own
quantiles, the spread of the ENS members for irradiance, temperature, wind, and a physics-lite power
estimate, and the lead, and outputs the
ranges directly. The plan below fixes every setting before any score.

## Plan

### Verdict mapping

Written before any score, for each candidate x in {C-med, C-all}; the first row that matches
decides.

| Row | Condition | Verdict for x |
|---|---|---|
| a | A leakage check (the look-ahead and training-window check), the environment assertion, or the folder check fails (applies to the whole experiment) | `invalid` |
| b | A control fails (applies to the whole experiment): the A2, E0, and A2S known answers, the C-med median control, the two synthetic controls, or a refit of A2 does not finish | `inconclusive` |
| c | The lower bound of the 97.5% interval of H_x over Y is above +0.10, or the bias gain B(E0) minus B(x) over D has a 97.5% upper bound below 0 | `refuted` |
| d | The point estimates of H_x over Y and over D are below +0.10, the upper bound of the 97.5% interval of H_x over Y is below +0.10, inside90 over Y is 85% to 95%, the share above q99 over Y is at most 2.5%, the bias gain over D is at least 1.0 with a 97.5% lower bound above 0, and the step check passes | `supported` |
| e | The point estimates of H_x over Y and over D are below +0.10, both calibration conditions hold, the bias gain over D is at least 1.0 with a 97.5% lower bound above 0, and the step check passes, but the upper bound of the interval of H_x is not below +0.10 | `partly supported` |
| f | Row d or row e holds apart from the bias condition | `small gain` if the 97.5% interval of H_x over Y lies wholly below 0, else `not supported` |
| g | Anything else | `not supported` |

Rows a and b apply to the whole experiment and are read first. For each candidate, the order is: the
first matching row c to g, then the K demotion, then the month cap. The month cap applies when the
point estimate of H over Y of the candidate's month ablation (C-med-nm or C-all-nm) differs from the
candidate's by more than 0.10 in either direction, and it caps the verdict at `partly supported`.
The experiment's verdict is the best of the two candidates' capped verdicts in the order
`supported`,
`partly supported`, `small gain`, `not supported`, `refuted`, `inconclusive`, `invalid`. K demotes
`supported` to `partly supported` when the lower bound of the 95% interval of H_x over K is above
+0.10, as in experiment 796; otherwise K does not change a verdict. Experiment 796 already scored K
for A2, E0, and A2S, so K is fresh only for the calibrator arms. The write-up
also states, separately from the verdict, whether CRPS(x) minus CRPS(A2S) over Y has a 97.5%
interval wholly below 0 ("better than A2S") or wholly above 0 ("worse than A2S"). A candidate that
passes row d but is not better than A2S is a candidate for production only if it is smoother than
A2S, because A2S needs no second neural network.

### Bias and power, stated before any score

- **C-med's bias gain is known before the fit.** C-med's median is A2's, so B(E0) minus B(C-med)
  over D equals experiment 795's 3.77 points (97.5% interval 0.93 to 5.09). For C-med the verdict
  therefore rests on the CRPS contrast, the two calibration conditions, and the step check.
- **C-all can give the bias gain back.** C-all passes the bias condition while it keeps at least
  1.0 of the 3.77 points. The write-up also reports B(C-all) minus B(A2) over D (95% interval), so a
  reader sees how much of A2's gain survives.
- **Power.** Experiment 796's interval of A2S against E0 over Y runs about 0.12 each side at 95%,
  and the 97.5% interval is wider, so `supported` needs a point estimate of H near -0.03 or lower.
  The C-med prediction of -0.02 makes `partly supported` the likely verdict. The interval half-width
  of each candidate is printed beside the verdict.

### Arms

- **E0:** trained and fed on ENS (experiment 795's control). **A2:** trained on CAMS and ERA5, fed
  ENS (experiment 795's reference). Both are the seed-averaged stored quantile tables, seeds 310 to
  319.
- **A2S:** A2 with its offsets from the median multiplied by a factor for the lower half and one for
  the upper half, from A2's errors over the trailing 28 days, for each of 14 lead-day bands. It is
  read from experiment 796's stored arms with its `load_arm`, or rebuilt in-process by its `build()`
  writing to this experiment's own folder; the script `e00796_arms.py` is never run, because it
  rewrites 796's `arms/` folder and stamp. The 7.13 over Y must be reproduced to 0.001. Experiment
  796's smoke mode is never switched on.
- **C-med:** the calibrator rescales A2's offsets from the median and leaves A2's median unchanged.
- **C-all:** the calibrator rescales the offsets and also shifts the whole band, so A2's median
  moves.
- **C-all-nm:** C-all without the two month inputs.
- **C-med-nospread:** C-med without the four ENS spread inputs (15 inputs, 1,898 parameters).
- **C-med-nm:** C-med without the two month inputs. The no-calendar-memorisation rule asks for this
  control, because the calibrator trains on about 14 seasons of days at most and could learn which
  months were narrow.
- **C-med-late:** C-med trained only on rows from refits with at least 10 months of history
  (descriptive; see "The training rows are the binding limit").
- **E0B:** E0 multiplied by its trailing 28-day bias ratio (descriptive, from experiment 795).

### The training rows are the binding limit

**The stored A2 forecasts hold too few out-of-fold rows for the early folds, so the plan refits A2
on ten earlier origin months.** A calibrator must learn from forecasts that the forecasting network
did not train on. Experiment 795 stored such forecasts for 16 monthly refits, 2025-08-01 to
2026-11-01 (a refit at the first of a month forecasts the runs of that month; 00 UTC runs only,
valid times 12 to 347.5 hours ahead). Block Y starts in 2025-09, so the first fold would see only
the month of 2025-08, about 70,000 daylight rows from about 31 run-days at 6 farms. ENS tables
exist from 2024-04-01 (experiment 792's tables, 341,844 rows per farm and 6 farms). The plan
therefore adds A2 refits for 2024-10-01 to 2025-07-01 (ten months, each with at least six months of
training history), seeds 310 to 319, and E0 is not refitted.

- **Which rows.** The training rows are filtered as experiment 795's scored rows are
  (`e00792_score.base_rows`): sun at least 5 degrees up, the half-hours that the `substation_zero`
  rule flags dropped, finite observed power. The calibrator's inputs, loss, and clip use `new_mw`,
  the capacity that A2's tables are scaled by (2% to 12% above the stored effective capacity at
  every farm; A2's median exceeds the stored capacity on 1,264 rows of seed 310 and its q99 on about
  59,000), as experiments 795 and 796 do. Scoring is in points of stored effective capacity, as in
  experiment 795. Clipping at the stored capacity instead would move A2's median.
- **Rows per fold.** The calibrator of fold month m trains on out-of-fold A2 rows with a run in an
  earlier month and a valid time before the fold's refit minus one day. The first fold (2025-09)
  has 11 months of rows (2024-10 to 2025-08), about 0.7 million daylight rows from about 330
  run-days at 6 farms; the last fold (2026-11, block K) has 25 months, about 1.6 million rows. The
  actual counts per fold are printed by the code and published, after the rows are built.
- **The independent information is the run-days.** The rows of one run-day share one weather
  situation, so 330 run-days at 6 farms is the sample size that bounds a calibrator of about 2,000
  parameters. The plan keeps the calibrator small, stops it early on the last 61 days of its
  training window, and adds weight decay.
- **Cost of the extra refits.** One A2 fit took 30 s in experiment 795 (161 fits, mean 29.8 s), so
  100 fits take about 0.83 GPU-process-hours. The stop line is 1.5 GPU-process-hours, the warn line
  1.0, and the calibrators use CPU only.
- **Weaker early networks.** A2 refitted in 2024-10 trains on 6 months, where the networks in
  experiment 795's tables train on 16 months (the 2025-08 refit) to 31 months (the 2026-11 refit),
  so the early rows come from a weaker network.
  Each of those refits also holds back 61 days as its stopping window, so the 2024-10 refit fits on
  April to July 2024 only, and the first autumn folds learn their autumn rows from these weaker,
  summer-trained networks. The write-up reports A2's MAE and spread by refit month. A descriptive
  sensitivity arm, C-med-late, trains C-med only on rows from refits with at least 10 months of
  history (2025-02 onwards), and a fold with fewer than 6 months of such rows is not scored for
  C-med-late. A learning-curve reading
  (CRPS of a fold against the months of training rows it had) is descriptive.
- **Isolation of the extra refits.** Experiment 795's fit script writes to its own data folder, and
  experiment 796's `code_stamp` hashes every file in 795's `fits/A2`, so new files there would void
  796's stored arms. The refits run with `E00795_DATA_DIR` pointing at a folder of this experiment
  (`a2_refits`) that holds a read-only symlink to 795's `inputs/analysis_half_hours`, with
  `--families A2`. A check asserts that 795's `fits/A2` still holds exactly 480 files afterwards.
- **No overwriting of earlier experiments.** Every process except the refit worker asserts that
  `E00795_DATA_DIR` and `E00796_DATA_DIR` are unset (a refit worker sets only `E00795_DATA_DIR`).
  A check hashes the contents of every file in experiment 795's and 796's data folders before the
  first phase and after the last, and fails on any difference.
- **Earlier finding.** The audit of experiment 795 found that A2's share above q99 rises with the
  lead, which is why the lead is an input.
- **Longer ENS history.** The maintainer notes that ENS exists since 2020. Rows from before 2024-04
  would need a new fetch and build of experiment 792's tables and are not in the plan. The
  learning-curve reading says whether the extra years would help.

### The calibrator

- **Inputs (19, each standardised on its training rows):** A2's median divided by `new_mw` (1); A2's
  10 offsets from the median, the other 10 quantiles minus the median, each divided by `new_mw`
  (10); the ENS member standard deviation of irradiance, temperature, wind,
  and the physics-lite power estimate (4; the columns `ghi_sd`, `temp_sd`, `wind_sd`, `pl_sd` of
  experiment 792's tables); the lead in hours divided by 348 (1); the sun elevation in degrees (1);
  and the sine and cosine of the day of the year (2). These are all known at the origin: A2's
  quantiles use the origin's ENS, the spreads are ENS members of the same run, and the lead and the
  sun need no data. **The plan leaves out cloud-cover spread**, because experiment 792's tables hold
  `tcc_sd` only for runs from 2025-11-21 onwards (`has_tcc` is 0 before, and `tcc_sd` is missing),
  so the input would be absent from most training rows and would act as a flag for the era. Cloud
  cover is not among A2's 11 inputs. The code asserts that no input holds a null or a NaN in any
  training or scored row (the missing cloud-cover spread is NaN, not null).
- **Layers:** two hidden layers of 32 units with SiLU activations. C-med's output has 10 values, one
  per quantile other than the median, and C-all's has one more. 2,026 parameters for C-med, 2,059
  for C-all, 1,962 for C-med-nm, 1,995 for C-all-nm, and 1,898 for C-med-nospread (counted by the
  code, asserted in the smoke test).
- **Outputs.** C-med: q_k' = q50 + s_k × (q_k - q50), where s_k = 2 to the power of 3 tanh(z_k), so
  that s_k lies between 0.125 and 8 and equals 1 at initialisation (the last layer starts at zero).
  C-all: the whole band also moves by 0.15 × `new_mw` × tanh(z_0). The result is sorted (as
  `e00795_score.served` does) and clipped to [0, `new_mw`], as experiments 795 and 796 clip.
- **Loss, optimiser, and stopping.** Mean pinball loss over the 11 quantile levels on observed power
  divided by `new_mw`, AdamW with a learning rate of 1e-3, weight decay 1e-4, batch 4,096, at most
  30
  epochs, stopped on the last 61 days of the fold's training window (the same stopping window as
  experiment 795's networks). The validation rows are chosen by valid time. A run from up to 14 days
  before the window can have its long leads inside the window while its short leads train; the
  training cut keeps every such row before the fold's refit, so the overlap leaks nothing into the
  test month. Five seeds per fold for each deciding candidate and three for each ablation (the
  ablations' contrasts with a candidate use the candidate's first three seeds only, so that the seed
  count does not confound them); the five
  quantile tables are averaged quantile by
  quantile and sorted, as experiment 795 does for its ten seeds.
- **Smoothness.** The calibrator reads the lead as a continuous input, so its factors vary smoothly
  with the lead, where A2S's factors are constant inside each 24-hour band. The step check is
  pre-registered under "Checks".

### Consequences of the ablations, pre-registered

- **Month inputs.** If H over Y of C-med-nm or C-all-nm differs from its candidate's by more than
  0.10 (point estimates, in either direction, on the candidate's first three seeds), the write-up
  says the result depends on the month inputs, and the candidate's verdict is capped at `partly
  supported`.
- **Spread inputs.** If the 95% interval of CRPS(C-med) minus CRPS(C-med-nospread) over Y includes
  0,
  the write-up says the ENS spread does not do the work, and states the claim as "A2's own
  quantiles and the lead suffice".

### Folds and scoring

- **Folds:** one calibrator per origin month from 2025-09 to 2026-11, 15 folds, trained only on rows
  before the fold, as above. Each calibrator scores the runs of its own month.
- **Rows, blocks, and intervals:** experiment 795's rows, blocks Y, Y10, D, and the confirmatory
  block K, and its `Contrasts` machinery (month-block bootstrap, RNG seed 806 for this
  experiment). K is scored once, after the facts of Y, Y10, and D are committed and pushed.
- **Metrics:** CRPS, B, MAE of the median, q01, q05, q95, and q99 pinball loss and coverage,
  inside90, and the share above q99, in points of capacity; B is reported with its direction (a
  signed monthly mean of observed minus forecast median) beside the absolute figure.

### Checks pre-registered before any score

- **No look-ahead.** A test builds every calibrator's training rows from stored rows with explicit
  filters and asserts that every row has a run and a valid time before the fold's refit minus one
  day, that the ENS spread columns come from the row's own run, and that the stopping window is the
  last 61 days of the training rows. The calibrator's inputs are listed in a constant and asserted
  against the table's columns.
- **Known answers.** The code reproduces experiment 795's E0 and A2 numbers over D and Y to 0.001
  and experiment 796's A2S numbers to 0.001. A synthetic known-answer test (A2 offsets that are too
  narrow by a known factor 2, and a calibrator fed a spread feature that signals the factor) must
  recover the factor to 10%. A control that must change nothing: a calibrator trained on A2 rows
  whose offsets already equal the empirical ones returns factors within 5% of 1.
- **Step check.** For each farm, run, and pair of adjacent half-hours with the sun at least 5
  degrees up in both and a mean width of at least 0.5 points of capacity, let
  d be the absolute change of the width q95 - q05 divided by the mean width of the pair, so that an
  arm that widens A2 by a constant factor keeps the same d. The check passes for an arm when (i)
  its 99th percentile of d is at most 1.5 times A2's 99th percentile of d on the same pairs, and
  (ii) at each pair that crosses a 24-hour lead-band edge (35.5 to 36 hours, 59.5 to 60 hours, and
  so on), its mean d is at most 1.5 times the mean d of the two pairs just before and the two pairs
  just after the edge pair, in ratio to
  A2's same ratio. The edges fall at 12 UTC, where diurnal width changes are small, so the neighbour
  comparison is local. The share of rows where the quantiles cross before the sort is reported for
  every arm. A2S is scored on the same check for comparison; the prediction that A2S
  fails at the edges is a prediction, not a gate.
- **C-med's median equals A2's.** The largest difference between the median of C-med (and of
  C-med-nm, C-med-nospread, and C-med-late) and A2's median over all rows is at most 1e-9 points;
  this is a control, and a failure gives row b.
- **Median minus mean.** The median minus the mixture mean of each arm, per farm; and the MAE of the
  median beside every CRPS contrast.
- **Seeds.** The five calibrator seeds are scored separately; the verdict reads the averaged table,
  and the write-up reports the spread of H over Y between seeds.
- **Leave one farm out.** H over Y with each farm removed from scoring (the calibrators are not
  refitted).
- **Triggers.** The audit triggers of the `ml-experiment` skill are checked after the scoring, and
  an audit runs if one fires.

### Compute, memory, and review gates

- **Review tier: full.** The calibrator is new fit code, so the plan has markers `code_review`,
  `smoke_review`, and `fixed_code_review`, each from a fresh Opus agent and recorded by the
  manager, and a phase script refuses to start a phase without its marker. The 100 extra A2 refits
  reuse experiment 795's reviewed fit script unchanged; its commit and the diff against it are the
  subject of a read-only Opus check, as for experiment 797.
- **Slots and cores.** Cores 20 to 25, one GPU process at most. The A2 refits run as one worker
  pinned to core 25 with `OMP_NUM_THREADS=1` and a memory cap of 12 GB. The calibrators run on CPU,
  one process per seed on cores 20 to 24, each at one thread and capped at 6 GB.
- **Memory.** The scorer streams one fold at a time. A fold's table is at most 1.6 million rows of
  about 20 float32 columns (130 MB) for training, and about 60,000 rows of 11 quantiles per arm per
  fold for scoring. The expected peak is under 3 GB per process; the measured peak is recorded in
  the
  time log.
- **Stop lines.** GPU: warn at 1.0 and stop at 1.5 GPU-process-hours for the extra refits. CPU: the
  calibrators are 15 folds × (2 deciding candidates × 5 seeds + 4 ablations × 3 seeds) = 330 fits,
  at an assumed 60 s each, about 5.5 CPU-process-hours; the smoke test measures the real time, and
  the warn and stop lines are 6.0 and 7.0 CPU-process-hours. The build time of the fold tables
  counts. If the smoke test projects more than 7.0, the worker stops and asks the manager. On a stop
  line the worker
  asks the
  manager.
- **Time log and fits starting.** Each job writes its device, start, and end to `time_log.csv`, and
  the manager receives a "fits starting" line (fit count, projected hours, memory caps, cores) at
  the start of each fit phase.
- **Smoke test.** One epoch of every arm on the real device and input files, writing to a scratch
  folder, takes each stage once on validation rows only (the stopping window), without reading a
  fold's test months.

### Standing practices followed and departed from

- **Followed:** cleaned data (experiment 795's rows already drop the flagged half-hours); torch
  2.15.0 for the calibrators; at most 4 lines per panel in every figure; monthly
  refits; reuse of stored predictions as the control and the reference; the tails and the MAE beside
  CRPS; plots of the forecasts (a day-ahead forecast and the 14-day horizon of one forecast split
  into two 7-day panels, each panel with at most 4 lines, with a random farm; the one example farm
  carries a letter from P to U, chosen at random and never one of the site labels A to F that the
  repository uses elsewhere); a
  loss plot of the calibrator (solid is the training loss,
  dashed is the validation loss on the held-out last 61 days); no calendar dates on a generator's
  time-series axis (days 1 to 7).
- **Data bugs:** the write-up lists every input bug found. The plan reviews found two before any
  fit: cloud-cover spread is NaN before 2025-11-21 (see "The calibrator"), and `new_mw` is 2% to 12%
  above the stored effective capacity at every farm (see "The training rows").
- **Failed projection check in the smoke run.** The smoke run's CPU projection gave 10.4
  CPU-process-hours for the 330 calibrator fits against the 7.0 stop line, and the phase script
  stopped there. The projection multiplies a rate measured on 72,000 rows and 2 epochs, so each
  fit's fixed cost inflates it, and the plan's estimate of about 5.5 hours came from the measured
  epoch counts of experiment 795. The manager accepted the run on that reasoning. The real run keeps
  the live 7.0 stop line, which stops the fits between jobs (exit 8), and the page reports the
  measured hours. The look-ahead check and the scoring of validation rows ran afterwards as separate
  commands, outside the phase script, with the same environment.
- **Crossing share of the reference arms.** The crossing share of A2, A2S, and E0 in the descriptive
  facts is counted over every stored half-hour of their tables, which include half-hours that are
  not scored. The calibrators' crossing share counts the scored test rows only, so the two figures
  cover different rows. No verdict uses either.
- **Time log memory.** On a fit line of `time_log.csv`, `peak_rss_mib` is the peak memory of the worker
  process so far, not the peak of that one job.
- **Departures:** B over K is descriptive for C-med (its median is A2's, so the value is A2's and
  known). Experiment 796 already scored K for A2, E0, and A2S, and the design choices of this plan
  (the lead input, the spread inputs, the margin) were made knowing those K figures, so K is a
  confirmation only for the calibrator arms' parameters, which no K figure has touched. There is no
  synthetic data in the fits, so no synthetic-world gallery.
- **Departure in the synthetic check.** The code's known-answer test gives each row its own
  factor, which grows with the row's ENS spread (the true factor is the row's spread divided by
  0.04, so it differs between rows), where the plan wrote one fixed factor of 2. The recovered mean
  factor is compared with the true mean factor in the lowest and in the highest third of the spread
  input. The pre-registered tolerances stay: 10% for the known answer and 5% for the null control.
- **Reading the folder check.** The folder check runs after the last scoring phase and writes its
  result to `checks.json`. The write-up reads `checks.json` after that last check, and sets the
  verdict to `invalid` by hand if the folder check failed.
- **Advice from earlier experiments.** This plan follows experiment 795's advice to add a spread
  correction and then retest CRPS over the 14 months (this experiment is that retest), and
  experiment
  796's advice to compare with the trailing 28-day bias correction (E0B is reported), and its
  advice to expect wider factors at long leads (the lead is an input). It does not scale E0,
  following experiment 796's advice not to expect a gain there.

### What a production port would need

- **A2:** a solar network trained on CAMS and ERA5 and fed ENS, refitted monthly, as in experiment
  795.
- **Out-of-fold A2 forecasts for training the calibrator:** at each refit, A2's forecasts from
  earlier refits for the months before the refit. Production would need to keep those forecasts, or
  to recompute them by the same monthly refits.
- **ENS spread in the serving path:** the standard deviation across the 51 members of irradiance,
  temperature, wind, and the physics-lite power estimate at each valid time. Production's checkout
  keeps one row per ENS member, so the spread can be computed from it. Production lacks a solar
  network, the physics-lite power per member, and the 15-minute CAMS training pipeline.
- **Portability.** No candidate can reach production within days: the calibrator sits on A2, which
  is not in production, and porting A2 first adds days of work for the calibrator.
- **At serve time the calibrator reads** A2's 11 quantiles for the half-hour, the four ENS standard
  deviations, the lead, the sun elevation, and the day of the year, and
  returns 11 quantiles. It needs no observed power, unlike A2S, which needs the last 28 days of
  telemetry, so a missing day of telemetry does not touch it.

### Reviews and order of work

1. Opus review of this plan; findings triaged in the plan commit; the manager receives the plan PR
   number.
2. After the manager's markers: write the code, the Sonnet code reviews, the smoke test, then the
100
   extra A2 refits, the calibrator fits, the scoring of Y, Y10, and D, and the commit of those
   facts; then K once.
3. The write-up, an Opus review of the write-up, the prose review, and the manager's merge.
