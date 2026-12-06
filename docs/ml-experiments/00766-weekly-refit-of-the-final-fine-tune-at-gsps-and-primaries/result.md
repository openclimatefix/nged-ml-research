---
id: "00766"
slug: weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries
title: >-
  Does refitting only the last training stage every week, instead of every month, make the grid
  supply point neural network and Primary substation neural net v1 forecast demand better?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
  - lagged-power-and-error-correction
status: planned
kind: change
protocol: demand-v2
size: >-
  Anything else. (1) It stores about 2,100 fitted stage-3 network state files (about 1,760 at the
  grid supply points, about 175 in the Primary weekly arm, and up to 155 in the Primary placebo),
  their forecasts at 13 levels, per-row score tables, and loss histories, all in the data folder
  only. (2) More than one design would test the hypothesis: the weekly fit could start
  from stage 2 or from the previous week's fit, the placebo could change the seed or the row
  order, and the first week could be refitted or reused; the plan fixes one of each and gives the
  reason. (3) It patches the cut-off schedule inside experiment 760's import closure of experiment
  669 and 574 code, and inside experiment 677's step-5 chain as experiments 754 and 759 run it, and
  the callers of those closures cannot be named without searching. (4) It touches no serving path
  and no degradation rule. (5) It changes no contract. Reviews, set by the manager's brief: an Opus
  plan review, an Opus code review, a second Opus review of the fixed code if the first finds many
  problems, a smoke test on the real device, an Opus results review that re-derives the headline
  numbers, an Opus review of the write-up against the printed report, an Opus prose review, and an
  audit if a trigger fires. Sonnet agents write the code and the write-up.
hypothesis: >-
  Refitting only the final fine-tune (stage 3) every 7 days from each fold's stored stage-2
  network, instead of once at the start of the month, lowers the 13-level CRPS of the grid supply
  point neural network (arm R) at series 28 and of Primary substation neural net v1 at the six
  Primaries metered in signed MW, at lead days 0 to 5. The level offsets in the readings last a
  few weeks (experiment 748 measured a week-to-week correlation of 0.67 in the error of the median
  at series 28 and a month-to-month correlation of 0.19), so a fine-tune whose newest training row
  is at most 7 days old can follow offsets that a fine-tune up to 30 days old misses.
prediction: >-
  Written before any fit. W1 (weekly minus monthly, series 28, lead days 0 to 5, 20 development
  folds, 10-seed average) has a point estimate between -0.02 and -0.15 points of effective
  capacity, best guess -0.07, smaller than the 0.13 to 0.19 points of experiments 87, 510, and 511,
  because arm R already reads two power lags at least 3.5 hours old that carry part of the recent
  level. W2 (weekly minus monthly, pooled six signed-MW Primaries, lead days 0 to 5, 8 development
  folds, 5-seed average) has a point estimate between 0.00 and -0.08, best guess -0.03, because
  Primary NN v1's lags are at least 24 hours old and its fine-tune drops the newest 7 days. The
  effect on the origins of days 7 to 31 of each month alone is about four thirds of the all-origin
  effect, because the first 7 origins of each month are forecast by the same network in both arms.
  The placebo P (weekly refits on the month-start rows with a new training seed) differs from the
  monthly control by less than 0.03 points at series 28. The range of the monthly mean error of the
  median at series 28 over the 20 development folds shrinks by 5 to 20 MW from its monthly-refit
  value. Predicted verdict: `partly supported` (W1 a gain, W2 not resolved), with `small gain`
  about as likely.
decision_rule: >-
  Two counted contrasts, each the 13-level CRPS of an arm's seed-averaged quantiles (the mean of
  the seeds' quantiles, level by level, sorted within the row) minus the monthly control's
  seed-averaged quantiles, on the same rows and the same seeds, all origins of each fold's month.
  W1: grid supply point arm W minus experiment 760's stored arm R, series 28, lead days 0 to 5
  (lead hours 0 to 144 from the 12:00 UTC contract origin), development folds 2024-11 to 2026-06
  (valid times before 2026-07-01, 20 origin-month blocks), seeds 0 to 9. W2: Primary arm W minus
  Primary NN v1's stored monthly fits (experiment 754's arm C and experiment 759's arm P0), pooled
  over the six signed-MW Primaries, lead days 0 to 5, the 8 development refits 2024-11, 2024-12,
  2025-01, 2025-03, 2025-11, 2026-02, 2026-04, and 2026-06, seeds 0 to 4. Each interval is the
  point plus or minus z = 2.2414 (the two-sided 97.5% normal quantile, a Bonferroni correction over
  the 2 counted contrasts) times the square root of the sum of the month-block bootstrap variance of
  the per-row contrast (blocks by origin month, 20,000 resamples) and the delete-one-seed jackknife
  variance taken on the paired difference, because the weekly arm and the control share stages 1
  and 2 and the seed at every fit, as experiment 760's `e00760_stats.contrast` computes it. The
  porting threshold T is 0.05 points at series 28 and 0.03 points pooled at the six, the GSP
  research plan's thresholds, because a weekly refit adds a scheduled training job to production.
  Reading of each contrast: "gain" if the upper bound is below 0 and the point is at or below -T;
  "small gain" if the upper bound is below 0 and the point is above -T; "harm" if the lower bound
  is above 0; "ruled out" if the lower bound is above -T and the upper bound is at or above 0;
  "unresolved" otherwise. Verdict, first rule that applies: (1) `invalid` if a look-ahead test or
  the hidden-power gate fails; (2) `failed` if the reproduction gate fails at either network and its
  cause cannot be fixed before any score is read; (3) `supported` if both contrasts read "gain";
  (4) `partly supported` if exactly one reads "gain"; (5) `small gain` if neither reads "gain" and
  at least one reads "small gain"; (6) `refuted` if both read "ruled out" or "harm"; (7)
  `inconclusive` otherwise. Port rule: a weekly stage-3 job is recommended for a network only if
  its contrast reads "gain", the sign of the same contrast on the sealed block is negative, and the
  seam check below does not flag. The sealed block (grid supply point folds 2026-07 to 2026-11 and
  the Primary refit 2026-08) is scored once, after the development verdict is committed, and can
  veto a port but cannot create one. Replication of experiments 87, 510, and 511: "replicates" if
  W1 (for experiment 87's supply points) or W2 (for experiments 510 and 511's Primaries) reads
  "gain" and its interval contains -0.13; "smaller" if its upper bound is above -0.13 and below 0;
  "does not replicate" if its interval contains 0. Stop and ask the manager at 6.0
  GPU-process-hours.
benchmark: >-
  The monthly control at both networks, read from stored forecasts and never refitted: experiment
  760's arm R (the lag-enabled grid supply point mixture-density neural network, stage 3 fitted at
  00:00 UTC on the first day of each fold's month, 25 folds, seeds 0 to 9), and Primary NN v1
  (experiment 677's step-5 network with the two CAMS columns at zero, experiment 754's arm C at
  refits 2025-11, 2026-02, 2026-04, 2026-06, and 2026-08, and experiment 759's arm P0 at refits
  2024-11, 2024-12, 2025-01, and 2025-03). Also the month-by-half-hour climatology that experiment
  760 refitted at every fold, as a reference row.
row_set_id: gsp_extended_folds_2024_11_to_2026_11_daily_12utc+primary_p0_eight_refits_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW; each Primary's own
  capacity as experiment 754 defines it), as 2 times the mean pinball loss over NGED's 13 delivery
  quantile levels, at lead days 0 to 1, 1 to 3, 3 to 7, 7 to 14, and 0 to 5. Also the normalised
  MAE of the median, the mean error of the median in MW per fold, the median minus the mixture
  mean, q01, q05, q95, and q99 coverage and pinball loss, the threshold-weighted CRPS above each
  series' 90th percentile, cold winter nights, the weekly seam excess defined in the plan, the
  window-edge excess of the median at 09:30, 12:30, and 15:30 UTC, and the mean absolute second
  difference of the median.
date: 2026-12-05
---

**Experiment 766 asks whether the forecast improves when the last training stage of the two
production demand neural networks is refitted every week instead of every month.** The two networks
are arm R, the grid supply point (GSP) neural network at Bicker Fen 132kV (series 28) and Walpole
132kV (series 27), and Primary NN v1, the Primary substation demand neural network. Both train in
three stages, and production refits all three stages once a month. The error of arm R's median at
series 28 keeps its sign for a few weeks and loses it from one month to the next ([experiment
748](../00748-gsp-series-28-median-bias-diagnosis-and-recentring/result.md), series-28 median
bias), so a network refreshed every week may follow those level offsets better. This experiment
refits only stage 3, from the stored stage-2 networks, so the weekly arm and the monthly control
share every earlier weight and the contrast isolates the refit cadence.

**This page is the plan.** No network has been fitted and no number on this page is a result. The
plan follows idea 1 of the missing-tricks review of 2026-12-05 and the manager's brief for this
test.

## The arms

**Every arm keeps the architecture, the inputs, the recency half-life, the held-out weeks, and the
stored stage-1 and stage-2 networks of the monthly control, and changes only when stage 3 is
fitted.**

- **M (monthly control, stored):** stage 3 fitted once, at 00:00 UTC on the first day of the
  fold's month (day 0), forecasting every origin of the month. The forecasts are read from the
  stored files of experiments 760, 754, and 759; nothing is refitted.
- **W (weekly):** stage 3 fitted at days 0, 7, 14, 21, and 28 of the month (days 0, 7, 14, and 21
  in a 28-day February). Each fit starts from the fold's stored stage-2 network of the same seed,
  not from the previous week's fit, and forecasts the origins from its own cut-off up to the next
  cut-off (the last fit forecasts to the month's end). The day-0 fit is the control's own stored
  network, so W and M are identical on the first 7 origins of each month by construction.
- **P (placebo):** as W, but every weekly fit reads exactly the rows that the day-0 fit reads (the
  month-start cut-off) and uses a different training seed for each week (seed plus 1,000 times the
  week index). P therefore swaps to a different network every week, as W does, without any newer
  row. P minus M measures what a weekly change of network does on its own; W minus P measures the
  value of the newer rows.

**At the GSPs, a weekly cut-off c applies arm R's stage-3 rules unchanged.** The training rows are
the ECMWF ensemble (ENS) rows with valid times in the 730 days before c, origins at or before c,
and valid times at least 3.5 hours before c. Experiment 574's three-day embargo then drops every
target in the newest 3 days. The recency weight has a 90-day half-life measured from c. The early
stopping rows are the fixed held-out weeks of experiment 422's 84-day cycle (the last 7 origin days
of each cycle, with 15 purged days before and 9 after), at most 200,000 rows, unweighted. The
held-out weeks are fixed calendar weeks, so a weekly cut-off adds a newer held-out week only when
one falls inside its new days, and some newer rows fall inside a purge band and are not used. The
plan reports, per cut-off, how many training rows are newer than the month start.

**At the Primaries, a weekly cut-off applies Primary NN v1's stage-3 rules unchanged.** The rules
are the same row selection and the 90-day half-life, with experiment 599's embargo of 7 days and
half weight on the next 7 days. A weekly fit at day 7 therefore trains on targets up to day 0, and
each later cut-off adds 7 more days of targets.

## Folds and seeds

**The counted contrasts read the development folds; a sealed block is scored once afterwards.**

- **GSPs:** experiment 760's 25 folds, 2024-11 to 2026-11, seeds 0 to 9 for arm W. The 20 folds
  2024-11 to 2026-06 are the development folds; the 5 folds 2026-07 to 2026-11 are sealed. Arm P
  runs on the development folds only, seeds 0 to 9.
- **Primaries:** the 8 development refits for which stored stage-2 networks exist (2024-11,
  2024-12, 2025-01, and 2025-03 from experiment 759; 2025-11, 2026-02, 2026-04, and 2026-06 from
  experiment 754), seeds 0 to 4 for arm W. The sealed refit is 2026-08 (experiment 754, seeds 0 to
  4). Arm P runs at the 8 development refits with seeds 0 to 4 only if the measured compute allows
  (below).

**Seeds are cut before months, because month-to-month noise limits these contrasts and seed noise
does not.** Experiment 750 found that 10 seeds remove about 0.3% of arm R's score, while the
month-block variance dominates every GSP interval. The Primary arm W uses 5 seeds rather than 10 so
that all 8 refits fit in the compute budget; the jackknife takes the paired difference, so the seed
term shrinks with pairing.

## Compute

**The plan's estimate is about 3.5 GPU-process-hours for the counted arms and the GSP placebo, and
about 4.6 with the Primary placebo; the stop line is 6.0.** The per-fit times are measured from
stored logs.

- A GSP stage-3 fit takes a median of 1.45 seconds and a mean of 1.8 seconds, forecast included
  (260 logs of experiment 760), and a fold's fit process spends about 47 seconds building the
  month's rows. Arm W adds 98 weekly cut-offs times 10 seeds, about 980 fits, plus a 13-level
  read-out per fold: about 1.1 hours. Arm P adds about 780 fits: about 0.9 hours.
- A Primary stage-3 fit takes a median of 13.7 seconds (90 logs of experiment 754). Arm W adds 35
  cut-offs times 5 seeds, about 175 fits, plus about 3 minutes per refit to build the rows and
  forecast: about 1.2 hours. Arm P adds about 155 fits: about 1.0 hour.
- Gates and the smoke test: about 0.3 hours.

**One GSP fold and one Primary refit are timed first, and the estimate is re-derived from those
times before the long run.** If the re-derived total exceeds 4.5 hours, the pre-registered order of
cuts is: drop the Primary placebo; then run the GSP placebo on seeds 0 to 4 only. The months of arm
W are never cut. Every job runs as one GPU process under `systemd-run --user --scope -p
MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue`, `taskset -c 24-31`, one BLAS thread, and
`.venv/bin/python`, inside a 12 GB GPU memory cap.

**The production compute a weekly refit adds is reported from the measured times.** One weekly
stage-3 job at the GSPs is one month build plus one fit per served seed; at the Primaries it is the
same with the Primary times. The write-up states GPU-hours per week for each network and the ratio
to the monthly refit of stage 3 alone and of all three stages.

## Noise floor and stop rule

**The noise floor is experiment 750's 10-seed against 10-seed half-width of 0.12 points at series
28,
and the paired design should sit below it.** That half-width is for two independent sets of 10
seeds; W and M share stages 1 and 2 and the seed at every fit, so the seed term of W1 is smaller. A
W1 interval half-width above 0.12 points is a warning that the pairing did not work, and the
write-up says so. Arm P gives a second, empirical noise readout: the interval of P minus M shows
how far a weekly change of network moves the score with no newer rows.

**The run stops without a verdict if a gate fails, and stops to ask the manager at 6.0
GPU-process-hours.** No score of a test month is read before every fit of the counted arms has
finished, so there is no interim futility look.

## Look-ahead assertions

**Every weekly fit and every forecast uses only weather, readings, and targets known at its own
cut-off or origin.** Each assertion below is a test in the code, and a failure voids the scores
(verdict `invalid`).

- **L1, training rows.** Every training and early-stopping row of a fit at cut-off c has its
  origin at or before c and its valid time at least 3.5 hours before c; after the embargo, every
  target is at least 3 days (GSPs) or 7 days (Primaries) before c. The fit log's `latest_valid`,
  `latest_origin`, `rows_past_valid_cut`, and `rows_past_origin_cut` are checked for every fit.
- **L2, which network forecasts which origin.** Every scored origin o is forecast by the fit whose
  cut-off is the latest at or before o, and never by a later fit. A test checks the file of every
  scored row against its origin.
- **L3, weather.** Every row reads the ENS run issued at 00:00 UTC on its origin day, 9 hours
  before the network's 09:00 UTC origin, exactly as the monthly control does
  (`e00760_common.summary_origin_problems` and `weather_leaks` on every summary file read). No row
  reads a later ENS run, ERA5, or CAMS beyond what the control reads.
- **L4, hidden power.** Fold 2024-11, seed 0, cut-off day 14: the fit is repeated with every
  cleaned reading from the cut-off on set to missing, and its forecast of the origins 14 to 20 must
  equal the real fit's within 1e-5 (1e-3 with a determinism control), as experiment 760's
  hidden-power gate does at the month start. The same gate runs at one Primary refit.
- **L5, reproduction.** At 2 GSP folds and 2 seeds, the day-0 fit is repeated under the weekly
  row build, and its row report (row count, held-out row count, latest valid time, latest origin)
  must equal the stored fit log exactly and its forecast must match the stored forecast within
  1e-3. The same check runs at one Primary refit. A failure stops the run.

## Weather inputs: which interpolation this experiment uses

**At the GSPs, stage 3 reads the same ENS summaries as the stored stages 1 and 2, and the smoke test
found those summaries interpolated to half-hours.** In the smoke month (2025-03) 44.6% of
consecutive half-hours had an unchanged mean shortwave radiation, almost all of them pairs of
night-time zeros. Excluding pairs in which both values are zero, the unchanged share was 14.1% for
shortwave radiation, all of it at night at values under 0.2 W/m², 0.2% for precipitation, and 0% for
temperature. No ENS column is held flat across the ensemble's 3-hour or 6-hour steps, so the
standing smooth-ENS rule is met. Experiment 760's figure of 64% unchanged shortwave rows counts
night-time zeros too, and is not evidence of step-holding. The plan first assumed step-held inputs;
the smoke review corrected it.

**At the Primaries, Primary NN v1 reads ENS summaries built through production's half-hourly
interpolation (`_upsample_nwp_to_half_hourly`), and stage 3 reads the same summaries.** In the smoke
refit (2026-04) the unchanged share of shortwave radiation was 36.6% with night-time zero pairs and
2.9% without them. The implementer has not yet confirmed that the interpolation is applied per
ensemble member before the mean and the spread are taken, and the write-up states the answer.

## Readouts reported but not counted

- W minus M at series 27, at the eight MVA-only Primaries, and at D15 and D18.
- Every lead band (days 0 to 1, 1 to 3, 3 to 7, and 7 to 14) and the origins of days 7 to 31 only.
- P minus M and W minus P at series 28 and at the six.
- The monthly mean error of the median at series 28, per fold, for W and M, and the range across
  the 20 development folds.
- The tails: q01, q05, q95, and q99 coverage and pinball loss, and the threshold-weighted CRPS
  above each series' 90th percentile; cold winter nights (December to February, 18:00 to 06:00
  London time).
- The normalised MAE of the median and the median minus the mixture mean, per series.
- The training and validation losses against epoch for one fold and one seed per arm, and the
  epoch of each stored network.

**Strata are defined by the forecast or by an input, never by the outcome.** The strata are the
lead band, the week of the month the origin falls in, the season of the origin, the decile of arm
R's own forecast solar share, and the share of a fit's training rows that are newer than the month
start.

## Forecast believability and the weekly seam

**A weekly refit adds a seam: two consecutive daily forecasts of the same valid time can come from
different networks.** The seam excess is the mean absolute difference of the median between the
forecasts from origins o and o plus 1 day, over the valid times both forecasts cover at leads of
24 hours or more, on origin pairs where the network changes, minus the same mean on origin pairs
where it does not, in points of capacity. Arm M changes network only at month boundaries; arms W
and P change it every week. The write-up reports the seam excess of each arm, and the seam check
flags arm W if its weekly seam excess exceeds arm M's month-boundary seam excess by more than half.
A flag blocks the port recommendation, not the verdict.

**The write-up shows many example forecasts.** At series 28 and series 27, and at two named
Primaries, it plots a day-ahead forecast and a full 14-day forecast in a winter month and a summer
month, with the median and the 50% and 90% bands of arms W and M against the readings, and one
plot of consecutive daily forecasts across a weekly seam. Substations can be named; no metered
generator's series is shown.

## Standing practices this plan follows

- Weekly refits, because the question is the cadence itself.
- Cleaned data everywhere, as the stored controls used; the D15 and D18 cut at 2025-03-01.
- Every fitted network and its loss history saved in the data folder.
- Stored predictions reused for every control: no control is refitted.
- Example forecasts, loss plots, tails, a per-phase time log, and review markers before each
  phase.
- Writes go only to this experiment's data folder; the stored states of experiments 754, 759, and
  760 are read only.

## Files

- Code: `ml-experiments/00766-weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries/`
  (`e00766_*.py`). It imports experiment 760's folder (GSPs) and experiments 754 and 759's folders
  (Primaries).
- Data: `data/ml-experiments/00766-weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries/`
  (`gsp/arm_W`, `gsp/arm_P`, `primary/arm_W`, `primary/arm_P`, `scores/`, `logs/`, `reviews/`).

## Development verdict (committed before any sealed score was read)

- **Verdict: inconclusive.** The weekly refit at series 28 improved the days 0 to 5 CRPS by 0.058
  points (97.5% interval -0.165 to +0.049, 20 development folds, 10 seeds). The interval holds zero
  and holds the 0.05-point porting threshold, so the reading is "unresolved".
- **At the six signed-MW Primaries the weekly refit scored 0.017 points worse** (97.5% interval
  -0.014 to +0.048, 8 refits, 5 seeds), so a gain of 0.03 points or more is ruled out.
- **No seam flag fired**, and all four gates and the look-ahead scans passed.
- **The gains of experiments 87, 510, and 511 do not replicate** at either network.
- `scores/dev/verdict.json` has SHA-256 `560b30ab47727583fbd6fc57340f5966002266598c1a4b96dd9d35f107b9af25`.

