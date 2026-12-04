---
id: "00754"
slug: primary-demand-seed-spread-training-settings
title: >-
  Does a cosine learning-rate decay or a lower constant learning rate in pre-training make retrained
  copies of Primary substation neural net v1 agree more closely, and forecast demand better?
theme: retraining-and-training-history
also_relevant_to:
  - production-reference-and-best-guess
status: planned
kind: other
protocol: demand-v2
date: 2026-12-04
size: >-
  Anything else. (1) Stores private per-seed quantile tables, network state files of all three
  training stages, and per-epoch loss histories in the data folder only, about 4 GB. (2) More than
  one design would test the hypothesis: the settings could act in pre-training, in the second stage,
  or in the fine-tune, and the brief's constant rate of 5e-4 is already the pre-training rate, so
  the plan fixes one translation of each setting and names the others. (3) Patches the training
  loop of experiment 574 inside the step-5 chain of experiments 677 and 704, whose callers cannot be
  named without searching. (4) Touches no serving path and no degradation rule. (5) Changes no
  contract. Reviews, all Opus (maintainer rule of 2026-12-04): a plan review, a code review, a
  second code review of the fixed code if the first finds many problems, a smoke test, a results
  review that re-derives the headline numbers, a review of the write-up against the printed report,
  an audit if a trigger fires, and a prose review. Sonnet writes the code and the write-up.
hypothesis: >-
  Most of the seed-to-seed spread of Primary substation neural net v1 (experiment 677's step-5
  network with the two CAMS columns set to zero, as experiment 704's arm B and production PR 1707
  serve it) comes from its first training stage, which pre-trains every layer on ERA5 and CAMS rows
  at a constant learning rate of 5e-4 and keeps the epoch with the lowest validation loss. Replacing
  that constant rate, in pre-training only, by a cosine decay to 1% of the rate over the same 60
  epochs (arm CD, keeping the last epoch), or by a constant rate a quarter as large (arm LQ, 1.25e-4,
  keeping the best epoch), shrinks the standard deviation across seeds of single-seed CRPS within a
  monthly refit, without making the forecast worse, and improves CRPS.
prediction: >-
  Written before any fit. The control's within-refit seed standard deviation of single-seed CRPS is
  about 0.08 points of capacity at the six signed-MW Primaries (0.04 to 0.13) and 0.07 at the eight
  MVA-only Primaries (0.04 to 0.12). Ratios R of each arm's within-refit seed standard deviation to
  the control's, at each group: CD about 0.7 (0.45 to 1.0); LQ about 1.0 (0.7 to 1.4). Changes in
  mean single-seed CRPS, d: CD about -0.02 (-0.06 to +0.02); LQ about +0.05 (0.00 to +0.12),
  because a quarter rate leaves pre-training further from convergence within the same 60 epochs.
  Changes in the 20-seed served CRPS, D20: CD about -0.01 (-0.04 to +0.02); LQ about +0.04 (0.00 to
  +0.10). The last-epoch stage-1 validation loss of CD is below the control's best-epoch loss by
  0.002 to 0.010 nats; LQ's best-epoch loss is above the control's by 0.01 to 0.03 nats. The
  descriptive arm PF (pre-training fixed at the control's seed 0, later stages seeded) has R about
  0.4 (0.2 to 0.7), so most of the spread sits in pre-training. The window-edge step statistic of
  the served median moves by less than 0.05 points of capacity in every arm. The held-out 2026-08
  refit gives R and d of the same sign as the held-in refits for CD. Power, stated before the run: with
  20 seeds at 4 refits (76 degrees of freedom per arm), the 98.75% interval of R excludes 1 only when
  the observed R is below about 0.75 (0.69 if the seed scores are heavy-tailed), and the 98.75%
  half-width of d is about 0.05 points of capacity per group. Predicted verdict: `partly supported`
  through arm CD (spread shrinks at one group or both and the forecast is not worse), with
  `inconclusive` about as likely.
decision_rule: >-
  Headline rows: the half-hours with valid time before 2026-07-01 forecast by the monthly refits of
  2025-11-01, 2026-02-01, 2026-04-01, and 2026-06-01 (daily 12:00 UTC contract origins of the refit's
  own month, 672 half-hours of lead), read separately for the six signed-MW Primaries and the eight
  MVA-only Primaries; D15 and D18 are reported only. Seeds 0 to 19 for every arm at every held-in
  refit. A seed's single-seed CRPS at a refit is its mean 11-level quantile score over that refit's
  headline rows of the group. R_a,g is the square root of the mean over the 4 refits of the
  across-seed variance (ddof 1) of single-seed CRPS, arm a over the control, at group g. d_a,g is the
  change in mean single-seed CRPS (all headline rows of the group, pooled by rows). D20_a,g is the
  change in the CRPS of the 20-seed served forecast (the mean of seeds 0 to 19's quantiles, level by
  level, sorted within the row). Intervals: 20,000 resamples, each drawing 7-day blocks of origin
  days with replacement within each refit's month and 20 seed indices with replacement at each
  refit, with the same blocks and seed indices for every arm, because seed k gives every arm the
  same initial weights, lag-dropout masks, and first batch order. D20 pairs each block resample
  with one of 1,000 pre-drawn sets of 20 seed indices per refit, the same set in every arm.
  Intervals are bias-corrected and accelerated (BCa; acceleration from a jackknife over the 80
  refit-and-seed cells), on the log scale for R, two-sided at 98.75% (Bonferroni over 2 arms times
  2 groups). An arm shrinks the spread at a group when the upper end of R's interval is below 1. An
  arm is not worse at a group when the upper ends of the intervals of both d and D20 are below +0.05
  points of capacity (M). An arm improves CRPS at a group when the upper ends of both d and D20 are
  below 0 and the refit-level d is negative in at least 3 of the 4 refits. The smallest gain
  worth porting is any gain whose interval excludes zero, because the change is one learning-rate
  setting in the research training loop and adds no model, input, or pipeline step to production.
  M is 1.7% of the control's CRPS at the six and 1.3% at the eight, and about half the control's
  estimated within-refit seed standard deviation, so a loss inside M is smaller than the change a
  single monthly retraining already makes. Verdict, the first rule that applies: (a) `supported` if
  one candidate arm shrinks the spread at both groups, is not worse at both groups, and improves
  CRPS at one group or both; (b) `partly supported` if one candidate arm is not worse at both groups
  and either shrinks the spread or improves CRPS at one group or more, or if one candidate arm
  shrinks the spread at both groups without being shown not worse; (c) `refuted` if, for each
  candidate arm, the spread is shown to grow at a group (the lower end of R above 1) or the
  forecast is shown worse at a group (the lower end of d or of D20 above 0); (d) `not supported` if,
  for both candidate arms at both groups, R's interval lies within 0.8 to 1.25 and the intervals of d
  and D20 lie within -M to +M; (e) `inconclusive` otherwise. The 2026-08 refit (valid times
  2026-08-01 to 2026-09-14) is a held-out readout at 95%, labelled as such, and decides nothing. The
  pooled readings over the 14 Primaries, the 3-seed and 5-seed served CRPS, arm PF, the
  Pitman-Morgan test, the step statistic, the tails, and the winter and cold-night rows are
  descriptive and decide nothing.
benchmark: >-
  Arm C (control): Primary substation neural net v1 as trained by experiment 704's arm B (`drop`)
  chain, constant pre-training rate 5e-4, best epoch of at most 60, seeds 0 to 19. Seeds 0 to 2 at
  the four held-in refits are experiment 704's stored forecasts, if the replay gate passes; every
  other control seed is fitted here with the same code. Climatology and the manual heuristic of
  experiment 704's scorer, repeated once per seed, as reference rows.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  Within-refit seed standard deviation of single-seed CRPS, mean single-seed CRPS, CRPS of the
  3-seed, 5-seed, and 20-seed served forecasts, normalised MAE of the median, q01, q05, q95, and q99
  coverage and pinball loss, the root-mean-square seed standard deviation of q50, and the
  window-edge step statistic at q50, all in points of effective capacity, per group, at leads of
  0.5 hours to 14 days.
---

**This page is the plan of experiment 754, written before any fit.** The question is whether two
learning-rate settings, which made the solar network's retrained copies agree more closely in
[experiment 746](../00746-solar-seed-spread-training-settings/result.md), do the same for the demand
network
that production serves for the 16 Primary substations, Primary substation neural net v1. A seed is
the number that sets a network's initial weights, its dropout masks, and the order of its training
batches. Two copies of the network trained with different seeds on the same data forecast
differently by chance, and the size of that difference is the seed spread. The experiment retrains
the network 20 times per setting at each of four monthly refits, measures the spread and the
accuracy of each setting with intervals, and checks the result at a fifth refit whose forecasts lie
in the held-out period after 2026-07-01.

**The two settings come from experiment 746, where they were chosen after the scores were seen.**
On the solar network, an 8-epoch cosine decay of the learning rate (arm S8) and a constant rate of
5e-4 (arm LR5, against 2e-3 in the solar recipe) cut the seed standard deviation of CRPS by 68% and
57% and lowered the 20-seed served CRPS by about 0.02 points of capacity. Experiment 746's own
verdict rested on other arms, so S8 and LR5 need a pre-registered test, and the brief asks for that
test on the demand network. The continuous ranked probability score (CRPS) is the error of a
probabilistic forecast, in points of capacity, where a point is 1% of a Primary's effective
capacity.

## Design

### Where each setting acts

**Both settings act in the first training stage only, because the seed spread of the demand network
is expected to sit there.** Primary substation neural net v1 trains in three stages, all with AdamW
(weight decay 1e-3), batches of 8,192 rows, 20% of the rows per epoch, gradient clipping at 1.0, at
most 60 epochs, and early stopping with patience 8 on held-out weeks:

- **Stage 1, pre-training:** every layer, on ERA5 and CAMS rows (7.7 million rows at the 2026-04
  refit), at a constant rate of 5e-4 (`e00510_common.PRETRAIN_LR`), keeping the epoch with the
  lowest validation loss. In 11 of the 15 stored pre-trainings of experiment 704's arm B the run
  reached the 60-epoch cap, so the validation loss was still falling when pre-training stopped.
- **Stage 2:** the weather and date-time encoders frozen, a fresh mixer whose initial weights come
  from a fixed seed (12345) for every seed, at 5e-4 for the mixer and 2e-4 for the lag encoder and
  the output offset. Stage 2 stops after 16 to 24 epochs.
- **Stage 3, the fine-tune:** from the stage-2 weights, at 2e-4, with the 90-day recency weights and
  the injected load shifts of experiment 581. [Experiment
  731](../00731-step-5-recency-and-injection-ablations-monthly-refits/result.md) found that early
  stopping keeps epoch 1 in 72% of the fine-tunes, so a learning-rate schedule there would barely
  act.

**The brief's constant rate of 5e-4 is already the stage-1 rate, so the plan tests the ratio that
experiment 746 tested.** In experiment 746, arm LR5 lowered the solar network's constant rate by a
factor of 4 (2e-3 to 5e-4) and kept the solar recipe's epoch budget. Arm LQ does the same here:
stage 1 runs at a constant 1.25e-4, at most 60 epochs, best epoch kept. The control is therefore
the literal LR5 setting in stage 1. Arm LQ is likely to end further from convergence than the
control, because the control already reaches the cap, and the prediction says so. The literal
reading, 5e-4 in stages 2 and 3 as well, would act where the seed spread is not expected to sit,
and is not run (an open question for the manager in the plan PR).

**Arm CD decays the stage-1 rate over the epochs that the control actually uses.** Experiment 746's
S8 decayed the rate over 8 epochs because the solar network's stopping loss flattened there. The
demand network's stage-1 validation loss is still falling at the 60-epoch cap, so arm CD decays the
rate per optimiser step from 5e-4 to 5e-6 (1% of the peak, as 2e-5 was of 2e-3 in experiment 746)
over exactly 60 epochs ([Loshchilov and Hutter (2017)](https://doi.org/10.48550/arXiv.1608.03983),
without restarts), with no early stopping, and keeps the last epoch. A literal 8 epochs of 20% of
the rows would stop pre-training after 1.6 passes over the data.

| Arm | Role | Stage 1 rate | Stage 1 weights kept | Stages 2 and 3 | Seeds per held-in refit | Seeds at 2026-08 |
|---|---|---|---|---|---|---|
| C | control | 5e-4, constant | best of at most 60 epochs, patience 8 | unchanged | 0 to 19 | 0 to 9 |
| CD | candidate | cosine per step, 5e-4 to 5e-6 over 60 epochs | last (epoch 60) | unchanged | 0 to 19 | 0 to 9 |
| LQ | candidate | 1.25e-4, constant | best of at most 60 epochs, patience 8 | unchanged | 0 to 19 | 0 to 9 |
| PF | descriptive | none: every seed starts from arm C's seed-0 stage-1 weights | as arm C's seed 0 | unchanged, seeded | 0 to 9 at 2025-11 and 2026-04 | none |

**Arm PF tests the premise that the spread sits in pre-training.** Arm PF copies arm C's seed-0
stage-1 weights under every seed's name and runs stages 2 and 3 with seeds 0 to 9, so its seed
standard deviation is the spread that stages 2 and 3 add alone. The squared ratio of PF's standard
deviation to arm C's is the share of the seed variance that the later stages carry.

### Refits, and what the 2026-08 refit adds

**The four held-in refits are those at which experiment 704 stored the production recipe's
forecasts.** Experiment 704 refitted arm B (`drop`) at 2025-11, 2026-02, 2026-04, and 2026-06, one
refit per season, so those four refits give the control three stored seeds each and every contrast
a stored reference. Each refit's cut-off is 00:00 UTC on the month's first day, and it forecasts the
daily 12:00 UTC origins of its own month. Valid times on or after 2026-07-01 are dropped from the
held-in rows, which shortens the leads of the last 14 origins of the 2026-06 refit.

**The 2026-08 refit, which the maintainer asked for, is a held-out readout.** Every valid time it
forecasts (2026-08-01 to 2026-09-14) lies after 2026-07-01, which the project keeps for a
finalist, so its numbers carry the label "held-out" and inform no choice in this experiment. The
refit adds three readings. It repeats the contrasts at a refit month that neither experiment 746
nor this plan used to choose a setting. Its training window is two months longer than the 2026-06
refit's, so it is the closest of the five to the refit production retrains. It tests whether a
held-in result keeps its sign, which experiment 746's audit asked for before any adoption. With 10
seeds at one refit, its 95% interval of R excludes 1 only when the observed R is below about 0.52,
so the 2026-08 readout can confirm the direction of a large effect and no more.

### Seeds and power

**The seed noise of the earlier step-5 experiments sets 20 seeds per arm.** Every earlier step-5
experiment ran 3 seeds:

- **Experiment 704, arm B (the production recipe):** the within-refit seed standard deviation of
  pooled CRPS over the 16 Primaries was 0.049, 0.055, 0.050, and 0.026 points of capacity at the
  four refits (root mean square 0.046). Pooled over the four refits, single-seed CRPS had a seed
  standard deviation of 0.058 at the six signed-MW Primaries and 0.040 at the eight MVA-only
  Primaries. Experiment 704's CAMS-reading control had 0.24 at 2025-11, from one seed that scored
  0.47 points worse than the other two, so a seed score can be an outlier.
- **Experiment 731, arm R0 (the CAMS-reading recipe, stages 1 and 2 frozen at experiment 677's
  stored weights per seed):** the within-month seed standard deviation over 12 refits had a root
  mean square of 0.10 points of capacity, from 0.035 to 0.24.
- **Experiment 735, part 2:** re-running stage 1 with the same seed reproduced the stored control
  to 4e-7 points of CRPS, and the per-fit contrasts between re-pre-trained arms had a within-month
  standard deviation of 0.09 to 0.15 points on the school-window rows.

**R is read within refits, which gives 76 degrees of freedom per arm instead of 19.** Each monthly
refit is one independent draw of the training randomness, as in production, so the variance across
seeds at each refit, averaged over the four refits, is the spread a monthly retraining shows. With
n seeds per arm at 4 refits, the standard error of log R is about the square root of 1/(2·4(n-1))
for each arm, times the square root of 2 for the ratio of two independent arms. Experiment 746 found
the per-seed scores of two arms uncorrelated (-0.26), so the plan assumes no gain from pairing. A
heavy-tailed seed score, like experiment 704's 2025-11 outlier, raises the standard error by about
30%.

| Seeds per arm per refit | Degrees of freedom per arm | SE of log R | Largest observed R whose 98.75% interval excludes 1 | The same with heavy tails |
|---|---|---|---|---|
| 10 | 36 | 0.167 | 0.66 | 0.58 |
| 20 | 76 | 0.115 | 0.75 | 0.69 |
| 30 | 116 | 0.093 | 0.79 | 0.74 |

**Twenty seeds is where more seeds stop paying.** Moving from 20 to 30 seeds raises the resolvable R
from 0.75 to 0.79 at 50% more fits, while experiment 746 saw R of 0.32 and 0.43 for the two
settings on the solar network. Twenty seeds also give the 20-seed served forecast the brief asks for.

**The change in CRPS is resolved to about 0.05 points of capacity per group.** With a within-refit
seed standard deviation of 0.06 to 0.12 per group, the seed part of the standard error of d at 20
seeds and 4 refits is 0.013 to 0.019 points. Adding about 0.015 for the day-to-day variation of the
paired contrast gives a 98.75% half-width of about 0.05 per group, and about 0.03 for the 14
Primaries pooled (descriptive). A gain of experiment 746's size (0.02 to 0.05 points) may therefore
be seen in direction and not resolved.

### What the test can and cannot resolve

- **It can resolve** a spread ratio below about 0.75 at either group, a not-worse margin of 0.05
  points of capacity when the arm's true change is near zero or negative, and the share of the
  spread that stages 2 and 3 carry (arm PF), to within a factor of about 1.5.
- **It cannot resolve** a spread ratio between about 0.75 and 1, a CRPS change smaller than about
  0.05 points per group, or whether an effect differs between refit months, because four refits
  give no interval over months (the rule's sign condition over refits stands in for one).
- **It cannot say** whether a longer pre-training budget would help, because every arm keeps the
  60-epoch cap. A control that reaches the cap is under-trained in stage 1 by its own validation
  loss, and that is a separate question for a later experiment.
- **It tests one network.** The candidate group is Primary substation neural net v1 with the CAMS
  columns at zero, and the Candidate of experiment 667 and the grid supply point networks are not
  covered.

### The control and the stored predictions it reuses

**Experiment 704's stored arm-B forecasts are on disk, and they are the production recipe.** Under
`data/ml-experiments/00704-cams-free-inference-for-the-primaries-step-5-network/arms/drop/`:

- `arms/k1_5w_sp1/work/fits/P5/<refit>_d0_s<seed>.parquet` for refits 2025-11, 2026-02, 2026-04,
  2026-06, and 2026-10, seeds 0, 1, and 2 (15 files, about 12.4 MB each, written 2026-11-18). The
  held-in files hold 325,440, 303,744, 325,440, and 325,440 rows (16 Primaries, native 09:00 UTC
  origins, the 11 quantiles q01 to q99); the 2026-06 file runs to valid times of 2026-07-14.
  Experiment 704 scored 447,109 rows per seed at the six signed-MW Primaries and 596,143 at the eight
  MVA-only Primaries over the four held-in refits: single-seed CRPS 2.903 and 3.841, 3-seed served
  CRPS 2.854 and 3.769, against climatology 4.142 and 5.391 and the manual heuristic 3.652 and
  4.617.
- `chains/5/<refit>/work/pretrained_P2/` and `step2/P5/` hold the stage-1 and stage-2 weights per
  seed, `chains/5/<refit>/work/stats/B1/` the standardiser, `arms/k1_5w_sp1/work/models/P5/` the
  fine-tuned weights, and `logs/` the epoch counts. No per-epoch loss history was stored.
- The arm's input tables are
  `data/ml-experiments/00704-cams-free-inference-for-the-primaries-step-5-network/inputs/trailing437_drop/`
  (16 files), read only through `e00704_arm.py`.

**The bundle that production serves comes from the same chain.** Experiment 705's exporter takes
seeds 0, 1, and 2 of arm `drop` (`SEEDS_ALL`), and experiments 727 and 741 re-exported the 2026-10
refit as Primary substation neural net v1, so production serves the mean of 3 seeds. The page
therefore reports the 3-seed served CRPS beside the 20-seed served CRPS.

**The control needs new fits, because 3 seeds cannot measure a seed spread.** Arm C fits seeds 3 to
19 at the four held-in refits and seeds 0 to 9 at 2026-08 through this experiment's runner. A replay
gate first refits arm C's seeds 0 to 2 at 2026-04 and compares them with the stored files. The gate
passes when no quantile differs by more than 5e-4 of capacity (the tolerance experiment 704
recommends after finding GPU pre-training not bit-deterministic) and the pooled CRPS of each seed
differs by under 1e-4 points. If the gate passes, the stored seeds 0 to 2 enter arm C at the four
held-in refits. If the gate fails, arm C refits seeds 0 to 2 at all four held-in refits as well
(about 0.4 more GPU-process-hours), and the stored files become a reference row.

### Reporting for every arm

- **Spread:** the within-refit seed standard deviation of single-seed CRPS per group and refit, and
  the standard deviation of experiment 746's form (each seed's CRPS pooled over the four refits);
  the root-mean-square seed standard deviation of q50 per group.
- **Accuracy:** the mean single-seed CRPS; the expected CRPS of 3-seed and 5-seed served forecasts
  (the mean over 200 random subsets of seeds 0 to 19, with the 3-seed set of seeds 0 to 2 beside
  it); the 20-seed served CRPS with its interval; CRPS against the number of seeds averaged (1, 3,
  5, 10, and 20).
- **The error of the median:** the normalised MAE of the median, single-seed mean and standard
  deviation, and served, beside every CRPS contrast.
- **Tails:** coverage and pinball loss at q01, q05, q95, and q99 for the 3-seed and 20-seed served
  forecasts, per group; the avoidable-curtailment cost of the six signed-MW Primaries from experiment
  704's `curtailment_costs`, at the scaled limit of 0.9, for the 3-seed served forecast.
- **Winter and cold-night rows, separately:** the protocol's `winter` slice (valid times in local
  December to February) and `cold_nights` slice (sun more than 5 degrees below the horizon and ERA5
  temperature of 3 degrees Celsius or below), each with its half-hour count, seed standard deviation,
  single-seed CRPS, and 20-seed served CRPS.
- **Smoothness:** experiment 745's window-edge step statistic of q50, adapted to demand (below), for
  the 20-seed served median and the mean over single seeds, beside the observed power's.
- **Per Primary:** the per-Primary d and R, the worst Primary, and the two leave-one-out contrasts
  that the protocol requires.
- **Lead bands:** CRPS and d in the bands of days 0 to 1, 1 to 3, 3 to 7, 7 to 10, and 10 to 14.
- **Figures:** the R and d intervals by arm and group with the held-out readout beside them; every
  seed's CRPS by arm and refit; the 20 seeds' day-ahead medians on one winter day and one summer
  day at one Primary (the fan's width is the seed disagreement); the day-ahead served forecast
  (median, 50% and 90% bands, observed power) of every arm on a winter day and a summer day; the
  full 14-day horizon of one served forecast per arm; served CRPS against the number of seeds; arm
  PF's spread beside arm C's; and the training and validation loss per epoch of stage 1 (and of
  stages 2 and 3 for arms C and CD) for seeds 0 to 2 at the 2026-02 refit, with the kept epoch
  marked. The example Primary and day are chosen from arm C alone, by experiment 704's
  `pick_typical`, so the choice cannot favour an arm.
- **Not reported:** the four load-shift scenarios, because no arm changes the injected shifts or
  the lag inputs; the copied share of injected shifts, for the same reason.

### What each input carries at the forecast origin

**No arm changes an input, and every input with a valid time is known at the 09:00 UTC native
origin.**

- **Weather:** the ensemble means and spreads of 7 variables come from the 00 UTC ECMWF ensemble
  (ENS) run of the origin's day, issued 9 hours before the native origin and 12 hours before the
  12:00 UTC contract origin.
- **Power lags:** the day lag and the week lag of cleaned power are at least 24 hours older than the
  native origin, and the expected weather at each lag's time comes from the freshest ENS run issued
  before that time.
- **Thermal-lag and solar-gain columns:** the 12 live columns of experiment 437 read trailing
  weather from the ENS analysis proxy, the freshest run with a positive lead covering each past
  half-hour, all issued before the origin. The two CAMS columns are 0 in every row and every stage.
- **Date-time columns** are calendar arithmetic.
- **Pre-training rows** use ERA5 and CAMS, which arrive days late, and are training data only:
  `pretrain_wt` asserts that their latest valid time is at least 3.5 hours before the refit, and no
  ERA5 or CAMS value reaches a forecast.
- **The test:** a copy of experiment 731's `test_weather_lookahead` asserts, from the ENS summary
  files alone, that the run time is at most the origin minus 9 hours for every origin of the five
  refits, because experiment 677's own assertion holds by construction after 2026-06-30.

### Standing practices

- **Followed:** monthly refits; cleaned data everywhere, with the `substation_zero` half-hours
  dropped through the chain's cleaned stack and the scorer's cleaned grid, and the dropped count
  reported per refit; D15 and D18 cut before 2025-03-01 in training, lags, inference, and scoring;
  every fitted network of all three stages saved with its per-epoch loss history; stored predictions
  reused for the control; tails and the curtailment cost; example forecasts; loss plots; a per-phase
  time log; review gates in the phases script; scoring streamed one arm and one refit at a time;
  a draft pull request.
- **Departed from, with the reason:** the few-fold screen is not run, because the four held-in
  refits are already the cheapest set that has a stored control; the protocol's month-block
  bootstrap is replaced by 7-day blocks within each refit's month, because four months give no
  month-block interval, and a 14-day-block reading is printed beside it as a check; the curtailment
  limit is the scaled 0.9 only.
- **Earlier advice followed:** experiment 704's replay tolerance of 5e-4 and its advice to judge a
  change on several seeds with each Primary left out; experiment 746's advice to end a decaying
  schedule where the stopping loss flattens and not to choose a seed count from one 3-seed draw;
  experiment 731's finding that the fine-tune is in effect one epoch, which is why no arm changes it.
- **Earlier advice departed from:** experiment 746's 14-day blocks become 7-day blocks, for the
  reason above.

### Compute and storage

**The fits need about 10 GPU-process-hours, and the plan stops at 10.5.** In experiment 704's logs a
3-seed chain at one refit took about 10 minutes on one GPU: about 4.5 minutes of data building,
then about 77 seconds of stage 1, 16 seconds of stage 2, 12 seconds of stage 3, and 4 seconds of
prediction per seed.

| Phase | Fits | GPU-process-hours |
|---|---|---|
| Smoke test (every arm, 1 epoch per stage, 2 seeds, scratch folder) | 8 | 0.35 |
| Replay gate (arm C, 2026-04, seeds 0 to 2) | 3 | 0.17 |
| Held-in refits (C seeds 3 to 19, CD and LQ seeds 0 to 19, 4 refits) | 228 | 7.9 |
| Held-out refit 2026-08 (C, CD, and LQ, seeds 0 to 9) | 30 | 1.15 |
| Arm PF (2025-11 and 2026-04, seeds 0 to 9, stages 2 and 3 only) | 20 | 0.3 |
| Total | 289 | 9.9 |

- **Cut order if the stop is reached:** arm PF first, then the 2026-08 refit down to seeds 0 to 4.
  No held-in fit is cut.
- **Slots to ask the manager for:** 2 GPU processes and 4 cores (2 per process, for the feeder and
  the data build) for about 5.5 hours of wall time, then 4 cores for about 1 hour of scoring.
  Each process runs under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p
  OOMPolicy=continue`, pinned with `taskset`, with one BLAS thread. Experiment 731 measured about
  6 GB of GPU memory and a 6.8 GB peak resident memory per process for the same chain.
- **Scoring memory:** one refit of one arm at 20 seeds is 20 × 325,440 rows × 11 quantiles, about
  0.6 GB in float64. The per-row CRPS of 3 arms × 20 seeds × about 1.18 million held-in rows is about
  0.3 GB in float32, and the served-forecast draws are computed in chunks of 25 draws. The expected
  peak is about 4 GB; the scorer runs under a 12 GB cap and records its measured peak.
- **Storage:** about 12.4 MB of forecasts and 0.6 MB of state files per fit, so about 3.7 GB for 289
  fits plus 0.3 GB of score tables and histories: about 4 GB under the experiment's data folder,
  against about 150 GB free. The smoke test writes to `.claude/scratch/754-smoke/`, deleted after the
  smoke review.

### Review sequence

1. An Opus plan review of this page; the findings are triaged in the plan commit.
2. Sonnet writes the code from the specification below.
3. An Opus code review before any fit; a second Opus review of the fixed code if the first finds many
   problems; an Opus re-check limited to the diff of any reviewed script edited later.
4. The smoke test on the real device, then the replay gate, then the fits.
5. An Opus results review that re-derives R, d, and D20 of arm CD at both groups from the stored fits
   with its own code, and runs the seven audit triggers.
6. Sonnet writes the write-up; an Opus review checks the write-up against the printed report; an Opus
   audit runs if a trigger fires; an Opus prose review runs last.

### What production would change if a candidate wins

**A win changes the research training recipe and the weights of the next bundle, and no production
code.** Production computes the forecast from an exported bundle and never trains, so the change is:

- in the research chain that experiments 704 and 705 run, stage 1 of each monthly refit uses the
  winning arm's schedule (for arm CD: a per-step cosine decay from 5e-4 to 5e-6 over 60 epochs of
  20% of the rows, no early stopping, the last epoch kept; for arm LQ: a constant 1.25e-4, best epoch
  of at most 60);
- the next bundle export carries new weights for seeds 0, 1, and 2, and records the stage-1 schedule
  in its informational training provenance;
- the inputs, the architecture, stages 2 and 3, the seed count, the bundle format, and production's
  `substation_demand_forecaster` package stay as they are.

This experiment edits no production code, no dependency pin, and no bundle.

## Implementation specification

**Sonnet implements these scripts under `ml-experiments/00754-primary-demand-seed-spread-training-settings/`,
and every Python process runs with every experiment folder on `PYTHONPATH`**, by sourcing
`ml-experiments/00524*/env.sh` from the worktree root, as experiment 704's `chain677.sh` does.

- `e00754_common.py`: the arms and their stage-1 settings (rate, schedule, floor 5e-6, epochs,
  patience, kept epoch), the held-in refits, the held-out refit, the seed lists, arm PF's refits and
  seeds, the paths (the data folder must contain `00754`; nothing may be written under `00677`,
  `00704`, or `00667`), the stored-control paths of experiment 704, the gate tolerance (5e-4 of
  capacity and 1e-4 points), the level 0.9875, the held-out level 0.95, M = 0.05, 20,000 resamples,
  1,000 served draws, 7-day blocks, the GPU stop of 10.5 hours, the exit codes (failed 9, budget 8,
  gate failed 10, no gate 11), and the time-log header `phase,device,start_utc,end_utc,seconds,peak_rss_kb,status`.
- `e00754_train.py`: a copy of `e00574_fit.train` (experiment 574) with three additions: a schedule
  (`constant` or `cosine` per optimiser step, using a copy of `learning_rate_at` from
  `e00746_fit.py` with the floor as an argument), a keep rule (`best`, or `last` with early stopping
  off), and a per-epoch history (weighted mean training loss, validation negative log-likelihood,
  rate at the epoch's end, kept epoch). `install(arm=...)` replaces `e00574_fit.train` and wraps
  `e00574_fit.pretrain_wt`, `e00574_fit.step2`, and `e00574_fit.fine_tune` so that the stage tag is
  set while each runs; only stage `pre` takes the arm's schedule; every stage writes its history to
  `arms/<arm>/history/<stage>/<refit>_s<seed>.json`. `--selftest` asserts on CPU, on synthetic data,
  that the copy with `constant`, 5e-4, and `best` returns a state dictionary bit-identical to
  `e00574_fit.train`'s; that the cosine rate is 5e-4 at the first step, 5e-6 at the last, and never
  rises; that `last` returns the final epoch's weights; and that the history has one entry per epoch.
- `e00754_run.py`: sets `E00704_ARM=drop`, imports `e00704_arm` (which points the tables at
  experiment 704's `trailing437_drop` and zeroes the CAMS columns in pre-training), calls
  `e00754_train.install(arm=E00754_ARM)`, and runs `e00677_k1.py` through `runpy`, as
  `e00704_run.py` does.
- `e00754_chain.sh`: a copy of experiment 704's `chain677.sh` for arms C, CD, LQ, and PF, with the
  output root `arms/<arm>/` of this experiment's data folder, `CHAIN677` and `STATS677` both at the
  arm's own chain folder, and one time-log line per step. For arm PF it skips `pretrain`, copies arm
  C's seed-0 stage-1 file (from experiment 704's chain folder at that refit, read only) to
  `pretrained_P2/<refit>_s<k>.pt` for k = 0 to 9, and copies the B1 standardiser. Before each step
  it sums the GPU lines of the time log and exits with code 8 past the stop.
- `e00754_gate.py`: compares arm C's refitted seeds 0 to 2 at 2026-04 with experiment 704's stored
  files (keys equal, largest quantile difference over capacity, pooled CRPS per seed) and writes
  `gate.json`; exits with code 10 on failure.
- `e00754_score.py`: streams one arm and one refit at a time; builds the rows and the truth with
  `e00704_score.build_rows`, `read_native`, `row_metrics`, `baseline_q`, `site_map`, and
  `e00667_export.contract_rows` and `seed_mean`, with its own loader that keeps the 2026-08 rows
  (experiment 704's `load_arm` drops every valid time from 2026-07-01); slices with
  `cold_night_mask` and `studies.eval_protocol.slices`; computes per-seed block sums per group and
  refit, the served forecasts, R, Q, d, D20, the 3-seed and 5-seed expectations, the tails, the
  curtailment cost (`e00704_score.curtailment_costs`), and the verdict by the front matter's rule.
  The interval functions `draw_counts`, `seed_means`, `weighted_variance`, `mean_q50_variance`,
  `bca`, `leave_one_out`, and `pitman_morgan` are copied from `e00746_score.py` at commit
  `75ab6a530`, adapted to stratify blocks and seeds by refit. It writes `scores/score_report.txt`,
  `primary.csv`, `per_arm.csv`, `seed_scores.csv`, `per_primary.csv`, `slices.csv`, and
  `verdict.txt`.
- `e00754_steps.py`: `knot_expressions`, `knot_statistics`, `knot_class`, `step_of`, `full_grid`,
  and `edge_step_excess` copied from `e00746_steps.py` at commit `75ab6a530`, without the sun rule
  and the night-zero fill, with each trajectory keyed by `time_series_id` and `nwp_init_time`, and
  values in points of effective capacity.
- `e00754_checks.py`: per-refit seed standard deviations and changes; stage-1 last-epoch minus
  best-epoch validation loss per arm; arm PF's ratio; leave-one-Primary-out R and d; the 14-day-block
  reading; percentile intervals beside the BCa intervals; the correlation of seed scores between
  arms; the dropped `substation_zero` half-hours per refit; the median minus the mean forecast per
  Primary. It writes `scores/checks_report.txt`.
- `e00754_charts.py`: the figures listed under "Reporting for every arm", through `plotting.ocf_theme`
  and the `dataviz` skill, with SVGs run through `svgo`.
- `run_e00754.sh`: the phases in order, `smoke`, `gate`, `fit_heldin`, `fit_heldout`, `fit_pf`,
  `score`, `checks`, and `charts`. Each phase starts only when `review_markers/<phase>.ok` exists
  (`smoke` needs the code-review marker, `gate` the smoke-review marker, every fit phase a passing
  `gate.json`), appends its own time-log line, and stops the run on failure with the exception and
  traceback stored under `failures/`. The fit phases run two processes, one per arm, because the
  chain's checks file locks one refit of an arm at a time: process A runs arm C at the four held-in
  refits, then LQ at 2025-11 and 2026-02; process B runs CD at the four, then LQ at 2026-04 and
  2026-06.
- `e00754_tests.py`: every attribute taken from an imported module exists; the weather look-ahead
  test above; known-answer tests of R (synthetic seeds with a known ratio of standard deviations), d,
  and the stratified pairing of blocks and seeds; the step statistic on a synthetic step; a chain
  test that seeds 10 to 19 are forecast in the predict phase (see the first trap below).

**Traps the implementer must handle:**

- **`chain677.sh` removes the train phase's markers with the glob `${M}_d0_s?.empty`**, which matches
  only one-digit seeds. With seeds 10 to 19, `fit_arm` would find their `.empty` markers in the
  predict phase and skip them. The copy must use `${M}_d0_s*.empty`, and a test must prove seeds 10
  to 19 are forecast.
- **The stored control has no per-epoch history**, so the loss plots use the gate's refitted seeds 0
  to 2 for arm C.
- **Stage 1 of the stored chains stops at the 60-epoch cap in 11 of 15 fits**, so arm C's best epoch
  is usually within the last 8 epochs, and arm CD's last epoch is its only stored epoch.
- **Stage 2's fresh mixer starts from seed 12345 for every seed**, so arm PF's seeds differ only in
  batch order, dropout masks, and lag-dropout masks.
- **Experiment 704's `load_arm`, `cold_night_mask`, and `curtailment_costs` stop at 2026-07-01**, so
  the held-out rows need the scorer's own loader, and their cold-night and cost readings are empty.
  The smoke test checks that the cleaned truth covers at least 95% of the 2026-08 rows.
- **The smoke test prints no score of any arm on test rows.** It runs every arm for 1 epoch per stage
  at 2025-11 with seeds 0 and 1 into the scratch folder, then the scorer, the checks, and the charts
  on those files with the scores suppressed, checking keys, row counts, finite values, uncrossed
  quantiles, history files, and time-log lines.
- **Experiment 735 has two folders sharing one id**, with modules `e00735_*` (part 1) and
  `e00735b_*` (part 2); neither is imported here.

## Files

- `ml-experiments/00754-primary-demand-seed-spread-training-settings/`: the scripts above (planned).
- `data/ml-experiments/00754-primary-demand-seed-spread-training-settings/` (written): `arms/<arm>/`
  (chains, fits, state files, and histories per arm), `gate.json`, `scores/`, `charts/`, `logs/`,
  `review_markers/`, `failures/`, and `time_log.csv`.
- `data/ml-experiments/00704-cams-free-inference-for-the-primaries-step-5-network/arms/drop/` and
  `.../inputs/trailing437_drop/` (read only): experiment 704's stored control fits, weights, and
  input tables; see [experiment
  704](../00704-cams-free-inference-for-the-primaries-step-5-network/result.md).
- Code imported, read only: experiments 677 (`e00677_k1.py`, `gpu.sh`), 704 (`e00704_arm.py`,
  `e00704_score.py`, `e00704_figures.py`), 574 (`e00574_fit.py`), 667 (`e00667_export.py`), and the
  modules they import; copied: experiment 746's `e00746_score.py` interval functions,
  `e00746_fit.py`'s `learning_rate_at`, and `e00746_steps.py`; experiment 731's
  `test_weather_lookahead`. See [experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md) and
  [experiment 746](../00746-solar-seed-spread-training-settings/result.md).
