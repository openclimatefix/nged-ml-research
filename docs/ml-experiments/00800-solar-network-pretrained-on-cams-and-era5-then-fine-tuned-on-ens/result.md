---
id: "00800"
slug: solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens
title: >-
  Does a solar network pre-trained on 15-minute CAMS and ERA5 estimates of past weather and then
  fine-tuned on ENS forecasts have a smaller autumn bias, without a larger error, than the network
  trained on ENS and than the network trained on past weather and fed ENS, and does a trailing
  28-day bias correction add anything?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
  - retraining-and-training-history
status: finished
kind: other
date: 2026-12-13
size: >-
  Anything else, full tier. (1) Stores private Parquet tables (quantile tables per refit and seed),
  network state files, and per-epoch loss histories in the data folder only. (2) More than one
  design would test the hypothesis: the plan fixes two routes (fine-tune the stored pre-trained
  network, arm F, and train one network on both kinds of rows with a source flag, arm M, then
  fine-tune it, arm MF) and a mandatory control for the extra training stage (arm E0F). (3) Spans
  code from experiments 666, 742, 745, 791, 792, and 795. The reused code is imported without
  edits, but the fine-tune loop (load a stored state, fresh AdamW at 2e-4, patience), the
  two-source design matrix of arm M, and the source-flag column are new code, and the code review
  is told so. (4) Touches no serving path, no degradation rule, and no production package. (5)
  Changes no contract. Reviews: a fresh Opus review of this plan (rounds 1 and 2 failed, round 3 checked
  the fixes),
  of the reused code (a diff against the reviewed commit), and of the write-up; the full tier
  (markers `code_review`, `smoke_review`, and `fixed_code_review`, recorded by the manager); the
  manager's audit; and a Sonnet prose review.
hypothesis: >-
  A solar network that is first pre-trained on 15-minute CAMS irradiance and ERA5 weather and then
  fine-tuned on ENS forecast rows (arm F) has a smaller autumn bias than the same network trained
  on ENS (arm E0), and a bias no larger than E0 with a trailing 28-day bias correction (arm E0B),
  without a higher mean absolute error or continuous ranked probability score (CRPS) than E0, and
  has a lower CRPS than the pre-trained network fed ENS without fine-tuning (arm A2) without an
  autumn bias larger than A2's by more than 1.0 point. The mechanism is that pre-training teaches
  the map from irradiance to power without the bias of the ENS irradiance in the training years,
  and the short fine-tune on ENS rows restores the bands that A2 lacks (A2's forecasts of
  experiment 795 exceed their 99th percentile in 5.9% of observations, against 1.6% for E0). The
  gain must come from the pre-training information: E0F, the E0 network given the same fine-tune,
  is the control for the extra training stage.
prediction: >-
  Written before any fit. B(arm, block) is the mean over the block's origin months of the absolute
  monthly mean error of the median, in points of capacity (experiment 795's statistic). Every
  contrast is written comparator minus subject (F, FB, M, or MF), so a positive value favours the
  subject. From experiment 795, block D: B(E0) 5.46, B(E0B) 3.44, B(A2) 1.69; block K: B(E0) 8.63,
  B(E0B) 1.65, B(A2) 6.01. (1) The fine-tune pulls the network back toward E0: B(F, D) is 3.5 (2.0
  to 5.0). So the contrast E0 minus F on bias in D is +2.0 (0 to +3.5), A2 minus F is -1.8 (-3.0
  to -0.5), and E0B minus F is -0.1 (-1.5 to +1.5). (2) E0 minus F on the mean absolute error
  (MAE) in D is +0.2 (-0.3 to +0.6), because experiments 275 and 430 found a gain of 0.55% and a
  loss of 0.30% for the same step on the older backtest. (3) E0 minus F on CRPS over Y is -0.1
  (-0.3 to +0.1), and A2 minus F on CRPS over Y is +0.4 (+0.2 to +0.6), because the fine-tune
  widens the bands. (4) The extra- stage control E0F keeps most of E0's bias: B(E0F, D) is 5.0
  (3.5 to 6.5), so E0F minus F on bias in D is +1.5 (0 to +3.0). (5) B(FB, D) is 2.4 (1.2 to 3.6),
  a gain of about 1.1 over F. (6) B(M, D) is 4.5 (3.0 to 6.0), so E0 minus M on bias is +1.0 (-0.5
  to +2.5), and MF is within 0.5 points of F on bias. (7) Per autumn (S_y = M(F, y) minus M(E0,
  y), y the autumn), E0 minus F on bias is +0.5 (-1.5 to +2) in autumn 2025 and +3.5 (+0.5 to
  +5.5) in autumn 2026. (8) On K, the blind block for F, FB, E0F, E0FB, M, MB, MF, and MFB (the
  reference arms' K scores are already published): B(F, K) is 7.0 (4.5 to 9.5), B(FB, K) is 3.0
  (0.5 to 6.0), B(E0F, K) is 8.0 (6.0 to 10.0), and E0 minus F on bias in K is +1.5 (-1 to +4).
  (9) Predicted verdict, which follows from the point predictions: criterion (b) of the decision
  rule fails (A2 minus F on bias is -1.8, under the -1.0 limit), criterion (a) is about even (+2.0
  against max(1.0, h), with h fixed by the pre-fit measurement of the design section), so the
  verdict is `partly supported` if criterion (a) holds, `small gain` otherwise if C1's interval
  excludes zero, and `not supported` if it does not, and the cap by E0B applies if E0B minus F
  falls below zero with its interval.
decision_rule: >-
  Written before any fit. The rows, blocks, bootstrap, inflation, 28-day correction, and harm
  guards are experiment 795's: daylight half-hours (sun at least 5 degrees up) of the six metered
  solar farms on 00 UTC runs, leads 12 to 347.5 hours, refit age 0, origin months 2025-09 to
  2026-11. D holds 2025-09, 2025-10, 2026-09, and 2026-10; K is 2026-11, and each arm's K is
  scored once, after that arm's D facts are committed; Y is the 14 origin months 2025-09 to
  2026-10 without the 2026-06-17 to 2026-06-30 origins. Intervals resample four origin blocks per
  month, 20,000 resamples, seed 800, one set of draws for every arm, with deviations inflated by
  the square root of 4/3 (the uninflated interval is printed beside). Every contrast is written
  comparator minus subject (F, FB, M, or MF), so a positive value favours the subject on all three
  metrics: bias B, MAE of the median, and CRPS. S_y and the signed differences are diagnostics of
  direction, written subject minus comparator, and decide nothing. Deciding contrasts, at 97.5%
  (the inflated interval): C1 bias E0 minus F on D; C2 CRPS A2 minus F on Y; C8 bias E0B minus F
  on D. No-harm limits, on point estimates (at least -0.20 points unless stated): MAE E0 minus F
  on D and on Y; CRPS E0 minus F on Y and on the 10 months of Y outside D; bias A2 minus F on D at
  least -1.0 point. Reference contrasts, at 95%: A2B minus FB, E0B minus FB, F minus FB (what the
  correction adds), F minus MF, E0 minus M, E0F minus F, E0FB minus FB, and the per-autumn bias
  contrasts. Criterion (a): C1 is above max(1.0, h), where h is the registered detectable bar of
  the design section, with its interval excluding zero, and the no-harm limits against E0 hold.
  Criterion (b): C2 is at least +0.20 with its interval excluding zero, and the bias limit against
  A2 holds. Confirmatory condition: C1 on K is at least zero in point estimate. A K loss is C1 on
  K with its 97.5% interval wholly below zero. Further conditions of `supported`: E0 minus F on
  bias is positive in both autumns (point estimates) and in at least 80% of the seeds finished for
  both F and E0 at every refit (8 of 10 when all finish); E0F minus F on bias in D is at least
  +0.5. C8 is a non-inferiority cap, not a gain condition. Its 97.5% level matches C1 and C2,
  because `partly supported` needs either of two contrasts (two at 97.5% hold the family at 95%),
  and `supported` needs all three (an intersection, which needs no correction). Smallest gain
  worth porting is 1.0 point of capacity on bias, because the fine-tuned network adds a second
  training stage and two data sources to the production retrain. The MAE has one role, the no-harm
  limit above, and the CRPS two, the limit against E0 and the gain of criterion (b). Post hoc
  readings are labelled and reported after the registered ones, and no arm, threshold, month, or
  row filter changes after a block's first score.
benchmark: >-
  Arm E0 (11-input network trained and fed on ENS), E0B, A2, and A2B, all read from experiment
  795's stored forecasts (seeds 310 to 319, refits 2025-08-01 to 2026-11-01), and a
  month-by-half-hour climatology on the same rows.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  The mean error of the median by origin month and the block statistic B, the MAE of the median
  (also normalised as the family's evaluation protocol defines), and the daylight CRPS, each in
  points of stored effective capacity, with the q01, q05, q95, and q99 pinball losses and the share
  of observations above q99.
verdict: not supported
best_arm: >-
  F (A2 fine-tuned on ENS), the registered subject: mean absolute monthly error of the median 5.21
  points of capacity over the four autumn months, against 5.46 for E0, the same network trained and
  fed on ENS, and 1.69 for A2, which is not fine-tuned. No arm of this experiment beat E0B by
  more than 0.03 points on the bias statistic B (E0B's 3.44 minus the lowest of any arm, MFB's
  3.41), while the paired contrast E0B minus MFB, which averages the monthly differences, is +0.02
  (95% interval -0.59 to +0.14).
headline: >-
  Fine-tuning the solar network pre-trained on CAMS and ERA5 on ENS forecasts gives a bias only
  0.25 points of capacity smaller than the ENS-trained network's (97.5% interval -0.24 to +0.72,
  registered bar 1.0), and 1.78 points larger than the ENS-trained network with a trailing 28-day
  correction (interval -2.53 to -0.97).
lessons: >-
  The second training stage on ENS rows undoes the bias gain of pre-training: F's bias statistic is
  5.21 against 5.46 for E0 and 1.69 for A2, and the control E0 given the same fine-tune is 5.62. A
  single network trained on both kinds of rows (M, 5.71) and then fine-tuned (MF, 5.58) does no
  better. Adding the trailing 28-day correction brings every fine-tuned arm to about 3.4 to 3.7,
  the level of E0B (3.44). The fine-tune does keep E0's forecast ranges (CRPS 7.03 against 7.09
  over 14 months, MAE 0.21 lower) where A2's are too narrow (above the 99th percentile in 5.85% of
  observations).
take_home_message: >-
  In the one fine-tune setting tested (every weight, learning rate 2e-4, at most 8 epochs),
  retraining the solar forecast on ensemble forecasts after training it on estimates of past
  weather gave back almost all of the autumn under-forecast, so the forecast ended up about as
  biased as the network trained on ensemble forecasts alone (5.2 against 5.5 points of capacity).
  The two forecasts in this experiment with a smaller bias were the past-weather network without a
  fine-tune, whose ranges are too narrow, and the ensemble-trained forecast corrected by its last
  28 days of error.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Do not fine-tune a solar network trained on CAMS and ERA5 on ENS rows to keep its autumn bias
    gain: eight epochs at 2e-4 returned the bias to E0's level (5.21 against 5.46, C1 +0.25,
    interval -0.24 to +0.72).
  - >-
    Do not train one solar network on both kinds of rows with a source flag to cut the autumn bias:
    arm M's bias statistic is 5.71 against 5.46 for E0, worse in the first autumn (E0 minus M).
  - >-
    Keep comparing any new solar bias fix with the trailing 28-day correction E0B: it beat F on
    bias by 1.78 points (C8, interval -2.53 to -0.97), and the corrected fine-tuned arms (FB, MB,
    MFB) land at 3.4 to 3.7, the level of E0B.
  - >-
    Treat a gentler fine-tune of the past-weather network as untested: 59 of the 160 F fine-tunes
    ran all 8 epochs, the settings were fixed in the plan, and no setting was varied (loss
    histories).
  - >-
    Prefer widening the ranges of the past-weather network (experiment 796) to the fine-tune tested
    here, because the widening keeps its median, while this fine-tune gives up the median's bias
    gain (A2 minus F on bias -3.52 in D).
  - >-
    Expect the November 2026 under-forecast whatever the training: B in K is 7.9 to 8.8 for E0, F,
    E0F, M, and MF without a correction, and 0.9 to 1.7 with it (results table).
---

**Experiment 800 asked whether a solar forecast neural network can keep both the small autumn
under-forecast of a network trained on estimates of past weather and the well-judged forecast
ranges of a network trained on ensemble weather forecasts.** The estimates of past weather are
15-minute irradiance from CAMS (the Copernicus Atmosphere Monitoring Service, which derives
irradiance from satellite images) and ERA5 (the reanalysis of past weather of the European Centre
for Medium-Range Weather Forecasts, ECMWF). The ensemble forecast is ENS, ECMWF's 51-member
forecast. We trained the network on the estimates of past weather first, then trained it for at most
8 more epochs on ENS forecasts (the fine-tune, which [experiments
275](../00275-metered-farm-long-history-neural-head/result.md) and
[430](../00430-unified-forecaster-solar-and-pretraining-ablations/result.md) had tried on an older
backtest). Each month from 2025-08 to 2026-11 we refitted every network with 10 random seeds. We
scored the six metered solar farms on September and October of 2025 and 2026 (the four autumn
months), on 14 origin months in all (an origin month is the month in which a forecast is made), and
on November 2026. One point of capacity is 1% of a farm's effective capacity.

**The second training stage brought back almost all of the autumn under-forecast, so the
experiment did not support the idea.** The fine-tuned network (arm F) has a mean absolute monthly
error of the median of 5.21 points of capacity over the four autumn months. The network trained on
ENS alone (arm E0) has 5.46, and the network trained on estimates of past weather and fed ENS
without a fine-tune (arm A2) has 1.69. F is 0.25 points better than E0 (97.5% interval -0.24 to
+0.72), against a registered bar of 1.0 point. A trailing 28-day correction of E0 (arm E0B) reaches
3.44, which is 1.78 points better than F. The verdict is `not supported`, and the network is not
for production.

## Take-home message

**Training a solar forecast neural network on ENS forecasts for a few epochs, even after a long
training on estimates of past weather, undoes the benefit of the past-weather training.** The
fine-tuned network's mean error stays within 1.2 points of the ENS-trained network's at every lead
day of both autumns. The network trained on both kinds of rows at once (arm M), and then fine-tuned
(arm MF), also ends up with a bias statistic within 0.3 points of the ENS-trained network's. The
finding holds for the settings tested: one fine-tune of every weight at a learning rate of 2e-4 for
at most 8 epochs with patience 2, and one design of a network trained on both kinds of rows. The
forecasts of this experiment with a smaller autumn bias are those with the trailing 28-day
correction (about 3.4 to 3.7) and A2, the past-weather network without a fine-tune, whose ranges are
too narrow. [Experiment 796](../00796-solar-a2-band-recalibration/result.md) tested widening A2's
ranges. A gentler second stage that cannot move the median is untested. The section "What the next
experiment should answer" describes designs that would test a gentler second stage.

## Verdict, and how the registered rule maps the result

**The verdict is `not supported` by rule (f), the last line of the registered verdict mapping, and
every earlier rule fails for a stated reason.**

**Terms.** B is the bias statistic of experiment 795: the mean over a block's origin months of the
absolute monthly mean error of the median forecast, in points of capacity. Block D is the four
autumn months, block K is November 2026 (scored once per arm, after that arm's D facts were
committed), and block Y is the 14 origin months from 2025-09 to 2026-10 without the data gap of
[experiment 788](../00788-solar-autumn-bias-decomposition/result.md). MAE is the mean absolute error
of the median forecast, and CRPS is the continuous ranked probability score, which rewards
well-calibrated forecast ranges (smaller is better). Every contrast is written comparator minus
subject, so a positive value favours the second-named arm. C1 is E0 minus F on bias in D, C2 is A2
minus F on CRPS over Y, and C8 is E0B minus F on bias in D. The bar h is the detectable difference
measured before any fit, 0.96 points. FB, E0FB, MB, and MFB are the arms with the trailing 28-day
correction of experiment 795, and A2B is A2 with the same correction. All intervals are inflated by
the square root of 4/3, as registered, and the facts files print the uninflated intervals beside the
inflated intervals.

- **Rule (a0), `invalid`:** no leakage was found. The look-ahead checks found no fit row inside a
  stopping window and no scored input from after the origin.
- **Rule (a), `inconclusive`:** not met. Every known-answer control passed, all 10 seeds finished
  at every refit for F and E0F (and for M and MF), and the stop line was not reached.
- **Rule (b), `refuted`:** not met, because E0 minus F has no 95% interval wholly below zero on
  bias in D or on CRPS over Y.
- **Rule (b2), a K loss:** not met. C1 on K is +0.17 (97.5% interval -0.08 to +0.46), not wholly
  below zero.
- **Rule (c), `supported`:** not met, because criterion (a) fails (C1 is +0.25, under the bar of
  max(1.0, h) = 1.0, and its interval includes zero) and criterion (b) fails (A2 minus F on bias is
  -3.52, under the limit of -1.0, although C2 itself passes at +0.61 with interval +0.47 to +0.76).
  The further conditions also fail: E0 minus F on bias is positive in only 1 of the 2 autumns, in 7
  of the 10 seeds (8 are needed), and E0F minus F on bias is +0.41, under +0.5.
- **Rules (d2) and (d), `not supported` or `partly supported`:** not met. Neither criterion (a) nor
  criterion (b) holds, and E0F minus F on bias in D has no 95% interval wholly below zero.
- **Rule (e), `small gain`:** not met, because C1's interval (-0.24 to +0.72) includes zero.
- **Rule (f), `not supported`:** met.

## Results by arm

All numbers are points of capacity. The full set of intervals is in
[`facts_dev.json`](facts_dev.json), [`facts_confirm.json`](facts_confirm.json),
[`facts_dev_second.json`](facts_dev_second.json), and
[`facts_confirm_second.json`](facts_confirm_second.json). Arms E0, E0B, A2, and A2B are
[experiment 795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md)'s
stored forecasts, scored again here against the same rows.

| Arm | B in D | MAE in D | CRPS in D | CRPS over Y | Above q99 in D | B in K | CRPS in K |
|---|---|---|---|---|---|---|---|
| E0: trained and fed ENS | 5.46 | 15.27 | 7.91 | 7.09 | 1.55% | 8.63 | 6.65 |
| E0B: E0 with the 28-day correction | 3.44 | 15.12 | 7.95 | 7.37 | 1.75% | 1.65 | 6.71 |
| A2: trained on CAMS and ERA5, fed ENS | 1.69 | 14.96 | 8.54 | 7.65 | 5.85% | 6.01 | 7.59 |
| F: A2 fine-tuned on ENS | 5.21 | 15.05 | 7.85 | 7.03 | 0.89% | 8.46 | 6.66 |
| FB: F with the correction | 3.59 | 14.94 | 7.88 | 7.25 | 1.47% | 1.55 | 6.75 |
| E0F: E0 given the same fine-tune | 5.62 | 15.30 | 7.93 | 7.11 | 1.61% | 8.80 | 6.65 |
| E0FB: E0F with the correction | 3.60 | 15.16 | 7.98 | 7.41 | 1.88% | 1.65 | 6.74 |
| M: one network on both kinds of rows | 5.71 | 15.25 | 7.91 | 7.06 | 1.33% | 7.90 | 6.60 |
| MB: M with the correction | 3.67 | 15.21 | 8.01 | 7.34 | 1.76% | 0.91 | 6.76 |
| MF: M fine-tuned on ENS | 5.58 | 15.18 | 7.87 | 7.09 | 1.42% | 8.12 | 6.67 |
| MFB: MF with the correction | 3.41 | 15.13 | 7.97 | 7.45 | 1.76% | 1.50 | 6.72 |

**Normalised MAE of the median.** The MAE columns on this page are the normalised MAE of the
median: each farm's absolute error is divided by that farm's stored effective capacity and given in
points of capacity (1 point is 1% of capacity). The table gives the MAE of the median for every arm
over the four autumn months (D), the 14 origin months (Y), and November 2026 (K).

| Arm | MAE in D | MAE over Y | MAE in K |
|---|---|---|---|
| E0 | 15.27 | 13.69 | 12.63 |
| E0B | 15.12 | 13.86 | 12.59 |
| A2 | 14.96 | 13.37 | 12.51 |
| F | 15.05 | 13.47 | 12.54 |
| FB | 14.94 | 13.62 | 12.84 |
| E0F | 15.30 | 13.73 | 12.63 |
| E0FB | 15.16 | 13.89 | 12.65 |
| M | 15.25 | 13.59 | 12.51 |
| MB | 15.21 | 13.79 | 12.87 |
| MF | 15.18 | 13.68 | 12.59 |
| MFB | 15.13 | 13.85 | 12.89 |

**Every arm beats the climatology by more than 1 point of MAE in D and over Y, and F passes both
no-harm limits against E0.** A well-calibrated forecast has 1% of observations above its 99th
percentile (the "Above q99" column). The month-by-half-hour climatology has a MAE of 16.29 points on
the same rows (16.75 in the four autumn months). In D the MAE of F is 0.21 points lower than E0's
(97.5% interval +0.00 to +0.42), and the CRPS of F is 0.05 points lower over Y (+0.01 to +0.09).
Neither contrast decides the verdict, because the registered rule uses the MAE and CRPS contrasts
against E0 only as no-harm limits, which F passes.

## Figures

![Error of the median by origin month](error-by-month.svg)

*Figure 1: The monthly mean error of the median forecast of each arm, with 95% intervals, in two
panels with a colour key each: E0, E0B, A2, F, and E0F in panel 1, and E0, F, M, and MF in panel
2. The two panels reuse some colours for different arms.*

![Contrasts between arms](contrasts.svg)

*Figure 2: Contrasts with a 97.5% interval (blue: the three registered deciding contrasts C1, C2,
and C8, A2 minus F in D, and the two November 2026 rows) and with a 95% interval (sky blue) show
that F differs from E0 by less than 1 point on bias in D, and that E0B beats F on bias by more than
1.*

![Error by lead day in each autumn](error-by-lead-day.svg)

*Figure 3: At every lead day of both autumns F stays within 1.2 points of E0, and A2 sits 2.3 to
8.2 points above E0.*

![Training and stopping-window loss](training-loss.svg)

*Figure 4: The training and stopping-window loss of each starting network and of its fine-tune
(the diamond marks the stored epoch and the square the starting network's loss on ENS rows) for one
refit and one seed.*

![Day-ahead forecast and 14-day horizon of one run](example-forecast.svg)

*Figure 5: The medians and 5% to 95% bands of E0, A2, and F against the observed power, for the
second day and for the full 14 days of one randomly drawn run at one randomly drawn, anonymised
farm.*

![Bias and CRPS contrasts by seed](per-seed-contrasts.svg)

*Figure 6: The per-seed bias and CRPS contrasts of E0 against F, M, and MF scatter around zero,
with seeds of both signs.*

## Checks

**Median minus mean forecast.** The median of E0 sits 2.19 points below its own mean forecast in D
and 3.28 in K, against 0.07 and 0.61 for A2. Part of any bias difference on the median is therefore
a change in the shape of the forecast distribution. The values below are pooled over the six farms
(the per-farm figure was not computed).

| Arm | D | K |
|---|---|---|
| E0 | -2.19 | -3.28 |
| E0B | -2.57 | -5.10 |
| A2 | -0.07 | -0.61 |
| F | -2.02 | -3.11 |
| FB | -2.33 | -4.76 |
| E0F | -2.19 | -3.30 |
| E0FB | -2.58 | -5.19 |
| M | -2.17 | -2.95 |
| MB | -2.56 | -4.48 |
| MF | -2.18 | -2.86 |
| MFB | -2.55 | -4.27 |

**The MAE of the median beside every quantile-score contrast.** All contrasts are comparator minus
subject. The intervals are 97.5% for C1, C2, and C8, for A2 minus F in D (the bias limit against
A2), and for C1 and C8 on K, and 95% for every other row. A
disagreement of sign between the MAE and the CRPS appears for A2 minus F and nowhere else among the
contrasts that carry a conclusion.

| Contrast | Block | Bias | MAE | CRPS |
|---|---|---|---|---|
| C1: E0 minus F | D | +0.25 (-0.24 to +0.72) | +0.21 (+0.00 to +0.42) | +0.05 (-0.02 to +0.12) |
| C2: A2 minus F | Y | -1.17 (-2.06 to -0.09) | -0.10 (-0.32 to +0.12) | +0.61 (+0.47 to +0.76) |
| C8: E0B minus F | D | -1.78 (-2.53 to -0.97) | +0.06 (-0.28 to +0.50) | +0.10 (-0.06 to +0.33) |
| A2 minus F | D | -3.52 (-4.65 to -0.88) | -0.10 (-0.69 to +0.51) | +0.68 (+0.39 to +1.00) |
| E0F minus F | D | +0.41 (-0.04 to +0.84) | +0.24 (+0.06 to +0.43) | +0.08 (+0.01 to +0.14) |
| F minus FB | D | +1.62 (+0.80 to +2.33) | +0.12 (-0.18 to +0.37) | -0.03 (-0.20 to +0.12) |
| E0B minus FB | D | -0.15 (-0.71 to +0.39) | +0.18 (-0.01 to +0.37) | +0.07 (+0.00 to +0.15) |
| E0 minus M | D | -0.24 (-0.50 to -0.01) | +0.02 (-0.06 to +0.10) | +0.00 (-0.04 to +0.04) |
| E0 minus MF | D | -0.11 (-0.40 to +0.15) | +0.09 (-0.02 to +0.20) | +0.04 (-0.01 to +0.09) |
| F minus MF | D | -0.37 (-0.91 to +0.16) | -0.13 (-0.27 to +0.03) | -0.01 (-0.06 to +0.04) |
| C1 on K: E0 minus F | K | +0.17 (-0.08 to +0.46) | +0.09 (-0.00 to +0.22) | -0.01 (-0.10 to +0.08) |
| C8 on K: E0B minus F | K | -6.81 (-8.32 to -1.43) | +0.05 (-1.28 to +1.59) | +0.05 (-0.83 to +1.11) |

**Tails.** The pinball losses of the four tail quantiles in D are in the table below. The 99th
percentile of A2 has 5.85% of observations above it (15.55% in K), against 0.89% for F and 1.55%
for E0, The fine-tune therefore restores E0's upper range. F's upper range is slightly wider than a
calibrated range would be (0.89% of observations above q99, against 1%), and E0's own upper range is
slightly too narrow (1.55%).

| Arm | q01 | q05 | q95 | q99 |
|---|---|---|---|---|
| E0 | 0.32 | 1.50 | 1.68 | 0.38 |
| A2 | 0.34 | 2.05 | 2.27 | 0.65 |
| F | 0.32 | 1.53 | 1.66 | 0.39 |
| E0F | 0.32 | 1.51 | 1.69 | 0.38 |
| M | 0.32 | 1.51 | 1.66 | 0.38 |
| MF | 0.32 | 1.51 | 1.65 | 0.38 |

**Which audit triggers fired.** Two fired. The manager's audit, which has not yet run, will examine
both fired triggers. Reasoning for each trigger:

- **Trigger 1 (a control fails): did not fire.** The known-answer reload of the A2 state (for F)
  and of the E0 state (for E0F), at learning rate 0 and weight decay 0, reproduced experiment 795's
  stored forecast table on 61,032 of 61,032 rows with a largest difference of 0.0 points (limit
  1e-5). The look-ahead, fit-row, synthetic, and guard checks were all true.
- **Trigger 2 (a result contradicts its own prediction): fired.** The registered point predictions
  for C1 (+2.0), A2 minus F (-1.8), and E0B minus F (-0.1) came out at +0.25, -3.52, and -1.78. The
  session proposes an explanation and has not tested it beyond the checks below: eight epochs at a
  learning rate of 2e-4 on ENS rows move the A2 state most of the way to the solution that ENS
  training reaches. The evidence is that F's stopping loss on ENS rows starts at a median of -0.72
  (epoch 0) and the fine-tune lowers that loss by 0.34 at the median, that E0F (E0 given the same
  fine-tune) stays within 0.41 points of F on bias, and that the lead-day error of F stays within
  1.2 points of E0's at every lead day.
- **Trigger 3 (the quantile score and the MAE disagree): fired for A2 minus F.** The MAE contrast
  is -0.10 (A2's MAE is lower) and the CRPS contrast is +0.68 in D and +0.61 over Y (A2's CRPS is
  higher). The same disagreement was found for A2 against E0 in experiment 795. The disagreement
  follows from the too-narrow ranges of A2. For C1, C8, E0F minus F, E0 minus M or MF, and F minus
  MF, the MAE and the CRPS agree in direction or have intervals that include zero.
- **Trigger 4 (leaving one farm out flips a contrast): did not fire.** Leaving one farm out of C1
  leaves a contrast of +0.23 to +0.31 with 6 of 6 farms positive, and leaving one out of C2 leaves
  +0.58 to +0.65 with 6 of 6 positive.
- **Trigger 5 (a nested arm beats its container, or a control that should change nothing moves the
  score): did not fire.** E0F is E0 given the second stage, and E0F's B is 0.16 points above E0's
  in D (5.62 against 5.46), its MAE 0.03 above and its CRPS 0.02 above. A paired interval for E0F
  minus E0 was not registered, so the half-width comparison could not be made. The seed-split null
  of F (seeds 310 to 314 against 315 to 319) is -0.10 on bias in D (interval -0.23 to +0.03) and
  +0.02 on bias over Y (-0.07 to +0.27). Both intervals include zero, so the seed-split control
  finds no difference between the two halves of the seeds, as it should.
- **Trigger 6 (an interval more than twice or less than half as wide as a sister experiment's):
  borderline, and not assessed as fired.** C1's 97.5% interval reaches 0.49 points below the point
  estimate. The pre-fit stand-in contrasts E0 minus E0B and E0 minus E0S (E0S is experiment 795's E0
  trained on leads under 36 hours) reached 0.91 and 0.96, so C1's interval is 51% of the registered
  h. The comparison is not like for like, because F's forecasts are close to E0's, which makes the
  paired contrast tight.
- **Trigger 7 (a later design depends on this result): not assessed.** The manager decides whether a
  later design depends on this result.

**Registered h and the predicted verdict.** The registered h is 0.96 points, so the bar for
criterion (a) is max(1.0, 0.96) = 1.0. The predicted verdict was `partly supported`, and the actual
verdict is `not supported`. The registered prediction did say that `not supported` would follow if
C1's interval included zero, and C1's interval does include zero. The point predictions, however,
had C1 at +2.0, and so predicted `partly supported`.

**Predictions (1) to (9), one by one.** Ranges in brackets are the registered ranges.

- **(1) The fine-tune pulls the network back toward E0: failed on the size.** B(F, D) is 5.21
  (registered 3.5, range 2.0 to 5.0). C1 is +0.25 (registered +2.0, 0 to +3.5, so inside the
  range), A2 minus F is -3.52 (registered -1.8, -3.0 to -0.5, outside), and E0B minus F is -1.78
  (registered -0.1, -1.5 to +1.5, outside). The fine-tune pulled the network back to E0 much more
  completely than predicted.
- **(2) MAE E0 minus F: came true.** The contrast is +0.21 (registered +0.2, -0.3 to +0.6).
- **(3) CRPS: half came true.** E0 minus F over Y is +0.05 (registered -0.1, -0.3 to +0.1, so
  inside the range with the opposite sign), and A2 minus F over Y is +0.61 (registered +0.4, +0.2
  to +0.6, just above the range).
- **(4) The control E0F keeps most of E0's bias: came true on its level.** B(E0F, D) is 5.62
  (registered 5.0, 3.5 to 6.5). E0F minus F is +0.41 (registered +1.5, 0 to +3.0, inside the range).
- **(5) B(FB, D): came true at the top of the range.** B(FB, D) is 3.59 (registered 2.4, 1.2 to
  3.6), and the gain the correction adds to F is 1.62 (registered about 1.1).
- **(6) B(M, D) and MF against F: came true.** B(M, D) is 5.71 (registered 4.5, 3.0 to 6.0), E0
  minus M is -0.24 (registered +1.0, -0.5 to +2.5), and MF is 0.37 points above F on bias (within
  the registered 0.5).
- **(7) Per autumn: both inside the ranges, both far below the point predictions.** E0 minus F is
  -0.28 in autumn 2025 (registered +0.5, -1.5 to +2) and +0.79 in autumn 2026 (registered +3.5, +0.5
  to +5.5).
- **(8) On K: all four came true inside their ranges.** B(F, K) is 8.46 (registered 7.0, 4.5 to
  9.5), B(FB, K) is 1.55 (3.0, 0.5 to 6.0), B(E0F, K) is 8.80 (8.0, 6.0 to 10.0), and C1 on K is
  +0.17 (+1.5, -1 to +4).
- **(9) The predicted verdict failed.** Criterion (b) failed as predicted (A2 minus F on bias, -3.52
  against the limit of -1.0). Criterion (a) was predicted to be about even and failed. The
  verdict is `not supported`.

**Autumn, seed, and farm readings.** The per-autumn contrasts show a gain in one autumn only, and
the shifts of the two autumns have opposite signs.

| Contrast (bias, comparator minus subject) | Autumn 2025 | Autumn 2026 |
|---|---|---|
| E0 minus F (also S_y = M(F, y) minus M(E0, y)) | -0.28 (-0.87 to +0.31) | +0.79 (+0.18 to +1.38) |
| A2 minus F | -0.63 (-2.49 to +2.05) | -6.40 (-7.34 to -2.59) |
| E0 minus M | -0.95 (-1.44 to -0.49) | +0.46 (+0.34 to +0.58) |
| E0 minus MF | -0.92 (-1.45 to -0.42) | +0.69 (+0.48 to +0.85) |

The mean error of the median, M(arm, y), is -2.44 for E0 and -2.73 for F in autumn 2025, and -8.48
for E0 and -7.70 for F in autumn 2026. The registered plan reads the per-autumn result through a
table of cases, written for A2 and applied here with F in place of A2. F is closer to zero than E0
in autumn 2026 only. S_y is -0.28 and +0.79, so the two shifts have opposite signs, which by the
registered rule changes nothing. F's sign does not differ from E0's in either autumn. The effect row
is "gain in one autumn only", which blocks `supported`, and the verdict mapping governs.

- **Per-seed readings.** The E0 minus F bias contrast in D is positive in 7 of the 10 seeds (range
  -0.40 to +0.77), against the 8 of 10 that `supported` needed. The bias contrast is positive in 3
  of 10 seeds for E0 minus M and in 2 of 10 for E0 minus MF.
- **Leave one farm out (counts and ranges only).** C1 stays between +0.23 and +0.31 and C2 between
  +0.58 and +0.65, with 6 of 6 farms positive for both.
- **Seed-split null.** F's seeds 310 to 314 against 315 to 319 differ by -0.10 on bias in D
  (-0.23 to +0.03), by -0.01 on MAE (-0.07 to +0.06), and by +0.02 on bias over Y (-0.07 to +0.27).
- **The signed error difference beside every B contrast.** The signed difference is F's mean error
  minus E0's. In D the signed difference is +0.25 (-0.23 to +0.72), the same as C1 on B, because the
  monthly errors of both arms are negative in every D month. Over Y the signed difference is -0.23
  (-0.49 to +0.00), so over the 14 months F's mean error is slightly more negative than E0's. B over
  Y still favours F, by +0.16, because B takes the absolute value of each monthly mean error.
- **K, restricted to valid times from 2026-11-15.** The mean error of the median is -7.41 for E0,
  -7.28 for F, -7.61 for E0F, -6.54 for M, -6.69 for MF, and -5.24 for A2. The corrected arms of
  this experiment are between -0.65 and +0.37, E0B is -0.55, and A2B is -3.64.
- **Lead days.** In the second autumn F's mean error is 0.69 to 1.17 points less negative than
  E0's at every lead day. In the first autumn F's mean error is 0.08 to 0.45 points more negative
  than E0's. E0F is within 0.27 points of E0 at every lead day in both autumns. A2's mean error is
  above E0's by 2.27 to 6.57 points (first autumn) and by 4.12 to 8.24 points (second autumn).

**How often the kept epoch beats the starting state.** Each fine-tune takes at least one epoch, so
the stored state can be worse than the starting network. In the table, epoch 0 is the starting
network's loss on the stopping window. The loss is the negative log-likelihood on ENS rows of the
stopping window (lower is better).

| Family | Fits | Stored epoch beats epoch 0 | Median gain over epoch 0 | Stored epoch is the cap of 8 |
|---|---|---|---|---|
| F | 160 | 160 (100%) | 0.344 | 21 |
| E0F | 160 | 99 (61.9%) | 0.0025 | 1 |
| MF | 160 | 81 (50.6%) | 0.0004 | 0 |

F's fine-tune always helps on ENS rows, by at least 0.157, because the A2 state has never seen an
ENS input (median epoch-0 loss -0.72). The E0F and MF fine-tunes start from networks that trained
on ENS rows already, so the forced first epoch left 61 of the 160 E0F states and 79 of the 160 MF
states worse than their starting state, by at most 0.027 and 0.041.

**The cap of 8 epochs ended 59 of the 160 F fine-tunes.** Of those 59 fine-tunes, 21 kept epoch 8.
Patience would also have stopped 13 of the 59 at epoch 8, because their best epoch was 6. M, which
trains for 20 epochs, kept epoch 5 at the median, with the stored epoch between 1 and 20 (16 fits at
epoch 1, 2 at epoch 20).

**The seed set, `last_train_time`, and a limitation of MF's histories.** All 10 seeds (310 to 319)
finished at every one of the 16 refits for every arm, so every number above uses the same 10 seeds.
The `last_train_time` field of each loss history is the last valid time before the cut (the refit
minus 1 day). The field therefore includes the stopping window, and does not mark the end of the fit
rows, which stop before the window starts. MF's histories do not name the M state that each MF
fine-tune started from. The check that MF's epoch-0 stopping loss equals the M fit's stored-epoch
stopping loss for the same refit and seed holds in 160 of 160 fits. The match suggests, without
proving, that each MF fine-tune loaded the right M state.

**The stand-in dry run and the smoke test.** A scratch dry run of the whole deciding path, with
experiment 795's stored E0S and A2 tables standing in for the fitted arms, wrote all four facts
files and returned `not supported` by rule (f) before any fit existed. The smoke test took 8
one-epoch fits (F, E0F, M, and MF at the first two refits, seed 310, one farm) on the real device
and real input files in a scratch folder, and the smoke review passed it.

**Fits, time, and the review gates.** The fits took 2.71 GPU-process-hours (F 0.40, E0F 0.30, M
1.82, MF 0.19), against a plan of 3.15, a warning line of 4, and a stop line of 5. The fine-tune
settings (learning rate 2e-4, at most 8 epochs, patience 2) were fixed in the plan and not tuned.

**Peak memory.** The fit log lines record the largest host (CPU) memory and the largest GPU memory
of each process. The maxima over the 160 fits of each family are below. The scoring runs (D and K
for both groups) did not record their memory, so the scorer's peak was not measured. The plan
expected under 8 GB.

| Family | Peak host memory | Peak GPU memory |
|---|---|---|
| F | 3.8 GB | 2.05 GB |
| E0F | 3.8 GB | 2.05 GB |
| M | 4.4 GB | 2.34 GB |
| MF | 3.9 GB | 2.34 GB |

## Data bugs found and how they were detected and corrected

**One input bug is inherited from experiment 795, and this experiment found no new one.** The
inherited bug is in the 15-minute CAMS inputs. The night-time check on them failed for sun
elevations between -3 and -2 degrees, where the irradiance is up to 0.0304 W/m² across the six
farms. Experiment 795 detected the bug with that check, and corrected nothing: experiment 795
relaxed the check to elevations below -3 degrees and recorded each farm's largest value in its
`checks.json`. This experiment reuses those inputs unchanged, so the bug is in A2's pre-training
rows (the start of F) and in the analysis rows that M trains on.

**The checks of this experiment all passed, and one of them was not run for two arms.** The checks
were the look-ahead rows against experiment 792's table (largest difference 0.0), the fit rows
against the stopping window per refit, the known-answer reloads, and the table-key check, whose
2,904 rows of the correction ratio for F and E0F all passed the 28-day correction-window test. The
table-key check of the 28-day window was not run for M and MF (`checks.json` records "not run"), so
the window of the corrected arms MB and MFB was not checked row by row. Those two arms use the same
correction code as FB and E0FB.

**Two run-time incidents stopped a launch, and neither was a data bug.** The first launch of the F
and E0F fits was refused before any fit had started, because the GPU already held 3 compute
processes (exit code 75). The first launch of the K scoring exited with code 1 because the copy of
the D facts that the scorer requires was not yet committed (the copy command had a wrong path), and
the scorer refuses to score K without it. After the D facts were committed, the second launch scored
K once. Two code reviews found bugs in the scoring and phase code before any fit (see "Review
history"), and the fixed code produced every number on this page.

## What the next experiment should answer

**Can a second training stage that cannot move the median keep the past-weather network's bias gain
and still give it the ranges of the ENS-trained network?** The fine-tune here changed every weight,
and the stored fine-tuned network ended close to E0. One design is to freeze the first layers of the
A2 state and the mixture means, and to fit only the widths of the mixture's Gaussian components on
ENS rows. The freezing design is untested. [Experiment
796](../00796-solar-a2-band-recalibration/result.md) tested a simpler design, which widens A2's
ranges by a trailing 28-day spread scaling and leaves A2's median unchanged. A gentler fine-tune of
all weights (a lower learning rate or fewer epochs) is untested as well, because the settings were
fixed in the plan and 59 of the 160 F fine-tunes ran to the cap of 8 epochs.

## What was not done

- **The shuffled-target placebo was not run.** The plan made it optional and last. The three
  controls that did run (E0F, M, and the seed split) answer the question without it.
- **The fine-tune settings were not tuned.** They were fixed in the plan, on purpose, so a gentler
  or longer fine-tune is unexplored.
- **The median minus the mean forecast was not computed per farm.** Only the pooled figure is
  printed.
- **No second confirmatory month.** K is November 2026 only, so a verdict of `supported` could not
  have rested on it alone, and K shares weather with D's October 2026 origins.
- **No lead-day figure for M and MF in D.** The development facts hold lead-day errors for E0, A2,
  F, and E0F only. Lead-day errors of M and MF are stored for K.
- **The latency of the metered power was not measured.** The 28-day correction assumes that the
  metered power of each half-hour is available 1 day later, as in experiment 795. The power comes
  from the metered data of National Grid Electricity Distribution (NGED) in the private data store.
  Neither experiment measured how long after a half-hour the store holds the half-hour's value. A
  production version has to confirm that delay.
- **The latency of ERA5 was not addressed.** The 1-day refit gap suits CAMS but not final ERA5,
  which arrives about 5 days late. A production version would therefore use a 5-day gap or ERA5T
  (the preliminary release of ERA5).

## Review history

**The plan went through three Opus reviews (see the history inside the registered plan), and the
code went through four.** The first code review failed the code with 2 blocking findings (the
verdict function gave `small gain` where the plan's rule (d2) gives `not supported`, and nothing
guarded the phases script) and 8 should-fix findings. The second review failed it with 1 blocking
finding (block K could never be scored after the D facts were committed through the repository's
check, because the check compared bytes) and 2 should-fix findings (the phases script's hash
constant sat in a file that every fit's stamp hashes, and four guards had no failing test). The
fixed-code review passed, recording the marker `fixed_code_review`, and the smoke review passed,
recording `smoke_review`. The write-up review, the manager's audit, and the prose review have not
yet run.

## Plan as registered before any fit

**This section is the registered plan, unchanged apart from heading levels and from the removal of
its two placeholder sections ("Method" and "Files"), which this page replaces below.**

**Experiment 800 asks whether training a solar forecast network in two stages keeps the small
autumn bias of a network trained on estimates of past weather and the well-calibrated ranges of a
network trained on ensemble forecasts.** The six metered solar farms are the test. The two stages
are a pre-training on 15-minute CAMS irradiance and ERA5 weather and a short fine-tune on ENS
forecasts. The reference networks are arms E0 and A2 of
[experiment 795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md). A
trailing 28-day correction of experiment 795 is applied on top to see whether it still adds
anything, and a copy of E0 given the same fine-tune checks that the extra training stage alone is
not the cause of any gain. This page is the plan, registered before any fit, and is revised after
a review (see "Review history").

### Prior work

- **Pre-train then fine-tune on ENS for metered solar farms was screened twice in October 2026 and
  gained nothing.** Experiment 275 (the long-history neural head, arm L3) was 0.55% better than
  ENS-only in point estimate, with an interval of -1.20% to 0.00% in the sign convention of that
  experiment's table, and experiment 430 (the unified solar forecaster, arm A6) was 0.30% worse
  than ENS-only. Both used a screening schedule without monthly refits, no bias correction, and the
  older backtest, and 430's pre-training rows were single-member.
- **No experiment combined a fine-tune with the trailing 28-day correction or used 15-minute CAMS
  for pre-training.** Experiments 791, 795, 796, and 797 trained on CAMS and ERA5 and fed ENS
  with no fine-tune. A mix of both kinds of rows with an input flag was tested in experiments 275
  (arm L2) and 284 (arm T3) only, and it beat ENS-only training by 0.47% (interval -1.11 to +0.07).
- **The gain from pre-training shrinks as the ENS history grows.** Experiment 707 (demand at six
  signed-MW Primaries) found that, and experiment 710's ENS-only recipe beat its three-stage
  recipe. Those experiments forecast demand, so they bear on this experiment only as a warning.
- **Pre-training here adds no days of history.** A2's pre-training rows are the same farm
  half-hours as E0's, with each half-hour repeated once per run and identical analysis weather in
  each copy. Pre-training adds a different weather source and no extra days, unlike the pre-training
  of experiments 275, 430, 707, and 710, which added years of history.

### Arms

Every arm uses experiment 745's mixture-density network (two hidden layers of 64 units, three
Gaussian components around the physics-lite power, 11 quantiles), AdamW with weight decay 1e-4,
batch size 2048, the capacity scale of experiment 666, the 1-day refit gap, and the 61-day
stopping window of experiment 795. The 16 monthly refits (2025-08-01 to 2026-11-01) and the seeds
310 to 319 are experiment 795's. At a refit, the **cut** is the refit minus 1 day, the **stopping
window** is the 61 days before the cut, and the **fit rows** are the rows whose valid time is before
the stopping window and whose run is before the refit. No fit row of any fitted arm has a valid time
inside the stopping window, because an analysis row and an ENS row of the same half-hour share one
target.

- **F: pre-train, then fine-tune on ENS.** The start is the stored best-epoch state of A2 for the
  same refit and seed (`models/solar_PLP_A2_<refit>_seed<seed>.pt` of experiment 795, trained on
  15-minute CAMS irradiance and ERA5 weather). The fine-tune uses A2's stored analysis-row
  standardisation unchanged (ENS inputs standardised by analysis statistics, as A2 is at forecast
  time) and a fresh AdamW whose moments start at zero. All weights are fine-tuned on E0's fit rows
  (ENS rows with ensemble-mean inputs). The learning rate is 2e-4 (a tenth of the pre-training rate
  of 2e-3), the epoch cap 8, and the patience 2 epochs without a fall in the ENS-fed loss on the
  stopping window, keeping the best epoch. At least one epoch is always taken, so F cannot equal A2.
  The history records the A2 state's ENS-fed stopping loss before any step (epoch 0), so the loss
  plot shows whether the forced first epoch helped, and each fine-tune's epoch count.
- **E0F: the E0 network given the same fine-tune (extra-training-stage control, mandatory).** The
  start is experiment 795's stored best-epoch state of E0 for the same refit and seed
  (`models/solar_PLP_E0_<refit>_seed<seed>.pt`, with its stored standardisation). The fine-tune is
  F's exactly: the same ENS fit rows, the same batch-order seed, a fresh AdamW at 2e-4, at most 8
  epochs, patience 2 on the ENS-fed loss of the stopping window, at least one epoch. E0F minus F
  isolates what the pre-training information adds once both networks have had the same second
  stage.
- **FB and E0FB: the networks with the trailing 28-day correction.** The multiplicative correction
  is experiment 795's, defined exactly as for E0B and A2B: the ratio r of observed power to the
  seed-averaged median of the same arm over the farm's daylight half-hours whose valid time lies in
  the 28 days ending 1 day before the origin, clipped to 0.5 to 2.0, set to 1 under 50 daylight
  rows, applied to every quantile and the mixture mean, with the result capped at the capacity.
- **M: one network trained on both kinds of rows with a source flag.** The input is the 11
  columns plus a flag (0 on a row of analysis weather, 1 on a row of ENS weather). The fit rows are
  the analysis rows and the ENS rows whose valid time is before the stopping window (the two kinds
  share the same farm half-hours, so their counts are equal, each half-hour appearing once per run
  in both). The stopping window is the ENS rows of the following 61 days, and the analysis rows of
  those 61 days are dropped. M trains from scratch for 20 epochs and stops on the ENS-fed stopping
  window. The flag is 1 at forecast time. The 12 inputs are standardised on the fit rows.
- **MF: M fine-tuned on recent ENS only.** The same fine-tune as F (2e-4, at most 8 epochs,
  patience 2, flag fixed at 1), on the ENS rows whose valid time lies in the 365 days before the
  start of the stopping window.
- **MFB and MB: MF and M with the trailing 28-day correction.** MB needs no extra fits.
- **Placebo, optional and run last (only if the stop line allows after every other arm):** the
  pre-training repeated on analysis rows with the power targets shuffled across days within the
  pre-training window, then fine-tuned as F. It cannot replace E0F, because a network pre-trained
  on shuffled targets is close to a climatology and would lose for a reason unrelated to the
  hypothesis. It costs about 1.5 GPU-process-hours.
- **References from stored forecasts of experiment 795:** E0, E0B, A2, A2B, and the
  month-by-half-hour climatology.

### Design

- **Rows and scoring are experiment 795's.** The scorer, the bootstrap, the blocks, the known-answer
  controls of the two reference families, and the verdict machinery are imported from the
  experiment 795 folder, and the new code adds the fits, the arms' names, and the contrasts.
- **Expected interval widths.** Before any fit, the registered bootstrap (seed 800, inflated,
  97.5%) on experiment 795's stored tables gives, for E0 minus E0B and for E0 minus E0S on the D
  bias contrast (stand-ins for E0 minus F), the distance from the point estimate to the lower
  bound of the inflated 97.5% interval, written to `scores/facts_power_check.json`. The larger of
  the two distances, h, is the registered detectable bar: criterion (a) needs C1 above max(1.0,
  h). The value of h and the predicted verdict that follows are committed to this page before
  phase 3 starts, and the phases script checks for that commit.
- **Registered h.** The pre-fit measurement on experiment 795's stored tables (written to
  `scores/facts_power_check.json` on 2026-12-13) gives distances from the point estimate to the
  lower bound of 0.91 for E0 minus E0B and 0.96 for E0 minus E0S, so h is 0.96 and criterion (a)
  needs C1 above 1.0. The point predictions give `partly supported`. The registration line follows.

Registered before phase 3: h = 0.96 points; predicted verdict: `partly supported`.

- **Look-ahead.** Every fit row has a valid time before the stopping window and a run before the
  refit. Every scored row's ENS inputs come from its own 00 UTC run at or before the origin and
  equal the 11 ENS columns of experiment 792's table byte for byte. The 28-day window of the
  corrected arms uses valid times at least 1 day before the origin and runs before the origin. The
  check script asserts each row by row, asserts that no fit row of any fitted arm has a valid time
  inside its refit's stopping window and that every analysis row of M has a valid time before the
  stopping window, and a unit test places an origin mid-window.
- **Known-answer controls.** The stored A2 state of refit 2025-09-01, seed 310, reloaded through
  the new loader and given one fine-tune epoch at learning rate 0 and weight decay 0, must equal
  experiment 795's stored forecast table to within 1e-5 points (this exercises the optimiser, the
  batch loop, and the standardisation path). The same test runs on one stored E0 state for E0F.
- **Fine-tune settings are fixed here and not tuned on D.** The learning rate, the epoch cap, and
  the patience are set to common values (a tenth of the base rate, 8, 2), and no run varies them.
- **Per-autumn, per-seed, and per-farm readings.** The per-autumn bias contrasts (E0 minus F and
  A2 minus F, the mean over each autumn's two origin months of the absolute monthly mean error, so
  that D is their mean) are printed with 95% intervals, with S_y beside them, and experiment 795's
  case table for opposite signs is reproduced with A2 replaced by F, S_y defined as M(F, y) minus
  M(E0, y), and its verdict column rewritten in this page's letters: F closer to zero than E0 in
  both autumns allows (c); F closer in one autumn only blocks (c) and gives at most (d), with the
  sentence 'gain in one autumn only'; S_y of opposite signs is reported and changes nothing; F
  further from zero in both autumns gives (b) if the refuted condition holds and otherwise follows
  the list. Where the table and the verdict mapping disagree, the verdict mapping governs. The D
  bias contrast E0 minus F is printed for each of the 10 seeds. The leave-one-farm-out range of C1
  and C2 is printed (counts and ranges only), as is a seed-split null of F (seeds 310 to 314
  against 315 to 319). B is a mean of absolute values and biases its intervals when an arm's
  monthly error is near zero, so the signed error difference is printed beside every B contrast.
- **Latency caveats.** The 1-day refit gap suits CAMS but not final ERA5, which arrives about 5
  days late, so a production version would use a 5-day gap or ERA5T. The 28-day window assumes the
  farms' metered power is available 1 day after each half-hour, as in experiment 795, and the
  write-up states the source of that latency.
- **K shares weather with D.** K is fresh only for the arms of this experiment, because the D months
  repeat experiments 791 and 795 and the reference arms' K scores are published. K is also printed
  restricted to valid times from 2026-11-15 00:00 as a descriptive row.
- **Not done by design.** No new data are downloaded, so no licence is accepted. The sources are
  those of experiments 791, 792, and 795 (CAMS from the Copernicus Atmosphere Monitoring Service,
  ERA5 from the Copernicus Climate Change Service, ENS from ECMWF open data), and the write-up lists
  their links and licences.

### Phases, stop lines, and verdict mapping

- **Phases, in order:** (1) the pre-fit interval-width measurement and the known-answer reloads of
  the A2 and E0 states, then commit h and the predicted verdict to this page (the phases script
  refuses phase 3 unless `h_committed.json` in the review folder names a commit that git shows
  contains a non-null h in this page); (2) the smoke test (one epoch per arm on the real device,
  scratch folder); (3) F and E0F; (4) scoring D for F, FB, E0F, and E0FB, and committing the D
  facts; (5) scoring K once for F, FB, E0F, and E0FB, and committing the K facts; (6) M, then MF;
  (7) scoring D, committing the D facts, then K, for M, MB, MF, and MFB. Scoring is CPU work and
  runs even when the GPU stop line has been reached. Each phase checks its review marker. If the
  stop line is reached after phase 3 has finished, M and MF are reported as not run and the
  verdict stands on F.
- **Verdict mapping (first match):**
    - (a0) `invalid`: leakage is found in any number the verdict uses, after scoring (a fit row
      inside its stopping window, or a scored input or correction window after the origin, found by
      the checks or by review). Leakage found only in M or MF rows marks those arms invalid, and the
      verdict stands on F.
    - (a) `inconclusive`: a known-answer control fails, a look-ahead assertion stops the run before
      any block is scored, fewer than 8 of 10 seeds finish for F or E0F at any refit, or the stop
      line is reached before F and E0F finish.
    - (b) `refuted`: E0 minus F on bias in D and E0 minus F on CRPS over Y both have their 95%
      intervals wholly below zero.
    - (b2) `not supported`: a K loss (C1 on K with its 97.5% interval wholly below zero) when
      criterion (a), criterion (b), or the condition of (e) holds, as in experiment 795.
    - (c) `supported`: criteria (a) and (b), the confirmatory condition, and the further
      conditions of the decision rule all hold, and C8's interval does not lie wholly below zero.
    - (d2) `not supported`, the E0F control: first, criterion (a) holds, E0F minus F on bias in D is
      under +0.5, and criterion (b) fails; or second, E0F minus F on bias in D has its 95% interval
      wholly below zero while criterion (a), criterion (b), or the condition of (e) holds. The
      verdict sentence says the gain over E0 comes from the second training stage, not from the
      pre-training. (d2) overrides (d) and (e) and does not override (a0), (a), (b), or (b2).
    - (d) `partly supported`: criterion (a) or criterion (b) holds. If C8's interval lies wholly
      below zero, the verdict is at most `partly supported`, the sentence says a trailing bias
      correction of E0 gets as much, and `production_status` stays `not-for-production`. C8 is
      printed for K as well.
    - (e) `small gain`: E0 minus F on bias is positive with an interval that excludes zero but is
      not above max(1.0, h), with no harm. Because (d) matches first, (e) is reachable only when
      neither criterion holds.
    - (f) `not supported`: otherwise.
- **The correction and the flag are reported, not decided.** The reference contrasts answer whether
  a trailing correction adds to the fine-tuned network and compare the routes. A finding on any of
  them goes in the take-home message and in `advice`.

### Advice followed and standing practices

- **Advice followed (experiments 795, 796, 797).** Compare any new level correction with E0B on the
  same rows (C8); score the correction over the whole year and on the 99th percentile tail, not on
  the autumn alone; keep ensemble forecasts as training inputs when the bands matter; expect a large
  November under-forecast whatever the arm. This plan departs from none of them.
- **Standing practices.** Monthly refits, cleaned data (the `substation_zero` flags enter through
  experiment 792's tables), models saved in the data folder, stored forecasts reused as controls,
  q01, q05, q95, and q99 coverage and pinball loss, the normalised MAE of the median in every metric
  table, training and stopping-window loss plots, a day-ahead and a 14-day forecast example, a
  per-phase time log, a "fits starting" line to the manager, the measured peak memory, the review
  gates, and the smoke test. The farms' series appear only as aggregates and as one labelled example
  with no dates (days counted from the run), whose label is drawn privately and never from a seed in
  the public repository. Every SVG is searched for farm names, identifiers, and calendar dates
  before commit.

### GPU and CPU estimate, memory, and stop lines

- **GPU.** F needs 160 fine-tunes of at most 8 epochs on the ENS rows (about 10 seconds each, 0.45
  GPU-process-hours), E0F the same (0.45), M 160 fits on both kinds of rows (about 45 seconds each,
  2.0), and MF 160 shorter fine-tunes (about 5 seconds each, 0.2), so 3.1 hours, and 3.15 with the
  known-answer and smoke fits. The plan is 3.2, warn the manager at 4 and stop at 5. One GPU
  process on the cores the manager assigns, with one BLAS thread, under `systemd-run --user` with
  `MemoryMax=12G`, using `.venv/bin/python` and `taskset`, on torch 2.15.0.
- **CPU.** About 2 CPU-process-hours for the checks and the scoring; warn at 3 and stop at 4.
  Scoring streams one refit at a time with an expected peak under 8 GB (about 700,000 rows per
  arm, 11 quantiles, seeds read one at a time).

### Plan review history

**2026-12-13, round 1: the Opus plan review failed the first version** with 4 blocking findings, 7
should-fix items, and 7 nits. The first version (commit `d130d45f2` on this branch) is kept in git
history, and its registered prediction and decision rule follow, verbatim.

- **Blocking findings, all applied above.** The extra-training-stage control E0F was optional and
  is now mandatory. The fit rows of F, M, and MF now end before the stopping window. The decision
  rule had sign errors, an unnamed block, and a verdict-deciding contrast at the reference level,
  and now uses one convention. F was never compared with E0B, and C8 now caps the verdict.
- **Should-fix items and nits, all applied above,** except that the placebo stays optional, as the
  manager's brief says.

First-version prediction:

> Written before any fit. B(arm, block) is the mean over the block's origin months of the absolute
> monthly mean error of the median, in points of capacity (experiment 795's statistic). From
> experiment 795, block D: E0 5.46, E0B 3.44, A2 1.69. (1) Fine-tuning pulls the network back
> toward E0: B(F, D) is 3.5 (2.0 to 5.0), so the contrast E0 minus F on D is +2.0 (0 to +3.5) and
> the contrast F minus A2 on bias is -1.8 (-3.0 to -0.5). (2) The contrast on the mean absolute
> error, E0 minus F, is +0.2 (-0.3 to +0.6), because experiments 275 and 430 found a gain of 0.55%
> and a loss of 0.30% for the same step on the older backtest. (3) CRPS of F minus CRPS of E0 over
> Y is +0.1 (-0.1 to +0.3), and A2 minus F is +0.4 (+0.2 to +0.6), because the fine-tune widens
> the bands. (4) B(FB, D) is 2.4 (1.2 to 3.6), a gain of about 1.1 over F that the correction adds
> because F still carries part of E0's level error. (5) B(M, D) is 4.5 (3.0 to 6.0) and M minus E0
> on bias is +1.0 (-0.5 to +2.5); MF is within 0.5 points of F on bias. (6) Predicted verdict:
> `partly supported`, most likely because F's bias against A2 fails the 1.0 point limit, or `not
> supported` if the fine-tune restores E0's bias entirely.

First-version decision rule:

> Written before any fit. The rows, the blocks (D, K, Y), the bootstrap, the inflation, the 28-day
> correction, and the harm guards are experiment 795's: daylight half-hours (sun at least 5
> degrees up) of the six metered solar farms on 00 UTC runs, leads 12 to 347.5 hours, refit age 0,
> origin months 2025-09 to 2026-11. D holds 2025-09, 2025-10, 2026-09, and 2026-10; K is 2026-11,
> scored once after the D facts are committed; Y is the 14 origin months 2025-09 to 2026-10
> without the 2026-06-17 to 2026-06-30 origins. Intervals resample four origin blocks per month,
> 20,000 resamples, seed 800, one set of draws for every arm, with deviations inflated by the
> square root of 4/3 (the uninflated interval is printed beside). Deciding contrasts at 97.5%:
> bias (B) and mean absolute error (MAE) of E0 minus F on D and K (C1), and CRPS of F minus E0 on
> Y (guard). Reference contrasts at 95%: A2 minus F on bias and CRPS (C2); E0B minus FB (C3); A2B
> minus FB (C4); F minus FB for what the correction adds (C5); F minus MF and E0 minus M (C6, C7).
> Smallest gain worth porting is 1.0 point of capacity on bias, because the fine-tuned network
> adds a second training stage and two data sources to the production retrain. MAE and CRPS carry
> a no-harm limit of -0.20 points on the point estimate (the arm may not be worse than the
> comparison by more than 0.20 points). Criterion (a): E0 minus F on bias is at least +1.0 on D
> with an interval that excludes zero, and E0 minus F on MAE and F minus E0 on CRPS (both signed
> so that positive is a gain) are at least -0.20. Criterion (b): A2 minus F on CRPS is at least
> +0.20 with an interval that excludes zero, and A2's B minus F's B on D is at least -1.0.

**2026-12-13, round 2: the Opus re-review found the round-1 blockers resolved and 1 new blocker**
(the copied case table of experiment 795 used that experiment's verdict letters, and the plan had no
K-loss rule), plus 5 should-fix items and 5 nits, all applied above: the verdict mapping governs
over the case table; a K loss after a gain on D gives `not supported`; the E0F cap gives `not
supported` unless criterion (b) holds; `refuted` names its blocks; the hypothesis claims a bias no
larger than E0B's; the detectable bar h is registered before phase 3; K is scored for F, FB, E0F,
and E0FB straight after the D facts; and the per-seed, sign, and K-prediction nits.

**2026-12-13, round 3: the Opus diff-only re-check found all 11 round-2 items resolved and 1 new
blocker, now applied.** Verdict (e) `small gain` reads "not above max(1.0, h)", so a larger
significant gain cannot get a worse verdict than a smaller one. The same round names the two E0F
outcomes as (d2), defines the K-loss condition of (b2) by criterion (a), criterion (b), or the
condition of (e), adds the verdict for leakage found only in M or MF rows, names the commit gate
for h in the phase list, and fixes the sign wording, the K scoring wording, and the front matter.

## Sources and licences

- **CAMS solar radiation time series**, from the Copernicus Atmosphere Monitoring Service's
  [Atmosphere Data
  Store](https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries), at
  15-minute resolution, under the [Copernicus
  licence](https://www.copernicus.eu/en/access-data/copyright-and-licences). The method is [Qu et
  al. (2017)](https://doi.org/10.1127/metz/2016/0781).
- **ERA5 hourly data on single levels**, from the Copernicus Climate Change Service
  ([Hersbach et al. (2020)](https://doi.org/10.1002/qj.3803), [dataset
  DOI](https://doi.org/10.24381/cds.adbb2d47)), under the [Copernicus
  licence](https://www.copernicus.eu/en/access-data/copyright-and-licences).
- **ECMWF ensemble forecasts (ENS)**, from the
  [ECMWF open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) service, under
  ECMWF's open data licence, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **The metered solar farms' power** is NGED data held in the private data store. It appears here
  only as aggregates over the six farms and in one anonymised example.
- **AdamW**, the optimiser, is that of [Loshchilov and Hutter
  (2019)](https://doi.org/10.48550/arXiv.1711.05101).

This experiment downloaded no new data and so accepted no new licence. The inputs are those of
experiments [791](../00791-solar-network-trained-on-cams-and-era5-autumn-bias/result.md),
[792](../00792-solar-network-extra-ens-weather-inputs/result.md), and
[795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md).

## Method

- **Architecture.** Every network is the mixture-density network of [experiment
  745](../00745-ens-interpolation-fast-path-for-shipping-models/result.md): two hidden layers of 64
  units, three Gaussian components around the physics-lite power (a closed-form photovoltaic power
  estimate), and 11 quantiles.
- **Inputs.** The 11 columns are irradiance, 2 m temperature, 10 m wind speed, relative humidity,
  precipitation, surface pressure, the physics-lite power, the Faiman cell temperature (the module
  temperature from the Faiman heat-balance formula), the sun's elevation, and the sine and cosine
  of its azimuth. Arm M adds a twelfth, a source flag (0 on a row of analysis weather, 1 on a row
  of ENS weather), fixed at 1 at forecast time.
- **No look-ahead.** Every scored row's ENS inputs come from its own 00 UTC run at or before the
  origin, and equal the 11 ENS columns of experiment 792's table byte for byte (largest
  difference 0.0). The corrected arms' 28-day window uses valid times at least 1 day before the
  origin and runs before the origin.
- **Arm F (the headline arm).** F starts from the stored best-epoch state of experiment 795's A2
  for the same refit and seed (trained on 15-minute CAMS irradiance and ERA5 weather), keeps A2's
  stored standardisation, and fine-tunes every weight on E0's fit rows (ENS rows with
  ensemble-mean inputs). The fine-tune uses a fresh AdamW with learning rate 2e-4 and weight decay
  1e-4, batch size 2048, at most 8 epochs, patience 2 epochs without a fall in the ENS-fed loss of
  the stopping window, keeping the best epoch, with at least one epoch always taken.
- **Arm E0F.** The same fine-tune as F's, from experiment 795's stored E0 state (the control for
  the extra training stage).
- **Arm M.** One network trained from scratch for 20 epochs on both kinds of rows with the source
  flag: the fit rows are the analysis rows and the ENS rows whose valid time is before the stopping
  window, and the stopping window holds the ENS rows of the following 61 days. The 12 inputs are
  standardised on the fit rows.
- **Arm MF.** M fine-tuned as F is, flag fixed at 1, on the ENS rows whose valid time lies in the
  365 days before the start of the stopping window.
- **Corrected arms (FB, E0FB, MB, MFB).** Experiment 795's multiplicative correction: the ratio of
  observed power to the arm's seed-averaged median over the farm's daylight half-hours in the 28
  days ending 1 day before the origin, clipped to 0.5 to 2.0, set to 1 under 50 daylight rows,
  applied to every quantile and the mixture mean, with the result capped at the capacity.
- **Training data and schedule.** There are 16 monthly refits from 2025-08-01 to 2026-11-01 and 10
  seeds (310 to 319) per family, so 160 fits each of F, E0F, M, and MF. At a refit the cut is the
  refit minus 1 day, the stopping window is the 61 days before the cut, and the fit rows are the
  rows whose valid time is before the stopping window and whose run is before the refit. The loss
  is the negative log-likelihood, and the optimiser AdamW, as in
  [experiment 782](../00782-solar-seasonal-bias-calendar-input-and-monthly-refits/result.md).
  Pre-training added no days of history: A2's rows are the same farm half-hours as E0's, with
  analysis weather in place of the forecast.
- **Fit time.** The fits took 2.71 GPU-process-hours. The plan set one GPU process with one thread
  of BLAS (basic linear algebra subprograms), under `systemd-run --user` with an 8 GB memory cap on
  cores 26 to 31 (the plan registered `MemoryMax=12G`, and the phases script set 8 GB).
- **Measurement.** The scored rows are the daylight half-hours (sun at least 5 degrees up) of the
  six metered solar farms on 00 UTC runs at leads of 12 to 347.5 hours, and the truth is each
  farm's observed power in points of its effective capacity. Block Y holds 680,326 rows and the 15
  origin months with K hold 706,499. The metrics are B, the MAE and CRPS of the median, the
  pinball losses at q01, q05, q95, and q99, and the share of observations above q99. Intervals
  resample four origin blocks per month, 20,000 resamples, seed 800, one set of draws for every
  arm, inflated by the square root of 4/3, at 97.5% for the three deciding contrasts and 95% for
  the others. The decision rule and the verdict mapping are the registered ones below, and the
  smallest gain worth porting was registered at 1.0 point of capacity on bias.

## Files

- `e00800_common.py` in
  `ml-experiments/00800-solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens/`: paths,
  arms, fine-tune settings, blocks, exit codes, and the run guards.
- `e00800_solar_fit.py`: the fit driver for F, E0F, M, and MF (loads a stored state, fine-tunes,
  writes quantile tables, histories, and states).
- `e00800_checks.py`: look-ahead, fit-row, known-answer, synthetic, guard, and verdict-mapping
  checks, and the stand-in dry run.
- `e00800_score.py`: the scoring, bootstrap, facts files, and the verdict.
- `e00800_phases.sh`: the chain of phases with their review gates.
- `post/e00800_charts.py`: draws the six figures and, with `--report`, prints every number of
  this page from the facts files, the loss histories, and the time log.
- `facts_dev.json`, `facts_confirm.json`, `facts_dev_second.json`, and `facts_confirm_second.json`
  in this folder: the printed numbers of the four scoring steps (first group D and K, second group
  D and K).
- Figures in this folder: `error-by-month.svg`, `contrasts.svg`, `error-by-lead-day.svg`,
  `training-loss.svg`, `example-forecast.svg`, and `per-seed-contrasts.svg`.
- Reused code, imported and not edited, from the folders of experiments 666, 742, 745, 782, 788,
  791, 792, and
  [795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md) (scoring,
  bootstrap, the correction, fit loop, and the observed-power loader).
- Data (never committed):
  `data/ml-experiments/00800-solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens/`.
  `fits/<arm>/refit=<date>_seed=<seed>.parquet` holds each fit's quantile table, with a `.json`
  loss history (`train`, `stop`, `stop_epoch0`, `best_epoch`, `epochs_run`, `last_train_time`) and a
  `.stamp.json`. `models/` holds the network states, `scores/` the facts files and
  `facts_power_check.json` (the pre-fit measurement of h), `known_answer/` the two reload checks,
  `checks.json` the check results, `time_log.csv` the per-job times, `logs/` the phase logs, and
  `review/` the review markers and `h_committed.json`.
- Data read: experiment 795's stored A2 and E0 states and forecast tables under
  `data/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/`, its
  analysis half-hours under `inputs/`, and experiment 792's ENS tables.
