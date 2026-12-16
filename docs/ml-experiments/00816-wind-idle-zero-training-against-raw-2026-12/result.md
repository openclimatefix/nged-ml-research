---
id: "00816"
slug: wind-idle-zero-training-against-raw-2026-12
title: >-
  Does training the wind network with idle half-hours set to zero change the share of raw readings
  that its 5-95% band holds, compared with training on raw power, at the same widening constant?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
status: finished
kind: other
size: >-
  Anything else, full tier. (1) Stores 222 fitted networks and their quantile tables, one mask file,
  and the scored report, all private under the data folder. (2) Two designs are defensible (set the
  idle target to zero, or drop the rows), and experiment 784 already refuted dropping, so the plan
  fixes arm Z, the widening rule, and the scoring targets before any score is read. (3) Callers:
  this
  folder's scripts, which import experiments 666, 742, 745, 784, 811, and 785 and `studies.*`. (4)
  Touches no serving path and no degradation rule. (5) Changes no contract. Reviews: the manager
  runs
  one Opus plan review and one Opus code review; a Sonnet smoke review and a Sonnet write-up review
  follow. The manager records the markers.
hypothesis: >-
  Experiment 811's wind network (arm R, trained on raw power) holds 93.3% of raw readings inside
  its widened 5-95% band, above the nominal 90%, and 95.1% of readings clipped at 0. The 1.8-point
  gap comes mostly from negative readings, which one farm reports on 5.9% of its held-out
  half-hours (2.1% pooled) and which sit below q05 for any widening constant, because every
  quantile is clamped at 0. H1: the same network trained with the flagged idle half-hours set to
  zero (arm Z, the experiment 784 mask rebuilt at each refit with no look-ahead) holds a share of
  raw readings inside its band that is closer to the nominal 90% than arm R's share, with each arm
  widened by its own constant k, set on the development months so that the band meets experiment
  811's two targets exactly (at least 91.5% of clipped readings inside, at most 0.8% above q99).
  H2: arm Z puts more raw readings above q99 than arm R at the same k, as in experiment 784 (2.1%
  against 1.5%).
prediction: >-
  Written before any score. From experiment 811's stored held-out report (`held_out_report.json`,
  read on 2026-12-16): arm R holds 90.5% of raw readings and 91.4% of clipped readings inside its
  unwidened band (quantile score 2.808), and 93.3% and 95.1% at k = 1.20 (quantile score 2.811).
  Arm R's interpolated k is about 1.20, so arm R lands about 3.3 points above 90% on raw readings,
  and that is the headroom the deciding contrast can use. H1 is predicted to fail or be small: the
  difference between the two arms' distances from 90% is within 0.5 points either way, because
  experiment 784 found arm Z and arm R equal in skill (-0.0128 [-0.0331, +0.0060] points of
  capacity on the cleaned-zero rows). H2 is predicted to hold: arm Z's share of raw readings above
  q99 at k = 1.00 is 0.2 to 0.8 points above arm R's 1.09%, so arm Z's interpolated k is above arm
  R's. On the cleaned-zero target, arm Z is predicted to hold 1 to 3 points more readings inside
  its band than arm R, by construction, since arm Z trains to that target. The prediction can fail
  in either direction.
decision_rule: >-
  Fixed before any score is read. Targets (three readings of the same half-hours): RAW is the
  stored reading divided by the refit's `new_mw`, unclipped; CLIPPED is RAW clipped at 0, which is
  experiment 811's verdict target; CLEANED-ZERO is experiment 784's target (flagged half-hours at or
  below the farm's idle-band 95% value set to 0, the `outage_suspected` half-hours dropped, every
  other reading kept), with the mask M_final fitted on all the data. M_final's ERA5 wind ends
  2026-12-05 23:00 UTC and the held-out rows run to 2026-12-14 08:00 UTC, so CLEANED-ZERO and the
  flagged and unflagged slices cover only half-hours up to 2026-12-05 23:00; the report states how
  many held-out rows that drops. RAW and CLIPPED cover every held-out row. The report states the
  share of raw readings below 0 in each farm and pooled (a floor under the share below q05 for both
  arms, at any k), the farm that holds the negative readings, and RAW coverage on the rows whose
  reading is at least 0 (an outcome-selected diagnostic that decides nothing). Arms. R is experiment
  811's arm WS (PCHIP inputs; development seeds 100 to 104 from experiment 784's stored networks,
  seeds 105 to 119 from experiment 811; held-out seeds 100 to 119 from experiment 811). Z is the
  same recipe with the training target of each flagged half-hour set to zero (experiment 784's arm
  Z; the flags of a refit are rule R0 fitted on the half-hours before the refit, stopping 5 days
  earlier, so the unflagged last 5 days before a refit train on their raw targets). Arm Z reuses
  experiment 784's stored development networks for seeds 100 to 104 and fits seeds 105 to 119 at
  the eight development refits and seeds 100 to 119 at the five held-out refits. Gates (all before
  any held-out number of arm Z is read). (G1) The refit gate: arm Z seed 100 at 2026-06-01
  reproduces experiment 784's stored table to 1e-4 MW. (G2) The empty-mask control: the fit code
  with an empty mask, seed 100 at 2026-06-01, reproduces experiment 811's arm WS table to 1e-4 MW,
  which shows that arm Z differs from arm R only by the mask. (G3) The read-out gate: experiment
  784's stored arm Z network, read at k = 1 and cap 1.0, reproduces its stored table to 1e-4 MW.
  (G4) The arm R reproduction gate: this experiment's read-out of arm R on the held-out rows
  reproduces experiment 811's stored pooled numbers (from `held_out_report.json`) at k = 1.20
  (95.1% of clipped readings inside the band, 93.3% of raw readings, 0.61% above q99, quantile
  score 2.811) and at k = 1.00 (91.4% of clipped readings, 90.5% of raw readings, 1.09% above q99,
  quantile score 2.808), to 1e-4. (G5) Leakage: every training case and every mask
  flag is before its refit. Any gate failing gives `invalid`. Deciding contrast. Each arm is
  widened by its own k, found on the eight development refits
  (valid times before 2026-07-01, 20 seeds, cap 1.025) by straight-line interpolation of the
  development table on experiment 811's grid (1.00 to 1.50 in steps of 0.05): the larger of the k
  that gives exactly 91.5% of clipped readings inside the band and the k that gives exactly 0.8%
  above q99. Interpolation removes the grid step, which at about 0.9 points of coverage per 0.05 of
  k is larger than the 0.5-point pass line. On the five held-out refits (2026-07-01 to 2026-11-01,
  valid times to 2026-12-14 08:00 UTC), the statistic is the distance of the share of RAW readings
  inside the 5-95% band from 90%, arm Z at its own k minus arm R at its own k, with a 95% interval
  from resampling whole weeks of valid time (2,000 resamples, both arms resampled together). A
  negative value means arm Z is closer to 90%. Reported and deciding nothing: the same statistic at
  matched k = 1.00 and at matched k = 1.20. Headroom rule. If arm R's own distance from 90% at the
  deciding setting is under 0.5 points, no arm can show a 0.5-point gain, and the verdict is
  `inconclusive` ("no headroom"). Power check. Before the held-out block opens, the report computes
  the deciding contrast on the development refits and prints its 95% interval. If the half-width
  of that interval exceeds 0.5 points, a difference of 0.5 points is not resolvable, and the verdict
  can be `supported` or `refuted` only if the held-out interval lies wholly beyond 0.5 points on
  the corresponding side of zero; otherwise it is `inconclusive`. Guards, all read for arm Z at its
  own k against arm R at its own k on the held-out block: (a) at most 1.0% of CLIPPED readings above
  q99, (b) at least 88% of CLIPPED readings inside the band in every lead band, (c) the quantile
  score on the RAW target (13 levels, points of capacity, as experiment 811 defines it) exceeds
  arm R's by at most 0.05 points, and (d) experiment 784's harm guard: the one-sided 95% upper
  bound of the harm of arm Z to the pooled q99 pinball loss on RAW readings is at most 0.05 points.
  Verdict map, in this order. `invalid` if a gate fails. `inconclusive` if the headroom rule
  applies. `refuted` if the deciding contrast is at least +0.5 points with an interval wholly
  above zero (subject to the power check). `not supported` if a guard fails, even where the
  contrast passes, because a guard is a harm limit; or if the interval is wholly above zero with a
  point estimate between 0 and +0.5 (arm Z is slightly further from 90%). `supported` if the
  contrast is at most -0.5 points with an interval wholly below zero (subject to the power check)
  and every guard holds. `small gain` if the interval is wholly below zero with a point estimate
  between -0.5 and 0 and every guard holds. `inconclusive` otherwise. The threshold is 0.5
  points because arm Z needs a new mask build and a monthly ERA5 download in production, and a
  smaller change does not pay for them. Also reported, deciding nothing: the shares inside, below
  q05, above q95, and above q99, the quantile score, and the median's absolute error, for each
  target and each arm at k = 1.00, k = 1.20, and its own k; pooled, by lead band, per farm, by
  month, and on the flagged and unflagged half-hours of M_final. The write-up says which of the
  three targets production should treat as the truth, with the reasons; that recommendation is
  advice and does not change the verdict. The held-out block is scored once.
benchmark: >-
  Arm R, experiment 811's arm WS, 20 seeds, on identical rows: the 289,569 held-out half-hours of
  experiment 811 (the row keys of the two arms are asserted equal).
row_set_id: >-
  Development: the half-hours of the 3 metered wind farms with valid times from 2025-11-01 to before
  2026-07-01 at the 8 refits of experiment 784's arm R. Held-out: valid times from 2026-07-01 to
  2026-12-14 08:00 UTC at the 5 refits 2026-07-01 to 2026-11-01, experiment 811's held-out rows.
  Not comparable with the leaderboard.
metric: >-
  Share of readings inside the 5-95% band, below q05, above q95, and above q99, and the quantile
  score over 13 levels (points of capacity), each against three targets, plus the median's mean
  absolute error and the pinball loss at q99 on raw readings.
verdict: refuted
best_arm: >-
  Arm R (training on raw power, widened by k = 1.197). It holds 93.29% of raw readings inside the
  5-95% band; arm Z (idle targets set to zero, k = 1.310) holds 94.35%.
headline: >-
  Setting the idle half-hours' training targets to zero did not bring the wind network's 5-95% band
  closer to the nominal 90% on raw readings. With each network widened by its own constant, arm Z
  held 94.35% of raw readings inside the band and arm R held 93.29%, so arm Z was further from 90%
  by +1.06 points [+0.71, +1.40]. All four guards held.
lessons: >-
  Arm Z puts more readings above its top quantile before widening (1.30% above q99 at k = 1.00
  against 1.09% for arm R), so the q99 rule gives it a wider band (k = 1.310 against 1.197), and
  the wider band holds more readings than needed. The gain that arm Z does have is on the
  cleaned-zero target, which it trains to: 92.1% inside the band at k = 1.00 against 84.7%.
take_home_message: >-
  Training the wind forecast with idle half-hours set to zero did not make its uncertainty bands
  better calibrated on the readings NGED meters: the bands held 94.4% of raw readings where the
  raw-power network's held 93.3%, and both are above the nominal 90%. The zero-target network
  needed a wider band to keep the top quantile honest, and it scored 0.03 points worse. Production's
  wind v1.0 bundle, trained on raw power, is unchanged by this result.
advice:
  - >-
    Keep training the wind network on raw power, because setting idle targets to zero left the band
    further from 90% on raw readings (+1.06 points [+0.71, +1.40]; C1).
  - >-
    Treat raw readings as the truth when scoring wind calibration, because they are what NGED
    meters, and report the cleaned-zero target beside them only as an analysis device (Results, the
    target paragraph).
  - >-
    Check the widening constant of any zero-target wind network, because at the three metered farms
    over five held-out months it needed 1.310 against 1.197, with 1.30% against 1.09% above q99 at
    k = 1.00 (H2).
production_status: not-for-production
adopted_in: none
code: ml-experiments/00816-wind-idle-zero-training-against-raw-2026-12/
---

**Training the wind network with idle half-hours set to zero (arm Z) did not improve its
calibration on raw readings; it made the band wider than needed.** Two pre-registered predictions
were wrong. First, we expected the two arms to land within 0.5 points of each other in distance
from the nominal 90% (hypothesis H1: arm Z is closer to 90%; the prediction was no or a small
difference), and arm Z landed +1.06 points further away. Second, we expected arm Z to hold 1 to 3
points more cleaned-zero readings inside the band than arm R, and it held 5.4 points more at each
arm's own k (7.4 points at k = 1.00). Hypothesis H2 (arm Z exceeds q99 more often, so needs a
wider band) held.
**Production's wind v1.0 bundle, which experiment 811 trained on raw power, is unchanged by this
result.**

**What we compared.** Three metered wind farms report near-zero, noisy power while their turbines
are idle. A wind-speed rule flags those idle half-hours. Arm R trains the neural network on the raw
readings; it is the network of [experiment
811](../00811-wind-v1-bundle-refit-2026-12/result.md) (a refit of the production wind v1.0 bundle
at 2026-12-01, its arm WS with PCHIP interpolation of the weather inputs). Arm Z is the same
network with the training target of each flagged half-hour set to
zero, using the flags that the rule gives from data available at each monthly refit. Both arms are
20 networks from different random starting points (seeds), averaged. Each arm's 5-95% band is
widened by a constant k, which multiplies the width of each of the three bell curves in the
network's output. The network's quantiles are also capped at 1.025 times the farm's capacity scale
(the cap). We set k for each arm on eight development months so that the band meets
experiment 811's two targets exactly: at least 91.5% of readings (clipped at 0) inside the band,
and at most 0.8% above the 99th percentile (q99). Lead bands split the forecast horizon by hours
ahead: 12 to 36, 36 to 84, 84 to 168, and
168 to 347.5 hours. The q99 pinball loss is the pinball loss of the 99th-percentile forecast alone.

**What we scored.** We scored five held-out months (July to November 2026, 289,569 half-hours),
once, against three readings of the same half-hours. **Raw** is the metered reading divided by the
farm's capacity scale, which production sees. **Clipped** is the raw reading with negative values
set to 0, which the verdict of experiment 811 used. **Cleaned-zero** is the target of [experiment
784](../00784-wind-idle-mask-monthly-refit-and-masked-training/result.md): flagged half-hours at or
below the farm's idle level set to 0, suspected outages dropped, and every other reading kept. The
cleaned-zero target
covers 283,191 rows, because the idle flags stop at 2026-12-05 23:00 UTC (5,328 later rows) and
1,050 suspected-outage rows are dropped. Smaller scores are better, and a calibrated 90% band
holds 90% of readings. The quantile score is the mean pinball loss over 13 levels, in points of
the farm's capacity scale.

**Verdict: refuted.** The deciding statistic (contrast C1) is the distance of the share of raw
readings inside
the band from 90%, arm Z minus arm R, each at its own k.

| | Arm R (raw power) | Arm Z (idle targets zero) |
|---|---|---|
| Own k | 1.197 | 1.310 |
| Raw readings inside the band | 93.29% | 94.35% |
| Distance from 90% | 3.29 points | 4.35 points |
| Above q99 (clipped readings) | 0.61% | 0.52% |
| Below q05 (clipped readings) | 1.27% | 0.36% |
| Quantile score on raw readings | 2.811 | 2.840 |

The deciding contrast is +1.06 points [+0.71, +1.40] (95% interval from resampling whole weeks),
so arm Z is further from 90%. The power check on the development months gave a half-width of 0.44
points, so a 0.5-point difference was resolvable. All four guards held: above q99 at most 1.0%
(0.52%), every lead band at least 88% inside (lowest 93.9%), quantile score at most 0.05 points
worse (+0.030), and the one-sided 95% upper bound of the harm to the q99 pinball loss at most 0.05
points (+0.007).

## Results

**At matched k, arm Z is also no closer to 90%.** At k = 1.20 for both arms, arm Z holds 93.55% of
raw readings and arm R holds 93.31% (Z minus R in distance from 90%: +0.24 points [+0.04, +0.45]).
At k = 1.00 for both, arm Z holds 91.68% and arm R holds 90.51% (+1.17 points; the interval
includes zero, because at k = 1.00 the two distances are not resolved: the development half-width
was 1.66 points).

**Arm Z needs more widening because it exceeds q99 more often.** At k = 1.00, 1.30% of arm Z's raw
readings exceed q99 against 1.09% for arm R (hypothesis H2 held). The q99 target is the binding
rule for both arms, so arm Z's k is 1.310 against 1.197, and its band holds more readings than
needed. This repeats the finding of experiment 784, the idle-mask study (2.1% against 1.5% above
q99 on other months).

| Target, at k = 1.00 | Arm R inside | Arm Z inside |
|---|---|---|
| Raw | 90.51% | 91.68% |
| Clipped | 91.42% | 93.56% |
| Cleaned-zero | 84.71% | 92.09% |

**Arm Z's real gain is on the cleaned-zero target, which it trains to.** At each arm's own k, arm Z
holds 95.76% of cleaned-zero readings inside the band and arm R holds 90.33%. On the flagged
half-hours, which are idle by the rule, arm Z holds 98.0% against arm R's 58.3%. On raw readings
the flagged half-hours stay at 85.1% (arm Z) and 85.4% (arm R), because the metered readings there
are noisy and mostly above zero. On unflagged half-hours arm Z holds 95.5% and arm R 94.3%, the
difference that widening explains.

**Calibration by farm and month (raw readings, own k).**

- **Farms.** Arm R holds 88.7% (W1), 94.4% (W3), and 97.1% (W2). Arm Z holds 89.8%, 95.5%, and
  98.1%. W1 is below 90% for both arms.
- **Negative readings.** 2.06% of all held-out readings are negative, all at W1 (5.93% of its
  half-hours). Every quantile is clamped at 0, so those readings sit below q05 for any k and either
  arm, which is why clipped coverage exceeds raw coverage (by 1.79 points for arm R and 2.04
  points for arm Z at their own k).
- **Months.** Arm R holds 93.1% (July), 95.7%, 94.4%, 89.9% (October), and 93.2% (November). Arm Z
  holds 94.3%, 96.1%, 95.0%, 91.7%, and 94.6%.

![A 7-day forecast of one farm from one run, arm R above arm Z](example_forecast.svg)

The chart shows normalised power for one farm (W1 to W3 label as in the chart title) from one run in
one held-out month. In each panel, k is the widening constant of that arm, the pale band is the
5-95% band between the q05 and q95 forecasts, the blue line is the median forecast, and the black
line is the metered reading. Both panels share the same vertical scale.

**Which target production should treat as the truth.** Raw readings, because they are the readings
that NGED
meters (a judgement, not a measured result). The cleaned-zero target is an analysis device: it
replaces measured idle noise with zero by a wind-speed rule, so a network trained to it scores
well on it by construction (92.1% against 84.7% at k = 1.00).

## Checks

- **Gates.** The refit gate (arm Z seed 100 at 2026-06-01 against the stored table of experiment
  784, the idle-mask study) and the
  empty-mask control (arm Z's code with no flags against the arm WS table of experiment 811, the
  wind v1.0 bundle refit) both differ by
  0.0 MW. The read-out gate differs by 4.5e-05 MW (limit 1e-4). Arm R's read-out reproduces
  the pooled held-out numbers of experiment 811 at k = 1.20 and 1.00, and the scored rows equal
  its 289,569 rows. Leakage: no training case or mask flag is after its refit.
- **Bugs.** No bug was found in the input data. Three bugs were found in the new code before the
  first quoted number and fixed: guard (d) compared arm Z with arm R at the wrong k (found by the
  code review), the stop-line check counted a fit's time twice (code review), and the gate that
  uses an empty mask skipped arm Z's sorting step (code review). One timed held-out fit was refused
  by the stamp check, because the code's option string had changed, so it was set aside and
  refitted with an identical result.
- **Cost.** 222 fits (2 gate, 120 development, 100 held-out; the 40 stored development networks of
  experiment 784 were reused), 3.1 GPU-process-hours against a stop line of 6.5. The plan's 3.6
  estimated 58 seconds a fit, and the fits averaged 51 seconds.
- **Tails.** Above q99: 0.52% (arm Z), 0.61% (arm R). Below q05 on clipped readings: 0.36% and
  1.27%. Median absolute error: 12.08 (arm Z) and 12.10 (arm R) points of capacity.

## Method

- **Recipe.** Experiment 811's arm WS: one pooled network over three farms, 10 ensemble weather
  summaries and three lead terms, three Gaussians, 40 epochs, stopping on the last 62 days before
  each refit, monthly refits, 20 seeds, cap 1.025. Arm Z changes only the target of flagged
  half-hours. The flags of a refit stop 5 days before it, so the last 5 days train on raw targets.
- **Blocks.** Development: eight refits, 2025-11-01 to 2026-06-01. Held-out: five refits,
  2026-07-01 to 2026-11-01, scored once.
- **Reuse.** Arm R: the stored networks of experiment 811 (development seeds 100 to 104 come from
  the arm R of experiment 784). Arm Z seeds 100 to 104 at the development refits: the stored arm Z
  of experiment 784.

## Caveats

- **Three farms and five months.** One farm (W1) holds all negative readings and is the only farm
  under 90%. The held-out months hold no winter month.
- **The verdict rule counts over-coverage as a miss.** Distance from 90% penalises a band that is
  too wide as much as one that is too narrow. Arm Z's extra width is not a harm in itself, which is
  why the four guards (none failed) are
  reported beside the contrast.
- **The idle flags are a wind-speed rule.** No hand-labelled idle spells exist to check them
  (experiment 784, the idle-mask study).

## Files

- `ml-experiments/00816-wind-idle-zero-training-against-raw-2026-12/`: `e00816_fit.py` (arm Z
  fits and gates), `e00816_report.py` (gates, choice of k, power check, held-out scoring),
  `e00816_masks.py` (the 2026-11-01 mask), `e00816_common.py`, `e00816_charts.py`,
  `e00816_smoke.sh`.
- Data (private): `data/ml-experiments/00816-wind-idle-zero-training-against-raw-2026-12/`: fits,
  networks, `held_out_report.json`, and the scored rows.
