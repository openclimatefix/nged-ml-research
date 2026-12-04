---
id: "00747"
slug: per-primary-band-width-factor-for-primary-substation-nn-v1
title: >-
  Does one band-width factor per Primary, fitted only on earlier months and the same at every
  lead, bring the quantile bands of Primary substation neural net v1 to their nominal coverage
  without making CRPS worse?
theme: calibration-and-uncertainty
also_relevant_to:
  - production-reference-and-best-guess
status: finished
kind: other
date: 2026-12-04
size: >-
  Medium. (1) It stores one table of calibrated quantiles per arm and the fitted factors, in this
  experiment's private data folder; no forecasting model is fitted. (2) More than one design is
  defensible (the factor can minimise CRPS or match the 90% band's coverage; one factor per
  Primary or one for all), so the plan fixes the arms and the rule before any score is read. (3)
  The scripts import the scoring code of experiments 668, 667, 704, and 521, whose callers are
  known. No serving path, degradation rule, or contract is touched. Reviews (manager's brief): an
  Opus plan review, an Opus code review and a second Opus review of the fixed code before the
  first scored run, an Opus write-up review, and an Opus prose review.
hypothesis: >-
  The quantile bands of Primary substation neural net v1 are too narrow at most Primaries by a
  roughly constant share at every lead, so one factor per Primary on the half-width of every band,
  fitted only on forecasts whose outcome was already observed, brings each band's coverage close
  to nominal without making the CRPS worse.
prediction: >-
  Written before any score is read. Scored rows: origin months 2025-12 to 2026-06 of experiment
  677's monthly refits of the step-5 network (the parent of v1), valid times before 2026-07-01.
  Sanity reproduction, not a prediction: the uncalibrated q05-to-q95 coverage there is 82% to 86%
  pooled, because experiment 677 printed 78.9% to 87.4% per origin month for the same months.
  P1. Arm K (the factor that minimises CRPS on earlier months) takes median factors of 1.03 to
  1.12 across the 16 Primaries, raises pooled q05-to-q95 coverage by 1 to 4 points, and changes
  CRPS by between -0.02 and +0.01 points of capacity. P2. Arm C (the factor that makes the 90% band
  cover 90% of earlier months) reaches 87% to 90% pooled coverage, and raises CRPS by +0.01 to
  +0.06 points of capacity, because experiment 688 found that the winter misses come mostly from
  error in the median, which widening cannot remove. P3. Under arm C the 50% band (q25 to q75)
  over-covers by more than the 98% band (q01 to q99) under-covers. P4. Per-Primary factors (arm K)
  beat one pooled factor (arm P) on CRPS by less than 0.01 points of capacity. P5. Coverage under
  arm C still varies by more than 5 points between origin months, because the shortfall is
  seasonal. P6. No arm adds a step at the weather-window edges or at the lead-day boundaries larger
  than 0.1 points of capacity.
decision_rule: >-
  Fixed before any score is read. ROWS. Experiment 704's rows, truth, and masks: each seed's native
  09:00 UTC forecast becomes the 12:00 UTC contract forecast, seeds 0, 1, and 2 are averaged level
  by level and sorted within the row (as production serves v1), the truth is cleaned power with the
  `substation_zero` half-hours dropped, D15 and D18 are cut before 2025-03-01, and no valid time on
  or after 2026-07-01 is fitted or scored (the 2026-10 file of arm `drop` is not read). The
  cleaning flags are applied identically to every arm and to U, so any look-ahead in them cannot
  favour an arm. ARMS. Every arm scales the half-width about the median, q' = q50 + f (q - q50), at
  all 11 levels, with one f per Primary (one for all Primaries in arm P), the same at every lead.
  Walk-forward arms K, C, and P: for origin month m, f is fitted on the rows whose valid time is
  before 00:00 UTC on the first day of m (known at the first origin of m, 12 hours later, under
  the 6-hour telemetry delay that experiment 668 assumes), from all earlier origins (an expanding
  window from 2025-11). Each fitting row is weighted so that every lead day carries equal weight
  per Primary, which removes the short-lead excess of the window's last origins. Grid: f from 0.80
  to 2.00 in steps of 0.005. Arm K takes the f with the lowest weighted mean CRPS; arm C the
  smallest f whose weighted q05-to-q95 coverage is at least 90%, capped at 2.00 (each capped
  Primary-month is counted and flagged); arm P the f with the lowest CRPS pooled over all
  Primaries. A Primary with fewer than 2,000 fitting rows takes arm P's f. Fixed arm CF: arm C's
  rule fitted once on the valid times before 2026-03-01 and applied unchanged to origin months
  2026-03 to 2026-06, as a bundle factor that is never refitted would be. Headline arm: C, because
  the question asks for nominal coverage. GATES. Coverage gate (pooled over the 16 Primaries and
  the scored months): coverage within 3 points of nominal for the q25-to-q75 (50%), q10-to-q90
  (80%), and q05-to-q95 (90%) bands, and within 1.5 points for the q01-to-q99 (98%) band; and
  q05-to-q95 coverage within 3 points of 90% at 12 or more of the 16 Primaries (each Primary's
  coverage is reported with its interval). CRPS gate (non-inferiority): the upper end of the
  two-sided 98.33% interval of the CRPS of the arm minus U is below M = 0.03 points of capacity
  (the margin of experiments 704 and 745, about 0.8% of the CRPS). Coverage-raise test: the lower
  end of the two-sided 98.33% interval of the arm's q05-to-q95 coverage minus U's is above zero.
  Intervals: a bootstrap of non-overlapping 14-day blocks of origin days, anchored at the first
  scored origin day, with the last partial block kept, 20,000 resamples. The level is set by a
  Bonferroni correction over the three gating CRPS contrasts, C1 = C minus U, C2 = K minus U, and
  C4 = CF minus U on 2026-03 to 2026-06; C3 = K minus P is descriptive and outside the correction.
  The month bootstrap of `studies.bootstrap` is reported beside each gating interval as a
  sensitivity. Power check: a gating contrast whose interval half-width is 0.03 or more is
  underpowered and its CRPS gate cannot pass. Step gate: for q05 and q95, the step statistic S of
  experiment 745, at the weather-window edges (excess over control clock times) and at the lead
  boundaries of 24, 72, and 168 hours, is at most f S(q) + |1 - f| S(q50) + 0.1 points of
  capacity, with f the arm's largest factor. Because f is constant in lead, the gate is close to a
  tautology and is kept as a check of the code. Fixed-factor gate: CF passes the CRPS gate (C4) and
  brings 2026-03 to 2026-06 pooled q05-to-q95 coverage within 3 points of 90%. Transfer gate, on
  the served arm's stored forecasts (experiment 704 arm `drop`, origin months 2026-02, 2026-04, and
  2026-06, with the walk-forward factors from the parent): pooled q05-to-q95 coverage within 3
  points of 90% (for arm K: above U's), and a CRPS change below +0.03 points of capacity as a point
  estimate (its interval is reported, and is wide on three months). Descriptive: factors fitted by
  the same rule on the served arm's own earlier months (2025-11 for 2026-02, and so on) against the
  parent's, per Primary, expected within 0.05 at 12 or more Primaries; coverage by lead band, every
  band expected within 4 points of 90% under arm C. VERDICT, first match: (1) `inconclusive` if C1
  and C2 are both underpowered; (2) `supported` if arm C passes the coverage, CRPS, step,
  fixed-factor, and transfer gates; (3) `partly supported` if arm C passes every gate except one
  of the per-Primary count, the fixed-factor gate, or the transfer gate (the page names it); (4)
  `small gain` if arm C fails the CRPS gate or the coverage gate, while arm K passes the CRPS gate,
  the coverage-raise test, the step gate, and the transfer gate; (5) `not supported` otherwise.
  RECOMMENDATION for production: arm C's rule if (2) or (3) holds, with the per-Primary factors
  refitted on all the parent's rows with valid times before 2026-07-01; arm K's rule, fitted the
  same way, if (4) holds; otherwise none. If CF fails while C passes, the recommendation is to
  refit the factor at every refit of the network, not to ship one factor for the year. Porting
  threshold: zero, because the factor adds one number per Primary to the bundle and one multiply to
  serving.
benchmark: >-
  The uncalibrated seed-mean forecasts of experiment 677's step 5 at monthly refits (arm
  `k1_5w_sp1`, seeds 0, 1, and 2) and of experiment 704's arm `drop` (the same network run without
  the two previous-day CAMS irradiance columns, which is the network v1 serves); climatology and
  the manual heuristic as scored by experiment 704.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  Coverage of the 50%, 80%, 90%, and 98% central bands; CRPS (twice the mean pinball loss over the
  11 levels, in points of capacity) and normalised MAE of the median; pinball loss and coverage at
  q01, q05, q95, and q99; band width; the median minus the mean forecast; the step statistic S of
  experiment 745 at the weather-window edges and the lead boundaries; all by Primary, metering
  group, lead day, and origin month.
verdict: inconclusive
best_arm: >-
  None. Arm U (the bands as served) had the lowest CRPS, 4.097 points of capacity; arm C (the
  headline) reached 87.7% q05-to-q95 coverage against U's 83.7%, with C1 (arm C minus U) +0.045,
  98.33% interval [-0.001, +0.100].
headline: >-
  One walk-forward factor per Primary on the band half-width raised q05-to-q95 coverage from 83.7%
  to 87.7%, but the 98% band stayed outside its tolerance. The CRPS point estimate got worse by
  0.045 points of capacity, and the CRPS intervals were too wide for the non-inferiority test. A
  factor never refitted made CRPS worse, with its 98.33% interval [+0.043, +0.175] excluding zero.
lessons: >-
  The coverage shortfall of the Primary bands changes from month to month (arm C's coverage ran
  from 82.3% to 93.4%), so a factor fitted on earlier months lags the coverage shortfall. With
  hindsight, the month's own factor would have lowered CRPS by 0.130 (post hoc, an in-sample
  bound). Pooled coverage is almost flat in lead, which is consistent with a constant-in-lead
  factor. D15 made up 69% of C2, the CRPS contrast of arm K (the CRPS-minimising factor) against U,
  almost all of D15's share from an unlogged three-week shift in March 2026 (post hoc). Arm C's
  factors fitted on v1's own months agreed within 0.05 with the factors fitted on v1's parent
  neural network at only 3 to 5 of the 16 Primaries.
take_home_message: >-
  Widening the demand forecast's bands at each of the 16 primary substations by a fixed factor
  learnt from earlier months made the bands contain the observed demand more often, but not as
  often as promised, and the probabilistic score got slightly worse, though not by more than chance
  could explain. A factor learnt once and never updated made the probabilistic score clearly worse;
  the central forecast is the same in every version. Production should not add a band-widening
  factor to Primary substation neural net v1.
advice:
  - >-
    Do not add a constant per-Primary band-width factor to Primary substation neural net v1; the
    walk-forward factor's CRPS point estimates were worse (C1 +0.045, C2 +0.033, intervals
    including zero) and a factor never refitted was worse with its interval excluding zero (C4
    +0.108).
  - >-
    Test whether a Primary band calibration that tracks month-to-month change beats an expanding
    window; only a hindsight bound exists so far (the month's own factor would have lowered CRPS
    by 0.130 points; audit, post hoc, in-sample).
  - >-
    Fit any Primary band calibration on the network it will be applied to; factors fitted on v1's
    parent and on v1 itself agreed within 0.05 at only 3 to 5 of 16 Primaries for arm C and 2 to 6
    for arm K (Checks).
  - >-
    Check D15 in March 2026 before trusting a pooled Primary contrast: an unlogged three-week shift
    there made D15 69% of C2 (audit, post hoc).
production_status: not-for-production
adopted_in: none
---

**This experiment asked whether widening the bands of the Primary demand forecast by one factor per
substation brings them to their stated coverage without making the forecast's score worse.** The
forecast is Primary substation neural net v1, which production serves for the 16 primary
substations ("Primaries"). Its 90% band, from the 5th to the 95th percentile, should contain the
observed demand nine times in ten. Each version of the forecast tested here (an "arm") multiplies
the distance of every quantile from the median by one factor per Primary, the same at every lead
time, fitted only on months whose outcome was already observed. The median, and so the mean
absolute error (MAE) of the median, is unchanged by construction.

**Status: finished. Verdict: inconclusive, by the pre-registered rule.** Widening each Primary's
bands by one factor brought the 90% band of the demand forecast from 83.7% to 87.7% coverage. The
continuous ranked probability score (CRPS), which scores the whole forecast distribution and where
smaller is better, got worse by 0.045 points of capacity as a point estimate (about 1.1%). The CRPS
intervals were too wide to show whether the score is worse by more than a 0.03-point margin. The
pre-registered decision rule therefore returns `inconclusive` and recommends no band-width factor
for Primary substation neural net v1. A factor fitted once and never refitted made CRPS worse with
an interval excluding zero. A factor fitted on earlier months over-widens the next month's bands at
some Primaries and under-widens them at others.

## Results

The five arms:

- **U:** the bands as served.
- **K:** one factor per Primary that minimised CRPS on earlier months.
- **C (headline):** the smallest factor per Primary that made the 90% band cover 90% of earlier
  months.
- **CF:** arm C's factor fitted once on months before March 2026 and never refitted.
- **P:** one factor for all 16 Primaries that minimised CRPS on earlier months.

CRPS is in points of capacity (percent of each Primary's capacity).

**Widening raised coverage by 1 to 6 points, but the 98% band stayed outside its tolerance and too
few Primaries came within 3 points of 90%, so the coverage gate failed.** Pooled over the 16
Primaries and origin months 2025-12 to 2026-06, the q05-to-q95 band covered 83.7% of the observed
half-hours under U, 87.1% under K, 87.7% under C, and 84.6% under P. Under arm C the 50% band
covered 48.9% (U 42.9%), the 80% band 78.0% (U 72.2%), and the 98% band 96.2% (U 95.1%). The 50%,
80%, and 90% bands are within their 3-point tolerance; the 98% band misses its 1.5-point tolerance
by 0.26 points. The coverage gate therefore fails. Arm C's q05-to-q95 coverage was within 3 points
of 90% at 8 of the 16 Primaries, against the 12 Primaries the gate needs.

**Per Primary, arm C's q05-to-q95 coverage ranged from 81.3% (D15) to 93.2% (D10).** The table's
Group column takes three values: the six signed-MW Primaries, whose telemetry records the direction
of power flow; the eight MVA-only (megavolt-ampere) Primaries, whose telemetry records apparent
power without a direction; and D15 and D18, whose history is short. The intervals come from
resampling 14-day blocks of origin days, as for the CRPS contrasts below.

| Primary | Group | U coverage (%) | Arm C coverage (%) and 98.33% interval |
|---|---|---|---|
| D2 | MVA-only | 84.8 | 89.2 [85.9, 92.4] |
| D3 | MVA-only | 88.0 | 86.1 [78.8, 91.0] |
| D4 | MVA-only | 82.3 | 90.6 [85.5, 94.7] |
| D5 | signed-MW | 70.7 | 84.3 [64.5, 99.2] |
| D8 | MVA-only | 90.0 | 90.7 [88.1, 93.2] |
| D9 | signed-MW | 82.9 | 88.4 [84.3, 92.1] |
| D10 | signed-MW | 88.4 | 93.2 [89.8, 96.0] |
| D11 | signed-MW | 82.9 | 88.3 [79.4, 94.4] |
| D12 | MVA-only | 88.4 | 84.2 [77.5, 90.4] |
| D14 | signed-MW | 85.3 | 92.1 [89.2, 94.6] |
| D15 | short history | 84.1 | 81.3 [64.2, 93.6] |
| D16 | signed-MW | 77.9 | 86.1 [72.4, 96.5] |
| D18 | short history | 89.4 | 90.2 [84.3, 94.2] |
| D19 | MVA-only | 82.0 | 86.4 [82.9, 89.8] |
| D21 | MVA-only | 83.7 | 89.5 [86.4, 91.8] |
| D22 | MVA-only | 79.1 | 81.8 [73.1, 89.5] |

![Coverage of each central band minus its nominal coverage, for arms U, K, C, and P](band_coverage.svg)

**The CRPS got worse under every per-Primary factor, but the intervals were too wide to tell whether
the CRPS is worse by more than the margin.** The CRPS gate passes an arm only if the upper end of
its interval is below +0.03 points of capacity, about 0.7% of U's CRPS of 4.097. The table gives
each planned contrast with its two-sided 98.33% interval from resampling 14-day blocks of origin
days.

| Contrast | CRPS change | Interval | Interval half-width | q05-to-q95 coverage change |
|---|---|---|---|---|
| C1: arm C minus U | +0.045 | [−0.001, +0.100] | 0.051 | +4.0 [+2.7, +5.1] |
| C2: arm K minus U | +0.033 | [−0.009, +0.086] | 0.047 | +3.3 [+2.2, +4.3] |
| C3: arm K minus P (descriptive) | +0.033 | [−0.019, +0.095] | 0.057 | +2.4 [+1.5, +3.5] |
| C4: arm CF minus U, 2026-03 to 2026-06 | +0.108 | [+0.043, +0.175] | 0.066 | +4.0 [+3.2, +5.0] |

- **C1 and C2 are underpowered.** The pre-registered power check marks a contrast underpowered when
  its interval half-width is 0.03 or more. Both half-widths are about 0.05, so neither contrast can
  pass the non-inferiority gate, and the decision rule's first branch returns `inconclusive`.
- **The factor fitted once and never refitted (arm CF) made CRPS worse**, by 0.108 points over March
  to June 2026, with its interval excluding zero. Arm CF's coverage of March to June 2026, 88.7%, is
  within the 3-point tolerance, so arm CF fails the fixed-factor gate, which tests CRPS and
  coverage, on CRPS alone.
- **On the forecasts production actually serves** (experiment 704's arm `drop`, origin months
  2026-02, 2026-04, and 2026-06), arm C reached 90.4% coverage but raised CRPS by +0.049 [+0.034,
  +0.063]. Arm K raised CRPS by +0.0303 [+0.005, +0.051]. Both arms therefore fail the transfer
  gate: arm C on CRPS, and arm K by 0.0003 over the "below +0.03" threshold. Those three months
  come from a different neural network from the parent neural network the factors were fitted on,
  so they are the transfer test, not the headline.
- **One pooled factor (arm P) left CRPS unchanged** (4.0971 against 4.0970) and raised coverage by
  only 0.9 points, so the per-Primary factors are what move both coverage and CRPS.

![CRPS contrasts with their 98.33% intervals](crps_contrasts.svg)

**The coverage shortfall changes from month to month, so a factor fitted on earlier months lags
behind the shortfall.** Arm C's coverage ran from 82.3% (2026-01) to 93.4% (2026-06), a range of 11
points. Arm C's factors grew from December to June: the median of arm C's factors across the
Primaries rose from 1.01 for December to 1.17 for June. A factor fitted on the months before a
narrow month is too small, and a factor fitted on the months before a wide month is too large, and
CRPS penalises both.

![q05-to-q95 coverage by origin month](coverage_by_month.svg)

![Arm C's factor per Primary and origin month](factors.svg)

**With hindsight, a factor fitted on the scored month itself would have lowered CRPS by 0.130
[0.069, 0.205] (post hoc).** Those hindsight factors differ from arm K's walk-forward factors by a
median of 0.10 to 0.17 per month.

**At D5 and D16, the expanding window carried the capped winter factors into spring (post hoc).**
The best factors for December and January sit at the 2.00 cap. The expanding window then carries
factors of 1.45 to 2.00 into February to June, when the best factor is about 0.94 to 1.18.

**One unlogged shift at D15 explains why arm K's CRPS was worse than predicted and worse than arm
P's (post hoc).** From 8 to 30 March 2026 the measured demand at D15 sat 40 to 80 points of capacity
above the median forecast, and no logged event covers the shift. Arm K's walk-forward fit had set
D15's factor to 0.80, the lowest factor on the grid, for March. D15 makes up 69% of C2, almost all
of D15's share from March. Without D15 in March, C2 is +0.006 [−0.015, +0.025], inside the
predicted −0.02 to +0.01, and C3 (arm K minus P) is +0.002 [−0.028, +0.026].

**Leaving out D15 in March does not change the verdict (post hoc).** C1 is still +0.017 [−0.009,
+0.039] and C4 is still +0.060 [+0.028, +0.093], so the exclusion does not rescue a widening factor,
and the pre-registered verdict stands.

**Pooled coverage is almost flat in lead time.** Under U the q05-to-q95 coverage falls from 85.6% on
lead day 0 to 83.2% on lead day 13; under arm C from 89.0% to 87.4%. The flat pooled profile is
consistent with a factor constant in lead, though the pooled profile does not show the shape is
right at each Primary.

![q05-to-q95 coverage by lead day](coverage_by_lead_day.svg)

**Coverage stayed low inside National Grid Electricity Distribution's (NGED's) logged load-shift
events and on cold winter nights.** Inside logged events, arm C covered only 76.6% (U 73.1%), and on
cold winter nights, as experiment 704 defines them, 78.6% (U 76.5%). Outside logged events, and at
least 7 days after a logged event, arm C covered 90.9% (U 87.1%). Arm C also raised CRPS there from
U's 4.027 to 4.099. NGED's logs may miss events, so the "outside events" rows may hold unlogged
events and the event rows undercount.

### Example forecasts

Each figure shades arm C's q05-to-q95 band in orange, draws the band as served in dashed blue, the
median in grey (the same under U and arm C), and the observed demand in black. Examples 1 and 2 are
typical forecasts from 2026-01 and 2026-06, chosen by the share of half-hours outside the served
band; examples 3 and 4 are the worst forecast, by the share of half-hours outside the served band,
at each of two different Primaries.

![Example 1, day ahead](example_1_day_ahead.svg)

![Example 1, 14 days](example_1_fourteen_day.svg)

![Example 2, day ahead](example_2_day_ahead.svg)

![Example 2, 14 days](example_2_fourteen_day.svg)

![Example 3, day ahead](example_3_day_ahead.svg)

![Example 3, 14 days](example_3_fourteen_day.svg)

![Example 4, day ahead](example_4_day_ahead.svg)

![Example 4, 14 days](example_4_fourteen_day.svg)

### Tails and curtailment cost

| Measure | U | K | C | P |
|---|---|---|---|---|
| Share at or below q01 (nominal 0.01) | 0.022 | 0.015 | 0.014 | 0.021 |
| Share at or below q05 (nominal 0.05) | 0.076 | 0.056 | 0.052 | 0.070 |
| Share at or below q95 (nominal 0.95) | 0.913 | 0.926 | 0.929 | 0.916 |
| Share at or below q99 (nominal 0.99) | 0.973 | 0.976 | 0.977 | 0.973 |
| Pinball loss at q01 | 0.252 | 0.245 | 0.247 | 0.257 |
| Pinball loss at q05 | 0.889 | 0.881 | 0.889 | 0.892 |
| Pinball loss at q95 | 1.113 | 1.191 | 1.203 | 1.115 |
| Pinball loss at q99 | 0.339 | 0.378 | 0.380 | 0.341 |
| Avoidable-curtailment cost, limit at 90% (£ million) | 9.80 | 9.68 | 9.79 | 10.03 |
| Avoidable-curtailment cost, limit at 50% (£ million) | 66.85 | 67.96 | 69.83 | 69.46 |

- **Widening left the lower-tail pinball loss about unchanged and raised the upper-tail loss.** The
  pinball loss at q95 and q99 rose by 7% to 12% under arms K and C, although the served band misses
  above q95 (8.7% of half-hours) more often than below q05 (7.6%).
- **The avoidable-curtailment cost of experiment 704 differs little between the arms, and has no
  interval.** At the 50% limit arm C is £3.0 million (4.5%) above U; at the 90% limit the arms lie
  within £0.35 million of each other. The cost is summed over the six signed-MW Primaries and origin
  months 2025-12 to 2026-06, with each Primary's limit at 90% or 50% of its largest flow before the
  scored period, as experiment 704 measures it.

### Predictions, scored

- **Sanity reproduction:** U covered 83.7%, inside the expected 82% to 86%.
- **P1, wrong on factors and CRPS, right on coverage:** arm K's median factors ran from 0.975 to
  1.17 (predicted 1.03 to 1.12) and raised coverage by 3.3 points (predicted 1 to 4), but changed
  CRPS by +0.033 (predicted −0.02 to +0.01).
- **P2, right:** arm C reached 87.7% (predicted 87% to 90%) and raised CRPS by +0.045 (predicted
  +0.01 to +0.06).
- **P3, wrong:** under arm C the 50% band still under-covers (48.9%, 1.1 points short) instead of
  over-covering, and by less than the 98% band (96.2%, 1.8 points short).
- **P4, wrong:** per-Primary factors (arm K) scored 0.033 worse than one pooled factor (arm P), not
  up to 0.01 better.
- **P5, right:** arm C's coverage varied by 11 points between origin months.
- **P6, right:** every step excess at the weather-window edges and lead boundaries was below 0.1
  points of capacity; the largest was arm CF's 0.098 at the 3-hourly window edges.

## Checks

- **Gates (all as pre-registered):** coverage bands FAIL, per-Primary count FAIL (8 of 16), C1 CRPS
  FAIL and underpowered, C2 CRPS FAIL and underpowered, K coverage raise pass, C step pass, K step
  pass, CF fixed-factor FAIL, C transfer FAIL, K transfer FAIL.
- **Coverage by lead band under arm C** was 89.0%, 88.5%, 87.8%, 87.4%, and 87.1% for lead days 0 to
  1, 1 to 3, 3 to 7, 7 to 10, and 10 to 14, so every lead-day range is within the 4 points of 90%
  the plan expected.
- **The median is unchanged:** normalised MAE of the median is 7.313 in every arm, and 6.809 on the
  served arm's rows.
- **Median minus mean:** −0.70 points of capacity pooled under U and −0.75 under arm C; the
  per-Primary values range from −4.78 (D15) to −0.11 (D3) under U and move by at most 0.48 under
  any arm.
- **A bootstrap that resamples whole origin months agrees** with the block bootstrap: C1 [−0.021,
  +0.131], C2 [−0.023, +0.115], C4 [+0.034, +0.197].
- **Factors fitted on the served arm's own earlier months disagree with the parent's:** within 0.05
  at 3 to 5 of the 16 Primaries per month for arm C and 2 to 6 for arm K, against the 12 expected,
  so the parent neural network is not a close stand-in for v1's band width.
- **Arm C's factor reached the 2.00 cap** at 4 Primary-months (D5 and D16, each in origin months
  2026-02 and 2026-03, and so also in arm CF), and no Primary fell back to the pooled factor.
- **Steps:** experiment 745's step statistic (the jump in a quantile at the weather-window edges and
  lead-day boundaries) was evaluated with the bound at the smallest and the largest applied factor,
  not only the largest. Arm CF's window-edge excess is larger than the other arms' because CF is
  scored on March to June only, against controls taken from all months.
- **Audit (Opus, after two audit triggers fired: P1's CRPS prediction failed, and the pooled arm P
  beat the per-Primary arm K).** The audit re-derived the headline scores, every contrast, and every
  applied factor from the stored forecasts with its own code, matching to 4 decimals, and refitted
  K and C for 8 Primary-months, matching exactly. The latest valid time in each fitting window is
  23:30 UTC on the last day of the previous month, so no fitting row looks ahead. No bug was found.
  Scored on the 7 levels that v1's 13 served levels share with the 11 stored levels, C1 and C2 grow
  to +0.061 and +0.047, because arms C and K lose most at q95 and q99. The audit report is in the
  private `briefs/` folder as `747_audit_report.md`.

## Method

### Arms

- **U (uncalibrated):** the seed-mean forecast as production serves it.
- **K:** one factor per Primary, the factor on the grid that gave the lowest CRPS on earlier months.
- **C (headline):** one factor per Primary, the smallest factor that made the q05-to-q95 band cover
  90% of earlier months.
- **CF:** arm C's rule fitted once on valid times before 2026-03-01 and applied unchanged to
  origin months 2026-03 to 2026-06, as a factor stored in the served model bundle would be.
- **P:** one factor for all 16 Primaries that minimised the pooled CRPS on earlier months.
- **References:** climatology and the manual heuristic, as experiment 704 scores them (pooled CRPS
  5.781 and 4.803).

### Rows and fitting

- **Forecasts:** experiment 677's monthly refits of the step-5 neural network (arm `k1_5w_sp1`, the
  parent of v1), seeds 0, 1, and 2 averaged level by level and sorted, with each seed's 09:00 UTC
  run served as the 12:00 UTC contract forecast, as in experiment 704. The transfer test reads
  experiment 704's arm `drop` (the neural network v1 serves) for 2026-02, 2026-04, and 2026-06.
- **Scored rows:** origin months 2025-12 to 2026-06, no valid time on or after 2026-07-01.
  Origin month 2025-11 is fitting history only.
- **Fitting window:** for origin month m, every row whose valid time is before 00:00 UTC on the
  first day of m, from origins since 2025-11, with each lead day given equal weight per Primary.
- **Grid:** 0.80 to 2.00 in steps of 0.005; arm K by a coarse-then-fine search of the convex CRPS
  curve, arm C by bisection on coverage.
- **Truth:** cleaned power with the `substation_zero` half-hours dropped, and D15 and D18 cut before
  2025-03-01. Rows without a cleaned truth per origin month (flagged by `substation_zero`, missing,
  or cut; the code does not count the `substation_zero` half-hours separately): 701 (2025-12), 0
  (2026-01), 141 (2026-02), 247 (2026-03), 1,315 (2026-04), 2,917 (2026-05), and 392 (2026-06).
- **Rows with both baselines:** as in experiment 704, only the rows where climatology and the
  manual heuristic both have a forecast are scored: 2,179,091 of the 2,198,447 rows with a finite
  truth and forecast. The audit found every contrast keeps its sign on all 2,198,447 rows.
- **Interval:** non-overlapping 14-day blocks of origin days (16 blocks; 9 for C4; 8 for the
  transfer contrasts), 20,000 resamples, at the 98.33% level that a Bonferroni correction over C1,
  C2, and C4 sets.
- **Compute:** CPU only, about 6 minutes, peak memory 8 GB.

### Standing practices

- **Followed:** cleaned data; the D15 and D18 cut; reuse of stored forecasts; monthly refits; tails,
  cold winter nights, the four load-shift scenarios of experiment 704 (all rows, inside logged
  events, the 7 days after an event, and outside events), and the curtailment cost; example
  forecasts of one day and of 14 days.
- **Not applicable:** saving fitted models and loss curves, because no forecasting model is fitted;
  the four-fold screen, because the whole scored period takes a few CPU-minutes.

### Known limits

- **The factors were fitted on the parent neural network, not on v1 itself,** and the factors from
  v1's own months disagree with the parent's at most Primaries.
- **The stored forecasts come from monthly refits.** A served model bundle used for longer than a
  month ages, and arm CF measures only part of that ageing, because its neural network is still
  refitted monthly.
- **The scored months stop at 2026-06,** so the July and August 2026 load transfers between
  Primaries, which experiment 683 found a fitted scale cannot follow, are outside the test.

## Files

- **Code:** `ml-experiments/00747-per-primary-band-width-factor-for-primary-substation-nn-v1/`:
  `e00747_calibrate.py` (fits the factors, writes the calibrated forecasts and every score table),
  `e00747_report.py` (prints every number on this page, the gates, and the verdict),
  `e00747_figures.py` (the figures), and `run.sh` (the memory-capped wrapper and the import path).
- **Imported code:** the scoring and row-building code of experiments 704, 668, 667, and 521, and
  the folders `run.sh` lists for their imports.
- **Data (private):** `data/ml-experiments/00747-per-primary-band-width-factor-for-primary-substation-nn-v1/`:
  `score/` (the factors, scores, contrasts, steps, and curtailment-cost tables), `predictions/`
  (the calibrated forecasts of every arm, in MW), and `logs/` (the run log and the printed report).
