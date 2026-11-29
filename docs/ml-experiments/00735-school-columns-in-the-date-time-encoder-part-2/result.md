---
id: "00735"
slug: school-columns-in-the-date-time-encoder-part-2
title: >-
  Does giving the date-time encoder of the step-5 demand neural network the school-holiday and
  coast-closeness columns, in all three training stages, lower the neural network's error around
  school holidays?
theme: demand-inputs
also_relevant_to:
  - production-reference-and-best-guess
status: finished
kind: other
protocol: demand-v2
size: >-
  Anything else. (1) The experiment stores about 96 fitted neural networks (4 arms, 8 monthly
  refits, 3 seeds), each with per-row forecasts and a re-pre-trained encoder, all private. (2) More
  than one design defensibly tests the hypothesis (columns in the encoder, in the mixer, or in
  both), so the plan fixes one design and names the others as not tested. (3) The experiment
  patches the pre-training code of experiments 574 and 677 and the runner of part 1, whose callers
  cannot be named without searching; it touches no serving path or degradation rule.
hypothesis: >-
  Part 1 gave the step-5 neural network the school-holiday columns at the mixer only, so the
  network could learn them only from the ENS rows after 2024-04-01, about 5 independent school
  holidays in the held-in months. The encoder pre-training rows start on 2019-09-17 (6 to 7
  years of school holidays, depending on the refit month). Giving the date-time encoder the
  school-holiday and coast-closeness columns in stage 1 (ERA5 and CAMS pre-training), and keeping
  them as encoder inputs in stages 2 and 3, lowers the neural network's CRPS in the weeks around
  school holidays at both metered groups. A school calendar moved 21 days later, and a coast
  closeness permuted between Primaries, give no such gain.
prediction: >-
  Written before any fit. CRPS, arm minus reference, in points of capacity (a point is 1% of a
  Primary's capacity), days 1 to 10, on the rows of the school windows (7 days before, the holiday
  block, and 7 days after) of the 8 held-in refit months. P1: the real-columns arm (SKE) minus the
  re-pre-trained control (R1) is -0.03 to -0.10 at the six signed-MW Primaries and at the eight
  MVA-only Primaries. P2: SKE minus its shifted-calendar twin (SKE-S21) is -0.02 to -0.08 at both
  groups. P3: SKE minus its permuted-coast twin (SKE-CP) is 0.00 to -0.05 at the 4 coastal
  Primaries (D2, D4, D9, and D19), with zero the likeliest value. P4: the change on all rows of
  the held-in months is within -0.01 to +0.01. P5: R1 minus R0 (the stored control) is within
  -0.05 to +0.05, the noise of re-pre-training. The likeliest miss is P1, because part 1's school
  columns scored +0.05 and +0.08 worse, and the extra pre-training years may not carry the
  Lincolnshire signal into the Primaries' demand. The likeliest verdict is `inconclusive`, because
  part 1's intervals on the same 8 months were 0.2 to 0.3 points wide, and this experiment scores
  the same 8 months with about 5 independent school holidays.
decision_rule: >-
  A contrast is a paired difference of CRPS (11-level quantile score, points of capacity) at days 1
  to 10 on the school-window rows of the 8 held-in refit months (2025-11 to 2026-06, valid times
  before 2026-07-01), averaged over seeds 0 to 2, with part 1's two-level bootstrap (20,000 draws:
  refit months, then seeds inside a month, then 7-day blocks of valid dates), read at 99% (95%
  Bonferroni over 5 readings: C1 and C2 at the six and at the eight, C3 at the 4 coastal Primaries).
  C1 is SKE minus R1, C2 is SKE minus SKE-S21, and C3 is SKE minus SKE-CP; the four new arms use
  identical stage 1 seeds and initialisations, so the three contrasts pair. A gain needs the
  interval wholly below zero, a point estimate of at most -0.02, a negative seed-mean difference in
  at least 6 of the 8 refit months, and a negative difference in at least 18 of the 24 fits. A
  reading wholly above zero is harm. Placebo readings, at 95% (SKE-S21 minus R1 and SKE-CP minus
  R1): a placebo fails when its interval lies wholly below zero. School claim at a group: C1 and C2
  are gains there, SKE-S21 minus R1 has not failed there, and the no-harm contrast (SKE minus R1 on
  all rows of the 8 held-in months) has a one-sided 95% upper bound of at most +0.02. Coast claim:
  C3 is a gain at the 4 coastal Primaries, SKE-CP minus R1 has not failed, the no-harm contrast has
  an upper bound of at most +0.02 in each group, and C3 at the 3 inland Primaries (D11, D10, and
  D22) does not move in the same direction beyond its own 95% interval. Verdict, first rule that
  applies: (1) `refuted` when C1 and C2 are both harm at the same group; (2) `supported` when the
  school claim holds at both groups and the coast claim holds; (3) `partly supported` when the
  school claim holds at one or both groups or the coast claim holds; (4) `small gain` when C1 or C3
  has an interval wholly below zero with a point estimate between 0 and -0.02; (5) `not supported`
  when the intervals of C1, C2 at both groups and of C3 lie inside -0.05 to +0.05; (6)
  `inconclusive` otherwise. SKE minus R0 (the stored control) is a descriptive reading that links
  the result to part 1. This experiment scores the same 8 months as part 1 and cannot return
  `supported` unless the effect is larger than the predicted range.
benchmark: >-
  R1 (the control re-pre-trained through this experiment's code with the unchanged 21 encoder
  columns), and R0, experiment 677's stored `k1_5w_sp1` forecasts (arm 9a of the step-5 chain), as
  a descriptive reference behind a replay gate; part 1's school-column arm S as a descriptive
  reference; the manual heuristic and climatology from experiment 677's joint pass.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS (headline) and normalised MAE of the median, in points of capacity, with the signed error of
  the median, q01, q05, q95, and q99 coverage and pinball loss, by holiday window, group, and
  Primary, at days 1 to 10 (headline) and in every demand-v2 lead band.
verdict: inconclusive
best_arm: >-
  None. No arm scored below the control R1 on the school windows at the six signed-MW Primaries or
  the eight MVA-only Primaries. The arm closest to its reference is SKE at the six signed-MW
  Primaries, +0.013 points of capacity worse than R1 (C1, 99% interval -0.058 to +0.122, 3 seeds, 8
  refit months). At the four coastal Primaries, a descriptive group, the shifted-calendar twin
  SKE-S21 scored 2.588 against 2.603 for R1 and 2.662 for SKE.
headline: >-
  The continuous ranked probability score (CRPS) of the quantile forecast of the step-5 demand
  neural network, in the weeks around school holidays, did not fall when its date-time encoder
  received the school-holiday and coast-closeness columns in all three training stages: the change
  is +0.013 points of capacity at the six signed-MW Primaries (99% interval -0.058 to +0.122) and
  +0.052 at the eight MVA-only Primaries (-0.047 to +0.169), where a positive number is worse. The
  real school calendar (SKE) scored +0.041 worse than the same columns with the calendar moved 21
  days later (SKE-S21; contrast C2) at the eight MVA-only Primaries (-0.085 to +0.200) and 0.010
  better at the six signed-MW Primaries (-0.081 to +0.084). The coast closeness made no difference
  at the four coastal Primaries (contrast C3 -0.004, -0.085 to +0.088). No planned interval lies
  wholly below or wholly above zero, so the verdict is `inconclusive`. The first weekend of a school
  holiday was among the windows that scored worst, +0.14 at the six signed-MW Primaries and +0.13 at
  the eight MVA-only Primaries against the control, as in part 1 (read after the scores were seen).
lessons: >-
  The experiment cannot say whether the school columns help in the date-time encoder, because the 8
  held-in refit months hold 4 to 5 independent school holidays and the 99% intervals of the planned
  readings are 0.17 to 0.29 points wide against effects of 0.01 to 0.05. The encoder does respond to
  the calendar. In stage 1 (pre-training on past weather estimates) the mean stored validation loss
  is 0.1975 with the real columns, 0.2117 without them (the control R1), and 0.2329 with the
  calendar shifted by 21 days, so the shifted calendar scored worse than no calendar. The coast
  closeness adds nothing in stage 1: the permuted-coast arm scores 0.1978. Re-running stage 1 with
  the same seed reproduced the stored control to 4e-7 points of CRPS, pooled over rows, so a
  contrast against R1 carries almost no re-pre-training noise on the control side (the largest
  difference on a single row is 0.036). The first weekend of a school holiday was among the worst
  windows again (+0.14 points at the six signed-MW Primaries and +0.13 at the eight MVA-only
  Primaries, against the control). It was the largest window for the contrast of SKE with R1 (C1) at
  the six signed-MW Primaries, and for the contrast of SKE with its shifted-calendar twin (C2) in
  every group. The C1 readings at single Primaries run from -0.27 at D15 (a short-history Primary
  reported beside the groups) to +0.29 at D19, and no Primary's interval excludes zero.
take_home_message: >-
  The substation demand forecast did not become more accurate around school holidays when its neural
  network was told which days are school holidays and how close each substation is to the coast, at
  the training stage where the neural network learns the calendar from 6 to 7 years of data. The
  error moved by +0.01 to +0.05 points of capacity (a point is 1% of a Primary substation's
  capacity), where a positive number is worse, and none of the planned readings can be told from
  zero. The first weekend of a school holiday was among the worst-scoring windows again (+0.13 to
  +0.14), as in part 1. A test that could see an effect this small would need several times more
  school holidays than the 4 to 5 in these 8 months.
advice:
  - >-
    Test a school-holiday input on far more than the 4 to 5 school holidays that 8 monthly refits
    hold, because the 99% intervals of the planned readings C1, C2, and C3 (SKE minus its control
    R1, minus its shifted-calendar twin, and minus its permuted-coast twin) are 0.17 to 0.29 points
    wide against effects of 0.01 to 0.05 points of capacity (the readings table in the Verdict
    section).
  - >-
    Score the first weekend of a school holiday as its own pre-registered window on months not yet
    scored, because both parts found the school columns among their worst there: +0.14 and +0.13
    points against the control R1 at the six signed-MW and the eight MVA-only Primaries here (the
    largest window for C1 at the six signed-MW Primaries and for C2, but not for C1 at the eight
    MVA-only Primaries, where 3 to 1 days before a holiday is +0.149) and +0.33 and +0.39 against
    the stored control R0 in part 1 (the first-weekend paragraph).
  - >-
    Expect to need far more school holidays before a CRPS gain from moving the school columns from
    the mixer to the date-time encoder can be told from zero: C1 is +0.013 and +0.052 points against
    R1 at the six signed-MW and eight MVA-only Primaries, with intervals that include zero (C1).
  - >-
    Read the stage 1 validation loss beside the CRPS of a calendar input, and run a shifted-calendar
    twin, because the shifted calendar raised the stage 1 loss to 0.2329 against 0.2117 for the
    control R1 and 0.1975 for the real calendar (the stage 1 item in Checks).
  - >-
    Treat a control re-run with the same seed and code as nearly exact: R1 reproduced experiment
    677's stored forecasts to 4e-7 points pooled over rows (at most 0.036 on a single row), so a
    contrast against R1 carries almost no re-pre-training noise on the control side (the Controls
    item in Checks).
production_status: not-for-production
adopted_in: none
---

**The neural network that forecasts demand at 16 Primary substations in Lincolnshire did not lower
its error around school holidays when told which days are school holidays and how close each Primary
is to the coast.** The experiment cannot say whether the inputs
help, harm, or change nothing. The error moved by +0.01 to +0.05 points of capacity (a point is 1%
of a Primary's capacity), where a positive number is worse, and every planned interval includes
zero. The first weekend of a school holiday was among the worst-scoring windows again (+0.13 to
+0.14), as it did in [part
1](../00735-coast-and-school-holiday-signals-in-the-step-5-network-part-1/result.md). A test that
could see an effect this small needs several times more school holidays than the 4 to 5 that the 8
refit months hold. The verdict is `inconclusive`.

**This experiment asked whether a neural network that forecasts the power drawn at 16 Primary
substations in Lincolnshire, up to 14 days ahead, forecasts better around school holidays if it is
told which days are school holidays and how close each substation is to the coast.** Part 1 gave
those inputs to the mixer, the final component of the neural network, and found no gain. Part 2
gives eight inputs per half-hour to the part of the neural network that reads the date and time, in
all three training stages, including the first stage that learns from 6 to 7 years of past weather
and calendar. We retrained the neural network once per refit month (eight monthly refits, 2025-11 to
2026-06) and per random seed (three seeds) for each of four variants, and scored the school holidays
and the 7 days on either side of each. The inputs did not lower the error: the change is +0.013
points of capacity at six substations and +0.052 at eight, where a point is 1% of a Primary's
capacity. Both intervals include zero.

## Verdict

**The verdict is `inconclusive`, by the sixth rule of the pre-registered decision rule (front
matter, `decision_rule`): none of the five planned readings has an interval wholly below zero, and
none has one wholly above zero.** Every reading below is the paired difference of CRPS (the
continuous ranked probability score of the 11-quantile forecast, in points of capacity, so a lower
score is better) between an arm and its reference. The rows are the school windows (the 7 days
before a school holiday, the holiday itself, and the 7 days after) of the 8 refit months 2025-11 to
2026-06, at days 1 to 10 ahead, pooled over three seeds. Intervals are 99% (95% with a Bonferroni
correction for five readings) from a two-level bootstrap over refit months, seeds, and 7-day blocks
of valid dates, with 20,000 draws.

**Four variants of the step-5 neural network were trained, and three contrasts each isolate one
input.** The step-5 neural network is the candidate demand neural network of [experiment
677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md) (a weather
encoder, a date-time encoder, a lag encoder, an 8-number embedding per Primary, and a mixer that
outputs 11 quantiles).

- **R1, the control:** the neural network with its 21 date-time columns and nothing added, retrained
  in every stage through this experiment's code.
- **SKE, school and coast columns in the date-time encoder:** R1 plus eight columns in all three
  stages. Three columns (S1 to S3) say whether the date is in a school holiday, in the first weekend
  of one, or in a block of at most 10 days (a half-term). Five columns (K1 to K5) hold the coast
  closeness `c = exp(-d / 5 km)` of the Primary (`d` is its distance to the coast), `c` times each
  of the first two school columns, `c` times a bank-holiday flag, and `c` times a weekend flag.
- **SKE-S21, the placebo for the school signal:** SKE with the school calendar shifted 21 days
  later, so that the value for date t is read from t minus 21 days, in the school columns and in the
  two school products.
- **SKE-CP, the placebo for the coast signal:** SKE with the coast closeness permuted between
  Primaries in all five coast columns.

**The Primary groups are the six signed-MW Primaries, the eight MVA-only Primaries, and the four
coastal Primaries.** The six signed-MW Primaries (D5, D9, D10, D11, D14, and D16) are metered in
megawatts (MW) and can export power. The eight MVA-only Primaries (D2, D3, D4, D8, D12, D19, D21,
and D22) are metered in megavolt-amperes (MVA) with reactive power assumed zero. The four coastal
Primaries are within 3 km of the coast (D9, D2, D4, and D19), and the three inland Primaries (D11,
D10, and D22) are the placebo group for the coast contrast. D15 and D18 are reported beside the
groups and counted in none.

| Reading | Arm minus reference | Six signed-MW | Eight MVA-only | Four coastal |
|---|---|---|---|---|
| C1 | SKE minus R1 | +0.013 (-0.058 to +0.122) | +0.052 (-0.047 to +0.169) | +0.058 (-0.105 to +0.250), 95% |
| C2 | SKE minus SKE-S21 | -0.010 (-0.081 to +0.084) | +0.041 (-0.085 to +0.200) | +0.074 (-0.125 to +0.372), 95% |
| C3 | SKE minus SKE-CP | not read | not read | -0.004 (-0.085 to +0.088) |
| Placebo | SKE-S21 minus R1 | +0.023 (-0.040 to +0.099) | +0.011 (-0.066 to +0.091) | not read |
| Placebo | SKE-CP minus R1 | not read | not read | +0.062 (-0.084 to +0.240) |

**The three placebo intervals (95%) include zero, and the real columns did not score reliably better
than their placebos.** C3 at the three inland Primaries also includes zero, -0.029 (-0.176 to
+0.105). The coastal-group entries for C1 and C2 are descriptive 95% readings. The plan reads C1 and
C2 at the six signed-MW and the eight MVA-only Primaries only. At the four coastal Primaries the
shifted-calendar twin SKE-S21 scored lower (better) than both SKE and R1, 2.588 against 2.662 and
2.603, a descriptive reading whose C2 interval (-0.125 to +0.372) includes zero.

**On all rows of the 8 months, no group meets the plan's no-harm bound of +0.02.** SKE minus R1 is
+0.011 at the six (one-sided 95% upper bound +0.068), +0.017 at the eight (+0.065), and -0.013 at
all 16 Primaries (+0.029). The all-16 figure is below both group figures because the 16 Primaries
include D15 and D18, which are in neither group. D15, a short-history Primary, scores 0.431 points
lower with SKE than with R1 on all rows (13.264 against 13.695). On ordinary days (outside every
window) SKE minus R1 is -0.035 at all 16 Primaries (95% interval -0.120 to +0.029).

| Mean CRPS (mean absolute error of the median), school windows | R1 | SKE | SKE-S21 | SKE-CP | Manual heuristic | Climatology |
|---|---|---|---|---|---|---|
| Six signed-MW | 3.300 (5.587) | 3.313 (5.599) | 3.323 (5.614) | 3.355 (5.689) | 4.235 (7.249) | 4.718 (8.224) |
| Eight MVA-only | 3.733 (6.652) | 3.785 (6.756) | 3.744 (6.687) | 3.767 (6.737) | 4.684 (8.230) | 5.531 (10.161) |
| Four coastal | 2.603 (4.637) | 2.662 (4.712) | 2.588 (4.619) | 2.666 (4.732) | 3.635 (6.151) | 3.802 (6.621) |

**The first weekend of a school holiday was among the worst-scoring windows, again.** On the 7% of
school-window rows that fall on the first Saturday and Sunday of a holiday, SKE minus R1 is +0.142
at the six (95% interval -0.080 to +0.344) and +0.130 at the eight (-0.115 to +0.299), against +0.33
and +0.39 for part 1's mixer columns. SKE minus SKE-S21 on those rows is +0.163 at all 16 Primaries
(+0.029 to +0.296) and +0.459 at the four coastal Primaries (+0.000 to +0.942). These intervals are
descriptive readings of the scorer (from its single bootstrap run, which also drew the windows
figure). The interval at all 16 Primaries excludes zero, but it is not one of the five planned
readings.

**The first weekend is not the largest window everywhere.** It is the largest window for C1 at the
six, and for C2 at the six, the eight, and the four coastal Primaries. At the eight, C1 for the 3 to
1 days before a holiday is larger (+0.149 against +0.130), and the 3-to-1-days-before window is also
the larger one for C1 at the four coastal Primaries (+0.334 against +0.283). The first-weekend
windows were read after the scores were seen and are not corrected for seven windows and four
groups, so they decide nothing. The same pattern in part 1 and part 2 makes the first weekend the
lead for a pre-registered test.

**The pre-registered fields were fixed before any fit and have not changed since.** The fields are
those of the plan as revised after the Sonnet plan review (commit 11dbf0349, "triage the plan
review"); the hypothesis was edited once more before the first fit, to say that rows start on
2019-09-17.

**Three of the five predictions missed and two held; P5 held trivially, because the control
reproduced the stored forecasts to 4e-7 points.** P1 (SKE minus R1 of -0.03 to -0.10) missed at both
groups, because the readings are +0.013 and +0.052. P2 (SKE minus SKE-S21 of -0.02 to -0.08) missed:
-0.010 at the six is smaller than the range and +0.041 at the eight has the wrong sign. P3 (SKE
minus SKE-CP of 0.00 to -0.05, zero likeliest) held at -0.004. P4 (all rows within -0.01 to +0.01)
missed at the six (+0.011) and the eight (+0.017). P5 (R1 minus R0 within -0.05 to +0.05) held at
0.000. The predicted verdict, `inconclusive`, held.

**The verdict would change only for a gain that is about as large as the whole predicted range, or
for far narrower intervals.** A gain at the six needs a point estimate of at most -0.02 and an
interval wholly below zero. With C1's half-width of 0.09 that means an estimate near -0.09, at the
bottom of the predicted range. The verdict would become `not supported` (the fifth rule) only if all
five intervals lay inside -0.05 to +0.05. The five intervals are 0.17 to 0.29 wide, so each must
narrow to 0.10 or less, which takes about 3 to 8 times as many independent school holidays if the
width falls with their square root. That figure is a lower bound, because an interval inside -0.05
to +0.05 must also be centred there, and the C1 estimate at the eight (+0.052) already lies outside
that range. The experiment cannot rule out an effect of 0.05 points in either direction.

**A pre-registered test of the first weekend alone, on school holidays scored for the first time
(the months from 2026-11 onward), is a smaller and sharper question than a repeat of C1.** The
inputs reach the neural network, because the stage 1 validation loss responds to the calendar (see
the stage 1 item in Checks). The scored school windows nevertheless show no gain from them. The
result cannot say whether the school columns help, harm, or do nothing, and the result does not
argue for adopting the school columns. The large first-weekend errors in part 1 and part 2 (figures
in the first-weekend paragraphs above) are the reason to test that window alone.

## Figures

![The planned readings with their intervals and the predicted ranges](headline.svg)

![SKE minus R1 and SKE minus SKE-S21 by school window](windows.svg)

![C1 for each Primary](per_primary.svg)

![Day-ahead forecasts of R1 and SKE at Primary D9 in two school holidays](day_ahead.svg)

![The 14-day forecast of R1 and SKE from one origin at Primary D9](horizon.svg)

![Training and validation loss against epoch for the four arms](losses.svg)

The forecast examples show Primary D9, the Primary nearest the coast, chosen before its forecasts
were drawn. The losses figure shows fold 2026-01 and seed 0.

## Checks

- **Median forecast minus mean forecast, per Primary.** The mean forecast is the mean of the
  quantile forecast, computed by the midpoint rule over the 11 levels. The median is below the mean
  at every Primary in every arm, by 0.06 to 1.6 points of capacity at 15 Primaries and by 5.1 to 5.5
  at D15 (the short-history Primary). SKE minus R1 changes this gap by +0.030 points on average, and
  by more than 0.05 at five Primaries: D12 +0.267, D15 -0.113, D4 +0.062, D19 +0.062, and D8 +0.053.
  D4, D8, D12, and D19 are in the eight, the larger of the two planned groups for C1, so skew in
  SKE's forecast may contribute to C1 there. The experiment did not test that.
- **Error of the median beside every CRPS contrast.** The mean absolute error of the median, in
  points of capacity, is stored in the scored cells. The error of the mean forecast is not stored.
  The CRPS contrast and the contrast of the median's absolute error agree in direction in all nine
  readings: C1 six +0.013 against +0.013, C1 eight +0.052 against +0.105, C2 six -0.010 against
  -0.015, C2 eight +0.041 against +0.069, C3 -0.004 against -0.020, inland C3 -0.029 against -0.060,
  and the three placebos +0.023, +0.011, and +0.062 against +0.028, +0.035, and +0.095. No interval
  of the error of the median excludes zero in any of the nine.
- **The plan names seven audit triggers, and four did not fire.** Trigger 1 (a control fails) did
  not fire: the three placebo intervals include zero, R1 reproduces the stored control, and the
  replay gate passed. Trigger 3 (CRPS and error of the median disagree) did not fire. Trigger 6
  (interval width differs by more than a factor of 2 from the sister experiment) did not fire: the
  widths are 0.80 to 1.13 times part 1's. Trigger 7 (a later experiment depends on the result) did
  not fire, because a search of `docs/`, `ml-experiments/`, and `studies/` for this experiment's
  folder name found no other page that cites the result.
- **Triggers 2, 4, and 5 fired, and none changes the verdict.** Trigger 2 (a result contradicts its
  prediction) fired for P1 and P2, and the explanation tests are below. Trigger 4 (leaving one
  Primary out flips the sign or the verdict) fired for the sign of 3 of 32 readings (below), and the
  verdict stays `inconclusive` in all 32. The 32 readings are C1 and C2 at the six and at the eight
  and C3 at the four coastal Primaries, each recomputed with one of its Primaries left out (6 + 8 +
  6 + 8 + 4). Trigger 5 (a nested arm beats the arm that contains it) fired at the point estimate:
  R1 has fewer inputs than SKE and scores 0.013 and 0.052 lower, with intervals that include zero.
  The post hoc first-weekend explanation of trigger 2 is recorded below, the sign flips of trigger 4
  are within 0.02 of zero and change no verdict, and the R1-beats-SKE point estimate of trigger 5
  has an interval that includes zero.
- **A fresh Sonnet audit re-derived all five planned contrasts and agreed.** The audit used the raw
  stored forecasts, its own code, and its own bootstrap (20,000 draws). It reproduced every point
  estimate to 3 decimals (interval ends within 0.004), confirmed rule 6 (`inconclusive`), and found
  identical row keys in all arms (7,785,540 scored rows of 7,805,952), no crossing quantiles,
  correct group membership, placebo columns as intended, and no valid time on or after 2026-07-01.
  The private audit report is `data/ml-experiments/briefs/e735b_audit.md`.
- **"About 5 independent school holidays" is generous.** The October 2025 holiday is only partly
  scored (forecasts start on 2025-11-01, so it has no first weekend), and four first weekends are
  scored. Per holiday, C1 spans -0.042 to +0.053 at the six and -0.033 to +0.115 at the eight.
- **Weighting each of the 11 quantile levels by the width of the probability band it represents,
  instead of equally, leaves the conclusions unchanged.** C1 is +0.012 and +0.064, C2 is -0.013
  and +0.049, and C3 is -0.007, all spanning zero.
- **Trigger 2, explanation tested: the first weekend explains most of C1 at the six and little of it
  at the eight.** The first weekend is 7% of the school-window rows, so at +0.142 and +0.130 it
  contributes about +0.010 and +0.009 points. Without the first weekend C1 is +0.003 at the six (95%
  interval -0.051 to +0.082) and +0.046 at the eight (-0.032 to +0.135). C2 without the first
  weekend is -0.024 at the six (-0.071 to +0.038, negative in 6 of 8 refit months) and +0.032 at the
  eight (-0.068 to +0.150). All the readings in this item are post hoc, from separate bootstrap
  runs, so their intervals differ slightly from the descriptive first-weekend intervals above, and
  P1 and P2 still miss.
- **Triggers 4 and 5, leave-one-Primary-out.** Each group's contrast was recomputed 32 times,
  leaving out one Primary each time, with the 99% interval and 20,000 draws. Of the 32 intervals, 0
  excluded zero, 0 were gains by the plan's four conditions, and 3 were sign flips, so the verdict
  rules give `inconclusive`. The sign flips are C2 at the six without D5 (+0.006, from -0.010) or
  without D11 (+0.005), and C3 without D19 (+0.005, from -0.004), all within 0.02 of zero. C1 at the
  eight without D19 falls from +0.052 to +0.018, and D19 has the largest C1 (+0.289), more than
  twice the median of the 16 per-Primary readings (+0.012). That reading prompted this check. The 16
  per-Primary readings of C1 range from -0.273 at D15 to +0.289 at D19, 6 are negative, and no 95%
  interval excludes zero: D4 -0.135 and D22 -0.087 are the most negative of the 14 counted
  Primaries, and D12 +0.206 and D8 +0.117 the most positive after D19.
- **Controls.** R1 reproduces experiment 677's stored forecasts (the reference R0). Over all
  7,785,540 scored rows the pooled CRPS difference is -4.2e-7 points, and the largest difference in
  any of the 179,466 cells (Primary, local date, lead day) is 2.6e-3 points. Per window and group,
  R1 minus R0 is at most 9.4e-6 points of CRPS (1.8e-5 for the error of the median), so P5 held
  trivially. R1 matches R0 to 4e-7 pooled and not exactly: at row level R1's median differs from
  R0's by more than 0.001 points on 33,924 of 7.8 million rows (0.4%), by up to 0.036 on 8 rows,
  mostly in 2026-03 seed 0. The replay gate (part 1's R0 pipeline in 2026-03, seeds 0 to 2, against
  experiment 677's stored forecasts) found a largest quantile difference of 2.1e-6 of capacity
  against a tolerance of 5e-4, with no row present in one set only.
- **Stage 1 validation loss shows the encoder responds to the calendar.** The mean stored validation
  loss (negative log-likelihood of the mixture, on the validation rows of each stage, averaged over
  the 24 fits) is 0.1975 for SKE, 0.2117 for R1, 0.2329 for SKE-S21, and 0.1978 for SKE-CP in stage
  1; 0.3430, 0.3490, 0.3553, and 0.3405 in stage 2; and 0.3705, 0.3789, 0.3847, and 0.3690 in stage
  3. In stage 1 the real calendar lowered the loss, the calendar shifted by 21 days raised it, and
  the permuted coast left it almost unchanged (0.1978 against 0.1975). The loss readings are
  descriptive and use all validation rows, not the school windows. Stage 3 stores the weights of its
  first epoch, the best validation epoch, in 15 to 17 of 24 fits per arm.
- **Tails.** All arms are too narrow in the tails on the school windows: of the actual values, 3.4%
  to 3.6% fall below q01 (nominal 1%), 8.3% to 8.7% below q05 (5%), and 89% to 90% below q95 (95%)
  at the six, and 2.9% to 3.2% below q01 and 92% to 93% below q95 at the eight. SKE moves the share
  below q05 by +0.004 at the six and +0.007 at the eight against R1. At the four coastal Primaries
  the signed error of the median on school windows is +0.06 for R1, +0.83 for SKE, +0.53 for
  SKE-S21, and +0.71 for SKE-CP, so every arm with the extra columns over-forecasts there, real or
  placebo.
- **The every-stage gate.** Every one of the 288 gate files (four arms, three stages, 8 months,
  three seeds) shows the eight columns, equal to the expected values, in the encoder input of the
  row, the day lag, and the week lag. On the row path of the training batch each column is
  non-constant and each school column holds both 0 and 1. R1 shows none of the columns. The check
  also asserts that SKE-S21's school columns differ from SKE's on at least 5% of rows, and that
  SKE-CP's coast columns differ at 14 or more of 16 Primaries. Each cell below is the range over the
  24 fits, read on the training batch.

| Arm | Stage | Encoder input columns | New columns seen | School columns, share of ones | Coast columns, distinct values |
|---|---|---|---|---|---|
| R1 | 1 | 29 | none, on all 3 paths | not applicable | not applicable |
| R1 | 2 | 29 | none, on all 3 paths | not applicable | not applicable |
| R1 | 3 | 29 | none, on all 3 paths | not applicable | not applicable |
| SKE | 1 | 37 | 8, on all 3 paths | 0.022 to 0.304 | 13 to 16 |
| SKE | 2 | 37 | 8, on all 3 paths | 0.019 to 0.323 | 13 to 16 |
| SKE | 3 | 37 | 8, on all 3 paths | 0.020 to 0.323 | 14 to 16 |
| SKE-S21 | 1 | 37 | 8, on all 3 paths | 0.024 to 0.321 | 13 to 16 |
| SKE-S21 | 2 | 37 | 8, on all 3 paths | 0.023 to 0.327 | 13 to 16 |
| SKE-S21 | 3 | 37 | 8, on all 3 paths | 0.023 to 0.331 | 14 to 16 |
| SKE-CP | 1 | 37 | 8, on all 3 paths | 0.022 to 0.304 | 13 to 16 |
| SKE-CP | 2 | 37 | 8, on all 3 paths | 0.019 to 0.323 | 13 to 16 |
| SKE-CP | 3 | 37 | 8, on all 3 paths | 0.020 to 0.323 | 13 to 16 |

- **Look-ahead.** The eight columns are functions of the valid time and the Primary alone, and the
  published term dates are fixed in advance, so no column reads a weather product or a value after
  the forecast origin. A known-answer test checks this, and the lag path reads the columns at each
  lag's own valid time. The weather inputs are those of experiment 677's step-5 neural network,
  unchanged.
- **Calendar check.** The parsed calendar has 45 terms from 2019-06-03 to 2026-12-18, each ending
  before the next begins, and 44 holiday blocks. Christmas blocks run 13 to 18 days (7 blocks),
  Easter blocks 16 to 19 days (7), summer blocks 42 to 51 days (8), and the other 22 blocks 9 or 10
  days. Two blocks fall outside the planned ranges of 16 to 19 days at Christmas and 43 to 51 in
  summer: 2023-12-21 to 2024-01-02 (13 days, in the training rows of stages 1 to 3) and 2026-07-23
  to 2026-09-02 (42 days, after the last scored day). Both come from files that part 2 reads
  unchanged, experiment 11's and part 1's.
- **The calendar before 2021 is a proxy.** The terms of 2019-20 and 2020-21 come from the term-date
  documents of one Lincolnshire academy, Branston Community Academy, and not from the county
  council. The academy's summer term ends on 16 July in both years, while the county's 2021-22
  summer term ends on 22 July, so the July holiday block may start a few days early. One row is
  assumed: the 2018-19 summer term ends on 2019-07-19, so that 2019-07-20 to 2019-09-02 is a holiday
  block. Stage 1 rows start on 2019-09-17. The real arms read nothing before 2019-09-03; only
  SKE-S21 (and its lag path, back to 2019-08-20) does.
- **Covid.** The columns say what the term dates say, not whether pupils attended. Stage 1 can learn
  `school_off` against lockdown demand in 2020 and early 2021, and this experiment does not model
  the effect of the lockdowns.
- **Compute.** The run log sums to 4.78 process-hours on the graphics processing unit (GPU) (131 GPU
  phases, 8.6 to 9.0 minutes per arm-month for each of the four arms, 4.7 minutes of that in stage 1
  for three seeds) and 0.12 hours on the central processing unit (CPU). The 4.78 GPU hours are the
  sum of `logs/phase_times.csv` and include the replay gate (0.069 hours of GPU time). The smoke
  test took a further 0.285 hours, so the phase runner's running total of 5.064 hours is 4.779 plus
  0.285. The plan budgeted 0.35 hours for the smoke test and 0.10 for the gate. Two waits between
  phases, 26 and 71 minutes (1.61 hours), are not counted, and the 6.5-hour stop line was not
  reached.
- **Rows.** Each arm scored 7,785,540 of 7,805,952 rows (three seeds, 8 refit months, days 1 to 14).
  The 20,412 half-hours without cleaned actuals are dropped, per refit month 233, 701, 0, 141, 247,
  1,315, 2,917, and 1,250 for 2025-11 to 2026-06 (per seed), and the count is the same in every arm.
- **Reviews.** The code had a Sonnet code review, an Opus review of the changed encoder, calendar,
  and gate code, and a second review of the fixes, before the first fit. The independent result
  audit and a numbers review have since run, and their findings are applied on this page.

## Method

### Architecture

- The step-5 neural network is arm 9a (`k1_5w_sp1`) of [experiment
  677](../00677-building-up-the-candidate-demand-network-one-component-at-a-time/result.md), built
  from [experiment
  574](../00574-part-d-primaries-only-modular-recipe-lag-encoder-offset-and-add-one-arms/result.md),
  [experiment 591](../00591-shared-lag-encoder-auxiliary-shift-depth-loss/result.md), and
  [experiment
  559](../00559-m0-leak-ladder-three-step-schedule-frozen-encoders-and-penalty/result.md): a weather
  encoder, a date-time encoder, a lag encoder shared by a 1-day and a 1-week lag, an 8-number
  embedding and an output offset per Primary, and a mixer that outputs a three-component Gaussian
  mixture read as 11 quantiles. Encoders have 64 and 32 units, the mixer 64, and dropout is 0.1.
- The date-time encoder of R1 reads the 21 date-time columns (sun position, hour-of-day harmonics,
  day of the week, lockdown flag, Christmas columns, bank-holiday columns) and the Primary's
  embedding, 29 inputs. In SKE, SKE-S21, and SKE-CP the encoder also reads the eight columns S1 to
  S3 and K1 to K5, 37 inputs. The columns are not standardised.
- The eight columns enter at every call of the date-time encoder: the row itself, and the day lag
  and the week lag, which read the columns at each lag's own valid time. Stages 2 and 3 pass them
  through the frozen encoder, and no column enters the mixer.
- The school columns use the local date (Europe/London) of the timestamp minus 15 minutes. The
  calendar is Lincolnshire's term dates: 2019-20 and 2020-21 from Branston Community Academy,
  2021-22 to 2025-26 from [experiment
  11](../00011-school-term-and-return-to-work-columns-stage1a-demand/result.md), and terms 1 and 2
  of 2026-27 from part 1. The coast closeness `c`, defined with the SKE variant above, runs from
  0.87 (D9) to 0.003 (D11).
- SKE-S21 reads the calendar 21 days earlier in S1 to S3, K2, and K3. SKE-CP replaces `c` by another
  Primary's closeness (part 1's permutation, seed 735) in K1 to K5. R1, SKE, SKE-S21, and SKE-CP
  share the weights of the 29 original first-layer columns for the same seed, and the eight new
  columns' weights are drawn from a generator seeded 735, so the arms of one seed differ only in the
  new columns.
- Every input with a valid time carries only what was known at the origin: the weather is the 00Z
  run of the ensemble (ENS) of the European Centre for Medium-Range Weather Forecasts (ECMWF) issued
  9 hours before the 09:00 UTC origin (stages 2 and 3) or ERA5 (the fifth ECMWF reanalysis) and
  Copernicus Atmosphere Monitoring Service (CAMS) estimates (stage 1), as in experiment 677, and the
  eight columns are fixed functions of the date and the Primary.

### Training regime

- The data are the 16 Primaries' cleaned power (the `substation_zero` half-hours dropped, D15 and
  D18 cut before 2025-03-01). Stage 1 pre-trains the encoders on ERA5 and CAMS rows from 2019-09-17,
  stage 2 trains a fresh mixer with the encoders frozen, and stage 3 fine-tunes with recency weights
  and injected load shifts, on ensemble rows within 730 days before each monthly refit.
- The loss is the negative log-likelihood of the mixture. The optimiser is AdamW with weight decay
  1e-3, batch size 8,192, 20% of rows per epoch, patience 8, and gradient-norm clip 1.0, as in
  experiment 677. Stages 1 and 2 run up to 60 epochs and store the best validation epoch, and stage
  3 stores the weights of its first epoch, the best validation epoch, in 64 of the 96 fits.
- Each of the four arms is fitted for eight monthly refits (2025-11 to 2026-06) and seeds 0 to 2, 96
  fits, and every arm trains its own stage 1. The fitted neural networks and their loss histories
  are stored under the experiment's data folder.
- The run took 4.78 GPU-process-hours plus 0.285 for the smoke test, with one GPU process at a time,
  one thread for the basic linear algebra subprograms (BLAS) library, and a memory cap on every
  process.

### Measurement

- The rows are the daily 12:00 UTC origins of `backtest_year_2025_11_to_2026_10_daily_12utc` for the
  8 refit months, with valid times before 2026-07-01, at days 1 to 10 ahead (the headline) and 11 to
  14 (stored), against cleaned actuals.
- The school windows are the 7 to 4 days before a school holiday, the 3 to 1 days before, the first
  weekend, the rest of the holiday, the first 3 days after, and the 4 to 7 days after. The union is
  the school window. Days outside every school and bank-holiday window are ordinary days.
- The metrics are CRPS (headline), the mean absolute error of the median, the signed error of the
  median, the coverage and pinball loss at q01, q05, q95, and q99, and the median minus the mean
  forecast, all as points of capacity, from the cells in the scorer's output. The baselines are R1,
  R0 (experiment 677's stored forecasts), the manual heuristic, and climatology.
- The decision rule, intervals, and verdict mapping are those in the front matter and are not
  repeated. A gain needs an interval wholly below zero, an estimate of at most -0.02, a negative
  difference in at least 6 of 8 refit months and in at least 18 of 24 fits, and the placebo,
  no-harm, and inland conditions. The leave-one-out and per-Primary readings use the same bootstrap
  with 20,000 draws.

## Files

- `ml-experiments/00735-school-columns-in-the-date-time-encoder-part-2/e00735b_columns.py`: the 8
  columns, the extended school calendar, and the arms' options (written by this experiment).
- `e00735b_model.py`: the step-5 neural network with the widened date-time encoder and the paired
  initialisation. `e00735b_stage1.py`: stage 1 pre-training with the 8 columns. `e00735b_k1.py`:
  the runner for stages 1, 2, and 3 and the prediction pass, a patched copy of part 1's runner.
- `e00735b_run.sh` and `e00735b_phases.py`: the driver and the phase runner, with review markers and
  the GPU-hours stop line. `e00735b_check_stages.py`: the every-stage gate. `e00735b_tests.py`:
  known-answer tests of the columns, the neural network, and the runners.
- `e00735b_score.py`: the scorer, which imports part 1's `e00735_score.py` (cells, pairing,
  bootstrap, and gate) and writes the readings, verdict, metrics, and tables. `e00735b_report.py`
  prints every number in this page and runs the leave-one-out and per-Primary readings.
  `e00735b_figures.py` draws the figures.
- `lincolnshire_term_dates_2019_21.csv`: term dates for 2019-20 and 2020-21 and the assumed
  2018-19 summer-term row (written by this experiment, read by the calendar code).
- Part 1's code, reused: `e00735_columns.py`, `e00735_windows.py`, `e00735_score.py`, and
  `e00735_diagnostic.py`, and the stored term dates of experiment 11 and of part 1; see
  [part 1](../00735-coast-and-school-holiday-signals-in-the-step-5-network-part-1/result.md).
- `data/ml-experiments/00735-school-columns-in-the-date-time-encoder-part-2/arms/k1_<ARM>_sp1/work/`
  (written): per arm, the stage 1 to 3 weights, loss histories (`history_pre`, `history_step2`,
  `history`), the forecasts (`fits/P5/<month>_d0_s<seed>.parquet`, 11 quantiles in megawatts), and
  the gate files (`checks/checks_stage_*.json`). Arm `k1_R0_sp1` holds the replay gate's month only.
- `data/ml-experiments/00735-school-columns-in-the-date-time-encoder-part-2/scores/` (written):
  `readings.csv` and `readings.json` (every reading and the verdict), `metrics.csv`,
  `median_minus_mean.csv`, `by_fit.csv`, `row_counts.csv`, `gate.json`, `audit_loo.csv`,
  `per_primary_c1.csv`, `report.txt`, and `cells/` (sums per Primary, local date, and lead day).
  `logs/phase_times.csv` holds the phase times, `logs/smoke_phase_times.csv` holds the smoke test's
  phase times, and `raw/` holds the fetched term-date documents and `LINEAGE.md`.
- Read: experiment 677's stored forecasts (`chains/5/`) and B1 statistics (`chains/3b/`), the
  cleaned power table, the experiment 705 bundle's `primaries.json`, and part 1's scores in
  `data/ml-experiments/00735-coast-and-school-holiday-signals-in-the-step-5-network-part-1/`.
- **The frozen code hash covers the four hashed scripts and part 1's two scripts.** The 32 scored
  fits record the hash `caf27db27ac9...`. A later commit shortened docstring lines in
  `e00735b_k1.py`, `e00735b_model.py`, and `e00735b_stage1.py` so that the docstring linter passes,
  which changed the hash of the checked-out code to `2233bd06e986...`. The abstract syntax trees with
  the docstrings removed are identical before and after the commit.
