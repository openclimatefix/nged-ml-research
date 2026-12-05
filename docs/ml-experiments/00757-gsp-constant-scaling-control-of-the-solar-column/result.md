---
id: "00757"
slug: gsp-constant-scaling-control-of-the-solar-column
title: >-
  Does multiplying the solar input of the grid supply point neural network by a constant, with no
  information about when the capacity grew, lower the forecast error at Bicker Fen as much as
  experiment 755's growing capacity path did?
theme: production-reference-and-best-guess
also_relevant_to:
  - hierarchy-and-pooling
status: finished
kind: other
date: 2026-12-05
size: >-
  Anything else, not simple. (1) It stores one fitted arm of 120 fine-tuned neural networks, a
  two-fit known-answer gate arm, a table of 48 constants, and scores; (2) more than one design
  defensibly tests the hypothesis (which rows, which loss weights, and which column set the
  constant, and whether one constant serves both training stages); (3) it runs the reviewed scripts
  of experiments 755 and 753 through imports and a wrapper, and their import closure (experiments
  740, 669, 574, 510, and the folders those experiments import) cannot be named without searching;
  (4) it touches no serving path and no degradation rule; (5) it changes no contract. The manager's
  brief sets the reviews: Opus for the plan, the code, a second review of the fixed code, the
  results, the write-up, and the prose.
hypothesis: >-
  The gain that experiment 755's arm SP showed at series 28 (Bicker Fen 132kV, D1) is a change in
  the level of the solar response that the neural network learns, not knowledge of when the solar
  capacity grew. Arm SP multiplied the two solar columns of experiment 753's arm S by a capacity
  ratio that varied from month to month on the training rows and was 1 on every test row. Arm K
  multiplies the same two columns by one constant per series on every training row of a training
  stage, and by 1 on every test row. The constant is set so that the mean of the scaled solar column
  over the stage's training rows equals the mean of arm SP's scaled column, so arm K keeps arm SP's
  level and removes its timing. Arm K therefore lowers the continuous ranked probability score
  (CRPS) at series 28 about as much as arm SP did.
prediction: >-
  Written before any fit. At series 28, on the primary rows (leads above 0 and up to 120 hours,
  valid times before 2026-07-01), arm K minus arm S1 (CK) has a point estimate at or below -0.05
  points of capacity, so arm K keeps at least about half of arm SP's gain of 0.0934, and arm K minus
  arm SP (CKP) lies between -0.05 and +0.05. The paired half-width should be about 0.05 points, as
  for experiment 755's contrast CP (0.0527), so CK detects a gain of about 0.07 points with 80%
  power, and CKP cannot tell arm K from arm SP when the two differ by less than about 0.07. At
  series 27 (Walpole 132kV, D6), arm SP's ratio is not close to 1 over the training window (the
  smoke run gave constants of about 0.87 to 0.88 for the 2026-03 fold, read from the stored path
  before any score), and arm K is expected to move the CRPS by less than 0.05 points in
  either direction.
decision_rule: >-
  Two contrasts at series 28, each the 13-level CRPS of one arm's 10-seed quantile average minus
  another arm's, on the primary rows (8 origin-month blocks): CK is arm K minus arm S1, and CKP is
  arm K minus arm SP. Each interval is the point plus or minus z = 2.2414 (97.5%, a Bonferroni
  correction over the 2 contrasts) times the square root of the data variance (a month-block
  bootstrap, 20,000 resamples) plus the seed variance (the delete-one-seed jackknife of the contrast
  itself, leaving seed i out of both arms, because the three arms share seeds and pre-trained
  weights), reported beside a t interval with 7 degrees of freedom over the 8 blocks. CK is
  supported if its upper bound is below 0 and at least 7 of 10 seed pairs are below 0, refuted if
  its lower bound is at or above 0, and inconclusive otherwise. The share s is CK divided by arm SP
  minus arm S1 on the same rows (experiment 755 printed -0.0934, and the scorer must reproduce that
  value). The verdict uses the point value of s. The write-up also prints the interval of CK minus
  0.5 times CP (the same month-block bootstrap of the paired contrasts plus the delete-one-seed
  jackknife) beside the point rule, and says when that interval straddles 0. The experiment is
  supported (the gain is a level shift) if CK is supported, CKP's lower bound is at or below 0, and
  s is at least 0.5; partly supported (part level shift, part timing) if CK is supported and either
  CKP's lower bound is above 0 or s is below 0.5; refuted (the gain needs the month-to-month
  variation of arm SP's ratio) if CK is refuted, or if CK is inconclusive and CKP's lower bound is
  above 0; and inconclusive otherwise. The size prediction is the point estimate of CK at or below
  -0.05. The formal size test uses the interval: the size prediction is met if CK's upper bound is
  at or below -0.05, failed if CK's lower bound is above -0.05, and not shown otherwise. The point
  estimate and the bounds are both printed. The threshold for CK is 0 points, because a fixed
  multiplication of an existing column adds no model, data feed, or pipeline step. No adoption
  follows from this experiment, because arm K's constants are computed from the surrogate-probe
  capacity path. Series 27, all 12 months, the lead bands, and the solar hours are descriptive. No
  seed is added and no constant is changed after the first fit of arm K.
benchmark: >-
  Arm S1, experiment 753's stored arm S (seeds 0 to 9, 12 folds, 13 levels), which experiment 755
  used as its control; arm SP, experiment 755's stored surrogate-probe arm (seeds 0 to 9, 12 folds,
  13 levels). Neither is refitted. Climatology and the manual heuristic as experiment 740 stored
  them.
row_set_id: backtest_year_2025_11_to_2026_10_daily_12utc
metric: >-
  CRPS in points of effective capacity (series 27 384.3 MW, series 28 170.9 MW), as 2 times the
  mean pinball loss over NGED's 13 delivery quantile levels, plus the normalised mean absolute error
  of the median, the mean error of the median in MW, and tail coverage and pinball loss.
verdict: refuted
best_arm: >-
  Arm SP (experiment 755's surrogate-probe arm, with a growing capacity path) scored best
  at series 28 (Bicker Fen 132kV, D1) on the primary rows, at 9.950 points of capacity. Arm K (the
  constant scaling) scored 10.040 and arm S1 (experiment 753's arm S, the control) scored 10.043, so
  arm K could not be told from arm S1 (CK -0.0029, 97.5% interval -0.0851 to +0.0794). At series 27
  (Walpole 132kV, D6) arm K scored best, at 10.854 against 10.881 for arm S1 and 10.904 for arm SP,
  but one seed carries that difference and series 27 is descriptive.
headline: >-
  At series 28 (Bicker Fen 132kV, D1), leads above 0 and up to 120 hours, valid times before
  2026-07-01, arm K (the solar columns multiplied by one constant per training stage) minus arm S1
  (experiment 753's arm S, the control; CK) was -0.0029 points of capacity (97.5% interval -0.0851
  to +0.0794, 4 of 10 seed pairs below zero): inconclusive. Arm K minus arm SP (experiment 755's
  arm with a growing capacity path; CKP) was +0.0905 (+0.0290 to +0.1521, 0 of 10 pairs below
  zero), so arm K kept about 3% of arm SP's gain of 0.0934 (share s = 0.031). The pre-registered
  verdict is refuted, because CK is inconclusive and CKP's lower bound is above 0. The predicted
  size (CK at or below -0.05, CKP within 0.05 of zero) failed. The known-answer gate K1 (arm K's
  code with every constant set to 1, two folds, one seed) matched experiment 753's stored arm S to
  within 3.2e-06 of capacity, against a tolerance of 1e-3, so the gate passed. A planned
  interpretive check, not part of the verdict, found that the constant lowered the median forecast
  between 09:00 and 15:30 UTC by 1.22 MW against 2.84 MW for arm SP (43%). The constant therefore
  under-matched the level of arm SP's solar response, and the experiment does not show that the
  timing of capacity growth is needed. At series 27, CK was -0.0269 (-0.1071 to +0.0533) and CKP
  was -0.0495 (-0.1177 to +0.0187), both descriptive. The corrected prediction for series 27
  (|CK| below 0.05) held.
lessons: >-
  A constant that matches the mean of arm SP's scaled solar column did not match arm SP's gain. The
  constant also did not match arm SP's daytime shift of the median forecast, so the test is weaker
  than its label. Post hoc (shift analysis and audit): at series 28 the constant lowered the median
  between 09:00 and 15:30 UTC by 1.22 MW against 2.84 MW for arm SP, and moved the median at other
  hours by +0.60 MW against -0.06 MW. The fine-tune constants exceed 1 in 2026-05 (1.071) and
  2026-06 (1.032). In those two folds the constant raised the daytime median (+2.39 and +1.70 MW)
  and lost (CK +0.1565 and +0.0173). In 2026-01 to 2026-04, arm K reproduces most of arm SP's
  daytime shift and between a quarter and nine-tenths of arm SP's gain (CK -0.0184, -0.0817,
  -0.0918, and -0.1589 against CP -0.0707, -0.1053, -0.1010, and -0.2005). CK is inconclusive and
  is not a null, because CK's interval includes a gain of 0.0851, which is 91% of arm SP's gain. CK's
  half-width of 0.0823 and minimum detectable effect of 0.1131 are larger than the planned 0.05 and
  0.07, because CK's data standard error (0.0352) is about twice the data standard error of CP
  (0.0182). At series 27, one seed (seed 7) carries arm K's difference. Deleting seed 7 moves CK
  from -0.027 to +0.0002 and CKP from -0.050 to -0.025.
take_home_message: >-
  Multiplying the solar inputs of the grid supply point neural network by one fixed number did not
  measurably lower the forecast error at Bicker Fen. Against the unscaled control, the change was
  -0.003 points of capacity, which cannot be told from no change, while the growing capacity path of
  experiment 755 lowered the error by 0.093 points. A planned interpretive check found that the
  fixed number moved the median forecast between 09:00 and 15:30 UTC by only 43% as much as the
  growing path did, and raised that median in 2026-05 and 2026-06, the two months where the
  fine-tune constant exceeded 1. The experiment therefore shows that this fixed number fell short
  of the growing path's gain, and does not show that the timing of capacity growth is needed. A
  possible next experiment would set the fixed number to match the growing path's shift of the
  median between 09:00 and 15:30 UTC, and would add an input that rises steadily with the origin
  date and carries no capacity information.
advice:
  - >-
    Do not write that the gain of experiment 755's arm SP "needs the timing of capacity growth":
    arm K's constant lowered the median between 09:00 and 15:30 UTC by 1.22 MW against 2.84 MW for
    arm SP (43%), so the pre-registered label "refuted" rests on an under-matched level (Verdict,
    What the constant did not match).
  - >-
    Set any further constant-scaling control to match the arm's shift of the median between 09:00
    and 15:30 UTC, because matching the loss-weighted mean of the scaled column gave fine-tune
    constants above 1 at series 28 in 2026-05 and 2026-06, where arm K lost (What the constant did
    not match; Checks, The constants). The pattern is post hoc, in two folds of one block each.
  - >-
    Read CK as inconclusive and not as evidence of no gain: its interval of -0.0851 to +0.0794
    includes 91% of arm SP's gain, and its half-width is 0.0823 against the 0.05 planned (Verdict).
  - >-
    Plan the half-width of a contrast from the data standard error of that contrast and not from a
    sister contrast on the same arms: CK's data standard error was 0.0352 against 0.0182 for CP,
    because arm K's monthly contrasts ran from -0.1589 to +0.1565 (Verdict, Checks).
  - >-
    Do not claim that a constant scaling helps Walpole: seed 7 carries the series 27 difference,
    and deleting it moves CK from -0.027 to +0.0002 (Verdict).
  - >-
    Print the exact definition of a shift reconstruction in every write-up and keep one definition
    across experiments. Experiment 755's audit shifted each half-hour's 13 quantiles by their mean
    difference and reported 44%, and this experiment shifted them by the difference of the medians
    and reported 61%. The plan asked for experiment 755's definition, so the 61% is not comparable
    with the plan's 44% reference (What the constant did not match).
  - >-
    Run the smoke run before the second code review, as the plan says, so that the second review
    reads the smoke fixes. Here the second review ran before the smoke run, and the fixed shift
    script was recorded only by the results review (Disclosures).
production_status: not-for-production
adopted_in: none
---

**We asked whether the forecast gain of experiment 755 came from telling the neural network that
solar capacity had grown, or only from making the neural network respond more strongly to sunshine.**
A grid supply point is a substation where the transmission grid feeds an electricity distribution
network. The neural network of
[experiment 753](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md)
forecasts two of them: Bicker Fen 132kV (D1), which this page calls series 28, and Walpole 132kV
(D6), which this page calls series 27. In
[experiment 755](../00755-gsp-pv-capacity-three-methods-and-s-cap-test/result.md), the two solar
inputs of the neural network were multiplied, on training rows only, by the ratio of the solar
capacity estimate in each row's month to the estimate at the refit. The ratio was below 1 on older
rows, and the forecast rows were left unscaled. At series 28, that lowered the error of the forecast
from 10.04 to 9.95 on the continuous ranked probability score (CRPS, the error of a forecast's whole
range of quantiles), a gain of 0.0934 points. A point is 1% of the series' effective capacity, which
is 170.9 MW at series 28. A deliberately wrong-timed capacity estimate lowered the error as much, so
the gain may not depend on knowing the capacity.

**We refitted the neural network with the same two solar inputs multiplied by one fixed number
instead, and compared the forecasts with the two earlier sets.** The two earlier sets are the
unscaled control (experiment 753's arm S) and the forecasts of experiment 755. The hypothesis was
that the fixed number would keep most of experiment 755's gain, and the plan set the threshold at
half of it. We used one fixed number per grid supply point, refit, and training stage, which makes 48
numbers. A training stage is one of the two fits that follow pre-training: step 2 (a fresh mixer
with frozen encoders), then the fine-tune. We chose each fixed number so that the weighted average
of the scaled solar inputs over that stage's training rows matched experiment 755's. The fixed
number carries no information about when capacity grew. We used the same 12 monthly refits and the
same 10 random seeds as the earlier experiments, scored forecasts up to 120 hours ahead over the 8
test months before July 2026, and judged the result by the pre-registered rule in the Method
section.

**The fixed number did not measurably lower the forecast error at Bicker Fen, and the growing
capacity estimate was 0.0905 points better than the fixed number.** Against the control, the fixed
number changed the error by -0.0029 points, which cannot be told from no change (97.5% interval
-0.085 to +0.079). The pre-registered rule therefore labels the hypothesis "refuted". A planned
interpretive check found that the fixed number moved the median forecast between 09:00 and 15:30 UTC
by only 43% as much as the growing estimate did, so the experiment does not show that the timing of
capacity growth is needed. The experiment shows only that this fixed number did not reproduce the
gain.

## Verdict

**Take-home.** Multiplying the solar inputs of the grid supply point neural network by one fixed
number did not measurably lower the forecast error at Bicker Fen, and the growing capacity estimate
of experiment 755 did lower it, by 0.0934 points of capacity. The experiment does not show why the
fixed number failed. A planned interpretive check, not part of the verdict, found that the fixed
number moved the daytime median forecast by only 43% as much as the growing estimate did, and raised
the median in the two months where the fine-tune constant exceeded 1. The experiment therefore shows
that this constant fell short of the growing path's gain (arm K minus arm SP +0.0905, interval
+0.029 to +0.152), and does not show that every level shift would fall short. A possible next
experiment would set the constant to match the growing path's shift of the daytime median, and would
add an input that rises steadily with the origin date and carries no capacity information. The
pre-registered verdict is **refuted**, and the experiment is not for production.

- **CK (arm K minus arm S1) is inconclusive at series 28.** Arm K is arm S with its solar columns
  multiplied by one constant per series on every training row of a training stage (step 2, or the
  fine-tune), and by 1 on every test row. Arm S1 is experiment 753's stored arm S, the control. CK is
  the 13-level CRPS (see [Gneiting and Raftery
  (2007)](https://doi.org/10.1198/016214506000001437)) of arm K's 10-seed quantile average minus the
  control's. CK is -0.0029 points of capacity, with a 97.5% interval of -0.0851 to +0.0794 (the
  Bonferroni level for 2 contrasts, z = 2.2414) and 4 of 10 seed pairs below zero, on 57,470 primary
  rows (leads above 0 and up to 120 hours, valid times before 2026-07-01, 8 origin-month blocks).
  The 8 test months from 2025-11 to 2026-06 are called the selection months on this page. A t
  interval with 7 degrees of freedom is -0.1119 to +0.1061. The data standard error is 0.0352 and
  the paired seed standard error is 0.0104 (0.0327 if the seeds were treated as unpaired).
- **CK is not evidence that the constant has no effect.** The interval includes a gain of 0.0851,
  which is 91% of experiment 755's gain (0.0934). The half-width is 0.0823 and the minimum
  detectable effect at 80% power is 0.1131, against the 0.05 and 0.07 that the plan expected. The
  half-width is wider than planned because CK's data standard error (0.0352) is about twice that of
  CP (0.0182), the contrast of experiment 755's arm SP with the control. The monthly values of CK
  run from -0.1589 (2026-04) to +0.1565 (2026-05), so the contrast changes sign between months.
- **CKP (arm K minus arm SP) is positive at series 28, and the verdict rests on CKP.** CKP is
  +0.0905, with an interval of +0.0290 to +0.1521, 0 of 10 seed pairs below zero, and a t interval
  of +0.0087 to +0.1723. The half-width is 0.0616 and the minimum detectable effect is 0.0847. All 8
  monthly values of CKP are positive (+0.0092 to +0.1969). The lower bound is above 0, so arm K is
  worse than arm SP, and the pre-registered rule labels the experiment "refuted" because CK is
  inconclusive and CKP's lower bound is above 0.
- **The share of arm SP's gain that arm K keeps is s = 0.031.** The share is CK divided by CP
  (-0.0029 over -0.0934). CK minus 0.5 times CP is 0 when arm K keeps exactly half of arm SP's gain
  and negative when arm K keeps more. It is +0.0438 (interval -0.0239 to +0.1115, data standard
  error 0.0295, seed standard error 0.0065), and the interval straddles 0.
- **The size prediction failed.** The plan predicted CK at or below -0.05 and CKP within 0.05 of
  zero. CK's point of -0.0029 is above -0.05, and CKP's point of +0.0905 is outside the band. The
  formal bound-based size test is "not shown", because CK's upper bound (+0.0794) is above -0.05 and
  its lower bound (-0.0851) is below -0.05.
- **The label "refuted" is the pre-registered mapping, and the experiment does not show why the
  fixed number failed.** The mapping reads "the gain needs the month-to-month variation of arm SP's
  ratio". The next section shows that arm K lowered the median between 09:00 and 15:30 UTC by less
  than half as much as arm SP did. An under-matched level is the alternative that the plan itself
  named.
- **The known-answer gates passed.** Arm K1 (arm K's code with the constant fixed at 1, seed 0,
  folds 2025-12 and 2026-06) reproduced experiment 753's stored arm S to within 3.2e-06 of capacity,
  against a tolerance of 1e-3, with matching rows. The scorer reproduced experiment 755's CP exactly
  (-0.093422, with the point, both standard errors, and both interval ends differing by 0).

| Series | Forecast | CRPS | nMAE of the median (%) | MAE of the median (MW) | Mean error of the median (MW) |
|---|---|---|---|---|---|
| 28 | Arm K (constant scaling) | 10.040 | 22.297 | 38.117 | +10.682 |
| 28 | Arm S1 (control) | 10.043 | 22.293 | 38.109 | +10.614 |
| 28 | Arm SP (growing capacity path) | 9.950 | 22.004 | 37.616 | +9.744 |
| 28 | Climatology | 14.759 | 35.637 | 60.922 | +30.434 |
| 28 | Manual heuristic | 15.552 | 35.180 | 60.140 | +22.625 |
| 27 | Arm K (constant scaling) | 10.854 | 23.911 | 91.880 | -0.693 |
| 27 | Arm S1 (control) | 10.881 | 24.014 | 92.276 | -0.053 |
| 27 | Arm SP (growing capacity path) | 10.904 | 24.083 | 92.542 | -1.519 |
| 27 | Climatology | 12.286 | 27.496 | 105.657 | -22.611 |
| 27 | Manual heuristic | 12.807 | 28.482 | 109.445 | -17.523 |

*Primary rows, 57,470 per series. nMAE is the mean absolute error of the median divided by the
series' effective capacity (384.3 MW at series 27, 170.9 MW at series 28), and MAE is the mean
absolute error of the median. The mean error is the median minus the reading, so a positive value
is an over-forecast.*

- **No lead band's data-only 95% interval for CK excludes 0, and CKP is positive at every lead band,
  at series 28.** CK on the selection months and all leads is -0.0117 at days 0 to 1, -0.0075 at
  days 1 to 3, +0.0047 at days 3 to 7, -0.0166 at days 7 to 10, and -0.0370 at days 10 to 14. CKP is
  +0.0974, +0.0931, +0.0875, +0.0890, and +0.0822 in the same bands, with every interval above 0.
  Over all leads, CK is -0.0145 (-0.0896 to +0.0600) and CKP is +0.0879 (+0.0430 to +0.1370). On all
  12 months, CK is -0.0075 (-0.0640 to +0.0485) and CKP is +0.0469 (+0.0006 to +0.0936).
- **On valid times from 09:00 to 15:30 UTC at series 28, CK is -0.0710 (-0.2400 to +0.1031) and
  CKP is +0.1491 (+0.0650 to +0.2436).** Arm SP's gain over the control in the same hours is -0.2200
  (-0.3606 to -0.0844), so arm K keeps about a third of arm SP's daytime gain in point terms, with
  an interval that includes 0.
- **Series 27 is descriptive, and one seed carries it.** CK at series 27 is -0.0269 (-0.1071 to
  +0.0533, 6 of 10 seed pairs below zero), CKP is -0.0495 (-0.1177 to +0.0187, 9 of 10), and CP is
  +0.0226 (-0.0313 to +0.0765, 2 of 10). Seed 7's paired contrast is -0.2504 for CK and -0.2506 for
  CKP. The audit found that deleting seed 7 moves CK from -0.027 to +0.0002 and CKP from -0.050 to
  -0.025 (audit, scratch code, not committed). **The page does not claim that a constant scaling
  helps Walpole.**

## What the constant did not match

**This section explains the result after the scores were seen, and the explanation is post hoc.**
The shift analysis was planned as an interpretive check outside the verdict. The per-fold table, the
seed-7 deletion, and the leave-one-block-out results come from the audit and are post hoc. None of
these analyses tests the hypothesis. Every number is labelled by its source.

- **The constant moved the median between 09:00 and 15:30 UTC by 43% as much as arm SP did (shift
  analysis).** The control over-forecasts series 28 by +18.705 MW in solar hours (09:00 to 15:30
  UTC) and by +7.278 MW at other hours. Arm SP lowers the median in solar hours by 2.844 MW, and arm
  K lowers it by 1.223 MW, which is 43% of arm SP's shift. At other hours, arm SP moves the median
  by -0.061 MW and arm K by +0.596 MW. The audit, with its own definition of night, found arm K at
  +0.61 MW and arm SP at +0.05 MW at night (audit, scratch code, not committed).
- **The plan named this alternative before any fit.** The plan said that if arm K's solar-hours
  median shift were clearly smaller than arm SP's 2.8 MW, then the constant under-matched the
  level. The shift is 1.2 MW, which is clearly smaller. **The shift check therefore supports the
  under-matched-level explanation.** The page cannot say whether a constant that matched arm SP's
  median shift would have reproduced arm SP's gain.
- **Arm K reproduces most of arm SP's daytime shift and between a quarter and nine-tenths of arm
  SP's gain in January to April, and fails in the other four folds (per fold, post hoc).** The table
  gives series 28, primary rows, for the eight folds that decide the verdict. The constants are the
  fine-tune and step-2 constants of each fold. CK and CP are monthly CRPS contrasts against the
  control, and the shifts are the arm's mean median minus the control's mean median, in MW, over
  solar hours and at night. In 2026-01 to 2026-04, arm K's daytime shift is 74% to 109% of arm SP's,
  and CK is 26%, 78%, 91%, and 79% of CP.

| Fold | Step-2 constant | Fine-tune constant | CK | CP | K shift, solar hours | SP shift, solar hours | K shift, night | SP shift, night |
|---|---|---|---|---|---|---|---|---|
| 2025-11 | 0.755 | 0.898 | +0.0570 | -0.1028 | +0.44 | -2.70 | +0.92 | -1.03 |
| 2025-12 | 0.750 | 0.893 | +0.0885 | -0.1084 | -0.32 | -3.21 | +1.67 | -0.44 |
| 2026-01 | 0.703 | 0.843 | -0.0184 | -0.0707 | -1.90 | -1.75 | +0.51 | +1.11 |
| 2026-02 | 0.742 | 0.899 | -0.0817 | -0.1053 | -2.49 | -3.06 | +0.48 | +0.46 |
| 2026-03 | 0.716 | 0.874 | -0.0918 | -0.1010 | -6.06 | -7.41 | +0.15 | -0.04 |
| 2026-04 | 0.766 | 0.962 | -0.1589 | -0.2005 | -3.29 | -4.44 | +0.23 | +0.33 |
| 2026-05 | 0.852 | 1.071 | +0.1565 | -0.0269 | +2.39 | +0.02 | +0.36 | -0.11 |
| 2026-06 | 0.867 | 1.032 | +0.0173 | -0.0293 | +1.70 | +0.15 | +0.55 | +0.13 |

*Solar hours are valid times from 09:00 to 15:30 UTC. Night is the half-hours before 06:00 and from
20:00 UTC, a fixed clock window that differs from the clear-sky night rows of the decile table
below. The shifts come from `e00757_perfold.py`, run on the stored forecasts with its output in
`logs/perfold_stdout.txt`. Each fold is one block, so no interval is attached.*

- **Where the constant lost, it either raised the daytime median or raised the night median
  (post hoc).** In 2026-05 and 2026-06, the fine-tune constants (1.071 and 1.032) exceed 1, so arm K
  multiplies the training rows' solar columns up. The neural network therefore learns a weaker
  response to sunshine, which raises the daytime median (+2.39 and +1.70 MW) where arm SP barely
  moves it (+0.02 and +0.15 MW). In 2025-11 and 2025-12, arm K barely moves the daytime median
  (+0.44 and -0.32 MW) where arm SP lowers it by 2.70 and 3.21 MW, and arm K raises the night median
  more (+0.92 and +1.67 MW) than in the folds where it gained (+0.15 to +0.51 MW). Each fold is one
  block, so the pattern is descriptive. The four folds where arm K lost are the four with these
  patterns.
- **A shift reconstruction suggests that arm K's changes beyond a level shift worsen the CRPS, while
  arm SP's changes beyond a level shift improve it (shift analysis).** `e00757_shift.py` moves all
  13 quantiles of the control's forecast by one amount per half-hour of the day, which is the mean
  difference between the arm's median and the control's median at that half-hour, fitted on the same
  rows that it scores. A gain is the number of CRPS points that an arm lowers, shown as a positive
  number. The reconstruction uses 115,424 rows, which include the rows at lead 0 (one per origin and
  series, 484 in all) that the primary rows leave out, so arm SP's gain is 0.0944 here and 0.0934 on
  the primary rows. Arm SP's shift reproduces 0.0578 of its gain of 0.0944 (61%), and a single
  global shift reproduces 0.0169 (18%). Arm K's per-half-hour shift would reproduce 0.0254, and arm
  K's actual gain is 0.0036. Arm K's changes beyond the level therefore worsen the CRPS by 0.0218
  points, while arm SP's improve it by a further 0.0366. On these rows, CK is -0.0036 against -0.0029
  on the primary rows. The audit found the same split (61%, and arm K's reconstructed gain at 0.025
  against an actual 0.003; audit, scratch code, not committed).
- **The shift analysis defines its reconstruction differently from experiment 755's audit, so the
  two percentages differ.** Experiment 755's audit script (`e00755_audit_analyse.py`) shifted each
  half-hour's 13 quantiles by the mean difference over all 13 quantiles and reported 44% for arm SP.
  `e00757_shift.py` shifts them by the difference of the medians and reports 61%. The plan asked for
  experiment 755's definition, and `e00757_shift.py` used the median difference instead, so the 61%
  is not comparable with the plan's 44% reference. The page did not recompute experiment 755's
  definition on these rows, so the 44% and the 61% are not reconciled beyond the definitions.
- **The load-factor deciles and the per-origin link are in a later section** ([Load-factor deciles
  and per-origin link](#load-factor-deciles-and-per-origin-link-post-hoc)). Arm K gains in the
  sunniest tenth of rows and loses elsewhere.

## Figures

![The two primary contrasts](headline_contrast.svg)

*The 13-level CRPS of arm K's 10-seed average minus the control's (CK) and minus arm SP's (CKP), at
series 28 (top) and series 27 (bottom), with the 97.5% interval that adds the paired seed variance
(z = 2.2414). The grey tick on the CK rows marks the predicted -0.05.*

![Shift of each arm's median forecast from the control's](daytime_error.svg)

*The mean of each arm's median forecast minus the control's median forecast, in MW, for valid times
from 09:00 to 15:30 UTC and for other hours, at both series. The rows are all rows with a lead from
0 to 5 days, lead 0 included, over the selection months. At series 28, arm K lowers the median in
solar hours by about 43% as much as arm SP does, and raises the median at other hours.*

![CRPS contrasts by origin month](crps_contrast_by_month.svg)

*The 13-level CRPS contrasts CK, CP, and CKP by origin month, all leads, at both series. The chart
holds all 12 months, so it differs from the table of 8 primary-row blocks above. Arm K's contrast
with the control changes sign from month to month at series 28.*

![The constants by fold and stage](constants.svg)

*Arm K's constant for each fold, stage, and series, beside the constant weighted by the square of
the solar load factor and the plain mean ratio. The fine-tune constants at series 28 exceed 1 in
2026-05 and 2026-06.*

## Checks

- **Median minus mean, per series (selection months, all leads, points of capacity).** At series
  28, the median minus the stored mean is +3.6197 for the control, +3.5045 for arm SP, and +3.6272
  for arm K. At series 27 it is +3.0149, +2.9287, and +2.9680. The shift is shared by all arms and
  the arms leave it nearly unchanged, so no contrast comes from a spread that shifts the forecast.
- **The error of the median beside each CRPS contrast (the third of the audit's seven triggers,
  listed below).** The mean absolute error of the median, with month-block 95% intervals and no seed
  variance, on the primary rows. At series 28, the median's absolute-error contrast for arm K minus
  the control is +0.0049 (-0.2000 to +0.1965) beside a CRPS contrast (CK) of -0.0029 (signs
  disagree). For arm SP minus the control it is -0.2882 (-0.4157 to -0.1800) beside a CRPS contrast
  (CP) of -0.0934 (signs agree), and for arm K minus arm SP it is +0.2931 (+0.1347 to +0.4647) beside
  a CRPS contrast (CKP) of +0.0905 (signs agree). At series 27, the median's absolute-error contrast
  for arm K minus the control is -0.1032 (-0.2095 to +0.0133) beside CK of -0.0269 (signs agree).
  For arm SP minus the control it is +0.0691 (-0.0354 to +0.1829) beside CP of +0.0226 (signs
  agree), and for arm K minus arm SP it is -0.1723 (-0.3041 to -0.0684) beside CKP of -0.0495 (signs
  agree).
- **The audit was run by a fresh Opus agent that re-derived every headline number from the raw
  stored forecasts with its own code.** The agent joined the three arms on identical sorted keys
  (30 files per fold, no duplicates), divided by the exact capacities, averaged 10 seeds, and
  repeated the month-block bootstrap (20,000 resamples) and the delete-one-seed jackknife. The
  points agree exactly, the interval ends differ by at most 5e-4 (the bootstrap random numbers), and
  the seed pairs and block means agree to 1e-4. The audit report is in the private data folder under
  `briefs/e757_audit.md`.

| Contrast | Report point (interval) | Audit point (interval) | Pairs below 0, report and audit |
|---|---|---|---|
| CK, series 28 | -0.0029 (-0.0851 to +0.0794) | -0.002888 (-0.0849 to +0.0792) | 4 and 4 |
| CKP, series 28 | +0.0905 (+0.0290 to +0.1521) | +0.090534 (+0.0288 to +0.1523) | 0 and 0 |
| CP, series 28 | -0.093422 (-0.1461 to -0.0408) | -0.093422 (-0.1456 to -0.0412) | 10 and 10 |
| CK, series 27 | -0.0269 (-0.1071 to +0.0533) | -0.026902 (-0.1072 to +0.0534) | 6 and 6 |
| CKP, series 27 | -0.0495 (-0.1177 to +0.0187) | -0.049511 (-0.1173 to +0.0183) | 9 and 9 |
| CP, series 27 | +0.0226 (-0.0313 to +0.0765) | +0.022609 (-0.0315 to +0.0767) | 2 and 2 |
| Share s | 0.031 | 0.031 | not applicable |

- **Which triggers fired, and how each was triaged.** Trigger 1 (a control fails) did not fire: the
  known-answer gate K1 passed at 3.2e-06 and the scorer reproduced CP exactly. **Trigger 2 (a result
  contradicts its prediction) fired:** CK is -0.0029 against a prediction of at most -0.05, and CKP
  is +0.0905 against a prediction of within 0.05 of zero. The page tests an explanation (the shift
  analysis above) and labels it post hoc. **Trigger 3 (the CRPS contrast and the error of the median
  point in different directions) fired on a technicality** for CK at series 28, where the CRPS
  contrast is -0.0029 and the median's absolute error is +0.0049, and both are indistinguishable from
  zero (the interval of the median error is about ±0.2). Trigger 4 (leaving one site out flips a
  planned contrast) did not fire: at series 28, leaving one month block out keeps CKP between +0.075
  and +0.103 with a lower bound above 0 in all 8 (the smallest lower bound is +0.015) and 0 of 10
  pairs below zero in all 8, leaves CK between -0.027 and +0.019 and inconclusive in all 8, and keeps
  the verdict "refuted" in every case. Deleting one seed keeps CKP between 0.086 and 0.095 (both
  leave-one-out results are from the audit, scratch code, not committed). The two series are not
  enough for a leave-one-site-out check, and series 27's CK flips sign when seed 7 is deleted, which
  is the reason series 27 is descriptive. Trigger 5 (a nested arm beats the arm that contains it, or
  a control moves the score by more than its own half-width) did not fire, because CK's size, 0.0029,
  is far below its half-width of 0.0823. Trigger 6 (a headline interval over twice or under half as
  wide as a sister experiment's) did not fire: CK's half-width of 0.0823 is 1.56 times CP's 0.0527,
  and CKP's 0.0616 is 1.17 times. Trigger 7 (a later design depends on this result) found no queued
  experiment that depends on it.
- **The audit's findings and how this page triages them.**
    1. Should-fix, interpretation: the constant under-matched arm SP's level. Applied: the section
       "What the constant did not match" keeps the pre-registered label and states the
       under-matched-level explanation, post hoc, with the per-fold table.
    2. Should-fix: CK is inconclusive and not a null. Applied: the Verdict gives the interval's
       share of arm SP's gain (91%), the half-width, and the minimum detectable effect, and says
       that the verdict rests on CKP.
    3. Should-fix: trigger 3 fires on a technicality. Applied: recorded above.
    4. Should-fix: seed 7 carries series 27. Applied: the Verdict and the advice say so.
    5. Nit: no `plan_review` marker, and the second review ran before the smoke run. Applied: the
       Disclosures say so.
    6. Nit: 836 rows are unexplained in the origin test. Applied: the Disclosures say so.
    7. Nit: the shift analysis must print its exact definition and reconcile it with experiment
       755's 44%. Applied: the definitions are stated and the two percentages differ by definition;
       the 755 definition was not recomputed on these rows.
    8. Nit, outside this experiment: an empty folder `figures_held_back` exists in experiment
       755's data folder. Not applied here, because the folder belongs to experiment 755; the
       experiment manager is to find its owner.
- **No month, origin, or seed carries CKP (audit).** See trigger 4 above. The largest single
  seed-by-month cell of CKP is +0.49 (seed 0 in 2026-05 and seed 7 in 2025-12), and no single cell
  drives the result.
- **Convergence (audit).** None of the 240 loss histories of arm K has a non-finite value. The
  median best epoch of step 2 is 18.5 for arm K, 18 for arm SP, and 18 for arm S1. The median best
  epoch of the fine-tune is 2 for all three arms, and the number of fits whose best epoch is 1 is
  24, 23, and 21.
- **Clip level.** After fine-tuning, the median learnable clip level `k_g` at series 28 (D1) is
  0.836 for arm K (minimum 0.794, maximum 0.865 over 120 neural networks, implied ratio of
  direct-current (DC) to alternating-current (AC) capacity 1.20), 0.837 for arm SP, and 0.836 for
  arm S1. At series 27 (D6) it is 0.871 for arm K, 0.871 for arm SP, and 0.870 for arm S1. The share
  of daylight test rows above `k_g` is 0.002 at series 28 and 0.000 at series 27 for every arm, so
  the clip rarely acts and the constant did not move it.
- **Top-decile error (all leads, selection months).** In the top decile of PV_Live's load factor at
  series 28 (7,182 rows, load factor above 0.520), the median is above the reading by 35.539 points
  of capacity for the control (60.753 MW), by 33.707 points for arm SP, and by 34.622 points for arm
  K. The CRPS contrasts there are -0.2266 (-0.9762 to +0.4367) for CK, -0.5319 (-1.1576 to -0.0001)
  for CP, and +0.3053 (+0.1801 to +0.5288) for CKP. At series 27 (7,196 rows, load factor above
  0.528) the median is above the reading by 12.240, 12.135, and 11.886 points, and CK is -0.0290
  (-0.1444 to +0.0719). The median is too high by about 34 to 36 points of capacity in the sunniest
  tenth of half-hours at series 28 for every arm.
- **Error slope on the shortwave anomaly.** The slope of the median's error on the ensemble-mean
  shortwave anomaly at series 28 is -0.07701 MW per W/m² for the control (95% interval -0.11392 to
  -0.05313), -0.06890 for arm SP, and -0.07007 for arm K. At series 27 it is -0.14406, -0.14077, and
  -0.13560.
- **Tails (selection months, all leads, percent).** The q05 to q95 coverage at series 28 is 86.88
  for arm K, 86.87 for arm S1, and 87.05 for arm SP, against 90 nominal. The shares below q01, below
  q05, above q95, and above q99 at series 28 are 1.10, 6.67, 6.45, and 0.61 for arm K, and 1.16,
  6.69, 6.44, and 0.57 for the control. The pinball losses at q01, q05, q95, and q99 at series 28
  are 0.7821, 3.2690, 2.9718, and 0.6730 for arm K, 0.7971, 3.2902, 2.9698, and 0.6720 for the
  control, and 0.7822, 3.2528, 2.9671, and 0.6733 for arm SP. At series 27, the coverage is 87.46
  for arm K, 87.68 for the control, and 87.44 for arm SP.
- **Window edges and smoothness.** The window-edge excess of the median at series 28 is +0.245 for
  arm K, +0.246 for the control, and +0.243 for arm SP, and at series 27 it is -0.043, -0.044, and
  -0.059. The mean absolute second difference of the median at series 28 is 2.3659 for arm K,
  2.3354 for the control, and 2.3504 for arm SP, and at series 27 it is 1.5914, 1.5863, and 1.5910.
  The share of origins with a step above 2 points is 100% for every forecast, the readings included,
  so the statistic carries no information and is not used.
- **The constants.** At series 28, the step-2 constants run from 0.703 to 0.867 (median 0.777) and
  the fine-tune constants from 0.843 to 1.071 (median 0.908). At series 27 they run from 0.829 to
  1.021 (median 0.903) and from 0.863 to 1.027 (median 0.940). The mismatch between the constant
  for the second solar column (`softmin(u, k_g)`) and arm SP's is at most 0.0002 in absolute value.
  All 48 constants fall inside the planned range of 0.4 to 1.3.
- **Not computed.** The avoidable-curtailment cost was not scored, because both series are grid
  supply points ([experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md)
  reports none for them). Load-shift scenarios, a gallery of simulated generators, and the mid-day
  onset test were not run, because nothing was simulated and no load-shift event was scored. The
  cut of series D15 and D18 before 2025-03-01 does not apply, because both are Primaries. The shift
  analysis was not repeated on the 12 months after June 2026, and no leave-one-site-out check was
  possible with two series.
- **Origin-time checks passed.** The origin test of the ratio column, which ran on all 12 folds,
  exited with code 0. Every training row's ratio equals its fold, series, and stage constant, every
  test row's ratio is 1, and the constants recomputed inside the process match the frozen table
  (gap 0.0, audit). The SHA-256 of the constants table
  (`a15b12d5a579603d0419132159af87d519470e2ad3d40319462619a6f356e67c`) equals the hash in the
  `constants_frozen` marker. The origin test built 552,338 training rows and checked 551,502 on the
  GPU. The 551,502 equal the table's training rows plus the excluded validation rows, and the other
  836 rows are unexplained (the audit suspects embargo rows).
- **Anonymisation.** No metered generator's data enter this experiment. Arm K reads the grid
  supply points' readings, the ensemble weather, and experiment 755's capacity table, which holds
  one capacity per series and month. The guard test of experiment 755 that searches published
  files for farm labels and farm-place columns covers this page and the report.

## Load-factor deciles and per-origin link (post hoc)

**Arm K gains in the sunniest rows and loses elsewhere (shift analysis, series 28).** The table
gives the CRPS contrasts against the control and the mean error of the median in MW, in night rows
and in 10 equal-count deciles of PV_Live's daytime load factor (Sheffield Solar's estimate of solar
output per unit of capacity). The rows are all rows with a lead from 0 to 5 days over the selection
months, so lead 0 is included.

| Rows | Error, control (MW) | Error, SP | Error, K | CK | CP | CKP |
|---|---|---|---|---|---|---|
| Night | +5.262 | +5.398 | +6.021 | +0.0348 | -0.0314 | +0.0662 |
| Day decile 1 | +1.587 | +1.242 | +2.043 | +0.0407 | -0.0175 | +0.0582 |
| Day decile 2 | +2.058 | +1.181 | +2.145 | +0.0605 | +0.0091 | +0.0515 |
| Day decile 3 | -0.801 | -2.178 | -1.169 | +0.0980 | +0.0788 | +0.0191 |
| Day decile 4 | +1.949 | -0.007 | +1.246 | +0.1387 | +0.1260 | +0.0127 |
| Day decile 5 | +6.418 | +4.146 | +5.443 | +0.0946 | +0.0299 | +0.0647 |
| Day decile 6 | +16.604 | +14.066 | +15.526 | -0.0482 | -0.1610 | +0.1129 |
| Day decile 7 | +20.506 | +17.752 | +19.260 | -0.1813 | -0.2998 | +0.1186 |
| Day decile 8 | +33.048 | +30.066 | +31.764 | -0.2374 | -0.4153 | +0.1779 |
| Day decile 9 | +41.040 | +38.319 | +39.905 | -0.2229 | -0.4560 | +0.2331 |
| Day decile 10 | +51.104 | +47.445 | +49.229 | -0.2562 | -0.6231 | +0.3669 |

*Night rows are the rows below the clear-sky daylight floor (a clear-sky global horizontal
irradiance of 20 W/m²). They differ from the "other hours" of the shift analysis and from the
"night" of the per-fold table, which is the half-hours before 06:00 and from 20:00 UTC.*

- **Arm K lowers the median in the sunniest deciles by about half as much as arm SP does.** In
  decile 10, arm K lowers the error from +51.104 to +49.229 MW (-1.875 MW) and arm SP to +47.445 MW
  (-3.659 MW). Arm K's CRPS gain in deciles 6 to 10 (-0.0482 to -0.2562) is smaller than arm SP's
  (-0.1610 to -0.6231), and arm K loses in night rows and deciles 1 to 5 (+0.0348 to +0.1387), where
  arm SP gains or loses less. The 8 months of a single year and one series cannot say whether the
  loss in the lower deciles is a property of constant scaling or of this constant.
- **At series 28, arm K's gain follows its daytime shift of the median from origin to origin.** Arm
  K's CRPS gain over the control correlates with its solar-hours median shift at -0.595 over 242
  origins (a more negative shift goes with a larger gain), and at series 27 the correlation is
  +0.048. At series 28, the solar-hours rows carry 0.69 of arm SP's CRPS contrast with the control
  and 0.48 of the contrast of arm K with arm SP. Arm K's contrast with the control sums to nearly
  0, so the share of 5.97 that the shift analysis prints for that contrast carries no meaning.

## Disclosures

- **The second code review ran before the smoke run.** The plan put the smoke run first, then the
  fixes, then the second review. The `code_review`, `smoke_review`, and `second_review` markers hold
  identical hashes, all written after the smoke edits, so the markers do not record which version of
  the scripts each reviewer read. The `smoke_review` and `second_review` markers were written in the
  same minute (10:31 UTC on 2026-12-05), after the smoke-fix commit (10:27), so the second review did
  not see the smoke run's findings as separate input.
- **Two bugs found by the smoke run, and one found on the real data, were fixed after the
  reviews.** The smoke run found a bug in the figures script (the daytime-error chart read the
  difference rows as models) and a bug in the shift script (unnamed aggregate columns in the
  contrast-share analysis). The first run of the shift script on the real forecasts failed, because a
  valid time beyond the end of the solar grid indexed past the PV_Live load-factor array, and the
  fix bounds the index. All three are in post hoc scripts, and the headline numbers are unaffected.
  The hash of the shift script is recorded only in the `results_review` marker, so no code review saw
  the index fix.
- **The figures phase also failed on the real data.** The figures phase exited with code 1 at
  11:15:50 UTC, because the shift outputs were missing (the shift phase had failed 10 seconds
  earlier). The failure records are `K/logs/failure_shift_757_K_20261205T111539165545.json` and
  `K/logs/failure_figures_K_20261205T111551073132.json` in the data folder. Both phases succeeded on
  the second run.
- **The figures script was edited after the results review, and the marker was hashed again.** The
  edit made `daytime_error.svg` and `constants.svg` fit the 680-pixel text column (the panels are
  stacked), changed `daytime_error.svg` to show each arm's shift from the control, and limited the
  -0.05 mark in `headline_contrast.svg` to the CK rows (a grey tick instead of a dashed line). The
  edit also added the post hoc script `e00757_perfold.py` and its guard coverage. The
  `results_review` marker was rewritten with the new hashes of all scripts of the folder, and the
  figures phase and the per-fold phase ran after the rewrite. The other markers still hold the
  earlier hashes of the scripts they reviewed.
- **Docstrings and type-checker comments were edited after the last run, so the final scripts differ
  from every marker's hashes.** The edit wrapped docstring lines to 100 columns and added
  `# ty: ignore[unresolved-import]` comments on the imports of experiment 755's modules. No
  statement of code changed, and the 105 guard tests pass on the final files.
- **The plan's expectation for series 27's constants was corrected before any score.** The plan
  first expected series 27's constants to be close to 1. The smoke run's constants for the 2026-03
  fold were about 0.87 to 0.88, read from the stored path before any score, so the plan was
  corrected (the real constants at series 27 run from 0.829 to 1.027). The corrected prediction
  (CK within 0.05 of zero in either direction) held, at -0.0269.
- **No `plan_review` marker was written,** so the plan review that the plan required is not
  recorded. The markers `code_review`, `smoke_review`, `second_review`,
  `constants_frozen`, and `results_review` are present.
- **The origin test differs by 836 rows, which are unexplained.** See the Checks list.
- **No seed was added and no constant was changed after the first fit of arm K.** The constants
  were frozen before any fit and checked against the range of 0.4 to 1.3.
- **The run used 0.408 GPU-process-hours** (plan: about 0.6, note at 1.5, stop at 2.0). The GPU
  phases ran from 10:31 to 11:01 UTC on 2026-12-05. The data folder takes 2.5 GB (plan: about 2.1
  GB): arm K 1.76 GB, the gate arm K1 0.26 GB, and 0.46 GB of per-row losses in `scores/`.

## Possible follow-up experiments

**A possible next experiment would ask whether a constant chosen to match arm SP's shift of the
median between 09:00 and 15:30 UTC reproduces arm SP's gain at Bicker Fen.** These are possible
follow-ups, not commitments. Experiment 757's constant matched the mean of arm SP's scaled solar
column and moved the median between 09:00 and 15:30 UTC by 43% as much as arm SP did. A constant
chosen for the median shift (a larger reduction in the training solar column than the mean ratio
gives) would test the level-shift explanation directly. A simpler alternative, a daytime bias
correction of the median, needs no refit.

**Two further arms would separate the level from the timing.** An input that rises steadily with the
origin date and carries no capacity information would test whether arm SP's ratio acts only as a
marker of how recent each training row is. Arm SP's monthly ratios shuffled across the months of the
training window would keep the level of arm SP's ratio and destroy its timing. If the shuffled
ratios gain as much as arm SP, the timing is not needed. If they do not, the timing matters after
all. Any of these arms should be run with the same 12 folds and 10 seeds, because even with 12 folds
and 10 seeds CK's half-width was 0.0823, so fewer folds or seeds would hide a gain of that size.

## Method

### Architecture

- **The neural network is experiment 753's arm S, the lag-enabled mixture-density neural network of
  [experiment
  669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md),
  trained with series 28's sign repaired ([experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)).** Series 27 and 28 share one
  neural network whose weights are common except for a series embedding and the output offset. The
  neural network reads 37 lag-free columns and 8 lag columns. The 37 lag-free columns are 14 columns
  from the European Centre for Medium-Range Weather Forecasts (ECMWF) ensemble (the mean and the
  standard deviation of 7 variables at the series' H3 hexagonal grid cell), 21 calendar columns, and
  2 lead columns. The 8 lag columns hold power readings at least 3.5 hours old. The neural network
  also reads the thermal-lag and solar-gain columns of experiment 753.
- **The layers are experiment 574's modular network with experiment 591's shared lag encoder.** Each
  encoder and the mixer use Gaussian error linear unit (GELU) activations and dropout of 0.1. The
  series embedding is 8 wide. The weather encoder takes the 7 ensemble-mean weather columns, the
  embedding, and the extra weather columns of experiment 569, passes them through one hidden layer
  of 64, and outputs 32 values. The date-time encoder takes the 21 calendar columns and the
  embedding, and uses one hidden layer of 64 and 32 outputs. The lag encoder, shared by the day-ago
  and the week-ago lag with an 8-wide learned label of which lag it reads, uses one hidden layer of
  64 and 32 outputs. The mixer takes the weather, date-time, and lag encoders' outputs and the
  embedding (136 values; pre-training stops there). In step 2 and the fine-tune, the mixer also
  takes the 7 ensemble-spread columns and the 2 lead columns (145 values). The mixer passes its
  input through two hidden layers of 64 and outputs 9 values. A slow output offset, interpolated
  between knots, is added to the mixture's component means.
- **The mixture has 3 Gaussian components, and the quantiles come from the mixture's cumulative
  distribution.** The 9 mixer outputs are 3 log weights, 3 means, and 3 log standard deviations
  (clamped between -3 and 3) of the standardised target `z = (power / capacity - mean) / std`, with
  one mean and standard deviation per series. For each row, the 13 delivery quantile levels (0.01,
  0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99) are found by 40 steps
  of bisection on the mixture's cumulative distribution between -40 and +40 standardised units, and
  then converted back to a share of capacity.
- **Arm S adds two solar columns to the weather encoder.** The first is `u`, the solar load factor
  from the ensemble-mean shortwave radiation, and the second is `softmin(u, k_g)`, a soft clip of
  `u` at a learnable level `k_g` per grid supply point. The neural network class is experiment
  755's `CapSolarLagMdn`, unchanged.
- **Arm K multiplies both solar columns by a constant `c` on every training row and by 1 on every
  test row.** A constant on every row, test rows included, would be absorbed by the learned
  weights and would test nothing. The only difference from arm SP is the ratio column: arm SP's
  varies with each row's origin month (`r(o) = C(month_start(o)) / C(refit)`, where `C` is
  experiment 755's surrogate-probe capacity path and `refit` is the first day of the fold's test
  month), and arm K's is one number per fold, series, and stage. Arm K holds no information about
  when capacity grew, and arm SP's ratio is exactly 1 on every test row, so both arms act only
  through their training rows.
- **Each constant matches the loss-weighted mean of arm SP's scaled solar column over one training
  stage's rows.** The constant is `c(m, g, stage) = sum(w * r_SP * u) / sum(w * u)`, summed over the
  stage's training rows of series `g` in fold `m`, where `w` is the stage's loss weight, `r_SP` is
  the ratio that arm SP's code gives the row, and `u` is the row's solar load factor as the neural
  network computes it. The early-stopping rows are left out of the sum and receive the same
  constant. Weighting by `u` gives the summer middays that carry the solar signal the most weight,
  whereas a plain mean of `r_SP` would weight night rows, where `u` is 0, equally with summer
  middays.
- **Each training stage has its own constant.** Step 2 weights every row equally. The fine-tune
  weights each row by `0.5 ** (age / 90)`, where `age` is the row's valid time's distance from the
  refit in days. A constant shared across stages would match only one stage's weighting, and a
  constant shared across folds would read rows after a fold's refit. The table of 48 constants (12
  folds, 2 series, 2 stages) also holds the constant weighted by `u` squared, the plain mean of
  `r_SP`, the row counts, and the mismatch of the second solar column.
- **The constants are computed once, in a short GPU phase, and frozen before any fit.** The phase
  builds each fold's training rows with experiment 753's solar patches, computes `r_SP` with
  experiment 755's `ratio_column` on a hash-checked copy of experiment 755's frozen path table,
  computes `u` with experiment 753's `load_factor_u`, and selects each stage's rows and weights
  with the same row-selection and embargo functions the fits call. Every fit refuses to start if
  the table's hash differs from the hash in the `constants_frozen` marker. The phase stops before
  any fit if a constant is not finite or lies outside 0.4 to 1.3.
- **Every input to a constant is known at the fold's refit.** The training rows end 3.5 hours before
  the refit, the newest 3 days of targets are embargoed, and no row's origin is after the refit.
  Arm SP's ratio on a training row reads the path knot at the start of the row's origin month and
  the knot at the refit, and each knot reads data that end at least 7 days before the knot. The
  load factor `u` on a training row comes from the ensemble run issued before that row's origin.
  The phase never builds a test row, and every test row's ratio is exactly 1.
- **Arm K1 is a known-answer gate and not a scored arm.** Arm K1 runs arm K's code with `c` fixed
  at 1, on folds 2025-12 and 2026-06 with seed 0, and must reproduce experiment 753's stored arm S
  to within 1e-3 of capacity.

### Training regime

- **The experiment reuses experiment 753's pre-training.** Arm K copies arm S's 120 stored
  pre-trained states (12 folds, 10 seeds), checks their hashes against experiment 753's, and runs
  step 2, fine-tuning, assembly, and readout. The weather encoder is frozen after pre-training, so
  the scaling acts in step 2 and the fine-tune only, through encoder weights learned on unscaled
  `u`.
- **The loss is the mixture's negative log-likelihood.** Each row's loss is the negative
  log-likelihood of the standardised target under the 3-component mixture, and a batch's loss is the
  mean of the rows' losses weighted by the stage's row weights (every row 1 in step 2, and `0.5 **
  (age / 90)` in the fine-tune). The loss has no other term except a smoothness penalty on the
  output offset's knots (weight 10).
- **The optimiser settings come from experiments 510 and 574.** AdamW with weight decay 1e-3, a
  learning rate of 2e-4 for the trainable weights and 5e-4 for the fresh mixer of step 2, batch size
  8,192 rows, gradient norm clipped at 1.0, and each epoch drawing a random 20% of the training rows.
  The weather and date-time encoders stay frozen in step 2 and in the fine-tune, with dropout off.
  The validation loss uses up to 200,000 rows.
- **The recipe is experiment 669's.** Step 2 uses a fresh mixer (seed 12345) and frozen encoders.
  The fine-tune starts from the step-2 weights, weights each row by `0.5 ** (age / 90)` over the 730
  days before the cut-off (targets ending 3.5 hours before it, a 3-day embargo), and drops the lag
  columns on 30% of origin days (on 15% of those days, only the day-ago lag). Every stage uses AdamW
  ([Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101)), at most 60 epochs, and early
  stopping after 8 epochs without improvement. In the stored loss histories of arm K, every one of
  the 240 fits stopped exactly 8 epochs after its best epoch, and the longest fit ran 40 epochs.
- **Folds and seeds.** Experiment 669's 12 monthly folds (2025-11 to 2026-10), refitted on the first
  of each month, with daily origins at 12:00 UTC and a 14-day horizon, and seeds 0 to 9. Arm K has
  120 step-2 fits and 120 fine-tunes. Arms S1 and SP are experiment 753's and experiment 755's
  stored forecasts for the same folds and seeds, and are not refitted, so the two stored arms
  save 240 step-2 fits and 240 fine-tunes.
- **Training data and weather.** Readings are the cleaned readings of [experiment
  398](../00398-load-shift-event-rescore-without-flagged-zero-actuals/result.md) (flagged
  zero readings dropped) with series 28's sign repaired, from a hash-checked copy of experiment
  753's `observed.parquet`. Weather is the ECMWF ensemble run issued before the origin, with ERA5
  and Copernicus Atmosphere Monitoring Service pseudo-runs in pre-training. Folds whose test months
  fall after June 2026 train on rows from July 2026 onwards, as every earlier refit of this neural
  network did, and no scored valid time on or after 2026-07-01 informs any choice.
- **Compute.** The run used 0.408 GPU-process-hours. Every phase ran in a memory-capped
  `systemd-run` scope (16 GB for GPU phases, 6 GB for scoring) pinned to cores 8 to 15, with one
  Basic Linear Algebra Subprograms (BLAS) thread, and at most one GPU process of this experiment at
  a time. The scoring, checks, and shift phases peaked at 1,332 MB of resident memory (the scorer).
  The per-phase time log is in the data folder.

### Measurement

- **Rows and truth.** The primary rows are the forecasts at leads above 0 and up to 120 hours from
  the 12:00 UTC origin with valid times before 2026-07-01 (57,470 rows per series, 8 origin-month
  blocks). The all-leads rows are 157,906 per series and the 12-month rows are 243,437. The truth is
  the cleaned readings with series 28 right-signed. Series 28 decides the verdict, and series 27 is
  descriptive.
- **Contrasts and intervals.** CK is arm K minus arm S1, and CKP is arm K minus arm SP, each the
  13-level CRPS of one arm's 10-seed quantile average minus the other's (2 times the mean pinball
  loss over NGED's 13 delivery quantile levels, in points of effective capacity). Each interval is
  the point plus or minus z = 2.2414 (97.5%, a Bonferroni correction over the 2 contrasts) times the
  square root of the data variance (a month-block bootstrap, 20,000 resamples) plus the seed
  variance. The seed variance is the delete-one-seed jackknife of the contrast itself, leaving seed
  `i` out of both arms, because the three arms share seeds and pre-trained weights. A t interval
  with 7 degrees of freedom over the 8 blocks is reported beside it.
- **Verdict map.** CK is supported if its upper bound is below 0 and at least 7 of 10 seed pairs are
  below 0, refuted if its lower bound is at or above 0, and inconclusive otherwise. The share s is
  CK divided by CP. The experiment is supported (the gain is a level shift) if CK is supported,
  CKP's lower bound is at or below 0, and s is at least 0.5. It is partly supported if CK is
  supported and either CKP's lower bound is above 0 or s is below 0.5. It is refuted if CK is
  refuted, or if CK is inconclusive and CKP's lower bound is above 0. Otherwise the result is
  inconclusive. The size prediction is the point estimate of CK at or below -0.05, and the formal
  size test is met if CK's upper bound is at or below -0.05, failed if CK's lower bound is above
  -0.05, and not shown otherwise. The threshold for CK is 0 points, because a fixed multiplication
  of an existing column adds no model, data feed, or pipeline step. No adoption follows, because
  the constants come from the surrogate-probe capacity path. Series 27, all 12 months, the lead
  bands, and the solar hours are descriptive.
- **Metrics and baselines.** CRPS in points of effective capacity (series 27 is 384.3 MW and series
  28 is 170.9 MW), the normalised mean absolute error of the median, the mean error of the median
  in MW, and tail coverage and pinball loss. The baselines are month-by-half-hour climatology and
  the production manual heuristic, as experiment 740 stored them.
- **Gates and stop rules.** The known-answer gate K1, the scorer's reproduction of CP (the point to
  1e-8 and the interval to 1e-6), and the checks on the constants must pass. The run stops on a
  failed guard test, a path-table hash mismatch, a constant outside 0.4 to 1.3, a failed gate, a
  non-finite loss, more than 2.0 GPU-process-hours, or a scorer that does not reproduce CP.
- **Noise floor.** [Experiment 750](../00750-gsp-lag-network-ten-seeds/result.md) measured a
  half-width of 0.12 points at series 28 for 10 seeds against 10 independent seeds, and experiment
  755's paired contrast CP had a half-width of 0.0527 and a minimum detectable effect of 0.0724. The
  plan expected about 0.05 for CK and CKP, and the measured values are 0.0823 and 0.0616.
- **Planned checks.** The shift analysis (the mean error of the median in solar hours and at other
  hours, the share of each contrast in solar hours, the reconstruction, the load-factor deciles, and
  the per-origin link), the constants table, the clip level, the tail table, the top-decile error,
  the error slope, the window-edge excess, and the median minus the mean.
- **Reviews that ran.** The review markers record a code review, a smoke review, a second review
  of the fixed code, and a results review (the plan assigns each to Opus), and a fresh Opus agent
  ran the audit, with its findings triaged above. The review of the write-up against the printed
  report and the prose review that the plan lists are not recorded on this page.
- **Standing practices.** Monthly refits, cleaned readings, saved models, reuse of stored
  forecasts, tails reported, example forecasts plotted, loss histories saved and plotted,
  origin-time inputs shown by test, streamed scoring with the peak memory stated, a per-phase time
  log, and the hash of every reviewed script recorded.

## Files

- **`ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column/e00757_common.py`**:
  the constants, paths, review markers, root binding, and the constant column that replaces
  experiment 755's ratio column.
- **`e00757_fit.py`**: the per-arm fit wrapper (constant phase, origin test, step 2, fine-tuning,
  assembly, and readout) of arms K and K1, which imports the reviewed code of experiments 755 and
  753 and edits none of it.
- **`e00757_gate.py`**: the known-answer gate of arm K1 against experiment 753's arm S.
- **`e00757_score.py`**: the per-row losses and seed-jackknife sums of arms S1, SP, and K, and the
  scorer's known-answer check against experiment 755's CP.
- **`e00757_report.py`**: prints every number the page quotes and writes the headline numbers.
- **`e00757_checks.py`**: experiment 753's checks (top decile, clip level, smoothness, median minus
  mean, window edge, error slope, error of the median beside each contrast, tails), run on the
  three arms.
- **`e00757_shift.py`**: the shift analysis (the error of the median in solar hours, the share of
  each contrast carried by solar hours, the reconstruction, the load-factor deciles, and the
  per-origin link).
- **`e00757_perfold.py`**: the post hoc per-fold table of the shift of the median in solar hours and
  at night at series 28, run through `gpu.sh` with its output kept in `logs/perfold_stdout.txt`.
- **`e00757_figures.py`**: draws the charts of this page.
- **`gpu.sh`, `run_fits.sh`, and `run_score.sh`**: the launcher (the review-marker check, the
  memory-capped scope, the core pinning, and the time log) and the chains for the fits and the
  scoring.
- **`test_e00757_guards.py`**: guard tests of the constants, the origin-time argument, the shared
  data folders, and the anonymisation scan.
- **Charts not shown above, in this folder:** `seed_pairs.svg` (each seed's CRPS difference at
  series 28 for CK, CP, and CKP), `crps_contrast_by_lead.svg` (the three contrasts by lead band),
  `loss_histories.svg` (arm K's fine-tuning loss in the 2026-03 fold, one line per seed), and
  `forecast_examples_series_27.svg` and `forecast_examples_series_28.svg` (a day-ahead and a
  14-day forecast from a winter origin, 14 January 2026, and a summer origin, 10 June 2026, with
  the 10-seed medians of the control, arm SP, and arm K).
- **The audit's scratch code** (`.claude/scratch/e757_audit/`) is not committed. The audit's
  leave-one-block-out and seed-7 deletion numbers, and its reconstruction of the shift split, come
  from that code.
- **`data/ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column/`**: written by the
  experiment. It holds `K/` and `K1/` (the fitted neural networks, forecasts, and checks of arm K
  and the gate arm; arm K's loss histories are in `K/arm_R/work/gsp/loss_history/`, and `K/logs/`
  holds the failure records and `peaks.jsonl`, the peak resident memory of each phase), `inputs/`
  (`constants.parquet`, the 48 constants with the `u`-squared constant, the mean ratio, the row
  counts, and the second-column mismatch; the copy of experiment 755's path table and its hash
  record; the copied solar grid), `scores/` (`headline.json`, `checks.json`, `meta.json`, `losses/`
  with the per-row losses of every model by month, and `edge/` with the window-edge rows), `shift/`
  (five CSV files of the shift analysis), `logs/` (`report.txt`, `checks.txt`,
  `checks_stdout.txt`, `shift.txt`, `shift_stdout.txt`, `perfold_stdout.txt`, and
  `phase_times.tsv`), and `reviews/` (the review markers). The metered-generator data do not enter
  any file.
- **`data/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/`**: read, arm
  S's 120 pre-trained states, its stored forecasts (arm S1), and the cleaned readings, from
  [experiment 753](../00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md).
- **`data/ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test/`**: read, the frozen
  surrogate-probe path table and arm SP's stored forecasts, from [experiment
  755](../00755-gsp-pv-capacity-three-methods-and-s-cap-test/result.md).
- **`data/ml-experiments/briefs/e757_audit.md`**: the audit report, private.
