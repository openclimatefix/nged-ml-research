# Experiment 777 results audit (Opus, read-only)

**The stored numbers reproduce, and the verdicts follow the pre-registered rules; no contrast is
wrong.** My own code rebuilt the served forecasts of R2, TA, PB, and PA from the per-seed tables in
`fits/` and part 1's `base_rows.parquet` and `farm_days.parquet` (seed mean, sorted, zero where the
PM daylight flag is False; my own 14-day blocks agree with the stored ones). The all-seeds points
match `contrasts.parquet` to 5 decimals: CRPS R2 3.09591, TA 3.09712, PB 3.09606, PA 3.10742 points;
B R2 6.499%, TA 2.096%, PB 2.306%, PA 1.048%; T R2 0.47817, TA 0.47599; share above q99 R2 1.305%,
TA 0.995%, PB 1.014%, PA 0.679%. PA equals R2 × 1.025 to 2e-6 MW. A simpler bootstrap (300 seed
draws × 50 block resamples, paired, no sqrt(n/(n-1)) inflation) gives centred 99.82% intervals TA−R2
CRPS +0.0012 [−0.0200, +0.0242] (scorer [−0.0201, +0.0234]), TA−R2 B −4.40 [−15.21, +0.32] (scorer
[−14.99, +0.23]), PB−R2 B upper −0.13 (scorer −0.08), TA−PA CRPS [−0.0454, +0.0159] (scorer
[−0.0455, +0.0175]), TA−PB 95% CRPS [−0.0100, +0.0128] and B [−1.24, +0.56]. Every difference is
Monte Carlo noise.

**Trigger 1 (a control fails) fires for arm F only.** The margins, the smoke known answer, the
blocks control (12 of 18 blocks), and K5 (R2−PM30 −0.0072 against a 0.0290 tolerance) pass. Arm F's
estimator fails bars 1, 3, 4, and 5: only one farm saturates at the known-answer threshold, so only
one farm is tested; the level interval covers planted truth on 74% of update days (bar 3 needs 85%
to 95%); bar 5 covers 73% of 37 update days; bar 4's positive-control farm never saturates. Arm F's
line is `inconclusive` by first match (a), the failed bars; the failed activity gate (1 active farm
of 3, 15.0% of headline rows away from the fallback) is a consequence, and the page must give the
bars first. The plan's printout of the smallest fitted component standard deviation is missing for
all 180 fits of arms C, D, and E.

**Trigger 2 fires: the predicted `partly supported` became `not supported`, for two reasons that
each suffice, and neither is evidence of harm.** (i) The guard's CRPS limit cannot be met by a
retrained arm: the frozen 30-seed standard deviation, 0.00513 points (written before any fit), gives
a two-forecast difference of 0.0073 and a 99.82% half-width of about 3.12 × 0.0073 = 0.0226, above
+0.02, so TA needed a point estimate below about −0.003 to pass. TA's upper end, +0.0234, fails by
that width alone; C (+0.0290), D, and E fail the same way. PB passes because it reuses R2's neural
networks, so the seed noise cancels (PB−R2 CRPS +0.00015 [−0.0004, +0.0006]). (ii) Independently,
K1-B's upper end is +0.23, above zero, so rule (c)/(d) fails on believability too. The guard as
written reproduces: TA fails only `crps_upper_below_0.02`. TA's `not supported` stands under the
rule, but the page should say that TA and PB are `equivalent` (TA−PB 95% CRPS half-width 0.0113
against a margin of 0.0290; B half-width 0.92 against 1.73) and that the two lines differ because of
retraining noise in the guard and a B upper end that sits 0.31 points on the other side of zero, not
because training with the margin harms the forecast. Two other predictions failed: (10) arm C's
spread ends below 0.02 at three farms, not five (about 0.033 and 0.066 at two farms); (13) arm F did
not fit.

**PB's `supported` is fragile.** Its B upper end is −0.08 under the pre-registered centred interval,
but the plain percentile interval of my bootstrap puts the upper end at 0.00, so the line rests on
the interval convention. The centred interval also reaches impossible values (B lower ends near −15
when R2's B is 6.5), because B is bounded and skewed.

**Trigger 3 fires formally on K1 only, at noise level.** TA−R2: CRPS +0.0012, MAE of the median
−0.0006 [−0.112, +0.119], MAE of the mean forecast −0.0118; each is under 10% of its half-width.
PB−R2: CRPS +0.00015, MAE of the median +0.0010, mean −0.0038. PA−R2: CRPS +0.0115, median +0.032,
mean −0.056 (lifting the forecast helps the mean, which sits below the median). The median minus the
mean forecast is +0.72 to +0.97 points at every farm for R2, and TA moves it by at most +0.035; the
farms' MAE of the median for R2 runs 10.8 to 13.7 points. TA leaves the clear-row median where R2
has it (42.58 against 42.57 points; PA 43.63), as the plan predicted.

**Trigger 4 does not fire.** Leaving out each farm in turn keeps TA−R2 in B between −3.47 and −5.40
points and in CRPS between +0.0004 and +0.0018, and no guard or B condition changes direction.
Leaving out each block keeps B negative, but block 12 (origins in the second half of April) holds 16
of R2's 31 failing farm-days and none of TA's; without it TA−R2 in B is −1.18 [−4.00, +0.77] (K1-L),
and PB−R2 −0.95. Half the believability gain sits in one fortnight. One farm's per-farm CRPS change
(+0.0054) is more than twice the median, a prompt that the leave-one-farm-out above answers.

**Trigger 5 fires formally, without a method fault.** Arm E (nested in D, no spread) beats D in CRPS
by −0.0064 [−0.0474, +0.0320], noise; D beats E in B by 6.71 [+0.71, +13.68]. PD−R2 (−0.0083) and
PE−R2 (−0.0152) are not nested comparisons: PD and PE carry the per-farm scale, and both sit well
inside half-widths near 0.05. The controls that should change nothing stay inside their intervals:
PB−R2 q01 pinball is exactly 0; E−PE CRPS +0.0006 [−0.0005, +0.0019]; D−PD +0.0001 [−0.0011,
+0.0012]. In the tables, E and PE are bit-identical at refit 1 and differ at refit 3 only where the
mixture quantile exceeds 1 (15.6% of rows at q99, 0.02% at q50), and D and PD likewise, so PD and PE
isolate the cap as the plan defines it.

**Trigger 6 does not fire.** K4 (PA−R2) CRPS at 99.82% is 0.0483 wide against part 1's arm A
interval of 0.0446 at 99.44%; K1 is 0.0435 wide. PA's absolute B, 1.05% [0.24, 2.31] at 95%, equals
part 1's arm A. **Trigger 7** applies to any port of PB: the gain rests on part 1's 477 farm-days,
half of it in one block, and is unreplicated until the block from 2026-07-01.

**Arms D and E learn a yield scale, not a capacity, and the bound binds.** In both arms at least one
farm sits at the −10% bound in every seed at refits 2 and 3. At that farm arm E caps the forecast
below `capacity_before`, and its B there is far above R2's. E's pooled B, 10.5%, is worse than R2's
and worse than PA's by 9.43 [+3.23, +15.47]. Observed peaks exceed the learned scale, so the scale
measures yield against the pooled neural network. D's B gain over R2 (−2.94) comes from the moved
cap (D−PD −4.40; PD−R2 +1.47). The page must not tie the farm at the bound to any experiment 618
per-farm finding, and the per-farm detail is kept out of this file for that reason.

**The believability gain of TA and PB is the higher cap, not a wider upper spread.** The mean daily
q99 peak on the 477 farm-days rises from 89.53% of stored capacity (R2) to 90.69% (TA) and 90.62%
(PB), against 91.77% for PA and a mean observed peak of 76.5%. The q99 minus q50 on forecast-clear
rows widens by 0.27 points for TA and 0.24 for PB (15.14 for R2), and the clip-binding share falls
from 43.2% to 36.3% and 36.5%. The share of forecast-clear rows above q99 falls from 1.52% to 0.86%
(TA) and 0.91% (PB); over all headline rows R2's 1.31% moves to 1.00%, nearer the nominal 1%.

**Anonymisation passes for the committed SVGs and folder.** Their visible text carries no date, farm
label on a time series, identifier, coordinates, or megawatts, data marks carry no ARIA labels, and
no site coordinate or capacity string appears in either folder. The fit tables, `gates.json`, and
`identifiability/` use the dataset's site keys, which differ from part 1's labels at five of six
farms; quote nothing from them by key. Figures 7 and 8 and `now.parquet` stay private.

**Numbers the write-up must quote (99.82% unless marked).** K1: B −4.40 [−14.99, +0.23]; CRPS
+0.0012 [−0.0201, +0.0234]; q01 +0.0004 [−0.0009, +0.0017]; T −0.0022 [−0.0182, +0.0089]; MAE of the
median −0.0006. K2 CRPS −0.0103 [−0.0455, +0.0175]. KB1: B −4.19 [−14.81, −0.08]; CRPS +0.0001
[−0.0004, +0.0006]; T −0.0009 [−0.0099, +0.0037]. K1-L B −1.18 [−4.00, +0.77]. K3 (95%): CRPS
+0.0011 [−0.0099, +0.0127], B −0.21 [−1.29, +0.56], margins 0.0290 and 1.73. K4: B −5.45 [−16.24,
−0.90], CRPS +0.0115 [−0.0122, +0.0361]. K5 (95%) CRPS −0.0072 [−0.0260, +0.0094]. KC1 B −4.82
[−15.36, +0.24], CRPS −0.0028 [−0.0304, +0.0290]; KD1 B −2.94 [−14.80, +5.12]; KE1 B +3.77 [−5.81,
+12.33]; KE2 B +9.43; K6 E−D B +6.71 [+0.71, +13.68]. Absolute B: R2 6.50%, TA 2.10%, PB 2.31%, PA
1.05%, C 1.89%, D 3.77%, E 10.48%.

**Caveats the reader needs.** The 477 farm-days are the ones on which part 1 measured the margin's
gain, and believability became the deciding measure after that, so the gain is not independent
evidence; a port of PB needs the block from 2026-07-01. Half the gain sits in one April fortnight.
The guard's +0.02 CRPS limit is narrower than the retraining noise of any fitted arm, which the plan
could have computed before the fits, so the `not supported` lines of TA, C, D, and E say that the
data cannot rule out harm of +0.02 points, not that harm was found. For NGED, the capacity estimator
is uncalibrated: one farm was testable, its 90% interval covered planted truth 74% of the time, and
the other farms fall back to `capacity_before`, so the deliverable cannot give a calibrated
"capacity now" for any farm.
