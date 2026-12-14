---
id: "00796"
slug: solar-a2-band-recalibration
title: >-
  Can the forecast ranges of the solar neural network trained on CAMS and ERA5 and fed ENS (arm
  A2) be
  recalibrated so that its CRPS is no worse than the ENS-trained network's (arm E0), with A2's
  median
  and autumn bias gain unchanged?
theme: generator-forecasting
also_relevant_to:
  - metered-solar-farms
status: finished
kind: other
date: 2026-12-13
size: >-
  Anything else, light tier. (1) Stores private Parquet tables of recalibrated quantiles per refit
  and a facts file; fits no neural network and uses no GPU (0 GPU-process-hours; about 1 CPU-
  process-hour
  planned). (2) Two candidate designs test the hypothesis (a borrowed band shape, A2W, and a
  trailing spread scaling, A2S); both are fixed here before any number is computed. (3) Spans
  code from experiments 666, 788, 792, and 795, imported unchanged. (4) Touches no serving path, no
  degradation rule, and no production package. (5) Changes no contract. Reviews: a fresh Opus
  review of this plan, a fresh Opus light-tier review of the new code and the reused-code diff (a
  verdict file ending PASS, no markers), a fresh Opus review of the write-up, the manager's audit,
  and a Sonnet prose review.
hypothesis: >-
  Replacing the 11 quantiles of A2 by quantiles with A2's median and a recalibrated spread gives a
  forecast whose daylight CRPS over the 14 origin months of block Y is no more than 0.10 points of
  capacity above that of E0, while the median, and with it the bias gain of experiment 795 (3.77
  points of capacity over the four autumn months), is unchanged. Two recalibrations are tested. A2W
  puts E0's offsets from E0's median around A2's median. A2S widens A2's own offsets by a factor
  found from A2's errors over the trailing 28 days, separately for the lower and upper halves and
  for each of 14 lead-day bands. The mechanism is that A2 trains on weather without forecast error
  and so produces bands that are too narrow (68% to 71% of observations inside its 5th to 95th
  percentile band, against 88% to 89% for E0).
prediction: >-
  Written before any score. H_x is CRPS(x) minus CRPS(E0), in points of capacity, positive when x is
  worse. The predictions are the brief's own expectation, copied. A2W: H over Y -0.15 (-0.35 to
  +0.05); H over Y10 -0.15 (-0.40 to +0.10); H over D -0.10 (-0.50 to +0.30); H over K -0.20 (-0.60
  to +0.20); share inside the 5th to 95th percentile band (inside90) over Y 87% to 89%; share above
  q99 about 2%; verdict `supported`. A2S: H over Y +0.05 (-0.15 to +0.25); H over Y10 +0.05 (-0.20
  to +0.30); H over D +0.10 (-0.30 to +0.50); H over K -0.10 (-0.50 to +0.30); inside90 over Y 86%
  to 90%; share above q99 about 1.5%; verdict `partly supported` or `supported`. Bias B and mean
  absolute error of A2W and A2S equal A2's to 1e-9. E0R (the scaling applied to E0) improves E0's
  CRPS by less than A2S improves A2's.
decision_rule: >-
  Written before any score. Rows, truth, and blocks are experiment 795's. Y: the 14 origin months
  2025-09 to 2026-10 without experiment 788's data gap. Y10: the 10 months of Y outside D. D:
  origin months 2025-09, 2025-10, 2026-09, 2026-10. K: runs 2026-11-01 to 2026-11-27, scored once,
  after the Y and D facts are committed. Deciding contrast per candidate x in {A2W, A2S}: H_x over
  Y,
  97.5% interval (Bonferroni across the two candidates), inflated by the square root of 4/3, 20,000
  resamples of the four origin blocks of each month, one set of draws for every arm, RNG seed 796.
  Non-inferiority margin +0.10 points of CRPS (1.4% of E0's 7.09 over Y; under a fifth of A2's
  harm of 0.56), kept by the manager. The mapping from results to a verdict for x is in "Verdict
  mapping" below; the experiment's verdict is the better of the two candidates'. Calibration
  conditions over Y, on point estimates: inside90 between 85% and 95%, and share above q99 at most
  2.5%.
benchmark: >-
  Arm E0 (trained and fed on ENS), arm A2 (trained on CAMS and ERA5, fed ENS), arm E0B (E0 with a
  trailing 28-day bias correction), all from experiment 795's stored quantile tables, seeds 310 to
  319. Descriptive: E0R (E0 with A2S's procedure), A2W-B (A2W with A2's trailing bias ratio), and a
  seed-split null of A2W.
row_set_id: solar_origins_2025-09_to_2026-11_v1
metric: >-
  Daylight continuous ranked probability score (CRPS, twice the mean pinball loss over 11
  quantile levels) in points of stored effective capacity; with the bias statistic B, the mean
  absolute error (MAE) of the median, the q01, q05, q95, and q99 pinball losses, the share of
  observations above q99, inside90, and the share below q05.
verdict: partly supported
best_arm: >-
  A2S (A2 with a trailing 28-day spread scaling, A2's median unchanged): CRPS 7.13 points of
  capacity over the 14 origin months, against 7.09 for E0 and 7.65 for A2.
headline: >-
  Widening A2's forecast ranges by factors learned from A2's own last 28 days of errors (A2S)
  removes
  0.52 of the 0.56 points of CRPS that A2 lost against E0, with A2's median and autumn bias gain
  unchanged. A2S is 0.045 points worse than E0 (97.5% interval -0.071 to +0.166), which is inside
  the
  +0.10 margin as a point estimate but not as an interval.
lessons: >-
  A2's CRPS harm is almost entirely a width problem: a scaling of the offsets from the median, with
  no change to the median, brings A2 to within 0.05 of E0 (A2S minus E0 +0.045, upper bound
  +0.166). E0's own band shape does not fit A2's median (A2W minus E0 +0.122, with 84.7% of
  observations inside the 5% to 95% band), so
  the borrowed shape is worse than the trailing scaling. Over the 14 months the same scaling leaves
  E0's CRPS unchanged (+0.006), so the gain belongs to A2's bands being too narrow, not to the
  scaling machinery; in November 2026 it lowers E0's CRPS by 0.25 (interval -0.36 to +0.00),
  because the two halves scale separately and so also shift a band around a biased median. A2S
  leaves A2's November 2026 bias of 6.0 points in place, where E0B is at 1.7.
take_home_message: >-
  The solar neural network trained on past-weather estimates forecasts the middle of the power range
  better than the ensemble-trained neural network but states ranges that are too narrow. Widening
  those ranges by how wrong the neural network was over the last 28 days brings its probabilistic
  score back to the ensemble-trained neural network's level, to within 0.05 points of capacity on
  the score, so the median of the neural network trained on past-weather estimates can be used with
  widened ranges. The ranges are slightly too wide (93% of observations
  fall inside a band meant to hold 90%), and the result could not rule out a loss of 0.17 points,
  so it is a candidate and not a settled gain.
production_status: candidate
adopted_in: none
advice:
  - >-
    Give A2's median recalibrated bands by scaling its offsets from the median with factors learned
    from A2's own trailing 28 days (lower and upper half, 14 lead-day bands), not by borrowing
    the ENS-trained neural network's band shape (A2S against A2W over Y).
  - >-
    Before porting A2S, compare it with the trailing 28-day bias correction of the ENS-trained
    neural network on both bias and CRPS: A2S has the lower CRPS over Y (-0.24, interval -0.40 to
    -0.09), but in November 2026 A2S keeps A2's bias of 6.0 points where E0B has 1.7 (the K block).
  - >-
    Expect wider factors at long leads: A2S's mean factor grows from 1.5 (lower half) and 1.3
    (upper half) at 12 to 36 hours to about 2.2 and 1.7 at 12 to 14 days (the A2S factors figure).
  - >-
    Do not test a scaling on the ensemble-trained neural network expecting a gain over the 14
    months: the same scaling changes E0's CRPS by +0.006 (E0R over Y), so the spread of E0 is
    already about right there.
---

We asked whether the forecast ranges of a solar neural network can be repaired after the fact,
without refitting. The network is arm A2 of [experiment
795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md): it trains on
estimates of past weather (CAMS, the Copernicus Atmosphere Monitoring Service's satellite-derived
irradiance, and ERA5, the European Centre for Medium-Range Weather Forecasts' (ECMWF's) reanalysis
of
past weather) and is fed ENS, ECMWF's 51-member ensemble forecast, when it forecasts. Its median has
a smaller autumn bias than the median of arm E0, the same network trained on ENS. Its forecast
ranges (the 11 quantiles from the 1st to the 99th percentile of power) are too narrow, so its
continuous ranked probability score (CRPS, a score for the whole forecast range; smaller is better)
is 0.56 points of capacity worse than E0's. We kept A2's median and rebuilt the ranges two ways,
from
the quantiles stored by experiment 795. **Scaling A2's ranges by factors learned from A2's own last
28 days of errors (A2S) brings the CRPS back to within 0.045 points of E0's, but the interval is too
wide to call the result non-inferior, so the verdict is `partly supported`.** Borrowing E0's range
shape (A2W) does not work.

**Every block except K was scored before for A2 and E0.** The idea of widening A2's ranges comes
from that earlier score. The two candidates and every setting (window, grid, bands, margin) were
fixed in the plan before any A2W or A2S number existed, and nothing changed after the first score.
Block K (runs of November 2026) is fresh for A2W and A2S only. The page keeps the registered verdict
mapping and does not read the numbers differently after the fact.

## Verdict

The score is the daylight CRPS (twice the mean pinball loss over the 11 quantile levels) in points
of
stored effective capacity, over the daylight half-hours (sun at least 5 degrees up) of the six
metered solar farms, on 00 UTC runs at leads of 12 to 347.5 hours. The arms:

- **E0:** trained and fed on ENS (experiment 795's control).
- **A2:** trained on CAMS and ERA5, fed ENS (experiment 795's reference).
- **A2W:** A2's median with E0's offsets from E0's median, row by row (no parameters).
- **A2S:** A2 with its offsets from the median multiplied by a factor for the lower half (q01 to
  q40)
  and one for the upper half (q60 to q99), found for each run and each of 14 lead-day bands from
  A2's
  pinball losses over the 27 whole days ending one day before the run's origin.
- **E0B:** E0 multiplied by its trailing 28-day bias ratio (experiment 795's best production-ready
  forecast without new data).

The blocks are Y (14 origin months, the deciding block), Y10 (the 10 months of Y outside D), D (the
four autumn months, September and October of 2025 and 2026), and K (November 2026). Cells show the
CRPS with its 95% interval.

| Arm | Y (14 months) | Y10 (other 10 months) | D (4 autumn months) | K (Nov 2026) |
|---|---|---|---|---|
| E0 | 7.09 (6.88 to 7.29) | 6.76 (6.50 to 7.01) | 7.91 (7.58 to 8.27) | 6.65 (4.80 to 7.92) |
| E0B | 7.37 (7.13 to 7.62) | 7.14 (6.82 to 7.46) | 7.95 (7.65 to 8.28) | 6.71 (5.78 to 7.39) |
| A2 | 7.65 (7.39 to 7.92) | 7.29 (6.95 to 7.64) | 8.54 (8.21 to 8.92) | 7.59 (5.53 to 9.10) |
| A2W | 7.21 (7.01 to 7.42) | 6.84 (6.58 to 7.10) | 8.13 (7.81 to 8.47) | 6.66 (5.35 to 7.68) |
| A2S | 7.13 (6.93 to 7.34) | 6.83 (6.56 to 7.09) | 7.89 (7.65 to 8.19) | 6.73 (5.24 to 7.84) |
| E0R (E0 with A2S's scaling) | 7.09 (6.89 to 7.30) | 6.78 (6.52 to 7.03) | 7.87 (7.55 to 8.23) | 6.40 (4.80 to 7.56) |

Inside90 is the percentage of observations between the 5th and 95th percentile of the forecast (90
is ideal), and "above q99" the percentage above the 99th percentile (1 is ideal). B is the bias
statistic (the mean over the months of the absolute monthly mean error of the median, points of
capacity) and MAE the mean absolute error of the median; B and MAE of A2W and A2S equal A2's to
1e-9, because their median is A2's.

| Arm | Inside90 Y | Above q99 Y | Inside90 D | Above q99 D | Inside90 K | Above q99 K | B Y | B D | MAE Y |
|---|---|---|---|---|---|---|---|---|---|
| E0 | 88.91 | 1.31 | 88.22 | 1.55 | 86.09 | 4.81 | 3.44 | 5.46 | 13.69 |
| E0B | 87.40 | 4.21 | 91.11 | 1.75 | 98.41 | 0.00 | 2.60 | 3.44 | 13.86 |
| A2 | 71.57 | 5.85 | 68.95 | 5.85 | 69.77 | 15.55 | 2.11 | 1.69 | 13.37 |
| A2W | 84.73 | 3.00 | 82.30 | 1.25 | 79.34 | 3.82 | 2.11 | 1.69 | 13.37 |
| A2S | 93.40 | 0.76 | 93.57 | 0.82 | 91.13 | 1.05 | 2.11 | 1.69 | 13.37 |

**Deciding contrasts.** H is the CRPS of the candidate minus the CRPS of E0, so a positive value
means the candidate is worse, and the margin is +0.10. Over Y (97.5% intervals, inflated by the
square root of 4/3): A2S +0.045 (-0.071 to +0.166), A2W +0.122 (-0.027 to +0.275). Supporting
readings (95%): A2S over Y10 +0.068 (-0.045 to +0.190), over D -0.012 (-0.214 to +0.204), over K
+0.079 (-0.135 to +0.384); A2W over Y10 +0.081, over D +0.223 (-0.130 to +0.581), over K +0.014
(-0.258 to +0.501). Against E0B over Y: A2S -0.241 (-0.400 to -0.093), A2W -0.165 (-0.344 to
+0.004). Against A2 over Y: A2S -0.515 (-0.593 to -0.438), A2W -0.439 (-0.537 to -0.340).

**A2S is `partly supported`.** Its point estimate over Y (+0.045) is under the margin, H over D is
under the margin, inside90 is 93.4%, and 0.76% of observations lie above q99, so both calibration
conditions hold. The condition that fails is the interval: its upper bound, +0.166, is not below
+0.10. K does not demote it, because the lower bound of the 95% interval of H over K (-0.135) is not
above +0.10.

**A2W is `not supported`.** Its point estimate over Y (+0.122) is above the margin and its lower
bound (-0.027) is not above the margin. Inside90 is 84.7% (under 85%), 3.0% of observations lie
above q99 (over 2.5%), and H over D is +0.223 (over the margin).

**Predictions against results.** A2S: H over Y predicted +0.05 (-0.15 to +0.25), found +0.045; Y10
predicted +0.05, found +0.068; D predicted +0.10, found -0.012; K predicted -0.10, found +0.079; all
inside their ranges. Inside90 was predicted at 86% to 90% and came out at 93.4%, and above q99
was predicted at about 1.5% and came out at 0.76%: A2S's ranges are slightly too wide. Both of these
results
contradict the prediction. A2W: H over Y predicted -0.15 (-0.35 to +0.05), found +0.122; Y10
predicted -0.15, found +0.081; D predicted -0.10, found +0.223; K predicted -0.20, found +0.014;
inside90 predicted 87% to 89%, found 84.7%; above q99 predicted about 2%, found 3.0%; predicted
verdict `supported`, found `not supported`. A2S's predicted verdict (`partly supported` or
`supported`) held. In Y10, inside90 is 93.3% and above q99 0.74% for A2S, and 85.7% and 3.7% for
A2W, so the calibration pattern is the same outside the autumn months.

**The experiment's verdict is `partly supported`, with A2S as the best arm.** The plan's sign-case
table (below) reads the outcome as follows. A2S passes Y as a point estimate and fails only on the
interval. A2W fails Y, D, and both calibration conditions. This pattern is the case "A2S supported,
A2W not", read with the weaker verdict: E0's
band is shaped around E0's own median and does not fit A2's, whose errors have a different shape
(the reliability figure shows A2W's lowest quantiles too high: 4.8% of observations lie below q01
and 7.5% below q05). E0R changes E0's CRPS by +0.006 (-0.039 to +0.056), whereas A2S lowers A2's
CRPS by 0.515, so the scaling machinery does not earn the gain by itself.

**Sign-case table, filled in.**

| Case | Observed? | Reading |
|---|---|---|
| A2W and A2S both supported | No | Not applicable |
| A2W supported, A2S not | No | Not applicable |
| A2S supported, A2W not | Partly: A2S is `partly supported` | E0's band shape fits E0's median, not A2's |
| Both pass Y but fail D | No | A2W fails Y; A2S passes D |
| E0R improves on E0 by as much as A2S improves on A2 | No | E0R +0.006; A2S -0.515 |

## Figures

![Reliability diagram of the four arms: the share of observations below each quantile](reliability.svg)

![Share of observations inside the 5% to 95% band by lead-day band, in D and in Y10](inside90-by-lead-day.svg)

![Mean factors of A2S by lead-day band and origin month](a2s-factors.svg)

Periods 1, 2, and 3 of the example forecasts are drawn, in that order, from runs in the first
autumn, the second autumn, and November 2026. Each period shows the first 7 days of one random run
at one random farm and carries no farm label. Each panel holds one arm's median forecast and its 5%
to 95% band against the observed power, so the lines in a panel are the observations and the one
forecast they are judged against. Every panel draws the median forecast and its band in the same blue and the observed power in dark grey, and the panel title names the arm. A2W is left out because its median is A2's.

![Example forecasts of E0, A2, and A2S, one arm per panel, in three periods](example-forecasts.svg)

## Checks

- **Look-ahead.** For 45 example (run, band) pairs of A2S and 15 of E0R (one run per origin month;
  bands 0, 6, and 13 for A2S, band 0 for E0R), the window was rebuilt from the stored rows with
  explicit filters. Every window row had a valid time before the origin minus one day and a run
  before the origin, the row
  counts equalled the stored counts, and the stored factor reached the brute-force minimum loss to
  1e-9. The independence is partial: the brute force reuses the same code that joins observed power
  and sun elevation to the stored rows, and only the time filters and the loss loop are separate.
  A2W
  reads only E0's and A2's quantiles of the same row keys.
- **Known answers.** Rebuilding E0, A2, and E0B through this experiment's code reproduces experiment
  795's B, MAE, and CRPS over D and Y to 0.001 points (all 18 values, differences below 1e-5). A
  synthetic check (forecasts of spread 1 against 200,000 observations of spread 2) returns the
  factor
  2.00 on both sides. A small check of `band_swap` keeps A2's median and moves E0's offsets
  around it.
- **Median and B equalities.** The largest difference between A2's median and the median of A2W or
  A2S over all rows is 0.0 MW, and B and MAE of A2W and A2S equal A2's exactly in every block.
- **Error of the median beside the CRPS contrast.** E0 minus A2S on MAE over Y is +0.31 points in
  A2S's favour, while the CRPS contrast is +0.045 against A2S. The two disagree in direction by
  construction: the median is A2's, which is better, and the bands are not fully repaired.
- **Seed-split null.** A2W built from seeds 310 to 314 against A2W built from seeds 315 to 319
  differ by +0.008 CRPS over Y (95% interval -0.005 to +0.021).
- **E0R and A2W-B.** E0R minus E0 is +0.006 (-0.039 to +0.056). A2W-B (A2W times A2's trailing
  ratio)
  is 0.343 worse than E0 (0.183 to 0.508): bias correction and borrowed bands do not combine.
- **Bootstrap seed.** The draws use random-number-generator (RNG) seed 796 (asserted in the code),
  not experiment 795's seed of 795. The 14-month rows (680,326) match experiment 795's, plus 26,173
  rows for K.
- **Row floor and grid.** The window held about 3,100 to 3,350 rows in every band for the origins
  of 2025-09 (at least 1,923 for any scored pair), because the stored forecasts start on
  2025-08-01 and the window needs only 27 days. The 133 (run, band) pairs under 200 rows (2.0% of
  all 6,776 pairs) all belong to the runs of August 2025, which only feed later windows and are
  never scored, so no scored pair took the fallback factor 1.0. Of the 6,342 scored pairs, 2.6%
  have a lower-half A2S factor at the grid's upper end of 4.00; none have an upper-half factor
  there, and none sit at 0.50.
- **Audit.** The manager's audit, `briefs/796_audit_2026-12-13.md` (private), rebuilt every number
  on the page with its own code and found no leakage; its findings are triaged in the next bullets
  and in the pull request.
- **E0R in November 2026 and the scaling's bias effect.** Over K, E0R lowers E0's CRPS by 0.25
  (-0.364 to +0.004, so the interval just includes zero; the audit's post hoc contrast), and A2S
  is 0.33 worse than E0R there (+0.16 to
  +0.44, post hoc, one month). The two halves of the band scale separately, so the scaling also
  moves a band around a biased median: in November 2026, when both medians under-forecast, the
  upper-half factors widen and the lower-half factors shrink for E0R. The scaling is therefore
  partly a bias correction and not only a spread repair.
- **D averages two opposite autumns.** A2S minus E0 is +0.33 and +0.35 in September and October
  2025 and -0.41 and -0.31 in September and October 2026, so the D value of -0.012 does not show
  that
  the bands fit both autumns. K's +0.079 is an ordinary month: the monthly H of A2S over Y ranges
  from -0.41 to +0.51.
- **The margin and the interval.** The distance from the point estimate to the upper bound of the
  deciding interval
  (0.12 points) is wider than the margin (0.10), so `supported` needed a point estimate of about
  -0.02 or lower: A2S would
  have had to beat E0. `partly supported` here means "consistent with near-equality, and not shown
  non-inferior".
- **Audit triggers that fired** (the project's list of conditions that call for an audit).
  Trigger 2 (a result contradicts its prediction): A2W's CRPS contrast was
  predicted at -0.15 and came out at +0.122, and A2S's inside90 was predicted at 86% to 90% and
  came out at 93.4%; the explanation above (E0's band shape fits E0's
  biased median, not A2's) is read from the reliability figure and was not tested by a further run.
  Trigger 3 (the contrasts on CRPS and on the error of the median point in different
  directions): triaged in the bullet on the error of the median above. Trigger 7 (a later design
  depends on
  this result): the manager's audit, listed in the pull request.
- **Disclosed departures.** A failed look-ahead check makes the whole experiment `inconclusive` in
  the code, not only A2S `invalid` as the plan says; no check failed. The window is 27 whole
  12:00-to-12:00 UTC days, one half-hour shorter than experiment 795's trailing window for E0B.

## Data bugs found and how they were corrected

The first light-tier review found one defect before any real row was scored: `band_swap` named the
column `q50_donor` twice, which raises a `DuplicateError`. The fix removed the extra column and
added
a known-answer check of `band_swap`. No data bug was found in the stored tables or the observed
power:
the 18 known-answer values, the equality of B and MAE, and the row counts all matched experiment
795.

## What a production version would need

- **A2S:** A2's stored forecasts and the observed power of the last 28 days at forecast time, with
  telemetry up to 11:30 UTC on the day before the origin, and the factors recomputed for each run
  and lead-day band. A cold start needs about six weeks of A2 forecasts, because the long-lead bands
  reach back about 43 days. A window under 200 rows falls back to A2's raw bands, which put 70% of
  observations inside the 5% to 95% band, so production needs a different fallback. A2S needs no
  second neural network. The CAMS and ERA5 training
  tables of experiment 795 are needed for A2 either way.
- **A2W:** A2 and E0 trained at every refit (two neural networks), which A2W's result does not
  justify.
- **Open reading for a port:** over Y, A2S has a lower CRPS than E0B (-0.24, -0.40 to -0.09) and a
  lower bias statistic (B 2.11 against 2.60; over D, 1.69 against 3.44). In November 2026 the point
  estimates of the CRPS are equal (6.73 and 6.71; no interval was computed for that contrast), but
  A2S keeps A2's bias (B 6.0 points against E0B's 1.7). A port choice between A2S and E0B therefore
  depends on how the November bias is read, and that bias comes from one month.

## What was not done

No neural network was refitted and no ENS-spread input was tested. No prospective month after
November 2026 was scored. The margin of +0.10 was kept as the manager set it; a margin of zero would
read `not supported`, because the point estimate (+0.045) is not below zero.

## Method

**Architecture and arms.**

- The arms are built from experiment 795's seed-averaged quantile tables (seeds 310 to 319, 16
  monthly refits from 2025-08-01 to 2026-11-01), sorted by `e00795_score.served`. No neural
  network is fitted.
- A2W: `q_k = q50(A2) + (q_k(E0) - q50(E0))`, sorted, clipped to 0 and the new capacity; mixture
  mean
  `q50(A2) + (mean(E0) - q50(E0))`.
- A2S: factors `s_lo` (q01 to q40) and `s_hi` (q60 to q99) from the grid 0.50 to 4.00 in steps of
  0.05 minimise the summed pinball loss in points of capacity of the five quantiles (after clipping)
  over daylight rows with observed power, in the lead-day band, from stored A2 forecasts with valid
  time from origin minus 28 days up to origin minus 1 day (27 whole 12:00-to-12:00 UTC days). Fewer
  than 200 rows give factor 1.0; ties take the smaller factor; the median and the mixture mean are
  unchanged. The loss is computed once per row and grid value and summed by day, band, and side.
- E0R applies A2S's procedure to E0. A2W-B multiplies A2W by experiment 795's trailing ratio of A2.

**Training regime.** None: no neural network is fitted, and 0 GPU-process-hours and about 1.5
CPU-minutes (one process) were used. The stored neural networks are experiment
795's.

**Measurement.**

- Rows, truth, and blocks are experiment 795's (`row_set_id` `solar_origins_2025-09_to_2026-11_v1`).
- The statistics are experiment 795's per-row statistics plus inside90 and below05; the intervals
  come from experiment 795's block bootstrap (20,000 resamples of the four origin blocks of each
  month, one set of draws for every arm, deviations inflated by the square root of 4/3, RNG seed
  796). The deciding intervals are 97.5% (Bonferroni across two candidates); the others are 95%.
- The registered verdict mapping and the +0.10 margin are in the plan commit of this page.
- Reviews: an Opus plan review (findings applied), an Opus light-tier code review (one FAIL, then
  PASS after the fix), an Opus write-up review, the manager's audit, and a Sonnet prose review.

## Files

- `ml-experiments/00796-solar-a2-band-recalibration/e00796_common.py`: paths, seeds, blocks, margin,
  grid, and window constants; failure record to this experiment's folder.
- `e00796_arms.py`: builds A2W, A2S, E0R, A2W-B, and the seed halves of A2W (the fast factor
  search).
- `e00796_score.py`: scores the arms with the registered contrasts and the verdict mapping
  (`--part dev`, `--part confirm`).
- `e00796_checks.py`: verdict-mapping cases, the synthetic known answer, the `band_swap` check, and
  the brute-force look-ahead check.
- `e00796_phases.sh`: the launcher (capped memory scopes, the review gate, the CPU-hour stop line).
- `post/e00796_charts.py`: the four figures.
- Read: experiment 795's stored quantile tables
  `data/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/fits/{E0,A2}/`
  and `scores/facts_dev.json`, and experiment 792's input tables under
  `data/ml-experiments/00792-solar-network-extra-ens-weather-inputs/inputs/`.
- Written: `data/ml-experiments/00796-solar-a2-band-recalibration/` with
  `arms/<arm>/refit=*.parquet`,
  `arms/factors_A2S.parquet`, `arms/factors_E0R.parquet`, `scores/facts_dev.json`,
  `scores/facts_confirm.json`, `checks.json` (private), `time_log.csv`, `review/`, and
  `HANDOVER.md`.
- Committed beside this page: `facts_dev.json` and `facts_confirm.json` (aggregates), and the four
  SVG
  figures.
- Reused code, unchanged: experiments 666, 745, 788, 791, 792, and
  [795](../00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md).
