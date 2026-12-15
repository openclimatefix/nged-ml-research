---
id: "00811"
slug: wind-v1-bundle-refit-2026-12
title: >-
  Can the wind network of experiment 784's arm R be refitted at 2026-12-01 and exported as a format 2
  bundle whose 13 delivery quantiles are not overconfident on held-out months?
theme: generator-forecasting
also_relevant_to:
  - calibration-and-uncertainty
  - production-reference-and-best-guess
status: finished
kind: other
size: >-
  Anything else, full tier (the driver is new fit code that copies experiment 784's guards). (1)
  Stores 120 extra development fits, 100 held-out fits of arm WS, 100 of arm WL, 20 release fits, the
  scored quantile tables, and a bundle folder, all private under the data folder. (2) The brief
  fixes the recipe (arm R), so one design is defensible for the fit; the widening rule is the one
  open design, and the plan fixes it before any held-out score is read. (3) Callers: this folder's
  scripts, which import experiments 666, 742, 745, 784, and 785 and production's `contracts` and
  `ml_core`. (4) Touches no serving path and no degradation rule. (5) Changes no contract. Reviews:
  an Opus plan review, a read-only Opus reuse verdict file (`git diff` of the reused files,
  `pyproject.toml`, and `uv.lock` since the reviewed commits), an Opus code review, an Opus review
  of the fixed code, an Opus smoke review, one review of the write-up against the printed report,
  and a prose review. The manager records the three markers.
hypothesis: >-
  Arm R of experiment 784 (the wind network of experiment 745's arm WS20, trained on raw power with
  no idle mask), read out at NGED's 13 delivery levels and refitted at 2026-12-01, is a usable wind
  v1.0 release. H1: the 13 levels need no calibrator, because the network's mixture of three
  Gaussians can be read at any level. H2: the unwidened network is slightly overconfident on held-out
  months, as the development block was (88.75% inside the 5-95% band, 1.50% of readings above q99),
  and one constant k that scales the mixture's standard deviations, fixed on the development block,
  brings the held-out months to 90% to 93% inside the band and at most 1.0% above q99.
prediction: >-
  Written before any held-out score. The unwidened 20-seed network covers 87% to 90% inside the
  5-95% band and puts 1.2% to 2.0% of readings above q99 on the held-out months. The development
  rule picks k between 1.10 and 1.30. Most of the misses are in the upper tail (6.5% of dev readings
  above q95, against 4.8% below q05), so one symmetric k reaches the q99 limit while pushing the
  held-out band coverage towards the 93% ceiling, and the `partly supported` verdict is a likely
  outcome. Per farm, the unwidened q99 share on the development block was 0.96%, 1.35%, and 2.20%
  (farms in the private-label order of experiment 784); the widened share stays above 1.0% for the
  third farm, and the verdict reads the pooled share only. The widened network beats the
  climatology in every lead band, and is within 0.10 points of capacity of the unwidened network on
  the quantile score. Against the previous candidate (arm WS20) it is within 0.05 points either way.
decision_rule: >-
  Fixed before any held-out score. Definitions. A lead is the valid time minus the 00 UTC start of
  the run, not the 09:00 UTC publication stamp; the scored leads are 12 to 347.5 h, in four
  half-open bands ([12, 36), [36, 84), [84, 168), and [168, 347.5] h). Every forecast scored is the
  mean of the seeds (20 seeds, 100 to 119, for every block), clamped, sorted, and clamped again, in
  that order, with the cap at 1.025 times `new_mw`. The cap is fixed at 1.025 (the solar convention
  of issue 1733) before k is chosen. A reading counts as inside the band when it, clipped at 0, lies
  between q05 and q95 inclusive; the raw reading is reported beside it. Choice of k. The widening
  constant k multiplies every mixture component's standard deviation after its clamp. It is the
  smallest k on the grid 1.00, 1.05, ..., 1.50 for which, pooled over the eight development refits
  (2025-11-01 to 2026-06-01, valid times before 2026-07-01 only) at the same leads and the same
  20-seed mean, at least 91.5% of readings fall inside the 5-95% band and at most 0.8% fall above
  q99. If no k reaches both, the plan stops and goes back to the manager. Held-out block. The
  held-out months are the five refits 2026-07-01 to 2026-11-01, never fitted for arm R, with valid
  times to 2026-12-14 08:00 UTC (the end of the stored power). The block is scored once with k
  fixed. Pass. The release passes if, pooled over the held-out block, (a) the coverage of the 5-95%
  band is from 90.0% to 93.0%, the share above q99 is at most 1.0%, and the coverage is at least 88%
  in each lead band; (b) the quantile score (13 levels, points of capacity) is below the
  climatology's in every lead band; and (c) the widened network's quantile score is at most 0.10
  points above the unwidened network's. Verdict map, in this order. `invalid` if a gate fails (the
  refit gate, the read-out gate, or a leakage check); `supported` if (a), (b), and (c) all hold;
  `partly supported` if (b) and (c) hold, the pooled coverage is above 93.0%, the q99 share is at
  most 1.0%, and every lead band has coverage of at least 88% (the band is too wide, which the
  maintainer prefers to too narrow); `not supported` if the pooled coverage is below 90.0% or the
  q99 share is above 1.0% (overconfident); `inconclusive` for every outcome that no earlier line
  matches. The shipped k is the development k in every case. If the verdict is `not supported`, the
  page says the shipped k is not validated on held-out months, and any raise of k is labelled post
  hoc and goes to the manager. Intervals. The verdict reads point estimates. The page prints a 95%
  block-bootstrap interval (blocks of one week of valid time) beside the pooled coverage and the q99
  share, and reports coverage by refit month. The report also prints the development coverage and
  q99 share at the chosen k, and gives, without deciding the verdict, the misses below q05 and above
  q95 separately, pooled and per farm; cap 1.0 on the held-out block as a diagnostic; the unwidened
  network; per-farm numbers. Interpolation contrast (reported only). Arm WL (production's linear
  interpolation of the wind components, experiment 745's `wind_features/WC`) against arm WS (PCHIP),
  both unwidened, seeds 100 to 119 for each arm, on the five held-out refits. The report gives the paired
  difference of the quantile score, WS minus WL, with a 95% block-bootstrap interval, by lead band,
  plus both arms' coverage. The release stays on arm WS whatever the gap. "PCHIP is no worse than
  linear" means that the pooled paired difference of the quantile score, WS minus WL, has a 95%
  block-bootstrap interval whose upper end is at most +0.001 points of capacity. The margin is not
  0, because experiment 745 measured -0.0007 points with an interval from -0.0059 to +0.0047 on 20
  seeds, so a strict zero would fail on noise. Arm WL therefore also has 20 seeds, so the contrast
  does not carry extra seed noise from a smaller ensemble. The report prints that verdict as "no
  worse" or "worse", pooled and by lead band, and the
  maintainer decides whether production adopts PCHIP for wind (production's issue 1743).
benchmark: >-
  The month-by-half-hour climatology of each farm's cleaned power, trained before each refit, built
  by experiment 785's `e00785_climatology.py`. The previous candidate: experiment 745's arm WS20,
  with its stored networks (`models/WS20`) read out at the 13 levels by the same read-out at k = 1,
  on its refits 2026-07-01 to 2026-10-01 and the rows shared with the held-out block (it has no 2026-11-01
  refit, and its idle mask of experiment 210 was built on data to 2026-09-13, a small look-ahead in
  the reference's training targets only).
row_set_id: >-
  Development: the half-hours of the 3 metered wind farms with valid times from 2025-11-01 to before
  2026-07-01, at the 8 refits of experiment 784's arm R. Held-out: valid times from 2026-07-01 to
  2026-12-14 08:00 UTC (the end of the stored power), at the 5 refits 2026-07-01 to 2026-11-01. Not
  comparable with the leaderboard.
metric: >-
  Share of readings inside the 5-95% band, below q05, above q95, and above q99, the quantile score at
  13 levels (points of capacity, as experiment 33 defines it, with the 13 levels), and the mean
  absolute error of the median forecast, each by lead band and on two high-output subsets, per farm
  and pooled.
verdict: partly supported
best_arm: >-
  Arm WS (PCHIP wind components) at k = 1.20, 20 seeds. Over five held-out months it has 95.1% of
  readings inside the 5-95% band and 0.61% above q99, with a quantile score of 2.811 points of
  capacity.
headline: >-
  The wind network of experiment 784's arm R, refitted at 2026-12-01 and widened by k = 1.20,
  covers 95.1% of held-out readings with its 5-95% band (nominal 90%) and puts 0.61% above q99
  (nominal 1%). The unwidened network covers 91.4% and puts 1.09% above q99. The bundle is
  exported and its standalone check passes.
lessons: >-
  The held-out months had fewer misses at k = 1 than the development months (91.4% against 89.3%
  inside the band), so the widening that the development block asked for (k = 1.20, chosen for
  91.5% coverage and at most 0.8% above q99) gave 95.1% on the held-out months, above the
  pre-registered window of 90% to 93%. The widening raised the score by 0.003 points and cut the
  share above q99 from 1.09% to 0.61%. PCHIP interpolation of the wind components scored 0.0025
  points worse than production's linear interpolation, pooled over the five held-out months (a
  95% interval from -0.0001 to +0.0054), which fails the pre-registered "no worse" rule, whose limit
  was +0.001 points.
take_home_message: >-
  The wind forecast that production will ship is built and passes its checks. On the five months we
  held back, its uncertainty bands are wider than they need to be: they hold 95% of the readings
  where a perfectly calibrated 90% band would hold 90%. The risk we planned for was bands that are
  too narrow, and that did not happen. The extra width raised the score by only 0.003 points
  (smaller is better). No winter month was held back, so the width should be re-checked on winter
  data. The smoother interpolation of the weather forecast that we chose scored slightly worse than
  the simpler one that production already uses, and the maintainer chose to keep it.
advice:
  - >-
    Ship the wind bundle at k = 1.20, because no held-out lead band has a band that is too narrow
    (Results).
  - >-
    Keep PCHIP for the wind components in v1.0, as the maintainer chose on 2026-12-14: PCHIP is
    0.0025 points of capacity worse than linear, which fails the pre-registered "no worse" rule by
    a small margin, and the gap is 0.1% of the score (Results, interpolation).
  - >-
    Re-check k on the first winter months of data, because the held-out months hold no winter
    month (Caveats).
production_status: candidate
adopted_in: none
---

**The wind forecast that production will ship, widened by one constant, is not too narrow on five
held-out months, and its bands are wider than needed.** We asked whether the wind neural network of
[experiment 784](../00784-wind-idle-mask-monthly-refit-and-masked-training/result.md)'s arm R can
be refitted at 2026-12-01, read out at NGED's 13 delivery quantile levels, and exported as a format
2 bundle whose bands are not overconfident on months the fit never saw. The network reads the 51
members of the ECMWF ensemble weather forecast (51 slightly different runs of one forecast) for
three wind farms and gives, for each half-hour up to 14.5 days ahead, a mixture of three bell curves
from which any quantile can be read. We trained 20 copies from different random starting points
(seeds) and averaged their quantiles. We multiplied the width of each bell curve by one constant, k,
that we chose on earlier months, and we scored five held-out months (July to November 2026) once.

**Verdict: partly supported, because the band is wider than the pre-registered window.** The 5-95%
band holds 95.1% of the readings, where the pass window was 90.0% to 93.0%. Every other criterion
holds: 0.61% of readings fall above the 99th percentile (limit 1.0%), every lead band has at least
93.4% inside the band (limit 88%), the quantile score beats climatology in every lead band, and
widening raised the score by 0.003 points (limit 0.10). Coverage above the window cannot be too narrow,
which is the harm we set out to prevent, so the bundle is exported at k = 1.20.

- **Score.** The quantile score is the mean pinball loss over the 13 levels, in points of the farm's
  capacity scale (percent of the 99.9th percentile of the farm's cleaned power in the 730 days
  before the refit). Smaller is better. A score of 2.81 means that an average level misses by 2.81%
  of the capacity scale, weighted as a pinball loss.
- **Inside the band.** A reading counts as inside when it, clipped at 0, lies between the forecast's
  5th and 95th percentiles. A calibrated forecast has 90% inside.
- **The three farms.** Three metered wind farms were scored, labelled W1, W2, and W3 with experiment
  784's private labels. Their identities and dates stay private.

## Results

**The widened network has 95.1% of readings inside the 5-95% band and 0.61% above q99.** The table
gives the pooled held-out block, 289,569 half-hours from the runs of 2026-07-01 onward, with the
last valid time 2026-12-14 08:00 UTC. The previous candidate, experiment 745's arm WS20 at k = 1,
has stored networks only for four of the five refits, so its row covers 232,975 half-hours.

| Forecast | Inside 5-95% band | Below q05 | Above q95 | Above q99 | Quantile score | Median error |
|---|---|---|---|---|---|---|
| Widened, k = 1.20 (the release) | 95.1% | 1.25% | 3.65% | 0.61% | 2.811 | 12.10 |
| Unwidened, k = 1 | 91.4% | 3.74% | 4.84% | 1.09% | 2.808 | 12.13 |
| Same, widened, cap 1.0 | 95.1% | 1.25% | 3.70% | 0.73% | 2.810 | 12.10 |
| Climatology | 92.2% | 3.41% | 4.42% | 1.67% | 3.517 | 15.34 |
| Previous candidate WS20 (4 refits) | 93.5% | 1.07% | 5.43% | 1.50% | 2.744 | 11.82 |

The median error is the mean absolute error of the median forecast, in points of capacity.

**Calibration in each lead band is above 93% for the widened network and below 93% for the
unwidened network.** The widened network has 93.4%, 94.1%, 94.8%, and 95.7% inside the band in the
four lead bands, from 12 to 36 hours ahead to 168 to 347.5 hours ahead. The unwidened network has
88.8%, 90.0%, 91.1%, and 92.3%. The 95% week-block interval of the pooled widened coverage runs from
93.8% to 96.3%.

![Share of readings at or below each delivery level](reliability.svg)

![Coverage of the 5-95% band by lead band](coverage_by_lead_band.svg)

**The widening moved the lower tail most.** The share of readings below q05 fell
from 3.74% to 1.25%, and the share above q95 fell from 4.84% to 3.65%. The share above q99 fell
from 1.09% to 0.61%. The clamp at 0 limits the effect on the lower tail, so readings at or near 0
stay below q05 whatever k is. Counting the raw readings (without clipping the negative ones at 0)
gives 93.3% inside the band.

**Coverage differs by farm and by month.**

- **By farm.** The widened network has 94.4% (W3), 93.8% (W1), and 97.1% (W2) of readings inside
  the band, and 0.81%, 0.84%, and 0.17% above q99. The development block's prediction that the
  third farm would stay above 1.0% above q99 did not hold: no farm exceeds 1.0%.
- **By month.** Coverage is 94.2% in July, 97.5% in August, 95.7% in September, 92.4% in October,
  and 95.7% in November. The share above q99 is highest in October, at 1.40%.
- **High-output half-hours.** On the 8,410 half-hours whose widened median is at least 50% of
  capacity, 91.2% of readings are inside the band (unwidened: 84.0%). On the 30,869 half-hours
  whose reading is at least 50% of capacity, 75.9% are inside (unwidened: 67.7%), a diagnostic
  that selects on the outcome and so flatters a forecast biased high ([Lerch et al.
  (2017)](https://doi.org/10.1214/16-STS588) call it the forecaster's dilemma).

**The widened network scores 0.010 points lower than the previous candidate, and the interval
includes zero.** On the four refits that
both cover, the paired difference in quantile score (widened network minus WS20) is -0.010 points
with a 95% week-block interval from -0.029 to +0.007. The widened network scores slightly lower
(better), and the interval includes zero. The pre-registered expectation was a difference within
0.05 points either way, and the result is inside it.

![A 7-day forecast of one farm from one run](example_forecast.svg)

The loss plot shows why the stored epoch is early: the validation loss rises from the first epoch
while the training loss keeps falling, so the plotted fit stores its first epoch.

![Loss of one refit and one seed](loss_curves.svg)

### Choice of k on the development block

**The smallest k that reaches 91.5% coverage and at most 0.8% above q99 is 1.20.** On the eight
development refits (2025-11-01 to 2026-06-01, valid times before 2026-07-01), 20-seed mean, cap
1.025, the shares inside the band and above q99 are as follows.

| k | 1.00 | 1.10 | 1.15 | 1.20 | 1.30 | 1.50 |
|---|---|---|---|---|---|---|
| Inside 5-95% band | 89.28% | 91.32% | 92.26% | 93.10% | 94.39% | 96.04% |
| Above q99 | 1.50% | 1.08% | 0.93% | 0.79% | 0.58% | 0.30% |

The q99 limit is the binding rule, as the plan expected: k = 1.15 reaches the coverage target but
has 0.93% above q99. The development coverage at k = 1.20 (93.10%) is already above the window's
upper end. The held-out months had fewer misses than the development months at k = 1
(91.4% inside the band against 89.3%), so the same k widened the held-out band further.

### Interpolation of the wind components

**PCHIP is worse than linear interpolation by the pre-registered rule, by a small margin.** Arm WS
interpolates the wind components with PCHIP (a shape-preserving curve), and arm WL uses production's
linear interpolation. Both arms have 20 seeds at k = 1 and cap 1.025, and are scored on identical
rows. "PCHIP is no worse than linear" meant that the upper end of the 95% week-block interval of the
paired quantile-score difference (WS minus WL) is at most +0.001 points of capacity. The pooled
difference is +0.0025 points with an interval from -0.0001 to +0.0054, so the rule gives "worse". By
lead band the differences are -0.0016 (12 to 36 h), +0.0010, +0.0023, and +0.0035 (168 to 347.5 h,
interval +0.0007 to +0.0066), and every band gives "worse" by the rule because each interval's upper
end exceeds +0.001. A difference of 0.0025 points is 0.09% of the score. Experiment 745 measured
-0.0007 points (an interval from -0.0059 to +0.0047) on other months. The pre-registered
no-worse rule was not met (upper bound +0.0054 against +0.001). The maintainer chose on 2026-12-14
to keep PCHIP for v1.0, because the gap is 0.1% of the score and the interval touches zero, so the
bundle is unchanged (production's issue 1743).

## Checks

- **Gates.** The refit gate (seed 100 at 2026-06-01) reproduces experiment 784's stored table with
  a largest difference of 0.0 MW. The read-out gate reproduces its 11-level tables at the 7 shared
  levels to 4.64e-05 MW, inside the limit of 1e-4 MW. The limit equals the refit gate's, because
  experiment 784's tables came from a GPU and the read-out runs on a CPU, where the last float32
  bits can differ.
- **Input extension.** The overlap check rebuilt the runs of 2026-10-17 to 2026-10-31 and matched
  experiment 745's stored rows exactly (a largest difference of 0.0 on all six arm and farm pairs,
  10,530 cases each), and ran again after the review markers with the same result. The merged
  tables hold 688,392 cases per farm to the run of 2026-12-14.
- **Leakage.** For both feature sets (WS and WC) at every development, held-out, and release refit,
  the latest training valid time and run stamp are before the refit. The report records the dates.
- **Bundle.** The export has 50 files in format 2, with `model_release` 0, `refit_time_utc` and
  `training_cutoff_utc` both 2026-12-01 00:00 UTC, the research commit, `library_versions` (torch
  2.15.0), k = 1.20, and a SHA-256 of every file. `reference_check.py`, which needs only numpy and
  polars, passed on all 4 fixture origins: the largest difference of the contract megawatts is
  1.3e-05 MW (tolerance 1e-3 MW), and the exported networks equal the stored fit tables to
  2.3e-06 (checked on every 20th row of each farm).
- **Bugs.** No bug was found in the input data. The code review found three bugs in the new code
  before any fit: the read-out gate and the development block would have read this experiment's own
  gate fit instead of experiment 784's stored network, the bundle's `config.json` defined the
  network's lead from the 00 UTC run (9 hours off the 09:00 stamp the network uses), and the leakage
  gate tested only that files existed. The smoke test then found a shell quoting error and a
  Float32 against Float64 mismatch in the stale-run fixture. All were fixed before the first quoted
  number.
- **Negative readings.** One farm reports negative power on 3.2% of its development half-hours.
  Every quantile is clamped at 0, so those readings sit below q05 whatever k is. The verdict reads
  the readings clipped at 0, and the raw-reading coverage (93.3%) is given above.
- **Cost.** The 341 fits took 19,651 seconds of GPU time, which is 5.46 GPU-process-hours (stop
  line 6.5). Each fit took 51 to 62 seconds on a GPU shared with other jobs.
- **Stored epoch.** The stored epoch of a fit is the epoch with the lowest validation loss. In the
  plotted fit it is the first epoch, because the validation loss rises while the training loss
  falls. Experiment 784's arm R fits, which use the same recipe, store an early epoch too.

## Method

- **Recipe.** One pooled network over the three farms (one-hot farm input), 10 weather summaries
  (mean and standard deviation over the 51 members of the 10 m and 100 m wind speeds, the sine and
  cosine of the 100 m wind bearing, and the 2 m temperature), and three lead terms, measured from
  the 09:00 UTC stamp of the run. Two hidden layers of 64 units with GELU, and 9 outputs for three
  Gaussians. Trained on raw power divided by the farm's capacity scale, with no idle mask, for up
  to 40 epochs with early stopping on the last 62 days before the refit.
- **Read-out.** Each quantile level comes from 40 bisection steps on the mixture's cumulative
  distribution. The constant k multiplies each Gaussian's standard deviation after
  `exp(clamp(-6, 1))`. Each seed is clamped to 0 to 1.025 times the capacity scale and sorted, the
  seeds are averaged level by level, and the mean is clamped and sorted again.
- **Blocks.** Development: eight refits, 2025-11-01 to 2026-06-01, valid times before 2026-07-01,
  seeds 100 to 104 from experiment 784's stored networks and seeds 105 to 119 fitted here. Held-out:
  five refits, 2026-07-01 to 2026-11-01, valid times to 2026-12-14 08:00 UTC, seeds 100 to 119.
  Release: 2026-12-01, seeds 100 to 119.
- **Lead bands.** Lead is the valid time minus the 00 UTC start of the run, in the half-open bands
  [12, 36), [36, 84), [84, 168), and [168, 347.5] hours.
- **Intervals.** Week blocks of valid time, 2,000 resamples, 95% percentile intervals.
- **Climatology.** Experiment 785's month-by-half-hour climatology, trained before each refit, called
  from a wind wrapper.

## Caveats

- **One data script ran before the code review.** On 2026-12-14 at 14:44 UTC, the manager ordered
  the feature-extension overlap check (`e00811_extend_inputs.py --check-overlap`: local data, no
  download, no fit, no GPU) to run before any review marker. It passed, and its output was kept
  as `overlap_check_prereview.json`. The check ran again after the markers.
- **Three farms and five months.** The pooled coverage rests on three farms and five months, and
  the interval from 93.8% to 96.3% does not describe farm-to-farm or year-to-year spread. One
  held-out month (October) has 92.4% coverage and 1.40% above q99, so a storm-heavy month can
  still exceed the limit.
- **No winter month is held out.** The held-out months run July to November. The development
  months run November to June. Calibration in December to February is untested for the widened
  network.
- **The recipe is not held out.** Experiment 745 chose PCHIP on refits that include 2026-07-01 to
  2026-10-01, which are held-out months here. The claim holds for the weights and k, not for the
  choice of PCHIP.
- **The release weights are not the scored weights.** The release refit trains on the held-out
  months, so the report validates the recipe and k, not the shipped weights.
- **The previous-candidate comparison covers four of five refits.** Experiment 745 stored no
  network for the 2026-11-01 refit.

## Files

- `ml-experiments/00811-wind-v1-bundle-refit-2026-12/`:
    - `e00811_extend_inputs.py`: extends experiment 745's wind inputs to the run of 2026-12-14.
    - `e00811_fit.py`, `e00811_data.py`: the fit driver and its data loading.
    - `e00811_readout.py`, `e00811_scoring.py`, `e00811_climatology.py`: the 13-level read-out, the
      metrics and verdict map, and the climatology wrapper.
    - `e00811_calibration.py`, `e00811_report.py`: the read-out gate, the choice of k, and the
      held-out report.
    - `e00811_export_bundle.py`, `e00811_bundle_reference_check.py`: the bundle export and the
      standalone check that is copied into it as `reference_check.py`. The manifest records the
      fields that production's `verify_bundle.py` and loader read (`components.wind_s.kind`,
      `libraries_not_applicable`, and `research_git.commit`, the squash commit on `main`), and
      `--rewrite-manifest COMMIT` rewrites only the manifest of the exported bundle.
    - `e00811_charts.py`, `e00811_selfcheck.py`, `e00811_smoke.sh`, and `HANDOVER.md`: the figures,
      the synthetic checks, the smoke test, and the handover notes.
- Data: `data/ml-experiments/00811-wind-v1-bundle-refit-2026-12/` (private): fits, networks, scored
  forecasts, the held-out report, and `bundle/2026-12/`. The fixtures carry real series, so the
  bundle is never committed.
