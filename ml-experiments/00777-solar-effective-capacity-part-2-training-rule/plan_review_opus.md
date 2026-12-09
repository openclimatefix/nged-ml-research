# Experiment 777: review of the revised plan (fresh Opus reviewer, 2026-12-09)

**Verdict: the revised plan is close, but not yet ready to hand to the coding agent.** The Fable
blockers B1 and B2 are substantially fixed, and M2 to M11 are applied. One new logic error (the
no-fit controls PD and PE do not isolate what the plan says they isolate) and five gaps that a
coding agent would resolve the wrong way need fixing first. Everything below was checked against
the plan at commit `7fa228db7` and the source of experiments 618, 666, 742, 745, and 775.

**What I re-derived and found right.** The fit counts (420, 360, 360, 540) and the low end of the
compute table (4.8, 4.4, 3.8, 6.5). The Bonferroni family (20 + 4 + 4 = 28; 1 - 0.05/28 =
99.82%; tails at the 0.0893rd and 99.9107th percentiles). The block control: with failures in 5 of
18 blocks, (13/18)^18 × 30,000 = 86 draws hold no failure, and with 6, 20 draws do, so 6 is the
right minimum. The size line (420 + 8 + 2 = 430 state files). The margin path through
`e00745_solar_fit.py` (`scaled = actual / ratio`, the cap of 1.0 in `predict_quantiles`, then
times `new_mw`). The physics-lite centre `pl_mean` does not depend on capacity
(`e00745_solar_inputs.py`). The three-day origin rule covers the CAMS latency. The known-answer
test is no longer circular: the penalty and k are tuned on 2019-09 to 2022-12 and scored on 2023-01
to 2025-10 with fresh plants. Part 1's T for R0 is about 0.476 points, so the guard of +5% (0.024)
is passable for a TA-sized change (part 1's arm A: upper end +0.0221).

## Blockers

### X1. PD and PE do not isolate the moved cap, because setting lambda_f to 0 also moves the median

- **Quote.** "PD and PE (no-fit controls). Arm D's and arm E's own neural networks predicted with
  lambda_f set to 0, so the cap sits at `capacity_before`" and "arm E minus PE measures the moved
  cap, and PE minus R2 measures the per-farm scale inside training".
- **Why it fails.** Arm E's neural network learns Z = y / exp(lambda_f), so its mixture is in units
  of exp(lambda_f) times `capacity_before`. Predicting with lambda_f = 0 scales every quantile, the
  median included, by exp(-lambda_f): a farm with lambda_f = +0.05 gets a median about 5% low. E
  minus PE is then the whole per-farm scale, not the cap, and PE minus R2 is a deliberately
  mis-scaled forecast. The D and E labelling rule ("from the per-farm scale" unless the arm minus
  PD or PE in B is wholly below zero) rests on this contrast, so the label would be wrong. Fable's
  M1 asked for "the cap held at `capacity_before`", which is a different control.
- **Fix.** Define PE as arm E's forecast with the scale applied and the cap held at
  `capacity_before`: quantiles of min(exp(lambda_f) Z, 1). Then E minus PE is the moved cap and PE
  minus R2 is the per-farm scale. The same for PD, through the quadrature with the cap at 1.0 of
  `capacity_before` instead of exp(lambda_f).

## Major findings

### X2. The joint bootstrap the plan describes is not the one in `e00745_score.py`, which the plan reuses

- **Quote.** "Each of the 30,000 draws resamples the seed ids ... The interval is built as
  experiment 745's joint bootstrap builds it, from the 0.0893rd and 99.9107th percentiles".
- **Source.** `e00745_score.draw_difference` and `resample` take 2,000 seed draws, then 40,000
  resamples, each pairing a stored seed draw with a block draw, inflate the seed deviation by
  sqrt(n / (n - 1)), and build a *centred* interval (`centred`). `block_metric_sums` scores CRPS,
  MAE, and lead bands only; B, T, and the q01 pinball loss are new metric code, and B is a per
  farm-day maximum, not a per-row sum.
- **Fix.** Say which: 745's two-stage design (2,000 seed draws, N block resamples, centred
  interval, inflation) with the draw counts and percentiles restated, or a new 30,000-draw loop.
  With 26 draws a tail, 2,000 seed draws are reused about 15 times each; state that this is
  accepted. Recompute the 17.5 CPU-core-hours from the chosen design (745's needs far fewer
  re-averages). Say that 26.8 draws a tail rounds to 26.

### X3. The R2 reproduction control can stop the whole experiment on retraining noise alone

- **Quote.** "within 0.01 points of PM30's 3.1032, which is about five times the spread between two
  30-seed sets that experiment 745's seed-count curve implies".
- **Why.** The 20-to-30 seed interval is for nested seed sets, not two independent sets. Derived
  from it, the independent 30-against-30 standard deviation is about 0.0026 (0.01 is about 4 sd).
  Derived from experiment 742's 0.02 a year at three seeds, it is about 0.009 (0.01 is about 1 sd,
  a 25% to 30% chance of a false `inconclusive`). After the `torch` and CUDA upgrade, seed s may
  follow a different trajectory from PM30's seed s, so the two sets can behave as independent.
- **Fix.** Before any fit, compute the tolerance from PM30's own per-seed served CRPS spread (for
  example 4 standard deviations of the difference of two independent 30-seed means), print it,
  and freeze it; or make a failure stop only K5's reading, not the run. Let the maintainer choose.

### X4. Arm F's anchor is still biased low, and the two fits it compares are not defined

- **Quote.** "The reference m_ref(r) is the highest segment level of the same fit to the update days
  in the 730 days before refit r".
- **Why.** The maximum over segments selects upward: a false step in the window (bar 2 allows up
  to 1 a year; at penalty 40, a false step is at least about 1.6 sigma, 3% at sigma 0.02) makes mu
  negative by that amount at an unchanged farm, which is B1's failure in a smaller form. And "the
  same fit" is ambiguous: m(O) comes from a full-history fit as of O, whose last segment can start
  before the window, while m_ref may come from a fit restricted to the window. The two means differ
  even at an unchanged farm. Exact optimal partitioning also re-segments the past at every origin.
- **Fix.** Define both from one fit: the full-history fit as of refit r. Take m_ref(r) as the level
  of the segment that holds the days of `capacity_before`'s highest half-hours (or the last
  segment's level when the window holds no step), not the maximum. State whether m(O)'s fit
  re-segments history at each origin (it does, in `fit_levels`). The anchor gate stays as the
  backstop.

### X5. Bar 1 needs four farms, the activity gate needs three, and the test part may hold too few start days

- **Quote.** "An 8% step is found at least 80% of the time at four or more of the six farms"; "at
  least three farms saturate at every refit"; "start days with at least 45 update days after them
  in the test part".
- **Why.** A farm that does not saturate has no update days, so with three saturating farms bar 1
  fails by construction and arm F is never fitted. Experiment 618 found 144 to 162 sunny days per
  farm in about seven years (65 at one farm), roughly 20 a year. The test part is 2.8 years, so 45
  update days after a start leaves start days in about the first summer only, and "40 random start
  days per size" repeats the same few days. Experiment 618's recall at 8% was 11% at its sparse
  farm, and its sixth farm was untested.
- **Fix.** Count bar 1 over the farms that saturate (for example "at least 80% of saturating farms,
  and at least three"), state that start days are drawn without replacement and how many distinct
  ones exist, and pre-register what happens if step 2's counts show fewer than N start days at a
  farm. Run step 2 before the code review fixes these numbers.

### X6. The coverage bars do not say which interval they score

- **Quote.** Bar 3: "The causal 90% interval of the level covers the planted truth"; "k is chosen
  ... so that the causal 90% interval covers the planted truth on 90% of update days"; the spread
  s(O) squared = (k sigma)^2 / n + sigma^2 + drift^2.
- **Why.** The planted truth is a level, so a level interval (1.645 k sigma / sqrt(n), as
  `e00618_common.segment_halfwidth` computes) is meant. If the coder uses s(O), which includes
  sigma^2, coverage exceeds 95% at every k and bar 3 fails by construction.
- **Fix.** Write both formulas: the level interval exp(m ± 1.645 sqrt((k sigma)^2 / n + drift^2))
  for bar 3 and k's tuning, and the predictive interval exp(m ± 1.645 s(O)) for bar 5, the anchor
  gate, and arm F's S. Also say that s(O), not the level spread, is the S of arm F's training loss.
  That choice treats day-to-day plateau noise, which the mixture already models, as capacity
  uncertainty; the harm guard catches an over-wide upper tail, but the anchor gate is one-sided and
  will not.

### X7. Phase order: the saturation fits run before any code is reviewed

- **Quote.** Order step 2, "The saturation fits and the update-day counts run (CPU, no fit)", before
  step 3, "An Opus sub-agent writes the code"; "every phase refuses to start without its review
  marker".
- **Fix.** Either write and review a small `e00777_capacity.py` first (its own marker, counted as
  the one Opus code review's first part), or say that step 2 is an unreviewed exploratory print
  whose numbers fix only bar 1's farm count and the activity gate, and are rerun by reviewed code.

### X8. The equivalence rule for TA and PB has no reading for "not equivalent" and may lack power

- **Quote.** "equivalent when the 95% interval of TA minus PB lies inside ±0.005 points of CRPS".
- **Why.** TA minus PB is a retraining difference. At the noise in X3, a 95% interval half-width of
  0.004 to 0.010 is plausible, so "not equivalent" may come from noise, and prediction 8 then fails
  for a reason unrelated to the hypothesis.
- **Fix.** Say what "not equivalent" means for a port (for example "the data cannot tell retraining
  from a raised cap; port PB, the simpler change, if PB's line is `supported`"), and print the
  interval's half-width beside the margin.

## Minor findings

- **Compute table, high end.** The row "R2 and TA on 30; C, E, and F on 20; no arm D" gives 9.2;
  the plan's own factors give 2.84 + 0.96 + 5.76 + 0.68 + 0.4 = 10.6.
- **Prior weight.** "divided by the farm's number of training rows ... the proper Bayesian weight"
  is wrong: with a row-mean loss the proper divisor is the total training rows N, so the plan's
  prior is about N / n_f (about 6) times too strong. Both are negligible; state that the ±10% bound
  does the work.
- **Synthetic check and the bound.** A farm whose unplanted lambda_f exceeds about +0.055 cannot
  move +0.095 inside the ±0.10 bound, so the check can fail from the bound, not from
  identifiability. Plant ±0.05 and require ±0.025, or exclude a planted lambda_f flagged at the
  bound. The check confirms that lambda_f follows a mislabelled capacity, which a farm-blind neural
  network makes close to mechanical; "location not identified" overstates what a failure means.
- **Origin asserts contradict the anchor.** "the latest update day the estimate read is at most the
  origin's date minus 3 days" for every training row fails, because m_ref(r) and G_sat read data up
  to the refit. Exempt both by name, and state the anchor's use as the threshold's is stated.
- **Threshold and test part overlap.** Refit 1's G_sat reads 2023-11 to 2025-10, which is inside the
  known-answer test part, and every pre-2025-11 update day uses that threshold. State it.
- **Two clear-day tests.** Because an update day already needs 4 half-hours with CAMS irradiance at
  or above 1.15 G_sat, the K_ens test adds little, and its switch on 2024-04-01 falls inside the
  test part and refit 1's anchor window. One CAMS clear-sky test throughout is causal under the
  three-day rule and removes the regime change; a decision for the maintainer.
- **Implementer gaps.**
    - `e00745_solar_fit.py` trains through `e00742_solar_fit.fit_network_with_history`, one AdamW
      over `model.parameters()` calling `model.nll`. Arms C to F need a copied training loop with a
      farm index per row, per-row mu and s tensors, a second parameter group, and the quadrature
      loss. Say that R2 and TA call the unedited 742 loop.
    - "the default path" in the margin known answer must not mean running `e00745_solar_fit.py`,
      which claims files in experiment 745's data folder (and would skip on a matching smoke stamp).
      Call 745's `fit_and_predict` in process, or define the default path as the new script with no
      margin option.
    - Part 1's `quadrature_quantiles` is NumPy on the CPU; the plan predicts "through the quadrature
      on the GPU". Name the port, and test it against part 1's function to 1e-6.
    - The smoke refit 2025-09-01 has no row in part 1's `parameters.parquet`, so m_r and the
      starting sigma_f need a stated smoke value.
    - Create the capacity parameters after `MixtureHead` with fixed values, so seed s's network
      weights match R2's; set deterministic algorithms or a tolerance, because the per-farm gather's
      backward uses atomic adds on CUDA.
    - Warm start: name the value carried forward (stored epoch, not epoch 20).
- **Figure 3** draws six per-farm lines, above the four-colour limit the plan applies to Figure 1.
- **`HANDOVER.md`** still says the triaged plan is "not yet committed"; `7fa228db7` holds it.

## For the maintainer to decide

1. The R2 reproduction tolerance (X3): a frozen, data-derived tolerance, or a failure that stops
   only K5.
2. Bar 1's farm count against the activity gate (X5), once step 2's update-day counts are printed.
3. One CAMS clear-day test throughout, or the plan's two.
4. Whether Figures 7 and 8 may be published, and in what form.
