# Problems and the current best forecast

**The experiments serve three problems: demand at Primary substations, the output of metered
generators, and curtailment with its tails.** Each bullet ends with an evidence tag
([update rule](index.md#update-rule)), and the linked page owns the evidence.

## What NGED asks for

- **The project must give NGED new information about forecasting for its assets, and a negative
  result counts**
  ([requirements](https://openclimatefix.github.io/nged-substation-forecast/background/requirements/#core-objectives))
  (docs).
- **The requirements page sets the forecast's shape, horizon, update cycle, and day-ahead
  deadline.** Users mostly act on 1 to 10 days ahead, so skill in that band matters most
  ([requirements](https://openclimatefix.github.io/nged-substation-forecast/background/requirements/#core-objectives))
  (docs).
- **The forecast is used for two decisions: buying flexibility ahead of a high-demand risk, and
  curtailing generators ahead of a high-export risk.** The question users ask is how likely net
  demand is to cross a limit, so the tails of each forecast matter most
  ([requirements](https://openclimatefix.github.io/nged-substation-forecast/background/requirements/#the-worst-case-matters-most-forecasting-threshold-exceedance))
  (docs).

## Problem 1: demand at Primary substations

- **Version 1 covers 32 time series, of which 16 are [Primary
  substations](../glossary.md#primary-substation)** ([NGED power
  telemetry](nged-power-telemetry.md#the-series) counts the rest by type) (docs).
- **`manual_heuristic` is the baseline NGED recognises, and beating it is the core deliverable.** It
  forecasts each half-hour from 13 analogues of past weeks ([manual
  heuristic](https://openclimatefix.github.io/nged-substation-forecast/background/manual-heuristic-forecast/);
  [glossary](../glossary.md#manual_heuristic)) (docs).
- **`climatology` is the second baseline.** It forecasts from past power in the same calendar cell
  and uses no weather ([glossary](../glossary.md#climatology)) (docs).
- **On 292 daily runs at the 16 Primaries, the [quantile
  score](../glossary.md#quantile-score-and-pinball-loss) was 6.182 for `manual_heuristic` and 7.368
  for `climatology`, in points of capacity.** The production-style `xgboost_baseline` scored 10.536,
  and the [stack](../glossary.md#stack) scored 5.543 ([experiment
  87](../00087-bg2-best-guess-assembled-with-drop-one-ablations/result.md)) (exp 87; 16 Primaries,
  one year; provisional).
- **At the 4 bulk and grid supply points the same three baselines scored 14.506, 14.883, and
  20.859.** The stack scored 13.559 ([experiment
  87](../00087-bg2-best-guess-assembled-with-drop-one-ablations/result.md)) (exp 87; 4 supply
  points, one year; provisional).
- **No gain was found from removing D8's gas engine from the training target and adding a calendar
  average of the engine back.** The CRPS (continuous ranked probability score, smaller is better) of
  the cleaned arm minus the raw arm A0's was +0.117 points of capacity (percentage points of D8's
  capacity), with a 98.3% interval from -0.070 to +0.412 that includes zero ([experiment
  695](../00695-gas-engine-state-tracker-part-2-cleaned-target-and-climatology-add-back/result.md))
  (exp 695; D8, 8 monthly refits, 3 seeds; provisional).
- **An upper limit that reads D8's engine state at the valid time lowers CRPS by 1.4 to 2.4 points
  against the raw arm A0.** No forecast has that state, so the limit shows where a gain could lie
  ([experiment
  695](../00695-gas-engine-state-tracker-part-2-cleaned-target-and-climatology-add-back/result.md))
  (exp 695; D8, 8 monthly refits, a bound and not a forecast; provisional).
- **Giving the pre-training mixer D8's engine state, and then fine-tuning without it, did not
  improve the forecast: the change in CRPS was +0.009 points of capacity, and +0.009 means no
  change.** The lower ends of the 98.75% intervals are -0.055 to -0.074, so no net gain above about
  0.07 points is likely. A post hoc split (not planned, 95% intervals) at a host substation with a
  recorded engine's output added showed that the true state lowered CRPS by 0.059 when the engine
  was off and raised it by 0.225 when the engine ran, on about 19% of half-hours ([experiment 696
  (engine state in the pre-training
  mixer)](../00696-gas-engine-state-tracker-part-3-engine-state-in-the-pre-training-mixer/result.md))
  (exp 696; D8 and one host, 8 monthly refits, 10 seeds; provisional).
- **Training the pooled neural network with synthetic switching events in its lag inputs cut the
  forecast's slump into injected events by more than half.** The slump share, the fraction of an
  injected step that the median forecast follows, fell from 0.22 to 0.26 without injection to 0.08
  to 0.13 with it, in three recipes (the 3-stage reference, the ENS-only two-stage recipe, and the
  ENS-only recipe with a 90-day fine-tune half-life) at the 6 signed-megawatt and the 8 MVA-only
  Primaries, and the paired differences' intervals lie below zero. Over all rows, injection raised
  the CRPS of the 3-stage recipe at the eight by +0.036 (+0.012 to +0.060, 99.58%), and the CRPS of
  the two ENS-only recipes by +0.008 and -0.004 (both intervals include zero) ([experiment
  710](../00710-ens-only-one-shot-training-recipe/result.md)) (exp 710; 6 or 8 Primaries, 12 monthly
  refits, 3 to 5 seeds; provisional).
- **Shortening the fine-tune half-life from 0.5 years to 90 days lowered CRPS at the eight MVA-only
  Primaries.** The 3-stage recipe changed by -0.023 points (95% interval -0.040 to -0.005, post hoc)
  and the two-stage ENS-only recipe by -0.024 (99.17% interval -0.050 to -0.002). The scorer printed
  each contrast at one level only. At the six signed-megawatt Primaries the ENS-only change is
  -0.005 (-0.017 to +0.004, 99.17%). The fine-tune selection set is unweighted and chose its first
  epoch in 58 to 60 of 60 fits, so the comparison is between one-epoch fine-tunes at two weightings,
  not between selected optima ([experiment
  710](../00710-ens-only-one-shot-training-recipe/result.md)) (exp 710; 6 or 8 Primaries, 12 monthly
  refits, 3 to 5 seeds; provisional).
- **An ENS-only recipe beat the 3-stage recipe at the six signed-megawatt Primaries, on three winter
  months, and was inconclusive at the eight MVA-only Primaries.** The CRPS of the ENS-only recipe
  minus the CRPS of the 3-stage recipe was -0.034 points (99.17% interval -0.084 to -0.001) at the
  six, which the pre-registered rule reads as beating the reference, and -0.010 (-0.039 to +0.014)
  at the eight, where the rule's guard failed because the result depended on one Primary (D8)
  ([experiment 710](../00710-ens-only-one-shot-training-recipe/result.md)) (exp 710; 6 or 8
  Primaries, 12 monthly refits, 5 seeds; provisional).

## Problem 2: generator output

- **The generator experiments score 6 solar farms and 3 wind farms** ([row sets and
  scoring](row-sets-and-scoring.md#series-sets)) (exp 1; fold A; established).
- **On the 292 runs, the two baselines scored 5.718 and 5.708 at solar farms, and 13.906 and 13.461
  at wind farms.** The production-style `xgboost_baseline` scored 8.784 and 17.171 ([experiment
  87](../00087-bg2-best-guess-assembled-with-drop-one-ablations/result.md)) (exp 87; 6 solar farms,
  3 wind farms, one year; provisional).
- **`climatology` is level with `manual_heuristic` at solar farms, so a solar forecast shows skill
  only by beating both** ([experiment
  87](../00087-bg2-best-guess-assembled-with-drop-one-ablations/result.md)) (exp 87; 6 solar farms,
  one year; provisional).
- **The solar network's median runs too high in spring and too low in autumn, and neither monthly
  refits nor a day-of-year input removes the error** ([experiment
  782](../00782-solar-seasonal-bias-calendar-input-and-monthly-refits/result.md)). The control's
  error was +7.9 points of capacity in March 2026 and -10.3 in October 2026, and it did not change
  with the age of the fitted network (exp 782; 6 solar farms, one year; provisional).

## Problem 3: curtailment and tails

- **Curtailment is the capping of generators beneath a substation when its export would pass a
  limit.** The scoring code plans caps from a forecast of the substation's export, and charges the
  energy lost to the caps plus a penalty for export that stays over the limit
  ([curtailment cost theme](../themes/curtailment-cost/index.md)) (docs).
- **The two bulk supply points of the pilot hold too few events to rank forecasts at the headline
  limit, so no forecast has yet been shown to curtail less** ([experiment
  84](../00084-substation-limit-curtailment-cost-worked-example/result.md)) (exp 84; 2 bulk supply
  points; provisional).
- **Tail calibration is reported beside the headline score in every forecasting experiment**
  ([row sets and scoring](row-sets-and-scoring.md#tails-and-curtailment)) (docs).
- **The production-style 0.95 quantile was exceeded in 49% of Primary cases, against 7% for the best
  guess of experiment 33** ([experiment
  33](../00033-best-guess-architecture-vs-production/result.md)) (exp 33; 16 Primaries, 73 runs;
  provisional).

## The staged design

- **The design under test splits the forecast into stages 0, 1a, and 2** ([staged probabilistic
  forecast](https://openclimatefix.github.io/nged-substation-forecast/roadmap/staged-probabilistic-forecast/);
  [glossary](../glossary.md#stages-0-1a-and-2)) (docs).
- **N1 is a single-stage model that the best guesses below build on**
  ([glossary](../glossary.md#n1)) (docs).

## The best-guess recipes

- **The best guess of experiment 33 beat the production-style forecast by 4.89 points at Primaries,
  3.81 at solar farms, and 6.27 at wind farms.** The recipe is N1 with the [14-day
  correction](../glossary.md#14-day-correction) and a [spread factor](../glossary.md#spread-factor)
  of 1.15 for Primaries, and an ERA5-trained mixture over the 51 members for farms ([experiment
  33](../00033-best-guess-architecture-vs-production/result.md);
  [glossary](../glossary.md#best-guess)) (exp 33; 16 Primaries, 6 solar farms, 3 wind farms, one
  year; provisional).
- **[BG2](../glossary.md#bg2) scored 5.260 at the 16 Primaries and 12.925 at the 4 supply points,
  against 5.543 and 13.559 for the stack.** The Primary gain is 0.283 points (98.75% interval -0.425
  to -0.146) ([experiment 87](../00087-bg2-best-guess-assembled-with-drop-one-ablations/result.md))
  (exp 87; 16 Primaries, 4 supply points, one year; provisional).
- **BG2 for Primaries is a blend of five models with a solar offset at 5 of 16 Primaries**
  ([glossary](../glossary.md#bg2) lists the models) (exp 87; 16 Primaries, one year; provisional).
- **Refitting weekly instead of monthly lowers the Primary score by 0.123 points, and the blend by
  another 0.086.** Removing the blend from BG2 raises the score by 0.091 (exp 87; 16 Primaries, one
  year; provisional).
- **The solar offset lowers the Primary score by 0.114 points on the rows it can touch, which are
  the daylight rows from April to September at 5 of 16 Primaries.** Over all rows the gain is 0.010
  (exp 87; 5 Primaries, one year; provisional).
- **Adding the 14-day correction to the supply-point model raises the score by 0.305 points.** BG2
  serves supply points without it (exp 87; 4 supply points, one year; provisional).
- **For farms, the ensemble-trained model scored 0.050 (solar) and 0.228 (wind) points worse than
  the ERA5-trained mixture, and neither interval rules out a loss beyond the accepted margin.** No
  farm recipe is ranked (exp 87; 6 solar farms, 3 wind farms, one year; provisional).
- **Removing the three recent-power inputs from the best-guess XGBoost model worsens the Primary
  score by 0.36 points once one substation's commissioning months are cut, and the supply-point
  score by 0.28.** Farm scores barely change ([experiment
  102](../00102-simp1-simplifying-the-bg2-best-guess-before-production/result.md)) (exp 102; 16
  Primaries, one year; provisional).
- **The physics-based demand model could not be told apart from BG2 at 5 Primaries.** The convex
  model with a Kalman filter on recent errors (GAM-K; see the [animated
  explainer](../kalman-gam-explainer.md)) scored 2.800 against 2.780 for BG2 (difference
  +0.020, interval -0.109 to +0.157, not like for like) ([experiment
  111](../00111-differentiable-physics-6-ens-forecast-engine-against-bg2/result.md)) (exp 111; 5
  Primaries, one year; provisional).
- **Adding a correction neural network and a two-number solar summary to the physics-based best
  guess lowered its score from 2.752 to 2.616 (C1 -0.136, 99% interval -0.253 to -0.047).** The two
  gains add (ratio 0.99) ([experiment 220](../00220-dp-bg-stage4-assembly-with-drop-one/result.md))
  (exp 220; 5 Primaries, one year; provisional).
- **At the two grid supply points, training the lag-enabled neural network on ECMWF ENS forecasts
  alone from 2021-10-01 scored 0.134 points of CRPS better than the 3-step recipe at lead days 0 to
  5 at Bicker Fen (99% interval -0.688 to +0.420), so 8 selection months could not rank the two
  recipes.** At equal ENS history, pre-training lowered the CRPS by 0.328 points (interval +0.020
  to +0.635), and giving the 3-step recipe the long ENS history scored 0.342 points better over
  all leads (interval -0.777 to +0.093) ([experiment
  751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md)) (exp 751; 2 supply points, 8
  selection months, 10 seeds; provisional).
- **At Bicker Fen on the 8 selection months, replacing the ENS weather at lead days 6
  to 13 with month-by-half-hour climatology raised the CRPS of all three recipes by 0.78 to 0.85
  points, but the readout did not hold on the 4 later folds or on all 12 folds** ([experiment
  751](../00751-gsp-ens-only-against-era5-cams-pretraining/result.md)) (exp 751; 2 supply points, 8
  selection months; provisional).
- **On 20 development months at the two grid supply points, giving the lag-enabled neural network's
  second stage every ENS row from 2021-10 scored 0.148 points of CRPS better than the same neural
  network trained on the 730 days before the cut-off at Bicker Fen (98.75% interval -0.342 to
  +0.047), so the experiment could not confirm the gain, and on 5 later months the same arm was
  0.344 worse at Walpole.** On experiment 751's own 8 months the gain was 0.160, not 0.342, and a
  possible reason, untested, is that experiment 751's control had trained stage 2 on 14 to 23 months
  of ENS in some folds. Dropping the single fold 2025-07 would have made the gain significant
  ([experiment 760](../00760-gsp-extended-folds-arm-r-family/result.md)) (exp 760; 2 supply points,
  20 development and 5 sealed months, 10 seeds; provisional).

- **At the two grid supply points, three of the four versions of the axial-attention demand
  network (the MSA) scored 0.0965 to 0.1036 points of CRPS worse than arm R at Bicker Fen, while M1
  (trained on injected level steps) scored 0.1007 better; every 98.75% interval contains zero.** The
  intervals are about 0.43 points on each side, above the 0.17-point porting threshold, so the year
  could not show a gain worth porting ([experiment
  756](../00756-gsp-msa-level-following-arms-part-1/result.md)) (exp 756; 2 supply points, 8
  selection months, 5 seeds against arm R's 10; provisional).
- **The MSA's median forecast jumps at each 12:00 UTC seam between lead days by 1.7 to 1.8 points of
  capacity at Bicker Fen and 3.8 at Walpole, and arm R does not** ([experiment
  756](../00756-gsp-msa-level-following-arms-part-1/result.md)) (exp 756; 2 supply points, 8
  selection months; provisional).
- **A night-level input (M2) and PV_Live history (M3) barely changed the MSA's forecast.** They
  moved the median forecast of the unchanged MSA by a median absolute 0.22 and 0.015 points of
  capacity at Bicker Fen ([experiment 756](../00756-gsp-msa-level-following-arms-part-1/result.md))
  (exp 756; 2 supply points, 8 selection months; provisional).

## Superseded positions

- **A 14-day error correction on a frozen model is no longer the default for Primary demand.** The
  position of experiments 17, 19, and 21 is superseded by weekly refitting without the correction
  (experiments 34 and 48)
  ([retraining theme](../themes/retraining-and-training-history/index.md)) (exp 34, 48; Primary
  demand; provisional).
- **"Keep ERA5 for stage 1a until a CAMS arm has a bias-corrected ensemble" is superseded.**
  Experiment 14 paired a CAMS-trained stage 1a with a stage 0 correction, and scored 0.067 points
  better than raw ensemble input (97.5% interval -0.094 to -0.039); its verdict is inconclusive
  because the daylight bias check failed in single months ([experiment
  14](../00014-cams-trained-stage1-with-stage0-ens-correction-demand/result.md)) (exp 14; 16
  Primaries, one year; provisional).
- **"Train demand stage 1a from 2023-09" is superseded.** Each Primary now starts at its first
  usable date ([NGED power telemetry](nged-power-telemetry.md#gaps-ramp-up-and-regime-changes)), and
  whether old years help is unsettled ([long history and drift
  theme](../themes/differentiable-physics-long-history-and-drift/index.md)) (exp 103, 104, 106, 107;
  16 Primaries for start dates, 5 for history; provisional).
- **"ERA5-trained" in experiments 1, 3, 9, and 22 assumes ERA5 is the only estimate of past
  weather.** Name the weather source at lag times in every write-up ([weather
  inputs](weather-inputs-by-product.md#availability-at-forecast-time)) (docs).

## What production does today

- **No numbered model release exists, so the live service has no adopted experiment winner**
  ([model
releases](https://openclimatefix.github.io/nged-substation-forecast/live_service/model-releases/))
(docs).
- **The production-style forecast loses to `manual_heuristic` at Primaries.** In experiment 13 its
  mean absolute error of the median was 1.69 points of capacity higher (99% interval +0.98 to
  +2.59) ([experiment
  13](../00013-primary-demand-against-stored-baselines/result.md)) (exp 13; 16 Primaries, 73 runs;
  provisional).
- **The origin of the stored production-style table is unconfirmed**, so its scores may not match
  the deployed forecast ([glossary](../glossary.md#xgboost_baseline)) (exp 87; stored table;
  provisional).
- **A 14-day look-back offset on the stored forecast gains only at lead days 1 and 2.** At 14
  Primaries it scored 0.127 and 0.096 points of CRPS better on lead days 1 and 2, and 0.043 to 0.155
  worse from lead day 5, so one offset at every lead time did not beat the stored forecast
  ([experiment
  706](../00706-inference-time-level-tracking-part-1-look-back-offsets-by-driver-on-stored-forecasts/result.md)).

## Which results are provisional

- **Every score above rests on one validation year (July 2025 to June 2026), and several settings
  were chosen on that year.** The gains are probably optimistic
  ([production reference and best guess](../themes/production-reference-and-best-guess/index.md))
  (docs).
- **Scores on different row sets, quantile levels, or series counts are not comparable.** The 16
  Primary scores near 5 and the 5-Primary scores near 2.7 come from different rows ([row sets and
  scoring](row-sets-and-scoring.md)) (docs).

- **Lowering the Primary demand neural network's constant pre-training rate from 5e-4 to 1.25e-4
  raised mean single-seed CRPS at the eight MVA-only Primaries at the 2025-11 refit by 0.1318 points
  of capacity, a shift present in every seed, and left the pre-training validation loss 0.037 to
  0.038 nats higher.** A cosine decay from 5e-4 to 5e-6 over 60 epochs changed mean single-seed CRPS
  by -0.0072 at the six signed-MW Primaries and -0.0076 at the eight MVA-only Primaries, with
  intervals that include zero ([experiment
  754](../00754-primary-demand-seed-spread-training-settings/result.md)) (exp 754; 14 Primaries, 4
  refits, 20 seeds; provisional).
- **In the held-out 2026-08 refit, 58% of the observed half-hours at the signed-MW Primary labelled
  D14 lay below q01 of every arm's served forecast, a median bias of -8.8 points of capacity.**
  Experiment 754's results audit saw the shift every week from 2026-07-27 to 2026-09-14 and suspects
  a change of level or configuration after the training window. At the six signed-MW Primaries,
  13.9% of half-hours lay below the served q01, against 1% nominal ([experiment
  754](../00754-primary-demand-seed-spread-training-settings/result.md)) (exp 754; D14, 1 refit, 10
  seeds, from the audit; provisional).

Last checked against experiment 760.
