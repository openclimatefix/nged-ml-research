# Sign convention and flipped signs

**NGED's history of one series has the wrong sign: Bicker Fen 132kV (series 28, D1) before the
half-hour stamped 2026-11-25 08:30 UTC. The stored tables have carried the repair since their
rebuild on 2026-12-03.** A
search of every other series found no reversal, though a few series cannot be tested. This page
states the sign convention, the one known flip and its fix, the earlier results that the flip
affects, and how to check a sign. Reverse flow, where a correctly signed reading is negative, is
covered by [reverse flow at the signed-MW Primaries](reverse-flow-at-signed-mw-primaries.md) and
[reverse flow at the MVA Primaries](reverse-flow-at-mva-primaries.md).

## The convention

- **At a substation (grid supply point, bulk supply point, or Primary), a positive MW reading is
  power flowing towards end-users.** A negative reading is net export up the electricity network
  (the `contracts` package's README; [final models](../final-models.md)) (code).
- **At a customer meter, a positive MW reading is the customer sending power to NGED.** A generator
  that idles on its own station load therefore reads slightly negative between runs
  ([experiment 739](../00739-sign-flip-audit-of-nged-metered-series/result.md#verdict)) (code; exp
  739; one customer meter; provisional).
- **An MVA reading is apparent power and is never negative.** A negative value at an MVA series is a
  fault between the meter and us, not an export ([NGED power
  telemetry](nged-power-telemetry.md#units)) (code). The eight Primaries metered in MVA hold no
  negative reading, and the two wind farms metered in MVA hold one, of -0.1 ([experiment
  739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) (exp 739; 10 series;
  established).

## Bicker Fen 132kV (series 28, D1): flipped until 2026-11-25 08:30 UTC

- **NGED's history of series 28 before 2026-11-25 08:30 UTC is the negative of the true flow.** The
  unrepaired values step from -91.5 MW (stamped 08:00) to +89.4 MW (stamped 08:30), where NGED's
  stored history joins its new feed. Independent reference tests give the wrong sign in all 58
  testable months before that instant, and series 28's first week is wrong too, so the flip runs
  from the start of the history ([experiment
  739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) (exp 739; series 28, whole
  history; established).
- **The stored tables carry the repair, so read series 28 as stored.** [PR #1731 (Negate series 28's
  power before 2026-11-25 08:30 UTC at
  ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731) negates series
  28's readings before that instant at ingestion. The raw and cleaned power tables were rebuilt with
  the repair at about 16:14 UTC on 2026-12-03. A cached table or stored prediction made before that
  rebuild still holds the flipped series ([data-processing
  page](../data-processing.md#series-and-units)) (docs; data checked 2026-12-03).
- **Retraining the lag-enabled neural network on the right sign of series 28 gave no change in
  forecast skill that a one-year backtest could detect.** Over the 12 monthly refits, the continuous
  ranked probability score (CRPS) of the neural network trained on the right sign minus that of the
  neural network trained on the wrong sign was -0.064 points of capacity at series 28 (97.5%
  interval -0.450 to +0.320) and +0.026 at series 27 (-0.365 to +0.347), and the two seeds disagreed
  in sign at series 28. The one-year backtest's scores for the two grid supply points (experiment
  669) are therefore not shown to be wrong ([experiment
  740](../00740-gsp-retrain-after-series-28-sign-repair/result.md)) (exp 740; 2 grid supply points,
  12 monthly refits, 2 seeds; provisional).
- **Do not gate series 28's sign on every fold's scored mean being positive.** The mean of the
  corrected series' scored rows runs from -17.0 to +24.1 points of capacity across the 20
  development folds of 2024-11 to 2026-06, and some months, 2025-11 and 2025-12 among them, are
  negative on a correct sign. Gate on the mean of each 730-day training window (positive in all 25
  folds), the pooled mean of the scored rows (about +2.1 points; a flipped sign gives about -2), and
  a per-fold floor of -20 points ([experiment
  760](../00760-gsp-extended-folds-arm-r-family/result.md)) (exp 760; series 28, 25 folds;
  provisional).
- **Re-read any earlier result that used series 28's sign.** These results were computed on the
  flipped history. The list comes from a search of every write-up for Bicker Fen, D1, series 28,
  "grid supply point", and "GSP", with each match read in context, so a write-up that refers to
  Bicker Fen in other words may still be missing:
    - [Experiment 27](../00027-pvlive-lags-in-stage2-gsp-demand/result.md) found its "sign check
      failed": on summer middays its delta correlated with PV_Live at +0.45 at Bicker Fen and -0.26
      at Walpole.
    - [Experiment 629](../00629-bsp-group-sum-of-nodes-against-direct-bsp-forecast/result.md)
      found the meter minus its Primaries at -39.6 MW at Bicker Fen against +135.8 MW at Walpole.
    - [Experiment 103](../00103-differentiable-physics-1-data-look/result.md)'s generator screen
      flags D1 on 73% of dark half-hours, and the [data-processing
      page](../data-processing.md#decide-which-rows-are-demand) calls the grid supply points
      "dominated by generation", partly on D1 reading below 5 points of capacity on 75% of nights.
    - [Experiment 506](../00506-mva-sign-evidence-dip-depth-and-gated-solar-rule/result.md) counts
      D1 as 69.4% negative and "mostly generation".
    - [Experiment 604](../00604-bsp-gsp-pilot-design-for-the-bake-off/result.md) reads Bicker Fen's
      correlation of -0.51 with the bulk supply point beneath it as generation, and experiments
      [611](../00611-bsp-gsp-pilot-backtests-for-the-bake-off/result.md) and
      [622](../00622-bsp-gsp-lagged-against-lag-free-matched-d5-thermal-lag-rematch/result.md)
      describe D1 as the grid supply point that mostly exports power.
    - [Experiment 84](../00084-substation-limit-curtailment-cost-worked-example/result.md) left
      Bicker Fen unscored, marked "sign unconfirmed".
    - [Experiment 386](../00386-bsp-gsp-demand-v1-top-down-bg2-gam-simple-xgboost/result.md) states
      that it assumed the sign convention without checking it.
    - Experiments [3](../00003-era5-trained-stage1a-vs-ens-trained-demand/result.md),
      [5](../00005-lag-placement-stage1b-vs-stage2-demand/result.md),
      [6](../00006-stage1a-demand-input-feature-sweep/result.md),
      [8](../00008-lag-summaries-in-stage2-calibrator-demand/result.md),
      [9](../00009-cams-trained-stage1a-vs-era5-trained-demand/result.md),
      [11](../00011-school-term-and-return-to-work-columns-stage1a-demand/result.md),
      [13](../00013-primary-demand-against-stored-baselines/result.md),
      [14](../00014-cams-trained-stage1-with-stage0-ens-correction-demand/result.md),
      [18](../00018-staged-chain-vs-n1-serving-latency-lag-anomalies-demand/result.md),
      [21](../00021-error-correction-variants-bsp-gsp-demand/result.md),
      [24](../00024-pooling-groupings-demand-xgboost/result.md),
      [25](../00025-price-change-features-stage1-demand/result.md),
      [28](../00028-pvlive-forecast-in-stage2-gsp-demand/result.md),
      [30](../00030-lagged-power-feature-sets-primary-demand/result.md),
      [31](../00031-embedded-pv-features-primary-demand/result.md),
      [32](../00032-substation-fingerprints-pooled-demand/result.md),
      [33](../00033-best-guess-architecture-vs-production/result.md),
      [34](../00034-retraining-cadence-and-cheap-proxies-demand/result.md),
      [35](../00035-lead-weighted-quantile-blend-of-stored-models/result.md),
      [36](../00036-hierarchy-aware-bsp-gsp-forecasts/result.md),
      [48](../00048-weekly-retraining-confirmation-and-extension-demand-generators/result.md),
      [80](../00080-bm0-zero-base-margin-xgboost-quantile-models/result.md),
      [87](../00087-bg2-best-guess-assembled-with-drop-one-ablations/result.md),
      [97](../00097-cal1-post-hoc-recalibration-of-bg2-quantiles-tails/result.md),
      [102](../00102-simp1-simplifying-the-bg2-best-guess-before-production/result.md),
      [415](../00415-pooled-mixture-density-network-at-bulk-and-grid-supply-points/result.md),
      [426](../00426-mdn-neighbouring-primaries-graph-and-bottom-up-design/result.md),
      [475](../00475-recipe-on-bulk-and-grid-supply-points-against-pooled-plain-network/result.md),
      [564](../00564-pooled-primary-bsp-gsp-m2-reduced/result.md),
      [570](../00570-price-encoder-part-1-known-answer-test-and-pretrained-stack/result.md),
      [619](../00619-bsp-gsp-lag-enabled-network-for-the-bake-off/result.md),
      [633](../00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network/result.md),
      [668](../00668-documentation-of-the-one-year-backtest-files-models-training-and-performance/result.md),
      [669](../00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points/result.md),
      and
      [683](../00683-walk-forward-calibration-of-the-quantile-bands-in-the-one-year-backtest-files/result.md)
      fit, score, or check the readings of Bicker Fen, one of the 4 bulk and grid supply points, and
      each carries an update note.

  Whether each conclusion changes has not been checked (exp 3, 5, 6, 8, 9, 11, 13, 14, 18, 21, 24,
  25, 27, 28, 30, 31, 32, 33, 34, 35, 36, 48, 80, 84, 87, 97, 102, 103, 386, 415, 426, 475, 506,
  564, 570, 604, 611, 619, 622, 629, 633, 668, 669, 683, 739; series 28; unchecked).
- **Series 28's hierarchy check could not catch the flip.** Skegness bulk supply point (series 2,
  D13) correlates negatively with series 28, which is equally consistent with either series being
  flipped. A sign check needs a reference that cannot be flipped
  ([experiment 739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) (exp 739; series 2
  and 28; provisional).

## Every other series

- **No other MW series shows a reversal.** Every testable month has the expected sign at 9 of the 10
  other testable MW substations and at 8 of the 10 MW customer meters. Walpole 132kV (series 27, D6)
  has the wrong sign in 3 of its 37 testable months, all winter months. Those months are consistent
  with Walpole's flow swinging with wind rather than demand, which was not tested. No instant
  elsewhere was found at which a series became its own mirror image ([experiment
  739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) (exp 739; 22 MW series to
  2026-12-03; provisional).
- **Three MW series cannot be tested against independent data:** Wrangle T1 (series 12, D15) and
  two anonymised customer meters. Wrangle T1's negative readings look like steady embedded export,
  not a reversed meter: its winter profile rises in the evening, from -1.06 MW at midnight to -0.07
  MW at 18:00 UTC, and its reverse flow is described under [D15 on the signed-MW
  page](reverse-flow-at-signed-mw-primaries.md#d15-reverse-flow-as-the-usual-state)
  ([experiment 739](../00739-sign-flip-audit-of-nged-metered-series/result.md#series-12-wrangle-t1))
  (exp 739; series 12; provisional).
- **A reversal shorter than about a month would go unseen at Wrangle T1, at Walpole 132kV (series
  27, D6), and at three customer meters.** On copies with a flip injected at eight instants, the
  search found at most 1 of 8 at those series, against 5 to 8 of 8 at most substations and solar
  farms ([experiment
  739](../00739-sign-flip-audit-of-nged-metered-series/result.md#how-many-injected-flips-the-tests-find))
  (exp 739; 22 MW series; provisional).
- **Walpole's sign cannot be read from winter demand.** Walpole swung between -374 and +486 MW over
  the three weeks around 2026-11-25, and its winter correlation with the Boston MVA Primaries has a
  median of -0.05; its summer test against the solar farms has the expected sign in all 32 voting
  months ([experiment 739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) (exp 739;
  series 27; provisional).
- **Every MVA Primary reads as demand rather than its mirror on at least one of two votes, and both
  MVA wind farms follow the MW wind farm.** An MVA reading cannot hold a reversed sign, so the
  remaining fault would be values that rise when demand falls. None of the eight Primaries metered
  in MVA shows that fault on both votes. Stickney's summer vote reads the other way, for a cause not
  shown ([reverse flow at the MVA
  Primaries](reverse-flow-at-mva-primaries.md#every-mva-primary-reads-as-demand-on-at-least-one-test))
  (exp 739; 10 series; provisional).

## How to check a sign

- **Use a reference that cannot itself be flipped.** In experiment 739 the references bottom out
  in the MVA Primaries' sum (a magnitude), the sun's position, and the metered solar farms, whose
  sign the sun's position fixes. A parent or child MW series can be flipped too, as series 28,
  the grid supply point above series 2, was ([experiment
  739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) (exp 739; method; provisional).
- **Test a substation against the MVA Primaries' sum in winter, and against the solar farms'
  output in summer.** In winter the correlation should be positive; in summer, a sunnier half-hour
  than usual should lower the reading (exp 739; 12 MW substations; provisional).
- **Do not judge a customer meter by the median of its non-zero readings.** A generator that idles
  on its own load for a week and then exports passes that test as a flip
  ([experiment 739](../00739-sign-flip-audit-of-nged-metered-series/result.md#verdict)) (exp 739;
  one customer meter; provisional).
- **Look for a flip at a feed boundary.** Series 28's flip sits exactly where NGED's stored history
  joins its new feed, so check the half-hours either side of any such join (exp 739; series 28;
  provisional).

Last checked against experiment 760.
