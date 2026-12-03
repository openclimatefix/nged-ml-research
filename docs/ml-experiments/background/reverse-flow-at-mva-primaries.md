# Reverse flow at the MVA Primaries

**Of the eight Primaries metered only in MVA, only Stickney (D12) is thought to have reverse flow
often, and no meter has ever confirmed reverse flow at any of the eight.** Reverse flow is a
half-hour in which power runs from the Primary up towards the bulk supply point, usually because
embedded solar output exceeds demand at midday. An MVA meter reports apparent power, the size of
the flow without its direction, so a reverse-flow half-hour is stored as a positive number: the
reading "folds" at zero. Every statement on this page is therefore an inference from the shape of
the readings or from a fitted model. The eight Primaries metered in signed MW are covered by
[reverse flow at the signed-MW Primaries](reverse-flow-at-signed-mw-primaries.md).

## The eight MVA Primaries

| D code | Primary | Series | Reverse flow, best current reading |
|---|---|---|---|
| D12 | Stickney | 14 | Often: on sunny middays from April to September |
| D22 | Langrick | 15 | Rare and small |
| D8 | Marsh Lane | 26 | Found only by a neural network's export gate, not by any physics fit; NGED's label says yes |
| D2 | Warth Lane Skegness | 25 | None found |
| D3 | Sleaford Road Boston | 3 | None found |
| D4 | Ingoldmells | 11 | None found |
| D19 | Chapel St Leonards | 9 | None found |
| D21 | Alford | 24 | None found |

- **The D codes are the anonymised labels the write-ups use** ([glossary](../glossary.md#d-codes);
  [experiment 152](../00152-dp-mva-fold-aware-gam-k-at-mva-only-primaries/result.md)) (exp 152;
  8 Primaries; established).
- **Stickney (D12) sits under Boston bulk supply point (D17), and is the one MVA child whose sign
  could move a bulk-supply-point forecast**; the measured change is too small to detect
  ([experiment 204](../00204-dp-bsp-full-bottom-up-with-signed-mva-children/result.md)) (exp 204;
  2 bulk supply points; provisional).
- **NGED's own labels say D8 "Yes", D12 and D22 "Maybe", and the other five "No"** for reverse flow
  ([experiment 152](../00152-dp-mva-fold-aware-gam-k-at-mva-only-primaries/result.md)) (exp 152;
  NGED's list; established).

## Stickney (D12): the one clear case

- **Every fold-aware fit puts reverse flow at Stickney on most sunny middays.** A sunny midday is an
  April-to-September half-hour from 10:00 to 13:30 UTC with irradiance at least 70% of clear-sky.
  [Experiment 152](../00152-dp-mva-fold-aware-gam-k-at-mva-only-primaries/result.md) fits reverse
  flow on 100% of them, at up to 5.3 MW (exp 152; D12; provisional).
- **Other fits give lower shares, because they count different rows.**
  [Experiment 110](../00110-differentiable-physics-5-embedded-generation-and-capacity/result.md)
  puts reverse flow on 25% of all D12 rows and recovers a power factor of 0.953 (0.950 to 0.955)
  there, the only MVA Primary where a power factor was recovered.
  [Experiment 370](../00370-mva-fold-pv-capacity-and-eight-primaries/result.md) fits reverse flow
  on 0.70 of sunny training half-hours at the scored cut (0.62 at the replicate cut) and chooses the
  fold-aware fit only at D12 (exp 110, 152, 370; D12; provisional).
- **The sign at Stickney can be checked only indirectly, and the indirect check is weak.** The
  closure of Boston bulk supply point gives Stickney a coefficient of 1.02 with an interval that
  includes zero ([experiment 152](../00152-dp-mva-fold-aware-gam-k-at-mva-only-primaries/result.md))
  (exp 152; D12; provisional).
- **The earliest fit to report reverse flow at Stickney is not evidence on its own.**
  [Experiment 79](../00079-pvdis-7-mw-at-mva-only-primaries/result.md) found flow negative on 75%
  to 87% of daylight half-hours from 2021 only from post hoc starting values, and the same fit
  failed where the answer was known (exp 79; D12; provisional).
- **Stickney's midday reading does not dip towards zero.** In the 10:00 to 15:00 window Stickney
  never falls below 5.0 points of capacity, so a midday dip screen cannot see its reverse flow
  ([experiment 506](../00506-mva-sign-evidence-dip-depth-and-gated-solar-rule/result.md)) (exp 506;
  D12; provisional).

## Langrick (D22) and Marsh Lane (D8)

- **Langrick has rare, small reverse flow at most.** Fits put it on 3.7% of sunny middays (0.7% in
  a replicate) at up to 0.14 MW
  ([experiment 152](../00152-dp-mva-fold-aware-gam-k-at-mva-only-primaries/result.md)), and on 0.7%
  of rows with no recoverable power factor
  ([experiment 110](../00110-differentiable-physics-5-embedded-generation-and-capacity/result.md))
  (exp 110, 152; D22; provisional).
- **No physics fit finds reverse flow at Marsh Lane, but its history is short and changes meaning
  twice.** NGED stopped adding D8's gas engine's output to Marsh Lane's reading on 2023-08-15, and
  8.91 MW of 11 kV solar was connected on 2025-03-24; experiments use 2025-04-01 as the start of
  usable history ([data processing](../data-processing.md); [experiment
  194](../00194-ps1-ps5-generator-visibility-d8-analogue-break-and-price-following-census/result.md))
  (exp 152, 194, 370; D8; provisional).
- **D8's gas engine folds the reading at low demand.** From a level below 3 MVA, 626 of 627
  steps of at least 1.5 MVA in 2023-09 to 2025-02 are rises, which is what an engine pushing the
  real flow below zero looks like through an MVA meter
  ([experiment 694](../00694-gas-engine-state-tracker-part-1/result.md)) (exp 694; D8; provisional).
- **The engine's midday output gives no evidence of export on sunny days.** On 392 sunny-midday
  half-hours with generator data, the engine's output stays below Marsh Lane's night-time demand
  ([experiment 506](../00506-mva-sign-evidence-dip-depth-and-gated-solar-rule/result.md)) (exp 182,
  506; D8; provisional).
- **A midday dip screen flags Marsh Lane most, the opposite of what the fits find.** The screen
  flags 6.7% of sunny days at Marsh Lane (lowest reading 0.26 points), and 1.2% at both Langrick
  (0.16 points) and Stickney (5.0 points). At a power factor of 0.97 its threshold also flags 34% of
  days with no reverse flow (area under the curve 0.84 to 0.88), so the screen is not a sign label
  ([experiment 506](../00506-mva-sign-evidence-dip-depth-and-gated-solar-rule/result.md))
  (exp 506; 8 Primaries; provisional).
- **A neural network with a per-Primary export gate opened the gate at D8 and D12 in all 21 fits,
  and kept it shut at the other six.** Neither Primary has signed truth to score the gate against
  ([experiment 420](../00420-neural-mva-export-gated-signed-final/result.md);
  [experiment 424](../00424-neural-mva-export-gated-signed-ens-serving-test/result.md)) (exp 420,
  424; 8 Primaries; provisional).
- **Midday dips at Marsh Lane are mostly the gas engine, and Langrick's are unexplained.** The
  engine was running on 55 of Marsh Lane's 71 dip days; Langrick's dips have no identified cause;
  Stickney exports about five times its night import, beyond what the method could calibrate
  ([experiment 508](../00508-mva-shoulder-hours-and-d8-d22-dips-solar-or-load-shift/result.md)) (exp
  508; D8, D12, D22; provisional).
- **No meter records reverse flow at Marsh Lane, so a forecast of it has to be trained on synthetic
  days** ([experiment 733](../00733-msa-forecaster-with-untangled-d8-history/result.md)) (exp 733;
  D8; provisional).

## The five Primaries without reverse flow

- **D2, D3, D4, D19, and D21 never come near zero on a sunny midday, while D8, D12, and D22 do**
  ([experiment 656](../00656-pv-probe-through-the-mva-fold-at-eight-primaries/result.md);
  [experiment 673](../00673-pv-capacity-for-nged-per-primary-with-register-cross-check/result.md)).
  No fit finds reverse flow at any of the five. Their lowest readings at any hour are 5.4, 4.9, 4.9,
  0.92, and 1.6 MVA ([experiment
  152](../00152-dp-mva-fold-aware-gam-k-at-mva-only-primaries/result.md)); D19's 0.92 is close to
  Stickney's 0.87, so the lowest reading alone does not separate the groups (exp 79, 152, 656, 673;
  8 Primaries; provisional).
- **At these five, an MVA reading can be read as demand in MW times a power factor.** The magnitude
  signed flow stays positive, so the reading equals its size and folding changes nothing; the power
  factor is held at 0.97 where it cannot be fitted ([experiment
  110](../00110-differentiable-physics-5-embedded-generation-and-capacity/result.md)) (exp 110; 6
  Primaries; provisional).

## Every MVA series reads as demand, not as mirrored demand

- **All eight MVA Primaries rise and fall with demand.** In winter seven of the eight correlate
  positively with their signed-MW bulk supply point (median +0.37 to +0.84); Marsh Lane's median is
  +0.06, too weak to decide. On a midday sunnier than neighbouring days the reading falls at every
  Primary except Stickney, whose summer test reads the other way; folded reverse flow is a plausible
  cause but is not shown. Stickney passes on the winter test and Marsh Lane on the summer test. The
  check was post hoc
  ([experiment
  739](../00739-sign-flip-audit-of-nged-metered-series/result.md#mva-series-read-as-demand-not-as-mirrored-demand-post-hoc))
  (exp 739; 8 Primaries and 2 wind farms; provisional).
- **A sunnier-than-usual midday is a sign test only at a Primary without reverse flow.** On series
  16, a signed-MW Primary, folded with injected solar until 77% of its midday half-hours reversed,
  the summer test flipped in every month, while the winter test and the low-sun bin (solar output
  below 0.35 of the farms' 99th percentile) kept the right sign. Mirrored copies of four signed-MW
  Primaries reversed both tests
  ([experiment 739](../00739-sign-flip-audit-of-nged-metered-series/result.md)) (exp 739; 4
  Primaries, injected and mirrored; provisional).

## What has been tried to recover the sign

**No method has produced a trusted signed series at any MVA Primary.** Each attempt below failed its
own known-answer test, or could not be checked.

- **Alternating sign and solar fits** found reverse flow only at Stickney, with a balanced accuracy
  of 0.78 to 0.81 on hidden-sign tests against a bar of 0.80
  ([experiment 79](../00079-pvdis-7-mw-at-mva-only-primaries/result.md)) (exp 79; 8 Primaries;
  provisional).
- **A folded latent loss in XGBoost** made the sign follow its starting value: negative on 68% to
  98% of sunny-midday half-hours at six Primaries with no known reverse flow
  ([experiment 387](../00387-xgboost-folded-latent-loss-at-mva-only-primaries/result.md)) (exp 387;
  8 Primaries; provisional).
- **A signed-label rule** failed its known-answer test, with a pooled balanced accuracy of 0.834
  against 0.85 ([experiment
  408](../00408-xgboost-signed-label-and-cams-columns-at-mva-only-primaries/result.md)) (exp 408;
  8 Primaries; provisional).
- **A fit through the meter recovers the sign at folded MW Primaries with zero reactive power, but
  invents reverse flow where there is none**, at 1 of 5 known-answer Primaries; neither a
  solar-forecast gate nor a readings-only rule fixed that ([experiment
  358](../00358-mva-fold-known-answer-at-folded-mw-primaries/result.md); [experiment
  362](../00362-mva-fold-gated-fit-known-answer/result.md); [experiment
  365](../00365-mva-fold-readings-only-reverse-flow-rule/result.md)) (exp 358, 362, 365; folded MW
  Primaries; provisional).
- **An irradiance-correlation rule picks reverse flow at Stickney only, and fails at a power factor
  of 0.97**, where the readings no longer show the reverse flow
  ([experiment 366](../00366-mva-fold-irradiance-correlation-reverse-flow-rule/result.md)) (exp
  366; 8 Primaries; provisional).
- **A day labeller misses 54 of 59 real reverse-flow days**, which are shallow and short
  ([experiment 674](../00674-mva-sign-labels-soft-and-hard-pv-prior-day-labeller/result.md)) (exp
  674; provisional).
- **Hidden-sign fits of a neural network over the electricity network, and bulk-supply-point
  closure,** were both inconclusive: the hidden-sign fits stopped on their harm gate, and the
  closure slope at D15 was 2.02 against a bar of 0.7 to 1.3
  ([experiment 721](../00721-msa-mva-to-mw-rung-1-hidden-sign-fits-of-the-network/result.md);
  [experiment 722](../00722-msa-mva-bsp-closure-and-fast-hint/result.md)) (exp 721, 722;
  provisional). Two follow-ups gave no sign label: one stopped before it ran on real data, and one
  was invalid ([experiment
  720](../00720-msa-mva-to-mw-rung-0-signed-power-from-mva-meters/result.md); [experiment
  723](../00723-msa-mva-bsp-closure-and-fast-hint-part-2-post-hoc/result.md)) (exp 720, 723;
  provisional).
- **Closure cannot settle a sign**, because the bulk supply points are only 58% to 71% metered by
  their Primaries ([experiment
  506](../00506-mva-sign-evidence-dip-depth-and-gated-solar-rule/result.md)) (exp 506; 2 bulk
  supply points; provisional).

## What reverse flow at the MVA Primaries means for a forecast

- **Converting the MVA children to signed flow barely moves a bulk-supply-point forecast.** The
  change is -0.019 points at Boston (D17), through Stickney, with an interval that includes zero,
  and 0.000 at Skegness (D13)
  ([experiment 204](../00204-dp-bsp-full-bottom-up-with-signed-mva-children/result.md)) (exp 204; 2
  bulk supply points; provisional).
- **The fold does not explain why forecasts trail at D8, D12, and D22.** Modelling the fold moved
  D8's score by less than half a point; folding the six signed-MW Primaries moved the gap by -0.015
  points; and the large gaps sit at D8, D12, and D22
  ([experiment 353](../00353-d8-research-default-with-mva-fold/result.md);
  [experiment 372](../00372-mva-fold-rule-chosen-fit-at-all-primaries/result.md);
  [experiment 374](../00374-mva-fold-stage-two-at-eight-primaries/result.md);
  [experiment 393](../00393-gam-mva-fold-data-analysis/result.md)) (exp 353, 372, 374, 393; 8
  Primaries; provisional).
- **Lags do not help the MVA Primaries by correcting reverse flow.** Their gain is as large at night
  as on sunny middays ([experiment
  576](../00576-lag-gap-by-half-hour-type-eight-mva-and-six-mw-primaries/result.md)) (exp 576; 8
  Primaries; provisional).
- **Use an MVA Primary for demand only on dark rows.** The rule lives on the [data-processing
  page](../data-processing.md#decide-which-rows-are-demand) (docs).
- **No experiment has tested reverse flow at the MVA wind farms.** Their noisy near-zero readings
  occur at all wind speeds, not only at low wind
  ([experiment 210](../00210-wind-idle-noise-mva-artefact/result.md)) (exp 210; 3 wind farms;
  provisional).

Last checked against experiment 739.
