# Hierarchy and pooling: research plan

**A lower number in the "Priority" column runs sooner.**

## Priority

| Id | Question | Priority | Waits for | State |
|---|---|---|---|---|
| 426 | Is a graph network over the Primaries, a bulk supply point forecast built from the Primaries beneath it, or neighbour-based outlier spotting worth a fit, compared with simple neighbour statistics? | Low (end of the weekend programme) | Nothing | Finished: not supported, see experiment 426 |
| 475 | Does the first-release recipe beat the pooled plain network of experiment 415 at the two bulk and two grid supply points? | Medium | Experiment 470 (optional) | Finished: not supported, see experiment 475 |
| 525 | Does a 0/1 metering-type input (signed MW or apparent power in MVA) improve the lag-free demand network, compared with a constant column and with the 37-input L-Ww? | Medium | Experiments 519 and 522 | Finished: not supported, see experiment 525 |
| 619 | Does a lag-enabled demand network forecast the 2 bulk supply points and the 2 grid supply points better than the lag-free network at days 1 to 3? | High (bake-off development) | Experiment 611 | Finished: partly supported, see experiment 619 |
| 622 | Does a lag-enabled demand network beat a lag-free network at days 1 to 3 at the 2 bulk supply points and the 2 grid supply points, when both use the D5 offset and the thermal-lag columns? | High (bake-off development) | Experiment 619 | Finished: partly supported, see experiment 622 |
| [604](../../00604-bsp-gsp-pilot-design-for-the-bake-off/result.md) | What would a pilot that backtests the best demand forecast at the 2 bulk supply points and 2 grid supply points need, and what would it cost? | Done | Nothing | Finished (inconclusive): The pilot is affordable and the data are clean, but the 4 series differ from the Primaries in two ways (see the result page). |
| [771](../../00771-gsp-network-pooled-across-many-gsps/result.md) | Does one neural network trained on many grid supply points forecast Walpole and Bicker Fen better than a network trained on those two alone? | High (NESO may want every GB GSP) | Nothing | Finished (inconclusive): pooling over 10 or 50 public GSPs left the CRPS at Walpole and Bicker Fen within about 0.5 points of the two-GSP control, and the public GSPs themselves forecast at 1.2 to 7.2 points of scoring capacity |
| 779 | Does the K1 demand neural network, trained on France and its 12 regions, beat experiment 778's additive model with a Kalman filter on French national demand? | High (NESO pitch preparation) | Nothing; experiment 778 has finished | Planned |
| 780 | Does the axial-attention demand neural network, reading the last 14 days as a grid, beat K1 on French national demand? | High (NESO pitch preparation) | Experiment 779 | Planned |
| 781 | Does a small neural network that reads the 12 regional forecasts beat K1's own forecast of French national demand? | High (NESO pitch preparation) | Experiment 779 | Planned |
| 789 | Can ERA5 and 15-minute CAMS irradiance, downloaded for France from 2015, supply the 8 weather variables that the K1 demand network reads, on experiment 778's population-weighted areas? | High (pre-training for experiments 779 to 781) | Nothing | Planned |

## Planned experiments

<!-- planned-table -->
