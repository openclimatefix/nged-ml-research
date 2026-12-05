---
id: "00772"
slug: gsp-network-inputs-step-holding-audit
title: >-
  Does any weather-derived input of the grid supply point network (the ECMWF ensemble summaries, the
  ERA5 and CAMS pre-training rows, the expected-weather table at lag times, or the thermal-lag and
  solar-gain columns) hold a value flat across a 3-hour or 6-hour weather window?
theme: weather-products-and-blending
also_relevant_to:
  - retraining-and-training-history
status: planned
date: 2026-12-05
kind: other
size: >-
  Simple, a read-only audit of stored input files with no model and no fit. (1) Stored: only
  `report.txt` and `results.json` under data/ml-experiments/00772-gsp-network-inputs-step-holding-audit/.
  (2) One design: exact equality of neighbouring half-hours. (3) Callers: this folder's script
  only. (4) Serving path and degradation rule: not touched. CPU only, one core, under 1 hour.
  Reviews: one Opus review of the exact-equality code, and one prose review.
hypothesis: >-
  The inputs that arm R of experiment 760 reads are already smooth in time, so a refit of arm R on
  "smooth ENS summaries" would change nothing but the random seed.
prediction: >-
  Written before the audit runs. In every weather-derived column that is not constant within a day
  by design, fewer than 10% of the neighbouring half-hour pairs that are not both zero hold exactly
  equal values, in all four inputs. The ENS shortwave column shows about 65% of all pairs equal
  because of night-time zeros, and under 10% of daytime pairs.
decision_rule: >-
  Per column, the share of neighbouring half-hour pairs, with at least one value not zero, whose
  float32 values are exactly equal. A column counts as smooth below 10% and as step-held at 50% or
  more (a 3-hour hold gives 83%, a 6-hour hold gives 92%). Between 10% and 50% the column is
  reported as unresolved. Columns that are constant within a day by design (`t_min_day`,
  `t_max_day`, `t_cold_snap_days`, `cams_prev_day_mean`, `cams_prev_day_csi`) are listed and do not
  count. A positive control (the same columns, held flat over each 3-hour window) must read 70% or
  more, and a negative control (a linear ramp) must read 0%, or the audit stops. All four inputs
  smooth: the brief "smooth-ENS control of arm R" is closed as premise refuted. Any input step-held:
  stop and report the column names and size to the manager.
benchmark: >-
  None; the audit compares each input with its two controls.
row_set_id: not-applicable
metric: >-
  Share of neighbouring half-hour pairs with exactly equal values, and share of complete 3-hour and
  6-hour windows whose values are all equal.
production_status: not-for-production
adopted_in: none
---

**Planned, not yet run.** The audit reads the stored inputs of experiment 760's arm R for series 27
and 28 and tests each weather-derived column for values held flat across the weather model's 3-hour
and 6-hour windows.
