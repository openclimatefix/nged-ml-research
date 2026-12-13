---
id: "00798"
slug: france-era5-cams-pretraining-of-k1
title: >-
  Does pre-training the K1 demand neural network on ERA5 and 15-minute CAMS weather lower its error
  on French national demand, and is any gain due to the weather or only to extra training?
theme: hierarchy-and-pooling
also_relevant_to: [demand-inputs, weather-products-and-blending]
status: planned
date: 2026-12-13
kind: other
size: >-
  Anything else (not simple), because it adds a training step and a data source. (1) What gets
  stored: about 288 chains (model, loss history, `summary.json`, predictions) under `data/`.
  (2) More than one defensible design: yes (a narrow encoder as in the station control, a longer
  ENS step, a placebo); the plan fixes the wide-encoder design and names the narrow one as the first
  follow-up. (3) Spans code whose callers cannot be named without searching: the experiment imports
  experiment 779's modules and edits none of them. Full review tier, Opus code review.
hypothesis: >-
  Pre-training K1 on 2015-onward ERA5 and CAMS weather lowers K1's 24-month mean absolute error on
  French national demand beyond what more epochs on the ENS rows give.
prediction: >-
  Written before any fit. P lowers K1's 24-month MAE by 30 to 60 MW, about half of the station
  control's interim 107 MW. L (K1 with the ENS-step cap raised to 120 epochs) lowers it by less
  than 17 MW. C3 (P minus the shuffled-year placebo) is at or below -17 MW.
decision_rule: >-
  Four contrasts at 98.75% from month-level resampling (the wider of the bootstrap and t
  intervals): C1 P minus K1, C2 P minus L, C3 P minus placebo, C4 L minus K1. The ordered
  six-outcome rule of the plan decides the verdict; the threshold is 17 MW (2% of K1's MAE),
  because pre-training adds a step and a data source to production.
benchmark: >-
  K1 as stored by experiment 779 (08:00 UTC origin, 24 folds, 3 seeds).
row_set_id: france_national_d1_08utc_hourly_2024_07_to_2026_06
metric: >-
  MAE of the median forecast in MW against ENTSO-E's actual load for France, hourly, with the
  CRPS over 11 quantiles and the coverage and pinball loss at the 1%, 5%, 95%, and 99% quantiles
  beside it.
production_status: not-for-production
adopted_in: none
---

Planned. The finished write-up replaces this page. The approved plan is the brief
`france_pretraining_era5_cams_brief_2026-12-13.md` in the private briefs folder.
