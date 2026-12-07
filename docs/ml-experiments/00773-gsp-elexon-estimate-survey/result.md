---
id: "00773"
slug: gsp-elexon-estimate-survey
title: >-
  How much of Elexon's grid supply point data is estimated, and when?
theme: lsc-detectors
also_relevant_to:
  - hierarchy-and-pooling
status: planned
date: 2026-12-07
kind: other
size: >-
  Simple, a descriptive survey with no model fitted. (1) Stored: one half-hourly table of estimate
  flags for all GSP ids (a few hundred MB), under data/ml-experiments/00773-gsp-elexon-estimate-survey/
  only. (2) One design: count the flags. (3) Callers: this folder's scripts only. (4) Serving path and
  degradation rule: not touched. CPU only. Reviews: one Opus code review, one Opus write-up review.
hypothesis: >-
  Elexon's estimate indicator (`T`) is rare across grid supply points (GSPs) and, where it appears,
  it comes in spells that hit many GSPs at once (a data-feed outage) rather than one GSP at a time.
prediction: >-
  Written before any count. Under 2% of GSP half-hours over the last 5 years carry `T` in the latest
  run; at least half of the spell-days with a `T` involve 10 or more GSPs the same day; the share
  is higher in the first run (II) than in the latest run.
decision_rule: >-
  Descriptive. The hypothesis is supported if all three parts of the prediction hold. Each part is
  reported with its number whatever the outcome.
benchmark: >-
  Not applicable.
row_set_id: >-
  Not applicable: no forecast is scored.
metric: >-
  Share of GSP half-hours whose estimate indicator is `T`, by year and GSP, for the first run and
  the latest run.
production_status: not-for-production
adopted_in: none
---

Planned. Rule for "best available run": the latest run per half-hour (run type DF, then RF, R3, R2,
R1, SF, II; then the highest CDCA run number). The first run is II. Window: the 5 years ending at
the newest settlement date in the files.
