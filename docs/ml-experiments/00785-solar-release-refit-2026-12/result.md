---
id: "00785"
slug: solar-release-refit-2026-12
title: >-
  Can the solar neural network of experiment 745's arm PM30 be refitted at 2026-12-01 with 20 seeds,
  and does the same code reproduce arm PM30's own daylight CRPS at the 2026-05-01 refit within seed
  noise?
theme: production-reference-and-best-guess
also_relevant_to:
  - generator-forecasting
status: planned
kind: other
size: >-
  Anything else, light tier for the reused fit script and full tier for the new input-extension
  script. (1) It stores 40 fitted solar networks (20 seeds at 2 refit times), their per-seed
  quantile tables and loss histories, a climatology table and a capacity scale per farm and refit,
  all private in the data folder. (2) The brief fixes the recipe (arm PM30), so one design is
  defensible. (3) It reuses code from experiments 666, 742, 743, and 745 and production's `ml_core`
  at the pinned commit, and adds one script that extends experiment 745's inputs by 40 runs. (4) It
  touches no serving path and no degradation rule. (5) It changes no contract. Reviews: an Opus
  verdict file on the reuse of experiment 745's unedited fit script, an Opus code review, an Opus
  review of the fixed code and the smoke test, one review of the write-up against the printed
  reports, and a prose review.
hypothesis: >-
  Experiment 745's unedited fit script, run on the current lock (torch 2.15.0, where experiment 745
  ran on 2.14.1), refits solar network PLP of arm PM30 at 2026-05-01 with 20 seeds, and its served
  daylight CRPS on the daylight half-hours of the runs from 2026-05-01 with a valid time before
  2026-07-01 lies within seed noise of the CRPS of experiment 745's stored PM30 fits at the same
  rows. If the check passes, the same script refitted at 2026-12-01 on inputs extended to the runs
  of 2026-11-01 to 2026-12-10 gives the production solar release fits.
prediction: >-
  Written after the reproduction fits finished and before the release fit started. The reproduction
  passes: the 20-seed served CRPS differs from PM30's seeds 100 to 119 by less than two standard
  deviations of the difference of two independent 20-seed means. The extension rebuilds the stored
  runs of 2026-10-17 to 2026-10-31 identically to 1e-6. The observed power of November 2026 is
  thinner than that of earlier Novembers.
decision_rule: >-
  Descriptive, with one stop rule. The reproduction passes when the absolute difference in served
  daylight CRPS between the new 20-seed fits and PM30's seeds 100 to 119 is at most two standard
  deviations of a difference of two independent 20-seed means, estimated from 500 random 20-of-30
  subsets of PM30's seeds. If it fails, the release fit does not start and the manager is told.
benchmark: >-
  Experiment 745's stored PM30 fits at the 2026-05-01 refit (seeds 100 to 129).
row_set_id: not_applicable_refit_reproduction
metric: >-
  Served daylight CRPS and the mean absolute error of the median, in points of the refit's capacity
  scale (the 99.9th percentile of cleaned power over the 730 days before the refit), on the daylight
  half-hours of the runs from 2026-05-01 with valid time before 2026-07-01.
production_status: not-for-production
adopted_in: none
---

# Solar release refit at 2026-12-01 and a reproduction refit at 2026-05-01 (planned)

This page is the plan. The write-up replaces it when the fits and checks are done.
