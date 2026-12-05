---
id: "00758"
slug: gsp-level-steps-across-connected-substations-part-1
title: >-
  When one of the two grid supply points (GSPs) shows a large persistent step in its power, do the
  other GSP, the bulk supply points (BSPs) below it, and the Primary substations below those BSPs
  show the matching step?
theme: lsc-detectors
also_relevant_to:
  - hierarchy-and-pooling
status: planned
date: 2026-12-05
kind: other
size: >-
  Medium, a descriptive data look. (1) Stored: small private tables and the source tables of the
  figures under data/ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/
  only (well under 1 GB). (2) More than one detector would defensibly find the steps, so the
  detector, its thresholds, and its sensitivity grid are fixed below before any step is listed. (3)
  Callers: this folder's scripts only, which read `studies.sources`, `studies.power`, and
  `studies.anonymise`; nothing imports them. (4) Serving path and degradation rule: not touched.
  (5) Contracts and data: read only. CPU only, no model fit, no GPU. Reviews: Opus plan review,
  Sonnet code review, Opus results review, Sonnet write-up review, Sonnet prose review.
hypothesis: >-
  A large persistent step in a GSP's power is, in most cases, a movement of load between two
  circuits (a switching event), and so it shows in the data as the same step, in the same direction
  and of similar size in MW, at the BSP below the GSP, and as one or more opposite-signed pairs of
  steps at the Primaries below that BSP. A step that is mirrored at the other GSP (same time, similar
  size, opposite sign) is a transfer of load between the two GSPs' areas.
prediction: >-
  Written before any step is listed. (P1) At least 60% of the large steps at either GSP are matched
  by a step in the same direction at one BSP below it, with that BSP's step at least 50% of the
  GSP's step in MW. (P2) The connected Primaries together account for less of the GSP's step than
  the BSP does, because 7 of the 16 Primaries are metered in MVA (never negative), and several of
  the Primaries have no readings for the whole of the period. (P3) Fewer than 25% of the large
  GSP steps have a mirror at the other GSP. (P4) On random dates, a step of the same size appears at
  a connected BSP in fewer than 5% of dates, so a matched step is not a coincidence. (P5) At the
  steps that are matched at a BSP, a donor Primary falls and a receiver rises by a similar MW at
  least as often as not. The prediction can fail at each point.
decision_rule: >-
  No verdict on a hypothesis is decisive for a descriptive look. The page reports each of P1 to P5
  as held or not held, with the count and a Wilson 95% interval where a share is quoted. The verdict
  is `supported` if P1, P4, and P5 hold, `partly supported` if P1 and P4 hold but P5 does not, and
  `refuted` if P1 fails; `inconclusive` if fewer than 6 large GSP steps are found altogether. No
  threshold on gain applies, because no change is proposed for production.
benchmark: >-
  The null of random dates: for each GSP and each connected substation, the share of random dates
  (500 per GSP, at least 14 days from any detected GSP step) on which the substation shows a step
  of at least the matched size in the same direction.
row_set_id: >-
  Not applicable: no forecast is scored. The rows are all half-hours of 2019-09 to 2026-12-05 that
  survive the cleaning rules below.
metric: >-
  Step size in MW (median of the 7 days after the step day minus the median of the 7 days before),
  and in points of capacity (percent of the series' effective capacity). Share of a GSP step
  accounted for by a group of connected substations, in per cent.
production_status: not-for-production
adopted_in: none
---

**We ask whether looking at several substations together explains the large persistent steps at
the two grid supply points (GSPs) that we forecast.** The two GSPs are series 27 (Walpole 132kV) and
series 28 (Bicker Fen 132kV). The page lists every large step at each GSP, and checks the other
GSP, the two bulk supply points (BSPs) below the GSPs, and the 16 Primary substations below the
BSPs. It then asks which kind of event each step is: a switching event (load moved between two
circuits), a genuine change in demand or embedded generation, a data or sign artefact, or an
outage. It is a descriptive look at stored data: no forecast is made and no model is fitted. All
findings use hindsight, because every step is detected with readings from both before and after it.

## Method

### Series and hierarchy

- The hierarchy is NGED's `Substations.csv` (received 2026-10-15), joined to the `TimeSeriesMetadata`
  table by substation number: Walpole (27) has the BSP Boston (series 1), and Bicker Fen (28) has
  the BSP Skegness (series 2). Each Primary belongs to the BSP that the file names. The two
  transformers of Wrangle (series 12 and 13) are summed into one Primary, because they carry one
  substation number.
- The readings are the cleaned half-hourly power in `data/NGED/cleaned_power_time_series.delta`,
  with every half-hour that carries a `drop_reason` removed. Series 28 is read as stored, because
  the stored table carries the sign repair of 2026-11-25 08:30 (experiment 739).
- Primaries metered in MVA (series 3, 9, 11, 14, 15, 24, 25, and 26; series 5 and 6 are wind
  generators metered in MVA) are apparent power, never negative, so the sign of a step is reliable
  only when the level is far from zero; they are marked in every table.
- Metered generators below a BSP are used only as one summed row per BSP in the accounting
  tables, and never plotted or named, because NGED asked that generator output leaves the project
  only in aggregate. Substations and GSPs are named.

### Detector

- **Level.** Per series and calendar day (UTC), the mean of the day's valid half-hours, kept only if
  the day has at least 40 of its 48 half-hours. A second level, the mean of 00:00 to 05:00 UTC
  half-hours (at least 8 of 10 valid), is the night level, which excludes embedded solar.
- **Step statistic.** For day `d`, `S(d)` is the median of the levels of days `d` to `d+6` minus the
  median of the levels of days `d-7` to `d-1`, needing at least 5 valid days in each window.
- **Detection at the GSPs.** A step is a local maximum of `|S(d)|` within 7 days either side where
  `|S(d)|` is at least 3 times the series' robust spread (1.4826 times the median absolute
  deviation of `S`) and at least 2% of the series' effective capacity (7.7 MW at series 27, 3.4 MW at
  series 28). The step's size is `S(d)` at the local maximum. A step is "large" when `|S|` is at
  least 4% of capacity (15.4 MW and 6.8 MW). The sensitivity grid reruns the detection at 2 and 4
  times the spread, 1% and 4% of capacity, and 3-day and 14-day windows.
- **Reuse.** The brief names the detectors of experiments 730 to 739. They detect steps in the sign
  of a series or in residuals of a forecast; none fits a low-pass level without a forecast. This
  experiment writes its own detector, in the style of the label-free scan that the plan of
  experiment 435 describes.

### Co-movement

- **Other GSP.** `S` of the other GSP at each date within 1 day of the step; a mirror has the
  opposite sign, at least 50% and at most 150% of the size, and starts within 1 day. The same-sign
  and any-sign matches are reported too.
- **BSPs and Primaries.** At each connected substation, `S` at the GSP's step day, and the peak
  `|S|` of the same sign within 3 days either side; a substation "steps" when that peak is at least
  its own detection threshold (3 times its robust spread and 2% of its capacity). The tables report
  the median-change `S` in MW at every connected substation, for the day and night levels.
- **Accounting.** The unexplained remainder is the GSP's step minus the BSPs' steps summed, the
  BSPs' step minus the connected Primaries' steps summed, and the Primaries' steps minus the
  metered generators' summed step. Every term is signed, with positive meaning more import.
- **Null.** The same statistics at 500 random dates per GSP, at least 14 days from any detected
  step of either GSP, drawn with a fixed seed, with the share that a connected BSP or Primary
  steps by at least the matched size in the same direction, and the share of dates on which the
  BSPs account for at least the fraction of a GSP step that the real steps are accounted for.

### Classification of each large GSP step

The cues are fixed before the run:

- **Switching event:** at a connected Primary, an opposite-signed step within 50% of the size and
  within 1 day (a donor and a receiver), or a mirror at the other GSP; the daytime and night-time
  steps are within 30% of each other in MW (a constant-MW shift), and the step is stable for the 28
  days after it.
- **Genuine change:** one connected Primary or generator steps by most of the GSP step with no
  partner, and the step lasts at least 28 days with no reversal.
- **Data artefact:** the step coincides with an exact-zero run, a flagged period, or a sign
  reversal, the other GSP or BSPs do not step, or the step reverses within 3 days.
- **Outage:** the step reverses within 30 days and a connected series shows a gap or a zero run at
  the same time.
- A step that fits none is "unexplained". The cues are applied by the code, with the table of
  cue values published beside each step.

### Figures

- A table of every large step at each GSP, with date, size in MW and in points of capacity, and the
  class.
- For each large step, a small-multiples chart of the GSP, its BSP, and its 6 largest Primaries over
  the 28 days around the step, in MW, with the step day marked and a common y-range per row.
- A histogram of the null: the share of random dates on which a connected substation shows a step
  of the matched size, beside the real match rate.
- Anonymisation: no metered generator's time series or name appears anywhere.

### Compute and practices

- CPU only, at most 8 cores (24 to 31), under `systemd-run --user --scope -p MemoryMax=16G -p
  MemorySwapMax=0 -p OOMPolicy=continue`, one BLAS thread. Expected peak memory is under 2 GB: 33
  series of 126,000 half-hours each.
- The practices that do not apply, and why: no refit, no weather, no forecast origin, no tail
  coverage, no training loss, no seeds beyond the null's. The findings use hindsight, so the
  origin-time rule does not apply.

## Files

Written when the experiment finishes.
