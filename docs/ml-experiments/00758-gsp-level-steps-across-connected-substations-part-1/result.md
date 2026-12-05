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
  Medium, a descriptive data look, revised after the Opus plan review, before any step was
  listed. (1) Stored: small private tables and the source tables of the
  figures under data/ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/
  only (well under 1 GB). (2) More than one detector would defensibly find the steps, so the
  detector, its thresholds, and its sensitivity grid are fixed below before any step is listed. (3)
  Callers: this folder's scripts only, which read `studies.sources`, `studies.power`, and
  `studies.anonymise`; nothing imports them. (4) Serving path and degradation rule: not touched.
  (5) Contracts and data: read only. CPU only, no model fit, no GPU. Reviews: Opus plan review,
  Sonnet code review, Opus results review, Sonnet write-up review, Sonnet prose review.
hypothesis: >-
  A large persistent step in a GSP's power is, in most cases, a movement of load between circuits
  (a switching event) and is visible below the GSP: the one metered BSP below the GSP steps in the
  same direction at the same time, and one or more Primaries below that BSP step with it. A step
  that is mirrored at the other GSP (same time, similar size, opposite sign) is a transfer of load
  between the two GSPs' areas.
prediction: >-
  Written before any step is listed, and revised after the plan review. (P1) At least 60% of the
  large GSP steps have a same-sign step at the BSP below that GSP, within 3 days and above the BSP's
  own threshold, where the BSP has data (a timing test; the BSP's share of the GSP's megawatts is
  reported but is not a pass mark, because each GSP has one metered BSP and most of the GSP's flow
  is unmetered). (P2) At the BSP steps found from the bottom up (tier B), the Primaries below the
  BSP that step in the same direction carry a median of at least 50% of the BSP's step, counting the
  MW-metered Primaries only. (P3) Fewer than 25% of the large GSP steps have a mirror at the other
  GSP, and that rate is above the circular-shift null's rate by at least a factor of 2. (P4) In the
  circular-shift null, the share of the real GSP step dates at which the BSP shows a same-sign step
  is under 20%, so a matched step is not a coincidence. (P5) Among the steps that Switching Logs.xlsx
  labels as confirmed switching, the donor and receiver Primaries step in opposite directions by a
  similar number of MW at least as often as not. The prediction can fail at each point.
decision_rule: >-
  A descriptive look has no gain threshold, because no change is proposed for production. The page
  reports each of P1 to P5 as held or not held, with the count of steps (not an interval that
  assumes independent dates). The verdict is `supported` if P1 and P4 hold and P5 holds or has no
  labelled steps to test, `partly supported` if P1 holds but P4 does not, `refuted` if P1 fails, and
  `inconclusive` if fewer than 6 large GSP steps are found altogether (the verdict then rests on
  tier B).
benchmark: >-
  The circular-shift null: each connected substation's level series is shifted by a random whole
  number of days of at least 30 (wrapping around), 1,000 times, and the same detection and matching
  rule is applied at the real step dates and signs.
row_set_id: >-
  Not applicable: no forecast is scored. The rows are all half-hours that survive the cleaning
  rules below.
metric: >-
  Step size in MW (median of the days after the step day minus the median of the days before), and
  in points of capacity (percent of the series' effective capacity). Share of a step accounted for
  by a group of connected substations, in per cent.
production_status: not-for-production
adopted_in: none
---

**We ask whether looking at several substations together explains the large persistent steps at
the two grid supply points (GSPs) that we forecast.** The two GSPs are series 27 (Walpole 132kV) and
series 28 (Bicker Fen 132kV). The page lists every large step at each GSP, and checks the other GSP,
the one metered bulk supply point (BSP) below each GSP, and the 15 Primary substations (16 series)
below the BSPs. It then asks which kind of event each step is: a switching event (load moved between
two circuits), a genuine change in demand or embedded generation, a data or sign artefact, or an
outage. It is a descriptive look at stored data: no forecast is made and no model is fitted. All
findings use hindsight, because every step is detected with readings from both before and after it.

## Method

### Series and hierarchy

- The hierarchy is NGED's `Substations.csv` (received 2026-10-15), joined to the `TimeSeriesMetadata`
  table (`metadata.parquet`) by substation number, never by name or through `Monitor Direction.csv`.
  Boston (series 1) is the one metered BSP below Walpole (27), and Skegness (series 2) is the one
  metered BSP below Bicker Fen (28). Primaries are 3, 12 with 13, 14, 15, 16, 17, 18, and 26 below
  Boston; and 7, 8, 9, 10, 11, 24, and 25 below Skegness. Generators and Primaries are siblings
  below the BSP.
- The readings are the cleaned half-hourly power read by `studies.power.scan_power`, which drops
  every half-hour with a `drop_reason`. The dropped half-hours are read separately from the Delta
  table, only to find exact-zero runs and noise periods for the artefact cue. Series 28 is read as
  stored, because the stored table carries the sign repair of production PR 1731 (stamp 2026-11-25
  08:30 UTC; see experiment 740). Any series 28 step within 7 days of that stamp is an artefact
  candidate.
- Eight Primaries are metered in MVA (series 3, 9, 11, 14, 15, 24, 25, and 26), which is apparent
  power, never negative. They are shown in MVA, kept out of the MW sums, and excluded from sign
  tests when their level is within 3 MVA of zero.
- Wrangle's two transformers (series 12 and 13) are summed after a check: the stored mean of series
  12 is negative and that of series 13 positive, so the check compares the sign of each with the
  Boston BSP's change on days when either changes sharply, and the page states the outcome.
- Generators below a BSP (series 19 to 23, 29, 30, 31, 33 and the wind farms 4 to 6, mapped through
  the hierarchy file; series 32 has one reading) are used only as one summed row per BSP. A customer
  meter is positive when the customer sends power to NGED's network, so its contribution to the
  BSP's import is minus its value. They are never named, plotted, or shown as a single dated step.
- The data-validation checklist is run on every series used (gaps, duplicates, flat runs, spurious
  zeros, plausible range) and the page quotes the findings that bear on a step.

### Calibration of the detector (done before any step was listed)

The first draft's 7-day windows on the raw GSP levels were rejected, because both GSPs export
wind for about a third of the days (series 27 ranges from -236 to +387 MW), so a windy week
sets the 7-day step statistic, not a change of circuit. The calibration printed only the
robust spread of the step statistic `S` and the share of days above 3 times that spread:

| Series | Window | Spread (MW) | 3 times spread (MW) | Days over 3 times |
|---|---|---|---|---|
| 27 Walpole | 7 / 14 / 28 days | 58.3 / 58.3 / 50.9 | 175 / 175 / 153 | 7.6% / 6.1% / 5.9% |
| 28 Bicker Fen | 7 / 14 / 28 days | 31.2 / 30.1 / 25.0 | 94 / 90 / 75 | 4.1% / 1.8% / 1.8% |
| 1 Boston | 7 / 14 / 28 days | 4.6 / 4.4 / 4.7 | 13.9 / 13.3 / 14.1 | 1.5% / 3.1% / 1.7% |
| 2 Skegness | 7 / 14 / 28 days | 3.4 / 3.4 / 4.2 | 10.1 / 10.3 / 12.7 | 1.0% / 1.1% / 0.5% |

Wind noise at the GSPs is far larger than the flow of the BSP below each GSP (about -18 to 48 MW at
Boston, -2 to 55 MW at Skegness), so a GSP step smaller than about 75 MW at Bicker Fen and 150 MW
at Walpole cannot be seen against the weather, and a step that the BSP carries cannot be seen at
the GSP. The page says so. The design therefore has two tiers.

### Detector

- **Level.** Per series and calendar day (UTC), the mean of the day's valid half-hours, kept only if
  the day has at least 40 of its 48 half-hours. The night level is the mean of the half-hours that
  start 00:00 to 04:30 UTC (at least 8 of 10), and the daytime level is the mean of those that
  start 10:00 to 14:30 UTC (at least 8 of 10).
- **Step statistic `S(d)`.** The median of the levels of days `d` to `d+w-1` minus the median of
  the levels of days `d-w` to `d-1`, needing at least `5w/7` valid days in each window.
- **Persistence rule.** A step is also required to persist: the median of the levels of days `d+w`
  to `d+2w-1` must differ from the median before the step by at least half of `S(d)` in the same
  direction (so a windy week that reverses in the next 4 weeks is not a step). The default is `w` =
  28 days at the GSPs and `w` = 7 days at the BSPs and Primaries, where weather noise is small.
- **Threshold.** The larger of 3 times the series' robust spread of `S` (1.4826 times the median
  absolute deviation) and 2% of the series' effective capacity. A step is "large" when `|S|` is at
  least 4% of effective capacity. Candidates are local maxima of `|S|` within 14 days either side,
  and steps within 14 days of each other are merged to the larger.
- **Tier A (GSP-led).** Detect at each GSP with `w` = 28 and list every step. Then look at the
  BSP, the Primaries, and the other GSP.
- **Tier B (substation-led).** Because tier A may find few steps, detect also at the BSPs and
  Primaries with `w` = 7, then ask whether the GSP's `S` on that date is large against its own
  spread (as a z-score, since the GSP cannot show a step this small), whether the other BSP
  mirrors it, and whether the Primaries below the BSP carry it.
- **Sensitivity.** One factor at a time, from the default: spread multiple 2 and 4, capacity
  fraction 1% and 4%, `w` 14 and 56 at the GSPs. The verdict uses the default only.

### Co-movement, accounting, and the null

- **Match rule (used for the real dates and the null alike).** A substation "steps" at a date when
  the largest same-sign `S` within 3 days either side is at least its own threshold. The other GSP
  mirrors when its largest opposite-sign `S` in the window is at least its own threshold and between
  50% and 150% of the step. Where a substation has no data within the windows, the table says
  "no data" and the step is left out of that comparison's denominator.
- **Accounting.** In MW, import positive: the GSP's `S`, the BSP's `S`, the sum of the MW Primaries'
  `S`, minus the generators' summed `S`, and the remainders, per level (day, night, daytime). The
  MVA Primaries' `S` is shown separately in MVA. For Q3 the page gives the number of Primaries
  that step at least 10% of the BSP's step, and the share of the BSP's step that the largest 1, 2,
  and 3 Primaries carry.
- **Null.** Circular shift, 1,000 draws: each connected substation's level series (and the other
  GSP's) is shifted by a random whole number of days of at least 30, wrapping around, so its
  weather and its structure are kept and only its alignment with the step is destroyed. The match
  rule is applied at the real dates and signs. The page reports the real number of matched steps
  beside the null distribution (mean and 2.5% to 97.5% range of the number of matches), per BSP,
  per group of Primaries, and for the mirror.

### Classification of each large GSP step

The cues are applied in this order, and the first that fires gives the class:

1. **Artefact:** the step is within 7 days of the series 28 repair stamp, or within 3 days of an
   exact-zero run or a flagged `drop_reason` period at the GSP or BSP, or the BSP and the other GSP
   both show no data around it.
2. **Outage:** the step reverses (the median of days `d+w` to `d+2w-1` returns to within 30% of the
   level before) and a connected series shows a zero run or gap at the same time.
3. **Switching event:** the other GSP mirrors it, or a connected pair of Primaries (an
   interconnected pair that the file `Primary Substation Interconnections.csv` lists, or any pair
   below the same GSP for the pair test only) steps in opposite directions by similar MW within
   1 day, or `Switching Logs.xlsx` lists a confirmed operation between connected Primaries within 3
   days; and the daytime and night steps are within 30% of each other in MW (a constant-MW shift).
4. **Genuine change:** one connected substation steps by at least half of the BSP's step without a
   partner, and the step lasts at least 28 days.
5. **Unexplained:** none of these.

`Switching Logs.xlsx` is already in NGED's hierarchy folder and is not a new data source. Its rows
with state "Confirmed" are the labels against which each cue is scored (a cross-tab of cue against
log label). The Operator column is never read or published.

### Figures

- A table of every large step at each GSP with its date, size in MW and in points of capacity,
  whether it falls before or after 2026-07-01, and its class.
- For each large step (up to 12 per GSP, the largest first), a small-multiples chart of the GSP, its
  BSP, and its 6 largest Primaries over the 28 days around the step, in MW (MVA Primaries marked),
  with the step day marked and one y-range per row.
- The null histogram of the number of matched steps beside the real number.
- Anonymisation: no metered generator's time series, name, identifier, or dated single-step MW
  appears. Only the per-BSP generator sum appears, in tables.

### Compute

- CPU only, cores 24 to 29 (6 cores), under `systemd-run --user --scope -p MemoryMax=16G -p
  MemorySwapMax=0 -p OOMPolicy=continue`, one BLAS thread. Expected peak memory is under 2 GB.
- Not applicable, and why: no refit, no weather, no forecast origin, no tails, no training loss.

## Files

Written when the experiment finishes.
