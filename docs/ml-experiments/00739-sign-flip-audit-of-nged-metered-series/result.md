---
id: "00739"
slug: sign-flip-audit-of-nged-metered-series
title: >-
  Does any NGED metered series other than Bicker Fen 132kV (series 28) carry the wrong sign for
  part or all of its stored history?
theme: hierarchy-and-pooling
also_relevant_to:
  - generator-forecasting
  - metered-solar-farms
status: planned
date: 2026-12-03
kind: other
size: >-
  Medium. (1) Stored: private summary tables and the anonymised figures' source tables under
  data/ml-experiments/00739-sign-flip-audit-of-nged-metered-series/ only; no model is fitted and no
  forecast is made. (2) Designs: more than one design would test the question (reference
  correlations, a step detector, or a fitted hierarchy closure), so the tests are fixed below.
  (3) Callers: this folder's scripts only, which read `studies.sources` and `studies.solar`; nothing
  imports them. (4) Serving path and degradation rule: not touched. (5) Contracts and data: read
  only; nothing under data/NGED/ is written. CPU only, under 1 CPU-hour, no GPU. Reviews: plan,
  code, write-up against the printed report, and prose.
hypothesis: >-
  No NGED series metered in MW, other than series 28 (Bicker Fen 132kV, a grid supply point), has a
  sign that disagrees with the contract's sign convention over any part of its stored history. The
  convention is: at a substation (bulk supply point, grid supply point, or Primary) a positive value
  is power flowing towards end-users; at a customer meter a positive value is the customer sending
  power to NGED's distribution network. Series 28 is the known-answer test: its stored values change
  from -91.5 MW, stamped 2026-11-25 08:00 UTC, to +89.4 MW, stamped 08:30, because NGED's history
  before that instant has the wrong sign.
prediction: >-
  Written before any test is run. (P1) The step detector flags series 28 at 2026-11-25 and places
  the instant at the half-hour stamped 08:30, and the reference tests for series 28 have the wrong
  sign in at least 80% of its testable months before that instant. (P2) No other MW series is
  judged flipped, for part or all of its history. Series 12 (Wrangle T1, a Primary transformer whose
  stored mean is negative) is the likeliest exception and is expected to pass, its negative mean
  coming from embedded generation rather than from a reversed meter. (P3) On copies of each series
  with a flip injected at eight instants, the step detector finds at least six of the eight at every
  substation and every solar farm, and fewer at the battery, the biofuel generator, and the
  "other generation" site, whose daily profile is weak. (P4) The step detector flags fewer than 10
  days in the real data of all the series together, apart from series 28, and each flag is
  explained by an event other than a sign change. (P5) No MVA series shows a level shift of more
  than a factor of 1.5 that lasts more than 28 days. Chance that P2 holds: about 70%.
decision_rule: >-
  Fixed before any test. A series is judged "flipped from instant t" when both hold: the step
  detector flags a day within one day of t, and at least one reference test with a usable record
  (below) takes the expected sign on one side of t and the wrong sign on the other, in at least two
  of the three months on each side. A series is judged "flipped over its whole history" when, in at
  least 75% of its testable months, the majority of its reference tests take the wrong sign. A series
  with neither is judged "consistent"; a series whose reference tests take the expected sign in fewer
  than 60% of testable months is "untestable by reference", and only the step detector speaks for
  it. Verdict mapping: if series 28 fails P1, the experiment is `failed` (the machinery does not see
  a known flip). Otherwise `supported` if no other series is judged flipped, `refuted` if any is.
  No series is changed on the strength of this experiment: every flagged instant goes to the
  maintainer with its readings either side and a proposed fix, and NGED is asked to confirm only
  after the data have given an answer.
benchmark: >-
  The known flip of series 28 at 2026-11-25 08:30 UTC (positive control), and the same machinery
  run on copies of every MW series with flips injected at known instants (power check).
row_set_id: >-
  None: every stored half-hour of every series in data/NGED/power_time_series.delta (the raw table,
  so the half-hours that the cleaned table drops at the start of a series are still searched), up
  to the last stored stamp of 2026-12-03.
metric: >-
  Per series and calendar month, the sign of each reference statistic against its expected sign;
  per series and day, the negation ratio of the step detector; per series, the share of injected
  flips the step detector finds.
---

**Status: planned.** This page is the plan; the write-up replaces it when the tests have run.

## Question

Series 28 (Bicker Fen 132kV, a grid supply point metered in MW) had the wrong sign in NGED's data
until the half-hour stamped 2026-11-25 08:30 UTC, and NGED will not republish the history. This
experiment asks whether any other series metered in MW has a reversed sign for part or all of its
history, and whether any series metered in MVA shows a level shift that suggests a changed meter or
changed wiring. An MVA meter reports the size of the flow and not its direction, so its sign cannot
be tested.

The answer matters because the production pipeline, and every experiment in this repository, trains
on the stored history. A reversed stretch of history teaches a forecast the mirror image of the
demand it should learn.

## Series and groups

The metadata table holds 33 series; 32 have more than one reading. Series 32 has one stored reading
and is left out of every test.

- **Substations in MW (12 series):** bulk supply points 1 (Boston) and 2 (Skegness), grid supply
  points 27 (Walpole) and 28 (Bicker Fen), and Primaries 7, 8, 10, 12, 13, 16, 17, and 18. Series 12
  and 13 are the two transformers of one Primary (Wrangle T1 and T2).
- **Customer meters in MW (10 series):** one wind farm, six solar farms, one biofuel generator, one
  battery, and one "other generation" site. These are NGED's metered generators, so the write-up
  shows them, and the two MVA wind farms below, only under anonymised labels (G1 to G12, one fixed
  permutation over the 12 customer meters with data), with power normalised by each site's own 99th
  percentile, and with time counted from each site's first reading rather than on calendar dates.
- **Series in MVA (10 series):** Primaries 3, 9, 11, 14, 15, 24, 25, and 26, and two wind farms.

## Tests

**Reference tests** fix the expected sign from data other than the series itself. Each is computed
per calendar month and compared with its expected sign. A test is used for a month only where both
the series and its reference have at least 10 days of readings in that month.

- **D, demand reference (substations, November to February):** the Pearson correlation of the
  series' half-hourly values with the sum of the MVA Primaries under the same bulk supply point
  (3, 14, 15, and 26 under Boston; 9, 11, 24, and 25 under Skegness). The MVA sum cannot change sign,
  and in winter reverse flow is rare, so the expected sign is positive. For a grid supply point the
  MVA Primaries under its one bulk supply point are used.
- **H, hierarchy (substations, every month):** the correlation with the parent or child substation:
  each Primary with its bulk supply point, each bulk supply point with its grid supply point, and
  series 12 with series 13. Expected positive. H cannot tell a flip of both members of a pair from no
  flip, so H alone never fixes a sign.
- **S, sunshine (substations, April to September, daylight rows):** the correlation of the
  half-hourly anomaly (the value minus the month's mean for that half-hour of the day) with the
  anomaly of the summed, normalised output of the six metered solar farms. Sunnier days lower the
  net demand at a substation, so the expected sign is negative.
- **W, wind reference (the MW wind farm, every month):** the correlation with the sum of the two MVA
  wind farms, which cannot change sign. Expected positive.
- **P1, daylight (solar farms, every month):** the mean over rows with the sun more than 10 degrees
  above the horizon minus the mean over rows with the sun more than 5 degrees below it, at the trial
  area's centre. Expected positive.
- **P2, other farms (solar farms, every month):** the correlation with the summed, normalised output
  of the other five solar farms. Expected positive.
- **G, export (biofuel and "other generation", every month):** the median of the readings that are
  not zero. A generator mostly exports, so the expected sign is positive. G is weak, because a site
  that mostly imports for its own load would fail it with a correct sign.
- **B1 and B2 (battery, every month):** B1 is the monthly mean, expected negative because a battery
  loses energy on each cycle and so imports more than it exports; B2 is the mean over 16:00 to
  19:00 UTC minus the mean over the rest of the day, expected positive because a battery that
  trades usually discharges into the evening peak. Both are weak.

**The step detector** looks for a single instant at which the series becomes its own mirror image.
For each day boundary d, it takes the mean profile by half-hour of the day over the 7 days before d
(Pb) and the 7 days from d (Pa), and computes the negation ratio |Pa − Pb| / |Pa + Pb|, where |·| is
the root-mean-square over the 48 half-hours. The ratio is near 0 when the two weeks look alike and
large when the second week is the negative of the first. A day is flagged when the ratio is at
least 2 and the root-mean-square of Pb and of Pa are each at least 10% of the series' 99th
percentile of absolute value (so a near-flat week cannot flag). Within a flagged day and the day
either side, the instant is placed at the half-hour with the largest jump |x(t) − x(t−1)| among
steps where the reading changes sign and keeps its size to within 25%. The output for each instant
is the stamp, the readings either side, and the proposed fix (negate the series before the
instant).

**The power check** injects a flip into a copy of each MW series at eight instants, spread evenly
over its history at least 30 days from either end, by negating every reading before the instant,
one instant at a time, and records whether the step detector flags a day within one day of each.
The injection uses series 28 after negating it before 2026-11-25 08:30, so its own flip does not
count. The share of reference tests with the expected sign on the real data is that test's power,
because negating the series reverses every reference statistic exactly.

**The MVA level-shift check** divides each MVA series by the sum of the other MVA Primaries (for a
Primary) or by the MW wind farm's absolute output (for a wind farm), takes the 28-day median of
that ratio before and after each day, and flags a day where the two medians differ by more than a
factor of 1.5. It also counts negative readings, which an MVA meter should never report.

**The start and the end of each history** are shown directly: the first 14 days of every series, and
2026-11-18 to the last stored stamp for every series, beside the step detector's output for those
days.

## Planned figures

- The series 28 positive control: the readings around 2026-11-25 08:30, and the monthly reference
  statistics D and H for series 28 over its whole history.
- A grid of series by month, coloured by whether the reference tests take the expected sign, for
  the substations (on calendar months) and for the generators (on months since the first reading).
- The step detector's negation ratio over time for every MW series, with the flag threshold.
- The first 14 days of every series, and the last two weeks of every series, generators anonymised
  and normalised.
- The MVA ratio-to-reference over time, with any flagged level shift marked.
- The share of injected flips found, per series.

## Standing practices

The forecast-specific practices (monthly refits, cleaned data for training, the D15 and D18 cut,
saved models, forecast example plots, loss curves, weather look-ahead, and load-shift scenarios) do
not apply, because the experiment fits no model and makes no forecast. The experiment reads the raw
power table rather than the cleaned one so that the half-hours the cleaned table drops at the start
of a series are still searched; the write-up says how many of the flagged half-hours the cleaned
table drops. Anonymisation is checked before the pull request leaves draft.
