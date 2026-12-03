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
  Written before any test is run, and revised after the plan review, still before any test. (P1)
  The step detector flags series 28 at 2026-11-25 and places the instant at the half-hour stamped
  08:30, the voting reference tests over the 7 days either side change sign there, and series 28's
  voting monthly tests take the wrong sign in at least 80% of its testable months before that
  instant. (P2) No other MW series is judged flipped, for part or all of its history. Series 12
  (Wrangle T1, a Primary transformer whose stored mean is negative) is the likeliest exception and
  is expected to pass, its negative mean coming from embedded generation rather than from a reversed
  meter. (P3) On copies of each series with a flip injected at eight instants, the whole rule (step
  detector and the confirmation by reference tests) finds at least six of the eight at each of the
  12 MW substations and the 6 solar farms, and fewer at the other 4 MW customer meters, whose daily
  profile is weak. (P4) The step detector flags fewer than 10 events in the real data of all the
  series together, apart from series 28, and none is confirmed. (P5) No MVA series shows a
  persistent level shift. Chance that P2 holds: about 70%.
decision_rule: >-
  Fixed before any test. A reference test votes only when its statistic is clear of zero: a
  correlation when its size is at least 0.2, any other statistic when its size is at least 5% of the
  series' 99th percentile of absolute value. The hierarchy tests H never vote, because a partner
  can be flipped too (series 2's partner is series 28); they are reported as a consistency check.
  A flagged event is judged by the tests that vote on both sides, computed over the 7 days before
  and the 7 days after the placed instant (or the flagged day where no instant can be placed), and
  restricted to the tests that apply in the pivot's calendar month. It is "confirmed" when at least
  one test votes on both sides and every such test changes its vote, "rejected" when at least one
  votes on both sides and none changes, and "unconfirmed" otherwise (no test votes on both sides,
  or the tests conflict). This rule was tightened after the code review, before the full run: in
  the reviewer's check on series 28, a single off-season test had confirmed a day that was not a
  flip. A series is judged "flipped from instant t" when an event at t is confirmed, and
  "flipped over its whole history" when the voting monthly tests take the wrong sign in at least 75%
  of its testable months (a month is testable when at least one test votes in it). A series with
  neither is "consistent", which means only that the tests found no reversal; a series whose voting
  tests take the expected sign in fewer than 60% of its testable months, or that has fewer than 6
  testable months, is "untestable by reference". Verdict mapping: if series 28 fails P1, the
  experiment is `failed`. Otherwise `refuted` if any other series is judged flipped, `inconclusive`
  if none is but an event is unconfirmed, and `supported` if every event apart from series 28's is
  rejected. No series is changed on the strength of this experiment: every confirmed or unconfirmed
  instant goes to the maintainer with its readings either side and a proposed fix, and NGED is
  asked to confirm only after the data have given an answer.
benchmark: >-
  The known flip of series 28 at 2026-11-25 08:30 UTC (positive control), and the same machinery
  run on copies of every MW series with flips injected at known instants (power check).
row_set_id: >-
  None: every stored half-hour of every series in data/NGED/power_time_series.delta (the raw table,
  so the half-hours that the cleaned table drops at the start of a series are still searched), up
  to each series' last stored stamp (2026-12-03 for most series; series 33 ends in January 2026).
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
- **Customer meters in MW (10 series):** NGED's metered generators, six of them solar farms. The
  write-up shows them, and the two MVA customer meters below, only under anonymised labels (G1 to
  G12, one fixed permutation over the 12 customer meters with data), with power normalised by each
  site's own 99th percentile, with time counted from each site's first reading rather than on
  calendar dates, and without saying which test applies to which label. The private tables hold
  the mapping.
- **Series in MVA (10 series):** Primaries 3, 9, 11, 14, 15, 24, 25, and 26, and two customer meters
  at wind farms.

## Tests

**Reference tests** fix the expected sign from data other than the series itself. Each is computed
per calendar month and compared with its expected sign. A test is used for a month only where both
the series and its reference have at least 10 days of readings in that month, and votes only when
its statistic is clear of zero, as the decision rule says. The same tests, with the same calendar
months, are computed over the 7-day windows either side of a flagged event and over the first week
of each series.

- **D, demand reference (substations, November to February):** the Pearson correlation of the
  series' half-hourly values with the sum of the MVA Primaries under the same bulk supply point (3,
  14, 15, and 26 under Boston; 9, 11, 24, and 25 under Skegness). The MVA sum cannot change sign,
  and in winter reverse flow is rare, so the expected sign is positive. For a grid supply point the
  MVA Primaries under its one bulk supply point are used.
- **H, hierarchy (substations, every month):** the correlation with the parent or child substation:
  each Primary with its bulk supply point, each bulk supply point with its grid supply point, and
  series 12 with series 13. Expected positive. H cannot tell a flip of both members of a pair from
  no flip, so H alone never fixes a sign.
- **S, sunshine (substations, April to September, daylight rows):** the correlation of the
  half-hourly anomaly (the value minus the month's mean for that half-hour of the day) with the
  anomaly of the mean normalised output of the metered solar farms that have a reading. Sunnier days
  lower the net demand at a substation, so the expected sign is negative.
- **W, wind reference (the MW wind farm, every month):** the correlation with the sum of the two MVA
  wind farms, which cannot change sign. Expected positive.
- **P1, daylight (solar farms, every month):** the mean over rows with the sun more than 10 degrees
  above the horizon minus the mean over rows with the sun more than 5 degrees below it, at the trial
  area's centre. Expected positive.
- **P2, other farms (solar farms, every month):** the correlation with the mean normalised output of
  the other five solar farms. Expected positive.
- **G, export (biofuel and "other generation", every month):** the median of the readings that are
  not zero. A generator mostly exports, so the expected sign is positive. G is weak, because a site
  that mostly imports for its own load would fail it with a correct sign. A first look at the data
during the plan review found that the biofuel generator's median non-zero reading is negative for
long stretches, so the biofuel generator is expected to be "untestable by reference", and the
"other generation" site, whose readings stop in January 2026 and whose metadata says its analogue
signals do not work, may be untestable too.
- **B1 and B2 (battery, every month):** B1 is the monthly mean, expected negative because a battery
  loses energy on each cycle and so imports more than it exports; B2 is the mean over 16:00 to
  19:00 UTC minus the mean over the rest of the day, expected positive because a battery that
  trades usually discharges into the evening peak. Both are weak.

**The step detector** looks for a single instant at which the series becomes its own mirror image.
For each day boundary d, it takes the mean profile by half-hour of the day over the 7 days before d
(Pb) and the 7 days from d (Pa), and computes the negation ratio |Pa − Pb| / |Pa + Pb|, where |·| is
the root-mean-square over the 48 half-hours. The ratio is near 0 when the two weeks look alike and
large when the second week is the negative of the first. A day is flagged when the ratio is at least
2 and the root-mean-square of Pb and of Pa are each at least half the series' median absolute
reading (so a near-flat week cannot flag). A ratio of 2 or more needs the two weeks to be close to
mirror images: a change of level that keeps the sign, such as 5 MW falling to 2.5 MW, gives 0.33.
Within a flagged day and the day either side, the instant is placed by the best single change of
sign: with P the mean profile by half-hour over the 7 days that end the day before the flagged day,
the instant is the half-hour t that minimises the squared misfit of the readings before t to +P and
of the readings from t to −P. (The code review found that the plan's first rule, the largest
sign-changing jump, picked natural zero crossings over injected flips.) Where the profile has fewer
than 5 days, the event keeps the flagged day as its pivot. Each event is then confirmed, rejected,
or left unconfirmed by the reference tests over the 7 days either side, as the decision rule says.
The output for each event is the stamp, the readings either side, the reference tests either side,
and the proposed fix (negate the series before the instant).

**The power check** injects a flip into a copy of each MW series at eight instants, spread evenly
over its history at least 30 days from either end, by negating every reading before the instant,
one instant at a time, at 08:30 UTC on the chosen day, and records whether the step detector flags
a day within one day of each and whether the reference tests confirm the event. The stored series
28 is first negated before 2026-11-25 08:30, so its own flip does not count. The false-alarm rate
is the number of events the detector flags on the real data, apart from series 28's.

**The MVA level-shift check** compares each MVA series with the sum of the other MVA Primaries (for
a Primary) or with the MW wind farm's absolute output (for a wind farm). It takes the ratio of the
series' 28-day sum to the reference's 28-day sum, over days with complete readings, before and after
each day, and flags a day where the two differ by more than a factor of 1.5. A flag counts as a
persistent level shift only where the ratio over the 90 days before and the 90 days from the same
day (each with at least 60 complete days) also differs, in the same direction, by more than a factor
of 1.25, which a seasonal change in embedded solar or a few weeks of switching should not produce.
A shift in the last 60 days of a series therefore cannot be called persistent. Because the 28-day
windows cannot reach the 2026-11-25 cut-over, the check also compares the ratio over the 7 days
from the cut-over with the 7 days before it. The check also counts negative readings, which an MVA
meter should never report.

**The start and the end of each history** are tested and shown. The step detector needs a week
either side, so it cannot see a flip in a series' first week. The first week of every MW series is
therefore tested by its reference tests directly, and is flagged when a test votes the wrong sign or
when the mean absolute reading of the first week differs from that of the next 4 weeks by more than
a factor of 2. The 7 days before and after 2026-11-25 08:30, the cut-over between NGED's two
queries, are tested the same way for every MW series. The figures show the first 14 days of every
series and 2026-11-18 onwards for every series.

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
