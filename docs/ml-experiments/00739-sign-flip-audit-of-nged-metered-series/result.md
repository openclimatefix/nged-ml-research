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
status: finished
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
  to each series' last stored stamp (2026-12-03 for most series; one customer meter's readings end
  earlier).
metric: >-
  Per series and calendar month, the sign of each reference statistic against its expected sign;
  per series and day, the negation ratio of the step detector; per series, the share of injected
  flips the step detector finds.
verdict: refuted
best_arm: >-
  None: the experiment has no arms. The positive control passed: the step detector placed series
  28's flip at the half-hour stamped 2026-11-25 08:30 UTC (negation ratio 10.3, readings -91.5 MW
  then +89.4 MW), and the reference tests gave series 28 the wrong sign in 58 of its 58 testable
  months before that instant.
headline: >-
  Series 28 (Bicker Fen 132kV) is the only MW series that looks flipped. The reference tests give
  the expected sign in every testable month at 9 of the 10 testable MW substations other than series
  28 and at all 8 testable MW customer meters. Series 27's three wrong winter months are consistent
  with series 27's flow swinging with wind rather than demand, which was not tested. No other event
  the step detector flagged looks like a flip on inspection. The pre-registered verdict is
  `refuted`, because the rule confirmed one event at an anonymised customer meter (G8). A post hoc
  look shows that the G8 event is the meter going from a small idle import (mean -0.09 of its 99th
  percentile) to several days of export (mean +0.84), not a reversed meter. Series 12 (Wrangle T1)
  and two customer meters cannot be tested by reference.
lessons: >-
  The monthly reference tests fix the sign of most series without relying on any other MW series:
  winter correlation with the MVA Primaries' sum, summer anomaly correlation with the metered solar
  farms, and the sun's position for the solar farms. The monthly reference tests gave series 28 the
  wrong sign in all 58 testable months. The step detector found the real flip with a negation ratio
  of 10.3, far above the ratio on any other day, and found 5 to 8 of 8 injected flips at most
  substations and solar farms. The confirmation rule is too loose for a customer meter that exports
  in runs: a run that starts after a week of idle import can look like a flip to the reference
  tests. Four predictions (P2 to P5) missed: the rule flagged 17 events outside series 28 (fewer
  than 10 predicted) and confirmed one; the power check found fewer than 6 of 8 injected flips at
  series 7, 12, 27, and 28 and at 2 of the 6 solar farms; and 6 of the 10 series metered in MVA
  showed a level shift that the rule calls persistent. The chart of the MVA ratios shows those
  shifts as seasonal swings, not steps. That reading was not tested. The tests cannot see a flip
  shorter than about a month at series 12 and 27 or at three customer meters, where the power check
  found at most 1 of 8. Nor can the tests see a flip lasting a whole winter at series 27, whose
  winter test rarely votes.
take_home_message: >-
  Only series 28 (Bicker Fen 132kV) needs its sign fixing. As far as these tests can see, no other
  stored MW series is reversed. Three series cannot be checked against independent data: series 12
  (Wrangle T1) and two anonymised customer meters. A reversal shorter than about a month would go
  unseen at those three series, at series 27 (Walpole 132kV), or at one more customer meter. A
  reversal lasting one winter at series 27 would go unseen too.
advice:
  - >-
    Negate series 28 before the half-hour stamped 2026-11-25 08:30 UTC in any experiment that reads
    the stored tables before the production fix lands. As far as this experiment's tests can see, no
    other MW series needs a sign change (headline; the data-processing page).
  - >-
    Do not judge a customer meter's sign by the median of its non-zero readings: an exporting site
    that idles on its own load for a week passes as a flip (Verdict).
  - >-
    Check a suspected sign flip at a substation against the MVA Primaries' sum in winter and the
    solar farms in summer, not against a parent or child MW series, which can be flipped too
    (series 2 against series 28).
  - >-
    Do not read series 27 (Walpole 132kV) against demand. Series 27's winter correlation with the
    Boston MVA sum has a median of -0.05 over 29 winter months, and series 27's flow swung from -374
    to +486 MW in the three weeks around 2026-11-25.
production_status: not-for-production
adopted_in: none
---

We asked whether any of NGED's metered power series stores power with the wrong sign, as series 28
(Bicker Fen 132kV, a grid supply point) does until the half-hour stamped 2026-11-25 08:30 UTC. For
each series we found independent data that fix the sign, compared each series with those data month
by month, and searched every day of every history for a week that is the mirror image of the week
before.

**Series 28 is the only series that looks flipped, and the evidence for its flip is strong.** The
search placed series 28's flip at the right half-hour, and the independent data gave series 28 the
wrong sign in all 58 months before that half-hour in which a test could decide. The proposed fix is
the one in [PR #1731 (Negate series 28's power before 2026-11-25 08:30 UTC at
ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731): negate every
reading of series 28 stamped before 2026-11-25 08:30 UTC. The readings either side are -91.5 MW
(08:00) and +89.4 MW (08:30).

**No other MW series shows a reversal in these tests.** Every testable month has the expected sign
at 9 of the 10 testable MW substations other than series 28, and at all 8 testable MW customer
meters. The tenth substation, series 27 (Walpole 132kV, a grid supply point), has the wrong sign in
3 of its 37 testable months, all of them winter months. Those three months are consistent with
series 27's flow swinging with wind rather than demand (below), though that cause was not tested.

![A grid with one row per series and one column per month. Every cell is green (expected sign)
except series 28's, which are red up to 2026-10, and three winter cells for series 27. Generators
are shown on months since their first reading.](monthly_grid.svg)

**Three series cannot be tested against independent data, and five series could hide a short
reversal.** The three are series 12 (Wrangle T1, a Primary transformer) and two anonymised customer
meters, G8 and G6. A reversal shorter than about a month would go unseen at those three series, at
series 27, and at a fourth customer meter, G1. At series 27 a reversal lasting one winter would go
unseen too.

**An MVA series cannot hold a reversed sign, every MVA Primary reads as demand on at least one post
hoc vote, and both MVA wind farms follow the MW wind farm.** An MVA meter reports the size of the
flow and not its direction. A post hoc check finds that, on at least one of its two votes, every MVA
Primary rises and falls with demand rather than mirroring demand. Stickney's summer vote reads as
mirrored, for a cause the check does not show.

## Verdict

**The pre-registered verdict is `refuted`, because the rule confirmed one event outside series 28.
Post hoc, that event is not a flip.** The event is at G8, an anonymised customer meter that exports
in runs. Around the event, G8 imported a little power while idle (mean -0.088 of its own 99th
percentile) and then exported near full output for 3.3 days (mean +0.837). G8's reference test
therefore changed from negative to positive, which the rule reads as a flip. A reversed meter would
mirror the readings, so the idle import would be about as large as the export. At G8 the export is
9.6 times the idle import. The readings either side of the placed instant are -0.172 and -0.170 of
the 99th percentile, so no step happens there either. This reading of the event was made after the
results were seen.

| Prediction | Result |
|---|---|
| P1: series 28 found at 08:30 and wrong before | **Pass.** Ratio 10.3, placed at 08:30, wrong side before (winter demand correlation -0.49 before, +0.65 after); wrong sign in 58 of 58 testable months |
| P2: no other MW series flipped | **Fail as registered** (G8 confirmed); passes post hoc |
| P3: at least 6 of 8 injected flips found at each MW substation and solar farm | **Fail** at series 7 (5), 12 (0), 27 (1), and 28 (4), and at 2 of the 6 solar farms (5 each) |
| P4: fewer than 10 events outside series 28, none confirmed | **Fail.** 17 events, 1 confirmed |
| P5: no persistent MVA level shift | **Fail.** 6 of the 10 series metered in MVA |

## Series 28 at NGED's change of feed on 2026-11-25

![Four panels of stored power in MW from 2026-11-18 to 2026-12-03 for series 28, 2, 27, and 1.
Series 28 steps from about -90 MW to +90 MW at the dashed line at 2026-11-25 08:30 UTC; series 2 and
1 run continuously across the line; series 27 swings between about -370 and +440 MW with no
step.](cut_over.svg)

**Series 28 is the only series whose readings step from one sign to the other at NGED's cut-over.**
The cut-over at 2026-11-25 08:30 UTC is where the stored history joins the new feed. The 7 days
before and after the cut-over were tested for every MW series. Series 28's winter demand test is
wrong before the cut-over (correlation -0.49) and right after it.

**Series 27 is a wind-dominated grid supply point, so the demand test cannot fix its sign.** Series
27's winter demand test is wrong after the cut-over (-0.39). Yet series 27 shows no step: series
27's readings go from -100.6 MW at 08:00 to -89.2 MW at 08:30. Series 27's weekly means over the
three weeks around the cut-over are +162, +10, and -68 MW. In those three weeks series 27's readings
swing between -374 and +486 MW. Over 29 winter months, series 27's correlation with the Boston MVA
sum has a median of -0.05 (range -0.37 to +0.25). The test voted in only 5 of those months, and 3 of
the 5 gave the wrong sign. Series 27's summer test against the solar farms has the expected sign in
all 32 months where it voted (median correlation -0.33).

## How many injected flips the tests find

![Bars of injected flips found per series, of 8. Most substations and solar farms find 5 to 8;
series 12, series 27, and three customer meters find 0 or 1.](power_check.svg)

**The whole rule found most injected flips at substations and solar farms, and almost none at five
series.** Each MW series was copied eight times, and in each copy every reading before one instant
was negated. The rule found 6 to 8 of 8 at series 1, 2, 8, 10, 13, 16, 17, and 18, at 4 of the 6
solar farms, and at the MW wind farm. The rule found 5 of 8 at series 7 and at the other 2 solar
farms. The rule found 4 of 8 at series 28 (after correcting series 28's real flip), 1 at series 27,
and none at series 12, G8, G1, and G6.

**At series 12, 27, G8, G1, and G6 the monthly tests are the only check, so a reversal shorter
than a month there would go unseen.** A reversal lasting a whole month or more would still turn that
month's vote wrong wherever a test votes. G1 has voting months throughout. Series 27 has voting
summer months but votes in only 5 of 29 winter months, so a reversal lasting one winter there would
go unseen. Neither G1 nor series 27 has a wrong month apart from series 27's three winter months
above. Series 12, G8, and G6 have 5, 5, and 0 testable months.

## Events the step detector flagged

**The step detector flagged 27 events: 10 at series 28, 7 at G8, 6 at series 12, and 4 at series
27.** An event is a run of days on which the 7-day profile from that day is close to the negative
of the 7-day profile before it. Apart from the two confirmed events (series 28's flip and G8's
run), the rule rejected 5 events. The rule left the other 20 unconfirmed, because no reference test
voted on both sides of any of them. The table lists every unconfirmed substation event. The six
unconfirmed G8 events are left out, because their dates would identify the site. In all six, G8's
reference test has the same sign on both sides but is too small to vote. The 5 rejected events are 3
at series 12, 1 at series 27, and 1 at series 28.

| Series | Placed instant (UTC) | Readings either side (MW) | Votes either side |
|---|---|---|---|
| 12 | 2025-10-22 20:30 | 0.1 → -0.1 | none |
| 12 | 2026-03-09 00:30 | 0.2 → 0.1 | none |
| 12 | 2026-05-21 09:00 | 0.4 → -0.5 | solar right, then none |
| 27 | 2020-08-11 03:30 | 4.4 → -0.8 | solar right, then none |
| 27 | 2021-02-22 23:30 | 15.9 → -32.5 | demand right, then none |
| 27 | 2026-11-10 23:30 | -92.0 → -102.4 | demand right, then none |
| 28 | eight instants, 2020-01 to 2025-02 | steps of at most about 51 MW, against 181 MW at the real flip | wrong or none, never right |

**None of these events looks like a flip.** At series 12 the readings either side differ by at most
0.9 MW, and two of the three series-12 events cross zero, which series 12 does every day. At series
27 every test that voted before the event gave the expected sign. Series 28's eight earlier events
sit inside its wrong-signed history, and every test that voted there gave the wrong sign.

![Power of one anonymised customer meter, as a share of its own 99th percentile, from 7 days before
to 7 days after the flagged day. The meter imports about 0.1 while idle, exports near 0.8 for about
three days, then idles again.](generator_event.svg)

## Series 12 (Wrangle T1)

**Series 12's negative readings look like steady export from embedded generation, not a reversed
meter, but no reference test can confirm the sign.** Series 12 read exactly zero through 2024. In
2025 series 12's mean was -1.33 MW, with 88% of readings negative. In 2025 series 12's sister
transformer, series 13 (Wrangle T2), averaged +2.43 MW. Series 12's December and January profile
rises in the evening, from -1.06 MW at midnight to -0.07 MW at 18:00 UTC, which is the shape of
household demand on top of a steady export. A reversed meter would put the evening peak at the
bottom of the profile. Only 5 months had a voting test, all with the expected sign, and the rule
needs at least 6 testable months.

## The first fortnight of each series

![Small multiples of the first 14 days of every series, normalised. No series changes sign within
its first fortnight; series 28 is negative throughout.](first_days.svg)

**No series visibly reverses within its first fortnight, and the only first-week test that voted
wrong was series 28's.** The first week of each series starts on its first
day with 40 or more readings. The reference tests voted in the first week of 9 of the 22 series
metered in MW. Only series 28's test was wrong (summer test +0.335), which agrees with series 28
being flipped from its start. At 13 of the 22 series metered in MW no test voted in the first week,
so those weeks are checked only by eye.

**Four series start far below their later level, and the cleaned table already drops those weeks as
start-up noise.** Four series read far less in their first week than in the next four weeks (series
1, 7, and 18, and G6, at 0.0004 to 0.22 of the later level). For every series with more than one
reading, the cleaned table drops the first 4,320 half-hours (90 days) as start-up noise. That drop
covers the first weeks of all four series.

## MVA level shifts

![One panel per MVA series showing the ratio of its 28-day sum to its neighbours' 28-day sum from
2019 to 2026. Ratios drift with the seasons; days flagged as persistent level shifts are
orange.](mva_ratio.svg)

**The MVA series show no step at the cut-over, and their flagged level shifts look like seasonal
swings.** For each MVA Primary the ratio of its 28-day sum to the sum of the other seven MVA
Primaries changes by a factor of 0.93 to 1.02 across the cut-over. The rule calls a level shift
persistent at series 14 (Stickney, 7 episodes), 15 (Langrick, 1), 26 (Marsh Lane, 3), and 11
(Ingoldmells, 4, all in 2020 and 2021), and at both MVA wind farms (5 and 2 episodes). The chart
shows these level shifts as slow swings that repeat with the seasons, not as steps. That reading was
not tested.

## Whether each MVA series reads as demand (post hoc)

**Every MVA Primary reads as demand on at least one vote, and neither MVA wind farm is mirrored.
Stickney's summer vote reads as mirrored.** The MVA orientation check was designed after the results
above were seen, so every number in this section is post hoc. An MVA meter stores the size of the
flow, so an MVA series cannot hold a reversed sign. The stored data hold no negative reading at any
MVA Primary, and only one negative reading (-0.1 MVA) across the two MVA wind farms. The fault this
check tests is a mirror, where the stored values rise when demand falls. A mirror would appear if
demand were stored mirrored about a constant, or if a generator's series were stored under a
Primary's name. The check has two votes per month:

- **Winter vote, November to February:** the correlation with the parent bulk supply point (Boston
  or Skegness), which is metered in signed MW. Expected positive.
- **Summer vote, April to September, 10:00 to 14:00 UTC:** the correlation of the reading with the
  solar farms' mean normalised output, after both have had their mean removed within each year,
  14-day block, half-hour, and weekday-or-weekend group. A day sunnier than its neighbours should
  lower demand, so the expected sign is negative. The vote is also reported in three bins of solar
  output (below 0.35, 0.35 to 0.65, and above 0.65 of the farms' 99th percentile).

**Both votes reverse cleanly on a mirrored copy of a signed-MW Primary.** Only the summer vote is
fooled by reverse flow that the MVA meter folds into positive readings. On series 7, 10, 16, and 17,
the winter median is +0.55 to +0.84 and the summer correlation is -0.64 to -0.77. The mirrored
copies give the same numbers with the opposite sign, and taking the absolute value of these series
changes no vote. As a calibration, solar output was injected into series 16 until 77% of its midday
half-hours reversed, and the copy was then folded by taking the absolute value. On that folded copy
the summer vote turned positive in all 42 months, while the low-sun bin stayed at -0.87 and the
winter median stayed at +0.58.

| MVA Primary | Winter median (months negative of months) | Summer, low-sun bin | Summer months voting negative / positive, of 42 |
|---|---|---|---|
| Sleaford Road Boston (series 3) | +0.48 (0 of 18) | -0.35 | 41 / 0 |
| Langrick (series 15) | +0.62 (0 of 18) | -0.31 | 41 / 0 |
| Warth Lane Skegness (series 25) | +0.84 (0 of 30) | -0.31 | 41 / 0 |
| Chapel St Leonards (series 9) | +0.70 (0 of 30) | -0.27 | 41 / 0 |
| Alford (series 24) | +0.79 (0 of 30) | -0.17 | 40 / 0 |
| Ingoldmells (series 11) | +0.66 (0 of 30) | -0.12 | 34 / 0 |
| Stickney (series 14) | +0.37 (1 of 18) | +0.07 | 0 / 40 |
| Marsh Lane (series 26) | +0.06 (5 of 18) | -0.09 | 29 / 0 |

**Stickney reads as demand on the winter vote, which is positive in 17 of 18 months, but its summer
vote reads "mirrored".** Folded reverse flow is a plausible cause, because [experiment
152](../00152-dp-mva-fold-aware-gam-k-at-mva-only-primaries/result.md) (whether modelling the fold
helps the forecast at the MVA Primaries) put reverse flow at Stickney on every sunny midday from
April to September. The cause is not shown, though: the folded calibration copies keep a negative
low-sun bin (-0.87 and -0.73), and Stickney's low-sun bin is +0.07.

**Marsh Lane passes on the summer vote alone.** Marsh Lane's series changed meaning in April 2025,
so each era was tested separately and April 2025 itself is left out. The summer vote is negative in
19 of 30 months before April 2025 and in 10 of 11 months from May 2025, and positive in none. The
winter vote is too weak to decide in either era (median +0.04 and +0.11).

**The two MVA wind farms follow the MW wind farm** (correlation +0.81 and +0.82 over 122,899 shared
half-hours), so neither is mirrored.

## What the tests cannot detect

- **A reversal shorter than about a month at series 12, 27, G8, G1, or G6**, where the step
  detector and the confirmation found at most 1 of 8 injected flips.
- **Any reversal at series 12, G8, or G6 over the whole history**, because fewer than 6 months had a
  voting test.
- **A reversal of an MVA series**, because an MVA meter reports only the size of the flow. The
  post hoc check above can find a mirror lasting about a month or more in November to February or
  April to September, but not a swap between two Primaries.
- **A reversal lasting one winter at series 27**, whose winter test voted in only 5 of 29 winter
  months.
- **Any reversal confined to March or October** at a substation, because no substation test runs in
  those months.
- **A reversal of a series and of its reference together.** The references bottom out in data that
  cannot be reversed: the MVA Primaries, the sun's position, and the solar farms, whose own sign is
  fixed by the sun's position. The demand test assumes that the MVA Primaries read as demand, and
  the MVA orientation check's winter vote assumes that the bulk supply points have the right sign,
  so each check leans on the other. The summer test of series 1 and 2 against the solar farms breaks
  that circle.
- **A reversal after 2026-12-03**, the last stored stamp.

## Checks

- **Median forecast minus mean forecast, and the error of the median beside each quantile-score
  contrast.** Not applicable, because the experiment makes no forecast.
- **Audit triggers.** Trigger 2 (a result contradicts its own prediction, and no tested explanation
  is recorded) fired. P2's failure has a tested explanation (the G8 event, above), and so does the
  power check's low detection rate at series 27 (series 27's winter demand test abstains in 24 of 29
  winter months). P3's shortfall at two solar farms and P5's MVA shifts have no tested explanation.
  The findings of the trigger-2 audit are triaged in the pull request.
- **Cleaned rows.** None of the 1,288 half-hours on the peak day of each of the 27 flagged events is
  dropped by the cleaned table.
- **Anonymisation.** The page names substations only. Customer meters appear under labels G1 to G12
  drawn at random once and kept only in the private data folder, with power as a share of each
  meter's own 99th percentile, time counted in days or months from an unnamed start, and no calendar
  date.

## Method

### Data

- The raw power table `power_time_series.delta`, every series, every stored half-hour up to the
  last stamp (2026-12-03 for most series), read without the cleaned table's drops so that the start
  of each history is searched too.
- Of the 33 series, series 32 has one reading and is left out. The other 32 are 12 substations in
  MW, 10 customer meters in MW, 8 Primaries in MVA, and 2 wind farms in MVA.
- The sign convention from NGED's contract: at a substation, positive is power flowing towards
  end-users; at a customer meter, positive is the customer sending power to NGED.

### Reference tests

Each test is computed per calendar month, used where the series and its reference have 10 or more
days of readings, and votes only when the correlation is at least 0.2 in size, or another statistic
is at least 5% of the series' 99th percentile of absolute value.

- **D, demand (substations, November to February):** the correlation with the sum of the four MVA
  Primaries under the same bulk supply point; expected positive.
- **S, sunshine (substations, April to September, daylight):** the correlation of the half-hourly
  anomaly with the anomaly of the solar farms' mean normalised output; expected negative.
- **H, hierarchy (substations):** the correlation with the parent or child MW series; reported,
  never voting.
- **P1 and P2 (solar farms):** daylight mean minus night mean (sun above 10° against below -5°), and
  the correlation with the other farms' mean; both expected positive.
- **W (the MW wind farm):** the correlation with the two MVA wind farms' sum; expected positive.
- **G (two other customer meters):** the median of the non-zero readings; expected positive.
- **B1 and B2 (the battery):** the monthly mean (expected negative) and the evening mean minus the
  rest of the day (expected positive).

### Step detector

- For each day d, Pb and Pa are the mean half-hourly profiles over the 7 days before d and the 7
  days from d. The negation ratio is rms(Pa − Pb) / rms(Pa + Pb), where rms is the root mean square
  over the 48 half-hours.
- A day is flagged when the ratio is at least 2 and both profiles' root mean square is at least half
  the series' median absolute reading. Flagged days at most 2 days apart form one event.
- The instant is the half-hour that best splits the readings around the event into +P before and −P
  after, where P is the profile of the 7 days before.
- An event is confirmed, rejected, or unconfirmed by the reference tests of the pivot's calendar
  month over the 7 days either side, as the decision rule in the front matter says.

### Injected flips, first and cut-over weeks, and MVA ratios

- Power check: 8 flips injected per MW series, evenly spaced at least 30 days from either end, by
  negating every reading before 08:30 UTC on the chosen day; series 28 is corrected first.
- First and cut-over weeks: the first 7 days from each series' first day with 40 or more readings,
  and the 7 days either side of the 2026-11-25 cut-over, each tested by the reference tests and by
  the ratio of the window's mean absolute reading to that of the following 4 weeks.
- MVA: the ratio of a series' 28-day sum to its reference's 28-day sum (the other seven MVA
  Primaries, or the absolute output of the MW wind farm for an MVA wind farm), flagged when it moves
  by more than a factor of 1.5 across a day. A flag is persistent when the 90-day ratio, with at
  least 60 complete days each side, moves the same way by more than a factor of 1.25.

**Changes to the plan, and the order of work.** The plan was committed before any test ran, revised
after a plan review, and changed after each of two code reviews, before the full run. The changes
were these: the confirmation rule was tightened to the pivot's calendar month and to every voting
test changing, the instant placement became the best sign-change fit, and the MVA check took ratios
of sums with a 60-day minimum and a cut-over comparison.

**One fix and five post hoc checks came after the results were seen.** The fix moved each series'
first week to start at its first day with 40 or more readings, because an isolated first reading had
made some first weeks almost empty. The fix changed only the first-week table. The post hoc checks
cover G8, series 27, series 12, the cleaned rows on the flagged event days, and the orientation of
the MVA series. The audit script ran in under 10 seconds of wall-clock time, on CPU only.

## Files

- `ml-experiments/00739-sign-flip-audit-of-nged-metered-series/e00739_audit.py`: loads the raw power
  table, runs the reference tests, the step detector, the power check, the edge windows, and the MVA
  check, and writes the summary tables.
- `ml-experiments/00739-sign-flip-audit-of-nged-metered-series/e00739_report.py`: prints the
  judgements from the summary tables, with customer meters under their labels and their dates
  withheld, to `report.txt`.
- `ml-experiments/00739-sign-flip-audit-of-nged-metered-series/e00739_posthoc.py`: the post hoc
  checks of the G8 event, series 27 at the cut-over, and series 12 and 13, printed to `posthoc.txt`.
- `ml-experiments/00739-sign-flip-audit-of-nged-metered-series/e00739_mva_orientation.py`: the post
  hoc check that each MVA series reads as demand, with its calibration on signed-MW Primaries,
  printed to `mva_orientation.txt`.
- `ml-experiments/00739-sign-flip-audit-of-nged-metered-series/e00739_figures.py`: draws the six
  figures on this page.
- `data/NGED/power_time_series.delta` (read): the raw power table, one row per series and half-hour.
- `data/NGED/metadata.parquet` and `data/NGED/substation_hierarchy_2026-10-15` (read): units,
  types, and the parent of each substation.
- `data/ml-experiments/00739-sign-flip-audit-of-nged-metered-series/` (written, private):
  `monthly_tests.parquet` (series, month, test, statistic, vote), `step_ratios.parquet` (series,
  day, negation ratio, flag), `step_events.parquet` (series, days, instant, readings either side,
  tests either side, outcome), `edge_windows.parquet`, `injections.parquet` (series, injected
  instant, placed instant, outcome), `mva_shifts.parquet`, `mva_negatives.parquet`,
  `generator_labels.parquet` (the private mapping of labels to series), `report.txt`,
  `posthoc.txt`, `mva_orientation.txt`, and `timelog.txt`.
