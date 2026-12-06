---
id: "00768"
slug: gsp-level-shift-drivers-part-1
title: >-
  Is a large persistent step in the power of Walpole or Bicker Fen grid supply point mirrored by an
  opposite step at a neighbouring grid supply point, in Elexon's public settlement data?
theme: lsc-detectors
also_relevant_to:
  - hierarchy-and-pooling
status: finished
date: 2026-12-05
kind: other
size: >-
  Medium, a descriptive data look with no forecast fitted. (1) Stored: about 2 GB of public Elexon
  zip files and a half-hourly power table of 77 grid supply points (under 1 GB), under
  data/ml-experiments/00768-gsp-level-shift-drivers-part-1/ only. (2) More than one rule could
  call a step mirrored, so the rule, its thresholds, and the null are fixed below before any step
  is matched. (3) Callers: this folder's scripts only; nothing imports them. (4) Serving path and
  degradation rule: not touched. CPU only. Reviews: Opus plan review, Opus code review, Opus
  result review, Sonnet prose review.
hypothesis: >-
  A large persistent step in the power of Walpole or Bicker Fen grid supply point (GSP) is, in
  most cases, a transfer of load between two GSPs' areas, so the step is mirrored at a
  neighbouring GSP (opposite sign, similar size, within 3 days). The alternative is a temporary
  change, an embedded-generator signature, or a metering change, which has no mirror.
prediction: >-
  Written before any step is matched, and revised after the plan review. (P0a) The public series
  agree with NGED's series 27 and 28 in level: a half-hourly correlation of at least 0.95 and a
  median absolute difference under 3% of the series' 99th percentile of absolute power. (P0b) At
  least 10 of the 12 persistent steps that experiment 758 found (the 13th, on 2026-10-24, is left
  out) reappear in the public series within 3 days and within 30% of the size. (P1) At least 50% of
  those persistent large steps have a mirror among the other GSPs of the Eastern and East Midlands
  groups, and that share is at least twice the share that seasonal random dates give. (P2) Among the
  steps with a mirror, the median ratio of mirror size to step size is between 0.7 and 1.3. (P3) At
  least half of the steps without a mirror are temporary (they revert within 56 days) or
  unequal-shape. The prediction can fail at each point.
decision_rule: >-
  A descriptive look has no gain threshold, because no change is proposed for production. The page
  reports P0a, P0b, P1, P2, and P3 as held or not held, with counts and no interval that assumes
  independent dates. The verdict is the first rule below that matches, in this order. (1) `invalid`:
  P0a fails, because the public series are then not NGED's flows. (2) `partly supported`, with the
  headline "the steps are absent from the public series": P0a holds and P0b fails, which points to
  NGED's own metering or data processing as the cause. (3) `inconclusive`: fewer than 8 persistent
  large steps can be tested, or the share of random dates that give a mirror is 50% or more, so that
  P1 cannot pass. (4) `supported`: P1 holds. (5) `partly supported`: at least 25% but under 50% of
  the steps are mirrored and that share is at least twice the random-date share. (6) `refuted`:
  everything else, that is, under 25% mirrored or under twice the random-date share.
benchmark: >-
  Seasonal random dates: for each step, 2,000 dates drawn from days within 30 days of the step's
  day of the year in other years (more than 180 days from the step), at least 60 days from any
  listed step of that series, each with a random sign and the real step's size, and the same
  matching rule applied.
row_set_id: >-
  Not applicable: no forecast is scored. The rows are all half-hours of the settled GSP power from
  Elexon's flow CDCA-I030 that survive the validation checks.
metric: >-
  Step size in MW (median of the 28 daily means after the step day minus the median of the 28
  before it), and the share of persistent large steps that have a mirror, in per cent.
verdict: partly supported
best_arm: >-
  Not applicable: no arms. The headline is that 2 of the 11 persistent large steps at Walpole and
  Bicker Fen have a mirror at another grid supply point, none at an adjacent one.
headline: >-
  The pre-registered ordered rule gives `partly supported`. The reason is that 9 of the 11
  persistent steps reappeared in the public data, and the rule required 10 (P0b). The mirror
  hypothesis itself fails (P1): 2 of the 11 steps (18%) have a mirror, against 9% for seasonal
  random dates, and neither mirror is at an adjacent grid supply point.
lessons: >-
  Walpole's NGED series (series 27) is the sum of two Elexon ids, and the public series match NGED's
  to a median of 1% of the 99th percentile. The persistent Walpole steps sit in the Elexon id
  `WALP_1`. Seven of the 11 persistent steps have unequal night and midday steps, but the unequal
  shape does not stand out from the seasonal change of the same dates in other years. The
  persistent step of 2026-10-24 (-252 MW in series 27) is absent from Elexon's first-reconciliation
  and initial-run data, so it may be a telemetry change.
take_home_message: >-
  Large steps in the power of Walpole and Bicker Fen are not shown to be load moved to a
  neighbouring grid supply point: 2 of the 11 persistent steps have a mirror at another grid supply
  point, and 2 events cannot separate that from the 9% that random dates give. The Walpole steps sit
  in one of Walpole's two Elexon ids, and this experiment could not tell what moved there. The
  October 2026 step does not appear in Elexon's settled data at all, so NGED's own telemetry is the
  first place to look for it.
production_status: not-for-production
adopted_in: none
advice:
  - >-
    Treat Walpole (series 27) as the sum of Elexon ids `WALP_1` and `WALP_B` when comparing it with
    public data, because the sum matches series 27 to a median of 4.1 MW and `WALP_B` alone does
    not (validation).
  - >-
    Do not model a step at Walpole or Bicker Fen as a transfer to a neighbouring grid supply point,
    because 0 of 11 persistent steps have a mirror at an adjacent one (Results, P1).
  - >-
    A test of embedded generation would use the settled output of the Balancing Mechanism units
    near Walpole (Elexon flow CDCA-I042, files `ABV`, about 2.5 GB), because the 9 persistent
    Walpole steps sit in `WALP_1` and the night and midday steps are unequal (Results, classes).
  - >-
    Ask NGED whether the telemetry of series 27 changed on 2026-10-24, because Elexon's runs
    available for that date show no step there (Results, step of 2026-10-24).
---

**We asked whether the large steps in the power of two grid supply points (GSPs) in NGED's area,
Walpole 132 kV and Bicker Fen 132 kV, are load moved to a neighbouring GSP.** A GSP is where the
transmission network joins the distribution network. A step is a lasting change in the level of a
GSP's power, and a step is persistent when the next 28 days keep at least half of it. An earlier
experiment ([experiment 758](../00758-gsp-level-steps-across-connected-substations-
part-1/result.md), which looked for the steps at the substations below each GSP) listed 19 steps of
76 to 266 MW in NGED's own readings. Here we used the metered half-hourly volume of every GSP in
Elexon's open settlement data (Elexon runs GB electricity settlement, and its flow CDCA-I030 holds
the volume metered at each GSP). That data is public, so GSPs may be named. We checked that the
public series match NGED's and found the same steps. We then tested whether any of about 34
neighbouring GSPs showed a "mirror" of each persistent step: a step of the opposite sign, between
half and one and a half times the size, within 3 days. Only 2 of the 11 persistent steps that can be
tested have a mirror, and neither mirror is at a GSP that borders the stepping GSP.

**Take-home message: the steps are not shown to be load moved between neighbouring GSPs.** Of the 11
persistent large steps that can be tested, 2 have a mirror. Seasonal random dates give a mirror for
9% of steps, and 2 events cannot separate the observed 18% from that rate. In the 9 persistent
Walpole steps, 83% to 118% of the step lies in one of Walpole's two Elexon ids, `WALP_1`. For 7 of
the 11 steps the night step and the midday step differ by more than 30% (5 are larger at midday and
2 larger at night). That shape does not stand out from the seasonal change on the same dates in
other years, so the data here cannot say what moved in `WALP_1`: a generator, a load, or a metering
change. The persistent step at Walpole on 2026-10-24 (-252 MW in NGED's series 27) is absent from
Elexon's data for that date, so it may be a change in NGED's own telemetry. The experiment ends with
the verdict `partly supported`, for the reason in "Verdict" below.

## Verdict

**The pre-registered rules give `partly supported`, and the label misdescribes the result.** The
rules were applied in order. P0a (the public series match NGED's) held. P0b (at least 10 of the 12
persistent steps of experiment 758 reappear in the public series within 3 days and within 30% of the
size) failed with 9 of 11. Rule 2 maps "P0a holds and P0b fails" to `partly supported` with the
headline "the steps are absent from the public series". That headline is false, because all 11 steps
appear on the same day in the public series and 9 are within the size tolerance. The plan required
10 of 12 persistent steps, but experiment 758 lists 12 persistent steps of which one (2026-10-24)
cannot be tested, so 11 remain, and the mark was written for a different count. Rule 6 alone (P1
failed) would give `refuted` for the mirror hypothesis, which is the reading we use in the take-home
message. We keep the pre-registered label, because the decision rule fixed it before any step was
matched.

## Figures

Each step chart shows the daily mean power of the stepping GSP and of the GSP with the best
mirror (or, where none exists, the GSP with the largest opposite move relative to its own
threshold). For Walpole the two Elexon ids are shown too. Blue is the whole-day mean, orange the
night mean, and green the midday mean.

![Walpole, step of -265 MW on 2023-07-01. After the dashed line Walpole swings between about +200 and
-250 MW day to day. The neighbour BRAI_1 rises 40 MW, which is far below the step, so it is not a
mirror. The step sits in WALP_1, and WALP_B swings too.](figures/step_06.svg)

![Walpole, step of +245 MW on 2023-09-12. The step reverses the 2023-07-01 step; again WALP_1 carries
it.](figures/step_07.svg)

![Walpole, step of -239 MW on 2022-04-10, and the neighbour ECLA_H, which moves the opposite way by
under 20 MW.](figures/step_03.svg)

![Bicker Fen, step of +103 MW on 2023-01-17. CLT03 steps down by a similar size, one of the 2 mirrors,
but CLT03 does not border Bicker Fen and its own daily swings are as large as the
step.](figures/step_17.svg)

![The share of persistent large steps with a mirror, for Walpole and Bicker Fen and for the other
GSPs of the Eastern and East Midlands groups, against seasonal random dates.](figures/mirror_share.svg)

![Walpole's 28-day mean and spread over the record, with the steps of experiment 758 as dashed
lines.](figures/regimes_walpole.svg)

![Bicker Fen's 28-day mean and spread over the record, with the steps of experiment 758 as dashed
lines.](figures/regimes_bicf_1.svg)

The other step charts are `step_01.svg` to `step_19.svg` in the figures folder, one for each of the
19 steps of experiment 758 (in the order of its table, Walpole first).

## Results

**P0a held: the public series match NGED's in level.** Walpole needs the sum of two Elexon ids.
`WALP_B` alone correlates 0.28 with NGED's series 27, and the sum of `WALP_1` and `WALP_B`
correlates 0.9597 over 122,163 common half-hours, with a median absolute difference of 4.09 MW
(1.05% of the 99th percentile of absolute power, 391 MW) and a mean difference of +5.0 MW. Bicker
Fen (`BICF_1`) correlates 0.9994 with series 28 over 119,829 half-hours, with a median absolute
difference of 0.50 MW (0.29% of 173 MW).

**P0b failed as written: 9 of the 11 persistent steps are found in the public series.** The two
that fail the 30% size tolerance are Walpole on 2020-04-19 (public step 214 MW against 161 MW in
NGED's series, a ratio of 1.33) and Walpole on 2025-12-31 (141 MW against 195 MW, a ratio of 0.72,
and below the public Walpole threshold of 162 MW). Both are on the same day as in NGED's series.

**P1 failed: 2 of the 11 persistent large steps (18%) have a mirror.** The two mirrors are Walpole
on 2025-12-31 at `ELST_1` (ratio 0.66 of the step) and Bicker Fen on 2023-01-17 at `CLT03` (ratio
0.88). Seasonal random dates give a mirror for 9.1% of steps on average (range 3% to 21% by step),
so the real share is 2.0 times the random share, from 2 events. Of the 9 persistent steps found in
the public series within the size tolerance (P0b), 1 has a mirror. Each step had 32 to 36 testable
candidates. None of the 2 mirrors is at a GSP that borders the stepping GSP. Walpole's `WALP_1`
borders `GREN_1`, `EASO_1`, `WALP_B`, `BRFO_1`, `CLT03`, `BURM_1`, `NORM_1`, and `SALL1`. Bicker Fen
borders `KEAD_1`, `GREN_1`, `WBUR_1`, `STAY_1`, and `WALP_B`. With the candidates widened to the
West Midlands and Yorkshire groups (71 to 75 testable candidates) the count stays at 2.

**A census of the GSPs of the Eastern and East Midlands groups finds mirrors no more often than
random dates do.** The detector lists 118 persistent large steps at those GSPs (Walpole counted
once, as the sum of its two ids). Of them, 14 have a mirror among the other GSPs, and 3 of those are
the second side of a pair already counted. That leaves 11 mirrored pairs among 115 steps (10%),
against 13% for seasonal random dates. Mirrors are not the usual explanation of a step at a GSP in
these groups.

**P2 held on 2 events, which is uninformative.** The median mirror-to-step ratio is 0.77 (0.66 and
0.87).

**P3 held: 7 of the 9 persistent steps without a mirror have unequal night and midday steps (called
"unequal-shape" below).** Of the 7, 5 are larger at midday and 2 (Walpole on 2022-06-13 and
2026-03-04) are larger at night, and a night step of 100 to 270 MW cannot come from solar output.
The other 2 steps are unexplained. The classes of the 11 persistent steps are 7 unequal-shape, 2
mirrored, and 2 unexplained. Of the 19 listed steps, 3 are mirrored (including the non-persistent
Walpole step of 2025-02-16, mirrored at `WILL_1` at 0.51 of its size), 6 are temporary (they revert
within 56 days, 4 at Bicker Fen and 2 at Walpole), 7 are unequal-shape, and 3 are unexplained. The
shape class is post hoc, and it does not stand out from the seasonal change. The midday-minus-night
step on the same calendar dates in other years is of the same size and sign for Walpole on
2023-04-30 (+67 MW against +74 and +73), 2022-06-13 (+38 against +38 and +37), and 2026-03-04 (-69
against -114 and -64). Only 2022-04-10 (-81 MW against a minimum of -50 in other years) is
borderline. The class therefore gives no evidence for an embedded generator.

**The Walpole steps sit in `WALP_1`.** For the 9 persistent Walpole steps, the 28-day step statistic
of `WALP_1` is 83% to 118% of the sum's step, and that of `WALP_B` is between -41 MW and +6 MW.
`WALP_1` is the id in the Eastern group (`_A`), and `WALP_B` is the id in the East Midlands group
(`_B`). A step in `WALP_1` alone is therefore not a transfer between the two ids.

**One step changes the character of the flow, not only its level.** On 2023-07-01 the standard
deviation of the daily mean in the 28 days after the step is 2.6 times that in the 28 days before
(46 to 118 MW). This is the only one of the 11 persistent steps with a ratio of at least 2 or at
most 0.5. The step reverses on 2023-09-12.

**The step of 2026-10-24 is absent from Elexon's data for that date.** In NGED's series 27 the mean
power falls from 196 MW (2026-10-10 to 2026-10-23) to -10 MW (2026-10-24 to 2026-11-09). The public
sum stays at 131 MW and 141 MW over the same windows, so the two series already differed by 65 MW
before the step. Both windows hold only the first reconciliation (R1) and the initial settlement
runs, and the run type changes inside the first window, which is why the run-type flag for this step
is 100%. Those runs may differ from the final settlement, so the public series cannot settle which
series is right.

**The 11 persistent steps are not an artefact of the run type.** For each of the 11 persistent
steps, no half-hour in the 28 days after the step comes from a run type other than the commonest run
type in the 28 days before (0%, against a flag at 20%), across the ids that make up the series.

## Checks

- **Triggers:** trigger 2 (a result contradicts its own prediction) fired for P0b and P1. The
  explanation for P0b is in the Verdict. P1's explanation is the census above, which finds mirrors
  at the other GSPs at or below the random rate, so a low mirror rate is the usual case here, not a
  failure of the test at these two GSPs. Trigger 7 (a later experiment's design depends on this
  headline) does not apply at present. No median-versus-mean check applies, because no forecast is
  scored.
- **Data validation** (gaps, duplicate keys, flat runs, run type) on all 77 public GSP ids in
  `validation.txt`: no duplicate keys, no GSP below 99% coverage, and 1 GSP (FERRB1) with an
  identical-value run of 54,321 half-hours, outside the GSPs used here. `BICF_1` has a run of 1,491
  half-hours (2025-08-18 to 2025-09-18) with zero flow, and none of the 6 Bicker Fen step dates
  falls in it. The settled rows are 73% from the Dispute Final run, 14% from the Final
  Reconciliation run, 12% from the other reconciliation runs, and 1.4% from the initial run.
- **Code review:** the scripts were run before the Opus code review, and the numbers above come from
  the rerun after its fixes. See "Process" below.

## Literature and documents

We searched NESO's website and data portal, Elexon's documents, and the academic literature on load
transfer in distribution forecasting. We did not search for other transmission system operators
(EirGrid, TenneT, Terna, Statnett, AEMO, ERCOT, or PJM) in this session. We found no NESO or Elexon
document that names an event type for load moved between two GSPs, . A search for "demand
transfer" and "load transfer" in NESO's Operational Transparency Forum slides, its Grid Code
consultations, and the Week 24 data-submission documents returned no page that uses either term for
a GSP.

| Source | What it says |
|---|---|
| [NESO, Energy Forecasting Strategy and Delivery Plan (March 2026)](https://www.neso.energy/document/373066/download) | New GSP demand forecast models must address abrupt changes in behaviour caused by network switching and new connections. |
| [NESO, Forecasting Stakeholder Focus Group, 3 June 2026](https://www.neso.energy/document/382566/download), slide 14 | NESO has no visibility of Distribution Network Operator actions or curtailment, does not correct outturns for those actions when training, and assumes each asset belongs to one GSP. |
| [NESO, response to freedom-of-information request FOI/25/121](https://www.neso.energy/document/370081/download) | NESO does not publish GSP demand outturns. Elexon's CDCA-I030 report holds the metered volume at each connection point, and on its own can mislead without embedded generation data. |
| [Elexon, open settlement data](https://elexon.co.uk/data/open-settlement-data) | The GP9 files give the metered volume of each GSP for each half-hour and settlement run (flow CDCA-I030). |
| [Sun et al. (2016)](https://msl.engr.uconn.edu/paper/Sun%20Xiaoron/SunXiaorong_AnEfficientApproachToShort-TermLoadForecastingAtTheDistributionLevel%20_2016_07308093.pdf) | A short-term distribution-level load forecast that detects switching operations and adjusts the forecast after them. |
| [Kim, Lee and Kim (2020)](https://www.mdpi.com/1996-1073/13/17/4358) | A long short-term memory neural network that detects load transfers between feeders, so that planning can remove them. |
| [Hybrid distribution feeder long-term load forecasting based on sequence prediction (arXiv 1812.04480)](https://arxiv.org/pdf/1812.04480) | Treats a load transfer between adjacent feeders as a drop on one and a rise on the other, and averages the adjacent feeders into a virtual feeder. |
| [Sobhani, delivery-point load forecasting framework (doctoral thesis, UNC Charlotte)](https://ninercommons.charlotte.edu/record/1001/files/Sobhani_uncc_0694D_12379.pdf) | Includes model-free and model-based load transfer detection among its data-quality steps. |

## Data sources

| Source | Size and licence | Used |
|---|---|---|
| Elexon GP9 (GSP period data, CDCA-I030), `GP9_2020.zip` to `GP9_2026.zip` | 1.5 GB zipped (1.7 GB on disk), 2.9 GB unzipped per year; Elexon open data, no registration | Yes |
| Elexon IPD (inter-GSP-group connections), `IPD_2020.zip` to `IPD_2026.zip` | 0.35 GB | No |
| NESO GSP regions, release 20260209 (downloaded by [experiment 749](../00749-gsp-weather-over-the-served-area/result.md)) | 16 MB, NESO Open Data Licence | Yes, for adjacency |
| NGED Connected Data, super grid transformer flows, East Midlands (15 GSPs) | 268 MB, 31 March 2022 to 31 March 2023, WPD Shared Data Licence, registered users only | No: access needs registration and acceptance of the licence, which is the maintainer's decision |

The total downloaded is about 1.9 GB, under the 10 GB limit.

## Recommendation for the forecasting design

**The result does not support a design that reads a neighbouring GSP's flow to follow a step.** Only
2 of 11 persistent steps have a mirror, and neither mirror borders the stepping GSP. For Walpole,
where 7 of the 11 steps are unequal-shape and sit in one id, the forecast needs a level that adapts
within days, because a step of 140 to 270 MW lasts weeks to years. For the step of 2026-10-24, the
fix lies in cleaning NGED's telemetry, not in forecasting, if NGED confirms that its series changed
and Elexon's did not. Elexon's settled values arrive days to months after the half-hour, so they
could not feed an operational forecast.

## What the next experiment should answer

**Whether the steps follow the settled output of embedded generators.** The Balancing Mechanism unit
files (`ABV`, flow CDCA-I042, about 2.5 GB for 2020 to 2026) and the Elexon unit register would test
whether a generator near Walpole turns on and off on the step dates. The download is larger than the
other files used here, and the project's rule that large archives are downloaded on a cloud virtual
machine applies.

## Process

- **Plan review:** an Opus review of the plan found 11 points. We accepted 10 (the ordered verdict
  rules, the P0b test on step dates, the fixed step list, the seasonal null, the neighbour list, the
  testability rule, the 2026-10-24 step reported apart, the what-it-means-for-forecasts list, the
  explicit scope, and the run-type check, kept as a post hoc check on the dominant run type). We
  accepted the point on the run order only in part: the build ranks the runs by type, with Dispute
  Final highest, and does not compare run dates.
- **Breach to disclose:** `e00768_steps.py`, `e00768_census.py`, and `e00768_report.py` ran before
  the Opus code review, which the skill requires before the first run that produces quoted numbers.
  The review ran afterwards, and the numbers on this page are from the rerun after its fixes.
- **Code review (Opus, after the first run), triage:** accepted and fixed (1) the census counted
  Walpole's two ids as extra series and counted each mirrored pair from both sides, so the census
  now uses the sum series and counts a pair once (118 steps with 11 mirrored pairs); (2) the two
  Walpole ids could mirror each other, so the Walpole family is excluded as candidates; (3) P1 is
  also reported among the steps found in the public series (1 of 9); (4) the run-type flag now
  follows the plan (the share of half-hours after the step from a run type other than the commonest
  before it, for every id); (5) the build now sums duplicate rows of one GSP within a run (this
  changed only the census); (6) a guard against a negative peak size. Not applied: the leap-year
  day-of-year distance, because it moves a null window by one day at most. The primary result (2 of
  11 mirrored) did not change.
- **Dropped:** the plan's use of the inter-GSP-group files (`IPD`) was dropped, and the files stay
  unused.
- **Problems caused by the move:** none.
- **Deviations from the plan:** Walpole is the sum of two Elexon ids, found at validation before any
  step was matched. The class rules and the standard-deviation ratio were written after the step
  charts were seen, and are post hoc. P0b's count (12) is corrected to 11.

## Method

### Architecture

- **No forecast model is fitted.** The experiment is a descriptive data look with a detector, a
  matching rule, and a null.
- **Steps and detector.** Experiment 758's detector (`e00758_core`): the median of the daily mean
  power over the 28 days after a day minus the median over the 28 days before, a local maximum of
  its absolute value within 14 days, and persistence if the next 28 days keep at least half the
  step. The threshold is the larger of 3 times the series' robust spread and 2% of its 99.5th
  percentile of absolute power. Steps of at least 4% of that percentile are large.
- **Mirror rule.** A candidate GSP mirrors a step when its largest opposite-sign step statistic
  within 3 days is at least its own threshold and between 50% and 150% of the step. A candidate
  whose threshold exceeds 1.5 times the step is not testable.
- **Candidates.** The other GSPs of the Eastern and East Midlands groups (32 to 36 testable per
  step; the two Walpole ids count once, as their sum), and, as a second set, the West Midlands and
  Yorkshire groups too (71 to 75).

### Training regime

- **No training.** The public data are Elexon's GP9 files for 2020 to 2026. Each monthly file holds
  several settlement runs for many settlement dates. For each GSP and half-hour the build keeps the
  latest run (Dispute Final, then Final Reconciliation, the third, second, and first reconciliation,
  and the initial run), converts MWh per half-hour to MW (import positive), and
  places each period at its UTC start from the settlement date's local midnight.
- **Compute.** CPU only, cores 8 to 11, a `systemd-run` scope with 16 GB, one BLAS thread, and no
  GPU.

### Measurement

- **Step list.** The 19 GSP steps of experiment 758, each located in the public series as the
  largest same-sign step within 3 days. The primary list is the 11 persistent steps before
  2026-07-01 (the persistent step of 2026-10-24 is reported apart, because its persistence cannot be
  checked).
- **Null.** For each step, 2,000 days within 30 days of the step's day of the year in other years
  (more than 180 days away), at least 60 days from any listed step of that series, with a random
  sign and the real step's size. The census uses 300 days per step.
- **Classes.** Mirrored, then temporary (the persistence ratio is under 0.5), then unequal-shape
  (the 28-day night step and midday step differ by more than 30% of the larger), then unexplained.
- **Validation.** The public series against NGED's series 27 and 28 on the common half-hours, with a
  lag check of 2 half-hours either way.
- **Adjacency.** Two NESO GSP regions are adjacent when an outline vertex of one lies within 1 km of
  an outline vertex of the other. The adjacency is computed for the 6 GSPs named in the Results.

## Files

- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_build.py` builds the half-hourly GSP
  power table from the Elexon zip files.
- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_validate.py` validates the table and
  compares it with series 27 and 28, and writes `validation.txt`.
- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_steps.py` detects the steps, applies
  the mirror rule and the null, and writes `steps_primary.csv`, `steps_detected.csv`,
  `thresholds.csv`, and `daily_levels.npz`.
- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_census.py` runs the census over 39
  GSPs and computes region adjacency, and writes `census.csv` and `adjacency.csv`.
- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_report.py` classifies the steps,
  prints the numbers quoted above, and draws the regime charts.
- `ml-experiments/00768-gsp-level-shift-drivers-part-1/e00768_figures.py` draws the step charts and
  the mirror-share chart.
- `ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/e00758_core.py` (earlier
  experiment, [experiment
  758](../00758-gsp-level-steps-across-connected-substations-part-1/result.md)) provides the
  detector, and its `tier_a_steps.csv` provides the step list.
- `data/ml-experiments/00768-gsp-level-shift-drivers-part-1/raw/gp9/` and `raw/ipd/` hold the Elexon
  zip files (written), `gsp_power.parquet` holds the half-hourly power of 77 GSP ids (written), and
  the CSV files named above hold the tables (written). `raw/docs/` holds the NESO documents read for
  the literature table.
- `data/ml-experiments/00749-gsp-weather-over-the-served-area/neso/` holds the NESO GSP regions
  (read, from [experiment 749](../00749-gsp-weather-over-the-served-area/result.md)).
