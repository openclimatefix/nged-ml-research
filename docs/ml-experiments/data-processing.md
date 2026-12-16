# Data processing to apply in future experiments and production

**The experiments so far show that the power readings, the switching log, and the embedded-solar
capacity estimates all need processing before an XGBoost model trains or scores on them.** This page
lists each step as an instruction. Every entry says where the step applies (experiments, production,
or both), links the experiments that are the evidence, and states the scope the evidence covers. An
entry whose evidence is a first look at the data gives its confidence in words. A plan for an
experiment begins by reading this page.

## Terms used on this page

- **D code:** an anonymised series label, such as D4, used in the experiment write-ups (see
  [experiment 51](00051-pvdis-3b-midday-loss-of-the-solar-term/result.md)). The page also names a
  few substations (Stickney, Kirton, Wrangle T1, Wrangle T2, and Mount Bridge Boston) as the
  experiment write-ups name them. A D code and a substation name are different labels, and the page
  does not say which D code matches which name.
- **Primary:** a Primary substation, which steps 33 kV down to 11 kV. Sixteen of the 32 trial series
  are Primaries.
- **Point of capacity:** 1% of a series' capacity. Scores in points of capacity are smaller when the
  forecast is better.
- **Season-year:** a 12-month period running from September to August.
- **Best guess:** the project's current forecasting recipe, assembled in [experiment
  33](00033-best-guess-architecture-vs-production/result.md).
- **Skill:** the percentage by which the best guess's quantile score is lower than the score of the
  rule-based forecast `manual_heuristic`.
- **Dark row:** a half-hour in which the irradiance from the Copernicus Atmosphere Monitoring
  Service (CAMS) is below 1 W/m².
- **Closure:** a period in NGED's switching log in which an operator closed a switch that is
  normally open.
- **Transfer:** a switching operation that moves part of one Primary's demand onto neighbouring
  substations for hours or days. The Primary that loses the load is the **donor substation**, and
  the **receiving load** is the usual load of the substations that gain it.
- **Labeller:** a language model that reads the power readings and judges whether a transfer is
  visible, as in [experiment 41](00041-sw2-0a-labeller-gate/result.md).
- **Residual panel:** the stored table of residuals, each the measured power minus the power an
  XGBoost model predicted.
- **Error correction:** the 14-day correction that adds the forecast's recent errors to the next
  forecast.
- **Abnormal running arrangement (ARA)** and **normal running arrangement (NRA):** an ARA is a
  period in which an operator has closed a normally open switch, so that one Primary carries load
  that belongs to a neighbour. The NRA is the usual layout.
- **Tail coverage at q95:** the share of observed values that fall below the forecast's 95th
  percentile, which is 0.95 for a forecast with correct tails.
- **Curtailment cost:** the avoidable cost, in pounds, of a forecast's errors when a node is held to
  a limit ([experiment 84](00084-substation-limit-curtailment-cost-worked-example/result.md)).

## Series and units

**Count 32 time series in version 1 of the trial area.** They are 16 Primary substations, 6 solar
farms, 3 wind farms, 2 grid supply points, 2 bulk supply points, and 3 other generators or storage
units, as the [home page](../index.md) lists. Applies to experiments and production.

**Read each series' unit from the `units` column of the metadata table, and treat the Primaries
metered in MVA as a different kind of series.** A series is metered in MW (signed active power) or
in MVA (apparent power, which is never negative). Eight of the 16 trial Primaries are metered only
in MVA. Applies to experiments and production. Evidence: [experiment
79](00079-pvdis-7-mw-at-mva-only-primaries/result.md) found no reverse flow at 7 of the 8 MVA-only
Primaries from April to September, and [experiment
56](00056-mva-only-primaries-skill-against-mw-primaries/result.md) could not tell the best guess's
skill at the 8 MVA-only Primaries from its skill at the 8 MW Primaries (inconclusive). [Experiment
110](00110-differentiable-physics-5-embedded-generation-and-capacity/result.md) fitted a power
factor to only 2 of the 8 MVA-only Primaries (and recovered one of them, D12), because the other 6
have almost no reverse flow in their training rows. It held the power factor at 0.97 at those 6, and
modelling the meter as apparent power scored 0.13 points of capacity better than reading it as real
power. [Experiment 204](00204-dp-bsp-full-bottom-up-with-signed-mva-children/result.md) summed the
apparent-power children of two bulk supply points into the bulk supply point's reading: reading the
magnitude as signed power or converting it with a fitted sign scored within 0.03 points at one bulk
supply point and 0.02 to 0.03 points better with the sign at the other, where Stickney (D12) has
reverse flow. Provisional.

**Read series 28 (Bicker Fen 132kV, a grid supply point) as stored, because the stored tables carry
its sign repair (experiments; high confidence).** NGED's history of series 28 before the half-hour
stamped 2026-11-25 08:30 UTC has the wrong sign: the unrepaired values step from -91.5 MW to +89.4
MW at that instant, and the reference tests give the wrong sign in all 58 months before it in which
a test voted. [PR #1731 (Negate series 28's power before 2026-11-25 08:30 UTC at
ingestion)](https://github.com/openclimatefix/nged-substation-forecast/pull/1731) negates those
readings at ingestion. The raw and cleaned power tables were rebuilt with the repair at about 16:14
UTC on 2026-12-03, so the stored reading at 08:00 is +91.5 MW, beside +89.4 MW at 08:30. A cached
table or stored prediction made from the tables before that rebuild still holds the flipped series,
so rebuild the cache or prediction before reusing it with series 28. No other MW series showed a
reversal, but three cannot be tested by reference: series 12 (Wrangle T1) and two anonymised
customer meters. Evidence: [experiment 739](00739-sign-flip-audit-of-nged-metered-series/result.md),
which searched every stored half-hour of every series up to 2026-12-03.

**Do not read a grid supply point's step as load moved between circuits, because its wind-driven flow
swamps the metered substations below it (experiment 758; provisional; moderate confidence).** At
Walpole 132kV and Bicker Fen 132kV the robust spread of a 28-day step statistic is 51 MW and 25 MW,
and the one metered bulk supply point below each has a 1st to 99th percentile range of flow of 57 to
66 MW. None of the 9 large persistent grid supply point steps with data shows at the bulk supply
point. A match in the switching log within 3 days is not a label for a step, because it fires within
3 days of 80% to 88% of random dates. Applies to experiments. Evidence: [experiment
758](00758-gsp-level-steps-across-connected-substations-part-1/result.md), which covers 2019-12 to
2026-12-05.

**Read Walpole's public flow as the sum of two Elexon ids, `WALP_1` and `WALP_B`, and do not read
a step in series 27 or 28 as load moved to a neighbouring grid supply point (experiment 768;
provisional; moderate confidence).** Elexon's GSP period data (flow CDCA-I030) split Walpole
into `WALP_1` in the Eastern group and `WALP_B` in the East Midlands group. The sum correlates
0.96 with NGED's series 27 (median absolute difference 4.1 MW), and `WALP_B` alone correlates
0.28. `BICF_1` matches series 28 at 0.9994. Of the 11 persistent large steps at the two grid supply
points, 2 have a mirror at another grid supply point of the Eastern and East Midlands groups,
and none at an adjacent one. The step of 2026-10-24 in series 27 is absent from Elexon's interim
data. Applies to experiments. Evidence: [experiment
768](00768-gsp-level-shift-drivers-part-1/result.md), which covers 2020 to 2026-12-01.

**Admit a public Elexon GSP series to a pooled neural network only if it passes the gap, flat-run,
negative-share, and region-polygon checks, which left 50 of 77 ids (experiment 771).** The checks
are applied before any score is read. The public series is settlement data, read with the label
moved on by 30 minutes because Elexon labels a settlement period by its start and the experiment
grid labels it by its end. Lag inputs built from the public series use readings 3.5 h old, and
Elexon's data arrives later than that, so a score from those lags is not available in operation.
Applies to experiments. Evidence: [experiment
771](00771-gsp-network-pooled-across-many-gsps/result.md), which covers 2024-11 to 2026-11.

**Retraining the lag-enabled demand neural network at the 2 grid supply points on the right sign of
series 28 gave no change in the continuous ranked probability score (CRPS) that a one-year backtest
could detect (experiment 740; provisional).** The one-year backtest's scores for series 27 and 28
(experiment 669) are therefore not shown to be wrong. Evidence: [experiment
740](00740-gsp-retrain-after-series-28-sign-repair/result.md), which retrained on both signs.

**Do not require series 28's scored mean to be positive in every fold; gate on the training windows,
the pooled mean, and a floor (provisional).** *Applies to: experiments.* The mean of the scored rows
of series 28, after the sign correction, runs from -17.0 to +24.1 points of capacity across the 20
development folds of 2024-11 to 2026-06, and the monthly means of the readings reach -20.6 points
(2026-04), because some months, 2025-11 and 2025-12 among them, legitimately run negative. A
per-fold positive-mean gate failed fold 2025-05 at -7.4 points on a correct sign. Check instead that
every 730-day training-window mean is positive (+1.9 to +7.1 points in all 25 folds), that the
pooled mean of the scored rows is positive (about +2.1 points; a flipped sign gives about -2), and
that no fold's scored mean is below -20 points. Evidence: [experiment
760](00760-gsp-extended-folds-arm-r-family/result.md), series 28, 25 folds. Confidence: medium.

**Read power through the cleaned table, and read the raw table only when the question is about
availability.** The cleaned table holds only unflagged rows
(`nged_data.storage.scan_cleaned_power`). Applies to experiments and production. Evidence: the
[data-cleaning roadmap
page](https://openclimatefix.github.io/nged-substation-forecast/roadmap/data-cleaning/) and
[experiment
6](00006-stage1a-demand-input-feature-sweep/result.md), which scores on cleaned power.

**Score every arm of a comparison on a cleaned-power table of one date, because the table is
rewritten (experiments; provisional).** Between 2026-11-10 and 2026-11-25 the cleaned table gained
the flag `initial_analogue_noise` on D15 and D18 before 2025-05-07 and 2025-03-30. A score of the
same forecast then covers 24,060 fewer half-hours of the backtest year (D15 and D18, 2025-12 to
2026-03) and reads 7.3646 instead of 7.3946 for arm 9a. Evidence: [experiment
731](00731-step-5-recency-and-injection-ablations-monthly-refits/result.md), which scored arm 9a,
its replay, and every variant with one scorer. The old table version no longer exists, so the cause
is inferred from the first unflagged dates. The evidence covers the 16 Primaries of the 2025-11 to
2026-10 backtest.

**Count a series' history from its first unflagged row, which is later than its first row of any
kind (high confidence).** D9 starts in 2023-04 and its first unflagged row is in 2023-08. Only five
Primaries hold long histories: D5, D10, and D11 start in 2019-09, D14 in 2019-10, and D16 in
2020-12. The late starters begin between 2023 and 2025. Applies to experiments. Evidence:
[experiment 103](00103-differentiable-physics-1-data-look/result.md).

**Drop a candidate that recurs in many injected worlds before scoring a detector on injected truth
(experiments; medium confidence).** The injected worlds are built on the real record, which holds
transfers that no log lists, so a decoded candidate with the same Primaries and day in 10 or more of
the 40 worlds of [experiment
680](00680-event-table-reconstruction-from-edge-flows-part-1-symmetric-search/result.md) is a
real-record event, not a false one. In [experiment
692](00692-event-table-reviewer-calibration-gate/result.md), 5 such events made up 111 of 460
false candidates. The evidence covers 15 Primaries from 2024-01-01 to 2026-06-30.

**Do not treat a missing half-hour at a solar or wind farm as a fault (medium confidence,
provisional).** None of the 6 solar and 3 wind series has a half-hour that reads exactly 0 after
2026-03-26, although each read 0 in 47% to 68% (solar) and 0.3% to 4.8% (wind) of half-hours a month
in the six full months before. The cause is not determined. Applies to experiments, and to
production if the cause lies in the source. Evidence: [experiment
605](00605-bakeoff-final-test-data-check/result.md), which covers 2025-09 to 2026-10. Until the
cause is known, do not compare a score over the rows present before and after late March 2026:
score the generators on the rows present, and also on a version that fills solar night half-hours
with 0.

**Drop a solar farm's exact-zero daytime readings from a calibrator's training and stopping rows
(medium confidence, provisional).** Over the 14 origin months 2025-09 to 2026-10, 2.84% of the
scored rows with the sun at least 5 degrees up read exactly 0 (19,336 of 680,326), concentrated in
two of the six farms (11.98% and 3.19%), and none falls in an origin month from 2026-04 on. A
calibrator that trained on them held 93.73% of observations inside its 5% to 95% band over Y, and
the same calibrator trained without them held 89.74%, at an unchanged CRPS (5.331 against 5.332
points of capacity). Cleaning also raised the share of observations below the 5th percentile from
3.01% to 7.08%, and whether the zeros are faults or real events is not settled. Applies to
experiments, and to production if the zeros are faults. Evidence: [experiment
807](00807-solar-calibrator-coverage-loss/result.md), 6 farms, 2025-09 to 2026-11. The rule is
`drop_zero_rows` in `e00807_rows.py`: `actual == 0.0` and sun elevation at least 5 degrees.

**Do not clip a solar farm's forecast or reading at 100% of capacity (medium confidence,
provisional).** In the stored solar forecasts of experiment 430, 11.3% of the daylight rows (those
whose stored median is above zero) have a stored q95 above 100% of capacity, and 2.3% of the
readings exceed 100%. Clipping the quantiles at 100 raised the q95 exceedance from 6.1% to 7.4%
across the 6 solar farms. Applies to experiments and to any client that rebuilds scenarios.
Evidence: [experiment 628](00628-quantile-form-client-side-scenario-rehydration/result.md), 44
forecast runs of 2025-09 to 2026-06, from `e00628_clip_check.py`. Clip solar at 0 only.

**Recompute a stored capacity from the cleaned power record, and rescale the stored table by the
ratio, before comparing a rebuilt forecast with a stored one (provisional, medium confidence).** The
cleaned record of the six solar farms was rewritten after experiment 666's stored forecasts were
built, so for one farm the capacity that the current record gives is 0.04% to 0.11% above the
capacity of the stored tables at refits 1 to 3 (ratios 1.0011, 1.0004, and 1.0008), and the other
five farms agree to better than 1e-9. A gate that compares a rebuilt table with a stored one at 1e-4
of capacity failed at a largest gap of 1.05e-3 until each stored table was rescaled by its farm's
ratio, after which the largest gap was 5.1e-5. Applies to experiments that rebuild a stored
forecast. Evidence: [experiment 775](00775-solar-effective-capacity-part-1/result.md), 198 per-seed
tables of 6 farms in 4 stored files. Confidence: medium, because one experiment shows it and an
independent audit of that experiment found no fault.

**Rebuild the wind idle mask at each refit from ERA5 that ends 5 days before the refit
(provisional, medium confidence).** ERA5 reaches the workstation about 5 days after the hour it
describes, so a mask fitted on the half-hours before a refit date must stop 5 days earlier, and the
last 5 days before the refit have no flag. Experiment 210's rule fitted that way reproduces its stored
mask exactly (48,054 of 48,054 rows), and agrees with the mask fitted on all data on 88.7% to 100%
of M_final's flagged half-hours, rising with the data because the wind-speed threshold rises (3.1 to
3.2, 3.6 to 3.7, and 4.2 to 4.6 m/s at the three farms). The mask file that production reads must be
rebuilt before each refit, or it stops before the training window ends: experiment 210's mask stops on
2026-09-13. Applies to experiments and to production. Evidence: [experiment
784](00784-wind-idle-mask-monthly-refit-and-masked-training/result.md), 14 refits from 2025-11-01 to
2026-12-01 at 3 wind farms, from `e00784_masks.py` and `e00784_h2.py`.

**Rerun a stored fit under the library versions that made it, or expect a different forecast
(provisional, medium confidence).** A same-day rerun of experiment 745's own wind fit script for refit
2025-11-01 and seed 100 differs from its stored file by up to 2.3 MW, although today's training
inputs give exactly the stored mean, standard deviation, and target constant and the stored network
reproduces the stored forecast to 4.5e-5 MW. The lock moved from torch 2.14.1 to 2.15.0 and numpy
2.5.4 to 2.5.5 in between, and the cause is not isolated between them. Applies to experiments that
compare a new fit with a stored one. Evidence: [experiment
784](00784-wind-idle-mask-monthly-refit-and-masked-training/result.md), from `e00784_drift_check.py`.

**Do not rebuild a mask on the current power table and expect experiment 210's mask (provisional,
high confidence).** A production cleaning rule now flags 4,320 half-hours per wind farm from
2019-09-17 to 2019-12-16, so the stored power omits them and the rebuilt mask differs from
experiment 210's by 1,855 and 27 rows. Applies to experiments. Evidence: [experiment
784](00784-wind-idle-mask-monthly-refit-and-masked-training/result.md), from `e00784_masks.py`.

**Extend each cached input to the end of the window before scoring on it (high confidence for the
dates).** A cached input is a file built from the stored tables, which a candidate trains and scores
on. The cached inputs stop at different dates, for example the ensemble summaries at the run of
2026-06-30, the ERA5 stage-1 tables at 2026-07-31, the ERA5 site tables at 2026-09-10, the CAMS site
tables at 2026-09-11, and the observed-power cache at 2026-10-14, while the production power and
ensemble tables reach 2026-11-06. Applies to experiments. Evidence: [experiment
605](00605-bakeoff-final-test-data-check/result.md).

## Trim the start of each series

**Cut the first months of most demand series (high confidence for D4, D14, D9, D16, and D18, medium
to low for the rest).** The first 1 to 19 months of a series often sit far from the same months in
later years. A new meter can read near zero for days to weeks and then step up, and a new site can
commission in stages. Cut until the level, the daily shape, and the share of rows present match the
same months in later years. Cut more when the match is uncertain, and let a later look move a cut
later and never earlier. Applies to experiments, and to production for a series that has just
started reporting. The cuts found so far cover 16 of the 20 series examined ([experiment
103](00103-differentiable-physics-1-data-look/result.md), figure 4):

| Series | Cut | Confidence | Reason |
|---|---|---|---|
| D4 | 19.4 months | High | Level 1.5 to 2 times too high, a stuck plateau, then too low, until a step on 2021-04-12 |
| D14 | 8.3 months | High | Level about half of later years until a step of 2.2 MW on 2020-06-15 |
| D17 | 5.6 months | Medium | Reads about 0, then 4 months of ramp and erratic swings |
| D5 | 4.5 months | Medium | Night level 15% to 30% low until a step on 2020-01-09 |
| D3 | 3.5 months | High | Night level 30% to 50% low and 15% to 60% of half-hours missing |
| D18 | 2.6 months | High | Zeros, then a level near 0 to 1.5 MW with negative rows, then erratic |
| D1, D10, D21 | 2.5 months | Medium | D1 unusually smooth then volatile; D10 and D21 have 30% to 70% of half-hours missing |
| D22 | 1.5 months | Low | Gaps in most days and a night step |
| D9, D16 | 1.3 months | High | Near zero, then a staged switch-on |
| D13, D19 | 0.9 months | Low | Level steps in the first weeks |
| D15 | 0.8 months | Medium | Erratic for 2 weeks while the meter was commissioned |
| D12 | 7.4 months | Low | Night level 1.5 to 2 times later years; the start-of-series review recommends no cut, and the 15-point rule cuts it |

![Daily mean power of 7 Primaries, dropped months in grey and kept months in
blue](data-processing/figure_1_trim.svg)

**Figure 1 shows the dropped months sitting far from the kept months at D4, D14, D9, D16, and D18.**
The figure draws 7 Primaries, and the cut dates come from the start-of-series review that
[experiment 103](00103-differentiable-physics-1-data-look/result.md) confirmed. The grey dropped
months are read from the raw power table, because the cleaned table removes flagged rows and the
early months are often flagged. The blue kept months are read from the cleaned table. At D10 and D5
the dropped months look less different from the kept months, which fits their medium confidence.

**An uncut start hurts a model without recent power far more than a model with it (high confidence
for D18).** In [experiment
102](00102-simp1-simplifying-the-bg2-best-guess-before-production/result.md), D18's training rows
began with a late start at zero output. A weekly-refitted XGBoost model without the three
recent-power inputs forecast 20% of capacity in December 2025 against an actual of 75%, and its
score at D18 was 5.7 points of capacity worse than the same model with the inputs. With the start
cut (training from a later date), the difference at D18 fell to -0.03 points. The cost of removing
the inputs across the 16 Primaries fell from 0.710 to 0.361 points. Applies to experiments, and to
any comparison of a model with and without recent power. A comparison that cuts the start for one
arm must cut it for every arm.

**Train D15 and D18 only on rows from 2025-03-01 on (medium confidence, provisional).** On the
monthly XGBoost demand model, this cut lowered the days 1 to 10 CRPS by 1.3% at D15 and 1.2% at D18
against training on every row, and was lower in all 4 scored months at D15 and 3 of 6 at D18
([experiment 399](00399-xgboost-short-history-start-cut-d15-d18/result.md), 2026-01 to 2026-06).
A longer cut is not safe: dropping 6 months raised D18's CRPS by 7.2%. Removing readings within
0.009 MW of zero does not help, because at D15 most of them are real crossings of zero. Applies to
experiments and to production. A cut does not fix D15's level error (median forecast 16 to 21
points of capacity too low).

## Decide which rows are demand

**Use a Primary metered in MVA for demand only on dark rows (high confidence).** An MVA reading
cannot show reverse flow, so the solar output behind the Primary reads as demand in daylight. A
filter that keeps rows with irradiance below 100 W/m² still keeps rows with solar output, because
the filter admits irradiance above 1 W/m². After the start cuts, the dark rows leave 2.4 to 3.3
site-years per MVA Primary with the 2020 lockdown kept, 2.3 to 2.7 with the fixed lockdown window
removed, and 0.9 to 1.0 in 2023-07 to 2025-06. Applies to experiments. Evidence: [experiment
103](00103-differentiable-physics-1-data-look/result.md).

![Two summer weeks of half-hourly power at an MVA-only Primary, with dark half-hours in
blue](data-processing/figure_2_dark_rows.svg)

**Figure 2 shows that the daylight half-hours at an MVA-only Primary carry a solar dip that the dark
half-hours lack.** The grey daylight half-hours sit in the middle of each day, where embedded solar
output reduces the net flow and the apparent power cannot show its sign. The blue dark half-hours
form the smooth evening and night curve that holds demand alone. The figure draws one Primary (D2)
for two weeks of July 2025.

**Do not let a loss on the absolute value of a latent power set the sign of the latent power
(medium confidence, provisional).** A folded loss cannot tell a latent power from its negative, so
the sign follows the start of the fit. At six signed-MW Primaries with no injected solar, a folded
XGBoost model still reported negative power at sunny midday on 41% to 97% of half-hours. Applies to
experiments. Evidence: [experiment
387](00387-xgboost-folded-latent-loss-at-mva-only-primaries/result.md). The readings at D12, the
Primary with known reverse flow, do not reach zero: the 0.1% quantile of its training readings is
4.3 points of effective capacity.

**Do not treat grid supply points or bulk supply points as clean demand (high confidence).** The
grid supply points are dominated by generation: D1 is below 5 points of capacity on 75% of nights.
The bulk supply points sum the trial Primaries: D17 reverses flow on 51% of May to August days at
midday. Applies to experiments. Evidence: [experiment
103](00103-differentiable-physics-1-data-look/result.md).

**Screen for embedded generation with the share of negative dark half-hours (high confidence).**
Series with 26% to 82% of their dark half-hours negative carry embedded generation or an exporting
grid connection. The screen cannot work on an MVA Primary. Applies to experiments. Evidence:
[experiment 103](00103-differentiable-physics-1-data-look/result.md), figure 9.

**Count the half-hours that `substation_zero` flags before scoring a detector on a transfer.**
(Provisional.) The rule flags a reading of exactly 0 at a Primary substation, and a transformer
that was switched out read exactly 0 in the 5 transfers we checked. At the series P12 and P13, the
two transformers of one Primary substation, the rule flagged 426 half-hours inside 5 of the 6
labelled real transfers lasting more than 1 day, and the panel of residuals used to score
detectors held no readings there. The cleaned power table keeps flagged rows with their original
readings, and restoring those half-hours let the refit-offset neighbour-count detector (RO-NC)
find 4 of the 6 transfers. This applies to
experiments on switching. For production, the maintainer has to decide whether the rule should keep
a zero reading when the other transformer of the same Primary substation carries the load of the
switched-out transformer. Evidence: [experiment
132](00132-ro-nc-rescored-with-p12-and-p13-residuals-in-2025/result.md). Confidence: medium, from 5
transfers at one Primary substation.

**The list of `substation_zero` half-hours in the backtest's ground-truth file starts on 2025-11-01,
so an earlier winter cannot drop them (provisional; low confidence).** The file
`ground_truth_primaries.parquet` of the backtest folder holds 23 distinct flagged half-hours,
between 2025-11-10 and 2026-03-05, and no row before 2025-11-01. A score of an earlier winter
therefore cannot drop the half-hours that the rule flags. A score of winter 2024-25 on the same
cleaned power counts 0 dropped half-hours. Whether that winter holds any `substation_zero` reading
was not checked. Applies to experiments that score a replicate winter. Evidence: [experiment
752](00752-temperature-history-features-for-primary-demand-in-cold-snaps/result.md), the replicate
refits 2024-12 to 2025-03.

**A reference number printed before the scorers run can count rows that the scorers later drop,
because a baseline forecast is not finite there (provisional; low confidence).** In experiment 699,
24,060 forecast rows at series 12 and 13 (valid times from 2025-12-01 to 2026-03-14) were in the
plan's reference table and not in the first scored run, so the reference mean absolute error (MAE)
of the no-injection arm fell from 7.169 to 7.124. The audit found that the climatology baseline is
not finite on exactly those rows, because the two series have under a year of cleaned history, and
a row is scored only when every arm and baseline has a finite forecast for it. Print the scored-row
count with every reference number, and check that count at the first scoring run. Pinning the
cleaned power table's Delta version and a hash of its dropped rows in `inputs.sha256` is cheap, but
it did not explain this drop. Evidence: [experiment
699](00699-injection-in-every-training-stage-of-the-candidate-demand-network/result.md).
Confidence: low, from one run.

**Count the readings that cleaning drops against the file of flagged half-hours, and not against
the cleaned input (provisional).** *Applies to: experiments.* A scorer that counts the half-hours
with a raw reading in the cleaned input and no cleaned truth prints 0, because the flagged
half-hours are already absent from the cleaned input. In experiment 760 the printed count was 0 at
every fold, while `substation_zero` flags 855 half-hours of series 28 (121 in 2025-01, 92 in
2025-04, 246 in 2025-08, and 396 in 2025-09) and 1 of series 27 from 2024-01-01. The score was
unaffected. Evidence: [experiment 760](00760-gsp-extended-folds-arm-r-family/result.md). Confidence:
high for the counts, from one audit.

**Expect missing days in series 28's cleaned power in 2025-08 and 2025-09 (provisional).**
*Applies to: experiments.* The cleaned table has no row at all for 393 half-hours in 2025-08 and
441 in 2025-09, 21 whole days from 2025-08-20, beyond the flagged half-hours. The scored rows at
series 28 fall to 7,208 in 2025-08 and 13,120 in 2025-09, against about 20,000 in a full month.
Series 27 was not checked. Evidence: [experiment
760](00760-gsp-extended-folds-arm-r-family/result.md), the audit of the scored row counts.
Confidence: high for series 28.

**Treat an isolated zero reading between readings of 43 to 59% of effective capacity as missing
(provisional; low confidence).** The cached power readings hold 6 half-hours of exactly 0.0 MW at
two Primary substations, D9 (5 half-hours) and D16 (1 half-hour). The zeros look like telemetry
dropping out. A scorer that keeps them adds about 42 points of capacity to the error of each
affected forecast row. Experiment 87 stored these actuals as missing, and experiment 379 scored
them. The signed-MW six's CRPS then moved by about 0.002 points. Applies to experiments. For
production, the maintainer has to decide whether the rule applies. Evidence: [experiment
379](00379-bg2-components-all-16-primaries-to-14-days/result.md). Confidence: low, from 6
half-hours at two Primary substations.

## Unlabelled jumps

**Before reading flow on two substations with no interconnection (a placebo pair) as a fault of a
method, check whether either substation has unlabelled jumps (low confidence).** In experiment 131's
replicate year (2024-25), the edge-flow fit with a drift term put 4.27 MW-days a year on D16 and
D10. Of those, 1.58 lie inside the two D10 windows described under "Expect D10 to carry unlabelled
jumps" below. Applies to experiments. Evidence: [experiment
131](00131-differentiable-physics-nra-edge-flows-drift-term/result.md).

**Do not train a learned load-shift score with every real candidate as a negative and then score
it on the months it trained on (medium confidence).** Real load shifts that start in the training
months are then taught as negatives: the score trained that way found 0 of the 15 logged load
shifts that start in training months, against 7 for the same score with logged and labelled spans
removed from its negatives. In the 20 load shifts that start in other months both found 13
(post hoc, [experiment 302](00302-lsc-learned-score-without-nged-labels/result.md)). Applies to
experiments; provisional.

**At D8 only, no gain was found from removing the gas engine's output from the training target and
adding a calendar average of the engine back at forecast time (low confidence, provisional).** In
experiment 695, the CRPS (continuous ranked probability score, smaller is better) of the cleaned arm
minus the raw arm's was +0.117 points of capacity, with a 98.3% interval from -0.070 to +0.412 that
includes zero. A post hoc interval that averages the seeds first is +0.036 to +0.245. That reading
is over all rows, and is suggestive because it bootstraps only 8 months. The pair is not worth
porting for D8. A point of capacity is one percentage point of D8's effective capacity of 10.379
MVA. Applies to experiments on D8's forecast. Evidence: [experiment
695](00695-gas-engine-state-tracker-part-2-cleaned-target-and-climatology-add-back/result.md), D8
only, 8 monthly refits from 2025-11 to 2026-06.

**Score every arm of a comparison against one read of the cleaned-power table, and check a stored
forecast on the rows that its own experiment scored (medium confidence, provisional).** The
production pipeline rewrites the cleaned-power table every 6 hours. The table now drops D15's
readings before 2025-05-07 and D18's before 2025-03-30, with the drop reason
`initial_analogue_noise`, and experiment 677's scoring still held those readings. The climatology of
D15 and D18 then has no history for some calendar months: 4,704 rows of D18 in the origin month
2025-11 and 5,244 rows of D15 and D18 in 2026-01 that experiment 677 scored have no climatology on
the current table. Applies to experiments. Evidence: [experiment
702](00702-per-substation-versus-global-training-of-the-modular-demand-network/result.md).

## Fixed windows

**Use the fixed lockdown window, 2020-03-23 to 2021-07-19, and do not detect the window from the
data.** [Experiment 6](00006-stage1a-demand-input-feature-sweep/result.md) defines its indicator
with these dates, and the indicator lowered the error by 0.26 points of capacity on the selection
fold. A window found from the data picks up drift and solar growth as well ([experiment
103](00103-differentiable-physics-1-data-look/result.md), figure 12; medium confidence): a
drift-removed fit finds April 2020 more than 5 points low only at D11 (-26 points) and D10 (-7
points), and August 2020 to September 2021 sits 5 to 17 points above the fit at D5, D10, D11, and
D14. Applies to experiments and production.

**A dataset of dated events that ends before 2021-07-20 cannot be compared with the demand-model
fit's training rows, because the lockdown window removes every earlier row from training.** The
feed-in tariff register, a list of small solar installations, ends on 2021-03-24, so none of its
dates falls in a month on which the fit trains ([experiment
215](00215-dp-pv-step-scan-real-series-register-match/result.md)). Applies to experiments.

**Check how many days of training rows a demand-model fit kept after the lockdown window is removed,
and flag a fit with fewer than 180 days (provisional; medium confidence).** Leaving the lockdown
window out of training left Christmas 2020-21 fits with 51 to 143 days of rows. Every substation's
Christmas 2021-22 fit had the same 104 summer days and no winter, and D9's 2023-24 fit had 31 days.
The fits with under 180 days scored 1.38 to 1.91 times their ordinary-weekday error pooled over
substations at Christmas, and D9 alone scored 5.6 times, where fits with at least 180 days scored
0.97 to 1.22 times ([experiment 173](00173-dp-christmas-more-years-and-sites/result.md); the 180-day
threshold was chosen after the scores were read, and thresholds of 90 and 270 days gave the same
picture for 2022-23 onwards). The Kalman filter and recipe R in that experiment do not repair a fit
that saw little or no winter. Applies to experiments and production.

**Give the series that changed regime an individual start date or a flag (medium confidence).** D8
weekday daytime demand falls from about 9 MW to about 3 MW between 2023-10 and 2025. D12 switches
between a high-night and a low-night regime. D5 shows a flat midday floor since 2022. Month-mean
steps of over three monthly standard deviations occur at D6 (a drop of 218 MW in 2023-07) and D11
(2020-04). D15 has a level step from the week of 2026-03-09, from about -0.8 MW to about +0.5 MW,
and D18 has a level step from the week of 2026-07-06, from about 2.1 MW to about 3.4 MW.
Experiment 103 found that D18 also steps up about 1.1 MW at night around 2026-07-03, a date after
that experiment's window, which experiment 103 did not recheck. NGED's log
holds no event for either step. Leaving D15 out lowers the pooled CRPS of experiment 677's stored
neural-network forecast for March 2026 by 1.69 points of capacity, and leaving D18 out lowers the
pooled CRPS for July 2026 by 0.68. Applies to experiments. Evidence: [experiment
103](00103-differentiable-physics-1-data-look/result.md) for the step list and D8, and [experiment
702](00702-per-substation-versus-global-training-of-the-modular-demand-network/result.md) for the
steps at D15 and D18 (16 Primaries, origin months 2025-11 to 2026-10, provisional).

**Treat D8's reading as including one gas engine's output until 2023-08-15, and as excluding it
afterwards (provisional, medium confidence).** While the engine's own readings arrived, D8's
residual rose by 0.02 MW per MW of engine output, where a reading without the output would fall by 1
MW per MW.

D8's share of half-hours with a residual below -2.5 MW then stepped from 0.010 to 0.257 in the week
of 2023-08-14 and stayed between 0.10 and 0.46 in every month to January 2026. The share fell from
0.292 in January 2026 to 0.070 in March and 0.008 in April, with no matching change in the engine's
own readings, so whether the engine is visible in D8 from 2026 is unknown. Applies to experiments;
whether it applies to production awaits NGED's answer. Evidence:
[experiment
194](00194-ps1-ps5-generator-visibility-d8-analogue-break-and-price-following-census/result.md).

**Give a forecast the engine state it will have at forecast time, and train the engine term on that
same lagged state (provisional, medium confidence).** *Applies to: experiments.* D8's engine
detector gives a state for each half-hour that is built from that half-hour's own reading. A
coefficient fitted on that contemporaneous state is more than 20 times what the state of the last
settled day is worth out of sample (0.15 MW; interval -0.06 to 0.32),
so applying the contemporaneous coefficient to the lagged state makes the quantile score 10% worse.
Trained on the lagged state, the coefficient is smaller and the score is 3% better than a
model without the term ([experiment
294](00294-regime-aware-model-at-d8-engine-state-term/result.md)).

**Treat D8's reading as apparent power that folds, and do not read its steps as signed (provisional,
medium confidence).** *Applies to: experiments.* Where demand is below about 3 MVA, an engine start
appears as a rise in the reading, and where demand is above about 8 MVA it appears as a fall. A
tracker that assumes every start is a fall misses the low-demand starts. On real D8 data, a filter
that models the fold predicts held-out months better than the same filter without it in 9 of 9
months, by 51.6 log-likelihood units in total, and the two filters flag nearly the same
share of half-hours (0.268 and 0.267). The fold has no demonstrated benefit in known-answer
scores ([experiment 694](00694-gas-engine-state-tracker-part-1/result.md); D8, 2023-09 to
2025-02).

**Do not fit calendar and seasonal terms exactly (by variable projection, which solves the linear
coefficients exactly at each step) to a window of three months or shorter.** An exact
least-squares fit of a per-substation model with holiday, tent, harmonic, and profile terms to 4
weeks or 3 months of data extrapolates those terms badly: the per-site fits scored 70.6 and 48.4
points at the five decision substations, against 15.1 and 5.5 for the gradient fits that stop
before convergence. No window between 3 months and 2 years was tested. The pooled model with its
interaction network failed the same way on four days of the scored year, where an exact fit with
weak penalties forecast up to 280 points too high ([experiment
112](00112-differentiable-physics-vp-variable-projection-fit-of-pooled-model/result.md); medium
confidence; provisional). Applies to experiments.

**Treat a heating threshold above a substation's highest temperature, and any per-site threshold
of a pooled model, as unidentified.** Above the highest temperature the heating hinge is always on,
and the deviation absorbs a shift, so only the prior sets the threshold; at real noise (standard
deviation 5 points) a synthetic fleet with a 14 degree threshold was recovered to 2.7 to 5.7 degrees
with the interaction network off or on ([experiment
112](00112-differentiable-physics-vp-variable-projection-fit-of-pooled-model/result.md); medium
confidence; provisional). Applies to experiments.

## Drift in demand over the years

**Do not assume that one level shift removes drift, because drift differs by series and by hour
band.** In 12 of 13 series some band moves by at least 1 point of capacity a year. From April to
September the pooled slope is -1.30 points a year at midday (95% interval -2.32 to -0.92), -0.88 in
the evening, and +0.69 at night. The all-hours slope is +0.04 because series drift in both
directions ([experiment 92](00092-lv0-drift-diagnostics-on-stored-predictions-demand/result.md)).
Subtracting a trailing 365-day level removed 42% of the old training year's penalty only when the
largest series was included, and none of the penalty without that series ([experiment
93](00093-age1-old-training-year-after-level-normalisation-demand/result.md)). Applies to
experiments and production. Scope: 13 Primary series with at least 24 months of data.

**Do not expect an older training year to become usable by matching its weather product.** Changing
the weather product from 18 km to 9 km grid spacing does not explain why an old training year scores
worse than a recent one ([experiment
95](00095-age2-old-year-penalty-with-the-same-weather-product-demand/result.md)). Applies to
experiments and production.

**Allow for a demand drop shared across sites in season-year 2022 (medium confidence).** Evening
demand fell by 7 to 10 points and night demand by 2 to 7 points of capacity at D10, D11, and D5
against season-year 2021, and recovered partly by 2025 at D5 and D11 but not at D10, probably after
the rise in energy prices. Evidence: [experiment
103](00103-differentiable-physics-1-data-look/result.md), the season-year means in `report.txt`. A
model trained across years can read the drop as a trend. Applies to experiments.

**Expect monthly night demand to move together across the long-history Primaries, and expect the
winter heating slope of night power not to drift (medium confidence).** Winter heating slopes of
night power show no detectable drift between the first and last winter at the long-history sites.
Monthly levels move together across sites, with a mean pairwise correlation of 0.56 at night and
0.47 in the evening after the seasonal cycle is removed ([experiment
103](00103-differentiable-physics-1-data-look/result.md), figure 8). Applies to experiments, before
pooling sites.

![Monthly mean night power at 5 long-history Primaries, as a percentage of each series' own
mean](data-processing/figure_3_shared_level.svg)

**Figure 3 shows the same seasonal swing at all 5 long-history Primaries, with D10 swinging
furthest.** The grey band is the fixed lockdown window. The figure does not isolate the shared
month-to-month level that the correlations above describe, because the seasonal cycle dominates the
figure.

**Centre the residual quantiles of a replica fit before adding them to a forecast's mean.** The raw
quantiles carry the replica year's mean bias, so adding them shifts every quantile of the scored
year by that bias. In experiment 104 the shift moved the median forecast by -21.3 to +3.6 points at
the six long-history Primaries and reversed the sign of two contrasts (all years against 12 months,
and drift against no drift)
([experiment 104](00104-differentiable-physics-2-simple-structural-model/result.md), Correction).
Applies to experiments and to production. Confidence: high, because the centred and uncentred sets
differ only in this shift.

**For the convex demand model, tie a joint fit through a level-tracking filter to the two-stage
coefficients (provisional).** In a fit that minimises the error after a Kalman filter that tracks a
level, the filter absorbs a constant shift of each slow term (the weekly profile, the tent, and the
harmonics), so the loss leaves those terms to the penalty alone. The untied joint fit's weekly
profile moved by a median of 19 points of capacity (up to 95) when the training cut-off moved back
by 7 days, against 1 point for the two-stage fit, and its quantile score at 12 to 36 hours was 5.4
points of capacity worse ([experiment
135](00135-differentiable-physics-n10-joint-kalman-and-demand-fit/result.md)). A ridge tie to the
two-stage coefficients cut the weekly-profile movement to 1 point and left the score within 0.013
points of the two-stage fit. Applies to experiments. Evidence: five decision substations, the scored
year, one model family. Confidence: medium, because the explanation was not tested by a variant of
the loss.

**Give a capacity increment only to a season-year with enough training rows (provisional).** A fit
whose cut is 2024-07-01 includes the half-hour that ends exactly at the cut, which belongs to
season-year 2024, so that season-year has only 2 rows at D5. A free capacity increment for those 2
rows reached -56 points in an unconstrained fit. The N5 scripts drop any season-year with fewer than
1,000 training rows from the capacity columns, so the rows count towards the previous season-year's
capacity ([experiment
113](00113-differentiable-physics-n5-convex-identification-at-realistic-noise/result.md)). Applies
to experiments that fit the convex model's capacity. Evidence: D5 at the 2024-07-01 cut. Confidence:
high.

## Timestamps and availability

**Treat ERA5 as available about 5 days after the event, so ERA5 at lag times is a ceiling and not an
input that a live service can have.** ERA5 is the European Centre for Medium-Range Weather Forecasts
(ECMWF) estimate of past weather. Name the weather source used at lag times in every write-up.
Applies to experiments. Evidence: [experiment 37](00037-switching-first-look/result.md) and
[experiment 38](00038-switching-mask-value/result.md) both state the delay and call their numbers
retrospective.

**Do not score a fold whose forecast windows run past 2026-10-31 on ERA5 weather (provisional).**
*Applies to: experiments.* The stored ERA5 table ends on 2026-10-31, so history rows and target
weather at later dates are missing. [Experiment
756](00756-gsp-msa-level-following-arms-part-1/result.md) dropped its 2026-10 fold for this reason.
The evidence is the stored table at the time of the experiment. The confidence is high, and the
entry is provisional until the experiment has had its reviews.

**Treat an ECMWF ensemble run as usable 9 hours after its `init_time`, and derive
`power_fcst_init_time` from the run.** The constant `NWP_PUBLICATION_DELAY_HOURS` in
`packages/ml_core/src/ml_core/features/_nwp.py` is 9. A 00Z run reaches our disk at about 10:30 UTC,
which is 10.5 hours after its `init_time`, so the 9 hours is not the time the run arrives. The delay
is the earliest usable time of a slot: any delay above 6 hours and up to 12 hours selects the same
run at each of the four 6-hourly slots, and 9 hours gives each slot the run that a healthy ingest
has landed by that slot. Bulk-mode training uses the same constant to derive `power_fcst_init_time`,
so changing the constant changes the training features. A replay of a past `init_time` must apply
the delay, because joining a run that landed afterwards is lookahead bias. Applies to experiments
and production. Source: the constant's docstring in that file.

**Move ENTSO-E's actual load for France one hour earlier from 21 July to 31 October 2023, and set
20 July and 31 October 2023 to null (provisional; high confidence).** *Applies to: experiments.*
ENTSO-E's actual total load for France is stamped one hour late in that window: the hourly changes
of the load match éCO2mix's consolidated consumption 4 to 5 times better one hour later (a mean
absolute difference of about 250 MW, against 1,000 to 1,500 MW unshifted). A month-by-month lag
survey against éCO2mix found the window, and after the shift the survey flags none of 140 months
([experiment 778](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md),
`ENTSOE_LOAD_ONE_HOUR_LATE` in its settings). The same correction applies to February and March
2024, as the France December 2026 study found. Run the survey on any new year of ENTSO-E load
before training on it. The entry is provisional until the experiment has had its reviews.

**Join power and CAMS timestamps on `(time - 1 µs).truncate("1h") + 1h` (medium to high
confidence).** A power timestamp marks the end of its half-hour, and a CAMS timestamp marks the end
of its hour. A naive join on equal timestamps drops or misassigns half the rows, and shifting the
join by 30 minutes earlier weakens the correlation between hourly power and irradiance by 0.04
([experiment 103](00103-differentiable-physics-1-data-look/result.md), figure 10). Applies to
experiments and production.

**Average the two 15-minute CAMS rows that end in a half-hour, and multiply a 15-minute energy by 4
to get watts per square metre (medium confidence, provisional).** A 15-minute CAMS timestamp marks
the end of its quarter-hour, and the product's values are energy in watt-hours per square metre.
The half-hour ending at `t` takes the mean of the rows stamped `t - 15 min` and `t`. The rebuilt
analysis inputs have no night-time irradiance and line up with the sun's elevation at a shift of 0
half-hours. Irradiance up to 0.03 W/m² remains at sun elevations between -3 and -2 degrees, so a
night-time check needs a threshold below -3 degrees
([experiment 795](00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/result.md)).
Applies to experiments and production. The entry is provisional until the experiment has had its
reviews.

**Do not shift power timestamps: the `time` column of the cleaned power table marks the end of the
half-hour (high confidence that no 30-minute error exists).** Power timestamps show no 30-minute
error on either side of NGED's fix of 2026-03-26 08:30 UTC, and the ingest's correction of the
earlier late stamps goes the right way by the right amount. The test used clear days and the change
in net power against a sun-height predictor at sunrise and sunset, with an offset search from -120
to +120 minutes and 95% intervals from resampling days, on the aggregate of the 6 metered solar
farms. Before the fix, the corrected stamps read 0.9 minutes late (series from -0.2 to +2.9), so the
raw feed was about 31 minutes late and the 30-minute ingest correction is right to within about 3
minutes. After the fix, from April to 2026-09-10, the median is +4.7 minutes (+1.5 to +13.3). The
same months before the fix read +2.0 (-3.3 to +5.4), so the two sides do not differ. Primaries
metered in MW are a weaker test, because demand ramps bias the fit: only D5 and D18 gave usable fits
(+7 to +18 minutes). A correlation-peak test on summer middays is uninformative, because the
correlation is flat near -0.18 with peaks at +/-60 to 90 minutes, so use sunrise and sunset ramps on
clear days ([experiment 103](00103-differentiable-physics-1-data-look/result.md), figure 13).
Applies to experiments and production. Scope: all power series, 2019 to 2026. The limits are that
the metered solar farms lie within one 25 km area, the side after the fix has under 50 clear days,
and the only known-answer check is the 30-minute sign test.

**Assume a power reading reaches the forecast 3.5 hours after the half-hour it covers, and treat the
number as an assumption.** The recent-level filter of [experiment
106](00106-differentiable-physics-4-all-years-drift-and-recent-level/result.md) sees only the
residuals whose half-hour ended at least 3.5 hours before the 09:00 UTC initialisation, the delay
that experiments 87 and 104 use for lagged power (3 hours plus the half-hour a reading covers). No
experiment has measured the delay of the live telemetry. Readings 0 hours old instead of 3.5 lowered
the score by 0.035 points (95% interval -0.060 to -0.016). Readings 9 hours old raised it by 0.026
(0.000 to 0.046), and readings 24 hours old raised it by 0.099 (0.059 to 0.142), on five Primaries
in the scored year. [Experiment
115](00115-differentiable-physics-w1-diurnal-shape-state-on-ens/result.md) repeated the sweep on
ensemble weather at day D+1 (scored year, five Primaries, difference of mean scores without an
interval): readings 0 hours old lowered the score by 0.016 points, readings 24 hours old raised it
by 0.088, and readings 33 hours old raised it by 0.120. Applies to experiments and production.
Provisional: the delay was not measured on live telemetry. Confidence: low for the delay, medium for
the size of its effect.

**Read a grid supply point's power at the 3.5-hour delay when the neural network can use it, and
know that the axial-attention network (the MSA) keeps a 24-hour delay (provisional).** *Applies to:
experiments and production.* Experiment 669 treats the two GSPs' readings as available 3.5 hours
after the half-hour they cover, which is arm R's delay. The MSA of experiment 713 hides the newest
48 half-hours (`POWER_CAP_STEPS`), so its newest reading is 24 hours old at the 09:00 UTC origin.
[Experiment 756](00756-gsp-msa-level-following-arms-part-1/result.md) kept the 24-hour delay, so its
comparison with arm R is a comparison of the MSA as it stands. The Opus audit found that the MSA
loses to arm R at lead days 7 to 14 by 0.31 and 0.39 points (an audit figure that no committed
script prints). The evidence is the two GSPs, 2025-11 to 2026-06. The confidence is low for any
effect of the delay, because no experiment has run the MSA at 3.5 hours.

**When power readings are missing, let the Kalman filter coast and widen the quantile bands; do not
fall back to the convex demand model with no correction (provisional, low to medium confidence).**
Coasting means running the Kalman filter, which estimates the recent error of the demand model's
forecast, without feeding it new readings, so its short-lived error component decays and its
slowly varying error component holds steady. After injected gaps of 3 to 72 hours, coasting
scored 0.245 to 0.439 points of quantile score better (in percent of effective capacity, lower is
better) than the demand model with no correction, over leads of 0.5 to 168 hours. Widening each
quantile's offset from the mean by the filter's variance growth since the last reading reduced the
share of readings below the predicted 5% quantile from 7.7% to 5.5% after a 24-hour gap (the target
is 5%), without worsening the quantile score. The data could not show whether, after about 72
hours, it would be better to drop the filter but keep the winter night offset and recipe R. Applies
to production. Evidence: [experiment
205](00205-dp-gamk-gap-robustness-coast-or-frozen-gam/result.md), at five Primary substations (up
to 56 injected gaps each, made by hiding readings in clean data).

**Move every power-derived stamp to the start of its half-hour before joining a price or converting
to local time (provisional, high confidence).** A power stamp marks the end of the half-hour, and
the Elexon system price stamp marks the start. A join on equal stamps pairs each power reading with
the following half-hour's price. Applies to experiments that join power to a price, and to
production. Evidence: [experiment
697](00697-gas-engine-state-tracker-part-4-running-patterns/result.md). Its audit reproduces the
shares of half-hours in each fifth of the system price that [experiment
194](00194-ps1-ps5-generator-visibility-d8-analogue-break-and-price-following-census/result.md)
reports (0.089 to 0.259) only with the end-stamp join. With the start-stamp join the shares are
0.057 to 0.281. The check used one engine record of 44 days.

**Use the Elexon Market Index Data from the APX provider (`APXMIDP`) as the within-day price, and
never call it the day-ahead price (provisional, medium confidence).** The N2EX provider returns 0.00
in 2023. Treat the 20 half-hours of the APX index that carry price 0 with volume 0 as missing.
NESO's stored day-ahead price is the N2EX hourly price, and the two series differ by a median
absolute difference of 7.42 pounds per MWh over 14,540 overlapping half-hours. Applies to
experiments. Evidence: [experiment
697](00697-gas-engine-state-tracker-part-4-running-patterns/result.md) (2023-06 to 2026-06).

**Leave a gap in an open signal as a gap, and never fill it (provisional).** Experiment 697
downloaded Elexon's indicated imbalance forecast (one vintage a day, 41,028 rows, from 2023-06),
system warnings, NESO's day-ahead demand forecast and historic demand, Elexon's transmission wind
(2023-06 to 2024-06, filling the gap before the held wind table, which starts in 2024-07), the
Carbon Intensity API, and the gov.uk bank holidays. Each download prints its coverage in the
experiment's `printed/signals_download.txt`.

**Label PV_Live by the end of the half-hour: use `datetime_gmt` as it is, or add 30 minutes to
the market download's `time` column, which holds the start, and use its values only as a training
target dated at least 3 days before the refit (provisional).** *Applies to: experiments.* PV_Live's
`datetime_gmt` is the end of the half-hour, and the download's `time` column is that value minus 30
minutes. [Experiment
753](00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/result.md) added 30 minutes to
`time`, and checked that the +30-minute shift correlates with experiment 749's end-labelled file
better than a shift of 0 or +60 minutes. PV_Live is revised after publication, so a label for the
last days before a refit is not yet final. Experiment 753 kept only labels dated at least 3 days
before each refit, and used them as a pre-training target only. The 3-day cutoff does not cover
later revisions: the download holds PV_Live's latest revisions, dated from 2026-05-09
(`updated_at`), so a fold refitted before that date was trained on revisions made after its refit.
The evidence is two grid supply points, 2025-11 to 2026-10. The confidence is medium.

**Expect a few missing half-hours in the PV_Live download, and check coverage per stage 2 window
before feeding it to a network (provisional).** *Applies to: experiments.* In the download for
`gsp_id` 24 and 298, each window of 730 days before a refit is complete for the refits from
2025-11 to 2026-04, misses 4 half-hours before 2026-05, and misses 7 before 2026-06. The check
tolerates a missing share of 0.001 and lists counts, not times, so a user who needs the times must
list them. The data run to 2026-10-14 23:30 UTC. Evidence: [experiment
756](00756-gsp-msa-level-following-arms-part-1/result.md), the two GSPs. The confidence is
medium, and the entry is provisional until the experiment has had its reviews.

**Expect PV_Live's national and 14 licence-area series to be complete from 2020-10 to 2026-05, to
carry an `updated_at` that cannot date their revisions, and not to add up to the national series (provisional).**
*Applies to: experiments.* The download of [experiment
802](00802-national-demand-gb-part-2b-pvlive-oracle/result.md) has all 99,312 half-hours of each of
the 15 series, with no duplicate key and no negative or night-time (22:00 to 02:59 UTC) value. Every
`updated_at` lies in one minute of 2026-11-23, so the column does not date each value's revision.
The sum of the 14 licence areas has a median of 1.025 times the national series, and ranges from
0.38 to 1.57, so use each area's own series and do not rescale the national value. The confidence is
medium, and the entry is provisional until the experiment has had its reviews.

**Rescore a December check on the live observed power, and cut valid time at the last valid time of
the check it reproduces (provisional).** *Applies to: experiments.* The December input tables of
[experiment 812](00812-solar-farm-nn-v1-bundle-2026-12/result.md) hold `actual` only up to
2026-12-13 15:30 UTC, the day they were built, so 9,017 rows score instead of the 9,801 rows over 14
valid days that experiment 812 published. Experiment 812's own scorer reads the live observed power,
so a rerun a few days later scores 11,030 rows over 15 valid days. Joining the live power and
cutting valid time at 2026-12-14 14:00 UTC reproduces 9,801 rows and the published 96.449% inside
the band and 1.888% below q01 ([experiment
813](00813-solar-farm-nn-missing-weather-training/result.md)). The confidence is high, and the entry
is provisional until the experiment has had its reviews.

## Weather products

**Find a grid supply point's (GSP's) region in NESO's boundary map or Sheffield Solar's PV_Live by
the region's code (`BICF_1`, `WALP_B`), never by the GSP's map point.** *Applies to: experiments and
production.* Bicker Fen 132kV (series 28) is region `BICF_1` (PV_Live `gsp_id` 24), and the NGED
side of Walpole 132kV (series 27) is `WALP_B` (PV_Live `gsp_id` 298). Neither GSP's map point lies
inside its own region: Walpole's lies in `WALP_1`, the side UK Power Networks serves, and Bicker
Fen's lies in `WALP_B`. Each NESO region holds 99.8% of the areas of the Primaries its GSP feeds
([experiment 749](00749-gsp-weather-over-the-served-area/result.md)). The evidence is NESO's GSP
Regions 20260209 at the two GSPs. The confidence is high, and the entry is provisional until the
experiment has had its reviews.

**Do not expect an ECMWF ENS average over a GSP's region to differ from the ENS grid cell over the
GSP's map point.** *Applies to: experiments.* Over regions of about 1,900 square km, the midday
shortwave anomaly (09:00 to 15:30 UTC, daily and seasonal cycle removed) averaged over the region
correlated 0.995 to 0.999 with that cell 16 to 26 km away, on every lead day ([experiment
749](00749-gsp-weather-over-the-served-area/result.md)). The evidence is the two GSPs, 2025-11 to
2026-06. The confidence is medium, and the entry is provisional
until the experiment has had its reviews.

**Keep experiment 633's gap at 2025-07-01 in the grid supply point training matrices, or fill it
for every arm (provisional).** *Applies to: experiments.* Experiment 633's stored training rows
hold no row with an origin before 2025-07-01 and a valid time after it (5,055 rows at D1 and 5,042
at D6 are missing). Arm R in experiments 750 and 751 trained without them, so experiment 760 kept
the gap to reproduce experiment 750 to 4.3e-5 of capacity. A comparison against those arms must
keep the gap too. Evidence: [experiment 760](00760-gsp-extended-folds-arm-r-family/result.md).
Confidence: high for the counts.

**Check how many months of ENS a grid supply point fold's stage 2 saw before comparing a longer ENS
history (provisional).** *Applies to: experiments.* Experiment 633's short ENS cache starts with the
2024-04-01 run, so folds 2025-11 to 2026-03 of experiment 750 trained stages 2 and 3 on 14 to 23
months of ENS, whereas experiment 751's long cache starts on 2020-10-15. A control with fewer months
may exaggerate the gain of a longer history: on experiment 751's 8 months the gain was 0.160 points
of CRPS instead of 0.342 when the control read the full 730 days. Evidence: [experiment
760](00760-gsp-extended-folds-arm-r-family/result.md). Confidence: medium; the explanation was not
tested by refitting experiment 751's control.

**Weight an ECMWF ENS dew-point field by population or a land mask before averaging, and expect
missing values after lead 0 in a few runs (provisional; high confidence).** *Applies to:
experiments.* In the 2,249 runs at 00:00 UTC that [experiment
778](00778-national-demand-france-part-1-data-benchmarks-and-gam/result.md) downloaded for France
from dynamical.org (15 October 2020 to 11 December 2026), the dew point at lead 0 reaches
impossible values, down to -144 °C, in 62 runs, over the Alps around 46.5°N 8°E in some members.
Those cells carry zero population weight, so the population-weighted regional dew point never goes
below -19.5 °C; a plain box mean would carry the bad values. Two runs hold NaN after lead 0, where
the averaged variables should have values: 2024-09-05 (94 precipitation values) and 2026-07-13 (39
short-wave radiation and 221 precipitation values). Count the NaN values of every run after the
download, and drop or fill those values in any feature that reads them. The entry is provisional
until the experiment has had its reviews.

**Train each model on the history of the weather product that will serve it, and do not train on the
Centre for Environmental Data Analysis (CEDA) archive of the Met Office's UKV forecast and then
serve the live UKV.** UKV is the Met Office's UK Variable-resolution forecast, on a 2 km grid. The
CEDA archive and the live product are statistically different, and the archive is licensed for
non-commercial use ([experiment 53](00053-ukv-vs-ens-solar-anomaly/result.md)). Applies to
experiments and production.

**Report the share of training history cells that fall back from the ECMWF ensemble to analysis
weather, per fold (provisional).** *Applies to: experiments.* In experiment 756's 8 folds the share
at the two GSPs was 23.7% (2025-11), 19.6%, 15.3%, 11.1%, 7.2%, 3.0%, 2.5%, and 2.5% (2026-06).
The cause is not tested. In 2026-06 the share was 4.9% at Bicker Fen and 0.06% at Walpole. Fold
2025-11's contrast did not stand out from the other months. Evidence: [experiment
756](00756-gsp-msa-level-following-arms-part-1/result.md). The confidence is medium, and the entry
is provisional until the experiment has had its reviews.

**Calibrate the ECMWF ensemble's temperature and irradiance before it drives a model trained on ERA5
and CAMS, and expect shifts of up to about 2 K in temperature and 20% in irradiance (medium
confidence).** Per substation, season, lead band, and hour
band, the ensemble-mean temperature needed a shift of -1.15 to +2.05 K (mean +0.20) and the
daylight irradiance a ratio of 0.80 to 1.11 (mean 0.95) at five Primary substations, fitted on the
odd months of 2024-07 to 2025-06. Shrinking the forecast solar anomaly towards CAMS's
month-by-half-hour climatology did not help in any lead band
([experiment 111](00111-differentiable-physics-6-ens-forecast-engine-against-bg2/result.md)).
Applies to experiments, and to production if a model trained on past weather serves ensemble
forecasts.

**Drop an ensemble member that has a missing weather value from its run at that substation, and
refuse a run whose control member is incomplete (medium confidence).** Member 36 of the run of
2025-06-04 has 12 missing shortwave values at two Primaries, which would fail every half-hour of
the run at those substations; the ensemble mixture then pools the remaining 50 members' forecasts
([experiment 111](00111-differentiable-physics-6-ens-forecast-engine-against-bg2/result.md)).
Applies to experiments and production.

**Treat the ECMWF ensemble's shortwave radiation as a 6-hour mean after lead 144 hours.** *Applies
to: experiments and production.* "Lead" is the hours after the ensemble run's start time. The
ensemble store's stamps are 3-hourly up to lead 144 hours and 6-hourly from lead 150 to 360 hours,
and each downward shortwave value is a mean over the period that ends at the stamp. A pipeline that
assumes 3-hour periods misplaces the daily peak after lead 144 hours
([experiment 310](00310-metered-farm-long-lead-scoring/result.md)). The evidence is a build for six
solar farms in the trial area at leads of 12 to 252 hours. The confidence is moderate, and the entry
is provisional until the experiment has had its reviews.

**Keep production's window-mean resampler for ensemble shortwave, and join it to CAMS without a time
shift.** *Applies to: experiments and production.* The experiment pipeline's half-hourly ensemble
shortwave equals production's (`ml_core.features._radiation`) to 0.0 W/m2 on 15 runs, the
window-mean time stamp agrees with CAMS values stamped at the end of the hour (best correlation at a
shift of zero, r 0.966 to 0.986 at six Primaries), and the resampler rebuilds 3-hour windows to
within 5.3% of the midday peak, against 15.5% for linear interpolation ([experiment
661](00661-pv-ens-time-resolution-shortwave-interpolation-audit-and-bias-adapter/result.md)). The
confidence is medium, and the entry is provisional until the experiment has had its reviews.

**Upsample ECMWF ENS shortwave with production's `_resample_radiation`; never spread a window's mean
by the sun's angle with a constant clear-sky index.** *Applies to: experiments, and to production,
which already follows the shortwave half of the rule; the precipitation anchoring below is untested
in production.* Holding the clear-sky index constant inside each 3-hour window, which is what the
native value times the half-hour's cosine of the zenith over the window's mean cosine does, makes
the half-hourly shortwave jump at every window edge, and a solar forecast trained on that input
jumps with it. Interpolate the window-held inputs other than shortwave in time as well: relative
humidity and surface pressure are instantaneous, so anchor each value at its stamp, and longwave and
precipitation are means over the window ending at the stamp, so anchor each value at the window's
midpoint. Production interpolates its other continuous inputs in time already, longwave by piecewise
cubic Hermite interpolation (PCHIP) through window midpoints. Production anchors precipitation at
the stamp, contrary to this rule. Production has dew point rather than relative humidity. The
evidence comes from the one-year solar backtest at the six metered solar farms, at leads up to 144
hours ([experiment 742](00742-solar-backtest-with-interpolated-cloudiness/result.md)). There, the
excess jump of the median forecast at the window edges (the jump across the edge minus the mean jump
across the neighbouring half-hours) fell by 67.0%, from 3.49 to 1.15 points of capacity, with the
upsampled shortwave alone, and by 93.5%, to 0.23 points, with the four other inputs interpolated
too. Daylight CRPS showed no measurable change: retraining on unchanged inputs moved the score by
+0.027 points of capacity, and retraining noise is about ±0.05 points at 95% confidence. The
confidence is medium for the steps and low for any change in skill, and the entry is provisional
until the experiment has had its reviews. A mean-preserving spline of the clear-sky index in place
of `_resample_radiation`, with the four other inputs still held flat, removed 42.1% of the remaining
excess, from 1.175 to 0.681 points of capacity, while its uncertainty range did not rule out a loss
of up to 0.082 points of capacity in daylight CRPS ([experiment
743](00743-solar-backtest-with-mean-preserving-spline-cloudiness/result.md); verdict `not
supported`). In these two experiments, interpolating the other inputs removed more of the excess
than changing the shortwave upsampler did. Rebuilding every input with production's own methods,
with the daylight rule set at each half-hour (arm PM30 of [experiment
745](00745-ens-interpolation-fast-path-for-shipping-models/result.md)), left the daylight CRPS
unchanged, -0.0110 [-0.0254, +0.0025] points of capacity against experiment 666's inputs, and cut
the root-mean-square edge step at the 3-hourly stamps from 3.6 to 6.5 down to +0.54 at q05 and +1.08
at q50 (no edge excess at q95). The jumps of arm PM30 still differed from those of experiment 742's
arm IX by 0.32 to 0.44 points of capacity in three 3-hourly cells, with PM30's own steps larger in
those cells, which fails the pre-registered paired gate (verdict `refuted (a)`; 30 seeds per arm,
one-year backtest, six solar farms; confidence medium). The two differences from arm IX, the
interpolation rules of the four other inputs and the per-half-hour daylight rule, were not
separated.

**Interpolate each ECMWF ENS member's 10 m and 100 m wind components by PCHIP through the stamps,
and derive wind speed and direction after.** *Applies to: experiments, and to production once it
adopts the rule; production interpolates the components linearly today.* Linear interpolation of
the components leaves a corner in the wind forecast at every stamp. In the one-year wind backtest
at the three metered wind farms ([experiment
745](00745-ens-interpolation-fast-path-for-shipping-models/result.md)), a piecewise cubic Hermite
interpolating polynomial (PCHIP) of each member's components, fitted with 20 seeds, cut the
median forecast's corner excess at the 3-hourly stamps from 0.908 to 0.124 points of capacity and
left the overall CRPS unchanged, -0.0007 [-0.0059, +0.0047] points of capacity against a margin of
0.03 (verdict `supported`). Gate a smoother input on the corner excess and on the forecast's own
step size, not on the paired jump, because the paired jump counts each removed corner as a step.
A 20-seed mean beat a 5-seed mean by +0.0043 [+0.0019, +0.0067] points of CRPS. The audit found
that dropping wind farm A or B changes the sign of the CRPS contrast, whose interval includes zero
in every case, and that no experiment has replicated the result. The confidence is medium, and the
entry is provisional until the experiment has had its reviews.

Production's other inputs have further faults, measured against rebuilt weather and real ENS
runs ([experiment 744](00744-ens-half-hourly-interpolation-against-observed-weather/result.md);
provisional; the experiment scored weather, not power). Production anchors precipitation at the
stamp, which places rain 60 minutes late at 3-hourly windows and 180 minutes late at 6-hourly
windows, and puts rain into 16.9% (3-hourly) and 28.3% (6-hourly) of the half-hours in windows where
ENS reports none. Production's longwave PCHIP through window midpoints does not keep each window's
mean: the root-mean-square window-mean error is 0.55% (3-hourly) and 0.86% (6-hourly) of the mean
native value.

**Never interpolate the dew point with a cubic spline or a modified Akima spline; use PCHIP on the
dew-point depression, or floor the depression at zero.** *Applies to: experiments and production.*
Interpolating the dew point directly with a cubic spline through the stamps puts the dew point above
the temperature in 0.58% of the half-hours of 121 real ENS forecasts, and the modified Akima spline
does so in 0.12%, where the physical limit allows 0.01%. PCHIP does not overshoot, and flooring the
interpolated depression (the temperature minus the dew point) at zero leaves no such half-hour
([experiment 744](00744-ens-half-hourly-interpolation-against-observed-weather/result.md); 31
points, 121 weekly runs; provisional). The confidence is medium, and the entry is provisional until
the experiment has had its reviews.

**Drop observations that were not known at run time when building the `manual_heuristic` and
climatology references.** *Applies to: experiments and production.* `manual_heuristic` takes the
quantiles of 13 earlier observed powers, 1 to 6 weeks and 49 to 55 weeks before the half-hour. When
the lead exceeds 7 days, the observation 1 week before the half-hour is not yet known at run time.
Drop that observation at those leads ([experiment
310](00310-metered-farm-long-lead-scoring/result.md)). The confidence is moderate, and the entry is
provisional until the experiment has had its reviews.

**Do not assume the unit PV shape rises with irradiance at low sun.** *Applies to: experiments.*
`SunGeometry.pv_shape_and_ghi` returned a unit PV shape that fell from 0.124 to 0.090 as
half-hourly irradiance rose from 150 to 227 W/m2 at an elevation of about 14 degrees, in a fake
ensemble that scaled the irradiance of one substation by 0.6 to 1.4. The response of the
T-all fit to member irradiance was therefore not monotone on 1.8% of the daylight rows with a
physical clear-sky index, all at elevations of 14 to 16 degrees
([experiment 184](00184-dp-ens-daylight-calibration/result.md)). The scored contrast did not
change when rows under 17 degrees were dropped. The confidence is moderate, and the entry is
provisional until the experiment has had its reviews.

**Build a clear-sky index from satellite irradiance with a floor on the clear-sky value and a cap
at 1.5 (medium confidence, provisional).** The ratio of the CAMS irradiance of a half-hour to the
Haurwitz clear-sky irradiance reached 10.9 near sunrise and sunset, so the index is set to 0 where
the clear-sky irradiance is below 1 W/m2 and capped at 1.5. Applies to experiments and production.
Evidence: [experiment
480](00480-xgboost-cams-columns-at-mva-only-primaries-lab-conditions/result.md), where the two
columns lowered the CRPS at all 16 Primaries in lab conditions.

**Treat satellite irradiance as unavailable for the first day of lead (high confidence).** The CAMS
radiation service publishes with about a 1-day delay, so a column built from it can describe lag
times older than a day and not the first day ahead. Applies to experiments and production.
Whole CAMS days at least 36 hours old added nothing to the demand neural network (CRPS +0.006
points at the 8 MVA-only Primaries), so the delay is a limit on the input and not only a timing
rule. Evidence: [experiment
480](00480-xgboost-cams-columns-at-mva-only-primaries-lab-conditions/result.md) and [experiment
504](00504-neural-demand-leak-free-recent-cams-irradiance-inputs/result.md).

**Read the ECMWF ensemble archive through `Nwp.scan_delta`, not through a folder-name pattern.** The
archive's partition folder names are `init_time=...T00%3A00%3A00.000000Z`, and an earlier store
named them `init_time=...%2000%3A00...`. Every script that builds a folder name takes it from
`studies.nwp_partitions`, so a later change of the name is made in one place. Applies to
experiments that rebuild ENS summaries. Evidence: [experiment
751](00751-gsp-ens-only-against-era5-cams-pretraining/result.md), whose rebuilt D1 and D6 summaries
equal experiment 633's stored summaries on the overlap.

**Check the row count of every table that a builder from experiment 666 rebuilds, because its sun
grid ends on 2026-11-17 and its callers filter the grid without raising.** *Applies to:
experiments.* A rebuild of the solar neural network's analysis-weather tables that reuses experiment
666's `sun_grid` stopped silently at 2026-11-17 05:30, with 781 new rows per farm instead of the
1,440 that 30 days of half-hours give. Move `SOLAR_GRID_END` past the last wanted stamp, and raise
unless the number of new rows equals the number of half-hours. The grid of experiment 792's ENS
builder ends on 2026-12-14 and needs the same care: the half-hours of each ENS run reach 347.5 hours
after the run, so a run on 2026-11-30 passes the grid end. Evidence: [the refresh of the solar
neural network's research inputs, experiment
808](https://github.com/openclimatefix/nged-ml-research/pull/557).

**Take the mean of the stamps at `t` and `t + 1 h` for an instantaneous ERA5 variable that you join to
an ECMWF ensemble (ENS) hourly row labelled `t` (provisional; moderate confidence).** *Applies to:
experiments.* An ENS hourly row labelled `t` is the mean of half-hour values centred on `t + 30
min`. Against the national ENS 08:00 UTC values for France from 2020-10-15 to 2024-06-30, the mean
absolute difference of the 2 m temperature was 0.685 K for the ERA5 stamp alone, 0.627 K with the
label moved back one hour, and 0.581 K for the mean of the two stamps. Keep the stamp minus one hour
for ERA5 accumulations (long-wave radiation and precipitation) and for the hourly mean of CAMS 15-minute
irradiance ([the France pre-training write-up, experiment
798](00798-france-era5-cams-pretraining-of-k1/result.md)).

## Wind farms

**Do not compute air density from the ECMWF ensemble's surface pressure for a model trained on ERA5
surface pressure (provisional, medium confidence).** *Applies to: experiments and production.* The
ensemble's surface pressure at the three metered wind farms is 0.7 to 7.0 hPa above ERA5's in the
monthly mean (about +2.7 hPa on average, because the two products use different terrain heights),
and a density column built from the ensemble pressure scored 0.049 points worse than temperature
alone (95% interval 0.015 to 0.091). Evidence: [experiment
256](00256-wind-temperature-density-shear-columns/result.md), three farms, July 2025 to June 2026.

**Drop the rows in `mask.parquet` of experiment 210 before training or scoring on the three metered
wind farms, and do not expect ERA5 wind speed alone to find idle rows (provisional, medium
confidence).** *Applies to: experiments.* The idle floor is a set of near-zero readings with
repeated values (W1 and W3 in MVA) or small negative readings (W2 in MW, down to -0.071 MW). At ERA5
100 m wind of 5 to 8 m/s, 11% to 50% of half-hours are in the idle band, and a wind-speed threshold
that keeps false drops under 5% misses 51% to 69% of idle-band half-hours out of sample. The mask
adds runs of at least 12 hours in the idle band at high ERA5 wind (suspected outages), which total
160 hours at W1, 428 at W2, and 2,742 at W3. W3's idle share at wind above 10 m/s is 6.2% over all
years and 1.5% from 2021, so its first 2 years differ from the later ones. Evidence: [experiment
210](00210-wind-idle-noise-mva-artefact/result.md), three farms, 2019-09 to 2026-09. The mask is
built on ERA5, which arrives about 5 days late, so it is for training and evaluation rows and not
for live use. Removing the mask's rows from training lowered the quantile score of both the physics
core and the XGBoost model when the weather was the 51 ensemble members (by 0.075 and 0.062 points
on the kept rows, intervals excluding zero), and worsened it by under 0.015 points when the weather
was ERA5 ([experiment 276](00276-wind-xgboost-vs-physics-gap-diagnostics/result.md), three farms,
July 2025 to June 2026).

**Treat the `low_wind_idle` flag of experiment 210's mask as an ERA5 wind rule, not as a finding
that the farm was idle (provisional, medium confidence).** *Applies to: experiments.* The flag marks
every half-hour with ERA5 100 m wind below the fitted threshold that lies outside an outage run, and
it does not look at power. Of the 9,787 flagged half-hours in the scored year, 914 (9.3%) had power
above the farm's idle band. To score idle half-hours as zero output, set the target to 0 only where
the reading is also in the idle band, and drop the `outage_suspected` half-hours. Dropping the
mask's rows raises the default's score by 0.515 points because the dropped half-hours are easy;
random drops that match the wind-speed bin give the same rise, and random drops that match only
farm, month, and hour give 0.12. Evidence: [experiment
432](00432-wind-cleaned-zero-rescore/result.md), three farms, July 2025 to June 2026.

**Do not check a wind farm's capacity from half-hours at strong ERA5 wind alone (provisional, medium
confidence).** *Applies to: experiments.* The half-hours with ERA5 100 m speed at least 2 m/s above
the speed where the fitted power curve saturates hold 0.31% (W1), 1.12% (W2), and 0.18% (W3) of
half-hours, so 28-day blocks rarely hold the 20 half-hours that a stable high quantile needs. The
ratio of observed to expected power over every half-hour at 20% of scale or more found a loss of
half the capacity within 60 days at 91% to 93% of start dates at all three farms, and a loss of a
quarter at 26% to 77%. Evidence: [experiment
341](00341-wind-capacity-steps-from-strong-wind/result.md), three farms, 2019-09 to 2026-06. The
real records show repaired episodes of 2 weeks to 3 months and no permanent step.

**Do not zero the wind forecast, or the training target, where the wind speed is below the turbines'
cut-in speed (provisional, medium confidence).** *Applies to: experiments and production.* The cut-
in speeds fitted by the physics core are 2.69 m/s (W1), 2.85 m/s (W2), and 3.38 m/s (W3). The ERA5
100 m speed falls below cut-in on 5.4% of scored half-hours, and 99.9% of those half-hours are
already in experiment 210's mask. That ERA5 rule finds only 54% of the mask's rows. The ensemble-
mean speed falls below cut-in on 0.77% of half-hours. Setting the forecast to zero on those half-
hours raised the kept-row quantile score by 0.004 points (99.67% interval 0.000 to 0.012) and raised
the score on the zeroed rows from 2.39 to 3.92, because the farms still produce small real output
there. Setting the training target to zero changed the score by 0.001 points (-0.010 to 0.012).
Evidence: [experiment 336](00336-wind-research-default-1-below-cut-in-zeroing/result.md), three
farms, July 2025 to June 2026.

**Build the ensemble hindcast member rows with the production feature engineer, and expect a table
of offsets per lead day, quantile, and farm to lower the wind forecast's quantile score
(provisional, low confidence).** *Applies to: experiments.* The production `TabularFeatureEngineer`
reproduced the stored scored-year frames of experiment 230 exactly and built 442 daily runs (April
2024 to June 2025) for the three metered wind farms in a few minutes. On the scored year, a table of
offsets fitted on those runs lowered the quantile score of the physics-core forecast by 0.60
points, and a neural head given the ensemble's wind summaries did no better. The observed power was
below the physics-core forecast's median on 31% to 40% of rows in every scored quarter and 33% in
the first hindcast quarter, so the offsets correct a stable low bias in the ensemble mixture's
median, whose cause the experiment did not identify. Evidence: [experiment
259](00259-wind-plant-plus-quantile-offset-head/result.md), three farms, July 2025 to June 2026.

**Do not fit a wind-forecast correction to the single year of ensemble hindcast runs without
checking that the speed-to-power relation of the hindcast year matches the scored year
(provisional, medium confidence).** *Applies to: experiments and production.* At the three metered
wind farms, observed power at the same ensemble-mean 100 m wind speed was higher in the scored year
(July 2025 to June 2026) than in the hindcast runs (April 2024 to June 2025) in most speed bins, and
the mean observed fraction of capacity rose from 0.20 to 0.25 at W1, from 0.25 to 0.28 at W2, and
from 0.21 to 0.25 at W3, while the ensemble-mean speed rose by 0.3 m/s. A neural adapter fitted to
the hindcast runs scored 0.21 to 1.04 points worse than the same adapter fitted to ERA5 and then
given an offset table, and an offset table fitted to the hindcast runs still helped. Evidence:
[experiment 303](00303-wind-adapter-in-production-setting/result.md), three farms, July 2025 to
June 2026; the cause of the shift is not identified. In [experiment
344](00344-wind-research-default-1-speed-dependent-offsets/result.md), a correction keyed by the
ensemble-mean wind speed and fitted to the hindcast gained 0.021 points on the kept rows (99.67%
interval -0.126 to +0.077), and the same correction fitted to January to June 2025 gained 0.146
points (-0.257 to -0.038).

**Judge a wind forecast's harm at low winds on rows grouped by the forecast-time ensemble-mean
speed, not by ERA5 speed (provisional, medium confidence).** *Applies to: experiments.* The rows
whose ERA5 100 m speed is below cut-in are chosen by the observed wind, so they collect the
half-hours where the forecast was too high, and every upward correction worsens them: a constant
shift by 0.51 points and a speed-dependent curve by 0.65 points (both fitted to January to June
2025), while the rows whose forecast speed is below cut-in improved by 0.17 points under the curve
and worsened by 0.08 under the shift. Evidence: [experiment
344](00344-wind-research-default-1-speed-dependent-offsets/result.md), three farms, July 2025 to
June 2026.

**Correct the ECMWF ensemble's 10 m and 100 m wind speeds before a wind-power model fitted to ERA5
reads them, and expect the uncorrected input to lower the median forecast by about 10 points of
capacity (provisional, medium confidence).** *Applies to: experiments and production.* At the three
metered wind farms the ensemble-mean 100 m wind was 1.0 m/s slower than ERA5's in July 2025 to June
2026 (0.7 m/s in the hindcast), growing from 0.4 m/s at days 0 to 2 to 1.3 m/s from day 7, and 1.5
m/s slower at ERA5 speeds of 8 to 12 m/s. The 10 m wind was 1.3 m/s slower at those speeds. A
physics-based wind-power model fitted to ERA5 had 52.8% of rows below its median when fed ERA5 wind
(after dropping the idle rows of experiment 210's mask), and 36.6% when fed the ensemble-mean wind.
The swap lowered the median by 10.2 points of capacity (1 point is 1% of a farm's capacity), and the
10 m and 100 m speeds each explained about 7 points alone. Evidence: [experiment
261](00261-wind-low-bias-decomposition/result.md), three farms, July 2025 to June 2026.

**Do not drop half-hours when the final physical notification exceeds metered output by more than
5% of capacity, when cleaning public wind farms' Elexon output (provisional, medium
confidence).** *Applies to: experiments.* A wind farm's physical notification is the operator's own
forecast. It correlates with metered output at only 0.7 to 0.8, and exceeds metered output in 35% of
half-hours at the median of the 40 kept farms. The rule therefore removed 20% to 83% of the kept
farms' half-hours, and kept the half-hours where the farm outproduced its forecast. Dropping only
the half-hours with a bid-offer acceptance removed 3.6% of half-hours at the median kept farm and
at most 10.4%. Evidence: [experiment 288](00288-pooled-head-on-public-wind-farms/result.md), 65
candidate Elexon wind units, of which 40 were kept, 2019-09 to 2026-06.

**Leave capacity, turbine rating, and hub height out of a correction head trained on a pool of
farms (provisional, medium confidence).** *Applies to: experiments.* Each of the 40 kept public
wind farms has a distinct combination of those three values. A head given 3 random numbers per farm
fitted the training farms as well as one given the real values. With the real values, a head
trained on four fifths of the farms scored 12.8% worse on the held-out fifth than the head trained
on all 40 farms, and beat the XGBoost forecast (R0) on 11 of 40 held-out farms. Without them, the
held-out head scored 4.4% worse and beat R0 on 24 of 40. Evidence: [experiment
288](00288-pooled-head-on-public-wind-farms/result.md), 39 Scottish and 1 English wind farms, July
2025 to June 2026. Covers the pooled correction head only.

**Score a wind-farm head on the idle half-hours before using it (provisional).** The idle half-hours
are the ones experiment 210's idle-band mask removes, where wind is near zero and the metered series
holds a reactive-power floor. Where it applies: experiments that train a head on wind-farm rows
after dropping those half-hours. Evidence: in
[experiment 324](00324-wind-farm-solar-cross-breeds-long-run/result.md), a mixture-density head
trained without the idle half-hours scored 0.27 points better than XGBoost plus the offset table on
the other half-hours and 2.1 points worse on the 10,642 idle half-hours, so on all rows the gain was
0.04 points (95% interval -0.12 to 0.05). We did not test training with the idle half-hours
included. Covers the three metered wind farms, July 2025 to June 2026. Confidence: medium.

**Do not train a wind farm with no history on public wind farms alone (provisional, low
confidence).** *Applies to: experiments.* A mixture-density network trained on 40 public onshore
wind farms (hourly ERA5 weather from 2019-09 to 2024-03, no temperature) and applied to the three
metered wind farms scored 17.7% worse at day 1 and 17.9% worse at day 2 than a network trained on
the other two metered wind farms, with equal scores from day 4. Evidence: [experiment
345](00345-pooled-solar-wind-mixture-density-network/result.md), three farms, July 2025 to June
2026, ensemble weather. The cause is untested: the public farms' target, their missing temperature,
and their different turbines are all candidates.

## Embedded solar capacity

**Hold embedded-solar capacity as one value per Primary per season-year, and do not estimate it
weekly.** In [experiment 45](00045-pvdis-4-weekly-capacity-asymmetric-l1/result.md), no pair of
penalties on the grid was both quiet on noise and responsive to a real fall. The frozen weekly fit
had a path error of 0.040 against 0.027 for the season-year constant on the semi-synthetic baseline,
and gave 0.66 false steps per Primary-year against a limit of 0.5. Refreshing the table once per
season-year captured almost all of the gain from a current capacity in [experiment
78](00078-pvdis-5-current-capacity-vintages/result.md), which lowered the quantile score by 0.018
points of capacity (98.75% interval -0.036 to -0.004, where a negative value means a lower error).
Applies to experiments and production. Scope: 8 Primaries metered in MW.

**Feed the forecast a capacity built only from data before the run, keyed by the run's date.** A
capacity fitted on all the data leaks the future. The latest week of a real-time capacity had 3.63
times the path error of the same week in the final fit ([experiment
45](00045-pvdis-4-weekly-capacity-asymmetric-l1/result.md)), so do not read the newest week as a
measurement. Applies to experiments and production.

**Mask the weeks with no usable observation, and never read them as zero capacity.** One Primary
(Mount Bridge Boston) has 198 unobserved weeks of 354, and its season-year constant falls to about 0
MW from 2023-09-04 to 2025-08-25, all in unobserved weeks ([experiment
45](00045-pvdis-4-weekly-capacity-asymmetric-l1/result.md)). Applies to any capacity table.

**Exclude the MVA-only Primaries from capacity fits.** The MVA reading folds the solar output into
positive demand, and [experiment 39](00039-pv-disaggregation-cams-injection/result.md) fitted a
negative capacity at Stickney in every year. A fit that unfolds the sign recovered capacity with a
median error of 0.09 against 0.29 for the fit that ignores the sign. The unfolding fit found the
direction of flow with a balanced accuracy of 0.78, where 0.5 is a guess, and the 75% to 87% reverse
flow at Stickney from 2021 cannot be checked without signed power ([experiment
79](00079-pvdis-7-mw-at-mva-only-primaries/result.md)). Applies to experiments. Confidence: medium.

**Drive the solar shape with CAMS irradiance, and report capacity as the 99th percentile of the
half-hourly output in AC power.** CAMS irradiance recovered an injected 99th-percentile capacity in
[experiment 39](00039-pv-disaggregation-cams-injection/result.md), and [experiment
45](00045-pvdis-4-weekly-capacity-asymmetric-l1/result.md) defines capacity the same way. Applies to
experiments and capacity tables.

**Compare each Primary's pinned capacity with a curve of irradiance fitted on the same window
before trusting it (provisional; medium-low confidence).** In [experiment
350](00350-primary-demand-capacity-free-irradiance-curve/result.md), a learned curve with no
capacity estimate scored 0.969 points better than the pinned capacity at D5 on sunny daylight
half-hours (24 to 240 hours), and 0.025 worse over the other five Primaries together. At D5 the
pinned capacity forecast demand too low by 5.9 points above 550 W/m2, against 2.8 for the curve,
which points to a pin that is too high, though the experiment did not separate that from a wrong
unit solar shape. Applies to experiments. Scope: 6 Primaries, one scored year.

**Treat Wrangle T1 and Wrangle T2 as one area for any outside solar count, and use the Primary's
polygon and not its point.** The two share one polygon, and one Primary's point lies 95 m outside
its own polygon ([experiment 45](00045-pvdis-4-weekly-capacity-asymmetric-l1/result.md)). Applies to
experiments and production.

**Flag the Primaries whose capacity is confounded, and carry the error bound of each unflagged
one.** Kirton is flagged in 6 of 7 season-years. A day-long cloud-driven load is detected in only
0.35 of simulated trials, so the bound on the capacity at the seven unflagged Primaries is 0.18 to
0.71 and not 0.10 ([experiment 40](00040-pv-capacity-error-bars/result.md)). In [experiment
39](00039-pv-disaggregation-cams-injection/result.md), 6 of the 8 Primaries passed all four
real-data checks, and the placebo-sky check failed at Wrangle T1. Applies to experiments.

**Do not fit the panel orientation mix or the ratio of direct-current to alternating-current rating
from a Primary's power, and use a fixed menu instead.** The orientation mix is not identified on
injected mixes ([experiment 73](00073-pvdis-6-orientation-mix-and-dc-ac-ratio/result.md)). A fitted
east-south-west shape lowered the held-out fit error by 1.3% in experiment 73, but gave no forecast
gain in [experiment 77](00077-pvdis-6b-fitted-solar-shape-in-arm-am/result.md), which keeps the
all-south shape. Applies to experiments.

**Shrink the forecast solar anomaly, and do not rely on the anomaly beyond about 2 days.** The
residual of the ensemble-based median has a slope of -0.42 to -0.69 on the oracle shift in every
month and hour bin ([experiment 51](00051-pvdis-3b-midday-loss-of-the-solar-term/result.md)), and
-0.771 overall in [experiment 46](00046-embedded-solar-share-of-primary-forecast-error/result.md),
so a coefficient of 1 is too large. The ensemble forecast of the solar anomaly carries skill only to
about 2 days ahead (experiment 46). Shifting the ensemble mean scored 0.129 points (0.057 to 0.212)
better than shifting each member (experiment 51). Applies to experiments, in summer daylight hours.

**Remove the logged switching, padded by 24 hours, from every capacity fit.** A transfer moves the
donor substation's solar output and looks like a capacity step ([experiment
45](00045-pvdis-4-weekly-capacity-asymmetric-l1/result.md) applies this mask). Applies to
experiments. Confidence: medium, because the write-up states the rule and does not test the rule.

**Do not treat the real-time `frozen` capacity vintage as the season-year constant.** The vintage
is experiment 45's weekly capacity estimate made with data up to each origin date. Over the weeks
that it and the hindsight season-year constant share, the two differ in every week, by a ratio of
0.30 to 1.48 in the early weeks of 2020 and 2021 and by up to about 10% in the weeks near the end of
the data ([experiment 104](00104-differentiable-physics-2-simple-structural-model/result.md)). Each
origin lists weekly capacities back to 2019-09, but the first origin is 2023-08, so a training cut
before then has no real-time capacity. Take the latest origin on or before the cut, hold its last
week afterwards, and hold the last observed value through unobserved weeks. Applies to experiments.
Scope: six MW Primaries. Confidence: high for the difference, which was measured week by week;
medium for the size near the cut, which comes from five Primaries.

**Pin the capacity in a model to the real-time vintage.** A capacity fitted together with the other
terms moves with the optimiser's starting point (experiment 105's pooled model reached different
capacities at nearly the same fit). [Experiment
106](00106-differentiable-physics-4-all-years-drift-and-recent-level/result.md) therefore takes the
weekly capacity from the latest `frozen` vintage whose origin is on or before the cut, holds the
median of the last 13 weeks up to the cut afterwards, and holds the last observed value through
unobserved weeks. The latest week's capacity has 3.63 times the path error of the final fit's
capacity for the same week ([experiment 45](00045-pvdis-4-weekly-capacity-asymmetric-l1/result.md)),
which is why the median of 13 weeks is held and not the last week. Applies to experiments. Scope:
the six MW Primaries and D18. Confidence: medium. The fitted capacity scored 0.04 points better in
the scored year and 0.16 worse in the replicate year, so the two choices are not separable on this
evidence.

**A cut before the first real-time origin uses hindsight, and the amount differs by substation.**
The first origin is 2023-08-07 at the five long-history Primaries. A cut up to 6 weeks before an
origin uses that vintage as it is (5 weeks at the tuning cut of 2023-07-01). A cut more than 6 weeks
before the first origin takes the median of the vintage's last 13 weeks and scales it back at 5% a
year, the median of 12 season-year (1 July to 30 June) increments at five Primaries. That
level is hindsight: D9 at 2024-07-01 looks 9.5 months ahead, D15 at 2025-07-01 370 days, D18 at
every cut up to the whole scored year, and every Primary at the tuning year's replica (2022-07-01)
13 months. D14's vintage stops at 2023-04-17 at every origin, so its capacity is held from then.

**Leave a substation out of a joint (pooled) fit at any cut where its pinned capacity is a late
vintage (provisional).** A hindsight capacity in one substation's target would move the fleet mean
and so every other substation's forecast. In [experiment
158](00158-dp-partly-pooled-gam-shapes-heating-and-calendar-curves/result.md), D9's capacity is a
late vintage at every cut before 2025-04, so D9 was fitted alone at those cuts and joined the fleet
from 2025-04. Applies to experiments and production. Confidence: medium; the rule follows
`studies.dp_gam_pooled`'s refusal, and no experiment measured the size of the effect.

**With the capacity pinned, a drift term absorbs an injected solar farm in the hours the farm
produces.** The morning, midday, and evening bands move, and the night band does not (0.004 to 0.011
points in experiment 106's test). Applies to experiments.

**Do not count a season-year as trained because a few half-hours of it precede the cut.** A
season-year runs from 1 July to 30 June. A training cut at 1 July 00:00 UTC leaves two night-time
half-hours of the next season-year in the training data, because local time is an hour ahead in
summer, so a model would count a whole extra season-year as trained and give it a capacity and a
centring mean from those two rows. Count a season-year as trained only when it holds enough rows
(experiment 104 uses 30 days of half-hours for centring, and any solar signal for capacity).
Applies to experiments. Confidence: high, because a test of the training rows shows it.

**Treat the ERA5 half-hourly file's :30 values as interpolated.** Each :30 value is the mean of the
hourly values either side of it, so it contains the reading from the hour after the half-hour it
labels. Treat it as interpolated, not as a separate measurement
([experiment 104](00104-differentiable-physics-2-simple-structural-model/result.md)). Applies to
experiments. Confidence: high, because the mean absolute difference from the neighbours' average is
zero.

**Do not read the PV capacity of a pooled demand model as a measurement, and do not expect a prior
to hold it near the vintages.** In the pooled differentiable-physics model, the inferred capacity of
a substation changed by up to 20 points of capacity with another start or with the network off (D5
50 or 30, D9 12 or 23, in season-year 2023), and a prior centred on the vintage with scale 5 changed
nothing, because the prior is a few nats against about 340,000 rows of data. A swap of the fitted
capacity paths among substations still worsened the summer-midday error at 6 of 6 ([experiment
105](00105-differentiable-physics-3-pooled-and-per-site-demand-model/result.md)). Applies to
experiments that fit capacity inside a demand model. Confidence: medium. A capacity profile shows
the free fit's loss is 4,563 nats above a fit with the capacities pinned at the convex model's, so
the optimiser is the weak point; why it is slow is not tested.

**Skip the solar-offset arms at D18, which has no capacity vintage before 2025-07-01.** Its first
usable data begin in February 2025, so an origin on or before the cut does not exist
([experiment 105](00105-differentiable-physics-3-pooled-and-per-site-demand-model/result.md)).
Applies to experiments. Confidence: high.

**Rebuild a new substation's effective capacity from its own rows before a model pools it in points,
and fit its solar capacity from the same rows.** A power series is divided by its effective
capacity, the 99th percentile of its absolute power over its history, and a substation with 4 weeks
of history has only that window to take the percentile from. In experiment 109 the whole-history
capacity was 1.29 to 2.04 times the capacity rebuilt from June 4-week windows, 1.09 to 1.66 times
the one rebuilt from April-to-June 3-month windows, and 0.91 to 0.98 times the one rebuilt from
January 4-week windows, so a model that pools coefficients in points sees a June substation as
larger than it is. A vintage capacity that is fitted after the cut holds the future, so a model that
reads it for a short window leaks it. The same applies to a pooled substation that holds only part
of its window (D18 in experiment 109): its scale is rebuilt from the rows it holds. Applies to
experiments that pool a substation with a short history, and to onboarding in production. Evidence:
[experiment 109](00109-differentiable-physics-n0-partially-pooled-convex-model/result.md) (scored
year, six held-out Primaries; provisional: one experiment, gate not passed under its pre-registered
definition). The rule is motivated by leakage. Pooling D18 on its whole-history scale instead moves
three contrasts by 0.03 to 0.05 points.

**Do not pool a capacity read from a vintage fitted long after the cut.** In a joint fit such a
capacity moves the fleet mean, and so every other substation's forecast. Give the substation a
capacity fitted from its own rows before the cut instead (D9 at the 2024-07-01 cut and D18 at the
2025-07-01 cut, [experiment
109](00109-differentiable-physics-n0-partially-pooled-convex-model/result.md); provisional: not
measured, and the experiment's gate did not pass under its pre-registered definition).

**Do not rely on the farm series behind a disaggregated Primary's reading.** For D8 (Marsh Lane),
the metadata table names two farms whose output was added back, and the raw power table holds 1
reading for one farm and 4,643 for the other (441 above zero, none after 2026-01-26). The notes in
the `information` field are a July 2026 snapshot, so the files carry no history of when an analogue
failed ([experiment
182](00182-switching-d8-disaggregated-farms-and-drops/result.md)).

**Clip the solar term at D5 at 60% of the held capacity (medium confidence, provisional).** D5 is
the one substation with the export-clip flag in the series table, and its sunny-daylight forecast
error against BG2 falls from +0.202 MW to +0.069 MW when the solar output the GAM subtracts from
demand is capped at 60% of the capacity held after the cut. The same clip at D10 and D16, which show
no plateau in clear-sky net power, leaves their sunny error unchanged and raises their error over
all half-hours by 0.005 to 0.006 MW, so apply it only where the limit exists. A ceiling of 100%
clips nothing. The evidence is one substation and one scored year, with the ceiling chosen on the
tuning months ([experiment 180](00180-dp-sunny-daylight-fix-d5-solar-shape/result.md); applies to
experiments and production).

**Count a solar farm's coverage over daylight half-hours only (medium confidence, provisional).**
The farm loader of experiment 405 sets every night half-hour to 0, and the stored farm file lacks
many night rows, so the share of half-hours with a reading overstates coverage. Experiment 698's
farm (letter A) had a reading (not NaN) in 0.914 of all half-hours at D8 before the engine and 0.916
at D3 in its solar era. It had a reading in only 0.859 of the daylight half-hours at both hosts. In
May to September, from 10:00 to 15:00, the share was 0.984 at D8 and 0.992 at D3. Applies to
experiments that inject or compare a farm's output. Evidence: [experiment
698](00698-gas-engine-state-tracker-part-5-does-pv-harm-the-disaggregation/result.md), from
`e00698_audit.py`, one farm of four, two spans. Fill the gap with the farm's own average for that
month and half-hour, and leave the filled half-hours out of every score.

**Use PV_Live's `capacity_mwp` only as a look-ahead bound, and follow three rules when building a
solar capacity path at a grid supply point (medium confidence, provisional).** *Applies to:
experiments and production.* First, the download holds the latest revision of PV_Live's
`capacity_mwp` (every row was updated on or after 2026-05-09), so a path built from it cannot be an
as-of input and any gain from it is an optimistic bound. Second, the 15-minute CAMS irradiance is
end-labelled and stored in Wh/m2 per 15 minutes, so multiply by 4 to get W/m2 (the maximum global
irradiance is then 913.5 W/m2, and the summer hour-of-day profile is symmetric about 12:00 UTC). A
correlation test cannot tell a start, midpoint, or end stamp apart (0.995 to 0.996), so the label
follows the file's documentation. Third, series 28's readings need the sign repair of [experiment
740](00740-gsp-retrain-after-series-28-sign-repair/result.md) (its readings were stored with the
wrong sign) before any capacity fit, because the fit reads the sign of the solar term. The evidence
is two grid supply points and 7 season-years ([experiment
755](00755-gsp-pv-capacity-three-methods-and-s-cap-test/result.md)).

**Do not treat NESO's archive of embedded solar capacity as one consistent series from 2019 to
2023 (provisional).** *Applies to: experiments and production.* The capacity column of NESO's
embedded wind and solar forecast archive holds the solar capacity flat at 13,100 MW from July 2019
to about June 2023, while NESO's restated capacity in its historic demand data rises from 12.85 to
15.9 GW over the same years. The archive's share of the restated capacity falls from 1.02 in 2019
to 0.84 in April 2023 and sits at 0.90 to 0.97 from then to May 2026, and the archive steps up by
794 MW on 18 September 2024. A model that multiplies sunshine by the archive capacity therefore
trains on an input whose scale drifts. The restated capacity is published after the fact, so
reading it at a past forecast origin is a look-ahead. The evidence is the audit of [experiment
793](00793-national-demand-gb-part-1-data-benchmarks-and-gam/result.md), which compared the two
series over July 2019 to May 2026; in its refit of September 2024 the restated capacity lowered the
GAM's midday bias by about 15%. The confidence is high for the flat stretch and medium for its
effect on a forecast.

**Score a forecast of GB national demand against Elexon's initial national demand outturn (INDO),
which NESO's day-ahead forecast tracks, not against the settlement demand (provisional).** *Applies
to: experiments.* NESO's National Demand Forecast minus INDO is +24 MW over November to March,
while NESO's forecast minus the settlement demand in NESO's historic demand data is -69 MW, because
INDO sits 93 MW below the settlement demand in those months and 3 MW above it otherwise. Scoring
against the settlement demand would add a seasonal bias to NESO's side of any comparison. The
evidence is the audit of [experiment
793](00793-national-demand-gb-part-1-data-benchmarks-and-gam/result.md), over January 2023 to May
2026. The confidence is high.

**Mask each history token of an Elexon regional series by the publication time of its newest
settlement run at the forecast origin, and give each sample its own origin (provisional).**
*Applies to: experiments and production.* Elexon's regional demand (AGV) for a grid supply point
group reaches the public about 5 to 10 days after the settlement day, so a group's newest history
days are unknown at the origin. On the 6,272 group-samples of [experiment
801](00801-national-demand-gb-part-3-msa-network/result.md) the first fully visible history day
was the sixth before the target day in 38.6%, the seventh in 14.3%, the eighth in 37.3%, and the
ninth in 4.9%, against the second in 97.1% of the 448 samples of the national series, whose INDO
is never revised. A grid that gave each region one cutoff would show regional values that a
forecaster did not yet have. The evidence is the look-ahead test of experiment 801 over January
2023 to May 2026. The confidence is high for the delay and medium for its effect on a forecast.

## Switching and the switching log

**Mask switching with the 66 hand-filtered real transfers, and with nothing else.** The transfers
run from January 2022, and the raw log holds many events too small to matter ([experiment
101](00101-ro-nc-detector-on-real-hand-filtered-switching-events/result.md), filtering the labelled
set of [experiment 41](00041-sw2-0a-labeller-gate/result.md)). Applies to experiments, and to
production once a detector runs there.

**Do not rely on a training mask for switching transfers to improve the convex GAM.** Training
the 24-month convex GAM with no mask worsened the score by 0.002 points on clean rows and 0.003
points after a logged transfer, and 476 simulated transfers worsened it by 0.009 points, because the
hand mask is at most 7% of the training half-hours ([experiment
212](00212-switching-detector-masks-in-gam-training/result.md)). Applies to experiments and
production at D5, D10, D11, D14, and D16. Confidence: moderate, with a provisional status until the
experiment's review is merged.

**Expect D10 to carry unlabelled jumps of 15 to 20 points.** D10's night-time floor rose from 25 to
45 points on 8 November 2024 and stayed high to about 1 December, and its residuals rose by 15 to 20
points from 17 November to 14 December 2025. Neither window is in the hand-filtered labels, and both
are probably unlabelled switching. Dropping the 2025 window lowered D10's scores by 0.09 to 0.53
points and moved the five-site contrasts by under 0.08 points ([experiment
104](00104-differentiable-physics-2-simple-structural-model/result.md), Correction). Masking both
windows in the quarterly refits of [experiment
107](00107-differentiable-physics-rolling-origin-history-and-tails/result.md) moved the quantile
score contrast of all years with drift minus all years without drift from -0.451 to -0.512 points
(a larger drift gain) and left every label unchanged. Applies to experiments scoring D10.
Confidence: medium, because the cause is not confirmed.

**Do not conclude that a logged closure moved no load because no detector flagged the closure.** Of
381,830 logged half-hours on 16 series, 80.5% lie in closures over 60 days that no label covers, and
only 2.6% lie inside labelled transfers of 25% or more of the receiving load ([experiment
101](00101-ro-nc-detector-on-real-hand-filtered-switching-events/result.md)). Applies to experiments
and production.

**Treat a logged closure of 2 to 6 hours as unconfirmed, and treat unexplained alarms as an upper
bound on false alarms.** An unexplained alarm is a detector alarm with no logged closure near it.
Nine one-sided confirmations of 2 to 6 hour closures appeared against about 6 on shifted logs, while
longer closures gave 28 against 0.4 ([experiment 37](00037-switching-first-look/result.md)). The log
misses real steps, so an alarm with no logged cause is not necessarily false. Applies to
experiments.

**Add the substation pair 14-25 to the interconnection list before attributing closures to the
pair.** The detector of [experiment 37](00037-switching-first-look/result.md) could not attribute
those closures. Applies to experiments and production.

**Treat the labelled set as reliable only for transfers of 25% or more of the receiving load that
last over 1 day.** Only that band reached labeller recall of 0.80 in [experiment
41](00041-sw2-0a-labeller-gate/result.md), so mark smaller, shorter, and unmetered-receiver cases as
not scored. Applies to experiments.

**Recompute `moved_share_of_receiver` from the events, and never read the stored column.** The
stored value is missing for 62 of the 81 visible events that touch a Primary series, because the
labeller wrote some series identifiers as strings and 20 events name no metered receiver
([experiment 44](00044-sw2-2-switching-share-of-best-guess-score/result.md)). Applies to
experiments.

**Report the 21 of 66 real transfers that have no metered receiver separately.** Their
receiving-load share is blank, and their megawatts are the labeller's estimate ([experiment
101](00101-ro-nc-detector-on-real-hand-filtered-switching-events/result.md)). Applies to
experiments, and to production once a detector runs there.

**Do not read the lower recall at injected transfers without a metered receiver as a property of the
detector alone.** The gap comes mostly from small injected steps: 211 of 274 such transfers step by
less than the alarm threshold ([experiment
58](00058-sw2-8b-donor-step-recut-and-stronger-veto/result.md), [experiment
55](00055-sw2-8-neighbour-veto-single-series-detector/result.md)). Applies to experiments that
inject transfers.

**Restore the missing residual readings at series 12 and 13, or count the affected events as
unobserved, before scoring on real transfers.** Of the 35 real transfers over 1 day, 6 (11.5 MW)
have no readings in the stored residual panel ([experiment
101](00101-ro-nc-detector-on-real-hand-filtered-switching-events/result.md)). Series 12 and 13 have
residuals only from 2026-02 ([experiment 37](00037-switching-first-look/result.md)). Applies to
experiments.

**Do not mask with the labels of the refit-offset neighbour-count detector (RO-NC).** RO-NC marks 9%
to 16% of half-hours per year from 2022, and masking on the labels raised the error ([experiment
89](00089-sw2-22-longest-history-nra-forecast-with-ara-lags-masked/result.md)). The detector labels
were also not shown to help on rows outside switching in [experiment
86](00086-sw2-12-detector-labels-for-nra-forecast/result.md). Applies to experiments and production.

**Do not set lagged power inside an ARA to missing.** Masking those lags raised the error by 0.409
points of capacity (98.33% interval +0.281 to +0.517) on the rows with such a lag ([experiment
89](00089-sw2-22-longest-history-nra-forecast-with-ara-lags-masked/result.md)). Applies to
experiments, for the Primary demand model.

**Do not remove the detected intervals from the history of the error correction.** The
threshold-weighted error rose 57% on half-hours outside logged switching ([experiment
38](00038-switching-mask-value/result.md)). Applies to production, with the caveat that the detector
of that experiment is an early version.

**Count overlapping detected intervals once when summing the megawatts, and end each interval when
the transfer ends.** Of the cases where the detector marked a transfer, 21% held two or more
overlapping intervals, whose megawatts were added together, and the detector kept reporting
megawatts for a median of 48 hours (90th percentile 96 hours) after a transfer ended, because it
alarmed the return step as a new transfer of opposite sign ([experiment
88](00088-sw2-21-nra-forecast-recovers-normal-arrangement-during-and-after-injected-switches/result.md)).
Applies to experiments and production.

**Expect the end of a found transfer to be known 19 to 24 hours late, and expect the detector's
score to separate poorly in the first 24 hours after an onset.** The 24-hour blocks delay the end
([experiment 43](00043-sw2-1-detector-scoreboard/result.md)). The area under the receiver operating
characteristic curve is 0.60 in the first 24 hours ([experiment
91](00091-sw2-26-calibrated-probability-of-abnormal-arrangement/result.md)). Applies to production.

**Do not suppress detector alarms near the monthly refit of the residual model.** Suppression lost
about 5% of the moved megawatts, all in the 13% of headline-band transfers that start or end within
24 hours of a refit ([experiment 71](00071-sw2-18-refit-offset-and-gap-bridging/result.md)). The
headline band is the injected transfers that move 25% to 40% of the receiving load for over 1 day.
Applies to experiments and production.

**Treat D8's multi-day drops as events, and do not read them as transfers to its metered neighbours
or expect RO-NC to find them.** D8 has 29 runs of 2 days or longer in which its power sits about 2.7
MW (range 1.2 to 5.4) below the convex demand model, 28 of them since July 2023. A metered neighbour
steps up with them at a rate not clearly above random times (8 of 29 against 0.21), and 10 of the 52
RO-NC alarms on D8 fall within 6 hours of a drop's start or end ([experiment
159](00159-switching-d8-multi-day-drops-recurrence-and-report/result.md)). Applies to experiments
and to production, for D8. The scope is one series and one residual model, the cause is unknown, the
count depends on the threshold (15 to 48 for -2.5 to -1.0 MW), and the entry is provisional until
NGED has said what moved.

**Mask the rows of every known load transfer out of the training data of a forecast that uses no
recent power.** The evidence is provisional and the confidence medium, and masking itself was not
tested. A generalised additive model (GAM) with a 24-month training window, refitted every month,
learned injected transfers of 25% of a substation's power lasting 7, 30, and 90 days as 8.5%, 19%,
and 32% of their size in the 48 hours after each transfer ended, and learned a permanent step
to one half after about 12 months ([experiment
274](00274-lsc-long-arrangement-audit-gam-refit/result.md); 10 Primary substations, 4 onset dates,
the ERA5 and CAMS estimates of past weather). No tested duration kept the bias under 0.1 points of
effective capacity (1 point is 1% of the substation's capacity). Applies to experiments and
production.

**Treat the Kalman filter's correction as undefined, not zero, before a series' first reading.** The
filter's correction of a series is exactly zero until its first reading, so the difference between
the forecast with recent power and the forecast without it is zero there too. Series 13 has no
reading for 67% of the grid and series 7 for 37%; their standard deviation of that difference
was zero until those rows were set to missing ([experiment
308](00308-lsc-two-forecast-gap-as-a-detector/result.md); 15 Primary series). Applies to experiments
and to production, for any score built on the filter's correction. Provisional until the
experiment's reviews are merged.

**Give every detector alarm a closing rule that works when no end is known, and mask the alarm to
that close.** *Applies to: experiments and any pipeline that masks detected load shifts.* An alarm
with no close masks the series to its end, so a rule such as a 14-day cap has to close the alarm.
With the cap closing the alarm, a label-free detect-and-mask pipeline scores 0.016 points of
capacity better than no mask on ordinary rows, on the 95% pinball loss
([experiment 327](00327-lsc-label-free-detect-mask-train-pipeline/result.md)). Confidence:
provisional, 15 Primaries, one record.

## Forecast tails and curtailment cost

**Count the half-hours beyond a limit before ranking forecasts on curtailment cost.** Two bulk
supply points have only 19 half-hours beyond a limit of 0.9 times their earlier maximum export,
which cannot rank forecasts ([experiment
84](00084-substation-limit-curtailment-cost-worked-example/result.md)). Applies to experiments.

**Label every curtailment cost "calibration to history, not a saving".** The experiment's headline
cost, £571,823 at a scaled limit of 0.9 times the maximum, is a calibration to history and not a
saving ([experiment 84](00084-substation-limit-curtailment-cost-worked-example/result.md)). Applies
to experiments.

**Read tail coverage month by month, and expect the coverage to swing.** The q95 tail coverage of
the stored best-guess quantiles at Primaries swung from 0.88 to 0.97 across months, and a
recalibration fitted on earlier months did not move coverage by more than its own interval
([experiment 97](00097-cal1-post-hoc-recalibration-of-bg2-quantiles-tails/result.md)). Applies to
experiments, for the 12 to 36 hour lead band.

**Re-fit a residual detector's noise for D8 before and after 2025-03, and label D8's engine only
up to 2025-02 (provisional).** *Applies to: experiments.* D8's residual noise (the median absolute
step-to-step error of the residual) is 0.17 to 0.27 MW in clean months and 0.35 to 0.75 MW from
2024-05, rising most after 8.91 MW of 11 kV solar was connected on 2025-03-24. A detector with its
noise fitted on 2022 to 2023 flags 40% to 45% of D8's half-hours from 2025-03 onward, even in April
to June 2026, when 2% of half-hours are below -2.5 MW
([experiment 196](00196-ps2-quantised-engine-detector-on-d8-with-known-answer-gate/result.md)). The
flags are not solar noise alone: the same detector flags 29% to 36% of D8's night half-hours from
2025-03, and neither night-only evidence, an edge test, nor a price gate removes them
([experiment 199](00199-ps2b-engine-detector-v2-ramp-night-price/result.md)). The
scope is one Primary; the confidence is moderate, and the entry is provisional until the experiment
has had its reviews.

**Sort the stored quantiles of a farm forecast before reading its median (provisional).** *Applies
to: experiments, and production if a stored quantile set is ever read column by column.* In the
stored solar-farm forecasts that [experiment
255](00255-metered-farm-node-curtailment-value/result.md) read from experiments 224 and 243, 26,344
of 77,897 rows (34%) had quantile columns that were not in increasing order, in every forecast arm,
so `q50` is not always the middle value of the forecast's own quantiles. Scoring the curtailment
cost with the quantiles sorted per row moved the avoidable cost of the forecast arms by up to 3.7%
and left every contrast's sign and 95% interval verdict unchanged ([experiment
268](00268-lsc-curtailment-metric-v2-member-wise-ens/result.md)). `studies.node_curtailment` sorts
each row by default and counts the rows that crossed. The scope is the six trial solar farms
(labelled A to F) in experiments 224 and 243; the confidence is high for the count and moderate for
the size of the effect.

**Do not read a metered solar farm's coverage at the 0.01 quantile as calibration without checking
for exact zeros (provisional, medium confidence).** *Applies to: experiments.* Coverage at the 0.01
quantile is the share of half-hours with output at or below that quantile. Farm D's metered output
is exactly zero in 11.7% of the half-hours scored in 2025-09 to 2026-08 (7% in September, 24% to 26%
in October and November, 44% in December, 49% in January, 0% from April), so the 0.01 quantile of
every arm tested sits at about zero and its coverage equals the zero share. The pinball loss on
those rows is about zero for every arm, so they add nothing to any contrast but dilute the
percentage differences; report 0.01 contrasts with and without farm D. The cause of the zeros
(outage, curtailment, or an export limit) is not established. Evidence: [experiment
284](00284-metered-farm-tail-head-past-weather/result.md), farm D, 2025-09 to 2026-08.

**Take climatology and the manual heuristic from experiment 87's stored references when a scorer
needs eleven quantiles (provisional).** *Applies to: experiments.* The stored climatology and
manual-heuristic forecasts of experiment 48 hold nine quantiles (q05 to q95), so code that pads the
missing q01 and q99 fills them with either the capacity or a copy of q05 and q95, and the padded
tails are wrong. The versions in experiment 87's `ref_climatology` and `ref_manual_heuristic` hold
all eleven. Both experiments store power as a fraction of capacity, not in percentage points of
capacity ([experiment 277](00277-lsc-curtailment-metric-on-existing-forecasts/result.md)). The scope
is the six Primary substations (which step 33 kV down to 11 kV) and the two bulk supply points D13
and D17 (which step 132 kV down to 33 kV); the confidence is high, because we read the stored files.

**Report a tail's coverage as the share strictly below the quantile, beside the share at or below it
and the share of exact zeros, wherever the actual output can sit on a point mass.** For the six
metered solar farms, 3.0% of daylight half-hours read exactly zero. The share at or below the 0.01
quantile is 3.3% to 3.5% for Metered solar farms research default 1, and the share strictly below
it is 1.2% to 1.4%, so the "at or below" figure overstates the lower-tail miss by the zeros
([experiment 321](00321-metered-farm-lower-tail-recalibration-and-tail-head/result.md)). Applies to
experiments, for the 12 to 252 hour lead range. Confidence: provisional, six farms, one scored year.

**Compare a stored fixture with a recomputed Gaussian-mixture quantile by a hard bound plus a
share-within-tolerance rule, never by excluding ill-conditioned rows.** *Applies to: experiments and
production (a golden test).* At one fixture origin, three implementations (the stored fixture, a
numpy reference, and a torch recomputation) differed pairwise by about 3e-5 of `power_scale_mw` at 3
of 2,839 daylight rows, all at the 1% level. The smallest mixture weight (0.00999) sat on the 0.01
level. A weight change of about 1e-7 therefore moved the quantile by about 3e-5. A rule that
excluded such rows failed its own 0.5% cap (141 of 2,839 rows at a relative perturbation of 1e-5).
The rule that held was a bound of 5e-4 of `power_scale_mw` on every row and a gap of at most 2e-5 of
`power_scale_mw` on at least 95% of rows ([experiment 812, the Solar farm neural net v1
bundle](00812-solar-farm-nn-v1-bundle-2026-12/result.md)). The scope is the six metered solar farms
and four fixture origins. Confidence: provisional.

**Pin the weather run that a stale-run fixture names in the serving side's golden test.**
*Applies to: production.* A fixture built from a run that the serving weather table has since
superseded cannot be reproduced unless the test pins that run ([experiment 812, the Solar farm
neural net v1 bundle](00812-solar-farm-nn-v1-bundle-2026-12/result.md)). The scope is one stale-run
origin. Confidence: provisional.

## Privacy and anonymisation

**Never publish the name, the identifier, or the time series of an NGED metered generator, and label
each generator (for example "Solar farm A").** Substations are not covered by this rule. Public
data, such as the settled output of Balancing Mechanism Units in Elexon's published data, may be
named. Applies to experiments, studies, and production reports.

**Give a bulk supply point's relation its own coefficients before using it.** *Applies to:
experiments.* A bulk supply point (BSP) reading is import-positive, the generator series are
export-positive, and the Primaries' apparent-power series are positive. At the one BSP that closes,
the reading equals 1.01 to 1.16 times the MW Primaries plus 1.03 to 1.10 times the MVA Primaries
minus 0.85 to 0.90 times the metered generation, plus unmetered solar and a level (the closure
audit of
[experiment 124](00124-differentiable-physics-h-bsp-closure-audit-and-bsp-hint/result.md)). The
scope is two BSPs, of which one closed; the confidence is moderate, and the entry is provisional
until the experiment has had its reviews.

**Average several network seed sets before scoring a small contrast.** *Applies to: experiments.*
Experiment 201's median-correction network, retrained with 6 different seed sets, moves the pooled
score at 0.5 to 168 hours between 2.5787 and 2.6038, so one seed set carries 0.01 to 0.02 points of
noise ([experiment
325](00325-primary-demand-default-3-sunshine-response-refit-and-restriction/result.md)). Confidence:
provisional, one family, one scored year.

**Score the pooled mixture density network only on valid times from 2025-07-01.** *Applies to:
experiments.* The stored ensemble demand frames and summaries that experiments 397 to 409 read begin
with the scored period, so test months before 2025-07 have no inputs and a fit for them stops before
writing a forecast ([experiment
416](00416-mdn-explicit-solar-term-better-powered-follow-up/result.md); the months 2025-05 and
2025-06 failed). The 12 months from 2025-07 to 2026-06 are the full set. Confidence: provisional,
one family.

**Compute a gate or threshold that needs one weather value per valid time from the shortest-lead
forecast row, not the first row (high confidence).** *Applies to: experiments and production.* With
recorded weather every forecast row of one valid time carries the same value, so "keep the first row
per valid time" is harmless. With ensemble forecasts each row carries its own run's value, and the
first row of the sorted frame is the longest-lead one (mean lead 333 hours at D5), whose irradiance
is a blurred 6-hour mean. Experiment 417's Primary-level gate did this and shut at D8 and D12; on
the shortest-lead row it opens at both, as with recorded weather ([experiment
424](00424-neural-mva-export-gated-signed-ens-serving-test/result.md)). The entry is provisional
until the experiment has had its reviews.

**Drop valid times on or after 2026-07-01 from the scored rows of experiments 470 and 483
(provisional; high confidence).** *Applies to: experiments.* Experiment 483's cache for the 2026-06
fold holds 2,736 rows (1.4% of the fold) with valid times on 2026-07-01 from 00:00 to 09:00, at
leads of 39 hours or more, although the rule that keeps July 2026 for a finalist excludes every
scored valid time from that date. Experiment 500 drops them from every arm and its raw scores differ
from experiment 483's in the third decimal place
([experiment 500](00500-rolling-conformal-recalibration-of-the-demand-tails/result.md)). The entry is
provisional until the experiment has had its reviews.

**Label a SARAH-3 snapshot stamped t as the half-hour ending t plus 30 minutes (provisional; medium
confidence).** *Applies to: experiments.* SARAH-3's half-hourly values are instantaneous snapshots.
With this label the region-mean snapshot correlated 0.920 (Bicker Fen) and 0.902 (Walpole) with
PV_Live's generation, higher than for shifts of plus or minus 1 or 2 half-hours, and the hourly mean
of two labels correlated 0.97 to 0.98 with hourly CAMS at two grid points, with a mean difference of
about 6 W per square metre
([experiment 764](00764-gsp-area-irradiance-map-data-look/result.md)). The entry is provisional
until the experiment has had its reviews.

**Check the share of observed daylight half-hours per farm before scoring or training on the newest
weeks (provisional; medium confidence).** *Applies to: experiments and production.* Between 42% and
78% of each metered solar farm's daylight half-hours in November 2026 had a cleaned power reading,
against close to 100% in earlier Novembers, and one farm had 32% in October 2026. A release scored
on those weeks rests on far fewer observed rows than the nominal row count of the scoring table
([the refit write-up, experiment 785](00785-solar-release-refit-2026-12/result.md)).

**Do not reuse a stored `actual` column for rows whose power arrived after the table was built
(provisional; high confidence).** *Applies to: experiments.* Experiment 745's stored solar inputs
hold a null `actual` for 9 to 14 November 2026, and later readings filled those half-hours. A
rebuild of the same runs gave 1,620 daylight training rows whose `actual` went from null to a finite
value, with every input column equal to within 1e-6. A merge that keeps the stored `actual` leaves
those rows without a target ([the refit write-up, experiment
785](00785-solar-release-refit-2026-12/result.md)).

**Group irradiance windows by clear-sky index before comparing a weather product's bias between two
years (provisional; moderate confidence).** *Applies to: experiments.* At 10 Met Office radiation
stations in April to October, the ECMWF ensemble's day-ahead irradiance is about 80 W/m2 too bright
below a clear-sky index of 0.4 and about 47 W/m2 too dark at 0.8 or more. A sunnier 2025 therefore
lowered the ensemble's raw bias by 11.1 W/m2, of which 11.7 came from the cloudiness mix and 0.1
from a
change within a cloudiness group ([the surface-irradiance write-up, experiment
794](00794-surface-irradiance-drift-of-ens-and-cams/result.md)).
