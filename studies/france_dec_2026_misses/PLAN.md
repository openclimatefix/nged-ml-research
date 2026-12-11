<!-- pyml disable md029-->
# Plan v2: demand forecasts for France around 7 December 2026

Version 2 folds in the first plan review (`france_demand_plan_review_report.md`, findings 1 to 12
accepted except where noted) and the maintainer's two additions: a straight comparison of our own
day-ahead demand forecast with RTE's, and demand forecasts trained on different weather models and
combinations of weather models.

## Questions

1. How much of the Monday 7 December demand miss can temperature and sunshine explain, as a demand
   forecast trained on measured weather uses them? (Part A)
2. What is France's current midday winter sensitivity of demand to temperature? (Part A)
3. Would a simple day-ahead demand forecast built from public data have missed Monday as badly as
   RTE's? Which weather model, or combination of weather models, would have missed least, and is
   that the same weather model that does best on ordinary days? (Part B)

## Target

ENTSO-E's actual total load for France (`BZN|FR`), hourly mean of the quarter-hours, the same basis
as RTE's day-ahead load forecast on ENTSO-E. eCO2mix consumption is not used: its consolidated
archive (to 31 August 2026) sits 0.8 to 1.7 GW above ENTSO-E's load, by up to 4 GW at midday, while
its real-time series after 1 September agrees with ENTSO-E to about 0.1 GW. 2026 is on disk. The
maintainer is asked to download 2024 and 2025 when the ENTSO-E site is back; the scripts check
that the older years are on the same basis (agreement with eCO2mix real-time where they overlap is
not possible, so compare the hour-of-day profile and the annual mean with 2026). Until then Part A
and Part B train on 2026 only (January to November), with leave-one-month-out folds.
"Settled" on 7 December is RTE's real-time estimate and can be revised; the page says so.

RTE's day-ahead error is recomputed everywhere against this target.

## Weather inputs

- Measured temperature: Météo-France station `T` at the population-weighted stations of
  `inputs/temperature_stations.parquet`, history from January 2024 (new fetch of the
  `previous-2020-2024` and `latest-2025-2026` files for those stations only, with any overlap between
  the two files removed). National = regions weighted by population; a sensitivity run weights
  regions by their winter consumption. Temperature is read at the label hour and demand is the mean
  of the following hour, so the hour's temperature is the mean of the readings at its start and end.
  A missing station-hour renormalises the remaining weights.
- Measured sunshine: LSA SAF satellite radiation at the 12 region points, population-weighted.
- Day-ahead forecasts at the 12 region points, population-weighted: `_previous_day1` temperature and
  radiation of ECMWF IFS, ICON-EU, ARPEGE (from January 2024) and AROME, AIFS, GFS, UKMO, HARMONIE
  (from November 2025). ICON-D2 is left out of the demand part (its domain misses Bretagne and
  part of Occitanie). AIFS is natively 6-hourly; its hourly values are interpolated (caveat only).
  `_previous_day2` radiation is on disk for the cautious-issue-time variant; `_previous_day2`
  temperature at the region points is a small extra fetch.
- Issue time: RTE's day-ahead forecast is assumed issued at 08 UTC the day before. In every forecast
  arm, the trailing 24 h and 72 h temperature means use measured temperature up to 08 UTC D−1 and
  the forecast after it. The page says `_previous_day1` can come from a run published after 08 UTC
  D−1 (fresher than RTE could use) and reports the `_previous_day2` variant beside it.

## Columns (same count within each part)

Shared calendar and context columns: `hour`, `day_of_week`, `holiday` (public holiday 1, bridge day
2), `school_holiday_share` (share of the three school-holiday zones on holiday; calendar from the
French education ministry's open data), `christmas` (24 December to 1 January), `solar_elevation`
(at the hour's midpoint, national population centroid), `tempo` (blue 0, white 1, red 2), `trend`
(days since 1 January 2024). `day_of_year` is dropped (memorisation risk; the swap is tested in the
folds and reported).

Weather columns: `temperature`, `temperature_24h`, `temperature_72h`, `radiation`.

Part B adds two demand columns known at the issue time: `demand_d1_07` (load in the hour starting
07 UTC on D−1) and `demand_same_hour_d2` (load at the same hour two days earlier).

Part A: 12 columns. Part B: 14 columns.

## Part A: a demand forecast trained on measured weather

One national XGBoost model (300 trees, depth 5, learning rate 0.05, subsample 0.8,
`colsample_bytree` 1, 2 seeds), trained on measured weather; leave-one-month-out folds (7-day purge),
and a final fit on all hours before 1 December 2026 that predicts 1 to 9 December.

Arms differ only in where the weather columns come from: `observed`; `<model>` (forecast temperature
and radiation); `<model>_temperature_only`; `<model>_radiation_only`, for the eight weather models.
Because the forecast columns at region points can be run through every fold from January 2024
(three weather models) or November 2025 (five more), each arm gets a normal-day distribution over
the held-out winter weekdays.

Planned contrasts:

(a) The identity `our day-ahead error = [pred(<model>) − pred(observed)] + [pred(observed) − settled]`,
    shown beside RTE's error, mean over 10 to 14 UTC on 7 December, per weather model. The primary
    number is Monday's weather part minus its mean over normal winter weekdays (this removes the
    standing difference between forecast and measured values). The weather part is split into the
    temperature part, the sunshine part, and their interaction (`full − temp_only − rad_only + observed`).
    The remainder is called "not explained by temperature and sunshine as this model uses them",
    never "non-weather".
(b) Midday winter temperature sensitivity: the symmetric slope `[pred(T−Δ) − pred(T+Δ)] / 2Δ` for
    Δ = 1 and 2 °C applied to all three temperature columns, mean over 10 to 14 UTC on winter weekdays,
    spread across fold models and seeds; with Tempo fixed at each day's actual colour and in the run
    without Tempo. Cross-checked with a linear regression of midday load on temperature over winter
    weekdays, and quoted beside RTE's published "up to 2.4 GW per °C" (an older, evening-peak figure).
(c) Part A's own midday error on 7 December with measured weather, against its normal winter
    weekdays.
(d) The day-ahead temperature forecast error at the stations, population-weighted, midday, each
    weather model, 7 December against 16 November to 5 December weekdays (station forecasts on disk).

Credibility gate, fixed now: if Part A's midday mean absolute error on held-out winter weekdays is
more than twice RTE's on the same hours, the page presents contrast (a) as indicative only.

Robustness runs (exploratory): without `tempo`; with `day_of_year` instead of the school-holiday,
Christmas, and solar-elevation columns; regions weighted by consumption instead of population.

## Part B: our own day-ahead demand forecast, against RTE's

Trained on day-ahead forecast weather (not measured weather), using only information available at
08 UTC D−1. One XGBoost model per weather input:

- each of the eight weather models alone;
- combinations, each entering as the mean of its members' values so the column count is unchanged:
  the mean of all eight; Météo-France's pair (ARPEGE, AROME); ECMWF IFS with ICON-EU; and the two
  weather models with the lowest held-out error on normal winter weekdays, chosen from the folds
  before 7 December is looked at.

Two tiers: tier 1, all inputs, trained on November 2025 onward (common period); tier 2, IFS, ICON-EU,
ARPEGE and their mean, trained from January 2024 (if ENTSO-E 2024 and 2025 arrive), to show the gain
from longer history.

Scores, all against the ENTSO-E target on the same hours as RTE's day-ahead forecast:
(e) planned: midday mean absolute error on held-out winter weekdays, each Part B forecast and RTE's;
(f) planned: the error on 7 and 8 December, each Part B forecast and RTE's, with its percentile
    among normal winter weekdays;
(g) exploratory: which weather input would have missed least on Monday, and whether that ranking
    matches the normal-day ranking.

Intervals: month-block bootstrap of the paired difference with RTE (2,000 resamples, months and
seeds), as for the solar contrasts.

## Known weaknesses (for the page's Limitations)

- One national model; population weighting is not RTE's (unpublished) weighting.
- Forecast columns at 12 region points, not at stations.
- Short training history if ENTSO-E 2024 and 2025 cannot be obtained.
- Tempo is partly set from RTE's own forecast; reported with and without.
- "Settled" on 7 December is a real-time estimate.
- `_previous_day1` may be fresher than RTE's issue time; `_previous_day2` variant reported.

---

## Plan v3 changes (supersede v2 where they conflict)

From the v2 review (`france_demand_plan_v2_review_report.md`, all findings accepted) and the
mining of this repository's demand experiments (`france_demand_insights_report.md`):

1. **Day D is the Paris calendar day; issue time 08 UTC on D−1.** The 7-day purge applies on both
   sides of each held-out month.
2. **Target basis.** ENTSO-E actual load for 2026 is on disk; 2024 and 2025 are requested from the
   maintainer. Basis test: the gap `cons-def − ENTSO-E` by month × hour must be positive at midday
   and scale with metered solar output (as in January to August 2026) for 2024–2025 ENTSO-E to count
   as the same basis. Fallback if ENTSO-E 2024–2025 cannot be had: `cons-def` corrected by an
   hour × month + solar-output adjustment fitted on January to August 2026 (page says so).
3. **Cold-day contrasts depend on 2024–2025.** (b), (c) and (f) are run only with the longer
   history (ENTSO-E or the fallback). Check that T − 2 °C on 7 December stays inside the training
   data's temperature range at midday. Tier 1 needs ENTSO-E's November–December 2025.
4. **Normal winter weekday:** a Monday-to-Friday Paris day in December, January, or February, not
   a public holiday or bridge day, not 24 December to 1 January, outside the event days, with all
   24 hours present. Also report a Monday-only percentile.
5. **Part A columns:** `temperature`, `temperature_24h`, `temperature_72h`, `radiation`, `hour`,
   `day_of_week`, `holiday`, `days_to_holiday` (signed, capped at ±7), `school_holiday_share`,
   `christmas_window` (days from 25 December within ±14, else missing), `solar_elevation`, `tempo`,
   `trend`. The trailing means stay only if they beat a shuffled-day placebo on cold winter
   weekdays in the folds (NGED experiment 6 found no gain from them in XGBoost, experiments 526
   and 550 found a gain on cold nights in a neural network); the result is reported either way.
   Part A's forecast arms splice the region-point IFS `analysis` (not station temperature) with
   each weather model's forecast at 08 UTC D−1, so both sides share the grid basis; a
   station-minus-grid check for 7 December is reported.
6. **Part B columns:** Part A's without `tempo`, plus `demand_d1_06` (load in the hour starting
   06 UTC on D−1), `demand_d2_same_hour`, and `demand_d7_same_hour` (NGED experiments 5, 540, 555:
   raw day-ago and week-ago lags; summaries and analogue sets hurt). A labelled with-`tempo` row is
   reported separately.
7. **Part B weather input:** `_previous_day2` is primary (issued before RTE's deadline);
   `_previous_day1` is reported as the advantaged bound; a conclusion against RTE is stated only
   where the two agree. Weather models without `_previous_day2` radiation are reported at
   `_previous_day1` only and labelled. Small extra fetch: `_previous_day2` temperature at the
   region points for all weather models, from January 2024 where served.
8. **Part B primary forecast, named now:** the mean of all weather models available at
   `_previous_day2`, no `tempo`, tier with the longest history available. All other Part B rows are
   secondary. "Best two" weather models are chosen on winters before December 2025 only.
9. **Part B scoring forward in time:** expanding-window refits (train on everything before each
   month, predict that month), not leave-one-month-out. Recency weighting with a half-life of
   one year (NGED experiment 17), reported against unweighted.
10. **Intervals:** ISO-week block bootstrap (2,000 resamples) of the paired difference with RTE.
11. **Credibility gates:** Part A `observed` midday MAE on normal winter weekdays ≤ 1.25 × RTE's,
    else contrast (a) is indicative only. Part B: (g) is reported only if the forecast's MAE ≤
    1.5 × RTE's.
12. **Probabilistic forecasts (maintainer's request):**
    - Quantile XGBoost for Part B's primary forecast (5, 10, 25, 50, 75, 90, 95%): calibration
      (coverage of the 50% and 90% bands) on normal winter weekdays, pinball loss, and the
      percentile at which Monday's and Tuesday's settled demand fall.
    - Ensemble-driven: ECMWF IFS ENS members (dynamical.org, if the transfer is a few GB for the
      event days and a normal-day sample) through Part B's median model trained on IFS; report
      the spread of the implied demand for 7 December and whether any member reaches the settled
      value. Exploratory.
13. **Caveats restored:** self-consumed solar is netted out of measured demand; part of the
    target's sunshine response is how RTE's real-time estimate handles solar output it does not
    meter; AIFS is interpolated from 6-hourly; Part A and Part B numbers are not compared with each
    other; RTE's "up to 2.4 GW per °C" is cited to RTE's 2018–2019 winter review.

---

## Plan v3 additions after the maintainer's replies (10 December)

14. **ENTSO-E is down; build with the fallback target now.** 2024–2025 load = eCO2mix `cons-def`
    corrected onto the ENTSO-E basis by an hour × month + solar-output adjustment fitted on January
    to August 2026; 2026 = ENTSO-E. The scripts read ENTSO-E 2024–2025 files if present and run the
    basis test; otherwise they use the fallback and every 2024–2025 number is labelled.
15. **Part C: our own day-ahead solar forecast, against RTE's (ENTSO-E).** Mirrors Part B: per
    region XGBoost models (the existing solar recipe: radiation, temperature, hour, solar geometry,
    capacity-normalised target) trained on each weather model's day-ahead forecast; the eight
    weather models with day-ahead radiation (plus ICON-D2 on the regions it covers, labelled) and
    the same combinations (all-model mean, Météo-France pair, IFS with ICON-EU, best two chosen on
    days before December 2025 where history allows, otherwise on November 2025 to February 2026 with
    the caveat). `_previous_day2` primary where served, `_previous_day1` as the advantaged bound;
    expanding-window scoring; ISO-week block bootstrap of the paired difference with RTE's
    day-ahead solar error; primary forecast named now: the all-model mean at `_previous_day2`.
    Scores: midday MAE on normal winter days (planned), error on 7 and 8 December with percentile
    (planned), which input would have missed least on Monday (exploratory).
16. **Prices:** day-ahead price from Energy-Charts (CC BY 4.0, SMARD) for 1 to 9 December and a
    normal-weekday comparison; imbalance prices added later from the maintainer's ENTSO-E download.
17. **Every back-test uses Open-Meteo's Previous Runs API** (`_previous_day1`, `_previous_day2`).
    The Historical Forecast API ("freshest run") appears only as a stand-in for observed wind in
    the solar/wind mapping and as the pre-issue-time part of the temperature splice.

## Page requirements added by the maintainer (10 December)

18. **Cite every source liberally.** Every dataset (ENTSO-E, eCO2mix, Météo-France stations, METAR via
    IEM, Open-Meteo per weather model with each model's originating centre, Dynamical.org
    WeatherNext 3
    and AIFS, NASA GIBS imagery, LSA SAF, CAMS, Energy-Charts/SMARD, geo.api.gouv.fr, Tempo calendar,
    school-holiday calendar) is linked where first used, with its licence and required attribution.
19. **Appendix: how we downloaded the data.** A short code snippet per source (URL pattern or API
    call, parameters, time convention) taken from the committed fetch scripts, so an outsider can
    replicate the inputs without reading the scripts.
20. **eCO2mix consolidated solar vs ENTSO-E (maintainer asks: curtailment?).** Quick check (stamps shifted
    −30 min, Jan–Aug 2026, 10–14 UTC, ENTSO-E solar > 2 GW): median ratio cons-def/ENTSO-E is about
    1.11 in January with no negative-price hours, and 1.06–1.17 on positive-price hours in later
    months, rising by about 0.05–0.1 on hours with a day-ahead price ≤ 0. So a standing ~10% scope
    gap (likely self-consumed or estimated small PV) plus an extra gap on negative-price hours that
    fits curtailment. The build report prints this table; the page says both; the correction keeps
    the hourly ratio in 2026 so neither effect leaks into scoring.
21. **Every script change gets at least one more Opus code review round after the first-round fixes,
    before any full run** (maintainer, 10 December).
22. **Tone: colleagues, not adversaries (maintainer, 10 December).** RTE and Météo-France are colleagues
    in the fight against climate change and high energy prices; the page is written to help them.
    State findings plainly but frame them as what was hard about the day and what might help, credit
    what their forecasts got right, avoid blame words ("failed", "wrong", "beat RTE"), and note that
    our forecasts had hindsight advantages (we chose the day after the event). Persona reviews include
    an RTE forecasting-team reader and a Météo-France NWP-team reader, each asked how the page would
    feel to them and what wording would make it more useful and collegial without hiding a finding.
23. **Our forecasts are simple study tools, not OCF's production models (maintainer, 11 December).**
    The page says clearly, in the Summary and wherever our demand or solar forecasts first appear,
    that they are deliberately simple XGBoost models built only to help answer the study's questions,
    and are not Open Climate Fix's state-of-the-art solar or demand forecasts. Figure titles and
    legends name them as such (e.g. "our simple study forecast"). No sentence may read as a claim that
    OCF's products beat or match RTE.

## Plan v4 (11 December, after the first science reviews; supersedes earlier items where they conflict)

Both science reviews: `.claude/worktrees/briefs/france_science_review1_demand.md` and `..._solar.md`.
The demand specification changes below were chosen by a reviewer who had seen Monday's numbers; the
page says so, reports the original planned specification beside the revised one, and gives Monday's
measured-weather miss as a range across specifications, never one number.

24. **Demand specification v4 (Parts A and B):** `days_to_holiday` unsigned (absolute days to the
    nearest public holiday, capped at 7); `trend` dropped; a linear heating-degree base under the
    trees (least squares of load on max(0, 15 − T) and max(0, 15 − T72), fitted on each fold's training
    rows only; the trees fit its residual). Column counts stay equal within each part. The original
    v3 specification is kept as a labelled row ("as planned"). Gate re-read on the 2026 ENTSO-E row.
25. **Contrast (a)** is shown only from v4 and only if v4 passes the gate on the 2026 ENTSO-E row;
    otherwise it is dropped from the page. Its temperature part is reported as a range: contrast (a)'s
    figure up to the sustained slope × the day's population-weighted forecast error.
26. **Contrast (d)** is split into forecast minus grid analysis and grid analysis minus station (the
    fog part).
27. **RTE's miss** quoted raw and relative to its usual midday bias on normal winter weekdays.
28. **Part B question answered from tier 2 only.** Tier 1 is shown only as the effect of short
    history. Ranking (g) is dropped from the page (within seed noise).
29. **Days where RTE's day-ahead forecast is missing** (all-zero solar forecast in daylight, or a
    missing or all-zero load forecast) are dropped from every normal-day set, demand and solar, by a
    rule in code that prints the dropped dates.
30. **6 December** is reported as a sensitivity (normal days with and without it) for solar and demand.
31. **Solar:** describe Monday's per-model results as one episode, not a ranking; add Monday's mean
    absolute hourly error and sum of absolute regional errors; drop the interval on the 2026-only
    robustness row; add each forecast's standing bias; add a committed radiation-vs-satellite table
    (each model's 6–8 December midday radiation excess as a z-score against its normal days); label d1
    as the advantaged bound again; state the number of ISO-week blocks; reword the ICON-D2 table.
32. **`report.md`'s solar numbers** are not quoted on the page unless rebuilt on the ENTSO-E basis.

## Plan v5 (11 December, after the v4 code review; supersedes earlier items where they conflict)

Review: `.claude/worktrees/briefs/france_v4_code_review_report.md`.

33. **ENTSO-E timestamp corrections.** ENTSO-E's archive carries one-hour shifts that the code
    detects against eCO2mix and prints (`entsoe_check.survey_lags`, which names the first and last
    day of every shifted window). Two matter here. (a) ENTSO-E's actual load is stamped one hour
    late from 1 February to 31 March 2024; `read_entsoe_load` moves it back, and the build report
    prints a per-month lag check. (b) ENTSO-E's copy of RTE's day-ahead and intraday solar forecasts
    is stamped one hour late from 4 July 2025 to 8 January 2026; days before 9 January 2026 leave
    every solar normal-day set, December 2025 is not a solar test month, and
    `MAX_LOST_DAYS` stays 3. The From January 2023 to June 2025 the same forecast is about half an
    hour late, not on time, which a one-hour shift cannot correct; only 9 January 2026 onward is on
    time. ENTSO-E's measured solar is one hour late from 25 August 2023 to 1 April 2024. The shift
    is not corrected in the solar scores, because that would edit RTE's published forecast;
    `entsoe_check.corrected_generation` offers a corrected series for other scripts.
34. **The demand gate** reads the row `ENTSO-E days` (every year in which both the target and RTE's
    forecast are ENTSO-E's), not `2026 ENTSO-E days` as item 24 said. Reason: item 24 named the 2026
    row because the 2024 and 2025 target was then the corrected consolidated series, which our models
    learn and RTE's forecast does not; with ENTSO-E's own 2024 and 2025 load as the target, that reason
    no longer holds, and the all-years row has about 163 normal weekdays against about 60 in 2026.
    Disclosure: the quick smoke run was seen before this change and gave a ratio of 1.198 on
    `ENTSO-E days` (passes) and 1.670 on `2026 ENTSO-E days` (fails). Both rows are printed, the
    report states in one sentence whether the 2026 row agrees, and when the rows disagree the page
    labels contrast (a) indicative.
