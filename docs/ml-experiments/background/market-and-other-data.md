# Market and other data

**Experiments hold public price, demand, solar, and carbon data, and no experiment has yet found a
source that improved a forecast of NGED's series by more than the experiment's decision
threshold.** This page lists each source, what it is for, when its values become known, and where it
sits on disk. The price series are described in
full on the [GB price data
page](https://openclimatefix.github.io/nged-substation-forecast/background/gb-price-data-and-ancillary-markets/)
and in the
[data sources
page](https://openclimatefix.github.io/nged-substation-forecast/roadmap/data-sources/#electricity-price-data).

## What each source is for

| Source | Folder under `data/studies/downloads/market/` | What it is | Known when |
|---|---|---|---|
| Imbalance system price | `elexon_system_prices` | Price paid for energy short or long in a half-hour | About 19 minutes after the period ends |
| Market index price | `elexon_mid_apx` | Short-term exchange price, half-hourly | During the half-hour |
| Day-ahead price | `neso_n2ex_day_ahead` | Hourly auction price | The morning before delivery |
| Demand outturn, generation by fuel | `elexon_demand_outturn`, `elexon_fuelhh` | National demand and generation | Demand: about 30 minutes after the half-hour; generation: at `publish_time` |
| Demand and wind forecasts | `elexon_ndf`, `elexon_tsdf`, `elexon_windfor` | National forecasts, every publication kept | At `publish_time` |
| Frequency | `elexon_frequency` | 15-second values and a half-hourly summary | Not checked |
| Bid, offer, and notification data | `elexon_bod`, `elexon_boalf`, `elexon_pn`, `elexon_mels` | Per Balancing Mechanism Unit | Within minutes, for gate-closed periods |
| Carbon intensity | `carbon_intensity` | National forecast and actual, grams per kWh | Forecast up to 2 days ahead |
| PV_Live | `pv_live`, `pv_live_gsp` | Sheffield Solar's estimate of solar generation | Revised after first publication; `updated_at` gives the last revision |
| Octopus Agile | `octopus_agile_east_midlands` | Half-hourly import tariff, East Midlands | The afternoon before the delivery day |

The "known when" column digests the [publication
table](https://openclimatefix.github.io/nged-substation-forecast/roadmap/data-sources/#when-each-series-is-published)
and the folders' READMEs (docs, disk). Nothing we hold says when the frequency series is published.

## Timestamps and coverage

- **The market tables mark the start of each period, in UTC, whereas the NGED power feed marks the
  end of each half-hour.** Shift one side by 30 minutes before joining
  ([data
sources](https://openclimatefix.github.io/nged-substation-forecast/roadmap/data-sources/#what-the-data-looks-like);
docs).
- **In the latest run, Elexon flags 1.7% of its public GSP half-hours as estimated, mostly in a few
  long spells at a few ids.** The [GSP data page](elexon-gsp-data.md) has the survey (exp 773; 371
  ids, 5 years; provisional).
- **Elexon's public GSP flows (77 ids, 2020 onwards) support a neural network trained on 50 admitted
  GSPs, and pooling them did not measurably change the CRPS at Walpole or Bicker Fen.** The 50
  admitted public GSPs forecast at 1.2 to 7.2 points of scoring capacity, with lags that are not
  available in operation ([experiment
  771](../00771-gsp-network-pooled-across-many-gsps/result.md); disk, experiment).
- **PV_Live labels each half-hour by its end.** The stored `time` column is PV_Live's `datetime_gmt`
  minus 30 minutes (disk).
- **Most market folders cover one year, 2025-09-01 to 2026-09-30.** The two exceptions are
  `pv_live_gsp`, which runs from 2019-01-01 to 2026-10-14 for the Walpole and Bicker Fen grid supply
  points, and `octopus_agile_east_midlands`, which runs from 2025-08-31 to 2026-09-01 (disk).
- **Experiments 177 and 185 keep the system prices for longer spans in their own `public/`
  folders**, under `data/ml-experiments/00185-*/public/system_prices` (disk).
- **The demand flexibility service (DFS) has no page of its own.** The NESO service-requirement
  archive ends on 2026-03-27 and is stored as `dfs_service_requirement.csv` under
  `data/ml-experiments/00177-*/public/` (exp 185; 1,231 days with a record; disk).
- **Each licence's attribution wording applies wherever the data is shown** (docs).
- **Elexon's indicated demand and generation reach at most 42 hours ahead, and the study found no
  table that maps their regions to NGED's licence areas**, so neither is a ready input
  ([study](../../studies/indgen-inddem-and-gsp-take.md); docs).

## Price features tried

- **A price at the target half-hour lowered the pooled error by 0.52 points of capacity in the
  selection year and 0.18 in the confirmation year (interval included zero), and a price from
  another week matched about 0.45 of the 0.52** (exp 15; pooled series, two years; provisional).
- **Lagged prices gave no gain that survived the confirmation year.** A shuffled price from another
  week reproduced most of the selection-year gain at the one battery-affected substation (exp 10; 2
  listed substations, two years; provisional).
- **Adding price changes to the price level lowered the error by 0.037 and 0.050 points of
  capacity, and by 0.039 and 0.047 against changes taken from another week.** The verdict was
  `small gain`, under the 0.1-point threshold, and the demand-inputs theme does not adopt it (exp
  25; Primaries, two years; provisional). See the [demand inputs
  theme](../themes/demand-inputs/index.md).
- **National system price, DFS events, national demand, wind, solar, and interconnector flow each
  explain under 1% of the day-to-day variation in the best-guess forecast's loss.** Giving the
  Kalman filter the signal in hindsight made the score slightly worse (exp 185; 5 substations, 1,683
  substation-days of one scored year; provisional).
- **Modelling a price-following asset in the history did not improve the forecast at either of
  the 2 Primaries tested.** The ceiling with the true price gained 0.6% at D8 (exp 191; 2
  Primaries; provisional).
- **PV_Live lags at the two grid supply points gave no resolved gain** (-0.03 points of capacity;
  exp 27; 2 GSPs; provisional). A PV_Live-based solar forecast gave -0.14 with an interval that
  included zero, and the true PV_Live value gave -0.50, almost all at leads of 7 to 15 days (exp 28;
  2 GSPs; provisional).
- **Predicting PV_Live's load factor as a second pre-training target, or adding a clipped solar
  column, gave no resolved gain at the grid supply points.** Each lowered the 13-level CRPS by
  about 0.05 points at Bicker Fen, with intervals that contain zero. Neither changed the median's
  error in the top decile of PV_Live's load factor, about 35.5 points of capacity (exp 753; 2 GSPs,
  1 year; provisional).
- **PV_Live's `capacity_mwp` in the download is the latest revision, so it cannot be an as-of input.**
  Every row was updated on or after 2026-05-09, and a path built from it looks ahead of its
  publication at every refit (exp 755; 2 GSPs; provisional).
- **Multiplying the solar column of experiment 753's grid supply point neural network (arm S) by a
  growing capacity path lowered CRPS at Bicker Fen, but a PV_Live path moved 12 months late gained
  as much.** The surrogate-probe path gave -0.0934 points (97.5% interval -0.1461 to -0.0408), the
  stale path -0.1317, and Walpole showed no gain, so the gain is not evidence for capacity timing
  (exp 755; 2 GSPs, 1 year; small gain; provisional).
- **Multiplying arm S's two solar columns by one constant per training stage, instead of by the
  growing path, did not reproduce that gain at Bicker Fen.** The constant gave -0.0029 points
  against experiment 753's arm S (97.5% interval -0.0851 to +0.0794, inconclusive) and +0.0905
  against the surrogate-probe path. In a planned interpretive check, the constant lowered the median
  between 09:00 and 15:30 UTC by only 43% as much as the surrogate-probe path did, so the result
  does not show that the timing of capacity growth is needed (exp 757; 2 GSPs, 1 year; refuted by
  the pre-registered rule; provisional).
- **Add a placebo twin to every price input**, a copy with the right level and the wrong timing
  (exp 10, 15; Primaries; provisional).

- **The Elexon APX Market Index Data is the within-day half-hourly price, not the day-ahead auction.**
  The N2EX provider returns 0.00 in 2023, so use the APX provider only. Of the APX index's
  half-hours, 20 carry price 0 with volume 0 and are treated as missing (exp 697; 2023-06 to
  2026-06; provisional; the rule is in [data processing, timestamps and
  availability](../data-processing.md#timestamps-and-availability)).
- **Weekday evenings, high half-hourly prices, and D8's own demand peak coincide, so the engine's
  running cannot be tied to the price alone** (exp 697; D8 and 3 host Primaries; provisional).
- **PV_Live's `pv_live_gsp` file for both grid supply points misses 4 half-hours in the 730 days
  before 2026-05 and 7 in the 730 days before 2026-06, and has none missing for earlier folds.**
  The check lists counts, not times (exp 756; 2 supply points, 8 folds; provisional).
- **The PV_Live download of experiment 802 covers Great Britain and its 14 licence areas, every
  half-hour from 2020-10-01 to 2026-05-31, with no gap.** The download's `updated_at` spans only one
  minute of 2026-11-23, and the median over half-hours of the 14 areas' sum divided by the national
  series is 1.025 (exp 802; 15 series; provisional).
- **Given the actual PV_Live generation, K1's national MAE falls 12.0% (752 to 662 MW), nearly all in
  the daylight hours; K1 given NESO's own solar forecast gains 2.0%, which is not resolved** (exp
  802; 41 monthly folds; oracle, so not a forecast).
- **PV_Live is itself an estimate of solar output, not a measurement, so the oracle of experiment
  802 may not be a true upper bound.** K1 given PV_Live's value for the target hour has the
  estimate's own error in its input. Read the 12.0% fall as how much a good estimate of the day's
  solar generation lowers the error, not as the most that a perfect solar input could give
  ([experiment 802](../00802-national-demand-gb-part-2b-pvlive-oracle/result.md); 41 monthly folds;
  provisional).
- **Widening or deepening K1-Ns, or changing its learning rate, weight decay, or batch size, did not
  lower its national MAE; an arm 30 MW better on 4 screen months was 15 MW worse on 37 others.** The
  intervals (half-width 57 to 65 MW) could not tell better from worse. Dropout 0 and 0.2 were 27 and
  101 MW worse than 0.1 on the screen ([experiment
  804](../00804-national-demand-gb-part-5-k1-size-and-training-sweep/result.md); 41 monthly folds;
  provisional).

Last checked against experiment 804.
