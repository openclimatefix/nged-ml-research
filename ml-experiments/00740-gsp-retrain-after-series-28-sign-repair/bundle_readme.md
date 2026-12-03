# Export bundle of the GSP lag network (format version 2)

**This directory holds everything that production needs to re-implement the inference of one monthly
refit of research experiment 740's lag network at two grid supply points (GSPs).** The GSPs are
series 28 (D1) and series 27 (D6). The neural network has two seeds (0 and 1). The weights come from
arm R of experiment 740, which trains on series 28 with its sign repaired. `manifest.json` names
the refit month, the training cut-off, the research commit, the library versions, and the SHA-256
of every other file.

**Production re-implements every feature, so the fixtures are the defence against skew.** Each
fixture origin holds every input column before and after standardisation, the network outputs, and
the quantiles, for both GSPs. `reference_check.py` rebuilds the standardised matrix from the `raw__`
columns and reproduces the outputs with `numpy`, `polars`, and `scipy` only. Run it with
`python -I reference_check.py` (inputs and raw outputs to 1e-5, quantiles to 2e-5 of capacity).
The check does not rebuild the `raw__` columns themselves, the knot position, or the lag power
values: production must compare its own values of those columns with `input_matrix.parquet`.

**The quantile fixtures come from a CPU pass of the research code, not from `reference_check.py`.**
The exporter ran arm R's stored networks on the CPU and compared the quantiles at every fixture row
with the stored GPU readout of the scored run. `export_checks` in `manifest.json` gives the largest
difference per seed. The export stops when a difference exceeds 2e-5 of capacity.

## Forecast recipe at one daily origin

1. **Take the ENS 00Z run of the origin day.** The native origin is the run's initialisation time
   plus 9 hours (09:00 UTC). The contract origin is 12:00 UTC.
2. **Build the ENS member mean and population standard deviation (`ddof=0`) at half-hours** for
   each GSP's H3 cell, as experiment 669's summary files do. This bundle holds no ENS fixtures (see
   the departures below).
3. **Build the 60 input columns** named in `components/gsp_lag/columns.json` for each (GSP, valid
   half-hour), using `components/gsp_lag/standardisers.json` and the lag rule in `config.json`. The
   lags read cleaned power no newer than the origin minus 3.5 hours (7 half-hours).
4. **Run the forward pass of `reference_check.py` for each seed**, read out the 13 quantiles, and
   sort them. Average the seeds' values, then sort again.
5. **Relabel the origin from 09:00 to 12:00 UTC, multiply by `capacity_mw`, and keep valid times
   from 12:00 UTC to just before 12:00 UTC 14 days later** (672 half-hours).

## Files

- `manifest.json`: format version, `model_release` (0: this bundle is not a release of the
  forecasting model), network name, arm, refit month and time, training cut-off, research git
  commit and the count of tracked files that differ from it, library versions and the pinned
  production-package commit, seeds, the pooled lag statistics, a `components` section, the fixture
  origins, the export checks, and the SHA-256 of every file.
- `config.json`: every constant. `shared` holds the constants of the contract and the grid.
  `components.gsp_lag` holds the network's: input clip, lag rule and age codes, column slices,
  expected-weather positions, number of mixture components, standard-deviation clamp, quantile
  levels, and bisection range and steps.
    - `quantile_levels` holds the 13 levels that National Grid Electricity Distribution (NGED)
      delivers: 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99.
      Fixture columns are named `q<percentile>`, from `q01` for 0.01 to `q99` for 0.99.
- `primaries.json`: the two GSPs in `primary_index` order (the embedding index), with
  `time_series_id`, D-label, substation type, unit, H3 resolution-5 cell, latitude, longitude,
  `effective_capacity_mw`, and `capacity_mw` (the two are equal). The file keeps format 2's name
  although the series are GSPs.
- `README.md`: this file.
- `reference_check.py`: the standalone reference forward pass and the check.
- `components/gsp_lag/columns.json`: the 60 input columns in order, with their group.
- `components/gsp_lag/standardisers.json`: mean and standard deviation of the 37 lag-free columns
  and the mask of the columns that are standardised, the day-lag and week-lag value statistics
  (pooled over both GSPs), the 14 B1 columns' mean and standard deviation, and the per-series
  target mean and standard deviation.
- `components/gsp_lag/offset_knots.json`: number of offset knots, the date of each knot, and the
  interpolation rule. The values are in the weight files (`knots_old`, `knot_new`).
- `components/gsp_lag/expected_weather_rows.parquet`: the expected-weather rows that the fixtures
  read, raw and standardised, keyed by series and grid index.
- `components/gsp_lag/weights/seed<N>.npz`: the network's tensors as numpy arrays keyed by the
  tensors' names, loadable with `numpy.load`.
- `components/gsp_lag/weights/seed<N>.pt`: the same tensors as a `torch` `state_dict`, for research
  code. Production does not read it.
- `fixtures/gsp_lag/origin=<date>/`: one folder per fixture origin (native 09:00 UTC origin):
    - `input_matrix.parquet`: one row per (GSP, valid half-hour): keys, then `raw__<column>` and
      `std__<column>` for each of the 60 columns. For a lag, `raw__` holds the power as a fraction
      of effective capacity (NaN when missing).
    - `outputs_native.parquet`: 9 raw network outputs and 13 quantiles per seed (fraction of
      capacity, native 09:00 origin, sorted into ascending order), and the seed mean after the sort.
    - `outputs_contract.parquet`: the 12:00 contract rows in megawatts, per seed and as the seed
      mean (672 half-hours per GSP).

## Departures from experiment 727's format 2

- **No ENS fixtures.** Experiment 727's bundle holds `ens_native.parquet`, `ens_halfhourly.parquet`,
  and `ens_summary.parquet` per origin, and an ENS summary recipe in `config.json`. This bundle
  starts from the summary values in the `raw__` columns.
- **No `lag_and_expected_rows.parquet`.** The lag power values are in `input_matrix.parquet`, and
  the expected-weather rows the fixtures read are in `expected_weather_rows.parquet`.
- **No `outputs_lags_removed.parquet`.**
- **No `weights/weights_index.json`.** Every tensor in the weight files is listed by `numpy.load`.
- **The reference check uses numpy, not `torch`.** The forward pass runs in float32 numpy, and the
  read-out uses `scipy.special.erf`.
- **Fixture origins.** The exporter picks four origins spread evenly over the refit month and adds
  a Saturday. It does not search for a bank holiday, a clock change, or a missing week lag.
