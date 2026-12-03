# Export bundle of Primary substation neural net v1 (format version 2)

**This directory holds everything that production needs to re-implement the inference of one monthly
refit of Primary substation neural net v1, the demand forecaster for the 16 Primaries.** The bundle
names the neural network `primary_substation_nn_v1`. The neural network has three seeds (0, 1, and
2). `manifest.json` names the arm that the weights come from (`replay` is arm `k1_5w_sp1` of
research experiment 677; `drop` is arm B of research experiment 704, which sets the two
previous-day CAMS irradiance columns to zero), the refit month, the training cut-off, the research
commit, and the SHA-256 of every other file.

**Two names in this bundle differ from the research code's names.** `trailing_weather` is the set of
14 thermal-lag and solar-gain columns that research calls "B1". The half-hour index counts
half-hours from `shared.half_hour_index_start_utc` (2019-09-01 00:00 UTC is half-hour 0); research
calls it the grid index.

**Production re-implements every feature, so the fixtures are the defence against skew.** Each
fixture origin holds the raw weather inputs, every input column before and after standardisation,
the network outputs, and the quantiles, for all 16 Primaries. `reference_check.py` rebuilds the
standardised matrix from the `raw__` columns and reproduces the quantiles with `torch`, `numpy`, and
`polars` only. The check does not rebuild the `raw__` columns themselves: the ENS summary, the solar
and calendar columns, and the `trailing_weather` columns are checked only against the fixture files,
so production must compare its own values of those columns with `input_matrix.parquet`. Run it with
`python -I reference_check.py` (inputs and raw outputs to 1e-5, quantiles to 2e-5 of capacity,
because the stored raw outputs come from a graphics-processing-unit (GPU) pass).

**The check cannot test the quantile fixtures, because `reference_check.py` generated them.** The
quantile fixtures were regenerated on the CPU by the `quantiles` function of `reference_check.py`.
Only the input columns and the raw network outputs (`raw_out_*`) are independent of that file.

## Forecast recipe at one daily origin

1. **Take the ENS 00Z run of the origin day.** The native origin is the run's initialisation time
   plus 9 hours (09:00 UTC). The contract origin is 12:00 UTC.
2. **Interpolate each of the 51 members alone to half-hours, then take the member mean and the
   population standard deviation (`ddof=0`).** The interpolation is `_upsample_nwp_to_half_hourly` of
   `ml_core` at the commit in `manifest.json` (`pinned_production_package_commit`), called with the
   Primaries' latitude and longitude as `solar_coordinates`. Rename the archive columns to the
   network's names, and derive `wind_speed_10m` as `sqrt(u² + v²)` of each interpolated member
   before averaging; averaging u and v first gives up to 4.2 m/s of error. `config.json`
   (`components.primary_substation_nn_v1.ens_summary_recipe`) lists the names and the steps.
3. **Build the 60 input columns** named in `components/primary_substation_nn_v1/columns.json` for
   each (Primary, valid half-hour) with valid time up to 339 hours after the native origin, using
   `components/primary_substation_nn_v1/standardisers.json`.
4. **Run the forward pass of `reference_check.py` for each seed**, read out the 13 quantiles, and
   sort them. `reference_check.py` reads `seed<N>.npz` and uses `torch`; production re-implements the
   forward pass with the library of its choice. Average the seeds' contract-origin values in
   megawatts, then sort again.
5. **Relabel the origin from 09:00 to 12:00 UTC, multiply by `capacity_mw`, and keep valid times
   from 12:00 UTC to just before 12:00 UTC 14 days later** (672 half-hours).

## Files

- `manifest.json`: format version, `model_release` (an integer: 0 for a bundle that is not a
  release of the forecasting model, and otherwise the release's number, which production sets),
  network name, arm, refit month and time, training cut-off,
  research git commit and dirty flags, pinned production-package commit, library versions, source
  paths on the research workstation, seeds, a `components` section, the export checks, and the
  SHA-256 of every file.
- `config.json`: every constant. `shared` holds the constants of the contract and the half-hour
  index. `components.primary_substation_nn_v1` holds the neural network's: input clip, lag rule and
  age codes, column slices, quantile levels, bisection range and steps, standard-deviation clamp,
  expected-weather rule, `trailing_weather` constants, and the training provenance (half-life,
  embargoes, seeds). Training provenance is informational: inference does not read it.
    - `quantile_levels` holds the 13 levels that National Grid Electricity Distribution (NGED)
      delivers: 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99.
      Fixture columns are named `q<percentile>`, from `q01` for 0.01 to `q99` for 0.99.
    - The read-out bisects the mixture's cumulative distribution function at each level. Any level
      between 0 and 1 needs a change to `quantile_levels`, and the quantile fixtures must then be
      regenerated.
- `primaries.json`: the 16 Primaries in `primary_index` order (0 to 15, the embedding index), with
  `time_series_id`, D-label, unit, H3 resolution-5 cell, latitude, longitude,
  `effective_capacity_mw` and `capacity_mw` (the two are equal; the target and the lags use the
  first, the output scaling uses the second).
- `reference_check.py`: the standalone reference forward pass and the check.
- `components/primary_substation_nn_v1/columns.json`: the 60 input columns in order, with group and
  origin.
- `components/primary_substation_nn_v1/standardisers.json`: mean and standard deviation of the 37
  lag-free columns (float32 arithmetic, then clip at plus or minus 5), the day-lag and week-lag
  value statistics (float64), the 14 `trailing_weather` columns' mean and standard deviation
  (float32, no clip), and the per-Primary target mean and standard deviation.
- `components/primary_substation_nn_v1/offset_knots.json`: number of offset knots and the date of
  each knot. The values are in the weight files (`knots_old`, `knot_new`).
- `components/primary_substation_nn_v1/expected_weather_rows.parquet`: the expected-weather rows
  that the fixtures read, raw and standardised, with the source run's origin time. The rule that
  builds every row is in `config.json` (`expected_weather.rule`).
- `components/primary_substation_nn_v1/weights/seed<N>.npz`: the tensors of the neural network class
  `AuxLagMdn` (stage `ft`) as numpy arrays keyed by the tensors' names, loadable with `numpy.load`.
  Production can read the file without `torch`.
- `components/primary_substation_nn_v1/weights/seed<N>.pt`: the same tensors as a `torch`
  `state_dict`, for research code. Production does not read it.
- `components/primary_substation_nn_v1/weights/weights_index.json`: every tensor's name, shape, and
  size, and a mark on the tensors that inference does not use (`mixer_pre.*`, `head.*`).
- `fixtures/primary_substation_nn_v1/origin=<date>/`: one folder per fixture origin (native 09:00
  UTC origin):
    - `ens_native.parquet`: the raw 51-member values at the native steps, before interpolation, for
      each Primary's H3 cell.
    - `ens_halfhourly.parquet`: the same members after interpolation, at half-hours, with wind speed
      and the lead in hours.
    - `ens_summary.parquet`: the member mean and standard deviation that the network reads
      (before the precipitation `log1p`), equal to the summary file that the research run read.
    - `input_matrix.parquet`: one row per (Primary, valid half-hour): keys, then `raw__<column>` and
      `std__<column>` for each of the 60 columns. For a lag, `raw__` holds the power as a fraction
      of effective capacity (NaN when missing).
    - `lag_and_expected_rows.parquet`: for each Primary, the 336 half-hours that the lags and the
      expected-weather table read at this origin: the cleaned power (fraction of effective capacity;
      NaN when missing) and the expected-weather row, raw and standardised.
    - `outputs_native.parquet`: 9 raw network outputs and 13 quantiles per seed (fraction of
      capacity, native 09:00 origin, sorted into ascending order), and the seed mean after the sort.
    - `outputs_contract.parquet`: the 12:00 contract rows in megawatts: per seed, and the seed mean
      after the sort (672 half-hours per Primary).
    - `outputs_lags_removed.parquet`: the same quantiles with both lags set to the missing
      encoding (value 0, flag 1, largest age code), which the check reproduces from the standard
      matrix.

## Adding components

**A later bundle can add the K1 network and the Candidate without changing the format.** Each
network gets its own folder `components/<name>/`, its own `components.<name>` entry in
`manifest.json` (kind, seeds, file list), its own `components.<name>` section in `config.json`, and
its own `fixtures/<name>/`. The Candidate also needs the table T, the neighbour list, and the K1
step-2 weights; they become further files named in its manifest entry. Files that every component
shares (`config.json` `shared`, `primaries.json`) stay at the top level, and
`bundle_format_version` changes when a file is added or removed, when a file changes meaning, or
when the quantile levels change.

## Fixture origins

The fixture origins are chosen to include Saturdays, a bank holiday or a clock change where the
refit month has one, and an origin with a missing week lag where one exists. `manifest.json` lists
them under `fixture_origins` and gives the counts of rows with a missing lag under
`export_checks`.
