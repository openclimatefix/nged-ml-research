# GSP bundle: manifest check against production's loader

**The GSP bundle passes production's file checks, and production's loader cannot yet load it.**
The loader in `nged-substation-forecast` implements one recipe, `primary_substation_nn_v1`, and
rejects the GSP bundle's component kind, `gsp_lag_network`. Research cannot supply that recipe, so
production has work to do before the bundle can serve.

**The bundle holds only two grid supply points (GSPs): series 28 (D1) and series 27 (D6).** It does
not hold the 14 GSP groups, and it holds no national series. Serving the 14 groups needs a separate
bundle, which this page does not cover.

## What changed in the manifest

- **A copy, not a re-export.** The new bundle is a copy of the bundle of [experiment 776](result.md)
  (a refit of the GSP lag network on readings up to December 2026), made by
  `e00776_prod_ready.py`. Every weight file is copied unchanged, so nothing was refitted. The new
  bundle is in `bundle_prod_ready/2026-12` of experiment 776's folder under `DATA_PATH_INTERNAL`,
  and the original in `bundle/2026-12` is unchanged.
- **Library versions.** The manifest's `library_versions` gains `holidays` 0.110 and `pvlib` 0.16.1.
  Both are the versions in the `uv.lock` of research commit `d2d4683c`, which the manifest names as
  the commit that exported the bundle. The script reads them from that commit, so the record is the
  versions the bundle was built with.
- **Torch.** The manifest already records `torch` 2.15.0, the version that [production PR #1757
  (Move the torch pin from 2.14.1 to 2.15.0)](https://github.com/openclimatefix/nged-substation-forecast/pull/1757)
  pins, so the field needed no change.
- **No `libraries_not_applicable`.** [Production PR #1758 (Let a bundle state that holidays or
  pvlib is not applicable to
  it)](https://github.com/openclimatefix/nged-substation-forecast/pull/1758) lets a manifest list a
  library the bundle does not use. The GSP network's input columns use both libraries, so the list
  stays absent.

## Why the manifest records both libraries

**The 60 input columns include features that research computes with `pvlib` and `holidays`.** The
columns `cos_zenith`, `sin_azimuth`, and `cos_azimuth` come from a solar-position calculation, and
`bank_holiday`, `nearest_days`, `nearest_inside`, and the three Christmas columns come from the
England calendar of `holidays`. A production recipe that rebuilds those columns will use both
libraries, and the `raw__` columns of the fixtures are the values it must reproduce.

**The two versions of `holidays` give the same England bank holidays.** Research now pins `holidays`
to 0.107 to match production ([research PR #549 (Pin holidays to 0.107 to match
production)](https://github.com/openclimatefix/nged-ml-research/pull/549)), and the bundle was built
under 0.110. A review of this page compared the England bank holidays for 2019 to 2028 and found
them identical under the two versions. The manifest still records 0.110, because it states what the
bundle was built with.

**Production's check will fault until production's `holidays` version equals the recorded one.**
`library_faults` compares each recorded version with the installed version exactly. With production
at 0.107, it reports `holidays 0.107 is installed, the bundle needs 0.110`. The fix is either to
move production to 0.110 or to change the recorded version to 0.107, which the identical holidays
make safe for the features and which the maintainer has to decide.

## Loader checks that were run

- **`bundle_faults`** (`scripts/deploy/verify_bundle.py`, production main at merge commit
  579ec1350): no faults. Every file matches its SHA-256, and no file is missing or unlisted.
- **`library_faults`** compares the installed version of `holidays`, `pvlib`, and `torch` with
  the manifest's `library_versions`, and accepts a library named in `libraries_not_applicable`
  instead. It reported two faults. The `holidays` fault is the one described above. The `torch`
  fault, 2.14.1 installed against 2.15.0 needed, comes from the old virtual environment of the
  production checkout on the workstation and not from the bundle.
- **`load_bundle`:** raises `ValueError: bundle recipe 'gsp_lag_network' is not implemented; only
  'primary_substation_nn_v1' is`.
- **The forecast comparison was not run.** No production code can run this network, so there is
  nothing to compare with the forecasts of experiment 776. `reference_check.py` in the bundle
  reproduces the stored outputs in `numpy` and is the defence against training-serving skew
  meanwhile.

## What production has to accept to serve this bundle

- **Recipe.** Component kind `gsp_lag_network`, one component named `gsp_lag`,
  `bundle_format_version` `"2"`, and two seeds (0 and 1) whose quantile outputs are averaged after
  sorting, then sorted again. The network is `PartDMdn`, the mixture-density lag-encoder network of
  [experiment 574](../00574-part-d-primaries-only-modular-recipe-lag-encoder-offset-and-add-one-arms/result.md)
  (which tested add-ons to that network at the Primaries), with three mixture components, a log
  standard deviation clamp of [-3, 3], and a 13-level quantile read-out by 40-step bisection over a
  range of 40. The `weights/seed<N>.npz` files hold the tensors and `reference_check.py` holds the
  forward pass.
- **Inputs, 60 columns** in the order of `components/gsp_lag/columns.json`:
    - 7 ensemble-mean weather columns and 7 ensemble standard-deviation columns;
    - 21 date-time columns: the solar cosine of the zenith angle, the sine and cosine of the
      azimuth, four hour-harmonic columns, seven day-of-week indicators, and seven calendar
      columns (COVID period, three Christmas columns, bank holiday, and two distance-to-nearest-
      holiday columns);
    - 2 lead columns;
    - 9 lag columns: the value, the missing flag, and the age of the day lag and of the week lag,
      the grid index of each lag, and the knot position;
    - 14 trailing-weather and previous-day CAMS columns.
- **Lags.** The newest lag is 7 half-hours older than the native origin. The day lag and the week
  lag step back in whole days and weeks from the target, as `config.json` states. A lag value is
  cleaned power divided by effective capacity, and a missing lag takes the age codes in
  `config.json`.
- **Standardisation.** `standardisers.json` holds four groups. In `x37`, the mean and standard
  deviation apply only to the 16 columns where `mask` is true: the 14 weather columns,
  `christmas_days`, and `nearest_days`. The other 21 of the 37 lag-free columns pass through
  unchanged. The `lag` group holds the statistics of the day-lag and week-lag values, and `b1`
  holds the mean and standard deviation of the 14 trailing-weather columns. The input clip is 5
  standard deviations.
- **Target scale.** The `target` group of `standardisers.json` holds a mean and a standard
  deviation for each series, which turn the bisection output back into a fraction of capacity.
- **Offset knots.** One knot per month, with the position column interpolated as
  `offset_knots.json` states.
- **Expected-weather rows.** `components/gsp_lag/expected_weather_rows.parquet` holds the
  float16 expected-weather rows, keyed by series and grid index, that the lag encoder reads.
- **Output.** 13 quantiles as a fraction of capacity at the native 09:00 UTC origin, relabelled
  to a 12:00 UTC origin, multiplied by `capacity_mw`, covering 672 half-hours.
- **Fixtures.** `fixtures/gsp_lag/origin=<date>/` holds five origins with every column before and
  after standardisation, so production can test its feature builders against them.
- **`primaries.json`.** The file keeps the Primary bundle's name, and production's reader describes
  it as the 16 Primaries, although this bundle lists the two GSPs in `primary_index` order.

## What production still has to do

- Add a `gsp_lag_network` recipe to the loader and its serving code, and tests against the fixtures.
- Make the `holidays` version recorded in the manifest and the version production installs agree.
- Run `verify_bundle.py` against the bundle in an image that holds torch 2.15.0.
