# GSP bundle: manifest check against production's loader

**The GSP bundle passes production's manifest and file checks, and production's loader cannot yet
load it.** The loader in `nged-substation-forecast` implements one recipe,
`primary_substation_nn_v1`, and rejects the GSP bundle's component kind, `gsp_lag_network`. Research
cannot supply that recipe, so production has work to do before the bundle can serve.

**The bundle holds only 2 grid supply points (GSPs): series 28 (D1) and series 27 (D6).** It does
not hold the 14 GSP groups, and it holds no national series. Serving the 14 groups needs a separate
bundle, which this page does not cover.

## What changed in the manifest

- The new bundle is a copy of the bundle of [experiment 776](result.md), made by
  `e00776_prod_ready.py`. Every weight file is copied unchanged, so nothing was refitted or
  re-exported.
- The manifest's `library_versions` gains `holidays` 0.107 and `pvlib` 0.16.1, the versions that
  both research's `uv.lock` and production's `uv.lock` hold. Production's `verify_bundle.py`, which
  [production PR #1758 (Let a bundle state that holidays or pvlib is not applicable to
  it)](https://github.com/openclimatefix/nged-substation-forecast/pull/1758) changed, then
  requires the installed versions to match. The manifest has no `libraries_not_applicable`, because
  the GSP network's input columns use both libraries.
- The manifest already records `torch` 2.15.0, the version that [production PR #1757 (Move the
  torch pin from 2.14.1 to 2.15.0)](https://github.com/openclimatefix/nged-substation-forecast/pull/1757)
  pins, so the field needed no change.
- The new bundle is in `data/ml-experiments/00776-gsp-arm-r-refit-2026-12/bundle_prod_ready/2026-12`.
  The original bundle in `bundle/2026-12` is unchanged.

## Why the manifest records both libraries

**The 60 input columns include features that research computes with `pvlib` and `holidays`.** The
columns `cos_zenith`, `sin_azimuth`, and `cos_azimuth` come from a solar-position calculation, and
`bank_holiday`, `nearest_days`, `nearest_inside`, and the three Christmas columns come from the
England calendar of `holidays`. A production recipe that rebuilds those columns will use both
libraries, and the fixtures' `raw__` columns are the values it must reproduce. The bundle's
fixtures were exported under research's lock at the time; both lock files now hold the same two
versions, and research's pin of `holidays` to 0.107 is [research PR #549 (Pin holidays to 0.107 to
match production)](https://github.com/openclimatefix/nged-ml-research/pull/549). No library that the
GSP network lacks is listed as not applicable, because production's loader needs no such entry.

## Loader checks that were run

- **`bundle_faults`** (`scripts/deploy/verify_bundle.py`, production main at merge commit 579ec1350):
  no faults. Every file matches its SHA-256, and no file is missing or unlisted.
- **`library_faults`:** the `holidays` and `pvlib` checks pass, because the installed versions
  equal the recorded ones. The `torch` check reported 2.14.1 installed against 2.15.0 needed,
  because the production checkout's environment on the workstation still holds the old pin. That is
  a fault of the environment and not of the bundle.
- **`load_bundle`:** raises `ValueError: bundle recipe 'gsp_lag_network' is not implemented; only
  'primary_substation_nn_v1' is`.
- **The forecast comparison was not run.** No production code can run this network, so there is
  nothing to compare with the forecasts of experiment 776. `reference_check.py` in the bundle
  reproduces the stored outputs in `numpy` and is the defence against skew meanwhile.

## What production has to accept to serve this bundle

- **Recipe.** Component kind `gsp_lag_network`, one component named `gsp_lag`, `bundle_format_version`
  `"2"`, and two seeds (0 and 1) whose quantile outputs are averaged after sorting, then sorted
  again. The network is `PartDMdn` (experiment 574) with three mixture components, a log standard
  deviation clamp of [-3, 3], and a 13-level quantile read-out by 40-step bisection over a range of
  40. The `weights/seed<N>.npz` files hold the tensors and `reference_check.py` holds the forward
  pass.
- **Series.** The bundle covers two grid supply points (GSPs): series 28 (D1) and series 27 (D6),
  in `primary_index` order. It does not hold 14 GSP groups or a national series. The file
  `primaries.json` keeps the Primary bundle's name, and production's reader describes it as the
  16 Primaries.
- **Inputs, 60 columns** in the order of `components/gsp_lag/columns.json`: 7 ensemble-mean
  weather columns and 7 ensemble standard deviations; 21 date-time columns (solar cosine zenith
  and azimuth, two hour harmonics, day-of-week indicators, and the bank-holiday, Christmas, and
  COVID-period columns); 2 lead columns; 9 lag columns; and 14 trailing-weather and previous-day
  CAMS columns.
- **Lags.** The newest lag is 7 half-hours older than the native origin. The day lag and the week
  lag step back in whole days and weeks from the target, as `config.json` states. A lag value is
  cleaned power divided by effective capacity, with a missing flag and an age column, and a missing
  lag takes the age codes in `config.json`.
- **Standardisation.** The 37 lag-free columns, the lag values, and the 14 trailing-weather
  columns each have the means and standard deviations in `standardisers.json`. Values clip at 5
  standard deviations.
- **Offset knots.** One knot per month, with the position column interpolated as
  `offset_knots.json` states.
- **Output.** 13 quantiles as a fraction of capacity at the native 09:00 UTC origin, relabelled
  to a 12:00 UTC origin, multiplied by `capacity_mw`, covering 672 half-hours.
- **Fixtures.** `fixtures/gsp_lag/origin=<date>/` holds five origins with every column before and
  after standardisation, so production can test its feature builders against them.

## What production still has to do

- Add a `gsp_lag_network` recipe to the loader and its serving code, and tests against the fixtures.
- Run `verify_bundle.py` against the bundle in an image that holds torch 2.15.0.
