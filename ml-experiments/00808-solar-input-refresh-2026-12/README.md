# Experiment 808: refresh of the solar forecast's research inputs to 2026-11-30

**Every stale research table of the solar network now reaches 2026-11-30.** No weather model was
fitted. Stored rows were never rewritten: each extended table is a new file holding the stored rows
followed by the new rows, and a SHA-256 comparison of 48 stored files before and after found no
change. The 48 hashes, with file names relative to the data folder, are in
`stored_file_hashes.sha256`; check them with `sha256sum -c` from the data folder. Nothing was paid for, and the downloads came to under 1 MB.

## What was extended

All paths are under `DATA_PATH_INTERNAL/ml-experiments/00808-solar-input-refresh-2026-12/`.

| Table | Stored last date | New last date | Rows added per farm | New file |
|---|---|---|---|---|
| Analysis weather of experiment 791 (hourly CAMS and ERA5) | 2026-10-31 23:00 | 2026-11-30 23:00 | 1,440 | `inputs/analysis_half_hours_791/FARM.parquet` |
| Analysis weather of experiment 795 (15-minute CAMS irradiance) | 2026-10-31 23:00 | 2026-11-30 23:00 | 1,440 | `inputs/analysis_half_hours_795/FARM.parquet` |
| ERA5 extras (dew point, pressure, precipitation, wind) | 2026-11-15 23:00 | 2026-11-30 23:00 | 7,200 over 20 cells | `inputs/era5_extra_merged/` |
| ECMWF ENS inputs of experiment 792 | run of 2026-11-27 | run of 2026-11-30 (valid to 2026-12-14 11:30) | 631 (A), 636 (B), 633 (C), 639 (D), 633 (E), 642 (F); 3 new runs, 2026-11-28, 2026-11-29, 2026-11-30 | `ens_extended/FARM.parquet` |

Each analysis table holds one row per half-hour, night included. The farm labels are `A` to `F`.

## Downloads

- **Hourly CAMS at the farms** (Atmosphere Data Store, `cams-solar-radiation-timeseries`),
  2026-11-01 to 2026-11-30: `studies/beam_diffuse_split/fetch_cams.py` with
  `ERA5_FIRST_DATE=2026-11-01 ERA5_LAST_DATE=2026-11-30 ERA5_OUTPUT_SUFFIX=_2026-11-01_2026-11-30`.
  It wrote `beam_diffuse_cams_2026-11-01_2026-11-30.parquet` (4,320 rows) beside the stored files in
  `CAMS_SITE_POINTS_DIR`.
- **Open-Meteo ERA5 irradiance and temperature at the 20 cells**: the same environment variables
  with `studies/beam_diffuse_split/fetch_era5_open_meteo.py` wrote
  `beam_diffuse_open_meteo_2026-11-01_2026-11-30.parquet` (14,400 rows).
- **ERA5 extras**: `e00808_fetch_era5.py`, a copy of experiment 791's script with the dates and the
  output folder changed, fetched 2026-11-01 to 2026-11-30 (14,400 rows). Its first 15 days repeat
  stored rows and agree with them exactly.
- **15-minute CAMS** was already stored to 2026-12-01 00:00 by experiment 795's extension. The
  hourly CAMS and the Open-Meteo temperature frame ended on 2026-10-31, which is why those two
  downloads were needed.
- **ENS**: no download. The local ECMWF ENS table holds all 51 members for every run to 2026-12-14.

## Scripts

- `e00808_inputs.py` runs experiment 791's and experiment 795's unedited builders after moving
  their module-level end dates, and writes the extended analysis tables.
- `e00808_ens_extras.py` runs experiment 792's unedited builder for the runs of 2026-11-25 to
  2026-11-30 with the sun grid extended to 2026-12-18, and `e00808_ens_merge.py` appends the runs
  after 2026-11-27 to the stored rows.
- `e00808_validate.py` runs the checklist and writes `validation.json`.

## Validation

**Each rebuilt stored row equals the stored row exactly.** The analysis tables for both experiments
(all six farms), the ERA5-extras overlap, the CAMS and Open-Meteo overlaps, and the ENS overlap
(runs of 2026-11-25 to 2026-11-27, 640 to 652 rows per farm) all have a largest absolute difference
of 0. The full per-farm numbers are in `validation.json`.

- **Row counts:** the 4,320 hourly CAMS rows, 14,400 Open-Meteo rows, and 14,400 extras rows equal
  the expected counts exactly. The 15-minute CAMS holds 2,884 rows per farm after 2026-10-31 23:00.
  Each farm's new analysis rows number 1,440, as expected.
- **Gaps and duplicates:** none. The new stamps are 30 minutes apart, and no key repeats.
- **Nulls and NaNs:** none in the analysis tables or the raw downloads. In the ENS tables the
  `actual` column is null for 86 of the 631 new rows of farm A, where power was not yet observed,
  as in the stored rows.
- **Ranges:** irradiance 0 to 327 W/m2 (November maximum, against 909 in the stored summer rows),
  temperature 2.0 to 12.1 deg C at farm A (-1.3 to 12.1 at farms B, D, and F), pressure 97,510 to
  103,760 Pa at farm A, relative humidity 52.9 to 100% at farm A, precipitation never negative,
  and the ERA5 dew point never above the air temperature.
- **Hour-of-day profile:** a single midday peak, 184 W/m2 (experiment 791) and 190 W/m2
  (experiment 795) at 12:00 UTC at farm A, no irradiance before 07:00 or after 17:00 UTC, and no
  irradiance at night in the ENS rows. The profile is higher than November 2025's (173 W/m2 at
  12:00 UTC at farm A), which agrees with a sunnier month.
- **Stuck runs:** the longest run of an unchanged value in the new rows is 7 half-hours for
  temperature, 5 for pressure, and 3 for wind.
- **Step at the join:** the mean irradiance, temperature, and wind fall from the last week of
  October to the first week of November, as the season does. Pressure and relative humidity do not
  step.
- **Cross-check of two sources:** the new half-hourly irradiance from hourly CAMS (experiment 791)
  and from 15-minute CAMS (experiment 795) correlate at 0.993 to 0.995 at every farm.
- **ENS rows:** every new run has the 14 day bands and leads of 12 to 347.5 hours, with 210 to 211
  rows at farm A and no duplicate keys. The mean 2-metre temperature of the three new runs at farm A
  is 7.0 deg C against 6.7 deg C for the seven runs before, and no input steps beyond what a
  change of weather gives.
- **Timestamp convention:** analysis stamps are half-hour ends in UTC, as before. The 15-minute
  CAMS file marks the end of each interval.

## Bugs found

**Bug 1: experiment 666's sun grid stops on 2026-11-17, so the first analysis rebuild silently
stopped at 2026-11-17 05:30.** `e00666_common.SOLAR_GRID_END` bounds the half-hour grid that
experiment 791's builder filters on, and the builder raised no error because it filters the grid
instead of checking its length. The first rebuild gave 781 new rows per farm instead of 1,440. The
validation found it as a last stamp of 2026-11-17 05:30 and a row count that did not match the
48 half-hours per day. `e00808_inputs.py` now moves `SOLAR_GRID_END` to 2026-12-02 and raises unless
each farm has exactly 1,440 new rows. A later rebuild of the stored rows still equals them exactly.

**The ENS builder's own grid ends on 2026-12-14 00:00.** I found it by reading the builder's
`GRID_END` before building, once the first analysis bug showed that builders filter their grids
without complaint: the run of 2026-11-30 has half-hours up to 347.5 hours later, which is
2026-12-14 11:30, so the last half-hours of its 14th day band would have been dropped. No build had
failed. `e00808_ens_extras.py` moves `GRID_END` to 2026-12-18. `e00808_ens_merge.py` now raises
unless there are exactly 3 new runs and each holds all 14 day bands.

**Minor, not corrected:** at the first or last half-hour of daylight, 1 to 3 rows per farm in the
experiment 795 table have a slightly negative sun elevation and an irradiance above 1 W/m2. The
15-minute CAMS irradiance and the apparent zenith disagree by a few minutes at twilight. The
stored rows of the earlier months of the same table behave the same way.

## Not done

The 2026-12 calibrator fold belongs to the later export.
