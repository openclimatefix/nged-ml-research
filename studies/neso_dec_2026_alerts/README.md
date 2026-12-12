# NESO December 2026 supply-alerts study: raw data

The plan is in [`PLAN.md`](PLAN.md). The script `fetch_elexon.py` writes the raw data to
`data/studies/neso_dec_2026_alerts/raw/`. Each folder below holds one parquet file per request
chunk, named by the chunk's first and last publish time (`20250114T0000_20250115T0000.parquet`) or
first and last settlement date (`2025-01-14_2025-01-20.parquet`). A chunk of a source with no data
in it (only `SYSWARN` may have one in the past) is an empty file with no columns, so load a folder
with `pl.concat(frames, how="diagonal_relaxed")`. Column names are
the Elexon field names in snake case, and every timestamp is UTC. All sources are
[Elexon BMRS Insights](https://bmrs.elexon.co.uk/api-documentation) data: *Contains BMRS data ©
Elexon Limited copyright and database right 2026.*

## Elexon folders

- `SYSWARN`: system warnings (publish time, warning type, free text), every day of the windows
  below (so that an earlier notice day can be left out of the comparison days).
- `NDF`, `TSDF`: day-ahead national and transmission demand forecasts, every issue
  (`publish_time`), boundary `N` only.
- `INDO`, `ITSDO`: initial national and transmission demand outturn.
- `WINDFOR`: hourly wind forecast, every issue. It is within 2% of `AGWS` onshore plus offshore
  wind and 12% above `FUELHH` wind, so it is not limited to the wind farms metered in the Balancing
  Mechanism.
- `FUELHH`: half-hourly generation outturn by fuel type.
- `AGWS`: actual or estimated wind and solar generation, used for the onshore and offshore split.
  `AGWS` has no data from 27 November 13:30 to 4 December 08:30 UTC, and other half-hours are
  missing too.
- `interconnectors`: half-hourly flow of each interconnector
  (`/generation/outturn/interconnectors`), kept as a cross-check of `FUELHH`.
- `MELNGC`: indicated margin, boundary `N` only, every issue.
- `LOLPDRM`: loss-of-load probability and de-rated margin, every issue.
- `FOU2T14D`: availability 2 to 14 days ahead, by fuel.
- `OCNMFD`: demand surplus forecast 2 to 14 days ahead.
- `REMIT`: every revision of the unavailability messages whose event overlaps 1 November to 12
  December 2026, listed by event time and fetched in batches of 200 message IDs into
  `ids_<first>_<last>.parquet`. A second pass adds every other revision of each `mrid` held
  (`/remit/revisions`), including revisions whose event lies outside the window. An `mrid` that
  unrelated assets share brings in the revisions of all those assets. The `outage_profile` column
  is a JSON string. A re-run fetches only the IDs not yet in the files.

## Windows

The days of the winters 2023/24, 2024/25, and 2025/26 (1 November to the end of February), and 1
November to 12 December 2026. Each range starts three days before the window and ends one day after
it (`REMIT` covers 1 November to 12 December 2026 exactly). A chunk that ends within
24 hours of the run is not fetched, so a run after 13 December would fill in the last days.

## `temperature`

`gb_daily_temperature.parquet` holds, for each UTC day, `era5_mean_c` (the ERA5 reanalysis through
Open-Meteo's archive API), `previous_day1_mean_c`, and `previous_day2_mean_c` (Open-Meteo's
`temperature_2m_previous_day1` and `temperature_2m_previous_day2`, the forecasts issued one and two
days earlier, with its default weather model). Each is the weighted mean over 12 points in 11 GB
regions (Scotland has two points), weighted by approximate mid-2022 regional populations written in
`fetch_elexon.py`. The weights are approximate Office for National Statistics values and were not
checked against the Office for National Statistics. A day with a missing hour at any point is
absent, and a chunk whose last day has a missing hour is not cached. `_city_cache/` holds the
hourly temperature of each point, and `lineage.json` the sources, points, and retrieval time. ERA5
values for the last months are preliminary (ERA5T). To re-fetch them, delete the 2026 files in
`_city_cache/era5/` and run again.

Open-Meteo is free for non-commercial use, and this study is non-commercial research (confirmed on
12 December 2026). The data are under [CC BY 4.0](https://open-meteo.com/en/license); the page must
credit it.

## Other files

`_measure/` holds the sample chunks of `--measure` and can be deleted. `ATTRIBUTION.txt` holds the
Elexon attribution line.
