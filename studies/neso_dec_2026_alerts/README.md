# NESO December 2026 supply-alerts study: raw data

The plan is in [`PLAN.md`](PLAN.md). The script `fetch_elexon.py` writes the raw data to
`data/studies/neso_dec_2026_alerts/raw/`. Each folder below holds one parquet file per request
chunk, named by the chunk's first publish time (`20250114T0000.parquet`) or first settlement date
(`2025-01-14.parquet`). A chunk of a source with no data in it is an empty file. Column names are
the Elexon field names in snake case, and every timestamp is UTC. All sources are
[Elexon BMRS Insights](https://bmrs.elexon.co.uk/api-documentation) data: *Contains BMRS data ©
Elexon Limited copyright and database right 2026.*

## Elexon folders

- `SYSWARN`: system warnings (publish time, warning type, free text), 1 November to 12 December
  2026.
- `NDF`, `TSDF`: day-ahead national and transmission demand forecasts, every issue
  (`publish_time`), for every `boundary`. `NDF` has the boundary `N` only.
- `INDO`, `ITSDO`: initial national and transmission demand outturn.
- `WINDFOR`: hourly wind forecast of the wind farms metered in the Balancing Mechanism, every issue.
- `FUELHH`: half-hourly generation outturn by fuel type.
- `AGWS`: actual or estimated wind and solar generation, used for the onshore and offshore split.
- `interconnectors`: half-hourly flow of each interconnector (`/generation/outturn/interconnectors`).
- `MELNGC`: indicated margin, boundary `N` only, every issue.
- `LOLPDRM`: loss-of-load probability and de-rated margin, every issue.
- `FOU2T14D`, `UOU2T14D`: availability 2 to 14 days ahead, by fuel and by Balancing Mechanism
  unit.
- `OCNMFD`: demand surplus forecast 2 to 14 days ahead.
- `REMIT`: unavailability messages; the `outage_profile` column is a JSON string. The publish range
  starts 60 days before each window, because a message can precede its outage by weeks.

## Windows

The days of the winters 2023/24, 2024/25, and 2025/26 (1 November to the end of February), and 1
November to 12 December 2026. Each range starts three days before the window (`REMIT`: 60) and
ends one day after it. A chunk that ends within 24 hours of the run is not fetched, so a re-run
after 13 December fills in the last days.

## `temperature`

`gb_daily_temperature.parquet` holds, for each UTC day, `era5_mean_c` (the ERA5 reanalysis through
Open-Meteo's archive API) and `previous_day1_mean_c` (Open-Meteo's `temperature_2m_previous_day1`,
the forecast issued one day earlier, with its default weather model). Each is the
population-weighted mean over ten cities, whose populations are in `fetch_elexon.py`. A day with
a missing hour at any city is absent. `_city_cache/` holds the hourly temperature of each city,
and `lineage.json` the sources, cities, and retrieval time. ERA5 is preliminary for about three
months after a day, so re-fetch before publishing and check the final form covers 7 and 8
December.

Open-Meteo is free for non-commercial use under
[CC BY 4.0](https://open-meteo.com/en/license); the page must credit it.

## Other files

`_measure/` holds the sample chunks of `--measure` and can be deleted. `ATTRIBUTION.txt` holds the
Elexon attribution line.
