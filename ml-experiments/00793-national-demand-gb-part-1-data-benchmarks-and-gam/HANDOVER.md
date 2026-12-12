# Experiment 793 handover

**State: the code has been revised after its first Opus code review and waits for the re-review; no
bulk download, table build, or fit has run.** The plan is
`docs/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/result.md`.

## What has run

- `e00793_fetch.py measure`: one chunk of each non-weather source, into `.claude/scratch/e00793/`.
- `e00793_dynamical.py commit-times`: wrote `tables/ens_commit_times.parquet`. Dynamical's history
  gives 88 of the production table's 2,249 runs a commit time (16 September to 12 December 2026).
  73 of them arrived 8.2 to 8.7 hours after initialisation; the 15 runs of 3 to 17 November 2026
  were committed together at 15:08 UTC on 17 November, after an outage. Every older run assumes
  initialisation plus 9 hours.
- `e00793_dynamical.py measure`: one run of the 925 hPa temperature, 27 MB received and 3.4 MB
  stored, so about 61 GB and 7.7 GB for all 2,249 runs (caps 100 GB and 10 GB). The fetch counts
  its own transfer from the shard indexes: 28.1 MB for that run.
- An ENS reduction smoke on one real run with uniform weights (0.7 s per run, nothing written).
- Probes of a few rows: NRS's Scottish output-area CSV and centroid shapefile, and NESO's embedded
  archive (which showed that `Forecast_Datetime` is London local time).

## Decisions approved by the manager

- **CPU line:** 13 CPU-hours on cores 0 to 7, with a stop to ask at 11. The 08:00 UTC origin runs on
  the April to September months of the development window only (20 folds), and the `GK-era5`
  check on the 12 months of 2025 (`GbSettings.era5_check_months`). All 41 folds run at 09:00 and
  12:00 UTC. Projection: 114 folds at about 330 s, about 10.5 CPU-hours.
- **ERA5:** the experiment fetches its own GB ERA5 with `e00793_era5.py`, adapted from experiment
  789's downloader. It starts in January 2016, not January 2022 as the decision stated, because the
  GAM trains on ERA5 from April 2016 and a fold refuses more than 0.1% forward-filled weather.

## Working decisions for the maintainer's review

- The 12:00 UTC origin is defined only in the GB settings (`GbSettings.origins`).
- GAM training rows from 2016 to 2018 read the embedded solar capacity in NESO's historic demand
  data, before the embedded forecast archive starts.
- The regional estimated share comes from experiment 773's per-GSP flags and is missing before
  December 2021.
- Deferred: school holidays, MIDAS stations, the DFS utilisation report, the regional day-lag
  ratio, the NDF live capture, figures, and the GSP-location cross-check.

## Order of work after the review

1. Write `review/code_review.json` (the reviewer's verdict; body from `e00793_gate.py`).
2. `e00793_fetch.py elexon`, `agv`, `neso`, `geography`, `calendar`.
3. `e00793_population.py`, which writes `tables/population_era5.parquet`.
4. A fresh reviewer passes `e00793_era5.py fetch` and writes `review/era5_download_review.md`
   ending in `PASS`; then `e00793_era5.py fetch` and `e00793_era5.py build`, which writes
   `inputs/era5/era5_population_weighted.parquet`.
5. A fresh reviewer passes `e00793_dynamical.py fetch` and writes `review/t925_download_review.md`
   ending in `PASS`; then run the fetch.
6. `e00793_ens.py --workers 6`, `e00793_tables.py`, `e00793_gam.py --p0`, the folds of each origin
   (`--origin 09utc|12utc|08utc`, and `--weather era5` at 09utc), `e00793_benchmarks.py`, and, after
   `review/smoke_review.json`, `e00793_score.py`.

Every script needs `PYTHONPATH` with this folder and the folder of experiment 778; the fetch also
needs `studies/market_downloads`, and the ERA5 script `studies/weather_downloads` and
`uv run --no-sync --with cdsapi --with netCDF4`. Everything runs inside the memory-capped
`systemd-run` scope.
