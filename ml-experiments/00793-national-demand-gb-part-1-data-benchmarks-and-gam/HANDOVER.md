# Experiment 793 handover

**State: the code took the fixes of the whole-folder review (the embedded archive's June 2026
change, the scorer's `last_week_mw`, and the nits) and waits for one more review of the batch; the
non-weather fetches and the population table have run, the 925 hPa and ERA5 fetches are running,
and no real table build or fit has run.** The scripts have changed since the re-review, so the
review markers in `review/` no longer match them and must be rewritten after the next review. The
plan is `docs/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/result.md`.

## What has run

- `e00793_fetch.py measure`: one chunk of each non-weather source, into `.claude/scratch/e00793/`.
- `e00793_dynamical.py commit-times`: wrote `tables/ens_commit_times.parquet`. Dynamical's history
  gives 88 of the production table's 2,249 runs a commit time (16 September to 12 December 2026).
  73 of them arrived 8.2 to 8.7 hours after initialisation; the 15 runs of 3 to 17 November 2026
  were committed together at 15:08 UTC on 17 November, after an outage. Every older run assumes
  initialisation plus 9 hours. An independent check of the store confirmed the commit-time rule.
- `e00793_dynamical.py measure`, re-run after the download review: one run of the 925 hPa
  temperature (15 January 2026) passed `validate_run`. The process received 28.7 MB, the shard
  indexes counted 28.1 MB, and 3.4 MB was stored, so about 63 GB and 7.7 GB for all 2,249 runs
  (caps 100 GB and 10 GB). The result is `review/t925_measurement.json`.
- An ENS reduction smoke on one real run with uniform weights (0.7 s per run, nothing written).
- Fetches and checks run on 12 December 2026 at head 2b7471751: `e00793_fetch.py elexon`, `agv`,
  `neso`, `geography`, and `calendar`; `e00793_population.py` (real run); the sequential 925 hPa fetch
  was stopped after 37 runs and restarted as `e00793_dynamical.py fetch --workers 3`; the ERA5
  first-chunks fetch was started; the data-validation pass on every fetched source; and the smoke
  runs of `ens`, `tables` (without `national`, `era5`, `origins`), and `gam --p0`. The smoke run of
  `tables` found that `parse_dates` reads NESO's 2023 dates (`29-Oct-23`) as the year 23, so
  `national` and everything after it waits for a fix. The detail is in
  `.claude/scratch/e00793_smoke/smoke_summary.md`.
- Second smoke rerun at head c47a8a4d4 (2026-12-12): `tables --smoke` for `national`, `calendar`,
  `ndf`, `regional`, and `origins` (on the 3 smoke ENS runs), and `benchmarks --smoke --month
  2025-01` (peak 4.88 GB) succeed. `gam --smoke` waits for `era5_national` (the ERA5 build), and
  the real `score --smoke` waits for a GAM fit; a stand-in run of the scorer on placeholder fits
  wrote every output for all three origins. The detail is in
  `.claude/scratch/e00793_smoke/smoke_summary.md`, section "Second rerun".
- NESO changed its embedded forecast archive in mid-June 2026 (issue minute, rows per issue, and
  clock); the reader checks the clock on issues before 1 June 2026 only and gives a later issue the
  later of its two possible times. The sealed run needs a convention check of its own for the
  archive from June 2026.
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
  Experiment 789's ERA5 fetch shares the Climate Data Store account, so this fetch runs one request
  at a time while that fetch is running.

## Working decisions for the maintainer's review

- The 12:00 UTC origin is defined only in the GB settings (`GbSettings.origins`).
- GAM training rows from 2016 to 2018 read the embedded solar capacity in NESO's historic demand
  data, before the embedded forecast archive starts.
- The regional estimated share comes from experiment 773's per-GSP flags and is missing before
  December 2021.
- The ENS reduction drops a member with a missing value from every variable of its run (one
  member of one run, 5 September 2024), recorded in `dropped_members`; approved by the manager.
- Resume rule (the manager, 2026-12-13): `e00793_gam.py` skips any fold whose
  `fits/<fold>.parquet` exists, without checking it. Empty `fits/` after any `.py` change, and run
  real folds only from a clean `fits/`. At the start of the real run write the marker fingerprint
  to `fits/RUN_FINGERPRINT.txt`, and check it matches before any resume.
- The GAM clamps each local hour's forecast `solar` to its training range (working decision
  2026-12-13, after the April 2025 smoke folds blew up at local hour 23); approved by the manager.
  Counts go in result.md; any daylight-hour clamp goes to the manager before continuing.
- Deferred: school holidays, MIDAS stations, the DFS utilisation report, the regional day-lag
  ratio, the NDF live capture, figures, and the GSP-location cross-check.

## How every script runs

Every script runs inside a memory-capped `systemd-run` scope on cores 0 to 7, with one BLAS thread,
on the worktree's `.venv/bin/python` directly. The snap-installed `uv` moves each `uv run` process
into a cgroup of its own, so a `uv run` inside the scope escapes `MemoryMax`, `MemorySwapMax`, and
`AllowedCPUs`, and `systemctl stop` does not stop its Python process. Run `uv sync` once first, then:

```bash
E=ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam
F=ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam
systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 -p AllowedCPUs=0-7 \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4 \
  PYTHONPATH="$PWD/$E:$PWD/$F:$PWD/studies/market_downloads:$PWD/studies/weather_downloads" \
  /usr/bin/time -v "$PWD/.venv/bin/python" "$E/<script>.py" <arguments>
```

`DATA_PATH_INTERNAL` and the three dummy `NGED_S3_BUCKET_*` variables are set as `CLAUDE.md`
says. `e00793_dynamical.py` and `e00793_era5.py` import `lineage` from
`studies/weather_downloads`, and `e00793_fetch.py` imports from `studies/market_downloads`.

The ERA5 script also needs `cdsapi`, `ecmwf-datastores-client`, and `netCDF4`, which the
project's dependencies do not include. Check with
`.venv/bin/python -c "import cdsapi, netCDF4, ecmwf.datastores"`. If that fails, install them
into the same environment with
`uv pip install --python .venv/bin/python cdsapi ecmwf-datastores-client netCDF4`. A later
`uv sync` removes them again, so repeat the check before each ERA5 run.

**`MemoryMax=8G` holds until a phase's peak has been measured.** `/usr/bin/time -v` prints the
peak as "Maximum resident set size". Set `MemoryMax` for each full phase to 1.5 times the peak
measured for that phase, rounded up to a whole GB, and stop and ask before raising any limit above
16 GB. Two phases are known to need more than the default:

- **`e00793_fetch.py neso` peaked at 11.2 GB resident** under an 8 GB scope, measured by
  `/usr/bin/time -v`; the scope did not kill it. Run it with `MemoryMax=16G`.
- **`e00793_benchmarks.py` peaked at 4.88 GB on one month** (smoke, 2025-01) and 5.17 GB on four
  months; most of it is `read_agv`. Measure the full run's peak; 12G is the safe limit.

**Tally the GAM's CPU-hours as the folds run.** `run_fold` prints each fold's seconds; after each
origin, add them to a running total in this file. The line is 13 CPU-hours, and the fits stop to
ask at 11 CPU-hours.

| Origin and weather | Folds | CPU-hours | Running total |
|---|---|---|---|
| (none run yet) | 0 | 0 | 0 |

**Real runs outside the GAM (CPU time, user plus system, from `/usr/bin/time -v`).** Logs are in
the data folder's `logs/real_<phase>.log` and `logs/time_real_<phase>.txt`.

| Phase (2026-12-12) | Limit | Wall | Peak RSS | CPU-hours | Running total |
|---|---|---|---|---|---|
| `tables --only national,calendar,ndf,regional` | 10G | 67 s | 6.27 GB | 0.05 | 0.05 |
| `benchmarks` (every development month) | 12G | 173 s | 4.79 GB | 0.17 | 0.22 |

The benchmarks wrote 29,925 national rows per origin (all scored at 09:00 and 12:00 UTC, 19,513 at
08:00 UTC) and 418,978 regional rows per origin; every row passes the look-ahead rules.

## Order of work after the review

1. Write `review/code_review.json` (the reviewer's verdict; body from `e00793_gate.py`).
2. `e00793_fetch.py elexon`, `agv`, `neso`, `geography`, `calendar`.
3. `e00793_population.py`, which writes `tables/population_era5.parquet` once the code review's
   marker matches the scripts.
4. The ERA5 fetch, once `review/era5_download_review.md` ends in `PASS`:
    1. Check whether experiment 789's ERA5 fetch is running: `systemctl --user is-active
       e00789-fetch-era5`. While it reports `active`, run with `--max-requests 1`; once it reports
       anything else, `--max-requests 2`. Each request waits at most 12 hours for the Climate Data
       Store.
    2. Run `e00793_era5.py fetch --first-chunks 2 --max-requests 1`, which fetches the first
       half-year of `t2m` and `ssrd` (January to June 2016).
    3. Validate those two chunks with the `data-validation` skill. The `ssrd` hour-of-day profile,
       averaged over Great Britain, must be symmetric about roughly 12:30 UTC. A profile peaking
       an hour early or late means the accumulation's label convention is wrong.
    4. Run the rest with `e00793_era5.py fetch` and the `--max-requests` value from step 1. Ctrl-C
       or `SIGTERM` deletes the requests queued at the Climate Data Store and stops; a re-run
       resumes from the stored chunks.
    5. `e00793_era5.py build`, which writes `inputs/era5/era5_population_weighted.parquet`. Then run
       the `data-validation` skill on that table and write its results to `validation.json` beside
       it.
5. The 925 hPa fetch, once `review/t925_download_review.md` ends in `PASS`: stop the running
   sequential fetch first (two processes would overwrite `transfer.json` and clash on the shared
   `.partial` name), then run `e00793_dynamical.py fetch --workers 8` (1 to 8 runs at once). Each
   run is validated before it is written, a run missing from Dynamical's store is skipped and
   counted, and the fetch writes `lineage.json` and a README beside the stores. A fetch that is
   running keeps going until the new head has its review markers; the restarted fetch skips every
   run already on disk.
6. The data-validation pass on every fetched source. Besides the skill's checks, confirm that INDO
   starts by April 2016: a later start shortens the GAM's training rows without an error. The
   fetched INDO starts on 1 March 2016.
7. The smoke run of every phase with `--smoke`, measuring each phase's peak memory as above.
8. `e00793_ens.py --workers 6`, `e00793_tables.py`, `e00793_gam.py --p0`, the folds of each origin
   (`--origin 09utc|12utc|08utc`, and `--weather era5` at 09utc), `e00793_benchmarks.py`, and, after
   `review/smoke_review.json`, `e00793_score.py`. `e00793_tables.py` prints the hours that read the
   day-ahead ENS fallback; expect the 24 hours of 4 January 2024.
