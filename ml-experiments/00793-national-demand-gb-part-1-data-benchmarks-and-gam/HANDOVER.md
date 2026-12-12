# Experiment 793 handover

**State: the code is written and waits for its Opus code review; no bulk download, table build, or
fit has run.** The plan is `docs/ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/result.md`.

## What has run

- `e00793_fetch.py measure`: one chunk of each non-weather source, into `.claude/scratch/e00793/`.
- `e00793_dynamical.py commit-times`: wrote `tables/ens_commit_times.parquet`. Dynamical's history
  covers 74 of the production table's 2,249 runs; the median run is complete 8.3 hours after its
  initialisation (about 08:20 UTC), one run came after 12:00 UTC.
- `e00793_dynamical.py measure`: one run of the 925 hPa temperature, 27 MB received and 3.4 MB
  stored, so about 61 GB and 7.7 GB for all 2,249 runs (caps 100 GB and 10 GB).
- An ENS reduction smoke on one real run with uniform weights (0.7 s per run, nothing written).

## Order of work after the review

1. Write `review/code_review.json` (the reviewer's verdict; body from `e00793_gate.py`).
2. `e00793_fetch.py elexon`, `agv`, `neso`, `geography`, `calendar`.
3. `e00793_population.py`, then hand `tables/population_era5.parquet` to the ERA5 session, which
   writes `inputs/era5/era5_population_weighted.parquet`.
4. A fresh reviewer passes `e00793_dynamical.py fetch` and writes `review/t925_download_review.md`
   ending in `PASS`; then run the fetch.
5. `e00793_ens.py --workers 6`, `e00793_tables.py`, `e00793_gam.py --p0`, the folds of each origin
   (`--origin 09utc|12utc|08utc`, and `--weather era5` at 09utc), `e00793_benchmarks.py`, and, after
   `review/smoke_review.json`, `e00793_score.py`.

Every script needs `PYTHONPATH` with this folder, the folder of experiment 778, and (for the fetch)
`studies/market_downloads`, and runs inside the memory-capped `systemd-run` scope.
