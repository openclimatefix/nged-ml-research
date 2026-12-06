"""Experiment 771: ENS summaries of the admitted public GSPs, from the production Delta table (CPU).

For every 00:00 UTC run from 2020-10-15 to 2026-11-30 that the table holds, writes
`inputs/ens_summary_gsps/init=YYYY-MM-DD.parquet`: the mean and the population standard deviation
over the 51 members of each weather column at each admitted GSP's H3 resolution-5 cell, in the
column layout of experiment 633's per-run files. The members are interpolated to half-hours by
production's `_upsample_nwp_to_half_hourly` before the mean and spread, which is what experiment
707's `run_summary` does for arm R's summaries, so the inputs have arm R's form. A run that the
table lacks is recorded in `inputs/ens_summary_gsps_missing.json`.

**Run it with the experiment folders on `PYTHONPATH`** (`source ml-experiments/00524*/env.sh`) and
`POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1` on the command line.

Usage: python e00771_summaries.py [--workers N] [--limit N]
"""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import e00707_prep as prep707  # ty: ignore[unresolved-import]
import e00771_common as k
import polars as pl


def gsp_targets() -> pl.DataFrame:
    """Return the admitted GSPs with the columns `run_summary` needs."""
    admitted = (
        pl.read_parquet(k.ADMISSION_TABLE)
        .filter(pl.col("summary_rank").is_not_null())
        .sort("summary_rank")
        .with_columns(rank=pl.col("summary_rank"))
    )
    return admitted.select(
        time_series_id=(pl.col("rank") + k.GSP_ID_BASE).cast(pl.Int32),
        h3_res_5=pl.col("h3_res_5"),
        latitude=pl.col("lat"),
        longitude=pl.col("lon"),
    )


def runs_in_table() -> set[datetime]:
    """Return the 00:00 UTC runs that have a partition folder in the NWP table."""
    import re

    pattern = re.compile(r"init_time=(\d{4}-\d{2}-\d{2})T00%3A00%3A00")
    folder = prep707.NWP_TABLE_PATH / f"nwp_model_id={prep707.NWP_MODEL_ID}"
    found = set()
    for path in folder.iterdir():
        match = pattern.match(path.name)
        if match is not None:
            found.add(datetime.fromisoformat(match.group(1)).replace(tzinfo=UTC))
    return found


def build_run(job: tuple[datetime, str]) -> str:
    """Write one run's summary of the admitted GSPs if absent; return a progress line."""
    run, out = job
    target = Path(out) / f"init={run:%Y-%m-%d}.parquet"
    if target.exists():
        return f"{run:%Y-%m-%d}: exists"
    started = time.monotonic()
    table = prep707.run_summary(run=run, targets=gsp_targets()).drop("nwp_init_time")
    table = table.sort("time_series_id", "valid_time")
    partial = target.with_name(target.name + ".partial")
    table.write_parquet(partial)
    partial.replace(target)
    return f"{run:%Y-%m-%d}: {table.height:,} rows, {time.monotonic() - started:.1f} s"


def main() -> None:
    """Build every missing run's summary with a spawn pool."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    held = runs_in_table()
    wanted = [k.FIRST_RUN + timedelta(days=i) for i in range((k.LAST_RUN - k.FIRST_RUN).days + 1)]
    missing = [r for r in wanted if r not in held]
    todo = [r for r in wanted if r in held][: args.limit]
    k.SUMMARIES.mkdir(parents=True, exist_ok=True)
    (k.INPUTS / "ens_summary_gsps_missing.json").write_text(
        json.dumps([f"{r:%Y-%m-%d}" for r in missing])
    )
    print(f"{len(todo)} runs to build; {len(missing)} runs absent from the table", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for line in pool.map(build_run, [(r, str(k.SUMMARIES)) for r in todo]):
            print(line, flush=True)
    import e00771_control as control

    control.write_upstream_stamp(name="summaries")


if __name__ == "__main__":
    main()
