# ruff: noqa: E402
r"""Fit experiment 797's solar network (arm E0C) monthly and forecast each refit's own month.

The recipe is experiment 795's arm E0 (experiment 791's, 745's arm PM, and 666's): the network and
the training loop of experiments 666 and 742, 20 epochs, a 61-day stopping window, a one-day gap,
the 99.9th-percentile capacity scale of the 730 days before each refit, and the rows whose
`daylight` flag is true with a lead below 348 h. `train_and_forecast` is experiment 795's, called
with family `E0`. Only the input tables differ: `e00797_inputs.py` multiplies `ghi_mean` by rho
(and rescales `pl_mean` and `cell_mean` to match), in training and at forecast time alike.

A refit trains on rows whose half-hour is before the refit minus one day and whose run is before
the refit, which `split_rows` of experiment 791 asserts. Outputs go to
`fits/E0C/refit=<date>_seed=<seed>.parquet`, a `.json` history, and the network state in
`models/E0C/`. Each table has a stamp holding the SHA-256 of this script and the modules it imports,
the input files, and the options. `--known-answer` runs one fit instead: rho forced to 1.0 on
experiment 792's own tables (through the same `apply_rho` code), refit 2025-09-01, seed 310, into
`known_answer/`, to be compared with experiment 795's stored E0 fit.

Jobs are the (refit, seed) pairs in a fixed order; `--worker k --workers n` runs every n-th job from
the k-th. Each job appends a line to `time_log.csv`, and each process appends a `process worker k`
line with its wall time when it ends. A process stops before its next fit once its wall time, data
loading included, has reached `--budget-seconds`, with exit code 8; any failure writes a record to
`failures/` and exits with code 3.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 795, and 797> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
        taskset -c 14-15 .venv/bin/python ml-experiments/00797-*/e00797_solar_fit.py \
        --worker 0 --workers 1 [--refits 2025-09-01] [--epochs 1] [--sites A] \
        [--init-to 2025-10-31] [--budget-seconds 9000] [--known-answer]
"""

import argparse
import atexit
import csv
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, NamedTuple

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_network as network
import e00666_solar_fit as old
import e00666_solar_inputs as old_inputs
import e00742_solar_fit as e742
import e00745_common as p745
import e00745_fitting as fitting
import e00791_solar_fit as sf791
import e00795_common as p795
import e00795_solar_fit as fit795
import e00797_common as paths
import e00797_inputs as inputs
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        network: ("DEVICE",),
        old: ("MAX_LEAD_HOURS",),
        p745: ("claim", "code_stamp", "RefuseOverwriteError"),
        fitting: ("check_gpu_memory", "files_digest", "peak_host_gb", "save_state", "write_fit"),
        sf791: ("split_rows", "columns_of"),
        fit795: ("train_and_forecast", "forecast_table"),
        inputs: ("apply_rho",),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00797_common.py",
    paths.CODE_DIR / "e00797_inputs.py",
    Path(p795.__file__),
    Path(old_inputs.__file__),
    Path(fit795.__file__),
    Path(sf791.__file__),
    Path(fitting.__file__),
    Path(p745.__file__),
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)
DAYLIGHT: Final[str] = "daylight"


class Job(NamedTuple):
    """One fit: the refit, the seed, and where its output lives."""

    refit: datetime
    seed: int
    fit_root: Path
    model_root: Path
    rho_one: bool


def load_rows(*, sites: list[str], init_to: datetime | None, rho_one: bool) -> pl.DataFrame:
    """Return the farms' daylight rows with lead below 348 h and the 11 rescaled ENS inputs.

    Args:
        sites: The farm identifiers to read.
        init_to: The last forecast run to read, or None for every run.
        rho_one: When True, read experiment 792's tables and run `apply_rho` with rho = 1.0.

    Returns:
        One row per farm, run, and half-hour, with the 11 inputs, `actual`, `lead_hours`, the keys,
        and `rho`.

    Raises:
        ValueError: If a row lacks an input.
    """
    keep = pl.col(DAYLIGHT) & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    pieces = []
    for site in sites:
        path = p795.ens_input_path(site=site) if rho_one else paths.input_path(site=site)
        table = pl.read_parquet(path).filter(keep)
        if rho_one:
            table = inputs.apply_rho(frame=table.with_columns(rho=pl.lit(1.0)))
        pieces.append(
            table.select(
                "series",
                "time_series_id",
                "init_time",
                "time",
                "lead_hours",
                DAYLIGHT,
                "actual",
                "rho",
                *paths.COLUMNS,
            )
        )
    frame = pl.concat(pieces)
    missing = frame.select(pl.col(sf791.columns_of(source="ens")).null_count()).row(0)
    if any(missing) or frame["rho"].null_count():
        msg = f"daylight rows with missing inputs: {missing}; null rho {frame['rho'].null_count()}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def log_time(*, job: str, start: float, end: float) -> None:
    """Append one line of the per-job time log: job, device, start and end in UTC, seconds."""
    paths.TIME_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not paths.TIME_LOG_PATH.exists()
    device = "GPU" if network.DEVICE.type == "cuda" else "CPU"
    with paths.TIME_LOG_PATH.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["job", "device", "start_utc", "end_utc", "seconds", "status"])
        writer.writerow(
            [
                job,
                device,
                datetime.fromtimestamp(start, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                datetime.fromtimestamp(end, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                f"{end - start:.1f}",
                "ok",
            ]
        )


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--epochs", type=int, default=p795.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--init-to", type=str, default=None, help="Last run kept, inclusive.")
    parser.add_argument("--known-answer", action="store_true", help="Run the control fit.")
    return parser.parse_args()


def make_jobs(*, args: argparse.Namespace) -> list[Job]:
    """Return the jobs in their fixed order."""
    if args.known_answer:
        root = paths.KNOWN_ANSWER_DIR
        return [
            Job(
                paths.KNOWN_ANSWER_REFIT,
                paths.KNOWN_ANSWER_SEED,
                root,
                root / "models",
                rho_one=True,
            )
        ]
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    seeds = list(paths.SEEDS) if args.seeds is None else [s for s in args.seeds if s in paths.SEEDS]
    return [
        Job(refit, seed, paths.FIT_DIR, paths.MODEL_DIR, rho_one=False)
        for refit in refits
        for seed in seeds
    ]


def log_process_at_exit(*, worker: int) -> float:
    """Return the start time, and log this worker process's wall time when the process ends."""
    start = time.time()
    atexit.register(lambda: log_time(job=f"process worker {worker}", start=start, end=time.time()))
    return start


def main() -> None:
    """Fit every assigned job, skipping fits whose stamp matches."""
    args = parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    init_to = parse(args.init_to)
    jobs = make_jobs(args=args)
    mine = jobs[args.worker :: args.workers]
    print(
        f"worker {args.worker}/{args.workers}: {len(mine)} of {len(jobs)} jobs on device "
        f"{network.DEVICE}; sites {len(names)}",
        flush=True,
    )
    started = log_process_at_exit(worker=args.worker)
    fit_seconds = 0.0
    frames: dict[bool, pl.DataFrame] = {}
    stamps: dict[bool, str] = {}
    cache: dict[tuple[datetime, bool], tuple[pl.DataFrame, pl.DataFrame, dict, datetime]] = {}
    for job in mine:
        refit, seed, rho_one = job.refit, job.seed, job.rho_one
        if rho_one not in frames:
            frames = {rho_one: load_rows(sites=names, init_to=init_to, rho_one=rho_one)}
            print(f"{frames[rho_one].height:,} rows (rho one: {rho_one})", flush=True)
        if rho_one not in stamps:
            files = [
                p795.ens_input_path(site=n) if rho_one else paths.input_path(site=n) for n in names
            ]
            stamps[rho_one] = p745.code_stamp(
                scripts=SCRIPTS,
                options=(
                    f"family={paths.FAMILY} sites={sorted(names)} init_to={args.init_to} "
                    f"epochs={args.epochs} rho_one={rho_one}{fitting.files_digest(files=files)}"
                ),
            )
        stamp = stamps[rho_one]
        path = paths.fit_path(refit=refit, seed=seed, root=job.fit_root)
        if not p745.claim(path=path, stamp=stamp):
            continue
        if time.time() - started >= args.budget_seconds:
            print(
                f"budget: the process ran {time.time() - started:.0f} s, at or over "
                f"{args.budget_seconds:.0f} s; stopping before refit {refit:%Y-%m-%d} seed {seed}",
                flush=True,
            )
            sys.exit(paths.BUDGET_EXIT_CODE)
        cache_key = (refit, rho_one)
        if cache_key not in cache:
            cache = {cache_key: sf791.split_rows(frame=frames[rho_one], refit=refit, sites=sites)}
        train, target, cap, last_train = cache[cache_key]
        fit_started = time.time()
        (quantiles, centre), history, payload = fit795.train_and_forecast(
            family="E0", train=train, target=target, refit=refit, seed=seed, epochs=args.epochs
        )
        state_path = job.model_root / paths.FAMILY / f"solar_PLP_E0C_{refit:%Y-%m-%d}_seed{seed}.pt"
        state_tmp = fitting.save_state(path=state_path, payload=payload)
        fit_end = time.time()
        history |= {
            "seconds": fit_end - fit_started,
            "train_rows": train.height,
            "target_rows": target.height,
            "last_train_time": f"{last_train}",
            "gpu_peak_gb": fitting.check_gpu_memory(),
            "stamp": stamp,
            "family": paths.FAMILY,
            "refit": f"{refit:%Y-%m-%d}",
            "seed": seed,
            "rho_one": rho_one,
        }
        fit_seconds += fit_end - fit_started
        table = fit795.forecast_table(
            target=target, cap=cap, refit=refit, seed=seed, forecast=(quantiles, centre)
        )
        fitting.write_fit(
            path=path,
            table=table,
            history=history,
            stamp=stamp,
            state_tmp=state_tmp,
            state_path=state_path,
        )
        log_time(job=f"fit E0C {refit:%Y-%m-%d} seed {seed}", start=fit_started, end=fit_end)
        print(
            f"E0C refit {refit:%Y-%m-%d} seed {seed}: {target.height:,} rows, "
            f"{history['seconds']:.0f} s, best epoch {history['best_epoch']}, "
            f"GPU peak {history['gpu_peak_gb']:.2f} GB, host peak {fitting.peak_host_gb():.1f} GB, "
            f"{time.time() - started:.0f} s in all",
            flush=True,
        )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
