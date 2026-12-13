# ruff: noqa: E402
r"""Fit experiment 795's solar networks monthly and forecast each refit's own month.

The recipe is experiment 791's (experiment 782's, experiment 745's arm PM, and experiment 666's):
the network and the training loop of experiments 666 and 742, 20 epochs, a 61-day stopping window,
a one-day gap, the 99.9th-percentile capacity scale of the 730 days before each refit, and the rows
whose `daylight` flag is true with a lead below 348 h. Only the training weather and the row source
differ from experiment 791: the rows are experiment 792's tables (runs to 2026-11-27), and the
analysis weather is the 15-minute-CAMS table of `e00795_inputs.py`.

- **E0** trains on the 11 ENS ensemble-mean columns and forecasts from them.
- **A2** trains on the 11 analysis-weather columns of each training half-hour and forecasts from
  the same 11 ENS columns as E0. It stops early on analysis-fed stopping-window rows, and the
  history also holds the median's mean absolute error on those rows when fed ENS (descriptive).
- **E0S** trains like E0 on rows with a lead below 36 h only, and forecasts every lead.

A refit trains on rows whose half-hour is before the refit minus one day and whose run is before
the refit, which `split_rows` of experiment 791 asserts. Outputs go to
`fits/<family>/refit=<date>_seed=<seed>.parquet`, a `.json` history, and the network state in
`models/<family>/`. Each table has a stamp holding the SHA-256 of this script and the modules it
imports, the input files, and the options. `--known-answer` runs two fits instead: E0 and A2 at
2025-09-01 with seed 300, A2 on experiment 791's hourly-CAMS tables, into `known_answer/`.

Jobs are the (refit, family, seed) triples in a fixed order; `--worker k --workers n` runs every
n-th job from the k-th. Each job appends a line to `time_log.csv`, and each process appends a
`process worker k` line with its wall time when it ends. A process stops before its next fit once
its wall time, data loading included, has reached `--budget-seconds`, with exit code 8; any failure
writes a record to `failures/` and exits with code 3.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, and 795> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
        taskset -c 14-15 .venv/bin/python ml-experiments/00795-*/e00795_solar_fit.py \
        --worker 0 --workers 1 [--families E0 A2] [--refits 2025-09-01] [--epochs 1] \
        [--sites A] [--init-to 2025-10-31] [--budget-seconds 9000] [--known-answer]
"""

import argparse
import atexit
import csv
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, NamedTuple

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742
import e00745_common as p745
import e00745_fitting as fitting
import e00791_solar_fit as sf791
import e00795_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        common: ("QUANTILES", "capacity_before"),
        network: ("DEVICE", "predict_quantiles", "MixtureHead"),
        old: ("MAX_LEAD_HOURS",),
        e742: ("fit_network_with_history",),
        p745: ("claim", "code_stamp", "write_stamp", "RefuseOverwriteError"),
        fitting: ("check_gpu_memory", "files_digest", "peak_host_gb", "save_state", "write_fit"),
        sf791: ("design", "columns_of", "mixture_mean", "split_rows", "PREFIX"),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00795_common.py",
    paths.CODE_DIR / "e00795_inputs.py",
    Path(sf791.__file__),
    Path(fitting.__file__),
    Path(p745.__file__),
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)
DAYLIGHT: Final[str] = "daylight"
Q50: Final[int] = common.QUANTILES.index("q50")


class Job(NamedTuple):
    """One fit: the family, the refit, the seed, and where its input and output live."""

    family: str
    refit: datetime
    seed: int
    analysis_dir: Path
    fit_root: Path
    model_root: Path


def load_rows(*, sites: list[str], init_to: datetime | None, analysis_dir: Path) -> pl.DataFrame:
    """Return the farms' daylight rows with lead below 348 h, ENS inputs, and analysis inputs.

    Args:
        sites: The farm identifiers to read.
        init_to: The last forecast run to read, or None for every run.
        analysis_dir: The folder of the analysis-weather tables to join on `time`.

    Returns:
        One row per farm, run, and half-hour, with the 11 ENS columns, the 11 analysis columns
        (null where the analysis table has no row), `actual`, `lead_hours`, and the keys.

    Raises:
        ValueError: If a row lacks an ENS input.
    """
    keep = pl.col(DAYLIGHT) & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    pieces = []
    for site in sites:
        ens = pl.read_parquet(paths.ens_input_path(site=site)).filter(keep)
        ens = ens.select(
            "series",
            "time_series_id",
            "init_time",
            "time",
            "lead_hours",
            DAYLIGHT,
            "actual",
            *paths.COLUMNS,
        )
        analysis = pl.read_parquet(analysis_dir / f"{site}.parquet").select(
            "time", **{f"{sf791.PREFIX}{c}": pl.col(c) for c in paths.COLUMNS}
        )
        pieces.append(ens.join(analysis, on="time", how="left", validate="m:1"))
    frame = pl.concat(pieces)
    missing = frame.select(pl.col(sf791.columns_of(source="ens")).null_count()).row(0)
    if any(missing):
        msg = f"daylight rows with missing ENS inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def train_and_forecast(
    *,
    family: str,
    train: pl.DataFrame,
    target: pl.DataFrame,
    refit: datetime,
    seed: int,
    epochs: int,
) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, object], dict[str, object]]:
    """Train one network; return its ENS-fed quantiles and mixture mean, the history, the state.

    Args:
        family: The fitted family, `E0`, `A2`, or `E0S`.
        train: Training and stopping-window rows with a `scaled` target column.
        target: The rows to forecast, always from the 11 ENS columns.
        refit: The refit date.
        seed: The seed of the weights and of the batch order.
        epochs: The number of epochs.

    Returns:
        The (rows, 11) quantiles and the mixture mean, both as fractions of the new capacity; the
        loss history; and the state payload to save.

    Raises:
        ValueError: If family A2 has a training row without analysis inputs or E0S has no rows.
    """
    source = paths.TRAINING_SOURCE[family]
    if family == "E0S":
        train = train.filter(pl.col("lead_hours") < paths.SHORT_LEAD_MAX_HOURS)
        if train.height == 0:
            msg = "family E0S has no short-lead training rows"
            raise ValueError(msg)
    if source == "analysis":
        missing = train.select(pl.col(sf791.columns_of(source=source)).null_count()).row(0)
        if any(missing):
            msg = f"family A2 has training rows without analysis inputs: {missing}"
            raise ValueError(msg)
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=paths.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x, mu = sf791.design(frame=train, source=source)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=mu,
        y=train["scaled"].to_numpy(),
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    if source == "analysis":
        stop_rows = train.filter(pl.Series(is_stop))
        y_stop = stop_rows["scaled"].to_numpy()
        for name in ("analysis", "ens"):
            x_stop, mu_stop = sf791.design(frame=stop_rows, source=name)
            q50 = network.predict_quantiles(model=model, x=x_stop, mu=mu_stop, mean=mean, std=std)[
                :, Q50
            ]
            history[f"stop_mae_median_fed_{name}"] = float(np.abs(q50 - y_stop).mean())
    x_target, mu_target = sf791.design(frame=target, source="ens")
    quantiles = network.predict_quantiles(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    centre = sf791.mixture_mean(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    payload = {"state": state, "mean": mean.tolist(), "std": std.tolist()}
    return (quantiles, centre), history, payload


def forecast_table(
    *,
    target: pl.DataFrame,
    cap: dict[str, dict[str, float]],
    refit: datetime,
    seed: int,
    forecast: tuple[np.ndarray, np.ndarray],
) -> pl.DataFrame:
    """Return the quantile table of one fit in MW: keys, refit, seed, capacity, mean, quantiles."""
    quantiles, centre = forecast
    new_mw = target["series"].replace_strict(
        {f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64
    )
    return target.select("series", "time_series_id", "init_time", "time").with_columns(
        refit=pl.lit(refit),
        seed=pl.lit(seed),
        new_mw=new_mw,
        mean_mw=pl.Series(centre * new_mw.to_numpy()),
        **{
            q: pl.Series(quantiles[:, i] * new_mw.to_numpy())
            for i, q in enumerate(common.QUANTILES)
        },
    )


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
    parser.add_argument(
        "--families", nargs="+", choices=paths.FAMILIES, default=list(paths.MAIN_FAMILIES)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--epochs", type=int, default=paths.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--init-to", type=str, default=None, help="Last run kept, inclusive.")
    parser.add_argument("--known-answer", action="store_true", help="Run the two control fits.")
    return parser.parse_args()


def make_jobs(*, args: argparse.Namespace) -> list[Job]:
    """Return the jobs in their fixed order."""
    if args.known_answer:
        root = paths.KNOWN_ANSWER_DIR
        return [
            Job(
                "E0",
                paths.KNOWN_ANSWER_REFIT,
                paths.KNOWN_ANSWER_SEED,
                paths.ANALYSIS_DIR,
                root / "E0",
                root / "models" / "E0",
            ),
            Job(
                "A2",
                paths.KNOWN_ANSWER_REFIT,
                paths.KNOWN_ANSWER_SEED,
                paths.ANALYSIS_791_DIR,
                root / "A2_hourly",
                root / "models" / "A2_hourly",
            ),
        ]
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    seeds = list(paths.SEEDS) if args.seeds is None else [s for s in args.seeds if s in paths.SEEDS]
    return [
        Job(
            family,
            refit,
            seed,
            paths.ANALYSIS_DIR,
            paths.FIT_DIR,
            paths.MODEL_DIR,
        )
        for refit in refits
        for family in args.families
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
    ens_files = [paths.ens_input_path(site=n) for n in names]
    print(
        f"worker {args.worker}/{args.workers}: {len(mine)} of {len(jobs)} jobs on device "
        f"{network.DEVICE}; sites {len(names)}",
        flush=True,
    )
    started = log_process_at_exit(worker=args.worker)
    fit_seconds = 0.0
    frames: dict[Path, pl.DataFrame] = {}
    stamps: dict[tuple[str, Path], str] = {}
    cache: dict[tuple[datetime, Path], tuple[pl.DataFrame, pl.DataFrame, dict, datetime]] = {}
    for job in mine:
        family, refit, seed = job.family, job.refit, job.seed
        if job.analysis_dir not in frames:
            frames = {
                job.analysis_dir: load_rows(
                    sites=names, init_to=init_to, analysis_dir=job.analysis_dir
                )
            }
            print(f"{frames[job.analysis_dir].height:,} rows from {job.analysis_dir}", flush=True)
        key = (family, job.analysis_dir)
        if key not in stamps:
            files = list(ens_files)
            if paths.TRAINING_SOURCE[family] == "analysis":
                files += [job.analysis_dir / f"{n}.parquet" for n in names]
            stamps[key] = p745.code_stamp(
                scripts=SCRIPTS,
                options=(
                    f"family={family} sites={sorted(names)} init_to={args.init_to} "
                    f"epochs={args.epochs} analysis={job.analysis_dir.parent.parent.name}"
                    f"{fitting.files_digest(files=files)}"
                ),
            )
        stamp = stamps[key]
        path = paths.fit_path(family=family, refit=refit, seed=seed, root=job.fit_root)
        if not p745.claim(path=path, stamp=stamp):
            continue
        if time.time() - started >= args.budget_seconds:
            print(
                f"budget: the process ran {time.time() - started:.0f} s, at or over "
                f"{args.budget_seconds:.0f} s; stopping before {family} refit "
                f"{refit:%Y-%m-%d} seed {seed}",
                flush=True,
            )
            sys.exit(paths.BUDGET_EXIT_CODE)
        cache_key = (refit, job.analysis_dir)
        if cache_key not in cache:
            cache = {
                cache_key: sf791.split_rows(
                    frame=frames[job.analysis_dir], refit=refit, sites=sites
                )
            }
        train, target, cap, last_train = cache[cache_key]
        fit_started = time.time()
        (quantiles, centre), history, payload = train_and_forecast(
            family=family, train=train, target=target, refit=refit, seed=seed, epochs=args.epochs
        )
        state_path = job.model_root / f"solar_PLP_{family}_{refit:%Y-%m-%d}_seed{seed}.pt"
        state_tmp = fitting.save_state(path=state_path, payload=payload)
        fit_end = time.time()
        history |= {
            "seconds": fit_end - fit_started,
            # For family E0S this counts the rows before the short-lead filter.
            "train_rows": train.height,
            "target_rows": target.height,
            "last_train_time": f"{last_train}",
            "gpu_peak_gb": fitting.check_gpu_memory(),
            "stamp": stamp,
            "family": family,
            "refit": f"{refit:%Y-%m-%d}",
            "seed": seed,
        }
        fit_seconds += fit_end - fit_started
        table = forecast_table(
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
        log_time(job=f"fit {family} {refit:%Y-%m-%d} seed {seed}", start=fit_started, end=fit_end)
        print(
            f"{family} refit {refit:%Y-%m-%d} seed {seed}: {target.height:,} rows, "
            f"{history['seconds']:.0f} s, best epoch {history['best_epoch']}, "
            f"GPU peak {history['gpu_peak_gb']:.2f} GB, host peak {fitting.peak_host_gb():.1f} GB, "
            f"{time.time() - started:.0f} s in all",
            flush=True,
        )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
