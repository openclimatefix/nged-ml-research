r"""Fit experiment 806's calibrators, one fold (origin month) at a time, and store their quantiles.

A fold's calibrator trains only on A2's out-of-fold forecasts of earlier months (valid time before
the fold's refit minus one day), stops on the last 61 days of that pool, and forecasts the fold's
own month. Each (arm, month) job fits the arm's seeds one after the other, writes each seed's
table to `seed_tables/`, the seed-averaged and sorted table to `fits/<arm>/refit=<month>.parquet`,
the loss history and the crossing share of each seed to `losses/`, and the network state to
`models/`. The mixture mean keeps A2's gap between the mean and the median, so it moves with the
median.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, 796, and 806> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 \
        taskset -c 20 .venv/bin/python ml-experiments/00806-*/e00806_fit.py \
        --worker 0 --workers 5 [--arms Cmed Call] [--months 2025-09] [--epochs 1] [--sites A]
"""

import argparse
import csv
import json
import resource
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import e00806_calibrator as cal
import e00806_common as paths
import e00806_rows as rows_module
import numpy as np
import polars as pl
import torch

assert torch.__version__.startswith("2.15.0"), f"torch {torch.__version__}; 2.15.0 only"
torch.set_num_threads(1)

QUANTILES: Final[tuple[str, ...]] = paths.QUANTILES


def write_atomic(*, frame: pl.DataFrame, path: Path) -> None:
    """Write a Parquet file through a temporary name, so a crash leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.rename(path)
    paths.stamp_path(table=path).write_text(
        json.dumps(
            {"fit_fingerprint": paths.fit_fingerprint(), "written_utc": f"{datetime.now(tz=UTC)}"}
        )
    )


def cpu_seconds_logged() -> float:
    """Return the seconds of every calibrator job and row build in the time log."""
    if not paths.TIME_LOG_PATH.exists():
        return 0.0
    with paths.TIME_LOG_PATH.open() as handle:
        rows = list(csv.DictReader(handle))
    return sum(
        float(r["seconds"])
        for r in rows
        if r["job"].startswith(("fit ", "build rows")) and r["status"] == "ok"
    )


def log_time(*, job: str, start: float, end: float, status: str = "ok") -> None:
    """Append one line to the time log (CPU), with the process's peak memory so far in MiB."""
    paths.TIME_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not paths.TIME_LOG_PATH.exists()
    with paths.TIME_LOG_PATH.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(
                ["job", "device", "start_utc", "end_utc", "seconds", "status", "peak_rss_mib"]
            )
        stamp = lambda t: datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        writer.writerow(
            [job, "CPU", stamp(start), stamp(end), round(end - start, 1), status, peak_mib]
        )


def design(
    *, frame: pl.DataFrame, spec: paths.ArmSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the inputs, A2's quantiles in units of `new_mw`, and the target in those units."""
    columns = rows_module.columns_for(use_month=spec.use_month, use_spread=spec.use_spread)
    x = rows_module.feature_frame(rows=frame).select(columns).to_numpy()
    nm = frame["new_mw"].to_numpy().astype(np.float64)
    base = frame.select(list(QUANTILES)).to_numpy() / nm[:, None]
    y = frame["actual"].to_numpy().astype(np.float64) * frame["cap_mw"].to_numpy() / nm
    return x, base, y


def fit_job(
    *,
    frame: pl.DataFrame,
    spec: paths.ArmSpec,
    month: date,
    epochs: int,
    validation_month: date | None,
) -> None:
    """Fit every seed of one arm for one fold and write the tables and histories."""
    train, stop, test = rows_module.split_fold(
        rows=frame, fold_month=month, late_only=spec.late_only
    )
    x_tr, b_tr, y_tr = design(frame=train, spec=spec)
    x_st, b_st, y_st = design(frame=stop, spec=spec)
    if validation_month is not None:
        # The smoke test predicts the stopping rows of one earlier run month, never the test month.
        test = stop.filter(pl.col("month_start") == validation_month)
        month = validation_month
    x_te, b_te, _ = design(frame=test, spec=spec)
    nm = test["new_mw"].to_numpy().astype(np.float64)
    tables: list[np.ndarray] = []
    for index in range(spec.seeds):
        fitted = cal.fit(
            x_train=x_tr,
            base_train=b_tr,
            y_train=y_tr,
            x_stop=x_st,
            base_stop=b_st,
            y_stop=y_st,
            shift=spec.shift,
            seed=paths.CALIBRATOR_SEED_BASE + index,
            max_epochs=epochs,
        )
        quantiles, crossing, scale = cal.predict(fitted=fitted, x=x_te, base=b_te)
        mw = quantiles * nm[:, None]
        tables.append(mw)
        keys = test.select(*paths.KEYS, "new_mw")
        mean_mw = (
            test["mean_mw"].to_numpy() - test["q50"].to_numpy() + mw[:, paths.MEDIAN_INDEX]
        ).clip(0.0, nm)
        seed_frame = keys.with_columns(
            mean_mw=pl.Series(mean_mw),
            **{q: pl.Series(mw[:, i]) for i, q in enumerate(QUANTILES)},
        )
        write_atomic(
            frame=seed_frame, path=paths.seed_path(arm=spec.name, month=month, index=index)
        )
        history = {
            **fitted.history,
            "arm": spec.name,
            "month": f"{month:%Y-%m}",
            "seed_index": index,
            "crossing_share": crossing,
            "mean_scale_factor": scale,
            "n_test": int(test.height),
            "input_columns": rows_module.columns_for(
                use_month=spec.use_month, use_spread=spec.use_spread
            ),
        }
        loss_path = paths.LOSS_DIR / spec.name / f"refit={month:%Y-%m-01}_seed={index}.json"
        loss_path.parent.mkdir(parents=True, exist_ok=True)
        loss_path.write_text(json.dumps(history))
        model_path = paths.MODEL_DIR / spec.name / f"refit={month:%Y-%m-01}_seed={index}.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state": fitted.model.state_dict(), "mean": fitted.mean, "std": fitted.std}, model_path
        )
    average = np.sort(np.mean(tables, axis=0), axis=1)
    mean_mw = np.mean(
        [
            pl.read_parquet(paths.seed_path(arm=spec.name, month=month, index=i))[
                "mean_mw"
            ].to_numpy()
            for i in range(spec.seeds)
        ],
        axis=0,
    )
    out = test.select(*paths.KEYS, "new_mw").with_columns(
        mean_mw=pl.Series(mean_mw),
        **{q: pl.Series(average[:, i]) for i, q in enumerate(QUANTILES)},
    )
    write_atomic(frame=out, path=paths.arm_path(arm=spec.name, month=month))


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=tuple(paths.ARMS), default=list(paths.ARMS))
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, YYYY-MM.")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=cal.MAX_EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument(
        "--from-month",
        default="2024-10",
        help="First refit month used (a smoke test uses 2025-08).",
    )
    parser.add_argument(
        "--validation-month",
        default=None,
        help="Smoke test: predict this run month inside the fold's stopping window.",
    )
    parser.add_argument("--force", action="store_true", help="Refit jobs whose table exists.")
    return parser.parse_args()


def main() -> None:
    """Build the calibration rows once, then fit this worker's jobs."""
    paths.assert_environment()
    args = parse_args()
    months = (
        [date.fromisoformat(f"{m}-01") for m in args.months]
        if args.months
        else list(paths.FOLD_MONTHS)
    )
    sites = args.sites or rows_module.all_sites()
    validation = (
        date.fromisoformat(f"{args.validation_month}-01") if args.validation_month else None
    )
    jobs = [(arm, month) for month in months for arm in args.arms]
    mine = jobs[args.worker :: args.workers]
    start = time.time()
    first = date.fromisoformat(f"{args.from_month}-01")
    refits = [r for r in rows_module.ALL_REFITS if first <= r.date() <= max(months)]
    frame = rows_module.calibration_rows(refits=refits, sites=sites, seeds=list(paths.SEEDS_795))
    log_time(job=f"build rows worker {args.worker}", start=start, end=time.time())
    print(
        f"worker {args.worker}/{args.workers}: {len(mine)} of {len(jobs)} jobs; "
        f"{frame.height:,} rows",
        flush=True,
    )
    for arm, month in mine:
        if (
            paths.table_is_current(table=paths.arm_path(arm=arm, month=validation or month))
            and not args.force
        ):
            continue
        if cpu_seconds_logged() >= paths.CPU_HOURS_STOP * 3600.0:
            print("the CPU stop line is reached; stopping before the next fit", flush=True)
            sys.exit(paths.BUDGET_EXIT_CODE)
        job_start = time.time()
        fit_job(
            frame=frame,
            spec=paths.ARMS[arm],
            month=month,
            epochs=args.epochs,
            validation_month=validation,
        )
        log_time(job=f"fit {arm} {month:%Y-%m}", start=job_start, end=time.time())
        print(f"{arm} {month:%Y-%m}: {time.time() - job_start:.0f} s", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
