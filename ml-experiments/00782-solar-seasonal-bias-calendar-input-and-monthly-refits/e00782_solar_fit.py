# ruff: noqa: E402
"""Fit solar network PLP monthly for one of experiment 782's families and forecast three months.

The recipe is experiment 745's arm PM (`e00745_solar_fit.py`, itself experiment 666's): the 18
inputs of `e00666_solar_fit.COLUMNS` read from experiment 745's stored arm PM files, the network
and the training loop of experiments 666 and 742, 20 epochs, a 61-day stopping window, a one-day
gap, the 99.9th-percentile capacity scale of the 730 days before each refit, and the rows whose
`daylight` flag (sun above the horizon at the half-hour's midpoint) is true with a lead below 348
h. This script changes three settings: the refit dates (the first day of every month from 2025-09-01
to 2026-10-01), the target (the origins of the refit's month and of the two months after it), and
the calendar columns.

- **N0** trains on the 18 inputs.
- **NC** adds the sine and the cosine of the day of the year of the valid time (`cal_sin`,
  `cal_cos`), so the network has 20 inputs.
- **NP** is NC with the day of the year permuted by a fixed random permutation of its 366 values.

A refit trains on rows whose half-hour is before the refit minus one day and whose run is before the
refit, which the script asserts, and forecasts the runs from the refit to three months later. The
output table holds the 11 quantiles in MW and `mean_mw`, the mixture's mean (the centre plus the
weighted component means, not clamped), which the "median minus mean" check reads. Outputs go to
`fits/<family>/refit=<date>_seed=<seed>.parquet` with a `.json` history of the per-epoch training
and stopping-window losses, and the network state to `models/<family>/`. Each table has a stamp
holding the SHA-256 of this script and the modules it imports, the input files, and the options; a
rerun skips a fit whose stamp matches and refuses to overwrite a fit with another stamp.

Jobs are the (family, refit, seed) triples in a fixed order; `--worker k --workers n` runs every
n-th job from the k-th, so three processes share the list without a lock. Each job appends a line
to `time_log.csv` (device, start, end). A process stops before its next fit once its fits have
taken `--budget-seconds`, with exit code 8; any failure writes a record to `failures/` and exits
with code 3.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00745-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=<peak+20%> -p MemorySwapMax=0 \
        taskset -c 24-31 .venv/bin/python ml-experiments/00782-*/e00782_solar_fit.py \
        --worker 0 --workers 3 [--families N0 NC] [--refits 2025-09-01] [--epochs 1] \
        [--sites A] [--init-to 2025-10-31] [--budget-seconds 9000]
"""

import argparse
import csv
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742
import e00745_common as p745
import e00745_fitting as fitting
import e00782_common as paths
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        common: ("QUANTILES", "capacity_before"),
        network: ("DEVICE", "predict_quantiles", "MixtureHead"),
        old: ("COLUMNS", "MAX_LEAD_HOURS"),
        e742: ("fit_network_with_history",),
        p745: ("claim", "code_stamp", "solar_inputs_dir", "write_stamp", "RefuseOverwriteError"),
        fitting: ("check_gpu_memory", "files_digest", "peak_host_gb", "save_state", "write_fit"),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00782_common.py",
    Path(fitting.__file__),
    Path(p745.__file__),
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)
DAYLIGHT: Final[str] = "daylight"


def columns_of(*, family: str) -> tuple[str, ...]:
    """Return the input columns of a family: the 18 inputs, plus the calendar pair for NC and NP."""
    if family == "N0":
        return tuple(old.COLUMNS)
    return (*old.COLUMNS, *paths.CALENDAR_COLUMNS)


def load_rows(*, sites: list[str], init_to: datetime | None) -> pl.DataFrame:
    """Return the farms' daylight rows with lead below 348 h, all 18 inputs, and the calendar pairs.

    Three extra column pairs are added: `cal_sin` and `cal_cos` for NC, and `perm_sin` and
    `perm_cos` for NP, each a function of the valid time alone.
    """
    inputs = p745.solar_inputs_dir(inputs="PM")
    keep = pl.col(DAYLIGHT) & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    frame = pl.concat([pl.read_parquet(inputs / f"{s}.parquet") for s in sites]).filter(keep)
    missing = frame.select(pl.col(list(old.COLUMNS)).null_count()).row(0)
    if any(missing):
        msg = f"daylight rows with missing inputs: {missing}"
        raise ValueError(msg)
    sin, cos = paths.calendar_columns(valid_time=frame["time"], permuted=False)
    psin, pcos = paths.calendar_columns(valid_time=frame["time"], permuted=True)
    frame = frame.with_columns(
        cal_sin=pl.Series(sin),
        cal_cos=pl.Series(cos),
        perm_sin=pl.Series(psin),
        perm_cos=pl.Series(pcos),
    )
    return frame.sort("series", "init_time", "time")


def design(*, frame: pl.DataFrame, family: str) -> np.ndarray:
    """Return the family's input matrix; NP reads the permuted pair under the calendar names."""
    x = frame.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    if family == "N0":
        return x
    pair = ("perm_sin", "perm_cos") if family == "NP" else paths.CALENDAR_COLUMNS
    return np.hstack([x, frame.select(list(pair)).to_numpy().astype(np.float64)])


def mixture_mean(
    *, model: network.MixtureHead, x: np.ndarray, mu: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Return the mixture's mean as a fraction of the capacity (centre plus weighted means)."""
    x_t = torch.tensor((x - mean) / std, dtype=torch.float32, device=network.DEVICE)
    out = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), 50_000):
        sl = slice(start, start + 50_000)
        with torch.no_grad():
            log_w, component_mean, _ = model.parameters_of(x_t[sl])
        shift = (log_w.exp() * component_mean).sum(dim=1).cpu().numpy().astype(np.float64)
        out[sl] = mu[sl] + shift
    return out


def train_and_forecast(
    *,
    family: str,
    train: pl.DataFrame,
    target: pl.DataFrame,
    refit: datetime,
    seed: int,
    epochs: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object], dict[str, object]]:
    """Train one network; return the target's quantiles, its mixture mean, the history, and state.

    Args:
        family: The input family.
        train: Training and stopping-window rows with a `scaled` target column.
        target: The rows to forecast.
        refit: The refit date.
        seed: The seed of the weights and of the batch order.
        epochs: The number of epochs.

    Returns:
        The (rows, 11) quantiles as fractions of the new capacity, the mixture mean as a fraction
        of the new capacity, the loss history, and the state payload to save.
    """
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=paths.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x = design(frame=train, family=family)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=train["pl_mean"].to_numpy().astype(np.float64),
        y=train["scaled"].to_numpy(),
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    x_target = design(frame=target, family=family)
    mu_target = target["pl_mean"].to_numpy().astype(np.float64)
    quantiles = network.predict_quantiles(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    centre = mixture_mean(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    payload = {"state": state, "mean": mean.tolist(), "std": std.tolist()}
    return quantiles, centre, history, payload


def split_rows(
    *, frame: pl.DataFrame, refit: datetime, sites: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, dict[str, float]], datetime]:
    """Return the training rows, the target rows, the capacities, and the last training time.

    Args:
        frame: The paired weather and power rows of every site.
        refit: The refit's first day.
        sites: The metadata of the solar farms.

    Returns:
        The training rows, the target rows, the capacities, and the last training time.

    Raises:
        AssertionError: If a training half-hour is not before the refit minus one day, or a
            training run is on or after the refit.
        ValueError: If a side is empty.
    """
    end = datetime(*divmod_month(refit=refit), 1, tzinfo=UTC)
    cap = {
        row["site"]: common.capacity_before(
            time_series_id=row["time_series_id"], refit=refit, old_mw=row["effective_capacity_mw"]
        )
        for row in sites.iter_rows(named=True)
    }
    ratio = pl.col("series").replace_strict(
        {f: v["ratio"] for f, v in cap.items()}, return_dtype=pl.Float64
    )
    train = training_rows(frame=frame, refit=refit).with_columns(
        scaled=pl.col("actual").cast(pl.Float64) / ratio
    )
    target = frame.filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
    if train.height == 0 or target.height == 0:
        msg = f"refit {refit:%Y-%m-%d}: {train.height} training rows, {target.height} target rows"
        raise ValueError(msg)
    last_train = assert_training_cut(train=train, refit=refit)
    return train, target, cap, last_train


def training_rows(*, frame: pl.DataFrame, refit: datetime) -> pl.DataFrame:
    """Return the rows a refit may train on: half-hours before refit minus a day, runs before it."""
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    return frame.filter(
        (pl.col("time") < cutoff) & (pl.col("init_time") < refit) & pl.col("actual").is_finite()
    )


def assert_training_cut(*, train: pl.DataFrame, refit: datetime) -> datetime:
    """Return the last training half-hour after checking that the rows respect the refit's cut.

    Args:
        train: The training rows.
        refit: The refit's first day.

    Returns:
        The last training half-hour.

    Raises:
        AssertionError: If a training half-hour is not before the refit minus one day, or a
            training run is on or after the refit.
    """
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    last_train = train.select(pl.col("time").max()).item()
    if not last_train < cutoff:
        msg = f"refit {refit:%Y-%m-%d}: a training half-hour {last_train} is not before {cutoff}"
        raise AssertionError(msg)
    if train.select(pl.col("init_time").max()).item() >= refit:
        msg = f"refit {refit:%Y-%m-%d}: a training run is on or after the refit"
        raise AssertionError(msg)
    return last_train


def divmod_month(*, refit: datetime) -> tuple[int, int]:
    """Return the year and month of the first day of the month three months after `refit`."""
    end = paths.month_add(start=refit.date(), months=3)
    return end.year, end.month


def jobs_of(
    *, families: list[str], refits: list[datetime], seeds: list[int] | None
) -> list[tuple[str, datetime, int]]:
    """Return the (family, refit, seed) triples in the fixed order that workers split."""
    jobs = []
    for refit in refits:
        for family in families:
            family_seeds = paths.SEEDS_OF[family]
            chosen = family_seeds if seeds is None else [s for s in seeds if s in family_seeds]
            jobs.extend((family, refit, seed) for seed in chosen)
    return jobs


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
        "--families", nargs="+", choices=paths.FAMILIES, default=list(paths.FAMILIES)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--epochs", type=int, default=paths.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--init-to", type=str, default=None, help="Last run kept, inclusive.")
    return parser.parse_args()


def main() -> None:
    """Fit every assigned job of the families, skipping fits whose stamp matches."""
    args = parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    inputs = p745.solar_inputs_dir(inputs="PM")
    for name in names:
        if not p745.stamp_path(inputs / f"{name}.parquet").exists():
            msg = f"{inputs / f'{name}.parquet'} has no stamp; it is experiment 745's stored file"
            raise FileNotFoundError(msg)
    frame = load_rows(sites=names, init_to=parse(args.init_to))
    digest = fitting.files_digest(files=[inputs / f"{n}.parquet" for n in names])
    stamps: dict[str, str] = {
        family: p745.code_stamp(
            scripts=SCRIPTS,
            options=(
                f"family={family} sites={sorted(names)} init_to={args.init_to} "
                f"epochs={args.epochs}{digest}"
            ),
        )
        for family in paths.FAMILIES
    }
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    jobs = jobs_of(families=args.families, refits=refits, seeds=args.seeds)
    mine = jobs[args.worker :: args.workers]
    print(
        f"worker {args.worker}/{args.workers}: {len(mine)} of {len(jobs)} jobs on device "
        f"{network.DEVICE}; {frame.height:,} rows; stamps {[s[:8] for s in stamps.values()]}",
        flush=True,
    )
    started = time.time()
    fit_seconds = 0.0
    cache: dict[datetime, tuple[pl.DataFrame, pl.DataFrame, dict, datetime]] = {}
    for family, refit, seed in mine:
        path = paths.fit_path(family=family, refit=refit, seed=seed)
        stamp = stamps[family]
        if not p745.claim(path=path, stamp=stamp):
            continue
        if fit_seconds >= args.budget_seconds:
            print(
                f"budget: the fits took {fit_seconds:.0f} s, at or over "
                f"{args.budget_seconds:.0f} s; "
                f"stopping before {family} refit {refit:%Y-%m-%d} seed {seed}",
                flush=True,
            )
            sys.exit(paths.BUDGET_EXIT_CODE)
        if refit not in cache:
            cache = {refit: split_rows(frame=frame, refit=refit, sites=sites)}
        train, target, cap, last_train = cache[refit]
        fit_started = time.time()
        quantiles, centre, history, payload = train_and_forecast(
            family=family,
            train=train,
            target=target,
            refit=refit,
            seed=seed,
            epochs=args.epochs,
        )
        state_path = paths.model_dir(family=family) / (
            f"solar_PLP_{family}_{refit:%Y-%m-%d}_seed{seed}.pt"
        )
        state_tmp = fitting.save_state(path=state_path, payload=payload)
        fit_end = time.time()
        history |= {
            "seconds": fit_end - fit_started,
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
        new_mw = target["series"].replace_strict(
            {f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64
        )
        table = target.select("series", "time_series_id", "init_time", "time").with_columns(
            refit=pl.lit(refit),
            seed=pl.lit(seed),
            new_mw=new_mw,
            mean_mw=pl.Series(centre * new_mw.to_numpy()),
            **{
                q: pl.Series(quantiles[:, i] * new_mw.to_numpy())
                for i, q in enumerate(common.QUANTILES)
            },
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
            f"{family} refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows, "
            f"{history['seconds']:.0f} s, best epoch {history['best_epoch']}, "
            f"GPU peak {history['gpu_peak_gb']:.2f} GB, host peak {fitting.peak_host_gb():.1f} GB, "
            f"{time.time() - started:.0f} s in all",
            flush=True,
        )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
