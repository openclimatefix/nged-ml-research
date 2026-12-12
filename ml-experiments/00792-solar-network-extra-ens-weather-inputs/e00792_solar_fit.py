# ruff: noqa: E402
r"""Fit experiment 792's solar networks monthly and forecast each refit's own month.

The recipe is experiment 782's (itself experiment 745's arm PM and experiment 666's): the network
and the training loop of experiments 666 and 742, 20 epochs, a 61-day stopping window, a one-day
gap, the 99.9th-percentile capacity scale of the 730 days before each refit, and the daylight rows
with a lead below 348 h. Only the input columns change, per arm of `e00792_common.ARM_COLUMNS`.

- **Missing variables.** Total cloud cover is absent from runs before 2025-11-21 and the
  precipitation type from runs before 2024-11-13. The input tables hold NaN there. Each fit fills a
  NaN with the mean of that column over the fit rows that hold it, and standardises with that mean
  and the spread over the same rows, so a filled value is zero, and the presence flag (`has_tcc`,
  `has_ptype`) says which rows were filled. A fit raises when fewer than 5,000 fit rows hold a
  column that can be missing.
- **Placebo.** Arm C1p reads the cloud cover columns permuted among the rows of one farm that share
  a day band and a half-hour of the day, within the rows that hold cloud cover, with a fixed seed.
  The flags and the NaN pattern are unchanged.
- **Rows.** Every arm trains on the same rows. A refit trains on rows whose half-hour is before the
  refit minus one day and whose run is before the refit, which the script asserts.

Outputs go to `fits/<arm>/refit=<date>_seed=<seed>.parquet`, a `.json` history of the per-epoch
training and stopping-window losses, and the network state to `models/<arm>/`. Each table has a
stamp holding the SHA-256 of this script and the modules it imports, the input files, and the
options. Jobs are the (arm, refit, seed) triples in a fixed order; `--worker k --workers n` runs
every n-th job from the k-th. Each job appends a line to `time_log.csv`. A process stops before its
next fit once its fits have taken `--budget-seconds`, with exit code 8; any failure writes a record
to `failures/` and exits with code 3.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the folders of experiments 666, 742, and 745> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        taskset -c 16-23 .venv/bin/python ml-experiments/00792-*/e00792_solar_fit.py \
        --worker 0 --workers 1 [--arms C0 C1] [--refits 2026-03-01] [--epochs 1] \
        [--sites A] [--budget-seconds 9000]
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
import e00792_common as paths
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        common: ("QUANTILES", "capacity_before"),
        network: ("DEVICE", "predict_quantiles", "MixtureHead"),
        old: ("MAX_LEAD_HOURS",),
        e742: ("fit_network_with_history",),
        p745: ("claim", "code_stamp", "write_stamp", "RefuseOverwriteError"),
        fitting: ("check_gpu_memory", "files_digest", "peak_host_gb", "save_state", "write_fit"),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00792_common.py",
    Path(fitting.__file__),
    Path(p745.__file__),
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)
PLACEBO_SEED: Final[int] = 792
PLACEBO_PREFIX: Final[str] = "placebo_"
PLACEBO_SOURCE: Final[tuple[str, ...]] = ("tcc_mean", "tcc_sd")


def columns_of(*, arm: str) -> list[str]:
    """Return the frame's column names that arm `arm` reads, in the arm's fixed order."""
    names = list(paths.ARM_COLUMNS[arm])
    if arm == "C1p":
        return [f"{PLACEBO_PREFIX}{c}" if c in PLACEBO_SOURCE else c for c in names]
    return names


def add_placebo(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the permuted cloud cover columns of arm C1p.

    Within each (farm, day band, half-hour of the day) group, the rows that hold cloud cover
    exchange their `tcc_mean` and `tcc_sd` values by one fixed random permutation. The rows without
    cloud cover keep NaN, and the flag is unchanged.
    """
    rng = np.random.default_rng(PLACEBO_SEED)
    keyed = frame.with_columns(
        slot=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30,
        _row=pl.int_range(pl.len()),
    )
    present = keyed.filter(pl.col("has_tcc") == 1.0).sort("series", "day", "slot", "_row")
    groups = present.group_by("series", "day", "slot", maintain_order=True).agg(pl.col("_row"))
    order = np.empty(present.height, dtype=np.int64)
    position = 0
    for rows in groups["_row"].to_list():
        size = len(rows)
        order[position : position + size] = position + rng.permutation(size)
        position += size
    shuffled = present.select("_row", *PLACEBO_SOURCE)
    permuted = shuffled.select(
        "_row",
        **{
            f"{PLACEBO_PREFIX}{c}": pl.Series(shuffled[c].to_numpy()[order]) for c in PLACEBO_SOURCE
        },
    )
    out = keyed.join(permuted, on="_row", how="left", validate="1:1")
    return out.with_columns(
        **{
            f"{PLACEBO_PREFIX}{c}": pl.col(f"{PLACEBO_PREFIX}{c}").fill_null(float("nan"))
            for c in PLACEBO_SOURCE
        }
    ).drop("slot", "_row")


def load_rows(*, sites: list[str]) -> pl.DataFrame:
    """Return the farms' daylight rows with lead below 348 h and every arm's columns.

    Args:
        sites: The farm identifiers to read.

    Returns:
        One row per farm, run, and half-hour, with every arm's columns.

    Raises:
        ValueError: If a row lacks a base input, or a presence flag is NaN.
    """
    pieces = [
        pl.read_parquet(paths.input_path(site=site)).filter(
            pl.col("daylight") & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
        )
        for site in sites
    ]
    frame = pl.concat(pieces).sort("series", "init_time", "time")
    missing = frame.select(pl.col(list(paths.BASE) + list(paths.FLAGS)).null_count()).row(0)
    nan_flags = frame.select(pl.col(list(paths.FLAGS)).is_nan().sum()).row(0)
    if any(missing) or any(nan_flags):
        msg = f"daylight rows with missing base inputs or flags: {missing} {nan_flags}"
        raise ValueError(msg)
    return add_placebo(frame=frame)


def design(
    *, frame: pl.DataFrame, arm: str, fill: np.ndarray | None, is_fit: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the input matrix, the physics-lite power (the mixture's centre), and the fill values.

    Args:
        frame: The rows.
        arm: The arm whose columns to read.
        fill: Per column, the value that replaces a NaN, or None to compute it from `is_fit`.
        is_fit: The fit rows, used only when `fill` is None.

    Returns:
        The matrix with NaN filled, the physics-lite power, and the fill values.
    """
    x = frame.select(columns_of(arm=arm)).to_numpy().astype(np.float64)
    if fill is None:
        if is_fit is None:
            msg = "either fill or is_fit is needed"
            raise ValueError(msg)
        present = np.isfinite(x[is_fit])
        counts = present.sum(axis=0)
        gap_columns = np.flatnonzero(counts < is_fit.sum())
        thin = [c for c in gap_columns if counts[c] < paths.MIN_PRESENT_FIT_ROWS]
        if thin:
            names = [columns_of(arm=arm)[c] for c in thin]
            msg = f"fewer than {paths.MIN_PRESENT_FIT_ROWS} fit rows hold {names}"
            raise ValueError(msg)
        fill = np.nanmean(np.where(np.isfinite(x) & is_fit[:, None], x, np.nan), axis=0)
    x = np.where(np.isfinite(x), x, fill[None, :])
    return x, x[:, paths.BASE.index("pl_mean")].copy(), fill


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
    *, arm: str, train: pl.DataFrame, target: pl.DataFrame, refit: datetime, seed: int, epochs: int
) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, object], dict[str, object]]:
    """Train one network; return its quantiles and mixture mean, the history, and the state.

    Args:
        arm: The arm.
        train: Training and stopping-window rows with a `scaled` target column.
        target: The rows to forecast.
        refit: The refit date.
        seed: The seed of the weights and of the batch order.
        epochs: The number of epochs.

    Returns:
        The (rows, 11) quantiles and the mixture mean, both as fractions of the new capacity; the
        loss history; and the state payload to save.
    """
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=paths.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x, mu, fill = design(frame=train, arm=arm, fill=None, is_fit=is_fit)
    raw = train.select(columns_of(arm=arm)).to_numpy().astype(np.float64)
    held = np.isfinite(raw) & is_fit[:, None]
    mean = fill.copy()
    std = np.sqrt(np.nanmean(np.where(held, (raw - fill[None, :]) ** 2, np.nan), axis=0))
    std = np.maximum(np.where(np.isfinite(std), std, 1.0), 1e-6)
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
    x_target, mu_target, _ = design(frame=target, arm=arm, fill=fill, is_fit=None)
    quantiles = network.predict_quantiles(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    centre = mixture_mean(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    payload = {
        "state": state,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "fill": fill.tolist(),
        "columns": columns_of(arm=arm),
    }
    return (quantiles, centre), history, payload


def split_rows(
    *, frame: pl.DataFrame, refit: datetime, sites: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, dict[str, float]], datetime]:
    """Return the training rows, the target rows, the capacities, and the last training time.

    The target is the runs of the refit's own month (refit age 0).

    Args:
        frame: The farms' rows from `load_rows`.
        refit: The first day of the refit month.
        sites: The metadata table of the farms, with their capacities.

    Returns:
        The training rows, the target rows, the capacity of each farm, and the last training time.

    Raises:
        AssertionError: If a training half-hour is not before the refit minus one day, or a
            training run is on or after the refit.
        ValueError: If a side is empty.
    """
    end = datetime.combine(
        paths.month_add(start=refit.date(), months=1), datetime.min.time(), tzinfo=UTC
    )
    cap = {
        row["site"]: common.capacity_before(
            time_series_id=row["time_series_id"], refit=refit, old_mw=row["effective_capacity_mw"]
        )
        for row in sites.iter_rows(named=True)
    }
    ratio = pl.col("series").replace_strict(
        {f: v["ratio"] for f, v in cap.items()}, return_dtype=pl.Float64
    )
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    train = frame.filter(
        (pl.col("time") < cutoff) & (pl.col("init_time") < refit) & pl.col("actual").is_finite()
    ).with_columns(scaled=pl.col("actual").cast(pl.Float64) / ratio)
    target = frame.filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
    if train.height == 0 or target.height == 0:
        msg = f"refit {refit:%Y-%m-%d}: {train.height} training rows, {target.height} target rows"
        raise ValueError(msg)
    last_train = train.select(pl.col("time").max()).item()
    if not last_train < cutoff:
        msg = f"refit {refit:%Y-%m-%d}: a training half-hour {last_train} is not before {cutoff}"
        raise AssertionError(msg)
    if train.select(pl.col("init_time").max()).item() >= refit:
        msg = f"refit {refit:%Y-%m-%d}: a training run is on or after the refit"
        raise AssertionError(msg)
    return train, target, cap, last_train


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
    parser.add_argument("--arms", nargs="+", choices=paths.ARMS, default=list(paths.ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--epochs", type=int, default=paths.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    return parser.parse_args()


def main() -> None:
    """Fit every assigned job of the arms, skipping fits whose stamp matches."""
    args = parse_args()
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    frame = load_rows(sites=names)
    digest = fitting.files_digest(files=[paths.input_path(site=n) for n in names])
    stamps = {
        arm: p745.code_stamp(
            scripts=SCRIPTS, options=f"arm={arm} sites={sorted(names)} epochs={args.epochs}{digest}"
        )
        for arm in paths.ARMS
    }
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    seeds = list(paths.SEEDS) if args.seeds is None else [s for s in args.seeds if s in paths.SEEDS]
    jobs = [(a, r, s) for r in refits for a in args.arms for s in seeds]
    mine = jobs[args.worker :: args.workers]
    print(
        f"worker {args.worker}/{args.workers}: {len(mine)} of {len(jobs)} jobs on device "
        f"{network.DEVICE}; {frame.height:,} rows; stamps {[s[:8] for s in stamps.values()]}",
        flush=True,
    )
    started = time.time()
    fit_seconds = 0.0
    cache: dict[datetime, tuple[pl.DataFrame, pl.DataFrame, dict, datetime]] = {}
    for arm, refit, seed in mine:
        path = paths.fit_path(arm=arm, refit=refit, seed=seed)
        stamp = stamps[arm]
        if not p745.claim(path=path, stamp=stamp):
            continue
        if fit_seconds >= args.budget_seconds:
            print(
                f"budget: the fits took {fit_seconds:.0f} s, at or over "
                f"{args.budget_seconds:.0f} s; stopping before {arm} refit {refit:%Y-%m-%d} "
                f"seed {seed}",
                flush=True,
            )
            sys.exit(paths.BUDGET_EXIT_CODE)
        if refit not in cache:
            cache = {refit: split_rows(frame=frame, refit=refit, sites=sites)}
        train, target, cap, last_train = cache[refit]
        fit_started = time.time()
        (quantiles, centre), history, payload = train_and_forecast(
            arm=arm, train=train, target=target, refit=refit, seed=seed, epochs=args.epochs
        )
        state_path = paths.model_dir(arm=arm) / f"solar_PLP_{arm}_{refit:%Y-%m-%d}_seed{seed}.pt"
        state_tmp = fitting.save_state(path=state_path, payload=payload)
        fit_end = time.time()
        history |= {
            "seconds": fit_end - fit_started,
            "train_rows": train.height,
            "target_rows": target.height,
            "last_train_time": f"{last_train}",
            "gpu_peak_gb": fitting.check_gpu_memory(),
            "stamp": stamp,
            "arm": arm,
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
        log_time(job=f"fit {arm} {refit:%Y-%m-%d} seed {seed}", start=fit_started, end=fit_end)
        print(
            f"{arm} refit {refit:%Y-%m-%d} seed {seed}: {target.height:,} rows, "
            f"{history['seconds']:.0f} s, best epoch {history['best_epoch']}, "
            f"GPU peak {history['gpu_peak_gb']:.2f} GB, host peak {fitting.peak_host_gb():.1f} GB, "
            f"{time.time() - started:.0f} s in all",
            flush=True,
        )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
