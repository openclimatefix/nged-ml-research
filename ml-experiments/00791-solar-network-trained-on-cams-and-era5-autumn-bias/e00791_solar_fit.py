# ruff: noqa: E402
r"""Fit experiment 791's solar networks monthly and forecast each refit's own month.

The recipe is experiment 782's (itself experiment 745's arm PM and experiment 666's): the network
and the training loop of experiments 666 and 742, 20 epochs, a 61-day stopping window, a one-day
gap, the 99.9th-percentile capacity scale of the 730 days before each refit, and the rows whose
`daylight` flag (sun above the horizon at the half-hour's midpoint) is true with a lead below 348 h.
Only the inputs change: the 11 columns of `e00791_common.COLUMNS`.

- **A1** trains on the analysis weather (CAMS irradiance and ERA5) of each training half-hour, read
  from `e00791_inputs.py`'s tables. The fitted network forecasts the refit's month twice: with the
  analysis weather of the forecast half-hours (arm A1, a hindcast that reads weather valid after the
  origin by construction) and with the ENS ensemble means of experiment 745's arm PM files (arm
  A2).
- **E0** trains on the ENS ensemble means (the same 11 columns of arm PM) and forecasts with them.

Both families use the rows of experiment 745's arm PM files, so every arm scores the same keys. A
refit trains on rows whose half-hour is before the refit minus one day and whose run is before the
refit, which the script asserts. Outputs go to `fits/<family>/refit=<date>_seed=<seed>.parquet`
(arm A2's table to `fits/A2/` with the same name), a `.json` history of the per-epoch training
and stopping-window losses, and the network state to `models/<family>/`. Each table has a stamp
holding the SHA-256 of this script and the modules it imports, the input files, and the options.

Jobs are the (family, refit, seed) triples in a fixed order; `--worker k --workers n` runs every
n-th job from the k-th. Each job appends a line to `time_log.csv` (device, start, end). A process
stops before its next fit once its fits have taken `--budget-seconds`, with exit code 8; any
failure writes a record to `failures/` and exits with code 3.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the folders of experiments 666, 742, and 745> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        taskset -c 16-23 .venv/bin/python ml-experiments/00791-*/e00791_solar_fit.py \
        --worker 0 --workers 1 [--families A1 E0] [--refits 2025-09-01] [--epochs 1] \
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
import e00791_common as paths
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
        p745: ("claim", "code_stamp", "solar_inputs_dir", "write_stamp", "RefuseOverwriteError"),
        fitting: ("check_gpu_memory", "files_digest", "peak_host_gb", "save_state", "write_fit"),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00791_common.py",
    paths.CODE_DIR / "e00791_inputs.py",
    Path(fitting.__file__),
    Path(p745.__file__),
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)
PREFIX: Final[str] = "an_"
"""Prefix of the analysis-weather copy of each input column in the loaded frame."""
DAYLIGHT: Final[str] = "daylight"
TRAINING_SOURCE: Final[dict[str, str]] = {"A1": "analysis", "E0": "ens"}
SCORING_SOURCES: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "A1": (("A1", "analysis"), ("A2", "ens")),
    "E0": (("E0", "ens"),),
}
"""Per fitted family, the (arm, input source) pairs that its network forecasts."""


def columns_of(*, source: str) -> list[str]:
    """Return the frame's column names of one input source."""
    if source == "ens":
        return list(paths.COLUMNS)
    return [f"{PREFIX}{c}" for c in paths.COLUMNS]


def load_rows(*, sites: list[str], init_to: datetime | None) -> pl.DataFrame:
    """Return the farms' daylight rows with lead below 348 h and both sources' 11 inputs.

    Args:
        sites: The farm identifiers to read.
        init_to: The last forecast run to read, or None for every run.

    Returns:
        One row per farm, run, and half-hour, with both sources' inputs.

    Raises:
        ValueError: If a row lacks an input of either source.
    """
    inputs = p745.solar_inputs_dir(inputs="PM")
    keep = pl.col(DAYLIGHT) & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    keep &= pl.col("time") <= paths.LAST_VALID
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    pieces = []
    for site in sites:
        pm = pl.read_parquet(inputs / f"{site}.parquet").filter(keep)
        analysis = pl.read_parquet(paths.ANALYSIS_DIR / f"{site}.parquet").select(
            "time", **{f"{PREFIX}{c}": pl.col(c) for c in paths.COLUMNS}
        )
        pieces.append(pm.join(analysis, on="time", how="left", validate="m:1"))
    frame = pl.concat(pieces)
    missing = frame.select(
        pl.col(columns_of(source="ens") + columns_of(source="analysis")).null_count()
    ).row(0)
    if any(missing):
        msg = f"daylight rows with missing inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def design(*, frame: pl.DataFrame, source: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the input matrix and the physics-lite power (the mixture's centre) of one source."""
    x = frame.select(columns_of(source=source)).to_numpy().astype(np.float64)
    return x, x[:, paths.COLUMNS.index("pl_mean")].copy()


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
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, object], dict[str, object]]:
    """Train one network; return each arm's quantiles and mixture mean, the history, and the state.

    Args:
        family: The fitted family, `A1` or `E0`.
        train: Training and stopping-window rows with a `scaled` target column.
        target: The rows to forecast.
        refit: The refit date.
        seed: The seed of the weights and of the batch order.
        epochs: The number of epochs.

    Returns:
        Per arm, the (rows, 11) quantiles and the mixture mean, both as fractions of the new
        capacity; the loss history; and the state payload to save.
    """
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=paths.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x, mu = design(frame=train, source=TRAINING_SOURCE[family])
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
    outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for arm, source in SCORING_SOURCES[family]:
        x_target, mu_target = design(frame=target, source=source)
        quantiles = network.predict_quantiles(
            model=model, x=x_target, mu=mu_target, mean=mean, std=std
        )
        centre = mixture_mean(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
        outputs[arm] = (quantiles, centre)
    payload = {"state": state, "mean": mean.tolist(), "std": std.tolist()}
    return outputs, history, payload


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
    frame = load_rows(sites=names, init_to=parse(args.init_to))
    digest = fitting.files_digest(
        files=[inputs / f"{n}.parquet" for n in names]
        + [paths.ANALYSIS_DIR / f"{n}.parquet" for n in names]
    )
    stamps = {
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
    seeds = list(paths.SEEDS) if args.seeds is None else [s for s in args.seeds if s in paths.SEEDS]
    jobs = [(f, r, s) for r in refits for f in args.families for s in seeds]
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
        outputs, history, payload = train_and_forecast(
            family=family, train=train, target=target, refit=refit, seed=seed, epochs=args.epochs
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
        for arm, (quantiles, centre) in sorted(outputs.items(), key=lambda kv: kv[0] == family):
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
            arm_path = paths.fit_path(family=arm, refit=refit, seed=seed)
            if arm == family:
                fitting.write_fit(
                    path=path,
                    table=table,
                    history=history,
                    stamp=stamp,
                    state_tmp=state_tmp,
                    state_path=state_path,
                )
            else:
                arm_path.parent.mkdir(parents=True, exist_ok=True)
                table.write_parquet(arm_path.with_suffix(".tmp"))
                arm_path.with_suffix(".tmp").rename(arm_path)
                p745.write_stamp(path=arm_path, stamp=stamp)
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
