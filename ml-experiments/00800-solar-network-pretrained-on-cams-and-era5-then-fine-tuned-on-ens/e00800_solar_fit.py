# ruff: noqa: E402
r"""Fine-tune or train experiment 800's solar networks monthly and forecast each refit's own month.

The network, the rows, the stopping window, and the capacity scale are experiment 795's (and so
experiments 791's, 745's, and 666's). A refit has a **cut** (the refit minus 1 day), a **stopping
window** (the 61 days before the cut), and **fit rows** (ENS rows whose valid time is before the
stopping window and whose run is before the refit). No fit row of any family has a valid time
inside the stopping window, because an analysis row and an ENS row of the same half-hour share one
target.

- **F** loads experiment 795's stored best-epoch state of A2 (`models/solar_PLP_A2_<refit>_seed
  <seed>.pt`, with its stored standardisation, unchanged) and fine-tunes every weight on the ENS fit
  rows. **E0F** does the same from the stored state of E0 (the extra-training-stage control).
- **The fine-tune** uses a fresh AdamW (moments at zero) at 2e-4 and weight decay 1e-4, batch 2048,
  at most 8 epochs, patience 2 epochs without a fall in the ENS-fed stopping-window loss, the best
  epoch kept, and at least one epoch always taken, so F cannot equal A2. The history records the
  stopping loss of the loaded state before any step (`stop_epoch0`), the per-epoch training and
  stopping losses, the best epoch, and the number of epochs run. The batch order is seeded by the
  job's seed, so F and E0F of one seed share it.
- **M** trains from scratch for 20 epochs on 12 inputs (the 11 columns plus a source flag, 0 on an
  analysis-weather row and 1 on an ENS row). The fit rows are the analysis rows and the ENS rows
  whose valid time is before the stopping window; the stopping window holds the ENS rows of the
  following 61 days, and the analysis rows of those 61 days are dropped. The 12 inputs are
  standardised on the fit rows, and the flag is 1 at forecast time.
- **MF** loads the stored state of M and fine-tunes it as F does (flag fixed at 1) on the ENS rows
  whose valid time lies in the 365 days before the start of the stopping window.

Each job writes `fits/<family>/refit=<date>_seed=<seed>.parquet` (the quantile table, in the layout
of experiment 795's tables, so its scorer reads it), a `.json` history, and the network state to
`models/`. Each table has a stamp holding the SHA-256 of this script and the modules it imports, the
input files, the start state, and the options, and its history records `fit_code`, the SHA-256 of
this script and `e00800_common.py`, which the scorer compares with its own copy. `--known-answer`
runs two fits instead: F from A2 and E0F from E0 at refit 2025-09-01 and seed 310, with one epoch at
learning rate 0 and weight decay 0, into `known_answer/`, so that the tables must equal experiment
795's stored tables.

Jobs are the (refit, family, seed) triples in a fixed order; `--worker k --workers n` runs every
n-th job from the k-th. Run M to completion before MF (two commands), because MF reads M's states.
Each job appends a line to `time_log.csv`, and each process appends a `process worker k` line with
its wall time when it ends. A process stops before its next fit once its wall time, data loading
included, has reached `--budget-seconds`, with exit code 8; any failure writes a record (message and
traceback) to `failures/` and exits with code 3.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 795, and 800> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
        taskset -c <cores> .venv/bin/python ml-experiments/00800-*/e00800_solar_fit.py \
        --worker 0 --workers 1 [--families F E0F] [--refits 2025-09-01] [--epochs 1] \
        [--sites A] [--init-to 2025-10-31] [--budget-seconds 9000] [--known-answer]
"""

import argparse
import atexit
import csv
import os
import sys
import time
from collections.abc import Sequence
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
import e00795_common as p795
import e00795_solar_fit as fit795
import e00800_common as paths
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

from studies import pv_dataset

p745.require_attributes(
    required={
        common: ("QUANTILES", "capacity_before"),
        network: ("DEVICE", "BATCH", "predict_quantiles", "MixtureHead"),
        old: ("MAX_LEAD_HOURS",),
        e742: ("fit_network_with_history",),
        p745: ("claim", "code_stamp", "write_stamp", "RefuseOverwriteError"),
        fitting: ("check_gpu_memory", "files_digest", "peak_host_gb", "save_state", "write_fit"),
        sf791: ("design", "columns_of", "mixture_mean", "split_rows", "PREFIX"),
        fit795: ("load_rows", "forecast_table"),
        p795: ("ANALYSIS_DIR", "ens_input_path", "COLUMNS"),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00800_common.py",
    Path(fit795.__file__),
    Path(p795.__file__),
    Path(sf791.__file__),
    Path(fitting.__file__),
    Path(p745.__file__),
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
    Path(common.__file__),
    Path(pv_dataset.__file__),
)
EPOCH_ZERO_KEY: Final[str] = "stop_epoch0"
EPOCH_ORIGIN: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)


class FitSet(NamedTuple):
    """The design matrix of one fitted family at one refit and the masks that say how it is used."""

    x: np.ndarray
    mu: np.ndarray
    y: np.ndarray
    is_fit: np.ndarray
    is_stop: np.ndarray
    valid_us: np.ndarray
    is_analysis: np.ndarray


class Settings(NamedTuple):
    """The fine-tune settings of one job."""

    learning_rate: float
    weight_decay: float
    epoch_cap: int
    patience: int


class Job(NamedTuple):
    """One fit: the family, the refit, the seed, where its output lives, and its settings."""

    family: str
    refit: datetime
    seed: int
    fit_root: Path
    model_root: Path
    settings: Settings


def epoch_us(*, moment: datetime) -> int:
    """Return a UTC time as microseconds since 1970 (the unit of `FitSet.valid_us`)."""
    return (moment - EPOCH_ORIGIN) // timedelta(microseconds=1)


def stop_start_of(*, refit: datetime) -> datetime:
    """Return the first instant of the stopping window: the refit minus the gap and 61 days."""
    return refit - timedelta(days=paths.REFIT_GAP_DAYS + paths.VALIDATION_DAYS)


def with_flag(*, x: np.ndarray, flag: float) -> np.ndarray:
    """Return `x` with a source-flag column appended on the right."""
    return np.hstack([x, np.full((len(x), 1), flag)])


def build_fit_set(*, family: str, train: pl.DataFrame, refit: datetime) -> FitSet:
    """Return the design matrix and masks of one family at one refit.

    Args:
        family: `F` or `E0F` (ENS rows, 11 inputs), `M` (two kinds of rows, 12 inputs), or `MF` (the
            last 365 days of ENS rows before the stopping window, 12 inputs).
        train: Rows of `split_rows` with a `scaled` target column, valid times before the cut.
        refit: The refit date.

    Returns:
        The inputs, the physics-lite centre, the target, the fit and stopping masks, each row's
        valid time in microseconds, and whether each row is an analysis-weather row.

    Raises:
        ValueError: If family M has a training row without analysis inputs, or a mask is empty.
    """
    stop_start = stop_start_of(refit=refit)
    in_stop = (train["time"] >= stop_start).to_numpy()
    valid_us = train["time"].dt.epoch("us").to_numpy()
    y = train["scaled"].to_numpy()
    x_ens, mu_ens = sf791.design(frame=train, source="ens")
    no_analysis = np.zeros(len(train), dtype=bool)
    if family in ("F", "E0F"):
        fit_set = FitSet(x_ens, mu_ens, y, ~in_stop, in_stop, valid_us, no_analysis)
    elif family == "MF":
        in_window = (train["time"] >= stop_start - timedelta(days=paths.MF_WINDOW_DAYS)).to_numpy()
        x_flag = with_flag(x=x_ens, flag=paths.SOURCE_FLAG_ENS)
        fit_set = FitSet(x_flag, mu_ens, y, in_window & ~in_stop, in_stop, valid_us, no_analysis)
    elif family == "M":
        missing = (
            train.filter(pl.Series(~in_stop))
            .select(pl.col(sf791.columns_of(source="analysis")).null_count())
            .row(0)
        )
        if any(missing):
            msg = f"family M has training rows without analysis inputs: {missing}"
            raise ValueError(msg)
        x_an, mu_an = sf791.design(frame=train, source="analysis")
        keep = ~in_stop
        n_an = int(keep.sum())
        fit_set = FitSet(
            np.vstack(
                [
                    with_flag(x=x_ens, flag=paths.SOURCE_FLAG_ENS),
                    with_flag(x=x_an[keep], flag=paths.SOURCE_FLAG_ANALYSIS),
                ]
            ),
            np.concatenate([mu_ens, mu_an[keep]]),
            np.concatenate([y, y[keep]]),
            np.concatenate([~in_stop, np.ones(n_an, dtype=bool)]),
            np.concatenate([in_stop, np.zeros(n_an, dtype=bool)]),
            np.concatenate([valid_us, valid_us[keep]]),
            np.concatenate([no_analysis, np.ones(n_an, dtype=bool)]),
        )
    else:
        msg = f"unknown family {family!r}"
        raise ValueError(msg)
    if not fit_set.is_fit.any() or not fit_set.is_stop.any():
        msg = f"family {family} refit {refit:%Y-%m-%d}: an empty fit or stopping set"
        raise ValueError(msg)
    return fit_set


def target_inputs(*, family: str, target: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the target rows' inputs: the 11 ENS columns, plus flag 1 for M and MF."""
    x, mu = sf791.design(frame=target, source="ens")
    if family in paths.SCRATCH_FAMILIES:
        x = with_flag(x=x, flag=paths.SOURCE_FLAG_ENS)
    return x, mu


def load_state(*, path: Path) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    """Return a stored network state and the standardisation that goes with it.

    Args:
        path: A state file saved by `fitting.save_state` (state, mean, and std).

    Returns:
        The state dictionary, the per-column mean, and the per-column standard deviation.
    """
    payload = torch.load(path, map_location=network.DEVICE)
    return payload["state"], np.asarray(payload["mean"]), np.asarray(payload["std"])


def fine_tune(
    *,
    state: dict[str, torch.Tensor],
    fit_set: FitSet,
    mean: np.ndarray,
    std: np.ndarray,
    seed: int,
    settings: Settings,
    scripted_stopping_losses: Sequence[float] | None = None,
) -> tuple[network.MixtureHead, dict[str, torch.Tensor], dict[str, object]]:
    """Fine-tune a stored network on the fit rows and keep the epoch with the lowest stopping loss.

    The loaded state's stopping loss before any step is recorded as `stop_epoch0` and is not a
    candidate for the best epoch. At least one epoch is always taken. Training stops once
    `settings.patience` epochs in a row have not lowered the best stopping loss, or at the cap.

    Args:
        state: The stored best-epoch weights to start from.
        fit_set: The inputs, targets, and masks of the fine-tune.
        mean: The stored per-column mean that standardises `fit_set.x` (kept unchanged).
        std: The stored per-column standard deviation (kept unchanged).
        seed: The seed of the batch order.
        settings: The learning rate, weight decay, epoch cap, and patience.
        scripted_stopping_losses: A hook for the unit checks: the stopping losses to use instead of
            the computed ones, the loaded state's (epoch 0) first, then one per epoch.

    Returns:
        The network with the best epoch's weights loaded, those weights, and a history of the
        per-epoch training and stopping losses, `stop_epoch0`, the 1-based `best_epoch`, and the
        number of epochs run.
    """
    device = network.DEVICE
    torch.manual_seed(seed)
    x_t = torch.tensor((fit_set.x - mean) / std, dtype=torch.float32, device=device)
    mu_t = torch.tensor(fit_set.mu, dtype=torch.float32, device=device)
    y_t = torch.tensor(fit_set.y, dtype=torch.float32, device=device)
    model = network.MixtureHead(fit_set.x.shape[1]).to(device)
    model.load_state_dict(state)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    fit_i = torch.tensor(np.flatnonzero(fit_set.is_fit), device=device)
    stop_i = torch.tensor(np.flatnonzero(fit_set.is_stop), device=device)
    generator = torch.Generator().manual_seed(seed)

    scripted = None if scripted_stopping_losses is None else iter(scripted_stopping_losses)

    def stopping_loss() -> float:
        if scripted is not None:
            return float(next(scripted))
        model.eval()
        with torch.no_grad():
            batch = {"x": x_t[stop_i], "mu": mu_t[stop_i], "actual": y_t[stop_i]}
            return float(model.nll(batch))

    epoch_zero = stopping_loss()
    best, best_state, best_epoch, since_best = float("inf"), None, 0, 0
    train_losses: list[float] = []
    stop_losses: list[float] = []
    for epoch in range(1, settings.epoch_cap + 1):
        model.train()
        order = fit_i[torch.randperm(len(fit_i), generator=generator).to(device)]
        total = torch.zeros((), device=device)
        batches = 0
        for start in range(0, len(order), network.BATCH):
            i = order[start : start + network.BATCH]
            loss = model.nll({"x": x_t[i], "mu": mu_t[i], "actual": y_t[i]})
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.detach()
            batches += 1
        score = stopping_loss()
        train_losses.append(float(total) / batches)
        stop_losses.append(score)
        if score < best:
            best, best_epoch, since_best = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
        if epoch >= paths.FINE_TUNE_MIN_EPOCHS and since_best >= settings.patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    history: dict[str, object] = {
        "train": train_losses,
        "stop": stop_losses,
        EPOCH_ZERO_KEY: epoch_zero,
        "best_epoch": best_epoch,
        "epochs_run": len(stop_losses),
        "learning_rate": settings.learning_rate,
        "weight_decay": settings.weight_decay,
        "epoch_cap": settings.epoch_cap,
        "patience": settings.patience,
    }
    return model, best_state, history


def start_state_path(*, job: Job) -> Path:
    """Return the state file that a job starts from.

    Args:
        job: The job whose start state is wanted.

    Returns:
        The stored state of experiment 795 (F, E0F) or of this experiment's M (MF).

    Raises:
        FileNotFoundError: If the stored state is missing (for MF, M has not finished).
    """
    if job.family in paths.FINE_TUNE_FAMILIES:
        path = paths.stored_state_path_795(
            family=paths.START_FAMILY_795[job.family], refit=job.refit, seed=job.seed
        )
    else:
        path = paths.state_path(family="M", refit=job.refit, seed=job.seed)
    if not path.exists():
        msg = (
            f"family {job.family} refit {job.refit:%Y-%m-%d} seed {job.seed}: no start state {path}"
        )
        raise FileNotFoundError(msg)
    return path


def train_and_forecast(
    *,
    job: Job,
    fit_set: FitSet,
    target: pl.DataFrame,
    epochs: int | None,
) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, object], dict[str, object]]:
    """Train or fine-tune one network; return its ENS-fed quantiles, the history, and the state.

    Args:
        job: The family, refit, seed, and settings.
        fit_set: The family's design matrix and masks at the refit.
        target: The rows to forecast, always from the 11 ENS columns (plus flag 1 for M and MF).
        epochs: The epochs of family M (None for 20).

    Returns:
        The (rows, 11) quantiles and the mixture mean as fractions of the new capacity; the loss
        history; and the state payload to save.
    """
    if job.family == "M":
        mean = fit_set.x[fit_set.is_fit].mean(axis=0)
        std = np.maximum(fit_set.x[fit_set.is_fit].std(axis=0), 1e-6)
        model, state, history = e742.fit_network_with_history(
            x=fit_set.x,
            mu=fit_set.mu,
            y=fit_set.y,
            is_fit=fit_set.is_fit,
            is_stop=fit_set.is_stop,
            mean=mean,
            std=std,
            epochs=epochs or paths.EPOCHS,
            seed=job.seed,
        )
        history["epochs_run"] = epochs or paths.EPOCHS
    else:
        start, mean, std = load_state(path=start_state_path(job=job))
        model, state, history = fine_tune(
            state=start,
            fit_set=fit_set,
            mean=mean,
            std=std,
            seed=job.seed,
            settings=job.settings,
        )
    x_target, mu_target = target_inputs(family=job.family, target=target)
    quantiles = network.predict_quantiles(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    centre = sf791.mixture_mean(model=model, x=x_target, mu=mu_target, mean=mean, std=std)
    payload = {"state": state, "mean": mean.tolist(), "std": std.tolist()}
    return (quantiles, centre), history, payload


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
        "--families", nargs="+", choices=paths.FAMILIES, default=list(paths.FINE_TUNE_FAMILIES)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Epochs of M and the cap of the fine-tune (a smoke test passes 1).",
    )
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--init-to", type=str, default=None, help="Last run kept, inclusive.")
    parser.add_argument("--known-answer", action="store_true", help="Run the two control fits.")
    return parser.parse_args()


def make_jobs(*, args: argparse.Namespace) -> list[Job]:
    """Return the jobs in their fixed order."""
    if args.known_answer:
        root = paths.KNOWN_ANSWER_DIR
        zero = Settings(
            learning_rate=0.0, weight_decay=0.0, epoch_cap=1, patience=paths.FINE_TUNE_PATIENCE
        )
        return [
            Job(
                family,
                paths.KNOWN_ANSWER_REFIT,
                paths.KNOWN_ANSWER_SEED,
                root,
                root / "models",
                zero,
            )
            for family in paths.FINE_TUNE_FAMILIES
        ]
    settings = Settings(
        learning_rate=paths.FINE_TUNE_LEARNING_RATE,
        weight_decay=paths.FINE_TUNE_WEIGHT_DECAY,
        epoch_cap=args.epochs or paths.FINE_TUNE_EPOCH_CAP,
        patience=paths.FINE_TUNE_PATIENCE,
    )
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    seeds = list(paths.SEEDS) if args.seeds is None else [s for s in args.seeds if s in paths.SEEDS]
    return [
        Job(family, refit, seed, paths.FIT_DIR, paths.MODEL_DIR, settings)
        for refit in refits
        for family in args.families
        for seed in seeds
    ]


def log_process_at_exit(*, worker: int) -> float:
    """Return the start time, and log this worker process's wall time when the process ends."""
    start = time.time()
    atexit.register(lambda: log_time(job=f"process worker {worker}", start=start, end=time.time()))
    return start


def job_stamp(*, job: Job, args: argparse.Namespace, digests: dict[str, str]) -> str:
    """Return the code-hash stamp of one job (code, options, input files, and the start state)."""
    kind = "both" if job.family == "M" else "ens"
    start = "" if job.family == "M" else fitting.files_digest(files=[start_state_path(job=job)])
    return p745.code_stamp(
        scripts=SCRIPTS,
        options=(
            f"family={job.family} sites={args.sites} init_to={args.init_to} epochs={args.epochs} "
            f"settings={job.settings} known_answer={args.known_answer}{digests[kind]}{start}"
        ),
    )


def main() -> None:
    """Fit every assigned job, skipping fits whose stamp matches."""
    args = parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    jobs = make_jobs(args=args)
    mine = jobs[args.worker :: args.workers]
    ens_files = [p795.ens_input_path(site=n) for n in names]
    digests = {"ens": fitting.files_digest(files=ens_files), "both": ""}
    print(
        f"worker {args.worker}/{args.workers}: {len(mine)} of {len(jobs)} jobs on device "
        f"{network.DEVICE}; sites {len(names)}",
        flush=True,
    )
    started = log_process_at_exit(worker=args.worker)
    fit_seconds = 0.0
    frame = fit795.load_rows(
        sites=names, init_to=parse(args.init_to), analysis_dir=p795.ANALYSIS_DIR
    )
    print(f"{frame.height:,} rows from {p795.ANALYSIS_DIR}", flush=True)
    if any(job.family == "M" for job in mine):
        analysis_files = [p795.ANALYSIS_DIR / f"{n}.parquet" for n in names]
        digests["both"] = fitting.files_digest(files=ens_files + analysis_files)
    split: dict[datetime, tuple[pl.DataFrame, pl.DataFrame, dict, datetime]] = {}
    fit_sets: dict[tuple[datetime, str], FitSet] = {}
    for job in mine:
        family, refit, seed = job.family, job.refit, job.seed
        stamp = job_stamp(job=job, args=args, digests=digests)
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
        if refit not in split:
            split = {refit: sf791.split_rows(frame=frame, refit=refit, sites=sites)}
            fit_sets = {}
        train, target, cap, last_train = split[refit]
        if (refit, family) not in fit_sets:
            fit_sets = {(refit, family): build_fit_set(family=family, train=train, refit=refit)}
        fit_started = time.time()
        forecast, history, payload = train_and_forecast(
            job=job, fit_set=fit_sets[(refit, family)], target=target, epochs=args.epochs
        )
        state_path = paths.state_path(family=family, refit=refit, seed=seed, root=job.model_root)
        state_tmp = fitting.save_state(path=state_path, payload=payload)
        fit_end = time.time()
        history |= {
            "seconds": fit_end - fit_started,
            "fit_rows": int(fit_sets[(refit, family)].is_fit.sum()),
            "stop_rows": int(fit_sets[(refit, family)].is_stop.sum()),
            "target_rows": target.height,
            "last_train_time": f"{last_train}",
            "stop_start": f"{stop_start_of(refit=refit)}",
            "gpu_peak_gb": fitting.check_gpu_memory(),
            "stamp": stamp,
            "fit_code": paths.fit_code_fingerprint(),
            "family": family,
            "refit": f"{refit:%Y-%m-%d}",
            "seed": seed,
        }
        if family in paths.FINE_TUNE_FAMILIES:
            history["start_state"] = start_state_path(job=job).name
        fit_seconds += fit_end - fit_started
        table = fit795.forecast_table(
            target=target, cap=cap, refit=refit, seed=seed, forecast=forecast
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
            f"{history['seconds']:.0f} s, best epoch {history['best_epoch']} of "
            f"{history['epochs_run']}, GPU peak {history['gpu_peak_gb']:.2f} GB, "
            f"host peak {fitting.peak_host_gb():.1f} GB, {time.time() - started:.0f} s in all",
            flush=True,
        )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
