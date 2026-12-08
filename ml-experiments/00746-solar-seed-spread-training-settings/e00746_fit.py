# ruff: noqa: E402
"""Fit solar network PLP with one run's training settings and store each arm's forecasts.

The rows, the 18 inputs (experiment 742's arm IX, read only), the standardisation, the 61-day
stopping window, the capacity rule, and the network are those of experiment 742's
`e00742_solar_fit.py`, whose `load_rows` and `inputs_fingerprint` are imported. The training loop
`train_run` generalises experiment 742's `fit_network_with_history`: it takes the run's learning
rate, its schedule (constant, or a cosine decay per optimiser step from the run's rate to 2e-5 at
the last step), its batch, its epochs, and whether it tracks an exponential moving average of the
weights (decay 0.9995 per step, started as a copy of the raw weights at the end of epoch 1). Each
epoch records the mean training loss and the stopping-window loss of the raw weights and, when the
average is active, of the averaged weights. The loop keeps the weights that the run's arms need:
the raw weights at the best and at the last epoch, and the averaged weights at the best and at the
last epoch (`e00746_common.RUNS` lists the arms). The bookkeeping draws no random numbers: the seed,
the initial weights, and the batch order come from the same `torch.manual_seed` and
`torch.Generator` calls as experiment 742's loop, so arm B (the constant run's raw weights at the
best epoch) repeats experiment 742's arm IX fits, which `e00746_gate.py` checks.

Each fit (one run, refit, and seed) writes, for every arm of the run, the network state with its
standardiser (`models/<arm>/solar_PLP_<refit>_seed<seed>.pt`), a JSON history, and the quantile
table in experiment 742's fit-file layout (`fits/<arm>/refit=<refit>_seed=<seed>.parquet`), each
atomically, the table last. The history holds the per-epoch losses, the best epochs, the kept
epoch, the steps per epoch, the learning rate at the first and last step, the seconds, the peak
GPU memory, the row counts, and a SHA-256 fingerprint of the input files, of the run's settings, and
of the source of this script and of the experiment 742 and 666 modules it trains with.
A fit is skipped only when every arm's table and history exist and every fingerprint matches. The
script asserts that no training or stopping-window row has a valid time or a run at or after the
refit.

Each fit appends a `GPU` line to the time log. Before each fit, the script sums the time log's
`GPU` lines and stops with exit code 8 once they reach 6 GPU-process-hours. Except in the gate's own
fit (`--worker gate`), the script refuses to fit, with exit code 11, unless `gate.json` exists,
records a passed gate, and holds the fingerprint the constant run would have now with the same
farms, window, and epochs. An exception is
written, with its traceback, to `failures/` and the script exits with code 9.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00746-* \
        OMP_NUM_THREADS=1 <python> e00746_fit.py --run constant [--seeds 0 2 4] \
        [--refits 2025-11-01] [--init-from 2025-07-01 --init-to 2025-10-03] [--sites F] \
        [--epochs 2] [--worker even]
    <python> e00746_fit.py --selftest
    <python> e00746_fit.py --count-steps

`--selftest` runs the checks on synthetic data and on the imported modules, and fits nothing real.
`--count-steps` prints each run's training rows and optimiser steps per epoch at each refit, and
fits nothing. `--epochs` overrides the run's epochs (a smoke test passes 2).
"""

import argparse
import copy
import fcntl
import importlib
import itertools
import json
import math
import os
import resource
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final
from unittest import mock

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742  # ty: ignore[unresolved-import]
import e00746_common as paths
import e00746_steps as steps
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from studies.pv_dataset import pv_sites

IMPORTED_ATTRIBUTES: Final[tuple[tuple[str, str], ...]] = (
    ("e00666_common", "capacity_before"),
    ("e00666_common", "QUANTILES"),
    ("e00666_common", "LEVELS"),
    ("e00666_network", "MixtureHead"),
    ("e00666_network", "DEVICE"),
    ("e00666_network", "BATCH"),
    ("e00666_network", "LEARNING_RATE"),
    ("e00666_network", "WEIGHT_DECAY"),
    ("e00666_network", "predict_quantiles"),
    ("e00666_solar_fit", "COLUMNS"),
    ("e00666_solar_fit", "MAX_LEAD_HOURS"),
    ("e00666_solar_fit", "REFIT_GAP_DAYS"),
    ("e00666_solar_fit", "REFIT_MONTHS"),
    ("e00666_solar_fit", "VALIDATION_DAYS"),
    ("e00666_solar_fit", "month_add"),
    ("e00742_common", "inputs_dir"),
    ("e00742_common", "fit_dir"),
    ("e00742_common", "LABELS_PATH"),
    ("e00742_solar_fit", "fit_network_with_history"),
    ("e00742_solar_fit", "inputs_fingerprint"),
    ("e00742_solar_fit", "load_rows"),
    ("e00742_score", "HEADLINE_END"),
    ("e00742_score", "KEYS"),
    ("e00742_score", "block_of"),
    ("e00742_score", "lead_band"),
    ("e00742_score", "capacity_frame"),
    ("e00742_score", "climatology"),
    ("e00742_score", "per_row_losses"),
    ("e00742_export", "night_mask"),
    ("e00742_charts", "hour_axis"),
    ("e00742_charts", "hours_of"),
    ("e00742_charts", "optimise"),
    ("e00742_charts", "MIDDLE_TITLE"),
    ("studies.charts", "CONTENT_WIDTH_PX"),
    ("studies.charts", "DASH"),
    ("studies.charts", "figure"),
    ("studies.power", "scan_power"),
    ("studies.pv_dataset", "pv_sites"),
    ("studies.solar", "zenith"),
)
"""Every attribute the scripts of this experiment take from another module; `--selftest` checks
that each exists."""


@dataclass(frozen=True)
class RefitData:
    """The training rows, the target rows, and the capacities of one refit."""

    refit: datetime
    train: pl.DataFrame
    target: pl.DataFrame
    capacity: dict[str, dict[str, float]]


def learning_rate_at(*, step: int, total: int, peak: float) -> float:
    """Return the cosine schedule's rate at a 0-based step: `peak` at step 0, the floor at the last.

    Args:
        step: The optimiser step, from 0 to `total - 1`.
        total: The run's number of optimiser steps.
        peak: The rate at step 0.

    Returns:
        `FINAL_LEARNING_RATE + (peak - FINAL_LEARNING_RATE) * (1 + cos(pi * step / (total - 1)))
        / 2`.
    """
    if total <= 1:
        return paths.FINAL_LEARNING_RATE
    floor = paths.FINAL_LEARNING_RATE
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * step / (total - 1)))


def assert_no_leakage(*, rows: pl.DataFrame, refit: datetime, name: str) -> None:
    """Raise unless every row's valid time and run are before the refit.

    Args:
        rows: Rows with `time` (the valid time) and `init_time` (the 00 UTC run).
        refit: The refit instant.
        name: The rows' name, for the message.
    """
    if rows.height == 0:
        return
    late = rows.filter((pl.col("time") >= refit) | (pl.col("init_time") >= refit)).height
    if late:
        msg = f"{late} {name} rows have a valid time or a run at or after the refit {refit}"
        raise ValueError(msg)


def clone_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached copy of a module's state."""
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


@dataclass
class Track:
    """The stopping-window losses of one set of weights (raw or averaged), and its best epoch."""

    keep_best: bool
    losses: list[float] = field(default_factory=list)
    best_score: float = float("inf")
    best_epoch: int = 0
    best_state: dict[str, torch.Tensor] | None = None

    def record(self, *, module: network.MixtureHead, batch: dict[str, torch.Tensor]) -> None:
        """Score `module` on the stopping window and keep its weights if they are the best yet."""
        module.eval()
        with torch.no_grad():
            score = float(module.nll(batch))
        self.losses.append(score)
        if score < self.best_score:
            self.best_score, self.best_epoch = score, len(self.losses)
            if self.keep_best:
                self.best_state = clone_state(module)


@dataclass
class Trainer:
    """One network's training state: tensors, optimiser, batch-order generator, and average."""

    settings: paths.RunSettings
    model: network.MixtureHead
    optimiser: torch.optim.Optimizer
    x: torch.Tensor
    mu: torch.Tensor
    y: torch.Tensor
    fit_i: torch.Tensor
    generator: torch.Generator
    total_steps: int
    step: int = 0
    average: network.MixtureHead | None = None
    rates: list[float] = field(default_factory=list)

    def start_average(self) -> None:
        """Start the moving average as a copy of the raw weights; this draws no random number."""
        self.average = copy.deepcopy(self.model)
        self.average.requires_grad_(requires_grad=False)

    def epoch(self) -> float:
        """Run one epoch of optimiser steps, as experiment 742's loop does; return its mean loss."""
        device = network.DEVICE
        self.model.train()
        order = self.fit_i[torch.randperm(len(self.fit_i), generator=self.generator).to(device)]
        total = torch.zeros((), device=device)
        batches = 0
        averaged = [] if self.average is None else list(self.average.parameters())
        raw = list(self.model.parameters())
        for start in range(0, len(order), self.settings.batch):
            if self.settings.schedule == "cosine":
                rate = learning_rate_at(
                    step=self.step, total=self.total_steps, peak=self.settings.learning_rate
                )
                for group in self.optimiser.param_groups:
                    group["lr"] = rate
            if self.step in (0, self.total_steps - 1):
                self.rates.append(float(self.optimiser.param_groups[0]["lr"]))
            i = order[start : start + self.settings.batch]
            loss = self.model.nll({"x": self.x[i], "mu": self.mu[i], "actual": self.y[i]})
            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()
            if averaged:
                with torch.no_grad():
                    for mean_weight, weight in zip(averaged, raw, strict=True):
                        mean_weight.lerp_(weight.detach(), 1.0 - paths.EMA_DECAY)
            total += loss.detach()
            batches += 1
            self.step += 1
        return float(total) / batches


def train_run(
    *,
    x: np.ndarray,
    mu: np.ndarray,
    y: np.ndarray,
    is_fit: np.ndarray,
    is_stop: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    settings: paths.RunSettings,
    seed: int,
) -> tuple[network.MixtureHead, dict[paths.WeightsKind, dict[str, torch.Tensor]], dict]:
    """Train one network with a run's settings, keeping the weights its arms need.

    The random draws are those of `e00742_solar_fit.fit_network_with_history`: `torch.manual_seed`
    before the tensors and the network are built, and a `torch.Generator` seeded alike for the
    batch order. Nothing else draws a random number, so a run with the constant rate of 2e-3 and
    batch 2,048 follows the trajectory of experiment 742's loop exactly.

    Args:
        x: The input columns, one row per training or stopping-window row.
        mu: The mean physics-lite power of each row, the centre of the mixture.
        y: The capacity-scaled target of each row.
        is_fit: True on the rows the network trains on.
        is_stop: True on the stopping-window rows.
        mean: The per-column mean used to standardise `x`.
        std: The per-column standard deviation used to standardise `x`.
        settings: The run's settings.
        seed: The seed of the weights and of the batch order.

    Returns:
        The network (its weights are those of the last epoch, so callers load the state they
        want), the kept weights by kind, and the history.
    """
    device = network.DEVICE
    torch.manual_seed(seed)
    x_t = torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    model = network.MixtureHead(x.shape[1]).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=network.WEIGHT_DECAY
    )
    fit_i = torch.tensor(np.flatnonzero(is_fit), device=device)
    stop_i = torch.tensor(np.flatnonzero(is_stop), device=device)
    generator = torch.Generator().manual_seed(seed)
    stop_batch = {"x": x_t[stop_i], "mu": mu_t[stop_i], "actual": y_t[stop_i]}
    steps_per_epoch = math.ceil(len(fit_i) / settings.batch)
    trainer = Trainer(
        settings=settings,
        model=model,
        optimiser=optimiser,
        x=x_t,
        mu=mu_t,
        y=y_t,
        fit_i=fit_i,
        generator=generator,
        total_steps=steps_per_epoch * settings.epochs,
    )
    wanted = set(settings.arms.values())
    raw = Track(keep_best="raw_best" in wanted)
    averaged = Track(keep_best="ema_best" in wanted)
    train_losses: list[float] = []
    for epoch in range(settings.epochs):
        train_losses.append(trainer.epoch())
        if settings.ema and epoch + 1 == paths.EMA_START_EPOCH:
            trainer.start_average()
        raw.record(module=model, batch=stop_batch)
        if trainer.average is not None:
            averaged.record(module=trainer.average, batch=stop_batch)
    states: dict[paths.WeightsKind, dict[str, torch.Tensor]] = {}
    if raw.best_state is not None:
        states["raw_best"] = raw.best_state
    if averaged.best_state is not None:
        states["ema_best"] = averaged.best_state
    if "raw_last" in wanted:
        states["raw_last"] = clone_state(model)
    if "ema_last" in wanted and trainer.average is not None:
        states["ema_last"] = clone_state(trainer.average)
    missing = wanted - set(states)
    if missing:
        msg = f"run {settings.name}: no weights kept for {sorted(missing)}"
        raise ValueError(msg)
    history = {
        "train": train_losses,
        "stop_raw": raw.losses,
        "stop_ema": averaged.losses if settings.ema else None,
        "best_epoch_raw": raw.best_epoch,
        "best_epoch_ema": averaged.best_epoch if settings.ema else None,
        "last_epoch": settings.epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": trainer.total_steps,
        "learning_rate_first": trainer.rates[0],
        "learning_rate_last": trainer.rates[-1],
    }
    return model, states, history


def stored_epoch(*, weights: paths.WeightsKind, history: dict) -> int:
    """Return the 1-based epoch whose weights an arm keeps."""
    if weights == "raw_best":
        return int(history["best_epoch_raw"])
    if weights == "ema_best":
        return int(history["best_epoch_ema"])
    return int(history["last_epoch"])


def refit_data(*, frame: pl.DataFrame, sites: pl.DataFrame, refit: datetime) -> RefitData:
    """Return one refit's training and target rows, as experiment 742's fit script builds them.

    Args:
        frame: Every farm's daylight rows (`e00742_solar_fit.load_rows`).
        sites: The farms, from `pv_sites`.
        refit: The refit instant.

    Returns:
        The training rows (valid before the refit less one day, run before the refit, finite
        power, with the capacity-scaled target `scaled`), the target rows (runs of the three
        months from the refit), and each farm's capacities.
    """
    end = old.month_add(start=refit, months=old.REFIT_MONTHS)
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    cap = {
        row["site"]: common.capacity_before(
            time_series_id=row["time_series_id"],
            refit=refit,
            old_mw=row["effective_capacity_mw"],
        )
        for row in sites.iter_rows(named=True)
    }
    ratio = pl.col("series").replace_strict(
        {f: v["ratio"] for f, v in cap.items()}, return_dtype=pl.Float64
    )
    train = frame.filter(
        (pl.col("time") < cutoff) & (pl.col("init_time") < refit) & pl.col("actual").is_finite()
    ).with_columns(scaled=pl.col("actual").cast(pl.Float64) / ratio)
    target = frame.filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
    if train.height == 0 or target.height == 0:
        msg = f"refit {refit:%Y-%m-%d}: {train.height} training rows, {target.height} target"
        raise ValueError(msg)
    return RefitData(refit=refit, train=train, target=target, capacity=cap)


def stop_mask(*, train: pl.DataFrame, refit: datetime) -> np.ndarray:
    """Return True on the stopping-window rows: the last 61 days of the training rows."""
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    return (train["time"] >= cutoff - timedelta(days=old.VALIDATION_DAYS)).to_numpy()


def fit_and_predict(
    *, data: RefitData, settings: paths.RunSettings, seed: int
) -> tuple[dict[paths.ArmName, np.ndarray], dict, dict[str, object]]:
    """Train one network, save every arm's state, and return each arm's target quantiles.

    Args:
        data: The refit's rows.
        settings: The run's settings.
        seed: The seed.

    Returns:
        Each arm's quantiles of the target rows as capacity fractions, the history, and the
        standardiser (`mean` and `std` as lists).
    """
    train, refit = data.train, data.refit
    is_stop = stop_mask(train=train, refit=refit)
    is_fit = ~is_stop
    assert_no_leakage(rows=train.filter(pl.Series(is_fit)), refit=refit, name="training")
    assert_no_leakage(rows=train.filter(pl.Series(is_stop)), refit=refit, name="stopping-window")
    x = train.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    model, states, history = train_run(
        x=x,
        mu=train["pl_mean"].to_numpy().astype(np.float64),
        y=train["scaled"].to_numpy(),
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        settings=settings,
        seed=seed,
    )
    history["fit_rows"] = int(is_fit.sum())
    history["stop_rows"] = int(is_stop.sum())
    history["latest_training_valid_time"] = str(train["time"].max())
    standardiser: dict[str, object] = {"mean": mean.tolist(), "std": std.tolist()}
    target_x = data.target.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    target_mu = data.target["pl_mean"].to_numpy().astype(np.float64)
    out: dict[paths.ArmName, np.ndarray] = {}
    for arm, weights in settings.arms.items():
        folder = paths.model_dir(arm=arm)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"solar_PLP_{refit:%Y-%m-%d}_seed{seed}.tmp"
        torch.save({"state": states[weights], **standardiser, "weights": weights}, tmp)
        tmp.rename(tmp.with_suffix(".pt"))
        model.load_state_dict(states[weights])
        model.eval()
        out[arm] = network.predict_quantiles(
            model=model, x=target_x, mu=target_mu, mean=mean, std=std
        )
    return out, history, standardiser


def save_arm(
    *,
    arm: paths.ArmName,
    data: RefitData,
    seed: int,
    fraction: np.ndarray,
    history: dict,
) -> int:
    """Write one arm's history and quantile table (MW) atomically, the table last; return rows."""
    path = paths.fit_path(arm=arm, refit=data.refit, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_mw = data.target["series"].replace_strict(
        {f: v["new_mw"] for f, v in data.capacity.items()}, return_dtype=pl.Float64
    )
    table = data.target.select("series", "time_series_id", "init_time", "time").with_columns(
        refit=pl.lit(data.refit),
        seed=pl.lit(seed),
        new_mw=new_mw,
        **{
            q: pl.Series(fraction[:, i] * new_mw.to_numpy()) for i, q in enumerate(common.QUANTILES)
        },
    )
    history_tmp = path.with_suffix(".json.tmp")
    history_tmp.write_text(json.dumps(history))
    history_tmp.rename(path.with_suffix(".json"))
    table.write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    return table.height


def finished(*, settings: paths.RunSettings, refit: datetime, seed: int, fingerprint: str) -> bool:
    """Return whether every arm's table and history exist with a matching fingerprint."""
    for arm in settings.arms:
        path = paths.fit_path(arm=arm, refit=refit, seed=seed)
        history_path = path.with_suffix(".json")
        if not (path.exists() and history_path.exists()):
            return False
        if json.loads(history_path.read_text()).get("inputs_sha256") != fingerprint:
            print(f"{arm} {path.name}: inputs or settings changed since this fit; refitting")
            return False
    return True


def append_time_log(*, line: str) -> None:
    """Append one line to the time log under an exclusive lock, writing the header if new."""
    paths.TIME_LOG.parent.mkdir(parents=True, exist_ok=True)
    with paths.TIME_LOG.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        if not handle.read(1):
            handle.write(paths.TIME_LOG_HEADER + "\n")
        handle.write(line + "\n")
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_UN)


def gpu_seconds_logged() -> float:
    """Return the sum of the `seconds` of the time log's `GPU` lines (one per fit)."""
    if not paths.TIME_LOG.exists():
        return 0.0
    log = pl.read_csv(paths.TIME_LOG, infer_schema_length=0)
    if log.height == 0:
        return 0.0
    gpu = log.filter(pl.col("device") == "GPU")["seconds"].cast(pl.Float64, strict=False)
    return float(gpu.fill_null(0.0).sum())


def stamp(moment: float) -> str:
    """Return a Unix time as an ISO 8601 UTC stamp to the second."""
    return datetime.fromtimestamp(moment, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def record_failure(*, label: str, error: BaseException) -> None:
    """Write the exception message and traceback of a failed run to `failures/`."""
    paths.FAILURE_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "script": Path(__file__).name,
        "label": label,
        "time_utc": stamp(time.time()),
        "argv": sys.argv,
        "exception": f"{type(error).__name__}: {error}",
        "traceback": traceback.format_exception(error),
    }
    path = paths.FAILURE_DIR / f"{label}_{os.getpid()}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"failure recorded in {path}", file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=tuple(paths.RUNS), default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--refits", type=str, nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS]
    )
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override (a smoke test).")
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--worker", type=str, default="main", help="A label for the logs.")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--count-steps", action="store_true")
    args = parser.parse_args()
    if not (args.selftest or args.count_steps) and args.run is None:
        parser.error("--run is required")
    return args


def parse_day(text: str | None) -> datetime | None:
    """Return a date given as text as a UTC instant, or `None`."""
    return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)


def load(args: argparse.Namespace) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Return the farms, their daylight rows, and the farms' site codes."""
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    frame = e742.load_rows(
        arm=paths.INPUTS_ARM,
        sites=names,
        init_from=parse_day(args.init_from),
        init_to=parse_day(args.init_to),
    )
    return sites, frame, names


def fit_fingerprint(
    *, args: argparse.Namespace, settings: paths.RunSettings, names: list[str]
) -> str:
    """Return the fingerprint each fit's history stores as `inputs_sha256`.

    The fingerprint is the SHA-256 of experiment 742's input files for the farms in `names`, of the
    run's settings, of the initialisation window and farms in `args`, and of the text of
    `e00746_fit.py` and `e00746_common.py`, so a change to the inputs, the settings, or either
    script invalidates every fit made before it.

    Args:
        args: The parsed arguments, for `init_from` and `init_to`.
        settings: The run's settings, with the epochs the fit used.
        names: The farms' site codes.

    Returns:
        The fingerprint as hexadecimal text.
    """
    return e742.inputs_fingerprint(
        arm=paths.INPUTS_ARM,
        sites=names,
        options=(
            f"init_from={args.init_from} init_to={args.init_to} sites={sorted(names)} "
            f"{settings.options()} code={paths.code_sha256()}"
        ),
    )


def require_gate(*, args: argparse.Namespace, names: list[str]) -> None:
    """Exit with code 11 unless `gate.json` records a passed gate on the current constant run.

    Args:
        args: The parsed arguments, for `epochs`, `init_from`, and `init_to`.
        names: The farms' site codes.
    """
    constant = paths.RUNS["constant"]
    if args.epochs is not None:
        constant = replace(constant, epochs=args.epochs)
    expected = fit_fingerprint(args=args, settings=constant, names=names)
    problem = None
    if not paths.GATE_PATH.exists():
        problem = f"{paths.GATE_PATH} does not exist"
    else:
        gate = json.loads(paths.GATE_PATH.read_text())
        if not gate.get("passed"):
            problem = f"{paths.GATE_PATH} records a failed gate"
        elif gate.get("fit_fingerprint") != expected:
            problem = (
                f"{paths.GATE_PATH} holds fingerprint {str(gate.get('fit_fingerprint'))[:12]}, "
                f"not the constant run's current {expected[:12]}"
            )
    if problem is not None:
        print(f"refusing to fit: {problem}; run the gate phase first", flush=True)
        sys.exit(paths.EXIT_NO_GATE)


def count_steps(args: argparse.Namespace) -> None:
    """Print each run's training rows and optimiser steps per epoch at each refit; fit nothing."""
    sites, frame, _ = load(args)
    for text in args.refits:
        refit = datetime.fromisoformat(text).replace(tzinfo=UTC)
        data = refit_data(frame=frame, sites=sites, refit=refit)
        is_stop = stop_mask(train=data.train, refit=refit)
        n_fit = int((~is_stop).sum())
        for settings in paths.RUNS.values():
            steps = math.ceil(n_fit / settings.batch)
            print(
                f"refit {text}: {n_fit:,} fit rows, {int(is_stop.sum()):,} stopping rows, "
                f"{data.target.height:,} target rows; run {settings.name}: batch "
                f"{settings.batch}, {steps} steps per epoch, {steps * settings.epochs:,} steps",
                flush=True,
            )


def run_fits(args: argparse.Namespace) -> None:
    """Fit every refit and seed of one run, skipping finished fits."""
    settings = paths.RUNS[args.run]
    if args.epochs is not None:
        settings = replace(settings, epochs=args.epochs)
    seeds = settings.seeds if args.seeds is None else tuple(args.seeds)
    unknown = set(seeds) - set(paths.RUNS[args.run].seeds)
    if unknown:
        msg = f"run {args.run} has no seeds {sorted(unknown)} in the plan"
        raise ValueError(msg)
    sites, frame, names = load(args)
    fingerprint = fit_fingerprint(args=args, settings=settings, names=names)
    if args.worker != "gate":
        require_gate(args=args, names=names)
    print(
        f"run {settings.name} ({args.worker}): {frame.height:,} daylight rows on device "
        f"{network.DEVICE}; seeds {list(seeds)}; fingerprint {fingerprint[:12]}",
        flush=True,
    )
    budget = paths.GPU_BUDGET_HOURS * 3600.0
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, paths.GPU_MEMORY_CAP_GB * 1e9 / total))
    for text in sorted(args.refits):
        refit = datetime.fromisoformat(text).replace(tzinfo=UTC)
        data = refit_data(frame=frame, sites=sites, refit=refit)
        for seed in seeds:
            if finished(settings=settings, refit=refit, seed=seed, fingerprint=fingerprint):
                continue
            used = gpu_seconds_logged()
            if used >= budget:
                print(
                    f"GPU budget: the time log holds {used / 3600:.2f} GPU-process-hours, at or "
                    f"over {paths.GPU_BUDGET_HOURS}; stopping before run {settings.name} refit "
                    f"{text} seed {seed}",
                    flush=True,
                )
                sys.exit(paths.EXIT_BUDGET)
            started = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            fractions, history, _ = fit_and_predict(data=data, settings=settings, seed=seed)
            history.update(
                {
                    "run": settings.name,
                    "refit": text,
                    "seed": seed,
                    "device": str(network.DEVICE),
                    "seconds": time.time() - started,
                    "peak_gpu_bytes": int(torch.cuda.max_memory_allocated())
                    if torch.cuda.is_available()
                    else 0,
                    "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                    "train_rows": data.train.height,
                    "target_rows": data.target.height,
                    "inputs_sha256": fingerprint,
                    "stop": history["stop_raw"],
                }
            )
            rows = 0
            for arm, weights in settings.arms.items():
                arm_history = {
                    **history,
                    "arm": arm,
                    "weights": weights,
                    "stored_epoch": stored_epoch(weights=weights, history=history),
                }
                rows = save_arm(
                    arm=arm, data=data, seed=seed, fraction=fractions[arm], history=arm_history
                )
            ended = time.time()
            append_time_log(
                line=(
                    f"fit:{settings.name}:{text}:seed{seed},GPU,{stamp(started)},{stamp(ended)},"
                    f"{ended - started:.1f},"
                    f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},ok"
                )
            )
            print(
                f"run {settings.name} refit {text} seed {seed}: {rows:,} rows per arm, "
                f"{ended - started:.1f} s, {history['steps_per_epoch']} steps per epoch, best "
                f"epoch raw {history['best_epoch_raw']}"
                + (
                    f" average {history['best_epoch_ema']}"
                    if history["best_epoch_ema"] is not None
                    else ""
                )
                + f", peak GPU {history['peak_gpu_bytes'] / 1e9:.2f} GB, peak RSS "
                f"{history['peak_rss_gb']:.1f} GB",
                flush=True,
            )


def synthetic(*, rows: int, seed: int) -> dict[str, np.ndarray]:
    """Return a small synthetic training set with 18 columns, for the selftest."""
    generator = np.random.default_rng(seed)
    x = generator.normal(size=(rows, len(old.COLUMNS)))
    mu = np.clip(0.5 + 0.1 * x[:, 0], 0.0, 1.0)
    y = np.clip(mu + 0.05 * x[:, 1] + 0.02 * generator.normal(size=rows), 0.0, 1.0)
    is_stop = np.zeros(rows, dtype=bool)
    is_stop[-rows // 5 :] = True
    return {"x": x, "mu": mu, "y": y, "is_fit": ~is_stop, "is_stop": is_stop}


def check_imports() -> None:
    """Raise unless every attribute this experiment takes from another module exists."""
    missing = []
    for module_name, attribute in IMPORTED_ATTRIBUTES:
        module = importlib.import_module(module_name)
        if not hasattr(module, attribute):
            missing.append(f"{module_name}.{attribute}")
    if missing:
        msg = f"imported attributes missing: {missing}"
        raise AssertionError(msg)
    print(f"selftest: all {len(IMPORTED_ATTRIBUTES)} imported attributes exist", flush=True)


def check_trajectory() -> None:
    """Raise unless the constant run repeats experiment 742's loop and the average moves."""
    data = synthetic(rows=10_000, seed=1)
    mean = data["x"][data["is_fit"]].mean(axis=0)
    std = data["x"][data["is_fit"]].std(axis=0)
    epochs = 4
    _, reference_state, reference = e742.fit_network_with_history(
        **data, mean=mean, std=std, epochs=epochs, seed=3
    )
    constant = replace(paths.RUNS["constant"], epochs=epochs)
    _, states, history = train_run(**data, mean=mean, std=std, settings=constant, seed=3)
    same_state = all(
        torch.equal(states["raw_best"][k], reference_state[k]) for k in reference_state
    )
    if not (same_state and history["stop_raw"] == reference["stop"]):
        msg = "the constant run with the moving average does not repeat experiment 742's loop"
        raise AssertionError(msg)
    if (
        history["train"] != reference["train"]
        or history["best_epoch_raw"] != reference["best_epoch"]
    ):
        msg = "the training losses or the best epoch differ from experiment 742's loop"
        raise AssertionError(msg)
    print(
        "selftest: the constant run with the moving average and the extra evaluations repeats "
        f"experiment 742's loop exactly (raw best weights, {epochs} stopping and training losses, "
        f"best epoch {history['best_epoch_raw']})",
        flush=True,
    )
    if history["stop_ema"][0] != history["stop_raw"][0]:
        msg = "the average's loss at epoch 1 differs from the raw weights' loss"
        raise AssertionError(msg)
    if torch.equal(states["ema_last"]["net.0.weight"], states["raw_last"]["net.0.weight"]):
        msg = "the moving average never moved away from the raw weights"
        raise AssertionError(msg)


def check_average() -> None:
    """Raise unless the moving average after 2 epochs matches a hand-rolled average of the steps.

    The hand-rolled loop repeats the constant run's random draws and optimiser steps, copies the
    raw weights at the end of epoch 1, and after every step of epoch 2 sets
    `avg = 0.9995 * avg + 0.0005 * w` in float64.
    """
    data = synthetic(rows=10_000, seed=2)
    mean = data["x"][data["is_fit"]].mean(axis=0)
    std = data["x"][data["is_fit"]].std(axis=0)
    settings = replace(paths.RUNS["constant"], epochs=2)
    _, states, _ = train_run(**data, mean=mean, std=std, settings=settings, seed=7)
    device = network.DEVICE
    torch.manual_seed(7)
    x = torch.tensor((data["x"] - mean) / std, dtype=torch.float32, device=device)
    mu = torch.tensor(data["mu"], dtype=torch.float32, device=device)
    y = torch.tensor(data["y"], dtype=torch.float32, device=device)
    model = network.MixtureHead(x.shape[1]).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=network.WEIGHT_DECAY
    )
    fit_i = torch.tensor(np.flatnonzero(data["is_fit"]), device=device)
    generator = torch.Generator().manual_seed(7)
    average: dict[str, torch.Tensor] = {}
    for epoch in range(settings.epochs):
        model.train()
        order = fit_i[torch.randperm(len(fit_i), generator=generator).to(device)]
        for start in range(0, len(order), settings.batch):
            i = order[start : start + settings.batch]
            loss = model.nll({"x": x[i], "mu": mu[i], "actual": y[i]})
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            if average:
                for name, weight in model.named_parameters():
                    average[name] = 0.9995 * average[name] + 0.0005 * weight.detach().double()
        if epoch == 0:
            average = {n: w.detach().double().clone() for n, w in model.named_parameters()}
    largest = max(
        float((states["ema_last"][name].double() - value).abs().max())
        for name, value in average.items()
    )
    moved = max(
        float((states["ema_last"][name].double() - states["raw_last"][name].double()).abs().max())
        for name in average
    )
    if largest > 1e-5 or moved <= 100 * largest:
        msg = f"the moving average differs from the hand-rolled average by up to {largest:.3g}"
        raise AssertionError(msg)
    print(
        f"selftest: after 2 epochs the moving average matches a hand-rolled float64 average to "
        f"{largest:.2g} (the raw weights differ from the average by up to {moved:.2g})",
        flush=True,
    )


def check_schedule() -> None:
    """Raise unless the average leaves the cosine run's raw trajectory alone and the rate decays."""
    data = synthetic(rows=10_000, seed=1)
    mean = data["x"][data["is_fit"]].mean(axis=0)
    std = data["x"][data["is_fit"]].std(axis=0)
    epochs = 4
    cosine = replace(paths.RUNS["cosine"], epochs=epochs)
    no_average = replace(cosine, ema=False, arms={"C": "raw_best", "CL": "raw_last"})
    _, with_states, with_history = train_run(**data, mean=mean, std=std, settings=cosine, seed=5)
    _, without_states, without_history = train_run(
        **data, mean=mean, std=std, settings=no_average, seed=5
    )
    if with_history["stop_raw"] != without_history["stop_raw"] or not all(
        torch.equal(with_states["raw_last"][k], without_states["raw_last"][k])
        for k in without_states["raw_last"]
    ):
        msg = "the moving average changed the raw trajectory of the cosine run"
        raise AssertionError(msg)
    print(
        "selftest: with and without the moving average, the cosine run's raw trajectory is "
        "identical",
        flush=True,
    )
    first, last = with_history["learning_rate_first"], with_history["learning_rate_last"]
    if abs(first - cosine.learning_rate) > 1e-15 or abs(last - paths.FINAL_LEARNING_RATE) > 1e-15:
        msg = f"the cosine schedule runs from {first} to {last}"
        raise AssertionError(msg)
    total = with_history["total_steps"]
    rates = [learning_rate_at(step=s, total=total, peak=2e-3) for s in range(total)]
    if any(b > a for a, b in itertools.pairwise(rates)):
        msg = "the cosine schedule is not monotone"
        raise AssertionError(msg)
    print(
        f"selftest: the cosine schedule runs from {first:g} at the first step to {last:g} at the "
        f"last ({total} steps)",
        flush=True,
    )


def check_leakage() -> None:
    """Raise unless the leakage assertion passes rows before the refit and stops a row at it."""
    refit = datetime(2025, 11, 1, tzinfo=UTC)
    before = refit - timedelta(days=2)
    safe = pl.DataFrame({"time": [before], "init_time": [before - timedelta(days=1)]})
    assert_no_leakage(rows=safe, refit=refit, name="synthetic")
    for bad in (
        pl.DataFrame({"time": [before, refit], "init_time": [before, before]}),
        pl.DataFrame({"time": [before], "init_time": [refit]}),
    ):
        try:
            assert_no_leakage(rows=bad, refit=refit, name="synthetic")
        except ValueError:
            continue
        msg = "the leakage assertion let a row at the refit through"
        raise AssertionError(msg)
    unreal = datetime(2000, 1, 1, tzinfo=UTC)
    days = [unreal - timedelta(days=d) for d in range(100, 2, -1)]
    train = pl.DataFrame({"time": [*days, unreal], "init_time": [*days, days[-1]]})
    data = RefitData(refit=unreal, train=train, target=train.clear(), capacity={})
    with (
        tempfile.TemporaryDirectory(prefix="e00746-selftest-") as folder,
        mock.patch.dict(os.environ, {"E00746_DATA_DIR": folder}),
        mock.patch.object(paths, "DATA_DIR", Path(folder)),
    ):
        try:
            fit_and_predict(data=data, settings=paths.RUNS["constant"], seed=0)
        except ValueError as error:
            if "stopping-window" not in str(error):
                raise
        else:
            msg = "fit_and_predict trained on stopping-window rows with a row at the refit"
            raise AssertionError(msg)
    print(
        "selftest: the leakage assertion raises on a row at the refit, and fit_and_predict "
        "raises on a stopping-window row at the refit",
        flush=True,
    )


def selftest() -> None:
    """Run every check on synthetic data and on the imported modules; raise on any failure."""
    check_imports()
    check_trajectory()
    check_average()
    check_schedule()
    check_leakage()
    steps.check_grid()
    print("selftest passed", flush=True)


def main() -> None:
    """Run the selftest, count the steps, or fit one run; record any failure."""
    args = parse_args()
    label = "selftest" if args.selftest else f"fit_{args.run or 'count'}_{args.worker}"
    try:
        if args.selftest:
            selftest()
        elif args.count_steps:
            count_steps(args)
        else:
            run_fits(args)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        record_failure(label=label, error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
