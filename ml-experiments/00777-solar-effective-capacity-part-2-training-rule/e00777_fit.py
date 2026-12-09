# ruff: noqa: E402
"""Fit one of experiment 777's arms quarterly and write its quantile tables in MW.

Every arm trains on experiment 745's PM30 rows and recipe: arm PM's inputs
(`solar_inputs/PM`, read only), the half-hours whose `daylight` flag is True, leads below 348 h,
cleaned actuals, training rows whose half-hour is before the refit minus one day and whose run is
before the refit, the 61-day stopping window, 20 epochs, and the best epoch kept. The target is
power over `capacity_before` (experiment 666's 99.9th percentile of the 730 days before the
refit). No input reads weather after the run's initialisation time; the inputs are 745's.

- **R2** is the control refit: `margin_fit`, experiment 745's `fit_and_predict` line for line, on
  the target, with the training and the prediction timed apart.
- **TA** is `margin_fit` on the target over m_r = 1.025; its quantiles are fractions of
  m_r `capacity_before`, `unit_mw` holds that unit, and the fit asserts that no quantile
  exceeds it.
- **C, D, E, and F** use experiment 742's training loop, copied below, with the target y = S Z.
  log S ~ N(loc, spread^2) per row: arm C learns a spread per farm (loc 0), arm D a location
  bounded at +-0.1 and a spread per farm, arm E a location per farm (spread 0, the exact
  density), and arm F reads each row's location and spread from `capacity/rows`. The learned
  parameters sit in a second AdamW group with weight decay 0; arms D and E add the prior
  lambda^2 / (2 0.05^2), summed over farms and divided by the training-row count, to each batch.
  S is integrated out by 21-node Gauss-Hermite quadrature (`e00777_quadrature`).
- **Seed pairing.** `torch.manual_seed(seed)` comes first, then the `MixtureHead`, then the
  capacity parameters from fixed values, so a capacity arm's network starts from R2's weights
  at the same seed, and the batch order is R2's.
- **Warm start.** Arms D and E start lambda at refit 1 at 0 and at refits 2 and 3 at the
  stored-epoch value of the refit before (same seed); arms C and D start the spread at part 1's
  sigma_f,r of the refit. `--second-start` starts arm C's spread at 0.03 instead, or at 0.06
  at a farm whose part 1 value is within 0.01 of 0.03 (arm C's two-start check).
- **Quantiles.** The quantiles of S Z are bisected in `torch` on the fit's device
  (`e00777_quadrature.scaled_quantiles`, 64-bit): arms C, D, and F with the atom at
  the cap, PD with the cap held at `capacity_before`. Arm E is exp(lambda) min(max(q_Z, 0), 1)
  and PE min(exp(lambda) max(q_Z, 0), 1). PD and PE are written, and stamped, before D's and E's
  own tables, so a crash between the writes never leaves a stamped arm without its control.

Each table follows experiment 745's fit layout: `series`, `time_series_id`, `init_time`, `time`,
`refit`, `seed`, `new_mw` (`capacity_before`), and the 11 quantiles in MW, sorted. Each history
JSON holds the losses per epoch, the best epoch, the capacity parameters per epoch and at the
stored epoch, and the flags `not_converged` (stored and epoch-20 values more than 0.01 apart)
and `at_bound` (|lambda| within 0.005 of 0.1). Every fit is registered in the shared GPU ledger
and refuses to start once the ledger holds 15.0 GPU-process-hours.

Every fit outside the smoke test needs `review_markers/frozen_tolerances.json`, hashed in its
phase's marker, and its stamp hashes the input files it reads (arm F's: `gates.json` and its
`capacity/rows` tables), so a changed input refuses the finished fits instead of being skipped.
The ledger records each fit's training and prediction seconds apart.

`--plant SITE=FACTOR` divides the target of one farm by `capacity_before` times FACTOR
(the synthetic-farm check), and `--variant NAME` writes to `identifiability/NAME/` instead of the
arm's own folders. `--check margin-identity` runs arm TA's own path (`margin_fit` and
`mw_table`) at a margin of exactly 1 and experiment 745's `fit_and_predict` on the same rows and
seed in one process, and fails if their MW quantiles differ by more than 1e-6 of
`capacity_before`. `--check repeat` compares the smoke fits with their repeats in the `repeat`
variant. `--check two-refits` fits arms C, D, E, and F on synthetic CPU rows over refits 1 and 2,
so the warm start runs before any real fit.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<618, 666, 742, 745, 775, and 777 folders> \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_fit.py --arm D \
        [--seeds 100 101] [--refits 2025-11-01] [--epochs 1] [--sites A] \
        [--plant A=0.952381 B=1.05 --variant planted] [--arm C --second-start --variant c_start2] \
        [--smoke] [--check margin-identity]
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742
import e00745_common as e745_paths
import e00745_fitting as fitting
import e00745_solar_fit as e745_fit
import e00777_capacity as capacity
import e00777_common as paths
import e00777_quadrature as quadrature
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

e745_paths.require_attributes(
    required={
        common: ("QUANTILES", "LEVELS"),
        network: (
            "DEVICE",
            "BATCH",
            "LEARNING_RATE",
            "WEIGHT_DECAY",
            "MixtureHead",
            "mixture_quantiles",
        ),
        old: ("COLUMNS", "EPOCHS", "REFIT_GAP_DAYS", "VALIDATION_DAYS"),
        e742: ("fit_network_with_history",),
        e745_fit: ("load_rows", "fit_and_predict"),
        e745_paths: ("solar_inputs_dir", "code_stamp", "claim", "SOLAR_ARMS"),
        fitting: ("save_state", "write_fit", "check_gpu_memory", "files_digest"),
    }
)

torch.use_deterministic_algorithms(mode=True, warn_only=True)

PM_ARM: Final = "PM30"
"""Experiment 745's arm whose rows, daylight flag, and recipe every arm here copies."""
STOP_CHUNK: Final[int] = 50_000
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00777_common.py",
    paths.CODE_DIR / "e00777_quadrature.py",
    paths.CODE_DIR / "e00777_capacity.py",
    Path(e745_fit.__file__),
    Path(fitting.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)


@dataclass(frozen=True)
class Outputs:
    """Where one fit writes: its arm's tables and states, or an identifiability variant's."""

    name: str
    fit_dir: Path
    model_dir: Path

    def table(self, *, refit: datetime, seed: int, arm: str | None = None) -> Path:
        """Return the table path of one refit and seed (of `arm`, for PD and PE)."""
        folder = self.fit_dir if arm is None else self.fit_dir.parent / arm
        return folder / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"

    def state(self, *, refit: datetime, seed: int) -> Path:
        """Return the network state path of one refit and seed."""
        return self.model_dir / f"solar_PLP_{self.name}_{refit:%Y-%m-%d}_seed{seed}.pt"


def outputs_of(*, arm: str, variant: str | None) -> Outputs:
    """Return the output folders of an arm, or of an identifiability variant of it."""
    if variant is None:
        return Outputs(name=arm, fit_dir=paths.fit_dir(arm=arm), model_dir=paths.model_dir(arm=arm))
    root = paths.IDENTIFIABILITY_DIR / variant
    return Outputs(name=f"{arm}_{variant}", fit_dir=root / "fits" / arm, model_dir=root / "models")


def load_frame(*, sites: list[str], smoke: bool) -> pl.DataFrame:
    """Return PM30's rows of the farms, with the smoke test's runs only under `--smoke`.

    Args:
        sites: The farms' site names.
        smoke: Whether to keep only the smoke test's runs.

    Returns:
        PM30's rows of the farms.

    Raises:
        FileNotFoundError: If an input file has no stamp, as experiment 745's own fit refuses.
    """
    arm = e745_paths.SOLAR_ARMS[PM_ARM]
    inputs = e745_paths.solar_inputs_dir(inputs=arm.inputs)
    for name in sites:
        if not e745_paths.stamp_path(inputs / f"{name}.parquet").exists():
            msg = (
                f"{inputs / name}.parquet has no stamp, so e00745_solar_inputs.py did not build it"
            )
            raise FileNotFoundError(msg)
    return e745_fit.load_rows(
        inputs=inputs,
        sites=sites,
        daylight=arm.daylight,
        init_from=paths.SMOKE_INIT_FROM if smoke else None,
        init_to=paths.SMOKE_INIT_TO if smoke else None,
    )


def split_rows(
    *,
    frame: pl.DataFrame,
    refit: datetime,
    caps: dict[str, paths.FarmCapacity],
    plants: dict[str, float],
    smoke: bool,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the training rows (with `scaled`, power over `capacity_before`) and target rows.

    Args:
        frame: PM30's rows of the farms.
        refit: The refit time.
        caps: Each farm's capacity history, by site name.
        plants: Each farm's plant size in MW, by site name.
        smoke: Whether this is the smoke run.

    Returns:
        The training rows and the target rows.

    Raises:
        AssertionError: If a training half-hour is not before the refit minus one day, or a
            training run is on or after the refit.
    """
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    end = paths.SMOKE_INIT_TO + timedelta(days=1) if smoke else paths.quarter_end(refit=refit)
    ratio = pl.col("series").replace_strict(
        {s: c.ratio * plants.get(s, 1.0) for s, c in caps.items()}, return_dtype=pl.Float64
    )
    train = frame.filter(
        (pl.col("time") < cutoff) & (pl.col("init_time") < refit) & pl.col("actual").is_finite()
    ).with_columns(scaled=pl.col("actual").cast(pl.Float64) / ratio)
    target = frame.filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
    if train.height == 0 or target.height == 0:
        msg = f"refit {refit:%Y-%m-%d}: {train.height} training rows, {target.height} target"
        raise ValueError(msg)
    if not train.select(pl.col("time").max()).item() < cutoff:
        msg = f"refit {refit:%Y-%m-%d}: a training half-hour is not before {cutoff}"
        raise AssertionError(msg)
    if not train.select(pl.col("init_time").max()).item() < refit:
        msg = f"refit {refit:%Y-%m-%d}: a training run is on or after the refit"
        raise AssertionError(msg)
    return train, target


def attach_f(*, rows: pl.DataFrame, refit: datetime) -> pl.DataFrame:
    """Join arm F's location and spread by farm and origin date, asserting the origin rule.

    Args:
        rows: The rows to attach the estimates to.
        refit: The refit time that the estimates serve.

    Returns:
        The rows with arm F's location and spread attached.

    Raises:
        AssertionError: If a row has no estimate, or its estimate read an update day later than
            the origin's date minus 3 days.
    """
    estimates = capacity.read_estimates(refit=refit).select(
        series="site", origin_date="origin_date", loc="mu", spread="spread", last="last_update_day"
    )
    joined = rows.with_columns(origin_date=pl.col("init_time").dt.date()).join(
        estimates, on=["series", "origin_date"], how="left", maintain_order="left"
    )
    if joined["loc"].null_count():
        msg = f"refit {refit:%Y-%m-%d}: {joined['loc'].null_count()} rows have no arm F estimate"
        raise AssertionError(msg)
    late = joined.filter(
        pl.col("last").is_not_null()
        & (pl.col("last") > pl.col("origin_date") - pl.duration(days=capacity.ORIGIN_GAP_DAYS))
    )
    if late.height:
        msg = f"refit {refit:%Y-%m-%d}: {late.height} rows read an update day too late"
        raise AssertionError(msg)
    return joined


def tensors(
    *, rows: pl.DataFrame, farms: list[str], mean: np.ndarray, std: np.ndarray, arm: str
) -> dict[str, torch.Tensor]:
    """Return a whole set of rows as tensors on the device (one-hot or arm F's loc and spread)."""
    device = network.DEVICE
    x = rows.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    out = {
        "x": torch.tensor((x - mean) / std, dtype=torch.float32, device=device),
        "mu": torch.tensor(rows["pl_mean"].to_numpy(), dtype=torch.float32, device=device),
    }
    if "scaled" in rows.columns:
        out["actual"] = torch.tensor(rows["scaled"].to_numpy(), dtype=torch.float32, device=device)
    if arm == "F":
        out["loc"] = torch.tensor(rows["loc"].to_numpy(), dtype=torch.float32, device=device)
        out["spread"] = torch.tensor(rows["spread"].to_numpy(), dtype=torch.float32, device=device)
    else:
        index = rows["series"].replace_strict({f: i for i, f in enumerate(farms)}).to_numpy()
        onehot = paths.one_hot(index=index, n=len(farms))
        out["onehot"] = torch.tensor(onehot, dtype=torch.float32, device=device)
    return out


def take(*, batch: dict[str, torch.Tensor], index: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return the rows `index` of every tensor of a batch."""
    return {k: v[index] for k, v in batch.items()}


def mean_nll(
    *,
    model: network.MixtureHead,
    data: dict[str, torch.Tensor],
    index: torch.Tensor,
    parameters: quadrature.CapacityParameters | None,
) -> float:
    """Return the mean negative log likelihood of rows `index`, in chunks."""
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(index), STOP_CHUNK):
            part = take(batch=data, index=index[start : start + STOP_CHUNK])
            total += float(
                quadrature.capacity_nll(model=model, batch=part, parameters=parameters).sum()
            )
    return total / max(len(index), 1)


def fit_capacity_network(  # noqa: PLR0915 - one training loop, copied from 742
    *,
    arm: str,
    data: dict[str, torch.Tensor],
    is_fit: np.ndarray,
    is_stop: np.ndarray,
    n_inputs: int,
    location: np.ndarray,
    spread: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[
    network.MixtureHead,
    quadrature.CapacityParameters | None,
    dict[str, torch.Tensor],
    dict[str, object],
]:
    """Train as experiment 742's `fit_network_with_history` does, with the capacity parameters.

    Args:
        arm: The arm's name.
        data: The tensors that the network reads, by name.
        is_fit: Whether each row is in the fitting half.
        is_stop: Whether each row is in the early-stopping half.
        n_inputs: The number of input features.
        location: The starting location parameter, one per farm.
        spread: The spread, one per row.
        epochs: The maximum number of epochs.
        seed: The random seed.

    Returns:
        The network and parameters at the best epoch, the network state, and the history.
    """
    device = network.DEVICE
    torch.manual_seed(seed)
    model = network.MixtureHead(n_inputs).to(device)
    parameters = (
        None
        if arm == "F"
        else quadrature.CapacityParameters(
            arm=arm, location=location, spread=spread, bound=paths.LOCATION_BOUND
        ).to(device)
    )
    groups: list[dict[str, object]] = [
        {"params": list(model.parameters()), "weight_decay": network.WEIGHT_DECAY}
    ]
    if parameters is not None and list(parameters.parameters()):
        groups.append({"params": list(parameters.parameters()), "weight_decay": 0.0})
    optimiser = torch.optim.AdamW(groups, lr=network.LEARNING_RATE)
    fit_i = torch.tensor(np.flatnonzero(is_fit), device=device)
    stop_i = torch.tensor(np.flatnonzero(is_stop), device=device)
    n_train = len(fit_i)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch = float("inf"), None, 0
    best_values: dict[str, list[float]] = {}
    train_losses: list[float] = []
    stop_losses: list[float] = []
    per_epoch: list[dict[str, list[float]]] = []
    for epoch in range(epochs):
        model.train()
        order = fit_i[torch.randperm(len(fit_i), generator=generator).to(device)]
        total = torch.zeros((), device=device)
        batches = 0
        for start in range(0, len(order), network.BATCH):
            batch = take(batch=data, index=order[start : start + network.BATCH])
            loss = quadrature.capacity_nll(model=model, batch=batch, parameters=parameters).mean()
            if parameters is not None and parameters.learns_location:
                lam = parameters.location()
                if lam is not None:
                    loss = loss + (lam**2).sum() / (2 * paths.LOCATION_PRIOR_SD**2) / n_train
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.detach()
            batches += 1
        model.eval()
        score = mean_nll(model=model, data=data, index=stop_i, parameters=parameters)
        train_losses.append(float(total) / batches)
        stop_losses.append(score)
        values = parameters.values() if parameters is not None else {}
        per_epoch.append(values)
        if score < best:
            best, best_epoch, best_values = score, epoch + 1, values
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if parameters is not None:
                best_state |= {
                    f"capacity.{k}": v.detach().clone() for k, v in parameters.state_dict().items()
                }
    if best_state is None:
        msg = "no epoch gave a finite stopping-window loss"
        raise RuntimeError(msg)
    model.load_state_dict({k: v for k, v in best_state.items() if not k.startswith("capacity.")})
    if parameters is not None:
        parameters.load_state_dict(
            {
                k.removeprefix("capacity."): v
                for k, v in best_state.items()
                if k.startswith("capacity.")
            }
        )
    model.eval()
    last = per_epoch[-1] if per_epoch else {}
    gaps = [
        abs(a - b)
        for key in best_values
        for a, b in zip(best_values[key], last.get(key, best_values[key]), strict=True)
    ]
    at_bound = [
        abs(v) >= paths.LOCATION_BOUND - paths.LOCATION_BOUND_FLAG
        for v in best_values.get("location", [])
    ]
    history: dict[str, object] = {
        "train": train_losses,
        "stop": stop_losses,
        "best_epoch": best_epoch,
        "parameters_per_epoch": per_epoch,
        "parameters": best_values,
        "not_converged": bool(gaps) and max(gaps) > paths.NOT_CONVERGED,
        "largest_stored_to_last_gap": max(gaps, default=0.0),
        "at_bound": at_bound,
    }
    return model, parameters, best_state, history


def mixture_arrays(
    *, model: network.MixtureHead, data: dict[str, torch.Tensor]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the weights, means, spreads, and centres of every row as float64 on the CPU."""
    pieces: list[tuple[np.ndarray, ...]] = []
    with torch.no_grad():
        for start in range(0, len(data["x"]), STOP_CHUNK):
            log_w, mean, std = model.parameters_of(data["x"][start : start + STOP_CHUNK])
            pieces.append(
                tuple(t.cpu().numpy().astype(np.float64) for t in (log_w.exp(), mean, std))
            )
    weights, means, stds = (np.concatenate([p[i] for p in pieces]) for i in range(3))
    return weights, means, stds, data["mu"].cpu().numpy().astype(np.float64)


def z_quantiles(
    *, model: network.MixtureHead, data: dict[str, torch.Tensor], ceiling: float
) -> np.ndarray:
    """Return the mixture's quantiles of Z per row, clamped to [0, ceiling]."""
    out = []
    for start in range(0, len(data["x"]), STOP_CHUNK):
        sl = slice(start, start + STOP_CHUNK)
        out.append(
            network.mixture_quantiles(
                model=model, batch={"x": data["x"][sl], "mu": data["mu"][sl]}, ceiling=ceiling
            )
        )
    return np.concatenate(out)


def capacity_quantiles(
    *,
    arm: str,
    model: network.MixtureHead,
    parameters: quadrature.CapacityParameters | None,
    data: dict[str, torch.Tensor],
) -> dict[str, np.ndarray]:
    """Return the quantile fractions of `capacity_before` of the arm (and of PD or PE).

    The quadrature quantiles run in 64-bit `torch` on the fit's device: 0.9 s per 20,000 rows on
    the GPU, and 100 s on one CPU thread.
    """
    onehot = data["onehot"].cpu().numpy().astype(np.float64) if "onehot" in data else None
    location = parameters.location() if parameters is not None else None
    spread = parameters.spread() if parameters is not None else None
    rows = len(data["x"])
    loc = np.zeros(rows)
    if arm == "F":
        loc = data["loc"].cpu().numpy().astype(np.float64)
    elif location is not None and onehot is not None:
        loc = onehot @ location.detach().cpu().numpy().astype(np.float64)
    if arm == "E":
        scale = np.exp(loc)[:, None]
        q_unit = z_quantiles(model=model, data=data, ceiling=1.0)
        q_free = z_quantiles(model=model, data=data, ceiling=float("inf"))
        return {
            "E": np.sort(scale * q_unit, axis=1),
            "PE": np.sort(np.minimum(scale * q_free, 1.0), axis=1),
        }
    row_spread = np.full(rows, paths.FALLBACK_SPREAD)
    if arm == "F":
        row_spread = data["spread"].cpu().numpy().astype(np.float64)
    elif spread is not None and onehot is not None:
        row_spread = onehot @ spread.detach().cpu().numpy().astype(np.float64)
    weights, means, stds, mu = mixture_arrays(model=model, data=data)
    device = data["x"].device
    out = {}
    for name, cap_atom in ((arm, True), ("PD", False)):
        if name == "PD" and arm != "D":
            continue
        out[name] = quadrature.scaled_quantiles(
            weights=weights,
            means=means,
            stds=stds,
            mu=mu,
            loc=loc,
            spread=row_spread,
            levels=paths.LEVELS,
            cap_atom=cap_atom,
            device=device,
            dtype=torch.float64,
        )
    return out


def mw_table(
    *,
    target: pl.DataFrame,
    fraction: np.ndarray,
    unit: dict[str, float],
    new_mw: dict[str, float],
    refit: datetime,
    seed: int,
) -> pl.DataFrame:
    """Return a fit-layout table: the quantiles are `fraction` times each farm's unit in MW."""
    if not np.isfinite(fraction).all():
        msg = "a quantile is not finite"
        raise AssertionError(msg)
    unit_mw = target["series"].replace_strict(unit, return_dtype=pl.Float64).to_numpy()
    return target.select("series", "time_series_id", "init_time", "time").with_columns(
        refit=pl.lit(refit),
        seed=pl.lit(seed),
        new_mw=target["series"].replace_strict(new_mw, return_dtype=pl.Float64),
        unit_mw=pl.Series(unit_mw),
        **{q: pl.Series(fraction[:, i] * unit_mw) for i, q in enumerate(paths.QUANTILES)},
    )


def check_cap(*, table: pl.DataFrame, name: str) -> float:
    """Assert that no quantile exceeds `unit_mw` (m_r `capacity_before` for TA, PA, and PB).

    Args:
        table: The quantile table to check.
        name: The name of the table, used in the error message.

    Returns:
        The largest quantile over its unit.

    Raises:
        AssertionError: If a quantile lies above the unit by more than a relative 1e-6.
    """
    worst = float(
        table.select(
            pl.max_horizontal([pl.col(q) / pl.col("unit_mw") for q in paths.QUANTILES]).max()
        ).item()
    )
    print(f"{name}: largest quantile over its unit {worst:.6f}", flush=True)
    if worst > 1 + 1e-6:
        msg = f"{name}: a quantile is {worst:.6f} times its unit"
        raise AssertionError(msg)
    return worst


def start_location(
    *, arm: str, outputs: Outputs, refit: datetime, seed: int, farms: list[str]
) -> np.ndarray:
    """Return arm D's or E's starting lambda: 0 at refit 1, else the refit before's stored value.

    Arms C and F learn no location, so they start (and stay) at 0 at every refit.

    Args:
        arm: The arm's name.
        outputs: The experiment's output paths.
        refit: The refit time.
        seed: The random seed.
        farms: The farms' site names.

    Returns:
        The starting lambda, one value per farm.

    Raises:
        FileNotFoundError: If the previous refit's history is missing.
    """
    zero = np.zeros(len(farms))
    if arm not in paths.LEARNED_LOCATION_ARMS or refit not in paths.REFITS:
        return zero
    index = paths.REFITS.index(refit)
    if index == 0:
        return zero
    history = outputs.table(refit=paths.REFITS[index - 1], seed=seed).with_suffix(".json")
    if not history.exists():
        msg = f"the warm start needs {history}; fit the refits in order"
        raise FileNotFoundError(msg)
    stored = json.loads(history.read_text())
    if stored["farms"] != farms:
        msg = f"{history} holds farms {stored['farms']}, not {farms}"
        raise ValueError(msg)
    return np.array(stored["parameters"]["location"])


@dataclass(frozen=True)
class FitResult:
    """One fit's quantile fractions (of the arm and of PD or PE), history, and timings."""

    fractions: dict[str, np.ndarray]
    history: dict[str, object]
    state_tmp: Path
    train_seconds: float
    predict_seconds: float


def margin_fit(
    *,
    state_path: Path,
    train: pl.DataFrame,
    target: pl.DataFrame,
    refit: datetime,
    seed: int,
    epochs: int,
    margin: float,
    arm: str,
) -> FitResult:
    """Fit R2 or TA: experiment 745's `fit_and_predict` line for line, on the target over m.

    The quantiles are fractions of m `capacity_before`, capped at 1 as 745's are.
    """
    started = time.time()
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=old.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x = train.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=train["pl_mean"].to_numpy().astype(np.float64),
        y=(train["scaled"] / margin).to_numpy(),
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    state_tmp = fitting.save_state(
        path=state_path, payload={"state": state, "mean": mean.tolist(), "std": std.tolist()}
    )
    trained = time.time()
    fraction = network.predict_quantiles(
        model=model,
        x=target.select(list(old.COLUMNS)).to_numpy().astype(np.float64),
        mu=target["pl_mean"].to_numpy().astype(np.float64),
        mean=mean,
        std=std,
    )
    return FitResult(
        fractions={arm: fraction},
        history=history,
        state_tmp=state_tmp,
        train_seconds=trained - started,
        predict_seconds=time.time() - trained,
    )


def capacity_fit(
    *,
    arm: str,
    state_path: Path,
    train: pl.DataFrame,
    target: pl.DataFrame,
    refit: datetime,
    seed: int,
    epochs: int,
    farms: list[str],
    location: np.ndarray,
    spread: np.ndarray,
) -> FitResult:
    """Fit arm C, D, E, or F, and predict its quantiles (and PD's or PE's)."""
    started = time.time()
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=old.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x = train.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    data = tensors(rows=train, farms=farms, mean=mean, std=std, arm=arm)
    model, parameters, state, history = fit_capacity_network(
        arm=arm,
        data=data,
        is_fit=is_fit,
        is_stop=is_stop,
        n_inputs=x.shape[1],
        location=location,
        spread=spread,
        epochs=epochs,
        seed=seed,
    )
    history |= {
        "farms": farms,
        "start_location": location.tolist(),
        "start_spread": spread.tolist(),
    }
    del data
    state_tmp = fitting.save_state(
        path=state_path, payload={"state": state, "mean": mean.tolist(), "std": std.tolist()}
    )
    trained = time.time()
    target_data = tensors(rows=target, farms=farms, mean=mean, std=std, arm=arm)
    fractions = capacity_quantiles(arm=arm, model=model, parameters=parameters, data=target_data)
    return FitResult(
        fractions=fractions,
        history=history,
        state_tmp=state_tmp,
        train_seconds=trained - started,
        predict_seconds=time.time() - trained,
    )


def check_margin_identity(
    *,
    refit: datetime,
    train: pl.DataFrame,
    target: pl.DataFrame,
    seed: int,
    epochs: int,
    caps: dict[str, paths.FarmCapacity],
) -> None:
    """Compare arm TA's own path at a margin of 1 with 745's `fit_and_predict`, in MW.

    Both fits are registered in the GPU ledger. The comparison reads each quantile over
    `capacity_before`; the check fails above 1e-6.
    """
    folder = paths.CHECKS_DIR / "margin_identity"
    new_mw = {s: c.new_mw for s, c in caps.items()}
    with paths.gpu_fit(arm="TA_margin_1", refit=refit, seed=seed, device=str(network.DEVICE)):
        ours = margin_fit(
            state_path=folder / f"ta_margin_1_{seed}.pt",
            train=train,
            target=target,
            refit=refit,
            seed=seed,
            epochs=epochs,
            margin=1.0,
            arm="TA",
        )
    ours.state_tmp.unlink(missing_ok=True)
    table = mw_table(
        target=target,
        fraction=np.sort(ours.fractions["TA"], axis=1),
        unit=new_mw,
        new_mw=new_mw,
        refit=refit,
        seed=seed,
    )
    with paths.gpu_fit(arm="PM30_in_process", refit=refit, seed=seed, device=str(network.DEVICE)):
        theirs, _, theirs_tmp = e745_fit.fit_and_predict(
            state_path=folder / f"pm30_{seed}.pt",
            train=train,
            target=target,
            refit=refit,
            seed=seed,
            epochs=epochs,
        )
    theirs_tmp.unlink(missing_ok=True)
    cap = table["new_mw"].to_numpy()[:, None]
    ours_mw = table.select(list(paths.QUANTILES)).to_numpy()
    gap = float(np.max(np.abs(ours_mw - theirs * cap) / cap))
    print(json.dumps({"check": "margin-identity", "max_abs_gap_of_capacity": gap}), flush=True)
    if gap > 1e-6:
        msg = f"arm TA at margin 1 differs from 745's fit_and_predict by {gap} of capacity"
        raise AssertionError(msg)


def check_two_refits() -> None:
    """Fit arms C, D, E, and F on synthetic CPU rows over refits 1 and 2, warm start included.

    The histories go to a temporary folder; the check fails on any error, on a non-finite or
    unsorted quantile, when arm D's or E's refit-2 start differs from its refit-1 value, or when
    arm C's or F's start is not 0.
    """
    rng = np.random.default_rng(seed=0)
    farms = ["A", "B"]
    n = 4000
    refits = list(paths.REFITS[:2])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for arm in paths.CAPACITY_ARMS:
            outputs = Outputs(name=arm, fit_dir=root / "fits" / arm, model_dir=root / "models")
            for refit in refits:
                series = np.array(farms)[np.arange(n) % 2]
                rows = pl.DataFrame(
                    {
                        "series": series,
                        "time": [refit - timedelta(days=200 - int(d)) for d in np.arange(n) % 198],
                        "pl_mean": rng.uniform(0.1, 0.8, n),
                        **{c: rng.normal(size=n) for c in old.COLUMNS},
                    }
                ).with_columns(
                    scaled=(pl.col("pl_mean") + pl.Series(rng.normal(0, 0.05, n))).clip(0, 1),
                    loc=pl.lit(0.02),
                    spread=pl.lit(0.01),
                )
                location = start_location(
                    arm=arm, outputs=outputs, refit=refit, seed=100, farms=farms
                )
                result = capacity_fit(
                    arm=arm,
                    state_path=outputs.state(refit=refit, seed=100),
                    train=rows,
                    target=rows.head(500),
                    refit=refit,
                    seed=100,
                    epochs=2,
                    farms=farms,
                    location=location,
                    spread=np.array([0.02, 0.03]),
                )
                for name, values in result.fractions.items():
                    if not np.isfinite(values).all() or (np.diff(values, axis=1) < -1e-9).any():
                        msg = f"two-refit check: arm {name} gave bad quantiles"
                        raise AssertionError(msg)
                if arm not in paths.LEARNED_LOCATION_ARMS and np.any(location != 0.0):
                    msg = f"two-refit check: arm {arm} did not start from location 0"
                    raise AssertionError(msg)
                if refit == refits[1] and arm in paths.LEARNED_LOCATION_ARMS:
                    before = json.loads(
                        outputs.table(refit=refits[0], seed=100).with_suffix(".json").read_text()
                    )["parameters"]["location"]
                    if not np.allclose(location, before):
                        msg = f"two-refit check: arm {arm} did not warm-start"
                        raise AssertionError(msg)
                path = outputs.table(refit=refit, seed=100).with_suffix(".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result.history, default=str))
                result.state_tmp.unlink(missing_ok=True)
                print(f"two-refit check: arm {arm} refit {refit:%Y-%m-%d} ok", flush=True)


def compare_repeat(*, arm: str, seeds: list[int]) -> None:
    """Print and store the largest difference between an arm's smoke fits and their repeats.

    The repeats are the same fits written to the `repeat` variant. Deterministic mode only warns
    on a kernel without a deterministic version, so the difference is the tolerance the report
    states for a refit of the same seed.
    """
    first, second = outputs_of(arm=arm, variant=None), outputs_of(arm=arm, variant="repeat")
    worst = {}
    for seed in seeds:
        a = pl.read_parquet(first.table(refit=paths.SMOKE_REFIT, seed=seed))
        b = pl.read_parquet(second.table(refit=paths.SMOKE_REFIT, seed=seed))
        ratio = [
            ((pl.col(q) - pl.col(f"{q}_r")).abs() / pl.col("unit_mw")) for q in paths.QUANTILES
        ]
        joined = a.join(
            b.select(
                "series", "init_time", "time", *(pl.col(q).alias(f"{q}_r") for q in paths.QUANTILES)
            ),
            on=["series", "init_time", "time"],
            how="inner",
        )
        if joined.height != a.height or a.height != b.height:
            msg = f"arm {arm} seed {seed}: the repeat's rows differ"
            raise AssertionError(msg)
        worst[str(seed)] = float(joined.select(pl.max_horizontal(ratio).max()).item())
    print(f"arm {arm}: largest repeat difference over unit_mw by seed {worst}", flush=True)
    paths.write_json(path=paths.IDENTIFIABILITY_DIR / f"repeat_{arm}.json", payload=worst)


SECOND_START: Final[float] = 0.03
SECOND_START_ALTERNATIVE: Final[float] = 0.06
SECOND_START_NEAR: Final[float] = 0.01


def second_start(*, first: float) -> float:
    """Return arm C's second starting spread: 0.03, or 0.06 when the first is within 0.01 of it."""
    if abs(first - SECOND_START) <= SECOND_START_NEAR:
        return SECOND_START_ALTERNATIVE
    return SECOND_START


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=paths.FITTED_ARMS, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--refits", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--plant", nargs="+", default=[], help="SITE=FACTOR on capacity_before")
    parser.add_argument("--second-start", action="store_true")
    parser.add_argument("--variant", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--check", choices=("margin-identity", "two-refits", "repeat"), default=None
    )
    args = parser.parse_args()
    if args.arm is None and args.check != "two-refits":
        parser.error("--arm is required")
    if args.seeds is None and args.arm is not None:
        args.seeds = list(paths.ARM_SEEDS[args.arm])
    if (args.plant or args.second_start) and args.variant is None:
        parser.error("--plant and --second-start write to a --variant only")
    if args.smoke != paths.IS_SMOKE:
        parser.error("--smoke needs E00777_DATA_DIR set to the scratch folder, and only then")
    return args


def phase_of(*, arm: str, variant: str | None, smoke: bool, check: str | None) -> str:
    """Return the phase whose review marker a fit needs."""
    if smoke or check:
        return "smoke"
    if variant is not None:
        return "identifiability"
    return {"R2": "fit_R2_TA", "TA": "fit_R2_TA", "E": "fit_F_E", "F": "fit_F_E"}.get(
        arm, "fit_D_C"
    )


def main() -> None:  # noqa: PLR0912, PLR0915 - one linear driver
    """Fit every refit and seed of the arm, skipping fits whose stamp matches."""
    args = parse_args()
    if args.check == "two-refits":
        paths.require_marker(phase="smoke")
        check_two_refits()
        return
    arm: str = args.arm
    if args.check == "repeat":
        paths.require_marker(phase="smoke")
        compare_repeat(arm=arm, seeds=args.seeds)
        return
    phase = phase_of(arm=arm, variant=args.variant, smoke=args.smoke, check=args.check)
    tolerances = () if args.smoke else (paths.FROZEN_TOLERANCES,)
    paths.require_marker(phase=phase, data_files=tolerances)
    if arm == "F" and not args.smoke and not capacity.load_active():
        print("arm F does not fit: gates.json says so", flush=True)
        return
    if arm == "D" and args.variant is None and not args.smoke:
        verdict = paths.IDENTIFIABILITY_DIR / "verdict.json"
        if not json.loads(verdict.read_text())["d_fits"]:
            print("arm D does not fit: the synthetic-farm check failed", flush=True)
            return
    refits = (
        [paths.SMOKE_REFIT]
        if args.smoke
        else sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
        if args.refits
        else list(paths.REFITS)
    )
    margins = paths.margins_of(refits=refits)
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    farms = sorted(sites["site"].to_list())
    plants = {p.split("=")[0]: float(p.split("=")[1]) for p in args.plant}
    frame = load_frame(sites=farms, smoke=args.smoke)
    outputs = outputs_of(arm=arm, variant=args.variant)
    inputs = e745_paths.solar_inputs_dir(inputs=e745_paths.SOLAR_ARMS[PM_ARM].inputs)
    read = [inputs / f"{n}.parquet" for n in farms]
    if not args.smoke:
        read.append(paths.DATA_DIR / paths.FROZEN_TOLERANCES)
    if arm == "F":
        read += [capacity.GATES_PATH, *(capacity.rows_path(refit=r) for r in refits)]
    options = (
        f"arm={arm} sites={farms} plants={plants} second_start={args.second_start} "
        f"smoke={args.smoke} epochs={args.epochs} variant={args.variant} "
        f"inputs={paths.inputs_digest(files=read)}"
    )
    stamp = e745_paths.code_stamp(scripts=SCRIPTS, options=options)
    print(f"arm {arm}: {frame.height:,} rows on {network.DEVICE}; stamp {stamp[:12]}", flush=True)
    for refit in refits:
        caps = paths.capacity_table(refit=refit, sites=sites)
        train, target = split_rows(
            frame=frame, refit=refit, caps=caps, plants=plants, smoke=args.smoke
        )
        if args.check == "margin-identity":
            check_margin_identity(
                refit=refit,
                train=train,
                target=target,
                seed=args.seeds[0],
                epochs=args.epochs,
                caps=caps,
            )
            return
        if arm == "F":
            train = attach_f(rows=train, refit=refit)
            target = attach_f(rows=target, refit=refit)
        margin = margins[refit] if arm == "TA" else 1.0
        new_mw = {s: c.new_mw for s, c in caps.items()}
        unit = {s: c.new_mw * margin for s, c in caps.items()}
        spreads = paths.starting_spreads(refit=refit)
        start_spread = np.array(
            [
                second_start(first=spreads[caps[f].time_series_id])
                if args.second_start
                else spreads[caps[f].time_series_id]
                for f in farms
            ]
        )
        for seed in args.seeds:
            path = outputs.table(refit=refit, seed=seed)
            if not e745_paths.claim(path=path, stamp=stamp):
                continue
            paths.check_gpu_stop_line()
            with paths.gpu_fit(
                arm=outputs.name, refit=refit, seed=seed, device=str(network.DEVICE)
            ) as record:
                record.train_rows, record.target_rows, record.epochs = (
                    train.height,
                    target.height,
                    args.epochs,
                )
                state_path = outputs.state(refit=refit, seed=seed)
                if arm in paths.MARGIN_ARMS:
                    result = margin_fit(
                        state_path=state_path,
                        train=train,
                        target=target,
                        refit=refit,
                        seed=seed,
                        epochs=args.epochs,
                        margin=margin,
                        arm=arm,
                    )
                else:
                    result = capacity_fit(
                        arm=arm,
                        state_path=state_path,
                        train=train,
                        target=target,
                        refit=refit,
                        seed=seed,
                        epochs=args.epochs,
                        farms=farms,
                        location=start_location(
                            arm=arm, outputs=outputs, refit=refit, seed=seed, farms=farms
                        ),
                        spread=start_spread,
                    )
                record.train_seconds = result.train_seconds
                record.predict_seconds = result.predict_seconds
                tables = {
                    name: mw_table(
                        target=target,
                        fraction=np.sort(values, axis=1),
                        unit=unit,
                        new_mw=new_mw,
                        refit=refit,
                        seed=seed,
                    )
                    for name, values in result.fractions.items()
                }
                table = tables.pop(arm)
                if arm in paths.MARGIN_ARMS:
                    check_cap(table=table, name=f"{arm} {refit:%Y-%m-%d} seed {seed}")
                history = result.history | {
                    "train_seconds": result.train_seconds,
                    "predict_seconds": result.predict_seconds,
                    "train_rows": train.height,
                    "target_rows": target.height,
                    "margin": margin,
                    "plants": plants,
                    "gpu_peak_gb": fitting.check_gpu_memory(),
                    "stamp": stamp,
                }
                for name, extra in tables.items():
                    extra_path = outputs.table(refit=refit, seed=seed, arm=name)
                    paths.write_parquet(path=extra_path, frame=extra)
                    e745_paths.write_stamp(path=extra_path, stamp=stamp)
                fitting.write_fit(
                    path=path,
                    table=table,
                    history=history,
                    stamp=stamp,
                    state_tmp=result.state_tmp,
                    state_path=state_path,
                )
                print(
                    f"arm {arm} refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows, "
                    f"train {result.train_seconds:.0f} s, predict {result.predict_seconds:.1f} s, "
                    f"best epoch {history['best_epoch']}, parameters {history.get('parameters')}",
                    flush=True,
                )


if __name__ == "__main__":
    paths.guarded_main(main)
