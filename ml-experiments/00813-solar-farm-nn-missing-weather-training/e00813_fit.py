# ruff: noqa: E402
r"""Fit arm A or arm B of experiment 813 and read each fit out under five weather masks.

Arm A and arm B are experiment 795's arm A2 (the mixture network of experiment 666 trained on the
11 analysis-weather columns) with a masked copy of every training row added. See the plan page for
the patterns. Each fit forecasts the runs of its refit's own month from the 11 ensemble columns
under five configurations (`e00813_common.CONFIGS`): full weather, the whole run missing, and 25,
10, and 2 members surviving. Every cut-off, short-run, and cells configuration is a row subset of
the whole-run forecast.

Modes (exactly one):

- (default) fits `--arms` (A, B, or C) for every (refit, seed) job and writes
  `fits/arm=<arm>/refit=<date>_seed=<seed>.parquet`, a `.json` history, and the network state.
- arm `C` (control) runs experiment 795's unedited `train_and_forecast` through this loader, with
  no masking and 11 inputs, and reads it out for full weather and for the previous day's run.
- `--gate` fits experiment 795's unedited `train_and_forecast` at one refit through this loader and
  compares its table with experiment 795's stored table (largest gap 1e-4 of `new_mw`).

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 792, 795, and this one> \
        OMP_NUM_THREADS=1 taskset -c 8-13 .venv/bin/python \
        ml-experiments/00813-*/e00813_fit.py --arms A B [--refits 2025-09-01] [--sites A]
"""

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742
import e00745_fitting as fitting
import e00791_solar_fit as sf791
import e00795_common as p795
import e00795_solar_fit as sf795
import e00813_common as paths
import e00813_masks as masks
import e00813_readout as readout
import numpy as np
import polars as pl
import torch
from contracts.common import DELIVERY_QUANTILES
from studies.pv_dataset import pv_sites

LEVEL_NAMES: Final[tuple[str, ...]] = tuple(f"q{round(q * 100):02d}" for q in DELIVERY_QUANTILES)
DAYLIGHT: Final[str] = "daylight"
SUN: Final[tuple[str, ...]] = ("elevation_deg", "azimuth_sin", "azimuth_cos")
ENS_COLUMNS: Final[tuple[str, ...]] = tuple(p795.COLUMNS)
KEYS: Final[tuple[str, ...]] = ("series", "time_series_id", "init_time", "time")
GATE_REFIT: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
GATE_LIMIT: Final[float] = 1e-4
EXPECTED_WEATHER: Final[tuple[str, ...]] = ENS_COLUMNS[:8]
assert EXPECTED_WEATHER == paths.WEATHER, "the first 8 inputs must be the 8 weather columns"
assert ENS_COLUMNS[8:] == SUN


def load_rows(*, sites: list[str], init_to: datetime | None) -> pl.DataFrame:
    """Return the farms' daylight rows with lead below 348 h: ENS inputs, ENS spreads, analysis.

    Args:
        sites: The farm identifiers to read.
        init_to: The last forecast run to read, or None for every run.

    Returns:
        One row per farm, run, and half-hour: the keys, `actual`, `lead_hours`, the 11 ENS inputs,
        the stored member standard deviations (`paths.SD_EXTRA`), and the 11 analysis inputs (null
        where the analysis table has no row).

    Raises:
        ValueError: If a row lacks an ENS input.
    """
    keep = pl.col(DAYLIGHT) & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    pieces = []
    for site in sites:
        ens = (
            pl.read_parquet(p795.ens_input_path(site=site))
            .filter(keep)
            .select(*KEYS, "lead_hours", "actual", *ENS_COLUMNS, *paths.SD_EXTRA)
        )
        analysis = pl.read_parquet(p795.ANALYSIS_DIR / f"{site}.parquet").select(
            "time", **{f"{sf791.PREFIX}{c}": pl.col(c) for c in ENS_COLUMNS}
        )
        pieces.append(ens.join(analysis, on="time", how="left", validate="m:1"))
    frame = pl.concat(pieces)
    missing = frame.select(pl.col(list(ENS_COLUMNS)).null_count()).row(0)
    if any(missing):
        msg = f"daylight rows with missing ENS inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def weather_sun(*, frame: pl.DataFrame, source: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the (rows, 8) weather and (rows, 3) sun columns of `ens` or `analysis` inputs."""
    columns = sf791.columns_of(source=source)
    values = frame.select(columns).to_numpy().astype(np.float64)
    return values[:, :8], values[:, 8:]


def farm_codes(*, frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    """Return the index of each row's farm in `names`."""
    return frame["series"].replace_strict({n: i for i, n in enumerate(names)}).to_numpy()


def climatology_rows(
    *, train: pl.DataFrame, frame: pl.DataFrame, names: list[str], refit: datetime, leave_out: bool
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return arm B's climatological mean and spread at each row of `frame`, and its smallest count.

    The climatology is built from the analysis weather of the unique (farm, time) rows of `train`,
    all before the refit's cut-off. With `leave_out`, `frame` is `train` and each row's own value is
    removed from its cell.

    Args:
        train: The training rows (analysis weather in the `an_` columns).
        frame: The rows to look up.
        names: The farm identifiers in index order.
        refit: The refit date.
        leave_out: Whether to remove each row's own analysis value from its cell.

    Returns:
        The (rows, 8) mean and standard deviation, and statistics of the cells that the rows look
        up: the smallest true number of values behind a cell, the share of rows whose cell needed a
        window wider than 31 days, and the share of rows on a fallback cell (fewer than 5 values in
        the widest window, which holds the farm's overall mean and spread).

    Raises:
        AssertionError: If a training time is not before the refit's cut-off.
    """
    cutoff_ok = masks.climatology_cutoff_ok(
        times=train["time"].to_numpy(), refit=refit, gap_days=p795.REFIT_GAP_DAYS
    )
    if not cutoff_ok:
        msg = "the climatology would use a half-hour at or after the refit's cut-off"
        raise AssertionError(msg)
    mean = np.zeros((frame.height, 8))
    sd = np.zeros((frame.height, 8))
    code = farm_codes(frame=frame, names=names)
    unique = train.unique(subset=["series", "time"], maintain_order=True)
    smallest = 10**9
    widened = 0
    on_fallback = 0
    for i, name in enumerate(names):
        rows_i = unique.filter(pl.col("series") == name)
        if rows_i.height == 0:
            msg = f"farm {name} has no training rows for the climatology"
            raise ValueError(msg)
        weather, _ = weather_sun(frame=rows_i, source="analysis")
        clim = masks.build_climatology(time=rows_i["time"].to_numpy(), weather=weather)
        sel = code == i
        doy, hh = masks.cell_index(time=frame["time"].to_numpy()[sel])
        smallest = min(smallest, int(clim.true_count[doy, hh].min()))
        on_fallback += int(clim.fallback[doy, hh].sum())
        widened += int((clim.window_days[doy, hh] > paths.CLIM_WINDOWS_DAYS[0]).sum())
        own = (
            weather_sun(frame=frame.filter(pl.Series(sel)), source="analysis")[0]
            if leave_out
            else None
        )
        mean[sel], sd[sel] = clim.lookup(doy=doy, hh=hh, own=own)
    stats = {
        "min_count": smallest,
        "share_widened": widened / max(frame.height, 1),
        "share_on_fallback": on_fallback / max(frame.height, 1),
    }
    return mean, sd, stats


def row_keys(*, frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    """Return an integer key per row from its run day, farm, and lead only (no seed, no arm)."""
    run_day = masks.day_number(init_time=frame["init_time"].to_numpy())
    farm = farm_codes(frame=frame, names=names)
    half_hours = np.rint(frame["lead_hours"].to_numpy() * 2).astype(np.int64)
    return run_day * 1_000_000 + farm.astype(np.int64) * 10_000 + half_hours


def stop_flags(*, train: pl.DataFrame, refit: datetime) -> np.ndarray:
    """Return True on the stopping-window rows (the last `VALIDATION_DAYS` before the cut-off)."""
    start = refit - timedelta(days=p795.REFIT_GAP_DAYS + p795.VALIDATION_DAYS)
    return (train["time"] >= start).to_numpy()


def fill_mean_of(*, train: pl.DataFrame, refit: datetime) -> np.ndarray:
    """Return arm A's fill: the mean of each weather column over the fitting rows' analysis."""
    weather, _ = weather_sun(frame=train, source="analysis")
    return weather[~stop_flags(train=train, refit=refit)].mean(axis=0)


def training_matrices(
    *, train: pl.DataFrame, names: list[str], arm: str, seed: int, refit: datetime
) -> tuple[Any, ...]:
    """Return the original and masked training rows stacked.

    The tuple holds x, mu, y, is_fit, is_stop, mean, std, and a dictionary with the number of null
    member standard deviations replaced by zero and arm B's climatology statistics.

    Args:
        train: The training rows from `split_rows` (with `scaled`).
        names: The farm identifiers in index order.
        arm: `A` or `B`.
        seed: The fit's seed (the mask and the member noise depend on it).
        refit: The refit date.

    Returns:
        The stacked inputs and centres (original rows first, then their masked copies), the target,
        the fit and stopping flags, and the standardisation.
    """
    n = train.height
    weather, sun = weather_sun(frame=train, source="analysis")
    if not (np.isfinite(weather).all() and np.isfinite(sun).all()):
        msg = f"arm {arm}: training rows without finite analysis inputs"
        raise ValueError(msg)
    is_stop = stop_flags(train=train, refit=refit)
    is_fit = ~is_stop
    fill_mean = fill_mean_of(train=train, refit=refit)
    clim_mean = clim_sd = None
    train_clim_stats: dict[str, float] = {}
    if arm == "B":
        clim_mean, clim_sd, train_clim_stats = climatology_rows(
            train=train, frame=train, names=names, refit=refit, leave_out=True
        )
    x_original, mu_original = masks.design(
        weather=weather,
        sun=sun,
        mask=masks.no_mask(n=n),
        arm=arm,
        fill_mean=fill_mean,
        clim_mean=clim_mean,
        clim_sd=clim_sd,
    )
    mask = masks.training_mask(
        run_day=masks.day_number(init_time=train["init_time"].to_numpy()),
        farm=farm_codes(frame=train, names=names),
        lead_hours=train["lead_hours"].to_numpy(),
        seed=seed,
    )
    sd, sd_nulls = masks.sd_matrix(columns={c: train[c].to_numpy() for c in paths.SD_EXTRA})
    noisy = mask.members < paths.N_MEMBERS
    weather_masked = weather.copy()
    z = masks.hash_normal(keys=row_keys(frame=train, names=names), salt=seed)
    weather_masked[noisy] = masks.with_member_noise(
        weather=weather[noisy], sd=sd[noisy], members=mask.members[noisy], z=z[noisy]
    )
    x_masked, mu_masked = masks.design(
        weather=weather_masked,
        sun=sun,
        mask=mask,
        arm=arm,
        fill_mean=fill_mean,
        clim_mean=clim_mean,
        clim_sd=clim_sd,
    )
    x = np.concatenate([x_original, x_masked])
    mean, std = masks.standardisation(x_original=x_original[is_fit], x_all=x, arm=arm)
    y = train["scaled"].to_numpy()
    return (
        x,
        np.concatenate([mu_original, mu_masked]),
        np.concatenate([y, y]),
        np.concatenate([is_fit, is_fit]),
        np.concatenate([is_stop, is_stop]),
        mean,
        std,
        {"sd_nulls": sd_nulls, "climatology_training": train_clim_stats},
    )


def target_configs(
    *,
    target: pl.DataFrame,
    names: list[str],
    arm: str,
    fill_mean: np.ndarray,
    clim: tuple[np.ndarray, np.ndarray] | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the inputs and centre of every configuration on the target rows."""
    n = target.height
    weather, sun = weather_sun(frame=target, source="ens")
    sd, _ = masks.sd_matrix(columns={c: target[c].to_numpy() for c in paths.SD_EXTRA})
    clim_mean, clim_sd = clim if clim is not None else (None, None)
    keys = row_keys(frame=target, names=names)
    out = {}
    for config in paths.CONFIGS:
        if config == "full":
            mask, w = masks.no_mask(n=n), weather
        elif config == "whole":
            mask, w = masks.whole_mask(n=n), weather
        else:
            k = int(config.removeprefix("members"))
            mask = masks.members_mask(n=n, k=k)
            z = masks.hash_normal(keys=keys, salt=1000 + k)
            w = masks.with_member_noise(weather=weather, sd=sd, members=mask.members, z=z)
        out[config] = masks.design(
            weather=w,
            sun=sun,
            mask=mask,
            arm=arm,
            fill_mean=fill_mean,
            clim_mean=clim_mean,
            clim_sd=clim_sd,
        )
    return out


def level_table(
    *, target: pl.DataFrame, cap: dict[str, dict[str, float]], configs: dict[str, np.ndarray]
) -> pl.DataFrame:
    """Return the keys, lead, scored truth, capacity scale, and 13 levels of each configuration."""
    new_mw = target["series"].replace_strict(
        {f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64
    )
    ratio = target["series"].replace_strict(
        {f: v["ratio"] for f, v in cap.items()}, return_dtype=pl.Float64
    )
    table = target.select(*KEYS, "lead_hours").with_columns(
        new_mw=new_mw,
        y=target["actual"].cast(pl.Float64) / ratio,
    )
    return table.with_columns(
        [
            pl.Series(f"{config}_{name}", values[:, i])
            for config, values in configs.items()
            for i, name in enumerate(LEVEL_NAMES)
        ]
    )


def read_out(
    *,
    model: network.MixtureHead,
    inputs: dict[str, tuple[np.ndarray, np.ndarray]],
    mean: np.ndarray,
    std: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return each configuration's sorted 13-level quantiles (fractions of `new_mw`, capped)."""
    model.eval()
    return {
        config: readout.fractions_at_levels(
            model=model,
            x=x,
            mu=mu,
            mean=mean,
            std=std,
            levels=DELIVERY_QUANTILES,
            ceiling=paths.QUANTILE_CAP,
        )
        for config, (x, mu) in inputs.items()
    }


def write_atomic(*, table: pl.DataFrame, path: Path) -> None:
    """Write `table` to `path` through a temporary file; refuse to overwrite."""
    if path.exists():
        msg = f"{path} exists; a fit is never overwritten"
        raise FileExistsError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.write_parquet(tmp)
    tmp.rename(path)


def device_name() -> str:
    """Return `GPU` or `CPU` for the device that the networks train on."""
    return "GPU" if network.DEVICE.type == "cuda" else "CPU"


def gpu_seconds_so_far() -> float:
    """Return the GPU seconds logged so far in `time_log.csv`."""
    if not paths.TIME_LOG_PATH.exists():
        return 0.0
    log = pl.read_csv(paths.TIME_LOG_PATH)
    return float(log.filter(pl.col("device") == "GPU")["seconds"].sum())


def check_stop_line() -> None:
    """Warn at the warn line and exit with the budget code at the stop line."""
    used = gpu_seconds_so_far() / 3600.0
    if used >= paths.GPU_HOURS_STOP:
        print(f"GPU stop line reached: {used:.2f} GPU-process-hours", flush=True)
        sys.exit(paths.BUDGET_EXIT_CODE)
    if used >= paths.GPU_HOURS_WARN:
        print(f"GPU warn line reached: {used:.2f} GPU-process-hours", flush=True)


def fit_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the table of one fit."""
    return paths.FIT_DIR / f"arm={arm}" / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def run_fit(
    *,
    arm: str,
    refit: datetime,
    seed: int,
    train: pl.DataFrame,
    target: pl.DataFrame,
    cap: dict[str, dict[str, float]],
    names: list[str],
    epochs: int,
    job_start: float,
) -> None:
    """Fit one arm at one refit and seed, read it out, and write the table, history, and state."""
    path = fit_path(arm=arm, refit=refit, seed=seed)
    if path.exists():
        return
    start = job_start
    x, mu, y, is_fit, is_stop, mean, std, extra = training_matrices(
        train=train, names=names, arm=arm, seed=seed, refit=refit
    )
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=mu,
        y=y,
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    fit_end = time.time()
    peak = fitting.check_gpu_memory()
    fill_mean = fill_mean_of(train=train, refit=refit)
    clim = None
    clim_stats: dict[str, float] = {}
    if arm == "B":
        clim_mean_t, clim_sd_t, clim_stats = climatology_rows(
            train=train, frame=target, names=names, refit=refit, leave_out=False
        )
        clim = (clim_mean_t, clim_sd_t)
    _, target_sd_nulls = masks.sd_matrix(columns={c: target[c].to_numpy() for c in paths.SD_EXTRA})
    inputs = target_configs(target=target, names=names, arm=arm, fill_mean=fill_mean, clim=clim)
    model = model.to("cpu")
    quantiles = read_out(model=model, inputs=inputs, mean=mean, std=std)
    table = level_table(target=target, cap=cap, configs=quantiles)
    write_atomic(table=table, path=path)
    paths.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": state, "mean": mean.tolist(), "std": std.tolist(), "arm": arm},
        paths.MODEL_DIR / f"arm{arm}_{refit:%Y-%m-%d}_seed{seed}.pt",
    )
    history |= {
        "arm": arm,
        "refit": f"{refit:%Y-%m-%d}",
        "seed": seed,
        "train_rows": train.height,
        "target_rows": target.height,
        "fit_seconds": fit_end - start,
        "gpu_peak_gb": peak,
        "n_inputs": int(x.shape[1]),
        "climatology_target": clim_stats,
        **extra,
        "sd_nulls_target": target_sd_nulls,
    }
    path.with_suffix(".json").write_text(json.dumps(history, default=float))
    paths.log_time(
        job=f"fit {arm} {refit:%Y-%m-%d} seed {seed}",
        device=device_name(),
        start=start,
        end=time.time(),
    )
    print(
        f"arm {arm} refit {refit:%Y-%m-%d} seed {seed}: best epoch {history['best_epoch']}, "
        f"{time.time() - start:.0f} s",
        flush=True,
    )


def stale_inputs(*, frame: pl.DataFrame, target: pl.DataFrame) -> tuple[np.ndarray, pl.Series]:
    """Return the 11 inputs of the previous day's run at each target row's valid time, and a flag.

    The previous run (24 hours earlier) has no row at a valid time past its own last lead; those
    rows have `valid` false and their inputs are the row's own (unused).
    """
    previous = frame.select(
        "series", (pl.col("init_time") + timedelta(days=1)).alias("init_time"), "time", *ENS_COLUMNS
    ).rename({c: f"prev_{c}" for c in ENS_COLUMNS})
    joined = target.select("series", "init_time", "time", *ENS_COLUMNS).join(
        previous,
        on=["series", "init_time", "time"],
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    valid = joined[f"prev_{ENS_COLUMNS[0]}"].is_not_null()
    values = (
        joined.select([pl.coalesce(f"prev_{c}", c).alias(c) for c in ENS_COLUMNS])
        .to_numpy()
        .astype(np.float64)
    )
    return values, valid


def model_of(*, payload: dict[str, Any]) -> tuple[network.MixtureHead, np.ndarray, np.ndarray]:
    """Rebuild a trained network on the CPU from a `train_and_forecast` payload."""
    mean = np.asarray(payload["mean"], dtype=np.float64)
    std = np.asarray(payload["std"], dtype=np.float64)
    model = network.MixtureHead(len(mean))
    model.load_state_dict(payload["state"])
    model.eval()
    return model, mean, std


def run_c(
    *,
    refit: datetime,
    seed: int,
    frame: pl.DataFrame,
    train: pl.DataFrame,
    target: pl.DataFrame,
    cap: dict[str, dict[str, float]],
    epochs: int,
    job_start: float,
) -> None:
    """Fit control C (experiment 795's unedited arm A2) and read it out: full and previous run."""
    path = fit_path(arm="C", refit=refit, seed=seed)
    if path.exists():
        return
    start = job_start
    _, history, payload = sf795.train_and_forecast(
        family="A2", train=train, target=target, refit=refit, seed=seed, epochs=epochs
    )
    fit_end = time.time()
    model, mean, std = model_of(payload=payload)
    x = target.select(list(ENS_COLUMNS)).to_numpy().astype(np.float64)
    x_stale, valid = stale_inputs(frame=frame, target=target)
    inputs = {
        "full": (x, x[:, masks.PL_INDEX].copy()),
        "stale": (x_stale, x_stale[:, masks.PL_INDEX].copy()),
    }
    quantiles = read_out(model=model, inputs=inputs, mean=mean, std=std)
    table = level_table(target=target, cap=cap, configs=quantiles).with_columns(stale_valid=valid)
    write_atomic(table=table, path=path)
    paths.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(payload, paths.MODEL_DIR / f"armC_{refit:%Y-%m-%d}_seed{seed}.pt")
    history |= {
        "arm": "C",
        "refit": f"{refit:%Y-%m-%d}",
        "seed": seed,
        "fit_seconds": fit_end - start,
    }
    path.with_suffix(".json").write_text(json.dumps(history, default=float))
    paths.log_time(
        job=f"fit C {refit:%Y-%m-%d} seed {seed}",
        device=device_name(),
        start=start,
        end=time.time(),
    )
    print(f"arm C refit {refit:%Y-%m-%d} seed {seed}: {time.time() - start:.0f} s", flush=True)


def run_gate(*, frame: pl.DataFrame, sites: pl.DataFrame, epochs: int) -> None:
    """Refit experiment 795's A2 through this loader and compare it with the stored table."""
    seed = paths.CONTROL_SEEDS[0]
    train, target, cap, _ = sf791.split_rows(frame=frame, refit=GATE_REFIT, sites=sites)
    start = time.time()
    (quantiles, centre), _, payload = sf795.train_and_forecast(
        family="A2", train=train, target=target, refit=GATE_REFIT, seed=seed, epochs=epochs
    )
    model, mean, std = model_of(payload=payload)
    x = target.select(list(ENS_COLUMNS)).to_numpy().astype(np.float64)
    ours = readout.fractions_at_levels(
        model=model,
        x=x,
        mu=x[:, masks.PL_INDEX].copy(),
        mean=mean,
        std=std,
        levels=common.LEVELS,
        ceiling=1.0,
    )
    readout_gap = float(np.abs(ours - np.sort(quantiles, axis=1)).max())
    table = sf795.forecast_table(
        target=target, cap=cap, refit=GATE_REFIT, seed=seed, forecast=(quantiles, centre)
    )
    stored = pl.read_parquet(
        p795.REAL_DIR / "fits" / "A2" / f"refit={GATE_REFIT:%Y-%m-%d}_seed={seed}.parquet"
    )
    keys = ["series", "init_time", "time"]
    joined = table.join(stored, on=keys, how="inner", suffix="_stored")
    gaps = np.max(
        [
            (joined[q] - joined[f"{q}_stored"]).abs().to_numpy() / joined["new_mw"].to_numpy()
            for q in common.QUANTILES
        ],
        axis=0,
    )
    result = {
        "rows_compared": joined.height,
        "rows_new": table.height,
        "rows_stored": stored.height,
        "max_gap_share_of_new_mw": float(gaps.max()),
        "limit": GATE_LIMIT,
        "readout_gap_share_of_new_mw": readout_gap,
        "passed": bool(
            gaps.max() <= GATE_LIMIT
            and readout_gap <= GATE_LIMIT
            and joined.height == table.height == stored.height
        ),
        "seconds": time.time() - start,
    }
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (paths.SCORE_DIR / "control_reproduction_gate.json").write_text(json.dumps(result, indent=2))
    paths.log_time(job="gate", device=device_name(), start=start, end=time.time())
    print(result, flush=True)
    if not result["passed"]:
        sys.exit(paths.FAILURE_EXIT_CODE)


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=paths.ARMS, default=list(paths.ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--refits", nargs="+", default=None)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--epochs", type=int, default=p795.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--init-to", type=str, default=None)
    parser.add_argument("--gate", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Fit or read out every assigned job."""
    args = parse_args()
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    init_to = datetime.fromisoformat(args.init_to).replace(tzinfo=UTC) if args.init_to else None
    frame = load_rows(sites=names, init_to=init_to)
    print(f"{frame.height:,} rows; device {network.DEVICE}", flush=True)
    if args.gate:
        run_gate(frame=frame, sites=sites, epochs=args.epochs)
        return
    refits = (
        [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
        if args.refits
        else [datetime(d.year, d.month, 1, tzinfo=UTC) for d in p795.ORIGIN_MONTHS]
    )
    if paths.SMOKE:
        refits = refits[:1]
    seeds = args.seeds if args.seeds is not None else list(paths.SEEDS)
    started = time.time()
    jobs = [(refit, arm, seed) for refit in sorted(refits) for arm in args.arms for seed in seeds]
    mine = jobs[args.worker :: args.workers]
    cache: dict[datetime, tuple[pl.DataFrame, pl.DataFrame, dict, datetime]] = {}
    for refit, arm, seed in mine:
        if fit_path(arm=arm, refit=refit, seed=seed).exists():
            continue
        check_stop_line()
        job_start = time.time()
        if job_start - started >= args.budget_seconds:
            print("budget reached; stopping", flush=True)
            sys.exit(paths.BUDGET_EXIT_CODE)
        if refit not in cache:
            cache = {refit: sf791.split_rows(frame=frame, refit=refit, sites=sites)}
        train, target, cap, _ = cache[refit]
        if paths.SMOKE:
            # A smoke run scores the stopping-window rows, which lie before the cut-off.
            target = train.filter(pl.Series(stop_flags(train=train, refit=refit)))
        if arm == "C":
            run_c(
                refit=refit,
                seed=seed,
                frame=frame,
                train=train,
                target=target,
                cap=cap,
                epochs=args.epochs,
                job_start=job_start,
            )
        else:
            run_fit(
                arm=arm,
                refit=refit,
                seed=seed,
                train=train,
                target=target,
                cap=cap,
                names=names,
                epochs=args.epochs,
                job_start=job_start,
            )


if __name__ == "__main__":
    paths.guarded_main(main)
