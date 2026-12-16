# ruff: noqa: E402
r"""Fit arm A or arm B of experiment 813 and read each fit out under five weather masks.

Arm A and arm B are experiment 795's arm A2 (the mixture network of experiment 666 trained on the
11 analysis-weather columns) with a masked copy of every training row added. See the plan page for
the patterns. Each fit forecasts the runs of its refit's own month from the 11 ensemble columns
under five configurations (`e00813_common.CONFIGS`): full weather, the whole run missing, and 25,
10, and 2 members surviving. Every cut-off, short-run, and cells configuration is a row subset of
the whole-run forecast.

Modes (exactly one):

- (default) fits `--arms` for every (refit, seed) job and writes
  `fits/arm=<arm>/refit=<date>_seed=<seed>.parquet`, a `.json` history, and the network state.
- `--control` (CPU only) reads experiment 795's saved A2 networks (seeds 310 to 314) on the same
  rows, full weather and the previous day's run, into `fits/arm=C0/`.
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
from typing import Final

if "--control" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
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
    """Return the (rows, 8) weather and (rows, 3) sun columns of one source (`ens` or `analysis`)."""
    columns = sf791.columns_of(source=source)
    values = frame.select(columns).to_numpy().astype(np.float64)
    return values[:, :8], values[:, 8:]


def farm_codes(*, frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    """Return the index of each row's farm in `names`."""
    return frame["series"].replace_strict({n: i for i, n in enumerate(names)}).to_numpy()


def climatology_rows(
    *, train: pl.DataFrame, frame: pl.DataFrame, names: list[str], refit: datetime
) -> tuple[np.ndarray, np.ndarray]:
    """Return arm B's climatological mean and spread at each row of `frame`.

    The climatology is built from the analysis weather of the unique (farm, time) rows of `train`,
    all before the refit's cut-off.

    Args:
        train: The training rows (analysis weather in the `an_` columns).
        frame: The rows to look up.
        names: The farm identifiers in index order.
        refit: The refit date.

    Returns:
        The (rows, 8) mean and standard deviation.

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
    series_names = {n: s for n, s in zip(names, names, strict=True)}
    unique = train.unique(subset=["series", "time"], maintain_order=True)
    for i, name in enumerate(names):
        rows_i = unique.filter(pl.col("series") == series_names[name])
        if rows_i.height == 0:
            continue
        weather, _ = weather_sun(frame=rows_i, source="analysis")
        clim = masks.build_climatology(time=rows_i["time"].to_numpy(), weather=weather)
        sel = code == i
        doy, hh = masks.cell_index(time=frame["time"].to_numpy()[sel])
        mean[sel] = clim.mean[doy, hh]
        sd[sel] = clim.sd[doy, hh]
    return mean, sd


def training_matrices(
    *, train: pl.DataFrame, names: list[str], arm: str, seed: int, refit: datetime
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the original and masked training rows stacked: x, mu, y, is_fit, is_stop, mean, std.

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
    is_stop = (
        train["time"] >= (refit - timedelta(days=p795.REFIT_GAP_DAYS + p795.VALIDATION_DAYS))
    ).to_numpy()
    is_fit = ~is_stop
    fill_mean = weather[is_fit].mean(axis=0)
    clim_mean = clim_sd = None
    if arm == "B":
        clim_mean, clim_sd = climatology_rows(train=train, frame=train, names=names, refit=refit)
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
    sd = masks.sd_matrix(columns={c: train[c].to_numpy() for c in paths.SD_EXTRA})
    noisy = mask.members < paths.N_MEMBERS
    weather_masked = weather.copy()
    z = masks.hash_normal(keys=np.arange(n), salt=seed)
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
    )


def target_configs(
    *, target: pl.DataFrame, names: list[str], arm: str, fill_mean: np.ndarray,
    clim: tuple[np.ndarray, np.ndarray] | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the inputs and centre of every configuration on the target rows."""
    n = target.height
    weather, sun = weather_sun(frame=target, source="ens")
    sd = masks.sd_matrix(columns={c: target[c].to_numpy() for c in paths.SD_EXTRA})
    clim_mean, clim_sd = clim if clim is not None else (None, None)
    out = {}
    for config in paths.CONFIGS:
        if config == "full":
            mask, w = masks.no_mask(n=n), weather
        elif config == "whole":
            mask, w = masks.whole_mask(n=n), weather
        else:
            k = int(config.removeprefix("members"))
            mask = masks.members_mask(n=n, k=k)
            z = masks.hash_normal(keys=np.arange(n), salt=1000 + k)
            w = masks.with_member_noise(
                weather=weather, sd=sd, members=mask.members, z=z
            )
        out[config] = masks.design(
            weather=w, sun=sun, mask=mask, arm=arm, fill_mean=fill_mean,
            clim_mean=clim_mean, clim_sd=clim_sd,
        )
    return out


def level_table(*, target: pl.DataFrame, cap: dict[str, dict[str, float]], configs: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return the keys, lead, scored truth, capacity scale, and 13 levels of each configuration."""
    new_mw = target["series"].replace_strict({f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64)
    ratio = target["series"].replace_strict({f: v["ratio"] for f, v in cap.items()}, return_dtype=pl.Float64)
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
    *, model: network.MixtureHead, inputs: dict[str, tuple[np.ndarray, np.ndarray]],
    mean: np.ndarray, std: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return each configuration's sorted 13-level quantiles (fractions of `new_mw`, capped)."""
    model.eval()
    return {
        config: readout.fractions_at_levels(
            model=model, x=x, mu=mu, mean=mean, std=std, levels=DELIVERY_QUANTILES,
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


def fit_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the table of one fit."""
    return paths.FIT_DIR / f"arm={arm}" / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def run_fit(
    *, arm: str, refit: datetime, seed: int, train: pl.DataFrame, target: pl.DataFrame,
    cap: dict[str, dict[str, float]], names: list[str], epochs: int,
) -> None:
    """Fit one arm at one refit and seed, read it out, and write the table, history, and state."""
    path = fit_path(arm=arm, refit=refit, seed=seed)
    if path.exists():
        return
    start = time.time()
    x, mu, y, is_fit, is_stop, mean, std = training_matrices(
        train=train, names=names, arm=arm, seed=seed, refit=refit
    )
    model, state, history = e742.fit_network_with_history(
        x=x, mu=mu, y=y, is_fit=is_fit, is_stop=is_stop, mean=mean, std=std, epochs=epochs, seed=seed
    )
    fit_end = time.time()
    peak = fitting.check_gpu_memory()
    weather, _ = weather_sun(frame=train, source="analysis")
    fill_mean = weather[~(train["time"] >= (refit - timedelta(days=p795.REFIT_GAP_DAYS + p795.VALIDATION_DAYS))).to_numpy()].mean(axis=0)
    clim = None
    if arm == "B":
        clim = climatology_rows(train=train, frame=target, names=names, refit=refit)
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
        "arm": arm, "refit": f"{refit:%Y-%m-%d}", "seed": seed, "train_rows": train.height,
        "target_rows": target.height, "fit_seconds": fit_end - start, "gpu_peak_gb": peak,
        "n_inputs": int(x.shape[1]),
    }
    path.with_suffix(".json").write_text(json.dumps(history, default=float))
    paths.log_time(job=f"fit {arm} {refit:%Y-%m-%d} seed {seed}", device="GPU", start=start, end=time.time())
    print(f"arm {arm} refit {refit:%Y-%m-%d} seed {seed}: best epoch {history['best_epoch']}, {time.time() - start:.0f} s", flush=True)


def load_control(*, refit: datetime, seed: int) -> tuple[network.MixtureHead, np.ndarray, np.ndarray]:
    """Return one of experiment 795's saved A2 networks on the CPU with its standardisation."""
    payload = torch.load(
        p795.REAL_DIR / "models" / f"solar_PLP_A2_{refit:%Y-%m-%d}_seed{seed}.pt", map_location="cpu"
    )
    mean = np.asarray(payload["mean"], dtype=np.float64)
    std = np.asarray(payload["std"], dtype=np.float64)
    model = network.MixtureHead(len(mean))
    model.load_state_dict(payload["state"])
    model.eval()
    return model, mean, std


def stale_inputs(*, frame: pl.DataFrame, target: pl.DataFrame) -> tuple[np.ndarray, pl.Series]:
    """Return the 11 inputs of the previous day's run at each target row's valid time, and a flag.

    The previous run (24 hours earlier) has no row at a valid time past its own last lead; those
    rows have `valid` false and their inputs are the row's own (unused).
    """
    previous = frame.select(
        "series", (pl.col("init_time") + timedelta(days=1)).alias("init_time"), "time", *ENS_COLUMNS
    ).rename({c: f"prev_{c}" for c in ENS_COLUMNS})
    joined = target.select("series", "init_time", "time", *ENS_COLUMNS).join(
        previous, on=["series", "init_time", "time"], how="left", maintain_order="left"
    )
    valid = joined[f"prev_{ENS_COLUMNS[0]}"].is_not_null()
    values = joined.select(
        [pl.coalesce(f"prev_{c}", c).alias(c) for c in ENS_COLUMNS]
    ).to_numpy().astype(np.float64)
    return values, valid


def run_control(*, refit: datetime, frame: pl.DataFrame, target: pl.DataFrame, cap: dict[str, dict[str, float]]) -> None:
    """Read experiment 795's saved A2 networks (control C0) on the target rows: full and stale."""
    for seed in paths.CONTROL_SEEDS:
        path = fit_path(arm="C0", refit=refit, seed=seed)
        if path.exists():
            continue
        start = time.time()
        model, mean, std = load_control(refit=refit, seed=seed)
        x = target.select(list(ENS_COLUMNS)).to_numpy().astype(np.float64)
        x_stale, valid = stale_inputs(frame=frame, target=target)
        inputs = {"full": (x, x[:, masks.PL_INDEX].copy()), "stale": (x_stale, x_stale[:, masks.PL_INDEX].copy())}
        quantiles = read_out(model=model, inputs=inputs, mean=mean, std=std)
        table = level_table(target=target, cap=cap, configs=quantiles).with_columns(stale_valid=valid)
        write_atomic(table=table, path=path)
        paths.log_time(job=f"control {refit:%Y-%m-%d} seed {seed}", device="CPU", start=start, end=time.time())
        print(f"control refit {refit:%Y-%m-%d} seed {seed}: {time.time() - start:.0f} s", flush=True)


def run_gate(*, frame: pl.DataFrame, sites: pl.DataFrame, epochs: int) -> None:
    """Refit experiment 795's A2 through this loader and compare it with the stored table."""
    seed = paths.CONTROL_SEEDS[0]
    train, target, cap, _ = sf791.split_rows(frame=frame, refit=GATE_REFIT, sites=sites)
    start = time.time()
    (quantiles, centre), _, _ = sf795.train_and_forecast(
        family="A2", train=train, target=target, refit=GATE_REFIT, seed=seed, epochs=epochs
    )
    table = sf795.forecast_table(target=target, cap=cap, refit=GATE_REFIT, seed=seed, forecast=(quantiles, centre))
    stored = pl.read_parquet(
        p795.REAL_DIR / "fits" / "A2" / f"refit={GATE_REFIT:%Y-%m-%d}_seed={seed}.parquet"
    )
    keys = ["series", "init_time", "time"]
    joined = table.join(stored, on=keys, how="inner", suffix="_stored")
    gaps = np.max(
        [np.abs(joined[q] - joined[f"{q}_stored"]).to_numpy() / joined["new_mw"].to_numpy() for q in common.QUANTILES],
        axis=0,
    )
    result = {
        "rows_compared": joined.height, "rows_new": table.height, "rows_stored": stored.height,
        "max_gap_share_of_new_mw": float(gaps.max()), "limit": GATE_LIMIT,
        "passed": bool(gaps.max() <= GATE_LIMIT and joined.height == table.height == stored.height),
        "seconds": time.time() - start,
    }
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (paths.SCORE_DIR / "control_reproduction_gate.json").write_text(json.dumps(result, indent=2))
    paths.log_time(job="gate", device="GPU", start=start, end=time.time())
    print(result, flush=True)
    if not result["passed"]:
        sys.exit(paths.FAILURE_EXIT_CODE)


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=paths.ARMS, default=list(paths.ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    refits = [f"{r:%Y-%m-%d}" for r in p795.ORIGIN_MONTHS_AS_REFITS] if False else None
    parser.add_argument("--refits", nargs="+", default=refits)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--epochs", type=int, default=p795.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--init-to", type=str, default=None)
    parser.add_argument("--control", action="store_true")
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
    jobs = [(refit, arm, seed) for refit in sorted(refits) for arm in (["C0"] if args.control else args.arms) for seed in ([0] if args.control else seeds)]
    mine = jobs[args.worker :: args.workers]
    cache: dict[datetime, tuple[pl.DataFrame, pl.DataFrame, dict, datetime]] = {}
    for refit, arm, seed in mine:
        if time.time() - started >= args.budget_seconds:
            print("budget reached; stopping", flush=True)
            sys.exit(paths.BUDGET_EXIT_CODE)
        if refit not in cache:
            cache = {refit: sf791.split_rows(frame=frame, refit=refit, sites=sites)}
        train, target, cap, _ = cache[refit]
        target = target.filter(pl.col("actual").is_finite()) if False else target
        if args.control:
            run_control(refit=refit, frame=frame, target=target, cap=cap)
        else:
            run_fit(arm=arm, refit=refit, seed=seed, train=train, target=target, cap=cap, names=names, epochs=args.epochs)


if __name__ == "__main__":
    paths.guarded_main(main)
