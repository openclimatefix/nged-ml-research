# ruff: noqa: E402
"""Predict-only runs of the stored solar networks for the control R-po and arms B and C.

No network is fitted. Each stored state file of experiments 745, 742, and 666 is loaded and run on
the stored inputs, on the CPU, through experiment 666's network code (`e00666_network`). The
per-seed tables follow the stored fit files' layout (`series`, `time_series_id`, `init_time`,
`time`, `refit`, `seed`, `new_mw`, and the 11 quantiles in MW, where `new_mw` is `capacity_before`).

- **R-po (variant `Rpo`):** `e00666_network.predict_quantiles`, the cap at 1.0 of `capacity_before`.
  Each table is compared with the stored per-seed table, and the maximum and mean absolute
  difference, in units of `capacity_before`, go to `controls.json`. The stage stops with a failure
  when the maximum exceeds 1e-4 at any row and level. For file 666 only, the stored table is first
  rescaled by its farm's capacity ratio (R-po's `new_mw` over the stored table's own `new_mw`),
  because the cleaned power record changed after the stored fits; a ratio outside [0.995, 1.005]
  fails the control, and the ratios go to `controls.json`.
- **Arm B (variant `B`):** the same mixture quantiles with the cap set to the farm's clip c_f,r
  (`e00775_parameters`) instead of 1.0. The bisection runs through
  `e00666_network.mixture_quantiles` with an infinite ceiling, and the per-row cap is applied
  afterwards, so that a cap of 1.0 reproduces R-po bit for bit.
- **Arm C (variants `C`, `Cg0.02`, `Cg0.05`, `Cg0.10`):** the capacity is `capacity_before` times S,
  where log S is normal with mean 0 and standard deviation sigma. `quadrature_quantiles` finds each
  quantile by 40 steps of bisection on the predictive CDF G(y) = E[F(y / S)], with the atom of the
  clamped mixture at the cap integrated exactly and the continuous part by the 21 nodes of
  Gauss-Hermite quadrature, then sorts the 11. At sigma = 0 the code takes R-po's path.
- **Arm A** needs no per-seed table: every quantile times m_r equals the served forecast times m_r,
  so `serve` scales the served R0 by refit (the mean and the sort commute with a positive scale).

`serve` builds each file's served forecast from the per-seed tables with experiment 745's
`served_solar` per refit (the mean of the seeds' quantiles level by level, sorted within the row,
then the night clamp; for the 666 file also experiment 668's clamp), partial grid, and writes it to
`served/<file>/<arm>.parquet`. The per-phase time log records each job's device, start, and end in
`job_log.csv`; the stage stops before the next job once the jobs have used 20 CPU-core-hours.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00668-<slug>:ml-experiments/00742-<slug>:\
ml-experiments/00745-<slug>:ml-experiments/00775-<slug> OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c 8-15 .venv/bin/python ml-experiments/00775-*/e00775_predict.py --stage rpo|arms \
        [--files PM30] [--refits 2025-11-01] [--seeds 100 101] [--sites F] [--workers 8] \
        [--origin-from 2025-09-15 --origin-to 2025-11-04]
"""

import argparse
import functools
import hashlib
import json
import multiprocessing
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_network as network
import e00666_solar_fit as old_fit
import e00745_common as e745_paths  # ty: ignore[unresolved-import]
import e00745_export as e745_export  # ty: ignore[unresolved-import]
import e00775_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr
from studies.pv_dataset import pv_sites

e745_paths.require_attributes(
    required={
        network: ("MixtureHead", "DEVICE", "predict_quantiles", "mixture_quantiles"),
        e745_export: ("served_solar", "daylight_flags", "SOLAR_KEYS"),
        old_fit: ("COLUMNS", "month_add", "REFIT_MONTHS", "MAX_LEAD_HOURS"),
    }
)
torch.set_num_threads(1)

CHUNK: Final[int] = 50_000
"""Rows per network call, as `e00666_network.predict_quantiles` slices them."""
QUADRATURE_CHUNK: Final[int] = 20_000
BISECTION_STEPS: Final[int] = 40
IDENTITY_TOLERANCE: Final[float] = 1e-4
"""The plan's tolerance of R-po against the stored tables, in units of `capacity_before`."""
RESCALED_FILES: Final[tuple[str, ...]] = ("666",)
"""Files whose stored tables were built with an older cleaned power record, so a stored table is
rescaled by its farm's capacity ratio before the comparison."""
CAPACITY_RATIO_RANGE: Final[tuple[float, float]] = (0.995, 1.005)
"""A capacity ratio outside this range fails the control, whatever the rescaling does."""
RATIO_SPREAD_TOLERANCE: Final[float] = 1e-9
"""One farm and refit has one capacity, so its rows' ratios must agree to this."""
STAGE_VARIANTS: Final[dict[str, tuple[str, ...]]] = {
    "rpo": ("Rpo",),
    "arms": ("B", "C", "Cg0.02", "Cg0.05", "Cg0.10"),
}
GRID_ONLY: Final[tuple[str, ...]] = ("Cg0.02", "Cg0.05", "Cg0.10")
"""Variants of the descriptive sigma grid: PM30 only, and only on `paths.SIGMA_GRID_SEEDS`."""
VARIANT_ARMS: Final[dict[str, str]] = {
    "Rpo": "R0",
    "B": "B",
    "C": "C",
    "Cg0.02": "C0.02",
    "Cg0.05": "C0.05",
    "Cg0.10": "C0.10",
}
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00775_common.py",
    paths.CODE_DIR / "e00775_parameters.py",
    Path(network.__file__),
)


def seeds_of_variant(*, file: str, variant: str, seeds: list[int]) -> list[int]:
    """Return the seeds on which a file runs a variant: all of them, or the sigma grid's 10."""
    if variant not in GRID_ONLY:
        return seeds
    if file not in paths.SIGMA_GRID_FILES:
        return []
    return [s for s in seeds if s in paths.SIGMA_GRID_SEEDS]


def quadrature_quantiles(
    *,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    mu: np.ndarray,
    sigma: float,
    levels: tuple[float, ...] = paths.LEVELS,
    nodes: int = paths.QUADRATURE_NODES,
) -> np.ndarray:
    """Return the sorted quantiles of arm C's predictive distribution, in fractions.

    Let M be the CDF of the network's mixture in fractions of `capacity_before`, and F the CDF of
    the mixture clamped to [0, 1], as `mixture_quantiles` clamps it: 0 below 0, M from 0 to 1, and
    1 at and above 1. F has an atom of mass M(0) at 0 and an atom of mass 1 - M(1) at 1. With the
    capacity scale S, where log S is normal with mean 0 and standard deviation sigma, the predictive
    CDF is G(y) = E[F(y / S)]. For y > 0, F(y / S) = M(min(y / S, 1)) + (1 - M(1)) 1[S <= y], so

        G(y) = (1 - M(1)) Phi(ln(y) / sigma) + sum_j w_j M(min(y / s_j, 1)),

    with s_j = exp(sqrt(2) sigma x_j) and w_j = h_j / sqrt(pi) from the nodes x_j and weights h_j
    of Gauss-Hermite quadrature. The atom at 1 is integrated exactly by the normal CDF Phi, and the
    nodes integrate only the continuous part, so the atom's mass is not spread over 21 separate
    steps. The atom at 0 needs no term: M(min(0 / s_j, 1)) = M(0) at every node. Each level is
    found by 40 steps of bisection on G over [0, max_j s_j].

    Args:
        weights: The mixture weights, shape (rows, 3).
        means: The component means of the residual from `mu`, shape (rows, 3).
        stds: The component standard deviations, shape (rows, 3).
        mu: The mixture's centre per row, shape (rows,).
        sigma: The standard deviation of log S, above 0 (`predict_spread` routes 0 to R-po).
        levels: The quantile levels.
        nodes: The number of Gauss-Hermite nodes.

    Returns:
        The quantiles, shape (rows, levels), sorted along the last axis.

    Raises:
        ValueError: If `sigma` is not above 0.
    """
    if not sigma > 0.0:
        msg = f"sigma must be above 0, got {sigma}"
        raise ValueError(msg)
    x, h = hermgauss(nodes)
    scale = np.exp(np.sqrt(2.0) * sigma * x)
    node_weight = h / np.sqrt(np.pi)
    out = np.empty((len(mu), len(levels)))
    for first in range(0, len(mu), QUADRATURE_CHUNK):
        sl = slice(first, first + QUADRATURE_CHUNK)
        w, m, s, c = weights[sl], means[sl], stds[sl], mu[sl]
        high = (w * ndtr((1.0 - c[:, None] - m) / s)).sum(axis=1)
        for k, level in enumerate(levels):
            lo = np.zeros(len(c))
            hi = np.full(len(c), float(scale.max()))
            for _ in range(BISECTION_STEPS):
                mid = 0.5 * (lo + hi)
                inside = np.minimum(mid[:, None] / scale[None, :], 1.0)
                mixture = (
                    w[:, None, :]
                    * ndtr((inside[:, :, None] - c[:, None, None] - m[:, None, :]) / s[:, None, :])
                ).sum(axis=2)
                atom = (1.0 - high) * ndtr(np.log(mid) / sigma)
                cdf = atom + (mixture * node_weight[None, :]).sum(axis=1)
                below = cdf < level
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            out[sl, k] = 0.5 * (lo + hi)
    return np.sort(out, axis=1)


def mixture_arrays(*, model: network.MixtureHead, x_t: torch.Tensor) -> tuple[np.ndarray, ...]:
    """Return the weights, component means, and standard deviations as float64, in chunks."""
    pieces = []
    for start in range(0, len(x_t), CHUNK):
        with torch.no_grad():
            log_w, mean, std = model.parameters_of(x_t[start : start + CHUNK])
        pieces.append(tuple(t.cpu().numpy().astype(np.float64) for t in (log_w.exp(), mean, std)))
    return tuple(np.concatenate([p[i] for p in pieces]) for i in range(3))


def predict_r_po(
    *, model: network.MixtureHead, x: np.ndarray, mu: np.ndarray, norm: dict
) -> np.ndarray:
    """Return R-po's sorted (rows, 11) quantiles as float32 fractions, the cap at 1.0."""
    return network.predict_quantiles(model=model, x=x, mu=mu, mean=norm["mean"], std=norm["std"])


def predict_capped(
    *, model: network.MixtureHead, x: np.ndarray, mu: np.ndarray, norm: dict, ceiling: np.ndarray
) -> np.ndarray:
    """Return arm B's sorted (rows, 11) float32 fractions with a per-row cap `ceiling`.

    The chunks and the cast match `e00666_network.predict_quantiles`, so `ceiling` of 1.0 gives
    R-po's array exactly.
    """
    x_t = torch.tensor((x - norm["mean"]) / norm["std"], dtype=torch.float32, device=network.DEVICE)
    result = np.empty((len(x), len(paths.LEVELS)), dtype=np.float32)
    for start in range(0, len(x), CHUNK):
        sl = slice(start, start + CHUNK)
        batch = {
            "x": x_t[sl],
            "mu": torch.tensor(mu[sl], dtype=torch.float32, device=network.DEVICE),
        }
        raw = network.mixture_quantiles(model=model, batch=batch, ceiling=float("inf"))
        result[sl] = np.minimum(raw, ceiling[sl, None])
    return np.sort(result, axis=1)


def predict_spread(
    *, model: network.MixtureHead, x: np.ndarray, mu: np.ndarray, norm: dict, sigma: np.ndarray
) -> np.ndarray:
    """Return arm C's sorted (rows, 11) float32 fractions with a per-row spread `sigma`.

    A row with sigma of 0 takes R-po's path, so that sigma = 0 reproduces R-po exactly.
    """
    x_t = torch.tensor((x - norm["mean"]) / norm["std"], dtype=torch.float32, device=network.DEVICE)
    w, m, s = mixture_arrays(model=model, x_t=x_t)
    result = np.empty((len(x), len(paths.LEVELS)), dtype=np.float32)
    for value in np.unique(sigma):
        rows = np.flatnonzero(sigma == value)
        if value == 0.0:
            result[rows] = predict_r_po(model=model, x=x[rows], mu=mu[rows], norm=norm)
        else:
            result[rows] = quadrature_quantiles(
                weights=w[rows],
                means=m[rows],
                stds=s[rows],
                mu=mu[rows],
                sigma=float(value),
            ).astype(np.float32)
    return np.sort(result, axis=1)


@dataclass(frozen=True)
class Job:
    """One network run: a file, a refit, a seed, and the variants to write."""

    file: str
    refit: datetime
    seed: int
    variants: tuple[str, ...]
    sites: tuple[str, ...]
    origin_from: datetime | None
    origin_to: datetime | None


def window_of(*, job: Job) -> tuple[datetime, datetime]:
    """Return the origin window [from, to) of a job: the refit's quarter unless overridden."""
    end = old_fit.month_add(start=job.refit, months=old_fit.REFIT_MONTHS)
    return job.origin_from or job.refit, job.origin_to or end


@functools.lru_cache(maxsize=1)
def target_rows(
    *, file: str, refit: datetime, sites: tuple[str, ...], first: datetime, last: datetime
) -> pl.DataFrame:
    """Return the file's daylight rows with lead below 348 h of the origins in [first, last).

    The rows are those of `e00745_solar_fit.load_rows` (the same filter, null check, and sort), but
    each farm's file is scanned with the filter pushed down and only the columns the network reads,
    so a worker never holds a farm's whole file, and the inputs' `actual` column is never read.
    """
    spec = paths.FILES[file]
    keep = (
        pl.col(spec.daylight)
        & (pl.col("lead_hours") < old_fit.MAX_LEAD_HOURS)
        & (pl.col("init_time") >= first)
        & (pl.col("init_time") < last)
    )
    columns = ["series", "time_series_id", "init_time", "time", *old_fit.COLUMNS, "pl_mean"]
    rows = pl.concat(
        [
            pl.scan_parquet(spec.inputs / f"{s}.parquet")
            .filter(keep)
            .select(list(dict.fromkeys(columns)))
            .collect()
            for s in sites
        ]
    )
    missing = rows.select(pl.col(list(old_fit.COLUMNS)).null_count()).row(0)
    if any(missing):
        msg = f"{spec.daylight} rows with missing inputs: {missing}"
        raise ValueError(msg)
    rows = rows.sort("series", "init_time", "time")
    if rows.height == 0:
        msg = f"{file} refit {refit:%Y-%m-%d}: no target rows in [{first}, {last})"
        raise ValueError(msg)
    # The weather is the 00 UTC run of the origin's own day, available 9 hours before the origin.
    run = rows["init_time"]
    origin = run.dt.offset_by("12h")
    if not (run.dt.hour() == 0).all() or not ((origin - run).dt.total_hours() >= 9).all():
        msg = "an input row's run is not the origin's day at 00 UTC, 9 or more hours before it"
        raise AssertionError(msg)
    return rows


def stamp_of(*, job: Job, variant: str) -> str:
    """Return the code-hash stamp of one per-seed table."""
    state = paths.FILES[job.file].model_path(job.refit, job.seed)
    parameters = hashlib.sha256(paths.PARAMETERS_PATH.read_bytes()).hexdigest()
    options = (
        f"{job.file} {job.refit} {job.seed} {variant} {job.sites} "
        f"{window_of(job=job)} "
        f"{state.stat().st_size} {parameters}"
    )
    return e745_paths.code_stamp(scripts=SCRIPTS, options=options)


def parameter_lookup(*, refit: datetime) -> dict[int, dict[str, float]]:
    """Return each farm's `capacity_before_mw`, clip, and sigma at one refit."""
    table = pl.read_parquet(paths.PARAMETERS_PATH).filter(pl.col("refit") == refit)
    if table.height == 0:
        msg = f"parameters.parquet has no row for refit {refit:%Y-%m-%d}"
        raise ValueError(msg)
    return {r["time_series_id"]: r for r in table.iter_rows(named=True)}


def rescale_stored(*, joined: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, float]]:
    """Rescale a stored table's quantiles by each farm's capacity ratio.

    The ratio is R-po's `new_mw` over the stored table's own `new_mw` column, which is the capacity
    the stored fit used. A stored forecast is the network's fraction times the capacity, so a
    different capacity rescales every quantile of the farm by the same factor.

    Args:
        joined: The stored rows with R-po's columns beside them (suffix `_po`).

    Returns:
        The joined rows with the stored quantiles and `new_mw` rescaled, and each farm's ratio.

    Raises:
        ValueError: If the stored table has no usable `new_mw` column, or one farm's rows disagree
            on the ratio.
    """
    if "new_mw" not in joined.columns or joined["new_mw"].null_count():
        msg = "the stored table's capacity cannot be read from its new_mw column"
        raise ValueError(msg)
    if (joined["new_mw"] <= 0).any():
        msg = "the stored table's new_mw column holds a non-positive capacity"
        raise ValueError(msg)
    joined = joined.with_columns(ratio=pl.col("new_mw_po") / pl.col("new_mw"))
    by_farm = joined.group_by("series").agg(low=pl.col("ratio").min(), high=pl.col("ratio").max())
    if ((by_farm["high"] - by_farm["low"]) > RATIO_SPREAD_TOLERANCE).any():
        msg = "one farm's rows disagree on the capacity ratio"
        raise ValueError(msg)
    ratios = dict(zip(by_farm["series"].to_list(), by_farm["high"].to_list(), strict=True))
    scaled = joined.with_columns(
        [(pl.col(c) * pl.col("ratio")).alias(c) for c in ("new_mw", *paths.QUANTILES)]
    ).drop("ratio")
    return scaled, ratios


def identity_stats(*, job: Job, table: pl.DataFrame) -> dict[str, Any]:
    """Compare R-po's table with the stored per-seed table, in units of `capacity_before`.

    Args:
        job: The file, refit, and seed whose stored table is read.
        table: R-po's table for the same job.

    Returns:
        The row count, the maximum and mean absolute differences, and the capacity gap. For a file
        in `RESCALED_FILES` the stored table is rescaled first (the gap is the raw one), and the
        result also holds each farm's capacity ratio and whether all lie in
        `CAPACITY_RATIO_RANGE`.

    Raises:
        ValueError: If the stored table holds a row that R-po's table lacks, or, over a full
            window, the two tables differ in row count.
    """
    stored_path = (
        paths.FILES[job.file].fit_dir / f"refit={job.refit:%Y-%m-%d}_seed={job.seed}.parquet"
    )
    stored = pl.read_parquet(stored_path)
    keys = ["series", "init_time", "time"]
    window_first, window_last = window_of(job=job)
    stored = stored.filter(
        (pl.col("init_time") >= window_first)
        & (pl.col("init_time") < window_last)
        & pl.col("series").is_in(list(job.sites))
    )
    if stored.height == 0:
        return {"rows": 0}
    joined = stored.join(table, on=keys, how="left", suffix="_po")
    if joined["q50_po"].null_count():
        msg = f"{stored_path.name}: stored rows missing from the predict-only table"
        raise ValueError(msg)
    if not job.origin_from and not job.origin_to and table.height != stored.height:
        msg = f"{stored_path.name}: {table.height} predict-only rows, {stored.height} stored"
        raise ValueError(msg)
    capacity_gap = float(
        (joined["new_mw"] - joined["new_mw_po"]).abs().max() / joined["new_mw"].max()  # ty: ignore[unsupported-operator]
    )
    ratios: dict[str, float] = {}
    if job.file in RESCALED_FILES:
        joined, ratios = rescale_stored(joined=joined)
    difference = np.stack(
        [
            (joined[q] - joined[f"{q}_po"]).abs().to_numpy() / joined["new_mw"].to_numpy()
            for q in paths.QUANTILES
        ],
        axis=1,
    )
    stats: dict[str, Any] = {
        "rows": int(joined.height),
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
        "capacity_gap": capacity_gap,
    }
    if ratios:
        low, high = CAPACITY_RATIO_RANGE
        refit_number = paths.REFITS.index(job.refit) + 1
        stats["ratios"] = {f"{farm}/refit{refit_number}": r for farm, r in ratios.items()}
        stats["ratio_ok"] = all(low <= r <= high for r in ratios.values())
    return stats


def run_job(job: Job) -> dict[str, object]:
    """Run every variant of one job on the CPU and write its per-seed tables."""
    started = datetime.now(tz=UTC)
    first, last = window_of(job=job)
    rows = target_rows(file=job.file, refit=job.refit, sites=job.sites, first=first, last=last)
    params = parameter_lookup(refit=job.refit)
    ids = rows["time_series_id"].to_numpy()
    per_row = {
        key: np.array([params[i][key] for i in ids], dtype=np.float64)
        for key in ("capacity_before_mw", "clip", "sigma")
    }
    stored = torch.load(
        paths.FILES[job.file].model_path(job.refit, job.seed),
        map_location=network.DEVICE,
        weights_only=True,
    )
    model = network.MixtureHead(len(old_fit.COLUMNS)).to(network.DEVICE)
    model.load_state_dict(stored["state"])
    model.eval()
    norm = {"mean": np.asarray(stored["mean"]), "std": np.asarray(stored["std"])}
    x = rows.select(list(old_fit.COLUMNS)).to_numpy().astype(np.float64)
    mu = rows["pl_mean"].to_numpy().astype(np.float64)
    new_mw = pl.Series("new_mw", per_row["capacity_before_mw"])
    result: dict[str, object] = {
        "file": job.file,
        "refit": f"{job.refit:%Y-%m-%d}",
        "seed": job.seed,
    }
    for variant in job.variants:
        path = paths.table_path(file=job.file, variant=variant, refit=job.refit, seed=job.seed)
        stamp = stamp_of(job=job, variant=variant)
        write = e745_paths.claim(path=path, stamp=stamp)
        if variant == "Rpo":
            fraction = predict_r_po(model=model, x=x, mu=mu, norm=norm)
        elif variant == "B":
            fraction = predict_capped(model=model, x=x, mu=mu, norm=norm, ceiling=per_row["clip"])
        elif variant == "C":
            fraction = predict_spread(model=model, x=x, mu=mu, norm=norm, sigma=per_row["sigma"])
        else:
            sigma = float(variant.removeprefix("Cg"))
            fraction = predict_spread(
                model=model, x=x, mu=mu, norm=norm, sigma=np.full(len(mu), sigma)
            )
        table = rows.select("series", "time_series_id", "init_time", "time").with_columns(
            refit=pl.lit(job.refit),
            seed=pl.lit(job.seed, dtype=pl.Int32),
            new_mw=new_mw,
            **{
                q: pl.Series(fraction[:, i] * new_mw.to_numpy())
                for i, q in enumerate(paths.QUANTILES)
            },
        )
        if variant == "Rpo":
            result["identity"] = identity_stats(job=job, table=table)
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            table.write_parquet(tmp, compression="zstd")
            tmp.rename(path)
            e745_paths.write_stamp(path=path, stamp=stamp)
    ended = datetime.now(tz=UTC)
    line = (
        f"{job.file},{job.refit:%Y-%m-%d},{job.seed},{'+'.join(job.variants)},CPU,"
        f"{started:%Y-%m-%dT%H:%M:%SZ},{ended:%Y-%m-%dT%H:%M:%SZ},"
        f"{(ended - started).total_seconds():.1f}\n"
    )
    log_job(line=line)
    result["seconds"] = (ended - started).total_seconds()
    return result


def log_job(*, line: str) -> None:
    """Append one job line to the job log with a single write."""
    paths.JOB_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not paths.JOB_LOG_PATH.exists():
        header = "file,refit,seed,variants,device,start_utc,end_utc,seconds\n"
        try:
            with paths.JOB_LOG_PATH.open("x") as handle:
                handle.write(header)
        except FileExistsError:
            pass
    descriptor = os.open(paths.JOB_LOG_PATH, os.O_WRONLY | os.O_APPEND)
    try:
        os.write(descriptor, line.encode())
    finally:
        os.close(descriptor)


def core_hours_used() -> float:
    """Return the CPU-core-hours the job log records so far."""
    if not paths.JOB_LOG_PATH.exists():
        return 0.0
    log = pl.read_csv(paths.JOB_LOG_PATH)
    return float(log["seconds"].sum()) / 3600.0 if log.height else 0.0


def guarded_job(job: Job) -> dict[str, object]:
    """Run a job unless the CPU-core-hour stop line is reached; mark a skipped job."""
    if core_hours_used() >= paths.CORE_HOURS_STOP:
        return {"skipped": True}
    return run_job(job)


def jobs_for(*, args: argparse.Namespace) -> list[Job]:
    """Return the stage's jobs, ordered by file and refit so that a worker reuses its inputs."""
    names = tuple(args.sites)
    jobs = []
    for file in args.files:
        spec = paths.FILES[file]
        seeds = [s for s in spec.seeds if args.seeds is None or s in args.seeds]
        for refit in args.refits:
            for seed in seeds:
                variants = tuple(
                    v
                    for v in STAGE_VARIANTS[args.stage]
                    if seed in seeds_of_variant(file=file, variant=v, seeds=[seed])
                )
                jobs.append(
                    Job(
                        file=file,
                        refit=refit,
                        seed=seed,
                        variants=variants,
                        sites=names,
                        origin_from=args.origin_from,
                        origin_to=args.origin_to,
                    )
                )
    return jobs


def projected_core_hours(*, jobs: list[Job]) -> float:
    """Return the plan's estimate: 3 s per R-po or B variant and 228 s per arm C variant per job.

    Arm C's 228 s is the smoke test's measured 21 s per 14,700 rows scaled to about 155,000 rows.
    """
    seconds = sum(
        3.0 * sum(v in ("Rpo", "B") for v in j.variants)
        + 228.0 * sum(v.startswith("C") for v in j.variants)
        for j in jobs
    )
    return seconds / 3600.0


def served_frames(
    *, file: str, variant: str, refits: list[datetime], seeds: list[int]
) -> pl.DataFrame:
    """Return the file's served forecast of one variant's per-seed tables, refit by refit."""
    spec = paths.FILES[file]
    flags = e745_export.daylight_flags(folder=spec.inputs, column=spec.daylight)
    pieces = []
    for refit in refits:
        files = [
            paths.table_path(file=file, variant=variant, refit=refit, seed=s)
            for s in seeds
            if paths.table_path(file=file, variant=variant, refit=refit, seed=s).exists()
        ]
        if len(files) != len(seeds):
            msg = f"{file} {variant} refit {refit:%Y-%m-%d}: {len(files)} of {len(seeds)} seeds"
            raise ValueError(msg)
        pieces.append(
            e745_export.served_solar(files=files, flags=flags, full_year=False, n_refits=1)
        )
    frame = pl.concat(pieces).sort("time_series_id", "nwp_init_time", "valid_time")
    if file == "666":
        import e00668_clamp_fixes as clamp  # ty: ignore[unresolved-import]

        frame = clamp.clamp_solar(frame=frame)[0]
    return frame


def margin_expr(*, margins: dict[datetime, float]) -> pl.Expr:
    """Return each origin's margin: that of the latest refit at or before it (else the first)."""
    refits = sorted(margins)
    expr = pl.lit(margins[refits[0]], dtype=pl.Float64)
    for refit in refits[1:]:
        expr = (
            pl.when(pl.col("nwp_init_time") >= pl.lit(refit, dtype=pl.Datetime("us", "UTC")))
            .then(pl.lit(margins[refit], dtype=pl.Float64))
            .otherwise(expr)
        )
    return expr


def scale_by_margin(*, frame: pl.DataFrame, margins: dict[datetime, float]) -> pl.DataFrame:
    """Return `frame` with every quantile times the margin of the refit that serves the origin."""
    factor = margin_expr(margins=margins)
    return frame.with_columns(
        (pl.col(q).cast(pl.Float64) * factor).cast(pl.Float32).alias(q) for q in paths.QUANTILES
    )


def write_served(*, frame: pl.DataFrame, file: str, arm: str, stamp: str) -> None:
    """Write one served forecast atomically with its stamp."""
    path = paths.served_dir(file=file) / f"{arm}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not e745_paths.claim(path=path, stamp=stamp):
        return
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp, compression="zstd")
    tmp.rename(path)
    e745_paths.write_stamp(path=path, stamp=stamp)


def margins_of(*, refits: list[datetime]) -> dict[datetime, float]:
    """Return arm A's pooled margin at each refit."""
    table = pl.read_parquet(paths.PARAMETERS_PATH).group_by("refit").agg(m=pl.col("m").first())
    return {r["refit"]: r["m"] for r in table.iter_rows(named=True) if r["refit"] in refits}


def serve(*, args: argparse.Namespace) -> None:
    """Write the served forecasts of the stage's variants, and arm A from R0 and the stored file."""
    refits = list(args.refits)
    margins = margins_of(refits=refits)
    for file in args.files:
        spec = paths.FILES[file]
        seeds = [s for s in spec.seeds if args.seeds is None or s in args.seeds]
        for variant in STAGE_VARIANTS[args.stage]:
            variant_seeds = seeds_of_variant(file=file, variant=variant, seeds=seeds)
            if not variant_seeds:
                continue
            arm = VARIANT_ARMS[variant]
            table_digest = hashlib.sha256(
                "".join(
                    f"{p.name}{e745_paths.stamp_path(p).read_text()}"
                    for s in variant_seeds
                    for r in refits
                    for p in [paths.table_path(file=file, variant=variant, refit=r, seed=s)]
                ).encode()
            ).hexdigest()
            stamp = e745_paths.code_stamp(
                scripts=SCRIPTS,
                options=f"{file} {arm} {table_digest} {args.sites} {args.origin_from}",
            )
            served = served_frames(file=file, variant=variant, refits=refits, seeds=variant_seeds)
            write_served(frame=served, file=file, arm=arm, stamp=stamp)
            few = [s for s in seeds if s in paths.SIGMA_GRID_SEEDS]
            if variant == "Rpo" and file in paths.SIGMA_GRID_FILES and few:
                write_served(
                    frame=served_frames(file=file, variant=variant, refits=refits, seeds=few),
                    file=file,
                    arm=paths.SIGMA_GRID_REFERENCE,
                    stamp=stamp + paths.SIGMA_GRID_REFERENCE,
                )
            if variant == "Rpo":
                for name, margin in [("A", None), *[(f"A{m:.2f}", m) for m in paths.MARGIN_GRID]]:
                    scale = margins if margin is None else dict.fromkeys(margins, margin)
                    write_served(
                        frame=scale_by_margin(frame=served, margins=scale),
                        file=file,
                        arm=name,
                        stamp=stamp + name,
                    )
    if args.stage == "rpo" and not args.sites_override:
        serve_stored(args=args, margins=margins)


def serve_stored(*, args: argparse.Namespace, margins: dict[datetime, float]) -> None:
    """Write arm A on the calibrated copy, scaling the stored file by the refit's margin."""
    path = paths.STORED_EXPORTS["666cal"]
    last = old_fit.month_add(start=max(margins), months=old_fit.REFIT_MONTHS)
    frame = pl.read_parquet(path).filter(
        (pl.col("valid_time") < paths.HEADLINE_END) & (pl.col("nwp_init_time") < last)
    )
    stamp = e745_paths.code_stamp(
        scripts=SCRIPTS, options=f"666cal {path.stat().st_size} {margins}"
    )
    write_served(
        frame=scale_by_margin(frame=frame, margins=margins), file="666cal", arm="A", stamp=stamp
    )


def controls(*, results: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate the identity statistics of R-po's tables and decide whether the control passes."""
    stats = [r["identity"] for r in results if "identity" in r and r["identity"]["rows"] > 0]  # ty: ignore[invalid-argument-type, not-subscriptable]
    if not stats:
        return {"passes": False, "reason": "no table was compared with a stored table"}
    worst = max(s["max_abs"] for s in stats)  # ty: ignore[invalid-argument-type, not-subscriptable]
    ratios: dict[str, float] = {}
    for s in stats:
        ratios.update(s.get("ratios", {}))  # ty: ignore[unresolved-attribute]
    ratios_ok = all(s.get("ratio_ok", True) for s in stats)  # ty: ignore[unresolved-attribute]
    verdict: dict[str, object] = {
        "tables": len(stats),
        "max_abs": worst,
        "mean_abs": float(np.mean([s["mean_abs"] for s in stats])),  # ty: ignore[invalid-argument-type, not-subscriptable]
        "capacity_gap": max(s["capacity_gap"] for s in stats),  # ty: ignore[invalid-argument-type, not-subscriptable]
        "tolerance": IDENTITY_TOLERANCE,
        "passes": worst <= IDENTITY_TOLERANCE and ratios_ok,
    }
    if ratios:
        verdict["rescaled_666_capacity_ratios"] = ratios
        verdict["rescaled_666_max_ratio_deviation"] = max(abs(r - 1.0) for r in ratios.values())
    return verdict


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=tuple(STAGE_VARIANTS), required=True)
    parser.add_argument("--files", nargs="+", default=list(paths.FILE_NAMES))
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--workers", type=int, default=paths.WORKERS_DEFAULT)
    parser.add_argument("--origin-from", default=None)
    parser.add_argument("--origin-to", default=None)
    args = parser.parse_args()
    parse = lambda text: None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)  # noqa: E731
    args.refits = [parse(r) for r in args.refits]
    args.origin_from, args.origin_to = parse(args.origin_from), parse(args.origin_to)
    args.sites_override = args.sites is not None
    args.sites = args.sites or pv_sites()["site"].to_list()
    return args


def main() -> None:
    """Run the stage's jobs in a pool of single-thread workers, serve, and write the controls."""
    args = parse_args()
    paths.require_marker(phase="predict_rpo" if args.stage == "rpo" else "predict_arms")
    jobs = jobs_for(args=args)
    print(
        f"JOBS STARTING: {len(jobs)} jobs of stage {args.stage}, projected "
        f"{projected_core_hours(jobs=jobs):.1f} CPU-core-hours, stop line "
        f"{paths.CORE_HOURS_STOP:.0f} (message at {paths.CORE_HOURS_WARN:.0f}), {args.workers} "
        f"single-thread workers in one memory-capped scope ({paths.CAP_PREDICT_GB} GB for all "
        f"workers), device CPU",
        flush=True,
    )
    started = time.time()
    warned = core_hours_used() >= paths.CORE_HOURS_WARN
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=40) as pool:
        results = []
        for done, result in enumerate(pool.imap_unordered(guarded_job, jobs), start=1):
            results.append(result)
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} jobs, {time.time() - started:.0f} s", flush=True)
            if not warned and core_hours_used() >= paths.CORE_HOURS_WARN:
                warned = True
                print(
                    f"MESSAGE THE MANAGER: {core_hours_used():.1f} CPU-core-hours used, past the "
                    f"{paths.CORE_HOURS_WARN:.0f}-hour message line; the stop line is "
                    f"{paths.CORE_HOURS_STOP:.0f}",
                    flush=True,
                )
    if any(r.get("skipped") for r in results):
        print(
            f"CPU-core-hour stop line reached ({core_hours_used():.1f} h); ask the manager "
            "before rerunning",
            flush=True,
        )
        raise SystemExit(paths.BUDGET_EXIT_CODE)
    if args.stage == "rpo":
        verdict = controls(results=results)
        paths.CONTROLS_PATH.write_text(json.dumps(verdict, indent=2))
        if "rescaled_666_max_ratio_deviation" in verdict:
            print(
                "file 666: stored tables rescaled by the capacity ratio (max deviation from 1: "
                f"{verdict['rescaled_666_max_ratio_deviation']:.6f})",
                flush=True,
            )
        print(f"R-po control: {verdict}", flush=True)
        if not verdict["passes"]:
            msg = f"R-po differs from the stored per-seed tables: {verdict}"
            raise RuntimeError(msg)
    serve(args=args)
    print(f"stage {args.stage} done in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
