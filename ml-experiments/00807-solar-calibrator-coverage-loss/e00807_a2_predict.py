# ruff: noqa: E402
r"""Predict A2's quantiles at the 13 delivery levels from the saved A2 networks (no refit).

Each of the 26 A2 refits (experiment 795's 16 monthly refits and experiment 806's 10 extra refits)
reloads its ten saved networks (seeds 310 to 319) and predicts, on the CPU, every daylight half-hour
of its own month of runs: every row with the sun above the horizon, which is R0 (the sun 0 to 5
degrees up, and R5, the sun at least 5 degrees up). The ten seeds are averaged quantile by
quantile and sorted, as experiment 795 does.
The quantiles are capped at `CLIP_FACTOR` times `new_mw` for each seed and again after the mean.

The known-answer check reads the same pass at experiment 795's 11 stored levels, with the stored
ceiling at `new_mw`, and compares it with the stored A2 tables: the largest gap, as a share of
`new_mw`, must be at most `A2_STORED_MAX_GAP` for every farm, and a farm may have at most
max(`A2_STORED_MIN_OFF_ROWS`, `A2_STORED_MAX_OFF_SHARE` of its rows) rows above
`A2_STORED_TOLERANCE`
(a few rows in tens of thousands differ where the mixture's CDF is flat, which is float noise
between devices; one row at 1e-3 of `new_mw` moves a farm's mean pinball loss by under 1e-7 of
capacity). Every off row's level and gap is logged. The check is written to
`a2_levels/known_answer/refit=<date>.json` (one file per refit).

The imported functions are experiment 795's and 791's: `MixtureHead` (666), `capacity_before` (666),
`design` and `mixture_mean` (791), `served` (795). The read-out of the mixture at arbitrary levels
is experiment 785's `read_out` method (40 bisection steps over a half-width of 2.0), which takes a
levels argument; it is written out here because experiment 785's module is not in this checkout, and
a unit test compares it with experiment 666's 11-level function.

    PYTHONPATH=<folders of experiments 666, 742, 745, 788, 791, 792, 795, 796, and 807> \
        CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 .venv/bin/python \
        ml-experiments/00807-*/e00807_a2_predict.py [--refits 2025-09-01] [--sites A]
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00745_common as p745
import e00791_solar_fit as sf791
import e00795_common as p795
import e00795_score as e795
import e00807_common as paths
import numpy as np
import polars as pl
import torch
from scipy.special import ndtr
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        common: ("QUANTILES", "LEVELS", "capacity_before"),
        network: ("DEVICE", "MixtureHead"),
        old: ("MAX_LEAD_HOURS",),
        sf791: ("design", "mixture_mean", "columns_of"),
        e795: ("served",),
        p795: ("COLUMNS", "ens_input_path", "month_add", "SEEDS"),
    }
)

BISECTION_STEPS: Final[int] = 40
BISECTION_HALF_WIDTH: Final[float] = 2.0
CHUNK_ROWS: Final[int] = 50_000
DAYLIGHT: Final[str] = "daylight"
UNION_INDEX: Final[dict[float, int]] = {v: i for i, v in enumerate(paths.UNION_LEVELS)}


class MissingNetworkError(RuntimeError):
    """Raised when a saved A2 network is missing; the worker stops and asks the manager."""


def assert_cpu() -> None:
    """Refuse to run on a GPU: the prediction pass is CPU only."""
    if network.DEVICE.type != "cpu":
        msg = f"the A2 prediction pass is CPU only, but the device is {network.DEVICE}"
        raise RuntimeError(msg)


def state_path(*, refit: datetime, seed: int) -> Path:
    """Return the saved network of one A2 refit and seed."""
    root = paths.EXTRA_MODEL_DIR if refit in paths.EXTRA_REFITS else paths.MODEL_DIR_795
    return root / f"solar_PLP_A2_{refit:%Y-%m-%d}_seed{seed}.pt"


def stored_fit_root(*, refit: datetime) -> Path:
    """Return the folder of the stored A2 tables of one refit."""
    return paths.EXTRA_FIT_DIR if refit in paths.EXTRA_REFITS else p795.FIT_DIR


def missing_networks(*, refits: list[datetime]) -> list[Path]:
    """Return the saved networks that do not exist, for every refit and seed."""
    return [
        state_path(refit=r, seed=s)
        for r in refits
        for s in paths.SEEDS_795
        if not state_path(refit=r, seed=s).exists()
    ]


def mixture_offsets(
    *, model: network.MixtureHead, x_std: np.ndarray, levels: tuple[float, ...]
) -> np.ndarray:
    """Return the mixture's quantile offsets from its centre at `levels`, found by bisection.

    Args:
        model: One seed's network, on the CPU.
        x_std: The standardised inputs, rows by 11, as float32.
        levels: The quantile levels.

    Returns:
        The offsets, rows by levels, in float64.
    """
    x_t = torch.from_numpy(x_std)
    with torch.no_grad():
        log_w, mean, std = model.parameters_of(x_t)
    w, mean, std = (t.numpy().astype(np.float64) for t in (log_w.exp(), mean, std))
    out = np.empty((len(w), len(levels)))
    for k, level in enumerate(levels):
        lo = np.full(len(w), -BISECTION_HALF_WIDTH)
        hi = np.full(len(w), BISECTION_HALF_WIDTH)
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            below = (w * ndtr((mid[:, None] - mean) / std)).sum(axis=1) < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, k] = 0.5 * (lo + hi)
    return out


def fractions_at_levels(
    *,
    model: network.MixtureHead,
    x: np.ndarray,
    mu: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    levels: tuple[float, ...],
    ceiling: float,
) -> np.ndarray:
    """Return one seed's sorted quantiles at `levels` as float32 fractions of `new_mw`.

    The centre is rounded to float32 and the result is stored as float32 before the sort, exactly as
    experiment 666's `predict_quantiles` does, so the 11 stored levels are reproduced.

    Args:
        model: One seed's network, on the CPU.
        x: The raw inputs, rows by 11.
        mu: The mixture's centre per row.
        mean: The per-column mean of the network's standardisation.
        std: The per-column standard deviation of the network's standardisation.
        levels: The quantile levels.
        ceiling: The upper cap in units of `new_mw`.

    Returns:
        The quantiles, rows by levels, sorted along the levels.
    """
    result = np.empty((len(x), len(levels)), dtype=np.float32)
    for start in range(0, len(x), CHUNK_ROWS):
        sl = slice(start, start + CHUNK_ROWS)
        x_std = ((x[sl] - mean) / std).astype(np.float32)
        centre = mu[sl].astype(np.float32).astype(np.float64)
        offsets = mixture_offsets(model=model, x_std=x_std, levels=levels)
        result[sl] = np.minimum(np.maximum(centre[:, None] + offsets, 0.0), ceiling)
    return np.sort(result, axis=1)


def load_network(
    *, refit: datetime, seed: int
) -> tuple[network.MixtureHead, np.ndarray, np.ndarray]:
    """Return one saved A2 network on the CPU with its standardisation."""
    payload = torch.load(state_path(refit=refit, seed=seed), map_location="cpu")
    mean = np.asarray(payload["mean"], dtype=np.float64)
    std = np.asarray(payload["std"], dtype=np.float64)
    model = network.MixtureHead(len(mean))
    model.load_state_dict(payload["state"])
    model.eval()
    return model, mean, std


def month_rows(*, site: str, refit: datetime) -> pl.DataFrame:
    """Return one farm's daylight rows (lead below 348 h) of the runs of one refit month."""
    end = datetime.combine(
        p795.month_add(start=refit.date(), months=1), datetime.min.time(), tzinfo=UTC
    )
    keep = (
        pl.col(DAYLIGHT)
        & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
        & (pl.col("init_time") >= refit)
        & (pl.col("init_time") < end)
    )
    frame = (
        pl.read_parquet(p795.ens_input_path(site=site))
        .filter(keep)
        .select("series", "time_series_id", "init_time", "time", *p795.COLUMNS)
    )
    missing = frame.select(pl.col(sf791.columns_of(source="ens")).null_count()).row(0)
    if any(missing):
        msg = f"{site} {refit:%Y-%m}: daylight rows with missing ENS inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("init_time", "time")


def predict_refit(*, refit: datetime, sites: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return A2's 13-level table and its 11-level stored-level table for one refit's month.

    Args:
        refit: The first day of the refit month.
        sites: The metadata table of the farms (`pv_sites()`, restricted to the farms to predict).

    Returns:
        The 13-level table (keys, `new_mw`, `mean_mw`, 13 quantiles in MW, capped at
        `CLIP_FACTOR` times `new_mw`) and the 11-level table (the same columns at the stored
        levels, capped at `new_mw`).
    """
    wide: list[pl.DataFrame] = []
    narrow: list[pl.DataFrame] = []
    for row in sites.iter_rows(named=True):
        frame = month_rows(site=row["site"], refit=refit)
        if frame.height == 0:
            continue
        new_mw = common.capacity_before(
            time_series_id=row["time_series_id"],
            refit=refit,
            old_mw=row["effective_capacity_mw"],
        )["new_mw"]
        x, mu = sf791.design(frame=frame, source="ens")
        sets = {
            "wide": (paths.LEVELS, paths.CLIP_FACTOR),
            "narrow": (paths.STORED_LEVELS, 1.0),
        }
        per_seed: dict[str, list[np.ndarray]] = {k: [] for k in sets}
        centres: list[np.ndarray] = []
        for seed in paths.SEEDS_795:
            model, mean, std = load_network(refit=refit, seed=seed)
            for key, (levels, ceiling) in sets.items():
                fractions = fractions_at_levels(
                    model=model, x=x, mu=mu, mean=mean, std=std, levels=levels, ceiling=ceiling
                )
                per_seed[key].append(fractions.astype(np.float64) * new_mw)
            centres.append(sf791.mixture_mean(model=model, x=x, mu=mu, mean=mean, std=std) * new_mw)
        mean_mw = np.mean(centres, axis=0)
        for key, (_levels, ceiling) in sets.items():
            average = np.minimum(np.mean(per_seed[key], axis=0), ceiling * new_mw)
            names = paths.QUANTILES if key == "wide" else paths.STORED_QUANTILES
            table = frame.select(
                pl.col("time_series_id").cast(pl.Int8), "init_time", "time"
            ).with_columns(
                new_mw=pl.lit(new_mw),
                mean_mw=pl.Series(mean_mw),
                **{q: pl.Series(np.sort(average, axis=1)[:, i]) for i, q in enumerate(names)},
            )
            (wide if key == "wide" else narrow).append(table)
    return pl.concat(wide), pl.concat(narrow)


def known_answer(*, refit: datetime, narrow: pl.DataFrame) -> dict[str, Any]:
    """Compare the 11-level table with experiment 795's stored A2 table of the same refit."""
    stored = e795.served(
        family="A2",
        refit=refit,
        seeds=list(paths.SEEDS_795),
        root=stored_fit_root(refit=refit),
    )
    # A smoke test predicts one farm; the stored table holds every farm, so compare that farm only.
    stored = stored.filter(pl.col("time_series_id").is_in(narrow["time_series_id"].unique()))
    joined = narrow.join(stored, on=paths.KEYS, how="inner", suffix="_stored", validate="1:1")
    stored_missing = int(stored.height - joined.height)
    names = paths.STORED_QUANTILES
    gaps = np.stack(
        [
            np.abs(joined[q].to_numpy() - joined[f"{q}_stored"].to_numpy())
            / joined["new_mw"].to_numpy()
            for q in names
        ]
    )
    capacity_gap = float(np.abs(joined["new_mw"] - joined["new_mw_stored"]).max())
    verdict = judge_gaps(row_gaps=gaps.max(axis=0), farms=joined["time_series_id"].to_numpy())
    off_rows = off_row_log(gaps=gaps, farms=joined["time_series_id"].to_numpy(), names=tuple(names))
    rows_match = stored_missing == 0
    return {
        "rows": int(joined.height),
        "pass_rows": int(narrow.height),
        "stored_rows_the_pass_lacks": stored_missing,
        "rows_match": bool(rows_match),
        "max_gap_share_of_new_mw": float(gaps.max()),
        "rows_off": verdict["rows_off"],
        "off_rows": off_rows,
        "max_off_share_of_a_farm": verdict["max_off_share"],
        "max_new_mw_gap_mw": capacity_gap,
        "passed": bool(rows_match and verdict["passed"]),
    }


def off_row_log(
    *, gaps: np.ndarray, farms: np.ndarray, names: tuple[str, ...], limit: int = 100
) -> list[dict[str, Any]]:
    """Return the farm, level, and gap of the first `limit` rows above `A2_STORED_TOLERANCE`.

    Args:
        gaps: The gap of each level (rows of the array) and row (columns), as a share of `new_mw`.
        farms: The farm of each row.
        names: The level names, in the order of the rows of `gaps`.
        limit: The most rows to list.

    Returns:
        One dictionary per off row.
    """
    rows = np.flatnonzero(gaps.max(axis=0) > paths.A2_STORED_TOLERANCE)[:limit]
    return [
        {
            "farm": int(farms[r]),
            "level": names[int(gaps[:, r].argmax())],
            "gap_share": float(gaps[:, r].max()),
        }
        for r in rows
    ]


def judge_gaps(*, row_gaps: np.ndarray, farms: np.ndarray) -> dict[str, float | int | bool]:
    """Apply the known-answer rule per farm.

    Args:
        row_gaps: For each row, the largest gap over the 11 levels, as a share of `new_mw`.
        farms: The farm of each row.

    Returns:
        `passed` (every farm: largest gap at most `A2_STORED_MAX_GAP` and at most
        max(`A2_STORED_MIN_OFF_ROWS`, `A2_STORED_MAX_OFF_SHARE` of rows) rows above
        `A2_STORED_TOLERANCE`), the number of rows above
        the tolerance, and the largest share of one farm's rows above it.
    """
    passed = True
    rows_off = 0
    worst_share = 0.0
    for farm in np.unique(farms):
        gaps = row_gaps[farms == farm]
        off = int((gaps > paths.A2_STORED_TOLERANCE).sum())
        share = off / len(gaps)
        rows_off += off
        worst_share = max(worst_share, share)
        allowed = max(paths.A2_STORED_MIN_OFF_ROWS, paths.A2_STORED_MAX_OFF_SHARE * len(gaps))
        passed = passed and bool(gaps.max() <= paths.A2_STORED_MAX_GAP and off <= allowed)
    return {"passed": passed, "rows_off": rows_off, "max_off_share": worst_share}


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refits", nargs="+", default=None, help="Refit dates, YYYY-MM-DD.")
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Predict the 13 levels of every assigned refit, and check the 11 stored levels."""
    paths.assert_environment()
    assert_cpu()
    args = parse_args()
    refits = (
        sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
        if args.refits
        else list(paths.ALL_REFITS)
    )
    missing = missing_networks(refits=refits)
    if missing:
        msg = (
            f"{len(missing)} saved A2 networks are missing (first: {missing[0]}); "
            "stop and ask the manager"
        )
        raise MissingNetworkError(msg)
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    mine = refits[args.worker :: args.workers]
    for refit in mine:
        path = paths.a2_path(refit=refit)
        if paths.table_is_current(table=path, files=paths.A2_FILES) and not args.force:
            continue
        if paths.cpu_seconds_logged() >= paths.CPU_HOURS_STOP * 3600.0:
            print("the CPU stop line is reached; stopping before the next refit", flush=True)
            raise SystemExit(paths.BUDGET_EXIT_CODE)
        start = time.time()
        wide, narrow = predict_refit(refit=refit, sites=sites)
        answer = known_answer(refit=refit, narrow=narrow)
        # The record is written first (one file per refit, so parallel workers never share a file);
        # the 13-level table is written only after the known answer passes, so a rerun redoes it.
        paths.write_json_atomic(payload=answer, path=paths.a2_known_answer_path(refit=refit))
        if not answer["passed"]:
            msg = f"A2 {refit:%Y-%m}: the 11-level re-prediction differs from the stored tables"
            raise RuntimeError(msg)
        paths.write_atomic(frame=wide, path=path, files=paths.A2_FILES)
        paths.write_atomic(
            frame=narrow, path=paths.a2_stored_levels_path(refit=refit), files=paths.A2_FILES
        )
        paths.log_time(job=f"a2 predict {refit:%Y-%m}", start=start, end=time.time())
        print(f"A2 {refit:%Y-%m}: {wide.height:,} rows, known answer {answer}", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
