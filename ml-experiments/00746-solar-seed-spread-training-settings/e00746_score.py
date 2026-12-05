# ruff: noqa: E402
"""Score every arm's seeds, print the report, and apply the plan's decision rule.

**Rows.** The scored rows are the daylight half-hours (experiment 666's flag, the rows the fit files
cover) of the refits 2025-11-01, 2026-02-01, and 2026-05-01 with a valid time before 2026-07-01,
observed power, and a climatology. Observed power is the cleaned power over the farm's stored
effective capacity, and every score is in points of capacity, as in experiment 742's scorer. The
headline rows are the scored rows where the sun is above the horizon at the half-hour's middle
(experiment 742's export rule, `e00742_export.night_mask`), which is the plan's definition. The
scored rows where the sun is below the horizon carry a forecast of zero; they enter only the
descriptive "all flagged rows" column, the row set experiment 743 scored.

**Forecasts.** A seed's forecast is its three refits' quantiles, sorted within the row, with the
night set to zero (as experiment 743's `seed_forecasts`). A served forecast is the mean of its
seeds' quantiles, level by level, sorted (a no-op, because a mean of sorted vectors is sorted), with
the night zero. The CRPS is the mean pinball loss over the 11 levels, and the normalised MAE is the
absolute error of q50, both in points of capacity, as `e00742_score.per_row_losses` computes them
(the script checks the two agree on one seed).

**The decision statistics** (primary arms E, CL, and K, each against arm B, seeds 0 to 39):

- R_a: the standard deviation (ddof 1) across seeds of single-seed headline CRPS, arm a over arm B.
- Q_a: the square root of the ratio of the mean over headline rows of the across-seed variance
  (ddof 1) of q50, arm a over arm B: a ratio of root-mean-square seed standard deviations. The plan
  words Q as a ratio of mean standard deviations; that mean is not a function of per-block sums, so
  it cannot be resampled with the shared seed indices, while the mean variance can (from each
  block's per-seed sums of products of q50). The ratio of mean standard deviations is printed
  beside Q, without an interval.
- D_a: the CRPS of arm a's twenty-seed served forecast (seeds 0 to 19) minus arm B's.
- d_a: arm a's mean single-seed CRPS minus arm B's.

**Intervals.** 20,000 resamples, each a draw of 14-day blocks of origins with replacement (the
same blocks for every arm) and a draw of the 40 seed indices with replacement (the same indices for
every arm). R, Q, and d are recomputed per resample from per-block, per-seed sums. D needs a served
forecast of each resampled set of seeds, so, as in experiment 745's plan, 2,000 sets of 20 seed
indices are drawn with replacement from seeds 0 to 19, each arm's served CRPS is summed per block
for each set, and each block resample is paired with one set drawn at random. Every interval is
bias-corrected and accelerated (BCa), with the acceleration from a jackknife over seeds (seeds 0 to
39 for R, Q, and d; seeds 0 to 19 of the served forecast for D), two-sided at 1 - 0.05/3. R and Q
are bootstrapped on the log scale.

**The verdict** is the first match of the plan's ordered rule (`verdict`). The report also prints,
deciding nothing: the per-arm tables (mean single-seed CRPS and its seed standard deviation, the
3-seed, four 5-seed, and 20-seed served CRPS, the normalised MAE, the tail shares and pinball losses
of the 20-seed served forecast, the skill against experiment 742's climatology), R and Q point
estimates of the descriptive arms against arm B on the same seeds, the Pitman-Morgan test of equal
variance in paired samples, the correlation of per-seed CRPS between arms, the kept-epoch
distribution, and experiment 745's edge step excess `Ef_S_edge` of q50 on each arm's 20-seed
served forecast and averaged over its single seeds 0 to 19, beside `Eo_S_edge` of observed power at
the same knots and the difference `dS = Ef - Eo`. Arms are read one at a time.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00746-* \
        <python> e00746_score.py [--resamples 20000] [--seed-draws 2000] \
        [--smoke --seeds 0 1 --refits 2025-10-01]
"""

import argparse
import json
import os
import sys
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_solar_fit as solar_fit
import e00742_export as e742_export  # ty: ignore[unresolved-import]
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00746_common as paths
import e00746_fit as fit
import e00746_steps as steps
import numpy as np
import polars as pl
from scipy import stats
from studies.power import scan_power
from studies.pv_dataset import pv_sites

LEVELS: Final[np.ndarray] = np.array(common.LEVELS, dtype=np.float32)
TAILS: Final[tuple[tuple[str, int, str], ...]] = (
    ("q01", 0, "below"),
    ("q05", 1, "below"),
    ("q95", 9, "above"),
    ("q99", 10, "above"),
)
"""The tail quantiles reported: name, column, and the side whose share is its coverage."""
SERVED_CHUNK_ROWS: Final[int] = 2048
"""Rows per pass of the resampled served forecasts, to bound their memory."""
NONFINITE_LIMIT: Final[float] = 0.001
"""The largest share of resamples whose statistic may be non-finite before `bca` raises. A smoke
test, with 2 seeds, draws the same seed twice in about half its resamples (a seed SD of zero), so
it prints the count and does not raise."""
RESAMPLE_CHUNK: Final[int] = 2000
"""Block resamples per pass of the variance of q50."""


@dataclass
class Rows:
    """The scored rows, sorted by farm, run, and valid time, with what every arm shares."""

    keys: pl.DataFrame
    y: np.ndarray
    capacity: np.ndarray
    night: np.ndarray
    headline: np.ndarray
    block: np.ndarray
    n_blocks: int
    clim_crps: np.ndarray
    grid: pl.DataFrame
    """Every half-hour of each trajectory, for the step statistic (`e00746_steps.full_grid`)."""


@dataclass
class ArmSummary:
    """Everything the report needs from one arm, small enough to keep for every arm."""

    arm: paths.ArmName
    seeds: list[int]
    crps: np.ndarray
    mae: np.ndarray
    crps_all_flagged: np.ndarray
    crps_block: np.ndarray
    mae_block: np.ndarray
    cross: np.ndarray
    mean_sd_q50: float
    served: dict[str, dict[str, float]]
    served_block: np.ndarray
    served_jack: np.ndarray
    served_draws: np.ndarray | None
    step_served: dict[str, float]
    step_single: dict[str, float]
    step_observed: dict[str, float]


@dataclass
class Draws:
    """The shared resamples: block counts, seed counts, served-seed sets, and their pairing."""

    blocks: np.ndarray
    seeds: np.ndarray
    served: np.ndarray
    pairing: np.ndarray


def climatology(*, keys: pl.DataFrame, refits: list[datetime]) -> pl.DataFrame:
    """Return the climatology's 11 quantiles (MW) at each row, as experiment 742's scorer does.

    Copied from `e00742_score.climatology` (itself from `e00666_score.climatology`): the quantiles
    of the farm's cleaned power over its stored effective capacity at the same month of the year
    and half-hour of the day, over every half-hour before the refit that forecasts the row, times
    the capacity. The one change is that the power table is scanned only before the last refit, so
    a smoke test reads no power from the backtest year; the numbers are unchanged.

    Args:
        keys: The rows, with `time_series_id`, `nwp_init_time`, and `valid_time`.
        refits: The refit instants.

    Returns:
        The rows with the 11 climatology quantiles in MW.
    """
    sites = pv_sites()
    ids = keys["time_series_id"].unique().cast(pl.Int64).to_list()
    power = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(ids) & (pl.col("time") < max(refits)))
        .select("time_series_id", "time", "power")
        .collect()
        .join(sites.select("time_series_id", "effective_capacity_mw"), on="time_series_id")
        .with_columns(
            pl.col("time_series_id").cast(pl.Int8),
            fraction=pl.col("power") / pl.col("effective_capacity_mw"),
        )
    )
    capacity = sites.select(pl.col("time_series_id").cast(pl.Int8), "effective_capacity_mw")
    pieces = []
    for refit in refits:
        end = solar_fit.month_add(start=refit, months=solar_fit.REFIT_MONTHS)
        history = (
            power.filter(pl.col("time") < refit)
            .with_columns(
                month_of_year=pl.col("time").dt.month(),
                half_hour=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30,
            )
            .group_by("time_series_id", "month_of_year", "half_hour")
            .agg(
                **{
                    q: pl.col("fraction").quantile(level)
                    for q, level in zip(common.QUANTILES, common.LEVELS, strict=True)
                }
            )
        )
        rows = keys.filter(
            (pl.col("nwp_init_time") >= refit) & (pl.col("nwp_init_time") < end)
        ).with_columns(
            month_of_year=pl.col("valid_time").dt.month(),
            half_hour=pl.col("valid_time").dt.hour() * 2 + pl.col("valid_time").dt.minute() // 30,
        )
        rows = (
            rows.join(history, on=["time_series_id", "month_of_year", "half_hour"], how="left")
            .join(capacity, on="time_series_id")
            .with_columns(pl.col(common.QUANTILES) * pl.col("effective_capacity_mw"))
        )
        pieces.append(rows.drop("month_of_year", "half_hour", "effective_capacity_mw"))
    return pl.concat(pieces)


def pinball(*, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return each row's mean pinball loss over the 11 levels (same unit as `y` and `q`)."""
    d = y[..., None] - q
    return np.maximum(LEVELS * d, (LEVELS - 1) * d).mean(axis=-1)


def fit_files(*, arm: paths.ArmName, seed: int, refits: list[datetime]) -> list[Path]:
    """Return one seed's fit file of every refit, raising if any is missing."""
    files = [paths.fit_path(arm=arm, refit=refit, seed=seed) for refit in refits]
    lacking = [str(f) for f in files if not f.exists()]
    if lacking:
        msg = f"arm {arm} seed {seed} lacks fit files: {lacking}"
        raise FileNotFoundError(msg)
    return files


def read_seed(*, arm: paths.ArmName, seed: int, refits: list[datetime]) -> pl.DataFrame:
    """Return one seed's three refits' rows with a valid time before the headline end."""
    return (
        pl.concat([pl.read_parquet(f) for f in fit_files(arm=arm, seed=seed, refits=refits)])
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            nwp_init_time="init_time",
            **{q: pl.col(q) for q in common.QUANTILES},
        )
        .filter(pl.col("valid_time") < e742.HEADLINE_END)
    )


def build_rows(*, refits: list[datetime], seed: int) -> Rows:
    """Return the scored rows, from arm B's fit files of one seed (every arm covers the same rows).

    Args:
        refits: The refit instants.
        seed: The seed whose files give the rows.

    Returns:
        The rows and what every arm shares.
    """
    keys = (
        read_seed(arm=paths.BENCHMARK_ARM, seed=seed, refits=refits)
        .select(e742.KEYS)
        .unique()
        .sort("time_series_id", "nwp_init_time", "valid_time")
    )
    sites = pv_sites()
    earliest, latest = keys.select(
        earliest=pl.col("valid_time").min(),
        latest=pl.col("valid_time").max(),
    ).row(0)
    truth = (
        scan_power()
        .filter(
            pl.col("time_series_id").is_in(keys["time_series_id"].unique().cast(pl.Int64).to_list())
            & (pl.col("time") >= earliest)
            & (pl.col("time") <= latest)
        )
        .select("time_series_id", valid_time="time", power="power")
        .collect()
        .join(sites.select("time_series_id", "effective_capacity_mw"), on="time_series_id")
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "valid_time",
            actual=pl.col("power") / pl.col("effective_capacity_mw"),
            capacity_mw=pl.col("effective_capacity_mw").cast(pl.Float64),
        )
        .filter(pl.col("actual").is_finite())
    )
    grid = steps.full_grid(
        forecast_keys=keys,
        observed=truth.select("time_series_id", "valid_time", observed=100.0 * pl.col("actual")),
        end=e742.HEADLINE_END,
    )
    joined = keys.join(truth, on=["time_series_id", "valid_time"], how="inner")
    clim = climatology(keys=joined.select(e742.KEYS), refits=refits)
    joined = (
        joined.join(clim, on=e742.KEYS, how="inner", validate="1:1")
        .drop_nulls(list(common.QUANTILES))
        .sort("time_series_id", "nwp_init_time", "valid_time")
    )
    night = e742_export.night_mask(frame=joined)
    block_labels = joined.select(block=e742.block_of(kind="14-day block"))["block"]
    unique, block = np.unique(block_labels.to_numpy(), return_inverse=True)
    y = 100.0 * joined["actual"].to_numpy().astype(np.float64)
    capacity = joined["capacity_mw"].to_numpy()
    clim_q = 100.0 * joined.select(common.QUANTILES).to_numpy() / capacity[:, None]
    print(
        f"scored rows: {len(keys):,} forecast rows, {joined.height:,} with observed power and a "
        f"climatology; {int((~night).sum()):,} headline rows (sun up at the middle of the "
        f"half-hour), {len(unique)} 14-day blocks",
        flush=True,
    )
    return Rows(
        keys=joined.select(e742.KEYS),
        y=y,
        capacity=capacity,
        night=night,
        headline=~night,
        block=block,
        n_blocks=len(unique),
        clim_crps=pinball(y=y, q=clim_q),
        grid=grid,
    )


def load_arm(
    *, arm: paths.ArmName, seeds: list[int], rows: Rows, refits: list[datetime]
) -> np.ndarray:
    """Return the arm's seeds' forecasts, sorted within the row, night zero, in points of capacity.

    Args:
        arm: The arm.
        seeds: Its seeds.
        rows: The scored rows.
        refits: The refit instants.

    Returns:
        An array (seeds, rows, 11), float32.
    """
    index = rows.keys.with_row_index("row")
    out = np.empty((len(seeds), rows.keys.height, len(common.QUANTILES)), dtype=np.float32)
    for k, seed in enumerate(seeds):
        frame = index.join(
            read_seed(arm=arm, seed=seed, refits=refits), on=e742.KEYS, how="left", validate="1:1"
        )
        if frame["q50"].null_count():
            msg = f"arm {arm} seed {seed} lacks {frame['q50'].null_count()} scored rows"
            raise ValueError(msg)
        frame = frame.sort("row")
        values = np.sort(frame.select(common.QUANTILES).to_numpy(), axis=1)
        values[rows.night] = 0.0
        out[k] = 100.0 * values / rows.capacity[:, None]
    return out


def block_sums(*, values: np.ndarray, rows: Rows) -> np.ndarray:
    """Return per-block sums over the headline rows of `values` (rows,) or (rows, k)."""
    mask = rows.headline
    if values.ndim == 1:
        return np.bincount(rows.block[mask], weights=values[mask], minlength=rows.n_blocks)
    out = np.zeros((rows.n_blocks, values.shape[1]))
    np.add.at(out, rows.block[mask], values[mask])
    return out


def served_metrics(*, forecast: np.ndarray, rows: Rows) -> dict[str, float]:
    """Return a served forecast's headline CRPS, normalised MAE, skill, tail shares and losses."""
    h = rows.headline
    y = rows.y[h]
    q = forecast[h].astype(np.float64)
    crps = float(pinball(y=y, q=q).mean())
    out = {
        "crps": crps,
        "nmae": float(np.abs(y - q[:, 5]).mean()),
        "skill_pct": 100.0 * (1.0 - crps / float(rows.clim_crps[h].mean())),
    }
    for name, column, side in TAILS:
        level = float(common.LEVELS[column])
        d = y - q[:, column]
        share = (y < q[:, column]) if side == "below" else (y > q[:, column])
        out[f"share_{side}_{name}"] = float(share.mean())
        out[f"pinball_{name}"] = float(np.maximum(level * d, (level - 1) * d).mean())
    return out


def served_draw_sums(*, pool: np.ndarray, counts: np.ndarray, rows: Rows) -> np.ndarray:
    """Return, for each resampled set of seeds, the served forecast's per-block CRPS sums.

    Args:
        pool: The served seeds' forecasts (seeds, rows, 11), float32.
        counts: How often each seed is drawn in each set, shape (sets, seeds).
        rows: The scored rows.

    Returns:
        The per-block sums of the headline CRPS, shape (sets, blocks).
    """
    weights = (counts / counts.sum(axis=1, keepdims=True)).astype(np.float32)
    head = np.flatnonzero(rows.headline)
    out = np.zeros((len(counts), rows.n_blocks))
    n_seeds, _, n_levels = pool.shape
    for start in range(0, len(head), SERVED_CHUNK_ROWS):
        chosen = head[start : start + SERVED_CHUNK_ROWS]
        block = pool[:, chosen, :].reshape(n_seeds, -1)
        served = (weights @ block).reshape(len(counts), len(chosen), n_levels).astype(np.float64)
        loss = pinball(y=rows.y[chosen].astype(np.float64)[None, :], q=served)
        onehot = np.zeros((len(chosen), rows.n_blocks), dtype=np.float64)
        onehot[np.arange(len(chosen)), rows.block[chosen]] = 1.0
        out += loss @ onehot
    return out


def served_sets(*, seeds: list[int], smoke: bool) -> dict[str, list[int]]:
    """Return the served forecasts' seed sets by name (a smoke test serves its own seeds)."""
    if smoke:
        return {"3-seed": seeds[:3], "20-seed": seeds}
    sets = {"3-seed": list(paths.THREE_SEEDS)}
    for chosen in paths.FIVE_SEED_SETS:
        sets[f"5-seed {chosen[0]}-{chosen[-1]}"] = list(chosen)
    sets["20-seed"] = list(paths.SERVED_SEEDS)
    return sets


def summarise_arm(
    *,
    arm: paths.ArmName,
    seeds: list[int],
    rows: Rows,
    refits: list[datetime],
    draws: Draws,
    smoke: bool,
) -> ArmSummary:
    """Load one arm, reduce it to its summary, and free its forecasts.

    Args:
        arm: The arm.
        seeds: Its seeds.
        rows: The scored rows.
        refits: The refit instants.
        draws: The shared resamples.
        smoke: Whether this is a smoke test.

    Returns:
        The arm's summary.
    """
    forecasts = load_arm(arm=arm, seeds=seeds, rows=rows, refits=refits)
    n = len(seeds)
    crps_rows = np.empty((n, len(rows.y)))
    mae_rows = np.empty((n, len(rows.y)))
    for k in range(n):
        q = forecasts[k].astype(np.float64)
        crps_rows[k] = pinball(y=rows.y, q=q)
        mae_rows[k] = np.abs(rows.y - q[:, 5])
    h = rows.headline
    if arm == paths.BENCHMARK_ARM:
        check_against_742(forecast=forecasts[0], crps=crps_rows[0], rows=rows)
    q50 = forecasts[:, :, 5].astype(np.float64)
    cross = np.zeros((rows.n_blocks, n, n))
    for b in range(rows.n_blocks):
        chosen = q50[:, h & (rows.block == b)]
        cross[b] = chosen @ chosen.T
    if n > 1:
        direct = float(q50[:, h].var(axis=0, ddof=1).mean())
        from_blocks = float(
            mean_q50_variance(
                cross=cross,
                blocks=np.ones((1, rows.n_blocks)),
                weights=np.ones((1, n)),
                counts=np.bincount(rows.block[h], minlength=rows.n_blocks).astype(np.float64),
            )[0]
        )
        if abs(from_blocks - direct) > 1e-6 * max(direct, 1e-12):
            msg = f"arm {arm}: the block sums give a mean q50 variance {from_blocks}, not {direct}"
            raise ValueError(msg)
    sets = served_sets(seeds=seeds, smoke=smoke)
    position = {seed: k for k, seed in enumerate(seeds)}
    served = {
        name: served_metrics(
            forecast=np.sort(forecasts[[position[s] for s in chosen]].mean(axis=0), axis=1),
            rows=rows,
        )
        for name, chosen in sets.items()
        if all(s in position for s in chosen)
    }
    pool_index = [position[s] for s in sets["20-seed"]]
    pool = forecasts[pool_index]
    served20 = np.sort(pool.mean(axis=0), axis=1)
    served_block = block_sums(values=pinball(y=rows.y, q=served20.astype(np.float64)), rows=rows)
    jack = np.empty(len(pool_index))
    for j in range(len(pool_index)):
        rest = np.delete(pool, j, axis=0).mean(axis=0)
        jack[j] = float(pinball(y=rows.y[h], q=rest[h].astype(np.float64)).mean())
    served_draws = (
        served_draw_sums(pool=pool, counts=draws.served, rows=rows)
        if arm in (paths.BENCHMARK_ARM, *paths.PRIMARY_ARMS)
        else None
    )
    measured = {"served": served20[:, 5]} | {
        f"seed {seeds[k]}": forecasts[k, :, 5] for k in pool_index
    }
    edge = steps.edge_step_excess(grid=rows.grid, keys=rows.keys, columns=measured)
    single = [edge[f"seed {seeds[k]}"] for k in pool_index]
    summary = ArmSummary(
        arm=arm,
        seeds=seeds,
        crps=crps_rows[:, h].mean(axis=1),
        mae=mae_rows[:, h].mean(axis=1),
        crps_all_flagged=crps_rows.mean(axis=1),
        crps_block=block_sums(values=crps_rows.T, rows=rows),
        mae_block=block_sums(values=mae_rows.T, rows=rows),
        cross=cross,
        mean_sd_q50=float(q50[:, h].std(axis=0, ddof=1).mean()) if n > 1 else float("nan"),
        served=served,
        served_block=served_block,
        served_jack=jack,
        served_draws=served_draws,
        step_served=edge["served"],
        step_single={r: float(np.mean([s[r] for s in single])) for r in ("3h", "6h")},
        step_observed=edge["observed"],
    )
    del forecasts, crps_rows, mae_rows, q50, pool
    print(
        f"arm {arm}: {n} seeds, mean single-seed CRPS {summary.crps.mean():.4f}, seed SD "
        f"{summary.crps.std(ddof=1) if n > 1 else float('nan'):.4f}, 20-seed served CRPS "
        f"{summary.served['20-seed']['crps']:.4f}",
        flush=True,
    )
    return summary


def check_against_742(*, forecast: np.ndarray, crps: np.ndarray, rows: Rows) -> None:
    """Raise unless this script's CRPS of one seed equals `e00742_score.per_row_losses`'s."""
    frame = pl.DataFrame(
        {
            "actual": rows.y / 100.0,
            "capacity_mw": rows.capacity,
            **{
                q: forecast[:, i].astype(np.float64) * rows.capacity / 100.0
                for i, q in enumerate(common.QUANTILES)
            },
        }
    )
    theirs = e742.per_row_losses(frame=frame, suffix="")["score"].to_numpy()
    worst = float(np.abs(theirs - crps).max())
    if worst > 1e-6:
        msg = f"this script's CRPS differs from experiment 742's by up to {worst}"
        raise ValueError(msg)
    print(f"CRPS check against e00742_score.per_row_losses: largest difference {worst:.2g}")


def draw_counts(*, generator: np.random.Generator, size: int, draws: int) -> np.ndarray:
    """Return how often each of `size` items is drawn in each of `draws` resamples."""
    drawn = generator.integers(0, size, size=(draws, size))
    counts = np.zeros((draws, size))
    np.add.at(counts, (np.arange(draws)[:, None], drawn), 1.0)
    return counts


def seed_means(*, block: np.ndarray, blocks: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return each seed's mean over the drawn blocks' headline rows, shape (resamples, seeds)."""
    return (blocks @ block) / (blocks @ counts)[:, None]


def weighted_variance(*, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the ddof-1 variance across seeds of each row of `values`, seeds counted by weight."""
    n = weights.sum(axis=1)
    mean = (weights * values).sum(axis=1) / n
    return (weights * (values - mean[:, None]) ** 2).sum(axis=1) / (n - 1)


def mean_q50_variance(
    *, cross: np.ndarray, blocks: np.ndarray, weights: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """Return the mean over drawn headline rows of the across-seed variance (ddof 1) of q50.

    For seeds counted by `weights` (summing to n), the sum over rows of the variance is
    `(sum_s w_s M_ss - w' M w / n) / (n - 1)`, where `M` is the drawn blocks' sum of each pair of
    seeds' products of q50.

    Args:
        cross: Per block, the sums over headline rows of q50_s * q50_t, shape (blocks, seeds,
            seeds).
        blocks: How often each block is drawn, shape (resamples, blocks).
        weights: How often each seed is drawn, shape (resamples, seeds).
        counts: The headline rows per block.

    Returns:
        One mean variance per resample.
    """
    n_blocks, n_seeds, _ = cross.shape
    flat = cross.reshape(n_blocks, n_seeds * n_seeds)
    out = np.empty(len(blocks))
    for start in range(0, len(blocks), RESAMPLE_CHUNK):
        part = slice(start, start + RESAMPLE_CHUNK)
        matrix = (blocks[part] @ flat).reshape(-1, n_seeds, n_seeds)
        w = weights[part]
        n = w.sum(axis=1)
        diagonal = np.einsum("rs,rs->r", w, np.diagonal(matrix, axis1=1, axis2=2))
        quadratic = np.einsum("rs,rst,rt->r", w, matrix, w)
        out[part] = (diagonal - quadratic / n) / (n - 1) / (blocks[part] @ counts)
    return out


def bca(
    *,
    estimate: float,
    boot: np.ndarray,
    jack: np.ndarray,
    level: float,
    label: str,
    nonfinite_limit: float,
) -> tuple[float, float]:
    """Return the bias-corrected and accelerated interval of a statistic.

    Resamples whose statistic is not finite are dropped. The count dropped is printed, and the
    function raises if more than `nonfinite_limit` of the resamples are dropped, or if all are.

    Args:
        estimate: The statistic on the full sample.
        boot: The statistic on each resample.
        jack: The statistic with each seed left out in turn.
        level: The two-sided coverage, such as 0.9833.
        label: The statistic's name in the printed count and the message.
        nonfinite_limit: The largest share of resamples that may be dropped, `NONFINITE_LIMIT`
            except in a smoke test.

    Returns:
        The lower and upper ends.
    """
    finite = np.isfinite(boot)
    dropped = int((~finite).sum())
    print(f"{label}: {dropped} of {len(boot):,} resamples not finite, dropped", flush=True)
    if dropped == len(boot):
        msg = f"{label}: none of the {len(boot):,} resamples is finite"
        raise ValueError(msg)
    if dropped > nonfinite_limit * len(boot):
        msg = (
            f"{label}: {dropped} of {len(boot):,} resamples are not finite, over "
            f"{nonfinite_limit:.1%}"
        )
        raise ValueError(msg)
    boot = boot[finite]
    share = (np.sum(boot < estimate) + 0.5 * np.sum(boot == estimate)) / len(boot)
    share = min(max(share, 0.5 / len(boot)), 1.0 - 0.5 / len(boot))
    z0 = stats.norm.ppf(share)
    deviation = jack.mean() - jack
    denominator = 6.0 * float((deviation**2).sum()) ** 1.5
    acceleration = (
        float((deviation**3).sum()) / denominator
        if np.isfinite(denominator) and denominator > 0
        else 0.0
    )
    ends = []
    for tail in ((1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0):
        z = stats.norm.ppf(tail)
        adjusted = stats.norm.cdf(z0 + (z0 + z) / (1.0 - acceleration * (z0 + z)))
        ends.append(float(np.quantile(boot, adjusted)))
    return ends[0], ends[1]


def leave_one_out(n: int) -> np.ndarray:
    """Return the seed weights of the n jackknife samples, each leaving one seed out."""
    return np.ones((n, n)) - np.eye(n)


def primary_contrast(
    *,
    arm: ArmSummary,
    base: ArmSummary,
    rows: Rows,
    draws: Draws,
    level: float,
    nonfinite_limit: float,
) -> dict[str, object]:
    """Return R, Q, D, and d of one primary arm against arm B, with their BCa intervals."""
    if arm.seeds != base.seeds:
        msg = f"arm {arm.arm} has seeds {arm.seeds}, arm B {base.seeds}"
        raise ValueError(msg)
    counts = np.bincount(rows.block[rows.headline], minlength=rows.n_blocks).astype(np.float64)
    n = len(arm.seeds)
    full_blocks = np.ones((1, rows.n_blocks))
    jack_blocks = np.ones((n, rows.n_blocks))
    jack_w = leave_one_out(n)

    def log_r(blocks: np.ndarray, weights: np.ndarray) -> np.ndarray:
        a = seed_means(block=arm.crps_block, blocks=blocks, counts=counts)
        b = seed_means(block=base.crps_block, blocks=blocks, counts=counts)
        return 0.5 * (
            np.log(weighted_variance(values=a, weights=weights))
            - np.log(weighted_variance(values=b, weights=weights))
        )

    def log_q(blocks: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return 0.5 * (
            np.log(
                mean_q50_variance(cross=arm.cross, blocks=blocks, weights=weights, counts=counts)
            )
            - np.log(
                mean_q50_variance(cross=base.cross, blocks=blocks, weights=weights, counts=counts)
            )
        )

    def small_d(blocks: np.ndarray, weights: np.ndarray) -> np.ndarray:
        a = seed_means(block=arm.crps_block, blocks=blocks, counts=counts)
        b = seed_means(block=base.crps_block, blocks=blocks, counts=counts)
        return (weights * (a - b)).sum(axis=1) / weights.sum(axis=1)

    out: dict[str, object] = {"arm": arm.arm, "seeds": n}
    for name, function, log in (("R", log_r, True), ("Q", log_q, True), ("d", small_d, False)):
        estimate = float(function(full_blocks, np.ones((1, n)))[0])
        boot = function(draws.blocks, draws.seeds)
        jack = function(jack_blocks, jack_w)
        lower, upper = bca(
            estimate=estimate,
            boot=boot,
            jack=jack,
            level=level,
            label=f"{arm.arm} {name}",
            nonfinite_limit=nonfinite_limit,
        )
        if log:
            estimate, lower, upper = np.exp(estimate), np.exp(lower), np.exp(upper)
        out |= {name: float(estimate), f"{name}_lower": lower, f"{name}_upper": upper}
    assert arm.served_draws is not None
    assert base.served_draws is not None
    head = rows.headline
    estimate = float((arm.served_block.sum() - base.served_block.sum()) / head.sum())
    difference = arm.served_draws - base.served_draws
    boot = (draws.blocks * difference[draws.pairing]).sum(axis=1) / (draws.blocks @ counts)
    lower, upper = bca(
        estimate=estimate,
        boot=boot,
        jack=arm.served_jack - base.served_jack,
        level=level,
        label=f"{arm.arm} D",
        nonfinite_limit=nonfinite_limit,
    )
    out |= {"D": estimate, "D_lower": lower, "D_upper": upper}
    out["mean_sd_q50_ratio"] = arm.mean_sd_q50 / base.mean_sd_q50
    bounds = {k: float(v) for k, v in out.items() if isinstance(v, float)}
    out["shrinks"] = bounds["R_upper"] < 1.0
    out["increases"] = bounds["R_lower"] > 1.0
    out["not_worse"] = (
        bounds["D_upper"] < paths.MARGIN_POINTS and bounds["d_upper"] < paths.MARGIN_POINTS
    )
    out |= pitman_morgan(x=arm.crps, y=base.crps)
    return out


def pitman_morgan(*, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Return the Pitman-Morgan test of equal variance of two paired samples.

    The variances are equal exactly when the sum and the difference are uncorrelated, so the test
    is the t test of that correlation with n - 2 degrees of freedom.

    Args:
        x: One arm's per-seed values.
        y: The other arm's values of the same seeds.

    Returns:
        The variance ratio, the correlation of the sum and the difference, and the two-sided p.
    """
    n = len(x)
    if n < 4:
        return {"pm_variance_ratio": float("nan"), "pm_r": float("nan"), "pm_p": float("nan")}
    r = float(np.corrcoef(x + y, x - y)[0, 1])
    t = r * np.sqrt((n - 2) / max(1.0 - r * r, 1e-300))
    return {
        "pm_variance_ratio": float(np.var(x, ddof=1) / np.var(y, ddof=1)),
        "pm_r": r,
        "pm_p": float(2.0 * stats.t.sf(abs(t), df=n - 2)),
    }


def verdict(*, table: pl.DataFrame) -> str:
    """Return the plan's verdict: the first match of its ordered rule over the primary arms."""
    rows = table.to_dicts()
    if any(r["shrinks"] and r["not_worse"] for r in rows):
        return "supported"
    if any(
        (r["shrinks"] and not r["not_worse"]) or (r["not_worse"] and r["Q_upper"] < 1.0)
        for r in rows
    ):
        return "partly supported"
    if all(r["R_lower"] >= paths.REFUTE_FLOOR and r["Q_lower"] >= paths.REFUTE_FLOOR for r in rows):
        return "refuted"
    return "inconclusive"


def descriptive_ratios(*, arm: ArmSummary, base: ArmSummary, rows: Rows) -> dict[str, float]:
    """Return R and Q of any arm against arm B on the arm's seeds (point estimates)."""
    index = [base.seeds.index(s) for s in arm.seeds]
    counts = np.bincount(rows.block[rows.headline], minlength=rows.n_blocks).astype(np.float64)
    ones = np.ones((1, rows.n_blocks))
    w = np.ones((1, len(index)))
    sub = base.cross[:, index][:, :, index]
    q_arm = mean_q50_variance(cross=arm.cross, blocks=ones, weights=w, counts=counts)[0]
    q_base = mean_q50_variance(cross=sub, blocks=ones, weights=w, counts=counts)[0]
    return {
        "R_vs_B": float(np.std(arm.crps, ddof=1) / np.std(base.crps[index], ddof=1)),
        "Q_vs_B": float(np.sqrt(q_arm / q_base)),
        "d_vs_B": float(arm.crps.mean() - base.crps[index].mean()),
    }


def best_epochs(*, arms: list[paths.ArmName]) -> pl.DataFrame:
    """Return the distribution of the kept epoch per arm and refit, from the fit histories."""
    records = []
    for arm in arms:
        for path in sorted(paths.fit_dir(arm=arm).glob("refit=*_seed=*.json")):
            history = json.loads(path.read_text())
            records.append(
                {
                    "arm": arm,
                    "refit": history["refit"],
                    "seed": history["seed"],
                    "epoch": history["stored_epoch"],
                }
            )
    frame = pl.DataFrame(records)
    return (
        frame.group_by("arm", "refit")
        .agg(
            fits=pl.len(),
            min=pl.col("epoch").min(),
            median=pl.col("epoch").median(),
            max=pl.col("epoch").max(),
            mean=pl.col("epoch").mean(),
        )
        .sort("arm", "refit")
    )


def report(
    *, summaries: dict[paths.ArmName, ArmSummary], rows: Rows, draws: Draws, smoke: bool
) -> None:
    """Print and write every table, and the verdict."""
    folder = paths.SCORE_DIR
    base = summaries[paths.BENCHMARK_ARM]
    level = paths.INTERVAL_LEVEL
    clim = float(rows.clim_crps[rows.headline].mean())
    seed_rows = [
        {
            "arm": name,
            "seed": seed,
            "crps": float(s.crps[k]),
            "nmae": float(s.mae[k]),
            "crps_all_flagged_rows": float(s.crps_all_flagged[k]),
        }
        for name, s in summaries.items()
        for k, seed in enumerate(s.seeds)
    ]
    pl.DataFrame(seed_rows).write_csv(folder / "seed_scores.csv")

    primary = pl.DataFrame(
        [
            primary_contrast(
                arm=summaries[a],
                base=base,
                rows=rows,
                draws=draws,
                level=level,
                nonfinite_limit=1.0 if smoke else NONFINITE_LIMIT,
            )
            for a in paths.PRIMARY_ARMS
        ]
    )
    primary.write_csv(folder / "primary.csv")
    print(
        f"\n## Primary arms against arm B ({len(base.seeds)} seeds; BCa intervals at "
        f"{100 * level:.2f}%, {len(draws.blocks):,} resamples of 14-day blocks and seeds, "
        f"{len(draws.served):,} served-seed sets for D)"
    )
    print(
        "R: seed SD of single-seed headline CRPS, ratio to B. Q: root-mean-square seed SD of q50, "
        "ratio to B (mean_sd_q50_ratio: the ratio of mean SDs, the plan's wording, no interval). "
        "D: 20-seed served CRPS minus B's. d: mean single-seed CRPS minus B's (points of capacity)."
    )
    with pl.Config(tbl_cols=40, tbl_width_chars=260, float_precision=4):
        print(primary)
    label = verdict(table=primary)
    for row in primary.iter_rows(named=True):
        if row["increases"]:
            print(f"arm {row['arm']} INCREASES the spread (R's interval lies above 1)")
    print(
        f"\nVerdict (first match of the plan's ordered rule; margin M = {paths.MARGIN_POINTS} "
        f"points, refuted when every R and Q interval starts at or above {paths.REFUTE_FLOOR}): "
        f"{label}",
        flush=True,
    )
    (folder / "verdict.txt").write_text(label + "\n")

    absolute = []
    for name, s in summaries.items():
        row: dict[str, object] = {
            "arm": name,
            "seeds": len(s.seeds),
            "crps_mean_single": float(s.crps.mean()),
            "crps_sd_single": float(np.std(s.crps, ddof=1)) if len(s.seeds) > 1 else None,
            "nmae_mean_single": float(s.mae.mean()),
            "nmae_sd_single": float(np.std(s.mae, ddof=1)) if len(s.seeds) > 1 else None,
            "skill_single_pct": 100.0 * (1.0 - float(s.crps.mean()) / clim),
            "crps_all_flagged_mean": float(s.crps_all_flagged.mean()),
            "crps_all_flagged_sd": float(np.std(s.crps_all_flagged, ddof=1))
            if len(s.seeds) > 1
            else None,
            "rms_sd_q50": float(
                np.sqrt(
                    mean_q50_variance(
                        cross=s.cross,
                        blocks=np.ones((1, rows.n_blocks)),
                        weights=np.ones((1, len(s.seeds))),
                        counts=np.bincount(
                            rows.block[rows.headline], minlength=rows.n_blocks
                        ).astype(np.float64),
                    )[0]
                )
            )
            if len(s.seeds) > 1
            else None,
            "mean_sd_q50": s.mean_sd_q50,
            "step_served_3h": s.step_served["3h"],
            "step_served_6h": s.step_served["6h"],
            "step_single_mean_3h": s.step_single["3h"],
            "step_single_mean_6h": s.step_single["6h"],
            "step_observed_3h": s.step_observed["3h"],
            "step_observed_6h": s.step_observed["6h"],
            "step_served_minus_observed_3h": s.step_served["3h"] - s.step_observed["3h"],
            "step_served_minus_observed_6h": s.step_served["6h"] - s.step_observed["6h"],
            "step_single_mean_minus_observed_3h": s.step_single["3h"] - s.step_observed["3h"],
            "step_single_mean_minus_observed_6h": s.step_single["6h"] - s.step_observed["6h"],
        }
        if name != paths.BENCHMARK_ARM and len(s.seeds) > 1:
            row |= descriptive_ratios(arm=s, base=base, rows=rows)
            row |= pitman_morgan(x=s.crps, y=base.crps[[base.seeds.index(x) for x in s.seeds]])
        for served_name, metrics in s.served.items():
            row[f"crps_{served_name}"] = metrics["crps"]
        if not smoke:
            fives = [v["crps"] for k, v in s.served.items() if k.startswith("5-seed")]
            row["crps_5-seed_mean_of_four"] = float(np.mean(fives))
        served20 = s.served["20-seed"]
        row |= {f"served20_{k}": v for k, v in served20.items()}
        absolute.append(row)
    table = pl.DataFrame(absolute, infer_schema_length=None)
    table.write_csv(folder / "absolute.csv")
    print(
        f"\n## Every arm (headline rows; climatology CRPS {clim:.4f}; R_vs_B, Q_vs_B, d_vs_B "
        "against arm B on the arm's own seeds; step: Ef_S_edge of q50, Eo_S_edge of observed "
        "power, and dS = Ef - Eo, points of capacity)"
    )
    with pl.Config(tbl_rows=200, tbl_cols=12, tbl_width_chars=260, float_precision=4):
        print(table.transpose(include_header=True, header_name="measure", column_names="arm"))

    shared = sorted(set.intersection(*(set(s.seeds) for s in summaries.values())))
    matrix = np.array(
        [[s.crps[s.seeds.index(seed)] for seed in shared] for s in summaries.values()]
    )
    correlation = (
        pl.DataFrame(
            np.corrcoef(matrix) if len(shared) > 2 else np.full((len(matrix), len(matrix)), np.nan),
            schema=list(summaries),
        )
        .with_columns(arm=pl.Series(list(summaries)))
        .select("arm", *summaries)
    )
    correlation.write_csv(folder / "correlations.csv")
    print(
        f"\n## Correlation of per-seed headline CRPS between arms (seeds {shared[0]}-{shared[-1]})"
    )
    with pl.Config(tbl_cols=12, float_precision=2):
        print(correlation)

    epochs = best_epochs(arms=list(summaries))
    epochs.write_csv(folder / "best_epochs.csv")
    print("\n## Kept epoch (1-based) per arm and refit")
    with pl.Config(tbl_rows=100):
        print(epochs)


def main() -> None:
    """Score every arm and print the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=paths.RESAMPLES)
    parser.add_argument("--seed-draws", type=int, default=paths.SEED_DRAWS)
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--smoke", action="store_true", help="A smoke test: any seeds and refits.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Smoke test only.")
    args = parser.parse_args()
    if not args.smoke and (
        args.seeds is not None or args.refits != [f"{r:%Y-%m-%d}" for r in paths.REFITS]
    ):
        parser.error("the full run scores the planned seeds and refits")
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)

    def seeds_of(arm: paths.ArmName) -> list[int]:
        return list(args.seeds) if args.smoke else list(paths.RUNS[paths.ARM_RUN[arm]].seeds)

    first = seeds_of(paths.BENCHMARK_ARM)
    rows = build_rows(refits=refits, seed=first[0])
    if rows.keys["valid_time"].max() >= e742.HEADLINE_END:
        msg = "a scored row is valid on or after the headline end"
        raise ValueError(msg)
    generator = np.random.default_rng(paths.BOOTSTRAP_SEED)
    served_pool = served_sets(seeds=first, smoke=args.smoke)["20-seed"]
    draws = Draws(
        blocks=draw_counts(generator=generator, size=rows.n_blocks, draws=args.resamples),
        seeds=draw_counts(generator=generator, size=len(first), draws=args.resamples),
        served=draw_counts(generator=generator, size=len(served_pool), draws=args.seed_draws),
        pairing=generator.integers(0, args.seed_draws, size=args.resamples),
    )
    summaries: dict[paths.ArmName, ArmSummary] = {}
    for arm in paths.ARMS:
        summaries[arm] = summarise_arm(
            arm=arm, seeds=seeds_of(arm), rows=rows, refits=refits, draws=draws, smoke=args.smoke
        )
    report(summaries=summaries, rows=rows, draws=draws, smoke=args.smoke)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        fit.record_failure(label="score", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
