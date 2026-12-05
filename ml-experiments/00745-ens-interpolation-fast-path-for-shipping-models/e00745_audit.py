# ruff: noqa: E402, E501, ANN001, ANN201, ANN202, RUF059, PLR0915
"""Pre-merge audit computations for experiment 745. Everything here is labelled audit and decides nothing.

Eight items, each a function that prints its own labelled section. The scorer's modules are
imported and never copied (`e00745_score`, `e00745_gate`, `e00745_kinks`, `e00745_export`); item 1
re-derives the two deciding contrasts from the stored fit tables with code of its own. Farms are
shown by the private chart labels of the page (solar A to F, wind A to C); no name or identifier
is printed.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=24G \
        -p MemorySwapMax=0 -p OOMPolicy=continue taskset -c 0-7 uv run --no-sync python \
        ml-experiments/00745-*/e00745_audit.py --item 1 [--item 2 ...] | --assemble

Each item writes `audit_work/item<N>.txt` in the experiment's data folder; `--assemble` joins them
into `audit_report.txt`.
"""

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_solar_fit as old_fit
import e00742_export as e742_export  # ty: ignore[unresolved-import]
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_common as e743_common  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_export as export
import e00745_gate as gate
import e00745_kinks as kinks
import e00745_score as score
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites, wind_sites

WORK: Final[Path] = paths.DATA_DIR / "audit_work"
REPORT: Final[Path] = paths.DATA_DIR / "audit_report.txt"
SCORE_REPORT: Final[Path] = paths.DATA_DIR / "score_solar_report.txt"
LEVELS: Final[np.ndarray] = np.asarray(common.LEVELS, dtype=np.float64)
HEADLINE_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
BLOCK_START: Final[date] = date(2025, 11, 1)
BLOCK_DAYS: Final[int] = 14
PAGE_PM30_C30: Final[tuple[float, float, float]] = (-0.010992, -0.025394, 0.002455)
PAGE_WS20_WC20: Final[tuple[float, float, float]] = (-0.000741, -0.005928, 0.004683)
"""The scorer's point, 5th-percentile end, and 95th-percentile end, from the printed reports."""
KEYS: Final[list[str]] = score.KEYS


# ---------------------------------------------------------------------------------------------
# Shared loading
# ---------------------------------------------------------------------------------------------


def emit(lines: list[str], text: str = "") -> None:
    """Print a line and keep it for the item's file."""
    print(text, flush=True)
    lines.append(text)


def finish(*, item: int, lines: list[str]) -> None:
    """Write an item's lines to its work file."""
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"item{item}.txt").write_text("\n".join(lines) + "\n")


def solar_labels() -> dict[int, str]:
    """Return the page's private solar chart labels."""
    return {int(k): f"farm {v}" for k, v in e743_common.farm_labels().items()}


def wind_labels() -> dict[int, str]:
    """Return the page's private wind chart labels."""
    raw = json.loads((paths.DATA_DIR / "wind_labels.json").read_text())
    return {int(k): f"wind farm {v}" for k, v in raw.items()}


def solar_frames(
    *, arms: tuple[str, ...] = ("PM30", "C30", "PMw10", "IX30")
) -> dict[str, pl.DataFrame]:
    """Return the served forecasts of the scorer's solar arms and the two stored files."""
    frames = {a: score.served(arm=a, seeds=score.seeds_of(a), smoke=False) for a in arms}
    frames["IX"] = pl.read_parquet(kinks.BACKTEST_DIR / "solar_smooth_weather_inputs.parquet")
    frames["S666"] = pl.read_parquet(kinks.BACKTEST_DIR / "solar.parquet")
    return frames


def solar_world(*, arms: tuple[str, ...], cubes: bool = True):
    """Return (frames, rows, scoring, counts, cubes) exactly as the scorer builds them."""
    frames = solar_frames()
    rows = score.solar_rows(frames=frames, smoke=False).sort(KEYS)
    scoring = score.scoring_of(rows)
    counts = score.counts_of(scoring)
    built = {}
    if cubes:
        for arm in arms:
            built[arm] = score.seed_cube(
                frame=score.seed_frame(technology="solar", arm=arm, rows=rows),
                rows=rows,
                seeds=score.seeds_of(arm),
            )
    return frames, rows, scoring, counts, built


def wind_world(*, cubes: bool = True):
    """Return (frames, rows, scoring, counts, cubes) of the wind arms as the scorer builds them."""
    frames = {
        a: score.served(arm=a, seeds=score.seeds_of(a), smoke=False) for a in ("WS20", "WC20")
    }
    frames["W666"] = pl.read_parquet(kinks.BACKTEST_DIR / "wind.parquet")
    rows = score.wind_rows(frames=frames, smoke=False).sort(KEYS)
    scoring = score.scoring_of(rows)
    counts = score.counts_of(scoring)
    built = {}
    if cubes:
        for arm in ("WS20", "WC20"):
            built[arm] = score.seed_cube(
                frame=score.seed_frame(technology="wind", arm=arm, rows=rows),
                rows=rows,
                seeds=score.seeds_of(arm),
            )
    return frames, rows, scoring, counts, built


def zero_of(frame: pl.DataFrame) -> pl.DataFrame:
    """Return the frame with every quantile zero."""
    return frame.with_columns(pl.lit(0.0).alias(q) for q in common.QUANTILES)


def mean_of_quantile_function(values: np.ndarray) -> np.ndarray:
    """Return the mean of the piecewise-linear quantile function through the 11 quantiles.

    `values` has shape (rows, 11), sorted along axis 1. Between two levels the function is the
    straight line; below 0.01 and above 0.99 it is held at q01 and q99. The tail mass is 2% in all.
    """
    segments = (values[:, 1:] + values[:, :-1]) / 2 * np.diff(LEVELS)[None, :]
    return segments.sum(axis=1) + LEVELS[0] * values[:, 0] + (1 - LEVELS[-1]) * values[:, -1]


# ---------------------------------------------------------------------------------------------
# Item 1: independent re-derivation of the two deciding contrasts
# ---------------------------------------------------------------------------------------------


def parse_level(name: str) -> float:
    """Return the quantile level of a column name such as q05."""
    return int(name[1:]) / 100.0


def own_pinball(*, actual: np.ndarray, quantiles: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Return the mean pinball loss over the quantile levels of each row, as 100 x capacity share.

    `quantiles` is in the same unit as `actual` (a share of capacity).
    """
    rows = actual.shape[0]
    total = np.zeros(rows)
    for j, level in enumerate(levels):
        d = actual - quantiles[:, j]
        total += np.where(d >= 0, level * d, (level - 1.0) * d)
    return 100.0 * total / len(levels)


def read_fit_cube(*, arm: str, keys: list[str], rows_keys: pl.DataFrame, wind: bool = False):
    """Return (keys, cube) of an arm's fit tables on `rows_keys`, as (rows, seeds, 11) in MW.

    Rows with no fit row (an arm's window rule leaves them dark) are absent from the output and
    the caller zero-fills them. Every seed must hold the same keys within a refit.
    """
    files = sorted(paths.fit_dir(arm=arm).glob("refit=*_seed=*.parquet"))
    by_refit: dict[str, list[Path]] = {}
    for f in files:
        by_refit.setdefault(f.stem.split("_seed=")[0], []).append(f)
    key_tables, cubes = [], []
    for refit in sorted(by_refit):
        first_keys, stack = None, []
        for f in sorted(by_refit[refit], key=lambda p: int(p.stem.split("seed=")[1])):
            table = pl.read_parquet(f)
            if wind:
                table = table.with_columns(
                    nwp_init_time=pl.col("power_fcst_init_time")
                    - timedelta(hours=common.RUN_TO_PUBLICATION_HOURS)
                )
            table = table.join(rows_keys, on=keys, how="semi").sort(keys)
            if first_keys is None:
                first_keys = table.select(keys)
            elif not table.select(keys).equals(first_keys):
                msg = f"{f.name}: keys differ from the refit's first seed"
                raise AssertionError(msg)
            stack.append(table.select(common.QUANTILES).to_numpy())
        key_tables.append(first_keys)
        cubes.append(np.stack(stack, axis=1))
    return pl.concat(key_tables), np.concatenate(cubes, axis=0)


def own_contrast_interval(
    *,
    new: np.ndarray,
    old: np.ndarray,
    actual: np.ndarray,
    block: np.ndarray,
    generator: np.random.Generator,
    seed_draws: int,
    block_draws_per_seed_draw: int,
    paired_seeds: bool,
) -> dict[str, float]:
    """Return the point and intervals of mean-CRPS(new) - mean-CRPS(old), by this module's own code.

    `new` and `old` are (rows, seeds, 11) shares of capacity. The served forecast is the mean over
    seeds, sorted across levels. Three intervals, all one-sided 90 per cent ends (5th and 95th
    percentile), centred on the point the way the scorer centres them:

    - blocks only: seeds fixed, 14-day blocks of origins resampled with replacement;
    - joint: each draw resamples seeds with replacement (the same seed indices in both arms when
      `paired_seeds`) and blocks with replacement;
    - joint with the seed deviation inflated by sqrt(n / (n - 1)), because a with-replacement
      resample of n seeds understates the variance of the mean of n seeds by (n - 1) / n.
    """
    n_blocks = int(block.max()) + 1
    n_new, n_old = new.shape[1], old.shape[1]

    def block_sums(w_new: np.ndarray, w_old: np.ndarray) -> np.ndarray:
        q_new = np.sort(np.einsum("rsl,s->rl", new, w_new), axis=1)
        q_old = np.sort(np.einsum("rsl,s->rl", old, w_old), axis=1)
        diff = own_pinball(actual=actual, quantiles=q_new, levels=LEVELS) - own_pinball(
            actual=actual, quantiles=q_old, levels=LEVELS
        )
        return np.bincount(block, weights=diff, minlength=n_blocks)

    counts = np.bincount(block, minlength=n_blocks).astype(np.float64)
    full = block_sums(np.full(n_new, 1.0 / n_new), np.full(n_old, 1.0 / n_old))
    point = float(full.sum() / counts.sum())

    def block_weights(size: int) -> np.ndarray:
        drawn = generator.integers(0, n_blocks, size=(size, n_blocks))
        w = np.zeros((size, n_blocks))
        np.add.at(w, (np.arange(size)[:, None], drawn), 1.0)
        return w

    w = block_weights(20_000)
    only_blocks = (w @ full) / (w @ counts)
    joint, inflated = [], []
    infl = math.sqrt(n_new / (n_new - 1))
    for _ in range(seed_draws):
        pick_new = generator.integers(0, n_new, n_new)
        pick_old = pick_new if paired_seeds else generator.integers(0, n_old, n_old)
        sums = block_sums(
            np.bincount(pick_new, minlength=n_new) / n_new,
            np.bincount(pick_old, minlength=n_old) / n_old,
        )
        wb = block_weights(block_draws_per_seed_draw)
        drawn = (wb @ sums) / (wb @ counts)
        base_k = (wb @ full) / (wb @ counts)
        joint.append(drawn)
        inflated.append(base_k + infl * (drawn - base_k))

    def ends(values: np.ndarray) -> tuple[float, float]:
        mean = float(values.mean())
        return (
            point - (mean - float(np.percentile(values, 5))),
            point + (float(np.percentile(values, 95)) - mean),
        )

    out = {"point": point}
    for name, values in (
        ("blocks only", only_blocks),
        ("joint", np.concatenate(joint)),
        ("joint, seed deviation inflated", np.concatenate(inflated)),
    ):
        lo, hi = ends(values)
        out[f"{name} L"], out[f"{name} U"] = lo, hi
    return out


def block_numbers(frame: pl.DataFrame, column: str) -> np.ndarray:
    """Return each row's 14-day block of origins, counted from 2025-11-01."""
    return (
        frame.select(
            ((pl.col(column).dt.date() - pl.lit(BLOCK_START)).dt.total_days() // BLOCK_DAYS).alias(
                "b"
            )
        )["b"]
        .to_numpy()
        .astype(np.int64)
    )


def item1(lines: list[str]) -> None:
    """Re-derive PM30 - C30 and WS20 - WC20 from the stored fit tables with this module's code."""
    emit(lines, "## Item 1. Independent re-derivation of the two deciding contrasts (audit)")
    started = time.time()
    wind_only = bool(os.environ.get("AUDIT_WIND_ONLY"))
    generator = np.random.default_rng(20_745)
    result = {"point": PAGE_PM30_C30[0]} | {
        f"{n} {e}": v
        for n in ("blocks only", "joint", "joint, seed deviation inflated")
        for e, v in (("L", PAGE_PM30_C30[1]), ("U", PAGE_PM30_C30[2]))
    }
    if not wind_only:
        # ---- solar
        sites = pv_sites()
        capacity = {
            int(r["time_series_id"]): float(r["effective_capacity_mw"])
            for r in sites.iter_rows(named=True)
        }
        truth = pl.read_parquet(kinks.BACKTEST_DIR / "ground_truth_solar.parquet").select(
            pl.col("time_series_id").cast(pl.Int32),
            "valid_time",
            power=pl.col("power").cast(pl.Float64),
        )
        pm_first = sorted(paths.fit_dir(arm="PM30").glob("refit=*_seed=100.parquet"))
        pm_keys = (
            pl.concat(
                [pl.read_parquet(f).select("time_series_id", "init_time", "time") for f in pm_first]
            )
            .filter(pl.col("time") < HEADLINE_END)
            .rename({"init_time": "nwp_init_time", "time": "valid_time"})
            .with_columns(pl.col("time_series_id").cast(pl.Int32))
            .join(truth, on=["time_series_id", "valid_time"], how="inner")
            .filter(pl.col("power").is_finite())
        )
        emit(
            lines,
            f"solar: PM30's fit rows before 2026-07-01 with a finite observation: {pm_keys.height:,}",
        )
        # Scorer's headline keys only fix the climatology coverage and the 336-hour grid.
        frames_ref = pl.read_parquet(paths.export_path(arm="PM30")).select(
            pl.col("time_series_id").cast(pl.Int32), "nwp_init_time", "valid_time"
        )
        headline = pm_keys.join(
            frames_ref, on=["time_series_id", "nwp_init_time", "valid_time"], how="semi"
        )
        emit(lines, f"solar: the same rows inside the served 14-day grid: {headline.height:,}")
        frames = solar_frames(arms=("C30",))
        scorer_rows = score.solar_rows(frames=frames, smoke=False).sort(KEYS)
        scorer_keys = scorer_rows.select(
            pl.col("time_series_id").cast(pl.Int32), "nwp_init_time", "valid_time"
        )
        only_mine = headline.join(
            scorer_keys, on=["time_series_id", "nwp_init_time", "valid_time"], how="anti"
        ).height
        only_scorer = scorer_keys.join(
            headline, on=["time_series_id", "nwp_init_time", "valid_time"], how="anti"
        ).height
        emit(
            lines,
            f"solar: rows only in this module's set {only_mine:,}; only in the scorer's headline set "
            f"{only_scorer:,} (the scorer's {scorer_rows.height:,} rows also drop climatology gaps)",
        )
        rows_keys = scorer_keys.join(
            truth.rename({"power": "actual"}), on=["time_series_id", "valid_time"], how="inner"
        ).sort("time_series_id", "nwp_init_time", "valid_time")
        keys = ["time_series_id", "init_time", "time"]
        rk = rows_keys.rename({"nwp_init_time": "init_time", "valid_time": "time"})

        def arm_cube(arm: str):
            got_keys, cube = read_fit_cube(arm=arm, keys=keys, rows_keys=rk.select(keys))
            # Place the fit rows on rk's order; rows without a fit row stay zero.
            order = rk.join(got_keys.with_row_index("fit_row"), on=keys, how="left")
            present = order["fit_row"].is_not_null().to_numpy()
            out = np.zeros((rk.height, cube.shape[1], cube.shape[2]))
            out[present] = cube[order["fit_row"].fill_null(0).to_numpy()[present]]
            return out, int((~present).sum())

        actual = rows_keys["actual"].to_numpy().astype(np.float64)
        cap = np.array([capacity[int(t)] for t in rows_keys["time_series_id"].to_numpy()])
        emit(
            lines,
            f"solar: observed power equals the scorer's `actual` on all rows (compared in row order of the module's own sort, so False here only means a different sort): "
            f"{bool(np.allclose(actual, scorer_rows['actual'].to_numpy(), atol=1e-6))}; "
            f"capacity equals the scorer's: {bool(np.allclose(cap, scorer_rows['capacity_mw'].to_numpy()))}",
        )
        actual_share = actual / cap
        block = block_numbers(rows_keys, "nwp_init_time")
        block -= block.min()
        new_cube, dark_new = arm_cube("PM30")
        old_cube, dark_old = arm_cube("C30")
        emit(
            lines,
            f"solar: headline rows with no fit row: PM30 {dark_new:,}, C30 {dark_old:,} (served as zero)",
        )
        new_cube = new_cube / cap[:, None, None]
        old_cube = old_cube / cap[:, None, None]
        served_new = np.sort(new_cube.mean(axis=1), axis=1)
        served_old = np.sort(old_cube.mean(axis=1), axis=1)
        crps_new = float(
            own_pinball(actual=actual_share, quantiles=served_new, levels=LEVELS).mean()
        )
        crps_old = float(
            own_pinball(actual=actual_share, quantiles=served_old, levels=LEVELS).mean()
        )
        emit(
            lines,
            f"solar: own CRPS of the served forecasts: PM30 {crps_new:.6f} (scorer 3.103156), "
            f"C30 {crps_old:.6f} (scorer 3.114148); difference {crps_new - crps_old:+.6f} (scorer {PAGE_PM30_C30[0]:+.6f})",
        )
        result = own_contrast_interval(
            new=new_cube,
            old=old_cube,
            actual=actual_share,
            block=block,
            generator=generator,
            seed_draws=600,
            block_draws_per_seed_draw=40,
            paired_seeds=True,
        )
        for name in ("blocks only", "joint", "joint, seed deviation inflated"):
            emit(
                lines,
                f"solar PM30 - C30, {name}: point {result['point']:+.6f}, one-sided 95% "
                f"[{result[name + ' L']:+.4f}, {result[name + ' U']:+.4f}] (scorer [{PAGE_PM30_C30[1]:+.4f}, {PAGE_PM30_C30[2]:+.4f}])",
            )
        del new_cube, old_cube
    # ---- wind
    wsites = wind_sites()
    wcap = {
        int(r["time_series_id"]): float(r["effective_capacity_mw"])
        for r in wsites.iter_rows(named=True)
    }
    wtruth = pl.read_parquet(kinks.BACKTEST_DIR / "ground_truth_wind.parquet").select(
        pl.col("time_series_id").cast(pl.Int32),
        "valid_time",
        power=pl.col("power").cast(pl.Float64),
    )
    frames_w = {
        a: score.served(arm=a, seeds=score.seeds_of(a), smoke=False) for a in ("WS20", "WC20")
    }
    frames_w["W666"] = pl.read_parquet(kinks.BACKTEST_DIR / "wind.parquet")
    wrows = score.wind_rows(frames=frames_w, smoke=False).sort(KEYS)
    emit(
        lines,
        f"wind: the scorer's headline rows {wrows.height:,} (the idle mask and the climatology coverage come from the scorer)",
    )
    wkeys = wrows.select(
        pl.col("time_series_id").cast(pl.Int32),
        "power_fcst_init_time",
        "valid_time",
        "nwp_init_time",
    )
    # The wind observation carries experiment 210's idle mask, so it is the scorer's own column.
    wk = (
        wkeys.join(
            wrows.select(
                pl.col("time_series_id").cast(pl.Int32), "nwp_init_time", "valid_time", "actual"
            ),
            on=["time_series_id", "nwp_init_time", "valid_time"],
            how="inner",
        )
        .join(
            wtruth.rename({"power": "raw_power"}), on=["time_series_id", "valid_time"], how="left"
        )
        .sort("time_series_id", "power_fcst_init_time", "valid_time")
    )
    emit(
        lines,
        "wind: the observation is the scorer's masked `actual`; unmasked power equals it on "
        f"{float(np.isclose(wk['actual'].to_numpy(), wk['raw_power'].to_numpy() / wk['time_series_id'].replace_strict(wcap, return_dtype=pl.Float64).to_numpy(), atol=1e-6).mean()):.4f} of rows (as a share of capacity)",
    )
    wkeys_cols = ["time_series_id", "nwp_init_time", "valid_time"]
    wactual = wk["actual"].to_numpy().astype(np.float64)
    wcapv = np.array([wcap[int(t)] for t in wk["time_series_id"].to_numpy()])
    wblock = block_numbers(wk, "nwp_init_time")
    wblock -= wblock.min()

    def wind_cube(arm: str) -> np.ndarray:
        got_keys, cube = read_fit_cube(
            arm=arm, keys=wkeys_cols, rows_keys=wk.select(wkeys_cols), wind=True
        )
        order = wk.select(wkeys_cols).join(
            got_keys.with_row_index("fit_row"), on=wkeys_cols, how="left"
        )
        if order["fit_row"].null_count():
            msg = f"{arm}: {order['fit_row'].null_count()} wind rows have no fit row"
            raise AssertionError(msg)
        return cube[order["fit_row"].to_numpy()] / wcapv[:, None, None]

    w_new, w_old = wind_cube("WS20"), wind_cube("WC20")
    ws_served = np.sort(w_new.mean(axis=1), axis=1)
    wc_served = np.sort(w_old.mean(axis=1), axis=1)
    wa = wactual  # the scorer's `actual` is already a share of capacity
    c_new = float(own_pinball(actual=wa, quantiles=ws_served, levels=LEVELS).mean())
    c_old = float(own_pinball(actual=wa, quantiles=wc_served, levels=LEVELS).mean())
    emit(
        lines,
        f"wind: own CRPS of the served forecasts: WS20 {c_new:.6f} (scorer 4.361575), WC20 {c_old:.6f} "
        f"(scorer 4.362316); difference {c_new - c_old:+.6f} (scorer {PAGE_WS20_WC20[0]:+.6f})",
    )
    result_w = own_contrast_interval(
        new=w_new,
        old=w_old,
        actual=wa,
        block=wblock,
        generator=generator,
        seed_draws=600,
        block_draws_per_seed_draw=40,
        paired_seeds=True,
    )
    for name in ("blocks only", "joint", "joint, seed deviation inflated"):
        emit(
            lines,
            f"wind WS20 - WC20, {name}: point {result_w['point']:+.6f}, one-sided 95% "
            f"[{result_w[name + ' L']:+.4f}, {result_w[name + ' U']:+.4f}] (scorer [{PAGE_WS20_WC20[1]:+.4f}, {PAGE_WS20_WC20[2]:+.4f}])",
        )
    s_ok = abs(result["point"] - PAGE_PM30_C30[0]) < 5e-5
    w_ok = abs(result_w["point"] - PAGE_WS20_WC20[0]) < 5e-5
    infl_s = (
        result["joint, seed deviation inflated" + " L"],
        result["joint, seed deviation inflated" + " U"],
    )
    infl_w = (
        result_w["joint, seed deviation inflated" + " L"],
        result_w["joint, seed deviation inflated" + " U"],
    )
    emit(
        lines,
        f"FINDING 1: the independent points {'agree' if s_ok and w_ok else 'DISAGREE'} with the scorer's "
        f"(solar {result['point']:+.4f}, wind {result_w['point']:+.4f}); with the scorer's inflation convention the "
        f"intervals are solar [{infl_s[0]:+.4f}, {infl_s[1]:+.4f}] and wind [{infl_w[0]:+.4f}, {infl_w[1]:+.4f}] "
        f"({'unchanged' if s_ok and w_ok else 'CHANGED'} relative to the page, to the precision of 600 seed draws). "
        f"{time.time() - started:.0f} s",
    )


# ---------------------------------------------------------------------------------------------
# Item 2: own R_edge and signed edge means per arm
# ---------------------------------------------------------------------------------------------


def edge_line(cell: dict, key: str) -> str:
    """Return one cell's R_edge, its interval, and the signed mean H at each edge."""
    edges = ", ".join(
        f"{m // 60:02d}:{m % 60:02d} {v:+.3f}"
        for m, v in zip(cell["edge_minutes"], cell["edge_mean_dH"], strict=True)
    )
    return (
        f"{key}: R_edge {cell['R_delta_edge']:+.3f} [{cell['R_delta_edge_lo']:+.3f}, "
        f"{cell['R_delta_edge_hi']:+.3f}]; signed mean H at edges {edges}; "
        f"mean |signed edge mean| {np.mean(np.abs(cell['edge_mean_dH'])):.3f}"
    )


def item2(lines: list[str]) -> None:
    """Print each arm's own R_edge and its signed edge means at each edge clock time."""
    emit(lines, "## Item 2. Each arm's own R_edge and signed edge means (audit)")
    frames = solar_frames()
    own = {}
    for arm in ("C30", "IX30", "PMw10", "PM30", "IX"):
        own[arm] = gate.paired_gate(
            new=frames[arm],
            ref=zero_of(frames[arm]),
            halves=None,
            solar=True,
            label=f"audit own {arm}",
        )
    for key in own["C30"]:
        emit(lines, f"-- {key}")
        for arm in own:
            emit(lines, f"{arm:6s} {edge_line(own[arm][key], key)}")
    emit(lines, "")
    emit(lines, "Order by own R_edge (largest = steps most), per cell:")
    for key in own["C30"]:
        order = sorted(("C30", "IX30", "PMw10", "PM30"), key=lambda a: -own[a][key]["R_delta_edge"])  # ty: ignore[unsupported-operator]
        emit(
            lines, f"{key}: " + " > ".join(f"{a} {own[a][key]['R_delta_edge']:+.3f}" for a in order)
        )
    ix30 = {k: v["R_delta_edge"] for k, v in own["IX30"].items()}
    pm30 = {k: v["R_delta_edge"] for k, v in own["PM30"].items()}
    more = [k for k in ix30 if pm30[k] > ix30[k]]  # ty: ignore[unsupported-operator]
    emit(
        lines,
        f"FINDING 2: IX30's own R_edge {', '.join(f'{k} {v:+.3f}' for k, v in ix30.items())}; PM30 steps more "
        f"than IX30 on its own R_edge in {len(more)} of 6 cells ({', '.join(more) or 'none'}). Page's PM30 values "
        "(+0.540, +0.505, +1.082, +1.007, -0.701, -1.224 in the 3h/6h order q05 q50 q95 as printed) "
        f"{'unchanged' if abs(pm30['q05 3h'] - 0.540) < 5e-4 else 'CHANGED'}.",  # ty: ignore[unsupported-operator]
    )


# ---------------------------------------------------------------------------------------------
# Item 3: interpolation against the daylight training-row rule; S2 against the scored gate
# ---------------------------------------------------------------------------------------------


def seed_frames(arm: str):
    """Yield each seed's served forecast of an arm."""
    for seed in score.seeds_of(arm):
        yield score.served(arm=arm, seeds=(seed,), smoke=False)


def pair_with_terms(*, a: str, b: str, frames: dict[str, pl.DataFrame], lines: list[str]) -> dict:
    """Run the scorer's paired gate of arm a against arm b, with permutation seed terms."""
    started = time.time()
    seeds_a, seeds_b = score.seeds_of(a), score.seeds_of(b)
    knots = gate.seed_knots(frames=(f for arm in (a, b) for f in seed_frames(arm)), solar=True)
    joint = gate.permutation_terms(
        knots=knots,
        groups=[np.arange(len(seeds_a)), np.arange(len(seeds_a), len(seeds_a) + len(seeds_b))],
    )
    emit(
        lines,
        f"{a} against {b}: T = {joint.multiplier:.3f} over {gate.PERMUTATION_SPLITS} matched splits "
        f"({len(seeds_a)} and {len(seeds_b)} seeds); fallbacks: {'; '.join(joint.fallbacks) or 'none'}; "
        f"{time.time() - started:.0f} s",
    )
    return gate.paired_gate(
        new=frames[a],
        ref=frames[b],
        halves=None,
        solar=True,
        label=f"audit {a} {b}",
        seed_terms=joint.terms,
    )


def item3(lines: list[str]) -> None:
    """Separate interpolation from the daylight rule, and compare phase S2 with the scored gate."""
    emit(
        lines,
        "## Item 3. Interpolation against the daylight training-row rule (audit, decides nothing)",
    )
    frames = solar_frames()
    results = {}
    for a, b in (("PMw10", "IX30"), ("PM30", "PMw10")):
        emit(
            lines, f"### {a} against {b}, paired step gate with the scorer's statistics and floors"
        )
        results[(a, b)] = pair_with_terms(a=a, b=b, frames=frames, lines=lines)
        score.print_paired(cells=results[(a, b)])
        for key, cell in results[(a, b)].items():
            emit(
                lines,
                f"{key}: R_delta {cell['R_delta_edge']:+.3f} (floor {cell['floor']:.3f}), largest |edge mean| "
                f"{cell['largest_abs_edge_mean_dH']:.3f} (edge floor {cell['edge_floor']:.3f}); passes {cell['passes']}",
            )
    # Additivity of the signed edge means: PM30 - IX30 = (PM30 - PMw10) + (PMw10 - IX30).
    total = gate.paired_gate(
        new=frames["PM30"], ref=frames["IX30"], halves=None, solar=True, label="audit PM30 IX30"
    )
    emit(
        lines,
        "### Signed mean dH at the edges is linear in the forecast, so PM30-IX30 = (PM30-PMw10) + (PMw10-IX30) on shared knots",
    )
    for key in total:
        t = np.array(total[key]["edge_mean_dH"])
        p = np.array(results[("PM30", "PMw10")][key]["edge_mean_dH"])
        w = np.array(results[("PMw10", "IX30")][key]["edge_mean_dH"])
        emit(
            lines,
            f"{key}: PM30-IX30 {np.round(t, 3).tolist()}; PM30-PMw10 (daylight rule) {np.round(p, 3).tolist()}; "
            f"PMw10-IX30 (interpolation) {np.round(w, 3).tolist()}; sum {np.round(p + w, 3).tolist()}",
        )
    emit(lines, "")
    emit(
        lines,
        "### Phase S2 against the scored gate: stored-file decomposition of the q05 and q95 3-hourly disagreement",
    )
    work = paths.DATA_DIR / "score_work"
    s2 = {
        n: pl.read_parquet(work / f"predict_only_{n}.parquet")
        for n in ("IX3_PM", "IX3_PMw", "I10_PM")
    }
    ix, ix30 = frames["IX"], frames["IX30"]
    pairs = [
        (
            "IX3_PM",
            s2["IX3_PM"],
            "IX stored",
            ix,
            "S2 as run (same networks, new inputs, stored 3-seed reference)",
        ),
        ("IX3_PM", s2["IX3_PM"], "IX30", ix30, "S2's forecast against the 30-seed IX30 reference"),
        (
            "IX30",
            ix30,
            "IX stored",
            ix,
            "retrained arm IX recipe against the stored file (null: same inputs)",
        ),
        ("PM30", frames["PM30"], "IX stored", ix, "scored PM30 against the stored 3-seed file"),
        ("PM30", frames["PM30"], "IX30", ix30, "the scored gate's pair"),
        (
            "PM30",
            frames["PM30"],
            "IX3_PM",
            s2["IX3_PM"],
            "retrained on PM inputs against stored IX networks fed PM inputs",
        ),
        (
            "PMw10",
            frames["PMw10"],
            "IX stored",
            ix,
            "PM inputs and window rule, retrained, against stored file",
        ),
        (
            "PMw10",
            frames["PMw10"],
            "IX30",
            ix30,
            "PM inputs and window rule, retrained, against IX30",
        ),
        (
            "I10_PM",
            s2["I10_PM"],
            "IX stored",
            ix,
            "arm I networks (ten) fed PM inputs against stored file",
        ),
        ("I10_PM", s2["I10_PM"], "IX30", ix30, "arm I networks (ten) fed PM inputs against IX30"),
        (
            "IX3_PMw",
            s2["IX3_PMw"],
            "IX3_PM",
            s2["IX3_PM"],
            "S2 window-rule flags against S2 midpoint flags (same networks)",
        ),
    ]
    table = {}
    for na, fa, nb, fb, why in pairs:
        report = gate.paired_gate(
            new=fa, ref=fb, halves=None, solar=True, label=f"audit s2 {na} {nb}"
        )
        table[(na, nb)] = report
        emit(lines, f"-- {na} minus {nb}: {why}")
        for key in ("q05 3h", "q50 3h", "q95 3h"):
            c = report[key]
            emit(
                lines,
                f"   {key}: R_delta {c['R_delta_edge']:+.3f} [{c['R_delta_edge_lo']:+.3f}, {c['R_delta_edge_hi']:+.3f}], "
                f"edge means {', '.join(f'{m // 60:02d}h {v:+.3f}' for m, v in zip(c['edge_minutes'], c['edge_mean_dH'], strict=True))}",  # ty: ignore[invalid-argument-type]
            )
    s2_q05 = table[("IX3_PM", "IX stored")]["q05 3h"]["R_delta_edge"]
    sc_q05 = table[("PM30", "IX30")]["q05 3h"]["R_delta_edge"]
    null = table[("IX30", "IX stored")]["q05 3h"]["R_delta_edge"]
    emit(
        lines,
        f"FINDING 3: see sections above. S2 reproduces {s2_q05:+.3f} (page -0.276) and the scored pair {sc_q05:+.3f} "
        f"(page +0.414); the IX30-against-stored null is {null:+.3f}. Interpretation is written after reading these numbers.",
    )


# ---------------------------------------------------------------------------------------------
# Item 4: leave one farm out
# ---------------------------------------------------------------------------------------------


def parse_gate_terms() -> dict[str, gate.SeedTerms]:
    """Return the printed seed terms of the scorer's PM30 against IX30 gate, from its report."""
    text = SCORE_REPORT.read_text()
    section = text.split("## Paired step gate", 1)[1].split("\n## ", 1)[0]
    pattern = re.compile(
        r"^(q\d\d \dh): R_delta_edge .*?seed term ([0-9.]+)\); largest .*?edge seed term ([0-9.]+)\)",
        re.MULTILINE,
    )
    return {
        m[1]: gate.SeedTerms(r=float(m[2]), edge=float(m[3])) for m in pattern.finditer(section)
    }


def lofo_contrast(
    *, new, old, scoring, counts, rows, labels, generator, draws, resamples, title, lines
):
    """Print a contrast with each farm dropped in turn (point, interval, change from the full set)."""
    ids = rows["time_series_id"].to_numpy()
    base_mask = scoring.masks.copy()
    results = {}
    for name, drop in [
        ("all farms", None),
        *[(labels[int(t)], int(t)) for t in sorted(set(ids.tolist()))],
    ]:
        masks = base_mask.copy()
        if drop is not None:
            masks[:, ids == drop] = False
        scoring_k = score.Scoring(
            actual=scoring.actual, block=scoring.block, n_blocks=scoring.n_blocks, masks=masks
        )
        counts_k = score.counts_of(scoring_k)
        full, sums = score.draw_difference(
            new=new, old=old, scoring=scoring_k, draws=draws, paired=True, generator=generator
        )
        values = score.resample(
            full=full,
            sums=sums,
            counts=counts_k,
            n_seeds=new.shape[1],
            resamples=resamples,
            generator=generator,
        )
        table = score.contrast_table(
            full=full, values=values, counts=counts_k, low=5.0, high=95.0
        ).row(0, named=True)
        results[name] = table
        emit(
            lines,
            f"{title}: drop {name}: rows {int(counts_k[0].sum()):,}, point {table['point']:+.5f}, "
            f"one-sided 95% [{table['lower']:+.4f}, {table['upper']:+.4f}]",
        )
    ref = results["all farms"]
    worst = max(
        (k for k in results if k != "all farms"),
        key=lambda k: abs(results[k]["point"] - ref["point"]),
    )
    flips = [k for k in results if k != "all farms" and (results[k]["upper"] >= score.MARGIN)]
    emit(
        lines,
        f"{title}: worst change of the point when one farm is dropped: {worst}, "
        f"{results[worst]['point'] - ref['point']:+.5f} (to {results[worst]['point']:+.5f}); "
        f"upper end ranges {min(r['upper'] for r in results.values()):+.4f} to {max(r['upper'] for r in results.values()):+.4f}; "
        f"drops with U >= M = 0.03: {flips or 'none'}; sign of the point flips: "
        f"{[k for k in results if results[k]['point'] * ref['point'] < 0] or 'none'}",
    )
    return results


def item4(lines: list[str]) -> None:
    """Leave each farm out in turn for the two deciding contrasts and the solar gate cells."""
    emit(lines, "## Item 4. Trigger 4: leave one farm out (audit)")
    emit(
        lines,
        "Intervals here use 300 seed draws and 40,000 resamples (the scorer used 2,000 draws); compare each drop with the 'all farms' line of the same run, not with the page's third decimal.",
    )
    generator = np.random.default_rng(4_745)
    frames, rows, scoring, counts, cubes = solar_world(arms=("PM30", "C30"))
    labels = solar_labels()
    lofo_contrast(
        new=cubes["PM30"],
        old=cubes["C30"],
        scoring=scoring,
        counts=counts,
        rows=rows,
        labels=labels,
        generator=generator,
        draws=300,
        resamples=40_000,
        title="solar PM30 - C30 overall CRPS",
        lines=lines,
    )
    del cubes
    # Per-farm score of each arm, for context.
    ids = rows["time_series_id"].to_numpy()
    for t in sorted(set(ids.tolist())):
        m = ids == t
        emit(
            lines,
            f"solar {labels[int(t)]}: rows {int(m.sum()):,}; mean CRPS PM30 {float(rows['score_PM30'].filter(pl.Series(m)).mean()):.4f}, "
            f"C30 {float(rows['score_C30'].filter(pl.Series(m)).mean()):.4f}, difference {float((rows['score_PM30'].filter(pl.Series(m)) - rows['score_C30'].filter(pl.Series(m))).mean()):+.4f}",
        )
    emit(lines, "")
    # Gate cells.
    terms = parse_gate_terms()
    emit(
        lines,
        f"Solar gate, PM30 against IX30, seed terms taken from the scorer's report (3 decimals): {len(terms)} cells",
    )
    full = gate.paired_gate(
        new=frames["PM30"],
        ref=frames["IX30"],
        halves=None,
        solar=True,
        label="audit lofo full",
        seed_terms=terms,
    )
    for key, c in full.items():
        emit(
            lines,
            f"all farms {key}: R_delta {c['R_delta_edge']:+.3f}, floor {c['floor']:.3f}; largest edge mean {c['largest_abs_edge_mean_dH']:.3f}, edge floor {c['edge_floor']:.3f}; passes {c['passes']}",
        )
    changes = []
    for t in sorted(set(ids.tolist())):
        sub_new = frames["PM30"].filter(pl.col("time_series_id").cast(pl.Int32) != int(t))
        sub_ref = frames["IX30"].filter(pl.col("time_series_id").cast(pl.Int32) != int(t))
        rep = gate.paired_gate(
            new=sub_new,
            ref=sub_ref,
            halves=None,
            solar=True,
            label=f"audit lofo {t}",
            seed_terms=terms,
        )
        for key, c in rep.items():
            d_r = c["R_delta_edge"] - full[key]["R_delta_edge"]  # ty: ignore[unsupported-operator]
            d_e = c["largest_abs_edge_mean_dH"] - full[key]["largest_abs_edge_mean_dH"]  # ty: ignore[unsupported-operator]
            flipped = c["passes"] != full[key]["passes"]
            changes.append((abs(d_r), labels[int(t)], key, d_r, d_e, flipped, c["passes"]))
            emit(
                lines,
                f"drop {labels[int(t)]} {key}: R_delta {c['R_delta_edge']:+.3f} ({d_r:+.3f}), floor {c['floor']:.3f}; "
                f"largest edge mean {c['largest_abs_edge_mean_dH']:.3f} ({d_e:+.3f}), edge floor {c['edge_floor']:.3f}; passes {c['passes']}"
                + ("  <-- pass status flips" if flipped else ""),
            )
    worst = max(changes)
    flips = [(c[1], c[2]) for c in changes if c[5]]
    emit(
        lines,
        f"gate: worst change of R_delta {worst[3]:+.3f} (drop {worst[1]}, {worst[2]}); pass status flips: {flips or 'none'}; "
        f"failing cells when each farm is dropped: "
        + "; ".join(
            f"{labels[int(t)]}: {[k for k in full if not next(c for c in changes if c[1] == labels[int(t)] and c[2] == k)[6]]}"
            for t in sorted(set(ids.tolist()))
        ),
    )
    emit(lines, "")
    del frames, rows, scoring, counts
    wf, wrows, wscoring, wcounts, wcubes = wind_world()
    wl = wind_labels()
    lofo_contrast(
        new=wcubes["WS20"],
        old=wcubes["WC20"],
        scoring=wscoring,
        counts=wcounts,
        rows=wrows,
        labels=wl,
        generator=generator,
        draws=300,
        resamples=40_000,
        title="wind WS20 - WC20 overall CRPS",
        lines=lines,
    )
    emit(lines, "FINDING 4: see the 'worst change' lines above for the two contrasts and the gate.")


# ---------------------------------------------------------------------------------------------
# Item 5: interval width against experiments 742 and 743
# ---------------------------------------------------------------------------------------------


def block_interval(
    *,
    difference: np.ndarray,
    block: np.ndarray,
    generator: np.random.Generator,
    resamples: int = 40_000,
):
    """Return the point and the one-sided 95% ends of a mean row difference, blocks resampled."""
    n_blocks = int(block.max()) + 1
    sums = np.bincount(block, weights=difference, minlength=n_blocks)
    counts = np.bincount(block, minlength=n_blocks).astype(np.float64)
    drawn = generator.integers(0, n_blocks, size=(resamples, n_blocks))
    w = np.zeros((resamples, n_blocks))
    np.add.at(w, (np.arange(resamples)[:, None], drawn), 1.0)
    values = (w @ sums) / (w @ counts)
    point = float(sums.sum() / counts.sum())
    mean = float(values.mean())
    return (
        point,
        point - (mean - float(np.percentile(values, 5))),
        point + (float(np.percentile(values, 95)) - mean),
    )


def item5(lines: list[str]) -> None:
    """Compare the deciding contrast's interval width with experiments 742's and 743's."""
    emit(
        lines,
        "## Item 5. Trigger 6: interval width against experiments 742 and 743 on the same rows (audit)",
    )
    e742_dir = next(paths.DATA_DIR.parent.glob("00742-*"))
    e743_dir = next(paths.DATA_DIR.parent.glob("00743-*"))
    emit(
        lines,
        "Experiments 742 and 743 stored served exports (export/<arm>/solar.parquet) and no `experiment_store` prediction manifest, "
        "so `read_predictions` has nothing to read; the exports are read directly.",
    )
    frames = solar_frames(arms=("PM30", "C30"))
    others = {
        "I742": pl.read_parquet(e742_dir / "export" / "I" / "solar.parquet"),
        "IX": frames["IX"],
        "S666": frames["S666"],
        "S743": pl.read_parquet(e743_dir / "export" / "S" / "solar.parquet"),
        "I10_743": pl.read_parquet(e743_dir / "export" / "I10" / "solar.parquet"),
    }
    base_rows = score.solar_rows(frames={k: frames[k] for k in ("PM30", "C30")}, smoke=False)
    emit(lines, f"745's headline rows (PM30 and C30 only): {base_rows.height:,}")
    flags = export.daylight_flags(
        folder=paths.solar_inputs_dir(inputs="PM"), column="daylight"
    ).with_columns(pl.col("time_series_id").cast(pl.Int8))
    # Rows for experiments 742's and 743's own definition (the window-rule daylight rows).
    all_frames = {"PM30": frames["PM30"], **others}
    rows = (
        e742.scored_rows(
            reference=frames["C30"],
            arms=all_frames,
            flags=flags,
            refits=sorted(set(old_fit.REFITS)),
        )
        .filter(pl.col("headline"))
        .rename({"14-day block": "block"})
    )
    emit(
        lines,
        f"745's headline rows that every compared stored file also covers: {rows.height:,}"
        + (
            " (the same rows)"
            if rows.height == base_rows.height
            else f" (DIFFERENT from {base_rows.height:,}: row sets differ)"
        ),
    )
    # What 742 and 743 scored, for the record.
    emit(
        lines,
        "Row counts the 742 and 743 pages score: 502,266 headline rows (window-rule daylight rows incl. half-hours with the sun just below the horizon); "
        "745's rows are the sun-above-horizon half-hours (434,600).",
    )
    block = np.unique(rows["block"].to_numpy(), return_inverse=True)[1]
    generator = np.random.default_rng(5_745)
    pairs = [
        ("745 PM30 - C30 (30 seeds each, served forecasts)", "score_PM30", "score_ref"),
        ("742 arm I - 666 (3 seeds)", "score_I742", "score_S666"),
        ("742 arm IX - 666 (3 seeds)", "score_IX", "score_S666"),
        ("743 arm S - I10 (10 seeds)", "score_S743", "score_I10_743"),
        ("745 PM30 - 742 arm IX (the gate's pair)", "score_PM30", "score_IX"),
    ]
    out = {}
    for title, a, b in pairs:
        diff = (rows[a] - rows[b]).to_numpy()
        point, lo, hi = block_interval(difference=diff, block=block, generator=generator)
        out[title] = (point, lo, hi)
        emit(
            lines,
            f"{title}: point {point:+.4f}, block-only one-sided 95% [{lo:+.4f}, {hi:+.4f}], width {hi - lo:.4f}",
        )
    w745 = out[pairs[0][0]]
    emit(
        lines,
        f"scorer's published interval of 745's PM30 - C30 (blocks and seeds, 30 seeds): [{PAGE_PM30_C30[1]:+.4f}, {PAGE_PM30_C30[2]:+.4f}], width {PAGE_PM30_C30[2] - PAGE_PM30_C30[1]:.4f}",
    )
    for title in list(out)[1:]:
        r = (w745[2] - w745[1]) / (out[title][2] - out[title][1])
        emit(
            lines,
            f"width ratio, 745 PM30 - C30 over [{title}] at the same level and rows (block-only): {r:.2f}",
        )
    # The pages' own published intervals.
    emit(
        lines,
        "Published widths (not at one level): 742 arm I all rows [-0.0289, +0.0324] and arm IX [-0.0515, +0.0327] at 99.861% two-sided with blocks only (3 seeds, retraining noise left out); "
        "743 arm S - I10 [-0.0383, +0.0820] with seeds resampled and [-0.0096, +0.0325] with blocks only, Bonferroni level.",
    )
    p742 = 0.0324 + 0.0289
    p742x = 0.0327 + 0.0515
    p743 = 0.0820 + 0.0383
    p743b = 0.0325 + 0.0096
    emit(
        lines,
        f"published width ratios, 745 scorer's {PAGE_PM30_C30[2] - PAGE_PM30_C30[1]:.4f} over 742 I {p742:.4f}: {(PAGE_PM30_C30[2] - PAGE_PM30_C30[1]) / p742:.2f}; "
        f"over 742 IX {p742x:.4f}: {(PAGE_PM30_C30[2] - PAGE_PM30_C30[1]) / p742x:.2f}; over 743 with seeds {p743:.4f}: {(PAGE_PM30_C30[2] - PAGE_PM30_C30[1]) / p743:.2f}; over 743 blocks only {p743b:.4f}: {(PAGE_PM30_C30[2] - PAGE_PM30_C30[1]) / p743b:.2f}",
    )
    emit(
        lines,
        "FINDING 5: see the width ratios above; the page's levels differ (745 one-sided 95%; 742 and 743 99.8%+ two-sided), which alone widens 742's and 743's intervals by about a factor of 1.7 to 2.",
    )


# ---------------------------------------------------------------------------------------------
# Item 6: median minus mean per site
# ---------------------------------------------------------------------------------------------


def item6(lines: list[str]) -> None:
    """Print each arm's median minus approximate mean per farm, in points of capacity."""
    emit(
        lines,
        "## Item 6. Median minus mean per site, mean approximated from the 11 quantiles (audit)",
    )
    emit(
        lines,
        "The mean is the integral of the piecewise-linear quantile function through the 11 levels, held flat below q01 and above q99 (2% of the mass), so it is approximate in the tails.",
    )
    for tech in ("solar", "wind"):
        if tech == "solar":
            frames, rows, scoring, counts, cubes = solar_world(
                arms=("PM30", "C30", "PMw10", "IX30")
            )
            labels = solar_labels()
        else:
            frames, rows, scoring, counts, cubes = wind_world()
            labels = wind_labels()
        ids = rows["time_series_id"].to_numpy()
        for arm, cube in cubes.items():
            served = np.sort(cube.mean(axis=1), axis=1)
            diff = 100.0 * (served[:, 5] - mean_of_quantile_function(served))
            parts = []
            for t in sorted(set(ids.tolist())):
                m = ids == t
                parts.append(f"{labels[int(t)]} {diff[m].mean():+.3f}")
            emit(
                lines,
                f"{tech} {arm}: median minus mean (points of capacity), all rows {diff.mean():+.3f}; per site: {', '.join(parts)}; "
                f"largest |per-site mean| {max(abs(float(diff[ids == t].mean())) for t in set(ids.tolist())):.3f}",
            )
        del cubes
    emit(
        lines,
        "FINDING 6: see the per-site lines; a spread that shifts the forecast would show as an arm-specific, same-sign offset.",
    )


# ---------------------------------------------------------------------------------------------
# Item 7: training-row subset claim and the night clamp
# ---------------------------------------------------------------------------------------------


def item7(lines: list[str]) -> None:
    """Verify the training-row subset claim for the 2026-02-01 refit and the night clamp."""
    import e00745_solar_fit as sfit

    emit(lines, "## Item 7. Training-row subset claim and the night clamp (audit)")
    names = pv_sites()["site"].to_list()
    refit = datetime(2026, 2, 1, tzinfo=UTC)
    cutoff = refit - timedelta(days=old_fit.REFIT_GAP_DAYS)
    arms = {
        "PM30": ("PM", "daylight"),
        "C30": ("C", "daylight"),
        "PMw10": ("PM", "daylight_window"),
        "IX30": ("IX", "daylight"),
    }
    train: dict[str, pl.DataFrame] = {}
    for arm, (inputs, column) in arms.items():
        frame = sfit.load_rows(
            inputs=paths.solar_inputs_dir(inputs=inputs),  # ty: ignore[invalid-argument-type]
            sites=names,
            daylight=column,
            init_from=None,
            init_to=None,
        )
        t = frame.filter(
            (pl.col("time") < cutoff) & (pl.col("init_time") < refit) & pl.col("actual").is_finite()
        ).select("series", "init_time", "time")
        train[arm] = t
        history = json.loads(
            next(
                f
                for f in sorted(paths.fit_dir(arm=arm).glob("refit=2026-02-01_seed=*.json"))
                if "stamp" not in f.name
            ).read_text()
        )
        emit(
            lines,
            f"{arm}: rebuilt training rows {t.height:,}; stored fit history train_rows {history['train_rows']:,}; match {t.height == history['train_rows']}",
        )
    pm = train["PM30"]
    for arm in ("C30", "PMw10", "IX30"):
        missing = pm.join(train[arm], on=["series", "init_time", "time"], how="anti").height
        extra = train[arm].height - pm.height + missing
        emit(
            lines,
            f"PM30 rows not in {arm}'s training rows: {missing:,} (strict subset: {missing == 0 and train[arm].height > pm.height}); {arm} has {extra:,} rows PM30 lacks",
        )
    emit(lines, "")
    frames = solar_frames(arms=("PM30", "C30", "PMw10", "IX30"))
    rows = score.solar_rows(frames=frames, smoke=False).sort(KEYS)
    night = e742_export.night_mask(
        frame=rows.select(pl.col("time_series_id").cast(pl.Int32), "valid_time")
    )
    emit(
        lines,
        f"headline rows {rows.height:,}; rows where the night rule (sun not above the horizon at the half-hour's midpoint) is True: {int(night.sum()):,}",
    )
    for arm, (inputs, column) in arms.items():
        flags = export.daylight_flags(
            folder=paths.solar_inputs_dir(inputs=inputs),  # ty: ignore[invalid-argument-type]
            column=column,
        ).with_columns(pl.col("time_series_id").cast(pl.Int8))
        joined = rows.select("time_series_id", "nwp_init_time", "valid_time").join(
            flags.rename({"daylight": "flag"}),
            on=["time_series_id", "nwp_init_time", "valid_time"],
            how="left",
        )
        dark = int((~joined["flag"].fill_null(False)).sum())
        emit(
            lines,
            f"{arm}: headline rows its own daylight flag leaves dark (served as zero by `served_solar`): {dark:,}; night clamp rows among the scored rows: {int(night.sum()):,}",
        )
        zero = int(
            (
                frames[arm].join(
                    rows.select("time_series_id", "nwp_init_time", "valid_time").with_columns(
                        pl.col("time_series_id").cast(pl.Int8)
                    ),
                    on=["time_series_id", "nwp_init_time", "valid_time"],
                    how="semi",
                )["q50"]
                == 0
            ).sum()
        )
        emit(lines, f"{arm}: served rows with q50 exactly 0 among headline rows: {zero:,}")
    emit(lines, "FINDING 7: see the lines above.")


# ---------------------------------------------------------------------------------------------
# Item 8: R_edge and Ef_K_edge against the seed count
# ---------------------------------------------------------------------------------------------


def kink_numbers(
    *, frame: pl.DataFrame, technology: str, name: str
) -> dict[str, tuple[float, float]]:
    """Return (Ef_R_edge, Ef_K_edge) per band and regime of one served forecast."""
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"{name}.parquet"
    frame.write_parquet(path)
    source = kinks.Source(
        spec=str(path), truth=f"ground_truth_{technology}.parquet", solar=technology == "solar"
    )
    out = {}
    for band in kinks.BANDS:
        knots, _ = kinks.load_knots(source=source, band=band)
        cells = kinks.cell_sums(knots=knots)
        for regime in gate.REGIMES:
            profile = kinks.bootstrap_profiles(
                cells=cells,
                regime=regime,
                generator=gate.generator_for(f"audit {name} {band} {regime}"),
            )
            s = kinks.summarise(profile=profile)
            out[f"{band} {regime}"] = (float(s["Ef_R_edge"]), float(s["Ef_K_edge"]))  # ty: ignore[invalid-argument-type]
    path.unlink()
    return out


def item8(lines: list[str]) -> None:
    """Print R_edge and Ef_K_edge of the k-seed served forecast for k = 5, 10, 20, 30."""
    emit(lines, "## Item 8. R_edge and Ef_K_edge against the seed count (audit)")
    emit(
        lines,
        "Each k is the mean of three random subsets of k of the arm's seeds (drawn with default_rng(8745), without replacement); k equal to the arm's seed count has one subset.",
    )
    generator = np.random.default_rng(8_745)
    summary: dict[tuple[str, int], dict[str, list[tuple[float, float]]]] = {}
    for arm, ks in (
        ("PM30", (5, 10, 20, 30)),
        ("C30", (5, 10, 20, 30)),
        ("WS20", (5, 10, 20)),
        ("WC20", (5, 10, 20)),
    ):
        seeds = np.array(score.seeds_of(arm))
        technology = "wind" if arm.startswith("W") else "solar"
        for k in ks:
            n_sub = 1 if k >= len(seeds) else 3
            runs = []
            for i in range(n_sub):
                chosen = (
                    tuple(int(s) for s in sorted(generator.choice(seeds, size=k, replace=False)))
                    if k < len(seeds)
                    else tuple(int(s) for s in seeds)
                )
                frame = score.served(arm=arm, seeds=chosen, smoke=False)
                runs.append(
                    kink_numbers(frame=frame, technology=technology, name=f"{arm}_k{k}_{i}")
                )
            for key in runs[0]:
                vals = np.array([r[key] for r in runs])
                summary.setdefault((arm, k), {})[key] = [
                    (float(vals[:, 0].mean()), float(vals[:, 1].mean())),
                    (float(vals[:, 0].min()), float(vals[:, 0].max())),
                    (float(vals[:, 1].min()), float(vals[:, 1].max())),
                ]
            emit(lines, f"{arm} k={k}: done ({n_sub} subsets)")
    emit(lines, "")
    for arm in ("PM30", "C30", "WS20", "WC20"):
        emit(
            lines,
            f"### {arm}: R_edge (mean over subsets; min to max) and Ef_K_edge (same), points of capacity",
        )
        ks = sorted(k for a, k in summary if a == arm)
        for key in summary[(arm, ks[0])]:
            cell = " | ".join(
                f"k={k}: R {summary[(arm, k)][key][0][0]:+.3f} [{summary[(arm, k)][key][1][0]:+.3f}, {summary[(arm, k)][key][1][1]:+.3f}], "
                f"K {summary[(arm, k)][key][0][1]:+.3f} [{summary[(arm, k)][key][2][0]:+.3f}, {summary[(arm, k)][key][2][1]:+.3f}]"
                for k in ks
            )
            emit(lines, f"{key}: {cell}")
    emit(lines, "FINDING 8: see the per-k tables above.")


ITEMS = {1: item1, 2: item2, 3: item3, 4: item4, 5: item5, 6: item6, 7: item7, 8: item8}


FINDINGS: Final[dict[int, str]] = {
    1: (
        "Unchanged. The independent code reproduces the served CRPS of every arm to six decimals "
        "(PM30 3.103156, C30 3.114148, WS20 4.361575, WC20 4.362316) and the two contrasts' points "
        "(-0.010992 and -0.000741). Its one-sided 95% intervals, with seeds and 14-day blocks "
        "resampled jointly, are solar [-0.0259, +0.0030] ([-0.0261, +0.0032] with the scorer's "
        "sqrt(n/(n-1)) inflation) against the scorer's [-0.0254, +0.0025], and wind [-0.0058, +0.0045] "
        "([-0.0059, +0.0045] inflated) against [-0.0059, +0.0047]. With the seeds held fixed (blocks "
        "only) the solar interval is [-0.0172, -0.0047], which excludes zero: the retraining noise "
        "of 30 seeds is what moves the upper end above zero. The wind observation is the scorer's "
        "masked `actual` (experiment 210's idle mask), so the wind re-derivation is independent in "
        "the loss and the bootstrap only."
    ),
    2: (
        "Unchanged. PM30's own R_edge reproduces the page. IX30's own R_edge is q05 3h +0.306, "
        "q05 6h +0.477, q50 3h +0.956, q50 6h +1.203, q95 3h -0.787, q95 6h -1.194. PM30 steps more "
        "than IX30 in the three failing 3-hourly cells (by +0.234, +0.126, and +0.086) and at q05 "
        "6h (+0.028), and steps less at q50 6h and q95 6h. C30 steps 3 to 6 times more than either. "
        "PMw10 (interpolated inputs, window rule) has the largest own R_edge of the three "
        "interpolated arms in every cell except q50 6h, where IX30 does. The signed edge means "
        "share one pattern in every interpolated arm (positive at 06:00 UTC, negative at 12:00 and "
        "15:00, mostly) and are 2 to 6 times larger for C30."
    ),
    3: (
        "Audit only, nothing decided. With the scorer's statistics and floors (permutation seed "
        "terms: T = 6.57 for PMw10 against IX30, T = 3.55 for PM30 against PMw10), the "
        "interpolation step (PMw10 - IX30) fails 1 of 6 cells (q50 3h, on R_delta 0.308 against "
        "0.155) and the daylight-rule step (PM30 - PMw10) fails 2 of 6 (q50 3h, R_delta 0.291 "
        "against 0.291, and q95 3h, edge mean 0.384 against 0.325); the q05 3h cell passes on both "
        "halves although PM30 - IX30 fails it on the edge mean (0.440 against 0.299). Signed edge "
        "means add exactly (PM30-IX30 = PM30-PMw10 + PMw10-IX30), so the q05 3h 15:00 UTC edge mean "
        "-0.440 splits into -0.335 (interpolation) and -0.105 (daylight rule), and the q95 3h "
        "09:00 UTC edge mean +0.376 into +0.191 and +0.185. PMw10 has 10 seeds, so these floors are "
        "wider than the scored gate's. Phase S2 against the scored gate: S2's edge means at q05 3h "
        "(+0.100, -0.259, -0.253, -0.330, -0.015) have the same signs and size as the scored gate's "
        "(-0.222, -0.221, -0.205, -0.440, +0.297) at 09:00 to 15:00 UTC, so the disagreement is in "
        "R_delta, a root-mean-square excess that retraining noise moves: the null pair of IX30 "
        "against the stored three-seed IX file (same recipe, same inputs) gives R_delta -0.335 "
        "[-0.825, +0.437] at q05 3h and +0.153 [-0.065, +0.248] at q95 3h, and S2's -0.276 "
        "[-0.721, +0.421] and the scored +0.414 both lie inside that noise at q05. At q95 3h, S2 "
        "(fixed networks) gives +0.166, retraining alone gives +0.153, and the scored pair gives "
        "+0.316, which fits retraining noise added to S2's input effect. Three further "
        "stored-file pairs support this (PM30 against IX3_PM +0.295, +0.318, +0.420; IX3_PM against "
        "IX30 +0.224, +0.361, +0.306). The stored files therefore explain the sign difference as "
        "retraining noise in R_delta at q05 3h, and the q95 gap as input effect plus retraining "
        "noise; they cannot say how much of the q95 gap is systematic. The page's statement that "
        "the cause is unexplained can be replaced by this account. Values on the page unchanged."
    ),
    4: (
        "Unchanged for solar, one flip to note for wind. Solar PM30 - C30: dropping any one farm "
        "leaves the point between -0.0102 and -0.0127 (worst change -0.0018 when farm C is "
        "dropped), no sign change, upper end +0.0013 to +0.0033, always below M = 0.03. Solar gate: "
        "the three failing 3-hourly cells fail with every farm dropped (worst change of R_delta "
        "+0.019, farm C, q05 3h); the one pass status that flips is q50 6h when farm D is dropped "
        "(largest edge mean 0.346 against its floor 0.344), so the failing set gains a cell by a "
        "margin of 0.002. Wind WS20 - WC20: the point (-0.0007) changes sign when farm A (+0.0015) "
        "or farm B (+0.0020) is dropped and is -0.0057 [-0.0121, +0.0004] when farm C is dropped; "
        "every upper end stays at or below +0.0092, under M, so the verdict does not change, but "
        "trigger 4's 'flips the sign' wording is met by a contrast that is indistinguishable from zero."
    ),
    5: (
        "Row sets: experiments 742 and 743 score 502,266 rows on their pages; read from their stored "
        "exports, all 434,600 of 745's headline rows are covered, so the comparison below uses 745's "
        "rows for every contrast. At the same level (one-sided 95%) with the seeds held fixed, the "
        "widths are 0.0126 for 745 PM30 - C30 (30 seeds), 0.0365 for 742's arm I - 666 (3 seeds), "
        "0.0495 for 742's arm IX - 666, and 0.0222 for 743's S - I10 (10 seeds): ratios 0.34, 0.25, "
        "0.56. The scorer's interval, which also resamples seeds, is 0.0278 wide: 0.76 of 742's "
        "arm I and 1.25 of 743's blocks-only width. No ratio is below 0.5 or above 2 when the "
        "scorer's interval is compared with the sister experiments' intervals at one level; the "
        "blocks-only ratios under 0.5 reflect 30 seeds against 3. The page-level widths differ in "
        "level (99.861% two-sided in 742) and the ratios there (0.23 to 0.66) are mostly that. "
        "Experiments 742 and 743 hold no `experiment_store` predictions, so `read_predictions` was "
        "not usable; their `export/<arm>/solar.parquet` files were read."
    ),
    6: (
        "Median minus approximate mean, points of capacity, all rows: solar PM30 +0.862, C30 "
        "+0.823, PMw10 +0.705, IX30 +0.903, each between +0.6 and +1.04 at every farm; wind WS20 "
        "-4.961 and WC20 -5.004 (farms -4.2 to -5.6). The offset is the same size and sign across "
        "arms of one technology (largest solar arm difference 0.2, wind 0.04), so no arm's spread "
        "shifts its median relative to the others. The mean is the integral of the 11-quantile "
        "function with flat tails, so the absolute sizes are approximate."
    ),
    7: (
        "Unchanged. The rebuilt 2026-02-01 training rows match the stored fit histories exactly: "
        "PM30 1,326,615; C30, PMw10, and IX30 1,758,589. PM30's rows are a strict subset of each "
        "other arm's (0 PM30 rows missing; the other arms have 431,974 more, the window-rule "
        "half-hours with the sun not above the horizon at the midpoint). Of the 434,600 scored "
        "rows none is a night row, and none is dark under any arm's own daylight flag, so the "
        "night clamp and the daylight flag zero no scored half-hour (1 C30 row and 76 PMw10 rows "
        "have q50 exactly 0 from the network itself)."
    ),
    8: (
        "Per-k tables follow in the item. R_edge and Ef_K_edge are flat in the seed count: for "
        "PM30 R_edge at q05 3h is +0.521, +0.530, +0.515, +0.540 and Ef_K_edge +0.465, +0.461, "
        "+0.458, +0.452 at k = 5, 10, 20, 30; the spread across subsets narrows with k but the "
        "mean does not trend, and the k = 30 values equal the page's. C30, WS20, and WC20 show the "
        "same flatness. The 20-seed advice therefore rests on CRPS only, and averaging seeds "
        "neither smooths nor sharpens the steps and corners."
    ),
}
"""One-line audit findings, written after reading each item's output."""


def main() -> None:
    """Run the requested items, or assemble the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--item", type=int, action="append", default=[])
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    if args.assemble:
        parts = []
        for i in sorted(ITEMS):
            path = WORK / f"item{i}.txt"
            if not path.exists():
                continue
            body = [ln for ln in path.read_text().splitlines() if not ln.startswith("FINDING")]
            parts.append("\n".join(body) + f"\nFINDING {i}: {FINDINGS[i]}\n")
        REPORT.write_text(
            "AUDIT REPORT, experiment 745 (audit computations; decide nothing)\n\n"
            + "\n".join(parts)
        )
        print(f"wrote {REPORT}")
        return
    for item in args.item:
        lines: list[str] = []
        started = time.time()
        ITEMS[item](lines)
        emit(lines, f"(item {item} took {time.time() - started:.0f} s)")
        finish(item=item, lines=lines)


if __name__ == "__main__":
    main()
    sys.exit(0)
