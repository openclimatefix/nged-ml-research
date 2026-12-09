# ruff: noqa: E402
"""Freeze R2's reproduction tolerance and the TA-against-PB margins from PM30's seed spread.

The script draws 2,000 sets of 30 seeds with replacement from experiment 745's 30 stored PM30
tables (seeds 100 to 129, refits 1 to 3, read-only). For each set it rebuilds the served forecast
as experiment 745's export does: the mean of the drawn seeds' quantiles level by level (a seed
drawn twice counts twice), sorted within the row, then zero where the PM inputs' daylight flag is
False or the sun is not above the horizon at the middle of the half-hour. Each set gives two
numbers:

- **CRPS**: the daylight CRPS (11 levels, points of the stored effective capacity) on part 1's
  434,600 headline rows (`scores/base_rows.parquet`).
- **B**: the believability share, in percent, of part 1's 477 eligible forecast-clear day-ahead
  farm-days (`scores/farm_days.parquet`): the share whose observed peak exceeds the largest q99 of
  the served forecast over the farm-day's day-ahead half-hours (lead 12 to 36 hours).

The standard deviation of each over the draws, times sqrt(30 / 29), is the seed spread of a
30-seed served forecast. The plan's frozen numbers follow:

- the reproduction tolerance of R2 against PM30's daylight CRPS: 4 sqrt(2) times the CRPS spread;
- the TA-against-PB margin in CRPS: the larger of 0.005 points and the reproduction tolerance;
- the TA-against-PB margin in B: the larger of 1.5 points and 4 sqrt(2) times B's spread;
- the stop threshold of the reproduction: 3 sqrt(2) times the CRPS spread, about 3 standard
  deviations of a 30-against-30 difference. R2 missing PM30 by more stops the run
  (`e00777_reproduce.py`), even though the looser reproduction tolerance would pass K5.

Before the draws, the all-seeds forecast must give part 1's PM30 daylight CRPS of 3.1032 (to 5e-4)
and its B of 6.7% (to 0.05 points), which checks the rebuild. The script writes
`review_markers/frozen_tolerances.json` atomically, claimed and stamped with this folder's code
and the hashes of every table it reads, behind the `tolerances` review marker. `--print-only`
computes and prints the numbers without the marker and writes nothing, not even a failure record.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<618, 666, 742, 745, 775, and 777 folders> \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_tolerances.py [--print-only]
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00742_export as e742_export
import e00745_common as e745_paths
import e00745_export as e745_export
import e00777_common as paths
import numpy as np
import polars as pl

e745_paths.require_attributes(
    required={
        e745_export: ("daylight_flags",),
        e742_export: ("night_mask",),
        common: ("RUN_TO_ORIGIN_HOURS", "QUANTILES", "LEVELS"),
    }
)

SEEDS: Final[tuple[int, ...]] = tuple(range(100, 130))
DRAWS: Final[int] = 2_000
RANDOM_SEED: Final[int] = 777
FACTOR: Final[float] = 4.0 * math.sqrt(2.0)
STOP_FACTOR: Final[float] = 3.0 * math.sqrt(2.0)
"""R2's run stops when R2 misses PM30 by more than 3 sqrt(2) CRPS spreads (about 3 seed sds)."""
CRPS_FLOOR: Final[float] = 0.005
B_FLOOR: Final[float] = 1.5
PM30_CRPS: Final[float] = 3.1032
PM30_B: Final[float] = 6.7
CRPS_CHECK: Final[float] = 5e-4
B_CHECK: Final[float] = 0.05
HEADLINE_ROWS: Final[int] = 434_600
FARM_DAYS: Final[int] = 477
DAY_AHEAD_DAYS: Final[tuple[float, float]] = (0.5, 1.5)
KEYS: Final[list[str]] = ["time_series_id", "valid_time", "nwp_init_time"]
FARM_DAY: Final[list[str]] = ["time_series_id", "nwp_init_time", "valid_date"]
OUTPUT: Final[Path] = paths.DATA_DIR / paths.FROZEN_TOLERANCES


@dataclass(frozen=True)
class Cube:
    """PM30's per-seed quantiles on every row a draw needs."""

    values: np.ndarray
    """(rows, levels, seeds) in MW, float32."""
    zero: np.ndarray
    """True where the served forecast is 0 (no daylight flag, or night)."""
    base_row: np.ndarray
    """The cube row of each headline row, in `base_rows` order."""
    capacity: np.ndarray
    actual: np.ndarray
    """The headline rows' observation as a fraction of the stored capacity (as stored)."""
    day_row: np.ndarray
    """The cube row of each day-ahead half-hour of a scored farm-day."""
    day_index: np.ndarray
    """The farm-day (0 to 476) of each entry of `day_row`."""
    obs_peak: np.ndarray
    """Each scored farm-day's observed peak in MW."""


def fit_files(folder: Path = paths.PM30_FIT_DIR) -> list[Path]:
    """Return an arm's 90 fit-layout tables (PM30's by default): refits 1 to 3, seeds 100 to 129."""
    return [folder / f"refit={r:%Y-%m-%d}_seed={s}.parquet" for r in paths.REFITS for s in SEEDS]


def read_fit(path: Path) -> pl.DataFrame:
    """Return one stored table in the scorer's key layout, with its origin and valid date."""
    return (
        pl.read_parquet(path)
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            nwp_init_time="init_time",
            seed="seed",
            **{q: pl.col(q).cast(pl.Float32) for q in common.QUANTILES},
        )
        .filter(pl.col("valid_time") < paths.HEADLINE_END)
    )


def build_cube(*, files: list[Path], base: pl.DataFrame, days: pl.DataFrame) -> Cube:
    """Return the per-seed quantiles on the headline rows and the scored farm-days' rows.

    Args:
        files: The per-seed table files.
        base: The headline rows.
        days: The scored farm-days.

    Returns:
        The cube of per-seed quantiles.

    Raises:
        AssertionError: If a headline row or a seed is missing, or the counts differ from the plan.
    """
    scored = days.filter(pl.col("eligible") & pl.col("clear")).sort(FARM_DAY)
    if base.height != HEADLINE_ROWS or scored.height != FARM_DAYS:
        msg = f"{base.height} headline rows and {scored.height} farm-days, not the plan's counts"
        raise AssertionError(msg)
    first = pl.concat([read_fit(f) for f in files if f.stem.endswith(f"seed={SEEDS[0]}")])
    lead = (
        pl.col("valid_time")
        - pl.col("nwp_init_time")
        - pl.duration(hours=common.RUN_TO_ORIGIN_HOURS)
    ).dt.total_minutes() / 1440.0
    day_ahead = (
        first.select(KEYS)
        .with_columns(valid_date=(pl.col("valid_time") - pl.duration(minutes=15)).dt.date())
        .filter((lead >= DAY_AHEAD_DAYS[0]) & (lead < DAY_AHEAD_DAYS[1]))
        .join(scored.select(FARM_DAY).with_row_index("day"), on=FARM_DAY, how="inner")
    )
    keys = (
        pl.concat([base.select(KEYS), day_ahead.select(KEYS)])
        .unique()
        .sort(KEYS)
        .with_row_index("row")
    )
    missing = keys.join(first.select(KEYS), on=KEYS, how="anti").height
    if missing:
        msg = f"{missing} needed rows have no PM30 forecast"
        raise AssertionError(msg)
    values = np.zeros((keys.height, len(common.QUANTILES), len(SEEDS)), dtype=np.float32)
    seen = np.zeros(len(SEEDS), dtype=int)
    for path in files:
        table = read_fit(path).join(keys, on=KEYS, how="inner")
        seed = int(table["seed"].unique().item())
        column = SEEDS.index(seed)
        values[table["row"].to_numpy(), :, column] = table.select(common.QUANTILES).to_numpy()
        seen[column] += table.height
    if (seen != keys.height).any():
        msg = f"a seed does not cover every needed row once: {seen.tolist()} of {keys.height}"
        raise AssertionError(msg)
    flags = e745_export.daylight_flags(folder=paths.PM_INPUTS_DIR, column="daylight").with_columns(
        pl.col("time_series_id").cast(pl.Int8)
    )
    flagged = keys.join(flags, on=KEYS, how="left").sort("row")
    if flagged["daylight"].null_count():
        msg = "a needed row has no daylight flag in the PM inputs"
        raise AssertionError(msg)
    night = e742_export.night_mask(frame=flagged)
    zero = ~flagged["daylight"].to_numpy() | night
    based = base.select(*KEYS, "capacity_mw", "actual").join(keys, on=KEYS, how="left")
    dayed = day_ahead.join(keys, on=KEYS, how="left")
    return Cube(
        values=values,
        zero=zero,
        base_row=based["row"].to_numpy(),
        capacity=based["capacity_mw"].to_numpy().astype(np.float64),
        actual=based["actual"].to_numpy().astype(np.float64),
        day_row=dayed["row"].to_numpy(),
        day_index=dayed["day"].to_numpy(),
        obs_peak=scored["obs_peak_mw"].to_numpy().astype(np.float64),
    )


def scores(*, cube: Cube, weights: np.ndarray) -> tuple[float, float]:
    """Return the served forecast's daylight CRPS (points) and B (percent) for seed weights."""
    served = np.sort(cube.values @ weights.astype(np.float32), axis=1).astype(np.float64)
    served[cube.zero] = 0.0
    rows = served[cube.base_row] / cube.capacity[:, None]
    d = cube.actual[:, None] - rows
    levels = np.asarray(common.LEVELS)
    crps = float((100.0 * np.maximum(levels * d, (levels - 1.0) * d)).mean())
    peak = np.full(len(cube.obs_peak), -np.inf)
    np.maximum.at(peak, cube.day_index, served[cube.day_row, -1])
    return crps, float(100.0 * (cube.obs_peak > peak).mean())


def tolerances(*, cube: Cube) -> dict[str, object]:
    """Return the all-seeds check, the draws' spreads, and the frozen tolerances."""
    n = len(SEEDS)
    crps_all, b_all = scores(cube=cube, weights=np.full(n, 1.0 / n))
    print(f"all 30 seeds: daylight CRPS {crps_all:.5f} (PM30 {PM30_CRPS}), B {b_all:.2f}%")
    if abs(crps_all - PM30_CRPS) > CRPS_CHECK or abs(b_all - PM30_B) > B_CHECK:
        msg = "the all-seeds forecast does not reproduce part 1's PM30 scores"
        raise AssertionError(msg)
    rng = np.random.default_rng(seed=RANDOM_SEED)
    crps_draws, b_draws = np.empty(DRAWS), np.empty(DRAWS)
    started = time.time()
    for k in range(DRAWS):
        counts = np.bincount(rng.integers(0, n, size=n), minlength=n)
        crps_draws[k], b_draws[k] = scores(cube=cube, weights=counts / n)
        if k == 9:
            print(f"10 draws in {time.time() - started:.1f} s", flush=True)
    inflate = math.sqrt(n / (n - 1))
    sd_crps = float(np.std(crps_draws, ddof=1)) * inflate
    sd_b = float(np.std(b_draws, ddof=1)) * inflate
    reproduction = FACTOR * sd_crps
    return {
        "seed_draws": DRAWS,
        "random_seed": RANDOM_SEED,
        "seeds": list(SEEDS),
        "headline_rows": HEADLINE_ROWS,
        "farm_days": FARM_DAYS,
        "all_seeds_crps": crps_all,
        "all_seeds_b_percent": b_all,
        "pm30_crps": PM30_CRPS,
        "draws_crps_mean": float(crps_draws.mean()),
        "draws_b_mean_percent": float(b_draws.mean()),
        "sd_crps": sd_crps,
        "sd_b_points": sd_b,
        "reproduction_tolerance_crps": reproduction,
        "ta_pb_margin_crps": max(CRPS_FLOOR, reproduction),
        "ta_pb_margin_b_points": max(B_FLOOR, FACTOR * sd_b),
        "reproduction_stop_crps": STOP_FACTOR * sd_crps,
        "draw_seconds": time.time() - started,
    }


def main() -> None:
    """Compute the tolerances; write them behind the marker, or print them only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    if paths.IS_SMOKE:
        parser.error("the tolerances read PM30's real tables; run without E00777_DATA_DIR")
    files = fit_files()
    stamp = ""
    if not args.print_only:
        paths.require_marker(phase="tolerances")
        stamp = e745_paths.code_stamp(
            scripts=[
                paths.CODE_DIR / "e00777_tolerances.py",
                paths.CODE_DIR / "e00777_common.py",
                Path(common.__file__),
                Path(e745_paths.__file__),
                Path(e745_export.__file__),
                Path(e742_export.__file__),
            ],
            options=f"draws={DRAWS} random_seed={RANDOM_SEED} inputs="
            + paths.inputs_digest(
                files=[*files, paths.E775_BASE_ROWS_PATH, paths.E775_FARM_DAYS_PATH]
            ),
        )
        if not paths.claim_outputs(outputs=[OUTPUT], stamp=stamp):
            print(f"{OUTPUT} exists with this stamp; kept", flush=True)
            return
    base = pl.read_parquet(paths.E775_BASE_ROWS_PATH)
    days = pl.read_parquet(paths.E775_FARM_DAYS_PATH)
    cube = build_cube(files=files, base=base, days=days)
    payload = tolerances(cube=cube)
    print(json.dumps(payload, indent=2), flush=True)
    if args.print_only:
        return
    paths.write_json(path=OUTPUT, payload=payload | {"stamp": stamp})
    paths.stamp_outputs(outputs=[OUTPUT], stamp=stamp)


if __name__ == "__main__":
    if "--print-only" in sys.argv:
        main()
    else:
        paths.guarded_main(main)
