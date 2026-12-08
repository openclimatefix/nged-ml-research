"""Experiment 751: per-row losses and block sums of arms O, R3L, and R3 (CPU).

The scorer streams one fold at a time. For each fold and arm it reads the forecasts of every seed at
NGED's 13 delivery levels (share of effective capacity, native 09:00 UTC origin), cuts each to the
scored window (the 672 half-hours from 12:00 UTC on the origin day, for 14 days), and relabels the
origin to 12:00 UTC, exactly as experiment 740's scorer does. Arm R3 is experiment 750's stored
forecasts (read only). The truth is experiment 740's `cleaned_truth`, built once and cached as
`scores/truth.parquet`.

Checks, each of which stops the run: every seed of every arm holds the same rows (an anti-join both
ways), no quantile is missing or non-finite, a row's origin lies in its fold's month, and every
selection row (valid time before `SELECTION_END`) comes from a fold of 2026-06 or earlier. A seed
whose quantiles are not sorted is counted, and every seed average is sorted before it is scored, as
production sorts its average.

Every loss is in points of effective capacity (percent of capacity). The CRPS is 2 times the mean
pinball loss over the 13 delivery levels, times 100. Output, under `$ROOT/scores/`:

- `losses/{month}.parquet`: one row per model, series, origin, and valid time, for the 10-seed
  averages of arms `O`, `R3L`, and `R3`, for `climatology` and `manual_heuristic`, and for the
  `observed` readings (smoothness only). Columns: `crps13`, `abs_err`, `err` (median minus
  observed), `in90`, `below_q50`, the tail shares and pinball losses of q01, q05, q95, and q99,
  `d2` (the absolute second difference of the median over half-hours), `mm_stored` and `mm_trap`
  (the median minus the mean forecast, two definitions; arms only), and the flags `selection`,
  `confirmation`, `sun` (valid time 09:00 to 15:00 UTC), and `cold_night` (December to February,
  18:00 to 06:00 London time).
- `sums/{month}.parquet`: for each arm, series, selection flag, lead day, and valid-time band, the
  sum of the CRPS and of the median's absolute error of the all-seed average (`avg`), of each
  leave-one-seed-out average (`loo_{seed}`), and of each single seed (`seed_{seed}`). Every
  contrast, jackknife, and interval is computed from these sums.
- `clim/{month}.parquet`: for each arm, the CRPS of the days 6 to 13 forecasts with the real
  weather columns and with the climatological weather columns (the readout of `e00751_fit.py
  climreadout`), on the rows both hold.
- `edge/{month}.parquet`: the window-edge changes of the median (experiment 742's statistic).
- `meta.json`: capacities, row counts per fold, and the results of the checks.

Usage: python e00751_score.py [--months ...] [--seeds ...]
"""

import argparse
import json
import os
import resource
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00751_common as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
SERIES: Final[tuple[int, ...]] = (k740.SERIES_28, k740.SERIES_27)
LEVELS: Final[np.ndarray] = np.array(
    (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 0.99)
)
"""NGED's 13 delivery levels, in the order of `DELIVERY_COLUMNS`."""
MEDIAN_INDEX: Final[int] = 6
DELIVERY_COLUMNS: Final[tuple[str, ...]] = tuple(k740.DELIVERY_COLUMNS)
SELECTION_END: Final[str] = "2026-07-01"
"""Valid times before this date are the selection months, the only rows that decide the verdict."""
SELECTION_END_UTC: Final[datetime] = datetime.fromisoformat(SELECTION_END).replace(tzinfo=UTC)
LAST_SELECTION_FOLD: Final[str] = "2026-06"
FIRST_CONFIRMATION_FOLD: Final[str] = "2026-07"
LEAD_DAYS: Final[int] = 14
FAR_LEAD_HOURS: Final[float] = 144.0
"""Days 6 to 13 start 144 hours after the 12:00 UTC contract origin."""
SUN_MINUTES: Final[tuple[int, int]] = (9 * 60, 15 * 60)
"""The valid-time band 09:00 to 15:00 UTC, as minutes of the day: a half-hour is in the band when
its valid time is at or after 09:00 and before 15:00."""
EDGE_ENDS: Final[tuple[int, ...]] = (9 * 60 + 30, 12 * 60 + 30, 15 * 60 + 30)
"""Experiment 742's edges: the half-hours ending 09:30, 12:30, and 15:30 UTC, in minutes."""
EDGE_MAX_LEAD_HOURS: Final[float] = 144.0
BASELINES: Final[tuple[str, ...]] = ("climatology", "manual_heuristic")
TAIL_COLUMNS: Final[tuple[str, ...]] = ("q01", "q05", "q95", "q99")
SCORE_COLUMNS: Final[tuple[str, ...]] = (
    "crps13",
    "abs_err",
    "err",
    "in90",
    "below_q50",
    "below_q01",
    "below_q05",
    "above_q95",
    "above_q99",
    "pinball_q01",
    "pinball_q05",
    "pinball_q95",
    "pinball_q99",
)
ARMS: Final[tuple[str, ...]] = tuple(mine.ARMS)
SHARE_COLUMNS: Final[tuple[str, ...]] = (
    "in90",
    "below_q50",
    "below_q01",
    "below_q05",
    "above_q95",
    "above_q99",
)
"""The columns that are 0/1 per row, reported as percent."""


def root() -> Path:
    """Return the root of every output: `E751_ROOT`, or the experiment's data folder."""
    return mine.experiment_root()


def scores_dir() -> Path:
    """Return the folder this module writes and the report reads."""
    return root() / "scores"


def seed_dir(*, arm: str) -> Path:
    """Return the folder of an arm's forecasts at 13 levels (arm R3 is experiment 750's)."""
    if arm == "R3":
        return mine.E750_WORK / "seed_preds13" / k740.TAG
    return root() / f"arm_{arm}" / "work" / k740.GROUP / "seed_preds13" / k740.TAG


def clim_dir(*, arm: str) -> Path:
    """Return the folder of an arm's climatological-weather forecasts (days 6 to 13 only)."""
    return root() / f"arm_{arm}" / "work" / k740.GROUP / "seed_preds13_clim" / k740.TAG


def loss_history_dir(*, arm: str, stage: str) -> Path:
    """Return the folder of the saved loss histories of an arm's stage.

    Args:
        arm: `O`, `R3L`, or `R3`.
        stage: `stageA` (arm O only), `step2` (arms R3L and R3), or `finetune`.

    Returns:
        The folder that holds the stage's loss-history files.
    """
    base = mine.E750_WORK if arm == "R3" else root() / f"arm_{arm}" / "work" / k740.GROUP
    return base / "loss_history" / stage


def log_dir(*, arm: str) -> Path:
    """Return the folder of an arm's per-fit fine-tune logs."""
    base = mine.E750_WORK if arm == "R3" else root() / f"arm_{arm}" / "work" / k740.GROUP
    return base / "logs" / k740.TAG


def early_stage(*, arm: str) -> str:
    """Return the name of the stage before the fine-tune: `stageA` for arm O, else `step2`."""
    return "stageA" if arm == "O" else "step2"


def build_truth(*, target: Path) -> tuple[pl.DataFrame, dict[int, float]]:
    """Install arm R as experiment 751's fit does, and return the cleaned truth and capacities.

    The install points experiment 669's code at a scratch folder under `scores/`, and at experiment
    740's arm R power grid, which is only read.

    Args:
        target: Where to cache the truth as Parquet.

    Returns:
        The cleaned truth with columns `time_series_id`, `valid_time`, and `observed` (NaN
        readings dropped, share of capacity), and each series' effective capacity in MW.
    """
    import e00422_prep as prep422  # ty: ignore[unresolved-import]

    os.environ["E00669_HIDE"] = "0"
    k740.observed_path = lambda *, arm: mine.E740_OBSERVED
    k740.install_arm(arm="R", e00669_root=scores_dir() / "e669_scratch")
    clean, capacity, sites = k740.cleaned_truth()
    parts = []
    for series, site in sites.items():
        values = clean[site]
        times = prep422.GRID_START_US + np.arange(len(values), dtype=np.int64) * prep422.STEP_US
        keep = np.isfinite(values)
        parts.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([series] * int(keep.sum()), dtype=pl.Int32),
                    "valid_time": pl.Series(times[keep]).cast(pl.Datetime("us", "UTC")),
                    "observed": pl.Series(values[keep], dtype=pl.Float64),
                }
            )
        )
    truth = pl.concat(parts)
    write_atomic(frame=truth, target=target)
    (target.parent / "capacity.json").write_text(
        json.dumps({str(k): v for k, v in capacity.items()})
    )
    return truth, capacity


def load_truth() -> tuple[pl.DataFrame, dict[int, float]]:
    """Return the cleaned truth and capacities, building and caching them on the first call."""
    target = scores_dir() / "truth.parquet"
    capacity_file = scores_dir() / "capacity.json"
    if target.exists() and capacity_file.exists():
        capacity = {int(k): float(v) for k, v in json.loads(capacity_file.read_text()).items()}
        return pl.read_parquet(target), capacity
    return build_truth(target=target)


def read_window(*, path: Path) -> pl.DataFrame:
    """Return a forecast file cut to the scored window, sorted by the keys, with 13 quantiles."""
    frame = k740score.scored_window(frame=pl.read_parquet(path))
    extra = ["mean"] if "mean" in frame.columns else []
    return frame.select(*KEYS, *DELIVERY_COLUMNS, *extra).sort(KEYS)


def assert_same_rows(*, reference: pl.DataFrame, other: pl.DataFrame, what: str) -> None:
    """Raise unless two frames hold the same keys (an anti-join both ways), once each.

    Args:
        reference: The frame whose keys the other must equal.
        other: The frame to check.
        what: A label for the error message.

    Raises:
        IsolationError: If either anti-join is non-empty or either frame repeats a key.
    """
    left = reference.select(KEYS)
    right = other.select(KEYS)
    missing = left.join(right, on=KEYS, how="anti").height
    extra = right.join(left, on=KEYS, how="anti").height
    repeated = int(left.is_duplicated().sum()) + int(right.is_duplicated().sum())
    if missing or extra or repeated:
        msg = f"{what}: {missing} rows missing, {extra} extra, {repeated} repeated keys"
        raise k740.IsolationError(msg)


def read_arm(
    *, arm: str, month: str, seeds: tuple[int, ...], folder: Path, reference: pl.DataFrame | None
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Read one arm's seeds for a fold and check them against each other and the reference rows.

    Args:
        arm: The arm, for messages.
        month: The fold.
        seeds: The seeds to read.
        folder: The arm's forecast folder.
        reference: The first arm's rows, or None for the first arm.

    Returns:
        The rows (keys), the quantiles of every seed with shape (seeds, rows, 13), and each seed's
        stored mean forecast with shape (seeds, rows).

    Raises:
        IsolationError: If a file is missing, the seeds or the arms hold different rows, or a
            quantile is not finite.
    """
    frames = []
    for seed in seeds:
        path = folder / f"{month}_s{seed}.parquet"
        if not path.exists():
            msg = f"{path} is missing"
            raise k740.IsolationError(msg)
        frames.append(read_window(path=path))
    for seed, frame in zip(seeds[1:], frames[1:], strict=True):
        assert_same_rows(reference=frames[0], other=frame, what=f"{arm} {month} seed {seed}")
    if reference is not None:
        assert_same_rows(reference=reference, other=frames[0], what=f"{arm} {month} against arm O")
    quantiles = np.stack([f.select(DELIVERY_COLUMNS).to_numpy() for f in frames])
    means = np.stack([f["mean"].to_numpy() for f in frames]).astype(np.float64)
    if not np.isfinite(quantiles).all():
        msg = f"{arm} {month}: a quantile is missing or not finite"
        raise k740.IsolationError(msg)
    return frames[0].select(KEYS), quantiles, means


def row_metrics(*, q: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Return the per-row scores of 13-level forecasts, in points of capacity.

    Args:
        q: The 13 quantiles per row, shape (rows, 13), share of capacity.
        y: The observed share of capacity per row.

    Returns:
        Each column of `SCORE_COLUMNS` as an array over the rows. Coverage and tail columns are
        0 or 1 per row.
    """
    diff = y[:, None] - q
    loss = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
    column = {name: i for i, name in enumerate(DELIVERY_COLUMNS)}
    median_error = (q[:, column["q50"]] - y) * 100
    out: dict[str, np.ndarray] = {
        "crps13": 2 * loss.mean(axis=1) * 100,
        "abs_err": np.abs(median_error),
        "err": median_error,
        "in90": ((y >= q[:, column["q05"]]) & (y <= q[:, column["q95"]])).astype(np.float64),
        "below_q50": (y < q[:, column["q50"]]).astype(np.float64),
        "below_q01": (y < q[:, column["q01"]]).astype(np.float64),
        "below_q05": (y < q[:, column["q05"]]).astype(np.float64),
        "above_q95": (y > q[:, column["q95"]]).astype(np.float64),
        "above_q99": (y > q[:, column["q99"]]).astype(np.float64),
    }
    for name in TAIL_COLUMNS:
        out[f"pinball_{name}"] = loss[:, column[name]] * 100
    return out


def crps_and_error(*, q: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-row CRPS and the absolute error of the median, in points of capacity."""
    diff = y[:, None] - q
    loss = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
    return 2 * loss.mean(axis=1) * 100, np.abs(q[:, MEDIAN_INDEX] - y) * 100


def trapezoid_mean(*, quantiles: np.ndarray) -> np.ndarray:
    """Return the approximate mean of each row's predictive distribution, from its 13 quantiles.

    The quantile function is integrated over the probability by the trapezoid rule between the
    stored levels, held at `q01` below the 0.01 level and at `q99` above the 0.99 level.

    Args:
        quantiles: Ascending quantiles, shape (rows, 13).

    Returns:
        The approximate mean per row, in the units of `quantiles`.
    """
    middle = (np.diff(LEVELS) * (quantiles[:, 1:] + quantiles[:, :-1]) / 2).sum(axis=1)
    return middle + LEVELS[0] * quantiles[:, 0] + (1 - LEVELS[-1]) * quantiles[:, -1]


def connected_rows(*, keys: pl.DataFrame) -> np.ndarray:
    """Return, per row of sorted keys, whether it follows the previous row by 30 minutes."""
    series = keys["time_series_id"].to_numpy()
    origin = keys["power_fcst_init_time"].to_numpy()
    valid = keys["valid_time"].to_numpy()
    connected = np.zeros(len(keys), dtype=bool)
    connected[1:] = (
        (series[1:] == series[:-1])
        & (origin[1:] == origin[:-1])
        & (valid[1:] - valid[:-1] == np.timedelta64(30, "m"))
    )
    return connected


def second_difference(*, connected: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Return the absolute second difference of `value` over half-hours, NaN where undefined.

    The result at row `t` is `|value[t+1] - 2 value[t] + value[t-1]|`, defined where `t` follows
    `t - 1` and `t + 1` follows `t` along one trajectory (series and origin).
    """
    out = np.full(len(value), np.nan)
    inner = np.zeros(len(value), dtype=bool)
    inner[1:-1] = connected[1:-1] & connected[2:]
    index = np.flatnonzero(inner)
    out[index] = np.abs(value[index + 1] - 2 * value[index] + value[index - 1])
    return out


def edge_rows(*, keys: pl.DataFrame, values: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return the window-edge changes of each model's median (experiment 742's statistic).

    For each trajectory (series and origin), `change` at a half-hour is the absolute change of the
    median from the previous half-hour, in points of capacity. At the half-hour ending 09:30,
    12:30, and 15:30 UTC, at leads up to 144 hours, the edge excess is `change` there minus the
    mean of the `change` of the half-hours 30 minutes before and after.

    Args:
        keys: The rows of one series, sorted by origin and valid time.
        values: Each model's median in points of capacity (NaN where missing), per row.

    Returns:
        One row per model, origin, and edge, with `edge`, `neighbours`, `excess`, and `selection`.
    """
    series = keys["time_series_id"].to_numpy()
    origin = keys["power_fcst_init_time"].to_numpy()
    valid = keys["valid_time"].to_numpy()
    n_rows = len(keys)
    connected = connected_rows(keys=keys)
    minute = ((valid - valid.astype("datetime64[D]")) / np.timedelta64(1, "m")).astype(int)
    lead_hours = (valid - origin) / np.timedelta64(1, "h")
    at_edge = np.isin(minute, EDGE_ENDS) & (lead_hours <= EDGE_MAX_LEAD_HOURS) & connected
    at_edge[-1:] = False
    index = np.flatnonzero(at_edge)
    pieces = []
    for model, value in values.items():
        change = np.full(n_rows, np.nan)
        change[1:] = np.where(connected[1:], np.abs(value[1:] - value[:-1]), np.nan)
        edge, before, after = change[index], change[index - 1], change[index + 1]
        keep = np.isfinite(edge) & np.isfinite(before) & np.isfinite(after)
        neighbours = (before[keep] + after[keep]) / 2
        pieces.append(
            pl.DataFrame(
                {
                    "model": [model] * int(keep.sum()),
                    "time_series_id": pl.Series(series[index][keep], dtype=pl.Int32),
                    "power_fcst_init_time": pl.Series(origin[index][keep]).cast(
                        pl.Datetime("us", "UTC")
                    ),
                    "valid_time": pl.Series(valid[index][keep]).cast(pl.Datetime("us", "UTC")),
                    "edge_end": pl.Series(minute[index][keep], dtype=pl.Int32),
                    "edge": edge[keep],
                    "neighbours": neighbours,
                    "excess": edge[keep] - neighbours,
                }
            )
        )
    return pl.concat(pieces).with_columns(
        selection=pl.col("valid_time") < SELECTION_END_UTC,
        month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
    )


def row_flags(*, keys: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return per-row lead (days, float), lead day (0 to 13), and the three valid-time flags."""
    lead_minutes = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes().to_numpy()
    valid_minute = keys["valid_time"].dt.hour().to_numpy().astype(np.int64) * 60 + keys[
        "valid_time"
    ].dt.minute().to_numpy().astype(np.int64)
    local = keys["valid_time"].dt.convert_time_zone("Europe/London")
    local_hour = local.dt.hour().to_numpy()
    winter = np.isin(local.dt.month().to_numpy(), (12, 1, 2))
    return {
        "lead_days": lead_minutes / 1440,
        "lead_day": np.clip(lead_minutes // 1440, 0, LEAD_DAYS - 1).astype(np.int64),
        "sun": (valid_minute >= SUN_MINUTES[0]) & (valid_minute < SUN_MINUTES[1]),
        "cold_night": winter & ((local_hour >= 18) | (local_hour < 6)),
    }


def model_table(
    *, keys: pl.DataFrame, model: str, metrics: dict[str, np.ndarray], flags: dict[str, np.ndarray],
    selection: np.ndarray, month: str,
) -> pl.DataFrame:  # fmt: skip
    """Return one model's per-row table: the keys, the flags, and the metrics."""
    columns = {
        name: pl.Series(name, value, dtype=pl.Float64 if name == "crps13" else pl.Float32).fill_nan(
            None
        )
        for name, value in metrics.items()
    }
    return keys.with_columns(
        model=pl.lit(model),
        month=pl.lit(month),
        selection=pl.Series(selection),
        confirmation=pl.lit(month >= FIRST_CONFIRMATION_FOLD),
        lead_days=pl.Series(flags["lead_days"], dtype=pl.Float32),
        sun=pl.Series(flags["sun"]),
        cold_night=pl.Series(flags["cold_night"]),
        **columns,
    )


def subset(*, flags: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Return the flag arrays restricted to `mask`."""
    return {name: value[mask] for name, value in flags.items()}


def group_sums(
    *, flags: dict[str, np.ndarray], selection: np.ndarray, crps: np.ndarray, error: np.ndarray
) -> pl.DataFrame:
    """Return the sum of CRPS and of the median's absolute error per selection flag, lead day, band.

    Args:
        flags: The rows' flag arrays.
        selection: Whether each row's valid time is before `SELECTION_END`.
        crps: The CRPS per row.
        error: The median's absolute error per row.

    Returns:
        One row per selection flag, lead day, and band, with the row count and the two sums.
    """
    cell = (selection.astype(np.int64) * LEAD_DAYS + flags["lead_day"]) * 2 + flags["sun"]
    size = 2 * LEAD_DAYS * 2
    counts = np.bincount(cell, minlength=size)
    crps_sum = np.bincount(cell, weights=crps, minlength=size)
    error_sum = np.bincount(cell, weights=error, minlength=size)
    index = np.flatnonzero(counts)
    return pl.DataFrame(
        {
            "selection": pl.Series((index // (LEAD_DAYS * 2)).astype(bool)),
            "lead_day": pl.Series((index // 2) % LEAD_DAYS, dtype=pl.Int32),
            "sun": pl.Series((index % 2).astype(bool)),
            "n": pl.Series(counts[index], dtype=pl.Int64),
            "crps_sum": crps_sum[index],
            "mae_sum": error_sum[index],
        }
    )


def sorted_mean(*, q: np.ndarray, drop: int | None = None) -> np.ndarray:
    """Return the seed average of `q` (seeds, rows, 13), leaving seed index `drop` out, sorted."""
    if drop is None:
        return np.sort(q.mean(axis=0), axis=1)
    total = q.sum(axis=0) - q[drop]
    return np.sort(total / (len(q) - 1), axis=1)


def arm_sums(
    *, q: np.ndarray, y: np.ndarray, flags: dict[str, np.ndarray], selection: np.ndarray,
    seeds: tuple[int, ...], arm: str, series: int, month: str,
) -> pl.DataFrame:  # fmt: skip
    """Return the block sums of every variant of one arm's forecasts in one series and fold."""
    variants: dict[str, np.ndarray] = {"avg": sorted_mean(q=q)}
    if len(seeds) > 1:
        for i, seed in enumerate(seeds):
            variants[f"loo_{seed}"] = sorted_mean(q=q, drop=i)
    for i, seed in enumerate(seeds):
        variants[f"seed_{seed}"] = np.sort(q[i], axis=1)
    pieces = []
    for name, value in variants.items():
        crps, error = crps_and_error(q=value, y=y)
        pieces.append(
            group_sums(flags=flags, selection=selection, crps=crps, error=error).with_columns(
                arm=pl.lit(arm),
                time_series_id=pl.lit(series, dtype=pl.Int32),
                month=pl.lit(month),
                variant=pl.lit(name),
            )
        )
    return pl.concat(pieces)


def baseline_frames(*, month: str, keys: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return each baseline's 13 quantiles on the fold's rows, NaN where it has no row."""
    out = {}
    for name in BASELINES:
        base = read_window(
            path=Path(k740.DATA_DIR) / "arm_R" / "baselines" / "test" / name / f"{month}.parquet"
        )
        aligned = keys.with_row_index("row").join(
            base.select(*KEYS, *DELIVERY_COLUMNS), on=KEYS, how="left", validate="1:1"
        )
        out[name] = aligned.sort("row").select(DELIVERY_COLUMNS).to_numpy().astype(np.float64)
    return out


def clim_rows(
    *, arm: str, month: str, seeds: tuple[int, ...], keys: pl.DataFrame, q_real: np.ndarray,
    y: np.ndarray,
) -> tuple[pl.DataFrame | None, dict[str, Any]]:  # fmt: skip
    """Return the per-row CRPS of one arm's days 6 to 13 forecasts, real and climatological weather.

    The climatological-weather files hold days 6 to 13 only. The table holds the rows that both the
    real forecasts (lead from 144 hours) and the climatological forecasts hold, with a reading.

    Args:
        arm: The arm.
        month: The fold.
        seeds: The seeds to average.
        keys: The fold's rows.
        q_real: The arm's real quantiles, shape (seeds, rows, 13).
        y: The observed share of capacity per row, NaN without a reading.

    Returns:
        The table (None if the files are missing) and a record of the row counts.
    """
    folder = clim_dir(arm=arm)
    paths = [folder / f"{month}_s{seed}.parquet" for seed in seeds]
    if not all(p.exists() for p in paths):
        return None, {"missing": [p.name for p in paths if not p.exists()]}
    frames = [read_window(path=p) for p in paths]
    for seed, frame in zip(seeds[1:], frames[1:], strict=True):
        assert_same_rows(reference=frames[0], other=frame, what=f"{arm} {month} clim seed {seed}")
    quantile = np.stack([f.select(DELIVERY_COLUMNS).to_numpy() for f in frames]).astype(np.float64)
    if not np.isfinite(quantile).all():
        msg = f"{arm} {month}: a climatological-weather quantile is not finite"
        raise k740.IsolationError(msg)
    indexed = keys.with_row_index("row")
    joined = (
        frames[0]
        .select(KEYS)
        .join(indexed, on=KEYS, how="left", validate="1:1", maintain_order="left")
    )
    if joined["row"].null_count():
        msg = f"{arm} {month}: climatological-weather rows are not among the real forecast rows"
        raise k740.IsolationError(msg)
    rows = joined["row"].to_numpy()
    lead_hours = (
        keys["valid_time"] - keys["power_fcst_init_time"]
    ).dt.total_minutes().to_numpy() / 60
    far = lead_hours >= FAR_LEAD_HOURS
    record = {
        "clim_rows": len(rows),
        "real_rows_from_day_6": int(far.sum()),
        "clim_rows_below_day_6": int((lead_hours[rows] < FAR_LEAD_HOURS).sum()),
    }
    scored = np.isfinite(y[rows])
    rows = rows[scored]
    real = sorted_mean(q=q_real[:, rows, :])
    clim = np.sort(quantile.mean(axis=0)[scored], axis=1)
    crps_real, error_real = crps_and_error(q=real, y=y[rows])
    crps_clim, error_clim = crps_and_error(q=clim, y=y[rows])
    table = keys.select(pl.all().gather(rows)).with_columns(
        arm=pl.lit(arm),
        month=pl.lit(month),
        selection=pl.col("valid_time") < SELECTION_END_UTC,
        confirmation=pl.lit(month >= FIRST_CONFIRMATION_FOLD),
        crps_real=pl.Series(crps_real),
        crps_clim=pl.Series(crps_clim),
        abs_err_real=pl.Series(error_real),
        abs_err_clim=pl.Series(error_clim),
    )
    return table, record


@dataclass
class Fold:
    """One fold's forecasts of every arm and seed, the baselines, and the truth, on the same rows.

    Attributes:
        keys: The rows, sorted by series, origin, and valid time.
        observed: The cleaned observed share of capacity per row, NaN where there is no reading.
        quantiles: Each arm's 13 quantiles, shape (seeds, rows, 13), share of capacity.
        means: Each arm's stored mean forecast, shape (seeds, rows).
        baselines: Each baseline's 13 quantiles, shape (rows, 13), NaN where it has no row.
        flags: The rows' lead and valid-time flags.
        selection: Whether each row's valid time is before `SELECTION_END`.
    """

    keys: pl.DataFrame
    observed: np.ndarray
    quantiles: dict[str, np.ndarray]
    means: dict[str, np.ndarray]
    baselines: dict[str, np.ndarray]
    flags: dict[str, np.ndarray]
    selection: np.ndarray


def load_fold(*, month: str, seeds: tuple[int, ...], truth: pl.DataFrame) -> Fold:
    """Read one fold of every arm and baseline, check it, and align it on one row set.

    Args:
        month: The fold, such as `2026-03`.
        seeds: The seeds to read.
        truth: The cleaned observed share of capacity.

    Returns:
        The fold's aligned forecasts and truth.

    Raises:
        IsolationError: If the seeds or arms hold different rows, a quantile is not finite, a row's
            origin is outside the fold's month, or a selection row comes from a fold after
            `LAST_SELECTION_FOLD`.
    """
    keys = None
    quantiles: dict[str, np.ndarray] = {}
    means: dict[str, np.ndarray] = {}
    for arm in ARMS:
        arm_keys, quantiles[arm], means[arm] = read_arm(
            arm=arm, month=month, seeds=seeds, folder=seed_dir(arm=arm), reference=keys
        )
        keys = arm_keys if keys is None else keys
    assert keys is not None
    wrong_month = keys.filter(pl.col("power_fcst_init_time").dt.strftime("%Y-%m") != month).height
    if wrong_month:
        msg = f"{month}: {wrong_month} rows have an origin outside the fold's month"
        raise k740.IsolationError(msg)
    selected = keys.filter(pl.col("valid_time") < SELECTION_END_UTC).height
    if selected and month > LAST_SELECTION_FOLD:
        msg = f"{month}: {selected} selection rows come from a fold after {LAST_SELECTION_FOLD}"
        raise k740.IsolationError(msg)
    joined = keys.with_row_index("row").join(
        truth, on=["time_series_id", "valid_time"], how="left", validate="m:1"
    )
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    return Fold(
        keys=keys,
        observed=observed,
        quantiles=quantiles,
        means=means,
        baselines=baseline_frames(month=month, keys=keys),
        flags=row_flags(keys=keys),
        selection=(keys["valid_time"] < SELECTION_END_UTC).to_numpy(),
    )


@dataclass
class SeriesTables:
    """The tables of one series of one fold.

    Attributes:
        losses: The per-row tables of every model.
        sums: The block sums of every arm's variants.
        edge: The window-edge changes.
        counts: Row counts.
    """

    losses: list[pl.DataFrame]
    sums: list[pl.DataFrame]
    edge: pl.DataFrame
    counts: dict[str, Any]


def score_series(*, fold: Fold, series: int, seeds: tuple[int, ...], month: str) -> SeriesTables:
    """Score every arm and baseline on one series of a fold."""
    in_series = (fold.keys["time_series_id"] == series).to_numpy()
    scored = in_series & np.isfinite(fold.observed)
    series_keys = fold.keys.filter(pl.Series(in_series))
    connected = connected_rows(keys=series_keys)
    scored_in_series = scored[in_series]
    y = fold.observed[scored]
    keys_scored = fold.keys.filter(pl.Series(scored))
    flags = subset(flags=fold.flags, mask=scored)
    selection = fold.selection[scored]
    medians: dict[str, np.ndarray] = {}
    losses: list[pl.DataFrame] = []
    sums: list[pl.DataFrame] = []
    for arm in ARMS:
        q = fold.quantiles[arm][:, scored, :].astype(np.float64)
        sums.append(
            arm_sums(
                q=q, y=y, flags=flags, selection=selection, seeds=seeds, arm=arm,
                series=series, month=month,
            )
        )  # fmt: skip
        average = sorted_mean(q=q)
        metrics = row_metrics(q=average, y=y)
        full = sorted_mean(q=fold.quantiles[arm][:, in_series, :].astype(np.float64))
        median = full[:, MEDIAN_INDEX] * 100
        medians[arm] = median
        mean_forecast = fold.means[arm][:, scored].mean(axis=0)
        metrics["mm_stored"] = (average[:, MEDIAN_INDEX] - mean_forecast) * 100
        metrics["mm_trap"] = (average[:, MEDIAN_INDEX] - trapezoid_mean(quantiles=average)) * 100
        metrics["d2"] = second_difference(connected=connected, value=median)[scored_in_series]
        losses.append(
            model_table(
                keys=keys_scored, model=arm, metrics=metrics, flags=flags,
                selection=selection, month=month,
            )
        )  # fmt: skip
    for name, base in fold.baselines.items():
        have = np.isfinite(base[scored]).all(axis=1)
        metrics = row_metrics(q=base[scored][have].astype(np.float64), y=y[have])
        median = base[in_series, MEDIAN_INDEX] * 100
        medians[name] = median
        metrics["d2"] = second_difference(connected=connected, value=median)[scored_in_series][have]
        losses.append(
            model_table(
                keys=keys_scored.filter(pl.Series(have)), model=name, metrics=metrics,
                flags=subset(flags=flags, mask=have), selection=selection[have], month=month,
            )
        )  # fmt: skip
    reading = fold.observed[in_series] * 100
    medians["observed"] = reading
    reading_d2 = second_difference(connected=connected, value=reading)[scored_in_series]
    losses.append(
        model_table(
            keys=keys_scored, model="observed", metrics={"d2": reading_d2}, flags=flags,
            selection=selection, month=month,
        )
    )  # fmt: skip
    counts = {
        "rows": int(in_series.sum()),
        "scored_rows": len(y),
        "selection_rows": int(selection.sum()),
        "baseline_rows": {
            n: int(np.isfinite(b[scored]).all(axis=1).sum()) for n, b in fold.baselines.items()
        },
    }
    return SeriesTables(
        losses=losses, sums=sums, edge=edge_rows(keys=series_keys, values=medians), counts=counts
    )


def score_fold(*, month: str, seeds: tuple[int, ...], truth: pl.DataFrame) -> dict[str, Any]:
    """Score one fold of every arm and write its tables.

    Args:
        month: The fold, such as `2026-03`.
        seeds: The seeds to read.
        truth: The cleaned observed share of capacity.

    Returns:
        The fold's checks and row counts, for `meta.json`.
    """
    fold = load_fold(month=month, seeds=seeds, truth=truth)
    counts: dict[str, Any] = {
        "unsorted_rows_per_seed": {
            arm: [int((np.diff(q[i], axis=1) < 0).any(axis=1).sum()) for i in range(len(seeds))]
            for arm, q in fold.quantiles.items()
        },
        "clim": {},
    }
    results = {s: score_series(fold=fold, series=s, seeds=seeds, month=month) for s in SERIES}
    clims = []
    for arm in ARMS:
        table, record = clim_rows(
            arm=arm, month=month, seeds=seeds, keys=fold.keys, q_real=fold.quantiles[arm],
            y=fold.observed,
        )  # fmt: skip
        if table is not None:
            clims.append(table)
        counts["clim"][arm] = record
    out = scores_dir()
    losses = [t for r in results.values() for t in r.losses]
    write_atomic(
        frame=pl.concat(losses, how="diagonal"), target=out / "losses" / f"{month}.parquet"
    )
    sums = [t for r in results.values() for t in r.sums]
    write_atomic(frame=pl.concat(sums), target=out / "sums" / f"{month}.parquet")
    edges = [r.edge for r in results.values()]
    write_atomic(frame=pl.concat(edges), target=out / "edge" / f"{month}.parquet")
    if clims:
        write_atomic(frame=pl.concat(clims), target=out / "clim" / f"{month}.parquet")
    counts.update({str(s): r.counts for s, r in results.items()})
    return counts


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file through a temporary name, so a crash leaves no half file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def score(*, months: list[str], seeds: tuple[int, ...]) -> None:
    """Score every fold and write the tables and `meta.json`.

    Args:
        months: The folds to score.
        seeds: The seeds to read.
    """
    out = scores_dir()
    out.mkdir(parents=True, exist_ok=True)
    before = k740.shared_listing()
    truth, capacity = load_truth()
    meta: dict[str, Any] = {
        "seeds": list(seeds), "months": months, "capacity_mw": capacity, "arms": list(ARMS),
        "selection_end": SELECTION_END, "folds": {},
        "sun_band_utc_minutes": list(SUN_MINUTES), "root": str(root()),
    }  # fmt: skip
    for month in months:
        meta["folds"][month] = score_fold(month=month, seeds=seeds, truth=truth)
        print(f"{month}: scored {len(seeds)} seeds of arms {', '.join(ARMS)}", flush=True)
    meta["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    meta["identical_rows_across_seeds_and_arms"] = True
    meta["selection_rows_only_from_folds_to"] = LAST_SELECTION_FOLD
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the scorer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=list(mine.MONTHS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.SEEDS))
    args = parser.parse_args()
    try:
        score(months=args.months, seeds=tuple(args.seeds))
    except Exception:  # noqa: BLE001 - every failure is printed, then the exit code says so
        traceback.print_exc()
        raise SystemExit(3) from None


if __name__ == "__main__":
    main()
