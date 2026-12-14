"""Experiment 799, stage D1: the weather-ceiling ("cheat") arms, their rows, correction, and scores.

**Look-ahead waiver.** The test rows of these arms read ERA5 and 15-minute CAMS values for the
hours being forecast, which are valid after the forecast origin. That is deliberate. Every function
here that builds such rows needs `allow_post_origin_weather=True`, a named parameter that defaults
to off and that no normal chain, launcher, or scoring path passes. The arms are never a production
candidate: their scores go to `scores/cheat_*.json` only, never to `d1_final.json`, `verdict.json`,
the leaderboard, or any contrast of the Bonferroni family, and every number is labelled
"post-origin weather by design".

This module reads no torch. It holds the pure parts: the cheat rows, the shift correction of
option A, the folder layout, the byte-identity check of the stored chains, the reproduction check,
and the scores. `e00799_d1_cheat_run.py` holds the runners that fit or reload a network.

- **Option A** reloads the stored `model_finetune.pt` of a `K1` or `K1-P` chain, feeds it cheat rows
  and a cheat expected-input table, and forecasts the held-out month. The ERA5 and CAMS values are
  first corrected for the mean ENS-minus-table shift on paired rows (`ShiftCorrection`), and the
  uncorrected rows are scored beside them.
- **Option B** runs the ENS step and the fine-tune on cheat rows (and, for `K1-P-cheat`, step 0 as
  `K1-P` does it), with no correction, because the standardiser is fitted on the cheat columns.

What changes in a cheat row: the 11 weather means (`ENS_COLUMN_MAP`), the 11 history columns
(rebuilt from the same ERA5 and CAMS hours with `history_frame`), and the columns derived from
them (`t925_minus_t2m_mean`, `wind_speed_100m_mean`, and the two capacity products, recomputed with
the row's normal capacities). Unchanged: the lag demand values, the calendar columns, the capacity
levels, and the mixer inputs (the ENS spreads, the lead, and the week-lag fallback flag).
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import polars as pl
from e00778_tables import history_column_names
from e00799_d1_score import monthly_mean_mae, pair_with_bounds
from e00799_d1_settings import K1_ARM, P_ARM
from e00799_d1_weather import ENS_COLUMN_MAP, history_frame
from e00799_launch import logged_gpu_hours
from e00799_score import QUANTILE_COLUMNS, gather, national_chain_losses, scored_national_rows
from e00799_settings import PART_STOP_LINE_GPU_HOURS, RunSettings
from e00799_world import CAPACITY_PRODUCT_COLUMNS, month_start

OPTIONS: Final[tuple[str, ...]] = ("a", "b")
SHORT_WAVE: Final[str] = "downward_short_wave_radiation_flux_surface_mean"
PRECIPITATION: Final[str] = "precipitation_surface_mean"
WEATHER_COLUMNS: Final[tuple[str, ...]] = tuple(ENS_COLUMN_MAP)
"""The 11 ENS means that a cheat row takes from ERA5 and CAMS."""
RATIO_COLUMNS: Final[tuple[str, ...]] = (SHORT_WAVE, PRECIPITATION)
"""The columns corrected by a ratio of sums, so night irradiance and dry hours stay 0."""
ADDITIVE_COLUMNS: Final[tuple[str, ...]] = (
    "temperature_2m_mean",
    "dew_point_temperature_2m_mean",
    "temperature_925hpa_mean",
    "downward_long_wave_radiation_flux_surface_mean",
    "wind_u_10m_mean",
    "wind_v_10m_mean",
    "wind_u_100m_mean",
    "wind_v_100m_mean",
)
"""The columns corrected by the mean ENS-minus-table shift of each calendar month."""
RECOMPUTED_COLUMNS: Final[tuple[str, ...]] = (
    "t925_minus_t2m_mean",
    "wind_speed_100m_mean",
    *CAPACITY_PRODUCT_COLUMNS,
)
"""The columns recomputed from the substituted values (and the row's normal capacities)."""
MIN_CELL_FRACTION: Final[float] = 0.01
"""A ratio cell whose mean table value is below this share of the column's mean over rows with a
positive value gets the ratio 1."""
RATIO_CAP: Final[float] = 3.0
"""Every ratio lies in 0 to this."""
REPRODUCTION_TOLERANCE_MW: Final[float] = 1.0
"""Every quantile of a reproduced chain lies within this of the stored one (float16 table, GPU)."""
STOP_LINES: Final[dict[str, float]] = {"a": 1.6, "b-k1": 1.5, "b-k1p": 3.5}
"""GPU-process-hours: option A, option B for `K1`, and option B for `K1-P`."""
K1P_TRIGGER_MW: Final[float] = -15.0
"""Option B for `K1-P` runs when `K1-cheat` minus `K1` has a point estimate below this."""
GAP_MW: Final[float] = 102.5
GAP_INTERVAL_MW: Final[tuple[float, float]] = (15.8, 213.5)
"""The measured gap between `K1` and NESO's 09:00 UTC forecast and its 99.29% interval."""
STORED_FILES: Final[tuple[str, ...]] = ("predictions.parquet", "summary.json", "done.json")
"""The files of a stored chain besides `model_*.pt` that a cheat run must leave byte-identical."""
SCORE_PREFIX: Final[str] = "cheat_"
POST_ORIGIN_LABEL: Final[str] = "post-origin weather by design"


def cheat_phase(*, key: str) -> str:
    """Return the time-log phase of a stop-line key: `cheat-a`, `cheat-b-k1`, or `cheat-b-k1p`."""
    return f"cheat-{key}"


def time_log_path(*, root: Path) -> Path:
    """Return `logs/time_log.jsonl`, the launcher's time log, which the cheat chains also use."""
    return root / "logs" / "time_log.jsonl"


def log_cheat_chain(
    *,
    root: Path,
    key: str,
    arm: str,
    month: str,
    seed: int,
    device: str,
    start: datetime,
    end: datetime,
    exit_code: int,
) -> None:
    """Append one finished cheat chain, reproduction chains included, to the launcher's time log.

    The line has the launcher's fields, so the launcher's part line counts it.
    """
    path = time_log_path(root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "phase": cheat_phase(key=key),
        "arm": arm,
        "month": month,
        "seed": seed,
        "device": device,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "seconds": (end - start).total_seconds(),
        "exit_code": exit_code,
    }
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def cheat_stop_reason(*, root: Path, key: str) -> str | None:
    """Return why the next chain of a cheat stage may not start, or None.

    The stage's own line counts every logged chain of the stage's phase, across restarts. The
    part's line counts every phase's logged hours.
    """
    log = time_log_path(root=root)
    total = logged_gpu_hours(log_path=log)
    if total >= PART_STOP_LINE_GPU_HOURS:
        line = PART_STOP_LINE_GPU_HOURS
        return f"{total:.2f} GPU-process-hours reach the part's stop line of {line}"
    own = logged_gpu_hours(log_path=log, phase=cheat_phase(key=key))
    if own >= STOP_LINES[key]:
        return f"{own:.2f} GPU-process-hours reach the stop line {STOP_LINES[key]} of cheat {key}"
    return None


def require_waiver(*, allow_post_origin_weather: bool) -> None:
    """Raise unless the caller named the look-ahead waiver explicitly.

    Args:
        allow_post_origin_weather: The named parameter, False by default everywhere.

    Raises:
        PermissionError: If the waiver is off.
    """
    if not allow_post_origin_weather:
        msg = (
            "the cheat rows read ERA5 and CAMS values valid after the forecast origin; pass "
            "allow_post_origin_weather=True to build them (stage D1 weather-ceiling arms only)"
        )
        raise PermissionError(msg)


# ---------------------------------------------------------------------------------------------
# Folders and the stored chains
# ---------------------------------------------------------------------------------------------


def cheat_destination(*, root: Path, option: str, arm: str, month: str, seed: int) -> Path:
    """Return `cheat/<option>/<arm>/<month>/s<seed>` under the experiment's data folder.

    Args:
        root: The experiment's data folder, passed explicitly (the chain code's
            `destination.parents[3]` would be `cheat/` here).
        option: `a` or `b`.
        arm: The cheat arm's folder name.
        month: The test month.
        seed: The seed.

    Returns:
        The folder. Never under `chains/`.

    Raises:
        ValueError: If the option is not `a` or `b`.
    """
    if option not in OPTIONS:
        msg = f"option {option} is not one of {OPTIONS}"
        raise ValueError(msg)
    return root / "cheat" / option / arm / month / f"s{seed}"


def data_root_of_destination(*, destination: Path) -> Path:
    """Return the experiment's data folder that a `cheat_destination` lies under."""
    return destination.parents[4]


def file_hashes(*, folder: Path) -> dict[str, str]:
    """Return the sha256 of a stored chain's files: the three named files and every `model_*.pt`."""
    names = [*STORED_FILES, *(path.name for path in sorted(folder.glob("model_*.pt")))]
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in names
        if (folder / name).exists()
    }


def assert_unchanged(*, folder: Path, before: dict[str, str]) -> None:
    """Raise unless the stored chain's files are byte-identical to the hashes recorded before.

    Args:
        folder: The stored chain's folder.
        before: `file_hashes` taken before the cheat run.

    Raises:
        RuntimeError: If a file changed, appeared, or vanished.
    """
    now = file_hashes(folder=folder)
    changed = sorted(name for name in set(before) | set(now) if before.get(name) != now.get(name))
    if changed:
        msg = f"the cheat run changed the stored chain {folder}: {changed}"
        raise RuntimeError(msg)


def reproduction_report(
    *, stored: pl.DataFrame, new: pl.DataFrame, quantile_columns: tuple[str, ...]
) -> dict[str, Any]:
    """Compare a reproduced chain's forecasts with the stored ones, quantile by quantile.

    Args:
        stored: The stored `predictions.parquet`, restricted to the rows reproduced.
        new: The forecasts of the substitution-off cheat path.
        quantile_columns: The 11 quantile columns.

    Returns:
        `rows`, `max_abs_difference_mw`, and `passed` (every quantile of every row within
        `REPRODUCTION_TOLERANCE_MW`).

    Raises:
        ValueError: If the two frames do not hold the same series and hours.
    """
    keys = ["series_id", "time"]
    joined = stored.select(*keys, *quantile_columns).join(
        new.select(*keys, *quantile_columns), on=keys, how="full", suffix="_new", coalesce=True
    )
    if joined.height != stored.height or joined.height != new.height:
        msg = f"stored {stored.height} and reproduced {new.height} rows do not match on keys"
        raise ValueError(msg)
    worst = joined.select(
        pl.max_horizontal(
            (pl.col(name) - pl.col(f"{name}_new")).abs().max() for name in quantile_columns
        )
    ).item()
    return {
        "rows": joined.height,
        "max_abs_difference_mw": float(worst),
        "passed": bool(worst <= REPRODUCTION_TOLERANCE_MW),
    }


# ---------------------------------------------------------------------------------------------
# The shift correction of option A
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShiftCorrection:
    """The mean ENS-minus-table shift that option A applies to ERA5 and CAMS values.

    Attributes:
        additive: Columns `column`, `month` (UTC calendar month), and `shift`: ENS minus table.
        ratio: Columns `column`, `hour` (UTC), `month`, and `ratio`: the sum of the ENS values over
            the sum of the table values, 1 where the cell's mean table value is below
            `MIN_CELL_FRACTION` of the column's mean over rows with a positive value, and capped to
            0 to `RATIO_CAP`.
    """

    additive: pl.DataFrame
    ratio: pl.DataFrame


def fit_shift_correction(*, paired: pl.DataFrame) -> ShiftCorrection:
    """Fit the correction on paired rows (the same series and hour in ENS and in the table).

    Args:
        paired: Rows with `time` (UTC) and, for each column of `WEATHER_COLUMNS` that is corrected,
            `<column>` (the ENS value) and `<column>__table` (the ERA5 or CAMS value).

    Returns:
        The correction.
    """
    rows = paired.with_columns(
        month=pl.col("time").dt.month().cast(pl.Int32), hour=pl.col("time").dt.hour().cast(pl.Int32)
    )
    additive = pl.concat(
        [
            rows.select("month", "hour", ens=pl.col(column), table=pl.col(f"{column}__table"))
            .drop_nulls()
            .group_by("month")
            .agg(shift=(pl.col("ens") - pl.col("table")).mean())
            .with_columns(column=pl.lit(column))
            .select("column", "month", "shift")
            for column in ADDITIVE_COLUMNS
        ]
    ).sort("column", "month")
    ratios: list[pl.DataFrame] = []
    for column in RATIO_COLUMNS:
        pairs = rows.select(
            "month", "hour", ens=pl.col(column), table=pl.col(f"{column}__table")
        ).drop_nulls()
        positive = pairs.filter(pl.col("table") > 0)["table"].mean()
        floor = MIN_CELL_FRACTION * float(cast("float", positive)) if positive is not None else 0.0
        cells = pairs.group_by("hour", "month").agg(
            ens_sum=pl.col("ens").sum(), table_sum=pl.col("table").sum(), n=pl.len()
        )
        ratios.append(
            cells.with_columns(cell_mean=pl.col("table_sum") / pl.col("n"))
            .with_columns(
                ratio=pl.when((pl.col("cell_mean") < floor) | (pl.col("table_sum") <= 0))
                .then(1.0)
                .otherwise(pl.col("ens_sum") / pl.col("table_sum"))
                .clip(0.0, RATIO_CAP),
                column=pl.lit(column),
            )
            .select("column", "hour", "month", "ratio")
        )
    return ShiftCorrection(
        additive=additive, ratio=pl.concat(ratios).sort("column", "hour", "month")
    )


def apply_shift_correction(*, weather: pl.DataFrame, correction: ShiftCorrection) -> pl.DataFrame:
    """Return the table's hourly weather with the correction applied.

    A cell the correction has no pair for gets shift 0 or ratio 1. The recomputed columns
    (`t925_minus_t2m_mean`) are rebuilt from the corrected values by `recompute_derived`.

    Args:
        weather: `read_hourly_weather`'s output: `series_id`, `time` (UTC), and `WEATHER_COLUMNS`.
        correction: The fitted correction.

    Returns:
        The corrected weather, with the same columns.
    """
    keyed = weather.with_columns(
        month=pl.col("time").dt.month().cast(pl.Int32), hour=pl.col("time").dt.hour().cast(pl.Int32)
    )
    for column in ADDITIVE_COLUMNS:
        shift = correction.additive.filter(pl.col("column") == column).select(
            "month", _shift="shift"
        )
        keyed = keyed.join(shift, on="month", how="left").with_columns(
            pl.col(column) + pl.col("_shift").fill_null(0.0)
        )
        keyed = keyed.drop("_shift")
    for column in RATIO_COLUMNS:
        ratio = correction.ratio.filter(pl.col("column") == column).select(
            "hour", "month", _ratio="ratio"
        )
        keyed = keyed.join(ratio, on=["hour", "month"], how="left").with_columns(
            pl.col(column) * pl.col("_ratio").fill_null(1.0)
        )
        keyed = keyed.drop("_ratio")
    return keyed.drop("month", "hour").with_columns(
        t925_minus_t2m_mean=pl.col("temperature_925hpa_mean") - pl.col("temperature_2m_mean")
    )


# ---------------------------------------------------------------------------------------------
# The cheat rows
# ---------------------------------------------------------------------------------------------


def last_label_needed(*, month: str) -> datetime:
    """Return the first hour label after the test month, which the weather tables must reach.

    The mean of two bounding stamps labels an hour by its first stamp, so the table needs a stamp
    one hour after the month's last hour; the weather read stops at this instant plus one hour.
    """
    year, number = (int(part) for part in month.split("-"))
    after = month_start(month=f"{year + number // 12}-{number % 12 + 1:02d}")
    return datetime.combine(after, datetime.min.time())


def coverage_problem(*, weather: pl.DataFrame, month: str) -> str | None:
    """Return why the hourly ERA5 and CAMS weather does not reach the end of the test month.

    Args:
        weather: `read_hourly_weather`'s output.
        month: The test month.

    Returns:
        A message, or None. The last label with a value must be at or after the local midnight that
        ends the month, less two hours: one for the bounding stamp and one for the clock change.
    """
    needed = last_label_needed(month=month) - timedelta(hours=2)
    complete = weather.drop_nulls(list(WEATHER_COLUMNS))
    last = complete["time"].max() if complete.height else None
    if not isinstance(last, datetime) or last < needed:
        return f"ERA5 and CAMS end at {last}, before the end of {month} ({needed})"
    return None


def recompute_derived(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Recompute the columns derived from the weather means, from the row's normal capacities.

    Args:
        frame: Rows with the weather means, `solar_capacity_gw`, and `wind_capacity_gw`.

    Returns:
        The rows with `t925_minus_t2m_mean`, `wind_speed_100m_mean` (where the frame has it),
        `solar_times_capacity`, and `wind_times_capacity` rebuilt, in their original dtypes.
    """
    speed = (pl.col("wind_u_100m_mean").pow(2) + pl.col("wind_v_100m_mean").pow(2)).sqrt()
    new = {
        "t925_minus_t2m_mean": pl.col("temperature_925hpa_mean") - pl.col("temperature_2m_mean"),
        "solar_times_capacity": pl.col(SHORT_WAVE) * pl.col("solar_capacity_gw"),
        "wind_times_capacity": speed * pl.col("wind_capacity_gw"),
    }
    if "wind_speed_100m_mean" in frame.columns:
        new["wind_speed_100m_mean"] = speed
    return frame.with_columns(
        expr.cast(frame.schema[name]).alias(name) for name, expr in new.items()
    )


def cheat_history(
    *, settings: RunSettings, weather: pl.DataFrame, frame: pl.DataFrame
) -> pl.DataFrame:
    """Rebuild the history block from ERA5 and CAMS hours with the formulas of step 0.

    Args:
        settings: The run settings.
        weather: The (corrected, in option A) hourly weather.
        frame: The normal rows, whose local dates give the days to build.

    Returns:
        `history_frame`'s output: `series_id`, `time`, and the 11 history columns.
    """
    country = settings.country
    first, last = frame["local_date"].min(), frame["local_date"].max()
    if not isinstance(first, date) or not isinstance(last, date):
        msg = "no rows to build a history for"
        raise TypeError(msg)
    start = datetime.combine(
        first - timedelta(days=country.history_warm_up_days + 1), datetime.min.time()
    )
    return history_frame(
        country=country,
        weather=weather.filter(pl.col("time") >= start),
        first_day=first,
        last_day=last,
    )


def cheat_frame(
    *,
    settings: RunSettings,
    frame: pl.DataFrame,
    weather: pl.DataFrame,
    history: pl.DataFrame,
    month: str,
    allow_post_origin_weather: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Replace the weather block, the history block, and the derived columns of the ENS rows.

    A row whose ENS weather is null keeps null weather, so the cheat expected-input table has the
    ENS table's grid, and `day_lag_index` and `week_lag_index` are the normal rows' (the contrast
    keeps to the weather values alone). A row whose ENS weather exists but whose substituted value
    is missing raises, because a silent gap would move the lag indices.

    Args:
        settings: The run settings.
        frame: The normal ENS rows of the fold, up to the end of the test month.
        weather: Hourly ERA5 and CAMS weather in the ENS units (corrected in option A).
        history: `cheat_history`'s output.
        month: The test month (a missing history value there raises).
        allow_post_origin_weather: The named look-ahead waiver, off by default.

    Returns:
        The cheat rows (same columns, order, and dtypes) and a report: the rows whose history is
        missing outside the test month (they never train).

    Raises:
        PermissionError: If the waiver is off.
        ValueError: If a substituted weather or test-month history value is missing.
    """
    require_waiver(allow_post_origin_weather=allow_post_origin_weather)
    problem = coverage_problem(weather=weather, month=month)
    if problem is not None:
        raise ValueError(problem)
    keys = ["series_id", "time"]
    names = history_column_names(settings=settings.country)
    ens_missing = pl.any_horizontal(pl.col(column).is_null() for column in WEATHER_COLUMNS)
    null_counts = frame.select(
        pl.sum_horizontal(pl.col(column).is_null() for column in WEATHER_COLUMNS).alias("nulls")
    )["nulls"]
    partial = int(((null_counts > 0) & (null_counts < len(WEATHER_COLUMNS))).sum())
    if partial:
        msg = f"{partial} ENS rows have some but not all weather columns null"
        raise ValueError(msg)
    joined = (
        frame.join(
            weather.select(*keys, *[pl.col(c).alias(f"{c}__w") for c in WEATHER_COLUMNS]),
            on=keys,
            how="left",
        )
        .join(
            history.select(*keys, *[pl.col(c).alias(f"{c}__h") for c in names]), on=keys, how="left"
        )
        .with_columns(ens_missing=ens_missing)
    )
    if joined.height != frame.height:
        msg = "the rows are not unique on series and hour, so the weather join repeated rows"
        raise ValueError(msg)
    gaps = joined.filter(
        ~pl.col("ens_missing")
        & pl.any_horizontal(pl.col(f"{c}__w").is_null() for c in WEATHER_COLUMNS)
    )
    if gaps.height:
        msg = (
            f"{gaps.height} rows have an ENS weather value and no ERA5 or CAMS value, e.g. "
            f"{gaps.select(keys).head(3).rows()}"
        )
        raise ValueError(msg)
    in_month = pl.col("local_date").dt.strftime("%Y-%m") == month
    lost = joined.filter(
        pl.any_horizontal(pl.col(c).is_not_null() & pl.col(f"{c}__h").is_null() for c in names)
    )
    if lost.filter(in_month).height:
        msg = f"{lost.filter(in_month).height} rows of {month} have no rebuilt history block"
        raise ValueError(msg)
    swapped = joined.with_columns(
        [
            pl.when(pl.col("ens_missing")).then(None).otherwise(pl.col(f"{c}__w")).alias(c)
            for c in WEATHER_COLUMNS
        ]
        + [
            pl.when(pl.col(c).is_null()).then(None).otherwise(pl.col(f"{c}__h")).alias(c)
            for c in names
        ]
    ).select(frame.columns)
    cast = swapped.with_columns(pl.col(c).cast(frame.schema[c]) for c in (*WEATHER_COLUMNS, *names))
    report = {"history_missing_outside_month": lost.height, "rows": frame.height}
    return recompute_derived(frame=cast), report


# ---------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------


def gap_share_interval(
    *, gain_by_month: dict[str, float], gap_by_month: dict[str, float], n_resamples: int = 20_000
) -> tuple[float, float, float]:
    """Return the cheat gain as a share of the K1-to-NESO gap, with a month-bootstrap interval.

    Args:
        gain_by_month: `K1` MAE minus the cheat arm's MAE, by month, in MW.
        gap_by_month: `K1` MAE minus NESO's MAE, by month, in MW.
        n_resamples: The bootstrap resamples of whole months.

    Returns:
        The share (gain over gap, in percent) and the 2.5% and 97.5% bootstrap percentiles.
    """
    months = sorted(gain_by_month)
    gain = np.array([gain_by_month[month] for month in months])
    gap = np.array([gap_by_month[month] for month in months])
    rng = np.random.default_rng(799)
    pick = rng.integers(0, len(months), size=(n_resamples, len(months)))
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = 100.0 * gain[pick].mean(axis=1) / gap[pick].mean(axis=1)
    shares = shares[np.isfinite(shares)]
    low, high = np.percentile(shares, [2.5, 97.5])
    return float(100.0 * gain.mean() / gap.mean()), float(low), float(high)


def cheat_wording(
    *,
    option: str,
    estimate: float,
    lower: float,
    upper: float,
    share: tuple[float, float, float],
    reference: str = "K1",
) -> str:
    """Word the contrast of a cheat arm against its reference (the estimate is arm minus reference).

    Args:
        option: `a` or `b`.
        estimate: The cheat arm's MAE minus the reference's, in MW (negative is a gain).
        lower: The lower bound of the 95% interval.
        upper: The upper bound.
        share: `gap_share_interval`'s output for the gain over the K1-to-NESO gap.
        reference: The reference arm's name in the sentence (`K1` or `K1-P`).

    Returns:
        The option-specific sentence of the amendment. No verdict word of the family is used.
    """
    gain = -estimate
    interval = f"95% interval {-upper:.1f} to {-lower:.1f}"
    if option == "a":
        if estimate > 0:
            return (
                "the network trained on forecasts does not use the actual weather better; the "
                f"input is not in the distribution it was trained on ({POST_ORIGIN_LABEL})"
            )
        return (
            "the trained network fed ERA5 and CAMS in place of the ENS mean lowers "
            f"{reference}'s error by {gain:.1f} MW ({interval}); {POST_ORIGIN_LABEL}"
        )
    if estimate > 0:
        return (
            f"retrained on ERA5 and CAMS weather the network is {estimate:.1f} MW worse than the "
            f"reference ({interval}); {POST_ORIGIN_LABEL}"
        )
    point, low, high = share
    comparison = (
        "more than the measured gap to NESO"
        if gain > GAP_MW
        else (
            f"{point:.0f}% of the measured gap between K1 and NESO ({GAP_MW} MW, 99.29% interval "
            f"{GAP_INTERVAL_MW[0]} to {GAP_INTERVAL_MW[1]} MW; bootstrap interval of the share "
            f"{low:.0f}% to {high:.0f}%)"
        )
    )
    return (
        "with ERA5 and CAMS weather in place of the ENS forecast, option B lowers "
        f"{reference}'s error by {gain:.1f} MW ({interval}), which is {comparison}. "
        "The weather is post-origin by design. This is an approximate ceiling for this network "
        "with the weather taken as ERA5 and CAMS, an upper bound on what better weather forecasts "
        "could give, and ERA5 is itself an estimate of the weather."
    )


def score_path(*, root: Path, name: str) -> Path:
    """Return `scores/cheat_<name>.json`; no other score file may be written by a cheat scorer.

    Raises:
        ValueError: If the name would write outside the cheat score files.
    """
    if not name.startswith(SCORE_PREFIX) or "/" in name:
        msg = f"{name} is not a cheat score file name"
        raise ValueError(msg)
    return root / "scores" / f"{name}.json"


def write_cheat_scores(*, root: Path, name: str, payload: dict[str, Any]) -> Path:
    """Write a cheat score file, marked as exploratory and never a production candidate."""
    path = score_path(root=root, name=name)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        **payload,
        "exploratory": True,
        "label": POST_ORIGIN_LABEL,
        "metric": "MAE of the median",
        "in_bonferroni_family": False,
    }
    path.write_text(json.dumps(body, indent=1, default=str))
    return path


def option_b_k1p_allowed(*, root: Path) -> bool:
    """Return whether option B's `K1-cheat` minus `K1` has a point estimate below -15 MW."""
    path = score_path(root=root, name="cheat_b")
    if not path.exists():
        return False
    record = json.loads(path.read_text()).get("contrasts", {}).get("k1-cheat minus k1")
    return record is not None and float(record["estimate"]) < K1P_TRIGGER_MW


CHEAT_ARM_FOLDERS: Final[dict[tuple[str, str], str]] = {
    ("a", K1_ARM): "k1",
    ("a", P_ARM): "k1-p",
    ("b", K1_ARM): "k1-cheat",
    ("b", P_ARM): "k1-p-cheat",
}
"""The folder name of each (option, stored arm)."""


def read_cheat_forecasts(*, folder: Path) -> pl.DataFrame:
    """Read the test rows of a cheat chain: the keys, the target, and the 11 quantiles.

    Raises:
        FileNotFoundError: If the cheat chain has not finished.
    """
    if not (folder / "done.json").exists():
        msg = f"cheat chain {folder} has not finished"
        raise FileNotFoundError(msg)
    return (
        pl.scan_parquet(folder / "predictions.parquet")
        .filter(pl.col("row_kind") == "test")
        .select("series_id", "time", "local_date", "target_mw", *QUANTILE_COLUMNS)
        .collect()
    )


def cheat_losses(
    *,
    settings: RunSettings,
    root: Path,
    source: Path,
    folders: dict[str, tuple[str, str]],
    months: list[str],
) -> pl.DataFrame:
    """Return the national per-row losses of finished cheat arms, one system per arm.

    Args:
        settings: The run settings.
        root: The experiment's data folder.
        source: Experiment 793's data folder.
        folders: Each system name mapped to its (option, folder name) under `cheat/`.
        months: The test months.

    Returns:
        The losses, with `system` the name given in `folders`.
    """
    rows = scored_national_rows(source=source, origin="09utc", months=months)
    frames = []
    for system, (option, name) in folders.items():
        for month in months:
            for seed in settings.seeds:
                folder = cheat_destination(
                    root=root, option=option, arm=name, month=month, seed=seed
                )
                losses = national_chain_losses(
                    settings=settings,
                    root=root,
                    arm=K1_ARM,
                    month=month,
                    seed=seed,
                    kind="test",
                    rows=rows,
                    forecasts=read_cheat_forecasts(folder=folder),
                )
                frames.append(losses.with_columns(system=pl.lit(system)))
    return pl.concat(frames)


def cheat_arms_finished(
    *, settings: RunSettings, root: Path, option: str, name: str, months: list[str]
) -> bool:
    """Return whether every chain of a cheat arm on the months has a `done.json`."""
    return all(
        (
            cheat_destination(root=root, option=option, arm=name, month=month, seed=seed)
            / "done.json"
        ).exists()
        for month in months
        for seed in settings.seeds
    )


def score_cheat(
    *, settings: RunSettings, root: Path, source: Path, option: str, months: list[str] | None = None
) -> dict[str, Any]:
    """Score the cheat arms of one option on the development months: MAE of the median only.

    Contrasts (exploratory, 95%, the wider of the bootstrap and t intervals): each cheat arm minus
    its stored reference (`K1` or `K1-P`), `K1-P-cheat` minus `K1-cheat`, and each cheat arm minus
    NESO's 09:00 UTC forecast. Option A scores the uncorrected rows beside the corrected ones. The
    file written is `scores/cheat_<option>.json`, and nothing else.

    Args:
        settings: The run settings.
        root: The experiment's data folder.
        source: Experiment 793's data folder.
        option: `a` or `b`.
        months: The months to score (the 41 development months by default).

    Returns:
        The payload that was written.
    """
    months = months or list(settings.country.dev_months)
    suffix = "-a" if option == "a" else ""
    candidates: dict[str, tuple[str, str]] = {
        f"k1-cheat{suffix}": (option, CHEAT_ARM_FOLDERS[(option, K1_ARM)]),
        f"k1-p-cheat{suffix}": (option, CHEAT_ARM_FOLDERS[(option, P_ARM)]),
    }
    if option == "a":
        candidates |= {
            "k1-cheat-a-uncorrected": ("a", "k1-uncorrected"),
            "k1-p-cheat-a-uncorrected": ("a", "k1-p-uncorrected"),
        }
    finished = {
        system: where
        for system, where in candidates.items()
        if cheat_arms_finished(
            settings=settings, root=root, option=where[0], name=where[1], months=months
        )
    }
    stored = [K1_ARM] + ([P_ARM] if any("-p-" in system for system in finished) else [])
    reference, _ = gather(
        settings=settings,
        root=root,
        arms_seeds=dict.fromkeys(stored, settings.seeds),
        months=months,
        source=source,
        benchmark_systems=["neso"],
    )
    losses = pl.concat(
        [
            reference,
            cheat_losses(
                settings=settings, root=root, source=source, folders=finished, months=months
            ),
        ],
        how="vertical_relaxed",
    )
    pairs: dict[str, tuple[str, str]] = {}
    for system in finished:
        base = P_ARM if "-p-" in system else K1_ARM
        pairs[f"{system} minus {base}"] = (system, base)
        pairs[f"{system} minus neso"] = (system, "neso")
    if f"k1-cheat{suffix}" in finished and f"k1-p-cheat{suffix}" in finished:
        pairs[f"k1-p-cheat{suffix} minus k1-cheat{suffix}"] = (
            f"k1-p-cheat{suffix}",
            f"k1-cheat{suffix}",
        )
    contrasts = {
        name: pair_with_bounds(losses=losses, treatment=treatment, reference=ref)
        for name, (treatment, ref) in pairs.items()
    }
    k1_mae = monthly_mean_mae(losses=losses, arm=K1_ARM)
    neso_mae = monthly_mean_mae(losses=losses, arm="neso")
    gap = {month: k1_mae[month] - neso_mae[month] for month in months}
    wording: dict[str, str] = {}
    for name, result in contrasts.items():
        if name.endswith((f" minus {K1_ARM}", f" minus {P_ARM}")):
            system = name.split(" minus ")[0]
            mae = monthly_mean_mae(losses=losses, arm=system)
            base_mae = monthly_mean_mae(losses=losses, arm=P_ARM if "-p-" in system else K1_ARM)
            share = gap_share_interval(
                gain_by_month={month: base_mae[month] - mae[month] for month in months},
                gap_by_month=gap,
            )
            wording[name] = cheat_wording(
                option=option,
                estimate=float(result["estimate"]),
                lower=float(result["wider_lower"]),
                upper=float(result["wider_upper"]),
                share=share,
                reference="K1-P" if "-p-" in system else "K1",
            )
    payload = {
        "option": option,
        "months": months,
        "arms_scored": sorted(finished),
        "arms_not_finished": sorted(set(candidates) - set(finished)),
        "contrasts": contrasts,
        "wording": wording,
    }
    write_cheat_scores(root=root, name=f"cheat_{option}", payload=payload)
    return payload
