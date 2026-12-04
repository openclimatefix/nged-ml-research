"""Recentre arm R's stored forecasts by the median of recent errors, and score every arm.

For each series, seed, and origin, the shift is the median of (reading minus median forecast) over
the readings whose valid time lies in the trailing K days up to the native 09:00 UTC origin minus
3.5 hours. Each reading's error comes from the stored forecast of the latest earlier origin at lead
day 0 (lead under 24 hours), so every reading has exactly one error. The shift times the arm's
fraction is added to all 13 quantiles.

Run: `python e00748_shift.py`. Writes `losses/<arm>.parquet` and `shifts.parquet` under the
experiment's data folder.
"""

from datetime import timedelta

import e00748_common as c
import numpy as np
import polars as pl


def lead0_errors(*, forecasts: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Return one error per reading from the forecast at lead day 0.

    Args:
        forecasts: One series and seed, every origin, with `q50`.
        truth: The readings.

    Returns:
        `valid_time` and `error` (reading minus median forecast), sorted by valid time, from the
        rows whose valid time is under 24 hours after the 12:00 UTC origin.
    """
    lead0 = forecasts.filter(
        pl.col("valid_time") < pl.col("power_fcst_init_time") + timedelta(days=1)
    )
    if lead0.select("valid_time").is_duplicated().any():
        msg = "two lead-day-0 forecasts for one valid time"
        raise ValueError(msg)
    return (
        lead0.join(truth, on=["time_series_id", "valid_time"], how="inner")
        .select("valid_time", error=pl.col("observed") - pl.col("q50"))
        .sort("valid_time")
    )


def trailing_shifts(
    *, errors: pl.DataFrame, native_inits: np.ndarray, days: int, min_errors: int = c.MIN_ERRORS
) -> tuple[np.ndarray, np.ndarray]:
    """Return the median error over the trailing window of each origin, and the error count.

    Args:
        errors: `valid_time` and `error`, sorted by valid time.
        native_inits: Each origin's native 09:00 UTC time, as datetime64[us].
        days: The trailing window's length in days.
        min_errors: The fewest errors that give a non-zero shift.

    Returns:
        The shift per origin (zero where fewer than `min_errors` errors exist), and the count of
        errors behind it.
    """
    times = errors["valid_time"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")
    values = errors["error"].to_numpy()
    cutoff = native_inits - np.timedelta64(int(c.LAG_CAP.total_seconds()), "s")
    start = cutoff - np.timedelta64(days, "D")
    hi = np.searchsorted(times, cutoff, side="right")
    lo = np.searchsorted(times, start, side="right")
    shifts = np.zeros(len(native_inits))
    counts = hi - lo
    for i in range(len(native_inits)):
        if counts[i] >= min_errors:
            shifts[i] = float(np.median(values[lo[i] : hi[i]]))
    return shifts, counts


def recentre(
    *, forecasts: pl.DataFrame, truth: pl.DataFrame, days: int, fraction: float
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Shift every quantile of one series and seed by its trailing median error.

    Args:
        forecasts: One series and seed, every origin.
        truth: The readings.
        days: The trailing window in days.
        fraction: The share of the median error applied.

    Returns:
        The shifted forecasts, and one row per origin with the shift and the error count.
    """
    errors = lead0_errors(forecasts=forecasts, truth=truth)
    origins = forecasts.select("power_fcst_init_time", "native_init").unique().sort("native_init")
    natives = origins["native_init"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")
    shifts, counts = trailing_shifts(errors=errors, native_inits=natives, days=days)
    table = origins.with_columns(
        shift=pl.Series(fraction * shifts), n_errors=pl.Series(counts, dtype=pl.Int64)
    )
    shifted = forecasts.join(
        table.select("power_fcst_init_time", "shift"), on="power_fcst_init_time", how="left"
    ).with_columns([pl.col(q) + pl.col("shift") for q in c.COLUMNS])
    return shifted.drop("shift"), table


def is_day() -> pl.Expr:
    """Return whether a row's valid hour is 09:00 to 15:30 UTC, the midday block of S28dn."""
    return pl.col("valid_time").dt.hour().is_between(c.DAY_HOURS[0], c.DAY_HOURS[1])


def recentre_day_night(*, forecasts: pl.DataFrame, truth: pl.DataFrame, days: int) -> pl.DataFrame:
    """Shift the midday rows and the other rows by separate trailing median errors (S28dn).

    Args:
        forecasts: One series and seed, every origin.
        truth: The readings.
        days: The trailing window in days.

    Returns:
        The shifted forecasts.
    """
    errors = lead0_errors(forecasts=forecasts, truth=truth)
    origins = forecasts.select("power_fcst_init_time", "native_init").unique().sort("native_init")
    natives = origins["native_init"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")
    parts = []
    for day in (True, False):
        block = errors.filter(is_day() == day)
        # 3 days of this block's own half-hours: 14 a day at midday, 34 a day otherwise.
        per_day = (
            2 * (c.DAY_HOURS[1] - c.DAY_HOURS[0] + 1)
            if day
            else 48 - 2 * (c.DAY_HOURS[1] - c.DAY_HOURS[0] + 1)
        )
        shifts, _ = trailing_shifts(
            errors=block, native_inits=natives, days=days, min_errors=3 * per_day
        )
        table = origins.select("power_fcst_init_time", shift=pl.Series(shifts))
        rows = forecasts.filter(is_day() == day).join(table, on="power_fcst_init_time", how="left")
        parts.append(rows.with_columns([pl.col(q) + pl.col("shift") for q in c.COLUMNS]))
    return pl.concat(parts).drop("shift")


def oracle(*, scored: pl.DataFrame) -> pl.DataFrame:
    """Remove each origin month's own median error, with hindsight (the headroom, exploratory).

    Args:
        scored: One series and seed, joined to its readings.

    Returns:
        The forecasts shifted by the month's median of (reading minus median forecast).
    """
    month = pl.col("power_fcst_init_time").dt.strftime("%Y-%m")
    shift = (pl.col("observed") - pl.col("q50")).median().over(month)
    return (
        scored.with_columns(shift=shift)
        .with_columns([pl.col(q) + pl.col("shift") for q in c.COLUMNS])
        .drop("shift")
    )


def main() -> None:
    """Score arm R and the four recentring arms for both series and seeds, and write the losses."""
    truth = c.load_truth()
    out = c.OUT / "losses"
    out.mkdir(parents=True, exist_ok=True)
    per_arm: dict[str, list[pl.DataFrame]] = {a: [] for a in ["R", *c.ARMS, *c.EXPLORATORY]}
    shift_tables = []
    for seed in c.SEEDS:
        forecasts = pl.concat([c.load_forecasts(month=m, seed=seed) for m in c.MONTHS])
        for series in (c.SERIES_28, c.SERIES_27):
            one = forecasts.filter(pl.col("time_series_id") == series)
            scored = one.join(truth, on=["time_series_id", "valid_time"], how="inner")
            per_arm["R"].append(c.score(frame=scored))
            per_arm["oracle"].append(c.score(frame=oracle(scored=scored)))
            dn = recentre_day_night(forecasts=one, truth=truth, days=28)
            dn = dn.join(truth, on=["time_series_id", "valid_time"], how="inner")
            per_arm["S28dn"].append(c.score(frame=dn))
            for arm, (days, fraction) in c.ARMS.items():
                shifted, table = recentre(forecasts=one, truth=truth, days=days, fraction=fraction)
                joined = shifted.join(truth, on=["time_series_id", "valid_time"], how="inner")
                per_arm[arm].append(c.score(frame=joined))
                shift_tables.append(
                    table.with_columns(arm=pl.lit(arm), seed=pl.lit(seed), time_series_id=series)
                )
    for arm, parts in per_arm.items():
        frame = pl.concat(parts).sort(
            "time_series_id", "seed", "power_fcst_init_time", "valid_time"
        )
        tmp = out / f".{arm}.parquet.tmp"
        frame.write_parquet(tmp)
        tmp.replace(out / f"{arm}.parquet")
        print(f"{arm}: {frame.height} rows", flush=True)
    pl.concat(shift_tables).write_parquet(c.OUT / "shifts.parquet")


if __name__ == "__main__":
    main()
