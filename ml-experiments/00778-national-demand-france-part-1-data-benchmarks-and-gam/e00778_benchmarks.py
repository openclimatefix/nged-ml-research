"""Experiment 778: the four benchmarks, on every hour of the test months.

- `rte`: RTE's day-ahead forecast as ENTSO-E publishes it.
- `rte_debiased`: RTE's forecast minus RTE's mean error (forecast minus actual) at the same local
  hour over the `lookback_days` local days ending `lookback_gap_days` before the target day, where
  ENTSO-E reported both, neither was filled, and RTE published its forecast that day. Fewer than
  `min_lookback_values` days gives no correction. Day D's window ends with day D-2, whose last hour
  ended before every origin; `rte_bias_window_end` is the end of the newest hour the window read.
- `last_week`: ENTSO-E's actual load of the same local hour 7 local days before; where that hour
  was filled or missing, 14 local days before. `last_week_end` is the end of the hour read.
- `climatology`: the mean actual load of the same local month, local hour, and weekday or weekend
  over the fold's training rows (from `training_start` to `embargo_days` before the month's first
  day, without the lockdowns). `baseline_forecasters.climatology.ClimatologyForecaster` reads the
  production contracts' frames and the British clock, so this is its closest equivalent: the same
  grouping, with the mean in place of the pooled quantiles. `train_features_end` is the end of the
  newest training hour read.

No benchmark depends on the origin, so the same forecasts are saved under both origins' row sets,
after `e00778_lookahead.check_benchmark_frame` has checked them against each origin.
Run after `e00778_tables.py` (a real run needs the `smoke_review` marker):

```bash
.venv/bin/python ml-experiments/<this folder>/e00778_benchmarks.py [--smoke --month 2026-11]
```
"""

import argparse
from datetime import timedelta

import polars as pl
from e00778_gate import (
    add_common_arguments,
    by_local_hour_days_later,
    check_months,
    gate_or_smoke,
    month_bounds,
)
from e00778_lookahead import check_benchmark_frame
from e00778_settings import SETTINGS_BY_NAME, CountrySettings
from studies.experiment_store import write_predictions

BENCHMARKS = ("rte", "rte_debiased", "last_week", "climatology")
WEEKEND_FIRST_DAY = 6
"""Saturday in Polars' ISO weekday numbering."""
DAYS_PER_WEEK = 7


def debiased_rte(*, settings: CountrySettings, national: pl.DataFrame) -> pl.DataFrame:
    """Return RTE's trailing mean error per local date and local hour.

    Args:
        settings: The country settings.
        national: The national table.

    Returns:
        Columns `local_date`, `local_hour`, `rte_bias_mw`, `rte_bias_n`, and
        `rte_bias_window_end` (the end of the newest hour the window read).
    """
    errors = (
        national.filter(
            ~pl.col("actual_filled")
            & ~pl.col("forecast_filled")
            & pl.col("forecast_published")
            & pl.col("actual_mw").is_not_null()
            & pl.col("forecast_mw").is_not_null()
        )
        .group_by("local_date", "local_hour")
        .agg(
            error=(pl.col("forecast_mw") - pl.col("actual_mw")).mean(),
            error_end=(pl.col("time") + pl.duration(hours=1)).max(),
        )
    )
    days = national.select("local_date").unique()
    grid = (
        days.join(pl.DataFrame({"local_hour": pl.Series(range(24), dtype=pl.Int8)}), how="cross")
        .join(errors, on=["local_date", "local_hour"], how="left")
        .sort("local_hour", "local_date")
    )
    offset = settings.lookback_days + settings.lookback_gap_days
    rolled = grid.rolling(
        index_column="local_date",
        period=f"{settings.lookback_days}d",
        offset=f"-{offset}d",
        closed="right",
        group_by="local_hour",
    ).agg(
        mean=pl.col("error").mean(),
        rte_bias_n=pl.col("error").count(),
        rte_bias_window_end=pl.col("error_end").max(),
    )
    return rolled.select(
        "local_date",
        "local_hour",
        "rte_bias_n",
        "rte_bias_window_end",
        rte_bias_mw=pl.when(pl.col("rte_bias_n") >= settings.min_lookback_values)
        .then(pl.col("mean"))
        .otherwise(0.0),
    )


def climatology(*, settings: CountrySettings, national: pl.DataFrame, month: str) -> pl.DataFrame:
    """Return the climatology of one test month from its fold's training rows.

    Args:
        settings: The country settings.
        national: The national table.
        month: The test month, `YYYY-MM`.

    Returns:
        Columns `month_of_year`, `local_hour`, `weekend`, `climatology`, and
        `train_features_end` (the end of the newest training hour read, the same on every row).
    """
    first, _ = month_bounds(month=month)
    train_end = first - timedelta(days=settings.embargo_days)
    training = national.filter(
        pl.col("local_date").is_between(settings.training_start, train_end)
        & ~pl.col("lockdown")
        & ~pl.col("actual_filled")
        & pl.col("actual_mw").is_not_null()
    )
    newest = training.select((pl.col("time") + pl.duration(hours=1)).max()).item()
    return (
        training.with_columns(
            month_of_year=pl.col("local_date").dt.month(),
            weekend=pl.col("local_date").dt.weekday() >= WEEKEND_FIRST_DAY,
        )
        .group_by("month_of_year", "local_hour", "weekend")
        .agg(climatology=pl.col("actual_mw").mean())
        .with_columns(train_features_end=pl.lit(newest, dtype=pl.Datetime("us")))
    )


def benchmark_forecasts(
    *, settings: CountrySettings, national: pl.DataFrame, months: list[str]
) -> pl.DataFrame:
    """Return every benchmark's forecast of every hour of the months.

    Args:
        settings: The country settings.
        national: The national table.
        months: The test months.

    Returns:
        Columns `time`, `local_date`, `local_hour`, `month`, `actual_mw`, `scored`, one column per
        benchmark, `last_week_fallback`, and the provenance columns `rte_bias_n`,
        `rte_bias_window_end`, `last_week_end`, and `train_features_end`.
    """
    unfilled = national.select(
        "time", value=pl.when(~pl.col("actual_filled")).then(pl.col("actual_mw"))
    )
    lags = {
        name: by_local_hour_days_later(settings=settings, source=unfilled, days=days, by=[]).select(
            "local_date",
            "local_hour",
            pl.col("value").alias(name),
            (pl.col("lag_time") + pl.duration(hours=1)).alias(f"{name}_end"),
        )
        for name, days in (("week", DAYS_PER_WEEK), ("fortnight", 2 * DAYS_PER_WEEK))
    }
    bias = debiased_rte(settings=settings, national=national)
    frames = []
    for month in months:
        first, last = month_bounds(month=month)
        rows = (
            national.filter(pl.col("local_date").is_between(first, last))
            .with_columns(
                month=pl.lit(month),
                month_of_year=pl.col("local_date").dt.month(),
                weekend=pl.col("local_date").dt.weekday() >= WEEKEND_FIRST_DAY,
            )
            .join(bias, on=["local_date", "local_hour"], how="left")
            .join(lags["week"], on=["local_date", "local_hour"], how="left")
            .join(lags["fortnight"], on=["local_date", "local_hour"], how="left")
            .join(
                climatology(settings=settings, national=national, month=month),
                on=["month_of_year", "local_hour", "weekend"],
                how="left",
            )
        )
        frames.append(
            rows.select(
                "time",
                "local_date",
                "local_hour",
                "month",
                "actual_mw",
                "scored",
                "rte_bias_n",
                "rte_bias_window_end",
                rte="forecast_mw",
                rte_debiased=pl.col("forecast_mw") - pl.col("rte_bias_mw"),
                last_week=pl.coalesce("week", "fortnight"),
                last_week_fallback=pl.col("week").is_null(),
                last_week_end=pl.when(pl.col("week").is_not_null())
                .then(pl.col("week_end"))
                .when(pl.col("fortnight").is_not_null())
                .then(pl.col("fortnight_end")),
                train_features_end="train_features_end",
                climatology="climatology",
            )
        )
    return pl.concat(frames).sort("time")


def main() -> None:
    """Build the benchmarks of the development months, or of `--month`."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--month", action="append", default=None, help="a test month (repeatable)")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, marker="smoke_review", smoke=args.smoke, smoke_dir=args.smoke_dir
    )
    national = pl.read_parquet(root / "tables" / "national_hourly.parquet")
    months = args.month or list(settings.dev_months)
    check_months(settings=settings, months=months, sealed=args.sealed)
    frame = benchmark_forecasts(settings=settings, national=national, months=months)
    for origin in settings.origins:
        check_benchmark_frame(settings=settings, origin=origin, frame=frame)
        print(f"Benchmarks pass the look-ahead rules at {origin.name}.", flush=True)
    out = root / "fits"
    out.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out / "benchmarks.parquet")
    scored = frame.filter(pl.col("scored"))
    short = scored.filter(pl.col("rte_bias_n") < settings.min_lookback_values).height
    print(
        f"Benchmarks: {frame.height} hours, {scored.height} scored; scored hours without a "
        "forecast: "
        + ", ".join(f"{name} {scored[name].null_count()}" for name in BENCHMARKS)
        + f"; last week read 14 days back on {scored['last_week_fallback'].sum()} hours; "
        f"RTE bias window short on {short} hours.",
        flush=True,
    )
    if not args.smoke:
        for origin in settings.origins:
            for name in BENCHMARKS:
                write_predictions(
                    experiment_id=settings.experiment_id,
                    name=f"{name.replace('_', '-')}-{origin.name}",
                    frame=scored.select(
                        valid_time=pl.col("time").dt.replace_time_zone("UTC"),
                        local_date="local_date",
                        quantile=pl.lit(0.5),
                        forecast_mw=pl.col(name),
                    ),
                    kind="quantiles",
                    row_set_id=origin.row_set_id,
                )


if __name__ == "__main__":
    main()
