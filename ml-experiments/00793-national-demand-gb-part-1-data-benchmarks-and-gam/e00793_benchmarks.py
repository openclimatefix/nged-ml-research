"""Experiment 793: the national and regional benchmarks, per origin and development month.

National benchmarks, each hourly against INDO:

- `neso`: NESO's NDF as the origin could read it (`ndf_<origin>.parquet`: each half-hour from the
  newest issue published by the origin that covers it); at 09:00 UTC also `neso_0930`, the same
  rule at 09:30 UTC (the sensitivity row).
- `neso_debiased`: `neso` minus its mean error (forecast minus INDO) at the same local hour over
  the 28 local days ending 2 days before the target day, where at least 14 such errors exist.
- `last_week`: INDO at the same local hour 7 local days before, else 14.
- `climatology`: the mean INDO of the same calendar month, local hour, and weekday or weekend over
  the fold's training rows (from `gam_training_start` to the fold's target cutoff, lockdowns out).

Regional benchmarks, per GSP group, hourly against the SF settlement run (and R3 where it exists):
`last_week` (column `last_week_mw`) from `regional_last_week_<origin>.parquet`, and `climatology`
over the fold's training rows as the newest settlement run published by the fold's target cutoff had
them.

Every row carries the provenance that `e00793_lookahead.benchmark_rules` and `regional_rules`
check; both are asserted before anything is written.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_benchmarks.py [--smoke --month 2025-01]
```
"""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl
from e00778_gate import by_local_hour_days_later, month_bounds
from e00793_gate import check_months, gate_or_smoke
from e00793_lookahead import benchmark_rules, check_frame, regional_rules
from e00793_settings import EXPERIMENT_DIR, GB, GB_793, GB_PATHS, GbOrigin
from e00793_sources import agv_vintage, hourly_mean, read_agv
from e00793_tables import with_local

TABLES: Final[Path] = EXPERIMENT_DIR / "tables"
WEEKEND_FIRST_WEEKDAY: Final[int] = 6


def _weekend() -> pl.Expr:
    """Return whether the local date is a Saturday or Sunday."""
    return pl.col("local_date").dt.weekday() >= WEEKEND_FIRST_WEEKDAY


def last_week(*, national: pl.DataFrame) -> pl.DataFrame:
    """Return INDO at the same local hour 7 local days before, else 14, with its provenance.

    Args:
        national: `national_hourly.parquet`.

    Returns:
        Columns `local_date`, `local_hour`, `last_week`, `last_week_end`,
        `last_week_publish_time`, and `last_week_fallback`.
    """
    source = national.select("time", "target", "target_publish_time")
    lags = [
        by_local_hour_days_later(settings=GB, source=source, days=days, by=[]).with_columns(
            back=pl.lit(days)
        )
        for days in (7, 14)
    ]
    return (
        pl.concat(lags)
        .filter(pl.col("target").is_not_null())
        .sort("local_date", "local_hour", "back")
        .group_by("local_date", "local_hour", maintain_order=True)
        .first()
        .select(
            "local_date",
            "local_hour",
            last_week="target",
            last_week_end=pl.col("lag_time") + pl.duration(hours=1),
            last_week_publish_time="target_publish_time",
            last_week_fallback=pl.col("back") == 14,
        )
    )


def debiased(*, forecasts: pl.DataFrame) -> pl.DataFrame:
    """Add `neso_debiased` and `debias_window_end` to NESO's forecasts.

    Only days from NESO's first forecast onward are joined to the errors: an earlier day's window
    holds no error, so its debiased forecast is null either way, and skipping those days keeps the
    join small.

    Args:
        forecasts: Rows with `local_date`, `local_hour`, `time`, `target`, and `neso`.

    Returns:
        The rows with the debiased forecast (null where fewer than 14 errors exist).
    """
    first_forecast = forecasts.filter(pl.col("neso").is_not_null())["local_date"].min()
    errors = forecasts.filter(pl.col("target").is_not_null() & pl.col("neso").is_not_null()).select(
        "local_hour",
        error_date="local_date",
        error=pl.col("neso") - pl.col("target"),
        error_end=pl.col("time") + pl.duration(hours=1),
    )
    windows = (
        forecasts.filter(pl.col("local_date") >= first_forecast)
        .select("local_date", "local_hour")
        .unique()
        .join(errors, on="local_hour", how="inner")
        .filter(
            pl.col("error_date").is_between(
                pl.col("local_date")
                - pl.duration(days=GB_793.debias_gap_days + GB_793.lookback_days - 1),
                pl.col("local_date") - pl.duration(days=GB_793.debias_gap_days),
            )
        )
    )
    bias = windows.group_by("local_date", "local_hour").agg(
        bias=pl.when(pl.len() >= GB_793.min_lookback_values).then(pl.col("error").mean()),
        debias_window_end=pl.col("error_end").max(),
    )
    return forecasts.join(bias, on=["local_date", "local_hour"], how="left").with_columns(
        neso_debiased=pl.col("neso") - pl.col("bias")
    )


def climatology(*, national: pl.DataFrame, first_day: date) -> pl.DataFrame:
    """Return the fold's climatology by month, local hour, and weekend flag.

    Args:
        national: `national_hourly.parquet`.
        first_day: The fold's first day.

    Returns:
        Columns `month`, `local_hour`, `weekend`, `climatology`, and `climatology_train_end`.
    """
    cutoff = datetime.combine(first_day, datetime.min.time()) - timedelta(
        days=GB_793.target_cutoff_days
    )
    rows = national.filter(
        (pl.col("local_date") >= GB_793.gam_training_start)
        & (pl.col("time") + pl.duration(hours=1) <= cutoff)
        & ~pl.col("lockdown")
        & pl.col("target").is_not_null()
    )
    return rows.group_by(
        month=pl.col("local_date").dt.month(), local_hour="local_hour", weekend=_weekend()
    ).agg(
        climatology=pl.col("target").mean(),
        climatology_train_end=(pl.col("time") + pl.duration(hours=1)).max(),
    )


def national_benchmarks(*, origin: GbOrigin, months: list[str], tables: Path) -> pl.DataFrame:
    """Return every national benchmark of one origin for the months, checked.

    Args:
        origin: The origin.
        months: The development months.
        tables: The folder of the tables: the experiment's, or the smoke run's.

    Returns:
        One row per target hour of the months with INDO.
    """
    national = pl.read_parquet(tables / "national_hourly.parquet")
    ndf = pl.read_parquet(tables / f"ndf_{origin.name}.parquet").select(
        "time", neso="neso_mw", ndf_publish_time="ndf_publish_time"
    )
    rows = national.select("time", "local_date", "local_hour", "summer_time", "target").join(
        ndf, on="time", how="left"
    )
    rows = debiased(forecasts=rows).join(
        last_week(national=national), on=["local_date", "local_hour"], how="left"
    )
    if origin == GB_793.headline:
        sensitivity = pl.read_parquet(tables / f"ndf_{origin.name}_sensitivity.parquet").select(
            "time", neso_0930="neso_mw", ndf_0930_publish_time="ndf_publish_time"
        )
        rows = rows.join(sensitivity, on="time", how="left")
    pieces = []
    for month in months:
        first, last = month_bounds(month=month)
        part = rows.filter(pl.col("local_date").is_between(first, last)).with_columns(
            month=pl.col("local_date").dt.month(), weekend=_weekend()
        )
        part = part.join(
            climatology(national=national, first_day=first),
            on=["month", "local_hour", "weekend"],
            how="left",
        ).with_columns(fold_month=pl.lit(month), fold_first_day=pl.lit(first))
        pieces.append(part)
    frame = pl.concat(pieces).with_columns(origin=pl.lit(origin.name))
    frame = frame.with_columns(
        decision_time=pl.col("local_date").cast(pl.Datetime("us"))
        - pl.duration(days=1)
        + pl.duration(hours=origin.hour_utc),
        scored=pl.col("target").is_not_null() & pl.col("neso").is_not_null(),
    )
    check_frame(frame=frame.filter(pl.col("neso").is_not_null()), rules=benchmark_rules())
    if "neso_0930" in frame.columns:
        check_frame(
            frame=frame.filter(pl.col("neso_0930").is_not_null()).with_columns(
                decision_time=pl.col("decision_time")
                + pl.duration(minutes=GB_793.sensitivity_minutes),
                ndf_publish_time="ndf_0930_publish_time",
            ),
            rules=benchmark_rules()[:1],
        )
    return frame.sort("time")


def regional_benchmarks(
    *, origin: GbOrigin, months: list[str], agv: pl.DataFrame, tables: Path
) -> pl.DataFrame:
    """Return the regional benchmarks of one origin for the months, checked.

    Args:
        origin: The origin.
        months: The development months.
        agv: The output of `read_agv`.
        tables: The folder of the tables: the experiment's, or the smoke run's.

    Returns:
        One row per group and target hour with an SF value: `sf_mw`, `r3_mw`,
        `estimated_share`, `last_week_mw`, `climatology`, and their provenance.
    """
    regional = pl.read_parquet(tables / "regional_hourly.parquet")
    lagged = pl.read_parquet(tables / f"regional_last_week_{origin.name}.parquet")
    pieces = []
    for month in months:
        first, last = month_bounds(month=month)
        cutoff = datetime.combine(first, datetime.min.time()) - timedelta(
            days=GB_793.target_cutoff_days
        )
        vintage = agv_vintage(agv=agv, decision_time=cutoff)
        training = (
            hourly_mean(frame=vintage, value="net_mw", by=("gsp_group",))
            .filter(pl.col("time") + pl.duration(hours=1) <= cutoff)
            .pipe(lambda rows: with_local(frame=rows))
        )
        climate = training.group_by(
            "gsp_group",
            month=pl.col("local_date").dt.month(),
            local_hour="local_hour",
            weekend=_weekend(),
        ).agg(climatology=pl.col("net_mw").mean())
        part = (
            regional.filter(pl.col("local_date").is_between(first, last))
            .with_columns(month=pl.col("local_date").dt.month(), weekend=_weekend())
            .join(climate, on=["gsp_group", "month", "local_hour", "weekend"], how="left")
            .join(lagged, on=["local_date", "gsp_group", "local_hour"], how="left")
            .with_columns(
                fold_month=pl.lit(month),
                fold_first_day=pl.lit(first),
                climatology_vintage=pl.lit(vintage["published_at"].max(), dtype=pl.Datetime("us")),
            )
        )
        pieces.append(part)
    frame = pl.concat(pieces).with_columns(origin=pl.lit(origin.name))
    check_frame(frame=frame, rules=regional_rules())
    return frame.sort("gsp_group", "time")


def main() -> None:
    """Write the benchmarks of every origin."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", action="append", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, marker="code_review")
    months = args.month or list(GB.dev_months)
    check_months(months=months, sealed=args.sealed, smoke=args.smoke)
    tables = root / "tables" if args.smoke else TABLES
    out = root / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    agv = read_agv(path=GB_PATHS.agv, publication_delay_days=GB_793.agv_publication_delay_days)
    for origin in GB_793.origins:
        national = national_benchmarks(origin=origin, months=months, tables=tables)
        national.write_parquet(out / f"national_{origin.name}.parquet")
        regional = regional_benchmarks(origin=origin, months=months, agv=agv, tables=tables)
        regional.write_parquet(out / f"regional_{origin.name}.parquet")
        print(
            f"{origin.name}: {national.height} national rows ({int(national['scored'].sum())} "
            f"scored), {regional.height} regional rows; every row passes the look-ahead rules."
        )


if __name__ == "__main__":
    main()
