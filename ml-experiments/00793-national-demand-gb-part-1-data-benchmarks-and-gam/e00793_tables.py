"""Experiment 793: build the tables every later step reads, in the experiment's `tables/` folder.

Every row is hourly, labelled by the start of its UTC hour, with `local_date`, `local_hour`, and
`summer_time` in `Europe/London`; a local day holds 24 rows, or 23 and 25 on the days the clocks
change. An hour's value is the mean of its two half-hours and exists only where both do.

Tables, and the look-ahead decision each one records:

- `national_hourly.parquet`: INDO (`target`, MW) with `target_publish_time`, the later of its two
  half-hours' publication times, and NESO's settlement national demand (`nd_settlement_mw`) for the
  INDO-against-settlement survey. `lockdown` flags the British lockdowns.
- `calendar_daily.parquet`: the bank holidays of England and Wales.
- `origins_<origin>.parquet`: one row per target local date: `origin_time`, the permitted ENS run,
  the run read (`ens_init_time`, the newest run at or before the permitted run whose Dynamical
  commit time is at or before the origin; the previous run on a late day or a day with no run) and
  its `ens_available_at`, `ens_fallback`, and the embedded solar capacity the origin could read
  (`solar_capacity_mw`, `capacity_issue_time`, `capacity_from_archive`).
- `ndf_<origin>.parquet` (and `ndf_09utc_sensitivity.parquet`, decided 30 minutes after the
  origin): NESO's NDF, each half-hour from the newest issue published by the decision time that
  covers it, hourly, with `ndf_publish_time`.
- `era5_national.parquet`: Great Britain's population-weighted ERA5 temperature (`t2m_c`, the mean
  of the stamps that start and end the hour) and short-wave radiation (`ssrd_w_m2`, the hour's
  accumulation, ERA5's stamp at the hour's end).
- `ens_correction.parquet`: per target local date and UTC hour, the mean of corrected-ENS-minus-
  ERA5 differences over the 28 UTC days ending 8 days before the target day's local midnight, the
  ENS of each day X read from run X-1 (leads 24 to 47 hours), with `correction_window_end` (the
  end of the newest ERA5 hour read) and `correction_values`.
- `ens_day_ahead.parquet`: for every hour, the corrected national ENS mean of the run 1 UTC day
  before (the GAM's temperature and short-wave radiation once ERA5 stops), with its run and
  correction window.
- `regional_hourly.parquet`: each GSP group's signed AGV in MW on the SF run (`sf_mw`) and the R3
  run (`r3_mw`), and the estimated share of each group-hour from experiment 773's per-GSP
  half-hours (`estimated_share`, null before December 2021).
- `regional_last_week_<origin>.parquet`: per target day, group, and hour, the group's value at the
  same local hour 7 local days before (else 14) in the newest settlement run published by the
  origin, with the run, `published_at`, and `week_lag_fallback`.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_tables.py [--only national,ndf] [--smoke]
```
"""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl
from e00778_gate import local_columns
from e00778_tables import in_lockdown
from e00793_dynamical import COMMIT_TIMES, available_run, permitted_run
from e00793_ens import ENS_HOURLY_DIR, read_ens_hourly
from e00793_gate import check_months, gate_or_smoke
from e00793_settings import (
    EXPERIMENT_DIR,
    GB,
    GB_793,
    GB_PATHS,
    GB_REGIONS,
    NATIONAL_SERIES_ID,
    GbOrigin,
    GbSettings,
)
from e00793_sources import (
    agv_run,
    bank_holidays,
    capacity_as_of,
    hourly_mean,
    local_date_of,
    local_midnight_utc,
    ndf_as_of,
    read_agv,
    read_embedded_capacity,
    read_historic_demand,
    read_indo,
    read_ndf,
)

TABLES_DIR: Final[Path] = EXPERIMENT_DIR / "tables"
FIRST_DAY: Final[date] = date(2016, 3, 1)
KELVIN: Final[float] = 273.15
SECONDS_PER_HOUR: Final[float] = 3600.0
CORRECTED: Final[dict[str, str]] = {
    "temperature_2m": "t2m_c",
    "downward_short_wave_radiation_flux_surface": "ssrd_w_m2",
}
"""The ENS variables corrected to ERA5, and the ERA5 column each is compared with."""
TABLES: Final[tuple[str, ...]] = (
    "national",
    "calendar",
    "origins",
    "ndf",
    "era5",
    "correction",
    "day_ahead",
    "regional",
)


def origin_time(*, target_day: date, origin: GbOrigin) -> datetime:
    """Return the origin of a target day: `hour_utc` on the UTC day before, naive UTC."""
    return datetime.combine(target_day - timedelta(days=1), datetime.min.time()) + timedelta(
        hours=origin.hour_utc
    )


def measured_cutoff(*, settings: GbSettings, target_day: date, origin: GbOrigin) -> datetime:
    """Return the newest end a measured national hour may have at the origin."""
    return origin_time(target_day=target_day, origin=origin) - timedelta(
        hours=settings.measured_lag_hours
    )


def target_days(*, first: date, last: date) -> list[date]:
    """Return every local date from `first` to `last`, both included."""
    return [first + timedelta(days=offset) for offset in range((last - first).days + 1)]


def with_local(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `local_date`, `local_hour`, and `summer_time` to a frame with a naive UTC `time`."""
    local = local_columns(settings=GB, time=pl.col("time"))
    return frame.with_columns(
        local_date=local["local_date"],
        local_hour=local["local_hour"],
        summer_time=local["summer_time"],
    )


# ---------------------------------------------------------------------------------------------
# National
# ---------------------------------------------------------------------------------------------


def build_national() -> pl.DataFrame:
    """Return INDO by hour with its publication time, and settlement ND beside it."""
    indo = read_indo(path=GB_PATHS.indo)
    target = hourly_mean(frame=indo, value="indo_mw").rename({"indo_mw": "target"})
    published = (
        indo.with_columns(hour=pl.col("time").dt.truncate("1h"))
        .group_by("hour")
        .agg(target_publish_time=pl.col("publish_time").max())
        .rename({"hour": "time"})
    )
    historic = hourly_mean(frame=read_historic_demand(path=GB_PATHS.historic_demand), value="nd_mw")
    frame = (
        target.join(published, on="time", how="left")
        .join(historic.rename({"nd_mw": "nd_settlement_mw"}), on="time", how="left")
        .pipe(lambda rows: with_local(frame=rows))
        .filter(pl.col("local_date") >= FIRST_DAY)
    )
    return frame.with_columns(lockdown=in_lockdown(settings=GB, dates=pl.col("local_date"))).sort(
        "time"
    )


def build_calendar(*, first: date, last: date) -> pl.DataFrame:
    """Return the bank holidays of England and Wales for every local date."""
    holidays = bank_holidays(path=GB_PATHS.bank_holidays, nation="england-and-wales")
    days = target_days(first=first, last=last)
    return pl.DataFrame(
        {
            "local_date": days,
            "public_holiday": [day in holidays for day in days],
            "bridge_day": [False] * len(days),
        }
    )


# ---------------------------------------------------------------------------------------------
# Per-origin decisions
# ---------------------------------------------------------------------------------------------


def build_origins(*, origin: GbOrigin, days: list[date], ens_runs: set[datetime]) -> pl.DataFrame:
    """Return, per target day, the ENS run and the embedded capacity the origin could read.

    Args:
        origin: The origin.
        days: The target local dates.
        ens_runs: The runs reduced in the hourly ENS table.

    Returns:
        One row per day; see the module docstring.
    """
    availability = pl.read_parquet(COMMIT_TIMES).filter(pl.col("init_time").is_in(list(ens_runs)))
    rows = []
    for day in days:
        when = origin_time(target_day=day, origin=origin)
        permitted = permitted_run(origin_time=when, origin=origin)
        run, available_at = available_run(
            available=availability, permitted=permitted, origin_time=when
        )
        rows.append((day, when, permitted, run, available_at))
    frame = pl.DataFrame(
        rows,
        schema={
            "local_date": pl.Date,
            "origin_time": pl.Datetime("us"),
            "permitted_init_time": pl.Datetime("us"),
            "ens_init_time": pl.Datetime("us"),
            "ens_available_at": pl.Datetime("us"),
        },
        orient="row",
    ).with_columns(ens_fallback=pl.col("ens_init_time") < pl.col("permitted_init_time"))
    capacity = capacity_as_of(
        issues=read_embedded_capacity(path=GB_PATHS.embedded),
        historic=read_historic_demand(path=GB_PATHS.historic_demand),
        decision_times=frame.select("local_date", decision_time="origin_time"),
    )
    return frame.join(capacity, on="local_date", how="left").sort("local_date")


def build_ndf(*, days: list[date], hour_utc: int, minutes_after: int) -> pl.DataFrame:
    """Return NESO's NDF at a decision time, hourly, for each target day.

    Each half-hour takes the newest issue that covers it among those published by the decision
    time (`ndf_as_of`), so one target day usually combines two or more issues.

    Args:
        days: The target local dates.
        hour_utc: The origin's hour on the day before.
        minutes_after: Minutes after the origin at which the decision is made.

    Returns:
        Columns `local_date`, `time`, `neso_mw`, and `ndf_publish_time` (the newer of the two
        half-hours' issues), only the hours of each target day whose two half-hours are covered.
    """
    decisions = pl.DataFrame(
        {
            "local_date": days,
            "decision_time": [
                datetime.combine(day - timedelta(days=1), datetime.min.time())
                + timedelta(hours=hour_utc, minutes=minutes_after)
                for day in days
            ],
        },
        schema={"local_date": pl.Date, "decision_time": pl.Datetime("us")},
    )
    chosen = ndf_as_of(ndf=read_ndf(path=GB_PATHS.ndf), decision_times=decisions)
    hourly = hourly_mean(frame=chosen, value="demand_mw", by=("local_date",))
    newest = chosen.group_by("local_date", hour=pl.col("time").dt.truncate("1h")).agg(
        ndf_publish_time=pl.col("publish_time").max()
    )
    return (
        hourly.join(
            newest, left_on=["local_date", "time"], right_on=["local_date", "hour"], how="left"
        )
        .select("local_date", "time", neso_mw="demand_mw", ndf_publish_time="ndf_publish_time")
        .sort("time")
    )


# ---------------------------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------------------------


def build_era5() -> pl.DataFrame:
    """Return Great Britain's hourly ERA5 temperature and short-wave radiation, hour-start labels.

    Returns:
        Columns `time`, `t2m_c`, and `ssrd_w_m2`.
    """
    era5 = (
        pl.read_parquet(GB_PATHS.era5, columns=["series_id", "time", "t2m_k", "ssrd_w_m2"])
        .filter(pl.col("series_id") == NATIONAL_SERIES_ID)
        .with_columns(time=pl.col("time").cast(pl.Datetime("us")))
        .sort("time")
    )
    return era5.select(
        "time",
        t2m_c=(pl.col("t2m_k") + pl.col("t2m_k").shift(-1)) / 2 - KELVIN,
        ssrd_w_m2=pl.col("ssrd_w_m2").shift(-1),
    ).filter(
        pl.col("t2m_c").is_not_null()
        & (pl.col("time").shift(-1) - pl.col("time") == pl.duration(hours=1))
    )


def national_ens(*, folder: Path = ENS_HOURLY_DIR) -> pl.DataFrame:
    """Return the national series' hourly ENS means of the corrected variables, every run."""
    return (
        read_ens_hourly(folder=folder)
        .filter(pl.col("series_id") == NATIONAL_SERIES_ID)
        .select("init_time", "valid_time", *(f"{name}_mean" for name in CORRECTED))
        .collect()
    )


def day_ahead_differences(*, ens: pl.DataFrame, era5: pl.DataFrame) -> pl.DataFrame:
    """Return, per hour, the ENS of the run one UTC day before minus ERA5.

    Args:
        ens: The output of `national_ens`.
        era5: The output of `build_era5`.

    Returns:
        Columns `time`, `utc_day`, `utc_hour`, `init_time`, the ENS values, and one
        `difference_<variable>` per corrected variable.
    """
    day_ahead = ens.filter(
        pl.col("valid_time").dt.date() - pl.col("init_time").dt.date() == pl.duration(days=1)
    ).rename({"valid_time": "time"})
    joined = day_ahead.join(era5, on="time", how="inner")
    return joined.with_columns(
        utc_day=pl.col("time").dt.date(),
        utc_hour=pl.col("time").dt.hour().cast(pl.Int8),
        **{
            f"difference_{name}": pl.col(f"{name}_mean") - pl.col(column)
            for name, column in CORRECTED.items()
        },
    )


def build_correction(*, differences: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    """Return each target day's correction per UTC hour: the mean difference over its window.

    The window holds the UTC days from `gap + lookback - 1` to `gap` days before the target day,
    where `gap` is `era5_correction_gap_days + 1`, less any hour that ends later than
    `era5_correction_gap_days` days before the target day's local midnight in `Europe/London`
    (in summer time, the last UTC day's 23:00 hour). Every ERA5 hour read therefore ends at least
    `era5_correction_gap_days` days before the target day starts.

    Args:
        differences: The output of `day_ahead_differences`.
        days: The target local dates.

    Returns:
        Columns `local_date`, `utc_hour`, `correction_<variable>` (null where fewer than
        `min_lookback_values` days), `correction_values`, and `correction_window_end`.
    """
    gap = GB_793.era5_correction_gap_days + 1
    windows = pl.DataFrame({"local_date": days}).with_columns(
        first=pl.col("local_date") - pl.duration(days=gap + GB_793.lookback_days - 1),
        last=pl.col("local_date") - pl.duration(days=gap),
    )
    joined = windows.join_where(
        differences,
        pl.col("utc_day") >= pl.col("first"),
        pl.col("utc_day") <= pl.col("last"),
    ).filter(
        pl.col("time") + pl.duration(hours=1)
        <= local_midnight_utc(local_date=pl.col("local_date"))
        - pl.duration(days=GB_793.era5_correction_gap_days)
    )
    enough = pl.len() >= GB_793.min_lookback_values
    return (
        joined.group_by("local_date", "utc_hour")
        .agg(
            correction_values=pl.len(),
            correction_window_end=(pl.col("time") + pl.duration(hours=1)).max(),
            **{
                f"correction_{name}": pl.when(enough).then(pl.col(f"difference_{name}").mean())
                for name in CORRECTED
            },
        )
        .sort("local_date", "utc_hour")
    )


def corrected(*, frame: pl.DataFrame, correction: pl.DataFrame) -> pl.DataFrame:
    """Subtract each target day's correction from ENS rows of that day.

    Args:
        frame: Rows with `time` (the hour), `local_date` (the target day whose correction
            applies), and `<variable>_mean`.
        correction: The output of `build_correction`.

    Returns:
        The rows with `t2m_c`, `ssrd_w_m2` (clipped at zero), and `correction_window_end`.
    """
    joined = frame.with_columns(utc_hour=pl.col("time").dt.hour().cast(pl.Int8)).join(
        correction, on=["local_date", "utc_hour"], how="left"
    )
    return joined.with_columns(
        t2m_c=pl.col("temperature_2m_mean") - pl.col("correction_temperature_2m"),
        ssrd_w_m2=(
            pl.col("downward_short_wave_radiation_flux_surface_mean")
            - pl.col("correction_downward_short_wave_radiation_flux_surface")
        ).clip(lower_bound=0.0),
    )


def build_day_ahead(*, ens: pl.DataFrame, correction: pl.DataFrame) -> pl.DataFrame:
    """Return every hour's corrected ENS of the run one UTC day before, or two days before.

    An hour with no run one UTC day before (the production table has no run for 2024-01-03, so
    the 24 hours of 2024-01-04 have none) reads the run two UTC days before, at leads 48 to 71 h,
    and is flagged `day_ahead_fallback`. The fallback hour takes the same correction as the run
    one day before would, so its correction is fitted on leads one day shorter than its own.

    Args:
        ens: The output of `national_ens`.
        correction: The output of `build_correction`.

    Returns:
        Columns `time`, `t2m_c_day_ahead`, `ssrd_day_ahead`, `day_ahead_init_time`,
        `day_ahead_fallback`, and `day_ahead_correction_end`.
    """
    days_before = (pl.col("valid_time").dt.date() - pl.col("init_time").dt.date()).dt.total_days()
    rows = (
        ens.with_columns(days_before=days_before)
        .filter(pl.col("days_before").is_in([1, 2]))
        .sort("valid_time", "days_before")
        .unique(subset="valid_time", keep="first", maintain_order=True)
        .rename({"valid_time": "time"})
        .with_columns(
            local_date=local_date_of(time=pl.col("time")),
            day_ahead_fallback=pl.col("days_before") == 2,
        )
    )
    return (
        corrected(frame=rows, correction=correction)
        .select(
            "time",
            t2m_c_day_ahead="t2m_c",
            ssrd_day_ahead="ssrd_w_m2",
            day_ahead_init_time="init_time",
            day_ahead_fallback="day_ahead_fallback",
            day_ahead_correction_end="correction_window_end",
        )
        .sort("time")
    )


# ---------------------------------------------------------------------------------------------
# Regional
# ---------------------------------------------------------------------------------------------


def build_regional(*, agv: pl.DataFrame) -> pl.DataFrame:
    """Return each group's hourly SF and R3 net demand and its estimated share.

    Args:
        agv: The output of `read_agv`.

    Returns:
        Columns `gsp_group`, `time`, the local columns, `sf_mw`, `r3_mw`, and `estimated_share`.
    """
    sf = hourly_mean(frame=agv_run(agv=agv, run="SF"), value="net_mw", by=("gsp_group",))
    r3 = hourly_mean(frame=agv_run(agv=agv, run="R3"), value="net_mw", by=("gsp_group",))
    frame = sf.rename({"net_mw": "sf_mw"}).join(
        r3.rename({"net_mw": "r3_mw"}), on=["gsp_group", "time"], how="left"
    )
    if GB_PATHS.gsp_estimates.exists():
        estimates = (
            pl.read_parquet(
                GB_PATHS.gsp_estimates, columns=["group", "time", "latest_estimated", "latest_mw"]
            )
            .with_columns(
                time=pl.col("time").dt.replace_time_zone(None).dt.truncate("1h"),
                weight=pl.col("latest_mw").abs(),
            )
            .group_by("group", "time")
            .agg(
                estimated_share=(
                    pl.col("weight") * pl.col("latest_estimated").cast(pl.Float64)
                ).sum()
                / pl.col("weight").sum()
            )
            .rename({"group": "gsp_group"})
        )
        frame = frame.join(estimates, on=["gsp_group", "time"], how="left")
    else:
        frame = frame.with_columns(estimated_share=pl.lit(None, dtype=pl.Float64))
    return frame.pipe(lambda rows: with_local(frame=rows)).sort("gsp_group", "time")


def build_regional_last_week(
    *, agv: pl.DataFrame, origin: GbOrigin, days: list[date]
) -> pl.DataFrame:
    """Return the regional last-week benchmark as a forecaster at each origin could read it.

    Args:
        agv: The output of `read_agv`.
        origin: The origin.
        days: The target local dates.

    Returns:
        One row per day, group, and target hour: `local_date`, `local_hour`, `time`,
        `gsp_group`, `last_week_mw`, `lag_run`, `lag_published_at`, and `week_lag_fallback`.
    """
    agv = agv.with_columns(local_date=local_date_of(time=pl.col("time")))
    pieces = []
    for day in days:
        when = origin_time(target_day=day, origin=origin)
        lags = []
        for back in (7, 14):
            lag_day = day - timedelta(days=back)
            rows = agv.filter((pl.col("local_date") == lag_day) & (pl.col("published_at") <= when))
            newest = (
                rows.sort("published_at", "cdca_run_number").group_by("gsp_group", "time").last()
            )
            hourly = hourly_mean(frame=newest, value="net_mw", by=("gsp_group",)).join(
                newest.with_columns(time=pl.col("time").dt.truncate("1h"))
                .group_by("gsp_group", "time")
                .agg(
                    lag_run=pl.col("settlement_run").first(),
                    lag_published_at=pl.col("published_at").max(),
                ),
                on=["gsp_group", "time"],
                how="left",
            )
            local = local_columns(settings=GB, time=pl.col("time"))
            lags.append(
                hourly.with_columns(local_hour=local["local_hour"], back=pl.lit(back))
                .sort("time")
                .unique(subset=["gsp_group", "local_hour"], keep="first", maintain_order=True)
            )
        both = pl.concat(lags).sort("gsp_group", "local_hour", "back")
        chosen = both.group_by("gsp_group", "local_hour", maintain_order=True).first()
        pieces.append(
            chosen.select(
                pl.lit(day).alias("local_date"),
                "local_hour",
                "gsp_group",
                last_week_mw="net_mw",
                lag_time="time",
                lag_run="lag_run",
                lag_published_at="lag_published_at",
                week_lag_fallback=pl.col("back") == 14,
            )
        )
    return pl.concat(pieces).sort("local_date", "gsp_group", "local_hour")


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def write(*, frame: pl.DataFrame, name: str, out: Path) -> None:
    """Write one table atomically and print its size."""
    path = out / f"{name}.parquet"
    partial = path.with_suffix(".parquet.partial")
    frame.write_parquet(partial)
    partial.rename(path)
    print(f"{name}: {frame.height} rows", flush=True)


def main() -> None:
    """Build the requested tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=",".join(TABLES))
    parser.add_argument("--last-day", type=date.fromisoformat, default=date(2026, 5, 31))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    wanted = set(args.only.split(","))
    check_months(months=[args.last_day.strftime("%Y-%m")], sealed=False, smoke=args.smoke)
    root = gate_or_smoke(smoke=args.smoke, marker="code_review")
    out = root / "tables" if args.smoke else TABLES_DIR
    out.mkdir(parents=True, exist_ok=True)
    days = target_days(first=FIRST_DAY, last=args.last_day)
    if "national" in wanted:
        national = build_national()
        write(frame=national, name="national_hourly", out=out)
        survey = national.filter(
            pl.col("nd_settlement_mw").is_not_null(), pl.col("local_date") <= args.last_day
        ).group_by(pl.col("local_date").dt.truncate("1mo").alias("month"))
        print(
            survey.agg(
                indo_minus_nd_mean=(pl.col("target") - pl.col("nd_settlement_mw")).mean(),
                indo_minus_nd_mae=(pl.col("target") - pl.col("nd_settlement_mw")).abs().mean(),
            ).sort("month")
        )
    if "calendar" in wanted:
        write(
            frame=build_calendar(first=FIRST_DAY, last=args.last_day),
            name="calendar_daily",
            out=out,
        )
    if "ndf" in wanted:
        ndf_days = [day for day in days if day >= date(2022, 12, 3)]
        for origin in GB_793.origins:
            write(
                frame=build_ndf(days=ndf_days, hour_utc=origin.hour_utc, minutes_after=0),
                name=f"ndf_{origin.name}",
                out=out,
            )
        write(
            frame=build_ndf(
                days=ndf_days,
                hour_utc=GB_793.headline.hour_utc,
                minutes_after=GB_793.sensitivity_minutes,
            ),
            name=f"ndf_{GB_793.headline.name}_sensitivity",
            out=out,
        )
    if "era5" in wanted:
        write(frame=build_era5(), name="era5_national", out=out)
    if "origins" in wanted:
        runs = {
            datetime.fromisoformat(path.stem.replace("T", " ") + ":00")
            for path in (out / "ens_hourly").glob("*.parquet")
        }
        for origin in GB_793.origins:
            frame = build_origins(origin=origin, days=days, ens_runs=runs)
            write(frame=frame, name=f"origins_{origin.name}", out=out)
            print(
                f"{origin.name}: {int(frame['ens_fallback'].sum())} days read an earlier run; "
                f"{frame['ens_init_time'].null_count()} days have no run."
            )
    if "correction" in wanted or "day_ahead" in wanted:
        ens = national_ens(folder=out / "ens_hourly")
        differences = day_ahead_differences(
            ens=ens, era5=pl.read_parquet(out / "era5_national.parquet")
        )
        correction = build_correction(differences=differences, days=days)
        write(frame=correction, name="ens_correction", out=out)
        day_ahead = build_day_ahead(ens=ens, correction=correction)
        write(frame=day_ahead, name="ens_day_ahead", out=out)
        fallback = day_ahead.filter(pl.col("day_ahead_fallback"))
        print(
            f"ens_day_ahead: {fallback.height} hours read the run two UTC days before: "
            f"{sorted(set(fallback['time'].dt.date().to_list()))}"
        )
    if "regional" in wanted:
        agv = read_agv(path=GB_PATHS.agv, publication_delay_days=GB_793.agv_publication_delay_days)
        write(frame=build_regional(agv=agv), name="regional_hourly", out=out)
        regional_days = [day for day in days if day >= date(2022, 12, 1)]
        for origin in GB_793.origins:
            frame = build_regional_last_week(agv=agv, origin=origin, days=regional_days)
            write(frame=frame, name=f"regional_last_week_{origin.name}", out=out)
            print(
                f"{origin.name}: {int(frame['week_lag_fallback'].sum())} of {frame.height} "
                f"regional rows fell back to 14 days; runs read "
                f"{dict(frame.group_by('lag_run').len().rows())}; groups {len(GB_REGIONS)}."
            )


if __name__ == "__main__":
    main()
