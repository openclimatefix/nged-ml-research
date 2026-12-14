"""Experiment 799, stage D1: the rows of step 0, the pre-training step of `K1-P`.

This module reads no torch. Step 0 trains the weather and date-time encoders of K1 on ERA5 and
15-minute CAMS weather from 2015, with the national demand (ND) of NESO's historic files and the
14 GSP groups' settlement runs as the target. Two parts:

- **The base tables** (`build` command, once): for every series and hour from 2015-01-15, the
  columns that do not depend on a fold (the calendar, the capacities, the day and week lags, the
  forecast origin). They are written under `tables/step0_base/<year>.parquet`, and the ND and
  group vintages under `tables/step0_vintages.parquet`.
- **The step-0 frames of one fold** (`build_step0`, per chain): the base rows before the fold's
  step-0 cut-off, each series' training target as of the fold's training cutoff, and the weather
  of ERA5 and CAMS (`e00799_d1_weather`) for K1-P and for the shuffled-year placebo.

The sources are raw files only (`e00799_d1_sources`). ND is read as stated today and its vintages
carry `published_at` equal to the hour's end, which is the plan's declared exception.

Usage:

```bash
python e00799_d1_step0.py build [--smoke --smoke-dir DIR]
```
"""

import argparse
import json
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00778_gate import local_columns
from e00778_tables import hourly_grid
from e00799_d1_calendar import with_public_holiday_flag
from e00799_d1_settings import (
    D1_SETTINGS_BY_NAME,
    RECENCY_FLOOR,
    RECENCY_HALF_LIFE_DAYS,
    D1Arm,
    step0_cutoff_date,
)
from e00799_d1_sources import (
    capacity_series,
    hourly_nd,
    missing_hours,
    nd_vintages,
    read_half_hours,
    restated_capacity,
)
from e00799_d1_weather import (
    FIRST_DEMAND_DAY,
    FIRST_WEATHER_DAY,
    USABLE_DAY,
    WEATHER_TIME,
    DonorYears,
    add_weather_donor,
    add_weather_own,
    draw_donor_years,
    history_frame,
    local_midnight_utc,
    read_hourly_weather,
    weather_tables_problem,
)
from e00799_gate import (
    D1_MARKERS,
    add_common_arguments,
    experiment_dir,
    gate_or_smoke,
    script_hashes,
)
from e00799_settings import NATIONAL_SERIES_ID, RunSettings, Step, fold_first_day
from e00799_world import (
    DATETIME_COLUMNS,
    Layout,
    OriginError,
    Standardiser,
    add_day_lag,
    add_week_lag,
    apply_training_targets,
    assert_targets_known_at_cutoff,
    build_grid,
    fit_standardiser,
    held_week,
    input_tables,
    layout_for,
    month_start,
    series_ids,
    source_dir,
    tables_dir,
    training_cutoff_time,
)

REGIONAL_FIRST_DAY: Final[date] = date(2020, 8, 10)
"""The first day of the regional target (Elexon's SF run); the group rows before it have none."""
FIRST_NON_ND_DAY: Final[date] = date(2014, 12, 1)
"""The day the raw ND is read from, so the first demand day's week-lag fallback (14 days back plus
the search) has values."""
BASE_FOLDER: Final[str] = "step0_base"
BASE_COMPLETE: Final[str] = f"{BASE_FOLDER}/complete.json"
"""Written last by the build; a base folder without it is an interrupted build and is refused."""
BUILD_MODULES: Final[tuple[str, ...]] = (
    "e00799_d1_step0.py",
    "e00799_d1_sources.py",
    "e00799_d1_calendar.py",
    "e00799_d1_weather.py",
    "e00799_world.py",
)
"""The scripts whose code decides what the base tables hold; `complete.json` records their hashes,
and `read_base` refuses a base built by other code."""
VINTAGES_FILE: Final[str] = "step0_vintages.parquet"
REPORT_FILE: Final[str] = "step0_build_report.json"
SOLAR_COLUMN: Final[str] = "downward_short_wave_radiation_flux_surface_mean"
BASE_COLUMNS: Final[tuple[str, ...]] = (
    "series_id",
    "time",
    "local_date",
    "local_hour",
    "origin_time",
    "measured_cutoff",
    *DATETIME_COLUMNS,
    "solar_capacity_gw",
    "wind_capacity_gw",
    "capacity_source",
    "target_mw",
    "day_lag_time",
    "day_lag_mw",
    "week_lag_time",
    "week_lag_mw",
    "week_lag_fallback",
)
"""The columns of a base table."""


def data_root(*, settings: RunSettings, root: Path, holds: str) -> Path:
    """Return the folder whose `tables/` holds the named file or folder.

    A smoke run writes under its own folder but reads the real tables for whatever its own folder
    does not hold yet. The two readers name different things: the build reads the world's
    `vintages.parquet` and `embedded_issues.parquet`, and the fitting reads the build's
    `step0_base` folder, so each asks for its own input.

    Args:
        settings: The run settings.
        root: The folder the run writes under.
        holds: The file or folder under `tables/` the reader needs.

    Returns:
        `root` when `root/tables/<holds>` exists, otherwise the experiment's data folder.
    """
    if (tables_dir(root=root) / holds).exists():
        return root
    return experiment_dir(settings=settings)


# ---------------------------------------------------------------------------------------------
# The base tables
# ---------------------------------------------------------------------------------------------


def last_built_day(*, settings: RunSettings) -> date:
    """Return the last local day of the base tables: the day before the first sealed month."""
    return fold_first_day(month=settings.country.sealed_from_month) - timedelta(days=1)


def base_rows(
    *,
    settings: RunSettings,
    first_day: date,
    last_day: date,
    vintages: pl.DataFrame,
    capacity: pl.DataFrame,
) -> pl.DataFrame:
    """Return the base rows of every series and hour of the local days `first_day` to `last_day`.

    The origin of a target day is 09:00 UTC on the day before, and the measured cutoff is one hour
    earlier (the 09:00 UTC origin of `K1`).

    Args:
        settings: The run settings.
        first_day: The first local day.
        last_day: The last local day, inclusive.
        vintages: The `VINTAGE_COLUMNS` frame of ND and the groups.
        capacity: The output of `capacity_series`: `local_date` and the two capacities in GW.

    Returns:
        The rows with the `BASE_COLUMNS`, sorted by series and time. `target_mw` is null: a fold's
        targets are read through `apply_training_targets`.
    """
    country = settings.country
    origin = settings.origin(name="09utc")
    start = local_midnight_utc(country=country, day=first_day)
    end = local_midnight_utc(country=country, day=last_day + timedelta(days=1))
    hours = (
        hourly_grid(first=start, last=end - timedelta(hours=1))
        .with_columns(**local_columns(settings=country, time=pl.col("time")))
        .select("time", "local_date", "local_hour")
        .with_columns(
            origin_time=(
                pl.col("local_date").cast(pl.Datetime("us"))
                - pl.duration(days=origin.ens_run_days_before)
                + pl.duration(hours=origin.hour_utc)
            )
        )
        .with_columns(
            measured_cutoff=pl.col("origin_time") - pl.duration(hours=country.measured_lag_hours)
        )
        .join(pl.DataFrame({"series_id": list(series_ids(settings=settings))}), how="cross")
    )
    grid = build_grid(
        settings=settings,
        tables=input_tables(settings=settings),
        source=source_dir(settings=settings),
        first=start,
        last=end - timedelta(hours=1),
    )
    rows = hours.join(
        grid.drop("local_date", "local_hour"), on=["series_id", "time"], how="left"
    ).with_columns(target_mw=pl.lit(None, dtype=pl.Float64))
    rows = with_public_holiday_flag(frame=rows).join(capacity, on="local_date", how="left")
    rows = add_week_lag(frame=add_day_lag(frame=rows, vintages=vintages), vintages=vintages)
    return rows.select(*BASE_COLUMNS).sort("series_id", "time")


def step0_vintages(*, regional: pl.DataFrame, hourly: pl.DataFrame) -> pl.DataFrame:
    """Return ND's vintages and the groups' vintages as one `VINTAGE_COLUMNS` frame.

    Args:
        regional: The `vintages.parquet` of the 799 build step; its national rows are not used.
        hourly: The output of `hourly_nd`.

    Returns:
        ND (published at each hour's end) and every group run.

    A group's rows exist from the first hour that the 799 build step holds a vintage for, which is
    the first hour of a settlement run, not the first hour with a raw `sf_mw` value. The target
    of every group row before `REGIONAL_FIRST_DAY` is masked afterwards (`mask_regional_targets`),
    so those rows train only the national series, and a group's rows with a target after that day
    are exactly the rows that have a vintage.
    """
    groups = regional.filter(pl.col("series_id") != NATIONAL_SERIES_ID)
    return pl.concat([nd_vintages(hourly=hourly), groups.select(pl.all())]).sort(
        "series_id", "time", "published_at"
    )


def build_base_tables(*, settings: RunSettings, root: Path) -> dict[str, Any]:
    """Build and write the base tables and the vintages of step 0.

    Args:
        settings: The run settings.
        root: The folder the tables are written under (`tables/`).

    Returns:
        The build report: the capacity report, the hours missing from the raw ND, and the share
        of rows with a missing lag, by national and regional series.
    """
    country = settings.country
    source = source_dir(settings=settings)
    last_day = last_built_day(settings=settings)
    half_hours = read_half_hours(source=source, first_day=FIRST_NON_ND_DAY, last_day=last_day)
    hourly = hourly_nd(half_hours=half_hours)
    first_hour = local_midnight_utc(country=country, day=FIRST_DEMAND_DAY)
    last_hour = local_midnight_utc(country=country, day=last_day + timedelta(days=1)) - timedelta(
        hours=1
    )
    missing = missing_hours(hourly=hourly, first=first_hour, last=last_hour)
    restated = restated_capacity(
        half_hours=half_hours.filter(pl.col("settlement_date") >= FIRST_DEMAND_DAY)
    )
    inputs = tables_dir(root=data_root(settings=settings, root=root, holds="vintages.parquet"))
    issues = pl.read_parquet(inputs / "embedded_issues.parquet")
    capacity, capacity_report = capacity_series(restated=restated, issues=issues)
    regional = pl.read_parquet(inputs / "vintages.parquet")
    vintages = step0_vintages(regional=regional, hourly=hourly)
    out = tables_dir(root=root)
    (out / BASE_FOLDER).mkdir(parents=True, exist_ok=True)
    (out / BASE_COMPLETE).unlink(missing_ok=True)
    vintages.write_parquet(out / VINTAGES_FILE)
    shares: dict[str, dict[str, float]] = {}
    for year in range(FIRST_DEMAND_DAY.year, last_day.year + 1):
        frame = base_rows(
            settings=settings,
            first_day=max(FIRST_DEMAND_DAY, date(year, 1, 1)),
            last_day=min(last_day, date(year, 12, 31)),
            vintages=vintages,
            capacity=capacity,
        )
        frame.write_parquet(out / BASE_FOLDER / f"{year}.parquet")
        for kind, mask in (
            ("national", pl.col("series_id") == NATIONAL_SERIES_ID),
            ("regional", pl.col("series_id") != NATIONAL_SERIES_ID),
        ):
            part = frame.filter(mask)
            shares[f"{kind}_{year}"] = {
                "rows": float(part.height),
                "day_lag_missing_share": part["day_lag_mw"].null_count() / max(part.height, 1),
                "week_lag_missing_share": part["week_lag_mw"].null_count() / max(part.height, 1),
            }
        print(f"Built {year}: {frame.height} rows.", flush=True)
    report: dict[str, Any] = {
        "first_demand_day": str(FIRST_DEMAND_DAY),
        "last_day": str(last_day),
        "missing_nd_hours": len(missing),
        "missing_nd_hours_first": [str(hour) for hour in missing[:20]],
        "capacity": capacity_report,
        "lag_missing_shares": shares,
    }
    (out / REPORT_FILE).write_text(json.dumps(report, indent=1, default=str))
    (out / BASE_COMPLETE).write_text(
        json.dumps({"last_day": str(last_day), "build_hashes": build_hashes()})
    )
    regional_rows = sum(v["rows"] for k, v in shares.items() if k.startswith("regional"))
    regional_missing = sum(
        v["rows"] * v["day_lag_missing_share"]
        for k, v in shares.items()
        if k.startswith("regional")
    )
    print(
        f"Missing ND hours after {FIRST_DEMAND_DAY}: {len(missing)}. "
        f"Share of regional rows with a missing day lag: {regional_missing / regional_rows:.1%}. "
        f"Capacity: {capacity_report}",
        flush=True,
    )
    return report


def build_hashes() -> dict[str, str]:
    """Return the sha256 of each script in `BUILD_MODULES` as it is now."""
    hashes = script_hashes()
    return {name: hashes[name] for name in BUILD_MODULES}


def read_base(*, tables: Path, cutoff: date) -> pl.DataFrame:
    """Read the base rows whose local date is before `cutoff`.

    Args:
        tables: The `tables/` folder.
        cutoff: The step-0 cut-off date.

    Returns:
        The rows, sorted by series and time.

    Raises:
        FileNotFoundError: If the build step has not written the base tables, or did not finish.
        RuntimeError: If the base was built by other code than the scripts of `BUILD_MODULES`.
    """
    if not (tables / BASE_COMPLETE).exists():
        msg = f"{tables / BASE_FOLDER} has no complete.json; rerun `e00799_d1_step0.py build`"
        raise FileNotFoundError(msg)
    recorded = json.loads((tables / BASE_COMPLETE).read_text()).get("build_hashes")
    if recorded != build_hashes():
        changed = sorted(
            name
            for name, now in build_hashes().items()
            if not isinstance(recorded, dict) or recorded.get(name) != now
        )
        msg = (
            f"{tables / BASE_FOLDER} was built by other code ({changed} changed since the build); "
            "rerun `e00799_d1_step0.py build`"
        )
        raise RuntimeError(msg)
    paths = sorted((tables / BASE_FOLDER).glob("*.parquet"))
    if not paths:
        msg = f"{tables / BASE_FOLDER} holds no base rows; run `e00799_d1_step0.py build` first"
        raise FileNotFoundError(msg)
    return (
        pl.scan_parquet(paths)
        .filter(pl.col("local_date") < cutoff)
        .collect()
        .sort("series_id", "time")
    )


# ---------------------------------------------------------------------------------------------
# The step-0 frames of one fold
# ---------------------------------------------------------------------------------------------


def step0_layout(*, settings: RunSettings, arm: D1Arm, step: Step) -> Layout:
    """Return an arm's layout at a step: K1's, without the mixer columns in a pre-training step.

    Args:
        settings: The run settings.
        arm: The arm.
        step: The step.

    Returns:
        The layout of `e00799_world.layout_for`, with `mixer=()` where the step reads ERA5 rows,
        because ERA5 has no spread and no lead.
    """
    layout = layout_for(settings=settings, arm=arm, step=step)
    if step.rows == "era5":
        return replace(layout, mixer=())
    return layout


def add_products(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the two columns that multiply the weather by the capacity of the demand date.

    `solar_times_capacity` is the irradiance (W/m^2) times the solar capacity, and
    `wind_times_capacity` is the 100 m wind speed (m/s, from the two means of the components) times
    the wind capacity.

    Args:
        frame: Rows with the weather columns and `solar_capacity_gw` and `wind_capacity_gw`.

    Returns:
        The rows with the two product columns.
    """
    speed = (pl.col("wind_u_100m_mean").pow(2) + pl.col("wind_v_100m_mean").pow(2)).sqrt()
    return frame.with_columns(
        solar_times_capacity=pl.col(SOLAR_COLUMN) * pl.col("solar_capacity_gw"),
        wind_times_capacity=speed * pl.col("wind_capacity_gw"),
    )


def null_feature_days(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
    """Return the series and local dates that have a row with a target and a null feature."""
    return (
        frame.filter(
            pl.col("target_mw").is_not_null()
            & pl.any_horizontal(pl.col(column).is_null() for column in columns)
        )
        .select("series_id", "local_date")
        .unique()
    )


def clock_change_days_dropped(*, frames: dict[str, pl.DataFrame], columns: tuple[str, ...]) -> int:
    """Count the local dates that only the placebo loses, because a donor day has another length.

    A demand day of 24 hours takes the weather of a donor day of 23 or 25 hours at a clock change,
    so the placebo has a null hour that `K1-P` does not, and `flag_usable_days` drops the day from
    both frames.

    Args:
        frames: The step-0 frame of each arm, with keys `era5` and `placebo`.
        columns: The features that must be non-null.

    Returns:
        The number of distinct local dates in the placebo's null days but not in `K1-P`'s.
    """
    own = null_feature_days(frame=frames["era5"], columns=columns)
    donor = null_feature_days(frame=frames["placebo"], columns=columns)
    return donor.join(own, on=["series_id", "local_date"], how="anti")["local_date"].n_unique()


def flag_usable_days(
    *, frames: dict[str, pl.DataFrame], columns: tuple[str, ...]
) -> dict[str, pl.DataFrame]:
    """Add `USABLE_DAY`, False on a series' local date where any arm has a null feature.

    Only rows with a target count, because a row without a target never trains.

    Args:
        frames: The step-0 frame of each arm.
        columns: The features that must be non-null.

    Returns:
        The same frames, each with `USABLE_DAY`.
    """
    bad = pl.concat(
        [null_feature_days(frame=frame, columns=columns) for frame in frames.values()]
    ).unique()
    flag = bad.with_columns(bad=pl.lit(value=True))
    return {
        kind: frame.join(flag, on=["series_id", "local_date"], how="left")
        .with_columns(**{USABLE_DAY: pl.col("bad").is_null()})
        .drop("bad")
        for kind, frame in frames.items()
    }


@dataclass
class Step0Rows:
    """Step 0's frames for one fold.

    Attributes:
        frames: The frame of `K1-P` (key `era5`) and of the placebo (key `placebo`).
        donors: The fold's donor years.
        cutoff: The step-0 cut-off date; every row's local date is before it.
        clock_change_days: The local dates dropped from both frames only because the placebo's
            donor day has another length.
    """

    frames: dict[str, pl.DataFrame]
    donors: DonorYears
    cutoff: date
    clock_change_days: int


def mask_regional_targets(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Set the target of every group row before `REGIONAL_FIRST_DAY` to null.

    Args:
        frame: Rows with `series_id`, `local_date`, and `target_mw`.

    Returns:
        The rows. The mask follows the demand date, whatever the placebo's donor year.
    """
    return frame.with_columns(
        target_mw=pl.when(
            (pl.col("series_id") != NATIONAL_SERIES_ID)
            & (pl.col("local_date") < REGIONAL_FIRST_DAY)
        )
        .then(None)
        .otherwise(pl.col("target_mw"))
    )


def assemble_step0(
    *,
    settings: RunSettings,
    base: pl.DataFrame,
    weather: pl.DataFrame,
    history: pl.DataFrame,
    month: str,
    cutoff: date,
    layout: Layout,
) -> Step0Rows:
    """Join the weather onto the demand rows for both arms and flag the days they share.

    Args:
        settings: The run settings.
        base: The base rows before the cut-off, with the fold's training targets.
        weather: The output of `read_hourly_weather`.
        history: The output of `history_frame`.
        month: The fold's test month.
        cutoff: The step-0 cut-off date.
        layout: Step 0's layout.

    Returns:
        The two arms' frames and the donor years.
    """
    country = settings.country
    donors = draw_donor_years(
        month=month,
        demand_first=FIRST_DEMAND_DAY,
        cutoff=cutoff,
        weather_first=FIRST_WEATHER_DAY,
        warm_up_days=country.history_warm_up_days,
    )
    joined = weather.join(history, on=["series_id", "time"], how="left")
    frames = {
        "era5": add_products(frame=add_weather_own(base=base, weather=joined)),
        "placebo": add_products(
            frame=add_weather_donor(base=base, weather=joined, donors=donors, country=country)
        ),
    }
    return Step0Rows(
        frames=flag_usable_days(frames=frames, columns=layout.features),
        donors=donors,
        cutoff=cutoff,
        clock_change_days=clock_change_days_dropped(frames=frames, columns=layout.features),
    )


def build_step0(
    *, settings: RunSettings, arm: D1Arm, month: str, root: Path, sealed: bool
) -> Step0Rows:
    """Read the base tables and the ERA5 and CAMS tables, and build step 0 of one fold.

    Args:
        settings: The run settings.
        arm: A pre-trained arm.
        month: The fold's test month.
        root: The folder the run writes under.
        sealed: Whether `--sealed` was given.

    Returns:
        The two arms' frames, whose rows all end before the step-0 cut-off.

    Raises:
        FileNotFoundError: If the GB ERA5 and CAMS tables do not exist.
    """
    problem = weather_tables_problem()
    if problem is not None:
        raise FileNotFoundError(problem)
    country = settings.country
    tables = tables_dir(root=data_root(settings=settings, root=root, holds=BASE_COMPLETE))
    cutoff = step0_cutoff_date(arm=arm, month=month)
    end = local_midnight_utc(country=country, day=cutoff)
    vintages = pl.read_parquet(tables / VINTAGES_FILE)
    training_cutoff = training_cutoff_time(month=month)
    base = apply_training_targets(
        frame=read_base(tables=tables, cutoff=cutoff), vintages=vintages, cutoff=training_cutoff
    )
    assert_targets_known_at_cutoff(frame=base, cutoff=training_cutoff)
    base = mask_regional_targets(frame=base)
    weather = read_hourly_weather(settings=settings, end=end, sealed=sealed)
    history = history_frame(
        country=country,
        weather=weather,
        first_day=FIRST_DEMAND_DAY,
        last_day=cutoff - timedelta(days=1),
    )
    layout = step0_layout(
        settings=settings,
        arm=arm,
        step=next(step for step in arm.steps if step.rows == "era5"),
    )
    return assemble_step0(
        settings=settings,
        base=base,
        weather=weather,
        history=history,
        month=month,
        cutoff=cutoff,
        layout=layout,
    )


def recency_weight_expr(*, age_days: pl.Expr) -> pl.Expr:
    """Return `max(0.25, 0.5 ** (age / 730))` as an expression (see `recency_weight`).

    Args:
        age_days: The age in days before the fold's first day.

    Returns:
        The weight, a Float64 expression.
    """
    return pl.max_horizontal(
        pl.lit(RECENCY_FLOOR), pl.lit(0.5).pow(age_days.cast(pl.Float64) / RECENCY_HALF_LIFE_DAYS)
    )


def select_step0_rows(
    *,
    settings: RunSettings,
    frame: pl.DataFrame,
    month: str,
    cutoff: date,
    layout: Layout,
    recency_weighted: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return step 0's training rows and early-stopping rows.

    A row qualifies where its target is known, its date lies outside every lockdown, from
    `FIRST_DEMAND_DAY` to the day before the cut-off, on a `USABLE_DAY`, and every layout column
    is non-null. Row weights are 1, and one week in `HELD_WEEK_PERIOD` is held out, counted from
    the same anchor as in K1's ENS step. With `recency_weighted`, the weight of a row is
    `recency_weight_expr` of its age (the days from the row's local date to the fold's first day),
    on the training and the held-out rows alike.

    Args:
        settings: The run settings.
        frame: A step-0 frame.
        month: The fold's test month.
        cutoff: The step-0 cut-off date.
        layout: Step 0's layout.
        recency_weighted: Whether to weight the rows by their age.

    Returns:
        The training rows and the held-out rows, each with `weight`, `age_days`, and `held`.
    """
    start = month_start(month=month)
    lockdown = pl.lit(value=False)
    for first, last in settings.country.lockdowns:
        lockdown = lockdown | pl.col("local_date").is_between(first, last)
    usable = (
        pl.col("target_mw").is_not_null()
        & ~lockdown
        & (pl.col("local_date") >= FIRST_DEMAND_DAY)
        & (pl.col("local_date") < cutoff)
        & pl.col(USABLE_DAY)
        & pl.all_horizontal(pl.col(column).is_not_null() for column in layout.features)
    )
    age = (pl.lit(start) - pl.col("local_date")).dt.total_days()
    rows = frame.filter(usable).with_columns(
        weight=(
            recency_weight_expr(age_days=age).cast(pl.Float32)
            if recency_weighted
            else pl.lit(1.0, dtype=pl.Float32)
        ),
        age_days=age,
        held=held_week(dates=pl.col("local_date")),
    )
    return rows.filter(~pl.col("held")), rows.filter(pl.col("held"))


def latest_times(*, rows: pl.DataFrame) -> tuple[datetime, datetime]:
    """Return the latest weather time and the latest demand time among step-0 rows.

    Args:
        rows: Step-0 rows with `WEATHER_TIME` and `time` (the demand hour).

    Returns:
        The latest weather hour and the latest demand hour.

    Raises:
        ValueError: If there are no rows.
    """
    weather = rows[WEATHER_TIME].max()
    demand = rows["time"].max()
    if not isinstance(weather, datetime) or not isinstance(demand, datetime):
        msg = "no step-0 rows"
        raise ValueError(msg)  # noqa: TRY004 - an empty frame, not a wrong type
    return weather, demand


def assert_before_cutoff(
    *, settings: RunSettings, rows: pl.DataFrame, cutoff: date
) -> dict[str, str]:
    """Check that no step-0 row reads weather or demand at or after the cut-off.

    An hourly mean reads the stamp one hour after its label, so the latest label plus one hour must
    lie before the cut-off instant.

    Args:
        settings: The run settings.
        rows: The step-0 training and held-out rows.
        cutoff: The step-0 cut-off date.

    Returns:
        The latest weather time and the latest demand time, as strings.

    Raises:
        OriginError: If a row reads at or after the cut-off.
    """
    limit = local_midnight_utc(country=settings.country, day=cutoff)
    weather_time, demand_time = latest_times(rows=rows)
    if not (weather_time + timedelta(hours=1) < limit and demand_time < limit):
        msg = f"step 0 reads past its cut-off {limit} (latest weather {weather_time})"
        raise OriginError(msg)
    return {"latest_weather_time": str(weather_time), "latest_demand_time": str(demand_time)}


def rows_within_months(*, rows: pl.DataFrame, month: str, months: int = 3) -> int:
    """Count the step-0 rows whose weather lies within `months` calendar months of the fold.

    A live service would have read these hours as ERA5T, the provisional release; the count is
    descriptive.

    Args:
        rows: Step-0 rows with `WEATHER_TIME`.
        month: The fold's test month.
        months: How many calendar months before the fold's first day.

    Returns:
        The number of rows.
    """
    first = month_start(month=month)
    index = first.year * 12 + first.month - 1 - months
    start = datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC).replace(tzinfo=None)
    return int(rows.filter(pl.col(WEATHER_TIME) >= start).height)


def weight_share_within_months(*, rows: pl.DataFrame, month: str, months: int = 3) -> float:
    """Return the share of the rows' total weight that lies within `months` months of the fold.

    Args:
        rows: Step-0 rows with `WEATHER_TIME` and `weight`.
        month: The fold's test month.
        months: How many calendar months before the fold's first day.

    Returns:
        The weight of the rows within the window over the total weight (0.0 without rows).
    """
    total = float(rows["weight"].cast(pl.Float64).sum())
    if not total:
        return 0.0
    first = month_start(month=month)
    index = first.year * 12 + first.month - 1 - months
    start = datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC).replace(tzinfo=None)
    inside = rows.filter(pl.col(WEATHER_TIME) >= start)["weight"].cast(pl.Float64).sum()
    return float(inside) / total


def kept_column_shift(
    *, train: pl.DataFrame, kept: Standardiser, columns: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    """Return how far a later step's rows lie from the statistics a standardiser kept from step 0.

    The standardiser keeps the first step's mean and standard deviation of a column, so the ENS rows
    of a column first standardised on ERA5 or CAMS rows are not centred. This records the ENS rows'
    own statistics beside the kept ones.

    Args:
        train: The later step's training rows.
        kept: The standardiser kept from step 0.
        columns: The columns of the later step's layout that the kept standardiser already holds.

    Returns:
        For each column, `kept_mean`, `kept_std`, `rows_mean`, `rows_std`, and `shift_in_kept_std`
        (the rows' mean minus the kept mean, in kept standard deviations).

    Raises:
        ValueError: If a column holds a NaN or an infinite value in the rows, which the kept
            standardiser would have caught only if the first step had read the same rows.
    """
    if not columns:
        return {}
    own = fit_standardiser(frame=train, columns=columns)
    return {
        column: {
            "kept_mean": kept[column][0],
            "kept_std": kept[column][1],
            "rows_mean": own[column][0],
            "rows_std": own[column][1],
            "shift_in_kept_std": (own[column][0] - kept[column][0]) / kept[column][1],
        }
        for column in columns
    }


def main() -> None:
    """Build the base tables, refusing if the gate is not recorded."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("command", choices=["build"])
    args = parser.parse_args()
    settings = D1_SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir, markers=D1_MARKERS
    )
    build_base_tables(settings=settings, root=root)


if __name__ == "__main__":
    main()
