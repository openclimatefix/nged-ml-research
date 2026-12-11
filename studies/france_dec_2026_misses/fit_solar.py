"""Fit and score our own day-ahead solar forecast against RTE's (Part C of the plan).

Run after `build_demand_inputs.py` has been run once (this script reuses its weather readers), with
the study's folder on `PYTHONPATH`: `PYTHONPATH=studies/france_dec_2026_misses uv run --no-sync
python studies/france_dec_2026_misses/fit_solar.py`. Options: `--months winter|all` (the scored
months of 2026; `winter` is January, February, and December, which hold every planned score),
`--analyse-only`, `--quick` (one seed and the primary setting), and `--device cuda|cpu`.

The fit is one XGBoost model per region, fitted to the region's solar output as a fraction of its
capacity, on one weather model's own day-ahead forecasts. A training row's capacity is the 99.5th
percentile of the output over 365 days centred on the row's day, from hours up to the cutoff
(`centred_capacity`); a test row's capacity is the trailing proxy of `with_capacity`, and the
predicted fraction is multiplied by it.

Each region's model reads four columns: forecast radiation, forecast temperature, the UTC hour of
the label, and the sun's elevation at the hour's midpoint (the elevation replaces the day of the
year, so that both groups share one calendar column). The regional forecasts are summed to a
national forecast and scored against ENTSO-E's actual solar generation for France, beside RTE's own
day-ahead forecast on the same hours.

Scoring is an expanding window: each month is predicted by models fitted on the days that ended
before the month's issue time. The best two weather models are chosen on October and November 2025
(the only months before December 2025 in which all 12 regions have output and a capacity proxy), on
midday hours, against the sum of the regions' output scaled onto ENTSO-E's basis, because ENTSO-E's
2025 solar generation is not on disk.

**The named primary forecast** is the `all` group, `d2`, `mean_all`, fitted on `d2` forecasts,
primary setting (`PRIMARY`). RTE's solar forecast is published by 18:00 Brussels time on D minus 1,
so a `d1` forecast (issued at 08:00 UTC on D minus 1) is the advantaged bound: it has the sharper
weather information. `d2` is the conservative lead, and `d1` is reported beside it as that bound.

Writes `predictions_solar_<group>.parquet` after each group (a run that stops resumes from the
groups already written), the `table_solar_*.csv` tables, and `report_solar.md`, all in
`--output-dir`.
"""

import argparse
import functools
import operator
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import polars as pl
from build_demand_inputs import forecast_long
from entsoe_check import read_generation
from fetch_data import REGIONS
from fit_demand import duplicate_pair_lines
from france_demand_shared import (
    DEMAND_MODELS,
    EVENT_DATES,
    GW,
    IFS_WITH_ICON_EU,
    METEO_FRANCE_PAIR,
    MIDDAY_HOURS,
    NORMAL_DAYS_END,
    ORIGINAL_MODELS,
    SEEDS,
    SETTINGS,
    STUDY_DIR,
    Setting,
    iso_week_bootstrap,
    iso_week_key,
    make_regressor,
    markdown_table,
    missing_rte_solar_days,
    percentile_among,
    read_power_files,
)
from studies.pv_physics import solar_position

OUTPUT_DIR: Path = STUDY_DIR
"""Where every output goes. A test run points this elsewhere with `--output-dir`, so it cannot
overwrite the study's outputs."""


def output_path(*, name: str) -> Path:
    """Return the path of one output file in `OUTPUT_DIR`."""
    return OUTPUT_DIR / name


POWER_COLUMN: Final[dict[str, str]] = {"solar": "solaire", "wind": "eolien"}
CAPACITY_WINDOW: Final[str] = "365d"
CAPACITY_QUANTILE: Final[float] = 0.995
MIN_CAPACITY_HOURS: Final[int] = 24 * 60


def with_capacity(*, power: pl.DataFrame, kind: str) -> pl.DataFrame:
    """Add each region's capacity proxy.

    The proxy is the trailing 365-day 99.5th percentile, as of the day before. It is computed from
    the hourly output and then taken from the previous day's last value, so an hour never
    contributes to its own normaliser.
    """
    column = POWER_COLUMN[kind]
    frames = []
    for (region,), region_power in power.group_by("code_insee_region", maintain_order=True):
        group = region_power.filter(pl.col(column).is_not_null()).sort("time")
        rolled = group.with_columns(
            capacity=pl.col(column).rolling_quantile_by(
                "time",
                window_size=CAPACITY_WINDOW,
                quantile=CAPACITY_QUANTILE,
                min_samples=MIN_CAPACITY_HOURS,
            )
        )
        daily = (
            rolled.with_columns(day=pl.col("time").dt.date())
            .group_by("day")
            .agg(pl.col("capacity").drop_nulls().last())
            .with_columns(day=pl.col("day") + pl.duration(days=1))
        )
        frames.append(
            rolled.drop("capacity")
            .with_columns(day=pl.col("time").dt.date())
            .join(daily, on="day", how="left")
            .with_columns(pl.lit(region).alias("region"), pl.lit(kind).alias("kind"))
            .rename({column: "power_mw"})
            .select("region", "kind", "time", "power_mw", "capacity")
            .filter(pl.col("capacity").is_not_null() & (pl.col("capacity") > 0))
        )
    return pl.concat(frames)


PRIMARY: Final[dict[str, str]] = {
    "group": "all",
    "lead": "d2",
    "arm": "mean_all",
    "train_lead": "d2",
    "setting": "primary",
}
"""The primary forecast, named before any result."""
BASIS_RATIO_WINDOW: Final[tuple[datetime, datetime]] = (datetime(2026, 3, 1), datetime(2026, 9, 1))  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
"""Months that fit the constant ratio of ENTSO-E's solar to the eCO2mix sum. January and February
2026 stay out, because they are scored and so serve as the held-out check."""
MIN_RATIO_MW: Final[float] = 300.0
"""An hour enters the ratio only if the regional sum is above this, so a night hour cannot."""
HELD_OUT_MONTHS: Final[tuple[int, ...]] = (1, 2)
ROBUST_TRAIN_START: Final[datetime] = datetime(2026, 1, 1)  # noqa: DTZ001 - naive UTC, as the naive Datetime columns
"""The robustness row trains on 2026 hours only, where the target is real-time output or carries
ENTSO-E's own hourly level. At night the constant ratio multiplies zero, so those hours share the
basis."""
PRIMARY_D2_MODELS: Final[frozenset[str]] = frozenset(
    {
        "ecmwf_ifs025",
        "icon_eu",
        "meteofrance_arpege_europe",
        "ecmwf_aifs025_single",
        "gfs_seamless",
    }
)
"""The weather models of the primary forecast: every model that Open-Meteo serves with
`_previous_day2` temperature and radiation (AROME and HARMONIE have no `_previous_day2`, UKMO no
`_previous_day2` radiation)."""
MIN_SELECTION_SHARE: Final[float] = 0.8
"""A selection month set must hold this share of its midday hours for every arm."""
MAX_LOST_DAYS: Final[int] = 3
"""A winter test month may lose at most this many days to the common-days rule."""
RTE_SOLAR_ALIGNED_FROM: Final[date] = date(2026, 1, 9)
"""ENTSO-E's copy of RTE's day-ahead and intraday solar forecasts is stamped one hour late from 4
July 2025 to 8 January 2026 (`entsoe_check.survey_lags` prints the windows, found against eCO2mix's
measured solar). Days before this one leave every normal-day set, so no comparison with RTE uses
the misaligned forecast.
Before July 2025 the forecast is about half an hour late, not on time, from January 2023 to June
2025; that offset stays in every comparison and cannot be removed by a one-hour shift."""
SKIPPED: Final[list[dict[str, object]]] = []
"""Every (arm, region, month) that was not fitted for lack of training rows."""
GATE_G: Final[float] = 1.5
MIN_INTERVAL_WEEKS: Final[int] = 6
"""A paired interval needs at least this many ISO-week blocks; with fewer, the interval is null."""
MIN_TRAIN_ROWS: Final[int] = 500
"""A region needs this many training rows to be fitted."""
CENTRED_HALF_WINDOW: Final[timedelta] = timedelta(days=182)
"""A training row's capacity is the trailing `CAPACITY_WINDOW` capacity this long after the row's
day, which centres the 365-day window on that day (`centred_capacity`)."""
TRAINING_CAPACITY: Final[str] = "centred_365d_to_cutoff"
"""The label of the training rows' normaliser, saved in every prediction row so that a file fitted
with another normaliser is refused (`check_saved_options`)."""
SELECTION_MONTHS: Final[dict[str, tuple[date, ...]]] = {
    "orig": (date(2025, 10, 1), date(2025, 11, 1)),
    "all": (date(2025, 10, 1), date(2025, 11, 1)),
}
"""Selection months of the best two weather models, before December 2025. The national sum needs all
12 regions, and region 24 (Centre-Val de Loire) has no eCO2mix output before January 2025 and no
capacity proxy before 2 March 2025 (the proxy needs 60 days of output), so no earlier month is
available."""
WINTER_TEST_MONTHS: Final[tuple[date, ...]] = (
    date(2026, 1, 1),
    date(2026, 2, 1),
    date(2026, 12, 1),
)
"""The scored winter months. December 2025 is not scored, because RTE's solar forecast on ENTSO-E is
one hour out of step that month (`RTE_SOLAR_ALIGNED_FROM`). Winter 2024-25 is not scored either: the
group `all` has no history before March 2025, and the weather models are chosen on October and
November 2025."""
ALL_TEST_MONTHS: Final[tuple[date, ...]] = tuple(date(2026, month, 1) for month in range(1, 13))
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)
ICON_D2_WINDOW_START: Final[date] = date(2025, 11, 1)
"""ICON-D2's comparison with the all-model mean covers days from this one."""


class SolarArm(NamedTuple):
    """One solar arm: a weather source at a lead, with the frames it is fitted and scored on.

    `group` is `orig` (the three weather models with forecasts since March 2024) or `all` (every
    weather model with forecasts since 1 March 2025, in every region). `test_key` and `train_key`
    name the frames of `run_arms`: an arm that predicts from `d2` forecasts and trains on `d1`
    forecasts has a `d2` test key and a `d1_for_d2` train key.
    """

    group: str
    lead: str
    source: str
    train_lead: str
    test_key: str
    train_key: str
    calendar: str = "day_of_year"
    """`day_of_year`, or `elevation` (the sun's elevation at the hour's midpoint)."""


def solar_columns(*, source: str, calendar: str = "day_of_year") -> tuple[str, str, str, str]:
    """Return an arm's four columns: radiation and temperature of `source`, the hour, and the day.

    Every arm has the same four columns in the same order, so the column count is equal.

    Args:
        source: A weather model or a combination.
        calendar: `day_of_year` or `elevation`,
            which replaces the day of the year with the sun's elevation where a training history
            does not cover every day of the year.

    Returns:
        The four column names.
    """
    return (f"{source}__radiation", f"{source}__temperature", "hour", calendar)


def read_entsoe_solar() -> pl.DataFrame:
    """Read ENTSO-E's hourly solar generation and RTE's day-ahead forecast, on hour-ending labels.

    ENTSO-E labels an hour by its start, so the label of `time` is shifted one hour later to match
    the regional series.

    Returns:
        Columns `time` (hour-ending label), `entsoe_actual_gw`, and `rte_da_gw`.
    """
    return read_generation(kind="SOLAR").select(
        (pl.col("time") + pl.duration(hours=1)).alias("time"),
        pl.col("actual_gw").alias("entsoe_actual_gw"),
        pl.col("da_gw").alias("rte_da_gw"),
    )


def read_actuals(*, entsoe: pl.DataFrame) -> tuple[pl.DataFrame, float, pl.DataFrame]:
    """Build the regional hourly solar output on ENTSO-E's basis, with hour-ending labels.

    The consolidated eCO2mix regional solar (`cons-def`, every hour before September 2026) is 10 to
    15% above ENTSO-E's actual solar. Its stamps are moved 30 minutes earlier by
    `read_power_files`. Each consolidated hour for which ENTSO-E's solar exists (2024 to 2026) is
    scaled by the hourly ratio of ENTSO-E's national solar to the sum of the 12 regions, and every
    other consolidated hour by the constant ratio of March to August 2026. The real-time (`tr`)
    hours are left as they are. An hour that mixes the two bases is dropped. An hour reaches
    training only for a test month that starts after it, so no future hourly ratio enters a training
    target; the constant ratio is fitted on March to August 2026, which is later than the January
    2026 test month.

    Args:
        entsoe: The output of `read_entsoe_solar`.

    Returns:
        The actuals (columns `region`, `time`, `power_mw`, `capacity`, `target_basis`, `hour`,
        `day_of_year`, `elevation`), the constant ratio, and a held-out table of the constant
        ratio's bias and mean absolute error against ENTSO-E in January and February 2026.
    """
    regional = read_power_files(national=False).with_columns(
        code_insee_region=pl.col("code_insee_region").cast(pl.String)
    )
    hourly = (
        regional.group_by(
            "code_insee_region", time=pl.col("date_heure").dt.truncate("1h") + pl.duration(hours=1)
        )
        .agg(
            pl.col("solaire").mean(),
            pl.col("solaire").count().alias("n"),
            pl.col("priority").min().alias("p_min"),
            pl.col("priority").max().alias("priority"),
        )
        .filter((pl.col("n") >= 2) & (pl.col("p_min") == pl.col("priority")))
        .drop("n", "p_min")
    )
    national = (
        hourly.group_by("time")
        .agg(
            pl.col("solaire").sum().alias("eco_mw"),
            pl.len().alias("n_regions"),
            pl.col("priority").max(),
        )
        .filter(pl.col("n_regions") == len(REGIONS))
        .join(entsoe.select("time", "entsoe_actual_gw"), on="time")
        .drop_nulls()
        .filter((pl.col("priority") == 0) & (pl.col("eco_mw") > MIN_RATIO_MW))
    )
    fit = national.filter(pl.col("time").is_between(*BASIS_RATIO_WINDOW, closed="left"))
    ratio = float(fit["entsoe_actual_gw"].sum()) * GW / float(fit["eco_mw"].sum())  # ty: ignore[invalid-argument-type]
    held_out = (
        national.filter(
            pl.col("time").dt.month().is_in(HELD_OUT_MONTHS)
            & (pl.col("time").dt.year() == 2026)
            & pl.col("time").dt.hour().is_between(MIDDAY_HOURS[0] + 1, MIDDAY_HOURS[1] + 1)
        )
        .with_columns(error_gw=pl.col("eco_mw") * ratio / GW - pl.col("entsoe_actual_gw"))
        .group_by(pl.col("time").dt.month().alias("month"))
        .agg(
            pl.len().alias("midday_hours"),
            pl.col("error_gw").mean().alias("bias_gw"),
            pl.col("error_gw").abs().mean().alias("mae_gw"),
        )
        .sort("month")
        .with_columns(constant_ratio=pl.lit(ratio))
    )
    hour_ratio = national.select(
        "time",
        (pl.col("entsoe_actual_gw") * GW / pl.col("eco_mw")).clip(0.5, 1.5).alias("hour_ratio"),
    )
    print_basis_change(national=national, ratio=ratio)
    corrected = hourly.join(hour_ratio, on="time", how="left").with_columns(
        target_basis=pl.when(pl.col("priority") == 1)
        .then(pl.lit("eco2mix_tr"))
        .when(pl.col("hour_ratio").is_not_null())
        .then(pl.lit("cons_def_x_hourly_entsoe_ratio"))
        .otherwise(pl.lit("cons_def_x_constant_ratio")),
        solaire=pl.when(pl.col("priority") == 1)
        .then(pl.col("solaire"))
        .otherwise(pl.col("solaire") * pl.col("hour_ratio").fill_null(ratio)),
    )
    with_cap = with_capacity(power=corrected.drop("hour_ratio", "target_basis"), kind="solar")
    actuals = with_cap.join(
        corrected.select(pl.col("code_insee_region").alias("region"), "time", "target_basis"),
        on=["region", "time"],
    ).with_columns(
        hour=pl.col("time").dt.hour().cast(pl.Float64),
        day_of_year=pl.col("time").dt.ordinal_day().cast(pl.Float64),
    )
    actuals = add_elevation(actuals=actuals)
    return (
        actuals.select(
            "region",
            "time",
            "power_mw",
            "capacity",
            "target_basis",
            "hour",
            "day_of_year",
            "elevation",
        ),
        ratio,
        held_out,
    )


def print_basis_change(*, national: pl.DataFrame, ratio: float) -> None:
    """Print and save how the hourly ENTSO-E ratio changes the target against the constant ratio.

    Args:
        national: Hours with `time`, `eco_mw`, and `entsoe_actual_gw`.
        ratio: The constant ratio.
    """
    changed = (
        national.with_columns(
            hour_ratio=(pl.col("entsoe_actual_gw") * GW / pl.col("eco_mw")).clip(0.5, 1.5)
        )
        .group_by(pl.col("time").dt.year().alias("year"))
        .agg(
            pl.len().alias("hours"),
            pl.col("hour_ratio").mean().alias("mean_hourly_ratio"),
            (pl.col("hour_ratio") - ratio).abs().mean().alias("mean_abs_ratio_change"),
            (
                (pl.col("eco_mw") * pl.col("hour_ratio")).sum() / (pl.col("eco_mw") * ratio).sum()
                - 1.0
            ).alias("energy_change_share"),
            (pl.col("eco_mw") * (pl.col("hour_ratio") - ratio))
            .abs()
            .mean()
            .alias("mean_abs_change_mw"),
        )
        .with_columns(constant_ratio=pl.lit(ratio))
        .sort("year")
    )
    changed.write_csv(output_path(name="table_solar_basis_change.csv"))
    print(
        "Hourly ENTSO-E ratio against the constant ratio, by year (hours with ENTSO-E and "
        "all regions):\n" + markdown_table(frame=changed, digits=3),
        flush=True,
    )


def add_elevation(*, actuals: pl.DataFrame) -> pl.DataFrame:
    """Add the sun's elevation in degrees at the midpoint of each hour, at the region's point."""
    frames = []
    for (region,), group in actuals.group_by("region", maintain_order=True):
        _, latitude, longitude = REGIONS[str(region)]
        zenith, _ = solar_position(
            stamps=(group["time"] - timedelta(minutes=30)), latitude=latitude, longitude=longitude
        )
        frames.append(group.with_columns(elevation=pl.Series(90.0 - zenith)))
    return pl.concat(frames)


def add_mean(*, frame: pl.DataFrame, name: str, members: tuple[str, ...]) -> pl.DataFrame:
    """Add a combination's radiation and temperature columns: the mean of its members' columns."""
    return frame.with_columns(
        *(
            (
                functools.reduce(
                    operator.add, [pl.col(f"{member}__{variable}") for member in members]
                )
                / len(members)
            ).alias(f"{name}__{variable}")
            for variable in ("radiation", "temperature")
        )
    )


def build_frame(
    *,
    actuals: pl.DataFrame,
    lead: str,
    models: tuple[str, ...],
    combinations: dict[str, tuple[str, ...]],
) -> pl.DataFrame:
    """Join the weather models' region-point forecasts at one lead onto the actuals.

    Args:
        actuals: The output of `read_actuals`.
        lead: `d1` or `d2`.
        models: The weather models to join.
        combinations: Each combination's name and members, added as mean columns.

    Returns:
        The actuals with `<model>__radiation` and `<model>__temperature` for each model and
        combination, null where a model has no value.
    """
    frame = actuals
    for model in models:
        forecast = forecast_long(model=model, lead=lead)
        if forecast is None:
            frame = frame.with_columns(
                pl.lit(None, pl.Float64).alias(f"{model}__radiation"),
                pl.lit(None, pl.Float64).alias(f"{model}__temperature"),
            )
            continue
        frame = frame.join(
            forecast.select(
                "region",
                "time",
                pl.col("radiation").alias(f"{model}__radiation"),
                pl.col("temperature").alias(f"{model}__temperature"),
            ),
            on=["region", "time"],
            how="left",
        )
    for name, members in combinations.items():
        frame = add_mean(frame=frame, name=name, members=members)
    return frame.sort("region", "time")


def models_with_data(
    *, frame: pl.DataFrame, models: tuple[str, ...], since: date
) -> tuple[str, ...]:
    """Return the models with radiation and temperature in 90% of hours since `since`, per region.

    The share is taken region by region, so a model that one region lacks entirely cannot pass on
    the strength of the other regions.
    """
    window = frame.filter(pl.col("time") >= pl.lit(since).cast(pl.Datetime))
    chosen = []
    for model in models:
        shares = window.group_by("region").agg(
            *(
                pl.col(f"{model}__{variable}").is_not_null().mean()
                for variable in ("radiation", "temperature")
            )
        )
        lowest = shares.select(pl.min_horizontal(pl.exclude("region"))).to_series().min()
        if lowest is not None and lowest >= 0.9:  # ty: ignore[unsupported-operator]
            chosen.append(model)
    return tuple(chosen)


def combinations_of(*, models: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Return the combinations of a group: all-model mean, Meteo-France pair, IFS with ICON-EU."""
    combinations = {"mean_all": models}
    if all(member in models for member in METEO_FRANCE_PAIR):
        combinations["meteo_france_pair"] = METEO_FRANCE_PAIR
    if all(member in models for member in IFS_WITH_ICON_EU):
        combinations["ifs_with_icon_eu"] = IFS_WITH_ICON_EU
    return combinations


def valid_mask(*, frame: pl.DataFrame, sources: list[str]) -> pl.Expr:
    """Return the expression for rows with the target, capacity, and every source's columns."""
    columns = [
        column
        for source in sources
        for column in (f"{source}__radiation", f"{source}__temperature")
    ]
    return pl.all_horizontal(
        pl.col("power_mw").is_not_null(),
        pl.col("capacity").is_not_null(),
        *(pl.col(column).is_not_null() & pl.col(column).is_not_nan() for column in columns),
    )


def centred_capacity(*, actuals: pl.DataFrame, cutoff: date) -> pl.DataFrame:
    """Return each region's capacity proxy on a window centred on each day, from hours to `cutoff`.

    The trailing proxy of `with_capacity` (the `CAPACITY_QUANTILE` quantile of the hourly output
    over the trailing `CAPACITY_WINDOW`) lags the growth of the fleet, so a spring hour divided by
    it carries a fraction inflated by the growth since the last summer. Here a day's capacity is the
    trailing proxy at the end of the day `CENTRED_HALF_WINDOW` later, which centres the window on
    the day. Only hours up to `cutoff` enter, so a day within `CENTRED_HALF_WINDOW` of `cutoff`
    takes the proxy at `cutoff`, and a day whose later proxy is missing takes the latest earlier
    one.

    Args:
        actuals: The output of `read_actuals`.
        cutoff: The last day of the training rows.

    Returns:
        Columns `region`, `day` (the date the capacity is shifted onto), and `centred_capacity`,
        sorted by `day`, for `join_asof` with the backward strategy.
    """
    trailing = (
        actuals.filter(pl.col("time").dt.date() <= cutoff)
        .sort("region", "time")
        .with_columns(
            capacity=pl.col("power_mw")
            .rolling_quantile_by(
                "time",
                window_size=CAPACITY_WINDOW,
                quantile=CAPACITY_QUANTILE,
                min_samples=MIN_CAPACITY_HOURS,
            )
            .over("region")
        )
    )
    return (
        trailing.group_by("region", day=pl.col("time").dt.date())
        .agg(centred_capacity=pl.col("capacity").drop_nulls().last())
        .drop_nulls("centred_capacity")
        .with_columns(day=pl.col("day") - CENTRED_HALF_WINDOW)
        .sort("day")
    )


def with_centred_capacity(*, train: pl.DataFrame, capacity: pl.DataFrame) -> pl.DataFrame:
    """Replace the training rows' `capacity` with the centred capacity of `centred_capacity`.

    Args:
        train: Training rows with `region`, `time`, and `capacity`.
        capacity: The output of `centred_capacity` for the training rows' cutoff.

    Returns:
        `train` with `capacity` replaced, in `train`'s row order.

    Raises:
        RuntimeError: If a training row has no centred capacity.
    """
    joined = (
        train.with_row_index(name="row")
        .with_columns(day=pl.col("time").dt.date())
        .sort("day")
        # Both sides are sorted by `day`, so each region's rows are too.
        .join_asof(capacity, on="day", by="region", strategy="backward", check_sortedness=False)
        .sort("row")
    )
    if joined["centred_capacity"].null_count():
        raise RuntimeError("A training row has no centred capacity.")
    return joined.with_columns(capacity=pl.col("centred_capacity")).select(train.columns)


def fit_predict_region(
    *,
    train: pl.DataFrame,
    test: pl.DataFrame,
    columns: tuple[str, ...],
    train_columns: tuple[str, ...],
    setting: Setting,
    seed: int,
    device: str,
) -> np.ndarray | None:
    """Fit one region's model on every hour, and predict megawatts.

    The model learns `power_mw / capacity` of the training rows, whose `capacity` is the centred
    capacity that `run_arms` sets, and its fraction is multiplied by the test rows' trailing
    capacity. Predictions are clipped to between 0 and 1.5 times the region's capacity.

    Args:
        train: The region's training rows.
        test: The region's test rows.
        columns: The columns to predict from (`solar_columns` of the arm).
        train_columns: The columns to fit on, the same roles as `columns`.
        setting: The hyperparameters.
        seed: The seed.
        device: The XGBoost device.

    Returns:
        Predicted megawatts for each test row, or None if there are too few training rows.
    """
    if train.height < MIN_TRAIN_ROWS:
        return None
    model = make_regressor(setting=setting, seed=seed, device=device)
    model.fit(
        train.select(train_columns).to_numpy(),
        (train["power_mw"] / train["capacity"]).to_numpy(),
    )
    model.set_params(device="cpu")
    fraction = np.clip(model.predict(test.select(columns).to_numpy()), 0.0, 1.5)
    return fraction * test["capacity"].to_numpy()


def run_arms(
    *,
    actuals: pl.DataFrame,
    arms: list[SolarArm],
    frames: dict[str, pl.DataFrame],
    months: tuple[date, ...],
    purpose: str,
    settings: tuple[str, ...],
    seeds: tuple[int, ...],
    device: str,
    exact_basis_only: bool = False,
) -> pl.DataFrame:
    """Fit every arm for every month and region, and return the predictions.

    The training rows of a month are normalised by the centred capacity (`centred_capacity`), from
    the hours up to that month's cutoff; the test rows keep their trailing capacity.

    Args:
        actuals: The output of `read_actuals`, from which the centred capacity is computed.
        arms: The arms to fit. `frames` holds one frame per lead, keyed by lead; an arm trained on
            another lead reads that lead's frame for its training rows.
        frames: The frames, already limited to the rows that every arm of the lead can use.
        months: The months to predict, each fitted on the days up to two days before it.
        purpose: `selection` or `test`.
        settings: The setting names.
        seeds: The seeds.
        device: The XGBoost device.
        exact_basis_only: If true, train only on 2026 hours, where the target is real-time output or
            carries ENTSO-E's own hourly level (the robustness row for the constant ratio).

    Returns:
        One row per arm, region, hour, setting, and seed.
    """
    outputs = []
    for month in months:
        month_end = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
        cutoff = month - timedelta(days=2)
        capacity = centred_capacity(actuals=actuals, cutoff=cutoff)
        for arm in arms:
            test_frame = frames[arm.test_key]
            train_frame = frames[arm.train_key]
            columns = solar_columns(source=arm.source, calendar=arm.calendar)
            # The label is hour-ending, so the hour that starts at 23:00 on the last day of a month
            # carries the next month's first label and belongs to the month it starts in.
            start_date = (pl.col("time") - pl.duration(hours=1)).dt.date()
            test_month = test_frame.filter((start_date >= month) & (start_date < month_end))
            train_rows = train_frame.filter(pl.col("time").dt.date() <= cutoff)
            if exact_basis_only:
                train_rows = train_rows.filter(pl.col("time") > ROBUST_TRAIN_START)
            train_rows = with_centred_capacity(train=train_rows, capacity=capacity)
            for region in REGIONS:
                region_test = test_month.filter(pl.col("region") == region)
                region_train = train_rows.filter(pl.col("region") == region)
                if region_test.height == 0:
                    continue
                for setting_name in settings:
                    for seed in seeds:
                        predicted = fit_predict_region(
                            train=region_train,
                            test=region_test,
                            columns=columns,
                            train_columns=columns,
                            setting=SETTINGS[setting_name],
                            seed=seed,
                            device=device,
                        )
                        if predicted is None:
                            SKIPPED.append(
                                {
                                    "group": arm.group,
                                    "lead": arm.lead,
                                    "arm": arm.source,
                                    "region": region,
                                    "month": f"{month:%Y-%m}",
                                    "purpose": purpose,
                                    "training_rows": region_train.height,
                                }
                            )
                            if purpose == "test":
                                raise RuntimeError(
                                    f"{arm.group} {arm.lead} {arm.source} region {region} "
                                    f"{month:%Y-%m}: {region_train.height} training rows"
                                )
                            continue
                        outputs.append(
                            region_test.select(
                                pl.lit(arm.group).alias("group"),
                                pl.lit(arm.lead).alias("lead"),
                                pl.lit(arm.source).alias("arm"),
                                pl.lit(arm.train_lead).alias("train_lead"),
                                pl.lit(setting_name).alias("setting"),
                                pl.lit(seed).cast(pl.Int8).alias("seed"),
                                "region",
                                "time",
                                pl.Series("pred_mw", predicted).cast(pl.Float32),
                                pl.col("power_mw").cast(pl.Float32).alias("actual_mw"),
                                pl.col("capacity").cast(pl.Float32),
                                pl.lit(f"{month:%Y-%m}").alias("month"),
                                pl.lit(purpose).alias("purpose"),
                                "target_basis",
                                pl.lit(TRAINING_CAPACITY).alias("training_capacity"),
                            )
                        )
        print(f"Part C {purpose} {month:%Y-%m}", flush=True)
    return pl.concat(outputs) if outputs else pl.DataFrame()


def national_table(*, predictions: pl.DataFrame) -> pl.DataFrame:
    """Sum the regional forecasts to a national forecast, seed-averaged, on hours with all regions.

    Args:
        predictions: Regional predictions from `run_arms`.

    Returns:
        One row per lead, arm, setting, and hour, with the national forecast and the sum of the
        regions' eCO2mix output, in gigawatts.
    """
    if predictions.height == 0:
        return predictions
    regional = (
        predictions.group_by(
            "group", "lead", "arm", "train_lead", "setting", "purpose", "month", "region", "time"
        )
        .agg(
            pl.col("pred_mw").mean(),
            pl.col("actual_mw").first(),
            pl.col("seed").n_unique().alias("n_seeds"),
        )
        .with_columns(abs_regional_mw=(pl.col("pred_mw") - pl.col("actual_mw")).abs())
    )
    return (
        regional.group_by(
            "group", "lead", "arm", "train_lead", "setting", "purpose", "month", "time"
        )
        .agg(
            (pl.col("pred_mw").sum() / 1000.0).alias("pred_gw"),
            (pl.col("actual_mw").sum() / 1000.0).alias("eco2mix_gw"),
            (pl.col("abs_regional_mw").sum() / 1000.0).alias("abs_regional_sum_gw"),
            pl.col("region").n_unique().alias("n_regions"),
        )
        .filter(pl.col("n_regions") == len(REGIONS))
        .drop("n_regions")
    )


def day_scores(*, national: pl.DataFrame, entsoe: pl.DataFrame) -> pl.DataFrame:
    """Reduce national forecasts to one row per arm and day, midday only (forecast minus actual).

    A day is a UTC date of the hour's start. Midday is the hours whose start is 10:00 to 14:00 UTC,
    which are the labels 11:00 to 15:00. `normal_winter_day` is a December, January, or February
    day that is not an event day, is before `NORMAL_DAYS_END`, and has all 24 hours of ENTSO-E
    actual, RTE forecast, and our forecast. `normal_winter_day_to_10_dec` is the same without the
    `NORMAL_DAYS_END` limit, for the sensitivity row only.

    Args:
        national: The output of `national_table`.
        entsoe: The output of `read_entsoe_solar`.

    Returns:
        One row per arm, setting, purpose, lead, and day.
    """
    keys = ["group", "lead", "arm", "train_lead", "setting", "purpose"]
    print(
        f"Days before {RTE_SOLAR_ALIGNED_FROM} leave the solar normal-day sets (RTE's solar "
        f"forecast "
        "on ENTSO-E is stamped one hour late until 8 January 2026)."
    )
    hours = national.select("time").unique().join(entsoe, on="time", how="left")
    dropped_days = missing_rte_solar_days(
        frame=hours.with_columns(
            start=pl.col("time") - pl.duration(hours=1),
        ).with_columns(day=pl.col("start").dt.date(), start_hour=pl.col("start").dt.hour())
    )
    joined = (
        national.join(entsoe, on="time", how="inner")
        .drop_nulls(["entsoe_actual_gw", "rte_da_gw"])
        .with_columns(
            start=pl.col("time") - pl.duration(hours=1),
            error_gw=pl.col("pred_gw") - pl.col("entsoe_actual_gw"),
            rte_error_gw=pl.col("rte_da_gw") - pl.col("entsoe_actual_gw"),
            error_own_basis_gw=pl.col("pred_gw") - pl.col("eco2mix_gw"),
        )
        .with_columns(day=pl.col("start").dt.date(), start_hour=pl.col("start").dt.hour())
    )
    complete = joined.group_by(*keys, "day").agg(pl.len().alias("n_hours"))
    midday = (
        joined.filter(pl.col("start_hour").is_between(*MIDDAY_HOURS))
        .group_by(*keys, "day")
        .agg(
            pl.len().alias("n_midday"),
            pl.col("error_gw").mean(),
            pl.col("rte_error_gw").mean(),
            pl.col("error_gw").abs().mean().alias("abs_error_gw"),
            pl.col("rte_error_gw").abs().mean().alias("abs_rte_error_gw"),
            pl.col("error_own_basis_gw").abs().mean().alias("abs_error_own_basis_gw"),
            pl.col("entsoe_actual_gw").mean().alias("actual_gw"),
            pl.col("abs_regional_sum_gw").mean().alias("abs_regional_sum_midday_gw"),
        )
        .filter(pl.col("n_midday") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
    )
    hourly = joined.group_by(*keys, "day").agg(
        pl.col("error_gw").abs().mean().alias("hourly_mae_gw"),
        pl.col("rte_error_gw").abs().mean().alias("rte_hourly_mae_gw"),
    )
    return (
        midday.join(complete, on=[*keys, "day"])
        .join(hourly, on=[*keys, "day"])
        .with_columns(
            normal_winter_day_to_10_dec=(pl.col("n_hours") == 24)
            & pl.col("day").dt.month().is_in(WINTER_MONTHS)
            & ~pl.col("day").is_in(list(EVENT_DATES))
            & ~pl.col("day").is_in(dropped_days)
            & (pl.col("day") >= RTE_SOLAR_ALIGNED_FROM)
            & (pl.col("purpose") == "test"),
            is_event_day=pl.col("day").is_in(list(EVENT_DATES)),
        )
        .with_columns(
            normal_winter_day=pl.col("normal_winter_day_to_10_dec")
            & (pl.col("day") < NORMAL_DAYS_END)
        )
        .drop("n_midday", "n_hours")
    )


def choose_best_two(
    *, national: pl.DataFrame, group: str, lead: str, train_lead: str, models: tuple[str, ...]
) -> tuple[str, str] | None:
    """Choose the two weather models with the lowest national error on the selection months.

    The error is the mean absolute error, over the midday hours (labels 11 to 15) in which the
    regions' output is positive, of the national forecast against the sum of the regions' output
    scaled onto ENTSO-E's basis, primary setting, because ENTSO-E's 2025 solar generation is not
    on disk.

    Args:
        national: The national table, which holds the selection months' predictions.
        group: `orig` or `all`.
        lead: `d1` or `d2`.
        train_lead: The lead that the region models were fitted on.
        models: The group's weather models.

    Returns:
        The two best models, or None if fewer than two have predictions on the selection months.
    """
    if national.height == 0:
        return None
    selection = national.filter(
        (pl.col("purpose") == "selection")
        & (pl.col("group") == group)
        & (pl.col("lead") == lead)
        & (pl.col("train_lead") == train_lead)
        & (pl.col("setting") == "primary")
        & pl.col("arm").is_in(list(models))
        & (pl.col("eco2mix_gw") > 0)
        & pl.col("time").dt.hour().is_between(MIDDAY_HOURS[0] + 1, MIDDAY_HOURS[1] + 1)
    ).with_columns((pl.col("pred_gw") - pl.col("eco2mix_gw")).abs().alias("abs_error"))
    # Two months of midday hours: 61 days times 5 hours.
    needed = MIN_SELECTION_SHARE * 61 * (MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
    counts = selection.group_by("arm").agg(pl.len().alias("n_hours"))
    if counts.height < len(models) or counts["n_hours"].min() < needed:  # ty: ignore[unsupported-operator]
        raise RuntimeError(
            f"The selection months of {group} {lead} hold too few midday hours "
            f"(need {needed:.0f} per arm):\n{counts}"
        )
    ranking = selection.group_by("arm").agg(pl.col("abs_error").mean()).sort("abs_error")
    return (ranking["arm"][0], ranking["arm"][1]) if ranking.height >= 2 else None


SCORE_SCOPES: Final[dict[str, pl.Expr]] = {"all scored days": pl.lit(True)}
"""One scope: every scored normal winter day, all of which are in 2026."""


def score_table(*, days: pl.DataFrame) -> pl.DataFrame:
    """Compute the planned scores: midday MAE on normal winter days, and the paired difference.

    The difference is our midday absolute error minus RTE's per day, with a 95% ISO-week block
    bootstrap interval of 2,000 resamples. Both errors are against ENTSO-E's actual solar.

    Args:
        days: The day scores.

    Returns:
        One row per arm, lead, setting, and training lead.
    """
    records = []
    for scope, condition in SCORE_SCOPES.items():
        records += score_records(
            normal=days.filter(pl.col("normal_winter_day") & condition), scope=scope
        )
    return pl.DataFrame(records).sort("scope", "group", "lead", "setting", "mae_gw")


def score_records(*, normal: pl.DataFrame, scope: str) -> list[dict[str, object]]:
    """Score every arm on the given normal days, one record per arm."""
    keys = ["group", "lead", "arm", "train_lead", "setting"]
    records = []
    for key_values, rows in normal.group_by(keys):
        if rows.height < 4:
            continue
        interval = iso_week_bootstrap(
            values=(rows["abs_error_gw"] - rows["abs_rte_error_gw"]).to_numpy(),
            weeks=iso_week_key(dates=rows["day"]),
        )
        mae, rte_mae = float(rows["abs_error_gw"].mean()), float(rows["abs_rte_error_gw"].mean())  # ty: ignore[invalid-argument-type]
        enough_weeks = interval["n_weeks"] >= MIN_INTERVAL_WEEKS
        records.append(
            {
                "scope": scope,
                **dict(zip(keys, key_values, strict=True)),
                "lead_status": "advantaged bound" if key_values[1] == "d1" else "conservative lead",
                "n_days": rows.height,
                "n_iso_weeks": interval["n_weeks"],
                "bias_gw": float(rows["error_gw"].mean()),  # ty: ignore[invalid-argument-type]
                "rte_bias_gw": float(rows["rte_error_gw"].mean()),  # ty: ignore[invalid-argument-type]
                "mae_gw": mae,
                "rte_mae_gw": rte_mae,
                "ratio_to_rte": mae / rte_mae,
                "difference_gw": interval["mean"],
                "low_gw": interval["low"] if enough_weeks else None,
                "high_gw": interval["high"] if enough_weeks else None,
                "significant_5pct": interval["significant"] and enough_weeks,
                "mae_own_basis_gw": float(rows["abs_error_own_basis_gw"].mean()),  # ty: ignore[invalid-argument-type]
                "gate_g_passed": mae <= GATE_G * rte_mae,
            }
        )
    return records


def event_table(*, days: pl.DataFrame) -> pl.DataFrame:
    """Compute the planned scores: each arm's and RTE's midday error on 7 and 8 December.

    The error is forecast minus actual, so a positive error means the forecast promised more solar
    than arrived. The percentile places it among the same arm's normal winter days.

    Args:
        days: The day scores.

    Returns:
        One row per arm and event day.
    """
    keys = ["group", "lead", "arm", "train_lead", "setting"]
    records = []
    for key_values, rows in days.filter(pl.col("purpose") == "test").group_by(keys):
        normal = rows.filter(pl.col("normal_winter_day"))
        for day in EVENT_DATES:
            event = rows.filter(pl.col("day") == day)
            if event.height == 0 or normal.height == 0:
                continue
            records.append(
                {
                    **dict(zip(keys, key_values, strict=True)),
                    "date": day,
                    "lead_status": "advantaged bound"
                    if key_values[1] == "d1"
                    else "conservative lead",
                    "error_gw": float(event["error_gw"][0]),
                    "rte_error_gw": float(event["rte_error_gw"][0]),
                    "hourly_mae_gw": float(event["hourly_mae_gw"][0]),
                    "rte_hourly_mae_gw": float(event["rte_hourly_mae_gw"][0]),
                    "abs_regional_sum_midday_gw": float(event["abs_regional_sum_midday_gw"][0]),
                    "percentile_signed": percentile_among(
                        normal=normal["error_gw"].to_numpy(), value=float(event["error_gw"][0])
                    ),
                    "rte_percentile_signed": percentile_among(
                        normal=normal["rte_error_gw"].to_numpy(),
                        value=float(event["rte_error_gw"][0]),
                    ),
                    "normal_n_days": normal.height,
                }
            )
    return pl.DataFrame(records).sort("group", "lead", "setting", "date", "error_gw")


SENSITIVITY_DAY_SETS: Final[dict[str, tuple[list[date], bool]]] = {
    "normal winter days up to 5 December (the page's set)": ([], False),
    "without 1 to 5 December": ([date(2026, 12, day) for day in range(1, 6)], False),
    "sensitivity only, not normal days: also 6 to 10 December, event days still out": ([], True),
}
"""Plan item 30: each day set's label, the days to drop from the normal winter days, and whether the
set also keeps the days from 6 to 10 December (`normal_winter_day_to_10_dec`), which are not normal
days and appear only in the row that says so."""


def december_sensitivity(*, days: pl.DataFrame) -> pl.DataFrame:
    """Score the primary forecast on the normal winter days with and without early December days.

    Args:
        days: The day scores.

    Returns:
        One row per day set, with the primary forecast's and RTE's midday MAE and the paired
        difference.
    """
    pieces = []
    for label, (dropped, with_late_days) in SENSITIVITY_DAY_SETS.items():
        base = "normal_winter_day_to_10_dec" if with_late_days else "normal_winter_day"
        masked = days.with_columns(normal_winter_day=pl.col(base) & ~pl.col("day").is_in(dropped))
        table = score_table(days=masked).filter(pl.col("scope") == "all scored days")
        if table.height == 0:
            continue
        pieces.append(
            mark_primary(table=table)
            .filter(pl.col("is_primary"))
            .with_columns(day_set=pl.lit(label))
        )
    if not pieces:
        return pl.DataFrame()
    return pl.concat(pieces, how="diagonal_relaxed").select(
        "day_set",
        "n_days",
        "n_iso_weeks",
        "mae_gw",
        "rte_mae_gw",
        "ratio_to_rte",
        "difference_gw",
        "low_gw",
        "high_gw",
        "bias_gw",
        "rte_bias_gw",
    )


def eco2mix_basis_table(
    *, national: pl.DataFrame, entsoe: pl.DataFrame, days: pl.DataFrame
) -> pl.DataFrame:
    """Score the primary forecast and RTE's against ENTSO-E's actual and against eCO2mix's solar.

    The hours are the midday hours (starting 10 to 14 UTC) of the scored normal winter days. Our
    forecast learns eCO2mix's level, and RTE's forecast sits on ENTSO-E's level, so the ratio of
    the two errors depends on which measure is the truth. `eco2mix_minus_entsoe_gw` is the gap
    between the two measures over the same hours.

    Args:
        national: The national table.
        entsoe: The output of `read_entsoe_solar`.
        days: The day scores.

    Returns:
        One row per month and basis, then `all`, with both forecasts' MAE and bias, their ratio,
        and the gap between the two measures.
    """
    from build_demand_inputs import read_eco2mix_national

    condition = pl.all_horizontal(pl.col(column) == value for column, value in PRIMARY.items())
    scored = days.filter(condition & pl.col("normal_winter_day") & (pl.col("purpose") == "test"))
    eco = read_eco2mix_national().select(
        pl.col("time").alias("start"), pl.col("eco2mix_solar_gw").alias("eco_raw_gw")
    )
    hours = (
        national.filter(pl.all_horizontal(pl.col(c) == v for c, v in PRIMARY.items()))
        .filter(pl.col("purpose") == "test")
        .join(entsoe, on="time")
        .with_columns(start=pl.col("time") - pl.duration(hours=1))
        .with_columns(day=pl.col("start").dt.date(), start_hour=pl.col("start").dt.hour())
        .filter(
            pl.col("day").is_in(scored["day"].implode())
            & pl.col("start_hour").is_between(*MIDDAY_HOURS)
        )
        .join(eco, on="start")
        .drop_nulls(["entsoe_actual_gw", "rte_da_gw", "eco_raw_gw"])
        .with_columns(month=pl.col("start").dt.strftime("%Y-%m"))
    )
    records = []
    for month, frame in [*hours.group_by("month"), ("all", hours)]:
        for basis, truth in (
            ("ENTSO-E actual", "entsoe_actual_gw"),
            ("eCO2mix consolidated", "eco_raw_gw"),
        ):
            ours = frame["pred_gw"] - frame[truth]
            rte = frame["rte_da_gw"] - frame[truth]
            records.append(
                {
                    "month": month if isinstance(month, str) else month[0],
                    "basis": basis,
                    "n_days": frame["day"].n_unique(),
                    "our_mae_gw": float(ours.abs().mean()),  # ty: ignore[invalid-argument-type]
                    "rte_mae_gw": float(rte.abs().mean()),  # ty: ignore[invalid-argument-type]
                    "ratio_to_rte": float(ours.abs().mean()) / float(rte.abs().mean()),  # ty: ignore[invalid-argument-type]
                    "our_bias_gw": float(ours.mean()),  # ty: ignore[invalid-argument-type]
                    "rte_bias_gw": float(rte.mean()),  # ty: ignore[invalid-argument-type]
                    "eco2mix_minus_entsoe_gw": float(
                        (frame["eco_raw_gw"] - frame["entsoe_actual_gw"]).mean()  # ty: ignore[invalid-argument-type]
                    ),
                }
            )
    return pl.DataFrame(records).sort("month", "basis")


def basis_table(*, national: pl.DataFrame, entsoe: pl.DataFrame) -> pl.DataFrame:
    """Compare the sum of the regions' eCO2mix output with ENTSO-E's actual solar generation.

    The regional models learn eCO2mix's output, and the scores use ENTSO-E's, so a difference in
    basis shows up as a bias in every arm.

    Args:
        national: The national table (any arm carries the same eCO2mix sum).
        entsoe: The ENTSO-E series.

    Returns:
        Per month, the daytime ratio of ENTSO-E's output to eCO2mix's, and the midday mean of each.
    """
    one_arm = national.filter(
        (pl.col("purpose") == "test")
        & pl.all_horizontal(pl.col(column) == value for column, value in PRIMARY.items())
    )
    joined = (
        one_arm.join(entsoe, on="time", how="inner")
        .drop_nulls("entsoe_actual_gw")
        .filter(pl.col("eco2mix_gw") > 0.05)
    )
    return (
        joined.group_by("month")
        .agg(
            (pl.col("entsoe_actual_gw").sum() / pl.col("eco2mix_gw").sum()).alias(
                "entsoe_over_eco2mix"
            ),
            pl.col("entsoe_actual_gw").mean().alias("entsoe_mean_gw"),
            pl.col("eco2mix_gw").mean().alias("eco2mix_mean_gw"),
            pl.len().alias("n_hours"),
        )
        .sort("month")
    )


def icon_d2_table(*, regional: pl.DataFrame) -> pl.DataFrame:
    """Compare ICON-D2 with the all-model mean on the regions ICON-D2 covers, at the day-ahead lead.

    The error is the absolute error as a share of the region's capacity, over daytime hours of
    normal winter days that both arms have. ICON-D2 has no national forecast, so there is no
    comparison with RTE.

    Args:
        regional: The regional predictions of the test months.

    Returns:
        One row per region.
    """
    base = (
        regional.filter(
            (pl.col("group") == "icon")
            & (pl.col("setting") == "primary")
            & (pl.col("time").dt.month().is_in(WINTER_MONTHS))
            & (pl.col("time").dt.hour().is_between(MIDDAY_HOURS[0] + 1, MIDDAY_HOURS[1] + 1))
        )
        .with_columns(
            share=(pl.col("pred_mw") - pl.col("actual_mw")).abs() / pl.col("capacity"),
            day=pl.col("time").dt.date(),
        )
        .filter(~pl.col("day").is_in(list(EVENT_DATES)))
    )
    wide = (
        base.group_by("region", "arm", "time")
        .agg(pl.col("share").mean())
        .pivot(on="arm", index=["region", "time"], values="share")
        .drop_nulls()
    )
    if wide.height == 0 or "icon_d2" not in wide.columns:
        return pl.DataFrame()
    return (
        wide.group_by("region")
        .agg(
            pl.col("icon_d2").mean().alias("icon_d2_mae_share_of_capacity"),
            pl.col("mean_all").mean().alias("mean_all_mae_share_of_capacity"),
            pl.len().alias("n_hours"),
        )
        .sort("region")
    )


class Group(NamedTuple):
    """One group of weather models whose frames share a row set."""

    name: str
    leads: dict[str, tuple[str, ...]]
    """The weather models with data at each lead, `d1` and perhaps `d2`."""
    calendar: str
    """`day_of_year`, or `elevation` where the history misses days of the year in a test month."""


GROUP_SETTINGS: Final[dict[str, tuple[tuple[str, ...], date, str]]] = {
    "orig": (ORIGINAL_MODELS, date(2024, 4, 1), "elevation"),
    "all": (DEMAND_MODELS, date(2025, 3, 1), "elevation"),
}
"""For each group: its candidate weather models, the date from which a model must have forecasts
(90% of hours, in every region), and its calendar column. Both groups read the sun's elevation, so a
gap between a model's score in `orig` and in `all` does not mix in a calendar difference. The `all`
group trains from February 2025 (AIFS starts then), so a January test month has days of the year its
training rows lack, which rules out the day of the year there."""


def find_groups(*, actuals: pl.DataFrame) -> list[Group]:
    """Find which weather models of the `orig` and `all` groups have forecasts at each lead.

    The `all` group is kept only if it holds more models than the `orig` group.

    Args:
        actuals: The output of `read_actuals`.

    Returns:
        The groups, `orig` first.
    """
    groups: list[Group] = []
    raw = {
        lead: build_frame(actuals=actuals, lead=lead, models=DEMAND_MODELS, combinations={})
        for lead in ("d1", "d2")
    }
    for name, (candidates, since, calendar) in GROUP_SETTINGS.items():
        d1 = models_with_data(frame=raw["d1"], models=candidates, since=since)
        d2 = models_with_data(frame=raw["d2"], models=d1, since=since)
        leads = {lead: models for lead, models in (("d1", d1), ("d2", d2)) if len(models) >= 2}
        if (
            name == "all"
            and groups
            and len(leads.get("d1", ())) <= len(groups[0].leads.get("d1", ()))
        ):
            continue
        if leads:
            groups.append(Group(name, leads, calendar))
    primary = next((g for g in groups if g.name == PRIMARY["group"]), None)
    if primary is None or set(primary.leads.get(PRIMARY["lead"], ())) != PRIMARY_D2_MODELS:
        raise RuntimeError(
            f"The primary forecast needs group {PRIMARY['group']} at {PRIMARY['lead']} with "
            f"{sorted(PRIMARY_D2_MODELS)}; found {primary.leads if primary else None}. "
            "Is fetch_more.py finished?"
        )
    return groups


def require_event_middays(*, frame: pl.DataFrame, key: str) -> None:
    """Raise unless every region has all the midday hours of both event days.

    Args:
        frame: One lead's frame of a group, after the rows with a missing member are dropped.
        key: The frame's name, for the message.

    Raises:
        RuntimeError: If an event day lacks a midday region-hour.
    """
    expected = (MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1) * len(REGIONS)
    for day in EVENT_DATES:
        n = frame.filter(
            (pl.col("time").dt.date() == day)
            & pl.col("time").dt.hour().is_between(MIDDAY_HOURS[0] + 1, MIDDAY_HOURS[1] + 1)
        ).height
        if n != expected:
            raise RuntimeError(f"{key}: {n} of {expected} midday region-hours on {day}.")


def group_frames_and_arms(
    *, actuals: pl.DataFrame, group: Group, include_d1_trained_d2: bool
) -> tuple[dict[str, pl.DataFrame], list[SolarArm]]:
    """Build a group's frames and its arms, one arm for each source, lead, and training lead.

    A `d2` arm is fitted on `d2` forecasts, whose history now runs from the group's start date.
    The exploratory `d1`-trained arm (fitted on the `d1` forecasts of the same weather models and
    applied to `d2`) answers no planned question, so it is built only on request.

    Args:
        actuals: The output of `read_actuals`.
        group: The group.
        include_d1_trained_d2: Whether to add the exploratory `d1`-trained arms at `d2`.

    Returns:
        The frames keyed `<group>_d1`, `<group>_d2`, and `<group>_d1_for_d2`, and the arms.
    """
    frames: dict[str, pl.DataFrame] = {}
    arms: list[SolarArm] = []
    for lead, models in group.leads.items():
        combinations = combinations_of(models=models)
        d2_members = group.leads.get("d2", ())
        if lead == "d1" and d2_members and set(d2_members) != set(models):
            # The like-for-like comparator of `mean_all` at `d2`: the mean of the models `d2` holds.
            combinations["mean_d2_members"] = tuple(d2_members)
        sources = [*models, *combinations]
        frame = build_frame(actuals=actuals, lead=lead, models=models, combinations=combinations)
        frames[f"{group.name}_{lead}"] = frame.filter(valid_mask(frame=frame, sources=sources))
        require_event_middays(frame=frames[f"{group.name}_{lead}"], key=f"{group.name}_{lead}")
        arms += [
            SolarArm(
                group.name,
                lead,
                source,
                lead,
                f"{group.name}_{lead}",
                f"{group.name}_{lead}",
                group.calendar,
            )
            for source in sources
        ]
        if lead == "d2" and include_d1_trained_d2:
            d1_frame = build_frame(
                actuals=actuals, lead="d1", models=models, combinations=combinations
            )
            frames[f"{group.name}_d1_for_d2"] = d1_frame.filter(
                valid_mask(frame=d1_frame, sources=sources)
            )
            arms += [
                SolarArm(
                    group.name,
                    "d2",
                    source,
                    "d1",
                    f"{group.name}_d2",
                    f"{group.name}_d1_for_d2",
                    group.calendar,
                )
                for source in sources
            ]
    return frames, arms


def add_best_two(
    *,
    frames: dict[str, pl.DataFrame],
    arms: list[SolarArm],
    national_selection: pl.DataFrame,
    group: Group,
) -> tuple[list[SolarArm], list[dict[str, str]]]:
    """Choose each (lead, training lead) pair's best two weather models, and add their mean.

    Args:
        frames: The group's frames, extended in place with `best_two_<train_lead>` columns.
        arms: The group's arms.
        national_selection: The national table of the selection months.
        group: The group.

    Returns:
        The new arms and the table of choices.
    """
    new_arms: list[SolarArm] = []
    choices: list[dict[str, str]] = []
    window = ", ".join(f"{month:%Y-%m}" for month in SELECTION_MONTHS[group.name])
    for lead, train_lead in sorted({(arm.lead, arm.train_lead) for arm in arms}):
        chosen = choose_best_two(
            national=national_selection,
            group=group.name,
            lead=lead,
            train_lead=train_lead,
            models=group.leads[lead],
        )
        if chosen is None:
            print(f"WARNING: no best two for {group.name} {lead} trained on {train_lead}.")
            continue
        source = f"best_two_{train_lead}"
        template = next(a for a in arms if a.lead == lead and a.train_lead == train_lead)
        for key in {template.test_key, template.train_key}:
            frames[key] = add_mean(frame=frames[key], name=source, members=chosen)
        new_arms.append(
            SolarArm(
                group.name,
                lead,
                source,
                train_lead,
                template.test_key,
                template.train_key,
                group.calendar,
            )
        )
        choices.append(
            {
                "group": group.name,
                "lead": lead,
                "train_lead": train_lead,
                "best_two": ", ".join(chosen),
                "window": f"{window}, midday, against the eCO2mix sum on ENTSO-E's basis",
            }
        )
    return new_arms, choices


def check_saved_options(
    *,
    path: Path,
    settings: tuple[str, ...],
    seeds: tuple[int, ...],
    test_months: tuple[date, ...],
    include_d1_trained_d2: bool | None,
) -> None:
    """Raise if a saved predictions file was written with other options than this run's.

    Args:
        path: The saved file.
        settings: This run's setting names.
        seeds: This run's seeds.
        test_months: This run's test months.
        include_d1_trained_d2: Whether this run fits the `d1`-trained `d2` arms, or None for a
            file that has no such arms (ICON-D2).

    Raises:
        RuntimeError: If the settings, seeds, test months, `d1`-trained arms, or the training
            rows' normaliser (`TRAINING_CAPACITY`) differ.
    """
    if "training_capacity" not in pl.read_parquet_schema(path):
        raise RuntimeError(
            f"{path} has no training_capacity column, so its training rows were not normalised by "
            f"{TRAINING_CAPACITY}; delete it to refit."
        )
    saved = pl.read_parquet(
        path,
        columns=["setting", "seed", "month", "purpose", "lead", "train_lead", "training_capacity"],
    )
    saved_months = set(saved.filter(pl.col("purpose") == "test")["month"].unique())
    has_d1_trained = (
        saved.filter((pl.col("lead") == "d2") & (pl.col("train_lead") == "d1")).height > 0
    )
    if (
        set(saved["setting"].unique()) != set(settings)
        or set(saved["seed"].unique()) != set(seeds)
        or saved_months != {f"{month:%Y-%m}" for month in test_months}
        or (include_d1_trained_d2 is not None and has_d1_trained != include_d1_trained_d2)
        or set(saved["training_capacity"].unique()) != {TRAINING_CAPACITY}
    ):
        raise RuntimeError(
            f"{path} was written with other settings, seeds, months, d1-trained arms, or training "
            "normaliser; "
            "delete it to refit."
        )


def run_group(
    *,
    actuals: pl.DataFrame,
    group: Group,
    test_months: tuple[date, ...],
    seeds: tuple[int, ...],
    settings: tuple[str, ...],
    device: str,
    include_d1_trained_d2: bool,
) -> None:
    """Fit one group's selection and test arms, and save its predictions and its choices.

    A group whose `predictions_solar_<group>.parquet` exists is skipped, so a stopped run resumes.
    The group `all` also fits the robustness row: the primary forecast for December 2026, trained on
    the hours of 2026, whose target is real-time output or carries ENTSO-E's own hourly level.

    Args:
        actuals: The output of `read_actuals`.
        group: The group.
        test_months: The test months.
        seeds: The seeds.
        settings: The setting names.
        device: The XGBoost device.
        include_d1_trained_d2: Whether to add the exploratory `d1`-trained arms at `d2`.
    """
    target = output_path(name=f"predictions_solar_{group.name}.parquet")
    if target.exists():
        check_saved_options(
            path=target,
            settings=settings,
            seeds=seeds,
            test_months=test_months,
            include_d1_trained_d2=include_d1_trained_d2,
        )
        print(f"Group {group.name} is already fitted: {target}", flush=True)
        return
    frames, arms = group_frames_and_arms(
        actuals=actuals, group=group, include_d1_trained_d2=include_d1_trained_d2
    )
    selection_arms = [arm for arm in arms if arm.source in group.leads[arm.lead]]
    selection = run_arms(
        actuals=actuals,
        arms=selection_arms,
        frames=frames,
        months=SELECTION_MONTHS[group.name],
        purpose="selection",
        settings=("primary",),
        seeds=seeds,
        device=device,
    )
    new_arms, choices = add_best_two(
        frames=frames,
        arms=arms,
        national_selection=national_table(predictions=selection),
        group=group,
    )
    test = run_arms(
        actuals=actuals,
        arms=[*arms, *new_arms],
        frames=frames,
        months=test_months,
        purpose="test",
        settings=settings,
        seeds=seeds,
        device=device,
    )
    parts = [selection, test]
    selection_path = output_path(name=f"table_solar_selection_{group.name}.csv")
    pl.DataFrame(
        choices,
        schema={
            "group": pl.String,
            "lead": pl.String,
            "train_lead": pl.String,
            "best_two": pl.String,
            "window": pl.String,
        },
    ).write_csv(selection_path)
    # The group's predictions are saved before the robustness fit, so a crash there loses nothing.
    pl.concat([part for part in parts if part.height], how="diagonal_relaxed").write_parquet(
        target, compression="zstd"
    )
    primary_arm = next(
        (
            arm
            for arm in arms
            if (arm.lead, arm.source, arm.train_lead)
            == (PRIMARY["lead"], PRIMARY["arm"], PRIMARY["train_lead"])
        ),
        None,
    )
    if group.name == PRIMARY["group"] and date(2026, 12, 1) in test_months and primary_arm is None:
        print("WARNING: the primary arm is missing, so the robustness row is skipped.", flush=True)
    if group.name == PRIMARY["group"] and date(2026, 12, 1) in test_months and primary_arm:
        robust = run_arms(
            actuals=actuals,
            arms=[primary_arm._replace(group="robust_exact")],
            frames=frames,
            months=(date(2026, 12, 1),),
            purpose="test",
            settings=("primary",),
            seeds=seeds,
            device=device,
            exact_basis_only=True,
        )
        if robust.height:
            pl.concat([*parts, robust], how="diagonal_relaxed").write_parquet(
                target, compression="zstd"
            )
    skipped = [row for row in SKIPPED if row["group"] == group.name]
    pl.DataFrame(
        skipped,
        schema={
            "group": pl.String,
            "lead": pl.String,
            "arm": pl.String,
            "region": pl.String,
            "month": pl.String,
            "purpose": pl.String,
            "training_rows": pl.Int64,
        },
    ).write_csv(output_path(name=f"table_solar_skipped_fits_{group.name}.csv"))


def run(*, months: str, quick: bool, device: str, include_d1_trained_d2: bool) -> None:
    """Fit every group of Part C, ICON-D2's regional comparison, and save the predictions."""
    seeds = SEEDS[:1] if quick else SEEDS
    test_months = WINTER_TEST_MONTHS if months == "winter" else ALL_TEST_MONTHS
    settings = ("primary",) if quick else ("primary", "sensitivity")
    entsoe = read_entsoe_solar()
    actuals, ratio, held_out = read_actuals(entsoe=entsoe)
    print(f"Constant ratio of ENTSO-E solar to the eCO2mix sum: {ratio:.4f}", flush=True)
    held_out.write_csv(output_path(name="table_solar_basis_ratio.csv"))
    groups = find_groups(actuals=actuals)
    if not groups:
        raise RuntimeError("No group of weather models has forecasts.")
    for group in groups:
        print(f"Group {group.name}: {group.leads}", flush=True)
        run_group(
            actuals=actuals,
            group=group,
            test_months=test_months,
            seeds=seeds,
            settings=settings,
            device=device,
            include_d1_trained_d2=include_d1_trained_d2,
        )
    icon_path = output_path(name="predictions_solar_icon.parquet")
    day_ahead_models = next((g.leads["d1"] for g in groups if g.name == "all"), None)
    if icon_path.exists():
        check_saved_options(
            path=icon_path,
            settings=("primary",),
            seeds=seeds,
            test_months=test_months,
            include_d1_trained_d2=None,
        )
    if day_ahead_models is not None and not icon_path.exists():
        icon = icon_d2_run(
            actuals=actuals, models=day_ahead_models, months=test_months, seeds=seeds, device=device
        )
        if icon is not None:
            icon.write_parquet(icon_path, compression="zstd")


def icon_d2_run(
    *,
    actuals: pl.DataFrame,
    models: tuple[str, ...],
    months: tuple[date, ...],
    seeds: tuple[int, ...],
    device: str,
) -> pl.DataFrame | None:
    """Fit ICON-D2 and the all-model mean on the regions that ICON-D2 covers, at the `d1` lead.

    ICON-D2's domain misses part of France, so the comparison is regional. A region is covered if
    ICON-D2 has radiation and temperature in 90% of its hours since 1 November 2025. Both arms
    read the sun's elevation in place of the day of the year, because their training history is
    short.

    Args:
        actuals: The output of `read_actuals`.
        models: The `all` group's `d1` weather models.
        months: The test months.
        seeds: The seeds.
        device: The XGBoost device.

    Returns:
        The regional predictions of group `icon`, or None if no region is covered.
    """
    combinations = {"mean_all": models}
    frame = build_frame(
        actuals=actuals, lead="d1", models=(*models, "icon_d2"), combinations=combinations
    )
    recent = frame.filter(pl.col("time") >= pl.lit(ICON_D2_WINDOW_START).cast(pl.Datetime))
    shares = recent.group_by("region").agg(
        (pl.col("icon_d2__radiation").is_not_null() & pl.col("icon_d2__temperature").is_not_null())
        .mean()
        .alias("share")
    )
    covered = shares.filter(pl.col("share") >= 0.9)["region"].to_list()
    print("ICON-D2 covers regions:", covered, flush=True)
    if not covered:
        return None
    frame = frame.filter(pl.col("region").is_in(covered))
    frame = frame.filter(valid_mask(frame=frame, sources=["icon_d2", "mean_all"]))
    return run_arms(
        actuals=actuals,
        arms=[
            SolarArm("icon", "d1", source, "d1", "icon_d1", "icon_d1", "elevation")
            for source in ("icon_d2", "mean_all")
        ],
        frames={"icon_d1": frame},
        months=months,
        purpose="test",
        settings=("primary",),
        seeds=seeds,
        device=device,
    )


def restrict_to_common_days(*, days: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Limit `normal_winter_day` to the days that every compared arm has.

    Each arm's normal days are the days that arm has 24 complete hours for. Arms in one table, and
    RTE's error in each row, must rest on the same days, so a day counts only if every test arm of
    the groups `orig` and `all` has it.

    Args:
        days: The output of `day_scores`.

    Returns:
        The day scores with `normal_winter_day` restricted, and report lines that give the number of
        arms and of dropped days.

    Raises:
        RuntimeError: If a winter test month loses more than `MAX_LOST_DAYS` days.
    """
    arm_keys = ["group", "lead", "arm", "train_lead", "setting"]
    compared = days.filter(
        (pl.col("purpose") == "test")
        & pl.col("group").is_in(["orig", "all"])
        & pl.col("normal_winter_day")
    )
    if compared.height == 0:
        return days, ["No normal winter day was scored."]
    n_arms = compared.select(arm_keys).unique().height
    per_day = compared.group_by("day").agg(pl.struct(arm_keys).n_unique().alias("n"))
    common = per_day.filter(pl.col("n") == n_arms)["day"]
    dropped = per_day.filter(pl.col("n") != n_arms).with_columns(
        month=pl.col("day").dt.strftime("%Y-%m")
    )
    lost = dropped.group_by("month").agg(pl.len().alias("days_lost")).sort("month")
    if lost.height and lost["days_lost"].max() > MAX_LOST_DAYS:  # ty: ignore[unsupported-operator]
        raise RuntimeError(f"A winter test month loses more than {MAX_LOST_DAYS} days:\n{lost}")
    restricted = days.with_columns(
        normal_winter_day=pl.col("normal_winter_day")
        & (~pl.col("group").is_in(["orig", "all"]) | pl.col("day").is_in(common.implode()))
    )
    lines = [
        (
            f"Compared arms: {n_arms} (groups `orig` and `all`, every lead, training lead, and "
            f"setting). "
            f"A normal winter day counts only if every one of them has it: {common.len()} days "
            f"kept, "
            f"{dropped.height} dropped."
        ),
    ]
    if lost.height:
        lines += ["", markdown_table(frame=lost)]
    return restricted, lines


def mark_primary(*, table: pl.DataFrame) -> pl.DataFrame:
    """Add `is_primary`: whether a row is the named primary forecast."""
    if table.height == 0:
        return table
    condition = pl.lit(True)
    for column, value in PRIMARY.items():
        if column in table.columns:
            condition = condition & (pl.col(column) == value)
    return table.with_columns(is_primary=condition)


def robustness_table(*, days: pl.DataFrame) -> pl.DataFrame:
    """Compare the primary forecast with its refit on the hours of 2026, for December 2026.

    `robust_exact` trains only on 2026 hours, whose target is real-time output or carries ENTSO-E's
    own hourly level, so a gap between the two rows is the error of the constant ratio that scales
    the consolidated hours of 2024 and 2025.

    Args:
        days: The day scores.

    Returns:
        One row per variant, over the same December 2026 days.
    """
    december = days.filter(
        pl.col("normal_winter_day")
        & (pl.col("day").dt.strftime("%Y-%m") == "2026-12")
        & (pl.col("setting") == "primary")
    )
    primary = december.filter(
        (pl.col("group") == PRIMARY["group"])
        & (pl.col("lead") == PRIMARY["lead"])
        & (pl.col("arm") == PRIMARY["arm"])
        & (pl.col("train_lead") == PRIMARY["train_lead"])
    ).with_columns(variant=pl.lit("full history"))
    robust = december.filter(pl.col("group") == "robust_exact").with_columns(
        variant=pl.lit("2026 hours only")
    )
    both = pl.concat([primary, robust], how="diagonal_relaxed")
    if both.height == 0 or robust.height == 0:
        return pl.DataFrame()
    shared = (
        both.group_by("day").agg(pl.col("variant").n_unique().alias("n")).filter(pl.col("n") == 2)
    )
    return (
        both.join(shared.select("day"), on="day")
        .group_by("variant")
        .agg(
            pl.len().alias("n_days"),
            pl.col("error_gw").mean().alias("mean_error_gw"),
            pl.col("abs_error_gw").mean().alias("mae_gw"),
            pl.col("abs_rte_error_gw").mean().alias("rte_mae_gw"),
        )
        .sort("variant")
    )


def read_predictions() -> pl.DataFrame:
    """Read every group's saved predictions, and raise if none exists."""
    paths = sorted(OUTPUT_DIR.glob("predictions_solar_*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No predictions_solar_*.parquet in {OUTPUT_DIR}; run without --analyse-only."
        )
    return pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")


def analyse() -> list[str]:
    """Build the tables from the saved predictions, and return the report lines."""
    predictions = read_predictions()
    entsoe = read_entsoe_solar()
    national = national_table(predictions=predictions.filter(pl.col("group") != "icon"))
    days, common_lines = restrict_to_common_days(days=day_scores(national=national, entsoe=entsoe))
    scores = mark_primary(table=score_table(days=days))
    events = mark_primary(table=event_table(days=days))
    if scores.height and not scores["is_primary"].any():
        raise RuntimeError(f"The named primary forecast {PRIMARY} has no row in the score table.")
    if events.height and events.filter(pl.col("is_primary")).height < len(EVENT_DATES):
        raise RuntimeError(f"The named primary forecast {PRIMARY} lacks a row on an event day.")
    lead_comparison = scores.filter(
        (pl.col("scope") == "all scored days")
        & (pl.col("group") == PRIMARY["group"])
        & pl.col("arm").is_in(["mean_all", "mean_d2_members"])
        & (pl.col("setting") == PRIMARY["setting"])
        & (pl.col("train_lead") == pl.col("lead"))
    )
    sensitivity = december_sensitivity(days=days)
    basis = basis_table(national=national, entsoe=entsoe)
    icon = icon_d2_table(regional=predictions)
    eco_basis = eco2mix_basis_table(national=national, entsoe=entsoe, days=days)
    robust = robustness_table(days=days)
    ratio_path = output_path(name="table_solar_basis_ratio.csv")
    ratio_table = pl.read_csv(ratio_path) if ratio_path.exists() else pl.DataFrame()
    selection_files = sorted(OUTPUT_DIR.glob("table_solar_selection_*.csv"))
    selection = (
        pl.concat([pl.read_csv(path) for path in selection_files])
        if selection_files
        else pl.DataFrame()
    )
    skipped_files = sorted(OUTPUT_DIR.glob("table_solar_skipped_fits_*.csv"))
    skipped = (
        pl.concat([pl.read_csv(path) for path in skipped_files])
        if skipped_files
        else pl.DataFrame()
    )
    for name, table in (
        ("scores", scores),
        ("events", events),
        ("december_sensitivity", sensitivity),
        ("eco2mix_basis", eco_basis),
        ("basis", basis),
        ("icon_d2", icon),
        ("robustness", robust),
        ("lead_comparison", lead_comparison),
        ("day_scores", days),
    ):
        table.write_csv(output_path(name=f"table_solar_{name}.csv"))
    arms = sorted(
        predictions.filter(~pl.col("group").is_in(["icon", "robust_exact"]))
        .select("arm", "group")
        .unique()
        .iter_rows()
    )
    calendars = {name: setting[2] for name, setting in GROUP_SETTINGS.items()}
    return [
        "# Our own day-ahead solar forecast against RTE's (Part C)",
        "",
        (
            "Forecast minus actual, gigawatts; a positive error means the forecast promised more "
            "solar than "
            "arrived. Midday is the hours starting 10 to 14 UTC. Actual is ENTSO-E's generation "
            "for France. "
            f"The primary forecast, named before any result, is `{PRIMARY['arm']}` of group "
            f"`{PRIMARY['group']}` at `{PRIMARY['lead']}`, fitted on `{PRIMARY['train_lead']}` "
            f"forecasts, "
            f"setting `{PRIMARY['setting']}` (`is_primary` in the tables). RTE's solar forecast is "
            "published by 18:00 Brussels time on D minus 1, so a `d1` forecast (issued at 08:00 "
            "UTC on "
            "D minus 1) is the advantaged bound, with sharper weather information than RTE had at "
            "its own "
            "deadline. `d2` is the conservative lead, and the column `lead_status` labels each row."
        ),
        "",
        "## Feature columns of every arm",
        "",
        (
            "Every arm's region model reads four columns, in this order: the weather source's "
            "forecast "
            "radiation, its forecast temperature, the UTC hour of the label, and the sun's "
            "elevation at the "
            "hour's midpoint, in both groups and in the ICON-D2 comparison. The elevation replaces "
            "the day "
            "of the year, because the `all` group's training history lacks "
            "some days "
            "of the year that a January test month has, and one calendar column in both groups "
            "keeps a "
            "gap between the groups free of that difference."
        ),
        "",
        *(
            f"- group `{group}`, `{arm}`: "
            f"{', '.join(solar_columns(source=arm, calendar=calendars.get(group, 'elevation')))}"
            for arm, group in arms
        ),
        "",
        "## Capacity that normalises the training rows",
        "",
        (
            "Each region model learns the region's output as a fraction of a capacity proxy, the "
            "99.5th percentile of the region's hourly output over 365 days. The proxy of a test "
            "row is the trailing one, as of the day before, and the predicted fraction is "
            "multiplied by it. The proxy of a training row is centred on the row's day, from the "
            "hours up to the test month's cutoff: a day within 182 days of the cutoff takes the "
            "proxy at the cutoff. A trailing proxy lags the growth of the solar fleet, so spring "
            "hours divided by it would carry fractions inflated by the growth since the previous "
            "summer, and the region models would carry that inflation into the winter test months."
        ),
        "",
        "## Weather models chosen as `best_two`",
        "",
        markdown_table(frame=selection),
        "",
        *duplicate_pair_lines(selection=selection, columns=("group", "lead")),
        "",
        "## Target basis: the regional solar output on ENTSO-E's basis",
        "",
        (
            "The consolidated eCO2mix regional solar (every hour before September 2026) is 10 to "
            "15% "
            "above ENTSO-E's actual solar, and its stamps are 30 minutes late. The stamps are "
            "moved by "
            "`read_power_files`. Each consolidated hour for which ENTSO-E's solar exists (2024 to "
            "2026) is "
            "scaled by that hour's ratio of ENTSO-E to the regional sum, and any other hour by one "
            "constant ratio fitted on March to August 2026. The hourly ratio of an hour uses only "
            "that "
            "hour's output, so no later hour enters a training target. "
            "`table_solar_basis_change.csv` "
            "gives, by year, how much the hourly ratio moves the target against the constant "
            "ratio. "
            "The held-out table is the constant ratio applied to January and February 2026 (bias "
            "and "
            "mean absolute error against ENTSO-E at the midday hours, GW)."
        ),
        "",
        markdown_table(frame=ratio_table, digits=3),
        "",
        "Sum of the regions' scaled output against ENTSO-E on the scored hours, by month:",
        "",
        markdown_table(frame=basis, digits=3),
        "",
        "## Robustness: December 2026 fitted on 2026 hours only",
        "",
        (
            "The primary forecast refitted on the hours of 2026, where the target is real-time "
            "output or "
            "carries ENTSO-E's own hourly level (night hours carry the constant ratio, which "
            "multiplies "
            "zero). A gap to the full-history row is the error of the constant ratio. With "
            "`--months "
            "all`, March to August 2026 are scored months, and the constant ratio is fitted on "
            "those "
            "months' ENTSO-E output, so their scores are not held out."
        ),
        "",
        markdown_table(frame=robust, digits=3),
        "",
        "## Planned: midday MAE on normal winter days, and the paired difference with RTE",
        "",
        *common_lines,
        "",
        (
            "ENTSO-E's archive of RTE's solar forecast is stamped one hour late from 4 July 2025 "
            "to "
            "8 January 2026, against eCO2mix's and ENTSO-E's own measured output, so winter "
            "2025-26 is "
            f"scored from {RTE_SOLAR_ALIGNED_FROM:%-d %B %Y} (`RTE_SOLAR_ALIGNED_FROM`) and "
            f"December 2025 is "
            "not scored."
        ),
        "",
        (
            "`train_lead` says which lead the region models were fitted on. Difference = our "
            "midday "
            "absolute error minus RTE's, per day, with a 95% ISO-week block bootstrap interval. "
            "The two "
            "seeds are averaged before the bootstrap, not resampled."
        ),
        "",
        markdown_table(frame=scores, digits=3),
        "",
        "## Lead comparison: `d1` and `d2` on the same models",
        "",
        (
            "Group `all` holds more models at `d1` than at `d2`, because AROME and HARMONIE have "
            "no "
            "`_previous_day2` forecast (and UKMO none for radiation). Compare `mean_d2_members` at "
            "`d1` "
            "(the mean of the models that `d2` holds) with `mean_all` at `d2`, not `mean_all` at "
            "`d1`, "
            "so that the lead is the only difference."
        ),
        "",
        markdown_table(frame=lead_comparison, digits=3),
        "",
        "## Planned: error on 7 and 8 December, and its percentile among normal winter days",
        "",
        (
            "Each weather model's result on Monday is one episode, one day of one weather "
            "situation, and "
            "is described as that, not as a ranking of the models. Beside the midday error the "
            "table gives the mean absolute error over all "
            "24 hours of the day (`hourly_mae_gw`, and RTE's `rte_hourly_mae_gw`) and the sum over "
            "the "
            "regions of the absolute midday error, on the regions' own output "
            "(`abs_regional_sum_midday_gw`), "
            "which cannot cancel between regions as the national error can."
        ),
        "",
        markdown_table(frame=events, digits=2),
        "",
        "## December sensitivity: the primary forecast on other normal-day sets",
        "",
        (
            "The primary forecast's scores on the normal winter days up to 5 December 2026 (the "
            "page's set), without 1 to 5 December, and, in the one row marked as a sensitivity "
            "only, with 6 to 10 December added back (those days are not normal days). "
            "`n_iso_weeks` counts the "
            "ISO-week blocks "
            "that the bootstrap resamples; an interval needs at least "
            f"{MIN_INTERVAL_WEEKS} blocks and is blank below that."
        ),
        "",
        markdown_table(frame=sensitivity, digits=3),
        "",
        "## Scored against eCO2mix as well as against ENTSO-E (sensitivity)",
        "",
        (
            "The two measures of solar output differ at midday by the amount in the last column, "
            "so each forecast's bias and error depend on which measure is the truth. The page "
            "does not quote the ratio against ENTSO-E without this table."
        ),
        "",
        markdown_table(frame=eco_basis, digits=3),
        "",
        "## Standing bias of each forecast",
        "",
        (
            "`bias_gw` and `rte_bias_gw` in the planned table are the mean midday error (forecast "
            "minus "
            "actual) on the normal winter days. Monday's error is read against that bias: a "
            "forecast "
            "that is 0.5 GW high on every normal day missed by less than its Monday error suggests."
        ),
        "",
        (
            "## ICON-D2 on the regions it covers (day-ahead lead `d1`, absolute error as a share "
            "of "
            "capacity)"
        ),
        "",
        (
            "ICON-D2 covers only part of the country and has no national forecast, so there is no "
            "comparison with RTE. The table compares ICON-D2 with the all-model mean on the same "
            "regions "
            "and the same daytime hours of normal winter days, at the advantaged `d1` lead; it "
            "says "
            "whether ICON-D2's finer grid helps in the regions it covers, and nothing about the "
            "nation."
        ),
        "",
        markdown_table(frame=icon, digits=4),
        "",
        "## Radiation against satellite",
        "",
        (
            "`solar_radiation_vs_satellite.py` writes `table_solar_radiation_vs_satellite.csv`: "
            "each weather "
            "model's midday forecast radiation minus the SARAH-3 satellite radiation on 6 to 8 "
            "December "
            "2026, as a z-score against the same model's December, January, and February days."
        ),
        "",
        "## Numbers from `report.md`",
        "",
        (
            "The solar numbers in the study's earlier `report.md` are on the raw consolidated "
            "eCO2mix "
            "basis, about 9% above ENTSO-E's generation, so the study page does not quote them. "
            "Every "
            "number here is against ENTSO-E's actual solar generation."
        ),
        "",
        "## Fits skipped for lack of training rows (selection months only; a test month raises)",
        "",
        markdown_table(frame=skipped),
        "",
    ]


def main() -> None:
    """Fit and score Part C."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--months", choices=("winter", "all"), default="winter")
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--include-d1-trained-d2",
        action="store_true",
        help="also fit the exploratory arms trained on d1 forecasts and applied to d2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=STUDY_DIR,
        help="where every output goes; a test run must not use the study's folder",
    )
    arguments = parser.parse_args()
    global OUTPUT_DIR  # noqa: PLW0603
    OUTPUT_DIR = arguments.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not arguments.analyse_only:
        run(
            months=arguments.months,
            quick=arguments.quick,
            device=arguments.device,
            include_d1_trained_d2=arguments.include_d1_trained_d2,
        )
    lines = analyse()
    output_path(name="report_solar.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
