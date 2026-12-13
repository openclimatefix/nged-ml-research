"""Experiment 793: the GAM (`G`) and its Kalman filter (`GK`) for Great Britain, with P0.

The GAM and the filter are experiment 778's re-implementation of [Obst, de Vilmarest, and Goude
(2020)](https://arxiv.org/abs/2009.06527): one GAM per local hour, penalised regression splines
with one GCV-chosen smoothing parameter, and the "Kalman Dynamic" filter on the frozen, normalised
effects with a greedy likelihood search over a diagonal state noise. This module imports experiment
778's splines, filter, and smoothers unchanged, and adds a configurable term set:

- `TERMS_FRANCE`: experiment 778's 9 effects (prediction P0 re-runs experiment 778's positive
  control with them and must reproduce its 1.565% and 1.544% MAPE to 0.001 points).
- `TERMS_GB`: the same plus `f7`, a smooth in `solar`, the hour's short-wave radiation (W/m²)
  times NESO's embedded solar capacity (GW) as the origin could read it.

The day types are the 7 weekdays and a bank holiday of England and Wales (8 types).

Weather. Training and filter rows read the temperature path `T*`: the population-weighted ERA5 of
Great Britain for every hour ending at least `era5_training_gap_days` before the fold's first day,
then the corrected national ENS mean of the run one UTC day before the hour (`ens_day_ahead`). A
target day's forecast path is `T*` up to the origin's measured cutoff, then the corrected ENS mean
of the run the origin read (`origins_<origin>.parquet`; the newest run committed to Dynamical's
store by the origin, else the previous run), corrected with the target day's correction. The
smoothers (`temp95`, `temp99`, `tmin99`, `tmax99`) restart from their `T*` state at the hour
before the local day before the target day starts, as in experiment 778. The short-wave radiation
follows the same paths. The `--weather era5` check (`GK-era5`) reads ERA5 for every hour, a
deliberate look-ahead that bounds the weather forecast's share of the error and is never scored as
an arm.

Lags. `load1d` is the newest INDO hour ending at or before the measured cutoff (origin minus
`measured_lag_hours`), falling back up to `lag_fallback_hours`, and only an hour whose two
half-hours were both published by the origin; `load1w` is experiment 778's same local hour 7 local
days back, else 14.

Folds. One fold per month and origin. Training rows run from `gam_training_start` to the last
local day whose end is at or before 00:00 UTC `target_cutoff_days` before the fold's first day,
lockdown days excluded. The filter's state for target day D holds the rows whose features were
known (the end of their local day) by D's measured cutoff.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_gam.py --p0 [--smoke]
.venv/bin/python ml-experiments/<this folder>/e00793_gam.py --origin 09utc --workers 6 [--smoke]
```
"""

import argparse
import pickle
import time as clock
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import numpy as np
import polars as pl
from e00778_gam import (
    BASIS_SIZES,
    GCV_GRID,
    RIDGE,
    RIDGE_FLOOR,
    SMOOTH_INPUTS,
    HourModel,
    _penalty,
    _with_week_lag,
    difference_penalty,
    hourly_factors,
    kalman_features,
    make_margin,
    margin_basis,
    measured_features,
    positive_control_fold,
    run_filter,
    smooth,
    tensor_basis,
)
from e00778_gate import month_bounds
from e00778_settings import FRANCE
from e00793_gate import check_months, gate_or_smoke
from e00793_settings import GB, GB_793, GamTermType, GbOrigin
from e00793_tables import measured_cutoff, origin_time

WeatherType = Literal["ens", "era5"]

TERMS_FRANCE: Final[tuple[GamTermType, ...]] = (
    "daytype_dls",
    "daytype_load1d",
    "load1w",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
)
TERMS_GB: Final[tuple[GamTermType, ...]] = GB_793.gam_terms
SMOOTH_TERMS: Final[dict[str, tuple[str, ...]]] = {**SMOOTH_INPUTS, "f7": ("solar",)}
SMOOTH_BASIS_SIZES: Final[dict[str, int]] = {**BASIS_SIZES, "f7": 10}
GB_DAY_TYPES: Final[int] = 8
WEEKDAYS: Final[int] = 7
HOURS_PER_DAY: Final[int] = 24
FORECAST_RANGE_MW: Final[tuple[float, float]] = (5_000.0, 80_000.0)
"""The range outside which a `g` or `gk` forecast of national demand stops the fold."""
MAX_HOURLY_G_GK_GAP_MW: Final[float] = 5_000.0
"""The mean absolute gap between `g` and `gk` at one local hour of a fold that stops the fold."""
SOLAR_FLOOR_W_M2: Final[float] = 1.0
"""Short-wave radiation below this is set to 0 before it enters `solar`."""
P0_TARGETS: Final[dict[str, float]] = {"g": 1.565, "gk": 1.544}
"""Experiment 778's positive-control MAPE, percent, that P0 must reproduce."""
P0_TOLERANCE: Final[float] = 0.001
FRANCE_TABLES: Final[str] = "00778-national-demand-france-part-1-data-benchmarks-and-gam"
FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "target",
    "load1d",
    "load1w",
    "temp",
    "temp95",
    "temp99",
    "tmin99",
    "tmax99",
    "solar",
)
PROVENANCE: Final[tuple[str, ...]] = (
    "load1d_end",
    "load1d_publish_time",
    "load1d_fallback",
    "load1w_end",
    "load1w_fallback",
    "ens_init_time",
    "ens_available_at",
    "ens_fallback",
    "correction_window_end",
    "smoother_start_end",
    "path_era5_end",
    "capacity_issue_time",
    "capacity_from_archive",
    "forecast_weather_missing",
)
"""The provenance columns of a test row, checked by `e00793_lookahead.check_gam_frame`."""


# ---------------------------------------------------------------------------------------------
# The GAM of one hour, with a term set
# ---------------------------------------------------------------------------------------------


@dataclass
class TermModel(HourModel):
    """Experiment 778's hourly GAM with the term set it was fitted with."""

    terms: tuple[str, ...] = ()


def _blocks(*, model: TermModel, rows: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return the design blocks of the model's terms, in term order, smooths centred.

    Args:
        model: The model, whose margins are set.
        rows: Feature rows.

    Returns:
        Block name mapped to its columns.
    """
    day_type = rows["day_type"].to_numpy()
    dls = rows["summer_time"].to_numpy().astype(int)
    n_types = model.day_types
    blocks: dict[str, np.ndarray] = {}
    for name in model.terms:
        if name == "daytype_dls":
            level = np.zeros((rows.height, 2 * n_types))
            level[np.arange(rows.height), day_type * 2 + dls] = 1.0
            blocks[name] = level
        elif name == "daytype_load1d":
            lag = np.zeros((rows.height, n_types))
            lag[np.arange(rows.height), day_type] = rows["load1d"].to_numpy()
            blocks[name] = lag
        elif name == "load1w":
            blocks[name] = rows["load1w"].to_numpy()[:, None].astype(float)
        else:
            margins = model.margins[name]
            bases = [
                margin_basis(margin=margin, values=rows[column].to_numpy())
                for margin, column in zip(margins, SMOOTH_TERMS[name], strict=True)
            ]
            basis = bases[0] if len(bases) == 1 else tensor_basis(first=bases[0], second=bases[1])
            if name not in model.centres:
                model.centres[name] = basis.mean(axis=0)
            blocks[name] = basis - model.centres[name]
    return blocks


def fit_hour(*, hour: int, rows: pl.DataFrame, day_types: int, terms: tuple[str, ...]) -> TermModel:
    """Fit one hour's GAM with a term set, exactly as experiment 778's `fit_hour` does.

    Args:
        hour: The local hour.
        rows: The training rows of that hour, with `target`.
        day_types: The number of day types.
        terms: The effects, in the order of `TERMS_GB` or `TERMS_FRANCE`.

    Returns:
        The fitted model, with each effect's training mean and standard deviation.

    Raises:
        RuntimeError: If the GCV grid is empty.
    """
    smooths = [name for name in terms if name in SMOOTH_TERMS]
    margins = {
        name: tuple(
            make_margin(
                values=rows[column].to_numpy(),
                size=SMOOTH_BASIS_SIZES[name],
                cyclic=column == "toy",
            )
            for column in SMOOTH_TERMS[name]
        )
        for name in smooths
    }
    model = TermModel(hour=hour, day_types=day_types, margins=margins, terms=terms)
    blocks = _blocks(model=model, rows=rows)
    start = 0
    for name, block in blocks.items():
        model.blocks[name] = slice(start, start + block.shape[1])
        start += block.shape[1]
    design = np.hstack(list(blocks.values()))
    target = rows["target"].to_numpy().astype(float)
    gram = design.T @ design
    rhs = design.T @ target
    penalty = np.zeros_like(gram)
    for name in smooths:
        part = model.blocks[name]
        raw = (
            difference_penalty(margin=model.margins[name][0])
            if len(model.margins[name]) == 1
            else _penalty(model=model, name=name)
        )
        scale = np.linalg.norm(gram[part, part]) / np.linalg.norm(raw)
        penalty[part, part] = raw * scale
    diagonal = np.diag(gram)
    ridge = np.diag(RIDGE * np.where(diagonal > 0, diagonal, diagonal.mean() * RIDGE_FLOOR))
    best: tuple[float, float, np.ndarray] | None = None
    n = rows.height
    for smoothing in GCV_GRID:
        system = gram + smoothing * penalty + ridge
        coefficients = np.linalg.solve(system, rhs)
        residual = target - design @ coefficients
        trace = float(np.trace(np.linalg.solve(system, gram)))
        gcv = n * float(residual @ residual) / (n - trace) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, float(smoothing), coefficients)
    if best is None:
        msg = "the GCV grid is empty"
        raise RuntimeError(msg)
    model.smoothing, model.coefficients = best[1], best[2]
    effects = effect_matrix(model=model, rows=rows, blocks=blocks)
    model.effect_mean = effects.mean(axis=0)
    std = effects.std(axis=0)
    model.effect_std = np.where(std > 0, std, 1.0)
    return model


def effect_matrix(
    *, model: TermModel, rows: pl.DataFrame, blocks: dict[str, np.ndarray] | None = None
) -> np.ndarray:
    """Return each row's contribution of every effect in the model's terms.

    Args:
        model: The fitted model.
        rows: Feature rows.
        blocks: The rows' design blocks, if already built.

    Returns:
        Shape (rows, terms); the row sum is the GAM's prediction.
    """
    blocks = blocks if blocks is not None else _blocks(model=model, rows=rows)
    return np.column_stack(
        [blocks[name] @ model.coefficients[model.blocks[name]] for name in model.terms]
    )


@dataclass(frozen=True)
class FitResult:
    """One fold's forecasts and fitted hours."""

    rows: pl.DataFrame
    hours: dict[int, dict[str, object]]
    evaluations: int


def fit_and_filter(
    *,
    training: pl.DataFrame,
    updates: pl.DataFrame,
    tests: pl.DataFrame,
    day_types: int,
    terms: tuple[str, ...],
) -> FitResult:
    """Fit the 24 hourly GAMs and filters, and forecast the test rows with `g` and `gk`.

    Args:
        training: Training rows with the features, `target`, `local_hour`, and `features_end`.
        updates: Rows after training that the filter may read, same columns.
        tests: Test rows with the features and `known_by` (the filter state used holds the rows
            whose `features_end` is at or before it).
        day_types: The number of day types.
        terms: The term set.

    Returns:
        The test rows with `g`, `gk`, `states_used`, `filter_row_end`, `filter_features_end`, and
        `train_features_end`, plus the fitted hours.

    Raises:
        RuntimeError: If the filter's rows are out of time order.
    """
    outputs = []
    hours: dict[int, dict[str, object]] = {}
    evaluations = 0
    for hour in range(HOURS_PER_DAY):
        train_rows = training.filter(pl.col("local_hour") == hour)
        model = fit_hour(hour=hour, rows=train_rows, day_types=day_types, terms=terms)
        sequence = pl.concat(
            [train_rows, updates.filter(pl.col("local_hour") == hour).select(train_rows.columns)]
        )
        features = kalman_features(model=model, effects=effect_matrix(model=model, rows=sequence))
        run = run_filter(
            search_features=features[: train_rows.height],
            search_target=train_rows["target"].to_numpy().astype(float),
            features=features,
            target=sequence["target"].to_numpy().astype(float),
        )
        evaluations += run.evaluations
        test_rows = tests.filter(pl.col("local_hour") == hour)
        if test_rows.is_empty():
            continue
        effects = effect_matrix(model=model, rows=test_rows)
        test_features = kalman_features(model=model, effects=effects)
        features_ends = sequence["features_end"].to_numpy()
        if np.any(np.diff(features_ends) < np.timedelta64(0, "us")):
            msg = f"hour {hour}: the filter's rows are not in time order"
            raise RuntimeError(msg)
        known = np.searchsorted(features_ends, test_rows["known_by"].to_numpy(), side="right")
        states = run.states[known]
        newest = np.maximum(known - 1, 0)
        empty = pl.Series(known == 0)
        row_ends = (sequence["time"] + timedelta(hours=1)).to_numpy()
        hours[hour] = {
            "model": model,
            "noise": run.noise,
            "initial": run.initial,
            "variance": run.variance,
            "test_states": states,
        }
        outputs.append(
            test_rows.with_columns(
                g=pl.Series(effects.sum(axis=1)),
                gk=pl.Series(np.einsum("nd,nd->n", states, test_features)),
                states_used=pl.Series(known),
                filter_row_end=pl.when(empty)
                .then(None)
                .otherwise(pl.Series(row_ends[newest]).cast(pl.Datetime("us"))),
                filter_features_end=pl.when(empty)
                .then(None)
                .otherwise(pl.Series(features_ends[newest]).cast(pl.Datetime("us"))),
                train_features_end=pl.lit(
                    train_rows["features_end"].max(), dtype=pl.Datetime("us")
                ),
            )
        )
    return FitResult(rows=pl.concat(outputs).sort("time"), hours=hours, evaluations=evaluations)


# ---------------------------------------------------------------------------------------------
# P0: experiment 778's positive control through this module's code
# ---------------------------------------------------------------------------------------------


def mape(*, frame: pl.DataFrame, column: str) -> float:
    """Return the mean absolute percentage error of a column against `target`."""
    return float(
        frame.select(
            ((pl.col(column) - pl.col("target")).abs() / pl.col("target")).mean() * 100
        ).item()
    )


def run_p0(*, france_tables: Path) -> dict[str, float]:
    """Re-run experiment 778's pre-registered positive control with `TERMS_FRANCE`.

    Args:
        france_tables: Experiment 778's `tables/` folder.

    Returns:
        The MAPE of `g` and `gk`, percent.

    Raises:
        AssertionError: If either misses experiment 778's value by more than `P0_TOLERANCE`.
    """
    fold = positive_control_fold(settings=FRANCE, day_types="weekday_only")
    measured = measured_features(
        settings=FRANCE,
        tables=france_tables,
        target_column=fold.target_column,
        lag_mode=fold.lag_mode,
        origin=None,
        day_types=fold.day_types,
    ).with_columns(solar=pl.lit(0.0))
    usable = pl.all_horizontal(pl.col(column).is_not_null() for column in FEATURE_COLUMNS)
    training = measured.filter(
        pl.col("local_date").is_between(fold.train_start, fold.train_end)
        & ~pl.col("lockdown")
        & usable
    )
    updates = measured.filter(
        (pl.col("local_date") > fold.train_end)
        & (pl.col("local_date") <= max(fold.test_days))
        & usable
    )
    tests = measured.filter(pl.col("local_date").is_in(fold.test_days) & usable).with_columns(
        known_by=pl.col("local_date")
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone(FRANCE.time_zone, ambiguous="earliest")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )
    result = fit_and_filter(
        training=training, updates=updates, tests=tests, day_types=WEEKDAYS, terms=TERMS_FRANCE
    )
    values = {arm: mape(frame=result.rows, column=arm) for arm in P0_TARGETS}
    for arm, value in values.items():
        print(
            f"P0 {arm}: MAPE {value:.4f}% over {result.rows.height} hours; experiment 778 "
            f"{P0_TARGETS[arm]:.3f}%; difference {value - P0_TARGETS[arm]:+.4f} points.",
            flush=True,
        )
    misses = {arm: abs(round(v, 3) - P0_TARGETS[arm]) for arm, v in values.items()}
    if any(miss > P0_TOLERANCE + 1e-12 for miss in misses.values()):
        msg = f"P0 fails: {values} against {P0_TARGETS}"
        raise AssertionError(msg)
    return values


# ---------------------------------------------------------------------------------------------
# Great Britain's features
# ---------------------------------------------------------------------------------------------


def _day_end() -> pl.Expr:
    """Return the naive UTC end of each row's local day."""
    return (
        (pl.col("local_date") + pl.duration(days=1))
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone(GB.time_zone, ambiguous="earliest")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )


def cutoff_lags(*, origin: GbOrigin, national: pl.DataFrame) -> pl.DataFrame:
    """Return, per local date, the newest INDO hour ending by the cutoff and published in time.

    Args:
        origin: The origin.
        national: Rows with `time`, `local_date`, `target`, and `target_publish_time`.

    Returns:
        Columns `local_date`, `load1d`, `load1d_end`, `load1d_publish_time`, `load1d_fallback`.
    """
    days = national["local_date"].unique().sort().to_list()
    per_day = pl.DataFrame(
        {
            "local_date": days,
            "measured_cutoff": [
                measured_cutoff(settings=GB_793, target_day=day, origin=origin) for day in days
            ],
            "origin_time": [origin_time(target_day=day, origin=origin) for day in days],
        },
        schema={
            "local_date": pl.Date,
            "measured_cutoff": pl.Datetime("us"),
            "origin_time": pl.Datetime("us"),
        },
    )
    candidates = per_day.join(
        pl.DataFrame({"hours_back": range(1, GB_793.lag_fallback_hours + 1)}), how="cross"
    ).with_columns(time=pl.col("measured_cutoff") - pl.duration(hours=pl.col("hours_back")))
    return (
        candidates.join(
            national.select("time", "target", "target_publish_time"), on="time", how="inner"
        )
        .filter(
            pl.col("target").is_not_null()
            & (pl.col("target_publish_time") <= pl.col("origin_time"))
        )
        .sort("local_date", "hours_back")
        .group_by("local_date", maintain_order=True)
        .first()
        .select(
            "local_date",
            load1d="target",
            load1d_end=pl.col("time") + pl.duration(hours=1),
            load1d_publish_time="target_publish_time",
            load1d_fallback=pl.col("hours_back") > 1,
        )
    )


def era5_limit(*, first_day: date) -> datetime:
    """Return the newest end an ERA5 hour in a fold's training rows may have."""
    return datetime.combine(first_day, datetime.min.time()) - timedelta(
        days=GB_793.era5_training_gap_days
    )


def target_cutoff(*, first_day: date) -> datetime:
    """Return 00:00 UTC `target_cutoff_days` before a fold's first day."""
    return datetime.combine(first_day, datetime.min.time()) - timedelta(
        days=GB_793.target_cutoff_days
    )


def gb_features(
    *, tables: Path, origin: GbOrigin, first_day: date, weather: WeatherType
) -> pl.DataFrame:
    """Return the GAM's features on the `T*` path for every national hour of one fold.

    Args:
        tables: The tables folder.
        origin: The origin (the day lag's cutoff and the capacity's decision time).
        first_day: The fold's first day, which sets where ERA5 stops.
        weather: `ens` for the arm; `era5` for the `GK-era5` check (ERA5 everywhere).

    Returns:
        One row per hour with the feature columns, `day_type`, the lags' provenance,
        `weather_end` (the end of the newest ERA5 hour in the row's temperature path, null where
        the row read ENS), `features_end`, `lockdown`, `local_date`, and `local_hour`.
    """
    national = pl.read_parquet(tables / "national_hourly.parquet").sort("time")
    calendar = pl.read_parquet(tables / "calendar_daily.parquet")
    origins = pl.read_parquet(tables / f"origins_{origin.name}.parquet")
    era5 = pl.read_parquet(tables / "era5_national.parquet")
    day_ahead = pl.read_parquet(tables / "ens_day_ahead.parquet")
    frame = (
        national.join(calendar.select("local_date", "public_holiday"), on="local_date", how="left")
        .join(era5, on="time", how="left")
        .join(day_ahead, on="time", how="left")
        .join(
            origins.select(
                "local_date", "solar_capacity_mw", "capacity_issue_time", "capacity_from_archive"
            ),
            on="local_date",
            how="left",
        )
    )
    limit = era5_limit(first_day=first_day)
    from_era5 = (pl.col("time") + pl.duration(hours=1) <= limit) | pl.lit(weather == "era5")
    frame = frame.with_columns(
        day_type=pl.when(pl.col("public_holiday"))
        .then(WEEKDAYS)
        .otherwise(pl.col("local_date").dt.weekday().cast(pl.Int64) - 1),
        temp=pl.when(from_era5).then(pl.col("t2m_c")).otherwise(pl.col("t2m_c_day_ahead")),
        ssrd=pl.when(from_era5).then(pl.col("ssrd_w_m2")).otherwise(pl.col("ssrd_day_ahead")),
        weather_end=pl.when(from_era5).then(pl.col("time") + pl.duration(hours=1)),
    ).with_columns(
        weather_missing=pl.col("temp").is_null() | pl.col("ssrd").is_null(),
        temp=pl.col("temp").forward_fill(),
        ssrd=pl.col("ssrd").forward_fill(),
    )
    frame = _with_week_lag(settings=GB, frame=frame)
    frame = frame.join(cutoff_lags(origin=origin, national=frame), on="local_date", how="left")
    frame = frame.sort("time")
    temperature = frame["temp"].to_numpy().astype(float)
    if np.isnan(temperature).any():
        first_valid = int(np.argmax(~np.isnan(temperature)))
        temperature[:first_valid] = temperature[first_valid]
    fast, slow = hourly_factors()
    frame = frame.with_columns(
        temp=pl.Series(temperature),
        temp95=pl.Series(smooth(values=temperature, factor=fast)),
        temp99=pl.Series(smooth(values=temperature, factor=slow)),
    ).with_columns(
        day_min=pl.col("temp").min().over("local_date"),
        day_max=pl.col("temp").max().over("local_date"),
    )
    frame = frame.with_columns(
        tmin99=pl.Series(smooth(values=frame["day_min"].to_numpy(), factor=slow)),
        tmax99=pl.Series(smooth(values=frame["day_max"].to_numpy(), factor=slow)),
    )
    start = datetime.combine(GB_793.gam_training_start, datetime.min.time())
    days = pl.when(pl.col("local_date").dt.is_leap_year()).then(366.0).otherwise(365.0)
    return frame.with_columns(
        t=(pl.col("time") - pl.lit(start)).dt.total_seconds().cast(pl.Float64) / 86400.0,
        toy=(
            pl.col("local_date").dt.ordinal_day().cast(pl.Float64)
            - 1.0
            + pl.col("local_hour") / 24.0
        )
        / days,
        solar=pl.col("ssrd") * pl.col("solar_capacity_mw") / GB_793.solar_capacity_scale_mw,
        features_end=_day_end(),
    )


def _run_values(
    *, ens: pl.DataFrame, correction: pl.DataFrame, run: datetime | None, day: date
) -> dict[datetime, tuple[float, float, datetime | None]]:
    """Return the corrected national ENS temperature and short-wave of one run, by hour.

    Args:
        ens: The national hourly ENS (`init_time`, `valid_time`, the two `_mean` columns).
        correction: The correction table.
        run: The run, or None.
        day: The target local date, whose correction applies.

    Returns:
        Hour mapped to (temperature, short-wave, correction window end).
    """
    if run is None:
        return {}
    rows = (
        ens.filter(pl.col("init_time") == run)
        .with_columns(utc_hour=pl.col("valid_time").dt.hour().cast(pl.Int8))
        .join(correction.filter(pl.col("local_date") == day), on="utc_hour", how="left")
        .select(
            "valid_time",
            pl.col("temperature_2m_mean") - pl.col("correction_temperature_2m"),
            (
                pl.col("downward_short_wave_radiation_flux_surface_mean")
                - pl.col("correction_downward_short_wave_radiation_flux_surface")
            ).clip(lower_bound=0.0),
            "correction_window_end",
        )
    )
    return {row[0]: (row[1], row[2], row[3]) for row in rows.iter_rows()}


def forecast_rows(
    *,
    tables: Path,
    origin: GbOrigin,
    measured: pl.DataFrame,
    days: list[date],
    weather: WeatherType,
) -> pl.DataFrame:
    """Return the forecast features of every hour of the target days.

    Args:
        tables: The tables folder.
        origin: The origin.
        measured: The output of `gb_features` for this fold.
        days: The target local dates.
        weather: `ens` or `era5` (the check: the measured path is kept for every hour).

    Returns:
        The target days' rows with the weather features replaced from the cutoff onwards and the
        provenance columns of `PROVENANCE`, plus `known_by` (the measured cutoff).
    """
    from e00793_tables import national_ens

    origins = pl.read_parquet(tables / f"origins_{origin.name}.parquet")
    decisions = {row["local_date"]: row for row in origins.iter_rows(named=True)}
    correction = pl.read_parquet(tables / "ens_correction.parquet")
    ens = national_ens(folder=tables / "ens_hourly") if weather == "ens" else pl.DataFrame()
    times = measured["time"].to_numpy()
    local_dates = measured["local_date"].to_numpy()
    columns = {
        name: measured[name].to_numpy().astype(float)
        for name in ("temp", "temp95", "temp99", "tmin99", "tmax99", "ssrd")
    }
    capacity = measured["solar_capacity_mw"].to_numpy().astype(float)
    features_ends = measured["features_end"].to_numpy()
    weather_ends = measured["weather_end"].to_numpy()
    fast, slow = hourly_factors()
    pieces = []
    for day in days:
        decision = decisions[day]
        cutoff = measured_cutoff(settings=GB_793, target_day=day, origin=origin)
        day_rows = np.flatnonzero(local_dates == np.datetime64(day))
        before = np.flatnonzero(local_dates == np.datetime64(day - timedelta(days=1)))
        if day_rows.size == 0 or before.size == 0:
            msg = f"{origin.name}: no measured rows for target day {day} or the day before"
            raise RuntimeError(msg)
        start, end = int(before[0]), int(day_rows[-1]) + 1
        hours = times[start:end]
        future = hours >= np.datetime64(cutoff)
        path = columns["temp"][start:end].copy()
        short_wave = columns["ssrd"][start:end].copy()
        missing = 0
        correction_end = None
        if weather == "ens":
            values = _run_values(
                ens=ens, correction=correction, run=decision["ens_init_time"], day=day
            )
            hits = [values.get(hour) for hour in hours[future].astype("datetime64[us]").tolist()]
            path[future] = [np.nan if hit is None else hit[0] for hit in hits]
            short_wave[future] = [np.nan if hit is None else hit[1] for hit in hits]
            missing = int(sum(hit is None or hit[0] is None for hit in hits))
            ends = [hit[2] for hit in hits if hit is not None and hit[2] is not None]
            correction_end = max(ends) if ends else None
        past_weather = weather_ends[start:end][~future]
        past_weather = past_weather[~np.isnat(past_weather)]
        dates = local_dates[start:end]
        day_min, day_max = np.empty_like(path), np.empty_like(path)
        for local in np.unique(dates):
            mask = dates == local
            day_min[mask] = np.nanmin(path[mask])
            day_max[mask] = np.nanmax(path[mask])
        previous = start - 1
        offset = int(day_rows[0]) - start
        new = {
            "temp": path,
            "temp95": smooth(values=path, factor=fast, start=float(columns["temp95"][previous])),
            "temp99": smooth(values=path, factor=slow, start=float(columns["temp99"][previous])),
            "tmin99": smooth(values=day_min, factor=slow, start=float(columns["tmin99"][previous])),
            "tmax99": smooth(values=day_max, factor=slow, start=float(columns["tmax99"][previous])),
            "solar": short_wave * capacity[start:end] / GB_793.solar_capacity_scale_mw,
        }
        pieces.append(
            measured[int(day_rows[0]) : end].with_columns(
                **{name: pl.Series(values[offset:]) for name, values in new.items()},
                ens_init_time=pl.lit(decision["ens_init_time"], dtype=pl.Datetime("us")),
                ens_available_at=pl.lit(decision["ens_available_at"], dtype=pl.Datetime("us")),
                ens_fallback=pl.lit(decision["ens_fallback"], dtype=pl.Boolean),
                correction_window_end=pl.lit(correction_end, dtype=pl.Datetime("us")),
                smoother_start_end=pl.lit(
                    features_ends[previous].astype("datetime64[us]").item(),
                    dtype=pl.Datetime("us"),
                ),
                path_era5_end=pl.lit(
                    past_weather.max().astype("datetime64[us]").item()
                    if past_weather.size
                    else None,
                    dtype=pl.Datetime("us"),
                ),
                forecast_weather_missing=pl.lit(missing),
                known_by=pl.lit(cutoff, dtype=pl.Datetime("us")),
            )
        )
    return pl.concat(pieces)


def check_weather_fill(*, fold: GbFold, training: pl.DataFrame, updates: pl.DataFrame) -> int:
    """Count a fold's measured rows whose temperature or short-wave radiation was forward-filled.

    `gb_features` forward-fills a missing temperature or short-wave value from the hour before
    and flags the row `weather_missing`. The test rows' forecast weather is never filled: a test
    hour with no ENS value keeps a NaN feature, and `run_fold` refuses the fold.

    Args:
        fold: The fold.
        training: The training rows.
        updates: The filter's update rows.

    Returns:
        The number of forward-filled rows in the training and update rows.

    Raises:
        RuntimeError: If the filled share exceeds `max_weather_fill_share`.
    """
    filled = int(training["weather_missing"].sum()) + int(updates["weather_missing"].sum())
    rows = training.height + updates.height
    if rows and filled / rows > GB_793.max_weather_fill_share:
        msg = (
            f"{fold.name}: {filled} of {rows} training and update rows had their weather "
            f"forward-filled, above the limit of {GB_793.max_weather_fill_share:.1%}"
        )
        raise RuntimeError(msg)
    return filled


@dataclass(frozen=True)
class GbFold:
    """One fold: the origin, the month, and the weather the forecast reads."""

    origin: GbOrigin
    month: str
    weather: WeatherType

    @property
    def name(self) -> str:
        """The fold's file stem."""
        suffix = "" if self.weather == "ens" else "_era5_check"
        return f"{self.origin.name}_{self.month}{suffix}"


def floor_solar(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Set `solar` to 0 where the hour's short-wave radiation is below `SOLAR_FLOOR_W_M2`.

    ENS's interpolated short-wave radiation is slightly above 0 at some night hours where ERA5 is
    exactly 0, and ERA5's own twilight values leave a night hour's `f7` spline fitted over a range
    of a few hundredths, where the spline is barely identified. The floor makes every night hour's
    training `solar` exactly 0, so `clamp_solar` holds the forecast there at the training value.

    Args:
        rows: Rows with `solar` and `solar_capacity_mw`.

    Returns:
        `rows` with `solar` floored and a boolean `solar_floored` marking the rows it changed.
    """
    short_wave = pl.col("solar") * GB_793.solar_capacity_scale_mw / pl.col("solar_capacity_mw")
    floored = (pl.col("solar") > 0) & (short_wave < SOLAR_FLOOR_W_M2)
    return rows.with_columns(
        solar_floored=floored, solar=pl.when(floored).then(0.0).otherwise(pl.col("solar"))
    )


def flag_counts(*, rows: pl.DataFrame, flag: str) -> dict[int, int]:
    """Count the rows a boolean flag marks, per local hour.

    Args:
        rows: Rows with `local_hour` and the flag.
        flag: The boolean column.

    Returns:
        The count per local hour, for the hours with at least one.
    """
    counts = rows.filter(pl.col(flag)).group_by("local_hour").len().sort("local_hour")
    return dict(zip(counts["local_hour"].to_list(), counts["len"].to_list(), strict=True))


def clamp_solar(*, training: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """Clamp `solar` to the range the training rows of the same local hour span.

    A local hour whose training `solar` is all zero (the night hours) leaves `f7`'s spline with an
    unpenalised linear direction the data cannot fix, so a forecast `solar` of 0.01 there sends
    the GAM's forecast to about 1e13 MW. Clamping holds every row inside the fitted range.

    Args:
        training: The fold's training rows, with `local_hour` and `solar`.
        rows: Rows to clamp, with the same two columns.

    Returns:
        `rows` with `solar` clamped, `solar_unclamped` holding the input, a boolean
        `solar_clamped` marking the rows the clamp changed, and a boolean `solar_constant_hour`
        marking the rows whose hour's training `solar` is constant (the only hours where the clamp
        changes the forecast, since `margin_basis` already clips a varying input to the same range).
    """
    bounds = training.group_by("local_hour").agg(
        solar_low=pl.col("solar").min(), solar_high=pl.col("solar").max()
    )
    clamped = pl.col("solar").clip(
        lower_bound=pl.col("solar_low"), upper_bound=pl.col("solar_high")
    )
    return (
        rows.join(bounds, on="local_hour", how="left", maintain_order="left")
        .with_columns(
            solar_unclamped=pl.col("solar"),
            solar_clamped=clamped != pl.col("solar"),
            solar_constant_hour=pl.col("solar_low") == pl.col("solar_high"),
            solar=clamped,
        )
        .drop("solar_low", "solar_high")
    )


def clamp_counts(*, rows: pl.DataFrame, constant_only: bool = False) -> dict[int, int]:
    """Count the clamped rows per local hour.

    Args:
        rows: Rows from `clamp_solar`.
        constant_only: Count only the rows of hours whose training `solar` is constant.

    Returns:
        The clamped-row count per local hour, for the hours with at least one.
    """
    keep = pl.col("solar_clamped") & (pl.col("solar_constant_hour") | (not constant_only))
    counts = rows.filter(keep).group_by("local_hour").len().sort("local_hour")
    return dict(zip(counts["local_hour"].to_list(), counts["len"].to_list(), strict=True))


def check_forecast_range(*, frame: pl.DataFrame, name: str) -> None:
    """Refuse a fold whose `g` or `gk` leaves `FORECAST_RANGE_MW` or is not finite.

    Args:
        frame: The fold's forecast rows.
        name: The fold's name, for the message.

    Raises:
        RuntimeError: If a forecast is outside the range or not finite.
    """
    low, high = FORECAST_RANGE_MW
    for arm in ("g", "gk"):
        bad = frame.filter(~pl.col(arm).is_between(low, high) | ~pl.col(arm).is_finite())
        if bad.height:
            examples = bad.select("time", "local_hour", arm).head(5).rows()
            msg = (
                f"{name}: {bad.height} {arm} forecasts outside {low:.0f} to {high:.0f} MW: "
                f"{examples}"
            )
            raise RuntimeError(msg)


def check_hourly_gap(*, frame: pl.DataFrame, name: str) -> None:
    """Refuse a fold where `g` and `gk` differ by more than `MAX_HOURLY_G_GK_GAP_MW` at an hour.

    The mean absolute gap is taken over the fold's test rows of each local hour. The check catches
    a GAM effect that misbehaves at one hour while the filter's re-weighting hides it in `gk`.

    Args:
        frame: The fold's forecast rows.
        name: The fold's name, for the message.

    Raises:
        RuntimeError: If any local hour's mean absolute gap exceeds the limit.
    """
    gaps = (
        frame.group_by("local_hour")
        .agg(gap=(pl.col("g") - pl.col("gk")).abs().mean())
        .filter(pl.col("gap") > MAX_HOURLY_G_GK_GAP_MW)
        .sort("local_hour")
    )
    if gaps.height:
        msg = f"{name}: mean |g - gk| above {MAX_HOURLY_G_GK_GAP_MW:.0f} MW at {gaps.rows()}"
        raise RuntimeError(msg)


def run_fold(*, tables: Path, fold: GbFold, out_dir: Path) -> pl.DataFrame:
    """Fit and forecast one fold, check the look-ahead rules, and save the fits.

    Args:
        tables: The tables folder.
        fold: The fold.
        out_dir: The fits folder.

    Returns:
        One row per test hour with a target: the provenance, `g`, `gk`, and the filter columns.

    Raises:
        RuntimeError: If a test hour has no forecast weather.
    """
    from e00793_lookahead import check_gam_frame

    done = out_dir / f"{fold.name}.parquet"
    if done.exists():
        print(f"Fold {fold.name}: forecasts already in {done.name}, skipped.", flush=True)
        return pl.read_parquet(done)

    started = clock.monotonic()
    first, last = month_bounds(month=fold.month)
    days = [first + timedelta(days=k) for k in range((last - first).days + 1)]
    measured = gb_features(tables=tables, origin=fold.origin, first_day=first, weather=fold.weather)
    usable = pl.all_horizontal(
        pl.col(column).is_not_null() & pl.col(column).is_not_nan() for column in FEATURE_COLUMNS
    )
    cutoff = target_cutoff(first_day=first)
    training = measured.filter(
        (pl.col("local_date") >= GB_793.gam_training_start)
        & (pl.col("features_end") <= cutoff)
        & ~pl.col("lockdown")
        & usable
    )
    last_training_day = training["local_date"].max()
    updates = measured.filter(
        (pl.col("local_date") > last_training_day) & (pl.col("local_date") <= last) & usable
    )
    tests = forecast_rows(
        tables=tables, origin=fold.origin, measured=measured, days=days, weather=fold.weather
    ).filter(pl.col("target").is_not_null())
    filled = check_weather_fill(fold=fold, training=training, updates=updates)
    bad = tests.filter(~usable)
    if bad.height:
        days = bad["local_date"].unique().sort().to_list()[:5]
        msg = f"{fold.name}: {bad.height} test hours lack a feature, on {days}"
        raise RuntimeError(msg)
    training = floor_solar(rows=training)
    updates = clamp_solar(training=training, rows=floor_solar(rows=updates))
    tests = clamp_solar(training=training, rows=floor_solar(rows=tests))
    floored = {
        part: flag_counts(rows=rows, flag="solar_floored")
        for part, rows in (("training", training), ("updates", updates), ("tests", tests))
    }
    clamped = {
        "updates": clamp_counts(rows=updates),
        "tests": clamp_counts(rows=tests),
        "updates_constant_hour": clamp_counts(rows=updates, constant_only=True),
        "tests_constant_hour": clamp_counts(rows=tests, constant_only=True),
    }
    result = fit_and_filter(
        training=training.drop("solar_floored"),
        updates=updates.drop(
            "solar_floored", "solar_unclamped", "solar_clamped", "solar_constant_hour"
        ),
        tests=tests,
        day_types=GB_DAY_TYPES,
        terms=TERMS_GB,
    )
    with (out_dir / f"{fold.name}.pkl").open("wb") as handle:
        pickle.dump(
            {
                "fold": fold,
                "hours": result.hours,
                "solar_clamped": clamped,
                "solar_floored": floored,
            },
            handle,
        )
    frame = result.rows.select(
        "time",
        "local_date",
        "local_hour",
        "target",
        "temp",
        "solar",
        "solar_floored",
        "solar_unclamped",
        "solar_clamped",
        "solar_constant_hour",
        *PROVENANCE,
        "known_by",
        "g",
        "gk",
        "states_used",
        "filter_row_end",
        "filter_features_end",
        "train_features_end",
    ).with_columns(
        fold=pl.lit(fold.name),
        origin=pl.lit(fold.origin.name),
        weather=pl.lit(fold.weather),
        train_era5_end=pl.lit(training["weather_end"].max(), dtype=pl.Datetime("us")),
        train_target_end=pl.lit(
            training.select(pl.col("time").max() + pl.duration(hours=1)).item(),
            dtype=pl.Datetime("us"),
        ),
        fold_first_day=pl.lit(first),
    )
    check_forecast_range(frame=frame, name=fold.name)
    check_hourly_gap(frame=frame, name=fold.name)
    if fold.weather == "ens":
        check_gam_frame(frame=frame, tables=tables)
    print(
        f"Fold {fold.name}: {training.height} training rows, {updates.height} update rows, "
        f"{frame.height} test rows, {result.evaluations} likelihood evaluations, "
        f"{clock.monotonic() - started:.0f} s; forward-filled weather {filled} rows; "
        f"ENS fall-backs "
        f"{int(frame['ens_fallback'].sum())} test rows; day-lag fall-backs "
        f"{int(frame['load1d_fallback'].sum())}; week-lag fall-backs "
        f"{int(frame['load1w_fallback'].sum())}; solar clamped to the training range per local "
        f"hour: updates {clamped['updates']}, tests {clamped['tests']}; of which at hours with "
        f"constant training solar: updates {clamped['updates_constant_hour']}, tests "
        f"{clamped['tests_constant_hour']}; solar floored below {SOLAR_FLOOR_W_M2} W/m² per local "
        f"hour: training {floored['training']}, updates {floored['updates']}, tests "
        f"{floored['tests']}.",
        flush=True,
    )
    partial = done.with_suffix(".parquet.partial")
    frame.write_parquet(partial)
    partial.rename(done)
    return frame


def _job(job: tuple[Path, GbFold, Path]) -> pl.DataFrame:
    """Unpack one fold for the process pool."""
    tables, fold, out_dir = job
    return run_fold(tables=tables, fold=fold, out_dir=out_dir)


def main() -> None:
    """Run P0, or the folds of one origin."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--p0", action="store_true")
    parser.add_argument("--origin", default=GB_793.headline.name)
    parser.add_argument("--weather", choices=["ens", "era5"], default="ens")
    parser.add_argument("--month", action="append", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, marker="code_review")
    if args.p0:
        from studies.sources import ML_EXPERIMENTS_DATA_DIR

        run_p0(france_tables=ML_EXPERIMENTS_DATA_DIR / FRANCE_TABLES / "tables")
        return
    months = args.month or list(GB.dev_months)
    check_months(months=months, sealed=args.sealed, smoke=args.smoke)
    origin = GB_793.origin(name=args.origin)
    months = origin.fold_months(months=months)
    if args.weather == "era5":
        months = [month for month in months if month in GB_793.era5_check_months]
    if not months:
        msg = f"no fold of origin {origin.name} with weather {args.weather} in the months given"
        raise SystemExit(msg)
    out_dir = root / "fits"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = root / "tables"
    jobs = [(tables, GbFold(origin=origin, month=m, weather=args.weather), out_dir) for m in months]
    if args.workers <= 1:
        results = [_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            results = list(pool.map(_job, jobs))
    suffix = "" if args.weather == "ens" else "_era5_check"
    if args.month:
        # A run over some months writes its own file, so the full file the scorer reads stays whole.
        suffix += "_months_" + "_".join(months)
    pl.concat(results).write_parquet(out_dir / f"gam_{origin.name}{suffix}.parquet")


if __name__ == "__main__":
    main()
