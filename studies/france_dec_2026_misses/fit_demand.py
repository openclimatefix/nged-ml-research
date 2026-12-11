"""Fit and score the demand forecasts of the France December 2026 study (Parts A and B of the plan).

Run after `build_demand_inputs.py`, with the study's folder on `PYTHONPATH`:
`PYTHONPATH=studies/france_dec_2026_misses uv run --no-sync python
studies/france_dec_2026_misses/fit_demand.py --part all`. Options: `--part a|b|all`,
`--analyse-only` (rebuild the tables and the report from the saved predictions, with no refit),
`--quick` (one seed, the primary setting only, for a trial run), and `--device cuda|cpu`.

Part A asks how much of Monday 7 December's demand miss temperature and sunshine explain. One
national XGBoost model is trained on measured weather, and each arm feeds it the weather columns
of one weather model's day-ahead forecast. Folds are leave-one-month-out with a 7-day purge on
both sides, and a final fit on every hour before 1 December 2026.

Part B asks whether a day-ahead demand forecast built from public data would have missed Monday as
badly as RTE's. Each arm is an XGBoost model trained on one weather input's day-ahead forecast, and
every month is scored by a model trained on the data that existed before it (an expanding window).

Writes, under the study's data folder: `predictions_demand_a.parquet`,
`sensitivity_demand_a.parquet`, `predictions_demand_b.parquet`,
`predictions_demand_b_quantiles.parquet`, the `table_demand_*.csv` tables, and `report_demand.md`.
"""

import argparse
import functools
import operator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import polars as pl
import polars.selectors as cs
from build_demand_inputs import check_no_leakage, selftest
from fetch_data import INPUTS_DIR
from france_demand_shared import (
    DEMAND_INPUTS_PATH,
    DEMAND_MODELS,
    EVENT_DATES,
    IFS_WITH_ICON_EU,
    METEO_FRANCE_PAIR,
    MIDDAY_HOURS,
    NORMAL_DAYS_END,
    ORIGINAL_MODELS,
    QUANTILE_LEVELS,
    SEEDS,
    SETTINGS,
    STUDY_DIR,
    WEATHER_VARIABLES,
    HeatingBaseModel,
    Setting,
    forecast_column,
    iso_week_bootstrap,
    iso_week_key,
    make_regressor,
    markdown_table,
    missing_rte_load_days,
    percentile_among,
    pinball_loss,
    read_demand_inputs,
    weather_columns,
)

OUTPUT_DIR: Path = STUDY_DIR
"""Where every output goes. A test run points this elsewhere with `--output-dir`, so it cannot
overwrite the study's outputs."""


def output_path(*, name: str) -> Path:
    """Return the path of one output file in `OUTPUT_DIR`."""
    return OUTPUT_DIR / name


FIRST_EVENT_MONTH: Final[date] = date(2026, 12, 1)
"""No fitted model of any part is trained on a day from this date on."""
PURGE_DAYS: Final[int] = 7
MIN_TEST_HOURS: Final[int] = 100
TRAILING_MEANS: Final[bool] = True
"""Set to False to fill `temperature_24h` and `temperature_72h` with a constant in every arm, which
keeps the column count and removes the information (the plan keeps them only if they beat the
shuffled-day placebo)."""
GATE_PART_A: Final[float] = 1.25
GATE_PART_B: Final[float] = 1.5
HALF_LIFE_DAYS: Final[float] = 365.0
MIN_TRAIN_ROWS: Final[int] = 5000
MIN_TRAIN_ROWS_B: Final[int] = 1000
"""Part B's expanding window must score January 2026 with only November and December 2025 to train
on (tier 1), so its minimum is about 40 days of hours."""
DELTAS: Final[tuple[float, ...]] = (1.0, 2.0)
RTE_PUBLISHED_SLOPE_GW_PER_C: Final[float] = 2.4
"""RTE's "up to 2.4 GW per degree" of the 2018-2019 winter review, an evening-peak figure."""

BASE_FULL: Final[tuple[str, ...]] = (
    "hour",
    "day_of_week",
    "holiday",
    "days_to_holiday",
    "school_holiday_share",
    "christmas_window",
    "solar_elevation",
    "tempo",
)
"""The calendar columns of the `base` specification (plan item 24): `days_to_holiday` is unsigned
and capped at 7, and there is no `trend`. A linear heating-degree base sits under the trees."""
BASE_NO_TEMPO: Final[tuple[str, ...]] = tuple(name for name in BASE_FULL if name != "tempo")
BASE_FULL_AS_PLANNED: Final[tuple[str, ...]] = (
    *("days_to_holiday_signed" if name == "days_to_holiday" else name for name in BASE_FULL),
    "trend",
)
"""The original plan's calendar columns (signed `days_to_holiday`, and `trend`), without a linear
base, for the labelled `as_planned` row."""
BASE_NO_TEMPO_AS_PLANNED: Final[tuple[str, ...]] = tuple(
    name for name in BASE_FULL_AS_PLANNED if name != "tempo"
)
BASE_DAY_OF_YEAR: Final[tuple[str, ...]] = (
    "hour",
    "day_of_week",
    "holiday",
    "days_to_holiday",
    "day_of_year",
    "tempo",
)
"""The robustness run's calendar: `day_of_year` instead of the school-holiday, Christmas, and
solar-elevation columns."""
LAG_COLUMNS: Final[tuple[str, ...]] = (
    "demand_d1_06",
    "demand_d2_same_hour",
    "demand_d7_same_hour",
)
MAY_BE_NULL: Final[frozenset[str]] = frozenset({"christmas_window"})
"""XGBoost reads a missing `christmas_window` as "outside the window", so it is not a reason to
drop a row."""


class Variant(NamedTuple):
    """One variant of Part A's observed-weather model."""

    name: str
    base: tuple[str, ...]
    weighting: str
    placebo: bool
    entsoe_only: bool = False
    """Train and test only on hours whose target is ENTSO-E's own load (January to November
    2026)."""
    corrected_target: bool = False
    """Train on `demand_corrected_gw`, the consolidated series corrected onto the ENTSO-E basis,
    where it exists, and score against the same `demand_gw` as every other variant (a labelled
    sensitivity)."""
    heating_base: bool = True
    """Whether a linear heating-degree base sits under the trees; false for
    `as_planned`."""


PART_A_VARIANTS: Final[dict[str, Variant]] = {
    "base": Variant("base", BASE_FULL, "pop", placebo=False),
    "no_tempo": Variant("no_tempo", BASE_NO_TEMPO, "pop", placebo=False),
    "day_of_year": Variant("day_of_year", BASE_DAY_OF_YEAR, "pop", placebo=False),
    "consumption_weights": Variant("consumption_weights", BASE_FULL, "cons", placebo=False),
    "placebo_trailing": Variant("placebo_trailing", BASE_FULL, "pop", placebo=True),
    "entsoe_only": Variant("entsoe_only", BASE_FULL, "pop", placebo=False, entsoe_only=True),
    "corrected_target": Variant(
        "corrected_target", BASE_FULL, "pop", placebo=False, corrected_target=True
    ),
    "as_planned": Variant(
        "as_planned", BASE_FULL_AS_PLANNED, "pop", placebo=False, heating_base=False
    ),
}
"""`as_planned` is the original version 3 specification, kept as a labelled row beside version 4."""
SENSITIVITY_VARIANTS: Final[tuple[str, ...]] = ("base", "no_tempo")
"""The variants that also run under the second hyperparameter setting: the planned contrasts' own
models, with and without `tempo`."""
SLOPE_VARIANTS: Final[tuple[str, ...]] = (
    *SENSITIVITY_VARIANTS,
    "entsoe_only",
    "corrected_target",
    "as_planned",
)
"""The variants whose temperature slope is measured. `entsoe_only` trains on 2026 hours whose target
is ENTSO-E's own load, and `corrected_target` trains on the corrected consolidated series, so a
slope that moves by more than its fold spread means the 2024 and 2025 target shapes the slope."""
FULL_ARM_VARIANTS: Final[tuple[str, ...]] = ("base", "as_planned")
"""Only the base variant predicts every arm (including `_temperature_only` and `_radiation_only`);
the robustness variants predict the observed arm and the eight weather models' full arms."""


class ArmSpec(NamedTuple):
    """Where each of an arm's weather columns comes from."""

    name: str
    kind: str
    model: str
    temperature_source: str
    radiation_source: str


def part_a_arms() -> list[ArmSpec]:
    """Return Part A's 25 arms: `observed`, and three arms for each of the eight weather models."""
    arms = [ArmSpec("observed", "observed", "observed", "observed", "observed")]
    for model in DEMAND_MODELS:
        arms += [
            ArmSpec(model, "full", model, model, model),
            ArmSpec(f"{model}_temperature_only", "temperature_only", model, model, "observed"),
            ArmSpec(f"{model}_radiation_only", "radiation_only", model, "observed", model),
        ]
    return arms


def part_a_columns(*, arm: ArmSpec, variant: Variant, lead: str = "d1") -> tuple[str, ...]:
    """Return an arm's feature columns: four weather columns, then the variant's calendar columns.

    Every arm of one variant has the same length and the same column order, so the model trained
    on measured weather reads each position as the same quantity.

    Args:
        arm: The arm.
        variant: The variant of the observed-weather model.
        lead: `d1` or `d2`, the lead of every forecast column of the arm. An arm's `observed`
            sources ignore it.

    Returns:
        The column names.
    """
    weather = weather_columns(
        temperature_source=arm.temperature_source,
        radiation_source=arm.radiation_source,
        lead=lead,
        weighting=variant.weighting,  # ty: ignore[invalid-argument-type]
    )
    return (*weather, *variant.base)


def combination_members(*, models: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Return the combinations of one group: each enters as the mean of its members' values.

    Args:
        models: The weather models available in the group.

    Returns:
        A mapping of a combination name to its members. `best_two` is added later, after the single
        models' scores exist.
    """
    combinations: dict[str, tuple[str, ...]] = {"mean_all": models}
    if all(member in models for member in METEO_FRANCE_PAIR):
        combinations["meteo_france_pair"] = METEO_FRANCE_PAIR
    if all(member in models for member in IFS_WITH_ICON_EU):
        combinations["ifs_with_icon_eu"] = IFS_WITH_ICON_EU
    return combinations


def add_combination(
    *, frame: pl.DataFrame, lead: str, name: str, members: tuple[str, ...]
) -> pl.DataFrame:
    """Add the four weather columns of a combination: the mean of its members' columns.

    A combination is null in an hour where any member is null, so the combination's row set is
    the intersection of its members'.

    Args:
        frame: The hourly frame.
        lead: `d1` or `d2`.
        name: The combination's name.
        members: The weather models averaged.

    Returns:
        The frame with `<lead>__<name>__<variable>` for the four variables, and for the
        consumption-weighted copies.
    """
    expressions = []
    for suffix in ("", "_cw"):
        for variable in WEATHER_VARIABLES:
            terms = [pl.col(f"{lead}__{member}__{variable}{suffix}") for member in members]
            expressions.append(
                (functools.reduce(operator.add, terms) / len(terms)).alias(
                    f"{lead}__{name}__{variable}{suffix}"
                )
            )
    return frame.with_columns(*expressions)


DROPPED_DAYS: Final[list[date]] = []
"""The days that `prepare_frame` removed from the normal-day sets because RTE's forecast is
missing."""


def prepare_frame(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `hour` and `day_of_year`, cast every feature to Float64, and run the leakage checks.

    Args:
        frame: The frame from `read_demand_inputs`.

    Returns:
        The frame, ready to fit.
    """
    check_no_leakage(frame=frame)
    frame = frame.with_columns(
        hour=pl.col("local_hour").cast(pl.Float64),
        day_of_year=pl.col("paris_date").dt.ordinal_day().cast(pl.Float64),
    ).with_columns(cs.numeric().cast(pl.Float64))
    # Item 29: a day with no RTE load forecast leaves every normal-day set, for every arm.
    dropped = missing_rte_load_days(frame=frame)
    frame = frame.with_columns(
        normal_winter_weekday=pl.col("normal_winter_weekday")
        & ~pl.col("paris_date").is_in(dropped)
        & (pl.col("paris_date") < NORMAL_DAYS_END)
    )
    DROPPED_DAYS.clear()
    DROPPED_DAYS.extend(dropped)
    if not TRAILING_MEANS:
        frame = frame.with_columns(
            *(
                pl.lit(0.0).alias(name)
                for name in frame.columns
                if "temperature_24h" in name or "temperature_72h" in name
            )
        )
    return frame


def valid_rows(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> pl.Series:
    """Return a mask of rows with a target, RTE's forecast, and every required column."""
    required = [name for name in columns if name not in MAY_BE_NULL]
    return frame.select(
        pl.all_horizontal(
            pl.col("demand_gw").is_not_null() & pl.col("demand_gw").is_not_nan(),
            pl.col("rte_da_gw").is_not_null() & pl.col("rte_da_gw").is_not_nan(),
            *(pl.col(name).is_not_null() & pl.col(name).is_not_nan() for name in required),
        ).alias("valid")
    )["valid"]


def shuffled_day_copy(
    *, frame: pl.DataFrame, columns: list[str], seed: int = 20261210
) -> pl.DataFrame:
    """Return `frame` with `columns` taken from a randomly chosen other day, hour by hour.

    This is the shuffled-day placebo for the trailing means: each column keeps its distribution at
    each hour of the day, and loses its link to the day it belongs to.

    Args:
        frame: The frame, with `local_hour`.
        columns: The columns to shuffle.
        seed: The generator seed.

    Returns:
        The frame with the columns replaced.
    """
    generator = np.random.default_rng(seed)
    hours = frame["local_hour"].to_numpy()
    originals = {name: frame[name].to_numpy() for name in columns}
    out = {name: values.copy() for name, values in originals.items()}
    for hour in np.unique(hours):
        positions = np.flatnonzero(hours == hour)
        permuted = generator.permutation(positions)
        for name, values in originals.items():
            out[name][positions] = values[permuted]
    return frame.with_columns(*(pl.Series(name, values) for name, values in out.items()))


def fit_regressor(
    *,
    features: np.ndarray,
    target: np.ndarray,
    setting: Setting,
    seed: int,
    device: str,
    weights: np.ndarray | None = None,
    heating_base: bool = True,
) -> object:
    """Fit one XGBoost regressor, with optional per-row weights and a linear heating-degree base.

    With the base, the first and third feature columns must be the temperature and its 72-hour
    trailing mean, as in every arm's weather columns.
    """
    regressor = make_regressor(setting=setting, seed=seed, device=device)
    model = HeatingBaseModel(regressor=regressor) if heating_base else regressor
    model.fit(features, target, sample_weight=weights)
    model.set_params(device="cpu")  # small prediction batches are faster on the CPU
    return model


def month_starts(*, first: date, last: date) -> list[date]:
    """Return the first day of each month from `first`'s month to `last`'s month."""
    months = []
    current = date(first.year, first.month, 1)
    while current <= last:
        months.append(current)
        current = date(current.year + (current.month == 12), current.month % 12 + 1, 1)
    return months


def next_month(*, month: date) -> date:
    """Return the first day of the month after `month`."""
    return date(month.year + (month.month == 12), month.month % 12 + 1, 1)


# ---------------------------------------------------------------------------------------------
# Part A: fitting
# ---------------------------------------------------------------------------------------------


ENTSOE_2026_YEAR: Final[int] = 2026
"""The year of the 2026-only gate row and score scope."""


def training_target(*, train: pl.DataFrame, variant: Variant) -> np.ndarray:
    """Return the training target: `demand_gw`, or the corrected series for `corrected_target`.

    Args:
        train: The training rows, with `demand_gw` and, for a corrected variant,
            `demand_corrected_gw`.
        variant: The fitted variant; its `corrected_target` flag selects the series.

    Returns:
        The target in GW, one value per training row; for a corrected variant, a null corrected
        value falls back to `demand_gw`.

    Raises:
        KeyError: If the variant needs `demand_corrected_gw` and the frame lacks it.
    """
    if not variant.corrected_target:
        return train["demand_gw"].to_numpy()
    if "demand_corrected_gw" not in train.columns:
        raise KeyError("demand_corrected_gw is missing: rebuild demand_inputs.parquet")
    return train.select(pl.coalesce("demand_corrected_gw", "demand_gw")).to_series().to_numpy()


def entsoe_month(*, frame: pl.DataFrame, month: date | None) -> bool:
    """Return whether a month has at least `MIN_TEST_HOURS` hours whose target is ENTSO-E's load."""
    if month is None:
        return True
    window = frame.filter(
        (pl.col("paris_date") >= month)
        & (pl.col("paris_date") < next_month(month=month))
        & (pl.col("target_source") == "entsoe")
    )
    return window.height >= MIN_TEST_HOURS


PART_A_D2_VARIANTS: Final[tuple[str, ...]] = ("base",)
"""The variants that the `d2` run refits: the base variant, whose swap arms are contrast (a)."""
PART_A_D2_FILE: Final[str] = "predictions_demand_a_d2.parquet"
"""The out-of-fold predictions of the `d2` swap arms, beside the `d1` file that stays unchanged."""


def run_part_a(  # noqa: PLR0912, PLR0915
    *, frame: pl.DataFrame, device: str, quick: bool, lead: str = "d1"
) -> None:
    """Fit Part A's models fold by fold, and save every out-of-fold prediction and the slopes.

    With `lead="d1"`, this writes `predictions_demand_a.parquet` and `sensitivity_demand_a.parquet`
    for every variant. With `lead="d2"`, it refits the same observed-weather models of the base
    variant with the same folds, seeds, and settings, and gives the swap arms the two-day-ahead
    forecasts. It writes only `PART_A_D2_FILE` and leaves the `d1` files untouched. The `observed`
    arm is predicted again, so the analysis can check that the refit reproduced the `d1` file.

    Args:
        frame: The prepared frame.
        device: The XGBoost device.
        quick: If true, use one seed and the primary setting only.
        lead: `d1` or `d2`, the lead of the swap arms' forecasts.
    """
    arms = part_a_arms()
    seeds = SEEDS[:1] if quick else SEEDS
    settings = {"primary": SETTINGS["primary"]} if quick else SETTINGS
    trailing = [
        name for name in frame.columns if "temperature_24h" in name or "temperature_72h" in name
    ]
    frames = {
        "base": frame,
        "placebo": shuffled_day_copy(frame=frame, columns=trailing),
    }
    cold = cold_days(frame=frame)
    folds: list[tuple[str, str, date | None, date]] = [
        (f"{month:%Y-%m}", "lomo", month, next_month(month=month))
        for month in month_starts(first=date(2024, 1, 1), last=date(2026, 11, 1))
    ]
    folds.append(("2026-12", "final", None, date(2027, 1, 1)))
    predictions: list[pl.DataFrame] = []
    slopes: list[dict[str, object]] = []
    dates = frame["paris_date"]
    for fold_name, stage, month_start, month_end in folds:
        if stage == "lomo":
            assert month_start is not None
            test_start, test_end = month_start, month_end
            train_cut_low = month_start - timedelta(days=PURGE_DAYS)
            train_cut_high = month_end + timedelta(days=PURGE_DAYS)
            test_rows = (dates >= month_start) & (dates < month_end)
            training_rows = (dates < FIRST_EVENT_MONTH) & (
                (dates < train_cut_low) | (dates >= train_cut_high)
            )
        else:
            test_start, test_end = FIRST_EVENT_MONTH, date(2027, 1, 1)
            train_cut_low = train_cut_high = FIRST_EVENT_MONTH
            test_rows = dates >= FIRST_EVENT_MONTH
            training_rows = dates < FIRST_EVENT_MONTH
        for variant in PART_A_VARIANTS.values():
            if lead == "d2" and variant.name not in PART_A_D2_VARIANTS:
                continue
            for setting_name, setting in settings.items():
                if setting_name == "sensitivity" and variant.name not in SENSITIVITY_VARIANTS:
                    continue
                if (
                    variant.entsoe_only
                    and stage == "lomo"
                    and not entsoe_month(frame=frame, month=month_start)
                ):
                    continue
                source = frames["placebo" if variant.placebo else "base"]
                if variant.entsoe_only:
                    source = source.filter(pl.col("target_source") == "entsoe")
                    kept = source["paris_date"]
                    test_rows_variant = (kept >= test_start) & (kept < test_end)
                    training_variant = (kept < FIRST_EVENT_MONTH) & (
                        (kept < train_cut_low) | (kept >= train_cut_high)
                    )
                else:
                    test_rows_variant, training_variant = test_rows, training_rows
                observed_columns = part_a_columns(arm=arms[0], variant=variant)
                train = source.filter(
                    training_variant & valid_rows(frame=source, columns=observed_columns)
                )
                test_all = source.filter(test_rows_variant)
                test_valid = test_all.filter(valid_rows(frame=test_all, columns=observed_columns))
                if train.height < MIN_TRAIN_ROWS or test_valid.height < MIN_TEST_HOURS:
                    print(
                        f"Skipped Part A fold {fold_name} {variant.name} {setting_name}: "
                        f"{train.height} training rows, {test_valid.height} valid test hours "
                        f"of {test_all.height}.",
                        flush=True,
                    )
                    continue
                variant_arms = (
                    arms
                    if variant.name in FULL_ARM_VARIANTS
                    else [arm for arm in arms if arm.kind in ("observed", "full")]
                )
                for seed in seeds:
                    model = fit_regressor(
                        features=train.select(observed_columns).to_numpy(),
                        target=training_target(train=train, variant=variant),
                        setting=setting,
                        seed=seed,
                        device=device,
                        heating_base=variant.heating_base,
                    )
                    for arm in variant_arms:
                        columns = part_a_columns(arm=arm, variant=variant, lead=lead)
                        usable = test_all.filter(valid_rows(frame=test_all, columns=columns))
                        if usable.height == 0:
                            continue
                        predicted = model.predict(usable.select(columns).to_numpy())  # ty: ignore[missing-attribute]
                        predictions.append(
                            usable.select(
                                "time",
                                pl.lit(stage).alias("stage"),
                                pl.lit(fold_name).alias("fold"),
                                pl.lit(variant.name).alias("variant"),
                                pl.lit(setting_name).alias("setting"),
                                pl.lit(seed).cast(pl.Int8).alias("seed"),
                                pl.lit(arm.name).alias("arm"),
                                pl.lit(arm.kind).alias("kind"),
                                pl.lit(arm.model).alias("model"),
                                pl.Series("pred_gw", predicted).cast(pl.Float32),
                                pl.col("demand_gw").cast(pl.Float32).alias("actual_gw"),
                                pl.col("rte_da_gw").cast(pl.Float32),
                                "target_source",
                            )
                        )
                    if lead == "d1" and variant.name in SLOPE_VARIANTS:
                        slopes += temperature_slopes(
                            model=model,
                            test=test_all,
                            columns=observed_columns,
                            variant=variant.name,
                            setting=setting_name,
                            seed=seed,
                            stage=stage,
                            fold=fold_name,
                            cold=cold,
                        )
        print("Part A fold", fold_name, flush=True)
    if lead == "d2":
        pl.concat(predictions).write_parquet(output_path(name=PART_A_D2_FILE), compression="zstd")
        return
    pl.concat(predictions).write_parquet(
        output_path(name="predictions_demand_a.parquet"), compression="zstd"
    )
    pl.DataFrame(slopes).write_parquet(output_path(name="sensitivity_demand_a.parquet"))


def cold_days(*, frame: pl.DataFrame) -> list[date]:
    """Return the coldest third of normal winter weekdays, by midday measured temperature."""
    daily = (
        frame.filter(
            pl.col("normal_winter_weekday")
            & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
            & pl.col("temperature").is_not_null()
        )
        .group_by("paris_date")
        .agg(pl.col("temperature").mean())
    )
    threshold = daily["temperature"].quantile(1.0 / 3.0)
    return daily.filter(pl.col("temperature") <= threshold)["paris_date"].to_list()


def temperature_slopes(
    *,
    model: object,
    test: pl.DataFrame,
    columns: tuple[str, ...],
    variant: str,
    setting: str,
    seed: int,
    stage: str,
    fold: str,
    cold: list[date],
) -> list[dict[str, object]]:
    """Measure the model's symmetric midday temperature slope on one fold's held-out days.

    The slope is `[pred(T - delta) - pred(T + delta)] / (2 delta)`, with delta added to all three
    temperature columns, as GW per degree Celsius, averaged over the hours starting 10 to 14 UTC.

    Args:
        model: The fitted observed-weather model.
        test: The fold's held-out rows.
        columns: The observed arm's feature columns (the first three are the temperatures).
        variant: The variant name.
        setting: The setting name.
        seed: The seed.
        stage: `lomo` or `final`.
        fold: The fold name.
        cold: The cold normal winter weekdays.

    Returns:
        One record per group of days and per delta.
    """
    midday = test.filter(valid_rows(frame=test, columns=columns)).filter(
        pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
    )
    groups = {
        "normal_winter_weekday": midday.filter(pl.col("normal_winter_weekday")),
        "cold_normal_winter_weekday": midday.filter(pl.col("paris_date").is_in(cold)),
        **{f"event_{day}": midday.filter(pl.col("paris_date") == day) for day in EVENT_DATES},
    }
    records: list[dict[str, object]] = []
    for group, rows in groups.items():
        if rows.height == 0:
            continue
        features = rows.select(columns).to_numpy()
        for delta in DELTAS:
            colder, warmer = features.copy(), features.copy()
            colder[:, :3] -= delta
            warmer[:, :3] += delta
            slope = (model.predict(colder) - model.predict(warmer)) / (2.0 * delta)  # ty: ignore[missing-attribute]
            records.append(
                {
                    "stage": stage,
                    "fold": fold,
                    "variant": variant,
                    "setting": setting,
                    "seed": seed,
                    "group": group,
                    "delta": delta,
                    "slope_gw_per_c": float(np.mean(slope)),
                    "n_rows": rows.height,
                }
            )
    return records


# ---------------------------------------------------------------------------------------------
# Part A: analysis
# ---------------------------------------------------------------------------------------------


def truth_frame(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the per-hour columns that the analysis joins to predictions."""
    day_entsoe = (
        frame.group_by("paris_date")
        .agg(
            ((pl.col("target_source") == "entsoe") & (pl.col("rte_source") == "entsoe_day_ahead"))
            .all()
            .alias("entsoe_day")
        )
        .select("paris_date", "entsoe_day")
    )
    return frame.select(
        "time",
        "paris_date",
        "day_of_week",
        "normal_winter_weekday",
        "is_event_day",
        "temperature",
        "demand_gw",
        "rte_da_gw",
    ).join(day_entsoe, on="paris_date", how="left")


def seed_average(*, predictions: pl.DataFrame) -> pl.DataFrame:
    """Average the seeds of each (time, fold, variant, setting, arm) prediction."""
    return predictions.group_by(
        "time", "stage", "fold", "variant", "setting", "arm", "kind", "model"
    ).agg(pl.col("pred_gw").mean().cast(pl.Float64))


def daily_midday(*, frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Average `columns` over each Paris day's midday hours, for days with all five hours."""
    midday = frame.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
    counts = midday.group_by("paris_date").agg(
        pl.len().alias("n_hours"),
        *(pl.col(name).mean() for name in columns),
        pl.col("normal_winter_weekday").first(),
        pl.col("is_event_day").first(),
        pl.col("day_of_week").first(),
        pl.col("entsoe_day").first(),
    )
    return counts.filter(pl.col("n_hours") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1).drop("n_hours")


def wide_predictions(
    *, averaged: pl.DataFrame, truth: pl.DataFrame, variant: str, setting: str
) -> pl.DataFrame:
    """Pivot one variant and setting's predictions to one column per arm, joined to the truth."""
    subset = averaged.filter((pl.col("variant") == variant) & (pl.col("setting") == setting))
    wide = subset.pivot(on="arm", index="time", values="pred_gw", aggregate_function="first")
    return truth.join(wide, on="time", how="inner")


def normal_summary(*, normal: np.ndarray, value: float) -> dict[str, float]:
    """Summarise a normal-day distribution and where a value sits in it."""
    normal = normal[~np.isnan(normal)]
    return {
        "normal_mean_gw": float(normal.mean()) if len(normal) else float("nan"),
        "normal_p05_gw": float(np.percentile(normal, 5)) if len(normal) else float("nan"),
        "normal_p95_gw": float(np.percentile(normal, 95)) if len(normal) else float("nan"),
        "percentile_among_normal": percentile_among(normal=normal, value=value),
    }


BIAS_REFERENCE_LAST_DAY: Final[date] = date(2026, 12, 4)
"""The last normal day that a bias reference uses: the Friday before the weekend that precedes the
event."""
ALL_NORMAL_SCOPE: Final[str] = "all normal winter weekdays"
"""The scope of `own_error_table` rows that use the plan's normal-day set."""
NORMAL_2026_SCOPE: Final[str] = "2026 normal winter weekdays"
"""The scope of `own_error_table` rows that use only the normal days of 2026 up to
`BIAS_REFERENCE_LAST_DAY`."""
BIAS_REFERENCES: Final[tuple[str, ...]] = ("all", "y2026", "dec2026")
"""The three normal-day sets that a day's bias-adjusted miss is measured from: every normal day up
to `BIAS_REFERENCE_LAST_DAY`, the 2026 normal days up to it, and the December 2026 normal days up
to it."""


def bias_reference_sets(*, normal: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Split the normal days into the three sets that a bias is measured from.

    Args:
        normal: The normal winter weekdays, with a `paris_date` column.

    Returns:
        The days of each set of `BIAS_REFERENCES`, none later than `BIAS_REFERENCE_LAST_DAY`.
    """
    up_to_last = normal.filter(pl.col("paris_date") <= BIAS_REFERENCE_LAST_DAY)
    in_2026 = up_to_last.filter(pl.col("paris_date").dt.year() == EVENT_DATES[0].year)
    return {
        "all": up_to_last,
        "y2026": in_2026,
        "dec2026": in_2026.filter(pl.col("paris_date").dt.month() == EVENT_DATES[0].month),
    }


def identity_table(
    *,
    wide: pl.DataFrame,
    setting: str,
    variant: str,
    models_by_row_set: dict[str, tuple[str, ...]] | None = None,
) -> pl.DataFrame:
    """Compute contrast (a): our day-ahead error split into the weather part and the remainder.

    In the actual-minus-forecast convention, `error = weather_part + remainder`, where
    `weather_part = pred(observed) - pred(model)` and `remainder = actual - pred(observed)`.
    The temperature part, the sunshine part, and the interaction split the weather part. The
    primary number is `weather_part_excess_gw`: the event day's weather part minus its mean over
    normal winter weekdays, which removes the standing difference between forecast and measured
    weather. By default each weather model is scored on two row sets: `all8` (hours where all
    eight weather models have a forecast, from November 2025) and, for the three older weather
    models, `long3` (from 2024).

    Args:
        wide: The wide predictions with the truth.
        setting: The setting name, for the output column.
        variant: The variant name, for the output column.
        models_by_row_set: The weather models of each row set, where a row set is the hours at
            which `observed` and every listed model's three arms have a prediction. Defaults to
            `all8` and `long3`. The `d2` analysis passes the models that have `d2` arms.

    Returns:
        One row per row set, weather model, and event day.
    """
    if models_by_row_set is None:
        models_by_row_set = {"all8": DEMAND_MODELS, "long3": ORIGINAL_MODELS}
    row_sets = {
        row_set: [
            "observed",
            *(name for model in models for name in _model_arm_names(model=model)),
        ]
        for row_set, models in models_by_row_set.items()
    }
    records = []
    for row_set, required in row_sets.items():
        if any(name not in wide.columns for name in required):
            continue
        rows = wide.drop_nulls(required)
        for model in models_by_row_set[row_set]:
            full, temperature_only, radiation_only = _model_arm_names(model=model)
            components = rows.with_columns(
                our_error_gw=pl.col("demand_gw") - pl.col(full),
                rte_error_gw=pl.col("demand_gw") - pl.col("rte_da_gw"),
                weather_part_gw=pl.col("observed") - pl.col(full),
                temperature_part_gw=pl.col("observed") - pl.col(temperature_only),
                sunshine_part_gw=pl.col("observed") - pl.col(radiation_only),
                remainder_gw=pl.col("demand_gw") - pl.col("observed"),
            ).with_columns(
                interaction_gw=pl.col("weather_part_gw")
                - pl.col("temperature_part_gw")
                - pl.col("sunshine_part_gw")
            )
            names = [
                "our_error_gw",
                "rte_error_gw",
                "weather_part_gw",
                "temperature_part_gw",
                "sunshine_part_gw",
                "interaction_gw",
                "remainder_gw",
            ]
            daily = daily_midday(frame=components, columns=names)
            normal = daily.filter(pl.col("normal_winter_weekday"))
            normal_mondays = normal.filter(pl.col("day_of_week") == 1)
            for day in EVENT_DATES:
                event = daily.filter(pl.col("paris_date") == day)
                if event.height == 0:
                    continue
                record: dict[str, object] = {
                    "setting": setting,
                    "variant": variant,
                    "row_set": row_set,
                    "model": model,
                    "date": day,
                    "normal_n_days": normal.height,
                }
                for name in names:
                    record[name] = float(event[name][0])
                for part in (
                    "weather_part_gw",
                    "temperature_part_gw",
                    "sunshine_part_gw",
                    "interaction_gw",
                ):
                    summary = normal_summary(
                        normal=normal[part].to_numpy(), value=float(event[part][0])
                    )
                    record[f"{part}_normal_mean"] = summary["normal_mean_gw"]
                    record[f"{part[:-3]}_excess_gw"] = (
                        float(event[part][0]) - summary["normal_mean_gw"]
                    )
                    record[f"{part[:-3]}_percentile"] = summary["percentile_among_normal"]
                    if part == "weather_part_gw":
                        record["weather_part_percentile_mondays"] = percentile_among(
                            normal=normal_mondays[part].to_numpy(), value=float(event[part][0])
                        )
                records.append(record)
    return pl.DataFrame(records)


def _model_arm_names(*, model: str) -> tuple[str, str, str]:
    """Return the names of a weather model's full, temperature-only, and radiation-only arms."""
    return model, f"{model}_temperature_only", f"{model}_radiation_only"


def gate_table(*, wide: pl.DataFrame) -> pl.DataFrame:
    """Test Part A's credibility gate: the observed arm's midday error against RTE's.

    The gate fixed in the plan: if the observed arm's midday mean absolute error on normal winter
    weekdays is more than 1.25 times RTE's on the same hours, contrast (a) is indicative only.

    Args:
        wide: The wide base-variant, primary-setting predictions with the truth.

    Returns:
        One row per scope, with both errors, their ratio, a paired interval, and the verdict.
    """
    rows = wide.drop_nulls(["observed"]).with_columns(
        abs_obs=(pl.col("demand_gw") - pl.col("observed")).abs(),
        abs_rte=(pl.col("demand_gw") - pl.col("rte_da_gw")).abs(),
    )
    records = []
    for scope, condition in (
        ("all normal winter weekdays", pl.lit(True)),
        ("ENTSO-E days", pl.col("entsoe_day")),
        (
            "2026 ENTSO-E days",
            pl.col("entsoe_day") & (pl.col("paris_date").dt.year() == ENTSOE_2026_YEAR),
        ),
    ):
        daily = daily_midday(frame=rows.filter(condition), columns=["abs_obs", "abs_rte"]).filter(
            pl.col("normal_winter_weekday")
        )
        if daily.height < 2:
            continue
        difference = (daily["abs_obs"] - daily["abs_rte"]).to_numpy()
        interval = iso_week_bootstrap(
            values=difference, weeks=iso_week_key(dates=daily["paris_date"])
        )
        ratio = float(daily["abs_obs"].mean()) / float(daily["abs_rte"].mean())  # ty: ignore[invalid-argument-type]
        records.append(
            {
                "scope": scope,
                "n_days": daily.height,
                "observed_mae_gw": float(daily["abs_obs"].mean()),  # ty: ignore[invalid-argument-type]
                "rte_mae_gw": float(daily["abs_rte"].mean()),  # ty: ignore[invalid-argument-type]
                "ratio": ratio,
                "difference_gw": interval["mean"],
                "difference_low_gw": interval["low"],
                "difference_high_gw": interval["high"],
                "gate_passed": ratio <= GATE_PART_A,
            }
        )
    return pl.DataFrame(records)


def placebo_table(*, base: pl.DataFrame, placebo: pl.DataFrame, cold: list[date]) -> pl.DataFrame:
    """Compare the model with real trailing means against the one with shuffled-day trailing means.

    The trailing means stay in Part A only if the real columns beat the placebo on cold winter
    weekdays. The table is printed either way.

    Args:
        base: Wide predictions of the base variant.
        placebo: Wide predictions of the placebo variant.
        cold: The cold normal winter weekdays.

    Returns:
        One row per arm of the observed and the eight full arms, with errors and the paired
        interval.
    """
    records = []
    for arm in ("observed", *DEMAND_MODELS):
        if arm not in base.columns or arm not in placebo.columns:
            continue
        joined = (
            base.select(
                "time",
                "paris_date",
                "demand_gw",
                "normal_winter_weekday",
                "is_event_day",
                "day_of_week",
                "entsoe_day",
                pl.col(arm).alias("real"),
            )
            .join(placebo.select("time", pl.col(arm).alias("shuffled")), on="time", how="inner")
            .drop_nulls(["real", "shuffled"])
            .with_columns(
                abs_real=(pl.col("demand_gw") - pl.col("real")).abs(),
                abs_shuffled=(pl.col("demand_gw") - pl.col("shuffled")).abs(),
            )
        )
        daily = daily_midday(frame=joined, columns=["abs_real", "abs_shuffled"]).filter(
            pl.col("normal_winter_weekday") & pl.col("paris_date").is_in(cold)
        )
        if daily.height < 4:
            continue
        difference = (daily["abs_real"] - daily["abs_shuffled"]).to_numpy()
        interval = iso_week_bootstrap(
            values=difference, weeks=iso_week_key(dates=daily["paris_date"])
        )
        records.append(
            {
                "arm": arm,
                "n_cold_days": daily.height,
                "mae_real_gw": float(daily["abs_real"].mean()),  # ty: ignore[invalid-argument-type]
                "mae_shuffled_gw": float(daily["abs_shuffled"].mean()),  # ty: ignore[invalid-argument-type]
                "difference_gw": interval["mean"],
                "low_gw": interval["low"],
                "high_gw": interval["high"],
                "trailing_means_help": bool(interval["high"] < 0),
            }
        )
    return pl.DataFrame(records)


def robustness_table(*, averaged: pl.DataFrame, truth: pl.DataFrame, setting: str) -> pl.DataFrame:
    """Re-run the weather-part excess of every weather model under each robustness variant."""
    parts = []
    for variant in PART_A_VARIANTS:
        wide = wide_predictions(averaged=averaged, truth=truth, variant=variant, setting=setting)
        if wide.height == 0 or "observed" not in wide.columns:
            continue
        if variant in ("base", "as_planned"):
            table = identity_table(wide=wide, setting=setting, variant=variant)
        else:
            reduced = wide.select(
                "time",
                "paris_date",
                "day_of_week",
                "normal_winter_weekday",
                "is_event_day",
                "entsoe_day",
                "demand_gw",
                "rte_da_gw",
                "observed",
                *(m for m in DEMAND_MODELS if m in wide.columns),
            )
            table = full_arm_identity(wide=reduced, setting=setting, variant=variant)
        parts.append(table)
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


def full_arm_identity(*, wide: pl.DataFrame, setting: str, variant: str) -> pl.DataFrame:
    """Return the weather part and its excess for the full arms only (the robustness variants)."""
    records = []
    for model in DEMAND_MODELS:
        if model not in wide.columns:
            continue
        rows = wide.drop_nulls(["observed", model])
        # The row set is the weather model's own hours, so the numbers are not comparable across
        # models with different histories; the table says so through `n_normal_days`.
        components = rows.with_columns(
            weather_part_gw=pl.col("observed") - pl.col(model),
            remainder_gw=pl.col("demand_gw") - pl.col("observed"),
        )
        daily = daily_midday(frame=components, columns=["weather_part_gw", "remainder_gw"])
        normal = daily.filter(pl.col("normal_winter_weekday"))
        for day in EVENT_DATES:
            event = daily.filter(pl.col("paris_date") == day)
            if event.height == 0 or normal.height == 0:
                continue
            records.append(
                {
                    "setting": setting,
                    "variant": variant,
                    "row_set": "own_rows",
                    "model": model,
                    "date": day,
                    "normal_n_days": normal.height,
                    "weather_part_gw": float(event["weather_part_gw"][0]),
                    "weather_part_excess_gw": float(event["weather_part_gw"][0])
                    - float(normal["weather_part_gw"].mean()),  # ty: ignore[invalid-argument-type]
                    "remainder_gw": float(event["remainder_gw"][0]),
                }
            )
    return pl.DataFrame(records)


def own_error_table(*, wide: pl.DataFrame) -> pl.DataFrame:
    """Compute contrast (c): the observed arm's and RTE's midday error on the event days.

    The table has one block of rows for each scope. `all normal winter weekdays` is the plan's
    normal-day set. `2026 normal winter weekdays` keeps the normal days of 2026 up to
    `BIAS_REFERENCE_LAST_DAY`, with its own day count, mean bias, and the event day's miss measured
    from that bias (`event_error_minus_normal_mean_gw`).

    Args:
        wide: The wide base-variant, primary-setting predictions with the truth.

    Returns:
        One row per scope, event day, and series.
    """
    rows = wide.drop_nulls(["observed"]).with_columns(
        observed_error_gw=pl.col("demand_gw") - pl.col("observed"),
        rte_error_gw=pl.col("demand_gw") - pl.col("rte_da_gw"),
    )
    daily = daily_midday(frame=rows, columns=["observed_error_gw", "rte_error_gw"])
    all_normal = daily.filter(pl.col("normal_winter_weekday"))
    scopes = {
        ALL_NORMAL_SCOPE: all_normal,
        NORMAL_2026_SCOPE: bias_reference_sets(normal=all_normal)["y2026"],
    }
    records = []
    for scope, normal in scopes.items():
        # Days where either the target or the RTE forecast is not ENTSO-E's are left out of this
        # scope's ENTSO-E percentile.
        normal_entsoe = normal.filter(pl.col("entsoe_day"))
        normal_mondays = normal.filter(pl.col("day_of_week") == 1)
        for day in EVENT_DATES:
            event = daily.filter(pl.col("paris_date") == day)
            if event.height == 0:
                continue
            for name in ("observed_error_gw", "rte_error_gw"):
                summary = normal_summary(
                    normal=normal[name].to_numpy(), value=float(event[name][0])
                )
                records.append(
                    {
                        "scope": scope,
                        "date": day,
                        "series": name.removesuffix("_error_gw"),
                        "event_error_gw": float(event[name][0]),
                        **summary,
                        # Raw and relative to the series' usual midday bias on the scope's days.
                        "event_error_minus_normal_mean_gw": float(event[name][0])
                        - summary["normal_mean_gw"],
                        "percentile_among_normal_mondays": percentile_among(
                            normal=normal_mondays[name].to_numpy(), value=float(event[name][0])
                        ),
                        "percentile_among_normal_entsoe": percentile_among(
                            normal=normal_entsoe[name].to_numpy(), value=float(event[name][0])
                        )
                        if normal_entsoe.height
                        else None,
                        "normal_n_days_entsoe": normal_entsoe.height,
                        "normal_n_days": normal.height,
                    }
                )
    return pl.DataFrame(records)


def slope_summary(*, slopes: pl.DataFrame) -> pl.DataFrame:
    """Summarise contrast (b): the mean slope and its spread across fold models and seeds."""
    return (
        slopes.group_by("setting", "variant", "group", "delta")
        .agg(
            pl.col("slope_gw_per_c").mean().alias("mean_gw_per_c"),
            pl.col("slope_gw_per_c").quantile(0.05).alias("p05_gw_per_c"),
            pl.col("slope_gw_per_c").quantile(0.95).alias("p95_gw_per_c"),
            pl.col("slope_gw_per_c").min().alias("min_gw_per_c"),
            pl.col("slope_gw_per_c").max().alias("max_gw_per_c"),
            pl.len().alias("n_fold_models_and_seeds"),
        )
        .sort("setting", "variant", "group", "delta")
    )


def regression_slope(*, frame: pl.DataFrame) -> list[str]:
    """Cross-check contrast (b) with a linear regression of midday load on temperature.

    Uses normal winter weekdays, one point per day: the midday mean of measured load against the
    midday mean of measured national temperature. A second regression adds day-of-week dummies and
    the trend, and the same regressions are run on RTE's forecast.

    Args:
        frame: The prepared frame.

    Returns:
        Report lines.
    """
    daily = (
        frame.filter(
            pl.col("normal_winter_weekday")
            & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
            & pl.col("temperature").is_not_null()
        )
        .group_by("paris_date")
        .agg(
            pl.col("demand_gw").mean(),
            pl.col("rte_da_gw").mean(),
            pl.col("temperature").mean(),
            pl.col("trend").mean(),
            pl.col("day_of_week").first(),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
    )
    lines = []
    for label, column in (
        ("measured load", "demand_gw"),
        ("RTE's day-ahead forecast", "rte_da_gw"),
    ):
        temperature = daily["temperature"].to_numpy()
        target = daily[column].to_numpy()
        simple = np.polyfit(temperature, target, 1)
        dummies = np.eye(5)[daily["day_of_week"].to_numpy().astype(int) - 1]
        design = np.column_stack([temperature, daily["trend"].to_numpy(), dummies])
        controlled, *_ = np.linalg.lstsq(design, target, rcond=None)
        lines.append(
            f"- {label}: {-simple[0]:.2f} GW per degree (simple), {-controlled[0]:.2f} GW per "
            f"degree (with day-of-week dummies and trend), over {daily.height} normal winter "
            f"weekdays."
        )
    return lines


def distribution_check(*, frame: pl.DataFrame) -> list[str]:
    """Check that 7 December's temperature minus 2 degrees stays inside the training range."""
    midday = frame.filter(
        pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
        & (pl.col("paris_date") < FIRST_EVENT_MONTH)
        & pl.col("temperature").is_not_null()
    )
    event = frame.filter(
        (pl.col("paris_date") == EVENT_DATES[0])
        & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
        & pl.col("temperature").is_not_null()
    )
    if event.height == 0:
        return ["Temperature range check: no measured temperature for 7 December."]
    low = float(midday["temperature"].min())  # ty: ignore[invalid-argument-type]
    event_low = float(event["temperature"].min()) - max(DELTAS)  # ty: ignore[invalid-argument-type]
    return [
        f"Temperature range check: the lowest midday temperature in the training hours is "
        f"{low:.1f} C; "
        f"the lowest midday temperature of 7 December minus {max(DELTAS):.0f} C is {event_low:.1f} "
        f"C, "
        + (
            "inside the training range."
            if event_low >= low
            else "outside the training range, so the slope there is an extrapolation."
        )
    ]


def station_forecast_errors() -> pl.DataFrame:
    """Compute contrast (d): each weather model's day-ahead temperature error at the stations.

    The error is forecast minus measured, population-weighted over the stations, averaged over the
    hours starting 10 to 14 UTC. Seven and 8 December are compared with the weekdays from 16
    November to 5 December. The forecasts at the stations are the `temperature_at_stations` files
    that `fetch_extra.py` wrote (the `_previous_day1` run), and the measurements are
    `station_temperature_history.parquet`.

    Returns:
        One row per weather model and event day.
    """
    history_path = INPUTS_DIR / "station_temperature_history.parquet"
    if not history_path.exists():
        raise FileNotFoundError(f"{history_path} is missing. Run fetch_more.py --part temperature.")
    measured = pl.read_parquet(history_path).select(
        pl.col("station_id").alias("NUM_POSTE"), "time", pl.col("T").alias("measured")
    )
    stations = pl.read_parquet(INPUTS_DIR / "temperature_stations.parquet").select(
        "NUM_POSTE", "region", "weight"
    )
    region_weights = (
        pl.read_parquet(INPUTS_DIR / "communes.parquet")
        .group_by("region")
        .agg(pl.col("population").sum().alias("regional_population"))
    )
    records = []
    for model in ("analysis", *DEMAND_MODELS):
        path = INPUTS_DIR / "temperature_at_stations" / f"{model}.parquet"
        if not path.exists():
            continue
        forecast = pl.read_parquet(path).select(
            "NUM_POSTE", "time", pl.col("temperature_2m").alias("forecast")
        )
        joined = (
            forecast.join(measured, on=["NUM_POSTE", "time"])
            .join(stations, on="NUM_POSTE")
            .join(region_weights, on="region")
            .drop_nulls(["forecast", "measured"])
            .with_columns(
                error=pl.col("forecast") - pl.col("measured"),
                w=pl.col("weight") * pl.col("regional_population"),
                paris_date=pl.col("time")
                .dt.replace_time_zone("UTC")
                .dt.convert_time_zone("Europe/Paris")
                .dt.date(),
            )
            .filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
        )
        national = (
            joined.group_by("time", "paris_date")
            .agg(((pl.col("error") * pl.col("w")).sum() / pl.col("w").sum()).alias("error"))
            .group_by("paris_date")
            .agg(pl.col("error").mean(), pl.len().alias("n"))
            .filter(pl.col("n") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
        )
        reference = national.filter(
            pl.col("paris_date").is_between(date(2026, 11, 16), date(2026, 12, 5))
            & (pl.col("paris_date").dt.weekday() <= 5)
        )
        for day in EVENT_DATES:
            event = national.filter(pl.col("paris_date") == day)
            if event.height == 0 or reference.height == 0:
                continue
            records.append(
                {
                    "model": model,
                    "date": day,
                    "event_error_c": float(event["error"][0]),
                    "reference_mean_c": float(reference["error"].mean()),  # ty: ignore[invalid-argument-type]
                    "reference_n_days": reference.height,
                    "excess_c": float(event["error"][0]) - float(reference["error"].mean()),  # ty: ignore[invalid-argument-type]
                    "percentile_in_reference": percentile_among(
                        normal=reference["error"].to_numpy(), value=float(event["error"][0])
                    ),
                }
            )
    table = pl.DataFrame(records)
    if table.height == 0:
        return table
    # Contrast (d) split (item 26): the analysis row is the analysis minus the stations (the part
    # that fog and inversions near the ground can explain); a weather model's own error minus the
    # analysis row is forecast minus analysis (the part a weather centre can improve).
    analysis = table.filter(pl.col("model") == "analysis").select(
        "date", pl.col("excess_c").alias("analysis_minus_station_excess_c")
    )
    return (
        table.join(analysis, on="date", how="left")
        .with_columns(
            forecast_minus_analysis_excess_c=pl.when(pl.col("model") == "analysis")
            .then(None)
            .otherwise(pl.col("excess_c") - pl.col("analysis_minus_station_excess_c"))
        )
        .sort("date", "model")
    )


def temperature_bracket(
    *,
    frame: pl.DataFrame,
    identity: pl.DataFrame,
    sustained_slope: float,
    lead: str = "d1",
    row_set: str = "all8",
) -> pl.DataFrame:
    """Bracket the temperature part of contrast (a): its model-specific figure and an upper bound.

    The lower figure is contrast (a)'s temperature part. The upper figure is the sustained slope
    times the day's population-weighted forecast excess (forecast minus measured temperature at
    midday, minus its mean over the same normal winter weekdays). The true value depends on how fast
    demand responds to temperature, which these data cannot pin down. The upper figure is a bound,
    because the 72-hour mean was known at the issue time.

    Args:
        frame: The prepared frame.
        identity: Contrast (a) for the base variant and the primary setting.
        sustained_slope: The mean normal-day slope in GW per degree Celsius.
        lead: `d1` or `d2`, the lead of the forecast temperature.
        row_set: The row set of `identity` to bracket.

    Returns:
        One row per weather model and event day.
    """
    records = []
    midday = frame.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
    for row in identity.filter(pl.col("row_set") == row_set).iter_rows(named=True):
        column = weather_columns(
            temperature_source=row["model"], radiation_source=row["model"], lead=lead
        )[0]
        daily = (
            midday.filter(pl.col(column).is_not_null() & pl.col("temperature").is_not_null())
            .group_by("paris_date")
            .agg(
                (pl.col(column) - pl.col("temperature")).mean().alias("error_c"),
                pl.col("normal_winter_weekday").first(),
                pl.len().alias("n"),
            )
            .filter(pl.col("n") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
        )
        normal = daily.filter(pl.col("normal_winter_weekday"))
        event = daily.filter(pl.col("paris_date") == row["date"])
        if normal.height == 0 or event.height == 0:
            continue
        excess = float(event["error_c"][0]) - float(normal["error_c"].mean())  # ty: ignore[invalid-argument-type]
        records.append(
            {
                "model": row["model"],
                "date": row["date"],
                "forecast_excess_c": excess,
                "temperature_part_excess_gw": row["temperature_part_excess_gw"],
                "sustained_slope_times_excess_gw": sustained_slope * excess,
            }
        )
    return pl.DataFrame(records)


def without_days(*, wide: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    """Return `wide` with the given days taken out of the normal-day set (a sensitivity row)."""
    return wide.with_columns(
        normal_winter_weekday=pl.col("normal_winter_weekday") & ~pl.col("paris_date").is_in(days)
    )


SENSITIVITY_DAY_SETS: Final[dict[str, list[date]]] = {
    "without 6 December (a Sunday, so no change to a weekday set)": [date(2026, 12, 6)],
    "without 1 to 6 December": [date(2026, 12, day) for day in range(1, 7)],
}
"""Plan item 30: the normal-day sets with and without the days at the start of the December 2026
episode."""


def analyse_part_a(*, frame: pl.DataFrame) -> list[str]:  # noqa: PLR0912, PLR0915
    """Build Part A's tables from the saved predictions, and return the report lines."""
    predictions = pl.read_parquet(output_path(name="predictions_demand_a.parquet"))
    slopes = pl.read_parquet(output_path(name="sensitivity_demand_a.parquet"))
    truth = truth_frame(frame=frame)
    averaged = seed_average(predictions=predictions)
    cold = cold_days(frame=frame)
    lines = ["## Part A: demand forecast trained on measured weather", ""]
    lines += [
        (
            "Measured radiation is the SARAH-3 satellite retrieval. The plan names LSA SAF, whose "
            "2024 "
            "files are empty. The January 2024 fold covers 25 to 31 January only, because the "
            "measured-weather downloads start on 25 January 2024."
        ),
        "",
    ]
    arms = part_a_arms()
    lines += [
        "### Feature columns of every arm",
        "",
        (
            "Every arm of one variant has the same number of columns, in the same order. The first "
            "four "
            "are the weather columns (temperature, its 24-hour and 72-hour trailing means, "
            "radiation)."
        ),
        "",
    ]
    for variant in PART_A_VARIANTS.values():
        if len({len(part_a_columns(arm=arm, variant=variant)) for arm in arms}) != 1:
            raise RuntimeError(f"Part A's arms of variant {variant.name} differ in column count")
    for variant in PART_A_VARIANTS.values():
        lines.append(
            f"- Variant `{variant.name}` ({len(part_a_columns(arm=arms[0], variant=variant))} "
            f"columns):"
        )
        for arm in arms:
            if variant.name != "base" and arm.kind in ("temperature_only", "radiation_only"):
                continue
            lines.append(
                f"    - `{arm.name}`: {', '.join(part_a_columns(arm=arm, variant=variant))}"
            )
    lines.append("")
    tables: dict[str, pl.DataFrame] = {}
    for setting in sorted(averaged["setting"].unique().to_list()):
        wide = wide_predictions(averaged=averaged, truth=truth, variant="base", setting=setting)
        if wide.height == 0 or "observed" not in wide.columns:
            continue
        identity = identity_table(wide=wide, setting=setting, variant="base")
        tables[f"identity_{setting}"] = identity
        if setting == "primary":
            tables["gate"] = gate_table(wide=wide)
            sensitivity_gates = [
                gate_table(wide=without_days(wide=wide, days=days)).with_columns(
                    sensitivity=pl.lit(label)
                )
                for label, days in SENSITIVITY_DAY_SETS.items()
            ]
            tables["gate_sensitivity"] = pl.concat(sensitivity_gates, how="diagonal_relaxed")
            as_planned_wide = wide_predictions(
                averaged=averaged, truth=truth, variant="as_planned", setting="primary"
            )
            if as_planned_wide.height and "observed" in as_planned_wide.columns:
                tables["gate_as_planned"] = gate_table(wide=as_planned_wide)
                tables["identity_as_planned"] = identity_table(
                    wide=as_planned_wide, setting=setting, variant="as_planned"
                )
            tables["own_error"] = own_error_table(wide=wide)
            placebo_wide = wide_predictions(
                averaged=averaged, truth=truth, variant="placebo_trailing", setting="primary"
            )
            if placebo_wide.height:
                tables["placebo"] = placebo_table(base=wide, placebo=placebo_wide, cold=cold)
    tables["robustness"] = robustness_table(averaged=averaged, truth=truth, setting="primary")
    # The `entsoe_only` variant scores 2026 folds only, so its slope is compared with the base
    # variant's slope on the same folds.
    same_days = slopes.filter(
        (pl.col("variant") == "base") & pl.col("fold").str.starts_with("2026")
    ).with_columns(variant=pl.lit("base_2026_folds"))
    tables["slopes"] = slope_summary(slopes=pl.concat([slopes, same_days]))
    tables["station_forecast_errors"] = station_forecast_errors()
    gate = tables.get("gate")
    gate_ok = False
    if gate is not None and gate.height:
        entsoe_row = gate.filter(pl.col("scope") == "ENTSO-E days")
        gate_ok = bool(entsoe_row.height and entsoe_row["gate_passed"][0])
        row_2026 = gate.filter(pl.col("scope") == "2026 ENTSO-E days")
        gate_2026_ok = bool(row_2026.height and row_2026["gate_passed"][0])
        gate_rows_agree = gate_ok == gate_2026_ok
    else:
        gate_2026_ok, gate_rows_agree = False, True
    sustained = slopes.filter(
        (pl.col("variant") == "base")
        & (pl.col("setting") == "primary")
        & (pl.col("group") == "normal_winter_weekday")
        & (pl.col("delta") == 1.0)
    )["slope_gw_per_c"]
    sustained_slope = float(sustained.mean()) if sustained.len() else float("nan")  # ty: ignore[invalid-argument-type]
    if gate_ok and "identity_primary" in tables:
        tables["temperature_bracket"] = temperature_bracket(
            frame=frame, identity=tables["identity_primary"], sustained_slope=sustained_slope
        )
    for name, table in tables.items():
        table.write_csv(output_path(name=f"table_demand_a_{name}.csv"))
    lines += [
        "### Specification",
        "",
        (
            "Version 4 of the demand specification, chosen by a reviewer who had seen Monday's "
            "numbers: "
            "`days_to_holiday` is unsigned and capped at 7, `trend` is dropped, and a linear "
            "heating-degree "
            "base (least squares of load on `max(0, 15 - T)` and `max(0, 15 - T72)`, fitted on "
            "each fold's "
            "training rows only) sits under the trees, which fit its residual. The original "
            "specification "
            "is the variant `as_planned` (signed `days_to_holiday`, `trend`, no base), shown "
            "beside "
            "version 4. Every statement about Monday's measured-weather miss is a range across "
            "specifications, never one number. Days on which RTE's load forecast is missing leave "
            "every "
            f"normal-day set: {', '.join(str(day) for day in DROPPED_DAYS) or 'none'}."
        ),
        "",
        "### Credibility gate (plan: observed arm's midday MAE at most 1.25 times RTE's)",
        "",
        markdown_table(frame=gate, digits=3) if gate is not None else "(no rows)",
        "",
        "Gate on the row `ENTSO-E days`: "
        + ("passed" if gate_ok else "failed")
        + f". Gate on the row `2026 ENTSO-E days`: {'passed' if gate_2026_ok else 'failed'}. "
        + (
            "Both pass, so contrast (a) is a planned result."
            if gate_ok and gate_2026_ok
            else "Contrast (a) is indicative only"
            + (", because the two rows disagree." if not gate_rows_agree else ".")
        )
        + " The gate reads the row `ENTSO-E days`, where the target and RTE's forecast both "
        "come from ENTSO-E in any year, and the row `2026 ENTSO-E days` keeps 2026 only. The row "
        "`all normal "
        "winter weekdays` adds days whose target is not ENTSO-E's own load (those with a missing "
        "ENTSO-E hour use the corrected consolidated series), so it is shown for information.",
        "",
    ]
    if "gate_sensitivity" in tables:
        lines += [
            "Gate with and without the first days of December 2026 (plan item 30):",
            "",
            markdown_table(frame=tables["gate_sensitivity"], digits=3),
            "",
        ]
    if "gate_as_planned" in tables:
        lines += [
            "The same gate for the original specification (`as_planned`):",
            "",
            markdown_table(frame=tables["gate_as_planned"], digits=3),
            "",
        ]
    if not gate_ok:
        lines += [
            "### Contrast (a): dropped",
            "",
            "Version 4 does not pass the gate on the ENTSO-E row, so contrast (a) is not shown.",
            "",
        ]
    for setting in ("primary", "sensitivity") if gate_ok else ():
        key = f"identity_{setting}"
        if key not in tables or tables[key].height == 0:
            continue
        lines += [
            (
                f"### Contrast (a): our error = weather part + remainder, setting `{setting}` "
                "(midday mean over the hours starting 10 to 14 UTC; error = actual minus forecast)"
            ),
            "",
            (
                "`weather_part_excess_gw` is the planned primary number: the event day's weather "
                "part "
                "minus its mean over normal winter weekdays on the same row set."
            ),
            "",
            markdown_table(frame=tables[key], digits=2),
            "",
        ]
    if gate_ok and "temperature_bracket" in tables:
        lines += [
            "### Contrast (a): the temperature part as a range",
            "",
            (
                "The lower figure is contrast (a)'s `temperature_part_excess_gw` for the model. "
                "The upper "
                f"figure is the sustained slope ({sustained_slope:.2f} GW per degree Celsius, the "
                f"mean over "
                "normal winter weekdays) times the day's population-weighted forecast excess "
                "(`forecast_excess_c`). The true value depends on how fast demand responds to "
                "temperature, which these data cannot pin down, so quote the range and not the "
                "lower "
                "figure alone. The upper figure is a bound, because the 72-hour mean was known."
            ),
            "",
            markdown_table(frame=tables["temperature_bracket"], digits=2),
            "",
        ]
    if "identity_as_planned" in tables:
        lines += [
            "### Contrast (a) under the original specification (`as_planned`), for comparison",
            "",
            markdown_table(frame=tables["identity_as_planned"], digits=2),
            "",
        ]
    own = tables["own_error"]
    rte_normal_bias = (
        float(
            own.filter((pl.col("series") == "rte") & (pl.col("scope") == ALL_NORMAL_SCOPE))[
                "normal_mean_gw"
            ].mean()  # ty: ignore[invalid-argument-type]
        )
        if own.height
        else float("nan")
    )
    lines += [
        "### Contrast (c): Part A's own midday error with measured weather, and RTE's",
        "",
        (
            "`event_error_gw` is the raw error and `event_error_minus_normal_mean_gw` is the error "
            "relative to "
            "the series' usual midday bias on normal winter weekdays (RTE's mean midday error on "
            "those days "
            f"is {rte_normal_bias:+.2f} GW, actual minus forecast). Quote both. The settled value "
            f"of 7 December is a real-time estimate."
        ),
        "",
        markdown_table(frame=tables["own_error"], digits=2),
        "",
        (
            f"The rows with scope `{NORMAL_2026_SCOPE}` measure the same errors from the normal "
            "winter weekdays of 2026 up to 4 December only, with their own day count "
            "(`normal_n_days`), mean bias (`normal_mean_gw`), and the miss from that bias "
            "(`event_error_minus_normal_mean_gw`). No normal-day set holds 6 December 2026 or any "
            "later day."
        ),
        "",
        "### Contrast (b): midday temperature slope in GW per degree Celsius",
        "",
        (
            "`group` says which days: normal winter weekdays, the coldest third of them, or an "
            "event day "
            "(the final model, trained before 1 December). The spread columns run over the fold "
            "models and "
            "seeds. RTE's published figure is up to "
            f"{RTE_PUBLISHED_SLOPE_GW_PER_C} GW per degree (an evening-peak figure from the "
            f"2018-2019 winter review)."
        ),
        "",
        markdown_table(frame=tables["slopes"], digits=2),
        "",
        *distribution_check(frame=frame),
        "",
        (
            "Regression cross-check (midday daily mean load against midday daily mean measured "
            "temperature):"
        ),
        "",
        *regression_slope(frame=frame),
        "",
        (
            "### Contrast (d): day-ahead temperature forecast error at the stations (forecast "
            "minus "
            "measured, C)"
        ),
        "",
        (
            "`analysis_minus_station_excess_c` is the IFS analysis minus the stations (the part "
            "that fog "
            "and inversions near the ground can explain, a matter of where the forecast is read). "
            "`forecast_minus_analysis_excess_c` is the weather model's own error, the part a "
            "weather "
            "centre can improve. The two sum to `excess_c`."
        ),
        "",
        markdown_table(frame=tables["station_forecast_errors"], digits=2),
        "",
        (
            "### Trailing means against the shuffled-day placebo, coldest third of normal winter "
            "weekdays"
        ),
        "",
        (
            "The plan keeps `temperature_24h` and `temperature_72h` only if the real columns beat "
            "the placebo. "
            "The decisive test, named before the run, is the `observed` row of the coldest third "
            "of normal "
            "winter weekdays with rule `high_gw < 0` (real minus shuffled error; "
            "`trailing_means_help`). If the test fails, rerun Part A, and "
            "Part B for consistency, with `TRAILING_MEANS = False`. The shuffle draws from all "
            "seasons, so "
            "the placebo is a pure no-information control. The tables here are the same whichever "
            "way the test comes out. To rerun without the trailing means, "
            "set `TRAILING_MEANS = False` in this file, which fills both columns with a constant "
            "in every arm."
        ),
        "",
        markdown_table(frame=tables["placebo"], digits=3) if "placebo" in tables else "(no rows)",
        "",
        "### Robustness variants: weather-part excess of every weather model",
        "",
        (
            "Variants: `entsoe_only` (trains and tests on hours whose target is ENTSO-E's own "
            "load; if its "
            "slope differs from the `base_2026_folds` slope, which is the base variant's slope on "
            "the same 2026 folds, "
            "by more than the fold spread, the older years shape the slope), `corrected_target` (a "
            "labelled sensitivity: "
            "trains on the consolidated series corrected onto the ENTSO-E basis instead of "
            "ENTSO-E's own 2024 and 2025 load), `no_tempo`, `day_of_year` (instead of the "
            "school-holiday, Christmas, and solar-elevation "
            "columns), `consumption_weights` (regions weighted by winter consumption), "
            "`placebo_trailing`. "
            "These are exploratory."
        ),
        "",
        markdown_table(
            frame=tables["robustness"]
            .filter(pl.col("date") == EVENT_DATES[0])
            .select(
                "variant",
                "row_set",
                "model",
                "weather_part_gw",
                "weather_part_excess_gw",
                "remainder_gw",
            )
            if tables["robustness"].height
            else tables["robustness"],
            digits=2,
        ),
        "",
    ]
    return lines


def temperature_part_table(*, wide: pl.DataFrame, lead: str, setting: str) -> pl.DataFrame:
    """Compute the temperature part of contrast (a) for every weather model with a swap arm.

    The temperature part is `pred(observed) - pred(temperature-only arm)`, the midday mean over
    each Paris day. Each weather model is scored on its own rows, so a model with a shorter record
    or no `d2` radiation still has a row. The excess is the event day's temperature part minus its
    mean over normal winter weekdays.

    Args:
        wide: The wide base-variant predictions with the truth, for one setting.
        lead: `d1` or `d2`, the lead of the swap arms' forecasts, for the output column.
        setting: The setting name, for the output column.

    Returns:
        One row per weather model with a temperature-only arm, and event day.
    """
    records = []
    for model in DEMAND_MODELS:
        arm = f"{model}_temperature_only"
        if arm not in wide.columns or "observed" not in wide.columns:
            continue
        rows = wide.drop_nulls(["observed", arm]).with_columns(
            temperature_part_gw=pl.col("observed") - pl.col(arm)
        )
        daily = daily_midday(frame=rows, columns=["temperature_part_gw"])
        normal = daily.filter(pl.col("normal_winter_weekday"))
        for day in EVENT_DATES:
            event = daily.filter(pl.col("paris_date") == day)
            if event.height == 0 or normal.height == 0:
                continue
            summary = normal_summary(
                normal=normal["temperature_part_gw"].to_numpy(),
                value=float(event["temperature_part_gw"][0]),
            )
            records.append(
                {
                    "lead": lead,
                    "setting": setting,
                    "model": model,
                    "date": day,
                    "normal_n_days": normal.height,
                    "temperature_part_gw": float(event["temperature_part_gw"][0]),
                    "temperature_part_normal_mean_gw": summary["normal_mean_gw"],
                    "temperature_part_excess_gw": float(event["temperature_part_gw"][0])
                    - summary["normal_mean_gw"],
                    "temperature_part_percentile": summary["percentile_among_normal"],
                }
            )
    return pl.DataFrame(records)


def temperature_part_range_lines(*, table: pl.DataFrame) -> list[str]:
    """Return report lines that give the range of the temperature part across weather models.

    Args:
        table: The concatenated `temperature_part_table` output for both leads.

    Returns:
        One line per lead, setting, and event day, naming the models at each end of the range.
    """
    lines = []
    for (lead, setting, day), rows in table.sort("lead", "setting", "date").group_by(
        ["lead", "setting", "date"], maintain_order=True
    ):
        low = rows.sort("temperature_part_excess_gw").row(0, named=True)
        high = rows.sort("temperature_part_excess_gw").row(-1, named=True)
        lines.append(
            f"- Lead `{lead}`, setting `{setting}`, {day}: across the {rows.height} weather "
            f"models with a temperature-only arm, the temperature part's excess runs from "
            f"{low['temperature_part_excess_gw']:+.2f} GW (`{low['model']}`, "
            f"{low['normal_n_days']} normal days) to "
            f"{high['temperature_part_excess_gw']:+.2f} GW (`{high['model']}`, "
            f"{high['normal_n_days']} normal days). Each weather model's excess is measured "
            "from its own normal days."
        )
    return lines


def analyse_part_a_d2(*, frame: pl.DataFrame) -> list[str]:
    """Build Part A's `d2` tables from the saved `d2` predictions, and return the report lines.

    The tables are `table_demand_a_d2_identity_<setting>.csv`,
    `table_demand_a_d2_temperature_bracket.csv`, and
    `table_demand_a_temperature_part_all_models.csv` (both leads, every weather model with a swap
    arm). The `d1` tables are not touched.

    Args:
        frame: The prepared frame.

    Returns:
        The report lines.
    """
    predictions_d2 = pl.read_parquet(output_path(name=PART_A_D2_FILE))
    predictions_d1 = pl.read_parquet(output_path(name="predictions_demand_a.parquet")).filter(
        pl.col("variant") == "base"
    )
    slopes = pl.read_parquet(output_path(name="sensitivity_demand_a.parquet"))
    truth = truth_frame(frame=frame)
    keys = ["time", "stage", "fold", "setting", "seed"]
    reproduced = (
        predictions_d2.filter(pl.col("arm") == "observed")
        .select(*keys, pl.col("pred_gw").alias("pred_d2_run_gw"))
        .join(
            predictions_d1.filter(pl.col("arm") == "observed").select(*keys, "pred_gw"),
            on=keys,
            how="inner",
        )
        .select(
            pl.len().alias("n_rows"),
            (pl.col("pred_d2_run_gw") - pl.col("pred_gw")).abs().max().alias("max_abs_diff_gw"),
        )
    )
    lines = [
        "## Part A at lead d2: the swap arms given the two-day-ahead forecasts",
        "",
        (
            "The observed-weather models are refitted with the same folds, seeds, and settings as "
            "the `d1` run, and each swap arm reads the weather model's `d2` forecast columns. "
            "AROME France and HARMONIE serve no `d2` forecast, and UKMO serves `d2` temperature "
            "but no `d2` radiation, so those weather models have no `d2` full arm. Check that the "
            "refit reproduces the `d1` file: the `observed` arm's predictions in the two runs "
            f"differ by at most {float(reproduced['max_abs_diff_gw'][0]):.6f} GW over "
            f"{int(reproduced['n_rows'][0])} rows."
        ),
        "",
        *(
            [
                (
                    "**WARNING: the `d2` refit does not reproduce the `d1` observed-weather "
                    "models, "
                    "so the `d1` and `d2` rows of the temperature-part table come from different "
                    "fits.**"
                ),
                "",
            ]
            if float(reproduced["max_abs_diff_gw"][0]) > 1e-3
            else []
        ),
    ]
    averaged_d2 = seed_average(predictions=predictions_d2)
    averaged_d1 = seed_average(predictions=predictions_d1)
    sustained = slopes.filter(
        (pl.col("variant") == "base")
        & (pl.col("setting") == "primary")
        & (pl.col("group") == "normal_winter_weekday")
        & (pl.col("delta") == 1.0)
    )["slope_gw_per_c"]
    sustained_slope = float(sustained.mean()) if sustained.len() else float("nan")  # ty: ignore[invalid-argument-type]
    temperature_parts = []
    for setting in sorted(averaged_d2["setting"].unique().to_list()):
        wide_d2 = wide_predictions(
            averaged=averaged_d2, truth=truth, variant="base", setting=setting
        )
        wide_d1 = wide_predictions(
            averaged=averaged_d1, truth=truth, variant="base", setting=setting
        )
        if wide_d2.height == 0 or "observed" not in wide_d2.columns:
            continue
        full_models = tuple(
            model
            for model in DEMAND_MODELS
            if all(name in wide_d2.columns for name in _model_arm_names(model=model))
        )
        identity = identity_table(
            wide=wide_d2,
            setting=setting,
            variant="base",
            models_by_row_set={
                "d2_models_with_full_arms": full_models,
                "long3": ORIGINAL_MODELS,
            },
        )
        identity.write_csv(output_path(name=f"table_demand_a_d2_identity_{setting}.csv"))
        lines += [
            f"### Contrast (a) at lead d2, setting `{setting}`",
            "",
            (
                f"The row set `d2_models_with_full_arms` holds the hours at which "
                f"{', '.join(f'`{model}`' for model in full_models)} all have `d2` forecasts."
            ),
            "",
            markdown_table(frame=identity, digits=2),
            "",
        ]
        if setting == "primary":
            bracket = temperature_bracket(
                frame=frame,
                identity=identity,
                sustained_slope=sustained_slope,
                lead="d2",
                row_set="d2_models_with_full_arms",
            )
            bracket.write_csv(output_path(name="table_demand_a_d2_temperature_bracket.csv"))
            lines += [
                "### The temperature part at lead d2 as a range",
                "",
                (
                    "As the `d1` bracket: the lower figure is the temperature part's excess, the "
                    f"upper figure is the sustained slope ({sustained_slope:.2f} GW per degree "
                    "Celsius) times the `d2` forecast's excess temperature."
                ),
                "",
                markdown_table(frame=bracket, digits=2),
                "",
            ]
        for lead, wide in (("d1", wide_d1), ("d2", wide_d2)):
            temperature_parts.append(temperature_part_table(wide=wide, lead=lead, setting=setting))
    all_models = pl.concat([table for table in temperature_parts if table.height])
    all_models.write_csv(output_path(name="table_demand_a_temperature_part_all_models.csv"))
    lines += [
        "### The temperature part for every weather model with a swap arm, at both leads",
        "",
        (
            "Each weather model is scored on its own rows (`temperature_part_gw` is "
            "`pred(observed) - pred(temperature-only arm)`, the midday mean of the day), so the "
            "rows are not the common row set of contrast (a). `normal_n_days` differs between "
            "weather models for that reason."
        ),
        "",
        markdown_table(frame=all_models, digits=2),
        "",
        *temperature_part_range_lines(table=all_models),
        "",
    ]
    return lines


# ---------------------------------------------------------------------------------------------
# Part B: arms, fitting, scoring
# ---------------------------------------------------------------------------------------------


class Group(NamedTuple):
    """One tier and lead: the arms in it are scored on identical rows."""

    tier: int
    lead: str
    models: tuple[str, ...]
    train_start: date
    first_scored: date


def part_b_columns(
    *, source: str, lead: str, with_tempo: bool, as_planned: bool = False
) -> tuple[str, ...]:
    """Return a Part B arm's feature columns: four weather columns, the calendar, and three lags.

    Part B's columns are Part A's without `tempo`, plus the three raw demand lags: 14 columns, and
    15 in the labelled with-`tempo` row (the `as_planned` row has `trend` as well, 15 columns).

    Args:
        source: A weather model or a combination.
        lead: `d1` or `d2`.
        with_tempo: Whether the labelled with-`tempo` row's extra column is added.
        as_planned: Whether to use the original plan's calendar columns (signed `days_to_holiday`
            and `trend`) in place of version 4's.

    Returns:
        The column names.
    """
    weather = weather_columns(temperature_source=source, radiation_source=source, lead=lead)
    base = BASE_NO_TEMPO_AS_PLANNED if as_planned else BASE_NO_TEMPO
    columns = (*weather, *base, *LAG_COLUMNS)
    return (*columns, "tempo") if with_tempo else columns


def available_models(*, frame: pl.DataFrame, lead: str, since: date) -> tuple[str, ...]:
    """Return the weather models with temperature and radiation in 90% of hours since `since`."""
    chosen = []
    window = frame.filter(pl.col("paris_date") >= since)
    for model in DEMAND_MODELS:
        shares = [
            window[forecast_column(lead=lead, source=model, variable=variable)].is_not_null().mean()
            for variable in ("temperature", "radiation")
        ]
        if all(share is not None and share >= 0.9 for share in shares):  # ty: ignore[unsupported-operator]
            chosen.append(model)
    return tuple(chosen)


PLAN_TIER_1_START: Final[date] = date(2025, 11, 1)
"""The plan's start of tier 1. A weather model that has data from this date on is a tier 1
member."""
TIER_1_STARTS: Final[list[dict[str, object]]] = []
"""For each lead: the members of tier 1 and each member's first date, as `part_b_groups` computed
them."""


def first_covered_date(*, frame: pl.DataFrame, lead: str, model: str) -> date | None:
    """Return the earliest day from which a weather model has data in at least 90% of hours.

    Temperature and radiation must both reach 90% over the days from that day to the end of the
    frame, the same test as `available_models` applies from a fixed date.

    Args:
        frame: The prepared frame.
        lead: `d1` or `d2`.
        model: The weather model.

    Returns:
        The day, or None if no day qualifies.
    """
    daily = (
        frame.group_by("paris_date")
        .agg(
            *(
                pl.col(forecast_column(lead=lead, source=model, variable=variable))
                .is_not_null()
                .sum()
                .alias(f"{variable}_n")
                for variable in ("temperature", "radiation")
            ),
            pl.len().alias("n"),
        )
        .sort("paris_date", descending=True)
    )
    suffix = daily.with_columns(
        *(pl.col(f"{variable}_n").cum_sum() for variable in ("temperature", "radiation")),
        pl.col("n").cum_sum(),
        # Read before the cumulative sums: every expression in one `with_columns` sees the input.
        has_data=(pl.col("temperature_n") > 0) & (pl.col("radiation_n") > 0),
    ).with_columns(
        covered=(pl.col("temperature_n") >= 0.9 * pl.col("n"))
        & (pl.col("radiation_n") >= 0.9 * pl.col("n"))
        & pl.col("has_data")
    )
    days = suffix.filter(pl.col("covered"))["paris_date"]
    return days.min() if days.len() else None  # ty: ignore[invalid-explicit-return]


def tier_1_start(*, frame: pl.DataFrame, lead: str) -> tuple[date, tuple[str, ...]]:
    """Return the first day on which every tier 1 member has data, and the members.

    The members are the weather models with data from `PLAN_TIER_1_START` on. The start is the
    latest of their first covered days, so it follows the data and not a fixed date. This departs
    from the plan, which fixes 1 November 2025.

    Args:
        frame: The prepared frame.
        lead: `d1` or `d2`.

    Returns:
        The start day and the members.
    """
    firsts = {
        model: first_covered_date(frame=frame, lead=lead, model=model) for model in DEMAND_MODELS
    }
    members = tuple(
        model for model, first in firsts.items() if first is not None and first <= PLAN_TIER_1_START
    )
    start = max(firsts[model] for model in members)  # ty: ignore[invalid-argument-type]
    TIER_1_STARTS.append(
        {
            "lead": lead,
            "start": start,
            "members": ", ".join(members),
            "first_covered_day": "; ".join(f"{model} {firsts[model]}" for model in members),
        }
    )
    return start, available_models(frame=frame, lead=lead, since=start)


def first_rows_table(*, frame: pl.DataFrame, groups: list[Group]) -> pl.DataFrame:
    """Return, for each group, the day of its first training row and its rows before 2026.

    Args:
        frame: The prepared frame.
        groups: The Part B groups.

    Returns:
        Columns `tier`, `lead`, `group_start`, `first_row_day`, `rows_before_2026`, and `n_models`.
    """
    records = []
    for group in groups:
        gframe = group_frame(
            frame=frame, group=group, combinations=group_combinations(group=group, groups=groups)
        )
        records.append(
            {
                "tier": group.tier,
                "lead": group.lead,
                "group_start": group.train_start,
                "first_row_day": gframe["paris_date"].min(),
                "rows_before_2026": gframe.filter(pl.col("paris_date") < date(2026, 1, 1)).height,
                "n_models": len(group.models),
            }
        )
    return pl.DataFrame(records)


def part_b_groups(*, frame: pl.DataFrame) -> list[Group]:
    """Define the four groups: tier 1 (from the data-defined start) and tier 2 (from 2024)."""
    groups = []
    tier_2_start = date(2024, 1, 8)
    TIER_1_STARTS.clear()
    # Both leads of tier 1 train from the same day, so the lead is the only difference between them.
    tier_1_start_day = max(tier_1_start(frame=frame, lead=lead)[0] for lead in ("d1", "d2"))
    for lead in ("d1", "d2"):
        models = available_models(frame=frame, lead=lead, since=tier_1_start_day)
        groups.append(Group(1, lead, models, tier_1_start_day, date(2026, 1, 1)))
        tier_2_models = tuple(
            model
            for model in ORIGINAL_MODELS
            if model in available_models(frame=frame, lead=lead, since=date(2024, 4, 1))
        )
        groups.append(Group(2, lead, tier_2_models, tier_2_start, date(2025, 1, 1)))
    return [group for group in groups if group.models]


PRIMARY_TIER: Final[int] = 2
PRIMARY_LEAD: Final[str] = "d2"
PRIMARY_ARM: Final[str] = "mean_all"
"""The primary forecast, named before any result: tier 2, `d2`, the unweighted mean of ECMWF IFS,
ICON-EU, and ARPEGE, no `tempo`, trained from March 2024."""


def primary_group(*, groups: list[Group]) -> Group:
    """Return the group of the named primary forecast, or raise if it cannot be built.

    A data fault must stop the run before any fit, so the fault cannot promote a different group to
    primary.

    Args:
        groups: The Part B groups.

    Returns:
        The tier 2, `d2` group, whose models are the three original weather models.

    Raises:
        RuntimeError: If that group is missing or holds other weather models.
    """
    matches = [g for g in groups if (g.tier, g.lead) == (PRIMARY_TIER, PRIMARY_LEAD)]
    if len(matches) != 1 or matches[0].models != ORIGINAL_MODELS:
        raise RuntimeError(
            f"The named primary forecast (tier {PRIMARY_TIER}, {PRIMARY_LEAD}, mean of "
            f"{ORIGINAL_MODELS}) cannot be built; groups found: "
            f"{[(g.tier, g.lead, g.models) for g in groups]}"
        )
    return matches[0]


def group_combinations(*, group: Group, groups: list[Group]) -> dict[str, tuple[str, ...]]:
    """Return a group's combinations, with `mean_d2_members` added to a `d1` group where needed.

    `mean_d2_members` is the mean of the models that the same tier's `d2` group holds. Comparing it
    at `d1` with `mean_all` at `d2` compares the same weather models at the two leads.

    Args:
        group: The group.
        groups: Every Part B group.

    Returns:
        A mapping of a combination name to its members.
    """
    combinations = combination_members(models=group.models)
    if group.lead == "d1":
        d2 = [g for g in groups if g.tier == group.tier and g.lead == "d2"]
        if d2:
            members = d2[0].models
            same = set(members) == set(group.models)
            if len(members) >= 2 and not same and set(members) <= set(group.models):
                combinations["mean_d2_members"] = members
    return combinations


def group_frame(
    *, frame: pl.DataFrame, group: Group, combinations: dict[str, tuple[str, ...]]
) -> pl.DataFrame:
    """Build a group's frame: combination columns added, rows limited to the group's common set.

    The common set is the hours with a target, RTE's forecast, every calendar and lag column, and
    every group member's weather columns (so every arm, combination included, has the same rows).
    """
    out = frame.filter(pl.col("paris_date") >= group.train_start)
    for name, members in combinations.items():
        out = add_combination(frame=out, lead=group.lead, name=name, members=members)
    required = {
        column
        for source in (*group.models, *combinations)
        for as_planned in (False, True)
        for column in part_b_columns(
            source=source, lead=group.lead, with_tempo=True, as_planned=as_planned
        )
    }
    return out.filter(valid_rows(frame=out, columns=tuple(sorted(required))))


def recency_weights(*, ages_days: np.ndarray) -> np.ndarray:
    """Return weights that halve every `HALF_LIFE_DAYS` of age."""
    return 0.5 ** (ages_days / HALF_LIFE_DAYS)


def fit_part_b_arm(
    *,
    train: pl.DataFrame,
    test: pl.DataFrame,
    columns: tuple[str, ...],
    setting: Setting,
    seed: int,
    device: str,
    month_start: date,
    recency: bool,
    heating_base: bool = True,
) -> np.ndarray:
    """Fit one expanding-window model and predict one month."""
    weights = None
    if recency:
        ages = (month_start - train["paris_date"]).dt.total_days().to_numpy().astype(np.float64)
        weights = recency_weights(ages_days=ages)
    model = fit_regressor(
        features=train.select(columns).to_numpy(),
        target=train["demand_gw"].to_numpy(),
        setting=setting,
        seed=seed,
        device=device,
        weights=weights,
        heating_base=heating_base,
    )
    return model.predict(test.select(columns).to_numpy())  # ty: ignore[missing-attribute]


class ArmRun(NamedTuple):
    """One Part B arm and how it is fitted."""

    source: str
    weighting: str
    variant: str
    settings: tuple[str, ...]


def scored_months(*, group: Group) -> list[date]:
    """Return the months to predict: December, January, and February from `first_scored`.

    Every Part B score reads normal winter weekdays and the event days only, so other months would
    be fitted and never scored. Training still uses every earlier day.
    """
    return [
        month
        for month in month_starts(first=group.first_scored, last=date(2026, 12, 1))
        if month.month in (12, 1, 2)
    ]


def run_group(
    *,
    group: Group,
    frame: pl.DataFrame,
    arm_runs: list[ArmRun],
    combinations: dict[str, tuple[str, ...]],
    seeds: tuple[int, ...],
    device: str,
) -> pl.DataFrame:
    """Fit every arm of a group for every scored month, and return the predictions."""
    gframe = group_frame(frame=frame, group=group, combinations=combinations)
    months = scored_months(group=group)
    outputs = []
    for month in months:
        month_end = next_month(month=month)
        train = gframe.filter(pl.col("paris_date") <= month - timedelta(days=2))
        test = gframe.filter((pl.col("paris_date") >= month) & (pl.col("paris_date") < month_end))
        if train.height < MIN_TRAIN_ROWS_B or test.height < MIN_TEST_HOURS:
            print(
                f"Skipped {month:%Y-%m} in tier {group.tier} {group.lead}: "
                f"{train.height} training rows, {test.height} test hours.",
                flush=True,
            )
            continue
        for run in arm_runs:
            columns = part_b_columns(
                source=run.source,
                lead=group.lead,
                with_tempo=run.variant == "with_tempo",
                as_planned=run.variant == "as_planned",
            )
            for setting_name in run.settings:
                for seed in seeds:
                    predicted = fit_part_b_arm(
                        train=train,
                        test=test,
                        columns=columns,
                        setting=SETTINGS[setting_name],
                        seed=seed,
                        device=device,
                        month_start=month,
                        recency=run.weighting == "recency",
                        heating_base=run.variant != "as_planned",
                    )
                    outputs.append(
                        test.select(
                            pl.lit(group.tier).cast(pl.Int8).alias("tier"),
                            pl.lit(group.lead).alias("lead"),
                            pl.lit(run.source).alias("arm"),
                            pl.lit(run.weighting).alias("weighting"),
                            pl.lit(run.variant).alias("variant"),
                            pl.lit(setting_name).alias("setting"),
                            pl.lit(seed).cast(pl.Int8).alias("seed"),
                            "time",
                            "paris_date",
                            pl.lit(f"{month:%Y-%m}").alias("scored_month"),
                            pl.Series("pred_gw", predicted).cast(pl.Float32),
                            pl.col("demand_gw").cast(pl.Float32).alias("actual_gw"),
                            pl.col("rte_da_gw").cast(pl.Float32),
                            "target_source",
                        )
                    )
        print(f"Part B tier {group.tier} {group.lead} {month:%Y-%m}", flush=True)
    if not outputs:
        print(
            f"WARNING: tier {group.tier} {group.lead} produced no predictions (too few rows).",
            flush=True,
        )
        return pl.DataFrame()
    return pl.concat(outputs)


def day_scores(*, predictions: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Reduce seed-averaged Part B predictions to one row per arm and Paris day, midday only.

    Each row holds the day's midday mean signed error (actual minus forecast) of the arm and of
    RTE, and the midday mean absolute errors.
    """
    keys = ["tier", "lead", "arm", "weighting", "variant", "setting"]
    averaged = predictions.group_by(*keys, "time", "paris_date").agg(
        pl.col("pred_gw").mean().cast(pl.Float64),
        pl.col("actual_gw").first().cast(pl.Float64),
        pl.col("rte_da_gw").first().cast(pl.Float64),
        pl.col("pred_gw").std().fill_null(0.0).alias("seed_std_gw"),
    )
    joined = (
        averaged.join(
            truth.select(
                "time", "day_of_week", "normal_winter_weekday", "is_event_day", "entsoe_day"
            ),
            on="time",
            how="left",
        )
        .with_columns(
            error_gw=pl.col("actual_gw") - pl.col("pred_gw"),
            rte_error_gw=pl.col("actual_gw") - pl.col("rte_da_gw"),
        )
        .with_columns(
            abs_error_gw=pl.col("error_gw").abs(),
            abs_rte_error_gw=pl.col("rte_error_gw").abs(),
        )
    )
    midday = joined.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))
    return (
        midday.group_by(*keys, "paris_date")
        .agg(
            pl.len().alias("n_hours"),
            pl.col("error_gw").mean(),
            pl.col("rte_error_gw").mean(),
            pl.col("abs_error_gw").mean(),
            pl.col("abs_rte_error_gw").mean(),
            pl.col("seed_std_gw").mean(),
            pl.col("day_of_week").first(),
            pl.col("normal_winter_weekday").first(),
            pl.col("is_event_day").first(),
            pl.col("entsoe_day").first(),
        )
        .filter(pl.col("n_hours") == MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1)
        .drop("n_hours")
    )


def choose_best_two(*, days: pl.DataFrame, group: Group) -> tuple[tuple[str, str] | None, str]:
    """Choose a group's two best single weather models on winters before December 2025.

    The choice uses the single-model arms' midday mean absolute error on normal winter weekdays
    dated before 1 December 2025. If fewer than 20 such days exist for every candidate (tier 1
    starts in November 2025), the window is every normal winter weekday before 1 March 2026, and
    the second return value says so.

    Args:
        days: The day scores of the group's single-model arms (primary setting, unweighted, no
            tempo).
        group: The group.

    Returns:
        The two best models and a description of the window used, or None if there are fewer than
        two candidates.
    """
    singles = days.filter(
        pl.col("arm").is_in(list(group.models))
        & (pl.col("tier") == group.tier)
        & (pl.col("lead") == group.lead)
        & (pl.col("setting") == "primary")
        & (pl.col("weighting") == "unweighted")
        & (pl.col("variant") == "no_tempo")
        & pl.col("normal_winter_weekday")
    )
    if len(group.models) < 2:
        return None, "fewer than two weather models"
    window = "normal winter weekdays before 1 December 2025"
    chosen = singles.filter(pl.col("paris_date") < date(2025, 12, 1))
    days_per_arm = chosen.group_by("arm").len()["len"]
    if days_per_arm.len() < len(group.models) or days_per_arm.min() < 20:  # ty: ignore[unsupported-operator]
        chosen = singles.filter(pl.col("paris_date") < date(2026, 3, 1))
        window = (
            "normal winter weekdays before 1 March 2026 (fewer than 20 days before December 2025)"
        )
    ranking = chosen.group_by("arm").agg(pl.col("abs_error_gw").mean()).sort("abs_error_gw")
    if ranking.height < 2:
        return None, f"fewer than two scored weather models in {window}"
    return (ranking["arm"][0], ranking["arm"][1]), window


def run_part_b(*, frame: pl.DataFrame, device: str, quick: bool) -> None:
    """Fit every Part B arm in every group, the quantile model, and save the predictions."""
    seeds = SEEDS[:1] if quick else SEEDS
    primary_only = ("primary",)
    both = ("primary",) if quick else ("primary", "sensitivity")
    truth = truth_frame(frame=frame)
    all_predictions = []
    selections = []
    groups = part_b_groups(frame=frame)
    primary = primary_group(groups=groups)
    for group in groups:
        is_primary = group == primary
        combinations = group_combinations(group=group, groups=groups)
        first_runs = [ArmRun(model, "unweighted", "no_tempo", both) for model in group.models]
        first_runs += [ArmRun(name, "unweighted", "no_tempo", both) for name in combinations]
        if group.tier == 2:
            # The original version 3 specification, labelled `as_planned`, beside version 4.
            first_runs.append(ArmRun("mean_all", "unweighted", "as_planned", primary_only))
        if is_primary:
            first_runs += [
                ArmRun(source, "recency", "no_tempo", primary_only)
                for source in (*group.models, *combinations)
            ]
            first_runs.append(ArmRun("mean_all", "unweighted", "with_tempo", primary_only))
        predictions = run_group(
            group=group,
            frame=frame,
            arm_runs=first_runs,
            combinations=combinations,
            seeds=seeds,
            device=device,
        )
        if is_primary:
            event_rows = (
                predictions.filter(
                    (pl.col("arm") == PRIMARY_ARM) & pl.col("paris_date").is_in(list(EVENT_DATES))
                )
                if predictions.height
                else predictions
            )
            if predictions.height == 0 or event_rows["paris_date"].n_unique() != len(EVENT_DATES):
                raise RuntimeError("The primary forecast has no prediction on an event day.")
        if predictions.height == 0:
            continue
        days = day_scores(predictions=predictions, truth=truth)
        best, window = choose_best_two(days=days, group=group)
        selections.append(
            {
                "tier": group.tier,
                "lead": group.lead,
                "best_two": ", ".join(best) if best else "",
                "window": window,
                "models": ", ".join(group.models),
            }
        )
        parts = [predictions]
        if best is not None:
            combinations_best = {**combinations, "best_two": best}
            best_predictions = run_group(
                group=group,
                frame=frame,
                arm_runs=[ArmRun("best_two", "unweighted", "no_tempo", both)],
                combinations=combinations_best,
                seeds=seeds,
                device=device,
            )
            if best_predictions.height:
                parts.append(best_predictions)
        group_predictions = pl.concat(parts)
        group_predictions.write_parquet(
            output_path(name=f"predictions_demand_b_tier{group.tier}_{group.lead}.parquet"),
            compression="zstd",
        )
        all_predictions.append(group_predictions)
        if is_primary:
            quantile_predictions = run_quantile_model(
                group=group, frame=frame, combinations=combinations, seeds=seeds, device=device
            )
            if quantile_predictions.height:
                quantile_predictions.write_parquet(
                    output_path(name="predictions_demand_b_quantiles.parquet"), compression="zstd"
                )
    pl.concat(all_predictions).write_parquet(
        output_path(name="predictions_demand_b.parquet"), compression="zstd"
    )
    pl.DataFrame(selections).write_csv(output_path(name="table_demand_b_selection.csv"))


def run_quantile_model(
    *,
    group: Group,
    frame: pl.DataFrame,
    combinations: dict[str, tuple[str, ...]],
    seeds: tuple[int, ...],
    device: str,
) -> pl.DataFrame:
    """Fit the primary forecast as a quantile XGBoost model for each scored month.

    The seeds' quantiles are averaged and then sorted so that the quantile curve cannot cross.

    Args:
        group: The primary group.
        frame: The prepared frame.
        combinations: The group's combinations.
        seeds: The seeds.
        device: The XGBoost device.

    Returns:
        Columns `time`, `paris_date`, `scored_month`, `quantile`, `pred_gw`.
    """
    gframe = group_frame(frame=frame, group=group, combinations=combinations)
    columns = part_b_columns(source="mean_all", lead=group.lead, with_tempo=False)
    outputs = []
    for month in scored_months(group=group):
        train = gframe.filter(pl.col("paris_date") <= month - timedelta(days=2))
        test = gframe.filter(
            (pl.col("paris_date") >= month) & (pl.col("paris_date") < next_month(month=month))
        )
        if train.height < MIN_TRAIN_ROWS_B or test.height < MIN_TEST_HOURS:
            continue
        per_seed = []
        for seed in seeds:
            model = HeatingBaseModel(
                regressor=make_regressor(
                    setting=SETTINGS["primary"],
                    seed=seed,
                    device=device,
                    quantile_levels=QUANTILE_LEVELS,
                )
            )
            model.fit(train.select(columns).to_numpy(), train["demand_gw"].to_numpy())
            model.set_params(device="cpu")
            per_seed.append(model.predict(test.select(columns).to_numpy()))
        quantiles = np.sort(np.mean(per_seed, axis=0), axis=1)
        for index, level in enumerate(QUANTILE_LEVELS):
            outputs.append(
                test.select(
                    "time",
                    "paris_date",
                    pl.lit(f"{month:%Y-%m}").alias("scored_month"),
                    pl.lit(level).alias("quantile"),
                    pl.Series("pred_gw", quantiles[:, index]).cast(pl.Float32),
                    pl.col("demand_gw").cast(pl.Float32).alias("actual_gw"),
                )
            )
        print("Part B quantile model", f"{month:%Y-%m}", flush=True)
    if not outputs:
        print("The quantile model produced no predictions.", flush=True)
        return pl.DataFrame()
    return pl.concat(outputs)


def score_table(*, days: pl.DataFrame) -> pl.DataFrame:
    """Compute the planned scores (e): midday MAE on normal winter weekdays against RTE's, per arm.

    One row per arm, setting, weighting, variant, and scope. The paired difference is the arm's
    minus RTE's midday absolute error per day, with an ISO-week block bootstrap interval.
    Scopes: `all` (every scored normal winter weekday), `entsoe_days` (days, in any year, whose
    target and RTE forecast both come from ENTSO-E), `entsoe_2026` (the same days in 2026 only), and
    `after_selection` (days after the window that chose `best_two`: from 1 March 2026 in tier 1,
    from 1 December 2025 in tier 2). Tier 1 selects `best_two` on January and February 2026, the
    same days it scores, so its `best_two` rows are labelled `selected in-sample` in
    `selection_note`.

    Args:
        days: The day scores.

    Returns:
        The score table.
    """
    keys = ["tier", "lead", "arm", "weighting", "variant", "setting"]
    scopes = {
        "all": pl.lit(True),
        "entsoe_days": pl.col("entsoe_day"),
        "entsoe_2026": pl.col("entsoe_day") & (pl.col("paris_date").dt.year() == ENTSOE_2026_YEAR),
        "after_selection": pl.col("paris_date")
        >= pl.when(pl.col("tier") == 1).then(date(2026, 3, 1)).otherwise(date(2025, 12, 1)),
    }
    records = []
    normal = days.filter(pl.col("normal_winter_weekday"))
    for scope, condition in scopes.items():
        scoped = normal.filter(condition)
        for key_values, rows in scoped.group_by(keys):
            if rows.height < 4:
                continue
            difference = (rows["abs_error_gw"] - rows["abs_rte_error_gw"]).to_numpy()
            interval = iso_week_bootstrap(
                values=difference, weeks=iso_week_key(dates=rows["paris_date"])
            )
            mae = float(rows["abs_error_gw"].mean())  # ty: ignore[invalid-argument-type]
            rte_mae = float(rows["abs_rte_error_gw"].mean())  # ty: ignore[invalid-argument-type]
            records.append(
                {
                    **dict(zip(keys, key_values, strict=True)),
                    "scope": scope,
                    "n_days": rows.height,
                    "mae_gw": mae,
                    "rte_mae_gw": rte_mae,
                    "ratio_to_rte": mae / rte_mae,
                    "difference_gw": interval["mean"],
                    "low_gw": interval["low"],
                    "high_gw": interval["high"],
                    "significant_5pct": interval["significant"],
                    "seed_std_gw": float(rows["seed_std_gw"].mean()),  # ty: ignore[invalid-argument-type]
                    "gate_g_passed": mae <= GATE_PART_B * rte_mae,
                    "selection_note": (
                        "selected in-sample"
                        if key_values[2] == "best_two"
                        and key_values[0] == 1
                        and scope != "after_selection"
                        else ""
                    ),
                }
            )
    return pl.DataFrame(records).sort(
        "tier", "lead", "scope", "setting", "weighting", "variant", "mae_gw"
    )


def bias_columns(
    *, name: str, normal: pl.DataFrame, event_error: float, event_rte_error: float
) -> dict[str, float | int]:
    """Measure an event day's miss from one normal-day set's mean bias, for the arm and for RTE.

    Args:
        name: The set's name in `BIAS_REFERENCES`, used as the column suffix.
        normal: The set's days, with `error_gw` and `rte_error_gw` columns.
        event_error: The arm's signed midday error (actual minus forecast) on the event day.
        event_rte_error: RTE's signed midday error on the event day.

    Returns:
        The set's day count, the arm's and RTE's mean bias on the set, and the event day's miss
        relative to each bias.
    """
    bias = float(normal["error_gw"].mean()) if normal.height else float("nan")  # ty: ignore[invalid-argument-type]
    rte_bias = float(normal["rte_error_gw"].mean()) if normal.height else float("nan")  # ty: ignore[invalid-argument-type]
    return {
        f"n_days_{name}": normal.height,
        f"bias_{name}_gw": bias,
        f"rte_bias_{name}_gw": rte_bias,
        f"miss_vs_{name}_gw": event_error - bias,
        f"rte_miss_vs_{name}_gw": event_rte_error - rte_bias,
    }


def event_table(*, days: pl.DataFrame) -> pl.DataFrame:
    """Compute the planned scores (f): each arm's and RTE's midday error on the event days.

    The error is actual minus forecast, averaged over the midday hours. The percentile places the
    event day's signed error among normal winter weekdays of the same arm, and among normal Mondays.
    The columns `miss_vs_<set>_gw` and `rte_miss_vs_<set>_gw` are the event day's error minus the
    mean error of the arm and of RTE on three normal-day sets (`BIAS_REFERENCES`), with each set's
    day count in `n_days_<set>` and its mean biases in `bias_<set>_gw` and `rte_bias_<set>_gw`.

    Args:
        days: The day scores.

    Returns:
        One row per arm and event day.
    """
    keys = ["tier", "lead", "arm", "weighting", "variant", "setting"]
    records = []
    for key_values, rows in days.group_by(keys):
        normal = rows.filter(pl.col("normal_winter_weekday"))
        normal_entsoe = normal.filter(pl.col("entsoe_day"))
        mondays = normal.filter(pl.col("day_of_week") == 1)
        reference = normal_entsoe if normal_entsoe.height else normal
        references = bias_reference_sets(normal=normal)
        rte_normal_mean = reference["rte_error_gw"].mean()
        own_normal_mean = reference["error_gw"].mean()
        for day in EVENT_DATES:
            event = rows.filter(pl.col("paris_date") == day)
            if event.height == 0 or normal.height == 0:
                continue
            records.append(
                {
                    **dict(zip(keys, key_values, strict=True)),
                    "date": day,
                    "error_gw": float(event["error_gw"][0]),
                    "rte_error_gw": float(event["rte_error_gw"][0]),
                    "abs_error_gw": float(event["abs_error_gw"][0]),
                    "abs_rte_error_gw": float(event["abs_rte_error_gw"][0]),
                    "percentile_signed": percentile_among(
                        normal=normal["error_gw"].to_numpy(), value=float(event["error_gw"][0])
                    ),
                    "percentile_signed_entsoe": percentile_among(
                        normal=normal_entsoe["error_gw"].to_numpy(),
                        value=float(event["error_gw"][0]),
                    )
                    if normal_entsoe.height
                    else None,
                    "normal_n_days_entsoe": normal_entsoe.height,
                    "percentile_signed_mondays": percentile_among(
                        normal=mondays["error_gw"].to_numpy(), value=float(event["error_gw"][0])
                    ),
                    "percentile_abs": percentile_among(
                        normal=normal["abs_error_gw"].to_numpy(),
                        value=float(event["abs_error_gw"][0]),
                    ),
                    # Raw and relative to the usual midday bias on the ENTSO-E normal days (item
                    # 27).
                    "rte_error_minus_normal_mean_gw": float(event["rte_error_gw"][0])
                    - float(rte_normal_mean),  # ty: ignore[invalid-argument-type]
                    "error_minus_normal_mean_gw": float(event["error_gw"][0])
                    - float(own_normal_mean),  # ty: ignore[invalid-argument-type]
                    "rte_percentile_signed": percentile_among(
                        normal=normal["rte_error_gw"].to_numpy(),
                        value=float(event["rte_error_gw"][0]),
                    ),
                    "rte_percentile_signed_entsoe": percentile_among(
                        normal=normal_entsoe["rte_error_gw"].to_numpy(),
                        value=float(event["rte_error_gw"][0]),
                    )
                    if normal_entsoe.height
                    else None,
                    "normal_n_days": normal.height,
                    **{
                        column: value
                        for name, days_of_set in references.items()
                        for column, value in bias_columns(
                            name=name,
                            normal=days_of_set,
                            event_error=float(event["error_gw"][0]),
                            event_rte_error=float(event["rte_error_gw"][0]),
                        ).items()
                    },
                }
            )
    return pl.DataFrame(records).sort("tier", "lead", "date", "abs_error_gw")


def bias_reference_lines(*, monday: pl.DataFrame) -> list[str]:
    """Return report lines that give Monday's miss from each normal-day set, for the primary arm.

    Args:
        monday: The primary arm's `event_table` row for 7 December.

    Returns:
        One line per normal-day set, or no lines where `monday` is empty.
    """
    if monday.height == 0:
        return []
    row = monday.row(0, named=True)
    return [
        (
            f"Monday 7 December, the primary arm (`{row['arm']}`, `{row['lead']}`, "
            f"`{row['variant']}`) against RTE, measured from each normal-day set:"
        ),
        "",
        *(
            f"- Set `{name}` ({row[f'n_days_{name}']} days): the arm's mean bias is "
            f"{row[f'bias_{name}_gw']:+.2f} GW and its miss from that bias is "
            f"{row[f'miss_vs_{name}_gw']:+.2f} GW. RTE's mean bias is "
            f"{row[f'rte_bias_{name}_gw']:+.2f} GW and its miss from that bias is "
            f"{row[f'rte_miss_vs_{name}_gw']:+.2f} GW."
            for name in BIAS_REFERENCES
        ),
    ]


def december_sensitivity(*, days: pl.DataFrame) -> pl.DataFrame:
    """Score the tier 2 primary arm with and without the first days of December 2026 (item 30).

    Args:
        days: The day scores.

    Returns:
        One row per day set, with the primary arm's score on the ENTSO-E days.
    """
    parts = []
    for label, dropped in (
        ("headline", []),
        ("without 1 to 6 December", [date(2026, 12, day) for day in range(1, 7)]),
    ):
        scored = score_table(days=without_days(wide=days, days=dropped)).filter(
            (pl.col("tier") == 2)
            & (pl.col("scope") == "entsoe_days")
            & (pl.col("setting") == "primary")
            & (pl.col("weighting") == "unweighted")
            & (pl.col("variant") == "no_tempo")
            & (pl.col("arm") == PRIMARY_ARM)
        )
        parts.append(scored.with_columns(day_set=pl.lit(label)))
    return pl.concat(parts, how="diagonal_relaxed").select(
        "day_set",
        "lead",
        "n_days",
        "mae_gw",
        "rte_mae_gw",
        "ratio_to_rte",
        "difference_gw",
        "low_gw",
        "high_gw",
    )


def ranking_table(*, scores: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Compute (g), exploratory: which input missed least on 7 December, and the normal-day ranking.

    A group's ranking is reported only for arms whose normal-day MAE is within 1.5 times RTE's
    (`gate_g_passed`), on the `entsoe_days` days, where our models and RTE meet the same target.
    Tier 1's `best_two` is left out, because its selection days are its scored days. The Spearman
    correlation compares the event-day and normal-day orders.

    Args:
        scores: The score table.
        events: The event table.

    Returns:
        One row per arm of the primary setting, unweighted, no-tempo rows that pass the gate.
    """
    base = scores.filter(
        (pl.col("scope") == "entsoe_days")
        & (pl.col("setting") == "primary")
        & (pl.col("weighting") == "unweighted")
        & (pl.col("variant") == "no_tempo")
        & pl.col("gate_g_passed")
        & ~((pl.col("tier") == 1) & (pl.col("arm") == "best_two"))
    ).select("tier", "lead", "arm", "mae_gw")
    monday = events.filter(
        (pl.col("date") == EVENT_DATES[0])
        & (pl.col("setting") == "primary")
        & (pl.col("weighting") == "unweighted")
        & (pl.col("variant") == "no_tempo")
    ).select("tier", "lead", "arm", "abs_error_gw", "error_gw")
    joined = base.join(monday, on=["tier", "lead", "arm"]).with_columns(
        normal_rank=pl.col("mae_gw").rank().over("tier", "lead"),
        monday_rank=pl.col("abs_error_gw").rank().over("tier", "lead"),
    )
    correlations = joined.group_by("tier", "lead").agg(
        pl.corr("normal_rank", "monday_rank").alias("rank_correlation"), pl.len().alias("n_arms")
    )
    return joined.join(correlations, on=["tier", "lead"]).sort("tier", "lead", "monday_rank")


def agreement_table(*, scores: pl.DataFrame) -> pl.DataFrame:
    """Compare conclusions across the two leads and the two settings.

    A conclusion against RTE is stated only where `d1` (the advantaged bound) and `d2` (the
    primary) agree in sign and significance, and where the
    primary and sensitivity settings agree. The scores must come from days that both leads share,
    and the `d1` comparator of `mean_all` is `mean_d2_members` (the models that `d2` holds).
    `best_two` is left out, because its members differ by lead. Scope `entsoe_days`.

    Args:
        scores: The score table, computed on days that both leads of a tier share.

    Returns:
        One row per tier and arm present at both leads, with the primary setting's verdicts.
    """
    tiers_with_members = scores.filter(pl.col("arm") == "mean_d2_members")["tier"].unique()
    renamed = (
        scores.filter(
            ~(
                (pl.col("lead") == "d1")
                & (pl.col("arm") == "mean_all")
                & pl.col("tier").is_in(tiers_with_members)
            )
        )
        .with_columns(
            arm=pl.when(pl.col("arm") == "mean_d2_members")
            .then(pl.lit("mean_all"))
            .otherwise(pl.col("arm"))
        )
        .filter(pl.col("arm") != "best_two")
    )
    base = renamed.filter(
        (pl.col("scope") == "entsoe_days")
        & (pl.col("weighting") == "unweighted")
        & (pl.col("variant") == "no_tempo")
    ).with_columns(
        verdict=pl.when(pl.col("significant_5pct") & (pl.col("difference_gw") < 0))
        .then(pl.lit("better than RTE"))
        .when(pl.col("significant_5pct") & (pl.col("difference_gw") > 0))
        .then(pl.lit("worse than RTE"))
        .otherwise(pl.lit("no detectable difference"))
    )
    primary = base.filter(pl.col("setting") == "primary")
    sensitivity = base.filter(pl.col("setting") == "sensitivity").select(
        "tier", "lead", "arm", pl.col("verdict").alias("verdict_sensitivity")
    )
    sensitivity_wide = sensitivity.pivot(
        on="lead", index=["tier", "arm"], values="verdict_sensitivity"
    )
    sensitivity_wide = sensitivity_wide.select(
        "tier", "arm", pl.exclude("tier", "arm").name.prefix("verdict_sensitivity_")
    )
    wide = primary.pivot(
        on="lead", index=["tier", "arm"], values=["verdict", "difference_gw"]
    ).join(sensitivity_wide, on=["tier", "arm"], how="left")
    return wide.sort("tier", "arm")


def common_days(*, days: pl.DataFrame) -> pl.DataFrame:
    """Keep only the (tier, day) pairs that both leads of a tier have scored."""
    present = days.select("tier", "lead", "paris_date").unique()
    shared = (
        present.group_by("tier", "paris_date")
        .agg(pl.col("lead").n_unique().alias("n_leads"))
        .filter(pl.col("n_leads") == 2)
        .select("tier", "paris_date")
    )
    return days.join(shared, on=["tier", "paris_date"])


def duplicate_pair_lines(*, selection: pl.DataFrame, columns: tuple[str, ...]) -> list[str]:
    """Say which `best_two` choices repeat a named pair of weather models, so the arm is a copy.

    Args:
        selection: The selection table, with a `best_two` column of two comma-separated models.
        columns: The columns that name a row in the message.

    Returns:
        Report lines, empty if no choice repeats a named pair.
    """
    named = {
        "ifs_with_icon_eu": set(IFS_WITH_ICON_EU),
        "meteo_france_pair": set(METEO_FRANCE_PAIR),
    }
    lines = []
    for row in selection.iter_rows(named=True):
        chosen = {name.strip() for name in str(row["best_two"] or "").split(",") if name.strip()}
        for arm, pair in named.items():
            if chosen == pair:
                where = ", ".join(f"{column} {row[column]}" for column in columns)
                lines.append(
                    f"- At {where}, the selection picked the pair of the existing arm `{arm}`, so "
                    f"`best_two` repeats `{arm}` row for row."
                )
    return lines


HOUR_GROUPS: Final[dict[str, tuple[int, ...]]] = {
    "night": (22, 23, 0, 1, 2, 3, 4, 5),
    "morning": (6, 7, 8, 9),
    "midday": (10, 11, 12, 13, 14),
    "afternoon": (15, 16, 17, 18),
    "evening": (19, 20, 21),
}
"""The UTC hours that share one residual distribution in the residual band."""
MIN_RESIDUALS: Final[int] = 30
"""A residual quantile needs at least this many earlier residuals in the hour group."""
CALIBRATED_COVERAGE: Final[tuple[float, float]] = (0.85, 0.95)
"""A band's event-day positions are reported only if its 90% coverage at the midday hours of the
2026 normal days lies here. The gate is on midday hours, the hours whose positions are printed,
decided before the full run. The midday row holds about 225 hours from 45 days, so its sampling
error is about 0.04, close to the width of the gate."""


def residual_band(*, predictions: pl.DataFrame, group: Group) -> pl.DataFrame:
    """Build a band around the primary point forecast from its own earlier residuals (post hoc).

    Each scored month's band is the point forecast plus the empirical quantiles (`QUANTILE_LEVELS`)
    of the primary forecast's residuals (actual minus forecast) in the months before it, split by
    hour-of-day group (`HOUR_GROUPS`). The window expands, and a month never sees its own residuals
    or a later month's. A month with fewer than `MIN_RESIDUALS` earlier residuals in an hour group
    has no band for that group's hours.

    Args:
        predictions: Part B's saved predictions.
        group: The primary group.

    Returns:
        Columns `time`, `paris_date`, `scored_month`, `actual_gw`, and `q<level>` for each level.
    """
    point = (
        predictions.filter(
            (pl.col("tier") == group.tier)
            & (pl.col("lead") == group.lead)
            & (pl.col("arm") == PRIMARY_ARM)
            & (pl.col("setting") == "primary")
            & (pl.col("weighting") == "unweighted")
            & (pl.col("variant") == "no_tempo")
        )
        .group_by("time", "paris_date")
        .agg(
            pl.col("pred_gw").mean().cast(pl.Float64),
            pl.col("actual_gw").first().cast(pl.Float64),
        )
        .with_columns(
            scored_month=pl.col("paris_date").dt.truncate("1mo").dt.strftime("%Y-%m"),
            residual=pl.col("actual_gw") - pl.col("pred_gw"),
            hour_group=pl.col("time")
            .dt.hour()
            .replace_strict({hour: name for name, hours in HOUR_GROUPS.items() for hour in hours}),
        )
        .drop_nulls("actual_gw")
        .sort("time")
    )
    outputs = []
    for month in sorted(point["scored_month"].unique()):
        current = point.filter(pl.col("scored_month") == month)
        # The forecast is issued at 08:00 UTC the day before, so that day's hours are not settled
        # yet.
        month_start = date.fromisoformat(f"{month}-01")
        earlier = point.filter(pl.col("paris_date") < month_start - timedelta(days=1))
        columns = {f"q{level}": np.full(current.height, np.nan) for level in QUANTILE_LEVELS}
        for name in HOUR_GROUPS:
            residuals = earlier.filter(pl.col("hour_group") == name)["residual"].to_numpy()
            if len(residuals) < MIN_RESIDUALS:
                continue
            rows = (current["hour_group"] == name).to_numpy()
            for level in QUANTILE_LEVELS:
                columns[f"q{level}"][rows] = current["pred_gw"].to_numpy()[rows] + np.quantile(
                    residuals, level
                )
        outputs.append(
            current.select("time", "paris_date", "scored_month", "actual_gw").with_columns(
                *(pl.Series(name, values) for name, values in columns.items())
            )
        )
    return pl.concat(outputs).fill_nan(None)


def quantile_report(
    *, quantiles: pl.DataFrame, truth: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Score the quantile XGBoost forecast: coverage, pinball loss, and where the event days fall.

    Args:
        quantiles: The long quantile predictions.
        truth: The truth frame.

    Returns:
        The coverage table, the pinball table, and the event-day position table.
    """
    wide = quantiles.pivot(
        on="quantile", index=["time", "paris_date", "scored_month", "actual_gw"], values="pred_gw"
    ).rename({str(level): f"q{level}" for level in QUANTILE_LEVELS})
    return band_report(wide=wide, truth=truth)


def band_report(
    *, wide: pl.DataFrame, truth: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Score one band: coverage, pinball loss, and where the event days fall.

    The event-day positions are reported only if the band's 90% coverage at the midday hours of the
    ENTSO-E normal days lies in `CALIBRATED_COVERAGE`. Otherwise the position table holds a note.

    Args:
        wide: Columns `time`, `paris_date`, `scored_month`, `actual_gw`, and `q<level>`.
        truth: The truth frame.

    Returns:
        The coverage table, the pinball table, and the event-day position table.
    """
    wide = wide.drop_nulls([f"q{level}" for level in QUANTILE_LEVELS]).join(
        truth.select("time", "normal_winter_weekday", "entsoe_day"), on="time", how="left"
    )
    normal = wide.filter(pl.col("normal_winter_weekday"))
    normal_entsoe = normal.filter(pl.col("entsoe_day"))
    coverage_rows = []
    for label, rows in (
        ("all hours", normal),
        ("midday hours", normal.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS))),
        ("all hours, ENTSO-E days", normal_entsoe),
        (
            "midday hours, ENTSO-E days",
            normal_entsoe.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)),
        ),
    ):
        if rows.height == 0:
            continue
        inside_50 = (pl.col("actual_gw") >= pl.col("q0.25")) & (
            pl.col("actual_gw") <= pl.col("q0.75")
        )
        inside_90 = (pl.col("actual_gw") >= pl.col("q0.05")) & (
            pl.col("actual_gw") <= pl.col("q0.95")
        )
        coverage_rows.append(
            {
                "hours": label,
                "n_hours": rows.height,
                "coverage_50pct_band": rows.select(inside_50.cast(pl.Float64).mean()).item(),
                "coverage_90pct_band": rows.select(inside_90.cast(pl.Float64).mean()).item(),
            }
        )
    pinball_rows = []
    for level in QUANTILE_LEVELS:
        losses = pinball_loss(
            actual=normal["actual_gw"].to_numpy().astype(np.float64),
            predicted=normal[f"q{level}"].to_numpy().astype(np.float64),
            level=level,
        )
        pinball_rows.append(
            {"quantile": level, "mean_pinball_gw": float(np.mean(losses)), "n_hours": len(losses)}
        )
    event_rows = []
    for day in EVENT_DATES:
        for row in wide.filter(
            (pl.col("paris_date") == day) & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
        ).iter_rows(named=True):
            # Sorted, so a crossed quantile curve cannot misplace the tails or the interpolation.
            curve = sorted(row[f"q{level}"] for level in QUANTILE_LEVELS)
            actual = row["actual_gw"]
            if actual < curve[0]:
                position = f"below the {QUANTILE_LEVELS[0]:.0%} quantile"
            elif actual > curve[-1]:
                position = f"above the {QUANTILE_LEVELS[-1]:.0%} quantile"
            else:
                position = (
                    f"percentile {100.0 * float(np.interp(actual, curve, QUANTILE_LEVELS)):.0f}"
                )
            event_rows.append(
                {
                    "date": day,
                    "hour_utc": row["time"].hour,
                    "actual_gw": actual,
                    "median_gw": row["q0.5"],
                    "q05_gw": curve[0],
                    "q95_gw": curve[-1],
                    "settled_demand_falls_at": position,
                }
            )
    coverage = pl.DataFrame(coverage_rows)
    gate = (
        coverage.filter(pl.col("hours") == "midday hours, ENTSO-E days")
        if coverage.height
        else coverage
    )
    calibrated = (
        gate.height == 1
        and CALIBRATED_COVERAGE[0] <= gate["coverage_90pct_band"][0] <= CALIBRATED_COVERAGE[1]
    )
    positions = (
        pl.DataFrame(event_rows)
        if calibrated
        else pl.DataFrame({"note": ["not reported: band miscalibrated"]})
    )
    return coverage, pl.DataFrame(pinball_rows), positions


def analyse_part_b(*, frame: pl.DataFrame) -> list[str]:
    """Build Part B's tables from the saved predictions, and return the report lines."""
    predictions = pl.read_parquet(output_path(name="predictions_demand_b.parquet"))
    truth = truth_frame(frame=frame)
    days = day_scores(predictions=predictions, truth=truth)
    scores = score_table(days=days)
    # Both leads of a tier read the same normal days, so their percentiles share one denominator.
    events = event_table(days=common_days(days=days))
    shown_events = events.filter(
        (pl.col("tier") == 2)
        & (pl.col("setting") == "primary")
        & (pl.col("weighting") == "unweighted")
        & pl.col("variant").is_in(["no_tempo", "as_planned"])
    )
    primary_monday = shown_events.filter(
        (pl.col("lead") == PRIMARY_LEAD)
        & (pl.col("arm") == PRIMARY_ARM)
        & (pl.col("variant") == "no_tempo")
        & (pl.col("date") == EVENT_DATES[0])
    )
    ranking = ranking_table(scores=scores, events=events)
    agreement = agreement_table(scores=score_table(days=common_days(days=days)))
    for name, table in (
        ("scores", scores),
        ("events", events),
        ("ranking", ranking),
        ("agreement", agreement),
        ("day_scores", days),
    ):
        table.write_csv(output_path(name=f"table_demand_b_{name}.csv"))
    selection = pl.read_csv(output_path(name="table_demand_b_selection.csv"))
    groups = part_b_groups(frame=frame)
    primary = primary_group(groups=groups)
    lines = ["## Part B: our own day-ahead demand forecast against RTE's", ""]
    lines += [
        "### Tier 1 start (deviation from the plan)",
        "",
        (
            "The plan fixes the start of tier 1 at 1 November 2025. Here tier 1 starts on the "
            "first day "
            "from which every tier 1 member has data in at least 90% of hours (temperature and "
            "radiation), "
            "computed in code from the coverage. The members are the weather models with data from "
            "1 "
            "November 2025 on. A model with holes later in the record has a later first day. A day "
            "counts "
            "only if the model has data on it. Both leads start on the later of the two leads' "
            "start days. "
            "Their training rows still differ: tier 1 `d1` needs all of its members' columns, and "
            "two of "
            "its extra members (UKMO and KNMI HARMONIE) have holes at `d1`, so `d1` has fewer rows "
            "(second "
            "table, with the rows before 2026 of each lead). The scores of the two leads are "
            "compared on "
            "the days both leads scored. The first table gives each lead's own start, and the "
            "second the "
            "actual first training row and the rows before 2026 of each group."
        ),
        "",
        markdown_table(frame=pl.DataFrame(TIER_1_STARTS)),
        "",
        markdown_table(frame=first_rows_table(frame=frame, groups=groups)),
        "",
    ]
    lines += [
        "### Specification",
        "",
        (
            "Version 4 of the demand specification, chosen by a reviewer who had seen Monday's "
            "numbers: "
            "`days_to_holiday` is unsigned and capped at 7, `trend` is dropped, and a linear "
            "heating-degree "
            "base (fitted on each month's training rows only) sits under the trees. The original "
            "specification is the arm `mean_all` with variant `as_planned` (signed "
            "`days_to_holiday`, "
            "`trend`, no base, one more column), shown beside version 4 for tier 2. Days on which "
            "RTE's "
            f"load forecast is missing leave every normal-day set: "
            f"{', '.join(str(day) for day in DROPPED_DAYS) or 'none'}."
        ),
        "",
    ]
    lines += ["### Feature columns of every arm", ""]
    lengths = set()
    for group in groups:
        combos = group_combinations(group=group, groups=groups)
        for source in (*group.models, *combos, "best_two"):
            columns = part_b_columns(source=source, lead=group.lead, with_tempo=False)
            lengths.add(len(columns))
            lines.append(
                f"- tier {group.tier}, `{group.lead}`, `{source}` ({len(columns)} columns): "
                f"{', '.join(columns)}"
            )
        lines.append(
            f"- tier {group.tier}, `{group.lead}`, `mean_all` with `tempo`, the labelled "
            f"with-`tempo` row "
            f"({len(part_b_columns(source='mean_all', lead=group.lead, with_tempo=True))} "
            f"columns): adds `tempo`."
        )
        lines.append(
            f"    - Members of `mean_all` and the group's arms: {', '.join(group.models)}."
        )
    if len(lengths) != 1:
        raise RuntimeError("Part B's arms do not have equal column counts")
    lines.append(
        f"- the `as_planned` row "
        f"({len(part_b_columns(source='mean_all', lead='d2', with_tempo=False, as_planned=True))} "
        "columns): "
        + ", ".join(part_b_columns(source="mean_all", lead="d2", with_tempo=False, as_planned=True))
    )
    lines += [
        "",
        "### Weather models chosen as `best_two`",
        "",
        markdown_table(frame=selection),
        "",
        *duplicate_pair_lines(selection=selection, columns=("tier", "lead")),
        "",
        (
            "### Scores (e), planned: midday MAE on normal winter weekdays, and the paired "
            "difference "
            "with RTE"
        ),
        "",
        (
            "**The question of Part B is answered from tier 2 only** (two years of history). Tier "
            "1 is "
            "shown below only as the effect of a short training history. Difference = our midday "
            "absolute "
            "error minus RTE's, per day, with a 95% ISO-week block bootstrap interval (2,000 "
            "resamples) "
            "over seed-averaged forecasts. A negative difference means our forecast is closer to "
            "the "
            "settled demand. Primary setting, unweighted, no `tempo`. The headline scope is "
            "`entsoe_days`: "
            "the days whose target and RTE's forecast both come from ENTSO-E, so our models and "
            "RTE meet "
            "the same target, in any year; scope `entsoe_2026` keeps 2026 only. Scope `all` adds "
            "days whose "
            "target is the corrected consolidated series, where an ENTSO-E hour is missing, and is "
            "secondary. "
            "The primary forecast, named before any result, is "
            f"`{PRIMARY_ARM}` of tier {primary.tier}, `{primary.lead}`: the unweighted mean of "
            f"{', '.join(primary.models)}, no `tempo`, trained from March 2024. These are simple "
            f"study "
            "forecasts, not Open Climate Fix's production forecasts."
        ),
        "",
        markdown_table(
            frame=scores.filter(
                (pl.col("tier") == 2)
                & (pl.col("scope") == "entsoe_days")
                & (pl.col("setting") == "primary")
                & (pl.col("weighting") == "unweighted")
                & (pl.col("variant") == "no_tempo")
            ).drop("scope", "setting", "weighting", "variant"),
            digits=3,
        ),
        "",
        "### Tier 1: the effect of a short training history (not an answer to the question)",
        "",
        markdown_table(
            frame=scores.filter(
                (pl.col("tier") == 1)
                & (pl.col("scope") == "entsoe_days")
                & (pl.col("setting") == "primary")
                & (pl.col("weighting") == "unweighted")
                & (pl.col("variant") == "no_tempo")
                & (pl.col("arm") == PRIMARY_ARM)
            ).drop("scope", "setting", "weighting", "variant"),
            digits=3,
        ),
        "",
        (
            "### The same scores under the second hyperparameter setting, the other scopes, "
            "recency "
            "weighting, and the original specification (`as_planned`)"
        ),
        "",
        markdown_table(
            frame=scores.filter(
                (pl.col("tier") == 2)
                & (
                    (pl.col("setting") == "sensitivity")
                    | (pl.col("scope") != "entsoe_days")
                    | (pl.col("weighting") == "recency")
                    | (pl.col("variant") != "no_tempo")
                )
            ),
            digits=3,
        ),
        "",
        "### Normal-day sensitivity to the first days of December 2026 (plan item 30)",
        "",
        (
            "Scope `entsoe_days`, tier 2, the primary arm. 6 December 2026 is a Sunday, so it is "
            "in no "
            "weekday set and the first row equals the headline row. The second row also leaves out "
            "1 to 5 "
            "December."
        ),
        "",
        markdown_table(frame=december_sensitivity(days=days), digits=3),
        "",
        (
            "### Verdicts across lead and setting, tier 2 (a conclusion against RTE needs `d1` and "
            "`d2` to agree)"
        ),
        "",
        (
            "Scope `entsoe_days`, on the days that both leads of a tier have scored. `best_two` is "
            "left out "
            "because its members differ by lead."
        ),
        "",
        markdown_table(frame=agreement.filter(pl.col("tier") == 2), digits=3),
        "",
        (
            "### Scores (f), planned: error on 7 and 8 December (actual minus forecast, GW, midday "
            "mean)"
        ),
        "",
        (
            "`rte_error_gw` is RTE's raw error and `rte_error_minus_normal_mean_gw` is RTE's error "
            "relative to its mean midday error on the ENTSO-E normal winter weekdays of the tier "
            "(`normal_n_days_entsoe` days); `error_minus_normal_mean_gw` is the same for our "
            "forecast. The columns `miss_vs_<set>_gw` and `rte_miss_vs_<set>_gw` give the miss "
            "relative to the mean error on three normal-day sets: `all` (every normal winter "
            "weekday that the tier scores, up to 4 December 2026; `n_days_all` days), `y2026` "
            "(the 2026 normal days up to 4 December), and "
            "`dec2026` (the December 2026 normal days up to 4 December). `n_days_<set>`, "
            "`bias_<set>_gw` (our forecast's mean error on the set), and `rte_bias_<set>_gw` give "
            "each set's day count and mean biases. No normal-day set holds 6 December 2026 or any "
            "later day. Quote both. The settled value of 7 December is a real-time estimate. "
            "Tier 2 only."
        ),
        "",
        *bias_reference_lines(monday=primary_monday),
        "",
        markdown_table(frame=shown_events, digits=2),
        "",
        (
            "No weather input stood out on 7 December: the arms of one tier lie within about the "
            "seed "
            "spread of each other, so the inputs are not ranked (`table_demand_b_ranking.csv` "
            "keeps the "
            "exploratory ranking)."
        ),
        "",
    ]
    if output_path(name="predictions_demand_b_quantiles.parquet").exists():
        coverage, pinball, event_positions = quantile_report(
            quantiles=pl.read_parquet(output_path(name="predictions_demand_b_quantiles.parquet")),
            truth=truth,
        )
        for name, table in (
            ("quantile_coverage", coverage),
            ("quantile_pinball", pinball),
            ("quantile_event_positions", event_positions),
        ):
            table.write_csv(output_path(name=f"table_demand_b_{name}.csv"))
        lines += [
            "### Probabilistic forecast: quantile XGBoost for the primary forecast",
            "",
            (
                "Coverage of the central 50% (25 to 75%) and 90% (5 to 95%) bands on normal winter "
                "weekdays:"
            ),
            "",
            markdown_table(frame=coverage, digits=3),
            "",
            "Mean pinball loss at each quantile on normal winter weekdays (GW):",
            "",
            markdown_table(frame=pinball, digits=3),
            "",
            (
                "Where the settled demand of 7 and 8 December falls in the forecast distribution "
                "(midday "
                "hours). The positions are printed only if the band's 90% coverage at the midday "
                "hours of the 2026 normal days "
                f"lies between {CALIBRATED_COVERAGE[0]} and {CALIBRATED_COVERAGE[1]}. The gate is "
                f"on the "
                "midday hours, the hours whose positions are printed, decided before the full run; "
                "the "
                "all-hours coverage in the table above is shown beside it. The midday row holds "
                "about "
                "225 hours from 45 days, so its sampling error (about 0.04) is close to the gate's "
                "width:"
            ),
            "",
            markdown_table(frame=event_positions, digits=2),
            "",
        ]
    residual_wide = residual_band(predictions=predictions, group=primary)
    if residual_wide.height:
        res_coverage, res_pinball, res_positions = band_report(wide=residual_wide, truth=truth)
        for name, table in (
            ("residual_band_coverage", res_coverage),
            ("residual_band_pinball", res_pinball),
            ("residual_band_event_positions", res_positions),
        ):
            table.write_csv(output_path(name=f"table_demand_b_{name}.csv"))
        lines += [
            "### Residual band for the primary forecast (added after review, post hoc)",
            "",
            (
                "The quantile model above does not reach its tails, so this band was added after "
                "review. "
                "It is the primary point forecast plus the quantiles of its own earlier "
                "out-of-sample "
                "residuals (actual minus forecast), with an expanding window: a scored month uses "
                "only "
                "residuals from earlier scored months, split by UTC hour group (night 22 to 5, "
                "morning 6 "
                "to 9, midday 10 to 14, afternoon 15 to 18, evening 19 to 21). A group with fewer "
                "than "
                f"{MIN_RESIDUALS} earlier residuals has no band. The band was not planned, so "
                f"treat its "
                "coverage as exploratory. Coverage of the central 50% and 90% bands:"
            ),
            "",
            markdown_table(frame=res_coverage, digits=3),
            "",
            "Mean pinball loss at each quantile on normal winter weekdays (GW):",
            "",
            markdown_table(frame=res_pinball, digits=3),
            "",
            (
                "Where the settled demand of 7 and 8 December falls in the residual band (midday "
                "hours), "
                "printed only if the 90% coverage at the midday hours of the 2026 normal days lies "
                "between "
                f"{CALIBRATED_COVERAGE[0]} and {CALIBRATED_COVERAGE[1]} (gate on midday, decided "
                f"before the "
                "full run; residual pool unchanged). Each month's residuals leave out the day "
                "before the "
                "month starts, because the forecast for the month's first day is issued at 08:00 "
                "UTC on "
                "that day. The bands rest on residuals measured against ENTSO-E's load of 2024 and "
                "2025. Compare this band with the quantile XGBoost on the 2026 rows "
                "only, because the all-hours rows of the two bands cover different hours:"
            ),
            "",
            markdown_table(frame=res_positions, digits=2),
            "",
        ]
    return lines


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------


def write_report(*, sections: dict[str, list[str]], inputs_path: Path) -> None:
    """Write `report_demand.md` from the parts' sections, keeping any part this run did not redo.

    Args:
        sections: The report lines of each part this run redid.
        inputs_path: The demand frame the run read, which the report names.
    """
    inputs_modified = datetime.fromtimestamp(inputs_path.stat().st_mtime, tz=UTC)
    for name, lines in sections.items():
        # Each part file names its own input frame, because the parts can come from different runs.
        (output_path(name=f"report_demand_part_{name}.md")).write_text(
            "\n".join([f"*Input frame of this part: `{inputs_path}`.*", "", *lines])
        )
    parts = []
    for name in ("a", "a_d2", "b"):
        path = output_path(name=f"report_demand_part_{name}.md")
        if path.exists():
            parts.append(path.read_text())
    header = [
        "# Demand forecasts for France, December 2026: fits and scores",
        "",
        (
            f"Input frame: `{inputs_path}` (modified {inputs_modified:%Y-%m-%d %H:%M} UTC). "
            "Target and RTE's forecast: see `report_demand_inputs.md`. Demand error is actual "
            "minus forecast. "
            "Midday means the hours starting 10 to 14 UTC. Every out-of-fold prediction is saved "
            "in "
            "`predictions_demand_a.parquet` and `predictions_demand_b.parquet`."
        ),
        "",
        (
            "**Limitation: the basis correction looks ahead.** The correction of the 2024 and 2025 "
            "target "
            "(consolidated load to ENTSO-E's load) was fitted on January to August 2026, so a "
            "model that scores "
            "January 2026 trained on a target whose correction used January 2026. What enters the "
            "target is the "
            "size of the gap between the two sources by hour and season, not the January 2026 "
            "load, so the effect "
            "is small. Real ENTSO-E data exist for 2024 and 2025, so a repeat of this forecast "
            "would need no "
            "correction."
        ),
        "",
    ]
    output_path(name="report_demand.md").write_text("\n".join(header) + "\n".join(parts))
    print(output_path(name="report_demand.md").read_text())


def check_inputs_fresh(*, path: Path, allow_stale: bool) -> None:
    """Raise unless `path` was built after the builder and the ENTSO-E reader were last edited.

    A full run must read a fresh build, so a frame written by an older builder cannot stand in
    silently (a missing `demand_corrected_gw` column, or the older ENTSO-E stamps).

    Args:
        path: The demand frame that `build_demand_inputs.py` wrote.
        allow_stale: Whether to skip the check (a smoke test of the fits).

    Raises:
        RuntimeError: If the frame is older than `build_demand_inputs.py` or `entsoe_check.py`.
    """
    if allow_stale:
        return
    here = Path(__file__).parent
    built = path.stat().st_mtime
    for source in ("build_demand_inputs.py", "entsoe_check.py", "france_demand_shared.py"):
        if (here / source).stat().st_mtime > built:
            raise RuntimeError(
                f"{path} is older than {source}: rebuild it with build_demand_inputs.py, or pass "
                "--allow-stale-inputs for a smoke test."
            )


def main() -> None:
    """Fit and score the requested parts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part", choices=("a", "b", "all"), default="all")
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument(
        "--part-a-d2",
        action="store_true",
        help=(
            "run only Part A at lead d2: refit the base variant's observed-weather models and "
            f"write {PART_A_D2_FILE}, or with --analyse-only rebuild the d2 tables from that file"
        ),
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=STUDY_DIR,
        help="where every output goes; a test run must not use the study's folder",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DEMAND_INPUTS_PATH,
        help="the demand frame that build_demand_inputs.py wrote",
    )
    parser.add_argument(
        "--allow-stale-inputs",
        action="store_true",
        help="skip the check that the demand frame is newer than the builder (smoke tests only)",
    )
    arguments = parser.parse_args()
    check_inputs_fresh(path=arguments.inputs, allow_stale=arguments.allow_stale_inputs)
    global OUTPUT_DIR  # noqa: PLW0603
    OUTPUT_DIR = arguments.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selftest()
    frame = prepare_frame(frame=read_demand_inputs(path=arguments.inputs))
    sections: dict[str, list[str]] = {}
    if arguments.part_a_d2:
        if not arguments.analyse_only:
            run_part_a(frame=frame, device=arguments.device, quick=arguments.quick, lead="d2")
        sections["a_d2"] = analyse_part_a_d2(frame=frame)
        write_report(sections=sections, inputs_path=arguments.inputs)
        return
    if arguments.part in ("a", "all"):
        if not arguments.analyse_only:
            run_part_a(frame=frame, device=arguments.device, quick=arguments.quick)
        sections["a"] = analyse_part_a(frame=frame)
    if arguments.part in ("b", "all"):
        if not arguments.analyse_only:
            run_part_b(frame=frame, device=arguments.device, quick=arguments.quick)
        sections["b"] = analyse_part_b(frame=frame)
    write_report(sections=sections, inputs_path=arguments.inputs)


if __name__ == "__main__":
    main()
