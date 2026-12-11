"""Build the hourly dataset and fit the weather-to-power XGBoost models for France's regions.

Run after `fetch_data.py`: `uv run python studies/france_dec_2026_misses/build_and_fit.py`.

The question: when a weather forecast misses, how many gigawatts of wind and solar output does the
miss move? Each XGBoost model maps one region's observed-like weather to that region's output of one
kind (wind or solar), as a fraction of the region's recent capacity. The observed-like weather is
satellite radiation (solar) and the IFS values that Open-Meteo's historical-forecast archive serves
(wind and temperature). The fitted model then reads each weather model's forecast made one day ahead
(`_previous_day1`) and gives the power that forecast implies.

Each forecast weather model is read two ways. The observation-trained way applies the model fitted
on observed-like weather, so a weather model's systematic bias counts as a miss. The self-trained
way fits a second XGBoost model on that weather model's own day-ahead forecasts, so the bias is
learnt away and only the day-to-day miss remains. The arm names end in `_own` for the self-trained
way.

Folds are leave-one-month-out (with 7 days purged on each side) for the 13 months from November
2025 to November 2026. The final fit trains on every hour before 1 December 2026 and predicts 1 to
10 December 2026. Every arm of one kind is scored on exactly the same hours.

Outputs, under the study's data folder: `hourly_actuals.parquet`, `weather_hourly.parquet`,
`predictions.parquet` (one row per region, kind, hour, arm, and stage), `features_used.csv`, and
`offset_scan.csv`.
"""

from datetime import UTC, date, datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
import xgboost as xgb
from fetch_data import INPUTS_DIR, MODELS, REGIONS, STUDY_DIR
from france_demand_shared import CONS_DEF_STAMP_SHIFT, MEASURED_COLUMNS, RTE_FORECAST_COLUMNS
from studies.sources import WEATHER_FOLDER

SEEDS: Final[tuple[int, ...]] = (0, 1)
HYPER_PARAMETERS: Final[dict] = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 1.0,
    "min_child_weight": 5,
    "tree_method": "hist",
    "n_jobs": 8,
}
"""`colsample_bytree` is 1, and every arm of one kind reads the same four columns."""

SOLAR_COLUMNS: Final[tuple[str, ...]] = (
    "shortwave_radiation",
    "temperature_2m",
    "hour",
    "day_of_year",
)
WIND_COLUMNS: Final[tuple[str, ...]] = ("wind_speed_100m", "temperature_2m", "hour", "day_of_year")
COLUMNS_BY_KIND: Final[dict[str, tuple[str, ...]]] = {"solar": SOLAR_COLUMNS, "wind": WIND_COLUMNS}
POWER_COLUMN: Final[dict[str, str]] = {"solar": "solaire", "wind": "eolien"}
FORECAST_SOURCES_BY_KIND: Final[dict[str, tuple[str, ...]]] = {
    "solar": MODELS,
    "wind": ("ecmwf_ifs025", "icon_eu"),
}
"""ARPEGE's day-ahead 100 m wind is missing before August 2026, so it is a solar arm only."""

FOLD_MONTHS: Final[tuple[date, ...]] = tuple(
    date(2025 + (10 + i) // 12, (10 + i) % 12 + 1, 1) for i in range(13)
)
"""November 2025 to November 2026."""
FINAL_TRAIN_END: Final[datetime] = datetime(2026, 12, 1)  # noqa: DTZ001 UTC
FINAL_TEST_END: Final[datetime] = datetime(2026, 12, 11)  # noqa: DTZ001 UTC
PURGE: Final[timedelta] = timedelta(days=7)
CAPACITY_WINDOW: Final[str] = "365d"
CAPACITY_QUANTILE: Final[float] = 0.995
MIN_CAPACITY_HOURS: Final[int] = 24 * 60
MIN_TRAIN_ROWS: Final[int] = 2000
MAX_RADIATION: Final[float] = 1100.0
"""Radiation above this value (W/m2) is impossible at the surface of France and is set to null."""
LABEL_OFFSET_HOURS: Final[dict[str, int]] = {"solar": 1, "wind": 0}
"""Hour label offsets. Radiation is a mean over the hour before its label
and wind is instantaneous."""


def read_power_files(*, national: bool) -> pl.DataFrame:
    """Read the cached eCO2mix files of one level, with the consolidated archive taking precedence.

    The measured columns of a consolidated file (`MEASURED_COLUMNS`) are moved 30 minutes earlier.
    RTE's forecast columns (`RTE_FORECAST_COLUMNS`) are on time in both archives and keep their
    stamps. The shift runs after all files are concatenated, so a row of one month's file and a row
    of the next month's file never collide in the deduplication.

    Args:
        national: True for the national files, False for the regional files.

    Returns:
        One row per stamp (and region), with the measured columns and, for the national level, the
        forecast columns.
    """
    frames = []
    for path in sorted((INPUTS_DIR / "eco2mix").glob("*.parquet")):
        if ("_national_" in path.name) != national:
            continue
        frame = pl.read_parquet(path)
        if not frame.width:
            continue
        frames.append(
            frame.with_columns(
                pl.col("date_heure")
                .cast(pl.String)
                .str.to_datetime(time_zone="UTC")
                .dt.replace_time_zone(None),
                # The regional files hold the string "-" for a missing value at one stamp.
                *[pl.col(name).cast(pl.Float64, strict=False) for name in MEASURED_COLUMNS],
                pl.lit(0 if "cons-def" in path.name else 1).alias("priority"),
            )
        )
    frame = pl.concat(frames, how="diagonal_relaxed")
    keys = ["date_heure"] if national else ["date_heure", "code_insee_region"]
    forecasts = [name for name in RTE_FORECAST_COLUMNS if name in frame.columns]
    measured = (
        frame.drop(forecasts)
        .filter(pl.any_horizontal(pl.col(name).is_not_null() for name in MEASURED_COLUMNS))
        .with_columns(
            date_heure=pl.when(pl.col("priority") == 0)
            .then(pl.col("date_heure") - CONS_DEF_STAMP_SHIFT)
            .otherwise(pl.col("date_heure"))
        )
        .sort([*keys, "priority"])
        .unique(subset=keys, keep="first", maintain_order=True)
    )
    if not forecasts:
        return measured
    forecast = (
        frame.select(*keys, *forecasts, "priority")
        .filter(pl.any_horizontal(pl.col(name).is_not_null() for name in forecasts))
        .sort([*keys, "priority"])
        .unique(subset=keys, keep="first", maintain_order=True)
        .drop("priority")
    )
    return measured.join(forecast, on=keys, how="full", coalesce=True).sort(keys)


def hourly_regional_power(*, regional: pl.DataFrame, label_offset_hours: int) -> pl.DataFrame:
    """Average the half-hourly regional power to hours.

    An hour's stamps get a label `offset` later.
    """
    return (
        regional.with_columns(
            time=pl.col("date_heure").dt.truncate("1h") + pl.duration(hours=label_offset_hours),
            code_insee_region=pl.col("code_insee_region").cast(pl.String),
        )
        .group_by("code_insee_region", "time")
        .agg(
            pl.col("eolien").mean(),
            pl.col("solaire").mean(),
            pl.col("consommation").mean(),
            pl.col("eolien").count().alias("n_stamps"),
        )
        .filter(pl.col("n_stamps") >= 2)
        .drop("n_stamps")
        .sort("code_insee_region", "time")
    )


def read_weather() -> pl.DataFrame:
    """Read every cached weather file into one long table keyed by source, region, and time."""
    frames = [
        pl.read_parquet(path) for path in sorted((INPUTS_DIR / WEATHER_FOLDER).glob("*.parquet"))
    ]
    return (
        pl.concat(frames)
        .filter(pl.col("source") != "era5")
        .unique(subset=["source", "region", "time"], keep="first")
        .with_columns(
            shortwave_radiation=pl.when(pl.col("shortwave_radiation") > MAX_RADIATION)
            .then(None)
            .otherwise(pl.col("shortwave_radiation").clip(lower_bound=0.0))
        )
        .with_columns(
            hour=pl.col("time").dt.hour().cast(pl.Float64),
            day_of_year=pl.col("time").dt.ordinal_day().cast(pl.Float64),
        )
    )


def observed_weather(*, weather: pl.DataFrame, kind: str) -> pl.DataFrame:
    """Return the observed-like weather of one kind, labelled as the source `observed`."""
    analysis = weather.filter(pl.col("source") == "analysis")
    if kind == "wind":
        return analysis.with_columns(source=pl.lit("observed"))
    satellite = weather.filter(pl.col("source") == "satellite_lsa_saf").select(
        "region", "time", "shortwave_radiation"
    )
    return (
        analysis.drop("shortwave_radiation")
        .join(satellite, on=["region", "time"], how="inner")
        .with_columns(source=pl.lit("observed"))
    )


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


def fit_models(*, train: pl.DataFrame, columns: tuple[str, ...]) -> list[xgb.XGBRegressor]:
    """Fit one XGBoost model per seed on `train`'s columns, targeting its `fraction` column."""
    models = []
    for seed in SEEDS:
        model = xgb.XGBRegressor(**HYPER_PARAMETERS, random_state=seed)
        model.fit(train.select(columns).to_numpy(), train["fraction"].to_numpy())
        models.append(model)
    return models


def predict_fraction(
    *, models: list[xgb.XGBRegressor], rows: pl.DataFrame, columns: tuple[str, ...]
) -> np.ndarray:
    """Average the models' predictions of the output fraction, clipped to 0 to 1.5."""
    matrix = rows.select(columns).to_numpy()
    return np.clip(np.mean([model.predict(matrix) for model in models], axis=0), 0.0, 1.5)


def run_stage(
    *,
    actuals: pl.DataFrame,
    weather: pl.DataFrame,
    kind: str,
    stage: str,
    fold: str,
    train_mask: pl.Expr,
    test_mask: pl.Expr,
    arms: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """Fit each region's models on `train_mask` rows, then predict `test_mask` rows for every arm.

    Training rows need only the kind's own columns. Test rows are the hours at which every arm has
    every column, so all arms are scored on the same hours.
    """
    columns = COLUMNS_BY_KIND[kind]
    forecast_sources = FORECAST_SOURCES_BY_KIND[kind]
    weather_by_source = {"observed": observed_weather(weather=weather, kind=kind)} | {
        source: weather.filter(pl.col("source") == source) for source in forecast_sources
    }
    out = []
    skipped: list[str] = []
    for region in REGIONS:
        region_actuals = actuals.filter((pl.col("region") == region) & (pl.col("kind") == kind))
        joined: dict[str, pl.DataFrame] = {}
        for source, frame in weather_by_source.items():
            joined[source] = (
                region_actuals.join(
                    frame.filter(pl.col("region") == region).drop("region", "source"),
                    on="time",
                    how="inner",
                )
                .drop_nulls(subset=list(columns))
                .with_columns(fraction=pl.col("power_mw") / pl.col("capacity"))
            )
        shared_hours = joined["observed"].select("time")
        for frame in joined.values():
            shared_hours = shared_hours.join(frame.select("time"), on="time", how="inner")
        test_hours = shared_hours.join(
            joined["observed"].filter(test_mask).select("time"), on="time", how="inner"
        )
        if test_hours.height == 0:
            skipped.append(region)
            continue
        if joined["observed"].filter(train_mask).height < MIN_TRAIN_ROWS:
            skipped.append(region)
            continue
        observed_models = fit_models(train=joined["observed"].filter(train_mask), columns=columns)
        for source, frame in joined.items():
            rows = frame.join(test_hours, on="time", how="inner").sort("time")
            variants = {source: observed_models}
            if source != "observed" and (arms is None or f"{source}_own" in arms):
                own_train = frame.filter(train_mask)
                variants[f"{source}_own"] = (
                    fit_models(train=own_train, columns=columns)
                    if own_train.height >= MIN_TRAIN_ROWS
                    else None
                )
            for arm, models in variants.items():
                if models is None or (arms is not None and arm not in arms):
                    continue
                fraction = predict_fraction(models=models, rows=rows, columns=columns)
                out.append(
                    rows.select("region", "kind", "time", "power_mw", "capacity").with_columns(
                        arm=pl.lit(arm),
                        stage=pl.lit(stage),
                        fold=pl.lit(fold),
                        pred_mw=pl.Series(fraction) * pl.col("capacity"),
                    )
                )
    if skipped:
        raise RuntimeError(f"{kind} {fold}: regions skipped: {skipped}")
    result = pl.concat(out)
    counts = result.group_by("arm").agg(pl.col("region").n_unique())
    if counts["region"].min() != len(REGIONS):
        raise RuntimeError(f"{kind} {fold}: an arm lacks regions:\n{counts}")
    return result


def fold_masks(*, month: date) -> tuple[pl.Expr, pl.Expr, str]:
    """Return the training mask, the test mask, and the fold name for one held-out month."""
    start = datetime(month.year, month.month, 1)  # noqa: DTZ001 UTC
    end = datetime(month.year + (month.month == 12), month.month % 12 + 1, 1)  # noqa: DTZ001 UTC
    train = (pl.col("time") < start - PURGE) | (pl.col("time") >= end + PURGE)
    test = (pl.col("time") >= start) & (pl.col("time") < end)
    return train, test, f"{month:%Y-%m}"


def scan_offset(*, regional: pl.DataFrame, weather: pl.DataFrame) -> pl.DataFrame:
    """Score both hour label offsets (0 and 1) for each kind, as evidence for `LABEL_OFFSET_HOURS`.

    Each kind is fitted with the observed arm only, on two held-out months. The table is reported
    and does not choose the offsets.
    """
    rows = []
    for offset in (0, 1):
        power = hourly_regional_power(regional=regional, label_offset_hours=offset)
        for kind in ("solar", "wind"):
            actuals = with_capacity(power=power, kind=kind)
            for month in (date(2025, 12, 1), date(2026, 3, 1)):
                train_mask, test_mask, fold = fold_masks(month=month)
                predictions = run_stage(
                    actuals=actuals,
                    weather=weather,
                    kind=kind,
                    stage="offset_scan",
                    fold=fold,
                    train_mask=train_mask,
                    test_mask=test_mask,
                    arms=("observed",),
                )
                error = (predictions["pred_mw"] - predictions["power_mw"]).abs().sum()
                rows.append(
                    {
                        "offset_hours": offset,
                        "kind": kind,
                        "month": fold,
                        "mae_share_of_capacity": error / predictions["capacity"].sum(),  # ty: ignore[unsupported-operator]
                    }
                )
    return pl.DataFrame(rows)


def main() -> None:
    """Build the dataset, scan the offset, run the folds and the final fit, and save everything."""
    regional = read_power_files(national=False)
    weather = read_weather()
    weather.write_parquet(STUDY_DIR / "weather_hourly.parquet")

    scan = scan_offset(regional=regional, weather=weather)
    scan.write_csv(STUDY_DIR / "offset_scan.csv")
    print(scan)
    print("Label offsets used (hours):", LABEL_OFFSET_HOURS)

    actuals = pl.concat(
        [
            with_capacity(
                power=hourly_regional_power(
                    regional=regional, label_offset_hours=LABEL_OFFSET_HOURS[kind]
                ),
                kind=kind,
            )
            for kind in ("solar", "wind")
        ]
    )
    actuals.write_parquet(STUDY_DIR / "hourly_actuals.parquet")
    hourly_regional_power(regional=regional, label_offset_hours=0).rename(
        {"code_insee_region": "region"}
    ).select("region", "time", "consommation").write_parquet(
        STUDY_DIR / "hourly_demand_regional.parquet"
    )

    results = []
    for kind in ("solar", "wind"):
        for month in FOLD_MONTHS:
            train_mask, test_mask, fold = fold_masks(month=month)
            results.append(
                run_stage(
                    actuals=actuals,
                    weather=weather,
                    kind=kind,
                    stage="leave_one_month_out",
                    fold=fold,
                    train_mask=train_mask,
                    test_mask=test_mask,
                )
            )
            print(kind, fold, flush=True)
        results.append(
            run_stage(
                actuals=actuals,
                weather=weather,
                kind=kind,
                stage="final",
                fold="2026-12",
                train_mask=pl.col("time") < FINAL_TRAIN_END,
                test_mask=(pl.col("time") >= FINAL_TRAIN_END) & (pl.col("time") < FINAL_TEST_END),
            )
        )
    predictions = pl.concat([frame for frame in results if frame.height])
    predictions.write_parquet(STUDY_DIR / "predictions.parquet")
    pl.DataFrame(
        [
            {"kind": kind, "columns": ", ".join(columns), "n_columns": len(columns)}
            for kind, columns in COLUMNS_BY_KIND.items()
        ]
    ).write_csv(STUDY_DIR / "features_used.csv")
    print(predictions.group_by("stage", "kind", "arm").len().sort("stage", "kind", "arm"))
    print("Written at", datetime.now(UTC).isoformat())


if __name__ == "__main__":
    main()
