"""Names, XGBoost settings, scoring helpers, and report helpers that the demand and solar scripts share.

The scripts that import this module are `build_demand_inputs.py`, `fit_demand.py`, and
`fit_solar.py`. Run them with the study's folder on `PYTHONPATH`, as the other scripts of the study
are run.

Conventions used by every script of the demand and solar parts:

- Times are naive UTC. A demand row is labelled by the start of its hour, because ENTSO-E's load is
  the mean of the four quarter-hours that start in that hour.
- Day D is the Paris calendar day. The forecast issue time of day D is 08:00 UTC on D minus 1.
- Demand error is actual minus forecast, and solar error is forecast minus actual, as in
  `entsoe_check.py`.
- "Midday" is the hours that start 10:00 to 14:00 UTC inclusive, five hours, as in `entsoe_check.py`.
"""

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, TypedDict

import numpy as np
import polars as pl
import xgboost as xgb
from fetch_data import INPUTS_DIR, STUDY_DIR
from studies.cross_validation import SENSITIVITY_HYPER_PARAMETERS

DEMAND_INPUTS_PATH: Final[Path] = STUDY_DIR / "demand_inputs.parquet"
"""The hourly national frame that `build_demand_inputs.py` writes and the fit scripts read."""
DEMAND_INPUTS_REPORT_PATH: Final[Path] = STUDY_DIR / "report_demand_inputs.md"

CONS_DEF_STAMP_SHIFT: Final[timedelta] = timedelta(minutes=30)
"""The consolidated (`cons-def`) eCO2mix half-hourly stamps run 30 minutes late: national solar
against ENTSO-E correlates at 0.989 unshifted and 0.996 with the stamps moved 30 minutes earlier
(March to August 2026). The real-time (`tr`) files are correct as they stand."""

MEASURED_COLUMNS: Final[tuple[str, ...]] = ("consommation", "eolien", "solaire")
"""The measured columns of the national eCO2mix files, the ones whose consolidated stamps run late."""
RTE_FORECAST_COLUMNS: Final[tuple[str, ...]] = ("prevision_j1", "prevision_j")
"""RTE's forecast columns in the national eCO2mix files. Their stamps are on time in the consolidated
archive too: `prevision_j1` against ENTSO-E's day-ahead load has a mean absolute error of 0.19 GW
unshifted and 0.89 GW shifted 30 minutes earlier (January to August 2026)."""


def shift_cons_def_stamps(*, stamps: pl.Expr, file_name: str) -> pl.Expr:
    """Move a consolidated eCO2mix file's stamps 30 minutes earlier, and leave a real-time file's.

    The shift applies to the measured columns (`MEASURED_COLUMNS`) only. RTE's forecast columns
    (`RTE_FORECAST_COLUMNS`) are on time, so a reader of those columns uses the unshifted stamps.
    Every reader of the eCO2mix files calls this before it truncates stamps to hours, so the one
    rule lives in one place.

    Args:
        stamps: The stamp expression, as a timezone-naive UTC datetime.
        file_name: The file's name, which contains `cons-def` for a consolidated file.

    Returns:
        The corrected stamp expression.
    """
    return stamps - CONS_DEF_STAMP_SHIFT if "cons-def" in file_name else stamps


MIDDAY_HOURS: Final[tuple[int, int]] = (10, 14)
EVENT_DATES: Final[tuple[date, date]] = (date(2026, 12, 7), date(2026, 12, 8))
"""Monday 7 and Tuesday 8 December 2026, the two event days."""
ISSUE_HOUR_UTC: Final[int] = 8
"""RTE's day-ahead forecast is assumed issued at 08:00 UTC on the day before day D."""
GW: Final[float] = 1000.0

LeadType = Literal["d1", "d2"]
LEADS: Final[tuple[LeadType, ...]] = ("d1", "d2")
"""`d1` is Open-Meteo's `_previous_day1` run, and `d2` is its `_previous_day2` run."""
PREVIOUS_RUN_SUFFIX: Final[dict[str, str]] = {"d1": "_previous_day1", "d2": "_previous_day2"}

ORIGINAL_MODELS: Final[tuple[str, ...]] = (
    "ecmwf_ifs025",
    "icon_eu",
    "meteofrance_arpege_europe",
)
"""Weather models with day-ahead forecasts from 25 January 2024."""
EXTRA_MODELS: Final[tuple[str, ...]] = (
    "meteofrance_arome_france",
    "ecmwf_aifs025_single",
    "gfs_seamless",
    "ukmo_global_deterministic_10km",
    "knmi_harmonie_arome_europe",
)
"""Weather models with day-ahead forecasts from 1 November 2025. ICON-D2 is left out of the demand
part, because its domain misses Bretagne and part of Occitanie."""
DEMAND_MODELS: Final[tuple[str, ...]] = ORIGINAL_MODELS + EXTRA_MODELS
METEO_FRANCE_PAIR: Final[tuple[str, str]] = (
    "meteofrance_arpege_europe",
    "meteofrance_arome_france",
)
IFS_WITH_ICON_EU: Final[tuple[str, str]] = ("ecmwf_ifs025", "icon_eu")
MODEL_LABELS: Final[dict[str, str]] = {
    "ecmwf_ifs025": "ECMWF IFS",
    "icon_eu": "ICON-EU",
    "meteofrance_arpege_europe": "ARPEGE",
    "meteofrance_arome_france": "AROME",
    "ecmwf_aifs025_single": "AIFS",
    "gfs_seamless": "GFS",
    "ukmo_global_deterministic_10km": "UKMO",
    "knmi_harmonie_arome_europe": "HARMONIE",
}

WEATHER_VARIABLES: Final[tuple[str, ...]] = (
    "temperature",
    "temperature_24h",
    "temperature_72h",
    "radiation",
)
"""The four weather columns of every arm, in the order every arm's column tuple holds them."""
WeightingType = Literal["pop", "cons"]


def forecast_column(
    *, lead: str, source: str, variable: str, weighting: WeightingType = "pop"
) -> str:
    """Return the name of one weather column of `demand_inputs.parquet`.

    Args:
        lead: `d1`, `d2`, or `obs` (measured weather).
        source: A weather model's Open-Meteo name, a combination name, or `observed`.
        variable: One of `WEATHER_VARIABLES`.
        weighting: `pop` for population weights, `cons` for winter-consumption weights.

    Returns:
        The column name.
    """
    suffix = "_cw" if weighting == "cons" else ""
    if source == "observed":
        return f"{variable}{suffix}"
    return f"{lead}__{source}__{variable}{suffix}"


def weather_columns(
    *,
    temperature_source: str,
    radiation_source: str,
    lead: str,
    weighting: WeightingType = "pop",
) -> tuple[str, str, str, str]:
    """Return the four weather columns of an arm: temperature, its two trailing means, radiation.

    Args:
        temperature_source: Where `temperature`, `temperature_24h`, and `temperature_72h` come from.
        radiation_source: Where `radiation` comes from.
        lead: `d1` or `d2`, used for any source that is not `observed`.
        weighting: The regional weights of the national mean.

    Returns:
        A tuple of exactly four column names, in the order of `WEATHER_VARIABLES`.
    """
    names = tuple(
        forecast_column(
            lead=lead,
            source=temperature_source if variable != "radiation" else radiation_source,
            variable=variable,
            weighting=weighting,
        )
        for variable in WEATHER_VARIABLES
    )
    if len(names) != len(WEATHER_VARIABLES):
        raise RuntimeError("An arm's weather columns must have a fixed length.")
    return names  # ty: ignore[invalid-explicit-return]


class Setting(TypedDict):
    """One XGBoost hyperparameter setting."""

    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    min_child_weight: float
    reg_lambda: float


PRIMARY_SETTING: Final[Setting] = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "min_child_weight": 5.0,
    "reg_lambda": 1.0,
}
"""The plan's setting: 300 trees, depth 5, learning rate 0.05, row subsampling 0.8."""
SENSITIVITY_SETTING: Final[Setting] = {
    "n_estimators": SENSITIVITY_HYPER_PARAMETERS["num_boost_round"],
    "max_depth": SENSITIVITY_HYPER_PARAMETERS["max_depth"],
    "learning_rate": SENSITIVITY_HYPER_PARAMETERS["learning_rate"],
    "subsample": SENSITIVITY_HYPER_PARAMETERS["subsample"],
    "min_child_weight": SENSITIVITY_HYPER_PARAMETERS["min_child_weight"],
    "reg_lambda": SENSITIVITY_HYPER_PARAMETERS["reg_lambda"],
}
"""`studies.cross_validation.SENSITIVITY_HYPER_PARAMETERS`, the second setting of every planned
contrast."""
SETTINGS: Final[dict[str, Setting]] = {
    "primary": PRIMARY_SETTING,
    "sensitivity": SENSITIVITY_SETTING,
}
SEEDS: Final[tuple[int, ...]] = (0, 1)
QUANTILE_LEVELS: Final[tuple[float, ...]] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
N_RESAMPLES: Final[int] = 2000
BOOTSTRAP_SEED: Final[int] = 20261210


def make_regressor(
    *,
    setting: Setting,
    seed: int,
    device: str,
    quantile_levels: Sequence[float] | None = None,
) -> xgb.XGBRegressor:
    """Build one XGBoost regressor with `colsample_bytree` 1 and one thread of CPU work.

    Args:
        setting: The hyperparameter setting.
        seed: The seed, which changes only the row subsampling.
        device: `cuda` or `cpu`. Keep one device throughout a planned contrast.
        quantile_levels: If given, the regressor fits all these quantiles at once.

    Returns:
        An unfitted regressor.
    """
    extra: dict[str, object] = {}
    if quantile_levels is not None:
        extra = {"objective": "reg:quantileerror", "quantile_alpha": np.array(quantile_levels)}
    return xgb.XGBRegressor(
        **setting,
        colsample_bytree=1.0,
        tree_method="hist",
        device=device,
        n_jobs=1,
        random_state=seed,
        **extra,
    )


def markdown_table(*, frame: pl.DataFrame, digits: int = 2) -> str:
    """Render a Polars frame as a Markdown table, rounding floats to `digits` places.

    Args:
        frame: The frame to render.
        digits: Decimal places for float columns.

    Returns:
        The Markdown table, with a header row, a separator row, and one line per row.
    """
    if frame.width == 0:
        return "(no columns)"

    def cell(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return "nan" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value).replace("|", "/")

    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "|" + "|".join("---" for _ in frame.columns) + "|",
    ]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.iter_rows()]
    return "\n".join(lines)


def iso_week_key(*, dates: pl.Series) -> np.ndarray:
    """Return `iso_year * 100 + iso_week` for each date, the block key of the bootstrap."""
    return (dates.dt.iso_year().cast(pl.Int64) * 100 + dates.dt.week().cast(pl.Int64)).to_numpy()


class WeekBootstrap(TypedDict):
    """A paired difference of means with its ISO-week block bootstrap interval."""

    mean: float
    low: float
    high: float
    n_days: int
    n_weeks: int
    significant: bool


def iso_week_bootstrap(
    *,
    values: np.ndarray,
    weeks: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> WeekBootstrap:
    """Bootstrap the mean of per-day `values`, resampling whole ISO weeks with replacement.

    `studies.bootstrap` resamples calendar months and fitting seeds, which suits month-block folds.
    The expanding-window demand forecasts have one seed-averaged forecast per day, and the plan asks
    for ISO-week blocks, so this function resamples weeks of days.

    Args:
        values: One number per day, such as the day's midday absolute error of a forecast minus
            RTE's. Days with a NaN are dropped.
        weeks: The ISO-week key of each day, from `iso_week_key`.
        n_resamples: The number of resamples.
        seed: The generator seed.

    Returns:
        The mean, the 2.5th and 97.5th percentiles of the resampled means, and the counts.
    """
    keep = ~np.isnan(values)
    values, weeks = values[keep], weeks[keep]
    unique_weeks, inverse = np.unique(weeks, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(np.float64)
    if len(unique_weeks) < 2:
        return {
            "mean": float(values.mean()) if len(values) else float("nan"),
            "low": float("nan"),
            "high": float("nan"),
            "n_days": len(values),
            "n_weeks": len(unique_weeks),
            "significant": False,
        }
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(unique_weeks), size=(n_resamples, len(unique_weeks)))
    resampled = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {
        "mean": float(values.mean()),
        "low": float(low),
        "high": float(high),
        "n_days": len(values),
        "n_weeks": len(unique_weeks),
        "significant": bool(low > 0 or high < 0),
    }


def percentile_among(*, normal: np.ndarray, value: float) -> float:
    """Return the percentage of `normal` values at or below `value`."""
    normal = normal[~np.isnan(normal)]
    return float(100.0 * np.mean(normal <= value)) if len(normal) else float("nan")


def pinball_loss(*, actual: np.ndarray, predicted: np.ndarray, level: float) -> np.ndarray:
    """Return the pinball (quantile) loss of each prediction at one quantile level."""
    difference = actual - predicted
    return np.maximum(level * difference, (level - 1.0) * difference)


def midday_mask(*, hours: pl.Expr | None = None) -> pl.Expr:
    """Return the expression that is true on the hours starting 10:00 to 14:00 UTC."""
    hour = hours if hours is not None else pl.col("time").dt.hour()
    return hour.is_between(*MIDDAY_HOURS)


def read_demand_inputs(*, path: Path = DEMAND_INPUTS_PATH) -> pl.DataFrame:
    """Read the demand frame, stopping with a clear message if it has not been built.

    Prints the path and the file's modification time, so a log names the frame that was read.

    Args:
        path: The frame's file; `build_demand_inputs.py --output-dir X` writes it to `X`.

    Returns:
        The hourly national frame.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run build_demand_inputs.py first, after "
            "fetch_more.py --part all has written station_temperature_history.parquet and the "
            "weather_day2_temp folder."
        )
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    print(f"Reading {path}, modified {modified:%Y-%m-%d %H:%M} UTC.", flush=True)
    return pl.read_parquet(path).sort("time")


__all__ = [
    "BOOTSTRAP_SEED",
    "DEMAND_INPUTS_PATH",
    "DEMAND_MODELS",
    "EVENT_DATES",
    "INPUTS_DIR",
    "STUDY_DIR",
    "WEATHER_VARIABLES",
]
