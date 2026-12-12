"""Experiment 778: interpolate one ENS run's regional members in time, variable by variable.

The order of work is fixed by the plan: for each member, take the population-weighted regional
value at each 3-hourly stamp; interpolate in time to half-hours; average the two half-hours of each
target hour; and only then take the ensemble mean and the member spread. No value is held flat
across a 3-hour window, and nothing is interpolated linearly. Each variable's rule is in
`CountrySettings.ens_interpolation`:

- `pchip_at_stamp` (2 m temperature, 2 m dew point, 925 hPa temperature, the two 10 m wind
  components): SciPy's `PchipInterpolator` through the stamps, evaluated at each half-hour's
  midpoint. A PCHIP cannot overshoot between stamps, so a temperature stays within the range of its
  two neighbouring stamps.
- `short_wave_window` (short-wave radiation, the mean over the 3 h ending at the stamp):
  production's `ml_core.features._radiation._resample_radiation`, called unchanged at each series'
  population-weighted centre. Each half-hour is a mean over the half-hour, and the six half-hours of
  a window average back to the window's value.
- `pchip_at_window_midpoint` (long-wave radiation and precipitation, both window means): the same
  production function's long-wave path, which fits a PCHIP through the window means placed at the
  window midpoints (stamp minus 1.5 h) and holds the end anchors' values beyond the first and last
  midpoints. Precipitation is passed through that path under the long-wave column name, then
  clipped at zero.

Wind speed is derived per member from the interpolated components, and the 925 hPa minus 2 m
temperature per member from the interpolated temperatures, before the hourly averaging. The
averaged variables have no value at lead 0, so the first half-hours of a run come from the window
ending at lead 3 h.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import xarray as xr
from e00778_settings import CountrySettings
from ml_core.features._radiation import LONG_WAVE, SHORT_WAVE, _resample_radiation
from scipy.interpolate import PchipInterpolator

SECONDS_PER_HOUR: Final[float] = 3600.0
HALF_HOURS_PER_HOUR: Final[int] = 2
DERIVED_INVERSION: Final[str] = "t925_minus_t2m"
DERIVED_WIND_SPEED: Final[str] = "wind_speed_10m"
INVERSION_INPUTS: Final[tuple[str, str]] = ("temperature_925hpa", "temperature_2m")


def store_init(*, store: Path) -> datetime:
    """Return the run of a store named `YYYY-MM-DDTHH.zarr`."""
    return datetime.strptime(store.name.removesuffix(".zarr"), "%Y-%m-%dT%H")  # noqa: DTZ007 - naive UTC


def ens_column_names(*, settings: CountrySettings) -> list[str]:
    """Return the variable names of the hourly ENS table, the derived columns last."""
    return [*settings.ens_variables, DERIVED_INVERSION, DERIVED_WIND_SPEED]


def regional_stamps(
    *, store: Path, settings: CountrySettings, matrix: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the leads and each variable's population-weighted value per stamp, member, series.

    Args:
        store: The run's Zarr store.
        settings: The country settings.
        matrix: The (cells, series) weight matrix.

    Returns:
        The leads in hours, and per variable an array of shape (leads, members, series).
        Precipitation is converted to mm/h. The window variables' lead-0 value is NaN.

    Raises:
        RuntimeError: If the store's leads are not 0 to `ens_max_lead_hours` every
            `ens_step_hours`.
    """
    with xr.open_zarr(store, consolidated=False, chunks=None) as dataset:
        leads = (dataset["lead_time"].to_numpy() // np.timedelta64(1, "h")).astype(int)
        expected = np.arange(0, settings.ens_max_lead_hours + 1, settings.ens_step_hours)
        if not np.array_equal(leads, expected):
            msg = f"{store.name}: leads {leads} differ from {expected}"
            raise RuntimeError(msg)
        regional: dict[str, np.ndarray] = {}
        for variable in settings.ens_variables:
            values = dataset[variable].to_numpy().astype(np.float64)
            n_lead, n_member = values.shape[:2]
            reduced = values.reshape(n_lead, n_member, -1) @ matrix
            if variable == settings.precipitation_variable:
                reduced *= SECONDS_PER_HOUR
            regional[variable] = reduced
    return leads, regional


def half_hour_ends(*, settings: CountrySettings) -> np.ndarray:
    """Return the ends, in hours after the run, of the half-hours from 0.5 h to the last lead."""
    count = settings.ens_max_lead_hours * HALF_HOURS_PER_HOUR
    return np.arange(1, count + 1) / HALF_HOURS_PER_HOUR


def _window_variable(
    *,
    values: np.ndarray,
    leads: np.ndarray,
    init: datetime,
    column: str,
    centres: pl.DataFrame,
) -> np.ndarray:
    """Interpolate one window-mean variable with production's `_resample_radiation`.

    Args:
        values: Shape (leads, members, series), lead 0 ignored.
        leads: The leads in hours.
        init: The run, naive UTC.
        column: `SHORT_WAVE` or `LONG_WAVE`, the production path to use.
        centres: Columns `time_series_id` (the series' position), `latitude`, `longitude`.

    Returns:
        Shape (half-hours, members, series), the half-hours ending 0.5 h to the last lead.

    Raises:
        RuntimeError: If the production function does not return every half-hour.
    """
    n_lead, n_member, n_series = values.shape
    init_utc = init.replace(tzinfo=UTC)
    stamps = np.datetime64(init, "us") + leads[1:].astype("timedelta64[h]")
    native = pl.DataFrame(
        {
            "nwp_init_time": [init_utc] * ((n_lead - 1) * n_member * n_series),
            "valid_time": np.repeat(stamps, n_member * n_series),
            "ensemble_member": np.tile(np.repeat(np.arange(n_member), n_series), n_lead - 1),
            "time_series_id": np.tile(np.arange(n_series), (n_lead - 1) * n_member),
            column: values[1:].ravel().astype(np.float32),
        }
    ).with_columns(
        nwp_init_time=pl.col("nwp_init_time").cast(pl.Datetime("us", "UTC")),
        valid_time=pl.col("valid_time").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"),
        **{column: pl.col(column).fill_nan(None)},
    )
    half = (
        _resample_radiation(
            native=native.lazy(),
            group_cols=["nwp_init_time", "time_series_id", "ensemble_member"],
            solar_coordinates=centres.lazy() if column == SHORT_WAVE else None,
        )
        .sort("valid_time", "ensemble_member", "time_series_id")
        .collect()
    )
    n_half = (int(leads[-1]) - int(leads[0])) * HALF_HOURS_PER_HOUR
    if half.height != n_half * n_member * n_series:
        msg = f"{init}: {column} gave {half.height} rows, not {n_half * n_member * n_series}"
        raise RuntimeError(msg)
    return half[column].cast(pl.Float64).to_numpy().reshape(n_half, n_member, n_series)


def interpolate_half_hours(
    *,
    leads: np.ndarray,
    regional: dict[str, np.ndarray],
    init: datetime,
    settings: CountrySettings,
    centres: pl.DataFrame,
) -> dict[str, np.ndarray]:
    """Interpolate every variable to half-hours and derive the inversion and wind speed per member.

    Args:
        leads: The leads in hours.
        regional: The output of `regional_stamps`.
        init: The run, naive UTC.
        settings: The country settings.
        centres: Columns `time_series_id` (the series' position in `settings.series_ids`),
            `latitude`, and `longitude`: each series' population-weighted centre.

    Returns:
        Per variable of `ens_column_names`, shape (half-hours, members, series), the half-hours
        ending at `half_hour_ends`. A value is the half-hour's mean for the window variables and
        the value at the half-hour's midpoint for the others.

    Raises:
        ValueError: If a variable has no rule.
    """
    midpoints = half_hour_ends(settings=settings) - 0.5 / HALF_HOURS_PER_HOUR
    half: dict[str, np.ndarray] = {}
    for variable, values in regional.items():
        rule = settings.ens_interpolation.get(variable)
        if rule == "pchip_at_stamp":
            half[variable] = PchipInterpolator(leads, values, axis=0)(midpoints)
        elif rule == "short_wave_window":
            half[variable] = _window_variable(
                values=values, leads=leads, init=init, column=SHORT_WAVE, centres=centres
            )
        elif rule == "pchip_at_window_midpoint":
            half[variable] = _window_variable(
                values=values, leads=leads, init=init, column=LONG_WAVE, centres=centres
            )
        else:
            msg = f"{variable} has no interpolation rule"
            raise ValueError(msg)
        if variable in settings.ens_clipped_at_zero:
            half[variable] = np.clip(half[variable], 0.0, None)
    upper, lower = INVERSION_INPUTS
    half[DERIVED_INVERSION] = half[upper] - half[lower]
    eastward, northward = settings.wind_components
    half[DERIVED_WIND_SPEED] = np.hypot(half[eastward], half[northward])
    return half


def hourly_members(*, half: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Average the two half-hours of each hour; shape (hours, members, series) per variable."""
    return {
        variable: values.reshape(-1, HALF_HOURS_PER_HOUR, *values.shape[1:]).mean(axis=1)
        for variable, values in half.items()
    }


def series_centres(*, settings: CountrySettings, weights: pl.DataFrame) -> pl.DataFrame:
    """Return each series' population-weighted centre, keyed by its position in `series_ids`.

    Args:
        settings: The country settings.
        weights: The `cell_weights.parquet` layout.

    Returns:
        Columns `time_series_id` (Int64), `latitude`, `longitude` (degrees).
    """
    centres = weights.group_by("series_id").agg(
        latitude=(pl.col("latitude") * pl.col("weight")).sum(),
        longitude=(pl.col("longitude") * pl.col("weight")).sum(),
    )
    order = pl.DataFrame(
        {"series_id": list(settings.series_ids), "time_series_id": range(len(settings.series_ids))}
    )
    return order.join(centres, on="series_id", how="left").select(
        "time_series_id", "latitude", "longitude"
    )


def reduce_run(
    *, store: Path, settings: CountrySettings, matrix: np.ndarray, centres: pl.DataFrame
) -> pl.DataFrame:
    """Reduce one ENS run to hourly population-weighted means and spreads per series.

    Args:
        store: The run's Zarr store.
        settings: The country settings.
        matrix: The (cells, series) weight matrix.
        centres: The output of `series_centres`.

    Returns:
        One row per series and hourly valid time (labelled by the start of the hour), leads 0 to
        `ens_max_lead_hours - 1`, with `<variable>_mean` and `<variable>_spread` (the standard
        deviation across members, `ddof=0`) as Float32.
    """
    init = store_init(store=store)
    leads, regional = regional_stamps(store=store, settings=settings, matrix=matrix)
    half = interpolate_half_hours(
        leads=leads, regional=regional, init=init, settings=settings, centres=centres
    )
    hourly = hourly_members(half=half)
    hours = np.arange(settings.ens_max_lead_hours)
    n_series = matrix.shape[1]
    columns: dict[str, np.ndarray] = {}
    for variable in ens_column_names(settings=settings):
        values = hourly[variable]
        columns[f"{variable}_mean"] = values.mean(axis=1).astype(np.float32).ravel()
        columns[f"{variable}_spread"] = values.std(axis=1).astype(np.float32).ravel()
    return pl.DataFrame(
        {
            "init_time": np.full(len(hours) * n_series, np.datetime64(init, "us")),
            "valid_time": np.repeat(
                np.datetime64(init, "us") + hours.astype("timedelta64[h]"), n_series
            ),
            "lead_hours": np.repeat(hours, n_series).astype(np.int16),
            "series_id": np.tile(np.array(settings.series_ids), len(hours)),
            **columns,
        }
    )
