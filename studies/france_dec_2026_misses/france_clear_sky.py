"""Clear-sky irradiance and the clearness index at the 12 French region points.

Shared by `fit_demand_d6.py` (the `clearness` variant) and `explain_demand_d7_satellite.py` (each
region's midday clearness on 7 December 2026).
"""

from typing import Final

import numpy as np
import polars as pl
import pvlib
from fetch_data import REGIONS

CLEAR_SKY_SUBSAMPLES: Final[int] = 12
"""Clear-sky irradiance is computed every 5 minutes, so an hour has 12 samples."""
CLEAR_SKY_STEP_MINUTES: Final[int] = 60 // CLEAR_SKY_SUBSAMPLES
NIGHT_CLEAR_SKY_W_M2: Final[float] = 20.0
"""Where the national clear-sky mean is below this, `clearness_index` writes `NIGHT_CLEARNESS`."""
NIGHT_CLEARNESS: Final[float] = -1.0
"""The night value of the clearness index: one tree split separates it from day, a null would drop
the row, and a zero would read as heavy overcast."""
MAX_CLEARNESS: Final[float] = 1.5


def clear_sky_hour_mean(*, labels: pl.Series, latitude: float, longitude: float) -> np.ndarray:
    """Return the Ineichen-Perez clear-sky global horizontal irradiance averaged over each hour.

    SARAH-3's hourly radiation is the mean of the hour *ending* at its label, so each value here
    averages the 12 five-minute samples at the midpoints of the five-minute slots in the hour
    before the label. The clear-sky model is pvlib's Ineichen-Perez, with the monthly
    climatology of the Linke turbidity (`lookup_linke_turbidity`) and the altitude from
    `lookup_altitude` at the point.

    Args:
        labels: The hour-ending labels, as a UTC datetime series.
        latitude: Degrees north.
        longitude: Degrees east.

    Returns:
        One mean in W/m2 per label, zero when the sun is below the horizon throughout the hour.
    """
    offsets = (np.arange(CLEAR_SKY_SUBSAMPLES) + 0.5) * CLEAR_SKY_STEP_MINUTES - 60.0
    stamps = labels.to_numpy().astype("datetime64[ns]")[:, None] + (offsets * 60.0 * 1e9).astype(
        "timedelta64[ns]"
    )
    position = pvlib.solarposition.get_solarposition(
        time=stamps.ravel(), latitude=latitude, longitude=longitude
    )
    altitude = float(pvlib.location.lookup_altitude(latitude=latitude, longitude=longitude))
    turbidity = pvlib.clearsky.lookup_linke_turbidity(
        time=position.index, latitude=latitude, longitude=longitude
    )
    absolute_airmass = pvlib.atmosphere.get_absolute_airmass(
        airmass_relative=pvlib.atmosphere.get_relative_airmass(position["apparent_zenith"]),
        pressure=pvlib.atmosphere.alt2pres(altitude),
    )
    clear = pvlib.clearsky.ineichen(
        apparent_zenith=position["apparent_zenith"],
        airmass_absolute=absolute_airmass,
        linke_turbidity=turbidity,
        altitude=altitude,
        dni_extra=pvlib.irradiance.get_extra_radiation(position.index),
    )
    ghi = np.nan_to_num(clear["ghi"].to_numpy(), nan=0.0)
    return ghi.reshape(len(labels), CLEAR_SKY_SUBSAMPLES).mean(axis=1)


def region_clear_sky(*, labels: pl.Series) -> pl.DataFrame:
    """Return the hourly clear-sky irradiance at the 12 region points of `fetch_data.REGIONS`.

    Args:
        labels: The hour-ending labels, as a UTC datetime series.

    Returns:
        Columns `region`, `time` (the label), and `clear_sky_w_m2`, one row per region and label.
    """
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "region": pl.Series([code] * labels.len()),
                    "time": labels,
                    "clear_sky_w_m2": clear_sky_hour_mean(
                        labels=labels, latitude=latitude, longitude=longitude
                    ),
                }
            )
            for code, (_, latitude, longitude) in REGIONS.items()
        ]
    )


def clearness_index(*, measured: np.ndarray, clear_sky: np.ndarray) -> np.ndarray:
    """Return measured over clear-sky irradiance, clipped to [0, `MAX_CLEARNESS`].

    Args:
        measured: Measured irradiance in W/m2 (NaN where missing).
        clear_sky: Clear-sky irradiance in W/m2 on the same weights and hours.

    Returns:
        The ratio; `NIGHT_CLEARNESS` where `clear_sky` is below `NIGHT_CLEAR_SKY_W_M2`; NaN where
        `measured` is NaN.
    """
    daylight = clear_sky >= NIGHT_CLEAR_SKY_W_M2
    ratio = np.where(daylight, measured / np.where(daylight, clear_sky, 1.0), NIGHT_CLEARNESS)
    clipped = np.where(daylight, np.clip(ratio, 0.0, MAX_CLEARNESS), NIGHT_CLEARNESS)
    return np.where(np.isnan(measured), np.nan, clipped)
