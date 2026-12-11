"""Tests of experiment 778's ENS time interpolation, on a synthetic run and on a stored run.

Three properties, as the series plan states them: the half-hourly short-wave curve averages back to
each 3-hour window's value; no interpolated column jumps at the stamps by more than at the
neighbouring half-hours; and a temperature stays within the range of its two neighbouring stamps.
The stored-run test skips where no ENS store is on disk, as in CI.
"""

# ruff: noqa: D103, ANN001, ANN201 - a test's name documents it, as for `tests/` (pyproject.toml)
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from studies.sources import ML_EXPERIMENTS_DATA_DIR

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

interpolation = pytest.importorskip("e00778_ens_interpolation")
settings_module = pytest.importorskip("e00778_settings")
FRANCE = settings_module.FRANCE

SHORT_WAVE = "downward_short_wave_radiation_flux_surface"
WINDOW_TOLERANCE_W_M2 = 0.05
"""The short-wave values are stored as float32, so a window's mean is kept to within rounding."""
EDGE_RATIO = 1.5
"""A column's mean jump across the stamps may exceed its mean jump across the neighbouring
half-hour boundaries by at most this factor, plus `EDGE_FLOOR` of the column's range."""
EDGE_FLOOR = 0.01
INSTANT_VARIABLES = ("temperature_2m", "dew_point_temperature_2m", "temperature_925hpa")
PLACES = pl.DataFrame(
    {"time_series_id": [0, 1, 2], "latitude": [48.85, 45.75, 43.3], "longitude": [2.35, 4.85, 5.4]}
)


def _synthetic_run(seed: int = 0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """A 72-hour run of 5 members over 3 places, with a daily cycle and noise."""
    generator = np.random.default_rng(seed)
    leads = np.arange(0, 73, 3)
    hours = leads[:, None, None].astype(float)
    shape = (len(leads), 5, 3)
    daily = np.sin(2 * np.pi * (hours - 9) / 24)
    noise = generator.normal(0.0, 1.0, shape)
    sun = np.clip(np.sin(np.pi * (hours % 24 - 7.5) / 9), 0, None)
    regional = {
        "temperature_2m": 8 + 5 * daily + noise,
        "dew_point_temperature_2m": 5 + 2 * daily + noise,
        "temperature_925hpa": 4 + 2 * daily + 0.5 * noise,
        "wind_u_10m": 3 + noise,
        "wind_v_10m": -1 + noise,
        SHORT_WAVE: 300
        * sun
        * (0.7 + 0.2 * np.cos(hours / 10) + generator.uniform(0.0, 0.05, shape)),
        "downward_long_wave_radiation_flux_surface": 300 + 10 * daily + noise,
        "precipitation_surface": np.clip(generator.normal(0.1, 0.2, shape), 0, None),
    }
    for variable in FRANCE.ens_interpolation:
        if FRANCE.ens_interpolation[variable] != "pchip_at_stamp":
            regional[variable][0] = np.nan
    return leads, regional


def _check_properties(*, leads, regional, half, skip_jumps=()) -> None:
    ends = interpolation.half_hour_ends(settings=FRANCE)
    per_window = 3 * interpolation.HALF_HOURS_PER_HOUR
    window_means = half[SHORT_WAVE].reshape(len(leads) - 1, per_window, *half[SHORT_WAVE].shape[1:])
    np.testing.assert_allclose(
        window_means.mean(axis=1), regional[SHORT_WAVE][1:], atol=WINDOW_TOLERANCE_W_M2
    )
    midpoints = ends - 0.25
    for variable in INSTANT_VARIABLES:
        lower = np.searchsorted(leads, midpoints, side="right") - 1
        stamps = regional[variable]
        low = np.minimum(stamps[lower], stamps[lower + 1])
        high = np.maximum(stamps[lower], stamps[lower + 1])
        values = half[variable]
        assert (values >= low - 1e-9).all(), variable
        assert (values <= high + 1e-9).all(), variable
    at_stamp = np.isin(ends[:-1], leads)
    neighbour = np.isin(ends[:-1] + 0.5, leads) | np.isin(ends[:-1] - 0.5, leads)
    for variable, values in half.items():
        if variable in skip_jumps:
            continue
        jumps = np.abs(np.diff(values, axis=0))
        stamp_jump = jumps[at_stamp].mean()
        neighbour_jump = jumps[neighbour].mean()
        floor = EDGE_FLOOR * float(np.nanmax(values) - np.nanmin(values))
        assert stamp_jump <= EDGE_RATIO * neighbour_jump + floor, (
            variable,
            stamp_jump,
            neighbour_jump,
        )


def test_synthetic_run_keeps_windows_ranges_and_has_no_stamp_steps():
    leads, regional = _synthetic_run()
    half = interpolation.interpolate_half_hours(
        leads=leads,
        regional=regional,
        init=datetime(2025, 6, 21),  # noqa: DTZ001 - naive UTC
        settings=FRANCE,
        centres=PLACES,
    )
    assert (half["precipitation_surface"] >= 0).all()
    # The synthetic short-wave is not shaped like the sun at these places, so only the stored run
    # tests its steps.
    _check_properties(leads=leads, regional=regional, half=half, skip_jumps=(SHORT_WAVE,))


def test_hourly_values_average_two_half_hours():
    leads, regional = _synthetic_run(seed=1)
    half = interpolation.interpolate_half_hours(
        leads=leads,
        regional=regional,
        init=datetime(2025, 1, 15),  # noqa: DTZ001 - naive UTC
        settings=FRANCE,
        centres=PLACES,
    )
    hourly = interpolation.hourly_members(half=half)
    np.testing.assert_allclose(
        hourly["temperature_2m"][5], half["temperature_2m"][10:12].mean(axis=0)
    )
    assert hourly["wind_speed_10m"].shape == (72, 5, 3)


def _stored_run() -> Path | None:
    folder = ML_EXPERIMENTS_DATA_DIR / FRANCE.experiment_slug / "inputs" / "ens"
    stores = sorted(folder.glob("*.zarr"))
    return stores[-1] if stores else None


def test_stored_run_keeps_windows_ranges_and_has_no_stamp_steps():
    store = _stored_run()
    if store is None:
        pytest.skip("no ENS store on disk")
    places = [(48.75, 2.25), (45.75, 4.75), (43.25, 5.5)]
    matrix = np.zeros((43 * 63, len(places)))
    for column, (latitude, longitude) in enumerate(places):
        row = round((51.5 - latitude) / 0.25)
        cell = round((longitude + 5.5) / 0.25)
        matrix[row * 63 + cell, column] = 1.0
    leads, regional = interpolation.regional_stamps(store=store, settings=FRANCE, matrix=matrix)
    half = interpolation.interpolate_half_hours(
        leads=leads,
        regional=regional,
        init=interpolation.store_init(store=store),
        settings=FRANCE,
        centres=PLACES,
    )
    _check_properties(leads=leads, regional=regional, half=half)
