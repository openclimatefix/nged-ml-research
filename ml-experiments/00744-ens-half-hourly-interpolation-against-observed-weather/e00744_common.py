"""Shared paths, points, readers, and time helpers of experiment 744.

Experiment 744 scores ways of turning ECMWF ENS weather from native steps into half-hours against
observed and reanalysed weather. This module reads the ENS store and the truths, and converts
between datetimes and the float hours that `e00744_interp` works in. **No coordinate and no
series identifier leaves this process:** every table written downstream is keyed by an anonymous
label (`A` to `F`, `W1` to `W3`, `D1` to `D22`, an ERA5 grid label, a MIDAS Open station number,
or a random-cell label `R1` to `R200`).
"""

import hashlib
import json
import os
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import h3
import numpy as np
import polars as pl
from ml_core.features._radiation import _half_hour_clear_sky
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR, STUDIES_DATA_DIR

EXPERIMENT_SLUG: Final[str] = "00744-ens-half-hourly-interpolation-against-observed-weather"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_SLUG
ENS_DIR: Final[Path] = REPO_DATA_DIR / "NWP" / "nwp_model_id=ECMWF_ENS_0_25_degree"
WEATHER_DIR: Final[Path] = STUDIES_DATA_DIR / "weather"
EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
ENS_H3_RESOLUTION: Final[int] = 5
LEAD_BANDS: Final[tuple[tuple[float, float], ...]] = (
    (0.0, 12.0),
    (12.0, 36.0),
    (36.0, 84.0),
    (84.0, 144.0),
    (144.0, 240.0),
    (240.0, 360.0),
)
"""Lead bands in hours, each (start, end]; a half-hour belongs to the band holding its end label."""
SHORT_LEAD_BANDS: Final[dict[str, tuple[float, float]]] = {
    "3-hourly": (12.0, 84.0),
    "6-hourly": (150.0, 198.0),
}
"""Test 2's two short-lead bands, where its error contrasts confirm Test 1."""
RANDOM_CELLS: Final[int] = 200
RANDOM_CELL_SEED: Final[int] = 744
"""Seed of the random ENS cells; the cells are weather points, not generators, so it is public."""
SECONDS_PER_HOUR: Final[float] = 3600.0


STAMPED_MODULES: Final[tuple[str, ...]] = (
    "e00744_common.py",
    "e00744_interp.py",
    "e00744_truth.py",
    "e00744_test1.py",
    "e00744_test2.py",
)
"""The scripts whose source sets the code stamp, with experiment 743's spline."""


def code_stamp() -> str:
    """Return a short hash of the source that computes every stored table.

    The hash covers this folder's `STAMPED_MODULES` and experiment 743's `e00743_spline.py`, so a
    part file written by older code never passes for one written by the current code.
    """
    here = Path(__file__).resolve().parent
    spline = next(here.parent.glob("00743-*")) / "e00743_spline.py"
    digest = hashlib.sha256()
    for path in [*(here / name for name in STAMPED_MODULES), spline]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def write_failure(*, folder: Path, name: str, error: BaseException) -> Path:
    """Write a failure record holding the exception message and its traceback; return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    record = {
        "name": name,
        "error": f"{type(error).__name__}: {error}",
        "traceback": "".join(traceback.format_exception(error)),
        "code_stamp": code_stamp(),
    }
    path.write_text(json.dumps(record, indent=2))
    return path


def scratch_or_data(*, smoke: bool) -> Path:
    """Return the output folder: the scratch folder for a smoke test, else the data folder."""
    if smoke:
        root = Path(os.environ.get("E00744_SCRATCH", ".claude/scratch/e00744_smoke"))
        root.mkdir(parents=True, exist_ok=True)
        return root
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


# --- time ------------------------------------------------------------------------------------


def hours_of(times: pl.Series) -> np.ndarray:
    """Return UTC datetimes as float hours since 1970-01-01."""
    return times.dt.epoch("s").to_numpy().astype(np.float64) / SECONDS_PER_HOUR


def times_of(hours: np.ndarray) -> pl.Series:
    """Return float hours since 1970-01-01 as UTC datetimes (rounded to the second)."""
    seconds = pl.Series(np.round(np.asarray(hours) * SECONDS_PER_HOUR).astype(np.int64))
    return pl.from_epoch(seconds, time_unit="s").dt.cast_time_unit("us").dt.replace_time_zone("UTC")


def hours_at(moment: datetime) -> float:
    """Return one UTC datetime as float hours since 1970-01-01."""
    return (moment - EPOCH).total_seconds() / SECONDS_PER_HOUR


# --- points ----------------------------------------------------------------------------------


def farm_points() -> pl.DataFrame:
    """Return the six solar farms `A` to `F` with `site`, `latitude`, `longitude`, `kind`."""
    from studies import pv_dataset

    return (
        pv_dataset.pv_sites()
        .select("site", "latitude", "longitude")
        .with_columns(kind=pl.lit("solar"))
    )


def wind_points() -> pl.DataFrame:
    """Return the three wind farms `W1` to `W3` with `site`, `latitude`, `longitude`, `kind`."""
    from studies import pv_dataset

    return (
        pv_dataset.wind_sites()
        .select("site", "latitude", "longitude")
        .with_columns(kind=pl.lit("wind"))
    )


def demand_points() -> pl.DataFrame:
    """Return the 22 demand points `D1` to `D22` with `site`, `latitude`, `longitude`, `kind`."""
    path = STUDIES_DATA_DIR / "per_study" / "stage1_pilot" / "demand" / "inputs" / "series.parquet"
    table = pl.read_parquet(path).select("site", "latitude", "longitude")
    if table.height != 22:
        msg = "expected the 22 demand points"
        raise ValueError(msg)
    return table.with_columns(kind=pl.lit("demand"))


def ens_cells() -> list[int]:
    """Return the ENS store's H3 cells, read from one run."""
    run = next(iter(sorted(ENS_DIR.glob("init_time=2025-07-01*"))))
    return (
        pl.scan_parquet(run / "*.parquet")
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .sort()
        .to_list()
    )


def random_cell_points() -> pl.DataFrame:
    """Return 200 ENS cells drawn at random, labelled `R1` to `R200`, at their cell centres."""
    cells = ens_cells()
    rng = np.random.default_rng(RANDOM_CELL_SEED)
    chosen = rng.choice(len(cells), size=RANDOM_CELLS, replace=False)
    rows = []
    for number, index in enumerate(sorted(chosen), start=1):
        lat, lon = h3.cell_to_latlng(h3.int_to_str(cells[index]))
        rows.append({"site": f"R{number}", "latitude": lat, "longitude": lon, "kind": "random"})
    return pl.DataFrame(rows)


def with_cells(points: pl.DataFrame) -> pl.DataFrame:
    """Add each point's ENS H3 cell (`h3_index`)."""
    return points.with_columns(
        h3_index=pl.struct("latitude", "longitude").map_elements(
            lambda r: h3.str_to_int(
                h3.latlng_to_cell(r["latitude"], r["longitude"], ENS_H3_RESOLUTION)
            ),
            return_dtype=pl.Int64,
        )
    )


# --- clear sky -------------------------------------------------------------------------------


def clear_sky(*, ends_hours: np.ndarray, latitude: float, longitude: float) -> np.ndarray:
    """Return production's Haurwitz half-hour clear-sky mean (W/m2) at each half-hour end label."""
    times = times_of(ends_hours)
    targets = pl.DataFrame(
        {"time_series_id": np.zeros(len(times), dtype=np.int64), "valid_time": times}
    )
    coordinates = pl.DataFrame(
        {"time_series_id": [0], "latitude": [latitude], "longitude": [longitude]}
    )
    sky = (
        _half_hour_clear_sky(targets=targets.lazy(), coordinates=coordinates.lazy())
        .collect()
        .select("valid_time", "_clear_sky")
    )
    joined = targets.join(sky, on="valid_time", how="left", validate="m:1")
    return joined["_clear_sky"].to_numpy()


def solar_elevation(*, hours: np.ndarray, latitude: float, longitude: float) -> np.ndarray:
    """Return the sun's elevation above the horizon, in degrees, at each time.

    Uses NOAA's general solar position equations (accurate to a few tenths of a degree), which is
    ample for a 10-degree threshold.

    Args:
        hours: Times in hours since 1970-01-01 00:00 UTC.
        latitude: Degrees north.
        longitude: Degrees east.

    Returns:
        The elevation in degrees, shape like `hours`.
    """
    moments = (np.asarray(hours) * 3600.0).astype("datetime64[s]")
    years = moments.astype("datetime64[Y]")
    day_of_year = (moments.astype("datetime64[D]") - years.astype("datetime64[D]")).astype(
        np.float64
    ) + 1.0
    hour_of_day = (moments - moments.astype("datetime64[D]")).astype(np.float64) / 3600.0
    year_length = (
        (years + np.timedelta64(1, "Y")).astype("datetime64[D]") - years.astype("datetime64[D]")
    ).astype(np.float64)
    gamma = 2.0 * np.pi / year_length * (day_of_year - 1.0 + (hour_of_day - 12.0) / 24.0)
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    solar_minutes = hour_of_day * 60.0 + equation_of_time + 4.0 * longitude
    hour_angle = np.radians(solar_minutes / 4.0 - 180.0)
    lat = np.radians(latitude)
    sin_elevation = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(
        hour_angle
    )
    return np.degrees(np.arcsin(np.clip(sin_elevation, -1.0, 1.0)))


# --- ENS --------------------------------------------------------------------------------------

ENS_COLUMNS: Final[tuple[str, ...]] = (
    "temperature_2m",
    "dew_point_temperature_2m",
    "pressure_surface",
    "downward_short_wave_radiation_flux_surface",
    "downward_long_wave_radiation_flux_surface",
    "precipitation_surface",
    "wind_u_10m",
    "wind_v_10m",
    "wind_u_100m",
    "wind_v_100m",
)


def ens_partition(*, run: datetime) -> Path:
    """Return the ENS store's folder of one 00Z run."""
    return ENS_DIR / f"init_time={run:%Y-%m-%d}T00%3A00%3A00.000000Z"


def read_ens_run(*, run: datetime, cells: list[int]) -> pl.DataFrame:
    """Return one run's native rows at the given cells, keyed by `init_time`, member, valid time.

    Units are converted to the experiment's: precipitation from kg m-2 s-1 to mm/h, surface
    pressure from Pa to hPa. Temperature and dew point are already in degrees C.
    """
    return (
        pl.scan_parquet(ens_partition(run=run) / "*.parquet")
        .filter(pl.col("h3_index").is_in(cells))
        .select("h3_index", "ensemble_member", "valid_time", *ENS_COLUMNS)
        .with_columns(
            init_time=pl.lit(run).cast(pl.Datetime("us", "UTC")),
            precipitation_surface=pl.col("precipitation_surface").cast(pl.Float64)
            * SECONDS_PER_HOUR,
            pressure_surface=pl.col("pressure_surface").cast(pl.Float64) / 100.0,
        )
        .collect()
    )


# --- truths ------------------------------------------------------------------------------------


def cams_hourly() -> pl.DataFrame:
    """Return CAMS hourly irradiance at the 28 farm and demand points.

    Returns:
        `site`, `time` (hour end), `ghi` (W/m2), `reliability`, one row per site and hour, the
        stored extensions joined and duplicates dropped.
    """
    cams = WEATHER_DIR / "CAMS"
    parts = [
        pl.read_parquet(p).select(
            "site",
            "time",
            ghi=pl.col("ghi_w_m2").cast(pl.Float64),
            reliability=pl.col("reliability").cast(pl.Float64),
        )
        for p in sorted((cams / "site_points").glob("beam_diffuse_cams*.parquet"))
        + sorted((cams / "demand_points").glob("cams_demand_points*.parquet"))
    ]
    return pl.concat(parts).unique(subset=["site", "time"], keep="first").sort("site", "time")


ERA5_UNITS: Final[dict[str, tuple[float, float]]] = {
    "t2m": (1.0, -273.15),
    "d2m": (1.0, -273.15),
    "sp": (0.01, 0.0),
    "tp": (1000.0, 0.0),
    "strd": (1.0 / SECONDS_PER_HOUR, 0.0),
    "ssrd": (1.0 / SECONDS_PER_HOUR, 0.0),
    "u10": (1.0, 0.0),
    "v10": (1.0, 0.0),
    "u100": (1.0, 0.0),
    "v100": (1.0, 0.0),
}
"""ERA5 variable to (scale, offset): degrees C, hPa, mm per hour, W/m2, m/s."""


ERA5_HALF_STEP: Final[float] = 0.13
"""Largest distance, in degrees, from a point to its nearest ERA5 grid point inside the box."""


def era5(*, variable: str) -> pl.DataFrame:
    """Return one ERA5 `stage1_box` variable as `latitude`, `longitude`, `time`, `value`.

    Accumulations (precipitation, longwave, shortwave) are over the hour ending at `time`.
    """
    scale, offset = ERA5_UNITS[variable]
    return (
        pl.read_parquet(WEATHER_DIR / "ERA5" / "stage1_box" / f"{variable}.parquet")
        .select(
            "latitude", "longitude", "time", value=pl.col("value").cast(pl.Float64) * scale + offset
        )
        .unique(subset=["latitude", "longitude", "time"], keep="first")
        .sort("latitude", "longitude", "time")
    )


def era5_label(latitude: float, longitude: float) -> str:
    """Return an ERA5 grid point's label, such as `E52.25_-2.50` (a public grid point)."""
    return f"E{latitude:.2f}_{longitude:.2f}"


def nearest_era5(*, points: pl.DataFrame) -> pl.DataFrame:
    """Add each point's nearest ERA5 `stage1_box` grid point (`era5_latitude`, `era5_longitude`)."""
    grid = pl.read_parquet(
        WEATHER_DIR / "ERA5" / "stage1_box" / "t2m.parquet", columns=["latitude", "longitude"]
    ).unique()
    lat, lon = grid["latitude"].to_numpy(), grid["longitude"].to_numpy()
    out_lat, out_lon = [], []
    for row in points.iter_rows(named=True):
        distance = (lat - row["latitude"]) ** 2 + (
            (lon - row["longitude"]) * np.cos(np.radians(row["latitude"]))
        ) ** 2
        best = int(np.argmin(distance))
        if (
            abs(lat[best] - row["latitude"]) > ERA5_HALF_STEP
            or abs(lon[best] - row["longitude"]) > ERA5_HALF_STEP
        ):
            msg = f"point {row['site']} lies outside the ERA5 stage1_box"
            raise ValueError(msg)
        out_lat.append(float(lat[best]))
        out_lon.append(float(lon[best]))
    return points.with_columns(era5_latitude=pl.Series(out_lat), era5_longitude=pl.Series(out_lon))


def midas_hourly() -> pl.DataFrame:
    """Return MIDAS Open hourly temperature, dew point, and 10 m wind speed.

    Returns:
        `site` (the station's `src_id`), `time`, `temperature`, `dew_point` (degrees C),
        `wind_speed` (m/s). The quality-control flags are not filtered on: the MIDAS-OPEN README
        found that flag 106 marks whole stations whose values are plausible, and flag 6 is the
        usual value.
    """
    frame = pl.scan_parquet(WEATHER_DIR / "MIDAS-OPEN" / "uk_hourly_weather_obs.parquet")
    return (
        frame.select(
            site=pl.col("src_id"),
            time=pl.col("time"),
            temperature=pl.col("air_temperature"),
            dew_point=pl.col("dewpoint"),
            wind_speed=pl.col("wind_speed_m_s"),
        )
        .unique(subset=["site", "time"], keep="first")
        .sort("site", "time")
        .collect()
    )


def midas_radiation() -> pl.DataFrame:
    """Return MIDAS Open hourly global irradiance as `site`, `time` (hour end), `ghi` (W/m2).

    `glbl_irad_amt` is the hour's total in kJ/m2. An hour not covering exactly one hour, or with a
    negative total, is dropped. The quality-control flags are not filtered on, as the MIDAS-OPEN
    README advises: flag 6 is on 99% of rows, and flag 6006 does not single out the bad hours.
    """
    frame = pl.scan_parquet(WEATHER_DIR / "MIDAS-OPEN" / "uk_radiation_obs_hourly.parquet")
    return (
        frame.filter((pl.col("ob_hour_count") == 1) & (pl.col("glbl_irad_amt") >= 0.0))
        .select(
            site=pl.col("src_id"),
            time=pl.col("time"),
            ghi=pl.col("glbl_irad_amt") * 1000.0 / SECONDS_PER_HOUR,
        )
        .unique(subset=["site", "time"], keep="first")
        .sort("site", "time")
        .collect()
    )


def midas_stations(*, kind: str) -> pl.DataFrame:
    """Return MIDAS Open stations of `kind` ("weather" or "radiation") with coordinates.

    Station positions are public; they are read only to find each station's clear sky.
    """
    name = "uk-hourly-weather-obs" if kind == "weather" else "uk-radiation-obs"
    path = next(
        (WEATHER_DIR / "MIDAS-OPEN" / "_station_metadata").glob(
            f"midas-open_{name}_*station-metadata.csv"
        )
    )
    lines = path.read_text().splitlines()
    start = lines.index("data") + 1
    body = [line for line in lines[start:] if line and line != "end data"]
    table = pl.read_csv("\n".join(body).encode(), infer_schema_length=0)
    return table.select(
        site=pl.col("src_id").str.zfill(5),
        latitude=pl.col("station_latitude").cast(pl.Float64),
        longitude=pl.col("station_longitude").cast(pl.Float64),
    ).unique(subset=["site"])
