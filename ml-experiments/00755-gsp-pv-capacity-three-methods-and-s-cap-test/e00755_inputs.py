"""Experiment 755: the shared inputs of the capacity scripts, built once on CPU.

Five inputs are joined on one half-hour grid per series (stamps are the END of the half-hour, UTC):

- **Readings.** Experiment 753's truth loader (`e00753_score.truth_and_capacity`), which gives
  experiment 398's cleaned readings with series 28's sign repaired (experiment 739). Never read
  experiment 103's `rows.parquet` or its `FeatureCache.y`, which hold series 28 with the old sign.
- **Irradiance.** 15-minute CAMS global, beam, and diffuse horizontal irradiance and clear-sky
  global irradiance at D1 and D6: the main file to 2026-07-01 00:00 joined to experiment 751's file
  from 2026-07-01 00:15. Both are end-labelled, in W/m2 (Wh/m2 per 15 minutes, times 4).
- **Temperature and ERA5 irradiance.** The ERA5 demand-point file's 2 m temperature (degrees
  Celsius) and shortwave (W/m2), one row per half-hour to 2026-07-31 23:00.
- **Plant shapes.** `u_dc`, the plane-of-array irradiance of a south-facing panel tilted at 35
  degrees over 1000 W/m2, and `s_ac`, experiment 269's generic fleet output per MW of AC capacity
  (`min(1.15 * u_dc, 1)`), both formed at 15 minutes and averaged to the half-hour, because
  clipping acts on instantaneous power. The `_mix` columns use the mean of the ERA5 and CAMS global
  irradiance, with the beam and diffuse parts scaled by the same factor (experiment 474's rung R4).
  The `sm_*` columns hold `softmin(u_dc_mix, k)` for every knee `k` of `KNEE_GRID`.
- **PV_Live.** `generation_mw` and `capacity_mwp` of grid supply points 24 and 298, moved by 30
  minutes from the download's start-label to the end-label (experiment 753's convention). The
  download holds each register's latest revision, so the capacity looks ahead of its publication.

Commands:

- `validate`: run the `data-validation` checklist on the CAMS files and their join, and write
  `inputs/validation.json`.
- `build`: write `inputs/gsp_frame.parquet` and `inputs/sources.json`.

The coordinates of D1 and D6 are used only to compute the sun's position; none is printed or
written.
"""

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00755_common as common
import numpy as np
import polars as pl
from studies.pv_physics import SunAndSky, plane_of_array_w_m2, solar_position

CAMS_COLUMNS: Final[tuple[str, ...]] = (
    "ghi_w_m2",
    "bhi_w_m2",
    "dhi_direct_w_m2",
    "clear_sky_ghi_w_m2",
)
STEP_15: Final[timedelta] = timedelta(minutes=15)
MIN_COS_ZENITH: Final[float] = 0.05
"""Below this cosine of the zenith the beam is not divided into a normal-incidence value."""
MAX_DNI_W_M2: Final[float] = 1200.0
GHI_CEILING_W_M2: Final[float] = 1500.0
"""Above the solar constant plus the cloud-edge enhancement; a 15-minute mean stays below."""
DHI_CEILING_W_M2: Final[float] = 700.0
CLEAR_SKY_RANGE_W_M2: Final[tuple[float, float]] = (800.0, 1200.0)
"""The annual maximum of clear-sky GHI at these latitudes; a missing x4 would give about 4000."""
CONSISTENCY_TOLERANCE_W_M2: Final[float] = 1.0
DAYTIME_CLEAR_SKY_W_M2: Final[float] = 50.0
STUCK_RUN_STEPS: Final[int] = 8
TEMPERATURE_RANGE_C: Final[tuple[float, float]] = (-25.0, 45.0)
TRUTH_LOADER: Final[str] = "e00753_score.truth_and_capacity"
"""The loader behind `load_readings`; a test asserts the name, so `rows.parquet` stays unused."""
KNEE_COLUMN_PREFIX: Final[str] = "sm_"


def knee_column(*, knee: float) -> str:
    """Return the frame column that holds `softmin(u_dc_mix, knee)`, such as `sm_085` or `sm_nc`."""
    if knee == common.NO_CLIP:
        return f"{KNEE_COLUMN_PREFIX}nc"
    return f"{KNEE_COLUMN_PREFIX}{round(knee * 100):03d}"


# --- plant shapes ---------------------------------------------------------------------------


def softmin(*, u: np.ndarray, knee: float, tau: float = common.SOFTMIN_TAU) -> np.ndarray:
    """Return the smooth minimum of `u` and `knee`, never below 0; `knee = inf` returns `u`."""
    if knee == common.NO_CLIP:
        return np.asarray(u, dtype=np.float64).copy()
    value = -tau * np.logaddexp(-np.asarray(u, dtype=np.float64) / tau, -knee / tau)
    return np.clip(value, 0.0, None)


def unit_ac_from_dc(*, u_dc: np.ndarray) -> np.ndarray:
    """Return the fleet's AC output per MW of AC capacity: `min(1.15 * u_dc, 1)`."""
    return np.minimum(common.DC_AC_FLEET * np.asarray(u_dc, dtype=np.float64), 1.0)


def plane_of_array_unit(
    *,
    ghi: np.ndarray,
    bhi: np.ndarray,
    dhi: np.ndarray,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
) -> np.ndarray:
    """Return `u_dc`: the 35-degree south-facing plane's irradiance over 1000 W/m2.

    Args:
        ghi: Global horizontal irradiance in W/m2.
        bhi: Beam horizontal irradiance in W/m2 (so the normal beam is `bhi / cos(zenith)`).
        dhi: Diffuse horizontal irradiance in W/m2.
        zenith_deg: The sun's zenith at the sample's midpoint.
        azimuth_deg: The sun's azimuth, clockwise from north.

    Returns:
        The irradiance on the plane in units of 1000 W/m2, never negative.
    """
    cos_zenith = np.cos(np.radians(zenith_deg))
    dni = np.where(cos_zenith > MIN_COS_ZENITH, bhi / np.maximum(cos_zenith, MIN_COS_ZENITH), 0.0)
    sky = SunAndSky(
        half_hour_end_time=np.zeros(len(ghi), dtype="datetime64[us]"),
        ghi_w_m2=np.asarray(ghi, dtype=np.float64),
        dni_w_m2=np.clip(dni, 0.0, MAX_DNI_W_M2),
        dhi_w_m2=np.asarray(dhi, dtype=np.float64),
        zenith_deg=np.asarray(zenith_deg, dtype=np.float64),
        sun_azimuth_deg=np.asarray(azimuth_deg, dtype=np.float64),
    )
    poa = plane_of_array_w_m2(sky=sky, tilt_deg=common.TILT_DEG, azimuth_deg=180.0, tracker=False)
    return poa / 1000.0


def to_half_hour_end(*, times: pl.Series) -> pl.Series:
    """Return the half-hour end stamp of each 15-minute end stamp (:15 and :30 map to :30)."""
    return (times - timedelta(microseconds=1)).dt.truncate("30m") + timedelta(minutes=30)


def shape_columns_15(
    *, cams: pl.DataFrame, latitude: float, longitude: float, era5_ghi: np.ndarray | None
) -> pl.DataFrame:
    """Return a site's 15-minute frame with the plant shapes and the softmin columns.

    Args:
        cams: One site's 15-minute CAMS rows, sorted by `time` (the end of each 15 minutes).
        latitude: Degrees north.
        longitude: Degrees east.
        era5_ghi: ERA5 shortwave on the same rows (NaN where missing), or None for no `_mix`.

    Returns:
        The input rows plus `u_dc`, `s_ac`, `u_dc_mix`, `s_ac_mix`, and one `sm_*` column per knee.
    """
    midpoints = cams["time"] - timedelta(minutes=7, seconds=30)
    zenith, azimuth = solar_position(stamps=midpoints, latitude=latitude, longitude=longitude)
    ghi = cams["ghi_w_m2"].to_numpy().astype(np.float64)
    bhi = cams["bhi_w_m2"].to_numpy().astype(np.float64)
    dhi = cams["dhi_direct_w_m2"].to_numpy().astype(np.float64)
    u_dc = plane_of_array_unit(ghi=ghi, bhi=bhi, dhi=dhi, zenith_deg=zenith, azimuth_deg=azimuth)
    if era5_ghi is None:
        factor = np.ones_like(ghi)
    else:
        mean_ghi = np.where(np.isfinite(era5_ghi), 0.5 * (ghi + era5_ghi), ghi)
        factor = np.where(
            ghi > common.DAYLIGHT_CLEAR_SKY_W_M2, mean_ghi / np.maximum(ghi, 1e-9), 1.0
        )
        factor = np.clip(factor, 0.0, 3.0)
    u_mix = plane_of_array_unit(
        ghi=ghi * factor,
        bhi=bhi * factor,
        dhi=dhi * factor,
        zenith_deg=zenith,
        azimuth_deg=azimuth,
    )
    columns: dict[str, np.ndarray] = {
        "u_dc": u_dc,
        "s_ac": unit_ac_from_dc(u_dc=u_dc),
        "u_dc_mix": u_mix,
        "s_ac_mix": unit_ac_from_dc(u_dc=u_mix),
    }
    for knee in common.KNEE_GRID:
        columns[knee_column(knee=knee)] = softmin(u=u_mix, knee=knee)
    return cams.with_columns(**{name: pl.Series(name, value) for name, value in columns.items()})


def half_hour_means(*, frame15: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Return the mean of `columns` over each pair of 15-minute rows, on the half-hour end stamp.

    A half-hour with fewer than two 15-minute rows is dropped, so a gap never gives a half mean.
    """
    return (
        frame15.with_columns(time=to_half_hour_end(times=frame15["time"]))
        .group_by("time")
        .agg(*[pl.col(c).mean() for c in columns], n=pl.len())
        .filter(pl.col("n") == 2)
        .drop("n")
        .sort("time")
    )


# --- readings, CAMS, ERA5, PV_Live -----------------------------------------------------------


def assert_series_28_sign(*, readings: pl.DataFrame) -> float:
    """Assert that series 28's mean reading is positive (demand), and return the mean.

    Experiment 739 found series 28 stored with the opposite sign; the repaired truth has a positive
    mean. Experiment 103's `rows.parquet` has a negative one.

    Args:
        readings: The cleaned readings, with `time_series_id` and `y_mw` columns.

    Returns:
        The mean of series 28's readings in MW.

    Raises:
        ValueError: If the mean is not positive.
    """
    mean = float(readings.filter(pl.col("time_series_id") == 28)["y_mw"].drop_nans().mean())  # ty: ignore[invalid-argument-type]
    if not mean > 0.0:
        msg = f"series 28's mean reading is {mean:.3f} MW, which has the old sign (experiment 739)"
        raise ValueError(msg)
    return mean


def load_readings() -> pl.DataFrame:
    """Return the cleaned readings of series 27 and 28 in MW, from experiment 753's truth loader.

    The loader installs experiment 740's arm R in this process, so it must run before anything
    imports `e00669_common`, and `E00740_ROOT` must name arm X's root of experiment 753 as in
    `gpu.sh`. The cleaned values are shares of effective capacity and are converted to MW here.

    Returns:
        Columns `time_series_id`, `valid_time` (end-labelled, UTC), and `y_mw`; NaN rows dropped.
    """
    import e00753_score as score  # ty: ignore[unresolved-import]

    truth, capacity = score.truth_and_capacity()
    for series, expected in common.EFFECTIVE_CAPACITY_MW.items():
        if abs(capacity[series] - expected) > 0.01:
            msg = f"series {series}'s effective capacity is {capacity[series]}, not {expected}"
            raise ValueError(msg)
    frame = truth.select(
        "time_series_id",
        "valid_time",
        y_mw=pl.col("observed")
        * pl.col("time_series_id").replace_strict(capacity, return_dtype=pl.Float64),
    )
    assert_series_28_sign(readings=frame)
    return frame


def coordinates() -> dict[str, tuple[float, float]]:
    """Return `(latitude, longitude)` of D1 and D6, from experiment 753's helper (never printed)."""
    import e00753_columns as columns753  # ty: ignore[unresolved-import]

    values = columns753.series_coordinates()
    return dict(zip(columns753.GRID_SITES, values, strict=True))


def read_cams15() -> pl.DataFrame:
    """Return the 15-minute CAMS rows of D1 and D6: the main file joined to experiment 751's file.

    Raises:
        ValueError: If the two files overlap in time, or the seam is not exactly 15 minutes wide.

    Returns:
        The 15-minute CAMS rows of both sites, sorted by site and time.
    """
    main = pl.read_parquet(common.CAMS15_MAIN_PATH).filter(pl.col("site").is_in(["D1", "D6"]))
    new = pl.read_parquet(common.E751_CAMS15_PATH)
    seam = seam_check(main=main, new=new)
    if not seam["contiguous"]:
        msg = f"the CAMS files do not join cleanly: {seam}"
        raise ValueError(msg)
    return pl.concat([main, new.select(main.columns)]).sort("site", "time")


def seam_check(*, main: pl.DataFrame, new: pl.DataFrame) -> dict[str, Any]:
    """Return, per site, the last main stamp, the first new stamp, and whether they are adjacent.

    The two files share no row, so the check is that each site's first new stamp is exactly 15
    minutes after its last main stamp, and that no stamp sits in both files.
    """
    out: dict[str, Any] = {"contiguous": True, "sites": {}}
    for site in sorted(main["site"].unique().to_list()):
        last = common.latest(series=main.filter(pl.col("site") == site)["time"])
        first = common.earliest(series=new.filter(pl.col("site") == site)["time"])
        shared = (
            main.filter(pl.col("site") == site)
            .join(new.filter(pl.col("site") == site), on="time", how="inner")
            .height
        )
        ok = first - last == STEP_15 and shared == 0
        kt = {
            name: _mean_clearness(frame=part.filter(pl.col("site") == site), edge=edge)
            for name, part, edge in (("before", main, "tail"), ("after", new, "head"))
        }
        out["sites"][site] = {
            "last_main": last.isoformat(),
            "first_new": first.isoformat(),
            "gap_minutes": (first - last).total_seconds() / 60.0,
            "shared_rows": shared,
            "adjacent": ok,
            "mean_clearness_index_28_days": kt,
        }
        out["contiguous"] = out["contiguous"] and ok
    return out


def _mean_clearness(*, frame: pl.DataFrame, edge: str) -> float:
    """Return the mean clearness index (GHI over clear-sky GHI, daylight) of 28 days at an edge."""
    ordered = frame.sort("time")
    days = 28 * 96
    part = ordered.tail(days) if edge == "tail" else ordered.head(days)
    day = part.filter(pl.col("clear_sky_ghi_w_m2") > DAYTIME_CLEAR_SKY_W_M2)
    return round(float((day["ghi_w_m2"] / day["clear_sky_ghi_w_m2"]).mean()), 3)  # ty: ignore[invalid-argument-type]


def read_era5() -> pl.DataFrame:
    """Return ERA5 `temp_c` and `era5_ghi` per site on the half-hour end stamp `time`."""
    series_of_site = {site: series for series, site in common.SITE_OF_SERIES.items()}
    frame = (
        pl.read_parquet(
            common.ERA5_PATH,
            columns=["time_series_id", "valid_time", "temperature_2m", "shortwave"],
        )
        .filter(pl.col("time_series_id").is_in(list(series_of_site.values())))
        .select(
            "time_series_id",
            time=pl.col("valid_time"),
            temp_c=pl.col("temperature_2m").cast(pl.Float64),
            era5_ghi=pl.col("shortwave").cast(pl.Float64),
        )
    )
    return frame.sort("time_series_id", "time")


def read_pvlive() -> pl.DataFrame:
    """Return PV_Live per series on the half-hour end stamp, moved from start-label by 30 minutes.

    Returns:
        Columns `time_series_id`, `time`, `pv_generation_mw`, `pv_capacity_mwp`,
        `pv_installed_mwp`, and `pv_updated_at`.
    """
    series_of_gsp = {gsp: series for series, gsp in common.PVLIVE_GSP_OF_SERIES.items()}
    frame = pl.read_parquet(common.PVLIVE_PATH).filter(pl.col("gsp_id").is_in(list(series_of_gsp)))
    names = {
        r["gsp_id"]: r["gsp_name"]
        for r in frame.select("gsp_id", "gsp_name").unique().iter_rows(named=True)
    }
    if names != common.PVLIVE_NAME_OF_GSP:
        msg = f"PV_Live's grid supply point names are {names}"
        raise ValueError(msg)
    return frame.select(
        time_series_id=pl.col("gsp_id").replace_strict(series_of_gsp, return_dtype=pl.Int32),
        time=pl.col("time") + timedelta(minutes=30),
        pv_generation_mw=pl.col("generation_mw"),
        pv_capacity_mwp=pl.col(common.PVLIVE_CAPACITY_COLUMN),
        pv_installed_mwp=pl.col("installed_capacity_mwp"),
        pv_updated_at=pl.col("updated_at"),
    ).sort("time_series_id", "time")


def build_frame(*, readings: pl.DataFrame) -> pl.DataFrame:
    """Return the joined half-hour frame of both series, ready for the capacity scripts.

    Args:
        readings: The output of `load_readings`.

    Returns:
        Columns `time_series_id`, `site`, `time`, `y_mw`, `temp_c`, `era5_ghi`, `ghi`, `bhi`, `dhi`,
        `clear`, `u_dc`, `s_ac`, `u_dc_mix`, `s_ac_mix`, the `sm_*` columns, `zenith_deg`,
        `azimuth_deg` (private), and the PV_Live columns.
    """
    cams_all = read_cams15()
    era5 = read_era5()
    pvlive = read_pvlive()
    coords = coordinates()
    parts = []
    for series, site in common.SITE_OF_SERIES.items():
        cams = cams_all.filter(pl.col("site") == site).sort("time")
        era5_site = era5.filter(pl.col("time_series_id") == series).drop("time_series_id")
        # ERA5 is half-hourly: a 15-minute stamp takes the value of the half-hour that holds it.
        half = to_half_hour_end(times=cams["time"])
        era5_on_half = pl.DataFrame({"time": half}).join(
            era5_site.select("time", "era5_ghi"), on="time", how="left", maintain_order="left"
        )
        shaped = shape_columns_15(
            cams=cams,
            latitude=coords[site][0],
            longitude=coords[site][1],
            era5_ghi=era5_on_half["era5_ghi"].to_numpy(),
        )
        means = half_hour_means(
            frame15=shaped,
            columns=[
                "ghi_w_m2",
                "bhi_w_m2",
                "dhi_direct_w_m2",
                "clear_sky_ghi_w_m2",
                "u_dc",
                "s_ac",
                "u_dc_mix",
                "s_ac_mix",
                *[knee_column(knee=k) for k in common.KNEE_GRID],
            ],
        ).rename(
            {
                "ghi_w_m2": "ghi",
                "bhi_w_m2": "bhi",
                "dhi_direct_w_m2": "dhi",
                "clear_sky_ghi_w_m2": "clear",
            }
        )
        zenith, azimuth = solar_position(
            stamps=means["time"] - timedelta(minutes=15),
            latitude=coords[site][0],
            longitude=coords[site][1],
        )
        means = means.with_columns(
            zenith_deg=pl.Series("zenith_deg", zenith),
            azimuth_deg=pl.Series("azimuth_deg", azimuth),
        )
        joined = (
            means.join(era5_site, on="time", how="left", maintain_order="left")
            .join(
                readings.filter(pl.col("time_series_id") == series).select(
                    time=pl.col("valid_time"), y_mw=pl.col("y_mw")
                ),
                on="time",
                how="left",
                maintain_order="left",
            )
            .join(
                pvlive.filter(pl.col("time_series_id") == series).drop("time_series_id"),
                on="time",
                how="left",
                maintain_order="left",
            )
            .with_columns(time_series_id=pl.lit(series, dtype=pl.Int32), site=pl.lit(site))
        )
        parts.append(joined)
    return pl.concat(parts).sort("time_series_id", "time")


def source_max_times(*, frame: pl.DataFrame) -> dict[str, str]:
    """Return the last time at which each source holds a value, for `sources.json`."""
    out = {}
    for name, column in (
        ("readings", "y_mw"),
        ("cams", "ghi"),
        ("era5_temperature", "temp_c"),
        ("era5_shortwave", "era5_ghi"),
        ("pvlive_generation", "pv_generation_mw"),
    ):
        out[name] = common.latest(
            series=frame.filter(pl.col(column).is_not_null() & pl.col(column).is_not_nan())["time"]
        ).isoformat()
    return out


# --- data-validation checklist ---------------------------------------------------------------


def _gap_count(*, times: pl.Series, step: timedelta, first: datetime, last: datetime) -> int:
    """Return the number of expected stamps from `first` to `last` that `times` lacks."""
    expected = pl.datetime_range(
        first,
        last,
        interval=step,
        time_unit=times.dtype.time_unit,  # ty: ignore[unresolved-attribute]
        time_zone="UTC",
        eager=True,
    )
    return int(expected.len() - expected.is_in(times.implode()).sum())


def validate_cams(*, cams: pl.DataFrame, coords: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """Run the `data-validation` checklist on the joined 15-minute CAMS frame.

    Args:
        cams: The output of `read_cams15`.
        coords: The sites' coordinates, used only for the sun's position.

    Returns:
        One entry per check; `findings` lists every check that did not pass.
    """
    out: dict[str, Any] = {"sites": {}, "findings": []}
    for site in sorted(cams["site"].unique().to_list()):
        f = cams.filter(pl.col("site") == site).sort("time")
        first, last = common.earliest(series=f["time"]), common.latest(series=f["time"])
        n_expected = int((last - first) / STEP_15) + 1
        entry: dict[str, Any] = {"rows": f.height, "expected_rows": n_expected}
        entry["gaps"] = _gap_count(times=f["time"], step=STEP_15, first=first, last=last)
        entry["duplicate_keys"] = int(f.height - f["time"].n_unique())
        entry["nulls"] = {c: int(f[c].null_count()) for c in CAMS_COLUMNS}
        entry["nans"] = {c: int(f[c].is_nan().sum()) for c in CAMS_COLUMNS}
        entry["ranges"] = {
            c: [common.as_float(value=f[c].min()), common.as_float(value=f[c].max())]
            for c in CAMS_COLUMNS
        }
        entry["clear_sky_annual_max_w_m2"] = float(f["clear_sky_ghi_w_m2"].max())  # ty: ignore[invalid-argument-type]
        day = f.filter(pl.col("clear_sky_ghi_w_m2") > DAYTIME_CLEAR_SKY_W_M2)
        entry["share_ghi_above_1p2_clear"] = float(
            (day["ghi_w_m2"] > 1.2 * day["clear_sky_ghi_w_m2"]).mean()  # ty: ignore[invalid-argument-type]
        )
        entry["daytime_zero_ghi_rows"] = int((day["ghi_w_m2"] == 0.0).sum())
        entry["max_abs_ghi_minus_beam_plus_diffuse"] = float(
            (f["ghi_w_m2"] - f["bhi_w_m2"] - f["dhi_direct_w_m2"]).abs().max()  # ty: ignore[invalid-argument-type]
        )
        entry["hour_of_day_mean_ghi_summer_utc"] = (
            f.filter(pl.col("time").dt.month().is_in([6, 7, 8]))
            .with_columns(hour=(pl.col("time") - timedelta(minutes=7)).dt.hour())
            .group_by("hour")
            .agg(pl.col("ghi_w_m2").mean())
            .sort("hour")["ghi_w_m2"]
            .round(1)
            .to_list()
        )
        entry["stuck_daytime_runs_over_2h"] = _stuck_runs(frame=f)
        entry["monthly_clearness_deviations_informational"] = _monthly_clearness_steps(frame=f)
        entry["timestamp_alignment"] = _alignment(frame=f, coords=coords[site])
        out["sites"][site] = entry
        out["findings"] += _findings(site=site, entry=entry)
    return out


def _stuck_runs(*, frame: pl.DataFrame) -> int:
    """Return the number of daytime runs of identical non-zero GHI longer than 2 hours."""
    runs = (
        frame.with_columns(
            run=(pl.col("ghi_w_m2") != pl.col("ghi_w_m2").shift(1)).cum_sum(),
        )
        .group_by("run")
        .agg(
            n=pl.len(),
            value=pl.col("ghi_w_m2").first(),
            clear=pl.col("clear_sky_ghi_w_m2").min(),
        )
        .filter(
            (pl.col("n") > STUCK_RUN_STEPS)
            & (pl.col("value") > 0.0)
            & (pl.col("clear") > DAYTIME_CLEAR_SKY_W_M2)
        )
    )
    return runs.height


def _monthly_clearness_steps(*, frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Return the months whose mean clearness index is over 0.1 from the calendar month's."""
    monthly = (
        frame.filter(pl.col("clear_sky_ghi_w_m2") > DAYTIME_CLEAR_SKY_W_M2)
        .with_columns(
            month=pl.col("time").dt.truncate("1mo"),
            kt=pl.col("ghi_w_m2") / pl.col("clear_sky_ghi_w_m2"),
        )
        .group_by("month")
        .agg(kt=pl.col("kt").mean())
        .with_columns(calendar_month=pl.col("month").dt.month())
        .with_columns(climate=pl.col("kt").mean().over("calendar_month"))
        .with_columns(deviation=pl.col("kt") - pl.col("climate"))
        .filter(pl.col("deviation").abs() > 0.1)
        .sort("month")
    )
    return [
        {"month": r["month"].strftime("%Y-%m"), "deviation": round(r["deviation"], 3)}
        for r in monthly.iter_rows(named=True)
    ]


def _alignment(*, frame: pl.DataFrame, coords: tuple[float, float]) -> dict[str, float]:
    """Return the correlation of clear-sky GHI with the sun's elevation at three offsets.

    The best of the three fixes the label convention. An end-labelled 15 minutes correlates best
    at the midpoint, 7.5 minutes before the stamp.
    """
    sample = frame.filter(pl.col("time").dt.ordinal_day() % 5 == 0)
    out = {}
    for name, offset in (("start", 15.0), ("midpoint", 7.5), ("end", 0.0)):
        stamps = sample["time"] - timedelta(minutes=offset)
        zenith, _ = solar_position(stamps=stamps, latitude=coords[0], longitude=coords[1])
        cos_z = np.clip(np.cos(np.radians(zenith)), 0.0, None)
        out[name] = round(
            float(np.corrcoef(cos_z, sample["clear_sky_ghi_w_m2"].to_numpy())[0, 1]), 5
        )
    return out


def _findings(*, site: str, entry: dict[str, Any]) -> list[str]:
    """Return the checks of one site's entry that did not pass, as short sentences."""
    found = []
    if entry["rows"] != entry["expected_rows"] or entry["gaps"]:
        found.append(f"{site}: {entry['gaps']} missing 15-minute stamps")
    if entry["duplicate_keys"]:
        found.append(f"{site}: {entry['duplicate_keys']} duplicate stamps")
    if any(entry["nulls"].values()) or any(entry["nans"].values()):
        found.append(f"{site}: nulls {entry['nulls']} or NaNs {entry['nans']}")
    lo, hi = CLEAR_SKY_RANGE_W_M2
    if not lo <= entry["clear_sky_annual_max_w_m2"] <= hi:
        found.append(f"{site}: clear-sky maximum {entry['clear_sky_annual_max_w_m2']:.0f} W/m2")
    if entry["ranges"]["ghi_w_m2"][0] < 0.0 or entry["ranges"]["ghi_w_m2"][1] > GHI_CEILING_W_M2:
        found.append(f"{site}: GHI outside 0 to {GHI_CEILING_W_M2}")
    if entry["ranges"]["dhi_direct_w_m2"][1] > DHI_CEILING_W_M2:
        found.append(f"{site}: DHI above {DHI_CEILING_W_M2}")
    if entry["max_abs_ghi_minus_beam_plus_diffuse"] > CONSISTENCY_TOLERANCE_W_M2:
        found.append(f"{site}: GHI differs from beam plus diffuse")
    if entry["timestamp_alignment"]["midpoint"] < max(
        entry["timestamp_alignment"]["start"], entry["timestamp_alignment"]["end"]
    ):
        found.append(f"{site}: clear-sky GHI does not correlate best at the 15-minute midpoint")
    if entry["stuck_daytime_runs_over_2h"]:
        found.append(f"{site}: {entry['stuck_daytime_runs_over_2h']} stuck daytime runs")
    return found


def validate_other_inputs(*, frame: pl.DataFrame) -> dict[str, Any]:
    """Validate the ERA5 columns, the PV_Live columns, and the ERA5-CAMS timing on the joined frame.

    Args:
        frame: The output of `build_frame`.

    Returns:
        Per series: ERA5 coverage and ranges, the lag (in half-hours) at which ERA5 shortwave
        correlates best with CAMS, PV_Live's capacity steps, and PV_Live's coverage.
    """
    out: dict[str, Any] = {}
    for series in common.SERIES:
        f = frame.filter(pl.col("time_series_id") == series)
        era = f.filter(pl.col("temp_c").is_not_null())
        entry: dict[str, Any] = {
            "era5_rows": era.height,
            "era5_last": common.latest(series=era["time"]).isoformat(),
            "temp_range_c": [
                common.as_float(value=era["temp_c"].min()),
                common.as_float(value=era["temp_c"].max()),
            ],
        }
        both = f.drop_nulls(["era5_ghi", "ghi"])
        corr = {}
        for lag in (-1, 0, 1):
            shifted = both.with_columns(e=pl.col("era5_ghi").shift(lag))
            valid = shifted.drop_nulls("e")
            corr[str(lag)] = round(float(np.corrcoef(valid["e"], valid["ghi"])[0, 1]), 4)
        entry["era5_cams_correlation_by_lag_half_hours"] = corr
        pv = f.drop_nulls("pv_capacity_mwp")
        steps = (
            pv.with_columns(previous=pl.col("pv_capacity_mwp").shift(1))
            .filter((pl.col("pv_capacity_mwp") - pl.col("previous")).abs() > 1.0)
            .select("time", "previous", "pv_capacity_mwp")
        )
        entry["pvlive_capacity_steps_mwp"] = [
            [r["time"].strftime("%Y-%m"), round(r["previous"], 1), round(r["pv_capacity_mwp"], 1)]
            for r in steps.iter_rows(named=True)
        ]
        entry["pvlive_first_updated_at"] = common.earliest(series=f["pv_updated_at"]).isoformat()
        entry["readings_finite_share"] = float(
            f.filter(pl.col("time") <= common.SELECTION_END)["y_mw"]
            .fill_null(float("nan"))
            .is_finite()
            .mean()  # ty: ignore[invalid-argument-type]
        )
        out[str(series)] = entry
    return out


def write_json(*, payload: dict[str, Any], target: Path) -> None:
    """Write `payload` as indented JSON, creating the folder."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1, default=str))


def run_validate() -> None:
    """Validate the CAMS files and their join, and write `inputs/validation.json`."""
    cams = read_cams15()
    main = pl.read_parquet(common.CAMS15_MAIN_PATH).filter(pl.col("site").is_in(["D1", "D6"]))
    new = pl.read_parquet(common.E751_CAMS15_PATH)
    report = validate_cams(cams=cams, coords=coordinates())
    report["seam"] = seam_check(main=main, new=new)
    previous = common.E751_CAMS15_PATH.parent / "validation.json"
    if previous.exists():
        report["experiment_751_validation_keys"] = sorted(json.loads(previous.read_text()))
    write_json(payload=report, target=common.VALIDATION_PATH)
    print(json.dumps({"findings": report["findings"], "seam": report["seam"]}, indent=1))


def run_build() -> None:
    """Build the joined frame, validate the non-CAMS inputs, and write the frame and its sources."""
    readings = load_readings()
    frame = build_frame(readings=readings)
    common.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(common.FRAME_PATH)
    write_json(payload=source_max_times(frame=frame), target=common.SOURCES_PATH)
    other = validate_other_inputs(frame=frame)
    existing = (
        json.loads(common.VALIDATION_PATH.read_text()) if common.VALIDATION_PATH.exists() else {}
    )
    existing["other_inputs"] = other
    write_json(payload=existing, target=common.VALIDATION_PATH)
    print(json.dumps(other, indent=1))


def main() -> None:
    """Dispatch `validate` or `build`."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "validate":
        run_validate()
    elif command == "build":
        run_build()
    else:
        print("usage: e00755_inputs.py validate | build", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()


# --- per-series arrays for the fits ------------------------------------------------------------

TRAILING_STEPS: Final[tuple[int, int]] = (48, 144)
"""The trailing temperature means of 24 hours and 72 hours, in half-hours."""
HOLIDAY_YEARS: Final[range] = range(2019, 2029)


@dataclass(frozen=True)
class SiteData:
    """One series' arrays on the half-hour grid, the input of both capacity methods.

    Every array has one entry per half-hour in `time`, which holds the END of the half-hour as a
    naive `datetime64[us]` in UTC. A derived array at row `i` reads only rows up to `i`, except the
    day-mean cloud `cloud_day`, which reads the same UTC day; the windows of the fits end at a
    midnight, so no window row reads a later day.
    """

    series: int
    time: np.ndarray
    y: np.ndarray
    temp: np.ndarray
    temp_24h: np.ndarray
    temp_72h: np.ndarray
    ghi: np.ndarray
    clear: np.ndarray
    cloud: np.ndarray
    cloud_day: np.ndarray
    u_dc: np.ndarray
    s_ac: np.ndarray
    s_ac_mix: np.ndarray
    knee: dict[float, np.ndarray]
    slot: np.ndarray
    daytype: np.ndarray
    day_of_year: np.ndarray
    holiday: np.ndarray
    pv_capacity: np.ndarray
    pv_generation: np.ndarray
    era5_ghi: np.ndarray
    zenith: np.ndarray
    azimuth: np.ndarray


def trailing_mean(*, values: np.ndarray, steps: int) -> np.ndarray:
    """Return each row's mean over the `steps` rows up to and including it, ignoring NaN.

    A row whose window holds no finite value is NaN. Only earlier rows are read.
    """
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    csum = np.concatenate([[0.0], np.cumsum(filled)])
    ccount = np.concatenate([[0], np.cumsum(finite)])
    index = np.arange(len(values)) + 1
    lower = np.maximum(index - steps, 0)
    total = csum[index] - csum[lower]
    count = ccount[index] - ccount[lower]
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


FORWARD_FILL_MAX_STEPS: Final[int] = 6
"""A temperature gap longer than this stays NaN: 6 half-hours is 3 hours."""


def forward_fill(*, values: np.ndarray, max_steps: int = FORWARD_FILL_MAX_STEPS) -> np.ndarray:
    """Return `values` with each NaN replaced by the latest earlier finite value (NaN if none).

    A NaN more than `max_steps` positions after that finite value stays NaN.
    """
    positions = np.arange(len(values))
    index = np.where(np.isfinite(values), positions, -1)
    np.maximum.accumulate(index, out=index)
    fresh = (index >= 0) & (positions - index <= max_steps)
    return np.where(fresh, values[np.maximum(index, 0)], np.nan)


def calendar_arrays(*, time: np.ndarray) -> dict[str, np.ndarray]:
    """Return `slot` (0 to 47), `daytype`, `day_of_year`, and `holiday` of end-labelled stamps.

    The calendar day is the UTC day of the half-hour's start. Day type 0 is Monday to Friday, 1 is
    Saturday, and 2 is Sunday or an English bank holiday.
    """
    import holidays

    start = time - np.timedelta64(30, "m")
    day = start.astype("datetime64[D]")
    slot = ((start - day) / np.timedelta64(30, "m")).astype(np.int64)
    weekday = (day.astype(np.int64) + 3) % 7  # 1970-01-01 was a Thursday; Monday is 0
    calendar = holidays.country_holidays("GB", subdiv="ENG", years=list(HOLIDAY_YEARS))
    holiday_days = np.array(sorted(np.datetime64(d, "D") for d in calendar), dtype="datetime64[D]")
    is_holiday = np.isin(day, holiday_days)
    daytype = np.where(is_holiday | (weekday == 6), 2, np.where(weekday == 5, 1, 0))
    year_start = day.astype("datetime64[Y]").astype("datetime64[D]")
    return {
        "slot": slot,
        "daytype": daytype.astype(np.int64),
        "day_of_year": (day - year_start).astype(np.int64),
        "holiday": is_holiday.astype(np.float64),
    }


def cloud_arrays(
    *, time: np.ndarray, ghi: np.ndarray, clear: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return experiment 474's two cloud terms: the half-hour cloud and the day-mean cloud.

    Both are `1 - GHI / clear-sky GHI` clipped to 0 to 1 at daylight half-hours and 0 at night.
    The day-mean is constant over the daylight half-hours of one UTC day.
    """
    daylight = clear > common.DAYLIGHT_CLEAR_SKY_W_M2
    cloud = np.where(daylight, np.clip(1.0 - ghi / np.maximum(clear, 1e-9), 0.0, 1.0), 0.0)
    cloud = np.nan_to_num(cloud, nan=0.0)
    day = (time - np.timedelta64(30, "m")).astype("datetime64[D]").astype(np.int64)
    first = day.min()
    total = np.bincount(day - first, weights=np.where(daylight, cloud, 0.0))
    count = np.bincount(day - first, weights=daylight.astype(np.float64))
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return cloud, np.where(daylight, mean[day - first], 0.0)


def site_data(*, frame: pl.DataFrame, series: int) -> SiteData:
    """Build one series' `SiteData` from the joined frame.

    Args:
        frame: The output of `build_frame` (or a frame with the same columns).
        series: 28 or 27.

    Returns:
        The arrays, sorted by time, with temperature forward-filled over short gaps only through
        earlier values.
    """
    f = frame.filter(pl.col("time_series_id") == series).sort("time")
    time = f["time"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")

    def col(name: str) -> np.ndarray:
        return f[name].cast(pl.Float64).fill_null(float("nan")).to_numpy()

    temp = forward_fill(values=col("temp_c"))
    ghi, clear = col("ghi"), col("clear")
    cloud, cloud_day = cloud_arrays(time=time, ghi=ghi, clear=clear)
    cal = calendar_arrays(time=time)
    return SiteData(
        series=series,
        time=time,
        y=col("y_mw"),
        temp=temp,
        temp_24h=trailing_mean(values=temp, steps=TRAILING_STEPS[0]),
        temp_72h=trailing_mean(values=temp, steps=TRAILING_STEPS[1]),
        ghi=ghi,
        clear=clear,
        cloud=cloud,
        cloud_day=cloud_day,
        u_dc=col("u_dc_mix"),
        s_ac=col("s_ac"),
        s_ac_mix=col("s_ac_mix"),
        knee={k: col(knee_column(knee=k)) for k in common.KNEE_GRID},
        slot=cal["slot"],
        daytype=cal["daytype"],
        day_of_year=cal["day_of_year"],
        holiday=cal["holiday"],
        pv_capacity=col("pv_capacity_mwp"),
        pv_generation=col("pv_generation_mw"),
        era5_ghi=col("era5_ghi"),
        zenith=col("zenith_deg"),
        azimuth=col("azimuth_deg"),
    )


def window_rows(*, site: SiteData, start: datetime, end: datetime) -> np.ndarray:
    """Return the row positions with `start < time <= end` (stamps are end-labelled)."""
    lo = common.np_us(moment=start)
    hi = common.np_us(moment=end)
    return np.flatnonzero((site.time > lo) & (site.time <= hi))
