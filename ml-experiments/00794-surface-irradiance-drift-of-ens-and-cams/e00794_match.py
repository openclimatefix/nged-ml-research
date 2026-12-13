"""Build experiment 794's matched table of station, CAMS, SARAH-3, ERA5, and ENS irradiance.

One row is one 3-hour window at one MIDAS Open radiation station. The window is the native ENS
window: the ENS value stamped at `window_end` is the mean over the 3 hours before the stamp
(experiment 744's convention). Only the 00 UTC run's windows 24 to 48 hours after the run are
used, so each window ends at 03, 06, 09, 12, 15, 18, 21, or 24 UTC and every ENS value was known
at the run time, before its window began. The other products are averaged over the same window.

- **Station.** MIDAS Open hourly global irradiation (kJ/m2, hour ending at the label) divided by
  3.6 for W/m2. A window needs all 3 hours. Rows with `ob_hour_count` other than 1 or a negative
  total are dropped, and the dropped counts are printed by flag code.
- **CAMS.** The hourly extract at the station (`e00794_fetch_cams_stations.py`), hour ending at
  the label. A window needs all 3 hours.
- **ERA5.** `ssrd` divided by 3600, hour ending at the label, at the nearest grid point and the
  mean of the 3 by 3 grid points around it.
- **SARAH-3.** Instantaneous half-hourly SIS at the nearest cell and the 3 by 3 mean. A slot
  stamped s stands for the half-hour ending at s plus 30 minutes. A window needs all 6 slots.
- **ENS.** Ensemble mean (51 members) of `downward_short_wave_radiation_flux_surface` at the
  nearest ENS cell and the mean of the nine cells at offsets of -0.25, 0, and +0.25 degrees in
  latitude and longitude from it (not nine adjacent hexagons).
- **Clear sky.** Production's Haurwitz half-hour clear-sky mean, averaged over the window's 6
  half-hours, and the sun's elevation at the window centre.

Run (cores 18 to 23, 1-thread BLAS):
`PYTHONPATH=ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather
taskset -c 18-23 .venv/bin/python ml-experiments/00794-*/e00794_match.py`
"""

import json
import multiprocessing
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import e00744_common as common
import h3
import h5py
import numpy as np
import polars as pl
from studies.sources import (
    MIDAS_OPEN_PRODUCT_DIR,
    ML_EXPERIMENTS_DATA_DIR,
    OBSERVATIONS_DOWNLOADS_DIR,
)

SLUG: Final[str] = "00794-surface-irradiance-drift-of-ens-and-cams"
SMOKE: Final[bool] = os.environ.get("E00794_SMOKE") == "1"
"""A smoke run reads days 1 to 14 of July and October, 2024 to 2026, into `.claude/scratch/`."""
DATA_DIR: Final[Path] = (
    Path(".claude/scratch/794_smoke") if SMOKE else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CACHE_DIR: Final[Path] = DATA_DIR / "private" / "cache"
CAMS_PATH: Final[Path] = (
    OBSERVATIONS_DOWNLOADS_DIR / "CAMS-at-MIDAS-stations" / "cams_at_midas_stations.parquet"
)
SARAH_DIR: Final[Path] = OBSERVATIONS_DOWNLOADS_DIR / "SARAH-3" / "SIS"
FIRST_RUN: Final[date] = date(2024, 7, 1) if SMOKE else date(2024, 1, 1)
LAST_RUN: Final[date] = date(2026, 10, 14) if SMOKE else date(2026, 11, 29)
SARAH_LAST_DAY: Final[date] = date(2026, 9, 21)
WORKERS: Final[int] = 5
GRID_STEP: Final[float] = 0.25
SARAH_FILL: Final[int] = -999
ENS_COLUMN: Final[str] = "downward_short_wave_radiation_flux_surface"
SECONDS_PER_HOUR: Final[float] = 3600.0
MIN_ELEVATION: Final[float] = 5.0


def in_scope(day: date) -> bool:
    """Return whether `day` is read: every day in range, or days 1 to 14 of July and October."""
    if not SMOKE:
        return FIRST_RUN <= day <= LAST_RUN
    return day.year in (2024, 2025, 2026) and day.month in (7, 10) and day.day <= 14


def stations() -> pl.DataFrame:
    """Return the 10 MIDAS Open radiation stations with `site`, `latitude`, `longitude`."""
    ids = (
        pl.scan_parquet(MIDAS_OPEN_PRODUCT_DIR / "uk_radiation_obs_hourly.parquet")
        .select("src_id")
        .unique()
        .collect()["src_id"]
        .to_list()
    )
    return common.midas_stations(kind="radiation").filter(pl.col("site").is_in(ids)).sort("site")


def neighbourhoods(*, points: pl.DataFrame, centres: np.ndarray, labels: list) -> dict:
    """Return, per site, the nearest label and the labels of its 3 by 3 neighbourhood.

    Args:
        points: Sites with `site`, `latitude`, `longitude`.
        centres: Array (N, 2) of latitude and longitude of the N candidate cells.
        labels: The N candidate labels.

    Returns:
        site -> {"nearest": label, "nine": [labels]}. The neighbourhood holds, for each offset
        (i, j) in -1..1, the cell closest to the nearest cell's position plus (i, j) steps of 0.25
        degrees; offsets with no cell nearby are left out.
    """
    out = {}
    for row in points.iter_rows(named=True):
        d = (centres[:, 0] - row["latitude"]) ** 2 + (
            (centres[:, 1] - row["longitude"]) * np.cos(np.radians(row["latitude"]))
        ) ** 2
        best = int(np.argmin(d))
        nine = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                target = centres[best] + np.array([i * GRID_STEP, j * GRID_STEP])
                dd = np.abs(centres - target).max(axis=1)
                k = int(np.argmin(dd))
                if dd[k] <= 0.5 * GRID_STEP:
                    nine.append(labels[k])
        out[row["site"]] = {"nearest": labels[best], "nine": sorted(set(nine))}
    return out


def ens_neighbourhoods(*, points: pl.DataFrame) -> dict:
    """Return the ENS cells (H3 index) of each station's nearest cell and 3 by 3 neighbourhood."""
    cells = common.ens_cells()
    centres = np.array([h3.cell_to_latlng(h3.int_to_str(c)) for c in cells])
    return neighbourhoods(points=points, centres=centres, labels=cells)


def _ens_day(args: tuple[date, dict]) -> pl.DataFrame | None:
    """Return one run's ensemble-mean shortwave per cell for windows 24 to 48 hours after it."""
    day, wanted = args
    run = datetime(day.year, day.month, day.day, tzinfo=UTC)
    if not common.ens_partition(run=run).exists():
        return None
    cells = sorted({c for v in wanted.values() for c in v["nine"]})
    frame = common.read_ens_run(run=run, cells=cells)
    frame = frame.filter(
        (pl.col("valid_time") > run + timedelta(hours=24))
        & (pl.col("valid_time") <= run + timedelta(hours=48))
    )
    mean = (
        frame.group_by("h3_index", "valid_time")
        .agg(ens=pl.col(ENS_COLUMN).mean(), members=pl.len(), nulls=pl.col(ENS_COLUMN).null_count())
        .with_columns(init_time=pl.lit(run).cast(pl.Datetime("us", "UTC")))
    )
    rows = []
    for site, v in wanted.items():
        near = mean.filter(pl.col("h3_index") == v["nearest"]).select(
            "init_time",
            "valid_time",
            ens=pl.col("ens"),
            members=pl.col("members"),
            nulls=pl.col("nulls"),
        )
        nine = (
            mean.filter(pl.col("h3_index").is_in(v["nine"]))
            .group_by("init_time", "valid_time")
            .agg(ens3=pl.col("ens").mean(), cells3=pl.len())
        )
        rows.append(
            near.join(nine, on=["init_time", "valid_time"], how="left").with_columns(
                site=pl.lit(site)
            )
        )
    return pl.concat(rows)


def ens_table(*, points: pl.DataFrame) -> pl.DataFrame:
    """Return the ENS windows for every run day, cached by calendar month."""
    wanted = ens_neighbourhoods(points=points)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    month = date(FIRST_RUN.year, FIRST_RUN.month, 1)
    while month <= LAST_RUN:
        nxt = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
        path = CACHE_DIR / f"ens_{month:%Y-%m}.parquet"
        if not path.exists():
            days = [month + timedelta(days=k) for k in range((nxt - month).days)]
            days = [d for d in days if in_scope(d)]
            with multiprocessing.Pool(WORKERS) as pool:
                results = pool.map(_ens_day, [(d, wanted) for d in days])
            parts_of_month = [r for r in results if r is not None]
            if not parts_of_month:
                month = nxt
                continue
            table = pl.concat(parts_of_month)
            table.write_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)
            print("ENS", month, table.height, flush=True)
        parts.append(pl.read_parquet(path))
        month = nxt
    return pl.concat(parts)


def sarah_table(*, points: pl.DataFrame) -> pl.DataFrame:
    """Return SARAH-3 at each station's nearest cell and 3 by 3 mean, half-hour end labels."""
    cache = CACHE_DIR / "sarah.parquet"
    if cache.exists():
        return pl.read_parquet(cache)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    lat = lon = None
    day = FIRST_RUN
    last_day = min(SARAH_LAST_DAY, LAST_RUN + timedelta(days=2))
    while day <= last_day:
        path = SARAH_DIR / f"SISin{day:%Y%m%d}0000004UD10001I1UD.nc"
        if path.exists() and in_scope(day):
            with h5py.File(path, "r") as handle:
                if lat is None:
                    lat, lon = handle["lat"][:], handle["lon"][:]
                    iy = [int(np.argmin(np.abs(lat - v))) for v in points["latitude"]]
                    ix = [int(np.argmin(np.abs(lon - v))) for v in points["longitude"]]
                sis = handle["SIS"][:].astype(np.float64)
                status = handle["record_status"][:]
                hours = handle["time"][:]
            sis[sis == SARAH_FILL] = np.nan
            sis[status != 0, :, :] = np.nan
            ends = np.array(
                [
                    np.datetime64("1983-01-01T00:00:00", "us")
                    + np.timedelta64(int((float(h) + 0.5) * 3600), "s")
                    for h in hours
                ]
            )
            for s, (y, x) in enumerate(zip(iy, ix, strict=True)):
                near = sis[:, y, x]
                block = sis[:, max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]
                frames.append(
                    pl.DataFrame(
                        {
                            "site": [points["site"][s]] * len(ends),
                            "time": ends,
                            "sarah": near,
                            "sarah3": np.nanmean(block.reshape(len(ends), -1), axis=1),
                        }
                    )
                )
        day += timedelta(days=1)
    table = pl.concat(frames).with_columns(
        pl.col("time").dt.replace_time_zone("UTC"),
        pl.col("sarah").fill_nan(None),
        pl.col("sarah3").fill_nan(None),
    )
    table.write_parquet(cache.with_suffix(".tmp"))
    cache.with_suffix(".tmp").rename(cache)
    return table


def to_windows(*, frame: pl.DataFrame, columns: list[str], count: int, step: str) -> pl.DataFrame:
    """Average end-labelled rows into 3-hour windows ending at 00, 03, ..., 21 UTC.

    Args:
        frame: Rows with `site`, `time` (the end label), and the value `columns`.
        columns: The value columns to average.
        count: Rows a complete window holds (3 hourly or 6 half-hourly).
        step: Unused label of the cadence, kept for the printed log.

    Returns:
        `site`, `window_end`, and the mean of each column over complete windows.
    """
    del step
    return (
        frame.with_columns(
            window_end=(pl.col("time") - pl.duration(seconds=1)).dt.truncate("3h")
            + pl.duration(hours=3)
        )
        .group_by("site", "window_end")
        .agg(*[pl.col(c).mean() for c in columns], n=pl.col(columns[0]).count())
        .filter(pl.col("n") == count)
        .drop("n")
    )


def midas_table(*, report: dict) -> pl.DataFrame:
    """Return hourly station irradiance in W/m2 and count what the row filter drops."""
    raw = pl.scan_parquet(MIDAS_OPEN_PRODUCT_DIR / "uk_radiation_obs_hourly.parquet").collect()
    report["midas_rows"] = raw.height
    report["midas_dropped_by_ob_hour_count"] = raw.filter(pl.col("ob_hour_count") != 1).height
    negative = raw.filter((pl.col("ob_hour_count") == 1) & (pl.col("glbl_irad_amt") < 0))
    report["midas_dropped_negative"] = negative.height
    report["midas_flag_counts_all"] = {
        str(r["glbl_irad_amt_q"]): r["len"]
        for r in raw.group_by("glbl_irad_amt_q").len().to_dicts()
    }
    return raw.filter((pl.col("ob_hour_count") == 1) & (pl.col("glbl_irad_amt") >= 0)).select(
        site=pl.col("src_id"),
        time=pl.col("time"),
        station=pl.col("glbl_irad_amt") / 3.6,
        flag=pl.col("glbl_irad_amt_q"),
    )


def era5_table(*, points: pl.DataFrame) -> pl.DataFrame:
    """Return hourly ERA5 shortwave (W/m2) at each station's nearest point and 3 by 3 mean."""
    era = common.era5(variable="ssrd")
    grid = era.select("latitude", "longitude").unique()
    centres = grid.to_numpy()
    labels = list(range(grid.height))
    hood = neighbourhoods(points=points, centres=centres, labels=labels)
    parts = []
    for site, v in hood.items():
        near = grid[v["nearest"]]
        nine = grid[v["nine"]]
        nearest_rows = era.join(near, on=["latitude", "longitude"]).select("time", era5="value")
        nine_rows = (
            era.join(nine, on=["latitude", "longitude"])
            .group_by("time")
            .agg(era53=pl.col("value").mean())
        )
        parts.append(nearest_rows.join(nine_rows, on="time").with_columns(site=pl.lit(site)))
    return pl.concat(parts)


def geometry(*, points: pl.DataFrame, ends: pl.Series, site: str) -> pl.DataFrame:
    """Return each window's clear-sky mean (W/m2) and the sun's elevation at its centre."""
    row = points.filter(pl.col("site") == site).row(0, named=True)
    hours = common.hours_of(ends)
    halves = hours[:, None] - np.array([2.5, 2.0, 1.5, 1.0, 0.5, 0.0])[None, :]
    flat = common.clear_sky(
        ends_hours=halves.reshape(-1), latitude=row["latitude"], longitude=row["longitude"]
    )
    clear = np.nanmean(flat.reshape(halves.shape), axis=1)
    elevation = common.solar_elevation(
        hours=hours - 1.5, latitude=row["latitude"], longitude=row["longitude"]
    )
    return pl.DataFrame(
        {"window_end": ends, "clear_sky": clear, "elevation": elevation}
    ).with_columns(site=pl.lit(site))


def main() -> None:
    """Build and write the matched table and a report of what each step dropped."""
    points = stations()
    report: dict[str, object] = {}
    midas = midas_table(report=report)
    station_w = to_windows(
        frame=midas.select("site", "time", "station", flag6=(pl.col("flag") == 6).cast(pl.Float64)),
        columns=["station", "flag6"],
        count=3,
        step="1h",
    )
    cams = pl.read_parquet(CAMS_PATH).select(
        site=pl.col("point_id").str.replace("midas_", ""),
        time="time",
        cams=pl.col("ghi_w_m2").cast(pl.Float64),
        reliability=pl.col("reliability").cast(pl.Float64),
    )
    cams_w = to_windows(frame=cams, columns=["cams", "reliability"], count=3, step="1h")
    era = era5_table(points=points)
    era_w = to_windows(
        frame=era.rename({"era5": "era5"}), columns=["era5", "era53"], count=3, step="1h"
    )
    sarah = sarah_table(points=points)
    sarah_w = to_windows(frame=sarah, columns=["sarah", "sarah3"], count=6, step="30m")
    ens = ens_table(points=points).rename({"valid_time": "window_end"})
    ends = ens["window_end"].unique().sort()
    geo = pl.concat([geometry(points=points, ends=ends, site=s) for s in points["site"]])
    matched = (
        ens.join(cams_w, on=["site", "window_end"], how="left")
        .join(station_w, on=["site", "window_end"], how="left")
        .join(era_w, on=["site", "window_end"], how="left")
        .join(sarah_w, on=["site", "window_end"], how="left")
        .join(geo, on=["site", "window_end"], how="left")
    )
    report["matched_rows"] = matched.height
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    matched.write_parquet(DATA_DIR / "matched.parquet")
    (DATA_DIR / "match_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
