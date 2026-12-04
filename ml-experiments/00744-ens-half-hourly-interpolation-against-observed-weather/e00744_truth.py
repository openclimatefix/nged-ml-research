"""Build experiment 744's truth series: observed and reanalysed weather on regular grids.

Experiment 744 rebuilds known weather from its own 3-hourly or 6-hourly windows (Test 1) and
scores ENS forecasts against it (Test 2). This module turns each truth on disk into one
`TruthSeries` per point and group: a regular grid of end labels with NaN where the truth has no
value. It also extracts SARAH-3 at the experiment's points into a private cache, because reading
2,090 daily satellite files is the slowest step of Test 1.

Conventions, as the plan states them:

- CAMS (hourly and 15-minute), MIDAS Open radiation, and ERA5's accumulations are means over the
  period ending at the label.
- A SARAH-3 snapshot stamped at slot s stands for the half-hour ending at s + 30 minutes, as the
  SARAH-3 README found against CAMS.
- ERA5's and MIDAS Open's instantaneous variables are values at the label. MIDAS Open wind is a
  10-minute mean ending 10 minutes before the label, treated as the value at the label.
"""

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import e00744_common as common
import h5py
import numpy as np
import polars as pl

type Truth = Literal["cams", "sarah", "midas_radiation", "cams15", "era5", "midas"]
type Group = Literal[
    "shortwave",
    "longwave",
    "precipitation",
    "temperature",
    "dew_point",
    "wind_10m",
    "wind_100m",
    "surface_pressure",
]
type SeriesKind = Literal["period", "instant"]

GROUPS: Final[tuple[Group, ...]] = (
    "shortwave",
    "longwave",
    "precipitation",
    "temperature",
    "dew_point",
    "wind_10m",
    "wind_100m",
    "surface_pressure",
)
TRUTHS_OF: Final[dict[Group, tuple[Truth, ...]]] = {
    "shortwave": ("cams", "sarah", "midas_radiation", "cams15"),
    "longwave": ("era5",),
    "precipitation": ("era5",),
    "temperature": ("midas", "era5"),
    "dew_point": ("midas", "era5"),
    "wind_10m": ("midas", "era5"),
    "wind_100m": ("era5",),
    "surface_pressure": ("era5",),
}
"""Every truth of each group, the primary truths first (CAMS and SARAH-3 both primary for
shortwave; ERA5 for longwave, precipitation, 100 m wind, and surface pressure; MIDAS Open for
temperature, dew point, and 10 m wind)."""
PRIMARY_TRUTHS: Final[dict[Group, tuple[Truth, ...]]] = {
    "shortwave": ("cams", "sarah"),
    "longwave": ("era5",),
    "precipitation": ("era5",),
    "temperature": ("midas",),
    "dew_point": ("midas",),
    "wind_10m": ("midas",),
    "wind_100m": ("era5",),
    "surface_pressure": ("era5",),
}
KIND_OF: Final[dict[Group, SeriesKind]] = {
    "shortwave": "period",
    "longwave": "period",
    "precipitation": "period",
    "temperature": "instant",
    "dew_point": "instant",
    "wind_10m": "instant",
    "wind_100m": "instant",
    "surface_pressure": "instant",
}
ERA5_VARIABLES: Final[dict[Group, tuple[str, ...]]] = {
    "shortwave": ("ssrd",),
    "longwave": ("strd",),
    "precipitation": ("tp",),
    "temperature": ("t2m",),
    "dew_point": ("t2m", "d2m"),
    "wind_10m": ("u10", "v10"),
    "wind_100m": ("u100", "v100"),
    "surface_pressure": ("sp",),
}
SARAH_DIR: Final[Path] = common.WEATHER_DIR / "SARAH-3" / "SIS"
CAMS15_PATH: Final[Path] = (
    common.WEATHER_DIR / "CAMS" / "fifteen_minute" / "cams_fifteen_minute.parquet"
)
SARAH_FILL: Final[int] = -999
TRUTH_SPANS: Final[dict[Truth, tuple[date, date]]] = {
    "cams": (date(2019, 9, 1), date(2026, 6, 30)),
    "sarah": (date(2021, 1, 1), date(2026, 6, 30)),
    "cams15": (date(2024, 4, 1), date(2026, 6, 30)),
    "midas_radiation": (date(2017, 1, 1), date(2025, 12, 31)),
    "era5": (date(2019, 9, 1), date(2026, 6, 30)),
    "midas": (date(2017, 1, 1), date(2025, 12, 31)),
}
"""Each truth's span on disk, cut at 2026-06-30: Test 1's default first and last day."""
SARAH_LAG_SLOTS: Final[tuple[int, ...]] = (-2, -1, 0, 1, 2)
"""The lags scanned, in half-hour slots added to the convention (slot s ends at s + 30 minutes)."""
MIN_HOURLY_SHARE: Final[float] = 0.8
"""A MIDAS Open station is scored when at least this share of the hours between its first and last
complete hour inside the scored span has a value."""


def primary_truths(group: Group) -> tuple[Truth, ...]:
    """Return a group's primary truths: for shortwave, 15-minute CAMS replaces SARAH-3 if present.

    The decision rule makes 15-minute CAMS a primary truth, and SARAH-3 secondary, if the
    15-minute download lands before the run.
    """
    if group == "shortwave" and CAMS15_PATH.exists():
        return ("cams", "cams15")
    return PRIMARY_TRUTHS[group]


@dataclass(frozen=True)
class TruthSeries:
    """One point's truth for one group, on a regular grid of end labels.

    Attributes:
        truth: The truth's name.
        group: The variable group.
        site: The point's anonymous label.
        latitude: The point's latitude (degrees), used only for its clear sky.
        longitude: The point's longitude (degrees).
        kind: "period" for a mean over the step ending at the label, "instant" for a value at it.
        resolution_hours: The step between labels, in hours.
        times: The end labels, in hours since 1970, evenly spaced.
        values: The arrays, each shape (len(times),): `value` for one variable; `u` and `v` for
            wind; `temperature` and `dew_point` for dew point.
        reliability: CAMS's per-sample reliability, if any.
    """

    truth: Truth
    group: Group
    site: str
    latitude: float
    longitude: float
    kind: SeriesKind
    resolution_hours: float
    times: np.ndarray
    values: dict[str, np.ndarray]
    reliability: np.ndarray | None = field(default=None)


def _regular(
    *, frame: pl.DataFrame, columns: list[str], first: datetime, last: datetime, step_hours: float
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Reindex a `time`-keyed frame onto a regular grid from `first` to `last` inclusive."""
    grid = pl.datetime_range(
        first, last, interval=f"{int(step_hours * 60)}m", time_zone="UTC", eager=True
    ).dt.cast_time_unit("us")
    full = pl.DataFrame({"time": grid}).join(
        frame.select("time", *columns).with_columns(pl.col("time").dt.cast_time_unit("us")),
        on="time",
        how="left",
        validate="1:1",
    )
    return common.hours_of(full["time"]), {
        c: full[c].cast(pl.Float64).fill_nan(None).to_numpy().astype(np.float64) for c in columns
    }


def _bounds(*, first_day: date, last_day: date) -> tuple[datetime, datetime]:
    """Return the first and last end labels that cover whole UTC days first_day..last_day."""
    first = datetime(first_day.year, first_day.month, first_day.day, tzinfo=common.EPOCH.tzinfo)
    last = datetime(last_day.year, last_day.month, last_day.day, tzinfo=common.EPOCH.tzinfo)
    return first, last + timedelta(days=1)


def solar_points() -> pl.DataFrame:
    """Return the 28 farm and demand points: `site`, `latitude`, `longitude`, `kind`."""
    return pl.concat([common.farm_points(), common.demand_points()], how="vertical_relaxed")


def sarah_points() -> pl.DataFrame:
    """Return SARAH-3's 238 points: the 28 farm and demand points, 10 stations, 200 random cells."""
    stations = common.midas_stations(kind="radiation").join(
        common.midas_radiation().select("site").unique(), on="site", how="inner"
    )
    return pl.concat(
        [
            solar_points(),
            stations.with_columns(kind=pl.lit("station")),
            common.random_cell_points(),
        ],
        how="vertical_relaxed",
    )


def extract_sarah(
    *, points: pl.DataFrame, first_day: date, last_day: date, cache: Path
) -> pl.DataFrame:
    """Extract SARAH-3 SIS at each point's nearest grid cell, writing the result to `cache`.

    Args:
        points: The points, with `site`, `latitude`, and `longitude`.
        first_day: The first day read.
        last_day: The last day read.
        cache: The Parquet file the extraction is written to and read back from.

    Returns:
        `site`, `time` (the half-hour end label, slot plus 30 minutes), `ghi` (W/m2; null for a
        void slot or a fill value).
    """
    if cache.exists():
        return pl.read_parquet(cache)
    frames = []
    day = first_day
    rows_y = rows_x = None
    while day <= last_day:
        path = SARAH_DIR / f"SISin{day:%Y%m%d}0000004UD10001I1UD.nc"
        if path.exists():
            with h5py.File(path, "r") as handle:
                if rows_y is None:
                    lat = handle["lat"][:]
                    lon = handle["lon"][:]
                    rows_y = np.array([int(np.argmin(np.abs(lat - v))) for v in points["latitude"]])
                    rows_x = np.array(
                        [int(np.argmin(np.abs(lon - v))) for v in points["longitude"]]
                    )
                sis = handle["SIS"][:].astype(np.float64)
                status = handle["record_status"][:]
                hours = handle["time"][:]
            values = sis[:, rows_y, rows_x]
            values[values == SARAH_FILL] = np.nan
            values[status != 0, :] = np.nan
            slot = datetime(1983, 1, 1)  # naive, made UTC below  # noqa: DTZ001
            ends = [slot + timedelta(hours=float(h) + 0.5) for h in hours]
            frames.append(
                pl.DataFrame(
                    {
                        "site": np.repeat(points["site"].to_numpy(), len(ends)),
                        "time": np.tile(np.array(ends, dtype="datetime64[us]"), len(points)),
                        "ghi": values.T.reshape(-1),
                    }
                ).with_columns(pl.col("time").dt.replace_time_zone("UTC"))
            )
        day += timedelta(days=1)
    table = pl.concat(frames).with_columns(pl.col("ghi").fill_nan(None))
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(cache.with_suffix(".tmp"))
    cache.with_suffix(".tmp").rename(cache)
    return table


def sarah_lag_scan(*, sarah: pl.DataFrame, cams: pl.DataFrame) -> pl.DataFrame:
    """Score SARAH-3 against CAMS hourly at each lag of `SARAH_LAG_SLOTS`.

    At lag k, every SARAH-3 half-hour label moves by k half-hours; the two half-hours ending at
    h - 30 minutes and h then make the hour ending at h, which is compared with CAMS's hour ending
    at h at the points both truths share. Lag 0 is the convention that Test 1 uses.

    Args:
        sarah: SARAH-3 as `site`, `time` (half-hour end label), `ghi`.
        cams: CAMS hourly as `site`, `time` (hour end label), `ghi`.

    Returns:
        `lag_minutes`, `mae` (W/m2), and `n` (hours compared), one row per lag.
    """
    rows = []
    for slots in SARAH_LAG_SLOTS:
        hourly = (
            sarah.drop_nulls("ghi")
            .with_columns(time=pl.col("time").dt.offset_by(f"{30 * slots}m"))
            .with_columns(
                time=pl.col("time").dt.offset_by("-1m").dt.truncate("1h").dt.offset_by("1h")
            )
            .group_by("site", "time")
            .agg(sarah=pl.col("ghi").mean(), n=pl.len())
            .filter(pl.col("n") == 2)
        )
        joined = hourly.join(
            cams.select("site", "time", "ghi").drop_nulls("ghi"), on=["site", "time"]
        )
        rows.append(
            {
                "lag_minutes": 30 * slots,
                "mae": joined.select((pl.col("sarah") - pl.col("ghi")).abs().mean()).item(),
                "n": joined.height,
            }
        )
    return pl.DataFrame(rows)


def check_sarah_convention(*, sarah: pl.DataFrame, record: Path) -> None:
    """Run the lag scan at the points shared with CAMS, write it, and raise unless lag 0 wins.

    Args:
        sarah: SARAH-3 as `site`, `time` (half-hour end label), `ghi`.
        record: The CSV the scan is written to.

    Raises:
        ValueError: If no scanned point has CAMS, or another lag has a lower error than lag 0.
    """
    cams = common.cams_hourly()
    shared = sarah.filter(pl.col("site").is_in(cams["site"].unique().to_list()))
    if shared.is_empty():
        msg = "the SARAH-3 lag scan needs at least one point that CAMS also covers"
        raise ValueError(msg)
    scan = sarah_lag_scan(sarah=shared, cams=cams)
    record.parent.mkdir(parents=True, exist_ok=True)
    scan.write_csv(record)
    print(f"SARAH-3 lag scan against CAMS:\n{scan}", flush=True)
    best = int(scan.sort("mae")["lag_minutes"][0])
    if best != 0:
        msg = f"SARAH-3's label convention is off: lag {best} minutes beats lag 0 against CAMS"
        raise ValueError(msg)


def shortwave_series(
    *, truth: Truth, first_day: date, last_day: date, sites: list[str] | None, sarah_cache: Path
) -> list[TruthSeries]:
    """Return the shortwave truth series of one truth."""
    first, last = _bounds(first_day=first_day, last_day=last_day)
    out: list[TruthSeries] = []
    if truth == "cams":
        points = solar_points()
        table = common.cams_hourly()
        step, columns = 1.0, ["ghi", "reliability"]
    elif truth == "midas_radiation":
        table = common.midas_radiation()
        points = common.midas_stations(kind="radiation").join(
            table.select("site").unique(), on="site"
        )
        step, columns = 1.0, ["ghi"]
    elif truth == "sarah":
        points = sarah_points()
        if sites is not None:
            points = points.filter(pl.col("site").is_in(sites))
        table = extract_sarah(
            points=points, first_day=first_day, last_day=last_day, cache=sarah_cache
        )
        check_sarah_convention(sarah=table, record=sarah_cache.with_suffix(".lag_scan.csv"))
        step, columns = 0.5, ["ghi"]
    else:
        if not CAMS15_PATH.exists():
            return []
        points = solar_points()
        quarter = pl.read_parquet(CAMS15_PATH)
        # Two 15-minute means ending at t - 15 min and t make the half-hour ending at t; the
        # half-hour's reliability is the lower of the two.
        table = (
            quarter.with_columns(time=pl.col("time").dt.offset_by("15m").dt.truncate("30m"))
            .group_by("site", "time")
            .agg(
                ghi=pl.col("ghi_w_m2").mean(),
                reliability=pl.col("reliability").min(),
                n=pl.len(),
            )
            .filter(pl.col("n") == 2)
            .drop("n")
        )
        step, columns = 0.5, ["ghi", "reliability"]
    if sites is not None:
        points = points.filter(pl.col("site").is_in(sites))
    for row in points.iter_rows(named=True):
        frame = table.filter(pl.col("site") == row["site"])
        if frame.is_empty():
            continue
        times, values = _regular(
            frame=frame,
            columns=columns,
            first=first + timedelta(hours=step),
            last=last,
            step_hours=step,
        )
        out.append(
            TruthSeries(
                truth=truth,
                group="shortwave",
                site=row["site"],
                latitude=row["latitude"],
                longitude=row["longitude"],
                kind="period",
                resolution_hours=step,
                times=times,
                values={"value": values["ghi"]},
                reliability=values.get("reliability"),
            )
        )
    return out


def era5_series(
    *, group: Group, first_day: date, last_day: date, sites: list[str] | None
) -> list[TruthSeries]:
    """Return ERA5's series of one group at every `stage1_box` grid point (or the named ones)."""
    first, last = _bounds(first_day=first_day, last_day=last_day)
    names = ERA5_VARIABLES[group]
    tables = {name: common.era5(variable=name) for name in names}
    keys = tables[names[0]].select("latitude", "longitude").unique().sort("latitude", "longitude")
    kind = KIND_OF[group]
    out: list[TruthSeries] = []
    for row in keys.iter_rows(named=True):
        label = common.era5_label(row["latitude"], row["longitude"])
        if sites is not None and label not in sites:
            continue
        merged = None
        for name in names:
            part = (
                tables[name]
                .filter(
                    (pl.col("latitude") == row["latitude"])
                    & (pl.col("longitude") == row["longitude"])
                )
                .select("time", pl.col("value").alias(name))
            )
            merged = (
                part if merged is None else merged.join(part, on="time", how="full", coalesce=True)
            )
        assert merged is not None
        start = first + timedelta(hours=1) if kind == "period" else first
        times, values = _regular(
            frame=merged, columns=list(names), first=start, last=last, step_hours=1.0
        )
        if group == "precipitation":
            values = {"value": np.maximum(values["tp"], 0.0)}
        elif group in ("wind_10m", "wind_100m"):
            u, v = names
            values = {"u": values[u], "v": values[v]}
        elif group == "dew_point":
            values = {"temperature": values["t2m"], "dew_point": values["d2m"]}
        else:
            values = {"value": values[names[0]]}
        out.append(
            TruthSeries(
                truth="era5",
                group=group,
                site=label,
                latitude=row["latitude"],
                longitude=row["longitude"],
                kind=kind,
                resolution_hours=1.0,
                times=times,
                values=values,
            )
        )
    return out


def midas_series(
    *, group: Group, first_day: date, last_day: date, sites: list[str] | None
) -> list[TruthSeries]:
    """Return MIDAS Open's hourly series of one group (temperature, dew point, or 10 m wind)."""
    first, last = _bounds(first_day=first_day, last_day=last_day)
    table = common.midas_hourly().filter((pl.col("time") >= first) & (pl.col("time") <= last))
    stations = common.midas_stations(kind="weather")
    needed = {
        "temperature": ["temperature"],
        "dew_point": ["temperature", "dew_point"],
        "wind_10m": ["wind_speed", "wind_direction"],
    }[group]
    if group == "wind_10m":
        raw = (
            pl.scan_parquet(common.WEATHER_DIR / "MIDAS-OPEN" / "uk_hourly_weather_obs.parquet")
            .select(
                site=pl.col("src_id"),
                time=pl.col("time"),
                wind_direction=pl.col("wind_direction"),
            )
            .unique(subset=["site", "time"], keep="first")
            .collect()
        )
        table = table.join(raw, on=["site", "time"], how="left")
    out: list[TruthSeries] = []
    candidates = 0
    for site, frame in table.group_by("site", maintain_order=True):
        name = str(site[0])
        if sites is not None and name not in sites:
            continue
        complete = frame.drop_nulls(subset=needed)
        if complete.is_empty():
            continue
        candidates += 1
        # Completeness is judged over the station's active span inside the scored span, so a
        # station that opened or closed part-way is kept for the years it reported.
        active_first, active_last = complete["time"].min(), complete["time"].max()
        active_hours = (active_last - active_first).total_seconds() / 3600 + 1  # ty: ignore[unsupported-operator]
        if complete.height < MIN_HOURLY_SHARE * active_hours:
            continue
        position = stations.filter(pl.col("site") == name)
        if position.is_empty():
            continue
        times, values = _regular(
            frame=frame, columns=needed, first=first, last=last, step_hours=1.0
        )
        if group == "wind_10m":
            radians = np.radians(values["wind_direction"])
            speed = values["wind_speed"]
            values = {"u": -speed * np.sin(radians), "v": -speed * np.cos(radians)}
        elif group == "temperature":
            values = {"value": values["temperature"]}
        out.append(
            TruthSeries(
                truth="midas",
                group=group,
                site=name,
                latitude=float(position["latitude"][0]),
                longitude=float(position["longitude"][0]),
                kind="instant",
                resolution_hours=1.0,
                times=times,
                values=values,
            )
        )
    print(
        f"MIDAS Open {group}: {len(out)} of {candidates} stations with values are scored "
        f"(at least {MIN_HOURLY_SHARE:.0%} of hours present over each station's active span)",
        flush=True,
    )
    return out


def truth_series(
    *,
    truth: Truth,
    group: Group,
    first_day: date,
    last_day: date,
    sites: list[str] | None,
    sarah_cache: Path,
) -> list[TruthSeries]:
    """Return every series of one truth and group over whole UTC days first_day..last_day."""
    if group == "shortwave" and truth != "era5":
        return shortwave_series(
            truth=truth,
            first_day=first_day,
            last_day=last_day,
            sites=sites,
            sarah_cache=sarah_cache,
        )
    if truth == "era5":
        return era5_series(group=group, first_day=first_day, last_day=last_day, sites=sites)
    return midas_series(group=group, first_day=first_day, last_day=last_day, sites=sites)


def main() -> None:
    """Extract SARAH-3 at Test 2's points (farms, wind farms, demand points) for `--sarah`.

    The lag scan against CAMS runs on the extraction before it is used.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=date.fromisoformat, required=True)
    parser.add_argument("--last", type=date.fromisoformat, required=True)
    parser.add_argument("--sites", nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    points = pl.concat(
        [common.farm_points(), common.wind_points(), common.demand_points()],
        how="vertical_relaxed",
    )
    if args.sites is not None:
        points = points.filter(pl.col("site").is_in(args.sites))
    table = extract_sarah(points=points, first_day=args.first, last_day=args.last, cache=args.out)
    check_sarah_convention(sarah=table, record=args.out.with_suffix(".lag_scan.csv"))
    print(f"SARAH-3: {table.height:,} rows at {points.height} points written to {args.out}")


if __name__ == "__main__":
    main()
