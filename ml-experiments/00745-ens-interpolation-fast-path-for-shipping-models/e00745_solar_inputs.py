# ruff: noqa: E402
"""Build experiment 745's solar inputs: arm C (experiment 666's recipe), arm PM, and arm PMS.

Every recipe writes, per farm, every half-hour of every 00 UTC run from 2024-04-01 to 2026-10-31 on
the 14 day bands of experiment 666 (`e00666_solar_inputs.py`, which describes the rows and the 18
inputs): half-hours whose end lies 12 to 347.5 hours after the run, with the run read alone, so
every input is known at the run's origin (12:00 UTC on the run's day). The observed power
(`actual`) is read from experiment 666's stored inputs, joined on the run and the half-hour, and the
script asserts that the row keys and the null pattern of `actual` equal experiment 666's, so every
arm trains on the same target.

- **C** rebuilds experiment 666's recipe from today's ENS store with experiment 666's own functions
  (`read_members`, `read_extras`, `sun_grid`, `day_rows`, `build_day`): shortwave held at the
  window's clear-sky index, temperature and wind speed interpolated to the half-hour's midpoint, the
  four extras held flat in each window, and a half-hour counted as daylight when the mean cosine of
  the zenith over its 3-hour or 6-hour window is positive. `--check` compares every input column
  with experiment 666's stored file and prints the largest difference relative to the value
  (tolerance 1e-6); a difference is reported, not raised, and the rebuilt inputs are the control.
- **PM** (production's methods) passes each of the 51 members' native shortwave, longwave,
  temperature, dew point, surface pressure, precipitation, and 10 m wind components through
  `ml_core.features._nwp._upsample_nwp_to_half_hourly` with the farm's coordinates, the same call
  production makes. Each half-hour therefore gets the shortwave mean that production's
  `_resample_radiation` gives, the longwave mean of production's PCHIP through window midpoints,
  and the instantaneous variables interpolated linearly to the half-hour's end label, across the
  change from 3-hourly to 6-hourly stamps at lead 144 hours as the upsampler handles it. The 10 m
  wind speed is the length of the interpolated components, per member. The physics-lite power and
  the Faiman cell temperature are computed per member and summarised as mean and population
  standard deviation over the 51 members; relative humidity uses the Magnus formula on the
  ensemble-mean temperature and dew point; longwave, precipitation, and surface pressure are
  ensemble means. `daylight` is True when the sun is above the horizon at the half-hour's midpoint
  (pvlib's apparent zenith below 90 degrees); `daylight_window` is experiment 666's window rule,
  which arm PMw10 trains on. Inputs are filled where either flag is True.
- **PMS** is arm PM with each member's shortwave from experiment 743's mean-preserving spline
  (`e00743_solar_inputs.spline_resample_ghi`) instead of the upsampler's; phase S2 uses it only to
  attribute a remaining step to production's shortwave rescale, and no arm is fitted on it.

Each farm's file has a code-hash stamp; a rerun skips a file whose stamp matches and refuses to
overwrite one whose stamp differs.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        -p OOMPolicy=continue taskset -c 0-7 uv run --no-sync python \
        ml-experiments/00745-*/e00745_solar_inputs.py --inputs PM [--sites A] \
        [--init-from 2025-07-01 --init-to 2025-08-31] [--check]
"""

import argparse
import os
import resource
import time
import warnings
from datetime import UTC, datetime, timedelta
from itertools import batched
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_solar_inputs as old
import e00742_solar_inputs as e742  # ty: ignore[unresolved-import]
import e00743_solar_inputs as e743  # ty: ignore[unresolved-import]
import e00743_spline as spline  # ty: ignore[unresolved-import]
import e00745_common as paths
import ml_core.features._nwp as nwp
import ml_core.features._radiation as radiation
import numpy as np
import polars as pl
from ml_core.features._nwp import _upsample_nwp_to_half_hourly
from studies.pv_dataset import pv_sites

paths.require_attributes(
    required={
        old: (
            "NWP_URI",
            "INPUTS",
            "nearest_cell",
            "read_members",
            "read_extras",
            "sun_grid",
            "day_rows",
            "build_day",
            "physics_lite",
            "archive_gaps",
        ),
        e743: ("spline_resample_ghi",),
        common: ("ENS_START", "SOLAR_INIT_END", "SOLAR_DAYS", "MEMBERS", "SOLAR_DIR"),
    }
)

RUNS_PER_CHUNK: Final[int] = 30
"""Runs upsampled together, which bounds the memory of the upsampler's query."""
FIRST_LEAD: Final[timedelta] = timedelta(hours=12)
LAST_LEAD: Final[timedelta] = timedelta(hours=347.5)
NATIVE: Final[dict[str, str]] = {
    "downward_short_wave_radiation_flux_surface": "ghi",
    "downward_long_wave_radiation_flux_surface": "longwave",
    "temperature_2m": "temp",
    "dew_point_temperature_2m": "dew_point",
    "pressure_surface": "pressure_surface",
    "precipitation_surface": "precipitation",
    "wind_u_10m": "u10",
    "wind_v_10m": "v10",
}
"""Archive column to short name, for the variables arm PM passes through the upsampler."""
EXTRA_INPUTS: Final[tuple[str, ...]] = (
    "relative_humidity",
    "longwave",
    "precipitation",
    "pressure_surface",
)
"""Experiment 666 stores these four as Float32; every recipe keeps that."""
CHECK_TOLERANCE: Final[float] = 1e-6
SCRIPTS: Final = (
    paths.CODE_DIR / "e00745_solar_inputs.py",
    paths.CODE_DIR / "e00745_common.py",
    *(Path(str(module.__file__)) for module in (common, old, e742, e743, spline, nwp, radiation)),
)
"""This script, its helper module, and the source of every module whose code builds the rows."""


def read_native(*, cell: int) -> pl.DataFrame:
    """Return the native rows of `NATIVE` at one cell, keeping stamps with all 51 members."""
    raw = (
        pl.scan_delta(old.NWP_URI)
        .filter(
            (pl.col("h3_index") == cell)
            & (pl.col("init_time") >= common.ENS_START)
            & (pl.col("init_time") < common.SOLAR_INIT_END)
        )
        .select("init_time", "valid_time", "ensemble_member", *NATIVE)
        .collect()
    )
    complete = (
        raw.group_by("init_time", "valid_time")
        .len()
        .filter(pl.col("len") == common.MEMBERS)
        .select("init_time", "valid_time")
    )
    return raw.join(complete, on=["init_time", "valid_time"], how="semi").sort(
        "init_time", "valid_time", "ensemble_member"
    )


def upsample(
    *, native: pl.DataFrame, time_series_id: int, latitude: float, longitude: float
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Return production's half-hourly values of every member, leads 12 to 347.5 hours.

    Args:
        native: `read_native`'s rows for the runs wanted.
        time_series_id: The farm's series id, which keys the upsampler's solar coordinates.
        latitude: The farm's latitude in degrees north.
        longitude: The farm's longitude in degrees east.

    Returns:
        The keys (`init_time`, `time`, `hidx`) of the half-hours, sorted, and per short name of
        `NATIVE` an array of shape (half-hours, 51) whose row `hidx` holds the members' values.
    """
    coordinates = pl.LazyFrame(
        {
            "time_series_id": pl.Series([time_series_id], dtype=pl.Int32),
            "latitude": [float(latitude)],
            "longitude": [float(longitude)],
        }
    )
    members = np.arange(common.MEMBERS, dtype=np.int8)
    key_pieces = []
    value_pieces: dict[str, list[np.ndarray]] = {name: [] for name in NATIVE.values()}
    for chunk in batched(
        native["init_time"].unique().sort().to_list(), RUNS_PER_CHUNK, strict=False
    ):
        part = (
            native.filter(pl.col("init_time").is_in(chunk))
            .rename({"init_time": "nwp_init_time"})
            .with_columns(time_series_id=pl.lit(time_series_id, dtype=pl.Int32))
        )
        lead = pl.col("valid_time") - pl.col("nwp_init_time")
        out = (
            _upsample_nwp_to_half_hourly(part.lazy(), solar_coordinates=coordinates)
            .filter((lead >= FIRST_LEAD) & (lead <= LAST_LEAD))
            .sort("nwp_init_time", "valid_time", "ensemble_member")
            .collect()
        )
        if out.height % common.MEMBERS:
            msg = "a half-hour lacks some of its 51 members"
            raise ValueError(msg)
        if not (out["ensemble_member"].to_numpy().reshape(-1, common.MEMBERS) == members).all():
            msg = "the members of a half-hour are not 0 to 50 in order"
            raise ValueError(msg)
        key_pieces.append(
            out.gather_every(common.MEMBERS).select(init_time="nwp_init_time", time="valid_time")
        )
        for source, name in NATIVE.items():
            value_pieces[name].append(
                out[source].cast(pl.Float64).to_numpy().reshape(-1, common.MEMBERS)
            )
    keys = pl.concat(key_pieces).with_row_index("hidx")
    return keys, {name: np.concatenate(v) for name, v in value_pieces.items()}


def spline_ghi(
    *, native: pl.DataFrame, time_series_id: int, latitude: float, longitude: float
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return each member's half-hour shortwave from experiment 743's spline, keyed by `gidx`."""
    stamps = native.select("init_time", "valid_time").unique(maintain_order=True)
    ghi = (
        native["downward_short_wave_radiation_flux_surface"]
        .cast(pl.Float64)
        .to_numpy()
        .reshape(-1, common.MEMBERS)
    )
    return e743.spline_resample_ghi(
        ghi_p=ghi,
        keys=stamps.with_row_index("idx"),
        time_series_id=time_series_id,
        latitude=latitude,
        longitude=longitude,
    )


def production_inputs(
    *,
    rows: pl.DataFrame,
    keys: pl.DataFrame,
    values: dict[str, np.ndarray],
    spline: tuple[pl.DataFrame, np.ndarray] | None,
) -> pl.DataFrame:
    """Return arm PM's (or PMS's) 17 weather and sun inputs on the flagged rows.

    Args:
        rows: Half-hours with `init_time`, `time`, `zenith_deg`, `sun_azimuth_deg`, and the two
            daylight flags.
        keys: `upsample`'s keys.
        values: `upsample`'s member arrays.
        spline: For arm PMS, the spline's keys (`gidx`) and member shortwave; None for arm PM.

    Returns:
        One row per flagged half-hour with `init_time`, `time`, and the inputs.
    """
    flagged = rows.filter(pl.col("daylight") | pl.col("daylight_window")).join(
        keys, on=["init_time", "time"], how="left", maintain_order="left"
    )
    if flagged["hidx"].null_count():
        msg = f"{flagged['hidx'].null_count()} flagged half-hours have no upsampled weather"
        raise ValueError(msg)
    at = flagged["hidx"].to_numpy()
    if spline is None:
        ghi = values["ghi"][at]
    else:
        spline_keys, spline_values = spline
        joined = flagged.select("init_time", "time").join(
            spline_keys, on=["init_time", "time"], how="left", maintain_order="left"
        )
        if joined["gidx"].null_count():
            msg = "a flagged half-hour has no spline shortwave"
            raise ValueError(msg)
        ghi = spline_values[joined["gidx"].to_numpy()]
    temp = values["temp"][at]
    wind = np.hypot(values["u10"][at], values["v10"][at])
    power, cell = old.physics_lite(ghi=ghi, temp=temp, wind=wind)
    temp_mean = temp.mean(axis=1)
    dew_mean = values["dew_point"][at].mean(axis=1)
    humidity = np.clip(
        100.0
        * np.exp(17.625 * dew_mean / (243.04 + dew_mean))
        / np.exp(17.625 * temp_mean / (243.04 + temp_mean)),
        0.0,
        100.0,
    )
    azimuth = np.radians(flagged["sun_azimuth_deg"].to_numpy())
    computed = {
        "ghi_mean": ghi.mean(axis=1),
        "ghi_sd": ghi.std(axis=1),
        "temp_mean": temp_mean,
        "temp_sd": temp.std(axis=1),
        "wind_mean": wind.mean(axis=1),
        "wind_sd": wind.std(axis=1),
        "relative_humidity": humidity,
        "longwave": values["longwave"][at].mean(axis=1),
        "precipitation": values["precipitation"][at].mean(axis=1),
        "pressure_surface": values["pressure_surface"][at].mean(axis=1),
        "pl_mean": power.mean(axis=1),
        "pl_sd": power.std(axis=1),
        "cell_mean": cell.mean(axis=1),
        "cell_sd": cell.std(axis=1),
        "elevation_deg": 90.0 - flagged["zenith_deg"].to_numpy(),
        "azimuth_sin": np.sin(azimuth),
        "azimuth_cos": np.cos(azimuth),
    }
    return flagged.select("init_time", "time").with_columns(
        **{name: pl.Series(v) for name, v in computed.items()}
    )


def day_tables(*, grid: pl.DataFrame, stamp_keys: pl.DataFrame) -> list[pl.DataFrame]:
    """Return experiment 666's rows of each of the 14 day bands, with both daylight flags."""
    return [
        old.day_rows(grid=grid, stamp_keys=stamp_keys, day=day).with_columns(
            daylight_window=pl.col("daylight"),
            daylight=pl.col("zenith_deg") < 90.0,
        )
        for day in common.SOLAR_DAYS
    ]


def build_farm(
    *, inputs: paths.SolarInputType, site: str, init_from: datetime | None, init_to: datetime | None
) -> None:
    """Write one farm's file of one recipe's inputs; raise on archive gaps."""
    started = time.time()
    folder = paths.solar_inputs_dir(inputs=inputs)
    out = folder / f"{site}.parquet"
    stamp = paths.code_stamp(
        scripts=SCRIPTS, options=f"inputs={inputs} site={site} from={init_from} to={init_to}"
    )
    if not paths.claim(path=out, stamp=stamp):
        print(f"{inputs} {site}: up to date", flush=True)
        return
    row = pv_sites().filter(pl.col("site") == site).row(0, named=True)
    store_cells = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    cell = old.nearest_cell(latitude=row["latitude"], longitude=row["longitude"], cells=store_cells)
    in_slice = pl.lit(value=True)
    if init_from is not None:
        in_slice &= pl.col("init_time") >= init_from
    if init_to is not None:
        in_slice &= pl.col("init_time") <= init_to
    keys, ghi_p, temp_p, speed_p = old.read_members(cell=cell)
    gaps = old.archive_gaps(site=site, stamps=keys)
    if gaps:
        msg = "the archive lacks stamps with 51 members:\n" + "\n".join(gaps)
        raise ValueError(msg)
    grid = old.sun_grid(latitude=row["latitude"], longitude=row["longitude"])
    stamp_keys = keys.rename({"valid_time": "period_end"})
    days = [t.filter(in_slice) for t in day_tables(grid=grid, stamp_keys=stamp_keys)]
    if inputs == "C":
        extras = old.read_extras(cell=cell)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            pieces = [
                old.build_day(
                    rows=rows.with_columns(daylight=pl.col("daylight_window")),
                    ghi_p=ghi_p,
                    temp_p=temp_p,
                    speed_p=speed_p,
                    extras=extras,
                )
                for rows in days
            ]
        table = pl.concat(pieces).with_columns(daylight_window=pl.col("daylight"))
    else:
        native = read_native(cell=cell).filter(in_slice)
        up_keys, values = upsample(
            native=native,
            time_series_id=row["time_series_id"],
            latitude=row["latitude"],
            longitude=row["longitude"],
        )
        spline = None
        if inputs == "PMS":
            spline = spline_ghi(
                native=native,
                time_series_id=row["time_series_id"],
                latitude=row["latitude"],
                longitude=row["longitude"],
            )
        rows = pl.concat(days)
        computed = production_inputs(rows=rows, keys=up_keys, values=values, spline=spline)
        table = rows.join(
            computed, on=["init_time", "time"], how="left", validate="1:1"
        ).with_columns(lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0)
    stored = (
        pl.scan_parquet(common.SOLAR_DIR / f"{site}.parquet")
        .filter(in_slice)
        .select("init_time", "time", "actual")
        .collect()
        .sort("init_time", "time")
    )
    table = (
        table.join(stored, on=["init_time", "time"], how="left", validate="1:1")
        .select(
            series=pl.lit(site),
            time_series_id=pl.lit(row["time_series_id"]).cast(pl.Int32),
            init_time="init_time",
            time="time",
            day="day",
            lead_hours="lead_hours",
            daylight="daylight",
            daylight_window="daylight_window",
            **{
                name: pl.col(name).cast(pl.Float32) if name in EXTRA_INPUTS else pl.col(name)
                for name in old.INPUTS
                if name != "lead_hours"
            },
            actual="actual",
        )
        .sort("init_time", "time")
    )
    check_rows(site=site, table=table, stored=stored)
    folder.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    paths.write_stamp(path=out, stamp=stamp)
    print(
        f"{inputs} {site}: {table.height:,} rows, cell {cell}, {time.time() - started:.0f} s, "
        f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
        flush=True,
    )


def check_rows(*, site: str, table: pl.DataFrame, stored: pl.DataFrame) -> None:
    """Raise unless the rows match experiment 666's and every flagged row has origin-time inputs.

    The weather of a half-hour comes only from its own run (`init_time`, 00 UTC), and every row's
    half-hour ends 12 to 347.5 hours after the run, so no input is from after the 12:00 UTC origin
    except the run's own forecast.
    """
    if not table.select("init_time", "time").equals(stored.select("init_time", "time")):
        msg = f"{site}: the row keys differ from experiment 666's stored inputs"
        raise AssertionError(msg)
    if not table["actual"].is_null().equals(stored["actual"].is_null()):
        msg = f"{site}: the null pattern of actual differs from experiment 666's"
        raise AssertionError(msg)
    lead = table["time"] - table["init_time"]
    if not ((lead >= FIRST_LEAD) & (lead <= LAST_LEAD)).all():
        msg = f"{site}: a half-hour lies outside leads 12 to 347.5 hours of its run"
        raise AssertionError(msg)
    if (table["init_time"].dt.hour() != 0).any():
        msg = f"{site}: a run is not a 00 UTC run"
        raise AssertionError(msg)
    flagged = table.filter(pl.col("daylight"))
    missing = flagged.select(pl.col(list(old.INPUTS)).null_count()).row(0)
    if any(missing):
        msg = f"{site}: daylight rows with missing inputs: {missing}"
        raise ValueError(msg)


def compare_with_666(*, site: str) -> dict[str, float]:
    """Return per input column the largest difference of arm C from experiment 666, relative."""
    ours = pl.read_parquet(paths.solar_inputs_dir(inputs="C") / f"{site}.parquet")
    theirs = pl.read_parquet(common.SOLAR_DIR / f"{site}.parquet")
    joined = theirs.join(ours, on=["init_time", "time"], how="inner", suffix="_745")
    if joined.height != theirs.height:
        msg = f"{site}: {theirs.height - joined.height} of experiment 666's rows are missing"
        raise AssertionError(msg)
    if not joined["daylight"].equals(joined["daylight_window"].alias("daylight")):
        msg = f"{site}: arm C's window daylight flag differs from experiment 666's"
        raise AssertionError(msg)
    worst = {}
    for name in old.INPUTS:
        a = joined[name].cast(pl.Float64).to_numpy()
        b = joined[f"{name}_745"].cast(pl.Float64).to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        if (np.isfinite(a) != np.isfinite(b)).any():
            worst[name] = float("inf")
            continue
        relative = np.abs(a[both] - b[both]) / np.maximum(1.0, np.abs(a[both]))
        worst[name] = float(relative.max()) if both.any() else 0.0
    return worst


def main() -> None:
    """Build the chosen recipe for the chosen farms; with `--check`, compare arm C with 666."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", choices=("C", "PM", "PMS"), required=True)
    parser.add_argument("--sites", nargs="+", default=pv_sites()["site"].to_list())
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    for site in args.sites:
        build_farm(
            inputs=args.inputs,
            site=site,
            init_from=parse(args.init_from),
            init_to=parse(args.init_to),
        )
    if args.check:
        if args.inputs != "C" or args.init_from is not None or args.init_to is not None:
            msg = "--check compares the full arm C with experiment 666's stored inputs"
            raise ValueError(msg)
        for site in args.sites:
            worst = compare_with_666(site=site)
            within = all(v <= CHECK_TOLERANCE for v in worst.values())
            print(
                f"check {site}: largest relative difference from experiment 666 "
                f"{max(worst.values()):.2e} ({max(worst, key=worst.__getitem__)}); within "
                f"{CHECK_TOLERANCE:g}: {within}",
                flush=True,
            )


if __name__ == "__main__":
    paths.guarded_main(main)
