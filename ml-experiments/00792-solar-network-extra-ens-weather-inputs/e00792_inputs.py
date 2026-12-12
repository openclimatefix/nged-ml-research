# ruff: noqa: E402
r"""Build experiment 792's solar inputs: experiment 745's arm PM inputs plus 14 extra ENS columns.

For each metered solar farm the script writes every daylight half-hour of every 00 UTC run from
2024-04-01 to 2026-11-27 whose end lies 12 to 347.5 hours after the run (the 14 day bands of
experiment 666), with:

- the 18 inputs of experiment 745's arm PM, computed with experiment 745's own function
  `production_inputs` on members that went through production's
  `ml_core.features._nwp._upsample_nwp_to_half_hourly`;
- the extra columns of `e00792_common.EXTRAS`, computed from the same upsampled members:
  `tcc_mean` and `tcc_sd` (total cloud cover), `dew_mean` and `dew_sd` (dew point), `rh_sd` (spread
  of the members' Magnus relative humidity), `wind100_mean`, `precip_sd`, `share_rain` (members
  whose precipitation type is rain or drizzle), `share_snow` (snow, wet snow, or a rain-snow
  mixture), `share_other` (any other non-zero type), `mslp_mean`, and `z500_mean`;
- the presence flags `has_tcc` and `has_ptype`, which are 1 where the run holds the variable. A
  missing variable leaves its columns NaN here; the fit script fills them with the training mean;
- `actual`, the farm's cleaned power over its effective capacity. Where experiment 666's stored
  table holds a value for the half-hour, that value is used, so every arm trains on the target that
  experiments 745 and 782 trained on (the current `studies.power.scan_power` has since dropped
  early-2024 half-hours at some farms). Where experiment 666's value is null, the current
  `scan_power` value over the effective capacity is used (null where unobserved), which covers the
  half-hours observed after experiment 666 was built.

Every value of a half-hour comes from that half-hour's own 00 UTC run, so every input is known at
the run's 12:00 UTC origin. `e00792_checks.py` asserts this per column and compares the 18 inputs
and `actual` with experiment 745's stored files.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the folders of experiments 666, 742, 743, and 745> OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c 16-23 .venv/bin/python ml-experiments/00792-*/e00792_inputs.py [--sites A] \
        [--init-from 2025-07-01 --init-to 2025-07-31]
"""

import argparse
import os
import resource
import time
from datetime import UTC, datetime, timedelta
from itertools import batched
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_solar_inputs as old
import e00745_common as p745
import e00745_solar_inputs as e745
import e00792_common as paths
import numpy as np
import pandas as pd  # noqa: TID251  (pvlib takes a pandas index)
import polars as pl
import pvlib
from ml_core.features._nwp import _upsample_nwp_to_half_hourly
from studies.power import scan_power
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        old: ("NWP_URI", "INPUTS", "nearest_cell", "physics_lite"),
        e745: ("production_inputs", "FIRST_LEAD", "LAST_LEAD", "RUNS_PER_CHUNK"),
        common: ("MEMBERS", "SOLAR_DAYS"),
        p745: ("claim", "code_stamp", "write_stamp"),
    }
)

NATIVE: Final[dict[str, str]] = {
    **e745.NATIVE,
    "wind_u_100m": "u100",
    "wind_v_100m": "v100",
    "pressure_reduced_to_mean_sea_level": "mslp",
    "geopotential_height_500hpa": "z500",
    "total_cloud_cover_atmosphere": "tcc",
    "categorical_precipitation_type_surface": "ptype",
}
"""Archive column to short name: experiment 745's eight variables and six more."""
RAIN: Final[tuple[int, ...]] = (1, 11)
SNOW: Final[tuple[int, ...]] = (5, 6, 7)
"""Precipitation-type codes counted as rain (rain, drizzle) and snow (snow, wet snow, mixture)."""
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00792_common.py",
    Path(e745.__file__),
    Path(p745.__file__),
    Path(old.__file__),
)


def sun_grid(*, latitude: float, longitude: float) -> pl.DataFrame:
    """Return the sun's zenith and azimuth at each half-hour's midpoint, 2024-04 to 2026-12-14."""
    start = paths.FIRST_INIT
    times = pl.datetime_range(
        start, paths.GRID_END, interval="30m", time_zone="UTC", eager=True, closed="left"
    ).alias("time")
    index = pd.DatetimeIndex((times - timedelta(minutes=15)).to_numpy(), tz="UTC")
    position = pvlib.location.Location(latitude, longitude).get_solarposition(index)
    return pl.DataFrame(
        {
            "time": times,
            "zenith_deg": position["apparent_zenith"].to_numpy(),
            "sun_azimuth_deg": position["azimuth"].to_numpy(),
        }
    )


def day_rows(*, grid: pl.DataFrame, init_from: datetime, init_to: datetime) -> pl.DataFrame:
    """Return the daylight half-hours of the 14 day bands, with run, day, and lead.

    A half-hour is daylight when the sun is above the horizon at its midpoint (zenith below 90
    degrees), the rule of experiment 745's arm PM. `daylight_window` is set equal to it, so the
    production function of experiment 745 fills exactly these rows.
    """
    pieces = []
    for day in common.SOLAR_DAYS:
        low = 12 + 24 * (day - 1)
        pieces.append(
            grid.filter(pl.col("zenith_deg") < 90.0)
            .with_columns(init_time=(pl.col("time") - timedelta(hours=low)).dt.truncate("1d"))
            .filter((pl.col("init_time") >= init_from) & (pl.col("init_time") <= init_to))
            .with_columns(day=pl.lit(day), daylight=pl.lit(value=True))
            .with_columns(daylight_window=pl.col("daylight"))
        )
    return pl.concat(pieces).sort("init_time", "time")


def read_native(*, cell: int, init_from: datetime, init_to: datetime) -> pl.DataFrame:
    """Return the native rows of `NATIVE` at one cell, keeping stamps with all 51 members."""
    raw = (
        pl.scan_delta(old.NWP_URI)
        .filter(
            (pl.col("h3_index") == cell)
            & (pl.col("init_time") >= init_from)
            & (pl.col("init_time") <= init_to)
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
        native: The farm's native-step ensemble table.
        time_series_id: The farm's time series identifier.
        latitude: The latitude of the farm's grid cell.
        longitude: The longitude of the farm's grid cell.

    Returns:
        The keys (`init_time`, `time`, `hidx`) of the half-hours, and per short name of `NATIVE`
        an array of shape (half-hours, 51) whose row `hidx` holds the members' values; a variable
        a run lacks is NaN.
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
        native["init_time"].unique().sort().to_list(), e745.RUNS_PER_CHUNK, strict=False
    ):
        part = (
            native.filter(pl.col("init_time").is_in(chunk))
            .rename({"init_time": "nwp_init_time"})
            .with_columns(time_series_id=pl.lit(time_series_id, dtype=pl.Int32))
        )
        lead = pl.col("valid_time") - pl.col("nwp_init_time")
        out = (
            _upsample_nwp_to_half_hourly(part.lazy(), solar_coordinates=coordinates)
            .filter((lead >= e745.FIRST_LEAD) & (lead <= e745.LAST_LEAD))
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


def extra_columns(*, values: dict[str, np.ndarray], at: np.ndarray) -> dict[str, np.ndarray]:
    """Return the 14 extra columns of the half-hours `at`, NaN where the run lacks the variable."""
    temp = values["temp"][at]
    dew = values["dew_point"][at]
    magnus = np.exp(17.625 * dew / (243.04 + dew)) / np.exp(17.625 * temp / (243.04 + temp))
    humidity = np.clip(100.0 * magnus, 0.0, 100.0)
    tcc = values["tcc"][at]
    ptype = values["ptype"][at]
    has_ptype = np.isfinite(ptype).all(axis=1)
    with np.errstate(invalid="ignore"):
        rain = np.isin(ptype, RAIN).mean(axis=1)
        snow = np.isin(ptype, SNOW).mean(axis=1)
        other = ((ptype > 0) & ~np.isin(ptype, RAIN + SNOW)).mean(axis=1)
    has_tcc = np.isfinite(tcc).all(axis=1)
    nan = np.nan
    return {
        "tcc_mean": np.where(has_tcc, tcc.mean(axis=1), nan),
        "tcc_sd": np.where(has_tcc, tcc.std(axis=1), nan),
        "has_tcc": has_tcc.astype(np.float64),
        "dew_mean": dew.mean(axis=1),
        "dew_sd": dew.std(axis=1),
        "rh_sd": humidity.std(axis=1),
        "wind100_mean": np.hypot(values["u100"][at], values["v100"][at]).mean(axis=1),
        "precip_sd": values["precipitation"][at].std(axis=1),
        "share_rain": np.where(has_ptype, rain, nan),
        "share_snow": np.where(has_ptype, snow, nan),
        "share_other": np.where(has_ptype, other, nan),
        "has_ptype": has_ptype.astype(np.float64),
        "mslp_mean": values["mslp"][at].mean(axis=1),
        "z500_mean": values["z500"][at].mean(axis=1),
    }


def build_farm(*, site: str, init_from: datetime, init_to: datetime, out_dir: Path) -> None:
    """Write one farm's input table; raise on a daylight half-hour without upsampled weather."""
    started = time.time()
    out = out_dir / f"{site}.parquet"
    stamp = p745.code_stamp(scripts=SCRIPTS, options=f"site={site} from={init_from} to={init_to}")
    if not p745.claim(path=out, stamp=stamp):
        print(f"{site}: up to date", flush=True)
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
    grid = sun_grid(latitude=row["latitude"], longitude=row["longitude"])
    rows = day_rows(grid=grid, init_from=init_from, init_to=init_to)
    native = read_native(cell=cell, init_from=init_from, init_to=init_to)
    keys, values = upsample(
        native=native,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    computed = e745.production_inputs(rows=rows, keys=keys, values=values, spline=None)
    flagged = rows.join(keys, on=["init_time", "time"], how="left", maintain_order="left")
    if flagged["hidx"].null_count():
        msg = f"{site}: {flagged['hidx'].null_count()} daylight half-hours have no weather"
        raise ValueError(msg)
    extras = extra_columns(values=values, at=flagged["hidx"].to_numpy())
    actual = (
        scan_power()
        .filter(pl.col("time_series_id") == row["time_series_id"])
        .select("time", actual=pl.col("power") / row["effective_capacity_mw"])
        .collect()
    )
    stored = (
        pl.read_parquet(common.SOLAR_DIR / f"{site}.parquet", columns=["time", "actual"])
        .unique("time")
        .rename({"actual": "actual_666"})
    )
    actual = actual.join(stored, on="time", how="full", coalesce=True).select(
        "time", actual=pl.coalesce(pl.col("actual_666").cast(pl.Float64), pl.col("actual"))
    )
    table = (
        rows.join(computed, on=["init_time", "time"], how="left", validate="1:1")
        .with_columns(
            lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0,
            **{name: pl.Series(v) for name, v in extras.items()},
        )
        .join(actual, on="time", how="left", validate="m:1")
        .select(
            series=pl.lit(site),
            time_series_id=pl.lit(row["time_series_id"]).cast(pl.Int32),
            init_time="init_time",
            time="time",
            day="day",
            daylight="daylight",
            **{
                name: pl.col(name).cast(pl.Float32) if name in e745.EXTRA_INPUTS else pl.col(name)
                for name in paths.BASE
            },
            **{name: pl.col(name) for name in paths.EXTRAS},
            actual="actual",
        )
        .sort("init_time", "time")
    )
    missing = table.select(pl.col(list(paths.BASE)).null_count()).row(0)
    if any(missing):
        msg = f"{site}: daylight rows with missing base inputs: {missing}"
        raise ValueError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    p745.write_stamp(path=out, stamp=stamp)
    print(
        f"{site}: {table.height:,} rows, cell {cell}, {time.time() - started:.0f} s, "
        f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
        flush=True,
    )


def parse(text: str | None, *, default: datetime) -> datetime:
    """Return `text` as a UTC datetime, or `default`."""
    return default if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)


def main() -> None:
    """Build the chosen farms, one after another."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="+", default=pv_sites()["site"].to_list())
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=paths.INPUT_DIR)
    args = parser.parse_args()
    for site in args.sites:
        build_farm(
            site=site,
            init_from=parse(args.init_from, default=paths.FIRST_INIT),
            init_to=parse(args.init_to, default=paths.LAST_INIT),
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    paths.guarded_main(main)
