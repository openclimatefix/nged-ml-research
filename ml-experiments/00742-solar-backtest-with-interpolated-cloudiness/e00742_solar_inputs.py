"""Build the solar network's inputs with production's interval-aware shortwave upsampler.

Copied from experiment 666's `e00666_solar_inputs.py`, which holds the full description of the rows
and the 18 inputs. Everything is as in experiment 666 (the 00 UTC runs 2024-04-01 to 2026-10-31,
the 6 farms, the 51 members, the rows, the daylight flag, temperature, wind speed, the four extra
inputs, and the sun columns) except where each member's half-hour shortwave comes from. Experiment
666 spread each native period mean (3 h to lead 144 h, 6 h after) over the period's half-hours by
the cosine of the zenith, which holds the clear-sky index constant inside the period and so steps
at every period edge. Here `ml_core.features._radiation._resample_radiation`, production's
upsampler, takes each member's native shortwave and returns half-hour means: it computes each
period's clear-sky index against a Haurwitz curve, interpolates the index linearly between period
midpoints within each daylight block, multiplies by the half-hour clear-sky curve, and rescales so
each period keeps its mean. The changed columns are `ghi_mean`, `ghi_sd`, `pl_mean`, `pl_sd`,
`cell_mean`, and `cell_sd`.

Only windows of the same 00 UTC run are read, so every input is known at the run's origin.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        <python> ml-experiments/00742-*/e00742_solar_inputs.py [--sites A B] \
        [--init-from 2025-07-01 --init-to 2025-11-04]

`--init-from` and `--init-to` (the first and last 00 UTC run, inclusive) keep a slice for a smoke
test; `E00742_DATA_DIR` redirects the output.
"""

import argparse
import os
import resource
import time
from datetime import UTC, datetime, timedelta
from itertools import batched
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_inputs as old
import e00742_common as paths
import numpy as np
import polars as pl
from ml_core.features._radiation import SHORT_WAVE, _resample_radiation
from studies.power import scan_power
from studies.pv_dataset import pv_sites

RUNS_PER_CHUNK: Final[int] = 30
"""Runs resampled together, which bounds the memory of the upsampler's lazy query."""
GROUP_COLUMNS: Final[list[str]] = ["nwp_init_time", "time_series_id", "ensemble_member"]


def resample_ghi(
    *,
    ghi_p: np.ndarray,
    keys: pl.DataFrame,
    time_series_id: int,
    latitude: float,
    longitude: float,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return the half-hour shortwave of every member, from production's upsampler.

    Args:
        ghi_p: The native shortwave (W/m2), shape (stamps, 51), whose rows `keys["idx"]` indexes.
        keys: One row per native stamp with `idx`, `init_time`, and the period-ending `valid_time`.
        time_series_id: The farm's series id, which the upsampler's solar coordinates are keyed by.
        latitude: The farm's latitude in degrees north.
        longitude: The farm's longitude in degrees east.

    Returns:
        The keys (`init_time`, `time`, `gidx`) of the half-hours up to lead 348 h, sorted, and the
        array of shape (half-hours, 51) whose row `gidx` holds the 51 members' half-hour means.
    """
    coordinates = pl.LazyFrame(
        {
            "time_series_id": pl.Series([time_series_id], dtype=pl.Int32),
            "latitude": [float(latitude)],
            "longitude": [float(longitude)],
        }
    )
    members = np.arange(common.MEMBERS, dtype=np.int8)
    key_pieces, value_pieces = [], []
    for chunk in batched(keys["init_time"].unique().sort().to_list(), RUNS_PER_CHUNK, strict=False):
        sub = keys.filter(pl.col("init_time").is_in(chunk)).sort("init_time", "valid_time")
        n = sub.height
        native = pl.DataFrame(
            {
                "nwp_init_time": sub["init_time"].repeat_by(common.MEMBERS).explode(),
                "valid_time": sub["valid_time"].repeat_by(common.MEMBERS).explode(),
                "time_series_id": pl.Series(np.full(n * common.MEMBERS, time_series_id, np.int32)),
                "ensemble_member": pl.Series(np.tile(members, n)),
                SHORT_WAVE: pl.Series(ghi_p[sub["idx"].to_numpy()].reshape(-1)),
            }
        )
        out = (
            _resample_radiation(
                native=native.lazy(), group_cols=GROUP_COLUMNS, solar_coordinates=coordinates
            )
            .filter(
                (pl.col("valid_time") - pl.col("nwp_init_time"))
                <= timedelta(hours=common.LAST_LEAD_HOURS)
            )
            .sort("nwp_init_time", "valid_time", "ensemble_member")
            .collect()
        )
        assert out.height % common.MEMBERS == 0, "a half-hour lacks some of its 51 members"
        assert (out["ensemble_member"].to_numpy().reshape(-1, common.MEMBERS) == members).all(), (
            "the members of a half-hour are not 0 to 50 in order"
        )
        key_pieces.append(
            out.gather_every(common.MEMBERS).select(init_time="nwp_init_time", time="valid_time")
        )
        value_pieces.append(out[SHORT_WAVE].to_numpy().reshape(-1, common.MEMBERS))
    ghi_keys = pl.concat(key_pieces).with_row_index("gidx")
    return ghi_keys, np.concatenate(value_pieces)


def build_day(
    *,
    rows: pl.DataFrame,
    ghi_keys: pl.DataFrame,
    ghi_h: np.ndarray,
    temp_p: np.ndarray,
    speed_p: np.ndarray,
    extras: pl.DataFrame,
) -> pl.DataFrame:
    """Return the rows with the 18 inputs filled for daylight half-hours that have a stamp.

    As experiment 666's `build_day`, except that the members' shortwave is read from `ghi_h` (the
    upsampler's half-hour means) at the half-hour's `gidx` instead of being the native value times
    the cosine ratio.
    """
    ready = rows.filter(pl.col("daylight") & pl.col("idx").is_not_null()).join(
        ghi_keys, on=["init_time", "time"], how="left", maintain_order="left"
    )
    if ready["gidx"].null_count():
        msg = "a daylight half-hour with a stamp has no upsampled shortwave"
        raise ValueError(msg)
    idx = ready["idx"].to_numpy()
    prev = ready["previous_idx"].fill_null(ready["idx"]).to_numpy()
    step_minutes = ready["step_hours"].to_numpy() * 60.0
    weight = (
        (ready["period_end"] - ready["time"]).dt.total_minutes().to_numpy() + 15.0
    ) / step_minutes
    ghi = ghi_h[ready["gidx"].to_numpy()]
    temp = temp_p[idx] * (1 - weight[:, None]) + temp_p[prev] * weight[:, None]
    wind = speed_p[idx] * (1 - weight[:, None]) + speed_p[prev] * weight[:, None]
    power, cell = old.physics_lite(ghi=ghi, temp=temp, wind=wind)
    azimuth = np.radians(ready["sun_azimuth_deg"].to_numpy())
    computed = ready.select("init_time", "time").with_columns(
        ghi_mean=pl.Series(ghi.mean(axis=1)),
        ghi_sd=pl.Series(ghi.std(axis=1)),
        temp_mean=pl.Series(temp.mean(axis=1)),
        temp_sd=pl.Series(temp.std(axis=1)),
        wind_mean=pl.Series(wind.mean(axis=1)),
        wind_sd=pl.Series(wind.std(axis=1)),
        pl_mean=pl.Series(power.mean(axis=1)),
        pl_sd=pl.Series(power.std(axis=1)),
        cell_mean=pl.Series(cell.mean(axis=1)),
        cell_sd=pl.Series(cell.std(axis=1)),
        elevation_deg=90.0 - ready["zenith_deg"],
        azimuth_sin=pl.Series(np.sin(azimuth)),
        azimuth_cos=pl.Series(np.cos(azimuth)),
    )
    computed = computed.join(
        ready.select("init_time", "time", "period_end").join(
            extras, on=["init_time", "period_end"], how="left"
        ),
        on=["init_time", "time"],
        how="left",
    ).drop("period_end")
    return rows.join(computed, on=["init_time", "time"], how="left").with_columns(
        lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0
    )


def build_farm(*, site: str, init_from: datetime | None, init_to: datetime | None) -> None:
    """Write one farm's file; raise on archive gaps."""
    started = time.time()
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
    keys, ghi_p, temp_p, speed_p = old.read_members(cell=cell)
    gaps = old.archive_gaps(site=site, stamps=keys)
    if gaps:
        msg = "the archive lacks stamps with 51 members:\n" + "\n".join(gaps)
        raise ValueError(msg)
    read_seconds = time.time() - started
    in_slice = pl.lit(value=True)
    if init_from is not None:
        in_slice &= pl.col("init_time") >= init_from
    if init_to is not None:
        in_slice &= pl.col("init_time") <= init_to
    extras = old.read_extras(cell=cell)
    grid = old.sun_grid(latitude=row["latitude"], longitude=row["longitude"])
    actual = (
        scan_power()
        .filter(pl.col("time_series_id") == row["time_series_id"])
        .select("time", actual=pl.col("power") / row["effective_capacity_mw"])
        .collect()
    )
    resample_started = time.time()
    ghi_keys, ghi_h = resample_ghi(
        ghi_p=ghi_p,
        keys=keys.filter(in_slice),
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    print(
        f"{site}: read the store in {read_seconds:.0f} s; upsampled {ghi_keys.height:,} "
        f"half-hours x 51 members in {time.time() - resample_started:.0f} s",
        flush=True,
    )
    stamp_keys = keys.rename({"valid_time": "period_end"})
    pieces = []
    for day in common.SOLAR_DAYS:
        rows = old.day_rows(grid=grid, stamp_keys=stamp_keys, day=day).filter(in_slice)
        pieces.append(
            build_day(
                rows=rows,
                ghi_keys=ghi_keys,
                ghi_h=ghi_h,
                temp_p=temp_p,
                speed_p=speed_p,
                extras=extras,
            )
        )
    table = (
        pl.concat(pieces)
        .join(actual, on="time", how="left")
        .select(
            series=pl.lit(site),
            time_series_id=pl.lit(row["time_series_id"]).cast(pl.Int32),
            init_time="init_time",
            time="time",
            day="day",
            lead_hours="lead_hours",
            daylight="daylight",
            **{name: pl.col(name) for name in old.INPUTS if name != "lead_hours"},
            actual="actual",
        )
        .sort("init_time", "time")
    )
    paths.SOLAR_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.SOLAR_DIR / f"{site}.parquet"
    table.write_parquet(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    print(
        f"{site}: {table.height:,} rows, cell {cell}, {time.time() - started:.0f} s, "
        f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
        flush=True,
    )


def main() -> None:
    """Build the chosen farms, one after another."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="+", default=pv_sites()["site"].to_list())
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    args = parser.parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    for site in args.sites:
        build_farm(site=site, init_from=parse(args.init_from), init_to=parse(args.init_to))


if __name__ == "__main__":
    main()
