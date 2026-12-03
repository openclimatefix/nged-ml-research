"""Build arm S's solar inputs: experiment 742's arm I with the half-hour shortwave from the spline.

Everything is experiment 742's arm I (`e00742_solar_inputs.py`, which holds the description of the
rows, the 18 inputs, the four extras joined on the native window's end, and the training target
read from experiment 666's stored inputs) except one step: each member's half-hour shortwave comes
from `e00743_spline.mean_preserving_spline` instead of production's `_resample_radiation`. The
spline uses the same clear-sky curve as production (`_half_hour_clear_sky`, Haurwitz, two samples
per half-hour), the same native windows (the ECMWF ENS schedule: 3 hours to lead 144 h, 6 hours
after), and the same daylight floor. The changed columns are `ghi_mean`, `ghi_sd`, `pl_mean`,
`pl_sd`, `cell_mean`, and `cell_sd`. `build_farm` is copied from experiment 742 with the
shortwave step swapped and arm IX's branch removed; `build_day`, the archive reads, and the row
grid are imported from experiments 742 and 666.

Only windows of the same 00 UTC run enter a run's spline, so every input is known at the run's
origin.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        <python> ml-experiments/00743-*/e00743_solar_inputs.py [--sites A B] \
        [--init-from 2025-07-01 --init-to 2025-10-03]
"""

import argparse
import os
import resource
import time
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_inputs as old
import e00742_solar_inputs as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import e00743_spline as spline
import numpy as np
import polars as pl
from contracts.weather_schemas import ECMWF_ENS_LEAD_TIME_HOURS
from ml_core.features._radiation import _half_hour_clear_sky
from studies.pv_dataset import pv_sites

HALF_HOUR: Final[timedelta] = timedelta(minutes=30)
WINDOW_WIDTH_HOURS: Final[dict[int, int]] = {
    end: end - start for start, end in pairwise(ECMWF_ENS_LEAD_TIME_HOURS)
}
"""The width of the native window that ends at each scheduled lead (hours); lead 0 has none."""


def clear_sky_grid(
    *, start: datetime, end: datetime, time_series_id: int, latitude: float, longitude: float
) -> np.ndarray:
    """Return production's clear-sky mean (W/m2) of each half-hour ending in (start, end].

    Element i belongs to the half-hour ending at start + (i + 1) x 30 minutes.
    """
    stamps = pl.datetime_range(start + HALF_HOUR, end, interval="30m", time_zone="UTC", eager=True)
    sky = (
        _half_hour_clear_sky(
            targets=pl.LazyFrame(
                {
                    "time_series_id": pl.Series([time_series_id] * stamps.len(), dtype=pl.Int32),
                    "valid_time": stamps,
                }
            ),
            coordinates=pl.LazyFrame(
                {
                    "time_series_id": pl.Series([time_series_id], dtype=pl.Int32),
                    "latitude": [float(latitude)],
                    "longitude": [float(longitude)],
                }
            ),
        )
        .sort("valid_time")
        .collect()
    )
    assert sky["valid_time"].equals(stamps.alias("valid_time")), "clear-sky grid misaligned"
    return sky["_clear_sky"].to_numpy()


def spline_resample_ghi(
    *,
    ghi_p: np.ndarray,
    keys: pl.DataFrame,
    time_series_id: int,
    latitude: float,
    longitude: float,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return the half-hour shortwave of every member, from the mean-preserving spline.

    The arguments and the result are those of `e00742_solar_inputs.resample_ghi`, so the rest of
    experiment 742's pipeline reads arm S's shortwave unchanged.

    Args:
        ghi_p: The native shortwave (W/m2), shape (stamps, 51), whose rows `keys["idx"]` indexes.
        keys: One row per native stamp with `idx`, `init_time`, and the period-ending `valid_time`.
        time_series_id: The farm's series id.
        latitude: The farm's latitude in degrees north.
        longitude: The farm's longitude in degrees east.

    Returns:
        The keys (`init_time`, `time`, `gidx`) of the half-hours up to lead 348 h, sorted, and the
        array of shape (half-hours, 51) whose row `gidx` holds the 51 members' half-hour means.
    """
    keys = keys.with_columns(
        lead=(pl.col("valid_time") - pl.col("init_time")).dt.total_hours()
    ).filter(pl.col("lead").is_in(list(WINDOW_WIDTH_HOURS)))
    first = keys["init_time"].min()
    assert isinstance(first, datetime)
    last_end = keys["valid_time"].max()
    assert isinstance(last_end, datetime)
    sky = clear_sky_grid(
        start=first,
        end=last_end,
        time_series_id=time_series_id,
        latitude=latitude,
        longitude=longitude,
    )
    key_pieces, value_pieces = [], []
    clipped = bounded_segments = lstsq_fallbacks = spline_windows = floor_windows = 0
    for (run,), stamps in keys.sort("init_time", "valid_time").group_by(
        "init_time", maintain_order=True
    ):
        assert isinstance(run, datetime)
        lead = stamps["lead"].to_numpy().astype(np.int64)
        width = np.array([WINDOW_WIDTH_HOURS[int(v)] for v in lead])
        start_h = (lead - width).astype(np.float64)
        n_half = 2 * width
        window_of = np.repeat(np.arange(len(lead)), n_half)
        # Half-hour k of a window ends at start + (k + 1) x 30 minutes.
        offset = np.concatenate([np.arange(1, n + 1) for n in n_half])
        end_h = np.repeat(start_h, n_half) + 0.5 * offset
        base = round((run - first).total_seconds() / 1800)
        clear = sky[base + (2 * end_h).astype(np.int64) - 1]
        result = spline.mean_preserving_spline(
            window_start_hours=start_h,
            window_end_hours=lead.astype(np.float64),
            native=ghi_p[stamps["idx"].to_numpy()],
            window_of=window_of,
            middle_hours=end_h - 0.25,
            clear_sky=clear,
        )
        clipped += result.clipped
        bounded_segments += result.bounded_segments
        lstsq_fallbacks += result.lstsq_fallbacks
        spline_windows += result.spline_windows
        floor_windows += result.floor_windows
        keep = end_h <= common.LAST_LEAD_HOURS
        key_pieces.append(
            pl.DataFrame(
                {
                    "init_time": pl.Series([run] * int(keep.sum()), dtype=keys.schema["init_time"]),
                    "time": pl.Series(
                        [run + timedelta(hours=float(h)) for h in end_h[keep]],
                        dtype=keys.schema["valid_time"],
                    ),
                }
            )
        )
        value_pieces.append(result.values[keep])
    ghi_keys = pl.concat(key_pieces).with_row_index("gidx")
    values = np.concatenate(value_pieces)
    order = ghi_keys.with_row_index("row").sort("init_time", "time")
    if not order["row"].equals(order["gidx"].alias("row")):
        msg = "the half-hours are not in time order within a run"
        raise ValueError(msg)
    if ghi_keys.select("init_time", "time").is_duplicated().any():
        msg = "a half-hour belongs to two native windows"
        raise ValueError(msg)
    print(
        f"spline: {spline_windows:,} spline windows and {floor_windows:,} windows below the "
        f"clear-sky floor per member; the CSI bound bound in {clipped:,} (window, member) pairs "
        f"({100 * clipped / max(spline_windows * common.MEMBERS, 1):.3f}%), and "
        f"{bounded_segments:,} (segment, member) pairs were solved by the quadratic programme, "
        f"with {lstsq_fallbacks:,} least-squares fallbacks on a singular system",
        flush=True,
    )
    return ghi_keys, values


def build_farm(*, site: str, init_from: datetime | None, init_to: datetime | None) -> None:
    """Write one farm's file of arm S's inputs; raise on archive gaps."""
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
    stored = (
        pl.scan_parquet(common.SOLAR_DIR / f"{site}.parquet")
        .filter(in_slice)
        .select("init_time", "time", "actual")
        .collect()
        .sort("init_time", "time")
    )
    resample_started = time.time()
    ghi_keys, ghi_h = spline_resample_ghi(
        ghi_p=ghi_p,
        keys=keys.filter(in_slice),
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    print(
        f"{site}: read the store in {read_seconds:.0f} s; spline over {ghi_keys.height:,} "
        f"half-hours x 51 members in {time.time() - resample_started:.0f} s",
        flush=True,
    )
    stamp_keys = keys.rename({"valid_time": "period_end"})
    pieces = [
        e742.build_day(
            rows=old.day_rows(grid=grid, stamp_keys=stamp_keys, day=day).filter(in_slice),
            ghi_keys=ghi_keys,
            ghi_h=ghi_h,
            temp_p=temp_p,
            speed_p=speed_p,
            extras=extras,
            interpolated_extras=None,
        )
        for day in common.SOLAR_DAYS
    ]
    table = (
        pl.concat(pieces)
        .join(stored, on=["init_time", "time"], how="left", validate="1:1")
        .select(
            series=pl.lit(site),
            time_series_id=pl.lit(row["time_series_id"]).cast(pl.Int32),
            init_time="init_time",
            time="time",
            day="day",
            lead_hours="lead_hours",
            daylight="daylight",
            # Experiment 742 casts the four extras to Float32, as experiment 666 stores them.
            **{
                name: pl.col(name).cast(pl.Float32) if name in e742.EXTRA_INPUTS else pl.col(name)
                for name in old.INPUTS
                if name != "lead_hours"
            },
            actual="actual",
        )
        .sort("init_time", "time")
    )
    keys_match = table.select("init_time", "time").equals(stored.select("init_time", "time"))
    assert keys_match, f"{site}: the row keys differ from experiment 666's stored inputs"
    same_nulls = table["actual"].is_null().equals(stored["actual"].is_null())
    assert same_nulls, f"{site}: the null pattern of actual differs from experiment 666's"
    ghi = table.filter(pl.col("daylight"))["ghi_mean"]
    assert ghi.null_count() == 0, f"{site}: a daylight half-hour has no shortwave"
    assert ghi.min() >= 0, f"{site}: a negative shortwave mean"  # ty: ignore[unsupported-operator]
    paths.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.INPUTS_DIR / f"{site}.parquet"
    table.write_parquet(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    print(
        f"arm S, {site}: {table.height:,} rows, {time.time() - started:.0f} s, "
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
