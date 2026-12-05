# ruff: noqa: E501
"""Experiment 753: the PV_Live label builder and the solar columns of arm S (CPU).

Two arrays on experiment 607's half-hour grid (2019-09-01 00:00, where index `i` is the valid time
`GRID_START + i * 30 min`, the end of the half-hour as in every forecast file of this repository)
are built here. The label array ends at `e00633_common.GRID_END`, and the solar array at
`SOLAR_GRID_END`, which is later because test rows run 14 days past the last origin.

- **PV_Live labels** (`pvlive_labels`): the load factor of PV_Live's estimate of the solar output
  of grid supply points 24 (Bicker Fen, network primary 0, D1, series 28) and 298 (Walpole, network
  primary 1, D6, series 27), as `(load_factor - 0.1) / 0.2`. The download in
  `data/studies/downloads/market/pv_live_gsp` labels each half-hour by its start, so the valid time
  is the download's `time` plus 30 minutes. The load factor is the generation divided by PV_Live's
  own `capacity_mwp` at that half-hour. Labels are a training target only. `row_labels` gives the
  label of each pre-training row, and `LABEL_MISSING` (a finite sentinel, because experiment 574's
  pre-training builder asserts that every extra column is finite) for every row whose valid time is
  after the refit minus `AUX_LABEL_EMBARGO_DAYS` days or whose reading is missing.
- **Solar grid** (`solar_grid`): for each of the two grid supply points, production's Haurwitz
  clear-sky short-wave mean of the half-hour ending at each valid time (`GHI_cs`, W/m2, from
  `ml_core.features._radiation._half_hour_clear_sky`, the curve production's short-wave upsampler
  uses) and a clear-sky tilt gain `g_cs`: the plane-of-array irradiance of a south-facing panel
  tilted at 35 degrees over `GHI_cs`, from pvlib's Erbs decomposition and isotropic-sky transposition
  with albedo 0.2 at the sun position of the half-hour midpoint (`e00087_common.derived_columns`).
  Both are functions of valid time and site only, so they carry no weather.

`u_numpy` and `softmin_numpy` are the reference formulas of arm S's solar load factor; the network
forms the same quantities in torch from the row's own ensemble-mean short-wave input.

Commands:

- `solar-grid`: build the grid, write `<root>/inputs/solar_grid.npz`, and print sanity values.
- `labels-check`: build the labels and run the alignment checks against experiment 749's end-labelled
  file (correlation above 0.99, median absolute difference under 1 MW, and a +30 minute shift
  correlating better than a shift of 0 or +60 minutes); write `<root>/checks/pvlive_labels.json`.

Usage: python e00753_columns.py {solar-grid|labels-check}
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00753_common as mine
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

GRID_START: Final[datetime] = datetime(2019, 9, 1, tzinfo=UTC)
"""`e00087_common.GRID_START`, asserted equal when the grid is built."""
GRID_END: Final[datetime] = datetime(2026, 11, 10, 23, 30, tzinfo=UTC)
"""`e00633_common.GRID_END`, asserted equal when the label grid is built."""
SOLAR_GRID_END: Final[datetime] = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
"""The last stamp of the solar grid. Test rows run 14 days past the last origin (valid times to
2026-11-15 00:00), so the grid, which depends on valid time and site alone, ends later than
`GRID_END`."""
SOLAR_GRID_MIN_MARGIN: Final[timedelta] = timedelta(days=15)
"""The solar grid must end at least this long after `GRID_END`."""
STEP: Final[timedelta] = timedelta(minutes=30)
GRID_SITES: Final[tuple[str, str]] = ("D1", "D6")
"""The sites of network primaries 0 and 1, in primary order."""
MIN_CORRELATION: Final[float] = 0.99
MAX_MEDIAN_ABS_DIFFERENCE_MW: Final[float] = 1.0
SHIFTS_MINUTES: Final[tuple[int, ...]] = (0, 30, 60)
"""Shifts of the download's start labels that the alignment check compares; 30 is the chosen one."""
CHOSEN_SHIFT_MINUTES: Final[int] = 30


def grid_length() -> int:
    """Return the number of half-hours on the label grid."""
    return int((GRID_END - GRID_START) / STEP) + 1


def solar_grid_length() -> int:
    """Return the number of half-hours on the solar grid."""
    return int((SOLAR_GRID_END - GRID_START) / STEP) + 1


def grid_index_of(*, times: pl.Series) -> np.ndarray:
    """Return the grid index of period-ending UTC stamps."""
    micro = times.dt.epoch("us").to_numpy()
    start = int(GRID_START.timestamp() * 1e6)
    return (micro - start) // 1_800_000_000


def solar_grid_path() -> Path:
    """Return the file the solar grid is written to and read from."""
    return mine.top_root() / "inputs" / "solar_grid.npz"


def scaled(*, value: np.ndarray) -> np.ndarray:
    """Apply the fixed affine map `(v - 0.1) / 0.2` of load factors."""
    centre, width = mine.LOAD_FACTOR_SCALE
    return (value - centre) / width


# --- PV_Live labels -----------------------------------------------------------------------------


def load_factor_frame(*, shift_minutes: int = CHOSEN_SHIFT_MINUTES) -> pl.DataFrame:
    """Return PV_Live's load factor per grid supply point and period-ending valid time.

    Args:
        shift_minutes: Minutes added to the download's start-of-half-hour `time` to get the valid
            time; 30 is the convention of this repository.

    Returns:
        Columns `gsp_id`, `valid_time`, `generation_mw`, `capacity_mwp`, and `load_factor`, which
        is null where the generation is null or the capacity is null or not positive.

    Raises:
        ValueError: If a grid supply point's name differs from `PVLIVE_GSP_NAMES`.
    """
    frame = pl.read_parquet(
        mine.PVLIVE_MARKET,
        columns=["time", "gsp_id", "gsp_name", "generation_mw", "capacity_mwp"],
    ).filter(pl.col("gsp_id").is_in(list(mine.PVLIVE_GSP_OF_PRIMARY)))
    for gsp, name in zip(mine.PVLIVE_GSP_OF_PRIMARY, mine.PVLIVE_GSP_NAMES, strict=True):
        found = frame.filter(pl.col("gsp_id") == gsp)["gsp_name"].unique().to_list()
        if found != [name]:
            msg = f"PV_Live grid supply point {gsp} is named {found}, expected {name}"
            raise ValueError(msg)
    return frame.select(
        gsp_id=pl.col("gsp_id").cast(pl.Int32),
        valid_time=pl.col("time") + pl.duration(minutes=shift_minutes),
        generation_mw=pl.col("generation_mw"),
        capacity_mwp=pl.col("capacity_mwp"),
        load_factor=pl.when(pl.col("capacity_mwp") > 0)
        .then(pl.col("generation_mw") / pl.col("capacity_mwp"))
        .otherwise(None),
    )


def pvlive_labels() -> np.ndarray:
    """Return `(load_factor - 0.1) / 0.2` of each primary on the grid, NaN where missing.

    Returns:
        An array of shape (2, grid length), float32, in the order of `PVLIVE_GSP_OF_PRIMARY`.
    """
    frame = load_factor_frame()
    out = np.full((2, grid_length()), np.nan, dtype=np.float32)
    for primary, gsp in enumerate(mine.PVLIVE_GSP_OF_PRIMARY):
        part = frame.filter(pl.col("gsp_id") == gsp, pl.col("load_factor").is_not_null())
        index = grid_index_of(times=part["valid_time"])
        inside = (index >= 0) & (index < out.shape[1])
        out[primary, index[inside]] = scaled(value=part["load_factor"].to_numpy()[inside])
    return out


def row_labels(
    *, labels: np.ndarray, primary: np.ndarray, target_idx: np.ndarray, refit: datetime
) -> np.ndarray:
    """Return the auxiliary label of each pre-training row, with the embargo applied.

    Args:
        labels: The output of `pvlive_labels`.
        primary: The network primary of each row (0 or 1).
        target_idx: The grid index of each row's valid time.
        refit: The fold's refit time (00:00 UTC on the first day of the test month).

    Returns:
        A float32 array: the label, or `LABEL_MISSING` where the label is NaN or the row's valid
        time is after the refit minus `AUX_LABEL_EMBARGO_DAYS` days.

    Raises:
        ValueError: If a target index is outside the grid.
    """
    if len(target_idx) and (target_idx.min() < 0 or target_idx.max() >= labels.shape[1]):
        msg = "a pre-training row's valid time is outside the label grid"
        raise ValueError(msg)
    last = refit - timedelta(days=mine.AUX_LABEL_EMBARGO_DAYS)
    last_index = int((last - GRID_START) / STEP)
    value = labels[primary, target_idx]
    keep = np.isfinite(value) & (target_idx <= last_index)
    return np.where(keep, value, mine.LABEL_MISSING).astype(np.float32)


def alignment_check() -> dict[str, Any]:
    """Compare the shifted market download with experiment 749's end-labelled PV_Live file.

    Returns:
        For each shift in `SHIFTS_MINUTES`, the correlation and the median absolute difference in
        MW over the overlap, per grid supply point, and whether the chosen shift passes.

    Raises:
        ValueError: If the chosen shift fails a threshold or another shift correlates better.
    """
    files = sorted(ML_EXPERIMENTS_DATA_DIR.glob("00749-*/pvlive/pvlive_gsp.parquet"))
    if len(files) != 1:
        msg = f"expected one experiment 749 PV_Live file, found {files}"
        raise ValueError(msg)
    reference = pl.read_parquet(files[0], columns=["gsp_id", "datetime_gmt", "generation_mw"])
    out: dict[str, Any] = {}
    for gsp in mine.PVLIVE_GSP_OF_PRIMARY:
        own = reference.filter(pl.col("gsp_id") == gsp).select(
            "datetime_gmt", reference_mw=pl.col("generation_mw")
        )
        per_shift: dict[str, dict[str, float]] = {}
        for shift in SHIFTS_MINUTES:
            market = load_factor_frame(shift_minutes=shift).filter(pl.col("gsp_id") == gsp)
            joined = (
                market.select("valid_time", "generation_mw")
                .join(own, left_on="valid_time", right_on="datetime_gmt", how="inner")
                .drop_nulls()
            )
            a = joined["generation_mw"].to_numpy()
            b = joined["reference_mw"].to_numpy()
            per_shift[str(shift)] = {
                "rows": float(len(a)),
                "correlation": float(np.corrcoef(a, b)[0, 1]),
                "median_abs_difference_mw": float(np.median(np.abs(a - b))),
            }
        chosen = per_shift[str(CHOSEN_SHIFT_MINUTES)]
        best = max(per_shift, key=lambda s: per_shift[s]["correlation"])
        out[str(gsp)] = {"by_shift": per_shift, "best_shift": int(best)}
        if (
            chosen["correlation"] <= MIN_CORRELATION
            or chosen["median_abs_difference_mw"] >= MAX_MEDIAN_ABS_DIFFERENCE_MW
            or int(best) != CHOSEN_SHIFT_MINUTES
        ):
            msg = f"PV_Live alignment check failed for grid supply point {gsp}: {out[str(gsp)]}"
            raise ValueError(msg)
    return out


# --- solar grid ---------------------------------------------------------------------------------


def softmin_numpy(*, u: np.ndarray, k: np.ndarray, tau: float = mine.SOFTMIN_TAU) -> np.ndarray:
    """Return `-tau * log(exp(-u / tau) + exp(-k / tau))`, computed stably."""
    low = np.minimum(u, k)
    return low - tau * np.log(np.exp(-(u - low) / tau) + np.exp(-(k - low) / tau))


def u_numpy(*, shortwave: np.ndarray, ghi_cs: np.ndarray, g_cs: np.ndarray) -> np.ndarray:
    """Return arm S's horizontal-corrected solar load factor `u` (the reference formula).

    `u = (SW / 1000) * (1 + k * (g_cs - 1))`, with the sky index `k = clip(SW / GHI_cs, 0, 1)`
    where `GHI_cs` is at least `DAYLIGHT_FLOOR_W_M2`, and 0 otherwise. The tilt gain is thus applied
    in proportion to how clear the sky is.

    Args:
        shortwave: The ensemble-mean downward short-wave flux in W/m2 (negative values read as 0).
        ghi_cs: Production's Haurwitz clear-sky mean in W/m2.
        g_cs: The clear-sky tilt gain.

    Returns:
        `u`, in load-factor units.
    """
    sw = np.maximum(shortwave.astype(np.float64), 0.0)
    ghi = ghi_cs.astype(np.float64)
    day = ghi >= mine.DAYLIGHT_FLOOR_W_M2
    sky = np.where(day, np.clip(sw / np.where(day, ghi, 1.0), 0.0, 1.0), 0.0)
    return sw / 1000.0 * (1.0 + sky * (g_cs.astype(np.float64) - 1.0))


def series_coordinates() -> list[tuple[float, float]]:
    """Return the (latitude, longitude) of sites D1 and D6, in primary order."""
    import e00087_common as common  # ty: ignore[unresolved-import]

    table = common.series_table().filter(pl.col("site").is_in(list(GRID_SITES)))
    rows = {
        r["site"]: (float(r["latitude"]), float(r["longitude"]))
        for r in table.iter_rows(named=True)
    }
    return [rows[site] for site in GRID_SITES]


def solar_grid() -> dict[str, np.ndarray]:
    """Build `GHI_cs` and `g_cs` of both sites on the grid.

    Returns:
        `ghi_cs` and `g_cs`, each float32 of shape (2, grid length), in primary order.

    Raises:
        ValueError: If the module's grid constants differ from the experiments' modules.
    """
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]
    import pvlib
    from ml_core.features._radiation import _half_hour_clear_sky

    if common.GRID_START != GRID_START or k633.GRID_END != GRID_END:
        msg = "the grid constants of e00753_columns differ from experiment 87's and 633's"
        raise ValueError(msg)
    if SOLAR_GRID_END < k633.GRID_END + SOLAR_GRID_MIN_MARGIN:
        msg = "the solar grid must end at least 15 days after the label grid, as test rows do"
        raise ValueError(msg)
    # Index i is the valid time GRID_START + i * 30 min, so the first stamp is GRID_START itself.
    times = pl.datetime_range(
        GRID_START, SOLAR_GRID_END, interval="30m", time_unit="us", time_zone="UTC", eager=True
    )
    coordinates = series_coordinates()
    ghi = np.zeros((2, len(times)), dtype=np.float32)
    gain = np.ones((2, len(times)), dtype=np.float32)
    day_of_year = times.dt.ordinal_day().to_numpy()
    for primary, (latitude, longitude) in enumerate(coordinates):
        sky = (
            _half_hour_clear_sky(
                targets=pl.DataFrame(
                    {"time_series_id": [primary] * len(times), "valid_time": times}
                ).lazy(),
                coordinates=pl.DataFrame(
                    {"time_series_id": [primary], "latitude": [latitude], "longitude": [longitude]}
                ).lazy(),
            )
            .collect()
            .sort("valid_time")
        )
        if sky["valid_time"].to_list() != times.to_list():
            msg = "the clear-sky table does not cover the grid one-to-one"
            raise ValueError(msg)
        clear = sky["_clear_sky"].to_numpy().astype(np.float64)
        derived = common.derived_columns(valid_time=times, latitude=latitude, longitude=longitude)
        zenith = derived["solar_zenith"].to_numpy().astype(np.float64)
        azimuth = derived["solar_azimuth"].to_numpy().astype(np.float64)
        split = pvlib.irradiance.erbs(ghi=clear, zenith=zenith, datetime_or_doy=day_of_year)
        poa = pvlib.irradiance.get_total_irradiance(
            surface_tilt=mine.TILT_DEG,
            surface_azimuth=180.0,
            solar_zenith=zenith,
            solar_azimuth=azimuth,
            dni=split["dni"],
            ghi=clear,
            dhi=split["dhi"],
            albedo=mine.ALBEDO,
            model="isotropic",
        )["poa_global"]
        ratio = np.where(
            clear >= mine.DAYLIGHT_FLOOR_W_M2,
            np.asarray(poa) / np.where(clear > 0, clear, 1.0),
            1.0,
        )
        ghi[primary] = clear.astype(np.float32)
        gain[primary] = np.clip(np.nan_to_num(ratio, nan=1.0), 0.0, 3.0).astype(np.float32)
    return {"ghi_cs": ghi, "g_cs": gain}


_GRID_CACHE: dict[str, np.ndarray] = {}


def load_solar_grid() -> dict[str, np.ndarray]:
    """Return the stored solar grid (read once per process)."""
    if not _GRID_CACHE:
        with np.load(solar_grid_path()) as stored:
            _GRID_CACHE.update(ghi_cs=stored["ghi_cs"], g_cs=stored["g_cs"])
        if _GRID_CACHE["ghi_cs"].shape != (2, solar_grid_length()):
            msg = (
                f"the solar grid has shape {_GRID_CACHE['ghi_cs'].shape}, "
                f"not (2, {solar_grid_length()}); rebuild it with `solar-grid`"
            )
            raise ValueError(msg)
    return _GRID_CACHE


def solar_columns(*, primary: np.ndarray, target_idx: np.ndarray) -> np.ndarray:
    """Return the raw `[GHI_cs, g_cs]` columns of rows, shape (rows, 2), float32."""
    grid = load_solar_grid()
    if len(target_idx) and (target_idx.min() < 0 or target_idx.max() >= grid["ghi_cs"].shape[1]):
        msg = "a row's valid time is outside the solar grid"
        raise ValueError(msg)
    return np.stack(
        [grid["ghi_cs"][primary, target_idx], grid["g_cs"][primary, target_idx]], axis=1
    ).astype(np.float32)


# --- node summaries of the ensemble-mean weather -------------------------------------------------

NODE_ORIGIN_HOUR_UTC: Final[int] = 9
"""The native origin of every node summary file, 09:00 UTC on the day in its name."""


def node_summary_dir() -> Path:
    """Return experiment 633's node summaries, the files that arms X and S and the control read.

    Experiment 669's fold module points `prep.SUMMARY_DIR` here; the checks and figures read the
    same folder directly, because they run in a process where that module is not installed.
    """
    import e00633_common as k633  # ty: ignore[unresolved-import]

    return k633.ROOT / "inputs" / "ens_summary_nodes"


def read_node_summary(*, run_day: datetime, series: int) -> pl.DataFrame:
    """Return one series' rows of the node summary file of the run issued on a day.

    The series are the time series IDs of the node summaries themselves (28 and 27), not the
    position of a Primary substation in experiment 397's table.

    Args:
        run_day: A datetime on the run's day.
        series: The time series ID, 28 or 27.

    Returns:
        The file's rows of the series: `valid_time`, `mean_shortwave`, and the other summary columns.

    Raises:
        ValueError: If the file has no row of the series or its origin is not 09:00 UTC on the day.
    """
    path = node_summary_dir() / f"init={run_day:%Y-%m-%d}.parquet"
    table = pl.read_parquet(path).filter(pl.col("time_series_id") == series)
    expected = datetime(run_day.year, run_day.month, run_day.day, NODE_ORIGIN_HOUR_UTC, tzinfo=UTC)
    if table.is_empty() or not (table["power_fcst_init_time"] == expected).all():
        msg = f"{path} has no rows of series {series} or its origin is not {expected}"
        raise ValueError(msg)
    return table


# --- commands -----------------------------------------------------------------------------------


def command_solar_grid() -> None:
    """Build the solar grid, write it, and print its sanity values."""
    grid = solar_grid()
    target = solar_grid_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **grid)  # ty: ignore[invalid-argument-type]
    temporary.replace(target)
    times = pl.datetime_range(
        GRID_START, SOLAR_GRID_END, interval="30m", time_unit="us", time_zone="UTC", eager=True
    )
    noon = np.nonzero((times.dt.hour() == 11).to_numpy() & (times.dt.minute() == 30).to_numpy())[0]
    june = noon[times.dt.month().to_numpy()[noon] == 6]
    december = noon[times.dt.month().to_numpy()[noon] == 12]
    for primary, site in enumerate(GRID_SITES):
        for label, index in (("June 11:30", june), ("December 11:30", december)):
            print(
                f"{site} {label}: GHI_cs mean {grid['ghi_cs'][primary, index].mean():.0f} W/m2, "
                f"g_cs mean {grid['g_cs'][primary, index].mean():.3f}",
                flush=True,
            )
        night = grid["ghi_cs"][primary] < mine.DAYLIGHT_FLOOR_W_M2
        print(
            f"{site}: night half-hours {night.mean():.3f} of the grid, g_cs at night "
            f"{np.unique(grid['g_cs'][primary][night])}",
            flush=True,
        )
    print(f"wrote {target}", flush=True)


def command_labels_check() -> None:
    """Build the labels, run the alignment check, and write `checks/pvlive_labels.json`."""
    alignment = alignment_check()
    labels = pvlive_labels()
    body: dict[str, Any] = {"alignment": alignment, "labels": {}}
    for primary, gsp in enumerate(mine.PVLIVE_GSP_OF_PRIMARY):
        values = labels[primary]
        finite = np.isfinite(values)
        load = values[finite] * mine.LOAD_FACTOR_SCALE[1] + mine.LOAD_FACTOR_SCALE[0]
        body["labels"][str(gsp)] = {
            "finite_share": float(finite.mean()),
            "load_factor_max": float(load.max()),
            "load_factor_p99": float(np.percentile(load, 99)),
            "first_valid_time": str(GRID_START + int(np.argmax(finite)) * STEP),
            "last_valid_time": str(
                GRID_START + int(len(finite) - 1 - np.argmax(finite[::-1])) * STEP
            ),
        }
    embargo_test = row_labels(
        labels=labels,
        primary=np.zeros(3, dtype=np.int64),
        target_idx=np.array([10_000, 40_000, 60_000]),
        refit=GRID_START + timedelta(days=40_000 / 48 + 3),
    )
    body["embargo_example"] = embargo_test.tolist()
    target = mine.top_root() / "checks" / "pvlive_labels.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1))
    print(json.dumps(body, indent=1), flush=True)
    print(f"wrote {target}", flush=True)


def main() -> None:
    """Run one command."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "solar-grid":
        command_solar_grid()
    elif command == "labels-check":
        command_labels_check()
    else:
        print("usage: e00753_columns.py solar-grid | labels-check", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
