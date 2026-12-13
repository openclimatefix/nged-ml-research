"""Experiment 793: reduce the production ENS table to hourly population-weighted series.

The production `nwp` Delta table holds every 00:00 UTC ECMWF ENS run on the H3 cells of
resolution 5 that cover Great Britain, 51 members, leads 0 to 360 hours. For each run this script
reads leads 0 to 72 hours (3-hourly), takes each member's population-weighted mean over each GSP
group's cells and over Great Britain's (`population_h3.parquet`), interpolates in time with
experiment 778's rules (`CountrySettings.ens_interpolation`, the same PCHIP and production
radiation paths), averages the half-hours of each hour, and only then takes the ensemble mean and
the member spread. Precipitation is converted from kg/m²/s to mm/h.

The 925 hPa temperature comes from this experiment's own download (`e00793_dynamical.py`), on the
0.25 degree grid that `population_era5.parquet` weights; where a run's store is on disk, the hourly
table gains `temperature_925hpa` and the inversion `t925_minus_t2m`. Wind speed is derived per
member from the 10 m components.

Each run is written to `tables/ens_hourly/<init>.parquet` as soon as it is reduced, so a re-run
resumes. Columns: `init_time`, `valid_time` (the hour's start), `lead_hours`, `series_id`,
`<variable>_mean` and `<variable>_spread` (standard deviation across members, `ddof=0`) as Float32,
`missing_tcc` (bool, one value per run), and `dropped_members` (Int16, one value per run). The
production table has no `total_cloud_cover_atmosphere` column for the runs of 1 April 2024 to 20
November 2025; for a run whose files lack the column, the cloud-cover columns are NaN and
`missing_tcc` is true. Files written before the flag existed lack the column, and `read_ens_hourly`
reads it as false for them, because every such run has the cloud cover. `lineage.json` in the folder
records the columns and the runs that lack cloud cover.

A member with a missing value in any variable of a run is dropped from every variable of that run,
the 925 hPa temperature included, before the ensemble mean and spread; `dropped_members` counts
the members dropped, and a run that would lose more than `MAX_DROPPED_MEMBERS` raises. Files
written before the column existed read it as 0, because every such run kept all 51 members.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_ens.py --workers 6
```
"""

import argparse
import json
import time as clock
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import xarray as xr
from deltalake import DeltaTable
from e00778_ens_interpolation import (
    DERIVED_INVERSION,
    DERIVED_WIND_SPEED,
    HALF_HOURS_PER_HOUR,
    SECONDS_PER_HOUR,
    _window_variable,
    hourly_members,
)
from e00793_gate import gate_or_smoke
from e00793_settings import (
    EXPERIMENT_DIR,
    GB,
    PRODUCTION_ENS_MODEL_ID,
    PRODUCTION_ENS_TABLE,
    T925_DIR,
    T925_VARIABLE,
)
from ml_core.features._radiation import LONG_WAVE, SHORT_WAVE
from scipy.interpolate import PchipInterpolator

TABLES_DIR: Final[Path] = EXPERIMENT_DIR / "tables"
ENS_HOURLY_DIR: Final[Path] = TABLES_DIR / "ens_hourly"
MEMBERS: Final[int] = 51
OPTIONAL_ENS_VARIABLES: Final[frozenset[str]] = frozenset({"total_cloud_cover_atmosphere"})
"""The variables a run's files may lack; the run then gets NaN for them and `missing_tcc`."""
MISSING_TCC: Final[str] = "missing_tcc"
DROPPED_MEMBERS: Final[str] = "dropped_members"
MAX_DROPPED_MEMBERS: Final[int] = 5
"""A run with more members holding a missing value than this raises rather than dropping them."""
LINEAGE_NAME: Final[str] = "lineage.json"
SERIES_IDS: Final[tuple[str, ...]] = GB.series_ids
"""The national series first, then the 14 groups."""


def run_files(*, table: Path = PRODUCTION_ENS_TABLE) -> dict[datetime, list[str]]:
    """Return the parquet files of every ENS run in the production table.

    Args:
        table: The production `nwp` table.

    Returns:
        Run (naive UTC) mapped to its files.
    """
    files: dict[datetime, list[str]] = {}
    for uri in DeltaTable(str(table)).file_uris():
        marker = f"nwp_model_id={PRODUCTION_ENS_MODEL_ID}/init_time="
        if marker not in uri:
            continue
        text = uri.split(marker, 1)[1].split("/", 1)[0].replace("%3A", ":").replace("%20", " ")
        init = datetime.fromisoformat(text.rstrip("Z")).replace(tzinfo=None)
        files.setdefault(init, []).append(uri.removeprefix("file://"))
    return dict(sorted(files.items()))


def ens_cells() -> set[int]:
    """Return the H3 cells of the production table's newest ENS run."""
    files = run_files()
    newest = files[max(files)]
    return set(pl.read_parquet(newest, columns=["h3_index"])["h3_index"].unique().to_list())


def weight_matrix(*, weights: pl.DataFrame, cells: np.ndarray) -> np.ndarray:
    """Return the (cells, series) weight matrix in the order of `cells` and `SERIES_IDS`.

    Args:
        weights: `population_h3.parquet`: `series_id`, `h3_index`, `weight`.
        cells: The cells, in the order of the stamps' last axis.

    Returns:
        The matrix; each column sums to 1.

    Raises:
        ValueError: If a weighted cell is missing from the run, or a column does not sum to 1.
    """
    position = {int(cell): index for index, cell in enumerate(cells)}
    missing = set(weights["h3_index"].to_list()) - set(position)
    if missing:
        msg = f"{len(missing)} weighted H3 cells are not in the run"
        raise ValueError(msg)
    matrix = np.zeros((cells.size, len(SERIES_IDS)))
    series_position = {series: index for index, series in enumerate(SERIES_IDS)}
    for series, cell, weight in weights.select("series_id", "h3_index", "weight").iter_rows():
        matrix[position[int(cell)], series_position[series]] += weight
    if not np.allclose(matrix.sum(axis=0), 1.0):
        msg = f"weight columns sum to {matrix.sum(axis=0)}"
        raise ValueError(msg)
    return matrix


def regional_stamps(
    *, files: list[str], init: datetime, weights: pl.DataFrame
) -> tuple[np.ndarray, dict[str, np.ndarray], frozenset[str], np.ndarray]:
    """Return the leads and each variable's population-weighted value per stamp, member, series.

    Args:
        files: The run's parquet files.
        init: The run.
        weights: `population_h3.parquet`.

    Returns:
        The leads in hours; per variable, an array (leads, members, series); and the variables
        of `OPTIONAL_ENS_VARIABLES` that the run's files lack, whose arrays are all NaN; and the
        indices of the members with a missing value in any variable, which the caller drops. The
        window variables' lead-0 value is NaN. Precipitation is in mm/h.

    Raises:
        RuntimeError: If the run's leads or members are not as expected, its files lack a
            variable outside `OPTIONAL_ENS_VARIABLES`, or more than `MAX_DROPPED_MEMBERS` members
            hold a missing value.
    """
    last = init + timedelta(hours=GB.ens_max_lead_hours)
    scan = pl.scan_parquet(files)
    names = set(scan.collect_schema().names())
    absent = frozenset(variable for variable in GB.ens_variables if variable not in names)
    if absent - OPTIONAL_ENS_VARIABLES:
        msg = f"{init}: the run's files lack {sorted(absent - OPTIONAL_ENS_VARIABLES)}"
        raise RuntimeError(msg)
    present = [variable for variable in GB.ens_variables if variable not in absent]
    frame = (
        scan.filter(pl.col("valid_time").dt.replace_time_zone(None) <= last)
        .select("h3_index", "ensemble_member", "valid_time", *present)
        .collect()
        .sort("valid_time", "ensemble_member", "h3_index")
    )
    leads = np.unique(
        (
            (frame["valid_time"].dt.replace_time_zone(None) - init).dt.total_seconds() // 3600
        ).to_numpy()
    ).astype(int)
    expected = np.arange(0, GB.ens_max_lead_hours + 1, GB.ens_step_hours)
    cells = np.unique(frame["h3_index"].to_numpy())
    members = np.unique(frame["ensemble_member"].to_numpy())
    if not np.array_equal(leads, expected) or not np.array_equal(members, np.arange(MEMBERS)):
        msg = f"{init}: leads {leads.tolist()}, {frame['ensemble_member'].n_unique()} members"
        raise RuntimeError(msg)
    if frame.height != leads.size * MEMBERS * cells.size:
        msg = f"{init}: {frame.height} rows, not {leads.size} x {MEMBERS} x {cells.size}"
        raise RuntimeError(msg)
    matrix = weight_matrix(weights=weights, cells=cells)
    regional: dict[str, np.ndarray] = {}
    for variable in absent:
        regional[variable] = np.full((leads.size, MEMBERS, matrix.shape[1]), np.nan)
    bad = np.zeros(MEMBERS, dtype=bool)
    for variable in present:
        values = frame[variable].cast(pl.Float64).fill_null(np.nan).to_numpy()
        values = values.reshape(leads.size, MEMBERS, cells.size)
        window = GB.ens_interpolation[variable] != "pchip_at_stamp"
        checked = values[1:] if window else values
        missing = np.isnan(checked).any(axis=(0, 2))
        if missing.any():
            print(f"{init}: {variable} has missing values in members {np.flatnonzero(missing)}")
        bad |= missing
        reduced = values @ matrix
        if variable == GB.precipitation_variable:
            reduced *= SECONDS_PER_HOUR
        regional[variable] = reduced
    dropped = np.flatnonzero(bad)
    if dropped.size > MAX_DROPPED_MEMBERS:
        msg = f"{init}: {dropped.size} members hold missing values, more than {MAX_DROPPED_MEMBERS}"
        raise RuntimeError(msg)
    return leads, regional, absent, dropped


def t925_stamps(*, init: datetime, era5_weights: pl.DataFrame) -> np.ndarray | None:
    """Return the run's population-weighted 925 hPa temperature, or None if it is not on disk.

    Args:
        init: The run.
        era5_weights: `population_era5.parquet`: `group`, `latitude`, `longitude`, `weight`.

    Returns:
        Shape (leads, members, series), or None.

    Raises:
        RuntimeError: If a weighted grid point is missing from the store, a value is NaN, or the
            members are not 0 to 50 in order (the ENS table's members, so a member index means the
            same member in both).
    """
    store = T925_DIR / f"{init:%Y%m%dT%H}.zarr"
    if not store.exists():
        return None
    with xr.open_zarr(store, consolidated=True) as dataset:
        values = dataset[T925_VARIABLE].transpose(
            "lead_time", "ensemble_member", "latitude", "longitude"
        )
        members = values["ensemble_member"].to_numpy()
        lat = np.round(values["latitude"].to_numpy(), 2)
        lon = np.round(values["longitude"].to_numpy(), 2)
        array = values.to_numpy().astype(np.float64)
    if not np.array_equal(members, np.arange(MEMBERS)):
        msg = f"{init}: the 925 hPa members are {members.tolist()}, not 0 to {MEMBERS - 1} in order"
        raise RuntimeError(msg)
    if np.isnan(array).any():
        msg = f"{init}: {int(np.isnan(array).sum())} NaN values in the 925 hPa store"
        raise RuntimeError(msg)
    out = np.zeros((array.shape[0], array.shape[1], len(SERIES_IDS)))
    lat_index = {value: index for index, value in enumerate(lat.tolist())}
    lon_index = {value: index for index, value in enumerate(lon.tolist())}
    for column, series in enumerate(SERIES_IDS):
        rows = era5_weights.filter(pl.col("group") == series)
        try:
            i = np.array([lat_index[round(value, 2)] for value in rows["latitude"].to_list()])
            j = np.array([lon_index[round(value, 2)] for value in rows["longitude"].to_list()])
        except KeyError as error:
            msg = f"{init}: grid point {error} is outside the 925 hPa store"
            raise RuntimeError(msg) from error
        out[:, :, column] = array[:, :, i, j] @ rows["weight"].to_numpy()
    return out


def interpolate_half_hours(
    *, leads: np.ndarray, regional: dict[str, np.ndarray], init: datetime, centres: pl.DataFrame
) -> dict[str, np.ndarray]:
    """Interpolate every variable to half-hours with experiment 778's rules, and derive the rest.

    The wind speed is derived per member; the inversion only where the 925 hPa temperature exists.

    Args:
        leads: The leads in hours.
        regional: Per variable, shape (leads, members, series).
        init: The run.
        centres: Columns `time_series_id`, `latitude`, `longitude`: each series' centre.

    Returns:
        Per variable, shape (half-hours, members, series).

    Raises:
        ValueError: If a variable has no rule.
    """
    count = GB.ens_max_lead_hours * HALF_HOURS_PER_HOUR
    midpoints = np.arange(1, count + 1) / HALF_HOURS_PER_HOUR - 0.5 / HALF_HOURS_PER_HOUR
    half: dict[str, np.ndarray] = {}
    for variable, values in regional.items():
        rule = GB.ens_interpolation.get(variable)
        if np.isnan(values).all():
            half[variable] = np.full((count, *values.shape[1:]), np.nan)
            continue
        if rule == "pchip_at_stamp":
            half[variable] = PchipInterpolator(leads, values, axis=0)(midpoints)
        elif rule in {"short_wave_window", "pchip_at_window_midpoint"}:
            half[variable] = _window_variable(
                values=values,
                leads=leads,
                init=init,
                column=SHORT_WAVE if rule == "short_wave_window" else LONG_WAVE,
                centres=centres,
            )
        else:
            msg = f"{variable} has no interpolation rule"
            raise ValueError(msg)
        if variable in GB.ens_clipped_at_zero:
            half[variable] = np.clip(half[variable], 0.0, None)
    if T925_VARIABLE in half:
        half[DERIVED_INVERSION] = half[T925_VARIABLE] - half["temperature_2m"]
    eastward, northward = GB.wind_components
    half[DERIVED_WIND_SPEED] = np.hypot(half[eastward], half[northward])
    return half


def series_centres(*, weights: pl.DataFrame) -> pl.DataFrame:
    """Return each series' population-weighted centre, keyed by its position in `SERIES_IDS`.

    Args:
        weights: `population_h3.parquet`.

    Returns:
        Columns `time_series_id`, `latitude`, `longitude`.
    """
    import h3

    rows = []
    for position, series in enumerate(SERIES_IDS):
        part = weights.filter(pl.col("series_id") == series)
        points = np.array(
            [h3.cell_to_latlng(h3.int_to_str(int(cell))) for cell in part["h3_index"].to_list()]
        )
        w = part["weight"].to_numpy()
        rows.append((position, float(points[:, 0] @ w), float(points[:, 1] @ w)))
    return pl.DataFrame(
        rows,
        schema={"time_series_id": pl.Int64, "latitude": pl.Float64, "longitude": pl.Float64},
        orient="row",
    )


def reduce_run(
    *,
    init: datetime,
    files: list[str],
    weights: pl.DataFrame,
    era5_weights: pl.DataFrame,
    centres: pl.DataFrame,
) -> pl.DataFrame:
    """Reduce one ENS run to hourly population-weighted means and spreads per series.

    Args:
        init: The run.
        files: The run's parquet files.
        weights: `population_h3.parquet`.
        era5_weights: `population_era5.parquet`.
        centres: The output of `series_centres`.

    Returns:
        One row per series and hour, leads 0 to `ens_max_lead_hours - 1`, with `missing_tcc`
        and `dropped_members`.
    """
    leads, regional, absent, dropped = regional_stamps(files=files, init=init, weights=weights)
    t925 = t925_stamps(init=init, era5_weights=era5_weights)
    if t925 is not None:
        regional[T925_VARIABLE] = t925
    regional = {
        variable: np.delete(values, dropped, axis=1) for variable, values in regional.items()
    }
    hourly = hourly_members(
        half=interpolate_half_hours(leads=leads, regional=regional, init=init, centres=centres)
    )
    hours = np.arange(GB.ens_max_lead_hours)
    n_series = len(SERIES_IDS)
    columns: dict[str, np.ndarray] = {}
    for variable, values in hourly.items():
        columns[f"{variable}_mean"] = values.mean(axis=1).astype(np.float32).ravel()
        columns[f"{variable}_spread"] = values.std(axis=1).astype(np.float32).ravel()
    return pl.DataFrame(
        {
            "init_time": np.full(hours.size * n_series, np.datetime64(init, "us")),
            "valid_time": np.repeat(
                np.datetime64(init, "us") + hours.astype("timedelta64[h]"), n_series
            ),
            "lead_hours": np.repeat(hours, n_series).astype(np.int16),
            "series_id": np.tile(np.array(SERIES_IDS), hours.size),
            **columns,
            MISSING_TCC: np.full(hours.size * n_series, bool(absent)),
            DROPPED_MEMBERS: np.full(hours.size * n_series, dropped.size, dtype=np.int16),
        }
    )


def _job(job: tuple[datetime, list[str], Path]) -> str:
    """Reduce one run and write its file atomically; return a progress line."""
    init, files, out_dir = job
    weights = pl.read_parquet(TABLES_DIR / "population_h3.parquet")
    era5_weights = pl.read_parquet(TABLES_DIR / "population_era5.parquet")
    started = clock.monotonic()
    frame = reduce_run(
        init=init,
        files=files,
        weights=weights,
        era5_weights=era5_weights,
        centres=series_centres(weights=weights),
    )
    path = out_dir / f"{init:%Y%m%dT%H}.parquet"
    partial = path.with_suffix(".parquet.partial")
    frame.write_parquet(partial)
    partial.rename(path)
    return f"{init:%Y-%m-%d}: {clock.monotonic() - started:.1f} s"


def build_ens_hourly(*, out_dir: Path, workers: int, limit: int | None) -> None:
    """Reduce every run not yet on disk.

    Args:
        out_dir: The `ens_hourly` folder.
        workers: Processes.
        limit: Reduce at most this many runs (for a smoke run), or None.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (init, files, out_dir)
        for init, files in run_files().items()
        if not (out_dir / f"{init:%Y%m%dT%H}.parquet").exists()
    ]
    jobs = jobs[:limit] if limit is not None else jobs
    print(f"{len(jobs)} runs to reduce with {workers} workers", flush=True)
    if workers <= 1:
        for job in jobs:
            print(_job(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for line in pool.map(_job, jobs):
                print(line, flush=True)
    write_lineage(folder=out_dir)


def read_ens_hourly(*, folder: Path = ENS_HOURLY_DIR) -> pl.LazyFrame:
    """Scan every reduced run lazily, with the union of the runs' columns.

    A column missing from a run (the 925 hPa) reads as null, except `missing_tcc`, which reads as
    false, and `dropped_members`, which reads as 0, for the files written before those columns
    existed.

    Args:
        folder: The `ens_hourly` folder.

    Returns:
        Every run's rows.
    """
    paths = sorted(folder.glob("*.parquet"))
    schema: dict[str, pl.DataType] = {}
    for path in paths:
        for name, dtype in pl.read_parquet_schema(path).items():
            schema.setdefault(name, dtype)
    schema.setdefault(MISSING_TCC, pl.Boolean())
    schema.setdefault(DROPPED_MEMBERS, pl.Int16())
    return pl.scan_parquet(paths, schema=schema, missing_columns="insert").with_columns(
        pl.col(MISSING_TCC).fill_null(value=False), pl.col(DROPPED_MEMBERS).fill_null(value=0)
    )


def write_lineage(*, folder: Path) -> None:
    """Write `lineage.json`: the columns, the runs lacking cloud cover, and the runs with drops.

    Print both counts.

    Args:
        folder: The `ens_hourly` folder.
    """
    runs = (
        read_ens_hourly(folder=folder)
        .group_by("init_time")
        .agg(pl.col(MISSING_TCC).any(), pl.col(DROPPED_MEMBERS).max())
        .sort("init_time")
        .collect()
    )
    missing = runs.filter(pl.col(MISSING_TCC))["init_time"]
    first = None if missing.is_empty() else f"{missing.min():%Y-%m-%d}"
    last = None if missing.is_empty() else f"{missing.max():%Y-%m-%d}"
    print(f"{missing.len()} of {runs.height} runs lack total cloud cover ({first} to {last})")
    drops = runs.filter(pl.col(DROPPED_MEMBERS) > 0)
    dropped_runs = {
        f"{init:%Y-%m-%d}": int(count)
        for init, count in zip(drops["init_time"], drops[DROPPED_MEMBERS], strict=True)
    }
    print(f"{drops.height} runs dropped members with a missing value: {dropped_runs}")
    payload = {
        "source": f"production table {PRODUCTION_ENS_TABLE}, model {PRODUCTION_ENS_MODEL_ID}",
        "script": "e00793_ens.py",
        "columns": {
            "init_time": "the ENS run (00:00 UTC), naive UTC",
            "valid_time": "the start of the hour, naive UTC",
            "lead_hours": "hours from init_time to valid_time",
            "series_id": "GSP group or Great Britain",
            "<variable>_mean": "ensemble mean of the population-weighted hourly value, Float32",
            "<variable>_spread": (
                "standard deviation across the members the run kept (ddof=0), Float32"
            ),
            MISSING_TCC: (
                "true where the production run has no total_cloud_cover_atmosphere column; the "
                "cloud-cover columns are then NaN. Files written before this column existed lack "
                "it and read as false through read_ens_hourly."
            ),
            DROPPED_MEMBERS: (
                "members dropped from every variable of the run because they held a missing "
                "value; files written before this column existed read as 0 through "
                "read_ens_hourly"
            ),
        },
        "runs": runs.height,
        "runs_missing_tcc": missing.len(),
        "first_run_missing_tcc": first,
        "last_run_missing_tcc": last,
        "runs_with_dropped_members": dropped_runs,
    }
    path = folder / LINEAGE_NAME
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(payload, indent=2) + "\n")
    partial.rename(path)


def main() -> None:
    """Reduce the production ENS runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, marker="code_review")
    out = root / "tables" / "ens_hourly" if args.smoke else ENS_HOURLY_DIR
    build_ens_hourly(out_dir=out, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
