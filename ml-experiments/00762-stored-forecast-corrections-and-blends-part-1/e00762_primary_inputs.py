"""Experiment 762, test 3: the data that the cold-night calibration reads, and the per-refit packs.

**The forecast temperature is retrievable.** Experiment 754's stored files hold only quantiles (its
`inputs/frames/init=*.parquet` hold two timestamps), so the temperature that the network read at its
origin comes from the local ECMWF ENS archive that the network itself was fed from: the 00:00 UTC
run of the origin day, averaged over the 51 members at the Primary's H3 cell (resolution 5), and
interpolated linearly in time to the valid half-hour. One run's read of the 16 Primaries' cells
takes about 20 ms. Production's own upsampler is not imported, so this value can differ from the
network's input by interpolation. If the archive lacks a run, `ens_mean_temperature` raises, and the
caller must fall back to the outcome-defined mask (`e00704_score.cold_night_mask`, which uses the
ERA5 temperature at the valid time) and say so in the report.

**The sun's elevation and the ERA5 temperature** come from the feature cache that experiments 668
and 677 read, through experiment 377's adapter, as `e00704_score.cold_night_mask` reads them.

**Packs.** `prepare` writes one compressed `.npz` per refit with the served forecast of experiment
754's control C (the mean of the seeds' quantiles, sorted), the truth, and the row attributes, so
the scoring stage needs no seeds and no torch. `E762_ROOT` redirects every output folder.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import h3
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

SLUG: Final[str] = "00762-stored-forecast-corrections-and-blends-part-1"
ROOT: Final[Path] = (
    Path(os.environ["E762_ROOT"]) if os.environ.get("E762_ROOT") else ML_EXPERIMENTS_DATA_DIR / SLUG
)
"""Every output goes under this folder. Smoke runs set `E762_ROOT` to a scratch folder."""
PACK_DIR: Final[Path] = ROOT / "primary" / "packs"
REPORT_DIR: Final[Path] = ROOT / "primary" / "report"
ENS_ARCHIVE: Final[Path] = REPO_DATA_DIR / "NWP" / "nwp_model_id=ECMWF_ENS_0_25_degree"
H3_RESOLUTION: Final[int] = 5
ENS_MEMBERS: Final[int] = 51


@dataclass
class Pack:
    """One refit's rows (the headline rows of experiment 754) and everything the scoring reads."""

    refit: str
    seeds: int
    series: np.ndarray
    origin_s: np.ndarray
    valid_s: np.ndarray
    y: np.ndarray
    scale: np.ndarray
    group: np.ndarray
    primary: np.ndarray
    block: np.ndarray
    lead_days: np.ndarray
    served: np.ndarray
    """(rows, 11) served forecast of arm C in points of effective capacity."""
    forecast_temperature_c: np.ndarray
    era5_temperature_c: np.ndarray
    elevation_deg: np.ndarray
    outcome_cold: np.ndarray
    """Experiment 754's `cold_nights` slice (the ERA5 temperature at the valid time)."""
    t2_shift: np.ndarray


def pack_path(*, refit: str) -> Path:
    """Return the file of a refit's pack."""
    return PACK_DIR / f"{refit}.npz"


def save_pack(*, pack: Pack) -> Path:
    """Write a pack to `PACK_DIR` and return its path."""
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    path = pack_path(refit=pack.refit)
    arrays = {k: v for k, v in vars(pack).items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, refit=pack.refit, seeds=pack.seeds, **arrays)
    return path


def load_pack(*, refit: str) -> Pack:
    """Read a refit's pack."""
    with np.load(pack_path(refit=refit)) as data:
        fields = {k: data[k] for k in data.files if k not in ("refit", "seeds")}
        return Pack(refit=str(data["refit"]), seeds=int(data["seeds"]), **fields)


def _run_path(*, run_s: int) -> Path:
    """Return the ENS archive folder of the 00:00 UTC run with this epoch second."""
    from datetime import UTC, datetime

    day = datetime.fromtimestamp(run_s, tz=UTC)
    return ENS_ARCHIVE / f"init_time={day:%Y-%m-%d}T00%3A00%3A00.000000Z"


def primary_cells(*, series_ids: list[int]) -> pl.DataFrame:
    """Return `time_series_id` (Int32) and the `h3_index` (Int64, resolution 5) of each Primary."""
    from studies.dp_features import default_input_paths

    table = pl.read_parquet(default_input_paths().series_table)
    kept = table.filter(pl.col("time_series_id").cast(pl.Int64).is_in(series_ids)).select(
        pl.col("time_series_id").cast(pl.Int32),
        "latitude",
        "longitude",
    )
    cells = [
        h3.str_to_int(h3.latlng_to_cell(lat, lon, H3_RESOLUTION))
        for lat, lon in zip(kept["latitude"].to_list(), kept["longitude"].to_list(), strict=True)
    ]
    return kept.select("time_series_id").with_columns(h3_index=pl.Series(cells, dtype=pl.Int64))


def read_run_mean(*, run_s: int, cells: list[int]) -> pl.DataFrame:
    """Return the member-mean 2 m temperature per cell and valid time of one run, sorted."""
    folder = _run_path(run_s=run_s)
    if not folder.exists():
        msg = f"the ENS archive has no run at {folder}"
        raise FileNotFoundError(msg)
    table = (
        pl.scan_parquet(folder / "*.parquet")
        .select("h3_index", "ensemble_member", "valid_time", "temperature_2m")
        .filter(pl.col("h3_index").is_in(cells))
        .group_by("h3_index", "valid_time")
        .agg(
            temperature_c=pl.col("temperature_2m").mean(),
            members=pl.col("ensemble_member").n_unique(),
        )
        .sort("h3_index", "valid_time")
        .collect()
    )
    if not (table["members"] == ENS_MEMBERS).all():
        msg = f"a cell of the run at {folder} lacks some of the {ENS_MEMBERS} members"
        raise ValueError(msg)
    return table


def ens_mean_temperature(*, keys: pl.DataFrame) -> np.ndarray:
    """Return the ensemble-mean 2 m temperature (degrees Celsius) the network read for each row.

    `keys` needs `time_series_id`, `nwp_init_time`, and `valid_time`. The run is the row's own
    `nwp_init_time`, so a row never sees a later run. Valid times outside the run's range give NaN.
    """
    series_ids = [int(s) for s in keys["time_series_id"].unique().to_list()]
    cells = primary_cells(series_ids=series_ids)
    rows = keys.select(
        pl.col("time_series_id").cast(pl.Int32),
        run_s=pl.col("nwp_init_time").dt.epoch("s"),
        valid_s=pl.col("valid_time").dt.epoch("s"),
    ).with_row_index("row")
    rows = rows.join(cells, on="time_series_id", how="left", maintain_order="left")
    out = np.full(keys.height, np.nan, dtype=np.float32)
    for run_s in rows["run_s"].unique().to_list():
        part = rows.filter(pl.col("run_s") == run_s)
        table = read_run_mean(run_s=int(run_s), cells=part["h3_index"].unique().to_list())
        table = table.with_columns(valid_s=pl.col("valid_time").dt.epoch("s"))
        for cell in part["h3_index"].unique().to_list():
            own = part.filter(pl.col("h3_index") == cell)
            ens = table.filter(pl.col("h3_index") == cell)
            out[own["row"].to_numpy()] = np.interp(
                own["valid_s"].to_numpy().astype(np.float64),
                ens["valid_s"].to_numpy().astype(np.float64),
                ens["temperature_c"].to_numpy().astype(np.float64),
                left=np.nan,
                right=np.nan,
            ).astype(np.float32)
    return out


def outcome_context(*, keys: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return each row's sun elevation (degrees) and ERA5 temperature (Celsius) at the valid time.

    This is the context join of `e00704_score.cold_night_mask`. A missing elevation becomes 90 (day)
    and a missing temperature becomes NaN, as there.
    """
    from datetime import UTC, datetime

    import e00377_adapter as adapter  # ty: ignore[unresolved-import]
    import e00668_compare_primaries as cp  # ty: ignore[unresolved-import]
    from studies.dp_features import default_input_paths, load_or_build_feature_cache
    from studies.eval_protocol import metrics

    series = adapter.series_table()
    cache = load_or_build_feature_cache(paths=default_input_paths(), cache_dir=cp.CACHE_DIR)
    _, context = adapter.actuals_and_context(
        cache=cache,
        series=series,
        first=datetime(2024, 4, 1, tzinfo=UTC),
        last=metrics.HOLDOUT_START,
    )
    keyed = keys.select(pl.col("time_series_id").cast(pl.Int64), "valid_time").join(
        context.select(
            pl.col("time_series_id").cast(pl.Int64), "valid_time", "temperature_c", "elevation_deg"
        ),
        on=["time_series_id", "valid_time"],
        how="left",
        maintain_order="left",
    )
    if keyed.height != keys.height:
        msg = f"the context join changed the row count: {keyed.height} against {keys.height}"
        raise ValueError(msg)
    elevation = np.nan_to_num(keyed["elevation_deg"].to_numpy().astype(np.float64), nan=90.0)
    temperature = keyed["temperature_c"].to_numpy().astype(np.float64)
    return elevation.astype(np.float32), temperature.astype(np.float32)
