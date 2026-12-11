"""Build the ERA5 handover file of the three wind farms, and extend it past 2026-09-20.

`data/handover/era5_wind_at_nged_wind_farms_anonymised.parquet` is the input of experiment 210's
idle mask, and no script in either repository builds it. This script rebuilds it from the three
ERA5 tables that the fetch scripts wrote, in two steps.

1. **Reproduction gate.** The file built from the stored tables alone (2019-09-01 to 2026-09-20
   10:00 UTC) must equal the stored handover file: the same rows and keys, and every column within
   a tolerance of 1e-5 m/s (1e-3 degrees for the direction).
2. **Extended file.** The same recipe with the extension that `e00784_fetch_era5_extension.py`
   fetched (2026-09-01 onwards) taking precedence over the stored hours it overlaps, because the
   extension is a newer download of the same hours. The result goes to the experiment's data folder,
   and `data/handover/` is left unchanged because other pages cite it.

The recipe takes the cell nearest each farm (offsets 0 in the stored 3 by 3 blocks), computes the
speed as sqrt(u^2 + v^2), and the direction the wind blows from as (270 - atan2(v, u) in degrees)
mod 360. The farm labels are the anonymous `W1` to `W3`. The data-validation checks run on the
extended file and go to `validation.json` beside it.

    uv run --no-sync python ml-experiments/00784-*/e00784_build_handover.py
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ERA5_PRODUCT_DIR, ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

EXPERIMENT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00784-wind-idle-mask-monthly-refit-and-masked-training"
)
EARLY_DIR: Final[Path] = REPO_DATA_DIR / "studies/downloads/reanalysis/ERA5-WIND-2019-2023"
STORED_HANDOVER: Final[Path] = (
    REPO_DATA_DIR / "handover/era5_wind_at_nged_wind_farms_anonymised.parquet"
)
EXTENSION_PATH: Final[Path] = EXPERIMENT_DIR / "era5" / "era5_extension.parquet"
OUT_DIR: Final[Path] = EXPERIMENT_DIR / "handover"
OUT_PATH: Final[Path] = OUT_DIR / "era5_wind_at_nged_wind_farms_anonymised_extended.parquet"
SITES: Final[tuple[str, ...]] = ("W1", "W2", "W3")
RAW: Final[tuple[str, ...]] = ("u100", "v100", "u10", "v10")
SPEED_TOLERANCE: Final[float] = 1e-5
DIRECTION_TOLERANCE: Final[float] = 1e-3
MAX_PLAUSIBLE_SPEED: Final[float] = 60.0
DEGREES_IN_CIRCLE: Final[float] = 360.0


def early_table() -> pl.DataFrame:
    """Return the 2019-09 to 2023-12 hours at the cell nearest each farm.

    Returns:
        A frame with `site`, `time` (UTC, microseconds), and the four wind columns.
    """
    groups = pl.read_parquet(EARLY_DIR / "cell_groups.parquet").filter(
        (pl.col("kind") == "wind") & (pl.col("dy") == 0) & (pl.col("dx") == 0)
    )
    return (
        pl.read_parquet(EARLY_DIR / "wind_era5_cds.parquet")
        .join(groups.select("cell_id", site="label"), on="cell_id")
        .select("site", "time", *RAW)
    )


def native_table() -> pl.DataFrame:
    """Return the 2024-01 onwards hours at the cell nearest each farm.

    Returns:
        A frame with `site`, `time` (UTC, microseconds), and the four wind columns.
    """
    return (
        pl.read_parquet(ERA5_PRODUCT_DIR / "wind_native_cds.parquet")
        .filter((pl.col("dy") == 0) & (pl.col("dx") == 0))
        .select(
            "site",
            pl.col("time").dt.cast_time_unit("us").dt.replace_time_zone("UTC"),
            *RAW,
        )
    )


def with_derived(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the speeds and the 100 m direction, and put the columns in the handover order.

    Args:
        frame: Rows with `site`, `time`, and the four wind columns.

    Returns:
        The frame in the stored file's column order, sorted by farm and time.
    """
    u100, v100, u10, v10 = (pl.col(c).cast(pl.Float64) for c in RAW)
    return frame.select(
        "site",
        "time",
        wind_speed_100m=(u100**2 + v100**2).sqrt().cast(pl.Float32),
        wind_speed_10m=(u10**2 + v10**2).sqrt().cast(pl.Float32),
        wind_from_direction_100m=(
            (270.0 - pl.arctan2(v100, u100).degrees()) % DEGREES_IN_CIRCLE
        ).cast(pl.Float32),
        u100=pl.col("u100"),
        v100=pl.col("v100"),
        u10=pl.col("u10"),
        v10=pl.col("v10"),
    ).sort("site", "time")


def assemble(*, extension: pl.DataFrame | None, last_stored: datetime) -> pl.DataFrame:
    """Join the early, native, and (optionally) extension hours into one table.

    Args:
        extension: The newer download, or None to build from the stored tables alone.
        last_stored: The last hour of the stored handover file, the cut of the reproduction.

    Returns:
        The raw wind columns, one row per farm and hour.
    """
    base = pl.concat([early_table(), native_table()]).unique(subset=["site", "time"], keep="last")
    if extension is None:
        return base.filter(pl.col("time") <= last_stored)
    return pl.concat(
        [base.join(extension.select("site", "time"), on=["site", "time"], how="anti"), extension]
    )


def reproduction_gate(*, built: pl.DataFrame, stored: pl.DataFrame) -> dict[str, float]:
    """Compare the rebuilt file with the stored one and raise if it differs.

    Args:
        built: The file built from the stored tables alone.
        stored: The stored handover file.

    Returns:
        The largest absolute difference of each numeric column.

    Raises:
        ValueError: If the keys differ or a column differs by more than its tolerance.
    """
    if built.height != stored.height:
        msg = f"row count {built.height} differs from the stored {stored.height}"
        raise ValueError(msg)
    joined = built.join(stored, on=["site", "time"], how="inner", suffix="_stored")
    if joined.height != stored.height:
        msg = f"only {joined.height} of {stored.height} keys match"
        raise ValueError(msg)
    largest = {}
    for column in built.columns[2:]:
        tolerance = DIRECTION_TOLERANCE if column == "wind_from_direction_100m" else SPEED_TOLERANCE
        diff = (pl.col(column) - pl.col(f"{column}_stored")).abs()
        if column == "wind_from_direction_100m":
            diff = diff.map_batches(lambda s: np.minimum(s, DEGREES_IN_CIRCLE - s))
        value = float(joined.select(diff.max()).item())
        largest[column] = value
        if value > tolerance:
            msg = f"{column} differs by up to {value} (tolerance {tolerance})"
            raise ValueError(msg)
    return largest


def validate(*, frame: pl.DataFrame) -> dict[str, object]:
    """Run the data-validation checks that apply to a point table of hourly winds.

    Args:
        frame: The extended handover table.

    Returns:
        The measured value of each check.
    """
    out: dict[str, object] = {}
    per_site = frame.group_by("site").agg(
        n=pl.len(), first=pl.col("time").min(), last=pl.col("time").max()
    )
    hours = {
        row["site"]: (row["last"] - row["first"]).total_seconds() / 3600 + 1
        for row in per_site.iter_rows(named=True)
    }
    out["rows_per_site"] = dict(zip(per_site["site"], per_site["n"], strict=True))
    out["expected_rows_per_site"] = hours
    out["duplicate_keys"] = frame.height - frame.select(pl.struct("site", "time").n_unique()).item()
    out["nulls_and_nans"] = {
        c: int(frame[c].null_count() + frame[c].is_nan().sum()) for c in frame.columns[2:]
    }
    out["speed_100m_range"] = list(
        frame.select(
            pl.col("wind_speed_100m").min().alias("a"), pl.col("wind_speed_100m").max().alias("b")
        ).row(0)
    )
    out["direction_range"] = list(
        frame.select(
            pl.col("wind_from_direction_100m").min().alias("a"),
            pl.col("wind_from_direction_100m").max().alias("b"),
        ).row(0)
    )
    out["speed_100m_above_10m_share"] = float(
        frame.select((pl.col("wind_speed_100m") > pl.col("wind_speed_10m")).mean()).item()
    )
    w2 = frame.filter(pl.col("site") == "W2").sort("time")
    w3 = frame.filter(pl.col("site") == "W3").sort("time")
    out["w2_equals_w3_speed"] = bool((w2["wind_speed_100m"] == w3["wind_speed_100m"]).all())
    monthly = (
        frame.group_by("site", pl.col("time").dt.truncate("1mo").alias("month"))
        .agg(mean=pl.col("wind_speed_100m").mean())
        .sort("site", "month")
    )
    out["monthly_mean_speed_range_by_site"] = {
        site: list(
            group.select(pl.col("mean").min().alias("a"), pl.col("mean").max().alias("b")).row(0)
        )
        for (site,), group in monthly.partition_by("site", as_dict=True, include_key=False).items()
    }
    join_day = pl.datetime(2024, 1, 1, time_zone="UTC")
    step = frame.sort("site", "time").with_columns(
        jump=(pl.col("wind_speed_100m") - pl.col("wind_speed_100m").shift(1)).abs().over("site")
    )
    for label, instant in (
        ("2026_09_01_00", pl.datetime(2026, 9, 1, time_zone="UTC")),
        ("2026_09_20_11", pl.datetime(2026, 9, 20, 11, time_zone="UTC")),
    ):
        out[f"speed_jump_at_{label}"] = [
            float(x) for x in step.filter(pl.col("time") == instant)["jump"].to_list()
        ]
    out["mean_hourly_speed_jump_overall"] = step.select(pl.col("jump").mean()).item()
    out["speed_jump_at_2024_01_01_00"] = [
        float(x or 0.0) for x in step.filter(pl.col("time") == join_day)["jump"].to_list()
    ]
    return out


def check_report(
    *, report: dict[str, object], extended: pl.DataFrame, stored: pl.DataFrame
) -> list[str]:
    """Return the failed checks of `validate`, as sentences.

    Args:
        report: The output of `validate`.
        extended: The extended table.
        stored: The stored handover file, whose schema the extended file must match.

    Returns:
        One sentence per failed check; empty if every check passes.
    """
    problems = []
    if report["duplicate_keys"]:
        problems.append("duplicate keys")
    if any(report["nulls_and_nans"].values()):  # ty: ignore[unresolved-attribute]
        problems.append("nulls or NaNs")
    if report["rows_per_site"] != {k: int(v) for k, v in report["expected_rows_per_site"].items()}:  # ty: ignore[unresolved-attribute]
        problems.append("a site has gaps or duplicates in its hourly series")
    low, high = report["speed_100m_range"]  # ty: ignore[not-iterable]
    if low < 0 or high > MAX_PLAUSIBLE_SPEED:
        problems.append("a 100 m speed is outside 0 to 60 m/s")
    low, high = report["direction_range"]  # ty: ignore[not-iterable]
    if low < 0 or high > DEGREES_IN_CIRCLE:
        problems.append("a direction is outside 0 to 360 degrees")
    if not report["w2_equals_w3_speed"]:
        problems.append("W2 and W3 differ although they share one cell")
    if extended.schema != stored.schema:
        problems.append("the schema differs from the stored file")
    return problems


def main() -> int:
    """Run the reproduction gate, then write the extended file and its validation.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    stored = pl.read_parquet(STORED_HANDOVER).sort("site", "time")
    last_stored = stored.select(pl.col("time").max()).item()
    built = with_derived(frame=assemble(extension=None, last_stored=last_stored))
    if built.schema != stored.schema:
        msg = f"schema {built.schema} differs from the stored {stored.schema}"
        raise ValueError(msg)
    gate = reproduction_gate(built=built, stored=stored)
    print("reproduction gate passed; largest differences:", gate)
    if args.gate_only:
        return 0
    extension = pl.read_parquet(EXTENSION_PATH)
    extended = with_derived(frame=assemble(extension=extension, last_stored=last_stored))
    revised = (
        extended.join(stored, on=["site", "time"], suffix="_stored")
        .filter(
            (pl.col("wind_speed_100m") - pl.col("wind_speed_100m_stored")).abs() > SPEED_TOLERANCE
        )
        .height
    )
    report = validate(frame=extended)
    problems = check_report(report=report, extended=extended, stored=stored)
    if problems:
        msg = f"the extended file failed validation: {problems}"
        raise ValueError(msg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    partial = OUT_PATH.with_suffix(".parquet.partial")
    extended.write_parquet(partial)
    partial.rename(OUT_PATH)
    report["reproduction_gate_largest_differences"] = gate
    report["stored_hours_revised_by_extension"] = revised
    report["last_time"] = str(extended["time"].max())
    (OUT_DIR / "validation.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
