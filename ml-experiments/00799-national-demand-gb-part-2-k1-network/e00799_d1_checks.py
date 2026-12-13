"""Experiment 799, stage D1: the data checks that run before any `K1-P` chain is fitted.

This module reads no torch and fits nothing. It has two modes, and both write under
`<experiment folder>/checks/`:

- `overlap`: ERA5 and CAMS against experiment 793's ENS rows on the hours they share, from
  2020-10-01 to the first development fold. Per weather column it writes the mean error (ERA5 or
  CAMS minus ENS, so a positive value means the table reads higher than ENS), the mean absolute
  error, the correlation, the shift in ENS standard deviations, and the mean error by UTC hour of
  day, which exposes a running-mean or label-convention bug. For the irradiance it also writes the
  ratio of CAMS to ENS over the hours where ENS reads above 50 W/m^2, which a unit error shows as
  4 or 0.25. Only the ENS rows with a lead of at most 48 hours are read, the first target day.
- `finite`: for every development fold, the share of finite cells per input column in the
  `K1-P` step-0 rows and in the ENS rows.

Usage:

```bash
python e00799_d1_checks.py --mode overlap
python e00799_d1_checks.py --mode finite
```
"""

import argparse
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00799_d1_settings import D1_ARMS, D1_SETTINGS_BY_NAME, EXIT_WEATHER_TABLES_ABSENT
from e00799_d1_step0 import build_step0, step0_layout
from e00799_d1_weather import ENS_COLUMN_MAP, read_hourly_weather, weather_tables_problem
from e00799_gate import experiment_dir
from e00799_settings import RunSettings
from e00799_world import month_start, read_rows, tables_dir

OVERLAP_START: Final[date] = date(2020, 10, 1)
"""The first day of the overlap of experiment 793's ENS rows and the ERA5 and CAMS tables."""
MAX_LEAD_HOURS: Final[int] = 48
"""Only the first target day of each ENS run is compared."""
GHI_COLUMN: Final[str] = "downward_short_wave_radiation_flux_surface_mean"
DAYLIGHT_W_M2: Final[float] = 50.0
"""ENS irradiance above this marks a daylight hour for the CAMS-to-ENS ratio."""
MODES: Final[tuple[str, ...]] = ("overlap", "finite")
K1P_ARM: Final[str] = "k1-p"


def overlap_statistics(*, joined: pl.DataFrame, columns: list[str]) -> dict[str, Any]:
    """Compare the table's value with the ENS value of the same series and hour.

    Args:
        joined: Rows with `time` (naive UTC), and for each column `<column>` (ENS) and
            `<column>_table` (ERA5 or CAMS), both in the ENS unit.
        columns: The weather columns to compare.

    Returns:
        For each column, the rows compared and the statistics described in the module docstring.
    """
    out: dict[str, Any] = {}
    for column in columns:
        pair = joined.select(
            "time",
            ens=pl.col(column).cast(pl.Float64),
            table=pl.col(f"{column}_table").cast(pl.Float64),
        ).drop_nulls()
        difference = pl.col("table") - pl.col("ens")
        stats = pair.select(
            rows=pl.len(),
            mean_error=difference.mean(),
            mean_abs_error=difference.abs().mean(),
            ens_std=pl.col("ens").std(),
            correlation=pl.corr("table", "ens"),
        ).row(0, named=True)
        by_hour = (
            pair.group_by(pl.col("time").dt.hour().alias("hour_utc"))
            .agg(mean_error=difference.mean())
            .sort("hour_utc")
        )
        entry: dict[str, Any] = dict(stats)
        std = stats["ens_std"]
        entry["shift_in_ens_std"] = (
            stats["mean_error"] / std if std and stats["mean_error"] is not None else None
        )
        entry["mean_error_by_hour_utc"] = dict(
            zip(by_hour["hour_utc"].to_list(), by_hour["mean_error"].to_list(), strict=True)
        )
        if column == GHI_COLUMN:
            daylight = pair.filter(pl.col("ens") > DAYLIGHT_W_M2)
            entry["cams_to_ens_ratio_daylight"] = (
                daylight.select(ratio=pl.col("table").mean() / pl.col("ens").mean()).item()
                if daylight.height
                else None
            )
        out[column] = entry
    return out


def finite_share(*, frame: pl.DataFrame, columns: list[str]) -> dict[str, float]:
    """Return the share of cells of each column that are finite (neither null, NaN, nor infinite).

    Args:
        frame: The rows.
        columns: The columns.

    Returns:
        The share per column; 0.0 for an empty frame.
    """
    if frame.is_empty():
        return dict.fromkeys(columns, 0.0)
    shares = frame.select(
        pl.col(column).cast(pl.Float64).is_finite().fill_null(value=False).mean().alias(column)
        for column in columns
    ).row(0, named=True)
    return {column: float(share) for column, share in shares.items()}


def read_ens_rows(*, root: Path, first: datetime, end: datetime) -> pl.DataFrame:
    """Read the ENS rows of the first target day of each run on the overlap.

    Args:
        root: The experiment folder whose `tables/rows_09utc` holds the ENS rows.
        first: The first target hour kept.
        end: Target hours at or after this instant are dropped.

    Returns:
        `series_id`, `time`, and the 11 ENS means of `ENS_COLUMN_MAP`.
    """
    paths = sorted((tables_dir(root=root) / "rows_09utc").glob("*.parquet"))
    return (
        pl.scan_parquet(paths)
        .filter(
            (pl.col("ens_lead_hours") <= MAX_LEAD_HOURS)
            & (pl.col("time") >= first)
            & (pl.col("time") < end)
        )
        .select("series_id", "time", *ENS_COLUMN_MAP)
        .unique(["series_id", "time"], keep="first", maintain_order=True)
        .collect()
    )


def run_overlap(*, settings: RunSettings, root: Path) -> dict[str, Any]:
    """Compare ERA5 and CAMS with ENS on the overlap, print the table, and return it.

    Args:
        settings: The run settings.
        root: The experiment folder.

    Returns:
        The statistics of `overlap_statistics`, with the window.
    """
    first = datetime.combine(OVERLAP_START, datetime.min.time())
    first_fold = month_start(month=settings.country.dev_months[0])
    end = datetime.combine(first_fold, datetime.min.time())
    ens = read_ens_rows(root=root, first=first, end=end)
    table = read_hourly_weather(settings=settings, end=end, sealed=False)
    columns = list(ENS_COLUMN_MAP)
    joined = ens.join(
        table.rename({column: f"{column}_table" for column in columns}),
        on=["series_id", "time"],
        how="inner",
    )
    result = overlap_statistics(joined=joined, columns=columns)
    for column, entry in result.items():
        print(
            f"{column}: {entry['rows']} rows, mean error {entry['mean_error']:+.3f}, "
            f"mean absolute error {entry['mean_abs_error']:.3f}, correlation "
            f"{entry['correlation']:.3f}, shift {entry['shift_in_ens_std']:+.3f} ENS std",
            flush=True,
        )
    ratio = result[GHI_COLUMN]["cams_to_ens_ratio_daylight"]
    print(f"CAMS to ENS irradiance ratio over daylight hours: {ratio}", flush=True)
    return {"window": [str(first), str(end)], "ens_rows": ens.height, "columns": result}


def run_finite(*, settings: RunSettings, root: Path) -> dict[str, Any]:
    """Print and return each fold's share of finite cells per input column.

    Args:
        settings: The run settings.
        root: The experiment folder.

    Returns:
        For each development month, the share per column of the `K1-P` step-0 rows and of the ENS
        rows before the fold (the table's own columns, before the calendar and the lags are joined).
    """
    arm = next(candidate for candidate in D1_ARMS if candidate.name == K1P_ARM)
    result: dict[str, Any] = {}
    for month in settings.country.dev_months:
        step0 = build_step0(settings=settings, arm=arm, month=month, root=root, sealed=False)
        frame = step0.frames["era5"]
        columns = list(step0_layout(settings=settings, arm=arm, step=arm.steps[0]).features)
        step0_shares = finite_share(frame=frame, columns=columns)
        ens = read_rows(
            settings=settings, root=root, origin=settings.origin(name=arm.origin), sealed=False
        ).filter(pl.col("local_date") < month_start(month=month))
        ens_columns = [column for column in columns if column in ens.columns]
        ens_shares = finite_share(frame=ens, columns=ens_columns)
        result[month] = {
            "step0_rows": frame.height,
            "step0_finite_share": step0_shares,
            "ens_rows": ens.height,
            "ens_finite_share": ens_shares,
        }
        for name, shares in (("step-0", step0_shares), ("ENS", ens_shares)):
            worst = min(shares.items(), key=lambda item: item[1])
            print(f"{month}: lowest {name} finite share {worst[1]:.4f} in {worst[0]}", flush=True)
    return result


def main() -> None:
    """Run one check mode and write its report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", choices=sorted(D1_SETTINGS_BY_NAME), default="gb")
    parser.add_argument("--mode", choices=MODES, required=True)
    args = parser.parse_args()
    settings = D1_SETTINGS_BY_NAME[args.country]
    problem = weather_tables_problem()
    if problem is not None:
        print(problem, file=sys.stderr)
        sys.exit(EXIT_WEATHER_TABLES_ABSENT)
    root = experiment_dir(settings=settings)
    runner = {"overlap": run_overlap, "finite": run_finite}[args.mode]
    result = runner(settings=settings, root=root)
    out = root / "checks"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).isoformat()
    (out / f"d1_{args.mode}.json").write_text(
        json.dumps({"written_at": stamp, **result}, indent=1, default=str)
    )


if __name__ == "__main__":
    main()
