"""Experiment 766: the share of unchanged consecutive half-hours in each ENS summary column (CPU).

Stage 3 reads ENS summary columns (means and standard deviations of shortwave, longwave, 2 m
temperature, dew point, surface pressure, precipitation, and 10 m wind speed). A column that holds
the same value in two consecutive half-hours of one run was probably interpolated or held rather
than forecast, which matters for how believable a weekly refit's forecast looks. The script reads
the summary files of the days of one month and writes, for each column, the share of consecutive
half-hour pairs of one grid node and one run whose values are equal.

Usage: python e00766_unchanged.py NAME MONTH
    NAME   `gsp` or `primary`: which network's summary folder (`ENS_SUMMARY_FOLDERS`) to read; the
           output is `checks/unchanged_<NAME>_<MONTH>.json`
    MONTH  the month whose runs are read (`YYYY-MM`)

Exit codes: see `e00766_common`.
"""

import sys
from datetime import timedelta
from pathlib import Path
from typing import Final

import e00766_common as mine
import polars as pl

KEYS: Final[tuple[str, ...]] = ("time_series_id", "power_fcst_init_time", "valid_time")
STEP: Final[timedelta] = timedelta(minutes=30)


def unchanged_shares(*, frame: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Return, per value column, the pairs of consecutive half-hours and the share that are equal.

    A pair is two rows of one time series and one run whose valid times are 30 minutes apart.
    Pairs with a null in either row are not counted.
    """
    columns = [c for c in frame.columns if c not in KEYS]
    ordered = frame.sort(*KEYS)
    step = ordered.with_columns(
        adjacent=(
            pl.col("valid_time").diff().over("time_series_id", "power_fcst_init_time") == STEP
        )
    )
    out: dict[str, dict[str, float]] = {}
    for column in columns:
        pairs = step.with_columns(
            before=pl.col(column).shift(1).over("time_series_id", "power_fcst_init_time")
        ).filter(pl.col("adjacent"), pl.col(column).is_not_null(), pl.col("before").is_not_null())
        same = int((pairs[column] == pairs["before"]).sum())
        out[column] = {
            "pairs": float(pairs.height),
            "unchanged": float(same),
            "share": same / pairs.height if pairs.height else float("nan"),
        }
    return out


def read_month(*, folder: Path, month: str) -> pl.DataFrame:
    """Return the summary files of every day of `month` stacked."""
    start, stop = mine.month_start(month=month), mine.month_stop(month=month)
    files = []
    day = start
    while day < stop:
        path = folder / f"init={day:%Y-%m-%d}.parquet"
        if not path.exists():
            msg = f"{path} is missing"
            raise mine.ControlMissingError(msg)
        files.append(path)
        day += timedelta(days=1)
    return pl.concat([pl.read_parquet(f) for f in files])


def run(*, name: str, folder: Path, month: str) -> None:
    """Measure one month of one folder and write the record."""
    shares = unchanged_shares(frame=read_month(folder=folder, month=month))
    mine.atomic_json(
        obj={"name": name, "folder": str(folder), "month": month, "columns": shares},
        path=mine.experiment_root() / "checks" / f"unchanged_{name}_{month}.json",
    )
    for column, row in shares.items():
        print(
            f"{name} {month} {column}: {row['share']:.4f} of {row['pairs']:.0f} pairs", flush=True
        )


def main() -> None:
    """Check the review marker and run under the failure guard."""
    if len(sys.argv) != 3 or sys.argv[1] not in mine.ENS_SUMMARY_FOLDERS:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    name, month = sys.argv[1], sys.argv[2]
    folder = mine.ENS_SUMMARY_FOLDERS[name]
    mine.require_marker(marker="code_review", script="e766/e00766_unchanged.py")
    raise SystemExit(
        mine.run_guarded(
            phase=f"unchanged {name} {month}",
            arm="-",
            main=lambda: run(name=name, folder=folder, month=month),
        )
    )


if __name__ == "__main__":
    main()
