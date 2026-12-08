"""Experiment 760: the climatology and the manual heuristic for every fold (CPU).

Both baselines forecast the same rows as arm R's network: the keys of arm R's seed-0 13-level
forecast of the fold. They see arm R's cleaned power (this experiment's grid and flags, series 28
with its corrected sign). The functions are experiment 740's, unchanged:

- **Climatology.** The production `ClimatologyForecaster`, trained per fold on the cleaned power
  with a valid time in (month start minus 730 days, month start minus 3.5 hours].
- **Manual heuristic.** The production `ManualHeuristicForecaster`'s 13 lags, each one member, a
  member dropped when its analogue half-hour is later than the origin minus 3.5 hours.

The quantiles are written to `baselines/{rows}/{name}/{month}.parquet`. For the folds that
experiment 740 also stored (2025-11 to 2026-10), the climatology is compared with experiment 740's
file on the shared keys (`checks/climatology_against_740.json`, report only; both train on the
same 730 days, so the difference should be below 1e-6).

Usage: python e00760_baselines.py [--months ...] [--rows {test|validation}] [--smoke]
"""

import argparse
import json
import os
from pathlib import Path
from typing import Final

import e00740_baselines as b740  # ty: ignore[unresolved-import]
import e00740_common as k740  # ty: ignore[unresolved-import]
import e00760_common as mine
import e00760_score as score
import polars as pl

KEYS: Final[list[str]] = b740.KEYS
CLIMATOLOGY_COMPARE_TOLERANCE: Final[float] = 1e-6


def keys_of(*, month: str, rows: str) -> pl.DataFrame:
    """Return the forecast keys of arm R's seed-0 13-level forecast of the fold."""
    suffix = "_val" if rows == "validation" else ""
    path = score.seed_dir(arm="R", suffix=suffix) / f"{month}_s0.parquet"
    return pl.read_parquet(path, columns=KEYS).with_columns(pl.col("time_series_id").cast(pl.Int32))


def compare_with_740(*, month: str, table: pl.DataFrame) -> dict[str, float | int] | None:
    """Return the largest difference from experiment 740's stored climatology, or None if absent."""
    path = k740.DATA_DIR / "arm_R" / "baselines" / "test" / "climatology" / f"{month}.parquet"
    if not path.exists():
        return None
    stored = pl.read_parquet(path).with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = table.join(stored, on=KEYS, how="inner", suffix="_740")
    if joined.height == 0:
        return {"rows": 0, "largest_difference": float("nan")}
    largest = max(
        float((joined[c] - joined[f"{c}_740"]).abs().max()) for c in k740.DELIVERY_COLUMNS
    )
    return {"rows": joined.height, "largest_difference": largest}


def run(*, months: list[str], rows: str) -> None:
    """Build both baselines for every requested fold."""
    os.environ["E00669_HIDE"] = "0"
    truth = score.truth_frame()
    out_root = score.baseline_dir(rows=rows)
    report: dict[str, object] = {}
    for month in months:
        keys = keys_of(month=month, rows=rows)
        for name, build in (
            ("climatology", b740.climatology),
            ("manual_heuristic", b740.manual_heuristic),
        ):
            members = build(truth=truth, keys=keys, month=month)
            table = b740.quantiles_of(members=members, keys=keys)
            empty = table["members"].is_null().sum()
            if empty and rows == "test":
                msg = f"{name} {month}: {empty:,} test rows have no members"
                raise k740.IsolationError(msg)
            score.write_atomic(frame=table, target=out_root / name / f"{month}.parquet")
            print(f"{name} {month}: {table.height:,} rows, {empty:,} without members", flush=True)
            if name == "climatology" and rows == "test" and month in mine.GATE_FOLDS:
                report[month] = compare_with_740(month=month, table=table)
    if report:
        target = Path(mine.experiment_root()) / "checks" / "climatology_against_740.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=1, default=str))


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    months = args.months or ([mine.SMOKE_MONTH] if args.smoke else list(mine.FOLDS))
    if args.smoke and mine.under_data_dir(path=mine.experiment_root()):
        msg = "a smoke run writes under the repository's .claude/scratch; set E760_ROOT there"
        raise SystemExit(msg)
    mine.require_marker(
        marker="code_review" if args.smoke else "fixed_code_review",
        script="e760/e00760_baselines.py",
    )
    raise SystemExit(
        mine.run_guarded(
            phase=f"baselines {args.rows}", arm="-", main=lambda: run(months=months, rows=args.rows)
        )
    )


if __name__ == "__main__":
    main()
