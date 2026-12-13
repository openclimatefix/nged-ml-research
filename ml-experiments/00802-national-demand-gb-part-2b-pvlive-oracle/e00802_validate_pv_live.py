"""Validate the PV_Live download of experiment 802 with the `data-validation` checklist.

Run after `e00802_fetch_pv_live.py`; writes `validation.json` beside the parquet. Exit code 1 if a
check fails.

    .venv/bin/python ml-experiments/00802-*/e00802_validate_pv_live.py
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

PV_LIVE_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00802-national-demand-gb-part-2b-pvlive-oracle"
    / "inputs"
    / "pv_live"
)
FIRST: Final[datetime] = datetime(2020, 10, 1, tzinfo=UTC)
AFTER: Final[datetime] = datetime(2026, 6, 1, tzinfo=UTC)
AREAS: Final[int] = 15
MAX_MISSING_SHARE: Final[float] = 0.001
NIGHT_HOURS: Final[tuple[int, ...]] = (0, 1, 2, 22, 23)
"""Hours with no sun all year; hour 3 UTC holds dawn in June, which is a real tiny value."""
SUM_TOLERANCE: Final[float] = 0.05


def main() -> int:
    """Run the checks and return the exit code."""
    frame = pl.read_parquet(PV_LIVE_DIR / "pv_live.parquet")
    result: dict[str, Any] = {"rows": frame.height}
    expected_times = pl.datetime_range(
        FIRST,
        AFTER,
        interval="30m",
        closed="left",
        time_unit=frame.schema["time"].time_unit,  # ty: ignore[unresolved-attribute]
        time_zone="UTC",
        eager=True,
    )
    result["expected_rows"] = expected_times.len() * AREAS
    result["duplicate_keys"] = int(
        frame.group_by("area", "time").len().filter(pl.col("len") > 1).height
    )
    missing = (
        frame["area"]
        .unique()
        .to_frame("area")
        .join(expected_times.to_frame("time"), how="cross")
        .join(frame.select("area", "time"), on=["area", "time"], how="anti")
    )
    result["missing_half_hours_by_area"] = {
        row["area"]: row["len"] for row in missing.group_by("area").len().to_dicts()
    }
    result["missing_by_month_national"] = {
        str(row["month"]): row["len"]
        for row in missing.filter(pl.col("area") == "GB")
        .group_by(pl.col("time").dt.truncate("1mo").alias("month"))
        .len()
        .sort("month")
        .to_dicts()
    }
    result["nulls"] = dict(zip(frame.columns, frame.null_count().row(0), strict=True))
    result["nans"] = int(frame.select(pl.col(pl.Float64).is_nan().sum()).sum_horizontal().item())
    hourly = frame.with_columns(
        hour=pl.col("time").dt.hour(), month=pl.col("time").dt.month()
    ).filter(pl.col("area") == "GB")
    june = (
        hourly.filter(pl.col("month") == 6)
        .group_by("hour")
        .agg(pl.col("generation_mw").mean())
        .sort("hour")
    )
    result["june_mean_by_hour_national"] = dict(
        zip(june["hour"].to_list(), june["generation_mw"].round(0).to_list(), strict=True)
    )
    result["june_peak_hour_utc"] = int(june.sort("generation_mw", descending=True)["hour"][0])
    night = frame.filter(pl.col("time").dt.hour().is_in(NIGHT_HOURS))
    result["night_nonzero_rows"] = int(night.filter(pl.col("generation_mw") != 0).height)
    result["negative_rows"] = int(frame.filter(pl.col("generation_mw") < 0).height)
    result["max_load_factor"] = frame.select(
        (pl.col("generation_mw") / pl.col("capacity_mwp")).max()
    ).item()
    result["capacity_mwp_by_year_national"] = {
        str(row["year"]): [row["lo"], row["hi"]]
        for row in frame.filter(pl.col("area") == "GB")
        .group_by(pl.col("time").dt.year().alias("year"))
        .agg(lo=pl.col("capacity_mwp").min(), hi=pl.col("capacity_mwp").max())
        .sort("year")
        .to_dicts()
    }
    national = frame.filter(pl.col("area") == "GB").select("time", national="generation_mw")
    groups = (
        frame.filter(pl.col("area") != "GB")
        .group_by("time")
        .agg(groups=pl.col("generation_mw").sum(), n=pl.len())
    )
    joined = national.join(groups, on="time").filter(pl.col("national") > 1000)
    ratio = (joined["groups"] / joined["national"]).describe()
    result["sum_of_groups_over_national_describe"] = {
        row["statistic"]: row["value"] for row in ratio.to_dicts()
    }
    median_ratio = float(joined.select((pl.col("groups") / pl.col("national")).median()).item())
    result["sum_of_groups_over_national_median"] = median_ratio
    result["groups_per_time_min"] = int(groups["n"].min())  # ty: ignore[invalid-argument-type]
    stuck = (
        frame.filter(pl.col("area") == "GB")
        .sort("time")
        .with_columns(run=(pl.col("generation_mw") != pl.col("generation_mw").shift(1)).cum_sum())
        .group_by("run")
        .agg(length=pl.len(), value=pl.col("generation_mw").first())
        .filter(pl.col("value") > 0)
        .sort("length", descending=True)
        .head(3)
    )
    result["longest_nonzero_stuck_runs_national"] = stuck.drop("run").to_dicts()
    result["latest_update"] = str(frame["updated_at"].max())
    result["earliest_update"] = str(frame["updated_at"].min())
    worst_missing = max(result["missing_half_hours_by_area"].values(), default=0)
    failures = []
    if result["duplicate_keys"]:
        failures.append("duplicate keys")
    if worst_missing / expected_times.len() > MAX_MISSING_SHARE:
        failures.append("missing half-hours above 0.1%")
    if result["night_nonzero_rows"]:
        failures.append("non-zero night values")
    if result["negative_rows"]:
        failures.append("negative values")
    if result["june_peak_hour_utc"] not in (11, 12):
        failures.append("June peak hour is not 11 or 12 UTC")
    if abs(median_ratio - 1) > SUM_TOLERANCE:
        failures.append("sum of 14 areas differs from national by more than 5% (median)")
    result["failures"] = failures
    (PV_LIVE_DIR / "validation.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(result, indent=1, default=str))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
