"""Build experiment 210's idle mask as of any refit date (rule R0 of experiment 784).

Experiment 210 fitted its wind-speed threshold and found its outage runs once, on all the years of
the three wind farms. This module runs the same rule on the half-hours before a refit only, so that
the monthly refit can rebuild the mask from data that exist on the day of the refit. It imports the
rule from experiment 210's `e00210_analysis.py`, so run it with that folder on `PYTHONPATH`:

    PYTHONPATH=ml-experiments/00210-wind-idle-noise-mva-artefact \
        uv run --no-sync python ml-experiments/00784-*/e00784_masks.py --as-of 2026-12-01

    PYTHONPATH=ml-experiments/00210-wind-idle-noise-mva-artefact \
        uv run --no-sync python ml-experiments/00784-*/e00784_masks.py --reproduce-210

**The mask of one refit holds the half-hours before the refit that ERA5 covers.** ERA5 arrives
about 5 days late, so the last 5 days before a refit have no ERA5 wind and no flag from this
module; experiment 784's Part A measures a fallback for them separately.

`--reproduce-210` is the gate: the mask built from the stored handover file and the stored power,
cut at the last half-hour of experiment 210's mask, must equal `mask.parquet` of experiment 210.
"""

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00210_analysis as rule  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import wind_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

EXPERIMENT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00784-wind-idle-mask-monthly-refit-and-masked-training"
)
STORED_HANDOVER: Final[Path] = (
    REPO_DATA_DIR / "handover/era5_wind_at_nged_wind_farms_anonymised.parquet"
)
EXTENDED_HANDOVER: Final[Path] = (
    EXPERIMENT_DIR / "handover/era5_wind_at_nged_wind_farms_anonymised_extended.parquet"
)
MASK_210: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00210-wind-idle-noise-mva-artefact" / "mask.parquet"
)
MASK_COLUMNS: Final[tuple[str, ...]] = ("time_series_id", "valid_time", "drop_reason")
ERA5_LAG: Final[timedelta] = timedelta(days=5)
"""ERA5 wind reaches the workstation about 5 days after the hour it describes."""
HALF_HOUR_MINUTES: Final[int] = 30


def joined_power_and_wind(*, handover_path: Path, end: datetime | None) -> pl.DataFrame:
    """Join each farm's half-hourly power to ERA5 100 m wind interpolated to the half-hour midpoint.

    This is the table of experiment 210's `e00210_data.py`, with the handover file as an argument.
    A half-hour whose midpoint lies after the last ERA5 hour has no wind and is left out.

    Args:
        handover_path: The anonymised ERA5 handover file.
        end: The last `valid_time` to keep, or None for all stored power.

    Returns:
        A frame with `site`, `time_series_id`, `valid_time`, `power`, `wind_speed`, and
        `capacity_mw`, sorted by farm and time.
    """
    sites = wind_sites()
    power = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
        .select("time_series_id", "time", "power")
        .collect()
        .rename({"time": "valid_time"})
        .join(sites.select("time_series_id", "site", "effective_capacity_mw"), on="time_series_id")
    )
    if end is not None:
        power = power.filter(pl.col("valid_time") <= end)
    era5 = (
        pl.read_parquet(handover_path)
        .select("site", "time", "wind_speed_100m")
        .sort("site", "time")
    )
    parts = []
    for site in sorted(sites["site"].to_list()):
        hourly = era5.filter(pl.col("site") == site)
        sub = power.filter(pl.col("site") == site).with_columns(
            mid=pl.col("valid_time") - pl.duration(minutes=15)
        )
        before = sub.sort("mid").join_asof(
            hourly.rename({"time": "t0", "wind_speed_100m": "w0"}).sort("t0"),
            left_on="mid",
            right_on="t0",
            by="site",
            strategy="backward",
        )
        after = before.join_asof(
            hourly.rename({"time": "t1", "wind_speed_100m": "w1"}).sort("t1"),
            left_on="mid",
            right_on="t1",
            by="site",
            strategy="forward",
        )
        frac = (pl.col("mid") - pl.col("t0")).dt.total_seconds() / (
            pl.col("t1") - pl.col("t0")
        ).dt.total_seconds().replace(0, 1)
        parts.append(
            after.with_columns(
                wind_speed=pl.when(pl.col("t0") == pl.col("t1"))
                .then(pl.col("w0"))
                .otherwise(pl.col("w0") + frac * (pl.col("w1") - pl.col("w0")))
            )
        )
    return (
        pl.concat(parts)
        .drop_nulls("wind_speed")
        .select(
            "site",
            "time_series_id",
            "valid_time",
            "power",
            "wind_speed",
            pl.col("effective_capacity_mw").alias("capacity_mw"),
        )
        .sort("site", "valid_time")
    )


def build_mask(
    *, joined: pl.DataFrame, as_of: datetime | None, era5_lag: timedelta = ERA5_LAG
) -> tuple[pl.DataFrame, list[dict[str, object]]]:
    """Fit experiment 210's rule on the half-hours before `as_of` and flag those half-hours.

    The rule is the one of `e00210_analysis.main`: the idle floor of power at ERA5 wind below 2 m/s,
    the cut-in speed, outage runs of at least 12 hours in the idle band at wind above 1.5 times
    the cut-in speed, and the largest wind-speed threshold whose false-drop rate on the fitting
    rows is at most 5%. Every quantity is fitted on the rows before `as_of` only.

    Args:
        joined: The table of `joined_power_and_wind`.
        as_of: The refit time; only half-hours with a `valid_time` before `as_of - era5_lag` are
            used and flagged, because ERA5 wind for the last `era5_lag` before the refit does not
            exist yet. None uses every half-hour in `joined`.
        era5_lag: The delay before ERA5 wind is published.

    Returns:
        The mask (`time_series_id`, `valid_time`, `drop_reason`) and one dict of fitted values per
        farm.
    """
    masks = []
    fits: list[dict[str, object]] = []
    for site in rule.SITES:
        frame = joined.filter(pl.col("site") == site).sort("valid_time")
        if as_of is not None:
            frame = frame.filter(pl.col("valid_time") < as_of - era5_lag)
        capacity = float(frame["capacity_mw"][0])
        floor = rule.idle_floor(frame=frame)
        bins = rule.bin_table(frame=frame)
        cut_in, cut_in_estimate = rule.estimate_cut_in(bins=bins, idle_p95=floor["p95"])
        high_wind = 1.5 * cut_in
        runs = rule.outage_runs(frame=frame, wind_min=high_wind, idle_p95=floor["p95"])
        times = frame["valid_time"].to_numpy()
        outage = np.zeros(frame.height, dtype=bool)
        for start, end in zip(runs["start"].to_numpy(), runs["end"].to_numpy(), strict=True):
            outage |= (times >= start) & (times <= end)
        fit = rule.detector_rates(train=frame, test=frame, capacity=capacity)
        low_wind = (frame["wind_speed"].to_numpy() < fit["threshold"]) & ~outage
        dropped = low_wind | outage
        reason = np.where(outage, "outage_suspected", "low_wind_idle")
        masks.append(
            frame.filter(pl.Series(dropped))
            .select("time_series_id", "valid_time")
            .with_columns(drop_reason=pl.Series(reason[dropped], dtype=pl.String))
        )
        fits.append(
            {
                "site": site,
                "n_rows": frame.height,
                "threshold_m_s": fit["threshold"],
                "idle_band_p95": fit["idle_hi"],
                "cut_in_used_m_s": cut_in,
                "cut_in_empirical_m_s": cut_in_estimate,
                "n_outage_runs": runs.height,
                "n_low_wind_idle": int(low_wind.sum()),
                "n_outage_suspected": int(outage.sum()),
                "last_valid_time": str(frame["valid_time"].max()),
            }
        )
    return pl.concat(masks).sort("time_series_id", "valid_time"), fits


def reproduce_210() -> int:
    """Check that the rule, run on experiment 210's own joined table, gives experiment 210's mask.

    The gate uses experiment 210's stored `joined.parquet` because the stored power has changed
    since: a production cleaning rule now flags the 4,320 half-hours of each farm from 2019-09-17
    to 2019-12-16 that experiment 210 used, so the current power table omits them. The report also
    gives the mask that the current power gives, and how much it differs, so the cause is on
    record.

    Returns:
        The process exit code: 0 if the masks are equal, 1 otherwise.
    """
    stored = pl.read_parquet(MASK_210).select(MASK_COLUMNS).sort("time_series_id", "valid_time")
    joined_210 = pl.read_parquet(MASK_210.parent / "joined.parquet")
    built, fits = build_mask(joined=joined_210, as_of=None)
    built = built.with_columns(pl.col("time_series_id").cast(stored["time_series_id"].dtype))
    only_stored = stored.join(built, on=list(MASK_COLUMNS), how="anti").height
    only_built = built.join(stored, on=list(MASK_COLUMNS), how="anti").height
    current = joined_power_and_wind(handover_path=STORED_HANDOVER, end=None)
    current_mask, _ = build_mask(joined=current, as_of=None)
    current_mask = current_mask.with_columns(
        pl.col("time_series_id").cast(stored["time_series_id"].dtype)
    )
    report = {
        "rows_stored": stored.height,
        "rows_built_from_210_joined": built.height,
        "only_in_stored": only_stored,
        "only_in_built": only_built,
        "rows_joined_210": joined_210.height,
        "rows_joined_current_power": current.height,
        "rows_mask_from_current_power": current_mask.height,
        "only_in_stored_vs_current": stored.join(
            current_mask, on=list(MASK_COLUMNS), how="anti"
        ).height,
        "only_in_current_vs_stored": current_mask.join(
            stored, on=list(MASK_COLUMNS), how="anti"
        ).height,
        "fits": fits,
    }
    out = EXPERIMENT_DIR / "masks"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reproduce_210.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "fits"}, indent=2))
    return 0 if only_stored == 0 and only_built == 0 else 1


def main() -> int:
    """Build the mask as of one refit date, or run the reproduction gate.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", type=lambda s: datetime.fromisoformat(s).replace(tzinfo=UTC))
    parser.add_argument("--reproduce-210", action="store_true")
    args = parser.parse_args()
    if args.reproduce_210:
        return reproduce_210()
    if args.as_of is None:
        parser.error("give --as-of or --reproduce-210")
    joined = joined_power_and_wind(handover_path=EXTENDED_HANDOVER, end=None)
    mask, fits = build_mask(joined=joined, as_of=args.as_of)
    out = EXPERIMENT_DIR / "masks" / f"as_of={args.as_of:%Y-%m-%d}"
    out.mkdir(parents=True, exist_ok=True)
    mask.write_parquet(out / "mask.parquet")
    (out / "fit.json").write_text(json.dumps(fits, indent=2, default=str))
    print(json.dumps(fits, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
