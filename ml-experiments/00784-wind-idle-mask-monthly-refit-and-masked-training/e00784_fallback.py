"""Measure how well the ensemble wind stands in for ERA5 in the last 5 days before a refit (A3).

ERA5 arrives about 5 days late, so the idle rule has no ERA5 wind for the final 5 days before a
refit. The fallback is the 100 m wind speed, averaged over the 51 ensemble members, of the latest
00 UTC run published at each half-hour (stamp 09:00 UTC, so a true lead of 9 to 33 hours). This
script compares the wind-speed flag that the fallback gives with the flag that ERA5 gives, on every
half-hour from 2026-06-17 to 2026-11-01 for which experiment 666 stored member rows. The flag is
the rule's low-wind test, wind below the farm's fitted threshold, with the thresholds that
`e00784_masks.py` fitted as of 2026-12-01. The outage rule needs runs of 12 hours and is not
compared here.

    uv run --no-sync python ml-experiments/00784-*/e00784_fallback.py
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00784-wind-idle-mask-monthly-refit-and-masked-training"
)
MEMBERS_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00666-one-year-backtest-of-simple-wind-and-solar-networks/wind_members"
)
FIT_PATH: Final[Path] = EXPERIMENT_DIR / "masks/as_of=2026-12-01/fit.json"
HANDOVER: Final[Path] = (
    EXPERIMENT_DIR / "handover/era5_wind_at_nged_wind_farms_anonymised_extended.parquet"
)
STAMP_HOURS_AFTER_INIT: Final[int] = 9
"""A run stamped 09:00 UTC is the 00 UTC run, published 9 hours after its initialisation."""
FIRST_DAY: Final[datetime] = datetime(2026, 6, 17, tzinfo=UTC)
LAST_DAY: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
LEAD_BANDS: Final[tuple[tuple[int, int], ...]] = ((9, 15), (15, 21), (21, 27), (27, 33))
SITE_OF_ID: Final[dict[int, str]] = {6: "W1", 4: "W2", 5: "W3"}


def fallback_wind() -> pl.DataFrame:
    """Return the member-mean 100 m speed at each half-hour from the latest published run.

    Returns:
        A frame with `site`, `valid_time`, `fallback_wind`, and `lead_hours` (true lead).
    """
    parts = []
    for path in sorted(MEMBERS_DIR.glob("init=*.parquet")):
        frame = (
            pl.scan_parquet(path)
            .with_columns(
                since_stamp=(
                    pl.col("valid_time") - pl.col("power_fcst_init_time")
                ).dt.total_minutes()
                / 60.0
            )
            .filter((pl.col("since_stamp") >= 0) & (pl.col("since_stamp") < 24))
            .group_by("time_series_id", "valid_time", "since_stamp")
            .agg(fallback_wind=pl.col("wind_speed_100m").mean())
            .collect()
        )
        parts.append(frame)
    out = pl.concat(parts)
    return out.select(
        site=pl.col("time_series_id").replace_strict(SITE_OF_ID, return_dtype=pl.String),
        valid_time=pl.col("valid_time"),
        fallback_wind=pl.col("fallback_wind").cast(pl.Float64),
        lead_hours=pl.col("since_stamp") + STAMP_HOURS_AFTER_INIT,
    )


def era5_wind() -> pl.DataFrame:
    """Return ERA5 100 m wind at each half-hour's midpoint, interpolated as experiment 210 does.

    A half-hour stored as `valid_time` has its midpoint 15 minutes earlier, so the midpoints lie a
    quarter and three quarters of the way between two hourly values.

    Returns:
        A frame with `site`, `valid_time` (the end of the half-hour), and `era5_wind`.
    """
    hourly = (
        pl.read_parquet(HANDOVER)
        .select("site", "time", "wind_speed_100m")
        .sort("site", "time")
        .with_columns(next_wind=pl.col("wind_speed_100m").shift(-1).over("site"))
        .drop_nulls("next_wind")
    )
    first = hourly.select(
        "site",
        valid_time=pl.col("time") + pl.duration(minutes=30),
        era5_wind=(0.75 * pl.col("wind_speed_100m") + 0.25 * pl.col("next_wind")).cast(pl.Float64),
    )
    second = hourly.select(
        "site",
        valid_time=pl.col("time") + pl.duration(minutes=60),
        era5_wind=(0.25 * pl.col("wind_speed_100m") + 0.75 * pl.col("next_wind")).cast(pl.Float64),
    )
    return pl.concat([first, second])


def mean_of(series: pl.Series) -> float:
    """Return the mean of a numeric or boolean series as a float.

    Args:
        series: The values.

    Returns:
        Their mean.
    """
    return float(series.cast(pl.Float64).to_numpy().mean())


def cohen_kappa(*, a: pl.Series, b: pl.Series) -> float:
    """Return Cohen's kappa of two boolean series.

    Args:
        a: The flags of the first rater.
        b: The flags of the second rater.

    Returns:
        Kappa, or 1.0 if both raters agree perfectly and flag one class only.
    """
    observed = mean_of(a == b)
    pa, pb = mean_of(a), mean_of(b)
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1.0 else (observed - expected) / (1 - expected)


def main() -> int:
    """Write the agreement of the fallback's low-wind flags with ERA5's, per farm and lead band.

    Returns:
        The process exit code.
    """
    fits = {row["site"]: row for row in json.loads(FIT_PATH.read_text())}
    joined = (
        fallback_wind()
        .join(era5_wind(), on=["site", "valid_time"], how="inner")
        .filter((pl.col("valid_time") >= FIRST_DAY) & (pl.col("valid_time") < LAST_DAY))
    )
    rows = []
    for site in sorted(fits):
        threshold = float(fits[site]["threshold_m_s"])
        for low, high in LEAD_BANDS:
            part = joined.filter(
                (pl.col("site") == site)
                & (pl.col("lead_hours") >= low)
                & (pl.col("lead_hours") < high)
            )
            era5_flag = part["era5_wind"] < threshold
            fallback_flag = part["fallback_wind"] < threshold
            rows.append(
                {
                    "site": site,
                    "lead_band_hours": f"{low}-{high}",
                    "n_half_hours": part.height,
                    "era5_flag_rate": mean_of(era5_flag),
                    "fallback_flag_rate": mean_of(fallback_flag),
                    "agreement": mean_of(era5_flag == fallback_flag),
                    "kappa": cohen_kappa(a=era5_flag, b=fallback_flag),
                    "mean_bias_m_s": mean_of(part["fallback_wind"] - part["era5_wind"]),
                    "mean_abs_diff_m_s": mean_of((part["fallback_wind"] - part["era5_wind"]).abs()),
                }
            )
    table = pl.DataFrame(rows)
    out = EXPERIMENT_DIR / "fallback"
    out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out / "agreement_by_lead.parquet")
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=200):
        print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
