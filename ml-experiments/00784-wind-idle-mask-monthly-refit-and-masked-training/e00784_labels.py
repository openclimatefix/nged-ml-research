"""Draw the farm-days for the optional hand-labelling task of experiment 784 (A4).

The task asks a person to mark, on each plot, the hours of the day in which a wind farm is idle
(its turbines are not generating). The labels would score the idle rules on real half-hours. The
task is optional: Part A scores the rules on experiment 444's pseudo-labels without it.

**The plots show no flags, so the labels are not anchored to the rules under test.** Each farm-day
is a pair of panels, power as a share of capacity above ERA5 100 m wind speed, against the hour of
day. No calendar date, farm name, or farm identifier is drawn. The plot files carry a shuffled
number, and the farms appear as `Farm 1` to `Farm 3` under a shuffle that comes from the
environment variable named by `--seed-env` and is never written to the repository or to the
manifest of a published page.

The sample has `--per-stratum` farm-days per farm in each of four strata, defined from experiment
444's out-of-fold flags: a day counts as flagged by a rule if the rule flags at least a quarter of
its half-hours. The strata are flagged by R0 only, by the texture rule D4 only, by both, and by
neither. The manifest records each farm-day's stratum, so that recall and false-drop estimates can
reweight the strata by their sampling fractions. About one farm-day takes a minute to label, so
the default of 25 per stratum and farm (300 farm-days) takes about 5 hours.

    LABEL_SEED=<any integer you keep private> \
        uv run --no-sync python ml-experiments/00784-*/e00784_labels.py --seed-env LABEL_SEED
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Final

import altair as alt
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_DIR: Final = (
    ML_EXPERIMENTS_DATA_DIR / "00784-wind-idle-mask-monthly-refit-and-masked-training"
)
JOINED_210: Final = ML_EXPERIMENTS_DATA_DIR / "00210-wind-idle-noise-mva-artefact/joined.parquet"
FLAGS_444: Final = (
    ML_EXPERIMENTS_DATA_DIR
    / "00444-wind-idle-detectors-label-free-bake-off/oof_flags_private.parquet"
)
FIRST_DAY_AFTER_CLEANING: Final = "2019-12-17"
"""The production cleaning rule flags earlier half-hours, so the stored power omits them."""
MIN_HALF_HOURS_PER_DAY: Final[int] = 40
FLAGGED_SHARE: Final[float] = 0.25
STRATA: Final[tuple[str, ...]] = ("R0 only", "D4 only", "both", "neither")
WIDTH_PX: Final[int] = 700


def farm_days() -> pl.DataFrame:
    """Return each farm-day's flag shares and stratum.

    Returns:
        One row per farm and UTC day with at least 40 half-hours, with `stratum`.
    """
    joined = pl.read_parquet(JOINED_210).select(
        "site", "valid_time", "power", "wind_speed", "capacity_mw"
    )
    flags = pl.read_parquet(FLAGS_444).select("site", "valid_time", "R0", "D4")
    days = (
        joined.join(flags, on=["site", "valid_time"])
        .filter(
            pl.col("valid_time")
            >= pl.lit(FIRST_DAY_AFTER_CLEANING).str.to_datetime(time_zone="UTC")
        )
        .with_columns(day=pl.col("valid_time").dt.date())
        .group_by("site", "day")
        .agg(pl.len().alias("n"), pl.col("R0").mean().alias("r0"), pl.col("D4").mean().alias("d4"))
        .filter(pl.col("n") >= MIN_HALF_HOURS_PER_DAY)
    )
    r0, d4 = pl.col("r0") >= FLAGGED_SHARE, pl.col("d4") >= FLAGGED_SHARE
    return days.with_columns(
        stratum=pl.when(r0 & d4)
        .then(pl.lit("both"))
        .when(r0)
        .then(pl.lit("R0 only"))
        .when(d4)
        .then(pl.lit("D4 only"))
        .otherwise(pl.lit("neither"))
    )


def draw(*, rows: pl.DataFrame, title: str) -> alt.VConcatChart:
    """Draw one farm-day: power as a share of capacity above ERA5 wind, against the hour of day.

    Args:
        rows: The day's half-hours, with `hour`, `power_share`, and `wind_speed`.
        title: The plot's title, which holds no date and no farm name.

    Returns:
        The chart.
    """
    base = alt.Chart(rows).encode(
        x=alt.X(
            "hour:Q",
            title="Hour of day (UTC)",
            scale=alt.Scale(domain=[0, 24]),
            axis=alt.Axis(values=[0, 6, 12, 18, 24]),
        )
    )
    power = (
        base.mark_line(point=True, aria=False)  # ty: ignore[missing-attribute]
        .encode(y=alt.Y("power_share:Q", title="Power (% of capacity)"))
        .properties(width=WIDTH_PX, height=160, title=title)
    )
    wind = (
        base.mark_line(aria=False, color="#306BFF")  # ty: ignore[missing-attribute]
        .encode(y=alt.Y("wind_speed:Q", title="ERA5 100 m wind (m/s)"))
        .properties(width=WIDTH_PX, height=100)
    )
    return alt.vconcat(power, wind)


def main() -> int:
    """Sample the farm-days, draw the plots, and write the manifest and the label template.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-env", required=True, help="environment variable holding the seed")
    parser.add_argument("--per-stratum", type=int, default=25)
    parser.add_argument("--out", default=str(EXPERIMENT_DIR / "labels"))
    args = parser.parse_args()
    rng = np.random.default_rng(int(os.environ[args.seed_env]))
    out_dir = Path(args.out)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    days = farm_days()
    sites = sorted(days["site"].unique().to_list())
    farm_number = dict(zip(sites, rng.permutation(len(sites)) + 1, strict=True))
    picks = []
    for site in sites:
        for stratum in STRATA:
            pool = days.filter((pl.col("site") == site) & (pl.col("stratum") == stratum))
            take = min(args.per_stratum, pool.height)
            picks.append(
                pool.sample(n=take, seed=int(rng.integers(1 << 31))).with_columns(
                    sampling_fraction=pl.lit(take / pool.height)
                )
            )
    sample = pl.concat(picks).sample(fraction=1.0, shuffle=True, seed=int(rng.integers(1 << 31)))
    sample = sample.with_row_index("farm_day_id", offset=1)
    joined = pl.read_parquet(JOINED_210).select(
        "site", "valid_time", "power", "wind_speed", "capacity_mw"
    )
    for row in sample.iter_rows(named=True):
        part = joined.filter(
            (pl.col("site") == row["site"]) & (pl.col("valid_time").dt.date() == row["day"])
        ).select(
            hour=pl.col("valid_time").dt.hour() + pl.col("valid_time").dt.minute() / 60,
            power_share=100 * pl.col("power") / pl.col("capacity_mw"),
            wind_speed=pl.col("wind_speed"),
        )
        title = f"Farm-day {row['farm_day_id']}: Farm {farm_number[row['site']]}"
        draw(rows=part, title=title).save(
            out_dir / "plots" / f"farm_day_{row['farm_day_id']:03d}.svg"
        )
    sample.write_parquet(out_dir / "manifest_private.parquet")
    pl.DataFrame(
        {
            "farm_day_id": sample["farm_day_id"],
            "idle_from_hour": None,
            "idle_to_hour": None,
            "note": None,
        }
    ).write_csv(out_dir / "label_template.csv")
    print(f"wrote {sample.height} farm-days to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
