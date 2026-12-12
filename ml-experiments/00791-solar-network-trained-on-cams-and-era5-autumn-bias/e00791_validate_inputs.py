"""Check experiment 791's analysis inputs against experiment 745's arm PM inputs, month by month.

The `data-validation` checks that apply to the half-hourly analysis tables: the row count, no
duplicate keys, no nulls or NaNs, no irradiance at night, an hour-of-day profile, and the monthly
mean of each input against the ENS ensemble mean at day-ahead leads (12 to 36 hours), with the
sun's elevation, azimuth, and every row's stamp compared with arm PM's. It prints counts and monthly
means pooled over the six farms, never a per-farm value.

    PYTHONPATH=<folders of experiments 666 and 745> \
        .venv/bin/python ml-experiments/00791-*/e00791_validate_inputs.py
"""

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00745_common as p745
import e00791_common as paths
import polars as pl
from studies.pv_dataset import pv_sites

DAY_AHEAD_HOURS: tuple[int, int] = (12, 36)


def main() -> None:
    """Print the validation facts."""
    sites = pv_sites()["site"].to_list()
    analysis = pl.concat(
        [
            pl.read_parquet(paths.ANALYSIS_DIR / f"{s}.parquet").with_columns(series=pl.lit(s))
            for s in sites
        ]
    )
    print(
        "rows",
        analysis.height,
        "duplicate keys",
        analysis.height - analysis.unique(["series", "time"]).height,
    )
    print(
        "nulls/nans",
        analysis.select(pl.col(paths.COLUMNS).null_count().sum()).row(0),
        analysis.select(pl.sum_horizontal(pl.col(paths.COLUMNS).is_nan().sum())).item(),
    )
    print(
        "share of hours with CAMS reliability under 1:",
        analysis.select((pl.col("reliability") < 1).mean()).item(),
    )
    night = analysis.filter(pl.col("elevation_deg") < -2)
    print(
        "night half-hours with irradiance above 1 W/m2:",
        night.filter(pl.col("ghi_mean") > 1).height,
    )
    pm = pl.concat(
        [
            pl.read_parquet(
                p745.solar_inputs_dir(inputs="PM") / f"{s}.parquet",
                columns=["series", "init_time", "time", "lead_hours", "daylight", *paths.COLUMNS],
            ).filter(pl.col("daylight") & pl.col("lead_hours").is_between(*DAY_AHEAD_HOURS))
            for s in sites
        ]
    )
    joined = pm.join(analysis, on=["series", "time"], suffix="_an", validate="m:1")
    print("PM day-ahead daylight rows", pm.height, "joined", joined.height)
    for c in ("elevation_deg", "azimuth_sin", "azimuth_cos"):
        print(
            "max |PM - analysis|",
            c,
            joined.select((pl.col(c) - pl.col(f"{c}_an")).abs().max()).item(),
        )
    month = pl.col("time").dt.strftime("%Y-%m").alias("month")
    for c in (
        "ghi_mean",
        "temp_mean",
        "wind_mean",
        "relative_humidity",
        "precipitation",
        "pressure_surface",
        "pl_mean",
    ):
        table = (
            joined.group_by(month)
            .agg(
                (pl.col(f"{c}_an") - pl.col(c)).mean().alias("analysis_minus_ens"),
                pl.col(c).mean().alias("ens_mean"),
            )
            .sort("month")
        )
        print(
            c,
            "analysis minus ENS by month:",
            [(m, round(v, 3)) for m, v in table.select("month", "analysis_minus_ens").iter_rows()],
        )
        print(
            c,
            "overall mean ENS",
            round(float(joined[c].to_numpy().mean()), 3),
            "analysis",
            round(float(joined[f"{c}_an"].to_numpy().mean()), 3),
        )
    hours = (
        joined.filter(pl.col("elevation_deg") > 5)
        .group_by(pl.col("time").dt.hour().alias("hour"))
        .agg(pl.col("ghi_mean_an").mean().alias("analysis"), pl.col("ghi_mean").mean().alias("ens"))
        .sort("hour")
    )
    print(
        "hour-of-day mean irradiance (analysis, ENS):",
        [(h, round(a), round(e)) for h, a, e in hours.iter_rows()],
    )


if __name__ == "__main__":
    paths.guarded_main(main)
