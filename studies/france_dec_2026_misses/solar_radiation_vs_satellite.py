"""Compare each weather model's forecast radiation with the SARAH-3 satellite radiation (item 31).

For every weather model and lead, the script takes the forecast minus the satellite radiation at the
12 region points, averaged over the regions and over the midday hours (starting 10 to 14 UTC), per
day. Each day's excess is turned into a z-score against the same model's days in December, January,
and February, leaving out 6 to 8 December 2026. The output is
`table_solar_radiation_vs_satellite.csv` and a Markdown table in
`report_solar_radiation_vs_satellite.md`, both in `--output-dir`.

Run with the study's folder on `PYTHONPATH`: `PYTHONPATH=studies/france_dec_2026_misses uv run
--no-sync python studies/france_dec_2026_misses/solar_radiation_vs_satellite.py`.
"""

import argparse
from datetime import date
from pathlib import Path

import polars as pl
from build_demand_inputs import forecast_long, region_analysis_and_satellite
from france_demand_shared import (
    DEMAND_MODELS,
    LEADS,
    MIDDAY_HOURS,
    STUDY_DIR,
    markdown_table,
)

EPISODE_DAYS: tuple[date, ...] = (date(2026, 12, 6), date(2026, 12, 7), date(2026, 12, 8))
"""The days whose midday radiation excess is scored."""
WINTER_MONTHS: tuple[int, ...] = (12, 1, 2)
MIN_REFERENCE_DAYS: int = 10
"""A model with fewer reference days gets no z-score."""


def daily_excess(*, model: str, lead: str, satellite: pl.DataFrame) -> pl.DataFrame | None:
    """Return one model's midday radiation excess over the satellite, per UTC day.

    Args:
        model: An Open-Meteo model name.
        lead: `d1` or `d2`.
        satellite: Columns `region`, `time`, and `radiation` from SARAH-3.

    Returns:
        Columns `day` and `excess_wm2`, one row per day with all five midday hours in every region,
        or None if the model has no radiation at this lead.
    """
    forecast = forecast_long(model=model, lead=lead)
    if forecast is None or forecast["radiation"].null_count() == forecast.height:
        return None
    joined = (
        forecast.select("region", "time", pl.col("radiation").alias("forecast"))
        .join(
            satellite.select("region", "time", pl.col("radiation").alias("satellite")),
            on=["region", "time"],
        )
        .drop_nulls(["forecast", "satellite"])
        .with_columns(start=pl.col("time") - pl.duration(hours=1))
        .filter(pl.col("start").dt.hour().is_between(*MIDDAY_HOURS))
        .with_columns(
            day=pl.col("start").dt.date(), excess=pl.col("forecast") - pl.col("satellite")
        )
    )
    n_regions = joined["region"].n_unique()
    return (
        joined.group_by("day")
        .agg(pl.col("excess").mean().alias("excess_wm2"), pl.len().alias("n"))
        .filter(pl.col("n") == n_regions * (MIDDAY_HOURS[1] - MIDDAY_HOURS[0] + 1))
        .select("day", "excess_wm2")
    )


def radiation_table() -> pl.DataFrame:
    """Build the table: each model's excess on 6 to 8 December and its z-score against winter days.

    Returns:
        One row per model, lead, and episode day, with the excess in watts per square metre, the
        reference mean and standard deviation of the excess on the reference days, the z-score, and
        the number of reference days.
    """
    _, satellite = region_analysis_and_satellite()
    records = []
    for model in DEMAND_MODELS:
        for lead in LEADS:
            daily = daily_excess(model=model, lead=lead, satellite=satellite)
            if daily is None:
                continue
            reference = daily.filter(
                pl.col("day").dt.month().is_in(WINTER_MONTHS)
                & ~pl.col("day").is_in(list(EPISODE_DAYS))
            )["excess_wm2"]
            for day in EPISODE_DAYS:
                event = daily.filter(pl.col("day") == day)
                if event.height == 0:
                    continue
                spread = reference.std()
                records.append(
                    {
                        "model": model,
                        "lead": lead,
                        "day": day,
                        "excess_wm2": float(event["excess_wm2"][0]),
                        "reference_mean_wm2": reference.mean(),
                        "reference_std_wm2": spread,
                        "z_score": (float(event["excess_wm2"][0]) - float(reference.mean()))  # ty: ignore[invalid-argument-type]
                        / float(spread)  # ty: ignore[invalid-argument-type]
                        if reference.len() >= MIN_REFERENCE_DAYS and spread
                        else None,
                        "n_reference_days": reference.len(),
                    }
                )
    return pl.DataFrame(records).sort("lead", "day", "model")


def main() -> None:
    """Write the table and its Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=STUDY_DIR)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    table = radiation_table()
    table.write_csv(arguments.output_dir / "table_solar_radiation_vs_satellite.csv")
    lines = [
        "# Forecast radiation against satellite radiation, 6 to 8 December 2026",
        "",
        (
            "Excess = forecast minus SARAH-3 satellite radiation (W/m2), averaged over the 12 "
            "region "
            "points and over the hours starting 10 to 14 UTC (Open-Meteo labels radiation with the "
            "end of the hour, so the labels are moved back one hour first). The z-score compares "
            "each day's excess "
            "with the same model's excess on its December, January, and February days, leaving out "
            "6 "
            "to 8 December 2026. A positive excess means the forecast promised more sunshine than "
            "the "
            "satellite saw."
        ),
        "",
        markdown_table(frame=table, digits=2),
        "",
    ]
    (arguments.output_dir / "report_solar_radiation_vs_satellite.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
