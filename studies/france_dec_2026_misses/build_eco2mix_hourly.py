"""Build the hourly éCO2mix demand tables that the demand scripts read, and print Table 3.

Writes three files under the study's data folder:

- `national_demand_hourly.parquet`: hourly national demand and RTE's two forecasts, in GW. Read by
  `explain_demand_miss.py`.
- `hourly_demand_regional.parquet`: hourly regional demand, in MW. Read by `build_demand_inputs.py`
  and `explain_demand_miss.py`.
- `report.md`: the hourly demand and RTE forecasts on the event days, which is Table 3 of the page.

Run it after `fetch_data.py` and `fetch_extra.py`, and before `build_demand_inputs.py`:
`uv run python studies/france_dec_2026_misses/build_eco2mix_hourly.py`.

Demand error is "settled minus forecast", so a positive error means demand exceeded RTE's forecast.
Every time is labelled by the start of the hour.
"""

from datetime import date
from typing import Final

import polars as pl
from fetch_data import STUDY_DIR
from france_demand_shared import markdown_table, read_power_files

EVENT_DAYS: Final[tuple[date, ...]] = (date(2026, 12, 7), date(2026, 12, 8))
GW: Final[float] = 1000.0


def national_demand() -> pl.DataFrame:
    """Return hourly national demand and RTE's two forecasts, in GW, from the national series."""
    national = read_power_files(national=True).with_columns(
        pl.col("prevision_j1").cast(pl.Float64, strict=False),
        pl.col("prevision_j").cast(pl.Float64, strict=False),
    )
    # The consolidated archive holds demand every half hour but the forecasts every quarter hour, so
    # each column is averaged over the stamps that have it.
    return (
        national.with_columns(time=pl.col("date_heure").dt.truncate("1h"))
        .group_by("time")
        .agg(
            (pl.col("consommation").mean() / GW).alias("demand_gw"),
            (pl.col("prevision_j1").mean() / GW).alias("j1_gw"),
            (pl.col("prevision_j").mean() / GW).alias("j_gw"),
            (pl.col("eolien").mean() / GW).alias("wind_national_gw"),
            (pl.col("solaire").mean() / GW).alias("solar_national_gw"),
        )
        .drop_nulls(["demand_gw", "j1_gw"])
        .with_columns(
            error_j1_gw=pl.col("demand_gw") - pl.col("j1_gw"),
            error_j_gw=pl.col("demand_gw") - pl.col("j_gw"),
            date=pl.col("time").dt.date(),
            hour=pl.col("time").dt.hour(),
        )
        .sort("time")
    )


def regional_demand() -> pl.DataFrame:
    """Average each region's half-hourly éCO2mix consumption to hours labelled by their start.

    Returns:
        One row per region and hour with `consommation` in MW, keeping only the hours that have at
        least two half-hourly stamps.
    """
    return (
        read_power_files(national=False)
        .with_columns(
            time=pl.col("date_heure").dt.truncate("1h"),
            region=pl.col("code_insee_region").cast(pl.String),
        )
        .group_by("region", "time")
        .agg(pl.col("consommation").mean(), pl.col("eolien").count().alias("n_stamps"))
        .filter(pl.col("n_stamps") >= 2)
        .select("region", "time", "consommation")
        .sort("region", "time")
    )


def main() -> None:
    """Write the two hourly demand tables and the event-day table."""
    demand = national_demand()
    demand.write_parquet(STUDY_DIR / "national_demand_hourly.parquet")
    regional_demand().write_parquet(STUDY_DIR / "hourly_demand_regional.parquet")
    hourly_event = demand.filter(pl.col("date").is_in(list(EVENT_DAYS))).select(
        "time", "demand_gw", "j1_gw", "error_j1_gw", "j_gw", "error_j_gw"
    )
    lines = [
        "# Report: hourly demand and RTE forecasts, France, 7 and 8 December 2026",
        "",
        "### Hourly demand and RTE forecasts on the event days (GW)",
        "",
        markdown_table(frame=hourly_event, digits=2),
        "",
    ]
    (STUDY_DIR / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
