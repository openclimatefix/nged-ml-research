"""Test whether RTE's day-ahead demand error is larger on red Tempo days.

EDF's Tempo tariff colours each day blue, white, or red, and the price of a red day is far higher,
so households on the tariff cut their use. Both event days were red. The calendar comes from the
public `api-couleur-tempo.fr` service, cached under the study's `inputs/` folder.
"""

import json
from datetime import date
from typing import Final

import httpx
import numpy as np
import polars as pl
from fetch_data import INPUTS_DIR, STUDY_DIR

SEASONS: Final[tuple[str, ...]] = ("2023-2024", "2024-2025", "2025-2026", "2026-2027")
TEMPO_URL: Final[str] = "https://www.api-couleur-tempo.fr/api/joursTempo"
COLOURS: Final[tuple[str, ...]] = ("Bleu", "Blanc", "Rouge")
WINTER_MONTHS: Final[tuple[int, ...]] = (11, 12, 1, 2, 3)
MIDDAY: Final[tuple[int, int]] = (10, 14)


def read_tempo_calendar() -> pl.DataFrame:
    """Return one row per day with its Tempo colour, fetching each season once."""
    path = INPUTS_DIR / "tempo_calendar.json"
    if not path.exists():
        rows = []
        with httpx.Client(timeout=60.0) as client:
            for season in SEASONS:
                response = client.get(TEMPO_URL, params={"periode": season})
                response.raise_for_status()
                rows.extend(response.json())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows))
    rows = json.loads(path.read_text())
    return pl.DataFrame(rows).select(
        pl.col("dateJour").str.to_date().alias("date"), pl.col("libCouleur").alias("colour")
    )


def tempo_section(*, demand: pl.DataFrame) -> list[str]:
    """Compare the midday day-ahead demand error by Tempo colour on winter working days."""
    calendar = read_tempo_calendar()
    daily = (
        demand.filter(pl.col("hour").is_between(*MIDDAY))
        .group_by("date")
        .agg(
            pl.col("error_j1_gw").mean().alias("midday_error_gw"),
            pl.col("error_j_gw").mean().alias("midday_error_same_day_gw"),
            pl.len().alias("n_hours"),
        )
        .join(calendar, on="date", how="inner")
        .filter(
            (pl.col("n_hours") == MIDDAY[1] - MIDDAY[0] + 1)
            & pl.col("date").dt.month().is_in(WINTER_MONTHS)
            & (pl.col("date").dt.weekday() <= 5)
            & pl.col("colour").is_in(COLOURS)
        )
        .sort("date")
    )
    daily.write_parquet(STUDY_DIR / "tempo_daily_errors.parquet")
    table = (
        daily.filter(pl.col("date") < date(2026, 12, 7))
        .group_by("colour")
        .agg(
            pl.len().alias("n_days"),
            pl.col("midday_error_gw").mean().alias("mean_gw"),
            pl.col("midday_error_gw").median().alias("median_gw"),
            pl.col("midday_error_gw").min().alias("min_gw"),
            pl.col("midday_error_gw").max().alias("max_gw"),
            pl.col("midday_error_same_day_gw").mean().alias("same_day_mean_gw"),
        )
        .sort("colour")
    )
    table.write_csv(STUDY_DIR / "table_tempo.csv")
    red = daily.filter((pl.col("colour") == "Rouge") & (pl.col("date") < date(2026, 12, 7)))
    events = daily.filter(pl.col("date").is_in([date(2026, 12, 7), date(2026, 12, 8)]))
    non_red = daily.filter((pl.col("colour") != "Rouge") & (pl.col("date") < date(2026, 12, 7)))[
        "midday_error_gw"
    ].to_numpy()
    rank = float(100.0 * np.mean(red["midday_error_gw"].to_numpy() <= events["midday_error_gw"][0]))
    return [
        "## Day-ahead demand error by Tempo colour (winter working days before 7 Dec 2026, GW)",
        "",
        (
            "Midday mean (10 to 14 UTC) of settled demand minus RTE's day-ahead forecast. Winter"
            " = Nov to Mar."
        ),
        "",
        table.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
        f"Non-red days: mean {non_red.mean():.2f} GW over {len(non_red)} days.",
        (
            f"Red days before the event: {red.height}; the 7 December error ranks at the"
            f" {rank:.0f}th percentile of those red days."
        ),
        "",
        "### Red days, with the event days",
        "",
        pl.concat([red, events]).sort("date").to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]
