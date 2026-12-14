"""Experiment 801: print the numbers that the captions quote, and draw the write-up's figures.

The script lives in a folder of its own, beside the experiment's code folder, because the review
markers of experiment 801 hash every Python file directly in the code folder, and a new file there
would void them. It imports nothing from the code folder, so `ty` resolves it without a change to
`pyproject.toml`. It reads only what the scorer and the chains wrote, and writes no chain, score, or
log:

- `scores/rows.parquet`, `scores/final.json`, and `scores/slices.parquet`;
- each chain's `losses.json` and `predictions.parquet`, and the seed-0 chains' `attention.npz`;
- `lookahead/09utc.json`.

It draws these figures into `docs/ml-experiments/00801-national-demand-gb-part-3-msa-network/`:

- `forecast_weeks.svg`: a cold winter week and a sunny summer week of INDO against the forecasts of
  M (with its 10% to 90% band), K1, and NESO, and six single target days;
- `attention_days.svg`: M's across-day attention on five target days;
- `readout_weights.svg`: M's mean read-out weight of each history day, by the type of target day;
- `monthly_differences.svg`: the monthly differences of the planned contrasts;
- `error_by_hour_and_month.svg`: each system's MAE by local hour and by month;
- `losses.svg`: the training and held-out loss of M, Q, and K for fold 2025-07, seed 0;
- `calibration.svg`: the coverage of M and K1 at the 11 quantile levels;
- `visibility.svg`: how many of the newest history rows the publication delay hides;
- `slices.svg`: each system's MAE on each fixed slice.

Every number a caption quotes is printed and saved to `figure_numbers.txt` in the data folder's
`figures/` folder. A figure whose inputs are missing is skipped with a message. Q and K have chains
on the four screen months while stage C runs; every figure that reads them uses the months for
which all seeds of both arms finished, and labels the numbers `interim` until all 41 months exist.
Run the script again, unchanged, after stage C.

Run it on the CPU, from the repository root, with the environment of experiment 801's `HANDOVER.md`:

    CUDA_VISIBLE_DEVICES= .venv/bin/python ml-experiments/00801-*-figures/e00801_figures.py

Then run every SVG through `npx svgo@4 --multipass --precision=1 --final-newline` (the `--svgo`
option does that).
"""

import argparse
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any, Final, NamedTuple

import altair as alt
import numpy as np
import polars as pl
from e00799_settings import NATIONAL_SERIES_ID
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    DATA_BLUE,
    DATA_GREEN,
    DATA_PURPLE,
    DATA_SKY,
)
from studies.charts import CONTENT_WIDTH_PX, wrapped
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_SLUG: Final[str] = "00801-national-demand-gb-part-3-msa-network"
REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DOCS_DIR: Final[Path] = REPO_ROOT / "docs" / "ml-experiments" / EXPERIMENT_SLUG
"""Where the figures go, beside the write-up."""
ARMS: Final[tuple[str, ...]] = ("m", "q", "k")
SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
ATTENTION_SEED: Final[int] = 0
FORECAST_SEED: Final[int] = 0
"""The seed of M and K1 that the forecast figures draw."""
N_MONTHS: Final[int] = 41
LOSS_MONTH: Final[str] = "2025-07"
N_HISTORY: Final[int] = 14
"""The history rows of the grid, which sit under the target row."""
LOCAL_TIME_ZONE: Final[str] = "Europe/London"
SECONDS_PER_HOUR: Final[float] = 3600.0
QUANTILE_COLUMNS: Final[tuple[str, ...]] = (
    "q01",
    "q05",
    "q10",
    "q25",
    "q40",
    "q50",
    "q60",
    "q75",
    "q90",
    "q95",
    "q99",
)
QUANTILE_LEVELS: Final[tuple[float, ...]] = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.4,
    0.5,
    0.6,
    0.75,
    0.9,
    0.95,
    0.99,
)
"""The 11 quantile levels of every network, matching `QUANTILE_COLUMNS`."""
TAIL_COLUMNS: Final[tuple[str, ...]] = ("q01", "q05", "q95", "q99")

DAY_TYPE_NAMES: Final[dict[int, str]] = {
    0: "Mon",
    1: "Tue",
    2: "Wed",
    3: "Thu",
    4: "Fri",
    5: "Sat",
    6: "Sun",
    7: "bank holiday",
    8: "day after bank holiday",
    9: "Christmas period",
}
"""Experiment 801's day types (`e00801_world.DAY_TYPE_*`), which the attention file stores."""
DAY_TYPE_SUNDAY: Final[int] = 6
DAY_TYPE_BANK_HOLIDAY: Final[int] = 7
DAY_TYPE_CHRISTMAS: Final[int] = 9
MIDWEEK_TYPES: Final[tuple[int, ...]] = (1, 2, 3)
READOUT_GROUPS: Final[dict[str, tuple[int, ...]]] = {
    "Tuesday to Friday": (1, 2, 3, 4),
    "Monday": (0,),
    "Saturday": (5,),
    "Sunday": (6,),
    "Bank holiday, day after one, or Christmas period": (7, 8, 9),
}
READOUT_COLOURS: Final[tuple[str, ...]] = (
    BRAND_ORANGE,
    DATA_BLUE,
    DATA_SKY,
    DATA_GREEN,
    DATA_PURPLE,
)
READOUT_SHAPES: Final[tuple[str, ...]] = ("circle", "square", "triangle-up", "diamond", "cross")

SYSTEM_COLOURS: Final[dict[str, str]] = {
    "m": BRAND_ORANGE,
    "k1": DATA_BLUE,
    "neso": DATA_SKY,
    "neso_debiased": DATA_SKY,
    "gk": DATA_GREEN,
}
SYSTEM_NAMES: Final[dict[str, str]] = {
    "m": "M (axial attention)",
    "k1": "K1",
    "neso": "NESO day-ahead forecast",
    "neso_debiased": "NESO, debiased",
    "gk": "GAM with Kalman filter",
}
SYSTEM_DASH: Final[dict[str, tuple[int, ...]]] = {
    "m": (),
    "k1": (),
    "neso": (),
    "neso_debiased": (5, 3),
    "gk": (),
}
SYSTEM_SHAPES: Final[dict[str, str]] = {
    "m": "circle",
    "k1": "square",
    "neso": "triangle-up",
    "neso_debiased": "diamond",
    "gk": "cross",
}
FIVE_SYSTEMS: Final[tuple[str, ...]] = ("m", "k1", "neso", "neso_debiased", "gk")
ARM_COLOURS: Final[dict[str, str]] = {"m": BRAND_ORANGE, "q": DATA_PURPLE, "k": DATA_GREEN}
ARM_NAMES: Final[dict[str, str]] = {
    "m": "M (attention over 14 days)",
    "q": "Q (placebo: random older days)",
    "k": "K (read-out without attention)",
}
ACTUAL_NAME: Final[str] = "INDO (measured demand)"
BAND_NAME: Final[str] = "M, 10% to 90% quantiles"
BAND_COLOUR: Final[str] = BRAND_ORANGE
BAND_OPACITY: Final[float] = 0.4
LINE_WIDTH: Final[float] = 1.5
POINT_SIZE: Final[int] = 40
DASH_SOLID: Final[list[int]] = [1, 0]

LayerType = alt.LayerChart | alt.FacetChart
"""What `ty` infers for a layered chart that has had `properties` called on it."""
PLOT_WIDTH: Final[int] = CONTENT_WIDTH_PX - 110
"""The plot area's width, which leaves room for the y axis and its title."""
TEXT_CHARACTERS: Final[int] = 108
"""How many characters of title text fit on one line of the text column."""
KEY_FONT_PX: Final[int] = 10
KEY_CHAR_PX: Final[float] = 5.6
"""The width of one character of the key's text at `KEY_FONT_PX`, measured from a render."""
KEY_ROW_PX: Final[int] = 16
KEY_GLYPH_PX: Final[int] = 26
KEY_GAP_PX: Final[int] = 20
HOUR_TICKS: Final[list[int]] = [0, 6, 12, 18, 24]
HOUR_AXIS: Final[alt.Axis] = alt.Axis(values=HOUR_TICKS, format="d")
SLICE_LABELS: Final[dict[str, str]] = {
    "all": "Whole window",
    "summer": "Summer (June to August)",
    "winter_weekdays": "Winter weekdays, no bank holiday",
    "bank_holidays": "Bank holidays",
    "christmas": "24 December to 1 January",
    "evening_peak": "Evening peak (17:00 local)",
    "coldest_tenth_of_days": "Coldest tenth of days",
    "sunniest_tenth_of_summer_middays": "Sunniest tenth of summer middays",
    "below_0c": "Days below 0 degrees Celsius",
}
SLICE_LANE_STEP: Final[float] = 0.12
"""The vertical gap between two systems' dots in one slice row, in rows."""
STRIPE_COLOUR: Final[str] = "#EDEDED"


class Numbers:
    """Collect every line that is printed, so that the same text can be saved."""

    def __init__(self) -> None:
        """Start with no lines."""
        self.lines: list[str] = []

    def say(self, text: str = "") -> None:
        """Print a line and keep it.

        Args:
            text: The line.
        """
        print(text, flush=True)
        self.lines.append(text)

    def save(self, *, path: Path) -> None:
        """Write the kept lines to a file.

        Args:
            path: The file; its folder is created.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n")


# ---------------------------------------------------------------------------------------------
# Pure helpers on frames and arrays
# ---------------------------------------------------------------------------------------------


def with_local_time(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the clock time in Great Britain and the hours since local midnight to hourly rows.

    Args:
        frame: Rows with `time` (naive UTC hour start) and `local_date`.

    Returns:
        The frame with `local_time` (naive, Great Britain clock) and `day_hour` (hours since the
        local day's midnight).
    """
    return frame.with_columns(
        local_time=pl.col("time")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(LOCAL_TIME_ZONE)
        .dt.replace_time_zone(None)
    ).with_columns(
        day_hour=(pl.col("local_time") - pl.col("local_date").cast(pl.Datetime("us")))
        .dt.total_seconds()
        .cast(pl.Float64)
        / SECONDS_PER_HOUR
    )


def with_forecast(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add `forecast_mw`, the median forecast, to scored rows (the actual minus the signed error).

    Args:
        frame: Scored rows with `actual_mw` and `error` (actual minus median).

    Returns:
        The frame with `forecast_mw`.
    """
    return frame.with_columns(forecast_mw=pl.col("actual_mw") - pl.col("error"))


def in_christmas_period(*, day: pl.Expr) -> pl.Expr:
    """Return whether a date lies from 24 December to 1 January.

    Args:
        day: A date expression.

    Returns:
        A boolean expression.
    """
    return ((day.dt.month() == 12) & (day.dt.day() >= 24)) | (
        (day.dt.month() == 1) & (day.dt.day() <= 1)
    )


def daily_table(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return one row per local day: its temperature, midday irradiance, and M's error.

    Args:
        rows: Scored rows of arm M with one seed, holding `local_date`, `daily_temperature_c`,
            `midday_ssrd_w_m2`, `ae`, and `public_holiday`.

    Returns:
        Columns `local_date`, `temperature_c`, `ssrd_w_m2`, `public_holiday`, `mae_mw`, and `hours`.
    """
    return (
        rows.group_by("local_date")
        .agg(
            temperature_c=pl.col("daily_temperature_c").first(),
            ssrd_w_m2=pl.col("midday_ssrd_w_m2").first(),
            public_holiday=pl.col("public_holiday").first(),
            mae_mw=pl.col("ae").mean(),
            hours=pl.len(),
        )
        .sort("local_date")
    )


def pick_week(
    *, daily: pl.DataFrame, months: tuple[int, ...], column: str, largest: bool
) -> date | None:
    """Return the Monday of the week (Monday to Sunday) whose mean of a column is extreme.

    A week qualifies if all 7 days are present, every day lies in one of the months, and no day
    lies in the Christmas period.

    Args:
        daily: The output of `daily_table`.
        months: The calendar months a qualifying week lies in.
        column: The column to average.
        largest: Whether the largest mean (True) or the smallest (False) wins.

    Returns:
        The Monday, or None when no week qualifies.
    """
    weeks = (
        daily.with_columns(
            monday=pl.col("local_date") - pl.duration(days=pl.col("local_date").dt.weekday() - 1),
            allowed=pl.col("local_date").dt.month().is_in(months)
            & ~in_christmas_period(day=pl.col("local_date")),
        )
        .group_by("monday")
        .agg(days=pl.len(), allowed=pl.col("allowed").all(), mean=pl.col(column).mean())
        .filter((pl.col("days") == 7) & pl.col("allowed"))
        .drop_nulls("mean")
    )
    if weeks.is_empty():
        return None
    ordered = weeks.sort("mean", "monday", descending=[largest, False])
    return ordered["monday"][0]


def closest_to_median(*, candidates: pl.DataFrame, column: str) -> date | None:
    """Return the date whose column value is closest to the median of the candidates.

    Args:
        candidates: Rows with `local_date` and the column.
        column: The column.

    Returns:
        The date; the earliest of any tie; None for no candidates.
    """
    kept = candidates.drop_nulls(column)
    if kept.is_empty():
        return None
    median = kept[column].median()
    return kept.with_columns(gap=(pl.col(column) - median).abs()).sort("gap", "local_date")[
        "local_date"
    ][0]


def pick_days(*, daily: pl.DataFrame, day_types: pl.DataFrame) -> dict[str, date]:
    """Return the target days of the attention figure, then one more day for the forecast figure.

    The days are, in order: a winter weekday (a Tuesday to Thursday in December to February whose
    temperature is nearest the median of those days), a bank holiday of England and Wales (nearest
    the median temperature of the bank holidays), a day of the Christmas period (the 24 December to
    1 January day nearest 28 December, in the latest year), a summer Sunday (nearest the median
    midday irradiance of the Sundays in June to August), the coldest day of the window, and the day
    on which M's MAE is largest.

    Args:
        daily: The output of `daily_table`.
        day_types: Columns `local_date` and `day_type`.

    Returns:
        Label mapped to date; a label with no candidate is left out.
    """
    table = daily.join(day_types, on="local_date", how="inner").with_columns(
        month=pl.col("local_date").dt.month()
    )
    picks: dict[str, date | None] = {}
    picks["Winter weekday"] = closest_to_median(
        candidates=table.filter(
            pl.col("day_type").is_in(MIDWEEK_TYPES) & pl.col("month").is_in([12, 1, 2])
        ),
        column="temperature_c",
    )
    picks["Bank holiday"] = closest_to_median(
        candidates=table.filter(pl.col("day_type") == DAY_TYPE_BANK_HOLIDAY),
        column="temperature_c",
    )
    christmas = table.filter(
        (pl.col("day_type") == DAY_TYPE_CHRISTMAS) & (pl.col("month") == 12)
    ).with_columns(
        gap=(pl.col("local_date").dt.day() - 28).abs(), year=pl.col("local_date").dt.year()
    )
    picks["Christmas-period day"] = (
        None
        if christmas.is_empty()
        else christmas.sort(["gap", "year"], descending=[False, True])["local_date"][0]
    )
    picks["Summer Sunday"] = closest_to_median(
        candidates=table.filter(
            (pl.col("day_type") == DAY_TYPE_SUNDAY) & pl.col("month").is_in([6, 7, 8])
        ),
        column="ssrd_w_m2",
    )
    cold = table.drop_nulls("temperature_c")
    picks["Coldest day of the window"] = (
        None if cold.is_empty() else cold.sort("temperature_c", "local_date")["local_date"][0]
    )
    worst = table.sort("mae_mw", "local_date", descending=[True, False])
    picks["Day with M's largest error"] = None if worst.is_empty() else worst["local_date"][0]
    return {label: day for label, day in picks.items() if day is not None}


def read_attention(*, root: Path, months: list[str], seed: int) -> dict[str, np.ndarray] | None:
    """Concatenate arm M's `attention.npz` over the months that have one.

    Args:
        root: The experiment's data folder.
        months: The test months.
        seed: The seed whose chains stored attention.

    Returns:
        Each stored array concatenated along its first axis, or None when no chain has the file.
    """
    parts: dict[str, list[np.ndarray]] = {}
    for month in months:
        path = root / "chains" / "m" / month / f"s{seed}" / "attention.npz"
        if not path.exists():
            continue
        with np.load(path) as stored:
            for name in stored.files:
                if name != "row_kind":
                    parts.setdefault(name, []).append(stored[name])
    if not parts:
        return None
    return {name: np.concatenate(values) for name, values in parts.items()}


def last_block(*, attention: dict[str, np.ndarray]) -> np.ndarray:
    """Return the target row's across-day attention of the last block, mean of heads.

    Args:
        attention: The output of `read_attention`.

    Returns:
        An array (samples, 25 columns, 15 rows): the target row first, then the 14 history rows.
    """
    names = sorted(name for name in attention if name.startswith("across_"))
    return attention[names[-1]].mean(axis=2)


def readout_by_group(
    *, alpha: np.ndarray, exists: np.ndarray, day_type: np.ndarray
) -> pl.DataFrame:
    """Return the mean read-out weight of each history row, for each group of target-day types.

    The weight of one hour sums to 1 over the 14 rows, so each group's weights sum to 1.

    Args:
        alpha: (samples, 14 rows, 25 columns) the read-out weights.
        exists: (samples, 25) whether each column holds an hour of the day.
        day_type: (samples,) the target day's type.

    Returns:
        Columns `group`, `row` (1 to 14, the age in days), `weight`, and `days`.
    """
    records = []
    for group, kinds in READOUT_GROUPS.items():
        keep = np.isin(day_type, kinds)
        if not keep.any():
            continue
        mask = exists[keep][:, None, :]
        weight = (alpha[keep] * mask).sum(axis=(0, 2)) / mask.sum(axis=(0, 2))
        records += [
            {"group": group, "row": row + 1, "weight": float(weight[row]), "days": int(keep.sum())}
            for row in range(alpha.shape[1])
        ]
    return pl.DataFrame(
        records,
        schema={"group": pl.String, "row": pl.Int64, "weight": pl.Float64, "days": pl.Int64},
    )


def attention_records(
    *, block: np.ndarray, ages: np.ndarray, hist_types: np.ndarray, exists: np.ndarray, top: str
) -> pl.DataFrame:
    """Return one day's attention as rows of a heat map.

    Args:
        block: (25 columns, 15 rows) the day's attention.
        ages: (14,) the history rows' ages in days, below 1 where a row is absent.
        hist_types: (14,) the history rows' day types.
        exists: (25,) whether each column holds an hour.
        top: The label of the target row.

    Returns:
        Columns `row` (label), `order`, `hour`, and `weight`.
    """
    labels = [top] + [
        f"{age} d before ({DAY_TYPE_NAMES[int(kind)]})" if age >= 1 else f"row {i + 1}: absent"
        for i, (age, kind) in enumerate(zip(ages, hist_types, strict=True))
    ]
    return pl.DataFrame(
        [
            {"row": labels[r], "order": r, "hour": int(c), "weight": float(block[c, r])}
            for c in range(block.shape[0])
            if exists[c]
            for r in range(block.shape[1])
        ],
        schema={"row": pl.String, "order": pl.Int64, "hour": pl.Int64, "weight": pl.Float64},
    )


def complete_months(*, losses: pl.DataFrame, systems: list[str], n_seeds: int) -> list[str]:
    """Return the months in which every system has every seed.

    Args:
        losses: Rows with `system`, `month`, and `seed`.
        systems: The systems that must all be complete.
        n_seeds: How many seeds each system has.

    Returns:
        The months, sorted.
    """
    counts = (
        losses.filter(pl.col("system").is_in(systems))
        .group_by("system", "month")
        .agg(seeds=pl.col("seed").n_unique())
        .filter(pl.col("seeds") == n_seeds)
        .group_by("month")
        .agg(found=pl.col("system").n_unique())
        .filter(pl.col("found") == len(systems))
    )
    return sorted(counts["month"].to_list())


def monthly_difference(
    *, losses: pl.DataFrame, treatment: str, reference: str, factor: float, n_seeds: int
) -> pl.DataFrame:
    """Return the monthly mean of the treatment's error minus the factor times the reference's.

    The seeds are paired: seed s of the treatment meets seed s of the reference on the same hour.
    The monthly value is the mean over the hours of each seed, and then over the seeds.

    Args:
        losses: Rows with `system`, `seed`, `time`, `month`, and `ae`.
        treatment: The treatment system.
        reference: The reference system.
        factor: The factor on the reference's error (0.98 for C1).
        n_seeds: How many seeds a month needs to be kept.

    Returns:
        Columns `month`, `difference_mw`, and `hours` (per seed), for the complete months.
    """
    months = complete_months(losses=losses, systems=[treatment, reference], n_seeds=n_seeds)
    both = losses.filter(pl.col("month").is_in(months))
    treated = both.filter(pl.col("system") == treatment).select("seed", "time", "month", "ae")
    referenced = both.filter(pl.col("system") == reference).select(
        "seed", "time", ae_reference="ae"
    )
    paired = treated.join(referenced, on=["seed", "time"], how="inner").with_columns(
        difference=pl.col("ae") - factor * pl.col("ae_reference")
    )
    return (
        paired.group_by("month", "seed")
        .agg(difference=pl.col("difference").mean(), hours=pl.len())
        .group_by("month")
        .agg(difference_mw=pl.col("difference").mean(), hours=pl.col("hours").first())
        .sort("month")
    )


def coverage_table(*, rows: pl.DataFrame, systems: list[str]) -> pl.DataFrame:
    """Return each system's coverage at each of the 11 quantile levels.

    The coverage of one seed is the share of hours whose actual demand is at or below the quantile.
    The table holds the mean over the seeds.

    Args:
        rows: Scored rows with `system`, `seed`, `actual_mw`, and the 11 quantile columns.
        systems: The systems to keep.

    Returns:
        Columns `system`, `level`, `coverage`, and `deviation_pp` (coverage minus level, in
        percentage points).
    """
    kept = rows.filter(pl.col("system").is_in(systems))
    per_seed = kept.group_by("system", "seed").agg(
        *[(pl.col("actual_mw") <= pl.col(c)).mean().alias(c) for c in QUANTILE_COLUMNS]
    )
    records = []
    for system in systems:
        own = per_seed.filter(pl.col("system") == system)
        for level, column in zip(QUANTILE_LEVELS, QUANTILE_COLUMNS, strict=True):
            coverage = float(own[column].to_numpy().mean())
            records.append(
                {
                    "system": system,
                    "level": level,
                    "coverage": coverage,
                    "deviation_pp": 100 * (coverage - level),
                }
            )
    return pl.DataFrame(records)


def visibility_table(*, report: dict[str, Any], draw: str = "recent") -> pl.DataFrame:
    """Return the share of samples by first fully visible history row, for the two series groups.

    Args:
        report: The look-ahead file's content.
        draw: The history draw whose counts to read.

    Returns:
        Columns `group`, `first_row` (0 to 14; 0 means no row is fully visible), `count`, and
        `share_pct`.
    """
    counts = report["first_fully_visible_row"][draw]
    records = []
    for key, name in (("gb", "Great Britain (national series)"), ("gsp", "GSP groups")):
        total = sum(counts[key].values())
        records += [
            {
                "group": name,
                "first_row": row,
                "count": int(counts[key].get(str(row), 0)),
                "share_pct": 100 * int(counts[key].get(str(row), 0)) / total,
            }
            for row in range(N_HISTORY + 1)
        ]
    return pl.DataFrame(records)


def mae_by(*, rows: pl.DataFrame, systems: list[str], key: str) -> pl.DataFrame:
    """Return each system's MAE by a key, as the mean over seeds of each seed's MAE.

    Args:
        rows: Scored rows with `system`, `seed`, `ae`, and the key.
        systems: The systems to keep.
        key: The grouping column.

    Returns:
        Columns `system`, the key, and `mae_mw`.
    """
    return (
        rows.filter(pl.col("system").is_in(systems))
        .group_by("system", "seed", key)
        .agg(mae_mw=pl.col("ae").mean())
        .group_by("system", key)
        .agg(pl.col("mae_mw").mean())
        .sort("system", key)
    )


def loss_records(*, losses: dict[str, Any], arm: str) -> pl.DataFrame:
    """Flatten one chain's `losses.json` into one row per epoch, step, and kind of loss.

    Args:
        losses: The parsed file: each step mapped to `best_epoch` and `log`.
        arm: The arm's name.

    Returns:
        Columns `arm`, `step`, `epoch`, `kind`, `loss`, and `kept` (the stored epoch).
    """
    records = []
    for step, entry in losses.items():
        for epoch in entry["log"]:
            for kind, key in (("training", "train_loss"), ("held-out", "val_nll")):
                records.append(
                    {
                        "arm": arm,
                        "step": step,
                        "epoch": int(epoch["epoch"]),
                        "kind": kind,
                        "loss": float(epoch[key]),
                        "kept": int(epoch["epoch"]) == int(entry["best_epoch"]),
                    }
                )
    return pl.DataFrame(
        records,
        schema={
            "arm": pl.String,
            "step": pl.String,
            "epoch": pl.Int64,
            "kind": pl.String,
            "loss": pl.Float64,
            "kept": pl.Boolean,
        },
    )


# ---------------------------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------------------------


class Glyph(NamedTuple):
    """One entry of a key: a sample of a mark, drawn from the same constants as the mark."""

    kind: str
    """`line` (a short line, optionally through a point), `swatch` (a filled block), or `dot`."""
    label: str
    colour: str = BLACK_1
    dash: tuple[int, ...] = ()
    opacity: float = 1.0
    width: float = LINE_WIDTH
    shape: str = "circle"
    size: int = POINT_SIZE
    with_point: bool = False


def key_chart(*, rows: list[list[Glyph]]) -> LayerType:
    """Return a key: rows of glyphs, each drawn as the mark it explains, with its label.

    A Vega-Lite legend draws one kind of glyph for the whole legend, so a figure that mixes a
    dashed line, a band, and a point cannot explain all three in one. The key is a short chart of
    its own that sits above the panels.

    Args:
        rows: The glyphs of each key row.

    Returns:
        A layered chart without axes.
    """
    anchor = pl.DataFrame({"x": [0]})
    layers = []
    for row_index, row in enumerate(rows):
        y = KEY_ROW_PX * (row_index + 0.5)
        x = 0.0
        for glyph in row:
            width = 10 if glyph.kind == "dot" else KEY_GLYPH_PX
            if glyph.kind == "line":
                layers.append(
                    alt.Chart(
                        anchor,
                        mark=alt.MarkDef(
                            type="rule",
                            color=glyph.colour,
                            strokeWidth=glyph.width,
                            strokeDash=list(glyph.dash) if glyph.dash else DASH_SOLID,
                            aria=False,
                        ),
                    ).encode(x=alt.value(x), x2=alt.value(x + width), y=alt.value(y))
                )
            elif glyph.kind == "swatch":
                layers.append(
                    alt.Chart(
                        anchor,
                        mark=alt.MarkDef(
                            type="rect", color=glyph.colour, opacity=glyph.opacity, aria=False
                        ),
                    ).encode(
                        x=alt.value(x),
                        x2=alt.value(x + width),
                        y=alt.value(y - KEY_ROW_PX / 2 + 3),
                        y2=alt.value(y + KEY_ROW_PX / 2 - 3),
                    )
                )
            if glyph.kind == "dot" or glyph.with_point:
                layers.append(
                    alt.Chart(
                        anchor,
                        mark=alt.MarkDef(
                            type="point",
                            shape=glyph.shape,
                            filled=glyph.shape != "cross",
                            size=glyph.size,
                            opacity=1,
                            color=glyph.colour,
                            strokeWidth=glyph.width if glyph.shape == "cross" else 0,
                            aria=False,
                        ),
                    ).encode(x=alt.value(x + width / 2), y=alt.value(y))
                )
            label_x = x + width + 6
            layers.append(
                alt.Chart(
                    anchor,
                    mark=alt.MarkDef(
                        type="text",
                        align="left",
                        baseline="middle",
                        fontSize=KEY_FONT_PX,
                        color=BLACK_1,
                        aria=False,
                    ),
                ).encode(x=alt.value(label_x), y=alt.value(y), text=alt.value(glyph.label))
            )
            x = label_x + KEY_CHAR_PX * len(glyph.label) + KEY_GAP_PX
    return alt.layer(*layers).properties(width=PLOT_WIDTH, height=KEY_ROW_PX * len(rows))


def titled(*, chart: alt.TopLevelMixin, title: str, subtitle: str) -> alt.TopLevelMixin:
    """Return a chart with a left-aligned title and a subtitle wrapped to the text column.

    Args:
        chart: The chart.
        title: The title, which is short enough for one line.
        subtitle: The subtitle, wrapped here.

    Returns:
        The chart with the title set.
    """
    return chart.properties(
        title=alt.TitleParams(
            text=wrapped(text=title, width=TEXT_CHARACTERS - 20),
            subtitle=wrapped(text=subtitle, width=TEXT_CHARACTERS),
            anchor="start",
        )
    )


def panel_title(*, text: str) -> alt.TitleParams:
    """Return the title of one panel: left-aligned, in the size of the axis titles.

    Args:
        text: The title.

    Returns:
        The title parameters.
    """
    return alt.TitleParams(text=text, anchor="start", fontSize=12, fontWeight="normal")


def system_key_glyph(*, system: str, with_point: bool = False) -> Glyph:
    """Return the key glyph of a system: a line in its colour and dash, optionally with its point.

    Args:
        system: The system.
        with_point: Whether to draw the system's point shape on the line.

    Returns:
        The glyph.
    """
    return Glyph(
        kind="line",
        label=SYSTEM_NAMES[system],
        colour=SYSTEM_COLOURS[system],
        dash=SYSTEM_DASH[system],
        shape=SYSTEM_SHAPES[system],
        with_point=with_point,
    )


def month_axis(*, months: list[str]) -> alt.Axis:
    """Return an axis of month labels that names January and July only.

    Args:
        months: The month names, `YYYY-MM`.

    Returns:
        The axis.
    """
    return alt.Axis(values=[m for m in months if m[5:] in {"01", "07"}], labelAngle=0)


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------


def series_panel(
    *,
    frame: pl.DataFrame,
    x_col: str,
    x_type: str,
    x_title: str,
    x_axis: alt.Axis,
    x_scale: alt.Scale,
    title: str,
    width: int,
    height: int,
) -> LayerType:
    """Return INDO, M's median and band, K1, and NESO for a frame of hourly rows.

    Args:
        frame: Rows with `system`, the x column, `actual_mw`, `forecast_mw`, and for M `q10` and
            `q90`.
        x_col: The column of the x axis.
        x_type: The Vega-Lite type of the x column (`T` or `Q`).
        x_title: The x axis title.
        x_axis: The x axis.
        x_scale: The x scale.
        title: The panel's title.
        width: The plot width in pixels.
        height: The plot height in pixels.

    Returns:
        The layered chart: the band, then the lines.
    """
    m_rows = frame.filter(pl.col("system") == "m")
    lines = pl.concat(
        [
            m_rows.select(x_col, gw=pl.col("actual_mw") / 1000, name=pl.lit(ACTUAL_NAME)),
            *[
                frame.filter(pl.col("system") == system).select(
                    x_col, gw=pl.col("forecast_mw") / 1000, name=pl.lit(SYSTEM_NAMES[system])
                )
                for system in ("m", "k1", "neso")
            ],
        ]
    )
    names = [ACTUAL_NAME, *[SYSTEM_NAMES[s] for s in ("m", "k1", "neso")]]
    colours = [BLACK_1, *[SYSTEM_COLOURS[s] for s in ("m", "k1", "neso")]]
    x = alt.X(f"{x_col}:{x_type}", title=x_title, axis=x_axis, scale=x_scale)
    band = alt.Chart(
        m_rows.select(x_col, low=pl.col("q10") / 1000, high=pl.col("q90") / 1000),
        mark=alt.MarkDef(type="area", color=BAND_COLOUR, opacity=BAND_OPACITY, aria=False),
    ).encode(x=x, y=alt.Y("low:Q", title="National demand (GW)"), y2="high:Q")
    line = alt.Chart(
        lines, mark=alt.MarkDef(type="line", strokeWidth=LINE_WIDTH, aria=False)
    ).encode(
        x=x,
        y=alt.Y("gw:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
        color=alt.Color("name:N", scale=alt.Scale(domain=names, range=colours), legend=None),
        order=alt.Order(f"{x_col}:{x_type}"),
    )
    return alt.layer(band, line).properties(
        width=width, height=height, title=panel_title(text=title)
    )


def week_frame(*, rows: pl.DataFrame, monday: date) -> pl.DataFrame:
    """Return the seven local days from a Monday, with forecasts and local time.

    Args:
        rows: Scored rows of M, K1, and NESO.
        monday: The first day.

    Returns:
        The rows of the week with `forecast_mw`, `local_time`, and `day_hour`.
    """
    last = date.fromordinal(monday.toordinal() + 6)
    return with_forecast(
        frame=with_local_time(
            frame=rows.filter((pl.col("local_date") >= monday) & (pl.col("local_date") <= last))
        )
    )


def forecast_key() -> LayerType:
    """Return the key of the forecast figure: the four lines and the band."""
    return key_chart(
        rows=[
            [
                Glyph(kind="line", label=ACTUAL_NAME, colour=BLACK_1),
                system_key_glyph(system="m"),
                Glyph(kind="swatch", label=BAND_NAME, colour=BAND_COLOUR, opacity=BAND_OPACITY),
            ],
            [system_key_glyph(system="k1"), system_key_glyph(system="neso")],
        ]
    )


def system_mae(*, frame: pl.DataFrame) -> dict[str, float]:
    """Return each system's mean absolute error over a frame of rows of one seed.

    Args:
        frame: Rows with `system` and `ae`.

    Returns:
        System mapped to MAE in MW.
    """
    return {
        system: float(value)
        for system, value in frame.group_by("system").agg(pl.col("ae").mean()).iter_rows()
    }


def forecast_weeks_figure(
    *, rows: pl.DataFrame, daily: pl.DataFrame, day_types: pl.DataFrame, numbers: Numbers
) -> alt.TopLevelMixin | None:
    """Return the forecast figure: two weeks and six single target days, or None without rows.

    Args:
        rows: Scored rows of M and K1 (seed `FORECAST_SEED`) and of NESO.
        daily: The output of `daily_table`.
        day_types: Columns `local_date` and `day_type`.
        numbers: Where to print the numbers.

    Returns:
        The chart, or None when no winter or summer week qualifies.
    """
    winter = pick_week(daily=daily, months=(12, 1, 2), column="temperature_c", largest=False)
    summer = pick_week(daily=daily, months=(6, 7, 8), column="ssrd_w_m2", largest=True)
    if winter is None or summer is None:
        numbers.say("forecast_weeks: no qualifying winter or summer week; skipped.")
        return None
    numbers.say("\n== forecast_weeks.svg ==")
    panels: list[LayerType] = []
    for label, monday, column, unit in (
        ("Cold winter week", winter, "temperature_c", "mean daily temperature, degrees Celsius"),
        ("Sunny summer week", summer, "ssrd_w_m2", "mean midday irradiance, W/m2"),
    ):
        week = week_frame(rows=rows, monday=monday)
        mean = daily.filter(
            (pl.col("local_date") >= monday)
            & (pl.col("local_date") <= date.fromordinal(monday.toordinal() + 6))
        )[column].mean()
        maes = system_mae(frame=week)
        numbers.say(
            f"{label}: Monday {monday} to Sunday {date.fromordinal(monday.toordinal() + 6)}; "
            f"{unit}: {mean:.1f}; MAE (MW) "
            + ", ".join(
                f"{SYSTEM_NAMES[s]} {maes[s]:.0f}" for s in ("m", "k1", "neso") if s in maes
            )
        )
        panels.append(
            series_panel(
                frame=week,
                x_col="local_time",
                x_type="T",
                x_title="Local date (hourly forecasts)",
                x_axis=alt.Axis(format="%a %d", tickCount={"interval": "day", "step": 1}),
                x_scale=alt.Scale(nice=False),
                title=f"{label}: week from Monday {monday:%d %B %Y}",
                width=PLOT_WIDTH,
                height=170,
            )
        )
    picks = pick_days(daily=daily, day_types=day_types)
    day_panels: list[LayerType] = []
    for label, day in picks.items():
        frame = with_forecast(frame=with_local_time(frame=rows.filter(pl.col("local_date") == day)))
        kind = day_types.filter(pl.col("local_date") == day)["day_type"][0]
        maes = system_mae(frame=frame)
        temperature = daily.filter(pl.col("local_date") == day)["temperature_c"][0]
        numbers.say(
            f"{label}: {day:%a} {day} ({DAY_TYPE_NAMES[int(kind)]}), mean daily temperature "
            f"{temperature:.1f} C; MAE (MW) "
            + ", ".join(
                f"{SYSTEM_NAMES[s]} {maes[s]:.0f}" for s in ("m", "k1", "neso") if s in maes
            )
        )
        day_panels.append(
            series_panel(
                frame=frame,
                x_col="day_hour",
                x_type="Q",
                x_title="Local hour",
                x_axis=HOUR_AXIS,
                x_scale=alt.Scale(domain=[0, 24], nice=False),
                title=f"{label}: {day:%a %d %b %Y}",
                width=(PLOT_WIDTH - 70) // 2,
                height=130,
            )
        )
    grid = [alt.hconcat(*day_panels[i : i + 2]) for i in range(0, len(day_panels), 2)]
    chart = alt.vconcat(forecast_key(), *panels, *grid)
    return titled(
        chart=chart,
        title="INDO and the day-ahead forecasts of M, K1, and NESO",
        subtitle=(
            "Great Britain's national demand. M and K1 are seed 0, issued at 09:00 UTC on the day "
            "before the target day. NESO's forecast is its stored day-ahead forecast. Each line "
            "joins the stored hourly values."
        ),
    )


def attention_figure(
    *, attention: dict[str, np.ndarray], picks: dict[str, date], numbers: Numbers
) -> alt.TopLevelMixin | None:
    """Return M's across-day attention on the picked days, or None without attention.

    Args:
        attention: The output of `read_attention`.
        picks: The output of `pick_days`; the first five days are drawn.
        numbers: Where to print the numbers.

    Returns:
        The chart, or None.
    """
    if not any(name.startswith("across_") for name in attention):
        return None
    block = last_block(attention=attention)
    dates = attention["target_date"].tolist()
    numbers.say("\n== attention_days.svg ==")
    numbers.say("Each panel has its own colour scale; the largest cell of each panel is given.")
    panels = []
    for label, day in list(picks.items())[:5]:
        if day.isoformat() not in dates:
            continue
        k = dates.index(day.isoformat())
        kind = DAY_TYPE_NAMES[int(attention["day_type_top"][k])]
        frame = attention_records(
            block=block[k],
            ages=attention["ages"][k],
            hist_types=attention["day_type_hist"][k],
            exists=attention["token_exists"][k],
            top="target day",
        )
        by_row = frame.group_by("row", "order").agg(pl.col("weight").mean()).sort("order")
        order = by_row["row"].to_list()
        top = frame.sort("weight", descending=True).row(0, named=True)
        numbers.say(
            f"{label}: {day:%a} {day} ({kind}); largest cell {top['weight']:.3f} at hour "
            f"{top['hour']}, row '{top['row']}'; mean over hours: target row "
            f"{by_row['weight'][0]:.3f}, 1 day before {by_row['weight'][1]:.3f}, "
            f"7 days before {by_row['weight'][7]:.3f}"
        )
        panels.append(
            alt.Chart(frame, mark=alt.MarkDef(type="rect", aria=False))
            .encode(
                x=alt.X(
                    "hour:O",
                    title="Local hour of the target day",
                    axis=alt.Axis(values=[0, 6, 12, 18], labelAngle=0),
                ),
                y=alt.Y("row:N", title=None, sort=order),
                color=alt.Color(
                    "weight:Q",
                    title="Weight (own scale)",
                    scale=alt.Scale(range=["#FFFFFF", BRAND_ORANGE], domainMin=0),
                    legend=alt.Legend(orient="right", gradientLength=90),
                ),
            )
            .properties(
                title=panel_title(text=f"{label}: {day:%a %d %b %Y} ({kind})"),
                width=380,
                height=13 * (N_HISTORY + 1),
            )
        )
    if not panels:
        return None
    chart = alt.vconcat(
        *panels, resolve=alt.Resolve(scale=alt.ScaleResolveMap(color="independent"))
    )
    return titled(
        chart=chart,
        title="Where M's target day looks among the 14 history days",
        subtitle=(
            "M, seed 0, last attention block, mean of the four heads. One column is one hour of "
            "the target day; its weights over the target row and the 14 history rows sum to 1. "
            "Each panel has its own colour scale."
        ),
    )


def readout_figure(*, attention: dict[str, np.ndarray], numbers: Numbers) -> alt.TopLevelMixin:
    """Return M's mean read-out weight of each history day, by the type of target day.

    Args:
        attention: The output of `read_attention`.
        numbers: Where to print the numbers.

    Returns:
        The chart.
    """
    frame = readout_by_group(
        alpha=attention["alpha"],
        exists=attention["token_exists"],
        day_type=attention["day_type_top"],
    )
    numbers.say("\n== readout_weights.svg ==")
    for group in READOUT_GROUPS:
        own = frame.filter(pl.col("group") == group).sort("row")
        if own.is_empty():
            continue
        top = own.sort("weight", descending=True).row(0, named=True)
        numbers.say(
            f"{group}: {own['days'][0]} target days; weights by row 1 to 14: "
            + ", ".join(f"{w:.3f}" for w in own["weight"].to_list())
            + f"; largest on row {top['row']} ({top['weight']:.3f})"
        )
    groups = [g for g in READOUT_GROUPS if g in frame["group"].unique().to_list()]
    index = {g: list(READOUT_GROUPS).index(g) for g in groups}
    colours = [READOUT_COLOURS[index[g]] for g in groups]
    shapes = [READOUT_SHAPES[index[g]] for g in groups]
    marks = alt.Chart(
        frame,
        mark=alt.MarkDef(
            type="line",
            strokeWidth=LINE_WIDTH,
            point=alt.OverlayMarkDef(filled=True, size=POINT_SIZE, opacity=1),
            aria=False,
        ),
    ).encode(
        x=alt.X(
            "row:O", title="History row: days before the target day", axis=alt.Axis(labelAngle=0)
        ),
        y=alt.Y("weight:Q", title="Mean read-out weight"),
        color=alt.Color("group:N", scale=alt.Scale(domain=groups, range=colours), legend=None),
        shape=alt.Shape("group:N", scale=alt.Scale(domain=groups, range=shapes), legend=None),
    )
    glyphs = [
        Glyph(
            kind="line",
            label=g,
            colour=READOUT_COLOURS[index[g]],
            shape=READOUT_SHAPES[index[g]],
            with_point=True,
        )
        for g in groups
    ]
    key = key_chart(rows=[glyphs[:3], glyphs[3:]])
    chart = alt.vconcat(key, marks.properties(width=PLOT_WIDTH, height=220))
    return titled(
        chart=chart,
        title="How much M's read-out takes from each history day",
        subtitle=(
            "Mean over the hours of the target day of the weight the read-out puts on each history "
            "row. The weights of one hour sum to 1. M, seed 0, 41 test months."
        ),
    )


def read_arm_ae(
    *, root: Path, arm: str, months: list[str], seeds: tuple[int, ...], actual: pl.DataFrame
) -> pl.DataFrame:
    """Return the absolute error of an arm's national median, one row per scored hour and chain.

    Args:
        root: The experiment's data folder.
        arm: The arm (`q` or `k`).
        months: The test months to look for.
        seeds: The seeds to look for.
        actual: Columns `time` and `actual_mw` of the scored hours.

    Returns:
        Columns `system`, `seed`, `month`, `time`, and `ae` of every finished chain.
    """
    frames = []
    for month in months:
        for seed in seeds:
            folder = root / "chains" / arm / month / f"s{seed}"
            if not (folder / "done.json").exists():
                continue
            frames.append(
                pl.read_parquet(
                    folder / "predictions.parquet", columns=["series_id", "time", "row_kind", "q50"]
                )
                .filter(
                    (pl.col("row_kind") == "test") & (pl.col("series_id") == NATIONAL_SERIES_ID)
                )
                .select("time", "q50")
                .join(actual, on="time", how="inner")
                .select(
                    system=pl.lit(arm),
                    seed=pl.lit(seed, dtype=pl.Int64),
                    time="time",
                    month=pl.lit(month),
                    ae=(pl.col("q50").cast(pl.Float64) - pl.col("actual_mw")).abs(),
                )
            )
    if not frames:
        return pl.DataFrame(
            schema={
                "system": pl.String,
                "seed": pl.Int64,
                "time": pl.Datetime("us"),
                "month": pl.String,
                "ae": pl.Float64,
            }
        )
    return pl.concat(frames)


def difference_panel(
    *,
    name: str,
    data: pl.DataFrame,
    months: list[str],
    interval: dict[str, float] | None,
    height: int,
    show_axis: bool,
) -> LayerType:
    """Return one contrast's monthly differences as bars, with its interval as a band.

    Args:
        name: The panel's title.
        data: Columns `month` and `difference_mw`.
        months: Every month of the window, for the x scale.
        interval: `estimate`, `lower`, and `upper` of the planned contrast, or None when pending.
        height: The plot height in pixels.
        show_axis: Whether the panel shows its month labels.

    Returns:
        The layered chart.
    """
    x = alt.X(
        "month:O",
        title="Test month" if show_axis else None,
        scale=alt.Scale(domain=months),
        axis=month_axis(months=months) if show_axis else alt.Axis(labels=False, ticks=False),
    )
    y = alt.Y("difference_mw:Q", title="MW")
    bars = alt.Chart(data, mark=alt.MarkDef(type="bar", color=BRAND_ORANGE, aria=False)).encode(
        x=x, y=y
    )
    zero = alt.Chart(
        pl.DataFrame({"y": [0.0]}),
        mark=alt.MarkDef(type="rule", color=BLACK_1, strokeWidth=1, aria=False),
    ).encode(y="y:Q")
    layers: list[Any] = []
    if interval is not None:
        edges = pl.DataFrame({"low": [interval["lower"]], "high": [interval["upper"]]})
        layers.append(
            alt.Chart(
                edges,
                mark=alt.MarkDef(type="rect", color=BAND_COLOUR, opacity=BAND_OPACITY, aria=False),
            ).encode(
                y=alt.Y("low:Q"),
                y2="high:Q",
                x=alt.value(0),
                x2=alt.value(PLOT_WIDTH),
            )
        )
    layers += [bars, zero]
    if interval is not None:
        layers.append(
            alt.Chart(
                pl.DataFrame({"y": [interval["estimate"]]}),
                mark=alt.MarkDef(
                    type="rule",
                    color=BLACK_1,
                    strokeWidth=LINE_WIDTH,
                    strokeDash=[5, 3],
                    aria=False,
                ),
            ).encode(y="y:Q")
        )
    return alt.layer(*layers).properties(
        width=PLOT_WIDTH, height=height, title=panel_title(text=name)
    )


def monthly_differences_figure(
    *,
    rows: pl.DataFrame,
    root: Path,
    final: dict[str, Any] | None,
    numbers: Numbers,
) -> alt.TopLevelMixin | None:
    """Return the monthly differences of C1, the plain contrast, C2, and C3.

    Args:
        rows: Scored rows of M and K1.
        root: The experiment's data folder, for the chains of Q and K.
        final: The parsed `scores/final.json`, or None.
        numbers: Where to print the numbers.

    Returns:
        The chart, or None when no chain of M and K1 pairs.
    """
    months = sorted(rows["month"].unique().to_list())
    actual = (
        rows.filter((pl.col("system") == "m") & (pl.col("seed") == 0))
        .select("time", "actual_mw")
        .unique("time")
    )
    base = rows.filter(pl.col("system").is_in(["m", "k1"])).select(
        "system", "seed", "time", "month", "ae"
    )
    extra = [
        read_arm_ae(root=root, arm=arm, months=months, seeds=SEEDS, actual=actual)
        for arm in ("q", "k")
    ]
    losses = pl.concat([base, *[frame for frame in extra if not frame.is_empty()]])
    contrasts = [
        ("C1", "C1: M minus 0.98 times K1", "m", "k1", 0.98),
        ("plain_m_vs_k1", "M minus K1", "m", "k1", 1.0),
        ("C2", "C2: M minus Q (placebo with random older days)", "m", "q", 1.0),
        ("C3", "C3: M minus K (read-out without attention)", "m", "k", 1.0),
    ]
    numbers.say("\n== monthly_differences.svg ==")
    entries: list[tuple[str, pl.DataFrame, dict[str, float] | None]] = []
    level = None if final is None else final.get("level_pct")
    for key, name, treatment, reference, factor in contrasts:
        data = monthly_difference(
            losses=losses,
            treatment=treatment,
            reference=reference,
            factor=factor,
            n_seeds=len(SEEDS),
        )
        if data.is_empty():
            numbers.say(f"{key}: no month in which every seed of both arms finished; not drawn.")
            continue
        stored = None if final is None else final["contrasts"].get(key)
        interval = (
            None
            if stored is None or "pending" in stored
            else {
                "estimate": stored["estimate"],
                "lower": stored["bootstrap_lower"],
                "upper": stored["bootstrap_upper"],
            }
        )
        interim = data.height < N_MONTHS or interval is None
        values = data["difference_mw"]
        text = (
            f"{key}: {data.height} of {N_MONTHS} months{' (interim)' if interim else ''}; mean of "
            f"the monthly differences {values.mean():+.1f} MW; M better in "
            f"{int((values < 0).sum())} months, worse in {int((values > 0).sum())}; smallest "
            f"{values.min():+.0f}, largest {values.max():+.0f} MW"
        )
        if interval is not None:
            text += (
                f"; stored estimate {interval['estimate']:+.1f} MW with the {level}% bootstrap "
                f"interval [{interval['lower']:+.1f}, {interval['upper']:+.1f}]"
            )
        else:
            text += "; no stored interval yet"
        numbers.say(text)
        title = name + (f" (interim: {data.height} of {N_MONTHS} months)" if interim else "")
        entries.append((title, data, interval))
    if not entries:
        return None
    panels = [
        difference_panel(
            name=title,
            data=data,
            months=months,
            interval=interval,
            height=110 if i < len(entries) - 1 else 140,
            show_axis=i == len(entries) - 1,
        )
        for i, (title, data, interval) in enumerate(entries)
    ]
    key_rows = [
        [
            Glyph(kind="swatch", label="Monthly mean difference (MW)", colour=BRAND_ORANGE),
            Glyph(
                kind="swatch",
                label=f"{level}% bootstrap interval of the mean difference",
                colour=BAND_COLOUR,
                opacity=BAND_OPACITY,
            ),
        ],
        [
            Glyph(
                kind="line",
                label="Mean difference over all hours",
                colour=BLACK_1,
                dash=(5, 3),
            ),
            Glyph(
                kind="line", label="Zero: M and the reference score alike", colour=BLACK_1, width=1
            ),
        ],
    ]
    chart = alt.vconcat(key_chart(rows=key_rows), *panels)
    return titled(
        chart=chart,
        title="Monthly differences in mean absolute error (MW; below zero, M is better)",
        subtitle=(
            "Each bar is one test month: M's MAE minus the reference's, averaged over the three "
            "seeds. Panels for Q and K read only the months in which every seed of both arms "
            "finished."
        ),
    )


def error_figure(*, rows: pl.DataFrame, numbers: Numbers) -> alt.TopLevelMixin:
    """Return each system's MAE by local hour and by month.

    Args:
        rows: Scored rows of all systems.
        numbers: Where to print the numbers.

    Returns:
        The chart.
    """
    systems = list(FIVE_SYSTEMS)
    months = sorted(rows["month"].unique().to_list())
    by_hour = mae_by(rows=rows, systems=systems, key="local_hour")
    by_month = mae_by(rows=rows, systems=systems, key="month")
    numbers.say("\n== error_by_hour_and_month.svg ==")
    for system in systems:
        hours = by_hour.filter(pl.col("system") == system)
        month = by_month.filter(pl.col("system") == system)
        worst_hour = hours.sort("mae_mw", descending=True).row(0, named=True)
        best_hour = hours.sort("mae_mw").row(0, named=True)
        worst_month = month.sort("mae_mw", descending=True).row(0, named=True)
        best_month = month.sort("mae_mw").row(0, named=True)
        numbers.say(
            f"{SYSTEM_NAMES[system]}: MAE by hour from {best_hour['mae_mw']:.0f} MW at hour "
            f"{best_hour['local_hour']} to {worst_hour['mae_mw']:.0f} MW at hour "
            f"{worst_hour['local_hour']}; by month from {best_month['mae_mw']:.0f} MW "
            f"({best_month['month']}) to {worst_month['mae_mw']:.0f} MW ({worst_month['month']})"
        )

    def panel(*, data: pl.DataFrame, key: str, x: alt.X) -> alt.Chart:
        prepared = data.with_columns(gw=pl.col("mae_mw") / 1000)
        return alt.Chart(
            prepared, mark=alt.MarkDef(type="line", strokeWidth=LINE_WIDTH, aria=False)
        ).encode(
            x=x,
            y=alt.Y("gw:Q", title="MAE (GW; smaller is better)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "system:N",
                scale=alt.Scale(domain=systems, range=[SYSTEM_COLOURS[s] for s in systems]),
                legend=None,
            ),
            strokeDash=alt.StrokeDash(
                "system:N",
                scale=alt.Scale(
                    domain=systems,
                    range=[list(SYSTEM_DASH[s]) or DASH_SOLID for s in systems],
                ),
                legend=None,
            ),
            order=alt.Order(f"{key}:O"),
        )

    hour = panel(
        data=by_hour,
        key="local_hour",
        x=alt.X(
            "local_hour:Q",
            title="Local hour of the target time",
            axis=HOUR_AXIS,
            scale=alt.Scale(domain=[0, 24], nice=False),
        ),
    ).properties(width=PLOT_WIDTH, height=190)
    month = panel(
        data=by_month,
        key="month",
        x=alt.X(
            "month:O",
            title="Test month",
            scale=alt.Scale(domain=months),
            axis=month_axis(months=months),
        ),
    ).properties(width=PLOT_WIDTH, height=190)
    key_rows = [
        [system_key_glyph(system=s) for s in ("m", "k1", "neso")],
        [system_key_glyph(system=s) for s in ("neso_debiased", "gk")],
    ]
    chart = alt.vconcat(key_chart(rows=key_rows), hour, month)
    return titled(
        chart=chart,
        title="Mean absolute error of the median forecast, by hour and by month",
        subtitle=(
            "Great Britain's national demand, 41 test months. M and K1: the mean over the three "
            "seeds of each seed's MAE. The other systems have no seed."
        ),
    )


def losses_figure(*, root: Path, numbers: Numbers) -> alt.TopLevelMixin | None:
    """Return the training and held-out loss of M, Q, and K for one fold and seed 0.

    Args:
        root: The experiment's data folder.
        numbers: Where to print the numbers.

    Returns:
        The chart, or None when no chain of the fold has a loss file.
    """
    frames = []
    for arm in ARMS:
        path = root / "chains" / arm / LOSS_MONTH / "s0" / "losses.json"
        if path.exists():
            frames.append(loss_records(losses=json.loads(path.read_text()), arm=arm))
    if not frames:
        return None
    frame = pl.concat(frames)
    arms = [a for a in ARMS if a in frame["arm"].unique().to_list()]
    numbers.say(f"\n== losses.svg (test month {LOSS_MONTH}, seed 0) ==")
    for arm in arms:
        for step in ("ens", "finetune"):
            own = frame.filter((pl.col("arm") == arm) & (pl.col("step") == step))
            if own.is_empty():
                continue
            kept = own.filter(pl.col("kept") & (pl.col("kind") == "held-out"))
            last = own.filter(pl.col("epoch") == own["epoch"].max())
            numbers.say(
                f"{arm} {step}: {own['epoch'].n_unique()} epochs; kept epoch "
                f"{kept['epoch'][0]} with held-out loss {kept['loss'][0]:.4f}; last epoch "
                f"training {last.filter(pl.col('kind') == 'training')['loss'][0]:.4f}, held-out "
                f"{last.filter(pl.col('kind') == 'held-out')['loss'][0]:.4f}"
            )
    kinds = ["training", "held-out"]
    dashes = [DASH_SOLID, [5, 3]]
    panels = []
    for step, title in (
        ("ens", "Step 1: ensemble-weather training"),
        ("finetune", "Step 2: fine-tune"),
    ):
        rows = frame.filter(pl.col("step") == step)
        if rows.is_empty():
            continue
        lines = alt.Chart(
            rows, mark=alt.MarkDef(type="line", strokeWidth=LINE_WIDTH, aria=False)
        ).encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(format="d", tickMinStep=1)),
            y=alt.Y("loss:Q", title="Loss (smaller is better)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=arms, range=[ARM_COLOURS[a] for a in arms]),
                legend=None,
            ),
            strokeDash=alt.StrokeDash(
                "kind:N", scale=alt.Scale(domain=kinds, range=dashes), legend=None
            ),
            detail="arm:N",
        )
        kept = alt.Chart(
            rows.filter(pl.col("kept") & (pl.col("kind") == "held-out")),
            mark=alt.MarkDef(
                type="point",
                shape="diamond",
                filled=True,
                size=80,
                opacity=1,
                color=BLACK_1,
                aria=False,
            ),
        ).encode(x="epoch:Q", y="loss:Q")
        panels.append(
            alt.layer(lines, kept).properties(
                width=PLOT_WIDTH, height=170, title=panel_title(text=title)
            )
        )
    key_rows = [
        [Glyph(kind="line", label=ARM_NAMES[a], colour=ARM_COLOURS[a]) for a in arms],
        [
            Glyph(kind="line", label="Training loss", colour=BLACK_1),
            Glyph(kind="line", label="Held-out loss", colour=BLACK_1, dash=(5, 3)),
            Glyph(
                kind="dot", label="Stored epoch (lowest held-out loss)", shape="diamond", size=80
            ),
        ],
    ]
    chart = alt.vconcat(key_chart(rows=key_rows), *panels)
    return titled(
        chart=chart,
        title="Training and held-out loss of M, Q, and K (smaller is better)",
        subtitle=(
            f"Test month {LOSS_MONTH}, seed 0. The training loss is the weighted loss; the "
            "held-out loss is the unweighted negative log-likelihood of the held-out weeks."
        ),
    )


def calibration_figure(*, rows: pl.DataFrame, numbers: Numbers) -> alt.TopLevelMixin:
    """Return the coverage of M and K1 at the 11 quantile levels.

    Args:
        rows: Scored rows of M and K1.
        numbers: Where to print the numbers.

    Returns:
        The chart.
    """
    systems = ["m", "k1"]
    hours = rows.filter((pl.col("system") == "m") & (pl.col("seed") == FORECAST_SEED)).height
    table = coverage_table(rows=rows, systems=systems)
    numbers.say("\n== calibration.svg ==")
    for system in systems:
        own = table.filter(pl.col("system") == system)
        tails = own.filter(pl.col("level").is_in([0.01, 0.05, 0.95, 0.99]))
        numbers.say(
            f"{SYSTEM_NAMES[system]}: coverage "
            + ", ".join(
                f"q{int(lv * 100):02d} {100 * c:.1f}%"
                for lv, c in tails.select("level", "coverage").iter_rows()
            )
            + "; coverage minus level at all 11 levels (points): "
            + ", ".join(f"{d:+.1f}" for d in own["deviation_pp"].to_list())
        )
    colour = alt.Color(
        "system:N",
        scale=alt.Scale(domain=systems, range=[SYSTEM_COLOURS[s] for s in systems]),
        legend=None,
    )
    shape = alt.Shape(
        "system:N",
        scale=alt.Scale(domain=systems, range=[SYSTEM_SHAPES[s] for s in systems]),
        legend=None,
    )
    mark = alt.MarkDef(
        type="line",
        strokeWidth=LINE_WIDTH,
        point=alt.OverlayMarkDef(filled=True, size=POINT_SIZE, opacity=1),
        aria=False,
    )
    level_axis = alt.Axis(values=[0, 0.25, 0.5, 0.75, 1.0], format=".2f")
    diagonal = alt.Chart(
        pl.DataFrame({"level": [0.0, 1.0], "coverage": [0.0, 1.0]}),
        mark=alt.MarkDef(type="line", color=BLACK_1, strokeWidth=1, strokeDash=[5, 3], aria=False),
    ).encode(x="level:Q", y="coverage:Q")
    coverage = alt.layer(
        diagonal,
        alt.Chart(table, mark=mark).encode(
            x=alt.X("level:Q", title="Nominal level of the quantile", axis=level_axis),
            y=alt.Y("coverage:Q", title="Share of actuals at or below"),
            color=colour,
            shape=shape,
        ),
    ).properties(width=PLOT_WIDTH, height=190)
    zero = alt.Chart(
        pl.DataFrame({"y": [0.0]}),
        mark=alt.MarkDef(type="rule", color=BLACK_1, strokeWidth=1, strokeDash=[5, 3], aria=False),
    ).encode(y="y:Q")
    gap = alt.layer(
        zero,
        alt.Chart(table, mark=mark).encode(
            x=alt.X("level:Q", title="Nominal level of the quantile", axis=level_axis),
            y=alt.Y("deviation_pp:Q", title="Coverage minus level (points)"),
            color=colour,
            shape=shape,
        ),
    ).properties(width=PLOT_WIDTH, height=140)
    key_rows = [
        [
            Glyph(
                kind="line",
                label=SYSTEM_NAMES["m"],
                colour=BRAND_ORANGE,
                shape="circle",
                with_point=True,
            ),
            Glyph(
                kind="line",
                label=SYSTEM_NAMES["k1"],
                colour=DATA_BLUE,
                shape="square",
                with_point=True,
            ),
            Glyph(kind="line", label="Perfect calibration", colour=BLACK_1, dash=(5, 3), width=1),
        ]
    ]
    chart = alt.vconcat(key_chart(rows=key_rows), coverage, gap)
    return titled(
        chart=chart,
        title="Coverage of M's and K1's quantiles",
        subtitle=(
            f"Share of the {hours:,} scored hours at or below each quantile, as the mean over the "
            "three seeds. A line above the dashed line has more hours below the quantile than its "
            "level says."
        ),
    )


def visibility_figure(*, report: dict[str, Any], numbers: Numbers) -> alt.TopLevelMixin:
    """Return how many of the newest history rows the publication delay hides.

    Args:
        report: The content of `lookahead/09utc.json`.
        numbers: Where to print the numbers.

    Returns:
        The chart.
    """
    table = visibility_table(report=report)
    numbers.say("\n== visibility.svg ==")
    for group in table["group"].unique(maintain_order=True):
        own = table.filter((pl.col("group") == group) & (pl.col("count") > 0))
        numbers.say(
            f"{group}: {own['count'].sum()} samples; first fully visible row (share): "
            + ", ".join(
                f"{'none' if r == 0 else r}: {c} ({s:.1f}%)"
                for r, c, s in own.select("first_row", "count", "share_pct").iter_rows()
            )
        )
    groups = table["group"].unique(maintain_order=True).to_list()
    colours = [BRAND_ORANGE, DATA_BLUE]
    order = [*range(1, N_HISTORY + 1), 0]
    bars = (
        alt.Chart(table, mark=alt.MarkDef(type="bar", aria=False))
        .encode(
            x=alt.X(
                "first_row:O",
                title="First history row with all hours published (row 1: the day before)",
                sort=order,
                axis=alt.Axis(labelAngle=0, labelExpr="datum.value == 0 ? 'none' : datum.value"),
            ),
            xOffset=alt.XOffset("group:N", scale=alt.Scale(domain=groups)),
            y=alt.Y("share_pct:Q", title="Share of samples (%)"),
            color=alt.Color("group:N", scale=alt.Scale(domain=groups, range=colours), legend=None),
        )
        .properties(width=PLOT_WIDTH, height=200)
    )
    key = key_chart(
        rows=[
            [Glyph(kind="swatch", label=g, colour=c) for g, c in zip(groups, colours, strict=True)]
        ]
    )
    return titled(
        chart=alt.vconcat(key, bars),
        title="How many of the newest history days are not yet published at 09:00 UTC",
        subtitle=(
            "A sample is one target day of one series: the national series, or one of the 14 GSP "
            "groups. Each bar counts the samples whose first history row with all demand hours "
            "published at the 09:00 UTC origin is that row (row 1 is the day before the target "
            "day). None means that no row of the 14 is fully published."
        ),
    )


def slices_figure(*, slices: pl.DataFrame, numbers: Numbers) -> alt.TopLevelMixin | None:
    """Return each system's MAE on each fixed slice, as staggered dots on striped rows.

    Args:
        slices: `scores/slices.parquet`.
        numbers: Where to print the numbers.

    Returns:
        The chart, or None when no slice of the plan has rows.
    """
    names = [s for s in SLICE_LABELS if s in slices["slice"].unique().to_list()]
    if not names:
        return None
    systems = list(FIVE_SYSTEMS)
    data = slices.filter(pl.col("slice").is_in(names) & pl.col("system").is_in(systems))
    numbers.say("\n== slices.svg (MAE in MW; hours scored) ==")
    for name in names:
        own = data.filter(pl.col("slice") == name)
        hours = own["hours"].max()
        numbers.say(
            f"{SLICE_LABELS[name]} ({hours} hours): "
            + ", ".join(
                f"{SYSTEM_NAMES[s]} {own.filter(pl.col('system') == s)['mae_mw'][0]:.0f}"
                for s in systems
                if not own.filter(pl.col("system") == s).is_empty()
            )
        )
    position = {name: i for i, name in enumerate(names)}
    lane = {s: (i - (len(systems) - 1) / 2) * SLICE_LANE_STEP for i, s in enumerate(systems)}
    frame = data.with_columns(
        y=pl.col("slice").replace_strict(position, return_dtype=pl.Int64)
        + pl.col("system").replace_strict(lane, return_dtype=pl.Float64),
        row=pl.col("slice").replace_strict(position, return_dtype=pl.Int64),
    )
    n = len(names)
    y_scale = alt.Scale(domain=[n - 0.5, -0.5])
    label_expr = (
        "{"
        + ", ".join(f"{i}: '{SLICE_LABELS[name]}'" for i, name in enumerate(names))
        + "}[datum.value]"
    )
    left_width = PLOT_WIDTH - 130
    stripes = pl.DataFrame({"top": [i - 0.5 for i in range(1, n, 2)]}).with_columns(
        bottom=pl.col("top") + 1
    )

    def stripe_layer(*, width: int, axis: alt.Axis | None) -> alt.Chart:
        return alt.Chart(
            stripes, mark=alt.MarkDef(type="rect", color=STRIPE_COLOUR, aria=False)
        ).encode(
            y=alt.Y("top:Q", scale=y_scale, axis=axis),
            y2="bottom:Q",
            x=alt.value(0),
            x2=alt.value(width),
        )

    axis = alt.Axis(
        values=list(range(n)),
        labelExpr=label_expr,
        ticks=False,
        domain=False,
        grid=False,
        title=None,
        labelLimit=200,
    )
    dots = alt.Chart(
        frame,
        mark=alt.MarkDef(type="point", filled=True, size=POINT_SIZE + 20, opacity=1, aria=False),
    ).encode(
        x=alt.X(
            "mae_mw:Q",
            title="MAE of the median forecast (MW; smaller is better)",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(values=list(range(500, 2501, 500)), format=",d"),
        ),
        y=alt.Y("y:Q", scale=y_scale, axis=axis),
        color=alt.Color(
            "system:N",
            scale=alt.Scale(domain=systems, range=[SYSTEM_COLOURS[s] for s in systems]),
            legend=None,
        ),
        shape=alt.Shape(
            "system:N",
            scale=alt.Scale(domain=systems, range=[SYSTEM_SHAPES[s] for s in systems]),
            legend=None,
        ),
    )
    height = 40 * n
    left = alt.layer(stripe_layer(width=left_width, axis=axis), dots).properties(
        width=left_width, height=height
    )
    counts = (
        data.filter(pl.col("system") == "m")
        .with_columns(
            row=pl.col("slice").replace_strict(position, return_dtype=pl.Int64),
            text=pl.col("hours").map_elements(lambda v: f"{v:,}", return_dtype=pl.String),
        )
        .select("row", "text")
    )
    right = alt.layer(
        stripe_layer(width=70, axis=None),
        alt.Chart(
            counts, mark=alt.MarkDef(type="text", align="left", baseline="middle", aria=False)
        ).encode(
            y=alt.Y("row:Q", scale=y_scale, axis=None),
            x=alt.value(2),
            text="text:N",
        ),
    ).properties(width=70, height=height, title=panel_title(text="Hours scored"))
    key_rows = [
        [
            Glyph(
                kind="dot",
                label=SYSTEM_NAMES[s],
                colour=SYSTEM_COLOURS[s],
                shape=SYSTEM_SHAPES[s],
                size=POINT_SIZE + 20,
            )
            for s in systems[:3]
        ],
        [
            Glyph(
                kind="dot",
                label=SYSTEM_NAMES[s],
                colour=SYSTEM_COLOURS[s],
                shape=SYSTEM_SHAPES[s],
                size=POINT_SIZE + 20,
            )
            for s in systems[3:]
        ],
    ]
    chart = alt.vconcat(key_chart(rows=key_rows), alt.hconcat(left, right))
    return titled(
        chart=chart,
        title="Mean absolute error on each fixed slice of the scored hours",
        subtitle=(
            "Great Britain's national demand, 41 test months. M and K1: the mean over three seeds "
            "of each seed's MAE. Each system is a dot at its own height in the row."
        ),
    )


def save_svg(*, chart: alt.TopLevelMixin, path: Path, svgo: bool) -> None:
    """Write a chart as SVG, and optionally optimise the file with svgo.

    Args:
        chart: The chart.
        path: The SVG file; its folder is created.
        svgo: Whether to run `npx svgo@4 --multipass --precision=1 --final-newline` on the file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    chart.save(str(path))
    if svgo:
        subprocess.run(
            ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
            check=True,
            capture_output=True,
        )
    print(f"Wrote {path} ({path.stat().st_size / 1000:.0f} KB).", flush=True)


def main() -> None:
    """Print the numbers that the captions quote, and draw every figure whose inputs exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_SLUG)
    parser.add_argument("--docs-dir", type=Path, default=DOCS_DIR)
    parser.add_argument("--svgo", action="store_true", help="optimise each SVG with svgo")
    args = parser.parse_args()
    root: Path = args.data_dir
    scores = root / "scores"
    numbers = Numbers()
    figures: dict[str, alt.TopLevelMixin | None] = {}
    rows_path = scores / "rows.parquet"
    final = (
        json.loads((scores / "final.json").read_text())
        if (scores / "final.json").exists()
        else None
    )
    attention = read_attention(
        root=root,
        months=[f"{y}-{m:02d}" for y in range(2023, 2027) for m in range(1, 13)],
        seed=ATTENTION_SEED,
    )
    if rows_path.exists():
        rows = pl.read_parquet(rows_path)
        reference = rows.filter((pl.col("system") == "m") & (pl.col("seed") == FORECAST_SEED))
        daily = daily_table(rows=reference)
        numbers.say(
            f"Scored window: {rows['local_date'].min()} to {rows['local_date'].max()}, "
            f"{rows['month'].n_unique()} months, {reference.height} hours per system and seed."
        )
        if attention is not None:
            day_types = pl.DataFrame(
                {
                    "local_date": pl.Series(attention["target_date"].tolist()).str.to_date(),
                    "day_type": attention["day_type_top"],
                }
            )
            forecast_rows = rows.filter(
                ((pl.col("seed") == FORECAST_SEED) & pl.col("system").is_in(["m", "k1"]))
                | (pl.col("system") == "neso")
            )
            figures["forecast_weeks"] = forecast_weeks_figure(
                rows=forecast_rows, daily=daily, day_types=day_types, numbers=numbers
            )
            figures["attention_days"] = attention_figure(
                attention=attention,
                picks=pick_days(daily=daily, day_types=day_types),
                numbers=numbers,
            )
            figures["readout_weights"] = readout_figure(attention=attention, numbers=numbers)
        else:
            numbers.say(
                "forecast_weeks, attention_days, readout_weights: no attention.npz; skipped."
            )
        figures["monthly_differences"] = monthly_differences_figure(
            rows=rows, root=root, final=final, numbers=numbers
        )
        figures["error_by_hour_and_month"] = error_figure(rows=rows, numbers=numbers)
        figures["calibration"] = calibration_figure(rows=rows, numbers=numbers)
    else:
        numbers.say(f"{rows_path} is missing: the figures that read the scored rows are skipped.")
    figures["losses"] = losses_figure(root=root, numbers=numbers)
    lookahead = root / "lookahead" / "09utc.json"
    if lookahead.exists():
        figures["visibility"] = visibility_figure(
            report=json.loads(lookahead.read_text()), numbers=numbers
        )
    else:
        numbers.say(f"{lookahead} is missing: visibility.svg skipped.")
    slices_path = scores / "slices.parquet"
    if slices_path.exists():
        figures["slices"] = slices_figure(slices=pl.read_parquet(slices_path), numbers=numbers)
    else:
        numbers.say(f"{slices_path} is missing: slices.svg skipped.")
    for name, chart in figures.items():
        if chart is None:
            numbers.say(f"{name}.svg: not drawn (no usable input).")
            continue
        save_svg(chart=chart, path=args.docs_dir / f"{name}.svg", svgo=args.svgo)
    numbers.save(path=root / "figures" / "figure_numbers.txt")


if __name__ == "__main__":
    main()
