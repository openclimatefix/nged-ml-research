# ruff: noqa: E402
"""Shared pieces of experiment 777's analysis: arms, seed sets, the row space, and per-seed cubes.

The export, the scorer, and the charts import this module. Every arm's per-seed tables follow the
fit layout of `e00777_fit.py` (experiment 745's layout plus `series`, `new_mw`, and `unit_mw`), in
`fits/<arm>/refit=<date>_seed=<n>.parquet`; experiment 745's stored PM30 tables follow 745's layout.

**The row space** is every row a score reads: part 1's 434,600 headline rows
(`scores/base_rows.parquet`) and the day-ahead half-hours (lead 12 to 36 hours from the 12:00 UTC
origin) of part 1's 477 eligible forecast-clear farm-days (`scores/farm_days.parquet`), some of
which are night rows outside the headline rows. **A cube** holds one arm's per-seed quantiles on
the row space in megawatts, shape (rows, 11 levels, seeds), as float32, so that a seed draw rebuilds
the served forecast as experiment 745's export does: the weighted mean of the seeds' quantiles level
by level, sorted within the row, then zero where the PM inputs' daylight flag is False or the sun
is not above the horizon at the half-hour's midpoint.

Memory: the row space holds about 0.45 million rows, so a 30-seed cube takes about 0.6 GB and a
20-seed cube about 0.4 GB.
"""

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00742_export as e742_export
import e00745_common as e745_paths
import e00745_export as e745_export
import e00777_common as paths
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites

e745_paths.require_attributes(
    required={
        e745_export: ("daylight_flags",),
        e742_export: ("night_mask",),
        common: ("RUN_TO_ORIGIN_HOURS", "QUANTILES", "LEVELS"),
        paths: (
            "DATA_DIR",
            "CODE_DIR",
            "REFITS",
            "HEADLINE_END",
            "PM30_FIT_DIR",
            "PM_INPUTS_DIR",
            "E775_BASE_ROWS_PATH",
            "E775_FARM_DAYS_PATH",
            "E775_LABELS_PATH",
            "fit_dir",
            "table_path",
        ),
    }
)

ANALYSIS_DIR: Final[Path] = Path(__file__).resolve().parent


@dataclass
class Folders:
    """Where the analysis writes and reads its outputs; `use_check_dir` moves them to scratch."""

    served: Path
    scores: Path
    private_charts: Path
    page: Path
    check: bool = False
    """True when the folders sit in a scratch folder: no review marker, no stamps."""


FOLDERS: Final[Folders] = Folders(
    served=paths.DATA_DIR / "served",
    scores=paths.DATA_DIR / "scores",
    private_charts=paths.DATA_DIR / "charts",
    page=paths.CODE_DIR.parents[1] / "docs" / "ml-experiments" / paths.CODE_DIR.name,
)
"""The served forecasts, the scores, the private charts, and the experiment's docs folder."""


def use_check_dir(folder: Path) -> None:
    """Send every output of this run, and every analysis read, to a scratch folder."""
    FOLDERS.served = folder / "served"
    FOLDERS.scores = folder / "scores"
    FOLDERS.private_charts = folder / "charts"
    FOLDERS.page = folder / "charts"
    FOLDERS.check = True


SEEDS_30: Final[tuple[int, ...]] = tuple(range(100, 130))
SEEDS_20: Final[tuple[int, ...]] = tuple(range(100, 120))
SET_30: Final[tuple[str, ...]] = ("R2", "TA", "PA", "PB")
"""The 30-seed set: every arm uses the same drawn seed indices."""
SET_20: Final[tuple[str, ...]] = ("R2", "PA", "C", "D", "E", "F", "PD", "PE")
"""The 20-seed set: R2 and PA on seeds 100 to 119, and the capacity arms with their controls."""
ARMS: Final[tuple[str, ...]] = ("R2", "TA", "PA", "PB", "C", "D", "E", "F", "PD", "PE")
CUBE_SEEDS: Final[dict[str, tuple[int, ...]]] = {
    "R2": SEEDS_30,
    "TA": SEEDS_30,
    "PA": SEEDS_30,
    "PB": SEEDS_30,
    "PM30": SEEDS_30,
    "C": SEEDS_20,
    "D": SEEDS_20,
    "E": SEEDS_20,
    "F": SEEDS_20,
    "PD": SEEDS_20,
    "PE": SEEDS_20,
}
"""The seeds each arm's cube holds; R2 and PA serve the 20-seed set from their first 20 seeds."""
HEADLINE_ROWS: Final[int] = 434_600
FARM_DAYS: Final[int] = 477
T_ROWS: Final[int] = 11_138
"""Headline rows flagged `clear` whose farm-day is one of the 477 eligible farm-days: T's rows."""
DAY_AHEAD_DAYS: Final[tuple[float, float]] = (0.5, 1.5)
"""Lead from the 12:00 UTC origin, in days, of a day-ahead half-hour (12 to 36 hours)."""
KEYS: Final[list[str]] = ["time_series_id", "valid_time", "nwp_init_time"]
FARM_DAY: Final[list[str]] = ["time_series_id", "nwp_init_time", "valid_date"]
LEVELS: Final[np.ndarray] = np.asarray(common.LEVELS, dtype=np.float64)
LOSS_HISTORY_START: Final[datetime] = datetime(2023, 11, 1, tzinfo=paths.HEADLINE_END.tzinfo)
"""The start of the two years before 2025-11-01 that set each farm's normal neighbour ratio."""
LOSS_RATIO: Final[float] = 0.9


def table_files(*, arm: str, seeds: tuple[int, ...]) -> list[Path]:
    """Return an arm's per-seed tables for every refit and each of `seeds` (PM30 is 745's)."""
    if arm == "PM30":
        return [
            paths.PM30_FIT_DIR / f"refit={r:%Y-%m-%d}_seed={s}.parquet"
            for r in paths.REFITS
            for s in seeds
        ]
    return [paths.table_path(arm=arm, refit=r, seed=s) for r in paths.REFITS for s in seeds]


def complete_seeds(*, arm: str, seeds: tuple[int, ...]) -> tuple[int, ...]:
    """Return the seeds of `seeds` whose tables exist at all three refits."""
    return tuple(s for s in seeds if all(p.exists() for p in table_files(arm=arm, seeds=(s,))))


def labels() -> dict[int, str]:
    """Return part 1's private labels, "Solar farm A" to "Solar farm F", by `time_series_id`."""
    stored = json.loads(paths.E775_LABELS_PATH.read_text())
    return {int(k): str(v) for k, v in stored.items()}


def read_table(path: Path) -> pl.DataFrame:
    """Return one per-seed table in the scorer's key layout, with its unit and refit if present."""
    frame = pl.read_parquet(path)
    extra = [c for c in ("unit_mw", "refit") if c in frame.columns]
    return frame.select(
        pl.col("time_series_id").cast(pl.Int8),
        *extra,
        valid_time="time",
        nwp_init_time="init_time",
        seed="seed",
        **{q: pl.col(q).cast(pl.Float32) for q in common.QUANTILES},
    ).filter(pl.col("valid_time") < paths.HEADLINE_END)


def lead_days() -> pl.Expr:
    """Return the lead of a row from its 12:00 UTC origin, in days."""
    return (
        pl.col("valid_time")
        - pl.col("nwp_init_time")
        - pl.duration(hours=common.RUN_TO_ORIGIN_HOURS)
    ).dt.total_minutes() / 1440.0


@dataclass(frozen=True)
class RowSpace:
    """The rows every score reads, and the arrays that map them to the headline rows and days."""

    keys: pl.DataFrame
    """`KEYS` and `row`, sorted by the keys."""
    zero: np.ndarray
    """True where the served forecast is 0 (no daylight flag, or night)."""
    base: pl.DataFrame
    """Part 1's headline rows, in stored order."""
    base_row: np.ndarray
    """The row-space row of each headline row."""
    capacity: np.ndarray
    """The stored effective capacity (MW) of each headline row."""
    actual: np.ndarray
    """The headline rows' observation as a fraction of the stored capacity (as stored)."""
    days: pl.DataFrame
    """The 477 eligible forecast-clear farm-days, sorted by `FARM_DAY`."""
    day_row: np.ndarray
    """The row-space row of each day-ahead half-hour of a scored farm-day."""
    day_index: np.ndarray
    """The farm-day (0 to 476) of each entry of `day_row`."""
    obs_peak: np.ndarray
    """Each scored farm-day's observed peak in MW."""
    t_rows: np.ndarray
    """True at the headline rows that T reads: part 1's `clear` rows of the 477 scored farm-days.

    Part 1's `clear` flag also marks 52 forecast-clear farm-days that fail the 90% observation
    test; the plan's `decision_rule` defines T on the 477 eligible farm-days only.
    """


def row_space(*, reference: Path) -> RowSpace:
    """Return the row space, taking the day-ahead keys from one per-seed table set's first seed.

    Args:
        reference: The fit folder whose seed-100 tables give the day-ahead keys (R2's by default).

    Returns:
        The row space.

    Raises:
        AssertionError: If the counts differ from the plan, or a row lacks a daylight flag.
    """
    base = pl.read_parquet(paths.E775_BASE_ROWS_PATH)
    stored_days = pl.read_parquet(paths.E775_FARM_DAYS_PATH)
    days = stored_days.filter(pl.col("eligible") & pl.col("clear")).sort(FARM_DAY)
    if base.height != HEADLINE_ROWS or days.height != FARM_DAYS:
        msg = f"{base.height} headline rows and {days.height} farm-days, not the plan's counts"
        raise AssertionError(msg)
    first = pl.concat(
        [read_table(reference / f"refit={r:%Y-%m-%d}_seed=100.parquet") for r in paths.REFITS]
    )
    day_ahead = (
        first.select(KEYS)
        .with_columns(valid_date=(pl.col("valid_time") - pl.duration(minutes=15)).dt.date())
        .filter((lead_days() >= DAY_AHEAD_DAYS[0]) & (lead_days() < DAY_AHEAD_DAYS[1]))
        .join(days.select(FARM_DAY).with_row_index("day"), on=FARM_DAY, how="inner")
    )
    keys = (
        pl.concat([base.select(KEYS), day_ahead.select(KEYS)])
        .unique()
        .sort(KEYS)
        .with_row_index("row")
    )
    flags = e745_export.daylight_flags(folder=paths.PM_INPUTS_DIR, column="daylight").with_columns(
        pl.col("time_series_id").cast(pl.Int8)
    )
    flagged = keys.join(flags, on=KEYS, how="left").sort("row")
    if flagged["daylight"].null_count():
        msg = "a needed row has no daylight flag in the PM inputs"
        raise AssertionError(msg)
    zero = ~flagged["daylight"].to_numpy() | e742_export.night_mask(frame=flagged)
    based = base.select(*KEYS, "capacity_mw", "actual").join(keys, on=KEYS, how="left")
    dayed = day_ahead.join(keys, on=KEYS, how="left")
    t_rows = (
        base.select(*FARM_DAY, "clear")
        .join(
            days.select(FARM_DAY).with_columns(scored=True),
            on=FARM_DAY,
            how="left",
            maintain_order="left",
        )
        .select(pl.col("clear") & pl.col("scored").fill_null(value=False))["clear"]
        .to_numpy()
    )
    t_days = base.filter(pl.Series(t_rows)).select(FARM_DAY).unique().height
    if int(t_rows.sum()) != T_ROWS or t_days != FARM_DAYS:
        msg = f"T reads {int(t_rows.sum())} rows on {t_days} farm-days, not 11,138 on 477"
        raise AssertionError(msg)
    return RowSpace(
        keys=keys,
        zero=zero,
        base=base,
        base_row=based["row"].to_numpy(),
        capacity=based["capacity_mw"].to_numpy().astype(np.float64),
        actual=based["actual"].to_numpy().astype(np.float64),
        days=days,
        day_row=dayed["row"].to_numpy(),
        day_index=dayed["day"].to_numpy(),
        obs_peak=days["obs_peak_mw"].to_numpy().astype(np.float64),
        t_rows=t_rows,
    )


@dataclass(frozen=True)
class Cube:
    """One arm's per-seed quantiles on the row space."""

    arm: str
    seeds: tuple[int, ...]
    values: np.ndarray
    """(rows, levels, seeds) in MW, float32."""
    unit: np.ndarray
    """Each row's `unit_mw` (the cap of a quantile in MW for R2 to PE), NaN for PM30."""
    refit: np.ndarray
    """Each row's refit as an index into `paths.REFITS`."""


def arm_cube(*, arm: str, seeds: tuple[int, ...], space: RowSpace) -> Cube:
    """Return an arm's cube, reading one table at a time.

    Args:
        arm: The arm's name.
        seeds: The seeds whose tables are read.
        space: The row space that each table must cover exactly once.

    Returns:
        The arm's cube.

    Raises:
        AssertionError: If a seed does not cover every row of the row space exactly once.
    """
    values = np.zeros((space.keys.height, len(common.QUANTILES), len(seeds)), dtype=np.float32)
    unit = np.full(space.keys.height, np.nan)
    refit = np.full(space.keys.height, -1, dtype=np.int8)
    seen = np.zeros(len(seeds), dtype=int)
    refit_index = {r: i for i, r in enumerate(paths.REFITS)}
    for path in table_files(arm=arm, seeds=seeds):
        table = read_table(path).join(space.keys, on=KEYS, how="inner")
        seed = int(table["seed"].unique().item())
        column = seeds.index(seed)
        rows = table["row"].to_numpy()
        values[rows, :, column] = table.select(common.QUANTILES).to_numpy()
        seen[column] += table.height
        if column == 0:
            stamp = datetime.strptime(path.stem.split("_seed=")[0], "refit=%Y-%m-%d").replace(
                tzinfo=paths.HEADLINE_END.tzinfo
            )
            refit[rows] = refit_index[stamp]
            if "unit_mw" in table.columns:
                unit[rows] = table["unit_mw"].to_numpy()
    if (seen != space.keys.height).any():
        msg = f"arm {arm}: a seed does not cover every row once: {seen.tolist()}"
        raise AssertionError(msg)
    return Cube(arm=arm, seeds=seeds, values=values, unit=unit, refit=refit)


def served(*, cube: Cube, weights: np.ndarray, zero: np.ndarray) -> np.ndarray:
    """Return the served forecast (rows, levels) in MW for seed weights that sum to 1."""
    out = np.sort(cube.values @ weights.astype(np.float32), axis=1).astype(np.float64)
    out[zero] = 0.0
    return out


def series_ids(*, arm: str) -> dict[str, int]:
    """Return the fit tables' `series` name of each farm, mapped to its `time_series_id`."""
    table = pl.read_parquet(
        paths.table_path(arm=arm, refit=paths.REFITS[0], seed=100),
        columns=["series", "time_series_id"],
    ).unique()
    return {str(s): int(i) for s, i in table.iter_rows()}


def real_loss_months() -> pl.DataFrame:
    """Return each farm-month's neighbour ratio, its normal ratio, and whether it shows a loss.

    A farm-month's share is the mean, over the daylight half-hours (sun above the horizon at the
    half-hour's midpoint) with an observation, of cleaned power over the stored effective capacity.
    Its ratio is that share over the mean of the other five farms' shares in the same month. The
    farm's normal ratio is the median of its ratios over 2023-11 to 2025-10, and a headline month
    (2025-11 to 2026-06) shows a real loss when its ratio is below 0.9 times the normal ratio.
    """
    sites = pv_sites().select(pl.col("time_series_id").cast(pl.Int8), "effective_capacity_mw")
    ids = sites["time_series_id"].to_list()
    power = (
        scan_power()
        .filter(
            pl.col("time_series_id").is_in(ids)
            & (pl.col("time") >= LOSS_HISTORY_START)
            & (pl.col("time") < paths.HEADLINE_END)
        )
        .select(pl.col("time_series_id").cast(pl.Int8), valid_time="time", power="power")
        .collect()
        .join(sites, on="time_series_id")
        .with_columns(share=pl.col("power") / pl.col("effective_capacity_mw"))
        .filter(pl.col("share").is_finite())
    )
    daylight = power.filter(~pl.Series(e742_export.night_mask(frame=power)))
    monthly = daylight.group_by(
        "time_series_id",
        month=(pl.col("valid_time") - pl.duration(minutes=15)).dt.strftime("%Y-%m"),
    ).agg(share=pl.col("share").mean())
    totals = monthly.group_by("month").agg(total=pl.col("share").sum(), farms=pl.len())
    ratio = (
        monthly.join(totals, on="month")
        .filter(pl.col("farms") == len(ids))
        .with_columns(
            ratio=pl.col("share") / ((pl.col("total") - pl.col("share")) / (len(ids) - 1))
        )
    )
    history_end = paths.FIRST_ORIGIN.strftime("%Y-%m")
    normal = (
        ratio.filter(pl.col("month") < history_end)
        .group_by("time_series_id")
        .agg(normal=pl.col("ratio").median(), history_months=pl.len())
    )
    return (
        ratio.filter(pl.col("month") >= history_end)
        .join(normal, on="time_series_id", how="left")
        .with_columns(loss=pl.col("ratio") < LOSS_RATIO * pl.col("normal"))
        .select("time_series_id", "month", "share", "ratio", "normal", "history_months", "loss")
        .sort("time_series_id", "month")
    )
