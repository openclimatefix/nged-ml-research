r"""Score the release of the "Solar farm neural net v1" bundle on the December 2026 forecast runs.

The release forecast is the five-seed mean of the V-clean calibrator (seeds 8070 to 8074) applied to
the ten-seed mean of arm A2, each seed and each mean capped at 1.025 times `power_scale_mw`
(`new_mw`) and sorted. The calibrator is applied to the half-hours with the sun above the horizon
(R0); the other half-hours get zero quantiles. The December check scores the release once, after
every gate has passed, exactly as the plan's `decision_rule` defines it: the pre-registered set is
the runs of 2026-11-28 onward, valid from 2026-12-01 on. The run of 2026-11-27 is added in a second,
labelled "not pre-registered" check.

Files this script reads (all read-only, except the outputs under `SCORE_DIR` and `CHART_DIR`):

- `A2_RELEASE_TABLE_PATHS`: two tables of the release A2's 13-level forecasts, with the layout of
  experiment 807's `a2_levels` tables: the columns `time_series_id` (Int8), `init_time`, `time`,
  `new_mw`, `mean_mw`, and `q01`, `q02`, `q05`, `q10`, `q20`, `q35`, `q50`, `q65`, `q80`, `q90`,
  `q95`, `q98`, `q99` (MW; the ten-seed mean, capped and sorted). It holds every run from
  2026-11-27 (needed only for the run labelled not pre-registered) to the last December run.
- `ens_extended_path(site)` (experiment 808) for the runs before 2026-12-01 and
  `december_input_path(site)` for the runs from 2026-12-01: tables with the columns
  `time_series_id`, `init_time`, `time`, `ghi_sd`, `temp_sd`, `wind_sd`, `pl_sd`, and
  `elevation_deg` (experiment 808's `ens_extended` layout).
- `release_calibrator.CALIBRATOR_DIR`: the five seeds that `e00812_calibrator_release.py` wrote.
- `a2_loss_path(seed)`: the loss history of one release A2 seed (`train`, `stop`, `best_epoch`).
- `GATES_PATH`: `gates.json`, a flat object from each gate name in `REQUIRED_GATES` to true or
  false. A missing or false gate makes the verdict `invalid`, and nothing is scored.

The observed power is `observed_power()` of experiment 788, the cleaned power over the stored
effective capacity that experiment 807's rows use. A half-hour with no observed power is not
scored, and the 348-hour-horizon filter of experiment 807 is not applied, because the December
check scores each valid time that is observed.

    PYTHONPATH=<as for e00812_calibrator_release.py> OMP_NUM_THREADS=1 \
        taskset -c 20-23 .venv/bin/python e00812_scores.py [--no-figures] [--again]
"""

import argparse
import importlib
import json
import re
import subprocess
import sys
import textwrap
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import altair as alt
import e00812_calibrator_release as release
import e00812_common as common
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
SPREAD_COLUMNS: Final[tuple[str, ...]] = ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")
A2_RELEASE_TABLE_PATHS: Final[tuple[Path, ...]] = (
    common.A2_DIR / "levels" / "refit=2026-12-01_pre_december.parquet",
    common.A2_DIR / "levels" / "refit=2026-12-01_december.parquet",
)
"""The release A2's 13-level table (see the module docstring for its columns)."""
GATES_PATH: Final[Path] = common.DATA_DIR / "gates.json"
REQUIRED_GATES: Final[tuple[str, ...]] = (
    "refit_gate",
    "readout_gate",
    "calibrator_gate",
    "overlap_gate",
    "climatology_gate",
    "fixture_gate",
    "leakage_gate",
)
"""The gates that must be true before the December check scores anything."""
CHECK_PATH: Final[Path] = common.SCORE_DIR / "december_check.json"
FARM_ORDER_PATH: Final[Path] = common.FARM_ORDER_PATH
"""The private order of the anonymous farm labels, drawn once from operating-system entropy."""
FARM_LABEL: Final[re.Pattern[str]] = re.compile(r"Farm [1-9]")

RUN_FIRST_PREREGISTERED: Final[datetime] = datetime(2026, 11, 28, tzinfo=UTC)
RUN_NOT_PREREGISTERED: Final[datetime] = datetime(2026, 11, 27, tzinfo=UTC)
VALID_FIRST: Final[datetime] = common.REFIT
HALF_HOUR_SECONDS: Final[int] = 1800

INSIDE_RANGE: Final[tuple[float, float]] = (85.0, 95.0)
SHARE_LIMIT: Final[float] = 1.5
TOO_WIDE: Final[float] = 97.0
MIN_DISTINCT_DAYS: Final[int] = 10
MIN_FARMS_WITH_POWER: Final[int] = 4
MIN_POWER_SHARE: Final[float] = 0.5
BOOTSTRAP_RESAMPLES: Final[int] = 5_000
BOOTSTRAP_SEED: Final[int] = 812
BOOTSTRAP_LEVEL: Final[float] = 0.95

LEAD_BANDS: Final[tuple[tuple[str, float, float], ...]] = (
    ("0-24 h", 0.0, 24.0),
    ("24-72 h", 24.0, 72.0),
    ("72-168 h", 72.0, 168.0),
    ("168-348 h", 168.0, 348.0),
)
"""Lead bands in hours, each `(label, low, high]` of the valid end label minus the run's start."""
METRICS: Final[tuple[str, ...]] = (
    "inside90",
    "below01",
    "below05",
    "above95",
    "above99",
    "at_cap",
    "crps",
    "abs",
    "width",
    "gap",
)
"""Per-row statistics: shares are in percent, the others in points of stored effective capacity."""
METRIC_TITLES: Final[dict[str, str]] = {
    "inside90": "inside the 5% to 95% band (%)",
    "below01": "below q01 (%)",
    "below05": "below q05 (%)",
    "above95": "above q95 (%)",
    "above99": "above q99 (%)",
    "at_cap": "q99 at or above the cap, so the cap binds on at least one level (%)",
    "crps": "daylight CRPS (points of capacity)",
    "abs": "median MAE (points of capacity)",
    "width": "mean band width, q05 to q95 (points)",
    "gap": "median minus mean forecast (points)",
}
BACKTEST_807: Final[tuple[tuple[str, str, float], ...]] = (
    ("Experiment 807's V-clean back-test, origin month 2026-09", "inside90 (%)", 92.6),
    ("Experiment 807's V-clean back-test, origin month 2026-10", "inside90 (%)", 88.9),
    ("Experiment 807's V-clean back-test, origin month 2026-11", "inside90 (%)", 89.0),
    ("Experiment 807's V-clean back-test, origin month 2026-11", "above q99 (%)", 1.65),
    ("Experiment 807's V-clean main block, 14 origin months", "inside90 (%)", 89.7),
    ("Experiment 807's V-clean main block, 14 origin months", "inside90, lower end (%)", 89.0),
    ("Experiment 807's V-clean main block, 14 origin months", "inside90, upper end (%)", 90.5),
    ("Experiment 807's V-clean main block, 14 origin months", "above q99 (%)", 0.58),
    ("Experiment 807's V-clean main block, 14 origin months", "below q05 (%)", 7.1),
)
"""The only numbers of experiment 807 that the plan quotes, with their labels."""

type VerdictName = Literal[
    "invalid",
    "inconclusive",
    "supported",
    "partly supported",
    "not supported",
    "inconclusive (too wide)",
]


def a2_loss_path(*, seed: int) -> Path:
    """Return the loss-history file of one release A2 seed.

    The file is the one of the release refit (`refit=2026-12-01`), not the one of the gate fit
    (`refit=2026-11-01`), which holds the same seeds.

    Args:
        seed: The seed of the release A2 run.

    Returns:
        The path of the loss-history file.

    Raises:
        FileNotFoundError: If no such file exists.
    """
    found = sorted(common.A2_DIR.rglob(f"*refit={common.REFIT:%Y-%m-%d}_seed={seed}.json"))
    if not found:
        msg = f"no release loss history for A2 seed {seed} under {common.A2_DIR}"
        raise FileNotFoundError(msg)
    return found[0]


def ens_extended_path(*, site: str) -> Path:
    """Return experiment 808's extended ensemble table of one farm."""
    return common.EXPERIMENT_DIRS[808] / "ens_extended" / f"{site}.parquet"


def december_input_path(*, site: str) -> Path:
    """Return the December-input table of one farm (written by `e00812_december_inputs.py`)."""
    return common.DECEMBER_DIR / f"{site}.parquet"


# ---------------------------------------------------------------------------------------------
# Anonymous labels.
# ---------------------------------------------------------------------------------------------


def farm_labels(*, time_series_ids: list[int], path: Path = FARM_ORDER_PATH) -> dict[int, str]:
    """Return the anonymous label of each farm, in a private order that is drawn once.

    The order is drawn from the operating system's entropy the first time and stored under
    `SCORE_DIR`, so the labels are fixed for every later run and cannot be recomputed from a seed
    in the repository.

    Args:
        time_series_ids: The farms' identifiers.
        path: Where the private order is stored.

    Returns:
        A map from identifier to "Farm 1", "Farm 2", and so on.
    """
    order = common.farm_label_order(time_series_ids=time_series_ids, path=path)
    labels = {farm: f"Farm {rank + 1}" for rank, farm in enumerate(order)}
    check_labels(labels=labels)
    return labels


def check_labels(*, labels: dict[int, str]) -> None:
    """Raise unless every label is "Farm" and a number, and no two farms share a label.

    Args:
        labels: The farm label of each farm, by farm number.

    Raises:
        ValueError: If a label has any other form or two farms share one.
    """
    values = list(labels.values())
    bad = [v for v in values if not FARM_LABEL.fullmatch(v)]
    if bad or len(set(values)) != len(values):
        msg = "farm labels must be unique and of the form 'Farm <number>'"
        raise ValueError(msg)


# ---------------------------------------------------------------------------------------------
# The rows.
# ---------------------------------------------------------------------------------------------


def lead_band_expression() -> pl.Expr:
    """Return an expression naming the lead band of each row from `lead_hours`."""
    chain = pl.when(pl.lit(value=False)).then(pl.lit(""))
    for label, low, high in LEAD_BANDS:
        chain = chain.when((pl.col("lead_hours") > low) & (pl.col("lead_hours") <= high)).then(
            pl.lit(label)
        )
    return chain.otherwise(pl.lit("other"))


def assemble_rows(
    *,
    a2: pl.DataFrame,
    side: pl.DataFrame,
    capacity: pl.DataFrame,
    observed: pl.DataFrame,
) -> pl.DataFrame:
    """Join the release A2 forecasts, the spreads and elevation, the capacity, and the power.

    Every half-hour of `side` within the model's last lead (347.5 hours) is kept. The A2 columns
    are null at night. Each daylight half-hour (apparent elevation above 0 degrees, the set R0) must
    have an A2 row.

    Args:
        a2: The release A2 table (see the module docstring).
        side: The four spreads and `elevation_deg` of every half-hour of every run.
        capacity: `time_series_id` (Int8) and `cap_mw`, the stored effective capacity.
        observed: `time_series_id`, `time`, and `actual` (power over the stored capacity).

    Returns:
        One row per half-hour, with `daylight`, `lead_hours`, `actual` (null if not observed), and
        the three cloud columns that experiment 807's `feature_frame` selects (null, and 0.0 for
        the presence flag, because V-clean reads no cloud input).

    Raises:
        ValueError: If a daylight half-hour has no A2 row.
    """
    frame = (
        side.with_columns(
            lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0,
            daylight=pl.col("elevation_deg") > common.CALIBRATOR_MIN_ELEVATION_DEG,
        )
        .filter(pl.col("lead_hours") <= common.MODEL_LAST_LEAD_HOURS)
        .join(capacity, on="time_series_id", how="left", validate="m:1")
        .join(a2, on=KEYS, how="left", validate="1:1")
        .join(observed, on=["time_series_id", "time"], how="left", validate="m:1")
    )
    lacking = frame.filter(pl.col("daylight") & pl.col("q50").is_null()).height
    if lacking:
        msg = f"{lacking} daylight half-hours of the scored runs have no release A2 forecast"
        raise ValueError(msg)
    return frame.with_columns(
        tcc_mean=pl.lit(None, dtype=pl.Float64),
        tcc_sd=pl.lit(None, dtype=pl.Float64),
        has_tcc=pl.lit(0.0),
    ).sort(KEYS)


def scoring_rows(*, rows: pl.DataFrame, first_run: datetime) -> pl.DataFrame:
    """Return the scored rows: daylight, observed, valid from 2026-12-01, from `first_run` on.

    Args:
        rows: The output of `assemble_rows`.
        first_run: The first run included (2026-11-28 for the pre-registered set).

    Returns:
        The rows with the sun above the horizon, an observed power, `time >= VALID_FIRST`, and
        `init_time >= first_run`.
    """
    return rows.filter(
        pl.col("daylight")
        & pl.col("actual").is_not_null()
        & (pl.col("time") >= VALID_FIRST)
        & (pl.col("init_time") >= first_run)
    )


def farms_with_power(*, observed: pl.DataFrame, first: datetime = VALID_FIRST) -> pl.DataFrame:
    """Return each farm's share of the half-hours from `first` to the end of the stored power.

    Args:
        observed: `time_series_id`, `time`, and `actual`.
        first: The first half-hour counted.

    Returns:
        `time_series_id`, `half_hours_observed`, `half_hours_expected`, and `share`. The expected
        count runs from `first` to the latest observed time of any farm.
    """
    december = observed.filter(pl.col("time") >= first)
    if december.height == 0:
        return pl.DataFrame(
            schema={
                "time_series_id": pl.Int8,
                "half_hours_observed": pl.UInt32,
                "half_hours_expected": pl.Int64,
                "share": pl.Float64,
            }
        )
    last = december["time"].max()
    if not isinstance(last, datetime):
        msg = "the observed times are not datetimes"
        raise TypeError(msg)
    expected = int((last - first).total_seconds() // HALF_HOUR_SECONDS) + 1
    return (
        december.group_by("time_series_id")
        .agg(half_hours_observed=pl.col("time").n_unique())
        .with_columns(
            half_hours_expected=pl.lit(expected), share=pl.col("half_hours_observed") / expected
        )
        .sort("time_series_id")
    )


# ---------------------------------------------------------------------------------------------
# The release forecast.
# ---------------------------------------------------------------------------------------------


def calibrated_table(
    *, rows: pl.DataFrame, fitted_seeds: list[release.Fitted807], modules: release.Modules807
) -> pl.DataFrame:
    """Return the release forecast of every half-hour of `rows`.

    The daylight rows get the five-seed mean of the calibrator (each seed capped at 1.025 times
    `new_mw`, the mean capped again, then sorted); the other rows get zero quantiles and a zero
    mean, as experiment 668's night clamp does.

    Args:
        rows: The output of `assemble_rows` (or a subset of it).
        fitted_seeds: The five calibrator seeds, as `release.load_seed` returns them.
        modules: The imported experiment 807 modules.

    Returns:
        The keys, `new_mw`, `mean_mw`, and the 13 quantile columns in MW.
    """
    names = tuple(modules.common.QUANTILES)
    clip = modules.common.CLIP_FACTOR
    columns = modules.rows.columns_for(use_month=True, cloud=False)
    day = rows.filter(pl.col("daylight"))
    x, base, _y, hi = modules.fit.design(frame=day, columns=columns, clip_factor=clip)
    nm = day["new_mw"].to_numpy().astype(np.float64)
    tables = []
    for fitted in fitted_seeds:
        quantiles, _crossing, _scale = modules.calibrator.predict(
            fitted=fitted, x=x, base=base, hi=hi
        )
        tables.append(np.minimum(quantiles * nm[:, None], (clip * nm)[:, None]))
    average = np.minimum(np.sort(np.mean(tables, axis=0), axis=1), (clip * nm)[:, None])
    mean_mw = np.clip(
        day["mean_mw"].to_numpy() - day["q50"].to_numpy() + average[:, modules.common.MEDIAN_INDEX],
        0.0,
        clip * nm,
    )
    served_day = day.select(*KEYS, "new_mw").with_columns(
        mean_mw=pl.Series(mean_mw), **{q: pl.Series(average[:, i]) for i, q in enumerate(names)}
    )
    night = (
        rows.filter(~pl.col("daylight"))
        .select(*KEYS, "new_mw")
        .with_columns(mean_mw=pl.lit(0.0), **{q: pl.lit(0.0) for q in names})
    )
    return pl.concat([served_day, night]).sort(KEYS)


def row_statistics(
    *, rows: pl.DataFrame, served: pl.DataFrame, modules: release.Modules807
) -> pl.DataFrame:
    """Return the per-row statistics of the release on the scored rows.

    Experiment 807's `arm_statistics` gives the CRPS, the median's absolute error, the inside share,
    the band width, the share above q99, the share below q05, and the median minus the mean (all
    with its own clipping and units: points of stored effective capacity). The shares below q01 and
    above q95, and the share with q99 at or above the cap (the levels are sorted, so the cap then
    binds on at least one level), use the same clipped quantiles.

    Args:
        rows: Scored rows from `scoring_rows`.
        served: The release forecast, from `calibrated_table`.
        modules: The imported experiment 807 modules.

    Returns:
        One row per scored row, with the keys, the `METRICS` columns, `lead_hours`, `lead_band`,
        `day` (the valid date), `origin_month`, and `farm` (the identifier, to be replaced by a
        label before anything is printed).
    """
    base = modules.stats.arm_statistics(
        rows=rows.select(*KEYS, "cap_mw", "actual"), served=served
    ).select(*KEYS, "inside90", "below05", "above99", "crps", "abs", "width", "gap")
    clipped = modules.stats.clipped
    clip = modules.common.CLIP_FACTOR
    y = 100.0 * pl.col("actual")
    extras = (
        rows.select(*KEYS, "cap_mw", "actual", "lead_hours")
        .join(served, on=KEYS, how="left", validate="1:1")
        .select(
            *KEYS,
            "lead_hours",
            below01=(y < clipped(name="q01", clip="prod")).cast(pl.Float64) * 100.0,
            above95=(y > clipped(name="q95", clip="prod")).cast(pl.Float64) * 100.0,
            at_cap=(pl.col("q99") >= clip * pl.col("new_mw") * (1.0 - 1e-9)).cast(pl.Float64)
            * 100.0,
        )
    )
    return (
        base.join(extras, on=KEYS, how="left", validate="1:1")
        .with_columns(
            farm=pl.col("time_series_id"),
            day=pl.col("time").dt.date(),
            origin_month=pl.col("init_time").dt.strftime("%Y-%m"),
            lead_band=lead_band_expression(),
        )
        .sort(KEYS)
    )


# ---------------------------------------------------------------------------------------------
# Summaries, the bootstrap, and the verdict.
# ---------------------------------------------------------------------------------------------


def summarise(*, stats: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Return the mean of every metric, the row count, and the distinct valid days, by group.

    Args:
        stats: The output of `row_statistics`.
        by: The grouping columns; an empty list pools every row.

    Returns:
        One row per group (one row for a pooled summary).
    """
    aggregates = [
        pl.len().alias("rows"),
        pl.col("day").n_unique().alias("days"),
        *(pl.col(c).mean().alias(c) for c in METRICS),
    ]
    if not by:
        return stats.select(*aggregates)
    return stats.group_by(by).agg(*aggregates).sort(by)


@dataclass(frozen=True)
class Bootstrap:
    """A day-block bootstrap result.

    Attributes:
        blocks: The number of blocks (distinct valid days).
        intervals: For each metric, the lower and upper end of the interval.
        level: The interval's coverage, 0.95 for a 95% interval.
    """

    blocks: int
    intervals: dict[str, tuple[float, float]]
    level: float


def day_block_bootstrap(
    *,
    stats: pl.DataFrame,
    columns: tuple[str, ...] = METRICS,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> Bootstrap:
    """Return a day-block bootstrap interval of each pooled mean.

    A block is one valid date. Each resample draws as many blocks as there are, with replacement,
    and pools their rows (the mean of a metric over the drawn blocks' rows).

    Args:
        stats: The output of `row_statistics`, with `day`.
        columns: The metrics to interval.
        resamples: The number of resamples.
        seed: The random seed.
        level: The interval's coverage.

    Returns:
        The number of blocks and each metric's percentile interval.

    Raises:
        ValueError: If `stats` has no rows.
    """
    if stats.height == 0:
        msg = "cannot bootstrap an empty frame"
        raise ValueError(msg)
    per_day = (
        stats.group_by("day").agg(n=pl.len(), **{c: pl.col(c).sum() for c in columns}).sort("day")
    )
    counts = per_day["n"].to_numpy().astype(np.float64)
    sums = per_day.select(list(columns)).to_numpy().astype(np.float64)
    blocks = per_day.height
    draws = np.random.default_rng(seed).integers(0, blocks, size=(resamples, blocks))
    totals = sums[draws].sum(axis=1)
    pooled = totals / counts[draws].sum(axis=1)[:, None]
    tail = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(pooled, [tail, 100.0 - tail], axis=0)
    return Bootstrap(
        blocks=blocks,
        intervals={c: (float(low[i]), float(high[i])) for i, c in enumerate(columns)},
        level=level,
    )


@dataclass(frozen=True)
class Evidence:
    """What the December check found, as the verdict map reads it.

    Attributes:
        distinct_days: The number of distinct valid days among the scored rows.
        farms_with_power: The farms with observed power for at least half their December
            half-hours.
        inside90: The pooled share inside the 5% to 95% band, in percent.
        above99: The pooled share above q99, in percent.
        below01: The pooled share below q01, in percent.
    """

    distinct_days: int
    farms_with_power: int
    inside90: float
    above99: float
    below01: float


def verdict(*, gates_passed: bool, evidence: Evidence) -> VerdictName:
    """Return the plan's verdict, in the order the decision rule gives.

    Order: `invalid` if a gate failed; `inconclusive` if there are fewer than 10 distinct valid
    days or fewer than 4 farms with observed power for at least half their December half-hours;
    `supported` if inside90 is from 85% to 95% (inclusive) and each tail share is at most 1.5%;
    `partly supported` if both tail shares are within the limit and inside90 is above 95% and at
    most 97%; `not supported` if inside90 is below 85% or a tail share is above 1.5%;
    `inconclusive (too wide)` if inside90 is above 97%.

    Args:
        gates_passed: True if every gate and leakage check passed.
        evidence: The December check's pooled numbers.

    Returns:
        One of the six verdict names.
    """
    if not gates_passed:
        return "invalid"
    if (
        evidence.distinct_days < MIN_DISTINCT_DAYS
        or evidence.farms_with_power < MIN_FARMS_WITH_POWER
    ):
        return "inconclusive"
    tails_ok = evidence.above99 <= SHARE_LIMIT and evidence.below01 <= SHARE_LIMIT
    low, high = INSIDE_RANGE
    if low <= evidence.inside90 <= high and tails_ok:
        return "supported"
    if tails_ok and high < evidence.inside90 <= TOO_WIDE:
        return "partly supported"
    if evidence.inside90 < low or not tails_ok:
        return "not supported"
    return "inconclusive (too wide)"


type AuditState = Literal["fired", "not fired", "not evaluable here"]

AUDIT_NOT_EVALUABLE: Final[tuple[str, ...]] = (
    "5. a nested arm beats the arm that contains it, or a control moves the score",
    "6. a headline interval is more than twice or under half as wide as a sister experiment's",
    "7. a later experiment's design depends on this result",
)
"""Audit triggers that need an arm, a sister experiment, or a later design, which the December
check does not have."""


def leave_one_farm_out(*, stats: pl.DataFrame, farms_with_power: int) -> dict[int, VerdictName]:
    """Return the verdict after each farm is left out of the pooled rows in turn.

    The count of farms with power stays at `farms_with_power`, because it is a data floor and not
    a score.

    Args:
        stats: The pre-registered rows' statistics (`farm` holds the identifier).
        farms_with_power: The number of farms with observed power for enough half-hours.

    Returns:
        The verdict of each farm left out, by farm identifier.
    """
    out: dict[int, VerdictName] = {}
    for farm in sorted(stats["farm"].unique().to_list()):
        pooled = summarise(stats=stats.filter(pl.col("farm") != farm), by=[]).row(0, named=True)
        out[farm] = verdict(
            gates_passed=True,
            evidence=Evidence(
                distinct_days=int(pooled["days"]),
                farms_with_power=farms_with_power,
                inside90=float(pooled["inside90"]),
                above99=float(pooled["above99"]),
                below01=float(pooled["below01"]),
            ),
        )
    return out


def audit_triggers(
    *,
    gates_passed: bool,
    outcome: VerdictName,
    prereg: pl.DataFrame,
    extra: pl.DataFrame,
    farms_with_power: int,
) -> dict[str, AuditState]:
    """Return which of the seven audit triggers of the ml-experiment skill fired.

    Triggers 1 to 4 are evaluated from the December check's numbers. Trigger 3 compares the
    pre-registered rows with the same rows plus the run of 2026-11-27: the change of the mean
    daylight CRPS (a quantile score) and the change of the median's mean absolute error point in
    different directions. Triggers 5 to 7 need an arm, a sister experiment, or a later design that
    this check does not have, so they read "not evaluable here".

    Args:
        gates_passed: True if every gate and leakage check passed.
        outcome: The verdict.
        prereg: The pre-registered rows' statistics.
        extra: The statistics of the rows with the run of 2026-11-27 added.
        farms_with_power: The number of farms with observed power for enough half-hours.

    Returns:
        The state of each trigger, by its description.
    """
    states: dict[str, AuditState] = {}
    states["1. a control (gate or leakage check) fails"] = "not fired" if gates_passed else "fired"
    states["2. the verdict contradicts the pre-registered prediction"] = (
        "fired" if outcome == "not supported" else "not fired"
    )
    base = summarise(stats=prereg, by=[]).row(0, named=True)
    more = summarise(stats=extra, by=[]).row(0, named=True)
    crps_change = float(more["crps"]) - float(base["crps"])
    median_change = float(more["abs"]) - float(base["abs"])
    states["3. the CRPS and the median's error change in different directions"] = (
        "fired" if crps_change * median_change < 0.0 else "not fired"
    )
    flips = [
        farm
        for farm, left_out in leave_one_farm_out(
            stats=prereg, farms_with_power=farms_with_power
        ).items()
        if left_out != outcome
    ]
    states["4. leaving one farm out flips the verdict"] = "fired" if flips else "not fired"
    for name in AUDIT_NOT_EVALUABLE:
        states[name] = "not evaluable here"
    return states


def report_audit_triggers(
    *, outcome: VerdictName, prereg: pl.DataFrame, extra: pl.DataFrame, farms_with_power: int
) -> dict[str, AuditState]:
    """Print which audit triggers fired, and return them for the JSON record."""
    triggers = audit_triggers(
        gates_passed=True,
        outcome=outcome,
        prereg=prereg,
        extra=extra,
        farms_with_power=farms_with_power,
    )
    print("\n== Audit triggers (ml-experiment skill, 'Audit before merge') ==", flush=True)
    for name, state in triggers.items():
        print(f"  {name}: {state}", flush=True)
    return triggers


def read_gates(*, path: Path = GATES_PATH) -> dict[str, bool]:
    """Return each required gate's state; a missing gate or file counts as failed."""
    recorded = json.loads(path.read_text()) if path.exists() else {}
    return {name: bool(recorded.get(name, False)) for name in REQUIRED_GATES}


def leakage_checks(*, summary: Mapping[str, object], seeds: int) -> dict[str, bool]:
    """Return the leakage checks that the calibrator's own summary supports.

    Args:
        summary: `release_summary.json` of `e00812_calibrator_release.py`.
        seeds: The number of seed files found.

    Returns:
        Whether the calibrator's last training and stopping valid time are before the cut-off, the
        last run before the refit, and all five seeds exist.
    """
    out = {"seeds_present": seeds == common.CALIBRATOR_SEEDS}
    for split in ("train", "stop"):
        valid = str(summary.get(f"{split}_last_valid_time", "none"))
        run = str(summary.get(f"{split}_last_init_time", "none"))
        out[f"{split}_valid_before_cutoff"] = valid == "none" or (
            datetime.fromisoformat(valid) < common.CUTOFF
        )
        out[f"{split}_run_before_refit"] = run == "none" or (
            datetime.fromisoformat(run) < common.REFIT
        )
    return out


# ---------------------------------------------------------------------------------------------
# Printing.
# ---------------------------------------------------------------------------------------------


def show(*, frame: pl.DataFrame) -> str:
    """Return a frame as text with rounded floats and no row limit."""
    rounded = frame.with_columns(pl.col(pl.Float64).round(3))
    with pl.Config(tbl_rows=200, tbl_cols=40, tbl_width_chars=200, fmt_str_lengths=60):
        return str(rounded)


def labelled(*, stats: pl.DataFrame, labels: dict[int, str]) -> pl.DataFrame:
    """Return `stats` with `farm` replaced by its anonymous label and the identifier dropped."""
    return stats.with_columns(
        farm=pl.col("time_series_id").replace_strict(labels, return_dtype=pl.String)
    ).drop("time_series_id")


def pooled_report(*, title: str, stats: pl.DataFrame, boot: Bootstrap) -> dict[str, object]:
    """Print the pooled numbers and their intervals of one row set, and return them.

    Args:
        title: The set's name.
        stats: The set's per-row statistics.
        boot: The day-block bootstrap of the set.

    Returns:
        The pooled summary and intervals, for the JSON record.
    """
    pooled = summarise(stats=stats, by=[]).row(0, named=True)
    print(f"\n== {title} ==", flush=True)
    print(
        f"rows {pooled['rows']:,}; distinct valid days {pooled['days']}; "
        f"runs {stats['init_time'].n_unique()}; farms {stats['farm'].n_unique()}; "
        f"day blocks {boot.blocks}",
        flush=True,
    )
    table = pl.DataFrame(
        {
            "metric": [METRIC_TITLES[c] for c in METRICS],
            "value": [float(pooled[c]) for c in METRICS],
            f"{boot.level:.0%} lower": [boot.intervals[c][0] for c in METRICS],
            f"{boot.level:.0%} upper": [boot.intervals[c][1] for c in METRICS],
        }
    )
    print(show(frame=table), flush=True)
    return {
        "rows": int(pooled["rows"]),
        "days": int(pooled["days"]),
        "blocks": boot.blocks,
        "values": {c: float(pooled[c]) for c in METRICS},
        "intervals": {c: list(boot.intervals[c]) for c in METRICS},
    }


def breakdown_report(*, name: str, stats: pl.DataFrame, by: list[str]) -> list[dict[str, object]]:
    """Print the metrics by group (a month, an anonymous farm, or a lead band), and return them."""
    table = summarise(stats=stats, by=by)
    print(f"\n== By {name} ==", flush=True)
    print(show(frame=table), flush=True)
    return table.to_dicts()


def backtest_table() -> pl.DataFrame:
    """Return experiment 807's published back-test numbers that the plan quotes."""
    return pl.DataFrame(
        {
            "source": [row[0] for row in BACKTEST_807],
            "statistic": [row[1] for row in BACKTEST_807],
            "value": [row[2] for row in BACKTEST_807],
        }
    )


# ---------------------------------------------------------------------------------------------
# Charts.
# ---------------------------------------------------------------------------------------------

CONTENT_WIDTH_PX: Final[int] = 680
PLOT_WIDTH_PX: Final[int] = 600
PANEL_HEIGHT_PX: Final[int] = 170
SERIES_COLOUR: Final[str] = ocf.DATA_BLUE
MEDIAN_COLOUR: Final[str] = ocf.BRAND_ORANGE
BAND_COLOUR: Final[str] = ocf.BRAND_ORANGE
BAND_OPACITY: Final[float] = 0.25
OBSERVED_COLOUR: Final[str] = ocf.BLACK_1
REFERENCE_COLOUR: Final[str] = ocf.GREY_1
STORED_EPOCH_COLOUR: Final[str] = ocf.BRAND_ORANGE
LINE_WIDTH: Final[float] = 2.0
DASH: Final[tuple[int, int]] = (6, 4)
DOT_SIZE: Final[int] = 24
KEY_GLYPH_PX: Final[int] = 26
KEY_GAP_PX: Final[int] = 18
KEY_CHAR_PX: Final[float] = 6.4
KEY_ROW_PX: Final[int] = 22
KEY_FONT_PX: Final[int] = 12
FORECAST_Y_TITLE: Final[str] = "Power (% of stored effective capacity)"
PANEL_TITLE_PX: Final[int] = 13
PANEL_SPACING_PX: Final[int] = 36
TITLE_CHARACTERS: Final[int] = 100

type GlyphKind = Literal["line", "dashed", "dot", "diamond", "swatch"]


@dataclass(frozen=True)
class Glyph:
    """One legend entry of a key: a short sample of a mark and its label.

    Attributes:
        kind: The mark's shape (a line, a dashed line, a dot, a diamond, or a shaded swatch).
        colour: The mark's colour.
        label: The text beside the sample.
        opacity: The swatch's opacity.
    """

    kind: GlyphKind
    colour: str
    label: str
    opacity: float = 1.0


def key_chart(*, glyphs: list[Glyph]) -> alt.LayerChart | alt.FacetChart:
    """Return a key: each glyph drawn from the same constants as the mark it explains.

    Entries are laid left to right and wrap onto a new row at the plot's width.

    Args:
        glyphs: The legend entries.

    Returns:
        A layered chart of the glyphs and their labels, `PLOT_WIDTH_PX` wide.
    """
    rows: list[dict[str, object]] = []
    x, line = 0.0, 0
    for index, glyph in enumerate(glyphs):
        need = KEY_GLYPH_PX + 6 + len(glyph.label) * KEY_CHAR_PX
        if x > 0 and x + need > PLOT_WIDTH_PX:
            x, line = 0.0, line + 1
        rows.append(
            {
                "i": index,
                "kind": glyph.kind,
                "x0": x,
                "x1": x + KEY_GLYPH_PX,
                "xm": x + KEY_GLYPH_PX / 2.0,
                "tx": x + KEY_GLYPH_PX + 6,
                "y": line + 0.5,
                "colour": glyph.colour,
                "label": glyph.label,
                "opacity": glyph.opacity,
            }
        )
        x += need + KEY_GAP_PX
    n_lines = line + 1
    frame = pl.DataFrame(rows)
    x_scale = alt.Scale(domain=[0, PLOT_WIDTH_PX], nice=False, zero=False)
    y_scale = alt.Scale(domain=[n_lines, 0], nice=False, zero=False)
    colour = alt.Color("colour:N", scale=None, legend=None)

    def px(name: str) -> alt.X:
        return alt.X(f"{name}:Q", scale=x_scale, axis=None)

    y_axis = alt.Y("y:Q", scale=y_scale, axis=None)
    layers: list[alt.Chart] = []
    for kind, dash in (("line", [1, 0]), ("dashed", list(DASH))):
        part = frame.filter(pl.col("kind") == kind)
        if part.height:
            ends = pl.concat(
                [
                    part.select("i", "y", "colour", x="x0"),
                    part.select("i", "y", "colour", x="x1"),
                ]
            )
            mark = alt.Chart(ends).mark_line(strokeWidth=LINE_WIDTH, strokeDash=dash, aria=False)
            layers.append(mark.encode(x=px("x"), y=y_axis, color=colour, detail="i:N"))  # ty: ignore[missing-attribute]
    dots = frame.filter(pl.col("kind") == "dot")
    if dots.height:
        layers.append(
            alt.Chart(dots)
            .mark_circle(size=DOT_SIZE * 2, opacity=1.0, aria=False)
            .encode(x=px("xm"), y=y_axis, color=colour)  # ty: ignore[missing-attribute]
        )
    diamonds = frame.filter(pl.col("kind") == "diamond")
    if diamonds.height:
        layers.append(
            alt.Chart(diamonds)
            .mark_point(shape="diamond", filled=True, size=90, opacity=1.0, aria=False)
            .encode(x=px("xm"), y=y_axis, color=colour)  # ty: ignore[missing-attribute]
        )
    swatches = frame.filter(pl.col("kind") == "swatch").with_columns(
        low=pl.col("y") - 0.3, high=pl.col("y") + 0.3
    )
    if swatches.height:
        layers.append(
            alt.Chart(swatches)
            .mark_rect(aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=px("x0"),
                x2="x1:Q",
                y=alt.Y("low:Q", scale=y_scale, axis=None),
                y2="high:Q",
                color=colour,
                opacity=alt.Opacity("opacity:Q", scale=None, legend=None),
            )
        )
    layers.append(
        alt.Chart(frame)
        .mark_text(align="left", baseline="middle", fontSize=KEY_FONT_PX, aria=False)
        .encode(x=px("tx"), y=y_axis, text="label:N")  # ty: ignore[missing-attribute]
    )
    return alt.layer(*layers).properties(width=PLOT_WIDTH_PX, height=n_lines * KEY_ROW_PX)


def panel_title(*, text: str) -> alt.TitleParams:
    """Return a bold, left-anchored panel title."""
    return alt.TitleParams(
        text, fontWeight="bold", anchor="start", fontSize=PANEL_TITLE_PX, offset=4
    )


def figure_title(*, text: str, subtitle: str) -> alt.TitleParams:
    """Return the figure's title and subtitle, wrapped to the plot area's width."""
    return alt.TitleParams(
        text=textwrap.wrap(text, TITLE_CHARACTERS),
        subtitle=textwrap.wrap(subtitle, TITLE_CHARACTERS + 15),
        anchor="start",
    )


def floats(*, value: object) -> list[float]:
    """Return a loss list read from JSON as floats.

    Args:
        value: The loss list as read from JSON.

    Returns:
        The losses as floats.

    Raises:
        TypeError: If `value` is not a list.
    """
    if not isinstance(value, list):
        msg = f"expected a list of losses, got {type(value).__name__}"
        raise TypeError(msg)
    return [float(v) for v in value]


def loss_panel(
    *, history: dict[str, object], stored_epoch: int, title: str, y_title: str
) -> alt.VConcatChart:
    """Return one loss-curve panel under its key.

    Args:
        history: A loss history with the per-epoch lists `train` and `stop`.
        stored_epoch: The stored epoch, counted from 1.
        title: The panel's title.
        y_title: The y axis title, which says which loss it is.

    Returns:
        The key above the panel.
    """
    train = floats(value=history["train"])
    stop = floats(value=history["stop"])
    names = ("Training loss", "Validation loss")
    frame = pl.DataFrame(
        {
            "epoch": [*range(1, len(train) + 1), *range(1, len(stop) + 1)],
            "loss": [*train, *stop],
            "series": [names[0]] * len(train) + [names[1]] * len(stop),
        }
    )
    marker = pl.DataFrame({"epoch": [stored_epoch], "loss": [stop[stored_epoch - 1]]})
    x = alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d"))
    lines = (
        alt.Chart(frame)
        .mark_line(strokeWidth=LINE_WIDTH, color=SERIES_COLOUR, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y("loss:Q", title=y_title, scale=alt.Scale(zero=False)),
            strokeDash=alt.StrokeDash(
                "series:N",
                legend=None,
                scale=alt.Scale(domain=list(names), range=[[1, 0], list(DASH)]),
            ),
        )
    )
    stored = (
        alt.Chart(marker)
        .mark_point(shape="diamond", filled=True, size=90, color=STORED_EPOCH_COLOUR, aria=False)
        .encode(x="epoch:Q", y="loss:Q")  # ty: ignore[missing-attribute]
    )
    plot = alt.layer(lines, stored).properties(
        width=PLOT_WIDTH_PX, height=PANEL_HEIGHT_PX, title=panel_title(text=title)
    )
    key = key_chart(
        glyphs=[
            Glyph(kind="line", colour=SERIES_COLOUR, label="Training loss"),
            Glyph(
                kind="dashed",
                colour=SERIES_COLOUR,
                label="Validation loss (the last 61 days before the cut-off, held out)",
            ),
            Glyph(kind="diamond", colour=STORED_EPOCH_COLOUR, label="Stored epoch"),
        ]
    )
    return alt.vconcat(key, plot, spacing=6)


def loss_figure(*, a2_seed: int, calibrator_seed: int) -> alt.VConcatChart:
    """Return the loss curves of one release A2 seed and one calibrator seed."""
    a2 = json.loads(a2_loss_path(seed=a2_seed).read_text())
    cal = json.loads(release.loss_path(seed=calibrator_seed).read_text())
    panels = [
        loss_panel(
            history=a2,
            stored_epoch=int(a2["best_epoch"]),
            title=f"Release A2, seed {a2_seed}",
            y_title="Negative log-likelihood of the mixture (mean over training rows)",
        ),
        loss_panel(
            history=cal,
            stored_epoch=int(cal["best_epoch"]) + 1,
            title=f"V-clean calibrator, seed {calibrator_seed}",
            y_title="Pinball loss, 13 levels (units of power_scale_mw)",
        ),
    ]
    return alt.vconcat(*panels, spacing=PANEL_SPACING_PX).properties(
        title=figure_title(
            text="Training and validation loss of one release A2 seed and one calibrator seed",
            subtitle=(
                "Solid lines are the loss on the training rows and dashed lines the loss on the "
                "validation rows, which are the last 61 days before the cut-off and are held out "
                "of training. The orange diamond marks the epoch whose network is stored."
            ),
        )
    )


def figure_farm(*, rows: pl.DataFrame, labels: dict[int, str]) -> tuple[int, str]:
    """Return the farm and label of Figure 2: the lowest-numbered label with scored rows.

    Args:
        rows: The scored rows (pre-registered runs only).
        labels: The anonymous label of each farm, by series id.

    Returns:
        The series id and the label.

    Raises:
        ValueError: If no labelled farm has a scored row.
    """
    scored = set(rows["time_series_id"].unique().to_list())
    candidates = sorted(
        ((int(label.removeprefix("Farm ")), farm, label) for farm, label in labels.items()),
    )
    for _, farm, label in candidates:
        if farm in scored:
            return farm, label
    msg = "no farm has a scored row to draw"
    raise ValueError(msg)


def pick_run(*, rows: pl.DataFrame, farm: int) -> datetime:
    """Return the run of `farm` with the most observed half-hours (the earliest if tied).

    Args:
        rows: The scored rows (pre-registered runs only).
        farm: The farm's identifier.

    Returns:
        The run's `init_time`.
    """
    counts = (
        rows.filter(pl.col("time_series_id") == farm)
        .group_by("init_time")
        .agg(n=pl.len())
        .sort(["n", "init_time"], descending=[True, False])
    )
    run = counts["init_time"][0]
    if not isinstance(run, datetime):
        msg = "no run to draw"
        raise TypeError(msg)
    return run


def forecast_data(
    *, assembled: pl.DataFrame, served: pl.DataFrame, farm: int, run: datetime
) -> pl.DataFrame:
    """Return one run's release forecast and observed power as hours since the run started.

    Power is in percent of the farm's stored effective capacity, so the farm's size is not shown.

    Args:
        assembled: The output of `assemble_rows`.
        served: The release forecast, from `calibrated_table`.
        farm: The farm's identifier.
        run: The run's `init_time`.

    Returns:
        `hours` (valid end label minus the run start, in hours), `q05`, `q50`, `q95`, and
        `observed` (null where the power is not observed), all in percent of capacity.
    """
    one = (
        assembled.filter((pl.col("time_series_id") == farm) & (pl.col("init_time") == run))
        .select(*KEYS, "cap_mw", "actual", "lead_hours")
        .join(served.select(*KEYS, "q05", "q50", "q95"), on=KEYS, how="left", validate="1:1")
    )
    return one.select(
        hours=pl.col("lead_hours"),
        q05=100.0 * pl.col("q05") / pl.col("cap_mw"),
        q50=100.0 * pl.col("q50") / pl.col("cap_mw"),
        q95=100.0 * pl.col("q95") / pl.col("cap_mw"),
        observed=100.0 * pl.col("actual"),
    ).sort("hours")


def forecast_panel(
    *, data: pl.DataFrame, hours: tuple[int, int], ticks: list[int], title: str
) -> alt.LayerChart | alt.FacetChart:
    """Return one forecast panel: the band, the median, and the observed power."""
    shown = data.filter(pl.col("hours") <= hours[1])
    x = alt.X(
        "hours:Q",
        title="Hours since the run started",
        scale=alt.Scale(domain=list(hours), nice=False),
        axis=alt.Axis(values=ticks),
    )
    band = (
        alt.Chart(shown)
        .mark_area(color=BAND_COLOUR, opacity=BAND_OPACITY, clip=True, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", title=FORECAST_Y_TITLE), y2="q95:Q")  # ty: ignore[missing-attribute]
    )
    median = (
        alt.Chart(shown)
        .mark_line(color=MEDIAN_COLOUR, strokeWidth=LINE_WIDTH, clip=True, aria=False)
        .encode(x="hours:Q", y="q50:Q")  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(shown.filter(pl.col("observed").is_not_null()))
        .mark_circle(color=OBSERVED_COLOUR, size=DOT_SIZE, clip=True, aria=False)
        .encode(x="hours:Q", y="observed:Q")  # ty: ignore[missing-attribute]
    )
    return alt.layer(band, median, dots).properties(
        width=PLOT_WIDTH_PX, height=PANEL_HEIGHT_PX, title=panel_title(text=title)
    )


def forecast_figure(*, data: pl.DataFrame, label: str) -> alt.VConcatChart:
    """Return the day-ahead and the 14-day forecast of one anonymous farm against what happened."""
    key = key_chart(
        glyphs=[
            Glyph(kind="line", colour=MEDIAN_COLOUR, label="Median forecast"),
            Glyph(kind="swatch", colour=BAND_COLOUR, label="5% to 95% band", opacity=BAND_OPACITY),
            Glyph(kind="dot", colour=OBSERVED_COLOUR, label="Observed power"),
        ]
    )
    day = forecast_panel(
        data=data, hours=(0, 24), ticks=[0, 6, 12, 18, 24], title="First day of the run"
    )
    fortnight = forecast_panel(
        data=data,
        hours=(0, 348),
        ticks=list(range(0, 337, 48)),
        title="Whole 14-day horizon of the same run",
    )
    return alt.vconcat(key, day, fortnight, spacing=PANEL_SPACING_PX).properties(
        title=figure_title(
            text=f"One release forecast of {label} against what happened",
            subtitle=(
                "The calendar date of the run is left out. Power is in percent of the stored "
                "effective capacity. The band and the median are the release's quantiles; "
                "night half-hours are zero. Dots are cleaned power, where observed. The farm label "
                "is anonymous and its order is private."
            ),
        )
    )


def coverage_data(*, stats: pl.DataFrame) -> pl.DataFrame:
    """Return the shares of each lead band with a day-block interval.

    Args:
        stats: The pre-registered rows' statistics.

    Returns:
        For each lead band present and for `inside90`, `below01`, and `above99`: the value, the
        interval, and the row count, one row per band and statistic.
    """
    pieces: list[pl.DataFrame] = []
    for label, _low, _high in LEAD_BANDS:
        part = stats.filter(pl.col("lead_band") == label)
        if part.height == 0:
            continue
        boot = day_block_bootstrap(stats=part, columns=("inside90", "below01", "above99"))
        pooled = summarise(stats=part, by=[]).row(0, named=True)
        for column in ("inside90", "below01", "above99"):
            low, high = boot.intervals[column]
            pieces.append(
                pl.DataFrame(
                    {
                        "band": [f"{label} (n={pooled['rows']:,})"],
                        "statistic": [column],
                        "value": [float(pooled[column])],
                        "low": [low],
                        "high": [high],
                    }
                )
            )
    return pl.concat(pieces)


def coverage_figure(*, data: pl.DataFrame) -> alt.VConcatChart:
    """Return the coverage by lead band: the inside share, and the two tail shares."""
    order = list(dict.fromkeys(data["band"].to_list()))
    low, high = INSIDE_RANGE
    x = alt.X("band:N", sort=order, title="Lead band (hours since the run started)")

    def panel(
        *,
        columns: dict[str, tuple[str, str]],
        y_title: str,
        refs: list[tuple[float, str]],
        title: str,
        shade: tuple[float, float] | None,
    ) -> alt.LayerChart | alt.FacetChart:
        part = data.filter(pl.col("statistic").is_in(list(columns))).with_columns(
            series=pl.col("statistic").replace_strict(
                {k: v[0] for k, v in columns.items()}, return_dtype=pl.String
            )
        )
        colour_of = {v[0]: v[1] for v in columns.values()}
        offset = alt.XOffset("series:N", scale=alt.Scale(domain=list(colour_of)))
        colour = alt.Color(
            "series:N",
            scale=alt.Scale(domain=list(colour_of), range=list(colour_of.values())),
            legend=None,
        )
        layers = []
        if shade is not None:
            layers.append(
                alt.Chart(pl.DataFrame({"low": [shade[0]], "high": [shade[1]]}))
                .mark_rect(color=ocf.GREY_3, opacity=0.5, aria=False)
                .encode(y="low:Q", y2="high:Q")  # ty: ignore[missing-attribute]
            )
        for value, _label in refs:
            layers.append(
                alt.Chart(pl.DataFrame({"v": [value]}))
                .mark_rule(color=REFERENCE_COLOUR, strokeDash=list(DASH), aria=False)
                .encode(y="v:Q")  # ty: ignore[missing-attribute]
            )
        layers.append(
            alt.Chart(part)
            .mark_rule(strokeWidth=LINE_WIDTH, aria=False)
            .encode(x=x, xOffset=offset, y=alt.Y("low:Q", title=y_title), y2="high:Q", color=colour)  # ty: ignore[missing-attribute]
        )
        layers.append(
            alt.Chart(part)
            .mark_circle(size=70, opacity=1.0, aria=False)
            .encode(x=x, xOffset=offset, y="value:Q", color=colour)  # ty: ignore[missing-attribute]
        )
        return alt.layer(*layers).properties(
            width=PLOT_WIDTH_PX, height=PANEL_HEIGHT_PX, title=panel_title(text=title)
        )

    inside_key = key_chart(
        glyphs=[
            Glyph(kind="dot", colour=SERIES_COLOUR, label="Share inside the 5% to 95% band"),
            Glyph(kind="line", colour=SERIES_COLOUR, label="95% day-block interval"),
            Glyph(kind="dashed", colour=REFERENCE_COLOUR, label="Nominal 90%"),
            Glyph(
                kind="swatch",
                colour=ocf.GREY_3,
                label=f"Pass range {low:.0f}% to {high:.0f}%",
                opacity=0.5,
            ),
        ]
    )
    tail_key = key_chart(
        glyphs=[
            Glyph(kind="dot", colour=MEDIAN_COLOUR, label="Share below q01"),
            Glyph(kind="dot", colour=ocf.DATA_PURPLE, label="Share above q99"),
            Glyph(kind="line", colour=SERIES_COLOUR, label="95% day-block interval"),
            Glyph(kind="dashed", colour=REFERENCE_COLOUR, label="Nominal 1% and the 1.5% limit"),
        ]
    )
    top = panel(
        columns={"inside90": ("Inside the band", SERIES_COLOUR)},
        y_title="Readings inside the band (%)",
        refs=[(90.0, "nominal")],
        title="Share inside the 5% to 95% band",
        shade=INSIDE_RANGE,
    )
    bottom = panel(
        columns={
            "below01": ("Below q01", MEDIAN_COLOUR),
            "above99": ("Above q99", ocf.DATA_PURPLE),
        },
        y_title="Readings in the tail (%)",
        refs=[(1.0, "nominal"), (SHARE_LIMIT, "limit")],
        title="Shares below q01 and above q99",
        shade=None,
    )
    return alt.vconcat(inside_key, top, tail_key, bottom, spacing=PANEL_SPACING_PX).properties(
        title=figure_title(
            text="Coverage of the release by lead band, December 2026 check",
            subtitle=(
                "Each dot is the pooled share of the scored half-hours of the pre-registered "
                "runs in one lead band, over the six farms. The bars are 95% intervals from "
                "resampling valid days."
            ),
        )
    )


def save_chart(*, chart: alt.TopLevelMixin, name: str) -> Path:
    """Write a chart as an optimised SVG and a PNG (to check the render) into `CHART_DIR`.

    Args:
        chart: The chart to write.
        name: The file name stem of the SVG and the PNG.

    Returns:
        The SVG's path.

    Raises:
        ValueError: If the optimised SVG is over 500 KB.
    """
    folder = common.safe_output(path=common.CHART_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    svg = common.safe_output(path=folder / f"{name}.svg")
    chart.save(svg)
    chart.save(common.safe_output(path=folder / f"{name}.png"), scale_factor=1.0)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(svg)],
        check=False,
    )
    size = svg.stat().st_size
    if size >= 500_000:
        msg = f"{svg.name} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)
    return svg


# ---------------------------------------------------------------------------------------------
# The run.
# ---------------------------------------------------------------------------------------------


def load_inputs(
    *, modules: release.Modules807
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Read the release A2 table, the side tables, the capacity, and the observed power.

    Args:
        modules: The modules of the pinned experiment 807 checkout.

    Returns:
        `(a2, side, capacity, observed)`, the inputs of `assemble_rows`, plus the farm list as
        `capacity` (with `site`).
    """
    pv_sites = importlib.import_module("studies.pv_dataset").pv_sites
    sites = pv_sites()
    capacity = sites.select(
        pl.col("time_series_id").cast(pl.Int8), "site", cap_mw="effective_capacity_mw"
    )
    a2 = pl.concat(
        [pl.read_parquet(path) for path in A2_RELEASE_TABLE_PATHS], how="vertical"
    ).with_columns(pl.col("time_series_id").cast(pl.Int8))
    columns = [*KEYS, *SPREAD_COLUMNS, "elevation_deg"]
    pieces = []
    for site in sites["site"].to_list():
        old = pl.read_parquet(ens_extended_path(site=site), columns=columns).filter(
            (pl.col("init_time") >= RUN_NOT_PREREGISTERED) & (pl.col("init_time") < common.REFIT)
        )
        new = pl.read_parquet(december_input_path(site=site), columns=columns).filter(
            pl.col("init_time") >= common.REFIT
        )
        pieces += [old, new]
    side = pl.concat(pieces).with_columns(pl.col("time_series_id").cast(pl.Int8))
    observed = (
        importlib.import_module("e00788_decompose").observed_power().rename({"valid_time": "time"})
    )
    return a2, side, capacity.select("time_series_id", "cap_mw"), observed


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser(description="Score the release on the December 2026 runs.")
    parser.add_argument("--no-figures", action="store_true", help="Skip the charts.")
    parser.add_argument("--again", action="store_true", help="Score again over a stored check.")
    parser.add_argument("--a2-seed", type=int, default=common.A2_SEEDS[0])
    return parser.parse_args()


def blocks_rescoring(*, path: Path) -> bool:
    """Return True when a stored check must not be overwritten without `--again`.

    Args:
        path: The check file.

    Returns:
        True when the file exists and its verdict is not `invalid`, and it does not carry
        `no_december_rows`. A stored `invalid` check, and a check from a run that found no December
        half-hour, scored no December row, so the real scoring may follow either.
    """
    if not path.exists():
        return False
    stored = json.loads(path.read_text())
    return stored.get("verdict") != "invalid" and not stored.get("no_december_rows", False)


def gates_and_leakage() -> tuple[dict[str, bool], dict[str, bool]]:
    """Return every gate (leakage gate included) and the leakage checks, and print both."""
    gates = read_gates()
    seed_files = [s for s in release.RELEASE_SEEDS if release.model_path(seed=s).exists()]
    summary = json.loads(release.SUMMARY_PATH.read_text()) if release.SUMMARY_PATH.exists() else {}
    leakage = leakage_checks(summary=summary, seeds=len(seed_files))
    gates["leakage_gate"] = gates["leakage_gate"] and all(leakage.values())
    print(f"gates: {json.dumps(gates)}\nleakage checks: {json.dumps(leakage)}", flush=True)
    return gates, leakage


def store_empty_check(
    *, path: Path, gates: dict[str, bool], leakage: dict[str, bool], farms_with_power: int
) -> None:
    """Store the verdict `inconclusive` for a December with no scored half-hour."""
    print("verdict: inconclusive (no December half-hour is scored)", flush=True)
    release.write_json(
        payload={
            "gates": gates,
            "leakage": leakage,
            "verdict": "inconclusive",
            "no_december_rows": True,
            "evidence": {
                "distinct_days": 0,
                "farms_with_power": farms_with_power,
                "inside90": None,
                "above99": None,
                "below01": None,
            },
        },
        path=path,
    )


def draw_figures(
    *,
    assembled: pl.DataFrame,
    served: pl.DataFrame,
    prereg: pl.DataFrame,
    labels: dict[int, str],
    a2_seed: int,
) -> None:
    """Draw and save the three figures (the loss curves, one farm's forecast, and the coverage).

    Args:
        assembled: The output of `assemble_rows`.
        served: The release forecast.
        prereg: The pre-registered rows' statistics.
        labels: The anonymous label of each farm.
        a2_seed: The release A2 seed whose loss curve is drawn.
    """
    scored = scoring_rows(rows=assembled, first_run=RUN_FIRST_PREREGISTERED)
    farm, farm_label = figure_farm(rows=scored, labels=labels)
    run = pick_run(rows=scored, farm=farm)
    save_chart(
        chart=loss_figure(a2_seed=a2_seed, calibrator_seed=release.RELEASE_SEEDS[0]),
        name="fig1_loss_curves",
    )
    save_chart(
        chart=forecast_figure(
            data=forecast_data(assembled=assembled, served=served, farm=farm, run=run),
            label=farm_label,
        ),
        name="fig2_forecast_day_and_fortnight",
    )
    save_chart(chart=coverage_figure(data=coverage_data(stats=prereg)), name="fig3_coverage")


def main() -> None:
    """Score the December check, print every number, and draw the figures."""
    args = parse_args()
    started = time.time()
    modules = release.load_807()
    check_file = common.safe_output(path=CHECK_PATH)
    if blocks_rescoring(path=check_file) and not args.again:
        msg = f"the December check is stored at {check_file}; it is scored once (use --again)"
        raise RuntimeError(msg)
    gates, leakage = gates_and_leakage()
    if not all(gates.values()):
        print("verdict: invalid (a gate has not passed); nothing is scored", flush=True)
        release.write_json(
            payload={"verdict": "invalid", "gates": gates, "leakage": leakage}, path=check_file
        )
        sys.exit(common.FAILURE_EXIT_CODE)
    a2, side, capacity, observed = load_inputs(modules=modules)
    assembled = assemble_rows(a2=a2, side=side, capacity=capacity, observed=observed)
    fitted = [release.load_seed(modules=modules, seed=s) for s in release.RELEASE_SEEDS]
    served = calibrated_table(rows=assembled, fitted_seeds=fitted, modules=modules)
    ids = capacity["time_series_id"].to_list()
    labels = farm_labels(time_series_ids=ids)

    def stats_of(first_run: datetime) -> pl.DataFrame:
        return row_statistics(
            rows=scoring_rows(rows=assembled, first_run=first_run), served=served, modules=modules
        )

    prereg = stats_of(RUN_FIRST_PREREGISTERED)
    extra = stats_of(RUN_NOT_PREREGISTERED)
    power = farms_with_power(observed=observed)
    n_farms = int(power.filter(pl.col("share") >= MIN_POWER_SHARE).height)
    if prereg.height == 0:
        store_empty_check(path=check_file, gates=gates, leakage=leakage, farms_with_power=n_farms)
        release.log_time(job="december score", start=started, end=time.time())
        return
    boot = day_block_bootstrap(stats=prereg)
    pooled = summarise(stats=prereg, by=[]).row(0, named=True)
    evidence = Evidence(
        distinct_days=int(pooled["days"]),
        farms_with_power=n_farms,
        inside90=float(pooled["inside90"]),
        above99=float(pooled["above99"]),
        below01=float(pooled["below01"]),
    )
    outcome = verdict(gates_passed=True, evidence=evidence)
    record: dict[str, object] = {"gates": gates, "leakage": leakage, "evidence": asdict(evidence)}
    print(
        f"\nFarms with observed power for at least half their December half-hours: {n_farms} "
        f"of {power.height}",
        flush=True,
    )
    record["pre_registered"] = pooled_report(
        title="December check, pre-registered (runs of 2026-11-28 onward)", stats=prereg, boot=boot
    )
    record["with_run_of_2026_11_27_not_pre_registered"] = pooled_report(
        title="NOT PRE-REGISTERED: the same check with the run of 2026-11-27 added",
        stats=extra,
        boot=day_block_bootstrap(stats=extra),
    )
    named = labelled(stats=prereg, labels=labels)
    record["by_origin_month"] = breakdown_report(
        name="origin month", stats=named, by=["origin_month"]
    )
    record["by_farm"] = breakdown_report(
        name="farm (anonymous labels, private order)", stats=named, by=["farm"]
    )
    record["by_lead_band"] = breakdown_report(name="lead band", stats=named, by=["lead_band"])
    print("\n== Experiment 807's published back-test numbers (not December) ==", flush=True)
    print(show(frame=backtest_table()), flush=True)
    record["verdict"] = outcome
    print(
        f"\nPass (a): inside90 {evidence.inside90:.2f}% in {list(INSIDE_RANGE)}; "
        f"(b): above q99 {evidence.above99:.2f}% and below q01 {evidence.below01:.2f}% "
        f"(each at most {SHARE_LIMIT}); distinct days {evidence.distinct_days}, "
        f"farms with power {evidence.farms_with_power}.\nVERDICT: {outcome}",
        flush=True,
    )
    record["audit_triggers"] = report_audit_triggers(
        outcome=outcome, prereg=prereg, extra=extra, farms_with_power=n_farms
    )
    if not args.no_figures:
        draw_figures(
            assembled=assembled,
            served=served,
            prereg=prereg,
            labels=labels,
            a2_seed=args.a2_seed,
        )
    release.write_json(payload=record, path=check_file)
    release.log_time(job="december score", start=started, end=time.time())


if __name__ == "__main__":
    release.guarded_main(main)
