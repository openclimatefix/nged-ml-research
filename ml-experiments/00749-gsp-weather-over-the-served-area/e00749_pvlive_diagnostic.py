"""Regress arm R's midday median error on PV_Live's solar estimate per GSP region (experiment 749).

Part B of experiment 749 is a read-only diagnostic on experiment 740's stored arm R forecasts. It
asks whether Sheffield Solar's PV_Live estimate of embedded solar output in each grid supply point
(GSP) region explains the daytime error of arm R's median forecast. Every number it prints or
writes is labelled "interim, ex-post PV_Live": the PV_Live table holds the revision current at
fetch time, not what was known at a forecast origin.

Definitions, for both GSPs (series 28, Bicker Fen, PV_Live `gsp_id` 24; series 27, Walpole,
PV_Live `gsp_id` 298), both seeds, and valid times whose UTC hour is 9 to 15 (labels 09:00 to
15:30, experiment 748's midday block):

- **error:** the reading minus the median forecast, in MW (positive means the median was too low).
  Experiment 748's tables store the opposite sign (median minus reading); this script negates them
  before comparing.
- **PV load factor:** PV_Live generation divided by PV_Live's `capacity_mwp`.
- **PV anomaly:** the load factor minus its mean over the same calendar month and half-hour of day,
  the mean taken over every PV_Live half-hour from 2025-11-01 to 2026-10-31 (the backtest year).
  The anomaly in MW is the anomaly times `capacity_mwp`.
- **fit:** ordinary least squares of the error on one regressor, on the rows of both seeds pooled.
  R² is the squared correlation. Three regressors: PV generation in MW (`generation_mw`); the PV
  anomaly in MW (`anomaly_mw`); and PV generation in MW with half-hour-of-day fixed effects
  (`generation_fe_mw`), where the error and the generation are each demeaned within valid
  half-hour of day, GSP, and period before the fit, so its R² is the within-R².
- **explained mean error:** the OLS fit gives mean error = intercept + slope x mean regressor, so
  slope x mean regressor is the part of the group's mean error that the regressor's mean level
  accounts for. `explained_own_mw` uses the group's own slope; `explained_pooled_mw` uses the GSP's
  pooled slope fitted on valid times before 2026-07-01. The share is each divided by the mean error,
  and is left empty where the mean error is under 1 MW in size.
  The anomaly averages to about zero over a whole month by construction, so for the anomaly this
  share is near zero and R² carries the information.
- **interval:** a 95% interval of the slope from resampling whole forecast months (the fold month,
  the origin's month) and one seed per resample, with `studies.bootstrap`'s seed and resample
  count. A single month has one block, so the by-month slopes carry no interval.

Results are split into valid times before 2026-07-01 (`period` "before_2026_07", the only rows that
may inform a later choice of input) and the whole year (`period` "whole_year", valid times from
2025-11-01 to 2026-10-31, description only). The October fold's valid times in 2026-11 are dropped.

Time alignment: PV_Live's `datetime_gmt` marks the end of each half-hour, and so does our
`valid_time` (the `contracts` power schema's "end time of the 30-minute observation period"), so
the two join on equal timestamps with no shift. `check_alignment` checks this against the data:
the day-to-day anomaly of each GSP's reading should correlate most negatively with PV_Live's
anomaly at a shift of zero half-hours. Neighbouring shifts correlate almost as strongly, so the
check prints the gap between the best and second-best shift, asserts only that the best shift is
0 or -1, and warns if it is not 0; the documented end-of-period definitions set the convention.

Run (`--smoke` reads one fold, prints shapes only, and writes nothing):

    PYTHONPATH=ml-experiments/00748-gsp-series-28-median-bias-diagnosis-and-recentring \
        .venv/bin/python \
        ml-experiments/00749-gsp-weather-over-the-served-area/e00749_pvlive_diagnostic.py [--smoke]
"""

import argparse
import json
import subprocess
import textwrap
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import altair as alt
import e00748_common as c48  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from plotting import ocf_theme as t
from studies.bootstrap import BOOTSTRAP_SEED, N_BOOTSTRAP_RESAMPLES
from studies.sources import ML_EXPERIMENTS_DATA_DIR

PeriodType = Literal["before_2026_07", "whole_year"]
GroupingType = Literal["pooled", "seed", "month", "lead_day"]
RegressorType = Literal["generation_mw", "anomaly_mw", "generation_fe_mw"]

LABEL: Final[str] = "interim, ex-post PV_Live"
"""The label every printed or stored number carries."""

DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00749-gsp-weather-over-the-served-area"
PVLIVE: Final[Path] = DATA_DIR / "pvlive" / "pvlive_gsp.parquet"
"""PV_Live half-hourly generation per GSP region; `datetime_gmt` is the end of the half-hour."""
OUT: Final[Path] = DATA_DIR / "pvlive_diag"
"""Where the diagnostic's tables go."""
DOCS: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "ml-experiments"
    / "00749-gsp-weather-over-the-served-area"
)
"""The experiment page's folder, where the figures go."""
E740_OBSERVED: Final[Path] = c48.E740 / "arm_R" / "inputs" / "observed.parquet"
"""Arm R's observed power in MW (series 28's sign repaired), used for the alignment check."""
E748_DIAGNOSIS: Final[Path] = c48.OUT / "diagnosis.json"
"""Experiment 748's stored bias tables (series 28 only; error is median minus reading)."""

GSP_OF_SERIES: Final[dict[int, int]] = {c48.SERIES_28: 24, c48.SERIES_27: 298}
"""PV_Live `gsp_id` of each GSP series."""
NAME_OF_SERIES: Final[dict[int, str]] = {c48.SERIES_28: "Bicker Fen", c48.SERIES_27: "Walpole"}

SELECTION_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""Only valid times before this may inform a later choice of input."""
CLIMATOLOGY_START: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)
CLIMATOLOGY_END: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
"""The backtest year over which the month-by-half-hour mean load factor is taken."""
MIDDAY_HOURS: Final[tuple[int, int]] = c48.DAY_HOURS
"""Valid UTC hours 9 to 15 inclusive (09:00 to 15:30), experiment 748's midday block."""
ALIGNMENT_SHIFTS: Final[tuple[int, ...]] = (-2, -1, 0, 1, 2)
"""Shifts of PV_Live, in half-hours, tried by the alignment check."""
ALIGNMENT_HOURS: Final[tuple[int, int]] = (7, 17)
"""Daylight UTC hours the alignment check correlates over."""
SMOKE_MONTH: Final[str] = "2026-06"
"""The one fold a smoke run reads."""
N_BINS: Final[int] = 25
"""Equal-count bins of the PV anomaly drawn on the figure."""
WIDTH: Final[int] = 680
"""The docs text column's width in pixels (`studies.charts.CONTENT_WIDTH_PX`)."""
DOTS: Final[str] = "Half-hours, binned by PV anomaly (mean error per bin)"
"""The legend entry of the figure's dots."""
SUBTITLE_CHARS: Final[int] = 92
"""Characters per subtitle line that fit the plot area."""
RESPONSE_OF_REGRESSOR: Final[dict[str, str]] = {
    "generation_mw": "error_mw",
    "anomaly_mw": "error_mw",
    "generation_fe_mw": "error_fe_mw",
}
"""The error column fitted against each regressor; the fixed-effects fit uses the demeaned error."""
MIN_MEAN_ERROR_MW: Final[float] = 1.0
"""A share of the mean error is left empty where the mean error is smaller than this in size."""
STAT_KEYS: Final[tuple[str, ...]] = ("n", "sx", "sy", "sxx", "sxy", "syy")
"""The sufficient statistics of a simple regression, in the order `sums` returns them."""


def load_pvlive() -> pl.DataFrame:
    """Return PV_Live per series and valid time, with load factor and anomaly.

    Returns:
        `time_series_id`, `valid_time` (end of the half-hour, PV_Live's `datetime_gmt`),
        `generation_mw`, `capacity_mwp`, `load_factor`, `anomaly` (load factor minus its
        month-by-half-hour mean over the backtest year), and `anomaly_mw`. Half-hours with no
        PV_Live generation are dropped (44 in the fetch, each a single half-hour at dawn or dusk);
        `midday_errors` raises if a scored midday row then finds no PV_Live value.
    """
    raw = pl.read_parquet(PVLIVE).filter(pl.col("gsp_id").is_in(list(GSP_OF_SERIES.values())))
    missing = raw.filter(pl.col("generation_mw").is_null())
    print(
        f"PV_Live half-hours with no generation, dropped: {missing.height}, at UTC hours "
        f"{sorted(missing['datetime_gmt'].dt.hour().unique().to_list())}"
    )
    ranges = raw.select(
        capacity_mwp_min=pl.col("capacity_mwp").min(),
        capacity_mwp_max=pl.col("capacity_mwp").max(),
        installedcapacity_mwp_min=pl.col("installedcapacity_mwp").min(),
        installedcapacity_mwp_max=pl.col("installedcapacity_mwp").max(),
    ).row(0, named=True)
    print(
        "Load factor = generation_mw / capacity_mwp. Ranges over both regions, MWp: "
        f"capacity_mwp {ranges['capacity_mwp_min']:.1f} to {ranges['capacity_mwp_max']:.1f}; "
        f"installedcapacity_mwp {ranges['installedcapacity_mwp_min']:.1f} to "
        f"{ranges['installedcapacity_mwp_max']:.1f}"
    )
    pv = (
        raw.filter(pl.col("generation_mw").is_not_null())
        .select(
            pl.col("gsp_id")
            .replace_strict({g: s for s, g in GSP_OF_SERIES.items()}, return_dtype=pl.Int32)
            .alias("time_series_id"),
            pl.col("datetime_gmt").alias("valid_time"),
            "generation_mw",
            "capacity_mwp",
        )
        .with_columns(
            load_factor=pl.col("generation_mw") / pl.col("capacity_mwp"),
            month_of_year=pl.col("valid_time").dt.month(),
            half_hour=pl.col("valid_time").dt.hour() * 2 + pl.col("valid_time").dt.minute() // 30,
        )
    )
    if pv.select("time_series_id", "valid_time").is_duplicated().any():
        msg = "PV_Live holds two rows for one region and half-hour"
        raise ValueError(msg)
    if pv["load_factor"].is_null().any() or pv["load_factor"].is_nan().any():
        msg = "PV_Live holds a null generation or capacity"
        raise ValueError(msg)
    climatology = (
        pv.filter(pl.col("valid_time") >= CLIMATOLOGY_START, pl.col("valid_time") < CLIMATOLOGY_END)
        .group_by("time_series_id", "month_of_year", "half_hour")
        .agg(mean_load_factor=pl.col("load_factor").mean())
    )
    return (
        pv.join(climatology, on=["time_series_id", "month_of_year", "half_hour"], how="left")
        .with_columns(anomaly=pl.col("load_factor") - pl.col("mean_load_factor"))
        .with_columns(anomaly_mw=pl.col("anomaly") * pl.col("capacity_mwp"))
        .select(
            "time_series_id",
            "valid_time",
            "generation_mw",
            "capacity_mwp",
            "load_factor",
            "anomaly",
            "anomaly_mw",
        )
        .sort("time_series_id", "valid_time")
    )


def check_alignment(*, pv: pl.DataFrame) -> pl.DataFrame:
    """Assert that PV_Live and our readings line up with no shift, from the data.

    For each GSP, the reading in MW and PV_Live's generation in MW are each turned into an anomaly
    from their own month-by-half-hour mean (removing the daily cycle shared by both). Embedded solar
    lowers the reading, so the reading's anomaly should correlate most negatively with PV_Live's at
    the true alignment. PV_Live is shifted by each of `ALIGNMENT_SHIFTS` half-hours, a positive
    shift pairing a reading with the PV_Live value that many half-hours later.

    Args:
        pv: The PV_Live table from `load_pvlive`.

    Returns:
        One row per series and shift: the correlation, and the hours of the mean daily peak of
        PV_Live and the mean daily dip of the reading over April to August.

    Raises:
        AssertionError: If a series' most negative correlation is at a shift other than 0 or -1.
    """
    observed = (
        pl.read_parquet(E740_OBSERVED, columns=["time_series_id", "valid_time", "power"])
        .filter(pl.col("time_series_id").is_in(list(GSP_OF_SERIES)))
        .with_columns(pl.col("power").cast(pl.Float64))
    )
    rows = []
    for shift in ALIGNMENT_SHIFTS:
        shifted = pv.select(
            "time_series_id",
            (pl.col("valid_time") - timedelta(minutes=30 * shift)).alias("valid_time"),
            "generation_mw",
        )
        joined = observed.join(shifted, on=["time_series_id", "valid_time"], how="inner")
        hour = pl.col("valid_time").dt.hour()
        keys = [
            "time_series_id",
            pl.col("valid_time").dt.strftime("%Y-%m").alias("ym"),
            (hour * 2 + pl.col("valid_time").dt.minute() // 30).alias("hh"),
        ]
        anomalies = (
            joined.filter(hour.is_between(*ALIGNMENT_HOURS))
            .with_columns(
                power_anom=pl.col("power") - pl.col("power").mean().over(keys),
                pv_anom=pl.col("generation_mw") - pl.col("generation_mw").mean().over(keys),
            )
            .group_by("time_series_id")
            .agg(correlation=pl.corr("power_anom", "pv_anom"), rows=pl.len())
            .with_columns(shift_half_hours=pl.lit(shift))
        )
        rows.append(anomalies)
    table = pl.concat(rows).sort("time_series_id", "shift_half_hours")
    summer = pl.col("valid_time").dt.month().is_between(4, 8)
    time_of_day = pl.col("valid_time").dt.hour() + pl.col("valid_time").dt.minute() / 60
    pv_peak = (
        pv.filter(summer)
        .group_by("time_series_id", time_of_day.alias("tod"))
        .agg(pl.col("generation_mw").mean())
        .sort("generation_mw", descending=True)
        .group_by("time_series_id", maintain_order=True)
        .first()
        .select("time_series_id", pv_peak_hour="tod")
    )
    reading_dip = (
        observed.filter(summer, pl.col("valid_time").dt.hour().is_between(*ALIGNMENT_HOURS))
        .group_by("time_series_id", time_of_day.alias("tod"))
        .agg(pl.col("power").mean())
        .sort("power")
        .group_by("time_series_id", maintain_order=True)
        .first()
        .select("time_series_id", reading_dip_hour="tod")
    )
    table = table.join(pv_peak, on="time_series_id").join(reading_dip, on="time_series_id")
    for (series,), rows in table.sort("correlation").group_by(
        "time_series_id", maintain_order=True
    ):
        best, second = rows.row(0, named=True), rows.row(1, named=True)
        print(
            f"series {series}: best shift {best['shift_half_hours']} "
            f"(correlation {best['correlation']:.4f}), second {second['shift_half_hours']} "
            f"({second['correlation']:.4f}), gap {second['correlation'] - best['correlation']:.4f}"
        )
        assert best["shift_half_hours"] in (0, -1), (
            f"series {series}: PV_Live aligns best at a shift of "
            f"{best['shift_half_hours']} half-hours, neither 0 nor -1"
        )
        if best["shift_half_hours"] != 0:
            print(f"WARNING: series {series} aligns best at shift -1; the join keeps shift 0")
    return table


def midday_errors(*, months: tuple[str, ...], pv: pl.DataFrame) -> pl.DataFrame:
    """Return arm R's midday median errors in MW joined to PV_Live, both seeds.

    Args:
        months: The folds to read.
        pv: The PV_Live table from `load_pvlive`.

    Returns:
        One row per series, seed, origin, and midday valid time before `CLIMATOLOGY_END`:
        `month` (fold), `lead_day` (0 to 13), `half_hour` (of the day, 0 to 47), `error_mw`
        (reading minus median), and the PV_Live columns.

    Raises:
        ValueError: If a midday row finds no PV_Live value.
    """
    truth = c48.load_truth()
    capacity = pl.col("time_series_id").replace_strict(c48.CAPACITY_MW, return_dtype=pl.Float64)
    parts = []
    for month in months:
        for seed in c48.SEEDS:
            forecasts = c48.load_forecasts(month=month, seed=seed).join(
                truth, on=["time_series_id", "valid_time"], how="inner"
            )
            scored = c48.score(frame=forecasts)
            parts.append(
                scored.filter(pl.col("valid_time").dt.hour().is_between(*MIDDAY_HOURS)).select(
                    "time_series_id",
                    "seed",
                    "power_fcst_init_time",
                    "valid_time",
                    month=pl.lit(month),
                    lead_day=pl.col("lead_days").floor().cast(pl.Int32),
                    half_hour=pl.col("valid_time").dt.hour() * 2
                    + pl.col("valid_time").dt.minute() // 30,
                    # `score` stores median minus reading; the error here is reading minus median.
                    error_mw=-pl.col("err") * capacity,
                )
            )
    errors = pl.concat(parts)
    tail = errors.filter(pl.col("valid_time") >= CLIMATOLOGY_END).height
    print(f"midday rows at or after {CLIMATOLOGY_END:%Y-%m-%d}, dropped: {tail}")
    errors = errors.filter(pl.col("valid_time") < CLIMATOLOGY_END).join(
        pv, on=["time_series_id", "valid_time"], how="left"
    )
    if errors["generation_mw"].is_null().any() or errors["anomaly"].is_null().any():
        msg = "a midday valid time has no PV_Live value"
        raise ValueError(msg)
    return errors.with_columns(
        period_before=pl.col("valid_time") < SELECTION_END,
    )


def sums(*, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the sufficient statistics of a simple regression, in `STAT_KEYS` order."""
    return np.array([x.size, x.sum(), y.sum(), (x * x).sum(), (x * y).sum(), (y * y).sum()])


def fit_from_sums(*, s: np.ndarray) -> tuple[float, float, float]:
    """Return the OLS slope, intercept, and R² from sufficient statistics.

    Args:
        s: The six sums from `sums`, or a sum of several such arrays.

    Returns:
        Slope, intercept, and R²; NaN where the regressor or the error does not vary.
    """
    n, sx, sy, sxx, sxy, syy = s
    vxx = n * sxx - sx * sx
    vyy = n * syy - sy * sy
    vxy = n * sxy - sx * sy
    if n < 3 or vxx <= 0 or vyy <= 0:
        return float("nan"), float("nan"), float("nan")
    slope = vxy / vxx
    return float(slope), float((sy - slope * sx) / n), float(vxy * vxy / (vxx * vyy))


def slope_interval(*, stats: np.ndarray) -> tuple[float, float]:
    """Return a 95% interval of the slope, resampling whole months and one seed.

    The draw order (a seed, then the months) and the random stream follow `studies.bootstrap`.

    Args:
        stats: Sufficient statistics per seed and month, shape (n_seeds, n_months, 6).

    Returns:
        The 2.5th and 97.5th percentiles of the resampled slope; NaN for fewer than 2 months.
    """
    n_seeds, n_months, _ = stats.shape
    if n_months < 2:
        return float("nan"), float("nan")
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    slopes = np.empty(N_BOOTSTRAP_RESAMPLES)
    for resample in range(N_BOOTSTRAP_RESAMPLES):
        seed_index = generator.integers(0, n_seeds)
        drawn = generator.integers(0, n_months, size=n_months)
        slopes[resample] = fit_from_sums(s=stats[seed_index, drawn].sum(axis=0))[0]
    return float(np.nanpercentile(slopes, 2.5)), float(np.nanpercentile(slopes, 97.5))


def group_fit(*, rows: pl.DataFrame, regressor: RegressorType, interval: bool) -> dict:
    """Return the fit of the error on one regressor for one group of rows.

    Args:
        rows: The group's rows, both seeds unless the group is one seed.
        regressor: The regressor column.
        interval: Whether to bootstrap the slope's interval over the group's months.

    Returns:
        Row count, means, slope, intercept, R², and the slope's interval.
    """
    response = RESPONSE_OF_REGRESSOR[regressor]
    x = rows[regressor].to_numpy()
    y = rows[response].to_numpy()
    slope, intercept, r2 = fit_from_sums(s=sums(x=x, y=y))
    low = high = float("nan")
    if interval:
        seeds = sorted(rows["seed"].unique().to_list())
        months = sorted(rows["month"].unique().to_list())
        stats = np.zeros((len(seeds), len(months), len(STAT_KEYS)))
        for (seed, month), part in rows.group_by("seed", "month"):
            stats[seeds.index(seed), months.index(month)] = sums(
                x=part[regressor].to_numpy(), y=part[response].to_numpy()
            )
        low, high = slope_interval(stats=stats)
    return {
        "rows": rows.height,
        "months": rows["month"].n_unique(),
        "mean_error_mw": float(rows["error_mw"].mean()),  # ty: ignore[invalid-argument-type]
        "mean_regressor_mw": float(x.mean()),
        "mean_load_factor": float(rows["load_factor"].mean()),  # ty: ignore[invalid-argument-type]
        "mean_anomaly": float(rows["anomaly"].mean()),  # ty: ignore[invalid-argument-type]
        "slope": slope,
        "slope_low": low,
        "slope_high": high,
        "intercept_mw": intercept,
        "r2": r2,
    }


def fits(*, errors: pl.DataFrame) -> pl.DataFrame:
    """Return every fit: per series, period, grouping, group, and regressor.

    Args:
        errors: The rows from `midday_errors`.

    Returns:
        One row per fit, with the explained mean error under the group's own slope and under the
        series' pooled slope before 2026-07-01.
    """
    periods: dict[PeriodType, pl.Expr] = {
        "before_2026_07": pl.col("period_before"),
        "whole_year": pl.lit(value=True),
    }
    groupings: dict[GroupingType, str | None] = {
        "pooled": None,
        "seed": "seed",
        "month": "month",
        "lead_day": "lead_day",
    }
    regressors: tuple[RegressorType, ...] = ("generation_mw", "anomaly_mw", "generation_fe_mw")
    within = ["half_hour"]
    records = []
    for series in GSP_OF_SERIES:
        for period, keep in periods.items():
            subset = errors.filter(pl.col("time_series_id") == series, keep).with_columns(
                generation_fe_mw=pl.col("generation_mw")
                - pl.col("generation_mw").mean().over(within),
                error_fe_mw=pl.col("error_mw") - pl.col("error_mw").mean().over(within),
            )
            for grouping, column in groupings.items():
                groups = (
                    [("all", subset)]
                    if column is None
                    else [(str(k[0]), g) for k, g in subset.group_by(column)]
                )
                records.extend(
                    {
                        "time_series_id": series,
                        "period": period,
                        "grouping": grouping,
                        "group": key,
                        "regressor": regressor,
                        **group_fit(
                            rows=rows,
                            regressor=regressor,
                            interval=grouping in ("pooled", "lead_day"),
                        ),
                    }
                    for key, rows in groups
                    for regressor in regressors
                )
    table = pl.DataFrame(records)
    pooled = table.filter(
        pl.col("period") == "before_2026_07", pl.col("grouping") == "pooled"
    ).select("time_series_id", "regressor", pooled_slope="slope")
    return (
        table.join(pooled, on=["time_series_id", "regressor"], how="left")
        .with_columns(
            explained_own_mw=pl.col("slope") * pl.col("mean_regressor_mw"),
            explained_pooled_mw=pl.col("pooled_slope") * pl.col("mean_regressor_mw"),
        )
        .with_columns(
            [
                pl.when(pl.col("mean_error_mw").abs() >= MIN_MEAN_ERROR_MW)
                .then(pl.col(f"explained_{kind}_mw") / pl.col("mean_error_mw"))
                .alias(f"share_{kind}")
                for kind in ("own", "pooled")
            ]
        )
        .with_columns(label=pl.lit(LABEL))
        .sort(
            "time_series_id",
            "period",
            "grouping",
            pl.col("group").cast(pl.Int32, strict=False),
            "group",
            "regressor",
        )
    )


def baseline_748() -> pl.DataFrame:
    """Return experiment 748's series-28 midday bias by fold month, in this script's sign.

    Returns:
        `month`, `mean_error_mw_748` (reading minus median, the negated stored value),
        `share_below_median_748`, and `rows_748`.
    """
    diagnosis = json.loads(E748_DIAGNOSIS.read_text())
    return (
        pl.DataFrame(diagnosis["by_month_and_part"])
        .filter(pl.col("part") == "midday")
        .select(
            "month",
            mean_error_mw_748=-pl.col("mean_error_mw"),
            share_below_median_748=pl.col("share_below_median"),
            rows_748=pl.col("rows"),
        )
        .sort("month")
    )


def wrap(*, text: str) -> list[str]:
    """Split a subtitle into lines that fit the plot area."""
    return textwrap.wrap(text, width=SUBTITLE_CHARS)


def figure(*, errors: pl.DataFrame, table: pl.DataFrame, series: int) -> alt.TopLevelMixin:
    """Draw binned mean midday error against PV anomaly in MW, with the fitted lines.

    Args:
        errors: The rows from `midday_errors`.
        table: The fits from `fits`.
        series: The GSP series.

    Returns:
        The layered chart.
    """
    rows = errors.filter(pl.col("time_series_id") == series).sort("anomaly_mw")
    order = np.arange(rows.height)
    binned = (
        rows.with_columns(bin=pl.Series(order * N_BINS // rows.height))
        .group_by("bin")
        .agg(pl.col("anomaly_mw").mean(), pl.col("error_mw").mean(), rows=pl.len())
        .sort("bin")
        .with_columns(fit=pl.lit(DOTS))
    )
    pooled = table.filter(
        pl.col("time_series_id") == series,
        pl.col("grouping") == "pooled",
        pl.col("regressor") == "anomaly_mw",
    )
    x_range = (float(binned["anomaly_mw"].min()), float(binned["anomaly_mw"].max()))  # ty: ignore[invalid-argument-type]
    names = {
        "whole_year": "Fit, whole year",
        "before_2026_07": "Fit, valid times before 2026-07-01",
    }
    lines = pl.DataFrame(
        [
            {
                "fit": names[r["period"]],
                "anomaly_mw": x,
                "error_mw": r["intercept_mw"] + r["slope"] * x,
            }
            for r in pooled.iter_rows(named=True)
            for x in x_range
        ]
    )
    whole = pooled.filter(pl.col("period") == "whole_year").row(0, named=True)
    before = pooled.filter(pl.col("period") == "before_2026_07").row(0, named=True)
    mean_x, mean_y = whole["mean_regressor_mw"], whole["mean_error_mw"]
    reference = pl.DataFrame(
        {
            "fit": ["Slope -1 through the mean (solar missed one for one)"] * 2,
            "anomaly_mw": list(x_range),
            "error_mw": [mean_y - (x - mean_x) for x in x_range],
        }
    )
    dashes = {
        names["whole_year"]: [1, 0],
        names["before_2026_07"]: [6, 3],
        "Slope -1 through the mean (solar missed one for one)": [2, 2],
    }
    colours = {
        DOTS: t.ENSEMBLE_LINE,
        names["whole_year"]: t.BRAND_ORANGE,
        names["before_2026_07"]: t.DATA_BLUE,
        "Slope -1 through the mean (solar missed one for one)": t.BLACK_1,
    }
    colour = alt.Color(
        "fit:N",
        scale=alt.Scale(domain=list(colours), range=list(colours.values())),
        legend=alt.Legend(title=None, orient="top", direction="vertical", labelLimit=0),
    )
    x = alt.X(
        "anomaly_mw:Q",
        title="PV_Live solar output minus its usual level for the month and half-hour (MW)",
    )
    y = alt.Y(
        "error_mw:Q",
        title=["Error of the median forecast (MW)", "reading minus median; 0 is unbiased"],
    )
    dots = (
        alt.Chart(binned)
        .mark_circle(size=60, opacity=0.9)
        .encode(x=x, y=y, color=colour, tooltip=["anomaly_mw:Q", "error_mw:Q", "rows:Q"])  # ty: ignore[unresolved-attribute]
    )
    fit_lines = (
        alt.Chart(pl.concat([lines, reference]))
        .mark_line(strokeWidth=2)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=y,
            color=colour,
            strokeDash=alt.StrokeDash(
                "fit:N",
                scale=alt.Scale(domain=list(dashes), range=list(dashes.values())),
                legend=None,
            ),
        )
    )
    zero = alt.Chart(pl.DataFrame({"error_mw": [0.0]})).mark_rule(color=t.GRID).encode(y=y)  # ty: ignore[unresolved-attribute]
    subtitle = wrap(
        text=(
            f"Interim, ex-post PV_Live. Experiment 740's arm R, both seeds, valid times 09:00 to "
            f"15:30 UTC, 2025-11-01 to 2026-10-31. Grey dot: mean error in one of {N_BINS} "
            f"equal-count bins of the PV anomaly ({rows.height:,} rows). Slope, whole year: "
            f"{whole['slope']:.2f} (95% month-block interval {whole['slope_low']:.2f} to "
            f"{whole['slope_high']:.2f}), R² {whole['r2']:.3f}; before 2026-07-01: "
            f"{before['slope']:.2f} ({before['slope_low']:.2f} to {before['slope_high']:.2f})."
        )
    )
    return alt.layer(zero, dots, fit_lines).properties(
        width=WIDTH - 90,
        height=320,
        title=alt.TitleParams(
            text=f"{NAME_OF_SERIES[series]} GSP (series {series}): midday error against PV anomaly",
            subtitle=subtitle,
            anchor="start",
        ),
    )


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write the chart as SVG beside the page, optimise it with svgo, and check its size."""
    path = DOCS / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
    )
    size = path.stat().st_size
    if size > 500_000:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)


def report(*, table: pl.DataFrame, baseline: pl.DataFrame, errors: pl.DataFrame) -> None:
    """Print the compact report."""
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_float_precision(3)
    columns = [
        "time_series_id",
        "period",
        "group",
        "regressor",
        "rows",
        "mean_error_mw",
        "mean_regressor_mw",
        "slope",
        "slope_low",
        "slope_high",
        "r2",
        "explained_own_mw",
        "share_own",
        "explained_pooled_mw",
        "share_pooled",
    ]
    for grouping in ("pooled", "seed", "lead_day", "month"):
        print(f"\n== {grouping} fits ({LABEL}) ==")
        print(table.filter(pl.col("grouping") == grouping).select(columns))
    mine = (
        errors.filter(pl.col("time_series_id") == c48.SERIES_28)
        .group_by("month")
        .agg(mean_error_mw=pl.col("error_mw").mean(), rows=pl.len())
    )
    comparison = baseline.join(mine, on="month", how="left").with_columns(
        gap_mw=pl.col("mean_error_mw") - pl.col("mean_error_mw_748")
    )
    print(f"\n== series 28 midday mean error by fold month vs experiment 748 ({LABEL}) ==")
    print(comparison)
    by_month = (
        table.filter(pl.col("grouping") == "month")
        .group_by("time_series_id", "period", "regressor")
        .agg(r2_month_min=pl.col("r2").min(), r2_month_max=pl.col("r2").max())
    )
    summary = (
        table.filter(pl.col("grouping") == "pooled")
        .join(by_month, on=["time_series_id", "period", "regressor"], how="left")
        .select(
            "time_series_id",
            "period",
            "regressor",
            "mean_error_mw",
            "slope",
            "slope_low",
            "slope_high",
            "r2",
            "r2_month_min",
            "r2_month_max",
            "explained_own_mw",
            "explained_pooled_mw",
        )
        .sort("time_series_id", "period", "regressor")
    )
    print(f"\n== summary, pooled fits ({LABEL}) ==")
    print(summary)


def main() -> None:
    """Run the diagnostic, print the report, and write the tables and figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="one fold, shapes only, no writes")
    smoke = parser.parse_args().smoke
    pv = load_pvlive()
    alignment = check_alignment(pv=pv)
    print(f"== time alignment ({LABEL}) ==")
    print(alignment)
    months = (SMOKE_MONTH,) if smoke else c48.MONTHS
    errors = midday_errors(months=months, pv=pv)
    table = fits(errors=errors)
    baseline = baseline_748()
    if smoke:
        print(f"pv {pv.shape}, errors {errors.shape}, fits {table.shape}, 748 {baseline.shape}")
        print(errors.group_by("time_series_id", "seed").len().sort("time_series_id", "seed"))
        print(table.group_by("time_series_id", "period", "grouping").len().sort(pl.all()))
        return
    report(table=table, baseline=baseline, errors=errors)
    OUT.mkdir(parents=True, exist_ok=True)
    alignment.with_columns(label=pl.lit(LABEL)).write_parquet(OUT / "alignment.parquet")
    table.write_parquet(OUT / "fits.parquet")
    baseline.with_columns(label=pl.lit(LABEL)).write_parquet(OUT / "baseline_748.parquet")
    errors.with_columns(label=pl.lit(LABEL)).write_parquet(OUT / "midday_errors.parquet")
    for series in GSP_OF_SERIES:
        save(
            chart=figure(errors=errors, table=table, series=series),
            name=f"pvlive_error_vs_anomaly_series_{series}",
        )


if __name__ == "__main__":
    main()
