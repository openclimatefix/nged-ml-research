"""Decompose the solar network's autumn error of the median by month, year, and candidate cause.

This experiment fits nothing. It re-scores the stored monthly-refit forecasts of experiment 782's
family N0 (20 seeds) served at refit age 0 for the origin months of the first year (September to
December) and of both years (September and October repeat), and tests the plan's candidates. The
plan is the front matter of `docs/ml-experiments/00788-*/result.md`; this file holds no other
threshold.

- **Rows.** Daylight half-hours (sun elevation of 5 degrees or more) at the six metered solar
  farms with an observation, at every lead, origins from 2025-09-01 to 2026-10-31 except 2026-06-17
  to 2026-06-30 (experiment 782's gap). Origins whose 348 hours are not all observed are dropped.
- **Error.** `100 * (q50 - observed power) / stored effective capacity`, positive when the median
  is too high. The served median is the seed-averaged, row-sorted q50 of experiment 782's cells.
- **Intervals.** Origins fall in 4 blocks of 7 days per origin month. Every resample draws 4 blocks
  with replacement from the non-empty blocks of each month, with the same draws for every
  statistic.
- **Confirmatory block.** Origin months 2025-09 and 2025-10 are opened only once the file
  `reviews/verdict_788.md` in the experiment's data folder ends with `PASS`.
- **Privacy.** Farms get private labels drawn with `secrets`; the printed facts hold pooled numbers
  and ranges over the six farms, never a per-farm value, and months are named without a date.

```bash
.claude/scratch/run.sh ml-experiments/00788-*/e00788_decompose.py --block dev
.claude/scratch/run.sh ml-experiments/00788-*/e00788_decompose.py --block all
```
"""

import argparse
import itertools
import json
import secrets
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00666_common as common
import e00745_common as p745
import e00782_common as paths782
import numpy as np
import polars as pl
from studies.baselines import haurwitz_w_m2
from studies.power import scan_power
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00788-solar-autumn-bias-decomposition"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
VERDICT_PATH: Final[Path] = DATA_DIR / "reviews" / "verdict_788.md"
FACTS_PATH_DEV: Final[Path] = DATA_DIR / "facts_dev.json"
FACTS_PATH_ALL: Final[Path] = DATA_DIR / "facts_all.json"
PRIVATE_DIR: Final[Path] = DATA_DIR / "private"
BLOCK_PATH: Final[Path] = DATA_DIR / "block_sums.parquet"

MIN_ELEVATION_DEG: Final[float] = 5.0
KENS_ELEVATION_DEG: Final[float] = 10.0
HORIZON_HOURS: Final[int] = 348
GAP_FIRST: Final[date] = date(2026, 6, 17)
GAP_LAST: Final[date] = date(2026, 6, 30)
N_BLOCKS: Final[int] = 4
MIN_BLOCKS: Final[int] = 3
RESAMPLES: Final[int] = 20_000
RNG_SEED: Final[int] = 788
LEVEL: Final[float] = 95.0
CONTROL_LIMIT: Final[float] = 0.05
SEEDS: Final[tuple[int, ...]] = tuple(range(300, 320))
FIRST_MONTH: Final[date] = date(2025, 9, 1)
N_MONTHS: Final[int] = 14
CONF_MONTH_INDEX: Final[tuple[int, ...]] = (0, 1)
"""Months 2025-09 and 2025-10, which experiment 782 never scored."""
REPEATED: Final[tuple[tuple[int, int], ...]] = ((0, 12), (1, 13))
"""Index pairs (first year, second year) of the two calendar months that repeat."""
ELEVATION_EDGES: Final[tuple[float, ...]] = (5.0, 10.0, 20.0, 30.0, 40.0, 91.0)
DAY_AHEAD_HOURS: Final[tuple[float, float]] = (24.0, 48.0)
"""Day-ahead rows: 12 to 36 hours after the 12:00 UTC origin, so 24 to 48 hours after the run."""
RECENT_PEAK_DAYS: Final[int] = 60
ENVELOPE_HALF_WINDOW_DAYS: Final[int] = 15
ENVELOPE_QUANTILE: Final[float] = 0.9
MIN_PRESENT_SHARE: Final[float] = 0.9

p745.require_attributes(
    required={paths782: ("fit_path", "month_add", "CELL_DIR"), common: ("QUANTILES",)}
)
MIN_HALF_HOURS_FOR_K: Final[int] = 8


def observed_power() -> pl.DataFrame:
    """Return `time_series_id`, `valid_time`, and observed power over the stored capacity."""
    sites = pv_sites().select("time_series_id", "effective_capacity_mw")
    return (
        scan_power()
        .filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
        .select("time_series_id", valid_time="time", power="power")
        .collect()
        .join(sites, on="time_series_id")
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "valid_time",
            actual=pl.col("power") / pl.col("effective_capacity_mw"),
        )
        .filter(pl.col("actual").is_finite())
    )


def forecast_clear_sky_index(*, first_init: datetime, last_init: datetime) -> pl.DataFrame:
    """Return K_ens per farm, run, and valid date, as experiment 775 defines it.

    K_ens is the sum over sun-up half-hours (elevation of 10 degrees or more) of the ensemble-mean
    shortwave radiation, over the sum of the Haurwitz clear-sky value, from experiment 745's
    arm C inputs; the runs are at 00 UTC, at least 9 hours before the 12:00 UTC origin.
    """
    pieces = [
        pl.scan_parquet(p745.solar_inputs_dir(inputs="C") / f"{site}.parquet")
        .filter((pl.col("init_time") >= first_init) & (pl.col("init_time") < last_init))
        .select("time_series_id", "init_time", "time", "ghi_mean", "elevation_deg")
        .collect()
        for site in pv_sites()["site"].to_list()
    ]
    frame = pl.concat(pieces)
    if not ((frame["init_time"].dt.hour() == 0) & (frame["init_time"].dt.minute() == 0)).all():
        msg = "a weather run is not at 00 UTC, so it may look ahead of the 12:00 UTC origin"
        raise AssertionError(msg)
    sun_up = frame.filter(pl.col("elevation_deg") >= KENS_ELEVATION_DEG)
    clear = haurwitz_w_m2(apparent_zenith_deg=90.0 - sun_up["elevation_deg"].to_numpy())
    return (
        sun_up.with_columns(
            clear_sky=pl.Series(clear),
            valid_date=(pl.col("time") - pl.duration(minutes=15)).dt.date(),
        )
        .group_by("time_series_id", "init_time", "valid_date")
        .agg(n=pl.len(), ghi=pl.col("ghi_mean").sum(), clear=pl.col("clear_sky").sum())
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            nwp_init_time="init_time",
            valid_date="valid_date",
            kens=pl.when(pl.col("n") >= MIN_HALF_HOURS_FOR_K).then(pl.col("ghi") / pl.col("clear")),
        )
    )


def month_of(*, index: int) -> date:
    """Return the first day of the origin month with this index (0 is September, first year)."""
    return paths782.month_add(start=FIRST_MONTH, months=index)


def month_label(*, index: int) -> str:
    """Return the calendar month's name and a year number, without a date."""
    year = "first year" if index < 12 else "second year"
    return f"{month_of(index=index):%B}, {year}"


def require_verdict() -> None:
    """Raise unless the Opus verdict file ends with a line that reads PASS."""
    if not VERDICT_PATH.exists():
        msg = f"{VERDICT_PATH} is missing: the confirmatory months stay closed"
        raise PermissionError(msg)
    lines = [line.strip() for line in VERDICT_PATH.read_text().splitlines() if line.strip()]
    if not lines or lines[-1] != "PASS":
        msg = f"{VERDICT_PATH} does not end with PASS: the confirmatory months stay closed"
        raise PermissionError(msg)


def served_month(*, index: int) -> pl.DataFrame:
    """Return the seed-averaged, row-sorted forecast of the refit that opens this origin month.

    Args:
        index: The origin month's index; the refit is on its first day (refit age 0).

    Returns:
        One row per farm, run, and valid time with the median `q50` and the capacity scale
        `new_mw` of the fit, in MW, over origins of the month.
    """
    start = datetime.combine(month_of(index=index), datetime.min.time(), tzinfo=UTC)
    end = datetime.combine(
        paths782.month_add(start=month_of(index=index), months=1), datetime.min.time(), tzinfo=UTC
    )
    keys = ["time_series_id", "init_time", "time"]
    pieces = [
        pl.scan_parquet(paths782.fit_path(family="N0", refit=start, seed=seed))
        .filter((pl.col("init_time") >= start) & (pl.col("init_time") < end))
        .select(
            pl.col("time_series_id").cast(pl.Int8), "init_time", "time", "new_mw", *common.QUANTILES
        )
        .collect()
        for seed in SEEDS
    ]
    merged = (
        pl.concat(pieces)
        .group_by(keys)
        .agg(pl.col("new_mw").mean(), *[pl.col(q).mean() for q in common.QUANTILES], n=pl.len())
    )
    if not (merged["n"] == len(SEEDS)).all():
        msg = f"month index {index}: a row is missing from some seed's table"
        raise ValueError(msg)
    values = np.sort(merged.select(list(common.QUANTILES)).to_numpy(), axis=1)
    median = values[:, common.QUANTILES.index("q50")]
    return merged.select(*keys, "new_mw").with_columns(q50=pl.Series(median))


def build_rows(*, indices: list[int]) -> pl.DataFrame:
    """Return the scored daylight rows of the given origin months, with errors in points.

    Args:
        indices: The origin-month indices to read.

    Returns:
        One row per farm and half-hour with `err` (the median's error), `pl_err` (the error of
        the physics-based power estimate), `q50_pts` (the median in points of capacity), the
        elevation, the lead, and the block, month, and day-ahead flag.
    """
    sites = pv_sites()
    observed = observed_power()
    last_observed = observed.select(pl.col("valid_time").max()).item()
    capacity = sites.select(pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw")
    meta = pl.concat(
        [
            pl.read_parquet(
                p745.solar_inputs_dir(inputs="PM") / f"{site}.parquet",
                columns=["time_series_id", "init_time", "time", "elevation_deg", "pl_mean"],
            )
            for site in sites["site"].to_list()
        ]
    ).with_columns(pl.col("time_series_id").cast(pl.Int8))
    pieces = []
    for index in indices:
        frame = (
            served_month(index=index)
            .join(capacity, on="time_series_id")
            .join(meta, on=["time_series_id", "init_time", "time"], how="left")
            .join(
                observed.rename({"valid_time": "time"}),
                on=["time_series_id", "time"],
                how="left",
            )
            .with_columns(origin_date=pl.col("init_time").dt.date(), month_index=pl.lit(index))
            .filter(
                ~pl.col("origin_date").is_between(GAP_FIRST, GAP_LAST)
                & (pl.col("init_time") + pl.duration(hours=HORIZON_HOURS) <= last_observed)
            )
        )
        if frame["elevation_deg"].null_count() > 0:
            msg = f"month index {index}: rows without an input row"
            raise ValueError(msg)
        pieces.append(frame)
    frame = pl.concat(pieces).filter(
        (pl.col("elevation_deg") >= MIN_ELEVATION_DEG) & pl.col("actual").is_finite()
    )
    lead_hours = (pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0
    return frame.with_columns(
        err=100.0 * (pl.col("q50") / pl.col("cap_mw") - pl.col("actual")),
        pl_err=100.0 * (pl.col("pl_mean") * pl.col("new_mw") / pl.col("cap_mw") - pl.col("actual")),
        q50_pts=100.0 * pl.col("q50") / pl.col("cap_mw"),
        obs_pts=100.0 * pl.col("actual"),
        day_ahead=(lead_hours >= DAY_AHEAD_HOURS[0]) & (lead_hours < DAY_AHEAD_HOURS[1]),
        block=((pl.col("init_time").dt.day() - 1) // 7).clip(upper_bound=N_BLOCKS - 1),
        valid_date=(pl.col("time") - pl.duration(minutes=15)).dt.date(),
    )


class Blocks:
    """Per-month, per-block sums of statistics, resampled by drawing blocks within months."""

    def __init__(self, *, rows: pl.DataFrame, columns: list[str]) -> None:
        """Sum each column and the row count over (month index, block).

        Args:
            rows: Rows with `month_index`, `block`, and the columns.
            columns: The columns to sum.

        Raises:
            ValueError: If a month has fewer than `MIN_BLOCKS` non-empty blocks.
        """
        self.columns = columns
        self.months = sorted(rows["month_index"].unique().to_list())
        grouped = rows.group_by("month_index", "block").agg(
            *[pl.col(c).sum().alias(c) for c in columns], n=pl.len()
        )
        self.sums = np.zeros((len(self.months), N_BLOCKS, len(columns)))
        self.count = np.zeros((len(self.months), N_BLOCKS))
        for row in grouped.iter_rows(named=True):
            i = self.months.index(row["month_index"])
            self.count[i, row["block"]] = row["n"]
            for j, column in enumerate(columns):
                self.sums[i, row["block"], j] = row[column]
        nonempty = (self.count > 0).sum(axis=1)
        if (nonempty < MIN_BLOCKS).any():
            bad = [self.months[i] for i in np.flatnonzero(nonempty < MIN_BLOCKS)]
            msg = f"months {bad} have fewer than {MIN_BLOCKS} non-empty blocks"
            raise ValueError(msg)
        self.ids = [np.flatnonzero(self.count[i] > 0) for i in range(len(self.months))]

    def point(self) -> np.ndarray:
        """Return the pooled mean of every column per month, shape (months, columns)."""
        return self.sums.sum(axis=1) / self.count.sum(axis=1)[:, None]

    def resample(self) -> np.ndarray:
        """Return the month means of every resample, shape (resamples, months, columns)."""
        rng = np.random.default_rng(RNG_SEED)
        out = np.zeros((RESAMPLES, len(self.months), len(self.columns)))
        for i, ids in enumerate(self.ids):
            picks = ids[rng.integers(0, len(ids), size=(RESAMPLES, len(ids)))]
            out[:, i, :] = (
                self.sums[i][picks].sum(axis=1) / self.count[i][picks].sum(axis=1)[:, None]
            )
        return out


def interval(*, draws: np.ndarray) -> list[float]:
    """Return the central `LEVEL`% interval of the draws along the first axis."""
    tail = (100.0 - LEVEL) / 2.0
    return [float(x) for x in np.percentile(draws, [tail, 100.0 - tail], axis=0)]


def trend_matrix(*, months: list[int]) -> np.ndarray:
    """Return the pseudo-inverse of the design of month-of-year effects plus a linear trend.

    The trend is in points per year, so the time column is the month index over 12.
    """
    design = np.zeros((len(months), 13))
    for row, index in enumerate(months):
        design[row, index % 12] = 1.0
        design[row, 12] = index / 12.0
    used = [c for c in range(13) if design[:, c].any()]
    return np.linalg.pinv(design[:, used])


def gather_error_facts(*, rows: pl.DataFrame, months: list[int]) -> dict[str, Any]:
    """Return E(y, m), the contrasts S, D, and R, the verdict, and the farm-level ranges.

    Args:
        rows: The scored rows of the months.
        months: The month indices in the rows.

    Returns:
        The printed facts of the error decomposition.
    """
    stats = Blocks(rows=rows, columns=["err", "q50_pts", "obs_pts"])
    point = stats.point()
    draws = stats.resample()
    where = {m: i for i, m in enumerate(stats.months)}
    table = {
        month_label(index=m): {
            "E": float(point[where[m], 0]),
            "interval": interval(draws=draws[:, where[m], 0]),
            "mean_forecast_points": float(point[where[m], 1]),
            "n": int(stats.count[where[m]].sum()),
        }
        for m in stats.months
    }
    facts: dict[str, Any] = {"error_by_month": table}
    pairs = [(a, b) for a, b in REPEATED if a in where and b in where]
    if pairs:
        diffs = np.stack([draws[:, where[b], 0] - draws[:, where[a], 0] for a, b in pairs], axis=1)
        point_diff = np.array([point[where[b], 0] - point[where[a], 0] for a, b in pairs])
        d_draws = diffs.mean(axis=1)
        facts["D"] = {
            "point": float(point_diff.mean()),
            "interval": interval(draws=d_draws),
            "per_month_second_minus_first": {
                month_of(index=a).strftime("%B"): float(point[where[b], 0] - point[where[a], 0])
                for a, b in pairs
            },
        }
        inverse = trend_matrix(months=stats.months)
        facts["R_trend_points_per_year"] = {
            "point": float((inverse @ point[:, 0])[-1]),
            "interval": interval(draws=(draws[:, :, 0] @ inverse.T)[:, -1]),
        }
        autumn_second = float(np.mean([point[where[b], 0] for _, b in pairs]))
        facts["autumn_second_year_mean_error"] = autumn_second
        facts["arithmetic_degradation_points"] = degradation_arithmetic(
            mean_output=float(np.mean([point[where[b], 2] for _, b in pairs]))
        )
    farms = farm_ranges(rows=rows, months=months)
    facts["across_farms"] = farms
    return facts


def degradation_arithmetic(*, mean_output: float) -> dict[str, float]:
    """Return the most that 0.5% of output per year can explain, in points of capacity."""
    return {
        "mean_daylight_observed_output_points": mean_output,
        "half_percent_of_mean_output_points": 0.005 * mean_output,
        "half_percent_of_full_output_points": 0.5,
    }


def farm_ranges(*, rows: pl.DataFrame, months: list[int]) -> dict[str, Any]:
    """Return, per month, the range of the six farms' errors and how many farms are negative.

    The private per-farm table goes to the data folder under labels drawn with `secrets`.
    """
    ids = sorted(rows["time_series_id"].unique().to_list())
    order = list(range(len(ids)))
    secrets.SystemRandom().shuffle(order)
    labels = {int(i): f"farm-{order[k] + 1}" for k, i in enumerate(ids)}
    per = rows.group_by("time_series_id", "month_index").agg(E=pl.col("err").mean())
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    per.with_columns(
        label=pl.col("time_series_id").replace_strict(labels, return_dtype=pl.String)
    ).drop("time_series_id").write_parquet(PRIVATE_DIR / "farm_month_errors.parquet")
    out: dict[str, Any] = {}
    for month in months:
        values = per.filter(pl.col("month_index") == month)["E"].to_numpy()
        out[month_label(index=month)] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "farms_with_negative_error": int((values < 0).sum()),
            "farms": len(values),
        }
    return out


def scale_facts(*, rows: pl.DataFrame, months: list[int], point_error: dict[int, float]) -> dict:
    """Return the capacity-scale tests (a): scale against stored and recent-peak capacity.

    Args:
        rows: The scored rows.
        months: The month indices.
        point_error: E(m) by month index.

    Returns:
        Ratios by refit pooled over farms (min, median, max over the farms of the refit), the
        correlation of E(m) with the mean ratio, and the scale error each month would need.
    """
    sites = pv_sites()
    observed = observed_power()
    capacity = sites.select(pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw")
    observed = observed.join(capacity, on="time_series_id").with_columns(
        power_mw=pl.col("actual") * pl.col("cap_mw")
    )
    scales = rows.group_by("month_index", "time_series_id").agg(
        new_mw=pl.col("new_mw").first(), cap_mw=pl.col("cap_mw").first()
    )
    out: dict[str, Any] = {}
    stored_mean: list[float] = []
    recent_mean: list[float] = []
    for month in months:
        refit = datetime.combine(month_of(index=month), datetime.min.time(), tzinfo=UTC)
        recent = (
            observed.filter(
                (pl.col("valid_time") >= refit - timedelta(days=RECENT_PEAK_DAYS))
                & (pl.col("valid_time") < refit)
            )
            .group_by("time_series_id")
            .agg(recent_peak_mw=pl.col("power_mw").quantile(0.999, interpolation="linear"))
        )
        joined = scales.filter(pl.col("month_index") == month).join(recent, on="time_series_id")
        vs_stored = (joined["new_mw"] / joined["cap_mw"]).to_numpy()
        vs_recent = (joined["new_mw"] / joined["recent_peak_mw"]).to_numpy()
        out[month_label(index=month)] = {
            "scale_over_stored_capacity": [
                float(vs_stored.min()),
                float(np.median(vs_stored)),
                float(vs_stored.max()),
            ],
            "scale_over_recent_peak": [
                float(vs_recent.min()),
                float(np.median(vs_recent)),
                float(vs_recent.max()),
            ],
        }
        stored_mean.append(float(vs_stored.mean()))
        recent_mean.append(float(vs_recent.mean()))
    errors = np.array([point_error[m] for m in months])
    out["correlation_error_with_scale_over_stored"] = float(np.corrcoef(errors, stored_mean)[0, 1])
    out["correlation_error_with_scale_over_recent_peak"] = float(
        np.corrcoef(errors, recent_mean)[0, 1]
    )
    return out


def physics_facts(*, rows: pl.DataFrame, months: list[int]) -> dict[str, Any]:
    """Return the physics-based power estimate's error beside the network's error by month.

    Both are on day-ahead rows (12 to 36 hours after the origin), in points of capacity.
    """
    day = rows.filter(pl.col("day_ahead"))
    stats = Blocks(rows=day, columns=["err", "pl_err"])
    point = stats.point()
    draws = stats.resample()
    where = {m: i for i, m in enumerate(stats.months)}
    out: dict[str, Any] = {}
    for m in months:
        out[month_label(index=m)] = {
            "network_error_day_ahead": float(point[where[m], 0]),
            "physics_error_day_ahead": float(point[where[m], 1]),
            "physics_interval": interval(draws=draws[:, where[m], 1]),
        }
    return out


def clear_sky_facts(*, rows: pl.DataFrame, months: list[int]) -> dict[str, Any]:
    """Return the weather model's clear-sky index bias against an observed clear-sky index.

    The forecast index K_ens is experiment 775's, from the ensemble-mean shortwave radiation over
    the Haurwitz clear-sky value. The observed index is each farm-day's observed energy over the
    farm's clear-day envelope: the 0.9 quantile of the daily energy of days within 15 days of the
    same day of the year in the three years of inputs. The two indices differ in scale, so only the
    month-to-month change of their difference (the anomaly) is read.
    """
    first_init = datetime(2025, 8, 1, tzinfo=UTC)
    kens = forecast_clear_sky_index(
        first_init=first_init, last_init=datetime(2026, 11, 2, tzinfo=UTC)
    )
    sites = pv_sites()
    daily = []
    for site in sites["site"].to_list():
        frame = (
            pl.read_parquet(
                p745.solar_inputs_dir(inputs="PM") / f"{site}.parquet",
                columns=["time_series_id", "init_time", "time", "elevation_deg", "actual"],
            )
            .with_columns(lead=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0)
            .filter(
                (pl.col("lead") >= DAY_AHEAD_HOURS[0])
                & (pl.col("lead") < DAY_AHEAD_HOURS[1])
                & (pl.col("elevation_deg") >= KENS_ELEVATION_DEG)
            )
            .with_columns(valid_date=(pl.col("time") - pl.duration(minutes=15)).dt.date())
            .group_by("time_series_id", "valid_date")
            .agg(
                energy=pl.col("actual").sum(),
                present=(pl.col("actual").is_not_null() & pl.col("actual").is_finite()).mean(),
                n=pl.len(),
            )
            .filter(pl.col("present") >= MIN_PRESENT_SHARE)
        )
        daily.append(frame)
    days = pl.concat(daily).with_columns(
        doy=pl.col("valid_date").dt.ordinal_day(),
        time_series_id=pl.col("time_series_id").cast(pl.Int8),
    )
    envelopes = []
    for farm in days["time_series_id"].unique().to_list():
        sub = days.filter(pl.col("time_series_id") == farm)
        doy = sub["doy"].to_numpy()
        energy = sub["energy"].to_numpy()
        table = []
        for centre in range(1, 367):
            gap = np.abs(doy - centre)
            gap = np.minimum(gap, 366 - gap)
            chosen = energy[gap <= ENVELOPE_HALF_WINDOW_DAYS]
            table.append((farm, centre, float(np.quantile(chosen, ENVELOPE_QUANTILE))))
        envelopes.append(
            pl.DataFrame(table, schema=["time_series_id", "doy", "envelope"], orient="row")
        )
    envelope = pl.concat(envelopes).with_columns(pl.col("time_series_id").cast(pl.Int8))
    observed_index = days.join(envelope, on=["time_series_id", "doy"]).with_columns(
        k_obs=pl.col("energy") / pl.col("envelope")
    )
    paired = (
        rows.filter(pl.col("day_ahead"))
        .select("time_series_id", "init_time", "valid_date", "month_index")
        .unique()
        .join(
            kens.rename({"nwp_init_time": "init_time"}),
            on=["time_series_id", "init_time", "valid_date"],
        )
        .join(
            observed_index.select("time_series_id", "valid_date", "k_obs"),
            on=["time_series_id", "valid_date"],
        )
        .drop_nulls(["kens", "k_obs"])
        .with_columns(diff=pl.col("kens") - pl.col("k_obs"))
        .with_columns(
            block=((pl.col("init_time").dt.day() - 1) // 7).clip(upper_bound=N_BLOCKS - 1)
        )
    )
    stats = Blocks(rows=paired, columns=["diff", "kens", "k_obs"])
    point = stats.point()
    grand = float(point[:, 0].mean())
    out: dict[str, Any] = {}
    for m in months:
        i = stats.months.index(m)
        out[month_label(index=m)] = {
            "kens_minus_observed": float(point[i, 0]),
            "anomaly_of_difference": float(point[i, 0] - grand),
            "forecast_index": float(point[i, 1]),
            "observed_index": float(point[i, 2]),
        }
    day = rows.filter(pl.col("day_ahead"))
    errors = np.array(
        [
            float(day.filter(pl.col("month_index") == m)["err"].to_numpy().mean())
            for m in stats.months
        ]
    )
    out["correlation_error_with_difference"] = float(np.corrcoef(errors, point[:, 0])[0, 1])
    return out


def elevation_facts(*, rows: pl.DataFrame) -> dict[str, Any]:
    """Return the mean error by sun-elevation bin, autumn months against the other months."""
    autumn = pl.col("month_index").is_in([0, 1, 12, 13])
    out: dict[str, Any] = {}
    for label, selector in (("autumn_both_years", autumn), ("other_months", ~autumn)):
        subset = rows.filter(selector)
        per_bin = {}
        for low, high in itertools.pairwise(ELEVATION_EDGES):
            inside = subset.filter(
                (pl.col("elevation_deg") >= low) & (pl.col("elevation_deg") < high)
            )
            per_bin[f"{low:.0f}-{high:.0f}"] = {
                "mean_error": float(inside["err"].to_numpy().mean()) if inside.height else None,
                "share_of_rows": inside.height / subset.height,
            }
        out[label] = per_bin
    return out


def control_facts(*, rows: pl.DataFrame) -> dict[str, Any]:
    """Compare E(m) with experiment 782's stored age-0 cells, for the months both scored."""
    gaps: dict[str, float] = {}
    for index in range(2, N_MONTHS):
        month = month_of(index=index)
        path = paths782.CELL_DIR / f"N0_{month:%Y-%m}_a0.parquet"
        if not path.exists() or index not in set(rows["month_index"].unique().to_list()):
            continue
        cell = pl.read_parquet(path, columns=["err", "elevation_deg"]).filter(
            pl.col("elevation_deg") >= MIN_ELEVATION_DEG
        )
        mine = float(rows.filter(pl.col("month_index") == index)["err"].to_numpy().mean())
        gaps[month_label(index=index)] = float(abs(mine - cell["err"].to_numpy().mean()))
    worst = max(gaps.values())
    return {
        "max_abs_gap_to_experiment_782_cells": worst,
        "gaps": gaps,
        "passes": bool(worst < CONTROL_LIMIT),
    }


def decide(*, facts: dict[str, Any]) -> dict[str, Any]:
    """Apply the plan's verdict mapping to the error facts of the full run."""
    table = facts["error_by_month"]
    first = {
        m: table[month_label(index=a)] for m, (a, _) in zip(("Sep", "Oct"), REPEATED, strict=True)
    }
    second = {
        m: table[month_label(index=b)] for m, (_, b) in zip(("Sep", "Oct"), REPEATED, strict=True)
    }
    d_point = facts["D"]["point"]
    d_low, d_high = facts["D"]["interval"]
    autumn_second = facts["autumn_second_year_mean_error"]
    s_negative = all(first[m]["interval"][1] < 0 for m in first)
    s_half = all(second[m]["E"] < 0 and first[m]["E"] <= 0.5 * second[m]["E"] for m in first)
    d_small = (d_low <= 0 <= d_high) or abs(d_point) < 0.5 * abs(autumn_second)
    seasonal = bool(s_negative and s_half and d_small)
    trend = bool(d_high < 0 and abs(d_point) >= 0.5 * abs(autumn_second) and not s_negative)
    if not facts["control"]["passes"]:
        verdict = "inconclusive"
    elif seasonal:
        verdict = "supported"
    elif trend:
        verdict = "refuted"
    else:
        verdict = "partly supported"
    return {
        "s_both_negative": s_negative,
        "s_at_least_half_of_second_year": s_half,
        "d_small": bool(d_small),
        "seasonal_reading_holds": seasonal,
        "trend_reading_holds": trend,
        "verdict": verdict,
    }


def main() -> None:
    """Run the dev block, or the full run once the verdict file ends with PASS."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("dev", "all"), required=True)
    args = parser.parse_args()
    if args.block == "all":
        require_verdict()
    months = list(range(2, N_MONTHS)) if args.block == "dev" else list(range(N_MONTHS))
    rows = build_rows(indices=months)
    print(f"rows: {rows.height:,} daylight half-hours with an observation", flush=True)
    facts: dict[str, Any] = {"block": args.block, "rows": rows.height}
    try:
        facts["control"] = control_facts(rows=rows)
        facts.update(gather_error_facts(rows=rows, months=months))
        point_error = {m: facts["error_by_month"][month_label(index=m)]["E"] for m in months}
        facts["capacity_scale"] = scale_facts(rows=rows, months=months, point_error=point_error)
        facts["physics_estimate"] = physics_facts(rows=rows, months=months)
        facts["clear_sky_index"] = clear_sky_facts(rows=rows, months=months)
        facts["elevation_bins"] = elevation_facts(rows=rows)
        if args.block == "all":
            facts["decision"] = decide(facts=facts)
    except ValueError as error:
        if "non-empty blocks" not in str(error):
            raise
        facts["decision"] = {"verdict": "inconclusive", "reason": str(error)}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = FACTS_PATH_DEV if args.block == "dev" else FACTS_PATH_ALL
    path.write_text(json.dumps(facts, indent=2) + "\n")
    print(json.dumps(facts, indent=2), flush=True)


if __name__ == "__main__":
    main()
