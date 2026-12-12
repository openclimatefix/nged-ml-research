"""Test whether the larger second-autumn solar error comes from a data fault or an ENS model change.

The plan is the front matter of `docs/ml-experiments/00790-*/result.md`; this file holds no other
threshold. Nothing is fitted. Part 1 re-scores the stored forecasts that experiment 788 scored
(`e00788_decompose.build_rows`) farm by farm. Part 2 compares the stored ensemble irradiance
(experiment 745's arm C inputs, `ghi_mean`) with CAMS and ERA5 irradiance at each farm's cell.

- **Farms.** Only counts and ranges over the six farms are printed. The per-farm table is written
  to the private data folder under labels drawn with `secrets`, and no label or farm identity goes
  to a committed file.
- **Months.** Months are named with "first year" and "second year"; no calendar date of a farm's
  series is printed. Cycle dates are ECMWF's, taken from its change log, and are not a farm's data.
- **Part 2 windows.** S2 compares 12 May to 31 October of the second year with the same window of
  the first year, and S1 compares the first year with the year before it (cycle 49r1 of 2024-11-12
  falls between them). Intervals resample 7-day blocks of days, 20,000 times, at 95%.

```bash
.claude/scratch/run.sh ml-experiments/00790-*/e00790_analysis.py
```
"""

import json
import secrets
from datetime import date
from pathlib import Path
from typing import Any, Final

import e00745_common as p745
import e00788_decompose as e788
import numpy as np
import polars as pl
from studies.pv_dataset import CAMS_PATH, nearest_era5_cell, pv_sites, read_era5
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

SLUG: Final[str] = "00790-solar-autumn-data-glitch-and-ens-model-change"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
PRIVATE_DIR: Final[Path] = DATA_DIR / "private"
CAMS_EXTENSION: Final[Path] = (
    REPO_DATA_DIR
    / "studies/weather/CAMS/site_points/beam_diffuse_cams_2026-09-11_2026-10-31.parquet"
)
CLEANED_PATH: Final[str] = str(REPO_DATA_DIR / "NGED" / "cleaned_power_time_series.delta")
YEAR_FIRST: Final[int] = 2025
YEAR_SECOND: Final[int] = 2026
CYCLES: Final[dict[str, date]] = {
    "IFS cycle 49r1 (stochastic perturbations, land surface)": date(2024, 11, 12),
    "IFS cycle 50r1 (revised convection and cloud microphysics)": date(2026, 5, 12),
}
"""ECMWF's dates, from the change log at confluence.ecmwf.int (FCST, Changes to the system)."""
WINDOW_FIRST_DAY: Final[tuple[int, int]] = (5, 12)
WINDOW_LAST_DAY: Final[tuple[int, int]] = (10, 31)
AUTUMN_MONTHS: Final[tuple[int, ...]] = (9, 10)
DAY_AHEAD_HOURS: Final[tuple[float, float]] = (24.0, 48.0)
RESAMPLES: Final[int] = 20_000
RNG_SEED: Final[int] = 790
LEVEL: Final[float] = 95.0
CLEAR_DAY_K: Final[float] = 0.8
MIN_CLEAR_DAYS: Final[int] = 3
DAYTIME_STAMP_HOURS: Final[tuple[int, int]] = (8, 15)
DAYTIME_HALF_HOURS_PER_DAY: Final[int] = 16
ERA5_LAST_DAY: Final[date] = date(2026, 9, 9)
"""The last day with all 24 hours in the ERA5 download, which is trimmed at 23:00 on 2026-09-10."""
DROP_SHARE_CHANGE_FLAG: Final[float] = 0.10
YIELD_DROP_FLAG: Final[float] = 0.10
MIN_SPLIT_MONTHS: Final[int] = 3

p745.require_attributes(required={e788: ("build_rows", "observed_power", "N_MONTHS")})


def interval(*, draws: np.ndarray) -> list[float]:
    """Return the central `LEVEL`% interval of the draws."""
    tail = (100.0 - LEVEL) / 2.0
    return [float(x) for x in np.percentile(draws, [tail, 100.0 - tail])]


def farm_labels(*, ids: list[int]) -> dict[int, str]:
    """Return private labels drawn from the operating system's entropy."""
    order = list(range(len(ids)))
    secrets.SystemRandom().shuffle(order)
    return {int(i): f"farm-{order[k] + 1}" for k, i in enumerate(sorted(ids))}


def part1_errors(*, rows: pl.DataFrame) -> dict[str, Any]:
    """Return the per-farm change of the autumn error, the leave-one-farm-out D, and sign counts.

    D is the mean over September and October of (second-year error minus first-year error), as
    experiment 788 defines it, pooled over half-hours; the equal-weight D averages the six farms'
    own monthly means first.
    """
    autumn = rows.filter(pl.col("month_index").is_in([0, 1, 12, 13]))
    ids = sorted(autumn["time_series_id"].unique().to_list())

    def pooled_d(*, frame: pl.DataFrame) -> float:
        monthly = frame.group_by("month_index").agg(E=pl.col("err").mean())
        e = {r["month_index"]: r["E"] for r in monthly.iter_rows(named=True)}
        return float(np.mean([e[12] - e[0], e[13] - e[1]]))

    pooled = pooled_d(frame=autumn)
    per_farm = autumn.group_by("time_series_id", "month_index").agg(E=pl.col("err").mean())
    farm_d: dict[int, float] = {}
    for farm in ids:
        e = {
            r["month_index"]: r["E"]
            for r in per_farm.filter(pl.col("time_series_id") == farm).iter_rows(named=True)
        }
        farm_d[farm] = float(np.mean([e[12] - e[0], e[13] - e[1]]))
    leave_out = [pooled_d(frame=autumn.filter(pl.col("time_series_id") != f)) for f in ids]
    labels = farm_labels(ids=ids)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"label": [labels[f] for f in ids], "change": [farm_d[f] for f in ids]}
    ).write_parquet(PRIVATE_DIR / "farm_change.parquet")
    values = np.array(list(farm_d.values()))
    return {
        "D_pooled": pooled,
        "D_equal_weight_over_farms": float(values.mean()),
        "farms_with_same_sign_as_D": int((np.sign(values) == np.sign(pooled)).sum()),
        "farms": len(ids),
        "farm_change_min_max": [float(values.min()), float(values.max())],
        "leave_one_farm_out_D_min_max": [float(min(leave_out)), float(max(leave_out))],
        "largest_relative_move_when_dropping_one_farm": float(
            max(abs(x - pooled) for x in leave_out) / abs(pooled)
        ),
    }


def part1_cleaning() -> dict[str, Any]:
    """Return the share of daytime half-hours without a cleaned, non-zero reading, in each autumn.

    Daytime half-hours are those stamped 08:00 to 15:30 UTC, 16 a day, which are above the horizon
    in September and October; night rows are left out because the cleaned table holds almost none
    from the second spring on.
    """
    sites = pv_sites()
    ids = sites["time_series_id"].to_list()
    cleaned = (
        pl.scan_delta(CLEANED_PATH)
        .filter(pl.col("time_series_id").is_in(ids))
        .select("time_series_id", "time", "power", "drop_reason")
        .with_columns(
            month=pl.col("time").dt.month(),
            year=pl.col("time").dt.year(),
        )
        .filter(
            pl.col("month").is_in(AUTUMN_MONTHS)
            & pl.col("year").is_in([YEAR_FIRST, YEAR_SECOND])
            & pl.col("time").dt.hour().is_between(*DAYTIME_STAMP_HOURS)
        )
        .group_by("time_series_id", "year")
        .agg(
            clean=(pl.col("drop_reason").is_null() & (pl.col("power") != 0.0)).sum(),
            flagged=pl.col("drop_reason").is_not_null().sum(),
        )
        .collect()
    )
    if cleaned.height != 2 * len(ids):
        msg = "the cleaned table lacks a farm or an autumn"
        raise ValueError(msg)
    days = {YEAR_FIRST: 61, YEAR_SECOND: 61}
    shares: dict[int, dict[int, float]] = {}
    flagged: dict[int, dict[int, float]] = {}
    for row in cleaned.iter_rows(named=True):
        expected = days[row["year"]] * DAYTIME_HALF_HOURS_PER_DAY
        shares.setdefault(row["time_series_id"], {})[row["year"]] = 1.0 - row["clean"] / expected
        flagged.setdefault(row["time_series_id"], {})[row["year"]] = row["flagged"] / expected
    change = np.array([s[YEAR_SECOND] - s[YEAR_FIRST] for s in shares.values()])
    first = np.array([s[YEAR_FIRST] for s in shares.values()])
    second = np.array([s[YEAR_SECOND] for s in shares.values()])
    flags = np.array([max(f.values()) for f in flagged.values()])
    return {
        "share_without_cleaned_reading_first_autumn_min_max": [
            float(first.min()),
            float(first.max()),
        ],
        "share_without_cleaned_reading_second_autumn_min_max": [
            float(second.min()),
            float(second.max()),
        ],
        "change_of_share_min_max": [float(change.min()), float(change.max())],
        "farms_with_change_of_10_points_or_more": int(
            (np.abs(change) >= DROP_SHARE_CHANGE_FLAG).sum()
        ),
        "largest_share_flagged_by_a_cleaning_rule_in_one_autumn": float(flags.max()),
    }


def cams_hourly() -> pl.DataFrame:
    """Return CAMS hourly irradiance per farm, with the extension through 2026-10-31."""
    base = pl.read_parquet(CAMS_PATH).filter(pl.col("reliability") >= 0.0)
    extension = pl.read_parquet(CAMS_EXTENSION)
    frame = (
        pl.concat([base.select(extension.columns), extension])
        .unique(subset=["site", "time"], keep="last")
        .sort("site", "time")
    )
    return frame.select("site", "time", "ghi_w_m2", "clear_sky_ghi_w_m2")


def daily_means(*, frame: pl.DataFrame, columns: list[str], hours_per_day: int) -> pl.DataFrame:
    """Return complete days' means of the columns per site, with the valid date of each day.

    The hourly stamps are the end of the hour, so the day is the date of the stamp minus 30 minutes.
    """
    return (
        frame.with_columns(date=(pl.col("time") - pl.duration(minutes=30)).dt.date())
        .group_by("site", "date")
        .agg(*[pl.col(c).mean() for c in columns], n=pl.len())
        .filter(pl.col("n") == hours_per_day)
        .drop("n")
    )


def ensemble_daily(*, sites: pl.DataFrame) -> pl.DataFrame:
    """Return the ensemble's day-ahead daily mean irradiance per farm and valid date."""
    pieces = []
    for site in sites["site"].to_list():
        raw = pl.read_parquet(
            p745.solar_inputs_dir(inputs="C") / f"{site}.parquet",
            columns=["init_time", "time", "ghi_mean", "elevation_deg"],
        )
        if not ((raw["init_time"].dt.hour() == 0) & (raw["init_time"].dt.minute() == 0)).all():
            msg = "a weather run is not at 00 UTC, so it may look ahead of the 12:00 UTC origin"
            raise AssertionError(msg)
        if (raw.filter(pl.col("ghi_mean").is_null())["elevation_deg"] >= 0.0).any():
            msg = "a null ensemble irradiance with the sun above the horizon: nulls are not night"
            raise AssertionError(msg)
        frame = (
            raw.with_columns(lead=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0)
            .filter((pl.col("lead") > DAY_AHEAD_HOURS[0]) & (pl.col("lead") <= DAY_AHEAD_HOURS[1]))
            .with_columns(date=(pl.col("time") - pl.duration(minutes=15)).dt.date())
            .group_by("date")
            .agg(
                ens=pl.col("ghi_mean").fill_null(0.0).mean(),
                n=pl.len(),
                runs=pl.col("init_time").n_unique(),
            )
            .filter((pl.col("n") == 48) & (pl.col("runs") == 1))
            .with_columns(site=pl.lit(site))
            .select("site", "date", "ens")
        )
        pieces.append(frame)
    return pl.concat(pieces)


def era5_daily(*, sites: pl.DataFrame) -> pl.DataFrame:
    """Return ERA5's daily mean irradiance at each farm's nearest cell, to 2026-09-09."""
    era5 = read_era5(source="open-meteo")
    cells = nearest_era5_cell(sites=sites, era5=era5)
    joined = era5.join(
        cells.select("site", "cell_latitude", "cell_longitude"),
        left_on=["latitude", "longitude"],
        right_on=["cell_latitude", "cell_longitude"],
    )
    return daily_means(
        frame=joined.select("site", "time", era5="ghi_w_m2"), columns=["era5"], hours_per_day=24
    )


def build_daily(*, sites: pl.DataFrame) -> pl.DataFrame:
    """Join ensemble, CAMS, and ERA5 daily means and add the clear-sky indices and biases."""
    cams = daily_means(
        frame=cams_hourly().rename({"ghi_w_m2": "cams", "clear_sky_ghi_w_m2": "clear"}),
        columns=["cams", "clear"],
        hours_per_day=24,
    )
    return (
        ensemble_daily(sites=sites)
        .join(cams, on=["site", "date"])
        .join(era5_daily(sites=sites), on=["site", "date"], how="left")
        .filter(pl.col("clear") > 0.0)
        .with_columns(
            k_ens=pl.col("ens") / pl.col("clear"),
            k_cams=pl.col("cams") / pl.col("clear"),
            k_era5=pl.col("era5") / pl.col("clear"),
        )
        .with_columns(
            bias_cams=pl.col("k_ens") - pl.col("k_cams"),
            bias_era5=pl.col("k_ens") - pl.col("k_era5"),
            year=pl.col("date").dt.year(),
            month=pl.col("date").dt.month(),
        )
    )


def in_window(
    *, year: int, last_day: date | None = None, months: tuple[int, ...] | None = None
) -> pl.Expr:
    """Return the filter of the 12 May to 31 October window (or its autumn months) of a year."""
    start = date(year, *WINDOW_FIRST_DAY)
    end = last_day if last_day is not None else date(year, *WINDOW_LAST_DAY)
    expr = pl.col("date").is_between(start, end)
    if months is not None:
        expr = expr & pl.col("month").is_in(months)
    return expr


def block_means(*, frame: pl.DataFrame, column: str, start: date) -> np.ndarray:
    """Return the sum and count of the column in each 7-day block from `start`."""
    data = frame.drop_nulls(column).with_columns(
        block=((pl.col("date") - pl.lit(start)).dt.total_days() // 7)
    )
    grouped = data.group_by("block").agg(s=pl.col(column).sum(), n=pl.len()).sort("block")
    return grouped.select("s", "n").to_numpy()


def step(
    *,
    daily: pl.DataFrame,
    column: str,
    years: tuple[int, int],
    last_day: date | None,
    months: tuple[int, ...] | None,
) -> dict[str, Any]:
    """Return the change of the column's mean between two years' windows, with an interval."""
    rng = np.random.default_rng(RNG_SEED)
    sums = []
    for year in years:
        last = None if last_day is None else last_day.replace(year=year)
        frame = daily.filter(in_window(year=year, last_day=last, months=months))
        sums.append(block_means(frame=frame, column=column, start=date(year, *WINDOW_FIRST_DAY)))
    means = [float(b[:, 0].sum() / b[:, 1].sum()) for b in sums]
    draws = np.zeros(RESAMPLES)
    for k, b in enumerate(sums):
        picks = rng.integers(0, len(b), size=(RESAMPLES, len(b)))
        mean = b[picks, 0].sum(axis=1) / b[picks, 1].sum(axis=1)
        draws += mean if k == 1 else -mean
    return {
        "first_window_mean": means[0],
        "second_window_mean": means[1],
        "change": means[1] - means[0],
        "interval": interval(draws=draws),
        "days_per_window": [int(b[:, 1].sum()) for b in sums],
    }


def monthly_series(*, daily: pl.DataFrame, column: str) -> pl.DataFrame:
    """Return the pooled mean of the column by year and month."""
    return (
        daily.drop_nulls(column)
        .group_by("year", "month")
        .agg(value=pl.col(column).mean(), n=pl.len())
        .sort("year", "month")
    )


def change_point(
    *, series: pl.DataFrame, last_key: tuple[int, int], expected_months: int
) -> dict[str, Any]:
    """Scan the seasonally differenced monthly series for its best single split."""
    table = {(r["year"], r["month"]): r["value"] for r in series.iter_rows(named=True)}
    keys = sorted(
        k for k in table if (k[0] - 1, k[1]) in table and (YEAR_FIRST, 5) <= k <= last_key
    )
    if len(keys) != expected_months:
        msg = f"the seasonally differenced series has {len(keys)} months, not {expected_months}"
        raise ValueError(msg)
    diffs = np.array([table[k] - table[(k[0] - 1, k[1])] for k in keys])
    best = None
    for i in range(MIN_SPLIT_MONTHS, len(diffs) - MIN_SPLIT_MONTHS + 1):
        sse = float(
            ((diffs[:i] - diffs[:i].mean()) ** 2).sum()
            + ((diffs[i:] - diffs[i:].mean()) ** 2).sum()
        )
        if best is None or sse < best[0]:
            best = (sse, i)
    total = float(((diffs - diffs.mean()) ** 2).sum())
    assert best is not None
    first_after = keys[best[1]]
    return {
        "months_in_series": len(diffs),
        "series_first_month_index": f"{keys[0][1]} of year {keys[0][0] - YEAR_FIRST + 1}",
        "best_split_before": f"month {first_after[1]} of year {first_after[0] - YEAR_FIRST + 1}",
        "share_of_variance_removed": float(1.0 - best[0] / total),
        "mean_difference_before": float(diffs[: best[1]].mean()),
        "mean_difference_after": float(diffs[best[1] :].mean()),
        "seasonal_differences": [float(x) for x in diffs],
    }


def yield_index(*, sites: pl.DataFrame) -> dict[str, Any]:
    """Return each farm's clear-sky yield index in the two autumns, as counts and ranges.

    The index is the daily mean observed power over the stored capacity, per unit of CAMS's daily
    mean clear-sky irradiance in kW per square metre, medianed over days that CAMS calls near clear
    (K_CAMS of 0.8 or more) and whose 16 daytime half-hours (08:00 to 15:30 UTC) are all
    observed and non-zero (the stored data hold no zero reading from the second spring on).
    Missing night half-hours count as zero power.
    """
    observed = e788.observed_power().rename({"valid_time": "time"})
    ids = {r["time_series_id"]: r["site"] for r in sites.iter_rows(named=True)}
    cams = daily_means(
        frame=cams_hourly().rename({"ghi_w_m2": "cams", "clear_sky_ghi_w_m2": "clear"}),
        columns=["cams", "clear"],
        hours_per_day=24,
    ).with_columns(k=pl.col("cams") / pl.col("clear"))
    daily = (
        observed.with_columns(
            date=(pl.col("time") - pl.duration(minutes=15)).dt.date(),
            site=pl.col("time_series_id").replace_strict(ids, return_dtype=pl.String),
        )
        .group_by("site", "date")
        .agg(
            power=pl.col("actual").sum() / 48.0,
            n=(
                pl.col("time").dt.hour().is_between(*DAYTIME_STAMP_HOURS)
                & (pl.col("actual") != 0.0)
            ).sum(),
        )
        .filter(pl.col("n") == DAYTIME_HALF_HOURS_PER_DAY)
        .join(cams, on=["site", "date"])
        .filter(pl.col("k") >= CLEAR_DAY_K)
        .with_columns(
            index=pl.col("power") / (pl.col("clear") / 1000.0), month=pl.col("date").dt.month()
        )
        .filter(pl.col("month").is_in(AUTUMN_MONTHS))
    )
    by = (
        daily.with_columns(year=pl.col("date").dt.year())
        .filter(pl.col("year").is_in([YEAR_FIRST, YEAR_SECOND]))
        .group_by("site", "year")
        .agg(index=pl.col("index").median(), days=pl.len())
    )
    ratios, days = [], []
    for site in by["site"].unique().to_list():
        sub = {r["year"]: r for r in by.filter(pl.col("site") == site).iter_rows(named=True)}
        if len(sub) == 2 and min(r["days"] for r in sub.values()) >= MIN_CLEAR_DAYS:
            ratios.append(sub[YEAR_SECOND]["index"] / sub[YEAR_FIRST]["index"] - 1.0)
            days.append(min(r["days"] for r in sub.values()))
    if not ratios:
        msg = "no farm has enough near-clear days in both autumns"
        raise ValueError(msg)
    return {
        "farms_compared": len(ratios),
        "relative_change_of_index_min_max": [float(min(ratios)), float(max(ratios))],
        "farms_with_a_fall_of_10_percent_or_more": int(sum(r <= -YIELD_DROP_FLAG for r in ratios)),
        "fewest_near_clear_days_in_an_autumn_over_farms": int(min(days)),
    }


def part2() -> dict[str, Any]:
    """Run the ensemble-against-CAMS and ensemble-against-ERA5 comparison."""
    sites = pv_sites()
    daily = build_daily(sites=sites)
    out: dict[str, Any] = {"cycles_from_ecmwf_change_log": {k: str(v) for k, v in CYCLES.items()}}
    for name, column, last, last_key, expected_months in (
        ("against_CAMS", "bias_cams", None, (YEAR_SECOND, 10), 18),
        ("against_ERA5_to_9_September", "bias_era5", ERA5_LAST_DAY, (YEAR_SECOND, 8), 16),
    ):
        block: dict[str, Any] = {}
        block["S2_second_year_minus_first_year_window"] = step(
            daily=daily, column=column, years=(YEAR_FIRST, YEAR_SECOND), last_day=last, months=None
        )
        block["S1_first_year_minus_year_before_window"] = step(
            daily=daily,
            column=column,
            years=(YEAR_FIRST - 1, YEAR_FIRST),
            last_day=last,
            months=None,
        )
        block["S2_autumn_months_only"] = step(
            daily=daily,
            column=column,
            years=(YEAR_FIRST, YEAR_SECOND),
            last_day=last,
            months=AUTUMN_MONTHS,
        )
        block["monthly_change_point"] = change_point(
            series=monthly_series(daily=daily, column=column),
            last_key=last_key,
            expected_months=expected_months,
        )
        out[name] = block
    for column, label in (("k_ens", "K_ens"), ("k_cams", "K_CAMS"), ("k_era5", "K_ERA5")):
        series = monthly_series(daily=daily, column=column)
        out[f"monthly_mean_{label}_autumn"] = {
            f"month {r['month']} of year {r['year'] - YEAR_FIRST + 1}": float(r["value"])
            for r in series.iter_rows(named=True)
            if r["month"] in AUTUMN_MONTHS and r["year"] >= YEAR_FIRST
        }
    return out


def decide(*, part2_facts: dict[str, Any], part1_facts: dict[str, Any]) -> dict[str, Any]:
    """Apply the plan's verdict mapping."""
    s2 = part2_facts["against_CAMS"]["S2_second_year_minus_first_year_window"]
    s1 = part2_facts["against_CAMS"]["S1_first_year_minus_year_before_window"]
    split = part2_facts["against_CAMS"]["monthly_change_point"]["best_split_before"]
    excludes_negative = s2["interval"][1] < 0
    s1_small = abs(s1["change"]) < 0.5 * abs(s2["change"])
    split_ok = split in {"month 5 of year 2", "month 6 of year 2"}
    fault = bool(
        part1_facts["errors"]["largest_relative_move_when_dropping_one_farm"] > 0.5
        or part1_facts["errors"]["farms_with_same_sign_as_D"] < 4
        or part1_facts["cleaning"]["farms_with_change_of_10_points_or_more"] > 0
        or part1_facts["yield_index"]["farms_with_a_fall_of_10_percent_or_more"] > 0
    )
    link = bool(excludes_negative and s1_small and split_ok)
    if s2["interval"][0] <= 0 <= s2["interval"][1]:
        verdict = "refuted"
    elif link and not fault:
        verdict = "supported"
    else:
        verdict = "partly supported"
    return {
        "S2_interval_below_zero": bool(excludes_negative),
        "S1_under_half_of_S2": bool(s1_small),
        "best_split_in_May_or_June_of_second_year": bool(split_ok),
        "data_fault_flagged": fault,
        "verdict": verdict,
    }


def main() -> None:
    """Run both parts and write the printed facts."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sites = pv_sites()
    rows = e788.build_rows(indices=list(range(e788.N_MONTHS)))
    part1 = {
        "errors": part1_errors(rows=rows),
        "cleaning": part1_cleaning(),
        "yield_index": yield_index(sites=sites),
    }
    facts: dict[str, Any] = {
        "part1": part1,
        "part2": part2(),
    }
    facts["decision"] = decide(part2_facts=facts["part2"], part1_facts=part1)
    text = json.dumps(facts, indent=2) + "\n"
    (DATA_DIR / "facts.json").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
