"""Experiment 793: score every arm and benchmark, read the planned contrasts, and print the report.

Rows. A national row is scored where INDO and NESO's 09:00 UTC forecast both exist for the hour,
in a month whose fold runs at the origin; every arm at an origin is scored on the same rows, and a
missing forecast of any arm on a scored row stops the scorer. Errors are absolute errors in MW
against INDO.

Arms per origin. At 09:00 and 12:00 UTC: `gk`, `g`, `neso`, `neso_debiased`, `last_week`, and
`climatology`. At 08:00 UTC (the GAM only, April to September): `gk`, `g`, `last_week`, and
`climatology`, plus a side table of `gk`, `g`, and NESO's forecast as it stood at 08:00 UTC on the
rows where NESO's forecast covers the hour. NESO's 08:45 local issue is published at 07:45 UTC in
summer time, so the side table holds summer-time months only.

Contrasts (09:00 UTC, 97.5% intervals over 20,000 resamples of whole months, with a t-test over
the monthly mean differences), through experiment 778's `contrast`:

- C1: `gk` minus 1.25 times `neso` (the verdict);
- C2: `gk` minus `g`.

Each is also read with two sensitivity resamplings that change no verdict: months resampled within
their season, and a moving-block bootstrap over blocks of 3 consecutive months. The report also
prints the metrics per slice, the paired 95% interval half-width of every pair of arms, the
predictions P1 to P5 against their ranges, the regional benchmarks per group on SF, on R3, and on
the rows whose estimated share is under 5%, and the `GK-era5` check.

Slices, at every origin: all hours; each season; days below 0 °C and the coldest tenth of days, by
the day's mean population-weighted ERA5 temperature; winter weekdays (December to February, Monday
to Friday, not a bank holiday); bank holidays of England and Wales; the Christmas period (24
December to 1 January); the evening peak (17:00 local time); and the sunniest tenth of summer
middays (June to August, local hours 11 to 13, on the days whose mean ERA5 short-wave radiation over
those hours is in the top tenth).

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_score.py [--smoke]
```
"""

import argparse
import itertools
import math
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00778_score import contrast, slice_masks, t_interval
from e00793_gate import gate_or_smoke
from e00793_settings import EXPERIMENT_DIR, GB, GB_793, GbOrigin

NATIONAL_ARMS: Final[tuple[str, ...]] = (
    "gk",
    "g",
    "neso",
    "neso_debiased",
    "last_week",
    "climatology",
)
GAM_ONLY_ARMS: Final[tuple[str, ...]] = ("gk", "g", "last_week", "climatology")
"""The arms scored at an origin with `gam_only`: NESO's forecast does not cover the whole day."""
BLOCK_MONTHS: Final[int] = 3
CHRISTMAS: Final[tuple[tuple[int, int], tuple[int, int]]] = ((12, 24), (1, 1))
"""The Christmas period: 24 December to 1 January, both inclusive."""
SUMMER_MONTHS: Final[tuple[int, ...]] = (6, 7, 8)
MIDDAY_LOCAL_HOURS: Final[tuple[int, ...]] = (11, 12, 13)
SUNNY_SHARE: Final[float] = 0.1
GATE_ARM: Final[str] = "neso_x1_25"
PREDICTIONS: Final[dict[str, tuple[float, float]]] = {
    "P1 NESO hourly MAE, MW": (550.0, 800.0),
    "P2 GK MAE over NESO MAE": (1.05, 1.30),
    "P3 filter gain over G, percent": (5.0, 15.0),
    "P4 debiased NESO against NESO, percent": (-3.0, 3.0),
    "P5 climatology MAE over NESO MAE": (3.0, 8.0),
}
SEASONS: Final[dict[int, str]] = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "autumn",
    10: "autumn",
    11: "autumn",
}
LOW_ESTIMATE_SHARE: Final[float] = 0.05
SEED: Final[int] = 793


def arms_of(*, origin: GbOrigin) -> tuple[str, ...]:
    """Return the national arms scored at an origin."""
    return GAM_ONLY_ARMS if origin.gam_only else NATIONAL_ARMS


def slice_columns(*, tables: Path) -> pl.DataFrame:
    """Return, per local date, the columns the slices read.

    Args:
        tables: The tables folder.

    Returns:
        Columns `local_date`, `daily_temperature_c` (the mean hourly ERA5 temperature of the local
        day), `midday_ssrd_w_m2` (the mean ERA5 short-wave radiation over `MIDDAY_LOCAL_HOURS`),
        `public_holiday`, and `bridge_day`.
    """
    national = pl.read_parquet(
        tables / "national_hourly.parquet", columns=["time", "local_date", "local_hour"]
    )
    era5 = national.join(pl.read_parquet(tables / "era5_national.parquet"), on="time", how="inner")
    daily = era5.group_by("local_date").agg(
        daily_temperature_c=pl.col("t2m_c").mean(),
        midday_ssrd_w_m2=pl.col("ssrd_w_m2")
        .filter(pl.col("local_hour").is_in(MIDDAY_LOCAL_HOURS))
        .mean(),
    )
    calendar = pl.read_parquet(tables / "calendar_daily.parquet").select(
        "local_date", "public_holiday", "bridge_day"
    )
    return daily.join(calendar, on="local_date", how="full", coalesce=True)


def scored_rows(*, root: Path, origin: GbOrigin) -> pl.DataFrame:
    """Join the GAM's and the benchmarks' forecasts of one origin on the scored rows.

    Args:
        root: The folder of the fits, the benchmarks, and the tables the slice columns come
            from: the experiment's data folder, or the smoke folder.
        origin: The origin.

    Returns:
        One row per scored hour with every arm of `arms_of(origin)`, the benchmark frame's other
        columns, `fold_month`, `month` (the same, for experiment 778's slices), `season`, and the
        columns of `slice_columns`.

    Raises:
        ValueError: If an arm is missing on a scored row.
    """
    months = origin.fold_months(months=GB.dev_months)
    gam = pl.read_parquet(root / "fits" / f"gam_{origin.name}.parquet").select(
        "time", "g", "gk", "temp"
    )
    bench = pl.read_parquet(root / "benchmarks" / f"national_{origin.name}.parquet").filter(
        pl.col("fold_month").is_in(months)
    )
    headline = pl.read_parquet(
        root / "benchmarks" / f"national_{GB_793.headline.name}.parquet", columns=["time", "scored"]
    ).rename({"scored": "scored_headline"})
    rows = (
        bench.join(headline, on="time", how="left")
        .filter(pl.col("scored_headline") & pl.col("target").is_not_null())
        .join(gam, on="time", how="left")
    )
    missing = {
        arm: rows[arm].null_count() for arm in arms_of(origin=origin) if rows[arm].null_count()
    }
    if missing:
        msg = f"{origin.name}: scored rows lack a forecast, per arm: {missing}"
        raise ValueError(msg)
    return rows.join(
        slice_columns(tables=root / "tables"), on="local_date", how="left"
    ).with_columns(
        month=pl.col("fold_month"),
        season=pl.col("local_date").dt.month().replace_strict(SEASONS, return_dtype=pl.String),
    )


def gb_slice_masks(*, rows: pl.DataFrame) -> dict[str, pl.Expr]:
    """Return each slice's row filter: experiment 778's slices plus Christmas and sunny middays.

    Experiment 778's bridge-day and screen-month slices are dropped: Great Britain has no bridge
    days, and the screen months belong to experiment 778's design.

    Args:
        rows: The scored rows of one origin, with the columns of `slice_columns`.

    Returns:
        Slice name mapped to a boolean expression.
    """
    masks = {
        name: mask
        for name, mask in slice_masks(settings=GB, rows=rows).items()
        if name not in {"bridge_days", "screen_months"}
    }
    masks["bank_holidays"] = masks.pop("public_holidays")
    (first_month, first_day), (last_month, last_day) = CHRISTMAS
    month_of_year = pl.col("local_date").dt.month()
    day_of_month = pl.col("local_date").dt.day()
    masks["christmas"] = ((month_of_year == first_month) & (day_of_month >= first_day)) | (
        (month_of_year == last_month) & (day_of_month <= last_day)
    )
    summer = rows.filter(pl.col("local_date").dt.month().is_in(SUMMER_MONTHS))
    days = summer.select("local_date", "midday_ssrd_w_m2").unique().drop_nulls()
    sunny_limit = float(days["midday_ssrd_w_m2"].quantile(1.0 - SUNNY_SHARE) or np.inf)
    masks["sunniest_tenth_of_summer_middays"] = (
        month_of_year.is_in(SUMMER_MONTHS)
        & pl.col("local_hour").is_in(MIDDAY_LOCAL_HOURS)
        & (pl.col("midday_ssrd_w_m2") >= sunny_limit)
    )
    return masks


def slice_metrics(*, rows: pl.DataFrame, arms: tuple[str, ...]) -> pl.DataFrame:
    """Return every arm's metrics on every non-empty slice."""
    out = []
    for name, mask in gb_slice_masks(rows=rows).items():
        part = rows.filter(mask.fill_null(value=False))
        if part.height:
            out.append(metrics(rows=part, arms=arms).with_columns(slice=pl.lit(name)))
    return pl.concat(out).select("slice", pl.exclude("slice"))


def neso_side_table(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return `gk`, `g`, and NESO's forecast at a GAM-only origin, where NESO covers the hour.

    Args:
        rows: The scored rows of a GAM-only origin (`neso` is NESO's forecast as it stood then).

    Returns:
        The metrics of the three on the rows with a NESO value, and `summer_time_share`.
    """
    covered = rows.filter(pl.col("neso").is_not_null())
    share = covered.select(pl.col("summer_time").cast(pl.Float64).mean()).item()
    return metrics(rows=covered, arms=("gk", "g", "neso")).with_columns(
        summer_time_share=pl.lit(share, dtype=pl.Float64)
    )


def metrics(*, rows: pl.DataFrame, arms: tuple[str, ...], actual: str = "target") -> pl.DataFrame:
    """Return the MAE, MAPE, normalised MAE, and mean error of each arm over the rows."""
    return pl.DataFrame(
        [
            {
                "arm": arm,
                "hours": rows.height,
                "mae_mw": rows.select((pl.col(arm) - pl.col(actual)).abs().mean()).item(),
                "mape_pct": rows.select(
                    ((pl.col(arm) - pl.col(actual)).abs() / pl.col(actual).abs()).mean() * 100
                ).item(),
                "nmae_pct": rows.select(
                    (pl.col(arm) - pl.col(actual)).abs().mean() / pl.col(actual).abs().mean() * 100
                ).item(),
                "mean_error_mw": rows.select((pl.col(arm) - pl.col(actual)).mean()).item(),
            }
            for arm in arms
        ],
        schema_overrides={"hours": pl.Int64},
    )


def losses(
    *, rows: pl.DataFrame, block: str, arms: tuple[str, ...] = NATIONAL_ARMS
) -> pl.DataFrame:
    """Return every arm's per-row loss, plus `neso_x1_25`, in `studies.bootstrap`'s layout.

    Args:
        rows: The scored rows of the headline origin.
        block: The resampling block column.
        arms: The arms.

    Returns:
        Columns `arm`, `site`, `time`, `seed`, `month`, and `loss`.
    """
    frames = [
        rows.select(
            arm=pl.lit(arm),
            site=pl.lit("national"),
            time="time",
            seed=pl.lit(0),
            month=pl.col(block).cast(pl.String),
            loss=(pl.col(arm) - pl.col("target")).abs(),
        )
        for arm in arms
    ]
    frames.append(
        rows.select(
            arm=pl.lit(GATE_ARM),
            site=pl.lit("national"),
            time="time",
            seed=pl.lit(0),
            month=pl.col(block).cast(pl.String),
            loss=GB_793.gate_factor * (pl.col("neso") - pl.col("target")).abs(),
        )
    )
    return pl.concat(frames)


def monthly_differences(*, rows: pl.DataFrame, treatment: str, reference: str) -> pl.DataFrame:
    """Return, per fold month in time order, the summed loss difference and the hour count.

    Args:
        rows: The scored rows with `fold_month`.
        treatment: The treatment arm (`neso_x1_25` allowed).
        reference: The reference arm.

    Returns:
        Columns `month`, `total` (MW summed over the month's hours), `hours`, and `season`.
    """
    loss = losses(rows=rows, block="fold_month")
    return (
        loss.filter(pl.col("arm") == treatment)
        .select("time", "month", treatment="loss")
        .join(loss.filter(pl.col("arm") == reference).select("time", reference="loss"), on="time")
        .group_by("month")
        .agg(total=(pl.col("treatment") - pl.col("reference")).sum(), hours=pl.len())
        .with_columns(season=pl.col("month").str.slice(5, 2).cast(pl.Int64).replace_strict(SEASONS))
        .sort("month")
    )


def _interval(*, means: np.ndarray, level: float) -> tuple[float, float]:
    """Return the central percentile interval of resampled means."""
    tail = (100.0 - level) / 2.0
    return float(np.percentile(means, tail)), float(np.percentile(means, 100.0 - tail))


def seasonal_bootstrap(
    *, rows: pl.DataFrame, treatment: str, reference: str, level: float, n_resamples: int
) -> tuple[float, float]:
    """Return a bootstrap interval of the mean difference, resampling months within seasons.

    Args:
        rows: The scored rows with `fold_month` and `season`.
        treatment: The treatment arm (`neso_x1_25` allowed).
        reference: The reference arm.
        level: The coverage, percent.
        n_resamples: Resamples.

    Returns:
        The lower and upper bounds, MW.
    """
    paired = monthly_differences(rows=rows, treatment=treatment, reference=reference)
    generator = np.random.default_rng(SEED)
    totals = np.zeros(n_resamples)
    hours = np.zeros(n_resamples)
    for _, group in paired.group_by("season"):
        values, counts = group["total"].to_numpy(), group["hours"].to_numpy()
        picks = generator.integers(0, values.size, size=(n_resamples, values.size))
        totals += values[picks].sum(axis=1)
        hours += counts[picks].sum(axis=1)
    return _interval(means=totals / hours, level=level)


def moving_block_bootstrap(
    *,
    totals: np.ndarray,
    hours: np.ndarray,
    block_months: int,
    level: float,
    n_resamples: int,
    seed: int = SEED,
) -> tuple[float, float]:
    """Return a moving-block bootstrap interval of the mean difference over consecutive months.

    Each resample draws `ceil(n / block_months)` blocks of `block_months` consecutive months, each
    starting at any month from the first to the `n - block_months + 1`-th, joins the blocks, and
    keeps the first `n` months, so a resample holds as many months as the data.

    Args:
        totals: Each month's summed loss difference, in time order.
        hours: Each month's hour count, in the same order.
        block_months: The block length in months.
        level: The coverage, percent.
        n_resamples: Resamples.
        seed: The random seed.

    Returns:
        The lower and upper bounds, MW.

    Raises:
        ValueError: If there are fewer months than one block.
    """
    n = totals.size
    if n < block_months:
        msg = f"{n} months is fewer than one block of {block_months}"
        raise ValueError(msg)
    generator = np.random.default_rng(seed)
    blocks = math.ceil(n / block_months)
    starts = generator.integers(0, n - block_months + 1, size=(n_resamples, blocks))
    picks = (starts[:, :, None] + np.arange(block_months)).reshape(n_resamples, -1)[:, :n]
    return _interval(means=totals[picks].sum(axis=1) / hours[picks].sum(axis=1), level=level)


def read_contrasts(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return C1 and C2 with their verdicts and both sensitivity readings."""
    level = GB_793.contrast_level
    out = []
    for name, treatment, reference in (("C1", "gk", GATE_ARM), ("C2", "gk", "g")):
        main = contrast(
            loss=losses(rows=rows, block="fold_month"),
            treatment=treatment,
            reference=reference,
            level=level,
        )
        seasonal = seasonal_bootstrap(
            rows=rows,
            treatment=treatment,
            reference=reference,
            level=level,
            n_resamples=GB_793.n_resamples,
        )
        monthly = monthly_differences(rows=rows, treatment=treatment, reference=reference)
        blocks = moving_block_bootstrap(
            totals=monthly["total"].to_numpy(),
            hours=monthly["hours"].to_numpy().astype(float),
            block_months=BLOCK_MONTHS,
            level=level,
            n_resamples=GB_793.n_resamples,
        )
        out.append(
            {
                "contrast": name,
                **main,
                "season_lower_mw": seasonal[0],
                "season_upper_mw": seasonal[1],
                "block3_lower_mw": blocks[0],
                "block3_upper_mw": blocks[1],
            }
        )
    return pl.DataFrame(out)


def half_widths(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the paired 95% t-interval half-width of every pair of arms, MW."""
    loss = losses(rows=rows, block="fold_month")
    out = []
    for first, second in itertools.combinations(NATIONAL_ARMS, 2):
        lower, upper = t_interval(
            loss=loss, treatment=first, reference=second, level=GB_793.resolution_level
        )
        out.append({"first": first, "second": second, "half_width_mw": (upper - lower) / 2})
    return pl.DataFrame(out)


def predictions(*, overall: pl.DataFrame) -> pl.DataFrame:
    """Return P1 to P5 against their ranges."""
    mae = dict(overall.select("arm", "mae_mw").iter_rows())
    values = {
        "P1 NESO hourly MAE, MW": mae["neso"],
        "P2 GK MAE over NESO MAE": mae["gk"] / mae["neso"],
        "P3 filter gain over G, percent": (1 - mae["gk"] / mae["g"]) * 100,
        "P4 debiased NESO against NESO, percent": (mae["neso_debiased"] / mae["neso"] - 1) * 100,
        "P5 climatology MAE over NESO MAE": mae["climatology"] / mae["neso"],
    }
    return pl.DataFrame(
        [
            {
                "prediction": name,
                "value": value,
                "low": PREDICTIONS[name][0],
                "high": PREDICTIONS[name][1],
                "within": PREDICTIONS[name][0] <= value <= PREDICTIONS[name][1],
            }
            for name, value in values.items()
        ]
    )


def regional_scores(*, root: Path, origin: str) -> pl.DataFrame:
    """Return the regional benchmarks' MAE per group on SF, R3, and low-estimate rows.

    The benchmark file's `last_week_mw` is scored as the arm `last_week`, as nationally.
    """
    frame = pl.read_parquet(root / "benchmarks" / f"regional_{origin}.parquet").rename(
        {"last_week_mw": "last_week"}
    )
    slices = {
        "sf": (pl.col("sf_mw").is_not_null(), "sf_mw"),
        "r3": (pl.col("r3_mw").is_not_null(), "r3_mw"),
        "low_estimate_sf": (pl.col("estimated_share") < LOW_ESTIMATE_SHARE, "sf_mw"),
    }
    out = []
    for name, (mask, actual) in slices.items():
        part = frame.filter(
            mask & pl.col("last_week").is_not_null() & pl.col("climatology").is_not_null()
        )
        for (group,), rows in part.group_by("gsp_group"):
            scored = metrics(rows=rows, arms=("last_week", "climatology"), actual=actual)
            out.append(scored.with_columns(slice=pl.lit(name), gsp_group=pl.lit(group)))
    return pl.concat(out).sort("slice", "gsp_group", "arm") if out else pl.DataFrame()


def main() -> None:
    """Score every origin and print the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, marker="smoke_review")
    source = root if args.smoke else EXPERIMENT_DIR
    out = root / "scores"
    out.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(20)
    for origin in GB_793.origins:
        arms = arms_of(origin=origin)
        rows = scored_rows(root=source, origin=origin)
        overall = metrics(rows=rows, arms=arms)
        overall.write_parquet(out / f"metrics_{origin.name}.parquet")
        print(f"## Origin {origin.name}: {rows.height} scored hours\n{overall}")
        sliced = slice_metrics(rows=rows, arms=arms)
        sliced.write_parquet(out / f"slices_{origin.name}.parquet")
        print(sliced)
        if origin.gam_only:
            side = neso_side_table(rows=rows)
            side.write_parquet(out / f"neso_side_{origin.name}.parquet")
            print(
                f"NESO side table at {origin.name}, on rows where NESO's forecast covers the hour:"
            )
            print(side)
        if "neso_0930" in rows.columns:
            print(metrics(rows=rows, arms=("neso_0930",)))
        if origin == GB_793.headline:
            contrasts = read_contrasts(rows=rows)
            contrasts.write_parquet(out / "contrasts.parquet")
            print(contrasts)
            print(predictions(overall=overall))
            print(half_widths(rows=rows))
            check_path = source / "fits" / f"gam_{origin.name}_era5_check.parquet"
            if check_path.exists():
                check = pl.read_parquet(check_path).select("time", gk_era5="gk")
                joined = rows.join(check, on="time", how="inner")
                first, last = GB_793.era5_check_months[0], GB_793.era5_check_months[-1]
                print(f"GK-era5 check, {first} to {last}:")
                print(metrics(rows=joined, arms=("gk", "gk_era5")))
        regional = regional_scores(root=source, origin=origin.name)
        regional.write_parquet(out / f"regional_{origin.name}.parquet")
        print(regional)


if __name__ == "__main__":
    main()
