"""Build the scored cells of experiment 782: one served forecast per family, origin month, and age.

A **cell** is the seed-averaged forecast of one family for the origins of one calendar month, served
by the refit that is `age` months older than the month (age 0 is the month's own refit, the monthly
cadence; the quarterly cadence picks the age that the latest quarterly refit gives). A cell holds
one row per farm, origin, and daylight half-hour with an observation, with per-row losses in points
of the farm's stored effective capacity (one constant per farm).

- **Served forecast.** The mean over the family's seeds of each of the 11 quantiles, level by
  level, sorted within the row, as experiment 745 serves a forecast.
- **Rows.** Origins from 2025-11-01 to 2026-06-16 (part `dev`) and from 2026-07-01 on (part
  `conf`); origins from 2026-06-17 to 2026-06-30 are dropped, as are origins whose 348 hours are
  not all observed. The `conf` part is built only after the marker `development.ok` exists.
- **Columns.** The error of the median `err` (100 times q50 minus the observation, over capacity),
  the median minus the mixture mean `gap`, the sun's elevation, the lead band, the 7-day block of
  the origin within its month, the forecast-clear day-ahead flag (K_ens of experiment 775 at least
  0.75), and the losses of `e00775_rows.arm_losses`.
- **Farm-days.** A second table per cell holds, for each day-ahead farm-day, the observed daily
  peak and the largest q99, for the believability share of experiment 775.
- **Tags.** `N0`, `NC`, and `NP` use every seed of the family; `N0h1` and `N0h2` use seeds 300 to
  309 and 310 to 319 (the seed placebo) and are built at the ages that the quarterly cadence uses;
  `NC5` is family NC on the 5 seeds of NP (300 to 304), the comparison of the NP placebo.

```bash
PYTHONPATH=<folders of experiments 666, 742, 745, 775> \
    .venv/bin/python ml-experiments/00782-*/e00782_cells.py \
    --part dev --worker 0 --workers 3
```
"""

import argparse
import os
from datetime import UTC, date, datetime
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00742_score as e742
import e00745_common as p745
import e00775_rows as rows775
import e00782_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        rows775: ("arm_losses", "kens_table", "observed_power", "Window", "FARM_DAY"),
        e742: ("lead_band",),
        common: ("QUANTILES", "RUN_TO_ORIGIN_HOURS"),
    }
)

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
CLEAR_K: Final[float] = 0.75
MIN_PRESENT_SHARE: Final[float] = 0.9
DAY_AHEAD_DAYS: Final[tuple[float, float]] = (0.5, 1.5)
"""Day-ahead valid times: 12 to 36 hours after the 12:00 UTC origin."""
LOSS_COLUMNS: Final[tuple[str, ...]] = paths.LOSS_COLUMNS
KEEP_QUANTILES: Final[tuple[str, ...]] = ("q05", "q50", "q95")
DAYS_PATH_SUFFIX: Final[str] = "_days"


def cell_path(*, tag: str, month: date, age: int, farm_days: bool = False):  # noqa: ANN201
    """Return the parquet path of a cell (or of its farm-day table)."""
    suffix = DAYS_PATH_SUFFIX if farm_days else ""
    return paths.CELL_DIR / f"{tag}_{month:%Y-%m}_a{age}{suffix}.parquet"


def quarterly_age(*, month: date) -> int:
    """Return the refit age, in months, at which the quarterly cadence serves `month`."""
    refit = max(r for r in paths.QUARTERLY_REFITS if r.date() <= month)
    return (month.year - refit.year) * 12 + month.month - refit.month


def cell_list(*, part: str) -> list[tuple[str, date, int]]:
    """Return the (tag, origin month, age) triples that the part needs, in a fixed order."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    cells: list[tuple[str, date, int]] = []
    for month in months:
        for age in paths.AGES:
            cells += [("N0", month, age), ("NC", month, age)]
        cells += [("NP", month, 0), ("NC5", month, 0)]
        cells += [
            ("N0", month, quarterly_age(month=month)),
            ("NC", month, quarterly_age(month=month)),
        ]
        cells += [
            ("N0h1", month, quarterly_age(month=month)),
            ("N0h2", month, quarterly_age(month=month)),
        ]
    return list(dict.fromkeys(cells))


def seeds_of(*, tag: str) -> tuple[int, ...]:
    """Return the seeds that a cell's tag averages."""
    if tag == "N0h1":
        return paths.SEED_CELL_HALVES[0]
    if tag == "N0h2":
        return paths.SEED_CELL_HALVES[1]
    if tag == "NC5":
        return paths.SEEDS_NP
    return paths.SEEDS_OF[tag]


def family_of(*, tag: str) -> str:
    """Return the fitted family behind a cell's tag."""
    if tag == "NC5":
        return "NC"
    return "N0" if tag.startswith("N0") else tag


def served(*, tag: str, refit: datetime, start: datetime, end: datetime) -> pl.DataFrame:
    """Return the tag's seed-averaged, row-sorted quantiles (MW) of the origins in [start, end)."""
    family = family_of(tag=tag)
    pieces = [
        pl.scan_parquet(paths.fit_path(family=family, refit=refit, seed=seed))
        .filter((pl.col("init_time") >= start) & (pl.col("init_time") < end))
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "init_time",
            "time",
            "mean_mw",
            *common.QUANTILES,
        )
        .collect()
        for seed in seeds_of(tag=tag)
    ]
    merged = (
        pl.concat(pieces)
        .group_by(KEYS)
        .agg(pl.col("mean_mw").mean(), *[pl.col(q).mean() for q in common.QUANTILES], n=pl.len())
    )
    if not (merged["n"] == len(seeds_of(tag=tag))).all():
        msg = f"{tag} refit {refit:%Y-%m-%d}: a row is missing from some seed's table"
        raise ValueError(msg)
    values = np.sort(merged.select(list(common.QUANTILES)).to_numpy(), axis=1)
    return merged.select(*KEYS, "mean_mw").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )


def part_expr() -> pl.Expr:
    """Return the block of an origin: `dev`, `conf`, or `gap` (dropped)."""
    origin = pl.col("init_time").dt.date()
    return (
        pl.when((origin >= paths.DEV_FIRST_ORIGIN) & (origin <= paths.DEV_LAST_ORIGIN))
        .then(pl.lit("dev"))
        .when(origin >= paths.CONF_FIRST_ORIGIN)
        .then(pl.lit("conf"))
        .otherwise(pl.lit("gap"))
    )


def build_cell(
    *,
    tag: str,
    month: date,
    age: int,
    observed: pl.DataFrame,
    last_observed: datetime,
    sites: pl.DataFrame,
    meta: pl.DataFrame,
    kens: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return one cell's rows and its farm-day table.

    Args:
        tag: The cell's family tag.
        month: The first day of the origin month.
        age: The refit age in months.
        observed: Observed power as a fraction of the stored capacity (`actual`).
        last_observed: The last observed valid time; origins whose 348 hours go past it are dropped.
        sites: The farms, with `effective_capacity_mw`.
        meta: Experiment 745's arm PM inputs: `elevation_deg` per row.
        kens: K_ens per farm, run, and valid date.

    Returns:
        The rows and the farm-days.
    """
    refit = datetime.combine(
        paths.month_add(start=month, months=-age), datetime.min.time(), tzinfo=UTC
    )
    start = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
    end = datetime.combine(paths.month_add(start=month, months=1), datetime.min.time(), tzinfo=UTC)
    frame = served(tag=tag, refit=refit, start=start, end=end)
    capacity = sites.select(
        pl.col("time_series_id").cast(pl.Int8), capacity_mw="effective_capacity_mw"
    )
    frame = (
        frame.join(capacity, on="time_series_id")
        .join(meta, on=KEYS, how="left")
        .join(
            observed.rename({"valid_time": "time"}),
            on=["time_series_id", "time"],
            how="left",
        )
        .with_columns(
            origin_date=pl.col("init_time").dt.date(),
            part=part_expr(),
            lead_days=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 1440.0 - 0.5,
            valid_date=(pl.col("time") - pl.duration(minutes=15)).dt.date(),
        )
        .filter(
            (pl.col("part") != "gap")
            & (pl.col("init_time") + pl.duration(hours=paths.HORIZON_HOURS) <= last_observed)
        )
    )
    if frame["elevation_deg"].null_count() > 0:
        msg = f"{tag} {month} age {age}: rows without an input row (elevation missing)"
        raise ValueError(msg)
    day_ahead = (pl.col("lead_days") >= DAY_AHEAD_DAYS[0]) & (
        pl.col("lead_days") < DAY_AHEAD_DAYS[1]
    )
    frame = frame.with_columns(day_ahead=day_ahead).join(
        kens.rename({"nwp_init_time": "init_time"}),
        on=["time_series_id", "init_time", "valid_date"],
        how="left",
    )
    frame = frame.with_columns(clear=(pl.col("kens") >= CLEAR_K) & pl.col("day_ahead"))
    days = (
        frame.filter(pl.col("day_ahead"))
        .group_by("time_series_id", "init_time", "valid_date")
        .agg(
            n_rows=pl.len(),
            n_obs=pl.col("actual").is_finite().sum(),
            obs_peak_mw=(pl.col("actual") * pl.col("capacity_mw")).max(),
            q99_peak_mw=pl.col("q99").max(),
            clear=pl.col("clear").first(),
            part=pl.col("part").first(),
            block=((pl.col("init_time").dt.day() - 1) // 7).clip(upper_bound=3).first(),
        )
        .with_columns(tag=pl.lit(tag), month=pl.lit(month), age=pl.lit(age))
    )
    frame = frame.filter(pl.col("actual").is_finite())
    actual = frame["actual"].to_numpy().astype(np.float64)
    cap = frame["capacity_mw"].to_numpy()
    fractions = np.stack(
        [frame[q].to_numpy().astype(np.float64) / cap for q in common.QUANTILES], axis=1
    )
    losses = rows775.arm_losses(quantiles=fractions, actual=actual)
    gap = 100.0 * (fractions[:, 5] - frame["mean_mw"].to_numpy() / cap)
    out = frame.select(
        "time_series_id",
        "init_time",
        "time",
        "origin_date",
        "part",
        "lead_days",
        "elevation_deg",
        "day_ahead",
        "clear",
        "actual",
    ).with_columns(
        tag=pl.lit(tag),
        month=pl.lit(month),
        age=pl.lit(age),
        block=((pl.col("init_time").dt.day() - 1) // 7).clip(upper_bound=3),
        band=e742.lead_band(days=pl.col("lead_days")),
        err=pl.Series(100.0 * (fractions[:, 5] - actual)),
        gap=pl.Series(gap),
        **{c: pl.Series(losses[c]) for c in LOSS_COLUMNS},
        **{f"{q}_frac": pl.Series(fractions[:, common.QUANTILES.index(q)]) for q in KEEP_QUANTILES},
    )
    return out, days


def main() -> None:
    """Build this worker's cells for the part, skipping cells that exist."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "conf"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, e.g. 2025-11.")
    args = parser.parse_args()
    if args.part == "conf":
        paths.require_marker(name="development")
    sites = pv_sites()
    window = rows775.Window(
        headline_end=datetime(2027, 1, 1, tzinfo=UTC), observed_end=paths.OBSERVED_END
    )
    observed = rows775.observed_power(ids=sites["time_series_id"].to_list(), window=window)
    last_observed = observed.select(pl.col("valid_time").max()).item()
    meta = pl.concat(
        [
            pl.read_parquet(
                p745.solar_inputs_dir(inputs="PM") / f"{site}.parquet",
                columns=["time_series_id", "init_time", "time", "elevation_deg"],
            )
            for site in sites["site"].to_list()
        ]
    ).with_columns(pl.col("time_series_id").cast(pl.Int8))
    kens = rows775.kens_table(
        first_init=datetime(2025, 9, 1, tzinfo=UTC), last_init=datetime(2026, 11, 2, tzinfo=UTC)
    )
    cells = cell_list(part=args.part)
    if args.months is not None:
        cells = [c for c in cells if f"{c[1]:%Y-%m}" in args.months]
    paths.CELL_DIR.mkdir(parents=True, exist_ok=True)
    for tag, month, age in cells[args.worker :: args.workers]:
        path = cell_path(tag=tag, month=month, age=age)
        if path.exists():
            continue
        rows, days = build_cell(
            tag=tag,
            month=month,
            age=age,
            observed=observed,
            last_observed=last_observed,
            sites=sites,
            meta=meta,
            kens=kens,
        )
        days.write_parquet(cell_path(tag=tag, month=month, age=age, farm_days=True))
        rows.write_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        print(f"cell {tag} {month:%Y-%m} age {age}: {rows.height:,} rows", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
