"""Experiment 779: score the chains against experiment 778's benchmarks, one fold at a time.

A scored row is one national hour that experiment 778 scores (`national_hourly.parquet`'s
`scored`), in a development month, at one origin. The scorer reads the chains of one test month at
a time (France's test rows only), turns each into per-row losses, and keeps only those losses, so
its memory grows with the row count and not with the chains' files. Every system must forecast
every scored row of the months it is scored on: a missing chain or a missing row stops the scorer.

Each row's losses: the absolute error of the median (`ae`, MW), the absolute percentage error, the
error (actual minus median), and, for the network's 11 quantiles, the CRPS approximated from the
11 quantiles (twice the mean pinball loss over the levels, `crps_11q`), and the pinball loss and
coverage at the levels 0.01, 0.05, 0.95, and 0.99. Experiment 778's benchmarks (`gk`, `g`, `rte`,
`rte_debiased`, `last_week`, `climatology`) are medians only, read through
`studies.experiment_store.read_predictions`.

Modes (`--mode`):

- `screen`: the four screen months, interim. K1 advances to the main phase unless its MAE is
  more than `screen_ratio_limit` (1.20) times `gk`'s. Writes `scores/screen.json`.
- `controls`: each control (seed 0) against K1 (seed 0) on the screen months, interim, with 95%
  intervals resampling ISO weeks, on all rows; the temperature-history control also on the coldest
  tenth of days. Audit triggers: the calendar control's MAE differs from K1's by more than 5% either
  way, or the temperature-history control's MAE is more than 5% below K1's.
- `final`: every development month. The planned contrasts at 98.75% (Bonferroni across four), from
  20,000 resamples of whole target months (`studies.bootstrap.bootstrap_difference_at_level`), each
  with a t interval at the same level over the 24 monthly mean differences:
    - C1, which sets the verdict: K1's AE minus 0.98 times `gk`'s AE, 08:00 UTC origin;
    - C2 and C3: K1 against `rte` and against `rte_debiased`, 08:00 UTC origin;
    - C4: the 09:00 UTC twin against `rte`, 09:00 UTC origin;
    - the plain contrast, K1 against `gk` (threshold 1.0), beside C1's threshold row (0.98).

  The verdict, with the t interval agreeing in every branch: `supported` if C1's bootstrap and t
  upper bounds are both below zero; `refuted` if the plain contrast's bootstrap and t lower bounds
  are both above zero; `small gain` if C1 is not supported but the plain contrast's bootstrap and
  t upper bounds are both below zero; otherwise `inconclusive`. Writes `scores/final.json`,
  `scores/verdict.json`, the slice and decile tables, and `scores/rows.parquet`.
- `ablation`: `T-mm` (K1), `T-max`, and `T-min` against `T-mean` on the ablation months, every
  seed, with 95% intervals resampling ISO weeks, on two slices: the ordinary winter weekdays, and
  the coldest tenth of days within the ablation months. Each slice is scored at all hours and at
  midday (the hours starting 10:00 to 13:00 UTC).
- `export`: write K1's and the twin's quantiles as prediction sets of this experiment.

Slices: all hours, each season, the coldest tenth of target days and the days below
`cold_day_threshold_c` (by the national daily mean of the measured station temperature), ordinary
winter weekdays (Monday to Friday, December to February, not a holiday or bridge day, and not 20
December to 5 January), public holidays, bridge days, the evening peak hour, and cold dull days
(a cold day whose mean forecast short-wave radiation at the 08:00 UTC origin is in the lowest third
of the winter days'). The mean error and MAE are also given by decile of the daily temperature.

`--smoke` scores the held-out validation rows of the smoke chains instead (every arm against K1,
with ISO-week blocks), never reads a chain's test rows, and only counts the benchmark sets' rows.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal

import numpy as np
import polars as pl
from e00778_gate import month_bounds
from e00779_gate import (
    add_common_arguments,
    chain_dir,
    check_months,
    gate_or_smoke,
    input_tables,
    write_atomic,
)
from e00779_settings import (
    ABLATION_ARMS,
    ABLATION_REFERENCE,
    NO_HISTORY_ARM,
    QUANTILE_LEVELS,
    SETTINGS_BY_NAME,
    TAIL_LEVELS,
    RunSettings,
)
from e00779_world import before_sealed
from scipy import stats
from studies.bootstrap import bootstrap_difference_at_level
from studies.experiment_store import read_predictions, write_predictions

ModeType = Literal["screen", "controls", "final", "ablation", "export"]
MODES: Final[tuple[ModeType, ...]] = ("screen", "controls", "final", "ablation", "export")
QUANTILE_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"q{round(level * 100):02d}" for level in QUANTILE_LEVELS
)
MEDIAN_COLUMN: Final[str] = "q50"
CONTRAST_LEVEL: Final[float] = 98.75
"""Bonferroni across the four planned contrasts C1 to C4."""
SECONDARY_LEVEL: Final[float] = 95.0
"""The level of the controls and the ablation."""
N_RESAMPLES: Final[int] = 20_000
C1_FACTOR: Final[float] = 0.98
AUDIT_SHARE: Final[float] = 0.05
DECILES: Final[int] = 10
COLD_SHARE: Final[float] = 0.1
DULL_SHARE: Final[float] = 1 / 3
BENCHMARK_SEED: Final[int] = -1
"""The seed of a benchmark row; a contrast repeats it once per seed of the arm it meets."""
SHORT_WAVE: Final[str] = "downward_short_wave_radiation_flux_surface_mean"
SEASONS: Final[dict[str, tuple[int, ...]]] = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}


def row_set_id(*, origin: str) -> str:
    """Return experiment 778's row set id of one origin's development rows."""
    return f"france_national_d1_{origin}_hourly_2024_07_to_2026_06"


def national_rows(*, settings: RunSettings, sealed: bool = False) -> pl.DataFrame:
    """Return every national hour with its actual load and the columns the slices need.

    Args:
        settings: The run settings.
        sealed: Whether to read the sealed months too.

    Returns:
        Columns `time` (naive UTC), `local_date`, `local_hour`, `utc_hour`, `scored`, `actual_mw`,
        `daily_temperature_c`, `public_holiday`, `bridge_day`, and `daily_short_wave`.
    """
    country = settings.country
    tables = input_tables(settings=settings)
    keep = before_sealed(country=country, sealed=sealed)
    national = pl.scan_parquet(tables / "national_hourly.parquet").filter(keep).collect()
    calendar = pl.read_parquet(tables / "calendar_daily.parquet").filter(
        pl.col("series_id") == country.national_series_id
    )
    daily = national.group_by("local_date").agg(
        daily_temperature_c=pl.col("station_temperature_c").mean()
    )
    first_origin = country.origins[0].name
    short_wave = (
        pl.scan_parquet(sorted((tables / f"weather_{first_origin}").glob("*.parquet")))
        .filter(keep & (pl.col("series_id") == country.national_series_id))
        .group_by("local_date")
        .agg(daily_short_wave=pl.col(SHORT_WAVE).mean())
        .collect()
    )
    return (
        national.select("time", "local_date", "local_hour", "scored", "actual_mw")
        .with_columns(utc_hour=pl.col("time").dt.hour())
        .join(daily, on="local_date", how="left")
        .join(
            calendar.select("local_date", "public_holiday", "bridge_day"),
            on="local_date",
            how="left",
        )
        .join(short_wave, on="local_date", how="left")
    )


def quantile_losses(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the per-row losses of a frame with `actual_mw` and the 11 quantile columns.

    Args:
        frame: Rows with `actual_mw` and `QUANTILE_COLUMNS`.

    Returns:
        The frame with `ae`, `ape`, `error`, `crps_11q`, and `pinball_<q>` and `cover_<q>` per tail.
    """
    y = pl.col("actual_mw")
    pinballs = {
        column: pl.max_horizontal(level * (y - pl.col(column)), (level - 1) * (y - pl.col(column)))
        for level, column in zip(QUANTILE_LEVELS, QUANTILE_COLUMNS, strict=True)
    }
    tails = {level: QUANTILE_COLUMNS[QUANTILE_LEVELS.index(level)] for level in TAIL_LEVELS}
    return frame.with_columns(
        crps_11q=2 * pl.mean_horizontal(*pinballs.values()),
        **{f"pinball_{column}": pinballs[column] for column in tails.values()},
        **{f"cover_{column}": (y <= pl.col(column)).cast(pl.Float64) for column in tails.values()},
    ).with_columns(**median_losses(median=pl.col(MEDIAN_COLUMN)))


def median_losses(*, median: pl.Expr) -> dict[str, pl.Expr]:
    """Return the expressions of the median's absolute, percentage, and signed errors."""
    y = pl.col("actual_mw")
    return {"ae": (median - y).abs(), "ape": (median - y).abs() / y * 100, "error": y - median}


def chain_losses(
    *,
    settings: RunSettings,
    root: Path,
    arm: str,
    month: str,
    seed: int,
    kind: Literal["test", "val"],
    national: pl.DataFrame,
) -> pl.DataFrame:
    """Return one chain's national rows of one kind with their losses.

    Args:
        settings: The run settings.
        root: The output folder holding `chains/`.
        arm: The arm.
        month: The fold's test month.
        seed: The seed.
        kind: `test` (the scored hours of the month) or `val` (the last step's held-out rows).
        national: The output of `national_rows`.

    Returns:
        Columns `origin`, `system`, `seed`, `time`, `local_date`, `month`, `actual_mw`, the
        quantiles, and the losses.

    Raises:
        FileNotFoundError: If the chain has not finished.
        RuntimeError: If a test chain misses a scored hour of its month.
    """
    folder = chain_dir(root=root, arm=arm, month=month, seed=seed)
    if not (folder / "done.json").exists():
        msg = f"chain {folder} has not finished"
        raise FileNotFoundError(msg)
    country = settings.country
    rows = (
        pl.scan_parquet(folder / "predictions.parquet")
        .filter((pl.col("series_id") == country.national_series_id) & (pl.col("row_kind") == kind))
        .select("time", *QUANTILE_COLUMNS)
        .collect()
    )
    base = national.select("time", "local_date", "scored", "actual_mw")
    if kind == "test":
        first, last = month_bounds(month=month)
        base = base.filter(pl.col("scored") & pl.col("local_date").is_between(first, last))
        joined = base.join(rows, on="time", how="left")
        missing = joined[MEDIAN_COLUMN].null_count()
        if missing:
            msg = f"chain {folder} misses {missing} scored hours of {month}"
            raise RuntimeError(msg)
    else:
        joined = rows.join(base, on="time", how="inner").filter(pl.col("actual_mw").is_not_null())
    origin = settings.arm(name=arm).origin
    return quantile_losses(frame=joined.drop("scored")).with_columns(
        origin=pl.lit(origin),
        system=pl.lit(arm),
        seed=pl.lit(seed),
        month=pl.col("local_date").dt.strftime("%Y-%m"),
    )


def benchmark_losses(
    *, settings: RunSettings, origin: str, months: list[str], national: pl.DataFrame
) -> pl.DataFrame:
    """Return every benchmark's scored rows of one origin with their median losses.

    Args:
        settings: The run settings.
        origin: The origin.
        months: The months scored.
        national: The output of `national_rows`.

    Returns:
        The rows in `chain_losses`' layout, with `seed` set to `BENCHMARK_SEED`.

    Raises:
        RuntimeError: If a benchmark misses a scored hour.
    """
    base = (
        national.filter(pl.col("scored"))
        .with_columns(month=pl.col("local_date").dt.strftime("%Y-%m"))
        .filter(pl.col("month").is_in(months))
        .select("time", "local_date", "month", "actual_mw")
    )
    frames = []
    for system, stored in settings.benchmarks.items():
        forecast = read_predictions(
            experiment_id=settings.benchmark_experiment_id,
            name=f"{stored}-{origin}",
            row_set_id=row_set_id(origin=origin),
        ).select(time=pl.col("valid_time").dt.replace_time_zone(None), median="forecast_mw")
        joined = base.join(forecast, on="time", how="left")
        missing = joined["median"].null_count()
        if missing:
            msg = f"benchmark {stored}-{origin} misses {missing} scored hours"
            raise RuntimeError(msg)
        frames.append(
            joined.with_columns(
                **median_losses(median=pl.col("median")),
                origin=pl.lit(origin),
                system=pl.lit(system),
                seed=pl.lit(BENCHMARK_SEED),
            ).rename({"median": MEDIAN_COLUMN})
        )
    return pl.concat(frames, how="diagonal_relaxed")


def gather(
    *,
    settings: RunSettings,
    root: Path,
    arms_seeds: dict[str, tuple[int, ...]],
    months: list[str],
    national: pl.DataFrame,
    benchmarks: bool,
) -> pl.DataFrame:
    """Read the chains one month at a time, keep their losses, and add the benchmarks.

    Args:
        settings: The run settings.
        root: The output folder.
        arms_seeds: Each arm mapped to its seeds.
        months: The test months.
        national: The output of `national_rows`.
        benchmarks: Whether to add the benchmarks of every origin the arms use.

    Returns:
        The per-row losses of every system, in `chain_losses`' layout.
    """
    frames = []
    for month in months:
        frames += [
            chain_losses(
                settings=settings,
                root=root,
                arm=arm,
                month=month,
                seed=seed,
                kind="test",
                national=national,
            )
            for arm, seeds in arms_seeds.items()
            for seed in seeds
        ]
        print(f"Read the chains of {month}.", flush=True)
    if benchmarks:
        for origin in sorted({settings.arm(name=arm).origin for arm in arms_seeds}):
            frames.append(
                benchmark_losses(settings=settings, origin=origin, months=months, national=national)
            )
    return pl.concat(frames, how="diagonal_relaxed").with_columns(
        iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )


def pair_frame(
    *,
    losses: pl.DataFrame,
    origin: str,
    treatment: str,
    reference: str,
    metric: str,
    block: str,
    reference_factor: float = 1.0,
) -> pl.DataFrame:
    """Return the two systems' rows in `studies.bootstrap`'s layout, benchmarks repeated per seed.

    Args:
        losses: The per-row losses.
        origin: The origin.
        treatment: The treatment system.
        reference: The reference system.
        metric: The loss column.
        block: The column resampled as a block (`month` or `iso_week`).
        reference_factor: The reference's loss is multiplied by this (C1's 0.98).

    Returns:
        Columns `arm` (`treatment` or `reference`), `site`, `time`, `seed`, `month`, and `loss`.
    """
    scoped = losses.filter(pl.col("origin") == origin)
    sides = {
        "treatment": scoped.filter(pl.col("system") == treatment),
        "reference": scoped.filter(pl.col("system") == reference).with_columns(
            pl.col(metric) * reference_factor
        ),
    }
    seeds = sorted(
        {seed for side in sides.values() for seed in side["seed"].unique().to_list()}
        - {BENCHMARK_SEED}
    ) or [0]
    frames = []
    for name, side in sides.items():
        repeated = (
            pl.concat([side.with_columns(seed=pl.lit(seed)) for seed in seeds])
            if side["seed"].unique().to_list() == [BENCHMARK_SEED]
            else side
        )
        frames.append(
            repeated.select(
                arm=pl.lit(name),
                site=pl.lit("national"),
                time="time",
                seed=pl.col("seed").cast(pl.Int64),
                month=pl.col(block),
                loss=pl.col(metric),
            )
        )
    return pl.concat(frames)


def t_interval(*, paired: pl.DataFrame, level: float) -> tuple[float, float]:
    """Return a t interval of the mean of the per-block mean differences, averaged over seeds.

    Args:
        paired: The output of `pair_frame`.
        level: The coverage in percent.

    Returns:
        The lower and upper bounds.
    """
    wide = (
        paired.filter(pl.col("arm") == "treatment")
        .select("time", "seed", "month", treatment="loss")
        .join(
            paired.filter(pl.col("arm") == "reference").select("time", "seed", reference="loss"),
            on=["time", "seed"],
        )
        .group_by("month")
        .agg(difference=(pl.col("treatment") - pl.col("reference")).mean())
    )
    values = wide["difference"].to_numpy()
    if values.size < 2:
        return float("nan"), float("nan")
    half = (
        stats.t.ppf(0.5 + level / 200.0, values.size - 1)
        * values.std(ddof=1)
        / np.sqrt(values.size)
    )
    return float(values.mean() - half), float(values.mean() + half)


def contrast(
    *,
    losses: pl.DataFrame,
    origin: str,
    treatment: str,
    reference: str,
    level: float,
    block: str,
    metric: str = "ae",
    reference_factor: float = 1.0,
) -> dict[str, float | str | int]:
    """Return one paired contrast: the estimate, the bootstrap and t intervals, and the MAEs.

    Args:
        losses: The per-row losses.
        origin: The origin.
        treatment: The treatment system.
        reference: The reference system.
        level: The coverage in percent.
        block: The resampled block column.
        metric: The loss column.
        reference_factor: The reference's loss factor.

    Returns:
        The contrast's numbers.
    """
    paired = pair_frame(
        losses=losses,
        origin=origin,
        treatment=treatment,
        reference=reference,
        metric=metric,
        block=block,
        reference_factor=reference_factor,
    )
    means = dict(paired.group_by("arm").agg(pl.col("loss").mean()).iter_rows())
    lower, upper = bootstrap_difference_at_level(
        losses=paired,
        treatment="treatment",
        reference="reference",
        metric="loss",
        level=level,
        n_resamples=N_RESAMPLES,
    )
    t_lower, t_upper = t_interval(paired=paired, level=level)
    return {
        "origin": origin,
        "treatment": treatment,
        "reference": reference,
        "reference_factor": reference_factor,
        "metric": metric,
        "level_pct": level,
        "block": block,
        "blocks": int(paired["month"].n_unique()),
        "treatment_mean": float(means["treatment"]),
        "reference_mean": float(means["reference"]),
        "estimate": float(means["treatment"] - means["reference"]),
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": t_lower,
        "t_upper": t_upper,
    }


def verdict(*, c1: dict, plain: dict) -> str:
    """Map C1 and the plain contrast to the pre-registered verdict.

    Args:
        c1: C1 (K1 against 0.98 times `gk`).
        plain: K1 against `gk`.

    Returns:
        `supported`, `refuted`, `small gain`, or `inconclusive`.
    """
    if c1["bootstrap_upper"] < 0 and c1["t_upper"] < 0:
        return "supported"
    if plain["bootstrap_lower"] > 0 and plain["t_lower"] > 0:
        return "refuted"
    if plain["bootstrap_upper"] < 0 and plain["t_upper"] < 0:
        return "small gain"
    return "inconclusive"


def slice_masks(*, settings: RunSettings, rows: pl.DataFrame) -> dict[str, pl.Expr]:
    """Return each slice's row filter.

    Args:
        settings: The run settings.
        rows: The scored rows, with `national_rows`' columns joined.

    Returns:
        Slice name mapped to a boolean expression.
    """
    country = settings.country
    days = rows.select("local_date", "daily_temperature_c", "daily_short_wave").unique()
    cold_limit = days["daily_temperature_c"].drop_nulls().quantile(COLD_SHARE)
    winter_days = days.filter(pl.col("local_date").dt.month().is_in(country.winter_months))
    dull_limit = winter_days["daily_short_wave"].drop_nulls().quantile(DULL_SHARE)
    month = pl.col("local_date").dt.month()
    day = pl.col("local_date").dt.day()
    (first_month, first_day), (last_month, last_day) = settings.festive_days
    festive = ((month == first_month) & (day >= first_day)) | (
        (month == last_month) & (day <= last_day)
    )
    holiday = pl.col("public_holiday") | pl.col("bridge_day")
    cold = pl.col("daily_temperature_c") < country.cold_day_threshold_c
    masks: dict[str, pl.Expr] = {"all": pl.lit(value=True)}
    masks |= {season: month.is_in(months) for season, months in SEASONS.items()}
    masks |= {
        "coldest_tenth_of_days": pl.col("daily_temperature_c") <= (cold_limit or np.nan),
        f"cold_below_{country.cold_day_threshold_c:g}c": cold,
        "cold_dull_days": cold & (pl.col("daily_short_wave") <= (dull_limit or np.nan)),
        "ordinary_winter_weekdays": month.is_in(country.winter_months)
        & (pl.col("local_date").dt.weekday() <= 5)
        & ~holiday
        & ~festive,
        "public_holidays": pl.col("public_holiday"),
        "bridge_days": pl.col("bridge_day"),
        "evening_peak": pl.col("local_hour") == country.evening_peak_local_hour,
        "midday": midday_mask(settings=settings),
    }
    return masks


def midday_mask(*, settings: RunSettings) -> pl.Expr:
    """Return the midday filter: UTC hours from the first of `midday_hours_utc` up to the second."""
    first, end = settings.midday_hours_utc
    return (pl.col("utc_hour") >= first) & (pl.col("utc_hour") < end)


def ablation_scopes(*, settings: RunSettings, losses: pl.DataFrame) -> dict[str, pl.Expr]:
    """Return the ablation's four scopes: two slices, each at all hours and at midday.

    The coldest tenth of days is computed from the rows given, so within the ablation months.

    Args:
        settings: The run settings.
        losses: The ablation's per-row losses, with `national_rows`' slice columns.

    Returns:
        Scope name mapped to a row filter.
    """
    masks = slice_masks(settings=settings, rows=losses)
    midday = midday_mask(settings=settings)
    return {
        f"{name}_{hours}": masks[name] & hour_mask
        for name in ("ordinary_winter_weekdays", "coldest_tenth_of_days")
        for hours, hour_mask in (("all_hours", pl.lit(value=True)), ("midday", midday))
    }


def metrics(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return each system's MAE, MAPE, normalised MAE, mean error, CRPS, and tails over the rows."""
    tails = [QUANTILE_COLUMNS[QUANTILE_LEVELS.index(level)] for level in TAIL_LEVELS]
    return (
        rows.group_by("origin", "system")
        .agg(
            hours=pl.col("time").n_unique(),
            seeds=pl.col("seed").n_unique(),
            mae_mw=pl.col("ae").mean(),
            mape_pct=pl.col("ape").mean(),
            nmae_pct=pl.col("ae").mean() / pl.col("actual_mw").mean() * 100,
            mean_error_mw=pl.col("error").mean(),
            crps_11q_mw=pl.col("crps_11q").mean(),
            **{f"pinball_{column}_mw": pl.col(f"pinball_{column}").mean() for column in tails},
            **{f"coverage_{column}": pl.col(f"cover_{column}").mean() for column in tails},
        )
        .sort("origin", "system")
    )


def with_slices(*, losses: pl.DataFrame, national: pl.DataFrame) -> pl.DataFrame:
    """Join the slice columns of `national_rows` onto the losses."""
    return losses.join(
        national.select(
            "time",
            "local_hour",
            "utc_hour",
            "daily_temperature_c",
            "public_holiday",
            "bridge_day",
            "daily_short_wave",
        ),
        on="time",
        how="left",
    )


def slice_table(*, settings: RunSettings, losses: pl.DataFrame) -> pl.DataFrame:
    """Return `metrics` of every slice."""
    frames = [
        metrics(rows=part).with_columns(slice=pl.lit(name))
        for name, mask in slice_masks(settings=settings, rows=losses).items()
        if (part := losses.filter(mask)).height
    ]
    return pl.concat(frames, how="diagonal_relaxed")


def temperature_deciles(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return each system's MAE and mean error by decile of the daily temperature."""
    days = (
        losses.select("local_date", "daily_temperature_c")
        .unique()
        .drop_nulls()
        .sort("daily_temperature_c")
        .with_columns(decile=(pl.int_range(pl.len()) * DECILES // pl.len() + 1).cast(pl.Int8))
    )
    return (
        losses.join(days.select("local_date", "decile"), on="local_date", how="inner")
        .group_by("origin", "system", "decile")
        .agg(
            days=pl.col("local_date").n_unique(),
            temperature_low_c=pl.col("daily_temperature_c").min(),
            temperature_high_c=pl.col("daily_temperature_c").max(),
            mae_mw=pl.col("ae").mean(),
            mean_error_mw=pl.col("error").mean(),
        )
        .sort("origin", "system", "decile")
    )


def print_contrast(*, name: str, result: dict) -> None:
    """Print one contrast on one line."""
    print(
        f"{name}: {result['treatment']} - {result['reference_factor']:g} x {result['reference']} "
        f"({result['origin']}) = {result['estimate']:.1f}, {result['level_pct']}% bootstrap "
        f"[{result['bootstrap_lower']:.1f}, {result['bootstrap_upper']:.1f}], t "
        f"[{result['t_lower']:.1f}, {result['t_upper']:.1f}], {result['blocks']} blocks",
        flush=True,
    )


def write_json(*, path: Path, payload: dict) -> None:
    """Write a JSON file atomically."""
    write_atomic(path=path, text=json.dumps(payload, indent=1, default=str) + "\n")


def score_screen(*, settings: RunSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the screen months (interim) and write the advance decision."""
    months = list(settings.country.screen_months)
    losses = gather(
        settings=settings,
        root=root,
        arms_seeds={"k1": settings.seeds, "k1-09utc": settings.seeds},
        months=months,
        national=national,
        benchmarks=True,
    )
    table = metrics(rows=losses)
    mae = {(row["origin"], row["system"]): row["mae_mw"] for row in table.iter_rows(named=True)}
    first = settings.country.origins[0].name
    ratio = mae[(first, "k1")] / mae[(first, "gk")]
    payload = {
        "interim": True,
        "months": months,
        "metrics": table.to_dicts(),
        "k1_over_gk_mae": ratio,
        "limit": settings.screen_ratio_limit,
        "advance": ratio <= settings.screen_ratio_limit,
    }
    print(table)
    print(f"Interim screen: K1 MAE / GK MAE = {ratio:.3f}; advance = {payload['advance']}.")
    write_json(path=root / "scores" / "screen.json", payload=payload)


def score_controls(*, settings: RunSettings, root: Path, national: pl.DataFrame) -> None:
    """Score each control against K1 on the screen months (interim), with the audit triggers."""
    controls = [arm.name for arm in settings.arms if arm.kind == "control"]
    seeds = settings.control_seeds
    losses = with_slices(
        losses=gather(
            settings=settings,
            root=root,
            arms_seeds={"k1": seeds} | dict.fromkeys(controls, seeds),
            months=list(settings.country.screen_months),
            national=national,
            benchmarks=False,
        ),
        national=national,
    )
    origin = settings.arm(name="k1").origin
    coldest = slice_masks(settings=settings, rows=losses)["coldest_tenth_of_days"]
    results = {}
    for control in controls:
        if control == NO_HISTORY_ARM:
            result = contrast(
                losses=losses.filter(coldest),
                origin=origin,
                treatment=control,
                reference="k1",
                level=SECONDARY_LEVEL,
                block="iso_week",
            )
            results[f"{control}_coldest_tenth_of_days"] = result
            print_contrast(name=f"control {control} coldest tenth of days", result=result)
        result = contrast(
            losses=losses,
            origin=origin,
            treatment=control,
            reference="k1",
            level=SECONDARY_LEVEL,
            block="iso_week",
        )
        change = float(result["treatment_mean"]) / float(result["reference_mean"]) - 1
        if control == NO_HISTORY_ARM:
            audit = change < -AUDIT_SHARE
        elif control == "calendar":
            audit = abs(change) > AUDIT_SHARE
        else:
            audit = False
        results[control] = result | {"mae_change_share": change, "audit_trigger": audit}
        print_contrast(name=f"control {control}", result=result)
        print(f"  MAE change {change:+.2%}; audit trigger: {audit}")
    write_json(
        path=root / "scores" / "controls.json", payload={"interim": True, "controls": results}
    )


def score_ablation(*, settings: RunSettings, root: Path, national: pl.DataFrame) -> None:
    """Score `T-mm`, `T-max`, and `T-min` against `T-mean` on the two slices and both hour sets."""
    arms = [*ABLATION_ARMS.values(), ABLATION_REFERENCE]
    losses = with_slices(
        losses=gather(
            settings=settings,
            root=root,
            arms_seeds=dict.fromkeys(arms, settings.seeds),
            months=list(settings.ablation_months),
            national=national,
            benchmarks=False,
        ),
        national=national,
    )
    origin = settings.arm(name="k1").origin
    results: dict[str, dict] = {}
    for scope, mask in ablation_scopes(settings=settings, losses=losses).items():
        part = losses.filter(mask)
        for label, arm in ABLATION_ARMS.items():
            result = contrast(
                losses=part,
                origin=origin,
                treatment=arm,
                reference=ABLATION_REFERENCE,
                level=SECONDARY_LEVEL,
                block="iso_week",
            )
            results[f"{label}_{scope}"] = result | {"label": label, "scope": scope}
            print_contrast(name=f"ablation {label} {scope}", result=result)
    write_json(path=root / "scores" / "ablation.json", payload={"contrasts": results})


def score_final(*, settings: RunSettings, root: Path, national: pl.DataFrame) -> None:
    """Score every development month: C1 to C4, the verdict, the slices, and the tails."""
    months = list(settings.country.dev_months)
    losses = with_slices(
        losses=gather(
            settings=settings,
            root=root,
            arms_seeds={"k1": settings.seeds, "k1-09utc": settings.seeds},
            months=months,
            national=national,
            benchmarks=True,
        ),
        national=national,
    )
    first, second = (origin.name for origin in settings.country.origins)

    def planned(
        *, origin: str, treatment: str, reference: str, factor: float = 1.0
    ) -> dict[str, float | str | int]:
        return contrast(
            losses=losses,
            origin=origin,
            treatment=treatment,
            reference=reference,
            level=CONTRAST_LEVEL,
            block="month",
            reference_factor=factor,
        )

    results = {
        "C1": planned(origin=first, treatment="k1", reference="gk", factor=C1_FACTOR),
        "C2": planned(origin=first, treatment="k1", reference="rte"),
        "C3": planned(origin=first, treatment="k1", reference="rte_debiased"),
        "C4": planned(origin=second, treatment="k1-09utc", reference="rte"),
        "plain_k1_vs_gk": planned(origin=first, treatment="k1", reference="gk"),
    }
    for name, result in results.items():
        print_contrast(name=name, result=result)
    decision = verdict(c1=results["C1"], plain=results["plain_k1_vs_gk"])
    print(f"Verdict (C1): {decision}", flush=True)
    out = root / "scores"
    slices = slice_table(settings=settings, losses=losses)
    slices.write_parquet(out / "slices.parquet")
    temperature_deciles(losses=losses).write_parquet(out / "temperature_deciles.parquet")
    losses.write_parquet(out / "rows.parquet")
    print(slices.filter(pl.col("slice") == "all"))
    write_json(path=out / "final.json", payload={"months": months, "contrasts": results})
    write_json(path=out / "verdict.json", payload={"verdict": decision, "C1": results["C1"]})


def score_validation(*, settings: RunSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the smoke chains' held-out rows: every arm against K1, and count the benchmark rows."""
    month = settings.country.screen_months[0]
    arms = [
        arm.name
        for arm in settings.arms
        if (chain_dir(root=root, arm=arm.name, month=month, seed=0) / "done.json").exists()
    ]
    if "k1" not in arms:
        msg = f"no finished smoke chain of k1 for {month} under {root}"
        raise FileNotFoundError(msg)
    frames = [
        chain_losses(
            settings=settings,
            root=root,
            arm=arm,
            month=month,
            seed=0,
            kind="val",
            national=national,
        )
        for arm in arms
    ]
    losses = with_slices(
        losses=pl.concat(frames, how="diagonal_relaxed").with_columns(
            iso_week=pl.col("local_date").dt.strftime("%G-W%V")
        ),
        national=national,
    )
    # The 09:00 UTC twin's rows share K1's hours, so the contrasts pool both origins as one.
    losses = losses.with_columns(origin=pl.lit("validation"))
    results = {
        arm: contrast(
            losses=losses,
            origin="validation",
            treatment=arm,
            reference="k1",
            level=CONTRAST_LEVEL,
            block="iso_week",
        )
        for arm in arms
        if arm != "k1"
    }
    for name, result in results.items():
        print_contrast(name=f"validation {name}", result=result)
    benchmark_rows = {
        f"{stored}-{origin.name}": read_predictions(
            experiment_id=settings.benchmark_experiment_id,
            name=f"{stored}-{origin.name}",
            row_set_id=row_set_id(origin=origin.name),
        ).height
        for stored in settings.benchmarks.values()
        for origin in settings.country.origins
    }
    print(f"Benchmark sets readable (rows only, not scored): {benchmark_rows}")
    out = root / "scores"
    slices = slice_table(settings=settings, losses=losses)
    slices.write_parquet(out / "slices.parquet")
    temperature_deciles(losses=losses).write_parquet(out / "temperature_deciles.parquet")
    losses.write_parquet(out / "rows.parquet")
    print(slices.filter(pl.col("slice") == "all"))
    write_json(
        path=out / "validation.json",
        payload={"month": month, "arms": arms, "contrasts": results, "benchmarks": benchmark_rows},
    )


def export(*, settings: RunSettings, root: Path) -> None:
    """Write K1's and the twin's national test quantiles as prediction sets of this experiment."""
    country = settings.country
    for arm in ("k1", "k1-09utc"):
        origin = settings.arm(name=arm).origin
        frames = [
            pl.scan_parquet(
                chain_dir(root=root, arm=arm, month=month, seed=seed) / "predictions.parquet"
            )
            .filter(
                (pl.col("series_id") == country.national_series_id) & (pl.col("row_kind") == "test")
            )
            .select("valid_time", "local_date", *QUANTILE_COLUMNS, seed=pl.lit(seed))
            .collect()
            for month in country.dev_months
            for seed in settings.seeds
        ]
        long = (
            pl.concat(frames)
            .unpivot(
                index=["valid_time", "local_date", "seed"],
                on=list(QUANTILE_COLUMNS),
                variable_name="column",
                value_name="forecast_mw",
            )
            .with_columns(
                quantile=pl.col("column")
                .replace_strict(dict(zip(QUANTILE_COLUMNS, QUANTILE_LEVELS, strict=True)))
                .cast(pl.Float64)
            )
            .drop("column")
            .sort("seed", "valid_time", "quantile")
        )
        name = arm if arm.endswith(origin) else f"{arm}-{origin}"
        path = write_predictions(
            experiment_id=settings.experiment_id,
            name=name,
            frame=long,
            kind="quantiles",
            row_set_id=row_set_id(origin=origin),
        )
        print(f"Wrote {path} ({long.height} rows).")


SCORERS: Final[dict[str, Callable[..., None]]] = {
    "screen": score_screen,
    "controls": score_controls,
    "final": score_final,
    "ablation": score_ablation,
}


def main() -> None:
    """Run one scoring mode, or the validation scoring of a smoke run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=MODES, default="final")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    national = national_rows(settings=settings, sealed=args.sealed)
    if args.smoke:
        score_validation(settings=settings, root=root, national=national)
        return
    months = {
        "screen": settings.country.screen_months,
        "controls": settings.country.screen_months,
        "final": settings.country.dev_months,
        "export": settings.country.dev_months,
        "ablation": settings.ablation_months,
    }[args.mode]
    check_months(settings=settings, months=list(months), sealed=args.sealed)
    if args.mode == "export":
        export(settings=settings, root=root)
        return
    SCORERS[args.mode](settings=settings, root=root, national=national)


if __name__ == "__main__":
    main()
