"""Experiment 778: score every arm and benchmark on the fixed rows, and test the planned contrasts.

A row is one scored national hour of a development month (`national_hourly.parquet`'s `scored`);
both origins share the hours. Every arm must forecast every row: a missing forecast stops the
scorer. The loss of a row is its absolute error in MW against ENTSO-E's actual load.

- **Metrics**, per origin, arm, and slice: the mean absolute error (MAE, MW), the mean absolute
  percentage error (MAPE, %), the MAE normalised by the mean load (%), and the mean error (actual
  minus forecast, MW). The slices: all hours, each season, cold days (a target day whose national
  population-weighted measured temperature averages below `cold_day_threshold_c`), the coldest
  tenth of target days by that daily mean, winter weekdays (December to February, Monday to Friday,
  not a holiday or bridge day), public holidays, bridge days, the evening peak hour, and the screen
  months. The mean error is also given by decile of that daily temperature.
- **C1** (sets the verdict, 08:00 UTC origin): the per-row loss of `gk` minus 1.25 times the
  per-row loss of `rte`. **C2** (reported): `gk` minus `g`. Each is read through a 97.5% interval
  (Bonferroni across two) from 20,000 resamples of whole calendar months of target days, with
  `studies.bootstrap.bootstrap_difference_at_level`. Supported: the bootstrap upper bound is below
  zero and a t interval at the same level over the 24 monthly mean differences agrees, its upper
  bound below zero too. Refuted: the bootstrap lower bound is above zero; the t interval is not
  needed for a refutation. Otherwise inconclusive. The verdict is `invalid` instead where P0
  misses the paper by more than `invalid_miss_pct`.
- **Resolution**: the half-widths of the paired 95% intervals of `gk` against `rte`, `gk` against
  `rte_debiased`, and `g` against `gk`, in MW and as a share of `gk`'s MAE.
- **Predictions P0 to P5**, each checked against its stated range. P0 is the pre-registered
  positive control; the post hoc control with the calendar day types is reported beside it as
  `P0_calendar_posthoc` and sets no verdict.

A month is the target day's local month. A sealed month (from `sealed_from_month`) is refused
unless `--sealed` is given. In `--smoke` the report prints every development metric as `hidden`,
and a resampling block is one target day because one month cannot be resampled. Outputs go to
`scores/` (a real run needs the `fixed_code_review` marker).
"""

import argparse
import json
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00778_gate import add_common_arguments, check_months, gate_or_smoke
from e00778_settings import SETTINGS_BY_NAME, CountrySettings
from scipy import stats
from studies.bootstrap import bootstrap_difference_at_level

ARMS: Final[tuple[str, ...]] = ("g", "gk", "rte", "rte_debiased", "last_week", "climatology")
CONTRAST_LEVEL: Final[float] = 97.5
RESOLUTION_LEVEL: Final[float] = 95.0
N_RESAMPLES: Final[int] = 20_000
GATE_FACTOR: Final[float] = 1.25
DECILES: Final[int] = 10
COLD_SHARE: Final[float] = 0.1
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
PREDICTIONS: Final[dict[str, tuple[float, float]]] = {
    "P1_rte_mae_mw": (500.0, 1100.0),
    "P2_gk_over_rte": (1.10, 1.40),
    "P3_filter_gain": (0.03, 0.10),
    "P4_debias_gain": (0.03, 0.25),
    "P5_climatology_over_rte": (4.0, 8.0),
}
"""Each prediction's inclusive range."""


def scored_rows(*, settings: CountrySettings, root: Path, months: list[str]) -> pl.DataFrame:
    """Return one row per scored hour and origin, with every arm's forecast and the slice columns.

    Args:
        settings: The country settings.
        root: The output folder.
        months: The months scored.

    Returns:
        Columns `origin`, `time`, `local_date`, `local_hour`, `month`, `actual_mw`, one column per
        arm, `daily_temperature_c`, and the calendar flags.

    Raises:
        RuntimeError: If any arm misses a scored row.
    """
    tables = root / "tables"
    national = pl.read_parquet(tables / "national_hourly.parquet")
    calendar = pl.read_parquet(tables / "calendar_daily.parquet").filter(
        pl.col("series_id") == settings.national_series_id
    )
    daily = national.group_by("local_date").agg(
        daily_temperature_c=pl.col("station_temperature_c").mean()
    )
    base = (
        national.filter(pl.col("scored"))
        .with_columns(month=pl.col("local_date").dt.strftime("%Y-%m"))
        .filter(pl.col("month").is_in(months))
        .join(daily, on="local_date", how="left")
        .join(
            calendar.select("local_date", "public_holiday", "bridge_day"),
            on="local_date",
            how="left",
        )
        .select(
            "time",
            "local_date",
            "local_hour",
            "month",
            "actual_mw",
            "daily_temperature_c",
            "public_holiday",
            "bridge_day",
        )
    )
    gam = pl.read_parquet(root / "fits" / "development.parquet")
    benchmarks = pl.read_parquet(root / "fits" / "benchmarks.parquet").select(
        "time", "rte", "rte_debiased", "last_week", "climatology"
    )
    frames = []
    for origin in settings.origins:
        frame = (
            base.join(
                gam.filter(pl.col("origin") == origin.name).select("time", "g", "gk"),
                on="time",
                how="left",
            )
            .join(benchmarks, on="time", how="left")
            .with_columns(origin=pl.lit(origin.name))
        )
        missing = {arm: frame[arm].null_count() for arm in ARMS if frame[arm].null_count()}
        if missing:
            msg = f"origin {origin.name}: arms miss scored rows: {missing}"
            raise RuntimeError(msg)
        frames.append(frame)
    return pl.concat(frames)


def slice_masks(*, settings: CountrySettings, rows: pl.DataFrame) -> dict[str, pl.Expr]:
    """Return each slice's row filter.

    Args:
        settings: The country settings.
        rows: The scored rows of one origin.

    Returns:
        Slice name mapped to a boolean expression.
    """
    days = rows.select("local_date", "daily_temperature_c").unique().drop_nulls()
    cold_limit = float(days["daily_temperature_c"].quantile(COLD_SHARE) or np.nan)
    weekday = pl.col("local_date").dt.weekday() <= 5
    month_of_year = pl.col("local_date").dt.month()
    masks: dict[str, pl.Expr] = {"all": pl.lit(value=True)}
    for season in ("winter", "spring", "summer", "autumn"):
        months = [month for month, name in SEASONS.items() if name == season]
        masks[season] = month_of_year.is_in(months)
    masks |= {
        f"cold_below_{settings.cold_day_threshold_c:g}c": pl.col("daily_temperature_c")
        < settings.cold_day_threshold_c,
        "coldest_tenth_of_days": pl.col("daily_temperature_c") <= cold_limit,
        "winter_weekdays": month_of_year.is_in(settings.winter_months)
        & weekday
        & ~pl.col("public_holiday")
        & ~pl.col("bridge_day"),
        "public_holidays": pl.col("public_holiday"),
        "bridge_days": pl.col("bridge_day"),
        "evening_peak": pl.col("local_hour") == settings.evening_peak_local_hour,
        "screen_months": pl.col("month").is_in(settings.screen_months),
    }
    return masks


def metrics(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the MAE, MAPE, normalised MAE, and mean error of every arm over the rows."""
    return pl.DataFrame(
        [
            {
                "arm": arm,
                "hours": rows.height,
                "mae_mw": rows.select((pl.col(arm) - pl.col("actual_mw")).abs().mean()).item(),
                "mape_pct": rows.select(
                    ((pl.col(arm) - pl.col("actual_mw")).abs() / pl.col("actual_mw")).mean() * 100
                ).item(),
                "nmae_pct": rows.select(
                    (pl.col(arm) - pl.col("actual_mw")).abs().mean()
                    / pl.col("actual_mw").mean()
                    * 100
                ).item(),
                "mean_error_mw": rows.select((pl.col("actual_mw") - pl.col(arm)).mean()).item(),
            }
            for arm in ARMS
        ],
        schema_overrides={"hours": pl.Int64},
    )


def losses(*, rows: pl.DataFrame, block: str) -> pl.DataFrame:
    """Return the per-row losses of every arm, plus `rte_x1_25`, in `studies.bootstrap`'s layout.

    Args:
        rows: The scored rows of one origin.
        block: The column used as the resampling block.

    Returns:
        Columns `arm`, `site`, `time`, `seed`, `month`, `loss`.
    """
    frames = [
        rows.select(
            arm=pl.lit(arm),
            site=pl.lit("national"),
            time="time",
            seed=pl.lit(0),
            month=pl.col(block).cast(pl.String),
            loss=(pl.col(arm) - pl.col("actual_mw")).abs(),
        )
        for arm in ARMS
    ]
    frames.append(
        rows.select(
            arm=pl.lit("rte_x1_25"),
            site=pl.lit("national"),
            time="time",
            seed=pl.lit(0),
            month=pl.col(block).cast(pl.String),
            loss=GATE_FACTOR * (pl.col("rte") - pl.col("actual_mw")).abs(),
        )
    )
    return pl.concat(frames)


def t_interval(
    *, loss: pl.DataFrame, treatment: str, reference: str, level: float
) -> tuple[float, float]:
    """Return a t interval of the mean of the per-block mean differences.

    Args:
        loss: The output of `losses`.
        treatment: The treatment arm.
        reference: The reference arm.
        level: The coverage in percent.

    Returns:
        The lower and upper bounds.
    """
    paired = (
        loss.filter(pl.col("arm") == treatment)
        .select("time", "month", treatment="loss")
        .join(loss.filter(pl.col("arm") == reference).select("time", reference="loss"), on="time")
        .group_by("month")
        .agg(difference=(pl.col("treatment") - pl.col("reference")).mean())
    )
    values = paired["difference"].to_numpy()
    if values.size < 2:
        return float("nan"), float("nan")
    half = (
        stats.t.ppf(0.5 + level / 200.0, values.size - 1)
        * values.std(ddof=1)
        / np.sqrt(values.size)
    )
    return float(values.mean() - half), float(values.mean() + half)


def contrast(
    *, loss: pl.DataFrame, treatment: str, reference: str, level: float
) -> dict[str, float | str]:
    """Return the bootstrap and t intervals of one paired contrast, and its verdict.

    Args:
        loss: The output of `losses`.
        treatment: The treatment arm.
        reference: The reference arm.
        level: The coverage in percent.

    Returns:
        The estimate, both intervals, and `supported`, `refuted`, or `inconclusive`.
    """
    paired = (
        loss.filter(pl.col("arm") == treatment)
        .select("time", treatment="loss")
        .join(loss.filter(pl.col("arm") == reference).select("time", reference="loss"), on="time")
    )
    estimate = float(np.mean(paired["treatment"].to_numpy() - paired["reference"].to_numpy()))
    lower, upper = bootstrap_difference_at_level(
        losses=loss,
        treatment=treatment,
        reference=reference,
        metric="loss",
        level=level,
        n_resamples=N_RESAMPLES,
    )
    t_lower, t_upper = t_interval(loss=loss, treatment=treatment, reference=reference, level=level)
    if upper < 0 and t_upper < 0:
        verdict = "supported"
    elif lower > 0:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    return {
        "treatment": treatment,
        "reference": reference,
        "level_pct": level,
        "estimate_mw": estimate,
        "bootstrap_lower_mw": lower,
        "bootstrap_upper_mw": upper,
        "t_lower_mw": t_lower,
        "t_upper_mw": t_upper,
        "blocks": int(loss["month"].n_unique()),
        "verdict": verdict,
    }


def temperature_deciles(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return each arm's mean error (actual minus forecast) by decile of the daily temperature."""
    days = (
        rows.select("local_date", "daily_temperature_c")
        .unique()
        .drop_nulls()
        .sort("daily_temperature_c")
    )
    days = days.with_columns(
        decile=(pl.int_range(pl.len()) * DECILES // pl.len() + 1).cast(pl.Int8)
    )
    joined = rows.join(days.select("local_date", "decile"), on="local_date", how="inner")
    return (
        joined.group_by("decile")
        .agg(
            days=pl.col("local_date").n_unique(),
            temperature_low_c=pl.col("daily_temperature_c").min(),
            temperature_high_c=pl.col("daily_temperature_c").max(),
            **{f"{arm}_mean_error_mw": (pl.col("actual_mw") - pl.col(arm)).mean() for arm in ARMS},
        )
        .sort("decile")
    )


def predictions(*, overall: pl.DataFrame) -> dict[str, dict[str, float | bool]]:
    """Return P1 to P5: each value, its range, and whether it falls inside.

    Args:
        overall: The `all` slice's metrics of the 08:00 UTC origin.

    Returns:
        Prediction name mapped to value, range, and `held`.
    """
    mae = dict(overall.select("arm", "mae_mw").iter_rows())
    values = {
        "P1_rte_mae_mw": mae["rte"],
        "P2_gk_over_rte": mae["gk"] / mae["rte"],
        "P3_filter_gain": (mae["g"] - mae["gk"]) / mae["g"],
        "P4_debias_gain": (mae["rte"] - mae["rte_debiased"]) / mae["rte"],
        "P5_climatology_over_rte": mae["climatology"] / mae["rte"],
    }
    return {
        name: {
            "value": value,
            "low": PREDICTIONS[name][0],
            "high": PREDICTIONS[name][1],
            "held": PREDICTIONS[name][0] <= value <= PREDICTIONS[name][1],
        }
        for name, value in values.items()
    }


def positive_control(
    *, settings: CountrySettings, root: Path, name: str = "positive_control"
) -> dict[str, float | bool] | None:
    """Return a control's MAPE of each arm beside the paper's, the misses, and the outcome.

    Args:
        settings: The country settings.
        root: The output folder.
        name: `positive_control` (the pre-registered P0) or `positive_control_calendar_posthoc`.

    Returns:
        The numbers, or None where the control has not run. P0 carries `held` (the larger miss is
        within the tolerance) and `verdict_void` (the larger miss is above `invalid_miss_pct`);
        the post hoc control carries only `within_tolerance_posthoc`, because it sets no verdict.
    """
    path = root / "fits" / f"{name}.parquet"
    if not path.exists():
        return None
    frame = pl.read_parquet(path)
    control = settings.positive_control
    result: dict[str, float | bool] = {"hours": float(frame.height)}
    for arm, paper in (("g", control.paper_mape_gam_pct), ("gk", control.paper_mape_kalman_pct)):
        value = frame.select(
            ((pl.col(arm) - pl.col("target")).abs() / pl.col("target")).mean() * 100
        ).item()
        result[f"{arm}_mape_pct"] = value
        result[f"{arm}_paper_mape_pct"] = paper
        result[f"{arm}_miss_pct"] = value - paper
    misses = [abs(float(result["g_miss_pct"])), abs(float(result["gk_miss_pct"]))]
    if name == "positive_control":
        result["held"] = max(misses) <= control.tolerance_pct
        result["verdict_void"] = max(misses) > control.invalid_miss_pct
    else:
        result["within_tolerance_posthoc"] = max(misses) <= control.tolerance_pct
    return result


def main() -> None:
    """Score both origins and write `scores/`."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--month", action="append", default=None, help="a month (repeatable)")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, marker="fixed_code_review", smoke=args.smoke, smoke_dir=args.smoke_dir
    )
    months = args.month or list(settings.dev_months)
    check_months(settings=settings, months=months, sealed=args.sealed)
    rows = scored_rows(settings=settings, root=root, months=months)
    block = "local_date" if args.smoke else "month"
    out = root / "scores"
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"smoke": args.smoke, "block": block, "months": months}
    slice_frames, decile_frames = [], []
    verdicts: dict[str, str] = {}
    for origin in settings.origins:
        origin_rows = rows.filter(pl.col("origin") == origin.name)
        for name, mask in slice_masks(settings=settings, rows=origin_rows).items():
            part = origin_rows.filter(mask)
            if part.height:
                slice_frames.append(
                    metrics(rows=part).with_columns(origin=pl.lit(origin.name), slice=pl.lit(name))
                )
        decile_frames.append(
            temperature_deciles(rows=origin_rows).with_columns(origin=pl.lit(origin.name))
        )
        loss = losses(rows=origin_rows, block=block)
        c1 = contrast(loss=loss, treatment="gk", reference="rte_x1_25", level=CONTRAST_LEVEL)
        verdicts[origin.name] = str(c1["verdict"])
        summary[f"contrasts_{origin.name}"] = {
            "C1": c1,
            "C2": contrast(loss=loss, treatment="gk", reference="g", level=CONTRAST_LEVEL),
        }
        resolution = {}
        mae_gk = float(origin_rows.select((pl.col("gk") - pl.col("actual_mw")).abs().mean()).item())
        for treatment, reference in (("gk", "rte"), ("gk", "rte_debiased"), ("g", "gk")):
            result = contrast(
                loss=loss, treatment=treatment, reference=reference, level=RESOLUTION_LEVEL
            )
            half = (float(result["bootstrap_upper_mw"]) - float(result["bootstrap_lower_mw"])) / 2
            resolution[f"{treatment}_vs_{reference}"] = {
                "half_width_mw": half,
                "share_of_gk_mae": half / mae_gk,
            }
        summary[f"resolution_{origin.name}"] = resolution
    slices = pl.concat(slice_frames)
    deciles = pl.concat(decile_frames)
    first = settings.origins[0].name
    overall = slices.filter((pl.col("origin") == first) & (pl.col("slice") == "all"))
    summary["predictions"] = predictions(overall=overall)
    summary["P0"] = positive_control(settings=settings, root=root)
    summary["P0_calendar_posthoc"] = positive_control(
        settings=settings, root=root, name="positive_control_calendar_posthoc"
    )
    p0 = summary["P0"]
    # A pre-registered control that misses the paper by more than `invalid_miss_pct` voids C1.
    summary["verdict"] = (
        "invalid" if isinstance(p0, dict) and p0["verdict_void"] else verdicts[first]
    )
    slices.write_parquet(out / "slices.parquet")
    deciles.write_parquet(out / "temperature_deciles.parquet")
    rows.write_parquet(out / "scored_rows.parquet")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(
        f"Scored {rows.height} rows ({rows['time'].n_unique()} hours per origin, "
        f"{rows['month'].n_unique()} months); wrote {out}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
