"""Diagnose arm R's high median forecast at series 28 from experiment 740's stored files.

Prints and stores (`diagnosis.json`) every diagnosis number the page quotes: the split of the mean
error of the median into the skew part and the calibration part, the error by month, lead band,
hour, and time of day, climatology's error, series 28's level history, the flagged zeros, the kept
fine-tuning epoch, and the newest offset knot per fold.

Run: `python e00748_diagnose.py` in an environment with `torch` (the `gpu` group), which reads the
saved fine-tuned networks for their offset knots.
"""

import json
from typing import Final

import e00748_common as c
import numpy as np
import polars as pl

FLAGS: Final = (
    c.E740.parent
    / "00398-load-shift-event-rescore-without-flagged-zero-actuals"
    / "flagged_keys.parquet"
)
"""Experiment 398's flagged half-hours, which experiment 740's cleaning drops."""

OBSERVED: Final = c.E740 / "arm_R" / "inputs" / "observed.parquet"
"""Arm R's observed-power grid in MW, series 28 in the right sign."""

GSP_ROW_OF_SERIES_28: Final[int] = 0
"""Series 28 (D1) is the first site of the GSP group, so its knots are row 0."""


def part_of_day() -> pl.Expr:
    """Return midday (valid hours 09 to 15 UTC), night (21 to 04 UTC), or shoulder."""
    hour = pl.col("valid_time").dt.hour()
    return (
        pl.when(hour.is_between(9, 15))
        .then(pl.lit("midday"))
        .when((hour >= 21) | (hour <= 4))
        .then(pl.lit("night"))
        .otherwise(pl.lit("shoulder"))
    )


def lead_band() -> pl.Expr:
    """Return the lead band label of a row."""
    lead = pl.col("lead_days")
    return (
        pl.when(lead < 1)
        .then(pl.lit("0-1"))
        .when(lead < 3)
        .then(pl.lit("1-3"))
        .when(lead < 7)
        .then(pl.lit("3-7"))
        .otherwise(pl.lit("7-14"))
    )


def stored_losses() -> pl.DataFrame:
    """Return experiment 740's per-seed series-28 losses of arm R's network and climatology."""
    return pl.concat(
        pl.read_parquet(c.LOSSES / f"{m}.parquet").filter(
            pl.col("time_series_id") == c.SERIES_28,
            pl.col("seed").is_in(c.SEEDS),
            pl.col("model").is_in(["network", "climatology", "manual_heuristic"]),
        )
        for m in c.MONTHS
    ).with_columns(month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"))


def bias_aggs() -> dict[str, pl.Expr]:
    """Return the bias measures, in MW and as a share."""
    cap = c.CAPACITY_MW[c.SERIES_28]
    return {
        "mean_error_mw": cap * pl.col("err").mean(),
        "median_minus_mean_mw": cap * pl.col("median_minus_mean").mean(),
        "mean_forecast_error_mw": cap * (pl.col("err") - pl.col("median_minus_mean")).mean(),
        "share_below_median": (pl.col("err") > 0).mean(),
        "reading_mw": cap * pl.col("observed").mean(),
        "rows": pl.len(),
    }


def kept_epochs() -> pl.DataFrame:
    """Return the kept fine-tuning epoch of each fold and seed."""
    rows = []
    for m in c.MONTHS:
        for s in c.SEEDS:
            path = (
                c.E740 / "arm_R" / "work" / "gsp" / "loss_history" / "finetune" / f"{m}_s{s}.json"
            )
            rows.append(
                {"month": m, "seed": s, "kept_epoch": json.loads(path.read_text())["best_epoch"]}
            )
    return pl.DataFrame(rows)


def newest_knots() -> pl.DataFrame:
    """Return series 28's newest offset knot, and the knot before it, per fold and seed."""
    import torch  # ty: ignore[unresolved-import]

    rows = []
    for m in c.MONTHS:
        for s in c.SEEDS:
            path = c.E740 / "arm_R" / "work" / "gsp" / "models" / "K_LG35_B1" / f"{m}_d0_s{s}.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            old = state["knots_old"][GSP_ROW_OF_SERIES_28, :, 0].numpy()
            new = float(state["knot_new"][GSP_ROW_OF_SERIES_28, 0])
            rows.append(
                {"month": m, "seed": s, "newest_knot": new, "previous_knot": float(old[-1])}
            )
    return pl.DataFrame(rows)


def main() -> None:
    """Print and store the diagnosis."""
    out: dict = {}
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(220)
    losses = stored_losses()
    net = losses.filter(pl.col("model") == "network").with_columns(
        part=part_of_day(), band=lead_band(), hour=pl.col("valid_time").dt.hour()
    )
    out["overall"] = net.select(**bias_aggs()).to_dicts()[0]
    out["overall_by_seed"] = net.group_by("seed").agg(**bias_aggs()).sort("seed").to_dicts()
    baselines = (
        losses.filter(pl.col("model") != "network")
        .group_by("model")
        .agg(
            mean_error_mw=c.CAPACITY_MW[28] * pl.col("err").mean(),
            share_below_median=(pl.col("err") > 0).mean(),
        )
    )
    out["baselines"] = baselines.sort("model").to_dicts()
    tables = {
        "by_month": net.group_by("month").agg(**bias_aggs()).sort("month"),
        "by_band": net.group_by("band").agg(**bias_aggs()).sort("band"),
        "by_hour": net.group_by("hour").agg(**bias_aggs()).sort("hour"),
        "by_part_and_band": net.with_columns(long=pl.col("lead_days") >= 3)
        .group_by("part", "long")
        .agg(**bias_aggs())
        .sort("part", "long"),
        "by_month_and_band": net.group_by("month", "band").agg(**bias_aggs()).sort("month", "band"),
        "by_month_and_part": net.group_by("month", "part").agg(**bias_aggs()).sort("month", "part"),
        "climatology_by_month": losses.filter(pl.col("model") == "climatology")
        .group_by("month")
        .agg(
            mean_error_mw=c.CAPACITY_MW[28] * pl.col("err").mean(),
            share_below=(pl.col("err") > 0).mean(),
        )
        .sort("month"),
    }
    observed = pl.read_parquet(OBSERVED).filter(pl.col("time_series_id") == c.SERIES_28)
    tables["level_history"] = (
        observed.with_columns(
            part=part_of_day(),
            quarter=pl.col("valid_time").dt.year().cast(pl.String)
            + "Q"
            + pl.col("valid_time").dt.quarter().cast(pl.String),
        )
        .group_by("quarter", "part")
        .agg(mean_mw=pl.col("power").mean(), readings=pl.len())
        .sort("quarter", "part")
    )
    tables["spring_midday_by_year"] = (
        observed.filter(
            pl.col("valid_time").dt.month().is_between(4, 6),
            pl.col("valid_time").dt.hour().is_between(9, 15),
        )
        .group_by(year=pl.col("valid_time").dt.year())
        .agg(mean_mw=pl.col("power").mean(), readings=pl.len())
        .sort("year")
    )
    flags = pl.read_parquet(FLAGS).filter(pl.col("time_series_id") == c.SERIES_28)
    tables["flags_by_month"] = (
        flags.group_by(month=pl.col("valid_time").dt.strftime("%Y-%m"))
        .agg(half_hours=pl.len(), power_mw=pl.col("power").mean())
        .sort("month")
    )
    month_bias = tables["by_month"].select("month", "mean_error_mw", "share_below_median")
    epochs = kept_epochs().join(month_bias, on="month")
    knots = newest_knots().join(month_bias, on="month")
    tables["kept_epochs"] = epochs
    tables["knots"] = knots
    short = (epochs["kept_epoch"] <= 2).to_numpy()
    out["bias_by_short_fine_tune"] = {
        "kept_epoch_1_or_2_mean_error_mw": float(
            np.mean(epochs["mean_error_mw"].to_numpy()[short])
        ),
        "kept_later_epoch_mean_error_mw": float(
            np.mean(epochs["mean_error_mw"].to_numpy()[~short])
        ),
        "fits_epoch_1_or_2": int(short.sum()),
    }
    step = knots["newest_knot"].to_numpy() - knots["previous_knot"].to_numpy()
    out["knot_step_vs_bias_correlation"] = float(
        np.corrcoef(step, knots["mean_error_mw"].to_numpy())[0, 1]
    )
    out["flagged_half_hours"] = flags.height
    monthly = tables["by_month"]["mean_error_mw"].to_numpy()
    out["monthly_error_lag1_correlation"] = float(np.corrcoef(monthly[:-1], monthly[1:])[0, 1])
    out["series_28_std_mw_last_two_years"] = float(
        np.std(
            observed.filter(pl.col("valid_time") >= pl.datetime(2024, 11, 1, time_zone="UTC"))[
                "power"
            ].to_numpy()
        )
    )
    out["knot_step_mw_median_abs"] = (
        float(np.median(np.abs(step))) * out["series_28_std_mw_last_two_years"]
    )
    weekly = (
        pl.concat(
            pl.read_parquet(c.LOSSES / f"{m}.parquet").filter(
                pl.col("model") == "network", pl.col("seed").is_in(c.SEEDS), pl.col("lead_days") < 1
            )
            for m in c.MONTHS
        )
        .with_columns(
            mw=pl.col("err")
            * pl.col("time_series_id").replace_strict(c.CAPACITY_MW, return_dtype=pl.Float64),
            week=pl.col("valid_time").dt.truncate("1w"),
        )
        .group_by("week", "time_series_id")
        .agg(pl.col("mw").mean())
        .pivot(on="time_series_id", index="week", values="mw")
        .drop_nulls()
        .sort("week")
    )
    e28, e27 = weekly["28"].to_numpy(), weekly["27"].to_numpy()
    out["weekly_day0_error_correlation_27_28"] = float(np.corrcoef(e28, e27)[0, 1])
    out["weekly_day0_error_lag1_correlation_28"] = float(np.corrcoef(e28[:-1], e28[1:])[0, 1])
    out["weeks"] = len(e28)
    for name, table in tables.items():
        print(name)
        print(table)
        out[name] = table.to_dicts()
    print(
        json.dumps(
            {
                k: out[k]
                for k in out
                if not isinstance(out[k], list) or k in ("overall_by_seed", "baselines")
            },
            indent=1,
            default=str,
        )
    )
    (c.OUT / "diagnosis.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
