"""Experiment 751: print every number the write-up quotes, and write the headline numbers (CPU).

Reads `$ROOT/scores/` (written by `e00751_score.py`), experiment 750's reproduction gate, and the
loss histories and fit logs of the three arms, where `$ROOT` is `E751_ROOT` or the data folder.
Writes `$ROOT/scores/headline.json`, which `e00751_figures.py` reads. Every number appears for the
selection months (valid times before 2026-07-01, 8 origin-month blocks, the only rows that decide
the verdict), for the confirmation folds 2026-07 to 2026-10 (4 blocks, decide nothing), and for all
12 folds (descriptive). Units: points of effective capacity (percent of capacity) for CRPS, errors,
and pinball loss; MW where the name says so; percent for coverage and tail shares.

The decision rule (front matter of the experiment's `result.md`) is applied mechanically:

- Five contrasts of 13-level CRPS at series 28: C1 = O minus R3 at lead days 0 to 5, C2 = O minus
  R3 at days 6 to 13, C3 = O minus R3L at days 0 to 5, C4 = R3L minus R3 at days 0 to 13, and C5 = O
  minus R3 at days 0 to 13. Series 27 carries the same five as secondary readings.
- Each arm's forecast is the sorted quantile average of the seeds. Each interval is the point plus
  or minus t times the square root of the month-block bootstrap variance plus the delete-one-seed
  jackknife variance, with no rescaling. t is the two-sided 99% quantile (Bonferroni over 5
  contrasts) of Student's t on `blocks - 1` degrees of freedom.
- The jackknife leaves each arm's seed out on its own for the contrasts that involve arm O, whose
  seeds pair with arm R3's arbitrarily, so the two arms' jackknife variances add. For C4 the seed
  with the same index leaves both arms, because arms R3L and R3 share step 1 at each seed. The
  other reading of every contrast is printed too.
- The verdict map, the screen rule, and the ship rule are those of `e00751_stats.py`.

Usage: python e00751_report.py [--resamples 20000]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Final

import e00751_common as mine
import e00751_score as score
import e00751_stats as stats
import numpy as np
import polars as pl
from studies.bootstrap import bootstrap_month_totals
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ARMS: Final[tuple[str, ...]] = score.ARMS
ARM_LABEL: Final[dict[str, str]] = {
    "O": "O (ENS only)",
    "R3L": "R3L (3 steps, long ENS)",
    "R3": "R3 (control)",
}
SERIES_LABEL: Final[dict[int, str]] = {
    28: "series 28 (Bicker Fen 132kV, D1; primary)",
    27: "series 27 (Walpole 132kV, D6; secondary, outside the family)",
}
SELECTION_MONTHS: Final[tuple[str, ...]] = (
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
)
"""The 8 origin-month blocks of the selection scope."""
CONFIRMATION_MONTHS: Final[tuple[str, ...]] = ("2026-07", "2026-08", "2026-09", "2026-10")
SCOPES: Final[dict[str, str]] = {
    "selection": "SELECTION MONTHS (valid times before 2026-07-01; these decide the verdict)",
    "confirmation": "CONFIRMATION FOLDS 2026-07 to 2026-10 (decide nothing)",
    "all": "ALL 12 FOLDS (descriptive; decides nothing)",
}
SCOPE_MONTHS: Final[dict[str, tuple[str, ...] | None]] = {
    "selection": SELECTION_MONTHS,
    "confirmation": CONFIRMATION_MONTHS,
    "all": None,
}
BANDS: Final[dict[str, tuple[int, int]]] = {"d0_5": (0, 5), "d6_13": (6, 13), "d0_13": (0, 13)}
BAND_LABEL: Final[dict[str, str]] = {
    "d0_5": "days 0 to 5",
    "d6_13": "days 6 to 13",
    "d0_13": "days 0 to 13",
}
CONTRASTS: Final[dict[str, tuple[str, str, str, str]]] = {
    "C1": ("O", "R3", "d0_5", "independent"),
    "C2": ("O", "R3", "d6_13", "independent"),
    "C3": ("O", "R3L", "d0_5", "independent"),
    "C4": ("R3L", "R3", "d0_13", "paired"),
    "C5": ("O", "R3", "d0_13", "independent"),
}
"""Each contrast's first arm, second arm, lead band, and the jackknife variance that sets its
interval."""
MODELS_ABSOLUTE: Final[tuple[str, ...]] = (*ARMS, "climatology", "manual_heuristic")


def root() -> Path:
    """Return experiment 751's root."""
    return score.root()


def show(*, frame: pl.DataFrame, digits: int = 3) -> None:
    """Print a whole frame, rounded."""
    rounded = frame.with_columns(pl.col(pl.Float32, pl.Float64).round(digits))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, tbl_hide_dataframe_shape=True):
        print(rounded)


def heading(text: str) -> None:
    """Print a section heading."""
    print(f"\n== {text} ==")


# --- block sums ---------------------------------------------------------------------------------


def scope_filter(*, scope: str) -> pl.Expr:
    """Return the filter on the sums table (or any table with `selection` and `month`)."""
    if scope == "selection":
        return pl.col("selection")
    if scope == "confirmation":
        return pl.col("month") >= score.FIRST_CONFIRMATION_FOLD
    return pl.lit(True)


def arm_blocks(
    *,
    sums: pl.DataFrame,
    arm: str,
    series: int,
    scope: str,
    band: str,
    metric: str,
    seeds: list[int],
) -> stats.ArmBlocks:
    """Return one arm's block sums for a series, scope, lead band, and metric.

    Args:
        sums: The `sums` tables of every fold.
        arm: `O`, `R3L`, or `R3`.
        series: The series.
        scope: `selection`, `confirmation`, or `all`.
        band: A key of `BANDS`.
        metric: `crps_sum` or `mae_sum`.
        seeds: The seeds, in the order of the leave-one-out and single-seed rows.

    Returns:
        The blocks, with one block per origin month of the scope.

    Raises:
        ValueError: If the scope does not hold exactly its expected origin-month blocks.
    """
    lo, hi = BANDS[band]
    frame = sums.filter(
        pl.col("arm") == arm,
        pl.col("time_series_id") == series,
        scope_filter(scope=scope),
        pl.col("lead_day").is_between(lo, hi),
    )
    expected = SCOPE_MONTHS[scope]
    months = sorted(frame["month"].unique().to_list())
    if expected is not None and tuple(months) != expected:
        msg = f"{scope} scope holds {months}, expected {list(expected)}"
        raise ValueError(msg)
    grouped = frame.group_by("month", "variant").agg(pl.col(metric).sum(), pl.col("n").sum())
    wide = grouped.pivot(on="variant", index="month", values=metric).sort("month")
    counts = (
        grouped.filter(pl.col("variant") == "avg").sort("month")["n"].to_numpy().astype(np.float64)
    )
    leave_out = (
        np.stack([wide[f"loo_{s}"].to_numpy() for s in seeds])
        if len(seeds) > 1
        else np.zeros((0, len(months)))
    )
    return stats.ArmBlocks(
        months=wide["month"].to_list(),
        counts=counts,
        full=wide["avg"].to_numpy(),
        leave_out=leave_out,
        single=np.stack([wide[f"seed_{s}"].to_numpy() for s in seeds]),
        seeds=list(seeds),
    )


# --- contrasts ----------------------------------------------------------------------------------


def contrast_block(
    *, sums: pl.DataFrame, series: int, scope: str, seeds: list[int], resamples: int
) -> dict[str, Any]:
    """Return the five contrasts of one series in one scope, for the CRPS and the median's error."""
    out: dict[str, Any] = {}
    for name, (first, second, band, kind) in CONTRASTS.items():
        entry: dict[str, Any] = {"arms": [first, second], "band": band, "seed_variance": kind}
        for metric_name, metric in (("crps", "crps_sum"), ("mae", "mae_sum")):
            a = arm_blocks(
                sums=sums,
                arm=first,
                series=series,
                scope=scope,
                band=band,
                metric=metric,
                seeds=seeds,
            )
            b = arm_blocks(
                sums=sums,
                arm=second,
                series=series,
                scope=scope,
                band=band,
                metric=metric,
                seeds=seeds,
            )
            t = stats.family_t(blocks=len(a.counts))
            entry[metric_name] = stats.contrast(
                a=a, b=b, seed_variance=kind, t=t, resamples=resamples
            )
        out[name] = entry
    return out


def print_contrasts(*, series: int, block: dict[str, Any]) -> None:
    """Print one series' five contrasts, with the two jackknife readings."""
    print(f"\n-- contrasts, {SERIES_LABEL[series]} --")
    for name, entry in block.items():
        first, second = entry["arms"]
        c = entry["crps"]
        print(
            f"{name} = {first} minus {second}, {BAND_LABEL[entry['band']]}: "
            f"point {c['point']:+.4f}; "
            f"bootstrap SE {np.sqrt(c['variance_bootstrap']):.4f} ({c['n_blocks']} blocks); "
            f"seed SE {np.sqrt(c['variance_seed']):.4f} ({entry['seed_variance']}); "
            f"t {c['t']:.4f}; half-width {c['half_width']:.4f}; "
            f"interval [{c['lower']:+.4f}, {c['upper']:+.4f}]; rows {c['rows']:,}"
        )
        print(
            f"    other jackknife reading: seed SE paired {np.sqrt(c['variance_seed_paired']):.4f} "
            f"(half-width {c['half_width_if_paired']:.4f}), independent "
            f"{np.sqrt(c['variance_seed_independent']):.4f} "
            f"(half-width {c['half_width_if_independent']:.4f})"
        )
        m = entry["mae"]
        ratio = m["point"] / c["point"] if c["point"] else float("nan")
        print(
            f"    error of the median (MAE, points): point {m['point']:+.4f}; "
            f"interval [{m['lower']:+.4f}, {m['upper']:+.4f}]; sign agrees with the CRPS contrast: "
            f"{bool(np.sign(m['point']) == np.sign(c['point']))}; ratio to the CRPS contrast "
            f"{ratio:.2f}"
        )


def decision_section(
    *, contrasts: dict[int, dict[str, Any]], arm_crps: dict[str, float]
) -> dict[str, Any]:
    """Print and return the verdict map, the screen rule, the prediction, and the ship rule."""
    heading("DECISION (selection months, series 28 for the verdict; series 27 for the ship rule)")
    c28, c27 = contrasts[28], contrasts[27]
    c1, c3 = c28["C1"]["crps"], c28["C3"]["crps"]
    verdict = stats.final_verdict(c1=c1, c3=c3)
    print(
        f"C1 realised half-width {c1['half_width']:.4f}; the screen rule applies above "
        f"{stats.SCREEN_HALF_WIDTH}: {verdict['screen']}"
    )
    print(
        f"verdict map on C1 (lower {c1['lower']:+.4f}, upper {c1['upper']:+.4f}) and C3 (point "
        f"{c3['point']:+.4f}): mechanical verdict {verdict['mechanical']}"
    )
    print(f"VERDICT reported: {verdict['reported']}" + (" (screen)" if verdict["screen"] else ""))
    print(
        f"prediction: C1 point {c1['point']:+.4f} against the predicted +{stats.PREDICTED_C1} "
        f"({verdict['c1_point_against_predicted']:+.4f}); prediction fails (C1's interval wholly "
        f"below +{stats.PREDICTED_C1}): {verdict['prediction_fails']}; C3 point above 0: "
        f"{verdict['c3_point_above_zero']}"
    )
    c4, c2 = c28["C4"]["crps"], c28["C2"]["crps"]
    print(
        f"prediction on C4 (R3L within {stats.C4_BAND} of R3): point {c4['point']:+.4f}, interval "
        f"[{c4['lower']:+.4f}, {c4['upper']:+.4f}]; point within the band: "
        f"{abs(c4['point']) <= stats.C4_BAND}; interval inside the band: "
        f"{c4['lower'] >= -stats.C4_BAND and c4['upper'] <= stats.C4_BAND}"
    )
    print(
        f"description (not a test): C2 point {c2['point']:+.4f} against C1 point "
        f"{c1['point']:+.4f}; C2 smaller than C1: {c2['point'] < c1['point']}"
    )
    ship = stats.ship_rule(
        c5_28=c28["C5"]["crps"],
        c5_27=c27["C5"]["crps"],
        c4_28=c28["C4"]["crps"],
        c4_27=c27["C4"]["crps"],
        crps_sum=arm_crps,
    )
    print(
        f"SHIP RULE: O qualifies (C5 upper {c28['C5']['crps']['upper']:+.4f} below 0 at series 28, "
        f"C5 point {c27['C5']['crps']['point']:+.4f} at or below 0 at series 27): "
        f"{ship['O_qualifies']}"
    )
    print(
        f"           R3L qualifies (C4 upper {c28['C4']['crps']['upper']:+.4f} below 0 at "
        f"series 28,"
        f" C4 point {c27['C4']['crps']['point']:+.4f} at or below 0 at series 27): "
        f"{ship['R3L_qualifies']}"
    )
    print(
        f"           CRPS summed over the two series, all leads: "
        f"{ {a: round(v, 4) for a, v in arm_crps.items()} }; ships: {ship['ships']}"
    )
    return {"verdict": verdict, "ship": ship}


# --- per-model metrics from the per-row tables --------------------------------------------------


def lead_band_expr() -> pl.Expr:
    """Return the lead-band label of a row (`days 0 to 5` or `days 6 to 13`)."""
    return (
        pl.when(pl.col("lead_days") < score.FAR_LEAD_HOURS / 24)
        .then(pl.lit(BAND_LABEL["d0_5"]))
        .otherwise(pl.lit(BAND_LABEL["d6_13"]))
    )


def losses_lazy(*, scope: str) -> pl.LazyFrame:
    """Return the per-row tables of a scope, with the lead-band and valid-time-band labels."""
    lazy = pl.scan_parquet(root() / "scores" / "losses" / "*.parquet")
    if scope == "selection":
        lazy = lazy.filter(pl.col("selection"))
    elif scope == "confirmation":
        lazy = lazy.filter(pl.col("confirmation"))
    return lazy.with_columns(
        lead_band=lead_band_expr(),
        valid_band=pl.when(pl.col("sun")).then(pl.lit("09:00-15:00 UTC")).otherwise(pl.lit("rest")),
    )


def aggregate(*, scope: str, by: list[str], capacity: dict[int, float]) -> pl.DataFrame:
    """Return every metric's mean per model and series, for a slice of the per-row tables.

    Args:
        scope: `selection`, `confirmation`, or `all`.
        by: The slicing columns beyond the model and series.
        capacity: Each series' capacity in MW.

    Returns:
        Means in points of capacity (percent for coverage and tails) and MW, with the row count.
    """
    columns = [*score.SCORE_COLUMNS, "d2", "mm_stored", "mm_trap"]
    frame = (
        losses_lazy(scope=scope)
        .group_by("model", "time_series_id", *by)
        .agg(*[pl.col(c).cast(pl.Float64).mean() for c in columns], rows=pl.len())
        .collect()
    )
    cap = pl.col("time_series_id").replace_strict(capacity, return_dtype=pl.Float64)
    return frame.with_columns(
        nmae=pl.col("abs_err"),
        mae_mw=pl.col("abs_err") / 100 * cap,
        me_mw=pl.col("err") / 100 * cap,
        **{c: pl.col(c) * 100 for c in score.SHARE_COLUMNS},
    ).sort("time_series_id", "model", *by)


def lead_day_curve(*, sums: pl.DataFrame, series: int, scope: str) -> list[dict[str, Any]]:
    """Return each arm's CRPS per lead day, and arms O and R3L minus arm R3, with 95% intervals.

    The intervals resample whole origin months (`studies.bootstrap.bootstrap_month_totals`). The
    difference from arm R3 is paired, so its interval is much narrower than the absolute one.
    """
    rows = []
    for day in range(score.LEAD_DAYS):
        per_arm = {}
        for arm in ARMS:
            frame = sums.filter(
                pl.col("arm") == arm,
                pl.col("time_series_id") == series,
                scope_filter(scope=scope),
                pl.col("lead_day") == day,
                pl.col("variant") == "avg",
            )
            per_month = frame.group_by("month").agg(pl.col("crps_sum").sum(), pl.col("n").sum())
            per_month = per_month.sort("month")
            per_arm[arm] = (
                per_month["crps_sum"].to_numpy(),
                per_month["n"].to_numpy().astype(np.float64),
            )
        for arm, (sums_arr, counts) in per_arm.items():
            lower, upper = bootstrap_month_totals(month_sums=sums_arr[None, :], month_counts=counts)
            row = {
                "arm": arm,
                "lead_day": day,
                "crps": float(sums_arr.sum() / counts.sum()),
                "lower_95": lower,
                "upper_95": upper,
                "rows": int(counts.sum()),
            }
            if arm != "R3":
                diff = sums_arr - per_arm["R3"][0]
                d_lower, d_upper = bootstrap_month_totals(
                    month_sums=diff[None, :], month_counts=counts
                )
                row |= {
                    "minus_r3": float(diff.sum() / counts.sum()),
                    "minus_r3_lower_95": d_lower,
                    "minus_r3_upper_95": d_upper,
                }
            rows.append(row)
    return rows


def scope_tables(*, scope: str, capacity: dict[int, float], sums: pl.DataFrame) -> dict[str, Any]:
    """Print every per-model table of one scope and return the rows for `headline.json`."""
    body: dict[str, Any] = {}
    overall = aggregate(scope=scope, by=[], capacity=capacity)
    heading(f"{SCOPES[scope]}: CRPS, normalised MAE of the median, and bias")
    table = overall.filter(pl.col("model").is_in(MODELS_ABSOLUTE))
    show(
        frame=table.select(
            "time_series_id",
            "model",
            "crps13",
            "nmae",
            "mae_mw",
            "me_mw",
            "below_q50",
            "in90",
            "rows",
        )
    )
    body["overall"] = table.to_dicts()
    for name, by in (
        ("lead_band", ["lead_band"]),
        ("valid_band", ["valid_band"]),
        ("month", ["month"]),
    ):
        heading(f"{SCOPES[scope]}: scores by {name.replace('_', ' ')}")
        frame = aggregate(scope=scope, by=by, capacity=capacity).filter(
            pl.col("model").is_in(MODELS_ABSOLUTE)
        )
        show(
            frame=frame.select(
                "time_series_id",
                "model",
                *by,
                "crps13",
                "nmae",
                "mae_mw",
                "me_mw",
                "below_q50",
                "in90",
                "rows",
            )
        )
        body[f"by_{name}"] = frame.to_dicts()
    heading(f"{SCOPES[scope]}: tail table (percent of readings; pinball in points of capacity)")
    show(
        frame=table.select(
            "time_series_id",
            "model",
            "in90",
            "below_q01",
            "below_q05",
            "above_q95",
            "above_q99",
            "pinball_q01",
            "pinball_q05",
            "pinball_q95",
            "pinball_q99",
        )
    )
    cold = (
        losses_lazy(scope=scope)
        .filter(pl.col("cold_night"), pl.col("model").is_in(MODELS_ABSOLUTE))
        .group_by("model", "time_series_id")
        .agg(
            pl.col("crps13").mean(),
            pl.col("abs_err").mean(),
            pl.col("err").mean(),
            pl.col("below_q05").mean() * 100,
            pl.col("below_q01").mean() * 100,
            pl.col("pinball_q05").mean(),
            rows=pl.len(),
        )
        .sort("time_series_id", "model")
        .collect()
    )
    heading(
        f"{SCOPES[scope]}: cold winter nights (December to February, 18:00 to 06:00 London time)"
    )
    show(frame=cold)
    body["cold_nights"] = cold.to_dicts()
    heading(
        f"{SCOPES[scope]}: smoothness of the median (mean absolute second difference over "
        "half-hours, points of capacity)"
    )
    smooth = (
        losses_lazy(scope=scope)
        .group_by("model", "time_series_id", "lead_band")
        .agg(pl.col("d2").cast(pl.Float64).mean(), n=pl.col("d2").count())
        .sort("time_series_id", "model", "lead_band")
        .collect()
    )
    show(frame=smooth, digits=4)
    body["smoothness"] = smooth.to_dicts()
    heading(
        f"{SCOPES[scope]}: median minus mean forecast, points of capacity (stored mean; trapezoid)"
    )
    mm = (
        losses_lazy(scope=scope)
        .filter(pl.col("model").is_in(ARMS))
        .group_by("model", "time_series_id")
        .agg(pl.col("mm_stored").cast(pl.Float64).mean(), pl.col("mm_trap").cast(pl.Float64).mean())
        .sort("time_series_id", "model")
        .collect()
    )
    show(frame=mm)
    body["median_minus_mean"] = mm.to_dicts()
    body["lead_day_curve"] = {
        str(s): lead_day_curve(sums=sums, series=s, scope=scope) for s in score.SERIES
    }
    return body


def edge_section(*, scope: str) -> dict[str, Any]:
    """Print and return the window-edge excess of the median at 09:30, 12:30, and 15:30 UTC."""
    lazy = pl.scan_parquet(root() / "scores" / "edge" / "*.parquet")
    if scope == "selection":
        lazy = lazy.filter(pl.col("selection"))
    elif scope == "confirmation":
        lazy = lazy.filter(pl.col("month") >= score.FIRST_CONFIRMATION_FOLD)
    per_edge = (
        lazy.group_by("model", "time_series_id", "edge_end")
        .agg(
            pl.col("excess").mean(), pl.col("edge").mean(), pl.col("neighbours").mean(), n=pl.len()
        )
        .collect()
    )
    per_model = (
        per_edge.group_by("model", "time_series_id")
        .agg(pl.col("excess").mean(), pl.col("edge").mean(), pl.col("neighbours").mean())
        .sort("time_series_id", "model")
    )
    heading(f"{SCOPES[scope]}: window-edge excess of the median, points of capacity")
    show(frame=per_model, digits=4)
    print("excess by edge (half-hour ending, minutes after 00:00 UTC):")
    show(frame=per_edge.sort("time_series_id", "model", "edge_end"), digits=4)
    return {"by_model": per_model.to_dicts(), "by_edge": per_edge.to_dicts()}


def per_month_contrasts(*, sums: pl.DataFrame, seeds: list[int]) -> dict[str, Any]:
    """Print and return each contrast's point estimate in each origin month (no interval)."""
    out: dict[str, Any] = {}
    heading(
        "Per-month contrasts (CRPS, points; rows of every valid time, all 12 folds; no interval)"
    )
    for series in score.SERIES:
        rows = []
        for name, (first, second, band, _) in CONTRASTS.items():
            a = arm_blocks(
                sums=sums,
                arm=first,
                series=series,
                scope="all",
                band=band,
                metric="crps_sum",
                seeds=seeds,
            )
            b = arm_blocks(
                sums=sums,
                arm=second,
                series=series,
                scope="all",
                band=band,
                metric="crps_sum",
                seeds=seeds,
            )
            diff = (a.full - b.full) / a.counts
            rows += [
                {"contrast": name, "month": m, "difference": float(d)}
                for m, d in zip(a.months, diff, strict=True)
            ]
        frame = pl.DataFrame(rows)
        print(f"\n-- {SERIES_LABEL[series]} --")
        show(frame=frame.pivot(on="contrast", index="month", values="difference").sort("month"))
        out[str(series)] = rows
    return out


def per_seed_section(*, sums: pl.DataFrame, seeds: list[int], scope: str) -> dict[str, Any]:
    """Print and return each seed's CRPS (all leads) and the spread over seeds."""
    heading(f"{SCOPES[scope]}: CRPS of each single seed and of the seed average, all leads")
    out: dict[str, Any] = {}
    for series in score.SERIES:
        rows = []
        for arm in ARMS:
            blocks = arm_blocks(
                sums=sums,
                arm=arm,
                series=series,
                scope=scope,
                band="d0_13",
                metric="crps_sum",
                seeds=seeds,
            )
            singles = blocks.single.sum(axis=1) / blocks.rows
            rows.append(
                {
                    "arm": arm,
                    "average": blocks.mean(),
                    "mean_single": float(singles.mean()),
                    "sd_single": float(singles.std(ddof=1)) if len(singles) > 1 else float("nan"),
                    **{f"seed_{s}": float(v) for s, v in zip(seeds, singles, strict=True)},
                }
            )
        print(f"\n-- {SERIES_LABEL[series]} --")
        show(frame=pl.DataFrame(rows), digits=4)
        out[str(series)] = rows
    return out


# --- climatological-weather readout -------------------------------------------------------------


def clim_section(*, scope: str) -> dict[str, Any]:
    """Print and return the readout with the 14 ENS columns at their climatology, days 6 to 13.

    For each arm and series, the CRPS of the seed average with the real weather columns and with
    the climatological ones, on the rows both hold, and the paired month-block 95% interval of
    climatology minus real. An arm "moves" when that interval excludes zero.
    """
    heading(f"{SCOPES[scope]}: readout with climatological weather, days 6 to 13")
    files = sorted((root() / "scores" / "clim").glob("*.parquet"))
    if not files:
        print("no climatological-weather forecasts scored yet")
        return {}
    frame = pl.concat([pl.read_parquet(p) for p in files])
    if scope == "selection":
        frame = frame.filter(pl.col("selection"))
    elif scope == "confirmation":
        frame = frame.filter(pl.col("confirmation"))
    out: dict[str, Any] = {}
    rows = []
    for series in score.SERIES:
        for arm in ARMS:
            sub = frame.filter(pl.col("arm") == arm, pl.col("time_series_id") == series)
            if sub.is_empty():
                continue
            per_month = (
                sub.group_by("month")
                .agg(
                    pl.col("crps_real").sum(),
                    pl.col("crps_clim").sum(),
                    pl.col("abs_err_real").sum(),
                    pl.col("abs_err_clim").sum(),
                    n=pl.len(),
                )
                .sort("month")
            )
            counts = per_month["n"].to_numpy().astype(np.float64)
            difference = per_month["crps_clim"].to_numpy() - per_month["crps_real"].to_numpy()
            interval = stats.paired_interval(values=difference, counts=counts)
            error_difference = (
                per_month["abs_err_clim"].to_numpy() - per_month["abs_err_real"].to_numpy()
            )
            error_interval = stats.paired_interval(values=error_difference, counts=counts)
            rows.append(
                {
                    "series": series,
                    "arm": arm,
                    "blocks": len(counts),
                    "rows": int(counts.sum()),
                    "crps_real": float(per_month["crps_real"].sum()) / float(counts.sum()),
                    "crps_clim": float(per_month["crps_clim"].sum()) / float(counts.sum()),
                    "clim_minus_real": interval["point"],
                    "lower_95": interval["lower_95"],
                    "upper_95": interval["upper_95"],
                    "moves": stats.moves(lower=interval["lower_95"], upper=interval["upper_95"]),
                    "mae_clim_minus_real": error_interval["point"],
                    "mae_lower_95": error_interval["lower_95"],
                    "mae_upper_95": error_interval["upper_95"],
                }
            )
    show(frame=pl.DataFrame(rows), digits=4)
    out["rows"] = rows
    for series in score.SERIES:
        moving = [r["arm"] for r in rows if r["series"] == series and r["moves"]]
        verdict = (
            f"arms that move: {moving}"
            if moving
            else "no arm moves, so no arm uses the long-lead weather and C2 measures shape and "
            "calibration, not solar physics"
        )
        print(f"{SERIES_LABEL[series]}: {verdict}")
        out[f"moving_{series}"] = moving
    return out


# --- gates, checks, and the fits' own records ----------------------------------------------------


def control_gate() -> dict[str, Any]:
    """Print and return experiment 750's reproduction gate, which the control rests on.

    If the gate failed, this experiment has no control and stops before scoring.
    """
    heading("Experiment 750's reproduction gate (the control; a failure stops this experiment)")
    path = ML_EXPERIMENTS_DATA_DIR / mine.E750_NAME / "checks" / "reproduction_gate.json"
    if not path.exists():
        print(f"missing: {path}")
        return {}
    body = json.loads(path.read_text())
    print(
        f"worst absolute difference {body['worst']} of capacity; passed {body['passed']}; "
        f"loose {body['loose']}; rows match {body['rows_match']}; tolerance {body['tolerance']}"
    )
    if not body["passed"]:
        print("CONTROL GATE FAILED: this experiment has no control and its scores are void")
    return {k: body[k] for k in ("worst", "passed", "loose", "rows_match")}


def scorer_checks(*, meta: dict[str, Any]) -> dict[str, Any]:
    """Print and return the checks the scorer ran, and the climatological-weather row counts."""
    heading("Checks run by the scorer")
    print(
        f"identical rows across seeds and arms (anti-join both ways): "
        f"{meta['identical_rows_across_seeds_and_arms']}; selection rows only from folds up to "
        f"{meta['selection_rows_only_from_folds_to']}; seeds {meta['seeds']}"
    )
    print(f"scorer peak memory {meta.get('peak_rss_mb', float('nan')):,.0f} MB")
    unsorted = {
        arm: sum(sum(f["unsorted_rows_per_seed"][arm]) for f in meta["folds"].values())
        for arm in ARMS
    }
    print(
        f"rows whose single-seed quantiles were unsorted, summed over folds and seeds: {unsorted}"
    )
    print("rows per fold and series (forecast rows; with a cleaned reading; of those, selection):")
    for month, fold in meta["folds"].items():
        parts = [
            f"series {s}: {fold[str(s)]['rows']:,}; {fold[str(s)]['scored_rows']:,}; "
            f"{fold[str(s)]['selection_rows']:,}"
            for s in score.SERIES
            if str(s) in fold
        ]
        print(f"  {month}: " + " | ".join(parts))
    for month, fold in meta["folds"].items():
        parts = []
        for arm, record in fold["clim"].items():
            if "missing" in record:
                parts.append(f"{arm}: files missing")
            else:
                parts.append(
                    f"{arm}: {record['clim_rows']:,} clim rows, {record['real_rows_from_day_6']:,} "
                    f"real rows from day 6, {record['clim_rows_below_day_6']} below day 6"
                )
        print(f"  {month} climatological-weather rows: " + "; ".join(parts))
    return {"unsorted": unsorted}


def history_summary(*, seeds: list[int]) -> dict[str, Any]:
    """Print and return the stored epoch and best validation loss of every arm, stage, and fold."""
    heading("Loss histories: best validation loss and stored epoch per arm, stage, and fold")
    rows = []
    for arm in ARMS:
        for stage in (score.early_stage(arm=arm), "finetune"):
            folder = score.loss_history_dir(arm=arm, stage=stage)
            for month in mine.MONTHS:
                bests, epochs, lengths = [], [], []
                for seed in seeds:
                    path = folder / f"{month}_s{seed}.json"
                    if not path.exists():
                        continue
                    body = json.loads(path.read_text())
                    bests.append(float(body["best_val"]))
                    epochs.append(int(body["best_epoch"]))
                    lengths.append(len(body["epochs"]))
                if bests:
                    rows.append(
                        {
                            "arm": arm,
                            "stage": stage,
                            "month": month,
                            "fits": len(bests),
                            "best_val": float(np.mean(bests)),
                            "stored_epoch": float(np.mean(epochs)),
                            "epochs_run": float(np.mean(lengths)),
                        }
                    )
    if not rows:
        print("no loss histories found")
        return {}
    frame = pl.DataFrame(rows)
    show(
        frame=frame.group_by("arm", "stage", maintain_order=True).agg(
            pl.col("fits").sum(),
            pl.col("best_val").mean(),
            pl.col("stored_epoch").mean(),
            pl.col("epochs_run").mean(),
        )
    )
    print("per fold (mean over the seeds present):")
    show(frame=frame)
    return {"rows": rows}


def fit_logs_summary(*, seeds: list[int]) -> dict[str, Any]:
    """Print and return what the fine-tune logs record: rows, knots, scalers, and the early stop."""
    heading("Fit logs: rows, first valid time, offset knots, and the scalers' equality")
    out: dict[str, Any] = {}
    for arm in ARMS:
        logs = []
        for month in mine.MONTHS:
            for seed in seeds:
                path = score.log_dir(arm=arm) / f"{month}_d0_s{seed}.json"
                if path.exists():
                    logs.append(json.loads(path.read_text()))
        extra = [log["e751"] for log in logs if "e751" in log]
        record = {
            "fits": len(logs),
            "mean_epochs": float(np.mean([log["epochs"] for log in logs])) if logs else None,
            "fits_with_e751_record": len(extra),
            "knots_all_zero": sum(bool(e["knots"]["all_zero"]) for e in extra if "knots" in e),
            "rows_equal_arm_r3_false": sum(e.get("rows_equal_arm_r3") is False for e in extra),
            "long_window_true": sum(bool(e.get("long_window")) for e in extra),
            "first_valid_built": sorted({str(e.get("first_valid_built")) for e in extra})[:6],
            "distinct_scaler_digests": {
                k: len({e["scalers_sha256"][k] for e in extra if "scalers_sha256" in e})
                for k in ("mean", "std", "target_mean", "target_std", "lag_stats", "mask")
            },
        }
        print(f"arm {arm}: {record}")
        out[arm] = record
    print(
        "(a scaler digest differs by fold, since each fold fits its own scalers; the fit's gate "
        "asserts that each fold's scalers equal arm R3's byte for byte)"
    )
    return out


# --- driver -------------------------------------------------------------------------------------


def run(*, n_resamples: int) -> None:
    """Print every number and write `headline.json`."""
    meta = json.loads((root() / "scores" / "meta.json").read_text())
    seeds = [int(s) for s in meta["seeds"]]
    capacity = {int(s): float(c) for s, c in meta["capacity_mw"].items()}
    sums = pl.concat(
        [pl.read_parquet(p) for p in sorted((root() / "scores" / "sums").glob("*.parquet"))]
    )
    headline: dict[str, Any] = {
        "seeds": seeds,
        "capacity_mw": capacity,
        "predicted_c1": stats.PREDICTED_C1,
        "arms": list(ARMS),
        "resamples": n_resamples,
        "months": meta["months"],
    }
    headline["control_gate"] = control_gate()
    headline["scorer_checks"] = scorer_checks(meta=meta)
    headline["scope"] = {}
    for scope, label in SCOPES.items():
        if scope == "selection" and not set(SELECTION_MONTHS) <= set(meta["months"]):
            print(f"\n{label}: skipped, the scored months do not hold all 8 selection blocks")
            continue
        if scope == "confirmation" and not set(CONFIRMATION_MONTHS) <= set(meta["months"]):
            print(f"\n{label}: skipped, the scored months do not hold the 4 confirmation folds")
            continue
        heading(label)
        body = scope_tables(scope=scope, capacity=capacity, sums=sums)
        body["per_seed"] = per_seed_section(sums=sums, seeds=seeds, scope=scope)
        contrasts: dict[int, dict[str, Any]] = {}
        for series in score.SERIES:
            contrasts[series] = contrast_block(
                sums=sums, series=series, scope=scope, seeds=seeds, resamples=n_resamples
            )
            print_contrasts(series=series, block=contrasts[series])
        body["contrasts"] = {str(s): c for s, c in contrasts.items()}
        if scope == "selection":
            arm_crps = {
                arm: sum(
                    arm_blocks(
                        sums=sums,
                        arm=arm,
                        series=s,
                        scope=scope,
                        band="d0_13",
                        metric="crps_sum",
                        seeds=seeds,
                    ).mean()
                    for s in score.SERIES
                )
                for arm in ARMS
            }
            body["decision"] = decision_section(contrasts=contrasts, arm_crps=arm_crps)
        else:
            print(f"\n{label}: contrasts are descriptive, no verdict and no ship rule")
        body["edge"] = edge_section(scope=scope)
        body["climatology_readout"] = clim_section(scope=scope)
        headline["scope"][scope] = body
    if "all" in headline["scope"]:
        headline["per_month_contrasts"] = per_month_contrasts(sums=sums, seeds=seeds)
    headline["loss_history"] = history_summary(seeds=seeds)
    headline["fit_logs"] = fit_logs_summary(seeds=seeds)
    target = root() / "scores" / "headline.json"
    target.write_text(json.dumps(headline, indent=1, default=float))
    print(f"\nwrote {target}")


def main() -> None:
    """Parse the arguments and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=stats.RESAMPLES)
    args = parser.parse_args()
    run(n_resamples=args.resamples)


if __name__ == "__main__":
    main()
