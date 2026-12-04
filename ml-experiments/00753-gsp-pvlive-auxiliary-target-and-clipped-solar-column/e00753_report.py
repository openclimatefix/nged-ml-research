# ruff: noqa: E501
"""Experiment 753: print every number the write-up quotes, and write the headline numbers (CPU).

Reads `<top root>/scores/` (written by `e00753_score.py`), the known-answer gates' records
(`X0/checks/known_answer_gate.json` and `S0/...`), and the loss histories under each arm's
`arm_R/work/gsp/loss_history/`, where the top root is `E753_ROOT` or the data folder. Writes
`<top root>/scores/headline.json`, which `e00753_figures.py` reads. The units are points of
effective capacity (percent of capacity) for CRPS, errors, and pinball loss, MW for the errors with
a unit in their name, and percent for coverage and the tail shares.

The decision rule (front matter of the experiment's `result.md`):

- Contrast `CX` is arm X's 10-seed quantile average's CRPS minus the control's, and `CS` is arm S's
  minus the control's. The control is experiment 750's stored arm R, seeds 0 to 9. Both contrasts are
  at series 28, on primary rows (lead above 0 and at most 5 days from the 12:00 UTC origin) with
  valid times before 2026-07-01 (8 origin-month blocks).
- The data variance is that of a month-block bootstrap of the per-row contrast, resampling the 8
  blocks of origin months (20,000 resamples). The seed variance is the delete-one-seed jackknife
  variance of each model's 10-seed-average CRPS, summed over the arm and the control.
- The interval is the point plus or minus z at 97.5% two-sided (a Bonferroni correction over 2
  contrasts, z = 2.2414) times the square root of the two variances' sum. An interval of Student's t
  with 7 degrees of freedom over the 8 block means, at the same 97.5%, is printed beside it.
- Verdict of an arm: supported if the interval's upper bound is below 0 and at least 7 of the 10
  seed pairs (arm seed i minus control seed i) are below 0; refuted if the lower bound is at or
  above 0; inconclusive otherwise. The size prediction (a gain of at least 0.05 points) is met if
  the upper bound is at or below -0.05, failed if the lower bound is above -0.05, and not shown
  otherwise.

Secondary contrasts (series 27, all leads, each lead band, the 09:00 to 15:30 UTC valid-time band,
all 12 months) are descriptive: their intervals hold the data variance only.

In smoke mode (`E753_SMOKE=1`) the report reads the smoke run's scores (fold 2026-03, seeds 0 and
9, validation rows), accepts whatever origin-month blocks they hold, and prints a banner saying that
every number is smoke-only.

Usage: python e00753_report.py [--resamples 20000]
"""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any, Final

import e00753_common as mine
import e00753_score as score
import numpy as np
import polars as pl
from scipy import stats

Z_FAMILY: Final[float] = NormalDist().inv_cdf(1 - 0.05 / 2 / 2)
"""z at 97.5% two-sided (a Bonferroni correction over 2 contrasts)."""
SIZE_POINTS: Final[float] = -0.05
"""The predicted gain: a contrast of at least this many points of capacity below zero."""
PAIRS_NEEDED: Final[int] = 7
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261204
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
ARMS: Final[tuple[str, ...]] = ("X", "S")
SERIES_LABEL: Final[dict[int, str]] = {
    28: "series 28 (Bicker Fen 132kV, D1)",
    27: "series 27 (Walpole 132kV, D6)",
}
MODELS_ABSOLUTE: Final[tuple[str, ...]] = (
    "C_avg",
    "X_avg",
    "S_avg",
    "climatology",
    "manual_heuristic",
)
ROW_KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time", "month"]
DAYLIGHT_BAND_MINUTES: Final[tuple[int, int]] = (9 * 60, 15 * 60 + 30)
"""The valid-time band 09:00 to 15:30 UTC, in minutes after midnight (inclusive)."""


def root() -> Path:
    """Return the folder that holds the arms."""
    return score.root()


def losses() -> pl.LazyFrame:
    """Return the per-row loss tables of every fold."""
    return pl.scan_parquet(root() / "scores" / "losses" / "*.parquet")


def minute_of_day() -> pl.Expr:
    """Return a row's valid time as minutes after midnight UTC."""
    return pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col("valid_time").dt.minute()


SLICES: Final[dict[str, pl.Expr]] = {
    "primary rows, selection months": pl.col("selection") & pl.col("primary"),
    "all leads, selection months": pl.col("selection"),
    "all leads, all 12 months": pl.lit(True),
    "09:00 to 15:30 UTC valid times, primary rows, selection months": (
        pl.col("selection") & pl.col("primary") & minute_of_day().is_between(*DAYLIGHT_BAND_MINUTES)
    ),
}
"""The row sets of the secondary contrasts (the first is the primary contrast's)."""


def paired_blocks(*, a: str, b: str, series: int, keep: pl.Expr) -> dict[str, Any]:
    """Return the per-month sums of `crps13(a) - crps13(b)` and the rows per month.

    Args:
        a: The model that is subtracted from (the arm).
        b: The model that is subtracted (the control).
        series: The series.
        keep: The expression that selects the rows.

    Returns:
        The months, the per-month sums of the per-row difference, and the rows per month.

    Raises:
        ValueError: If the two models do not hold the same rows.
    """
    frame = (
        losses()
        .filter(pl.col("time_series_id") == series, keep, pl.col("model").is_in([a, b]))
        .select(*ROW_KEYS, "model", "crps13")
        .collect()
        .pivot(on="model", index=ROW_KEYS, values="crps13")
    )
    if frame.is_empty():
        return {"months": [], "totals": np.zeros(0), "counts": np.zeros(0)}
    if frame.select(pl.col(a).is_null().sum() + pl.col(b).is_null().sum()).item():
        msg = f"{a} and {b} hold different rows at series {series}"
        raise ValueError(msg)
    blocks = (
        frame.with_columns(difference=pl.col(a) - pl.col(b))
        .group_by("month")
        .agg(total=pl.col("difference").sum(), rows=pl.len())
        .sort("month")
    )
    return {
        "months": blocks["month"].to_list(),
        "totals": blocks["total"].to_numpy(),
        "counts": blocks["rows"].to_numpy().astype(np.float64),
    }


def block_bootstrap(
    *, month_values: np.ndarray, counts: np.ndarray, n_resamples: int
) -> dict[str, float]:
    """Resample whole origin-month blocks and return the standard error of the mean per row.

    Args:
        month_values: The sum over each month's rows of the per-row value.
        counts: The rows of each month.
        n_resamples: How many resamples to draw.

    Returns:
        The standard error and the 2.5th and 97.5th percentiles of the resampled mean.
    """
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    drawn = generator.integers(0, len(counts), size=(n_resamples, len(counts)))
    resampled = month_values[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return {
        "se": float(resampled.std(ddof=1)),
        "lower_95": float(np.percentile(resampled, 2.5)),
        "upper_95": float(np.percentile(resampled, 97.5)),
    }


def jackknife(*, model: str, series: int) -> dict[str, Any]:
    """Return the delete-one-seed jackknife of a model's 10-seed-average CRPS on primary rows.

    Args:
        model: `C`, `X`, or `S`.
        series: The series.

    Returns:
        The 9-seed averages' CRPS per left-out seed, and the jackknife variance
        `(n - 1) / n * sum((theta_i - mean(theta))^2)` of the 10-seed average's CRPS.
    """
    frame = (
        pl.scan_parquet(root() / "scores" / "jack" / "*.parquet")
        .filter(pl.col("model") == model, pl.col("time_series_id") == series)
        .group_by("del_seed")
        .agg(pl.col("primary_selection_sum").sum(), pl.col("primary_selection_rows").sum())
        .sort("del_seed")
        .collect()
    )
    thetas = (frame["primary_selection_sum"] / frame["primary_selection_rows"]).to_numpy()
    n = len(thetas)
    return {
        "thetas": thetas.tolist(),
        "variance": float((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum()),
    }


def verdict(*, lower: float, upper: float, pairs_below: int) -> str:
    """Apply the pre-registered verdict map of an arm."""
    if upper < 0 and pairs_below >= PAIRS_NEEDED:
        return "supported"
    if lower >= 0:
        return "refuted"
    return "inconclusive"


def size_prediction(*, lower: float, upper: float) -> str:
    """Score the size prediction (a gain of at least 0.05 points) against the interval."""
    if upper <= SIZE_POINTS:
        return "met"
    if lower > SIZE_POINTS:
        return "failed"
    return "not shown"


def primary_contrast(*, arm: str, series: int, n_resamples: int) -> dict[str, Any]:
    """Return one arm's contrast against the control, with its interval and verdict.

    Args:
        arm: `X` or `S`.
        series: The series (28 decides; 27 is reported with the same rule, as descriptive).
        n_resamples: Resamples of the month-block bootstrap.

    Returns:
        The point, the standard errors, both intervals, the seed pairs, the verdict, and the
        size-prediction reading.
    """
    keep = SLICES["primary rows, selection months"]
    blocks = paired_blocks(a=f"{arm}_avg", b="C_avg", series=series, keep=keep)
    if not mine.is_smoke() and tuple(blocks["months"]) != SELECTION_MONTHS:
        msg = f"the primary scope holds the blocks {blocks['months']}"
        raise ValueError(msg)
    total = float(blocks["counts"].sum())
    point = float(blocks["totals"].sum() / total)
    data = block_bootstrap(
        month_values=blocks["totals"], counts=blocks["counts"], n_resamples=n_resamples
    )
    arm_jack, control_jack = (
        jackknife(model=arm, series=series),
        jackknife(model="C", series=series),
    )
    seed_variance = arm_jack["variance"] + control_jack["variance"]
    half = Z_FAMILY * math.sqrt(data["se"] ** 2 + seed_variance)
    block_means = blocks["totals"] / blocks["counts"]
    t_se = float(block_means.std(ddof=1) / math.sqrt(len(block_means)))
    t_half = float(stats.t.ppf(1 - 0.05 / 2 / 2, df=len(block_means) - 1)) * math.sqrt(
        t_se**2 + seed_variance
    )
    pairs = []
    for seed in mine.active_seeds():
        pair = paired_blocks(a=f"{arm}_seed_{seed}", b=f"C_seed_{seed}", series=series, keep=keep)
        pairs.append(float(pair["totals"].sum() / pair["counts"].sum()))
    below = sum(p < 0 for p in pairs)
    lower, upper = point - half, point + half
    return {
        "arm": arm,
        "series": series,
        "rows": int(total),
        "n_blocks": len(blocks["months"]),
        "point": point,
        "se_data": data["se"],
        "se_seed": math.sqrt(seed_variance),
        "z": Z_FAMILY,
        "half_width": half,
        "lower": lower,
        "upper": upper,
        "t_interval_7df": [point - t_half, point + t_half],
        "block_means": dict(zip(blocks["months"], block_means.tolist(), strict=True)),
        "seed_pairs": pairs,
        "pairs_below_zero": below,
        "verdict": verdict(lower=lower, upper=upper, pairs_below=below),
        "size_prediction": size_prediction(lower=lower, upper=upper),
        "jackknife_variance": {arm: arm_jack["variance"], "C": control_jack["variance"]},
    }


def secondary_contrast(*, arm: str, series: int, keep: pl.Expr, n_resamples: int) -> dict[str, Any]:
    """Return a descriptive contrast with a month-block 95% interval (data variance only)."""
    blocks = paired_blocks(a=f"{arm}_avg", b="C_avg", series=series, keep=keep)
    if not len(blocks["months"]):
        return {"rows": 0}
    data = block_bootstrap(
        month_values=blocks["totals"], counts=blocks["counts"], n_resamples=n_resamples
    )
    return {
        "rows": int(blocks["counts"].sum()),
        "n_blocks": len(blocks["months"]),
        "point": float(blocks["totals"].sum() / blocks["counts"].sum()),
        "lower_95": data["lower_95"],
        "upper_95": data["upper_95"],
    }


def lead_band() -> pl.Expr:
    """Return the lead-band label of a row, from its `lead_days`."""
    band = pl.lit(None, dtype=pl.String)
    for lo, hi in score.LEAD_BANDS_DAYS:
        band = (
            pl.when((pl.col("lead_days") >= lo) & (pl.col("lead_days") < hi))
            .then(pl.lit(f"days {lo} to {hi}"))
            .otherwise(band)
        )
    return band


def aggregate(*, keep: pl.Expr, by: list[str], capacity: dict[int, float]) -> pl.DataFrame:
    """Return every metric's mean per model and series, for a slice of the per-row tables.

    Args:
        keep: The expression that selects the rows.
        by: The slicing columns beyond the model and series (`lead_band`, `month`, or none).
        capacity: Each series' capacity in MW.

    Returns:
        Means in points of capacity (percent for coverage and tails) and MW, with the row count.
    """
    frame = (
        losses()
        .filter(keep)
        .with_columns(lead_band=lead_band())
        .group_by("model", "time_series_id", *by)
        .agg(*[pl.col(c).cast(pl.Float64).mean() for c in score.SCORE_COLUMNS], rows=pl.len())
        .collect()
    )
    cap = pl.col("time_series_id").replace_strict(capacity, return_dtype=pl.Float64)
    return frame.with_columns(
        nmae=pl.col("abs_err"),
        mae_mw=pl.col("abs_err") / 100 * cap,
        me_mw=pl.col("err") / 100 * cap,
        **{
            c: pl.col(c) * 100 for c in ("in90", "below_q01", "below_q05", "above_q95", "above_q99")
        },
    ).sort("time_series_id", "model", *by)


def show(*, frame: pl.DataFrame) -> None:
    """Print a whole frame, rounded to 3 decimals."""
    rounded = frame.with_columns(pl.col(pl.Float32, pl.Float64).round(3))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, tbl_hide_dataframe_shape=True):
        print(rounded)


def heading(text: str) -> None:
    """Print a section heading."""
    print(f"\n== {text} ==")


def gates_section() -> dict[str, Any]:
    """Print and return the known-answer gates' records."""
    heading("Known-answer gates (seed 0, months 2025-12 and 2026-06, against experiment 750)")
    out: dict[str, Any] = {}
    for arm in ("X0", "S0"):
        path = mine.arm_dir(arm=arm) / "checks" / "known_answer_gate.json"
        if not path.exists():
            print(f"{arm}: missing {path}")
            continue
        body = json.loads(path.read_text())
        print(
            f"{arm}: worst absolute difference {body['worst']} of capacity; passed "
            f"{body['passed']}; loose {body['loose']}; rows match {body['rows_match']}; tolerance "
            f"{body['tolerance']}, loose above {body['loose_above']}; versions {body['versions']}"
        )
        out[arm] = {k: body[k] for k in ("worst", "passed", "loose", "rows_match", "versions")}
    return out


def print_primary(*, c: dict[str, Any]) -> None:
    """Print one primary contrast."""
    label = f"C{c['arm']}"
    note = "decides" if c["series"] == 28 else "descriptive"
    print(
        f"{label} ({SERIES_LABEL[c['series']]}, {note}, {c['rows']:,} rows, {c['n_blocks']} month blocks): "
        f"point {c['point']:+.4f}; data SE {c['se_data']:.4f}; seed SE {c['se_seed']:.4f}; "
        f"z {c['z']:.4f}; half-width {c['half_width']:.4f}; "
        f"interval [{c['lower']:+.4f}, {c['upper']:+.4f}]; "
        f"t interval (7 df) [{c['t_interval_7df'][0]:+.4f}, {c['t_interval_7df'][1]:+.4f}]"
    )
    print(
        f"  seed pairs below zero: {c['pairs_below_zero']} of {len(c['seed_pairs'])}; pairs "
        f"{[round(p, 4) for p in c['seed_pairs']]}"
    )
    print(
        f"  verdict {c['verdict']}; size prediction (gain of 0.05 points or more) "
        f"{c['size_prediction']}"
    )
    print(f"  block means { ({m: round(v, 4) for m, v in c['block_means'].items()}) }")


def validation_losses(*, arm: str) -> dict[str, Any]:
    """Print and return the median best validation loss over seeds, by stage and fold."""
    heading(f"Best validation loss of arm {arm} (median over seeds), by stage and fold")
    work = mine.arm_dir(arm=arm) / "arm_R" / "work" / mine.GROUP / "loss_history"
    out: dict[str, dict[str, float]] = {}
    for stage in ("pretrain", "step2", "finetune"):
        out[stage] = {}
        for month in mine.active_months():
            values = []
            for seed in mine.active_seeds():
                path = work / stage / f"{month}_s{seed}.json"
                if path.exists():
                    values.append(float(json.loads(path.read_text())["best_val"]))
            out[stage][month] = float(np.median(values)) if values else float("nan")
        print(f"{stage}: { ({m: round(v, 4) for m, v in out[stage].items()}) }")
    return out


def edge_section() -> dict[str, Any]:
    """Print and return the window-edge excess of the median at 09:30, 12:30, and 15:30 UTC."""
    lazy = pl.scan_parquet(root() / "scores" / "edge" / "*.parquet").filter(pl.col("selection"))
    per_model = (
        lazy.group_by("model", "time_series_id")
        .agg(pl.col("excess").mean(), pl.col("edge").mean(), pl.col("neighbours").mean())
        .sort("time_series_id", "model")
        .collect()
    )
    heading("Window-edge excess of the median, selection months (points of capacity)")
    show(frame=per_model)
    return {"by_model": per_model.to_dicts()}


def run(*, n_resamples: int) -> None:
    """Print every number and write `headline.json`."""
    if mine.is_smoke():
        print(
            "SMOKE RUN: validation rows, fold 2026-03, seeds 0 and 9; every number is smoke-only."
        )
    meta = json.loads((root() / "scores" / "meta.json").read_text())
    capacity = {int(s): float(c) for s, c in meta["capacity_mw"].items()}
    headline: dict[str, Any] = {
        "z": Z_FAMILY,
        "capacity_mw": capacity,
        "size_points": SIZE_POINTS,
        "pairs_needed": PAIRS_NEEDED,
    }
    headline["gates"] = gates_section()
    heading("Checks run by the scorer")
    print(
        f"identical rows across models and seeds (anti-join both ways): "
        f"{meta['identical_rows_across_models_and_seeds']}; selection rows only from folds up to "
        f"{meta['selection_rows_only_from_folds_to']}; rows whose quantiles were unsorted, per "
        f"model and seed: "
        f"{ {m: f['unsorted_rows_per_seed'] for m, f in meta['folds'].items()} }"
    )
    heading("PRIMARY CONTRASTS (these decide; series 28 is the verdict series)")
    headline["primary"] = {}
    for arm in ARMS:
        for series in mine.SERIES:
            c = primary_contrast(arm=arm, series=series, n_resamples=n_resamples)
            print_primary(c=c)
            headline["primary"][f"{arm}_{series}"] = c
    heading("SECONDARY CONTRASTS (descriptive; month-block 95% interval, data variance only)")
    headline["secondary"] = {}
    slices: dict[str, pl.Expr] = {
        name: expr for name, expr in SLICES.items() if name != "primary rows, selection months"
    }
    for lo, hi in score.LEAD_BANDS_DAYS:
        slices[f"days {lo} to {hi}, selection months"] = (
            pl.col("selection") & (pl.col("lead_days") >= lo) & (pl.col("lead_days") < hi)
        )
    for arm in ARMS:
        for series in mine.SERIES:
            for name, expr in slices.items():
                body = secondary_contrast(
                    arm=arm, series=series, keep=expr, n_resamples=n_resamples
                )
                headline["secondary"][f"{arm}_{series}_{name}"] = body
                if body["rows"]:
                    print(
                        f"C{arm}, {SERIES_LABEL[series]}, {name}: point {body['point']:+.4f} "
                        f"[{body['lower_95']:+.4f}, {body['upper_95']:+.4f}] ({body['rows']:,} rows)"
                    )
    headline["overall"] = {}
    for name, expr in {
        "primary rows, selection months": SLICES["primary rows, selection months"],
        "all leads, selection months": SLICES["all leads, selection months"],
        "all leads, all 12 months": SLICES["all leads, all 12 months"],
    }.items():
        heading(f"Scores, {name}")
        table = aggregate(keep=expr, by=[], capacity=capacity)
        show(
            frame=table.filter(
                pl.col("model").is_in(
                    [
                        *[f"{m}_seed_{s}" for m in ("C", "X", "S") for s in mine.active_seeds()],
                        *MODELS_ABSOLUTE,
                    ]
                )
            ).select("time_series_id", "model", "crps13", "nmae", "mae_mw", "me_mw", "rows")
        )
        headline["overall"][name] = table.filter(pl.col("model").is_in(MODELS_ABSOLUTE)).to_dicts()
    for by, label in (("lead_band", "lead band"), ("month", "month")):
        heading(f"Scores by {label}, selection months (month: all 12 months)")
        keep = pl.lit(True) if by == "month" else SLICES["all leads, selection months"]
        table = aggregate(keep=keep, by=[by], capacity=capacity).filter(
            pl.col("model").is_in(MODELS_ABSOLUTE)
        )
        show(frame=table)
        headline[f"by_{by}"] = table.to_dicts()
    heading("Tail table, selection months, all leads (coverage and tail shares in percent)")
    tails = aggregate(keep=SLICES["all leads, selection months"], by=[], capacity=capacity).filter(
        pl.col("model").is_in(MODELS_ABSOLUTE)
    )
    show(
        frame=tails.select(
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
    headline["edge"] = edge_section()
    headline["best_validation_loss"] = {arm: validation_losses(arm=arm) for arm in ARMS}
    (root() / "scores" / "headline.json").write_text(json.dumps(headline, indent=1, default=float))
    print(f"\nwrote {root() / 'scores' / 'headline.json'}")


def main() -> None:
    """Parse the arguments and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    args = parser.parse_args()
    run(n_resamples=args.resamples)


if __name__ == "__main__":
    main()
