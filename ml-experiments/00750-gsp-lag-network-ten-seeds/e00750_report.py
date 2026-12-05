"""Experiment 750: print every number the write-up quotes, and write the headline numbers (CPU).

Reads `$ROOT/scores/` (written by `e00750_score.py`), `$ROOT/checks/reproduction_gate.json`, and
the loss histories under `$ROOT/arm_R/work/gsp/loss_history/`, where `$ROOT` is `E750_ROOT` or the
data folder. Writes `$ROOT/scores/headline.json`, which `e00750_figures.py` reads. Every number
appears twice: for the selection months (valid times before 2026-07-01, the only rows that decide
the verdict) and for all 12 months (descriptive). The units are points of effective capacity
(percent of capacity) for CRPS, errors, and pinball loss, MW for the errors with a unit in
their name, and percent for coverage and the tail shares.

The decision rule (front matter of the experiment's `result.md`):

- Contrast `C1` (series 28) and `C2` (series 27) is the CRPS of the average of all 10 seeds minus
  the mean CRPS, over all 45 pairs of seeds, of the pair's average.
- The data variance is that of a month-block bootstrap of the per-row contrast, resampling the
  blocks of origin months (20,000 resamples). The seed variance is that of a delete-one-seed
  jackknife: for each left-out seed, the 9-seed average's CRPS minus the mean CRPS of the 36 pairs
  without that seed, rescaled to a 10-seed contrast by (1/10 - 1/2) / (1/9 - 1/2).
- The interval is the point plus or minus z at 97.5% two-sided (a Bonferroni correction over 2
  contrasts), times the square root of the two variances' sum. It is supported if the interval's
  upper bound is at or below -0.03, refuted if its lower bound is above -0.03, and inconclusive
  otherwise.

Usage: python e00750_report.py [--resamples 20000]
"""

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Final

import e00750_common as mine
import e00750_score as score
import numpy as np
import polars as pl
from studies.bootstrap import bootstrap_month_totals

THRESHOLD: Final[float] = -0.03
"""A contrast must reach this many points of capacity (negative: lower CRPS) to be worth porting."""
Z_FAMILY: Final[float] = NormalDist().inv_cdf(1 - 0.05 / 2 / 2)
"""z at 97.5% two-sided (a Bonferroni correction over 2 contrasts)."""
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261204
CURVE_SIZES: Final[tuple[int, ...]] = (1, 2, 3, 5, 10)
SCOPES: Final[dict[str, str]] = {
    "selection": "SELECTION MONTHS (valid times before 2026-07-01; these decide the verdict)",
    "all": "ALL 12 MONTHS (descriptive; decides nothing)",
}
SELECTION_MONTHS: Final[tuple[str, ...]] = (
    "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
)  # fmt: skip
"""The 8 origin-month blocks of the selection scope."""
NO_VERDICT: Final[str] = "descriptive, no verdict"
SERIES_LABEL: Final[dict[int, str]] = {
    28: "series 28 (Bicker Fen 132kV, D1)",
    27: "series 27 (Walpole 132kV, D6)",
}
MODELS_ABSOLUTE: Final[tuple[str, ...]] = ("avg_all", "avg01", "climatology", "manual_heuristic")
LEAD_ORDER: Final[list[str]] = [f"days {a} to {b}" for a, b in score.LEAD_BANDS_DAYS]
Combo = tuple[int, ...]


@dataclass
class Sums:
    """Per-origin-month sums of the CRPS of every seed combination, for one series and scope.

    Attributes:
        months: The origin months that hold rows in the scope, sorted.
        counts: The scored rows of each month.
        totals: For each combination of seeds, its average's summed CRPS in each month.
    """

    months: list[str]
    counts: np.ndarray
    totals: dict[Combo, np.ndarray]

    def crps(self, *, combo: Combo) -> float:
        """Return the combination average's CRPS over all rows of the scope."""
        return float(self.totals[combo].sum() / self.counts.sum())


def root() -> Path:
    """Return experiment 750's root."""
    return score.root()


def load_sums(*, combos: pl.DataFrame, series: int, scope: str) -> Sums:
    """Return the month sums of a series in a scope from the combination table.

    Args:
        combos: Every fold's `combos` table.
        series: The series.
        scope: `selection` or `all`.

    Returns:
        The sums, with the months that hold no row in the scope dropped.

    Raises:
        ValueError: If the selection scope does not hold exactly the 8 origin-month blocks
            2025-11 to 2026-06.
    """
    prefix = "sel" if scope == "selection" else "all"
    frame = combos.filter(pl.col("time_series_id") == series, pl.col(f"{prefix}_rows") > 0)
    months = sorted(frame["month"].unique().to_list())
    if scope == "selection" and tuple(months) != SELECTION_MONTHS:
        raise ValueError(f"selection scope holds {months}, expected {list(SELECTION_MONTHS)}")
    counts = (
        frame.group_by("month")
        .agg(pl.col(f"{prefix}_rows").first())
        .sort("month")[f"{prefix}_rows"]
        .to_numpy()
        .astype(np.float64)
    )
    totals: dict[Combo, np.ndarray] = {}
    for label, group in frame.group_by("combo"):
        ordered = group.sort("month")
        combo = tuple(int(s) for s in str(label[0]).split("-"))
        totals[combo] = ordered[f"{prefix}_sum"].to_numpy()
    return Sums(months=months, counts=counts, totals=totals)


def contrast_vector(*, sums: Sums, seeds: Combo) -> np.ndarray:
    """Return, per month, the sum of the average's CRPS minus the mean of its pairs' CRPS."""
    pairs = [sums.totals[pair] for pair in itertools.combinations(seeds, 2)]
    return sums.totals[seeds] - np.mean(pairs, axis=0)


def rescale(*, n_seeds: int) -> float:
    """Return the factor that turns the contrast of `n_seeds - 1` seeds into that of `n_seeds`."""
    return (1 / n_seeds - 1 / 2) / (1 / (n_seeds - 1) - 1 / 2)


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


def verdict(*, lower: float, upper: float) -> str:
    """Apply the pre-registered verdict map against the threshold."""
    if upper <= THRESHOLD:
        return "supported"
    if lower > THRESHOLD:
        return "refuted"
    return "inconclusive"


def contrast_interval(
    *, sums: Sums, seeds: Combo, n_resamples: int, decides: bool
) -> dict[str, Any]:
    """Return the contrast of the seeds' average against their pairs, with its combined interval.

    Args:
        sums: The month sums.
        seeds: The seeds (10 for the verdict, 9 for the readout without the worst seed).
        n_resamples: Resamples of the month-block bootstrap.
        decides: Whether the scope decides the verdict (the selection scope only).

    Returns:
        The point, the data and seed standard errors, the interval, the label of the contrast, and
        the verdict (`descriptive, no verdict` where the scope does not decide).
    """
    total = sums.counts.sum()
    point = float(contrast_vector(sums=sums, seeds=seeds).sum() / total)
    data = block_bootstrap(
        month_values=contrast_vector(sums=sums, seeds=seeds),
        counts=sums.counts,
        n_resamples=n_resamples,
    )
    n = len(seeds)
    scale = rescale(n_seeds=n)
    thetas = np.array(
        [
            scale
            * float(
                contrast_vector(sums=sums, seeds=tuple(s for s in seeds if s != left)).sum() / total
            )
            for left in seeds
        ]
    )
    seed_se = math.sqrt((n - 1) / n * float(((thetas - thetas.mean()) ** 2).sum()))
    half = Z_FAMILY * math.sqrt(data["se"] ** 2 + seed_se**2)
    lower, upper = point - half, point + half
    return {
        "seeds": list(seeds),
        "point": point,
        "se_data": data["se"],
        "se_seed": seed_se,
        "z": Z_FAMILY,
        "half_width": half,
        "lower": lower,
        "upper": upper,
        "label": f"{n}-seed average minus mean of {math.comb(n, 2)} pairs",
        "verdict": verdict(lower=lower, upper=upper) if decides else NO_VERDICT,
        "jackknife_thetas": thetas.tolist(),
        "n_blocks": len(sums.counts),
        "rows": int(total),
    }


def seed_curve(*, sums: Sums, all_seeds: Combo) -> dict[str, Any]:
    """Return the CRPS of the k-seed average (mean over combinations) with month-block intervals."""
    curve = {}
    for k in CURVE_SIZES:
        combos = list(itertools.combinations(all_seeds, k))
        stack = np.stack([sums.totals[c] for c in combos])
        lower, upper = bootstrap_month_totals(month_sums=stack, month_counts=sums.counts)
        per_combo = stack.sum(axis=1) / sums.counts.sum()
        paired = stack.mean(axis=0) - sums.totals[all_seeds]
        gap = block_bootstrap(month_values=paired, counts=sums.counts, n_resamples=RESAMPLES)
        curve[str(k)] = {
            "minus_all_seeds": float(paired.sum() / sums.counts.sum()),
            "minus_all_seeds_lower_95": gap["lower_95"],
            "minus_all_seeds_upper_95": gap["upper_95"],
            "combinations": len(combos),
            "crps": float(per_combo.mean()),
            "lower_95": lower,
            "upper_95": upper,
            "sd_over_combinations": float(per_combo.std(ddof=1)) if len(combos) > 1 else None,
        }
    ks = np.array(CURVE_SIZES, dtype=float)
    values = np.array([curve[str(k)]["crps"] for k in CURVE_SIZES])
    slope, intercept = np.polyfit(1 / ks, values, deg=1)
    return {"by_k": curve, "fit_A": float(intercept), "fit_B": float(slope)}


def split_sd(*, sums: Sums, all_seeds: Combo, k: int) -> dict[str, float]:
    """Return the spread of the CRPS gap between two disjoint groups of `k` seeds.

    The spread is the root mean square of the gaps. Each split is listed once, with the group that
    holds the lowest seed first, so the gaps are not centred on zero; the root mean square is the
    standard deviation over both orientations of every split, whose mean is exactly 0.

    Args:
        sums: The month sums.
        all_seeds: The seeds.
        k: The group size.

    Returns:
        The number of splits and the root mean square of the gap over the splits (the standard
        deviation over both orientations).
    """
    gaps = []
    for first in itertools.combinations(all_seeds, k):
        rest = [s for s in all_seeds if s not in first]
        gaps.extend(
            sums.crps(combo=first) - sums.crps(combo=second)
            for second in itertools.combinations(rest, k)
            if first[0] < second[0]
        )
    return {"splits": len(gaps), "sd": math.sqrt(float(np.mean(np.square(gaps))))}


def margin(*, sums: Sums, all_seeds: Combo) -> dict[str, Any]:
    """Return the seed-noise margin for later experiments, and its fitted-exponent sensitivity."""
    sds = {k: split_sd(sums=sums, all_seeds=all_seeds, k=k) for k in (1, 2, 5)}
    sd5 = sds[5]["sd"]
    slope, _ = np.polyfit(np.log([1, 2, 5]), np.log([sds[k]["sd"] for k in (1, 2, 5)]), deg=1)
    exponent = -float(slope)
    return {
        "split_sd": sds,
        "margin": Z_FAMILY * sd5 * math.sqrt(5 / 10),
        "fitted_exponent": exponent,
        "margin_fitted_exponent": Z_FAMILY * sd5 * (5 / 10) ** exponent,
        "z": Z_FAMILY,
    }


def series_block(
    *, sums: Sums, all_seeds: Combo, n_resamples: int, decides: bool
) -> dict[str, Any]:
    """Return every CRPS-sum-based number of one series in one scope.

    The contrasts carry a verdict only where `decides` is true.
    """
    singles = {s: sums.crps(combo=(s,)) for s in all_seeds}
    pairs = [sums.crps(combo=c) for c in itertools.combinations(all_seeds, 2)]
    worst = max(singles, key=lambda s: singles[s])
    contrast = contrast_interval(
        sums=sums, seeds=all_seeds, n_resamples=n_resamples, decides=decides
    )
    without = contrast_interval(
        sums=sums,
        seeds=tuple(s for s in all_seeds if s != worst),
        n_resamples=n_resamples,
        decides=decides,
    )
    return {
        "rows_per_block": dict(zip(sums.months, sums.counts.astype(int).tolist(), strict=True)),
        "contrast": contrast,
        "cross_check": {
            "mean_single": float(np.mean(list(singles.values()))),
            "mean_pair": float(np.mean(pairs)),
            "gain_0.8x_single_minus_pair": 0.8
            * float(np.mean(list(singles.values())) - np.mean(pairs)),
        },
        "curve": seed_curve(sums=sums, all_seeds=all_seeds),
        "single_seed_crps": singles,
        "single_seed_sd": float(np.std(list(singles.values()), ddof=1)),
        "worst_seed": worst,
        "without_worst_seed": without,
        "margin": margin(sums=sums, all_seeds=all_seeds),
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


def aggregate(*, scope: str, by: list[str], capacity: dict[int, float]) -> pl.DataFrame:
    """Return every metric's mean per model and series, for a slice of the per-row tables.

    Args:
        scope: `selection` or `all`.
        by: The slicing columns beyond the model and series (`lead_band`, `month`, or none).
        capacity: Each series' capacity in MW.

    Returns:
        Means in points of capacity (percent for coverage and tails) and MW, with the row count.
    """
    lazy = pl.scan_parquet(root() / "scores" / "losses" / "*.parquet").with_columns(
        lead_band=lead_band()
    )
    if scope == "selection":
        lazy = lazy.filter(pl.col("selection"))
    frame = (
        lazy.group_by("model", "time_series_id", *by)
        .agg(
            *[pl.col(c).cast(pl.Float64).mean() for c in score.SCORE_COLUMNS],
            rows=pl.len(),
        )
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


def print_series_block(*, series: int, block: dict[str, Any]) -> None:
    """Print one series' contrast, cross-check, curve, spread, readout, and margin."""
    c = block["contrast"]
    print(f"\n-- {SERIES_LABEL[series]} --")
    print(f"rows per origin-month block: {block['rows_per_block']}")
    print(
        f"contrast ({c['label']}): point {c['point']:+.4f}; "
        f"data SE {c['se_data']:.4f} ({c['n_blocks']} blocks); seed SE {c['se_seed']:.4f}; "
        f"z {c['z']:.4f}; half-width {c['half_width']:.4f}; "
        f"interval [{c['lower']:+.4f}, {c['upper']:+.4f}]; "
        f"verdict {c['verdict']}" + (f" against {THRESHOLD}" if c["verdict"] != NO_VERDICT else "")
    )
    x = block["cross_check"]
    print(
        f"cross-check: mean single-seed CRPS {x['mean_single']:.4f}, mean pair CRPS "
        f"{x['mean_pair']:.4f}; 0.8 x (single - pair) = {x['gain_0.8x_single_minus_pair']:.4f} "
        f"(the gain in magnitude; the contrast is predicted at "
        f"{-x['gain_0.8x_single_minus_pair']:+.4f})"
    )
    curve = block["curve"]
    print(
        f"seed-count curve (CRPS, month-block 95% interval; fit A {curve['fit_A']:.4f} "
        f"+ B/k, B {curve['fit_B']:.4f}):"
    )
    for k, row in curve["by_k"].items():
        spread = (
            f", SD over combinations {row['sd_over_combinations']:.4f}"
            if row["sd_over_combinations"]
            else ""
        )
        print(
            f"  k={k:>2s} ({row['combinations']:3d} combinations): {row['crps']:.4f} "
            f"[{row['lower_95']:.4f}, {row['upper_95']:.4f}]; minus the all-seed average "
            f"{row['minus_all_seeds']:+.4f} [{row['minus_all_seeds_lower_95']:+.4f}, "
            f"{row['minus_all_seeds_upper_95']:+.4f}] (paired, month-block){spread}"
        )
    print(f"single-seed CRPS SD {block['single_seed_sd']:.4f}; worst seed {block['worst_seed']}")
    w = block["without_worst_seed"]
    print(
        f"readout without the worst seed ({w['seeds']}; {w['label']}): point {w['point']:+.4f}; "
        f"data SE {w['se_data']:.4f}; seed SE {w['se_seed']:.4f}; "
        f"interval [{w['lower']:+.4f}, {w['upper']:+.4f}]; verdict {w['verdict']}"
    )
    m = block["margin"]
    sds = {k: f"{v['sd']:.4f} ({v['splits']} splits)" for k, v in m["split_sd"].items()}
    print(
        f"seed-noise margin {m['margin']:.4f} = z {m['z']:.4f} x SD of 5-v-5 CRPS gap "
        f"{m['split_sd'][5]['sd']:.4f} x sqrt(5/10); split SD at k=1,2,5: {sds}; fitted exponent "
        f"{m['fitted_exponent']:.3f} gives {m['margin_fitted_exponent']:.4f}"
    )


def gate_section() -> dict[str, Any]:
    """Print and return the reproduction gate's record."""
    heading("Reproduction gate (refitted seeds 0 and 1 against experiment 740's stored forecasts)")
    path = root() / "checks" / "reproduction_gate.json"
    if not path.exists():
        print(f"missing: {path}")
        return {}
    body = json.loads(path.read_text())
    print(
        f"worst absolute difference {body['worst']} of capacity; passed {body['passed']}; "
        f"loose {body['loose']}; rows match {body['rows_match']}; tolerance {body['tolerance']}, "
        f"loose above {body['loose_above']}; versions {body['versions']}"
    )
    return {k: body[k] for k in ("worst", "passed", "loose", "rows_match", "versions")}


def validation_losses(*, seeds: tuple[int, ...]) -> dict[str, Any]:
    """Print and return the best validation loss of every fine-tune fit (months by seeds)."""
    heading("Best validation loss of every seed and fold (fine-tune stage)")
    folder = root() / "arm_R" / "work" / "gsp" / "loss_history" / "finetune"
    table: dict[str, dict[int, float]] = {}
    for month in mine.MONTHS:
        row = {}
        for seed in seeds:
            path = folder / f"{month}_s{seed}.json"
            row[seed] = (
                float(json.loads(path.read_text())["best_val"]) if path.exists() else float("nan")
            )
        table[month] = row
    frame = pl.DataFrame(
        {"month": list(table), **{f"s{s}": [table[m][s] for m in table] for s in seeds}}
    )
    show(frame=frame)
    return {m: {str(s): v for s, v in row.items()} for m, row in table.items()}


def edge_section(*, scope: str) -> dict[str, Any]:
    """Print and return the window-edge excess of the median at 09:30, 12:30, and 15:30 UTC."""
    lazy = pl.scan_parquet(root() / "scores" / "edge" / "*.parquet")
    if scope == "selection":
        lazy = lazy.filter(pl.col("selection"))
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
        .with_columns(
            group=pl.when(pl.col("model").str.starts_with("seed_"))
            .then(pl.lit("single seeds (mean)"))
            .otherwise(pl.col("model"))
        )
        .group_by("group", "time_series_id")
        .agg(pl.col("excess").mean(), pl.col("edge").mean(), pl.col("neighbours").mean())
        .sort("time_series_id", "group")
    )
    print(
        "window-edge excess of the median, points of capacity (edge change minus its neighbours')"
    )
    show(frame=per_model)
    print("excess by edge (half-hour ending, minutes after 00:00 UTC):")
    show(
        frame=per_edge.filter(~pl.col("model").str.starts_with("seed_")).sort(
            "time_series_id", "model", "edge_end"
        )
    )
    return {"by_model": per_model.to_dicts()}


def run(*, n_resamples: int) -> None:
    """Print every number and write `headline.json`."""
    meta = json.loads((root() / "scores" / "meta.json").read_text())
    seeds = tuple(int(s) for s in meta["seeds"])
    capacity = {int(s): float(c) for s, c in meta["capacity_mw"].items()}
    headline: dict[str, Any] = {"seeds": list(seeds), "threshold": THRESHOLD, "z": Z_FAMILY,
                                "capacity_mw": capacity}  # fmt: skip
    headline["gate"] = gate_section()
    heading("Checks run by the scorer")
    print(
        f"identical rows across seeds (anti-join both ways): "
        f"{meta['identical_rows_across_seeds']}; "
        f"selection rows only from folds up to {meta['selection_rows_only_from_folds_to']}; "
        f"rows whose quantiles were unsorted, per seed: "
        f"{ {m: f['unsorted_rows_per_seed'] for m, f in meta['folds'].items()} }"
    )
    combos = pl.concat(
        [pl.read_parquet(p) for p in sorted((root() / "scores" / "combos").glob("*.parquet"))]
    )
    headline["scope"] = {}
    for scope, label in SCOPES.items():
        heading(label)
        body: dict[str, Any] = {"series": {}}
        for series in mine.SERIES:
            sums = load_sums(combos=combos, series=series, scope=scope)
            block = series_block(
                sums=sums, all_seeds=seeds, n_resamples=n_resamples, decides=scope == "selection"
            )
            print_series_block(series=series, block=block)
            body["series"][str(series)] = block
        heading(f"{label}: per-seed CRPS and normalised MAE of the median")
        overall = aggregate(scope=scope, by=[], capacity=capacity)
        singles = overall.filter(
            pl.col("model").is_in(
                [
                    *[f"seed_{s}" for s in seeds],
                    "avg_all",
                    "avg01",
                    "climatology",
                    "manual_heuristic",
                ]
            )
        )
        show(
            frame=singles.select(
                "time_series_id", "model", "crps13", "nmae", "mae_mw", "me_mw", "rows"
            )
        )
        body["overall"] = singles.to_dicts()
        for name, by in (("lead_band", ["lead_band"]), ("month", ["month"])):
            heading(f"{label}: scores by {name.replace('_', ' ')}")
            table = aggregate(scope=scope, by=by, capacity=capacity).filter(
                pl.col("model").is_in(MODELS_ABSOLUTE)
            )
            show(frame=table)
            body[f"by_{name}"] = table.to_dicts()
        heading(f"{label}: tail table (coverage and tail shares in percent, pinball in points)")
        tails = overall.filter(pl.col("model").is_in(MODELS_ABSOLUTE))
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
        heading(f"{label}: window-edge excess of the median")
        body["edge"] = edge_section(scope=scope)
        headline["scope"][scope] = body
    headline["best_validation_loss"] = validation_losses(seeds=seeds)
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
