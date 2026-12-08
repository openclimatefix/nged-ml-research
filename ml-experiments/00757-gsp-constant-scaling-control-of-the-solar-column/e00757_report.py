# ruff: noqa: E501, PLR0912, PLR0915
"""Experiment 757: print every number the write-up quotes, and write the headline numbers (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`).
Reads `<757 root>/scores/` (written by `e00757_score.py`), the gate record
`<757 root>/K1/checks/known_answer_gate.json`, the constant table, and the loss histories of arm
K. Writes `<757 root>/scores/headline.json`, which `e00757_figures.py` reads. The units are points
of effective capacity (percent of capacity) for CRPS, errors, and pinball loss.

The decision rule (front matter of the experiment's `result.md`). The two contrasts are CK (arm K
minus arm S1) and CKP (arm K minus arm SP), each the 13-level CRPS of one arm's 10-seed quantile
average minus another's, at series 28, on the primary rows (leads above 0 and up to 120 hours,
valid times before 2026-07-01, 8 origin-month blocks). Each interval is the point plus or minus
`z` = 2.2414 (97.5%, a Bonferroni correction over 2 contrasts) times the square root of the data
variance (a month-block bootstrap, 20,000 resamples) plus the seed variance (the delete-one-seed
jackknife of the contrast itself, leaving seed i out of both arms).

- CK is supported if its upper bound is below 0 and at least 7 of 10 seed pairs are below 0,
  refuted if its lower bound is at or above 0, and inconclusive otherwise.
- The share `s` is CK divided by CP (arm SP minus arm S1 on the same rows).
- The experiment is supported if CK is supported, CKP's lower bound is at or below 0, and `s` is
  at least 0.5; partly supported if CK is supported and either CKP's lower bound is above 0 or `s`
  is below 0.5; refuted if CK is refuted, or CK is inconclusive and CKP's lower bound is above 0;
  inconclusive otherwise. "K beats SP" is printed when CKP's upper bound is below 0 and at least 7
  of 10 seed pairs (K minus SP) are below 0.
- The size prediction is the point estimate of CK at or below -0.05; the formal test is met if
  CK's upper bound is at or below -0.05, failed if CK's lower bound is above -0.05, and not shown
  otherwise. Both are printed, with the interval of CK minus 0.5 times CP.

**The scorer's known-answer check runs first.** Before any contrast with arm K is read, the
report recomputes experiment 755's CP (SP minus S1, series 28) from this experiment's scores and
compares it with experiment 755's stored `headline.json`: the point and the seed standard error to
1e-8, the data standard error and the interval to 1e-6. A mismatch exits with code 80.
`r753.block_bootstrap` builds a fresh generator with a fixed seed on every call, so its result
does not depend on the order of calls.

Usage: python e00757_report.py [--resamples 20000]
"""

import argparse
import json
import math
import sys
from statistics import NormalDist
from typing import Any

import e00753_report as r753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00755_scap_common as s755  # ty: ignore[unresolved-import]
import e00757_common as mine
import numpy as np
import polars as pl
from scipy import stats

PRIMARY_KEEP = r753.SLICES["primary rows, selection months"]
VERDICT_SERIES = 28
ABSOLUTE_MODELS = ("S1_avg", "SP_avg", "K_avg", "climatology", "manual_heuristic")
PAIRS = (("K", "S1"), ("SP", "S1"), ("K", "SP"))
"""The contrasts printed: CK, CP, and CKP."""
POINT_TOLERANCE = mine.GATE_TOLERANCE_POINT
INTERVAL_TOLERANCE = mine.GATE_TOLERANCE_INTERVAL


# --- the jackknife and the blocks ---------------------------------------------------------------


def weighted_jackknife(*, weights: dict[str, float], series: int) -> dict[str, Any]:
    """Return the delete-one-seed jackknife of a weighted sum of models' CRPS over the primary selection rows.

    For each seed i, `theta_i` is the sum over models of `weight * (sum of CRPS over the rows) /
    rows`, with each model's average taken over its 9 seeds other than seed i. A paired contrast
    uses the weights `{a: 1, b: -1}`, so a seed leaves both arms together.

    Args:
        weights: The weight of each model's `primary_selection_sum`.
        series: The series.

    Returns:
        The leave-one-out values and the jackknife variance `(n - 1) / n * sum((theta_i - mean)^2)`.

    Raises:
        ValueError: If a model is missing, or the models hold different primary rows.
    """
    frame = (
        pl.scan_parquet(mine.scores_dir() / "jack" / "*.parquet")
        .filter(pl.col("time_series_id") == series, pl.col("model").is_in(list(weights)))
        .group_by("model", "del_seed")
        .agg(pl.col("primary_selection_sum").sum(), pl.col("primary_selection_rows").sum())
        .collect()
    )
    parts = {m: frame.filter(pl.col("model") == m).sort("del_seed") for m in weights}
    if any(part.is_empty() for part in parts.values()):
        msg = f"the jackknife table lacks one of {list(weights)} at series {series}"
        raise ValueError(msg)
    counts = [part["primary_selection_rows"].to_list() for part in parts.values()]
    if any(c != counts[0] for c in counts):
        msg = f"{list(weights)} hold different primary rows at series {series}"
        raise ValueError(msg)
    total = sum(weights[m] * parts[m]["primary_selection_sum"].to_numpy() for m in weights)
    thetas = np.asarray(total) / np.asarray(counts[0], dtype=np.float64)
    n = len(thetas)
    return {
        "thetas": thetas.tolist(),
        "variance": float((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum()),
    }


def contrast_jackknife(*, a: str, b: str, series: int) -> dict[str, Any]:
    """Return the delete-one-seed jackknife of the paired contrast `a` minus `b` (seed i left out of both)."""
    return weighted_jackknife(weights={a: 1.0, b: -1.0}, series=series)


def weighted_blocks(*, weights: dict[str, float], series: int, keep: pl.Expr) -> dict[str, Any]:
    """Return the per-month sums of a weighted sum of the models' average CRPS, and the rows per month.

    Args:
        weights: The weight of each model's `{model}_avg` CRPS.
        series: The series.
        keep: The expression that selects the rows.

    Returns:
        The months, the per-month sums of the per-row value, and the rows per month.

    Raises:
        ValueError: If the models do not hold the same rows.
    """
    names = [f"{m}_avg" for m in weights]
    frame = (
        r753.losses()
        .filter(pl.col("time_series_id") == series, keep, pl.col("model").is_in(names))
        .select(*r753.ROW_KEYS, "model", "crps13")
        .collect()
        .pivot(on="model", index=r753.ROW_KEYS, values="crps13")
    )
    if frame.select(pl.sum_horizontal(pl.col(n).is_null().sum() for n in names)).item():
        msg = f"{names} hold different rows at series {series}"
        raise ValueError(msg)
    combined = sum((weights[m] * pl.col(f"{m}_avg") for m in weights), start=pl.lit(0.0))
    blocks = (
        frame.with_columns(value=combined)
        .group_by("month")
        .agg(total=pl.col("value").sum(), rows=pl.len())
        .sort("month")
    )
    return {
        "months": blocks["month"].to_list(),
        "totals": blocks["total"].to_numpy(),
        "counts": blocks["rows"].to_numpy().astype(np.float64),
    }


def column_blocks(*, a: str, b: str, series: int, keep: pl.Expr, column: str) -> dict[str, Any]:
    """Return the per-month sums of `column(a) - column(b)` (for example `abs_err`) and the rows per month.

    Args:
        a: The model that is subtracted from.
        b: The model that is subtracted.
        series: The series.
        keep: The expression that selects the rows.
        column: The per-row loss table's column.

    Returns:
        The months, the per-month sums of the difference, and the rows per month.

    Raises:
        ValueError: If the two models do not hold the same rows.
    """
    frame = (
        r753.losses()
        .filter(pl.col("time_series_id") == series, keep, pl.col("model").is_in([a, b]))
        .select(*r753.ROW_KEYS, "model", column)
        .collect()
        .pivot(on="model", index=r753.ROW_KEYS, values=column)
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


# --- the verdict map -----------------------------------------------------------------------------


def contrast_verdict(*, lower: float, upper: float, pairs_below: int) -> str:
    """Apply the pre-registered verdict map of one contrast (CK)."""
    if upper < 0 and pairs_below >= mine.PAIRS_NEEDED:
        return "supported"
    if lower >= 0:
        return "refuted"
    return "inconclusive"


def size_reading(*, lower: float, upper: float) -> str:
    """Score the formal size test: the bound-based rule for a gain of at least 0.05 points."""
    if upper <= mine.SIZE_POINTS:
        return "met"
    if lower > mine.SIZE_POINTS:
        return "failed"
    return "not shown"


def beats_sp(*, upper: float, pairs_below: int) -> bool:
    """Return whether arm K beats arm SP outright: CKP's upper bound below 0 and 7 of 10 seed pairs below 0."""
    return upper < 0 and pairs_below >= mine.PAIRS_NEEDED


def share_of(*, ck_point: float, cp_point: float) -> float:
    """Return the share of arm SP's gain that arm K keeps: CK divided by CP (NaN if CP is 0)."""
    return ck_point / cp_point if cp_point != 0 else float("nan")


def experiment_verdict(*, ck: dict[str, Any], ckp: dict[str, Any], share: float) -> dict[str, Any]:
    """Return the experiment's verdict from CK, CKP, and the share.

    Args:
        ck: The series-28 contrast K minus S1, with `verdict`.
        ckp: The series-28 contrast K minus SP, with `lower`, `upper`, and `pairs_below_zero`.
        share: CK divided by CP.

    Returns:
        `verdict` (supported, partly supported, refuted, or inconclusive), `k_beats_sp`, and `reason`.
    """
    beats = beats_sp(upper=ckp["upper"], pairs_below=ckp["pairs_below_zero"])
    if beats:
        return {
            "verdict": "supported",
            "k_beats_sp": True,
            "reason": "K beats SP outright: CKP's upper bound below 0 and at least 7 of 10 pairs below 0",
        }
    if ck["verdict"] == "supported":
        if ckp["lower"] <= 0 and share >= mine.SHARE_NEEDED:
            return {
                "verdict": "supported",
                "k_beats_sp": beats,
                "reason": "CK is supported, CKP's lower bound is at or below 0, and the share is at least 0.5",
            }
        return {
            "verdict": "partly supported",
            "k_beats_sp": beats,
            "reason": "CK is supported, and CKP's lower bound is above 0 or the share is below 0.5",
        }
    if ck["verdict"] == "refuted" or (ck["verdict"] == "inconclusive" and ckp["lower"] > 0):
        return {
            "verdict": "refuted",
            "k_beats_sp": beats,
            "reason": "CK is refuted, or CK is inconclusive and CKP's lower bound is above 0",
        }
    return {"verdict": "inconclusive", "k_beats_sp": beats, "reason": "no rule of the map applies"}


def interval_parts(*, se_data: float, se_seed: float, z: float) -> dict[str, float]:
    """Return the half-width, its data and seed parts, and the 80%-power minimum detectable effect.

    Args:
        se_data: The standard error from the month-block bootstrap.
        se_seed: The standard error from the seed jackknife.
        z: The two-sided family-wise normal quantile of the interval.

    Returns:
        `half_width` (z times the combined standard error), `half_width_data` and
        `half_width_seed` (z times each standard error), and `minimum_detectable_effect`, the
        effect at which a contrast of this width has 80% power to put its upper bound below 0.
    """
    combined = math.sqrt(se_data**2 + se_seed**2)
    return {
        "half_width": z * combined,
        "half_width_data": z * se_data,
        "half_width_seed": z * se_seed,
        "minimum_detectable_effect": (z + mine.POWER_Z) * combined,
    }


# --- the contrasts -------------------------------------------------------------------------------


def pair_contrast(*, a: str, b: str, series: int, z: float, n_resamples: int) -> dict[str, Any]:
    """Return the contrast `a` minus `b` (their 10-seed averages' CRPS) with its interval, parts, and seed pairs.

    Args:
        a: The model that is subtracted from (`K` or `SP`).
        b: The model that is subtracted (`S1` or `SP`).
        series: The series (28 decides; 27 is descriptive).
        z: The two-sided family-wise normal quantile.
        n_resamples: Resamples of the month-block bootstrap.

    Returns:
        The point, the standard errors, both intervals, the seed pairs, and the verdict.

    Raises:
        ValueError: If the primary scope does not hold the 8 origin-month blocks (outside smoke).
    """
    blocks = r753.paired_blocks(a=f"{a}_avg", b=f"{b}_avg", series=series, keep=PRIMARY_KEEP)
    if not mine.is_smoke() and tuple(blocks["months"]) != mine.SELECTION_MONTHS:
        msg = f"the primary scope holds the blocks {blocks['months']}"
        raise ValueError(msg)
    total = float(blocks["counts"].sum())
    point = float(blocks["totals"].sum() / total)
    data = r753.block_bootstrap(
        month_values=blocks["totals"], counts=blocks["counts"], n_resamples=n_resamples
    )
    paired = contrast_jackknife(a=a, b=b, series=series)
    unpaired = (
        r753.jackknife(model=a, series=series)["variance"]
        + r753.jackknife(model=b, series=series)["variance"]
    )
    se_seed = math.sqrt(paired["variance"])
    parts = interval_parts(se_data=data["se"], se_seed=se_seed, z=z)
    block_means = blocks["totals"] / blocks["counts"]
    t_se = float(block_means.std(ddof=1) / math.sqrt(len(block_means)))
    t_level = NormalDist().cdf(z)
    t_half = float(stats.t.ppf(t_level, df=len(block_means) - 1)) * math.sqrt(
        t_se**2 + paired["variance"]
    )
    pairs = []
    for seed in (0,) if mine.is_smoke() else mine.SEEDS:
        pair = r753.paired_blocks(
            a=f"{a}_seed_{seed}", b=f"{b}_seed_{seed}", series=series, keep=PRIMARY_KEEP
        )
        pairs.append(float(pair["totals"].sum() / pair["counts"].sum()))
    below = sum(p < 0 for p in pairs)
    lower, upper = point - parts["half_width"], point + parts["half_width"]
    return {
        "a": a,
        "b": b,
        "series": series,
        "rows": int(total),
        "n_blocks": len(blocks["months"]),
        "point": point,
        "se_data": data["se"],
        "se_seed": se_seed,
        "se_seed_unpaired": math.sqrt(unpaired),
        "z": z,
        **parts,
        "lower": lower,
        "upper": upper,
        "t_interval_7df": [point - t_half, point + t_half],
        "block_means": dict(zip(blocks["months"], block_means.tolist(), strict=True)),
        "seed_pairs": pairs,
        "pairs_below_zero": below,
        "leave_one_seed_out_contrasts": paired["thetas"],
    }


def ck_minus_half_cp(*, series: int, z: float, n_resamples: int) -> dict[str, Any]:
    """Return the interval of CK minus 0.5 times CP: K minus 0.5 SP minus 0.5 S1, per row.

    The data variance is a month-block bootstrap of the combined per-row difference, and the seed
    variance is the delete-one-seed jackknife of the combination (seed i left out of all three
    arms). The point rule's reading is the point value of CK against 0.5 CP; this interval says
    whether the two differ.

    Args:
        series: The series.
        z: The two-sided normal quantile.
        n_resamples: Resamples of the month-block bootstrap.

    Returns:
        The point, the standard errors, the interval, and whether the interval straddles 0.
    """
    weights = {"K": 1.0, "SP": -0.5, "S1": -0.5}
    blocks = weighted_blocks(weights=weights, series=series, keep=PRIMARY_KEEP)
    point = float(blocks["totals"].sum() / blocks["counts"].sum())
    data = r753.block_bootstrap(
        month_values=blocks["totals"], counts=blocks["counts"], n_resamples=n_resamples
    )
    seed = weighted_jackknife(weights=weights, series=series)
    se_seed = math.sqrt(seed["variance"])
    half = z * math.sqrt(data["se"] ** 2 + se_seed**2)
    return {
        "series": series,
        "point": point,
        "se_data": data["se"],
        "se_seed": se_seed,
        "lower": point - half,
        "upper": point + half,
        "straddles_zero": point - half < 0 < point + half,
    }


def check_scorer_gate(*, ours: dict[str, Any], stored: dict[str, Any]) -> dict[str, float]:
    """Compare the recomputed CP with experiment 755's stored one and raise if it is not reproduced.

    Args:
        ours: This scorer's contrast SP minus S1 at series 28, from `pair_contrast`.
        stored: Experiment 755's `headline["primary"]["SP_28"]`.

    Returns:
        The absolute differences of the five numbers.

    Raises:
        ScorerGateError: If the point or the seed standard error differs by more than 1e-8, or the
            data standard error or an interval bound by more than 1e-6.
    """
    tolerance = {
        "point": POINT_TOLERANCE,
        "se_seed": POINT_TOLERANCE,
        "se_data": INTERVAL_TOLERANCE,
        "lower": INTERVAL_TOLERANCE,
        "upper": INTERVAL_TOLERANCE,
    }
    gaps = {k: abs(float(ours[k]) - float(stored[k])) for k in tolerance}
    broken = {k: g for k, g in gaps.items() if not g <= tolerance[k]}
    if broken:
        msg = f"the scorer does not reproduce experiment 755's CP: {broken}"
        raise mine.ScorerGateError(msg)
    return gaps


def paired_secondary(
    *, a: str, b: str, series: int, keep: pl.Expr, n_resamples: int, column: str = "crps13"
) -> dict[str, Any]:
    """Return a descriptive contrast of two models' averages.

    The interval is a month-block 95% interval (data variance only).
    """
    blocks = (
        r753.paired_blocks(a=f"{a}_avg", b=f"{b}_avg", series=series, keep=keep)
        if column == "crps13"
        else column_blocks(a=f"{a}_avg", b=f"{b}_avg", series=series, keep=keep, column=column)
    )
    if not len(blocks["months"]):
        return {"rows": 0}
    data = r753.block_bootstrap(
        month_values=blocks["totals"], counts=blocks["counts"], n_resamples=n_resamples
    )
    return {
        "rows": int(blocks["counts"].sum()),
        "n_blocks": len(blocks["months"]),
        "point": float(blocks["totals"].sum() / blocks["counts"].sum()),
        "lower_95": data["lower_95"],
        "upper_95": data["upper_95"],
    }


# --- printing ------------------------------------------------------------------------------------


def name_of(*, a: str, b: str) -> str:
    """Return the contrast's name: CK, CP, or CKP."""
    return {("K", "S1"): "CK", ("SP", "S1"): "CP", ("K", "SP"): "CKP"}[(a, b)]


def print_primary(*, c: dict[str, Any]) -> None:
    """Print one primary contrast."""
    note = "decides" if c["series"] == VERDICT_SERIES else "descriptive"
    print(
        f"{name_of(a=c['a'], b=c['b'])} ({c['a']} minus {c['b']}; {r753.SERIES_LABEL[c['series']]}, {note}, "
        f"{c['rows']:,} rows, {c['n_blocks']} month blocks): point {c['point']:+.4f}; data SE "
        f"{c['se_data']:.4f}; seed SE (paired jackknife) {c['se_seed']:.4f}, unpaired "
        f"{c['se_seed_unpaired']:.4f}; z {c['z']:.4f}; half-width {c['half_width']:.4f} (data part "
        f"{c['half_width_data']:.4f}, seed part {c['half_width_seed']:.4f}); interval "
        f"[{c['lower']:+.4f}, {c['upper']:+.4f}]; t interval (7 df) "
        f"[{c['t_interval_7df'][0]:+.4f}, {c['t_interval_7df'][1]:+.4f}]"
    )
    print(f"  minimum detectable effect at 80% power {c['minimum_detectable_effect']:.4f}")
    print(
        f"  seed pairs below zero: {c['pairs_below_zero']} of {len(c['seed_pairs'])}; pairs "
        f"{[round(p, 4) for p in c['seed_pairs']]}"
    )
    print(f"  block means { ({m: round(v, 4) for m, v in c['block_means'].items()}) }")


def gate_section() -> dict[str, Any]:
    """Print and return arm K1's known-answer gate record."""
    r753.heading(
        "Known-answer gate (arm K1, seed 0, months 2025-12 and 2026-06, against 753's arm S)"
    )
    path = s755.arm_dir(arm="K1") / "checks" / "known_answer_gate.json"
    if not path.exists():
        print(f"missing {path}")
        return {}
    body = json.loads(path.read_text())
    print(
        f"K1: worst absolute difference {body['worst']} of capacity; passed {body['passed']}; "
        f"loose {body['loose']}; rows match {body['rows_match']}; tolerance {body['tolerance']}, "
        f"loose above {body['loose_above']}; versions {body['versions']}; "
        f"experiment 755's gate versions {body.get('versions_of_experiment_755_gate')}"
    )
    return {k: body[k] for k in ("worst", "passed", "loose", "rows_match", "versions")}


def constants_section() -> dict[str, Any]:
    """Print and return the minimum, median, and maximum constant per series and stage."""
    r753.heading("Constants (arm K), per series and stage, over the folds")
    path = mine.constants_file()
    if not path.exists():
        print(f"missing {path}")
        return {}
    frame = pl.read_parquet(path)
    table = (
        frame.group_by("series", "stage")
        .agg(
            n=pl.len(),
            c_min=pl.col("c").min(),
            c_median=pl.col("c").median(),
            c_max=pl.col("c").max(),
            c_u2_median=pl.col("c_u2").median(),
            c_mean_r_median=pl.col("c_mean_r").median(),
            soft_mismatch_max=pl.col("soft_mismatch").abs().max(),
        )
        .sort("series", "stage")
    )
    r753.show(frame=table)
    return {"summary": table.to_dicts(), "sha256": s755.sha256_of(path=path)}


def validation_losses(*, arm: str) -> dict[str, Any]:
    """Print and return the median best validation loss over seeds, by stage and fold."""
    r753.heading(f"Best validation loss of arm {arm} (median over seeds), by stage and fold")
    work = s755.work_dir(arm=arm) / "loss_history"
    seeds = (0,) if mine.is_smoke() else mine.SEEDS
    months = (mine.SMOKE_MONTH,) if mine.is_smoke() else mine.MONTHS
    out: dict[str, dict[str, float]] = {}
    for stage in mine.STAGES:
        out[stage] = {}
        for month in months:
            values = []
            for seed in seeds:
                path = work / stage / f"{month}_s{seed}.json"
                if path.exists():
                    values.append(float(json.loads(path.read_text())["best_val"]))
            out[stage][month] = float(np.median(values)) if values else float("nan")
        print(f"{stage}: { ({m: round(v, 4) for m, v in out[stage].items()}) }")
    return out


# --- the run -------------------------------------------------------------------------------------


def run(*, n_resamples: int) -> None:
    """Check the scorer, then print every number and write `headline.json`."""
    mine.bind_root(arm="K")
    meta = json.loads((mine.scores_dir() / "meta.json").read_text())
    capacity = {int(s): float(c) for s, c in meta["capacity_mw"].items()}
    headline: dict[str, Any] = {
        "z": mine.Z,
        "size_points": mine.SIZE_POINTS,
        "pairs_needed": mine.PAIRS_NEEDED,
        "share_needed": mine.SHARE_NEEDED,
        "capacity_mw": capacity,
        "models": meta["models"],
    }
    if mine.is_smoke():
        print("SMOKE RUN: validation rows, fold 2026-03, seed 0; every number is smoke-only.")
    r753.heading("SCORER KNOWN-ANSWER CHECK (experiment 755's CP, before any contrast with arm K)")
    frozen_z = float(mine.frozen_paths_body()["z"])
    cp28 = pair_contrast(a="SP", b="S1", series=28, z=frozen_z, n_resamples=n_resamples)
    if mine.is_smoke():
        print("skipped in a smoke run (the arms are the smoke arm K1)")
        headline["scorer_gate"] = {"skipped": True}
    else:
        stored = json.loads(mine.E755_HEADLINE.read_text())["primary"]["SP_28"]
        gaps = check_scorer_gate(ours=cp28, stored=stored)
        print(
            f"CP reproduced: point {cp28['point']:+.6f} (experiment 755: {stored['point']:+.6f}); "
            f"differences {gaps}"
        )
        headline["scorer_gate"] = {"passed": True, "gaps": gaps}
    r753.heading("PRIMARY CONTRASTS (these decide; series 28 is the verdict series)")
    primary: dict[str, dict[str, Any]] = {"CP_28": cp28}
    primary["CP_27"] = pair_contrast(a="SP", b="S1", series=27, z=frozen_z, n_resamples=n_resamples)
    for series in (28, 27):
        for a, b in (("K", "S1"), ("K", "SP")):
            c = pair_contrast(a=a, b=b, series=series, z=mine.Z, n_resamples=n_resamples)
            c["name"] = name_of(a=a, b=b)
            primary[f"{c['name']}_{series}"] = c
    for key in ("CK_28", "CKP_28", "CK_27", "CKP_27", "CP_28", "CP_27"):
        print_primary(c=primary[key])
    primary["CK_28"]["verdict"] = contrast_verdict(
        lower=primary["CK_28"]["lower"],
        upper=primary["CK_28"]["upper"],
        pairs_below=primary["CK_28"]["pairs_below_zero"],
    )
    primary["CK_28"]["size_test"] = size_reading(
        lower=primary["CK_28"]["lower"], upper=primary["CK_28"]["upper"]
    )
    primary["CK_28"]["size_point_rule"] = bool(primary["CK_28"]["point"] <= mine.SIZE_POINTS)
    headline["primary"] = primary
    share = share_of(ck_point=primary["CK_28"]["point"], cp_point=cp28["point"])
    headline["share"] = share
    ck_half = ck_minus_half_cp(series=28, z=mine.Z, n_resamples=n_resamples)
    headline["ck_minus_half_cp"] = ck_half
    headline["experiment"] = experiment_verdict(
        ck=primary["CK_28"], ckp=primary["CKP_28"], share=share
    )
    r753.heading("EXPERIMENT VERDICT")
    if mine.is_smoke():
        print("smoke run: the verdict map is not applied to smoke numbers")
    print(
        f"CK point {primary['CK_28']['point']:+.4f}, CP {cp28['point']:+.4f}: share s = {share:.3f}; "
        f"CK verdict {primary['CK_28']['verdict']}; experiment {headline['experiment']}"
    )
    print(
        f"size prediction (CK point at or below -0.05): {primary['CK_28']['size_point_rule']}; "
        f"formal bound-based test: {primary['CK_28']['size_test']}"
    )
    print(
        f"CK minus 0.5 CP: point {ck_half['point']:+.4f}, interval [{ck_half['lower']:+.4f}, "
        f"{ck_half['upper']:+.4f}] (data SE {ck_half['se_data']:.4f}, seed SE {ck_half['se_seed']:.4f}); "
        f"straddles 0: {ck_half['straddles_zero']}"
    )
    if headline["experiment"]["k_beats_sp"]:
        print(
            "K BEATS SP: CKP's upper bound is below 0 and at least 7 of 10 seed pairs are below 0; "
            "audit trigger 2 (a result against an earlier finding) fires"
        )
    r753.heading("DESCRIPTIVE CONTRASTS (month-block 95% interval, data variance only)")
    headline["secondary"] = {}
    slices = {
        name: expr for name, expr in r753.SLICES.items() if name != "primary rows, selection months"
    }
    for lo, hi in s753.LEAD_BANDS_DAYS:
        slices[f"days {lo} to {hi}, selection months"] = (
            pl.col("selection") & (pl.col("lead_days") >= lo) & (pl.col("lead_days") < hi)
        )
    slices["primary rows, selection months"] = PRIMARY_KEEP
    for a, b in PAIRS:
        for series in mine.SERIES:
            for name, expr in slices.items():
                for column, label in (("crps13", "CRPS"), ("abs_err", "MAE of the median")):
                    body = paired_secondary(
                        a=a, b=b, series=series, keep=expr, n_resamples=n_resamples, column=column
                    )
                    headline["secondary"][f"{a}_minus_{b}_{series}_{name}_{column}"] = body
                    if body["rows"]:
                        print(
                            f"{a} minus {b}, {label}, {r753.SERIES_LABEL[series]}, {name}: point "
                            f"{body['point']:+.4f} [{body['lower_95']:+.4f}, {body['upper_95']:+.4f}] "
                            f"({body['rows']:,} rows)"
                        )
    headline["overall"] = {}
    for name in ("primary rows, selection months", "all leads, selection months"):
        r753.heading(f"Scores, {name}")
        keep = PRIMARY_KEEP if name.startswith("primary") else r753.SLICES[name]
        table = r753.aggregate(keep=keep, by=[], capacity=capacity)
        r753.show(
            frame=table.filter(pl.col("model").is_in(ABSOLUTE_MODELS)).select(
                "time_series_id", "model", "crps13", "nmae", "mae_mw", "me_mw", "rows"
            )
        )
        headline["overall"][name] = table.filter(pl.col("model").is_in(ABSOLUTE_MODELS)).to_dicts()
    for by, label in (("lead_band", "lead band"), ("month", "month")):
        r753.heading(f"Scores by {label}")
        keep = pl.lit(True) if by == "month" else r753.SLICES["all leads, selection months"]
        table = r753.aggregate(keep=keep, by=[by], capacity=capacity).filter(
            pl.col("model").is_in(ABSOLUTE_MODELS)
        )
        r753.show(frame=table)
        headline[f"by_{by}"] = table.to_dicts()
    r753.heading("Tail table, selection months, all leads (coverage and tail shares in percent)")
    tails = r753.aggregate(
        keep=r753.SLICES["all leads, selection months"], by=[], capacity=capacity
    ).filter(pl.col("model").is_in(ABSOLUTE_MODELS))
    r753.show(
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
    headline["edge"] = r753.edge_section()
    headline["gate"] = gate_section()
    headline["constants"] = constants_section()
    headline["best_validation_loss"] = {"K": validation_losses(arm="K")}
    hours = mine.gpu_hours()
    headline["gpu_hours"] = hours
    r753.heading("GPU-process-hours")
    print(
        f"{hours:.3f} GPU-process-hours in the time log (plan: about 0.6; note at "
        f"{mine.GPU_HOURS_NOTE}, stop at {mine.GPU_HOURS_STOP})"
    )
    target = mine.scores_dir() / "headline.json"
    target.write_text(json.dumps(headline, indent=1, default=float))
    print(f"\nwrote {target}")


def main() -> None:
    """Parse the arguments and print the report; a scorer that fails its check exits with code 80."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=mine.RESAMPLES)
    args = parser.parse_args()
    try:
        run(n_resamples=args.resamples)
    except mine.ScorerGateError as error:
        print(f"SCORER GATE FAILED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(mine.SCORER_GATE_EXIT) from error


if __name__ == "__main__":
    main()
