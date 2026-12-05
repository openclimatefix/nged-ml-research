# ruff: noqa: E501, PLR0912, PLR0915
"""Experiment 755: print every number the write-up quotes, and write the headline numbers (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`).
Reads `<755 root>/scores/` (written by `e00755_score.py`), the gate record
`<755 root>/S1/checks/known_answer_gate.json`, and the loss histories of each arm. Writes
`<755 root>/scores/headline.json`, which `e00755_figures.py` reads. The units are points of
effective capacity (percent of capacity) for CRPS, errors, and pinball loss.

The decision rule (front matter of the experiment's `result.md`):

- The contrasts are `CP` (arm SP, the surrogate probe path), `CV` (arm SV, the convex fit path),
  and `CL` (arm SL, the PV_Live path). Each is the arm's 10-seed quantile average's 13-level CRPS
  minus the control's. The control `C` is experiment 753's stored arm S. Each contrast is at
  series 28, on primary rows (lead above 0 and at most 5 days from the 12:00 UTC origin) with
  valid times before 2026-07-01 (8 origin-month blocks). Only arms whose paths entered
  (`paths_frozen.ok`) have a primary contrast.
- The data variance is that of a month-block bootstrap of the per-row contrast (8 blocks, 20,000
  resamples). The seed variance is the delete-one-seed jackknife variance of the contrast itself,
  leaving seed i out of the arm and the control together, because the arms share the seeds and
  the pre-trained weights of the control. The unpaired figure (the arm's and the control's
  jackknife variances added) is printed beside it.
- The interval is the point plus or minus `z` (from `paths_frozen.ok`; the plan set 2.394 for 3
  contrasts, and the convex path failed its placebo gate, so z was reset to 2.2414 for 2
  contrasts before any S-cap fit) times the square root of the two variances' sum. An interval
  of Student's t with 7 degrees of freedom over the 8 block means, at the same two-sided level,
  is printed beside it.
- Verdict per contrast: supported if the upper bound is below 0 and at least 7 of the 10 seed
  pairs (arm seed i minus control seed i) are below 0; refuted if the lower bound is at or above
  0; inconclusive otherwise. The size prediction (a gain of at least 0.05 points) is met by a path
  if its upper bound is at or below -0.05, and failed if every path's lower bound is above -0.05.
- Experiment verdict: supported if CP or CV is supported and the same path meets the size; small
  gain if CP or CV is supported without it; partly supported if only CL is supported; refuted if
  every entering contrast is refuted, or if no contrast is supported and every lower bound is above
  -0.05; inconclusive otherwise.

The report prints the measured half-width, its data and seed parts, and the smallest effect that a
contrast of that width detects with 80% power (`(z + 0.8416)` standard errors).

Descriptive rows (data variance only): series 27, all leads, the lead bands, the 8 month blocks,
pairwise differences between paths, and the stale-path arm SQ minus the control.

Usage: python e00755_report.py [--resamples 20000]
"""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import e00753_report as r753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00755_scap_common as mine
import numpy as np
import polars as pl
from scipy import stats

CONTROL_AVG = f"{mine.CONTROL}_avg"
VERDICT_SERIES = 28
CONTROL_CRPS_TOLERANCE = 1e-6
PRIMARY_KEEP = r753.SLICES["primary rows, selection months"]


def root() -> Path:
    """Return the folder that holds the arms and the scores."""
    return mine.top_root()


def contrast_jackknife(*, arm: str, series: int) -> dict[str, Any]:
    """Return the delete-one-seed jackknife of the paired contrast of an arm against the control.

    For each seed i, the contrast of the arms' 9-seed averages without seed i (seed i left out of
    both arms) over the primary selection rows, and the variance
    `(n - 1) / n * sum((theta_i - mean(theta))^2)` of the 10-seed contrast.

    Args:
        arm: The S-cap arm.
        series: The series.

    Returns:
        The leave-one-out contrasts and the jackknife variance.
    """
    frame = (
        pl.scan_parquet(root() / "scores" / "jack" / "*.parquet")
        .filter(pl.col("time_series_id") == series, pl.col("model").is_in([arm, mine.CONTROL]))
        .group_by("model", "del_seed")
        .agg(pl.col("primary_selection_sum").sum(), pl.col("primary_selection_rows").sum())
        .collect()
    )
    arm_part = frame.filter(pl.col("model") == arm).sort("del_seed")
    control_part = frame.filter(pl.col("model") == mine.CONTROL).sort("del_seed")
    if (
        arm_part["primary_selection_rows"].to_list()
        != control_part["primary_selection_rows"].to_list()
    ):
        msg = f"{arm} and the control hold different primary rows at series {series}"
        raise ValueError(msg)
    thetas = (
        (arm_part["primary_selection_sum"] - control_part["primary_selection_sum"])
        / arm_part["primary_selection_rows"]
    ).to_numpy()
    n = len(thetas)
    return {
        "thetas": thetas.tolist(),
        "variance": float((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum()),
    }


def verdict(*, lower: float, upper: float, pairs_below: int) -> str:
    """Apply the pre-registered verdict map of one contrast."""
    if upper < 0 and pairs_below >= mine.PAIRS_NEEDED:
        return "supported"
    if lower >= 0:
        return "refuted"
    return "inconclusive"


def size_prediction(*, lower: float, upper: float) -> str:
    """Score the size prediction (a gain of at least 0.05 points) of one contrast."""
    if upper <= mine.SIZE_POINTS:
        return "met"
    if lower > mine.SIZE_POINTS:
        return "failed"
    return "not shown"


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


def primary_contrast(*, arm: str, series: int, z: float, n_resamples: int) -> dict[str, Any]:
    """Return one arm's contrast against the control, with its interval, parts, and verdict.

    Args:
        arm: `SP`, `SV`, or `SL`.
        series: The series (28 decides; 27 is reported with the same rule, as descriptive).
        z: The two-sided family-wise normal quantile.
        n_resamples: Resamples of the month-block bootstrap.

    Returns:
        The point, the standard errors, both intervals, the seed pairs, the verdict, and the
        size-prediction reading.
    """
    blocks = r753.paired_blocks(a=f"{arm}_avg", b=CONTROL_AVG, series=series, keep=PRIMARY_KEEP)
    if not mine.is_smoke() and tuple(blocks["months"]) != mine.SELECTION_MONTHS:
        msg = f"the primary scope holds the blocks {blocks['months']}"
        raise ValueError(msg)
    total = float(blocks["counts"].sum())
    point = float(blocks["totals"].sum() / total)
    data = r753.block_bootstrap(
        month_values=blocks["totals"], counts=blocks["counts"], n_resamples=n_resamples
    )
    paired = contrast_jackknife(arm=arm, series=series)
    unpaired = (
        r753.jackknife(model=arm, series=series)["variance"]
        + r753.jackknife(model=mine.CONTROL, series=series)["variance"]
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
            a=f"{arm}_seed_{seed}",
            b=f"{mine.CONTROL}_seed_{seed}",
            series=series,
            keep=PRIMARY_KEEP,
        )
        pairs.append(float(pair["totals"].sum() / pair["counts"].sum()))
    below = sum(p < 0 for p in pairs)
    lower, upper = point - parts["half_width"], point + parts["half_width"]
    return {
        "arm": arm,
        "contrast": mine.CONTRAST_OF_ARM[arm],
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
        "verdict": verdict(lower=lower, upper=upper, pairs_below=below),
        "size_prediction": size_prediction(lower=lower, upper=upper),
        "size_needs_point_at_or_below": -(abs(mine.SIZE_POINTS) + parts["half_width"]),
        "leave_one_seed_out_contrasts": paired["thetas"],
    }


def experiment_verdict(*, contrasts: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Return the experiment's verdict and the size reading from the series-28 contrasts.

    Args:
        contrasts: The series-28 primary contrasts of the entering arms, keyed by arm.

    Returns:
        `verdict` (supported, small gain, partly supported, refuted, or inconclusive), `size` (met,
        failed, or not shown), and `reason`.
    """
    supported = {a for a, c in contrasts.items() if c["verdict"] == "supported"}
    met = {a for a, c in contrasts.items() if c["size_prediction"] == "met"}
    size = (
        "met"
        if met
        else "failed"
        if contrasts and all(c["size_prediction"] == "failed" for c in contrasts.values())
        else "not shown"
    )
    real = supported & {"SP", "SV"}
    if real & met:
        return {
            "verdict": "supported",
            "size": size,
            "reason": "CP or CV is supported and meets the size",
        }
    if real:
        return {
            "verdict": "small gain",
            "size": size,
            "reason": "CP or CV is supported without the size",
        }
    if supported == {"SL"}:
        return {
            "verdict": "partly supported",
            "size": size,
            "reason": "only CL is supported, and PV_Live looks ahead",
        }
    if contrasts and (
        all(c["verdict"] == "refuted" for c in contrasts.values())
        or (not supported and all(c["lower"] > mine.SIZE_POINTS for c in contrasts.values()))
    ):
        return {
            "verdict": "refuted",
            "size": size,
            "reason": "every entering contrast is refuted, or none is supported and every lower bound is above -0.05",
        }
    return {"verdict": "inconclusive", "size": size, "reason": "no rule of the map applies"}


def paired_secondary(
    *, a: str, b: str, series: int, keep: pl.Expr, n_resamples: int
) -> dict[str, Any]:
    """Return a descriptive contrast of two models' averages with a month-block 95% interval."""
    blocks = r753.paired_blocks(a=f"{a}_avg", b=f"{b}_avg", series=series, keep=keep)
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


def gate_section() -> dict[str, Any]:
    """Print and return arm S1's known-answer gate record."""
    r753.heading(
        "Known-answer gate (arm S1, seed 0, months 2025-12 and 2026-06, against 753's arm S)"
    )
    path = mine.arm_dir(arm="S1") / "checks" / "known_answer_gate.json"
    if not path.exists():
        print(f"missing {path}")
        return {}
    body = json.loads(path.read_text())
    print(
        f"S1: worst absolute difference {body['worst']} of capacity; passed {body['passed']}; "
        f"loose {body['loose']}; rows match {body['rows_match']}; tolerance {body['tolerance']}, "
        f"loose above {body['loose_above']}; versions {body['versions']}"
    )
    return {k: body[k] for k in ("worst", "passed", "loose", "rows_match", "versions")}


def print_primary(*, c: dict[str, Any]) -> None:
    """Print one primary contrast."""
    note = "decides" if c["series"] == 28 else "descriptive"
    print(
        f"{c['contrast']} ({r753.SERIES_LABEL[c['series']]}, {note}, {c['rows']:,} rows, "
        f"{c['n_blocks']} month blocks): point {c['point']:+.4f}; data SE {c['se_data']:.4f}; "
        f"seed SE (paired jackknife) {c['se_seed']:.4f}, unpaired {c['se_seed_unpaired']:.4f}; "
        f"z {c['z']:.4f}; half-width {c['half_width']:.4f} (data part {c['half_width_data']:.4f}, "
        f"seed part {c['half_width_seed']:.4f}); interval [{c['lower']:+.4f}, {c['upper']:+.4f}]; "
        f"t interval (7 df) [{c['t_interval_7df'][0]:+.4f}, {c['t_interval_7df'][1]:+.4f}]"
    )
    print(
        f"  minimum detectable effect at 80% power {c['minimum_detectable_effect']:.4f}; the size "
        f"needs a point at or below {c['size_needs_point_at_or_below']:+.4f}"
    )
    print(
        f"  seed pairs below zero: {c['pairs_below_zero']} of {len(c['seed_pairs'])}; pairs "
        f"{[round(p, 4) for p in c['seed_pairs']]}"
    )
    print(f"  verdict {c['verdict']}; size prediction (0.05 points or more) {c['size_prediction']}")
    print(f"  block means { ({m: round(v, 4) for m, v in c['block_means'].items()}) }")


def validation_losses(*, arm: str) -> dict[str, Any]:
    """Print and return the median best validation loss over seeds, by stage and fold."""
    r753.heading(f"Best validation loss of arm {arm} (median over seeds), by stage and fold")
    work = mine.work_dir(arm=arm) / "loss_history"
    seeds = (0,) if mine.is_smoke() else mine.SEEDS
    months = ("2026-03",) if mine.is_smoke() else mine.MONTHS
    out: dict[str, dict[str, float]] = {}
    for stage in ("step2", "finetune"):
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


def crps_of_model(*, rows: list[dict[str, Any]], model: str, series: int) -> float:
    """Return the `crps13` of `model` at `series` from a list of `headline["overall"]` rows."""
    (match,) = (r for r in rows if r["model"] == model and r["time_series_id"] == series)
    return float(match["crps13"])


def assert_control_matches_753(*, overall: dict[str, list[dict[str, Any]]]) -> None:
    """Refuse a control whose series 28 primary-row CRPS differs from experiment 753's arm S.

    The control is experiment 753's stored arm S, so its 10-seed average must score the same.

    Args:
        overall: This report's `headline["overall"]`.

    Raises:
        ValueError: If the two CRPS values differ by more than `CONTROL_CRPS_TOLERANCE`.
    """
    name = "primary rows, selection months"
    path = mine.E753_DATA / "scores" / "headline.json"
    stored = json.loads(path.read_text())["overall"][name]
    theirs = crps_of_model(rows=stored, model=f"{mine.SOLAR_ARM_753}_avg", series=VERDICT_SERIES)
    ours = crps_of_model(rows=overall[name], model=CONTROL_AVG, series=VERDICT_SERIES)
    if abs(ours - theirs) > CONTROL_CRPS_TOLERANCE:
        msg = f"control CRPS {ours} differs from experiment 753's arm S {theirs} at series 28"
        raise ValueError(msg)


def run(*, n_resamples: int) -> None:
    """Print every number and write `headline.json`."""
    mine.bind_753_root()
    if mine.is_smoke():
        print("SMOKE RUN: validation rows, fold 2026-03, seed 0; every number is smoke-only.")
        z = mine.DEFAULT_Z
    else:
        _, z = mine.entering_paths_and_z()
    meta = json.loads((root() / "scores" / "meta.json").read_text())
    arms = [m for m in meta["models"] if m != mine.CONTROL]
    contrast_arms = [a for a in arms if a in mine.CONTRAST_OF_ARM]
    capacity = {int(s): float(c) for s, c in meta["capacity_mw"].items()}
    headline: dict[str, Any] = {
        "z": z,
        "arms": arms,
        "capacity_mw": capacity,
        "size_points": mine.SIZE_POINTS,
        "pairs_needed": mine.PAIRS_NEEDED,
    }
    headline["gate"] = gate_section()
    r753.heading("PRIMARY CONTRASTS (these decide; series 28 is the verdict series)")
    headline["primary"] = {}
    for arm in contrast_arms:
        for series in mine.SERIES:
            c = primary_contrast(arm=arm, series=series, z=z, n_resamples=n_resamples)
            print_primary(c=c)
            headline["primary"][f"{arm}_{series}"] = c
    decisive = {a: headline["primary"][f"{a}_28"] for a in contrast_arms}
    headline["experiment"] = experiment_verdict(contrasts=decisive)
    r753.heading("EXPERIMENT VERDICT")
    print(headline["experiment"])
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
    for arm in arms:
        for series in mine.SERIES:
            for name, expr in slices.items():
                body = paired_secondary(
                    a=arm, b=mine.CONTROL, series=series, keep=expr, n_resamples=n_resamples
                )
                headline["secondary"][f"{arm}_minus_C_{series}_{name}"] = body
                if body["rows"]:
                    print(
                        f"{arm} minus C, {r753.SERIES_LABEL[series]}, {name}: point "
                        f"{body['point']:+.4f} [{body['lower_95']:+.4f}, {body['upper_95']:+.4f}] "
                        f"({body['rows']:,} rows)"
                    )
    r753.heading("PAIRWISE DIFFERENCES BETWEEN ARMS (primary rows, selection months)")
    headline["pairwise"] = {}
    for i, first in enumerate(arms):
        for second in arms[i + 1 :]:
            for series in mine.SERIES:
                body = paired_secondary(
                    a=first, b=second, series=series, keep=PRIMARY_KEEP, n_resamples=n_resamples
                )
                headline["pairwise"][f"{first}_minus_{second}_{series}"] = body
                if body["rows"]:
                    print(
                        f"{first} minus {second}, {r753.SERIES_LABEL[series]}: "
                        f"{body['point']:+.4f} [{body['lower_95']:+.4f}, {body['upper_95']:+.4f}]"
                    )
    absolute = [f"{m}_avg" for m in (mine.CONTROL, *arms)] + [*s753.BASELINES]
    headline["overall"] = {}
    for name in ("primary rows, selection months", "all leads, selection months"):
        r753.heading(f"Scores, {name}")
        keep = PRIMARY_KEEP if name.startswith("primary") else r753.SLICES[name]
        table = r753.aggregate(keep=keep, by=[], capacity=capacity)
        r753.show(
            frame=table.filter(pl.col("model").is_in(absolute)).select(
                "time_series_id", "model", "crps13", "nmae", "mae_mw", "me_mw", "rows"
            )
        )
        headline["overall"][name] = table.filter(pl.col("model").is_in(absolute)).to_dicts()
    if not mine.is_smoke():
        assert_control_matches_753(overall=headline["overall"])
    for by, label in (("lead_band", "lead band"), ("month", "month")):
        r753.heading(f"Scores by {label}")
        keep = pl.lit(True) if by == "month" else r753.SLICES["all leads, selection months"]
        table = r753.aggregate(keep=keep, by=[by], capacity=capacity).filter(
            pl.col("model").is_in(absolute)
        )
        r753.show(frame=table)
        headline[f"by_{by}"] = table.to_dicts()
    r753.heading("Tail table, selection months, all leads (coverage and tail shares in percent)")
    tails = r753.aggregate(
        keep=r753.SLICES["all leads, selection months"], by=[], capacity=capacity
    ).filter(pl.col("model").is_in(absolute))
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
    headline["best_validation_loss"] = {arm: validation_losses(arm=arm) for arm in arms}
    target = root() / "scores" / "headline.json"
    target.write_text(json.dumps(headline, indent=1, default=float))
    print(f"\nwrote {target}")


def main() -> None:
    """Parse the arguments and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=mine.RESAMPLES)
    args = parser.parse_args()
    run(n_resamples=args.resamples)


if __name__ == "__main__":
    main()
