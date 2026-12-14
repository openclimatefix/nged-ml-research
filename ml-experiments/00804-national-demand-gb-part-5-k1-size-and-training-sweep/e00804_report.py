"""Experiment 804: score the sweep against the stored K1 of experiment 799.

`screen` scores every arm of stage S1 (and S2) on the 4 screen months, applies the advance rule of
`e00804_settings`, and writes `scores/screen.json` (the arms that advanced, the kept arm of each
axis, the combined arm's fields, and the arms to confirm) and `scores/combined_arm.json`.
`confirm` scores the confirmed arms of stage C against K1 on the 37 other months with the
pre-registered interval. Both read the national forecasts of the 09:00 UTC origin from each arm's
stored chains, and K1's from experiment 799's folder, one chain at a time. The metric is the mean
absolute error (MAE) in MW of the median forecast against INDO, on the hours experiment 793 scores.

Usage:

```bash
python e00804_report.py screen [--smoke --smoke-dir DIR]
python e00804_report.py confirm
```
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00799_score import N_RESAMPLES, scored_national_rows, t_interval
from e00799_settings import (
    BENCHMARK_EXPERIMENT_ID,  # noqa: F401 - documents the benchmark source
    NATIONAL_SERIES_ID,
)
from e00804_gate import (
    EXIT_PHASE_REFUSED,
    SMOKE_DIR,
    GateError,
    chain_dir,
    output_root,
    require_markers,
    rows_root,
)
from e00804_settings import (
    ADVANCE_MARGIN_MW,
    ADVANCE_MIN_MONTHS,
    COMBINED_ARM,
    CONFIRM_LEVEL,
    CONFIRM_MONTHS,
    ONE_CHANGE_ARMS,
    REFERENCE_ARM,
    SCREEN_MONTHS,
    SEEDS,
    SLOW_CHAIN_FACTOR,
    SLOW_CHAIN_THRESHOLD_SHARE,
    SweepArm,
    arm_by_name,
    combine,
)
from studies.bootstrap import bootstrap_difference_at_level
from studies.sources import ML_EXPERIMENTS_DATA_DIR

MEDIAN_COLUMN: Final[str] = "q50"
INPUT_SLUG: Final[str] = "00793-national-demand-gb-part-1-data-benchmarks-and-gam"


def scored_hours(*, months: list[str]) -> pl.DataFrame:
    """Return the scored national hours (`time`, `month`, `actual_mw`) of the 09:00 UTC origin."""
    rows = scored_national_rows(
        source=ML_EXPERIMENTS_DATA_DIR / INPUT_SLUG, origin="09utc", months=months
    )
    return rows.select("time", "month", "actual_mw")


def chain_losses(
    *, root: Path, arm: str, month: str, seed: int, hours: pl.DataFrame
) -> pl.DataFrame:
    """Return one chain's absolute error of the median at each scored hour of its month.

    Args:
        root: The output folder holding `chains/`.
        arm: The arm's folder name.
        month: The test month.
        seed: The seed.
        hours: The output of `scored_hours`.

    Returns:
        Columns `time`, `month`, `seed`, and `ae`.

    Raises:
        FileNotFoundError: If the chain has not finished.
        RuntimeError: If the chain lacks a scored hour.
    """
    folder = chain_dir(root=root, arm=arm, month=month, seed=seed)
    if not (folder / "done.json").exists():
        msg = f"chain {folder} has not finished"
        raise FileNotFoundError(msg)
    forecast = (
        pl.scan_parquet(folder / "predictions.parquet")
        .filter((pl.col("row_kind") == "test") & (pl.col("series_id") == NATIONAL_SERIES_ID))
        .select("time", MEDIAN_COLUMN)
        .collect()
    )
    joined = hours.filter(pl.col("month") == month).join(forecast, on="time", how="left")
    if joined[MEDIAN_COLUMN].null_count():
        msg = f"chain {arm} {month} s{seed} lacks scored hours"
        raise RuntimeError(msg)
    return joined.select(
        "time",
        "month",
        seed=pl.lit(seed),
        ae=(pl.col(MEDIAN_COLUMN) - pl.col("actual_mw")).abs(),
    )


def arm_losses(
    *, root: Path, arm: str, months: tuple[str, ...], hours: pl.DataFrame
) -> pl.DataFrame:
    """Return every chain's losses of an arm over the months and the three seeds."""
    return pl.concat(
        [
            chain_losses(root=root, arm=arm, month=month, seed=seed, hours=hours)
            for month in months
            for seed in SEEDS
        ]
    )


def month_means(*, losses: pl.DataFrame) -> dict[str, float]:
    """Return the MAE per month, averaged over the seeds (each seed's rows are one row set)."""
    table = losses.group_by("month").agg(mae=pl.col("ae").mean()).sort("month")
    return dict(table.iter_rows())


def screen_row(
    *, arm: SweepArm, root: Path, hours: pl.DataFrame, reference: dict[str, float]
) -> dict[str, Any]:
    """Score one arm on the screen months against K1's per-month MAE.

    Args:
        arm: The sweep arm.
        root: The 804 output folder.
        hours: The scored hours.
        reference: K1's MAE per screen month.

    Returns:
        The arm's screen MAE, its difference from K1, the months below K1, and whether it advances.
    """
    losses = arm_losses(root=root, arm=arm.name, months=SCREEN_MONTHS, hours=hours)
    per_month = month_means(losses=losses)
    mean = float(losses["ae"].mean())  # ty: ignore[invalid-argument-type]
    ref_mean = sum(reference.values()) / len(reference)
    below = sum(per_month[m] < reference[m] for m in SCREEN_MONTHS)
    difference = mean - ref_mean
    return {
        "arm": arm.name,
        "axis": arm.axis,
        "label": arm.label,
        "screen_mae_mw": mean,
        "k1_screen_mae_mw": ref_mean,
        "difference_mw": difference,
        "months_below_k1": below,
        "per_month_mw": per_month,
        "advances": difference <= -ADVANCE_MARGIN_MW and below >= ADVANCE_MIN_MONTHS,
    }


def choose(*, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the advance rule: keep the best advancing arm per axis, and pick the arms to confirm.

    Args:
        rows: The screen rows of the one-change arms.

    Returns:
        `kept` (arm names), `best_single` (the best advancing arm or None), `combined` (the
        combined arm's fields or None, when 2 or more axes are kept), and `confirm` (the arms of
        stage C, the best single arm first, then `combined` if it was run and also advanced).
    """
    kept: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r["difference_mw"]):
        if row["advances"] and row["axis"] not in kept:
            kept[row["axis"]] = row
    best = min(kept.values(), key=lambda r: r["difference_mw"]) if kept else None
    arms = tuple(next(a for a in ONE_CHANGE_ARMS if a.name == r["arm"]) for r in kept.values())
    combined = asdict(combine(kept=arms)) if len(arms) >= 2 else None
    return {
        "kept": [r["arm"] for r in kept.values()],
        "best_single": best["arm"] if best else None,
        "combined": combined,
        "confirm": [best["arm"]] if best else [],
    }


def screen(*, root: Path) -> None:
    """Score stage S1 (and S2 if its chains exist), and write the screen record.

    Args:
        root: The output folder.
    """
    hours = scored_hours(months=list(SCREEN_MONTHS))
    reference_losses = arm_losses(
        root=rows_root(), arm=REFERENCE_ARM, months=SCREEN_MONTHS, hours=hours
    )
    reference = month_means(losses=reference_losses)
    rows = [screen_row(arm=a, root=root, hours=hours, reference=reference) for a in ONE_CHANGE_ARMS]
    record: dict[str, Any] = choose(rows=rows) | {"rows": rows, "k1_per_month_mw": reference}
    scores = root / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    if record["combined"]:
        (scores / "combined_arm.json").write_text(json.dumps(record["combined"], indent=1))
        combined_chains = chain_dir(root=root, arm=COMBINED_ARM, month=SCREEN_MONTHS[0], seed=0)
        if combined_chains.exists():
            combined = SweepArm(**record["combined"])
            row = screen_row(arm=combined, root=root, hours=hours, reference=reference)
            record["combined_row"] = row
            if row["advances"]:
                record["confirm"] = [*record["confirm"], COMBINED_ARM]
    (scores / "screen.json").write_text(json.dumps(record, indent=1, default=str))
    for row in rows:
        print(
            f"{row['arm']:9s} {row['screen_mae_mw']:7.1f} MW ({row['difference_mw']:+6.1f} vs K1 "
            f"{row['k1_screen_mae_mw']:.1f}); months below K1 {row['months_below_k1']}/4; "
            f"advances {row['advances']}"
        )
    print(f"Kept {record['kept']}; confirm {record['confirm']}; combined {record['combined']}")


def mean_chain_seconds(*, root: Path, arm: str) -> float:
    """Return an arm's mean chain time in seconds from the time log (all stages)."""
    log = root / "logs" / "time_log.jsonl"
    seconds = [
        json.loads(line)["seconds"]
        for line in log.read_text().splitlines()
        if line.strip() and json.loads(line)["arm"] == arm and json.loads(line)["exit_code"] == 0
    ]
    return sum(seconds) / len(seconds)


def paired_frame(*, treatment: pl.DataFrame, reference: pl.DataFrame) -> pl.DataFrame:
    """Return the two arms' losses in the layout of `studies.bootstrap`."""
    frames = [
        frame.select(
            arm=pl.lit(name),
            site=pl.lit("national"),
            time="time",
            seed=pl.col("seed").cast(pl.Int64),
            month="month",
            loss="ae",
        )
        for name, frame in (("treatment", treatment), ("reference", reference))
    ]
    return pl.concat(frames)


def confirm(*, root: Path) -> None:
    """Score each confirmed arm minus K1 on the 37 other months, and write `scores/confirm.json`.

    Args:
        root: The output folder.
    """
    record = json.loads((root / "scores" / "screen.json").read_text())
    combined = SweepArm(**record["combined"]) if record.get("combined") else None
    hours = scored_hours(months=list(CONFIRM_MONTHS))
    reference = arm_losses(root=rows_root(), arm=REFERENCE_ARM, months=CONFIRM_MONTHS, hours=hours)
    k1_seconds = mean_chain_seconds(root=rows_root(), arm=REFERENCE_ARM)
    results = []
    for name in record["confirm"]:
        arm = arm_by_name(name=name, combined=combined)
        treatment = arm_losses(root=root, arm=arm.name, months=CONFIRM_MONTHS, hours=hours)
        paired = paired_frame(treatment=treatment, reference=reference)
        lower, upper = bootstrap_difference_at_level(
            losses=paired,
            treatment="treatment",
            reference="reference",
            metric="loss",
            level=CONFIRM_LEVEL,
            n_resamples=N_RESAMPLES,
        )
        t_lower, t_upper = t_interval(paired=paired, level=CONFIRM_LEVEL)
        t_mae, r_mae = float(treatment["ae"].mean()), float(reference["ae"].mean())  # ty: ignore[invalid-argument-type]
        slow = mean_chain_seconds(root=root, arm=name) > SLOW_CHAIN_FACTOR * k1_seconds
        threshold = -SLOW_CHAIN_THRESHOLD_SHARE * r_mae if slow else 0.0
        verdict = (
            "supported"
            if upper < threshold and t_upper < threshold
            else "inconclusive"
            if lower <= 0 or t_lower <= 0
            else "not supported"
        )
        results.append(
            {
                "arm": name,
                "treatment_mae_mw": t_mae,
                "k1_mae_mw": r_mae,
                "estimate_mw": t_mae - r_mae,
                "level_pct": CONFIRM_LEVEL,
                "bootstrap_lower": lower,
                "bootstrap_upper": upper,
                "t_lower": t_lower,
                "t_upper": t_upper,
                "slow_chain": slow,
                "threshold_mw": threshold,
                "verdict_of_arm": verdict,
                "per_seed_mae_mw": {
                    int(s): float(g["ae"].mean())  # ty: ignore[invalid-argument-type]
                    for s, g in treatment.group_by("seed")
                },
            }
        )
        print(json.dumps(results[-1]))
    verdicts = [r["verdict_of_arm"] for r in results]
    overall = (
        "not supported"
        if not record["confirm"]
        else "supported"
        if "supported" in verdicts
        else "inconclusive"
        if "inconclusive" in verdicts
        else "not supported"
    )
    (root / "scores" / "confirm.json").write_text(
        json.dumps({"results": results, "verdict": overall}, indent=1)
    )
    print(f"Verdict: {overall}")


def main() -> None:
    """Run `screen` or `confirm`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["screen", "confirm"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=SMOKE_DIR)
    args = parser.parse_args()
    if not args.smoke:
        try:
            require_markers()
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr)
            sys.exit(EXIT_PHASE_REFUSED)
    root = output_root(smoke=args.smoke, smoke_dir=args.smoke_dir)
    (screen if args.command == "screen" else confirm)(root=root)


if __name__ == "__main__":
    main()
