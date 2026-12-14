r"""Experiment 803: score the pairs with experiment 799's scorer functions, imported unedited.

The national forecasts of each arm are scored on the hours experiment 799 scored, against INDO,
with the per-row losses of `e00799_score.quantile_losses`. K1's losses come from experiment 799's
stored chains, so the pairs of month and seed share rows. The contrasts, the 99% month-block
bootstrap, and the t interval over the monthly differences are 799's functions. The group MAE
table scores stage 1's group forecasts against the SF settlement run, as 799 does for K1.

Modes:

- `screen`: the 4 screen months; every arm's MAE, the futility gate (`H1`'s 3-seed mean against
  K1's), the descriptive control contrasts (95% interval), the out-of-fold against test-month
  diagnostics, and the group table. Writes `scores/screen.json`.
- `final`: the 41 development months; the five contrasts of the plan, the verdict, the references
  (the plain sum of the group medians and `H0`), and the group table. Writes `scores/final.json`.

Each pair is read one month and one seed at a time, so peak memory does not grow with the seeds.

```bash
PYTHONPATH=$(python ml-experiments/00803-*/e00803_paths.py) .venv/bin/python \\
    ml-experiments/00803-*/e00803_score.py --mode screen
```
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Final, cast

import polars as pl
from e00799_score import (
    BENCHMARK_COLUMNS,
    QUANTILE_COLUMNS,
    benchmark_losses,
    contrast,
    metrics,
    national_chain_losses,
    quantile_losses,
    read_chain,
    scored_national_rows,
    verdict,
    zero_threshold_verdict,
)
from e00799_world import source_dir
from e00803_gate import (
    EXIT_GATE,
    EXIT_PHASE_REFUSED,
    add_common_arguments,
    gate_or_smoke,
    pair_dir,
    pair_finished,
    write_atomic,
)
from e00803_settings import (
    ARM_BY_NAME,
    C1_FACTOR,
    CONTRAST_LEVEL,
    CONTRASTS,
    CONTROL_LEVEL,
    DESCRIPTIVE_CONTRASTS,
    FAILED_CHAIN_SHARE,
    FULL_RUN_PAIRS,
    FULL_RUN_STAGE1_FITS,
    FUTILITY_SHARE,
    INPUT_ROOT_SLUG,
    REFERENCE_ARM,
    REFERENCE_ROOT_SLUG,
    RUN,
    SCREEN_ARMS,
    STOP_LINE_FULL_STAGE1_GPU_HOURS,
)
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ORIGIN: Final[str] = "09utc"
BENCHMARKS: Final[list[str]] = ["gk", "neso", "climatology"]
K1_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / INPUT_ROOT_SLUG
K1NS_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / REFERENCE_ROOT_SLUG


def arm_losses(*, root: Path, arm: str, month: str, seed: int, rows: pl.DataFrame) -> pl.DataFrame:
    """Return one arm's national per-row losses of a month and seed on the scored rows.

    Args:
        root: The output root.
        arm: The arm.
        month: The test month.
        seed: The seed.
        rows: The scored national rows of the origin, from `scored_national_rows`.

    Returns:
        The losses, with `origin`, `system`, and `seed`.

    Raises:
        RuntimeError: If the arm misses a scored hour of the month.
    """
    folder = pair_dir(root=root, month=month, seed=seed) / arm
    forecasts = (
        pl.scan_parquet(folder / "predictions.parquet")
        .filter(pl.col("row_kind") == "test")
        .select("time", *QUANTILE_COLUMNS)
        .collect()
    )
    joined = rows.filter(pl.col("month") == month).join(forecasts, on="time", how="left")
    missing = joined["q50"].null_count()
    if missing:
        msg = f"arm {arm} {month} s{seed} misses {missing} scored hours"
        raise RuntimeError(msg)
    return quantile_losses(frame=joined.drop(*BENCHMARK_COLUMNS.values())).with_columns(
        origin=pl.lit(ORIGIN), system=pl.lit(arm), seed=pl.lit(seed)
    )


def k1ns_losses(*, month: str, seed: int, rows: pl.DataFrame) -> pl.DataFrame:
    """Return experiment 802's `K1-Ns` national losses (the comparator), read from its chains.

    The chain's folder and schema are 799's, and 799's scorer looks the arm up in 799's settings,
    so the chain is read through `k1`'s name and its system is renamed.
    """
    forecasts = read_chain(
        settings=RUN, root=K1NS_ROOT, arm=REFERENCE_ARM, month=month, seed=seed, kind="test"
    )
    losses = national_chain_losses(
        settings=RUN,
        root=K1NS_ROOT,
        arm="k1",
        month=month,
        seed=seed,
        kind="test",
        rows=rows,
        forecasts=forecasts,
    )
    return losses.with_columns(system=pl.lit(REFERENCE_ARM))


def group_losses(
    *, root: Path, source: Path, month: str, seed: int, hours: pl.DataFrame, system: str, base: Path
) -> pl.DataFrame:
    """Return the groups' per-row losses against the SF run for stage 1 (`root`) or K1 (799)."""
    sf = (
        pl.read_parquet(source / "tables" / "regional_hourly.parquet")
        .select(series_id="gsp_group", time="time", actual_mw="sf_mw")
        .drop_nulls("actual_mw")
    )
    if system == "k1":
        path = base / "chains" / "k1" / month / f"s{seed}" / "predictions.parquet"
    elif system == REFERENCE_ARM:
        path = K1NS_ROOT / "chains" / REFERENCE_ARM / month / f"s{seed}" / "predictions.parquet"
    else:
        path = pair_dir(root=root, month=month, seed=seed) / "stage1" / "predictions.parquet"
    forecasts = (
        pl.scan_parquet(path)
        .filter((pl.col("row_kind") == "test") & (pl.col("series_id") != "GB"))
        .select("series_id", "time", *QUANTILE_COLUMNS)
        .collect()
    )
    joined = forecasts.join(hours.select("time"), on="time", how="inner").join(
        sf, on=["series_id", "time"], how="inner"
    )
    return quantile_losses(frame=joined).with_columns(
        system=pl.lit(system), seed=pl.lit(seed), month=pl.lit(month)
    )


def gather(
    *,
    root: Path,
    months: list[str],
    seeds: tuple[int, ...],
    arms: list[str],
    source: Path,
    skip: frozenset[tuple[str, int]] = frozenset(),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the pairs one month and one seed at a time and keep their losses.

    Args:
        root: The output root.
        months: The test months.
        seeds: The seeds.
        arms: The arms to read.
        source: Experiment 793's data folder.
        skip: Pairs (month, seed) to leave out of every system, which the screen does for pairs
            that failed; the final score allows none.

    Returns:
        The national losses (arms, K1, and the benchmarks) and the group losses (stage 1 and K1).

    Raises:
        FileNotFoundError: A pair that is not skipped lacks an arm's stored forecasts.
    """
    rows = scored_national_rows(source=source, origin=ORIGIN, months=months)
    national: list[pl.DataFrame] = []
    groups: list[pl.DataFrame] = []
    for month in months:
        for seed in seeds:
            if (month, seed) in skip:
                continue
            national.append(
                national_chain_losses(
                    settings=RUN,
                    root=K1_ROOT,
                    arm="k1",
                    month=month,
                    seed=seed,
                    kind="test",
                    rows=rows,
                )
            )
            national.append(k1ns_losses(month=month, seed=seed, rows=rows))
            for arm in arms:
                path = pair_dir(root=root, month=month, seed=seed) / arm / "predictions.parquet"
                if not path.exists():
                    msg = f"{path} is missing: arm {arm} of {month} seed {seed} was not stored"
                    raise FileNotFoundError(msg)
                national.append(arm_losses(root=root, arm=arm, month=month, seed=seed, rows=rows))
            groups.extend(
                group_losses(
                    root=root,
                    source=source,
                    month=month,
                    seed=seed,
                    hours=rows.filter(pl.col("month") == month),
                    system=system,
                    base=K1_ROOT,
                )
                for system in ("k1", REFERENCE_ARM, "stage1")
            )
        print(f"Read {month}.", flush=True)
    national.append(benchmark_losses(rows=rows, origin=ORIGIN, systems=BENCHMARKS))
    losses = pl.concat(national, how="diagonal_relaxed").with_columns(
        iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )
    return losses, pl.concat(groups, how="diagonal_relaxed")


def group_table(*, groups: pl.DataFrame) -> pl.DataFrame:
    """Return each group's MAE and mean error for stage 1 and for K1 (statistics only)."""
    return (
        groups.group_by("series_id", "system")
        .agg(mae_mw=pl.col("ae").mean(), mean_error_mw=pl.col("error").mean(), hours=pl.len())
        .sort("series_id", "system")
    )


def reference_maes(
    *, root: Path, months: list[str], seeds: tuple[int, ...], rows: pl.DataFrame
) -> dict:
    """Return the MAE of the plain sum of the group medians and of `H0` on the scored rows."""
    frames = []
    for month in months:
        for seed in seeds:
            path = pair_dir(root=root, month=month, seed=seed) / "references.parquet"
            if path.exists():
                frames.append(pl.read_parquet(path).with_columns(seed=pl.lit(seed)))
    if not frames:
        return {}
    joined = pl.concat(frames).join(rows.select("time", "actual_mw"), on="time", how="inner")
    return {
        "plain_sum_mae_mw": cast(
            "float", (joined["plain_sum_mw"] - joined["actual_mw"]).abs().mean()
        ),
        "h0_mae_mw": cast("float", (joined["h0_mw"] - joined["actual_mw"]).abs().mean()),
        "hours": joined.height,
    }


def bad_pairs(
    *, root: Path, months: list[str], seeds: tuple[int, ...]
) -> frozenset[tuple[str, int]]:
    """Return the pairs that failed, did not finish, or finished under other code."""
    return frozenset(
        (month, seed)
        for month in months
        for seed in seeds
        if not pair_finished(folder=pair_dir(root=root, month=month, seed=seed))
    )


def diagnostics_table(
    *,
    root: Path,
    months: list[str],
    seeds: tuple[int, ...],
    skip: frozenset[tuple[str, int]] = frozenset(),
) -> dict[str, Any]:
    """Return each scored pair's out-of-fold and test-month diagnostics, keyed by month and seed."""
    out: dict[str, Any] = {}
    for month in months:
        for seed in seeds:
            if (month, seed) in skip:
                continue
            path = pair_dir(root=root, month=month, seed=seed) / "diagnostics.json"
            if path.exists():
                out[f"{month}_s{seed}"] = json.loads(path.read_text())
    return out


def print_diagnostics(*, diagnostics: dict[str, Any]) -> None:
    """Print one line per pair: out-of-fold against test-month group error, and the row count."""
    for key, modes in diagnostics.items():
        for mode, one in modes.items():
            print(
                f"{key} {mode}: out-of-fold group MAE {one['oof_group_mae_mw']:.1f} MW, "
                f"test {one['test_group_mae_mw']} MW, "
                f"monthly mean-error sd {one['oof_monthly_mean_error_sd_mw']} MW, "
                f"{one['oof_groups']} out-of-fold groups, smallest out-of-fold training hours "
                f"{min(one['oof_train_hours'].values()):.0f}.",
                flush=True,
            )


def joint_and_fold_flags(
    *,
    root: Path,
    months: list[str],
    seeds: tuple[int, ...],
    skip: frozenset[tuple[str, int]] = frozenset(),
) -> dict[str, Any]:
    """Return how often each joint arm kept `H1`'s stage 1, and how many folds used 5 groups.

    A joint arm that kept `H1`'s weights forecasts what `H1` forecasts, so a contrast of it with
    `H1` compares `H1` with itself on that pair.

    Args:
        root: The output root.
        months: The months.
        seeds: The seeds.
        skip: Pairs to leave out.

    Returns:
        For each joint arm, its pairs and the pairs that kept `H1`'s stage 1, with the rate; and
        the pairs by the number of out-of-fold groups (for the `groups` stage 1 mode).
    """
    kept: dict[str, list[bool]] = {}
    folds: dict[str, int] = {}
    for month in months:
        for seed in seeds:
            path = pair_dir(root=root, month=month, seed=seed) / "summary.json"
            if (month, seed) in skip or not path.exists():
                continue
            summary = json.loads(path.read_text())
            for arm, flag in summary.get("joint_kept_stage1", {}).items():
                kept.setdefault(arm, []).append(bool(flag))
            used = str(summary.get("folds_used", {}).get("groups"))
            folds[used] = folds.get(used, 0) + 1
    return {
        "joint_kept_stage1": {
            arm: {"pairs": len(flags), "kept": sum(flags), "rate": sum(flags) / len(flags)}
            for arm, flags in kept.items()
        },
        "pairs_by_oof_groups": folds,
    }


def projected_full_stage1_hours(
    *,
    root: Path,
    months: list[str],
    seeds: tuple[int, ...],
    skip: frozenset[tuple[str, int]] = frozenset(),
) -> dict[str, Any]:
    """Project the full run's stage 1 GPU-process-hours from the screen's measured bundles.

    The measure is the whole wall time of the `groups` stage 1 bundle of each screen pair: building
    the fold, the five fits, and every forecast. That is the time that `stage1_gpu_seconds` counts
    against the stop line.

    Args:
        root: The output root.
        months: The screen months.
        seeds: The seeds.
        skip: Pairs to leave out.

    Returns:
        The measured bundles, the mean seconds per bundle, and the projected hours.
    """
    seconds: list[float] = []
    for month in months:
        for seed in seeds:
            path = pair_dir(root=root, month=month, seed=seed) / "summary.json"
            if (month, seed) in skip or not path.exists():
                continue
            by_mode = json.loads(path.read_text()).get("stage1_seconds_by_mode", {})
            if "groups" in by_mode:
                seconds.append(by_mode["groups"])
    if not seconds:
        return {}
    mean = sum(seconds) / len(seconds)
    hours = mean * FULL_RUN_PAIRS / 3600
    return {
        "measured_bundles": len(seconds),
        "mean_bundle_seconds": mean,
        "mean_fit_seconds": mean / (FULL_RUN_STAGE1_FITS / FULL_RUN_PAIRS),
        "full_run_pairs": FULL_RUN_PAIRS,
        "projected_stage1_gpu_hours": hours,
        "asks_manager": hours > STOP_LINE_FULL_STAGE1_GPU_HOURS,
    }


def score_screen(*, root: Path, source: Path) -> dict[str, Any]:
    """Score the screen: arms' MAE, the futility gate, the descriptive controls, and the groups."""
    months = list(RUN.country.screen_months)
    bad = bad_pairs(root=root, months=months, seeds=RUN.seeds)
    total = len(months) * len(RUN.seeds)
    print(f"{len(bad)} of {total} pairs left out of every system: {sorted(bad)}", flush=True)
    losses, groups = gather(
        root=root,
        months=months,
        seeds=RUN.seeds,
        arms=list(SCREEN_ARMS),
        source=source,
        skip=bad,
    )
    table = metrics(rows=losses)
    mae = dict(zip(table["system"].to_list(), table["mae_mw"].to_list(), strict=True))
    reasons = []
    if mae["h1"] > mae[REFERENCE_ARM] * (1 + FUTILITY_SHARE):
        reasons.append(
            f"H1's 3-seed mean MAE {mae['h1']:.1f} MW exceeds K1-Ns's "
            f"{mae[REFERENCE_ARM]:.1f} MW by more than "
            f"{FUTILITY_SHARE:.0%} on the same rows"
        )
    if len(bad) / total > FAILED_CHAIN_SHARE:
        reasons.append(f"{len(bad)} of {total} pairs failed ({len(bad) / total:.1%})")
    controls = {
        f"{name}_minus_h1": contrast(
            losses=losses,
            origin=ORIGIN,
            treatment=name,
            reference="h1",
            level=CONTROL_LEVEL,
            block="month",
        )
        for name in ("h1-ins", "h1-held", "h1-all15")
    }
    controls["h1-all15_minus_k1-ns"] = contrast(
        losses=losses,
        origin=ORIGIN,
        treatment="h1-all15",
        reference=REFERENCE_ARM,
        level=CONTROL_LEVEL,
        block="month",
    )
    diagnostics = diagnostics_table(root=root, months=months, seeds=RUN.seeds, skip=bad)
    print_diagnostics(diagnostics=diagnostics)
    projection = projected_full_stage1_hours(root=root, months=months, seeds=RUN.seeds, skip=bad)
    print(f"Projected full-run stage 1 cost: {projection}", flush=True)
    flags = joint_and_fold_flags(root=root, months=months, seeds=RUN.seeds, skip=bad)
    print(f"Joint arms and folds: {flags}", flush=True)
    result = {
        "advance": not reasons,
        "reasons": reasons,
        "mae_mw": mae,
        "metrics": table.to_dicts(),
        "controls_descriptive": controls,
        "group_table": group_table(groups=groups).to_dicts(),
        "diagnostics": diagnostics,
        "full_run_projection": projection,
        "joint_and_folds": flags,
        "references": reference_maes(
            root=root,
            months=months,
            seeds=RUN.seeds,
            rows=scored_national_rows(source=source, origin=ORIGIN, months=months),
        ),
    }
    write_atomic(
        path=root / "scores" / "screen.json", text=json.dumps(result, indent=2, default=str)
    )
    print(
        json.dumps({k: result[k] for k in ("advance", "reasons", "mae_mw")}, indent=2), flush=True
    )
    return result


def score_final(*, root: Path, source: Path) -> dict[str, Any]:
    """Score the full run: the five contrasts, the verdicts, the references, and the groups."""
    months = list(RUN.country.dev_months)
    bad = bad_pairs(root=root, months=months, seeds=RUN.seeds)
    if bad:
        msg = f"{len(bad)} pairs are missing, failed, or stale: {sorted(bad)}"
        raise RuntimeError(msg)
    losses, groups = gather(
        root=root,
        months=months,
        seeds=RUN.seeds,
        arms=[a for a in ARM_BY_NAME if ARM_BY_NAME[a].kind == "main"],
        source=source,
    )
    contrasts = {
        name: contrast(
            losses=losses,
            origin=ORIGIN,
            treatment=treatment,
            reference=reference,
            level=CONTRAST_LEVEL,
            block="month",
            sensitivities=True,
        )
        for name, treatment, reference in CONTRASTS
    }
    c1 = contrast(
        losses=losses,
        origin=ORIGIN,
        treatment="h1",
        reference=REFERENCE_ARM,
        level=CONTRAST_LEVEL,
        block="month",
        reference_factor=C1_FACTOR,
    )
    c3 = contrast(
        losses=losses,
        origin=ORIGIN,
        treatment="h1-all15",
        reference=REFERENCE_ARM,
        level=CONTRAST_LEVEL,
        block="month",
        reference_factor=C1_FACTOR,
    )
    descriptive = {
        name: contrast(
            losses=losses,
            origin=ORIGIN,
            treatment=treatment,
            reference=reference,
            level=CONTROL_LEVEL,
            block="month",
        )
        for name, treatment, reference in DESCRIPTIVE_CONTRASTS
    }
    result = {
        "verdict": verdict(c1=c1, plain=contrasts["C1"]),
        "verdict_h1_all15": verdict(c1=c3, plain=contrasts["C3"]),
        "c1_margin": c1,
        "c3_margin": c3,
        "contrasts": contrasts,
        "descriptive_contrasts": descriptive,
        "zero_threshold_verdicts": {
            n: zero_threshold_verdict(result=c) for n, c in contrasts.items()
        },
        "metrics": metrics(rows=losses).to_dicts(),
        "group_table": group_table(groups=groups).to_dicts(),
        "diagnostics": diagnostics_table(root=root, months=months, seeds=RUN.seeds),
        "joint_and_folds": joint_and_fold_flags(root=root, months=months, seeds=RUN.seeds),
        "references": reference_maes(
            root=root,
            months=months,
            seeds=RUN.seeds,
            rows=scored_national_rows(source=source, origin=ORIGIN, months=months),
        ),
    }
    write_atomic(
        path=root / "scores" / "final.json", text=json.dumps(result, indent=2, default=str)
    )
    print(json.dumps({"verdict": result["verdict"]}, indent=2), flush=True)
    return result


def main() -> None:
    """Score from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["screen", "final"], required=True)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    source = source_dir(settings=RUN)
    if args.mode == "final" and not (root / "scores" / "screen.json").exists():
        print("Refused: the screen has not been scored.", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    if (
        args.mode == "final"
        and not json.loads((root / "scores" / "screen.json").read_text())["advance"]
    ):
        print("Refused: the screen's futility gate did not advance.", file=sys.stderr)
        sys.exit(EXIT_GATE)
    (score_screen if args.mode == "screen" else score_final)(root=root, source=source)


if __name__ == "__main__":
    main()
