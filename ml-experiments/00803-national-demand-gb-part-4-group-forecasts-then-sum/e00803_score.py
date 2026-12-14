r"""Experiment 803: score the pairs with experiment 799's scorer functions, imported unedited.

The national forecasts of each arm are scored on the hours experiment 799 scored, against INDO,
with the per-row losses of `e00799_score.quantile_losses`. K1's losses come from experiment 799's
stored chains, so the pairs of month and seed share rows. The contrasts, the 99.29% month-block
bootstrap, and the t interval over the monthly differences are 799's functions. The group MAE
table scores stage 1's group forecasts against the SF settlement run, as 799 does for K1.

Modes:

- `screen`: the 4 screen months; every arm's MAE, the futility gate (`H1`'s 3-seed mean against
  K1's), the descriptive control contrasts (95% interval), the out-of-fold against test-month
  diagnostics, and the group table. Writes `scores/screen.json`.
- `final`: the 41 development months; the seven contrasts of the plan, the verdict, the references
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
    failure_path,
    gate_or_smoke,
    pair_dir,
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
    FUTILITY_SHARE,
    INPUT_ROOT_SLUG,
    REFERENCE_ARM,
    REFERENCE_ROOT_SLUG,
    RUN,
    SCREEN_ARMS,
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
    *, root: Path, months: list[str], seeds: tuple[int, ...], arms: list[str], source: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the pairs one month and one seed at a time and keep their losses.

    Args:
        root: The output root.
        months: The test months.
        seeds: The seeds.
        arms: The arms to read.
        source: Experiment 793's data folder.

    Returns:
        The national losses (arms, K1, and the benchmarks) and the group losses (stage 1 and K1).
    """
    rows = scored_national_rows(source=source, origin=ORIGIN, months=months)
    national: list[pl.DataFrame] = []
    groups: list[pl.DataFrame] = []
    for month in months:
        for seed in seeds:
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
                if (
                    pair_dir(root=root, month=month, seed=seed) / arm / "predictions.parquet"
                ).exists():
                    national.extend(
                        [arm_losses(root=root, arm=arm, month=month, seed=seed, rows=rows)]
                    )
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


def failed_pairs(*, root: Path, months: list[str], seeds: tuple[int, ...]) -> tuple[int, int]:
    """Return how many pairs failed or did not finish, and how many were planned."""
    bad = sum(
        1
        for month in months
        for seed in seeds
        if failure_path(root=root, month=month, seed=seed).exists()
        or not (pair_dir(root=root, month=month, seed=seed) / "done.json").exists()
    )
    return bad, len(months) * len(seeds)


def score_screen(*, root: Path, source: Path) -> dict[str, Any]:
    """Score the screen: arms' MAE, the futility gate, the descriptive controls, and the groups."""
    months = list(RUN.country.screen_months)
    bad, total = failed_pairs(root=root, months=months, seeds=RUN.seeds)
    losses, groups = gather(
        root=root, months=months, seeds=RUN.seeds, arms=list(SCREEN_ARMS), source=source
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
    if bad / total > FAILED_CHAIN_SHARE:
        reasons.append(f"{bad} of {total} pairs failed ({bad / total:.1%})")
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
    diagnostics = {
        f"{month}_s{seed}": json.loads(
            (pair_dir(root=root, month=month, seed=seed) / "diagnostics.json").read_text()
        )
        for month in months
        for seed in RUN.seeds
        if (pair_dir(root=root, month=month, seed=seed) / "diagnostics.json").exists()
    }
    result = {
        "advance": not reasons,
        "reasons": reasons,
        "mae_mw": mae,
        "metrics": table.to_dicts(),
        "controls_descriptive": controls,
        "group_table": group_table(groups=groups).to_dicts(),
        "diagnostics": diagnostics,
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
    """Score the full run: the seven contrasts, the verdict, the references, and the groups."""
    months = list(RUN.country.dev_months)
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
        "c1_margin": c1,
        "contrasts": contrasts,
        "descriptive_contrasts": descriptive,
        "zero_threshold_verdicts": {
            n: zero_threshold_verdict(result=c) for n, c in contrasts.items()
        },
        "metrics": metrics(rows=losses).to_dicts(),
        "group_table": group_table(groups=groups).to_dicts(),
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
