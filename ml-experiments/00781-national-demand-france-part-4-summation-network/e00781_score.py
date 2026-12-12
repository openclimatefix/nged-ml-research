"""Experiment 781: score the arms against K1 and experiment 778's benchmarks, one month at a time.

A scored row is one national hour that experiment 778 scores (`national_hourly.parquet`'s
`scored`), in a development month, at the 08:00 UTC origin, as in experiment 779. The scorer reads
each month's chains (France only) and turns them into per-row losses with experiment 779's
`quantile_losses` and `median_losses`: the absolute error of the median (`ae`, MW), the absolute
percentage error, the error (actual minus median), and, for the arms with 11 quantiles (`n`, `f`,
and K1), the CRPS approximated from the 11 quantiles and the pinball loss and coverage at the
levels 0.01, 0.05, 0.95, and 0.99. The scaled sum `s` has a median only. Every system must
forecast every scored row of the months it is scored on: a missing chain or a missing row stops
the scorer.

The systems: the three arms; K1, read from experiment 779's own chains (`k1`, every seed, through
experiment 779's `chain_losses`); and experiment 778's benchmarks as reference rows (`gk`, `g`,
`rte`, `rte_debiased`, `last_week`, `climatology`; medians with no seed, through experiment 779's
`benchmark_losses`).

Modes (`--mode`):

- `screen`: the four screen months, interim. `n` advances to the main phase unless its MAE is more
  than `screen_ratio_limit` (1.10) times K1's. Writes `scores/screen.json`.
- `final`: every development month. The three planned contrasts at 98.33% (Bonferroni across
  three), each from 20,000 resamples of whole target months and the seeds 0, 1, and 2
  (`studies.bootstrap.bootstrap_difference_at_level`, through experiment 779's `contrast`), each
  seed of an arm paired with the same seed of K1, with a t interval at the same level over the 24
  monthly mean differences:
    - C1: `n`'s AE minus 0.99 times K1's AE;
    - C2: `n` minus `f`;
    - C3: `n` minus `s` (sets no verdict);
    - the plain contrast, `n` minus K1, beside C1.

  A bound is "below zero" only when the bootstrap bound and the t bound are both below zero, and
  "above zero" likewise; an interval "contains zero" otherwise. The verdict (`verdict`):
  `supported` if C1 and C2 are below zero; `small gain` if C1 is not below zero (it contains zero
  or lies above it), the plain contrast is below zero, and C2 is below zero; `partly supported` if
  C1 or the plain contrast is below zero and C2 contains zero; `refuted` if the plain contrast is
  above zero; `inconclusive` otherwise (including a C2 above zero beside a gain over K1, which the
  plan's mapping does not name). The plan's `small gain` names only a C1 containing zero; a C1
  above zero beside the same plain and C2 intervals would otherwise fall to `inconclusive`, below
  the `partly supported` that a weaker C2 gets, so `small gain` takes it too. No better interval
  ever gives a worse verdict (`test_the_verdict_never_rewards_a_worse_result`).
  Writes `scores/final.json`, `scores/verdict.json`, the slice and decile tables, and
  `scores/rows.parquet`.
- `export`: write `n`'s and `f`'s quantiles and `s`'s medians as prediction sets of this
  experiment.

`--smoke` scores the held-out weeks of the smoke chains instead (`n` against `f` and `s`, with
ISO-week blocks), never reads a test month, and only counts the benchmark sets' rows.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal

import polars as pl
from e00778_gate import month_bounds
from e00779_gate import chain_dir, write_atomic
from e00779_score import (
    BENCHMARK_SEED,
    MEDIAN_COLUMN,
    QUANTILE_COLUMNS,
    benchmark_losses,
    contrast,
    median_losses,
    metrics,
    national_rows,
    print_contrast,
    quantile_losses,
    row_set_id,
    slice_table,
    temperature_deciles,
    with_slices,
)
from e00779_score import chain_losses as k1_chain_losses
from e00779_settings import QUANTILE_LEVELS
from e00781_gate import (
    add_common_arguments,
    check_months,
    gate_or_smoke,
    source_dir,
)
from e00781_settings import CONTRAST_LEVEL, SETTINGS_BY_NAME, SumSettings
from studies.experiment_store import read_predictions, write_predictions

ModeType = Literal["screen", "final", "export"]
MODES: Final[tuple[ModeType, ...]] = ("screen", "final", "export")
ORIGIN: Final[str] = "08utc"
"""Every 781 forecast reads K1's 08:00 UTC forecasts, so every row sits at this origin."""
K1: Final[str] = "k1"
SMOKE_LEVEL: Final[float] = 95.0
"""The level of the smoke run's validation contrasts, which are a check of the code only."""
BoundType = Literal["below", "above", "contains"]


def arm_losses(
    *,
    settings: SumSettings,
    root: Path,
    arm: str,
    month: str,
    seed: int,
    kind: Literal["test", "val"],
    national: pl.DataFrame,
) -> pl.DataFrame:
    """Return one 781 chain's national rows of one kind with their losses.

    Args:
        settings: The run settings.
        root: The output folder holding `chains/`.
        arm: The arm.
        month: The fold's test month.
        seed: The seed.
        kind: `test` (the scored hours of the month) or `val` (the held-out weeks).
        national: The output of experiment 779's `national_rows`.

    Returns:
        Columns `origin`, `system`, `seed`, `time`, `local_date`, `month`, `actual_mw`, the
        quantiles, and the losses (the median's only for `s`).

    Raises:
        FileNotFoundError: If the chain has not finished.
        RuntimeError: If a test chain misses a scored hour of its month.
    """
    folder = chain_dir(root=root, arm=arm, month=month, seed=seed)
    if not (folder / "done.json").exists():
        msg = f"chain {folder} has not finished"
        raise FileNotFoundError(msg)
    rows = (
        pl.scan_parquet(folder / "predictions.parquet")
        .filter(pl.col("row_kind") == kind)
        .select("time", *QUANTILE_COLUMNS)
        .collect()
    )
    base = national.select("time", "local_date", "scored", "actual_mw")
    if kind == "test":
        first, last = month_bounds(month=month)
        base = base.filter(pl.col("scored") & pl.col("local_date").is_between(first, last))
        joined = base.join(rows, on="time", how="left")
        missing = joined[MEDIAN_COLUMN].null_count()
        if missing:
            msg = f"chain {folder} misses {missing} scored hours of {month}"
            raise RuntimeError(msg)
    else:
        joined = rows.join(base, on="time", how="inner").filter(pl.col("actual_mw").is_not_null())
    joined = joined.drop("scored")
    if settings.arm(name=arm).kind == "network":
        scored = quantile_losses(frame=joined)
    else:
        scored = joined.with_columns(**median_losses(median=pl.col(MEDIAN_COLUMN)))
    return scored.with_columns(
        origin=pl.lit(ORIGIN),
        system=pl.lit(arm),
        seed=pl.lit(seed),
        month=pl.col("local_date").dt.strftime("%Y-%m"),
    )


def gather(
    *, settings: SumSettings, root: Path, months: list[str], national: pl.DataFrame
) -> pl.DataFrame:
    """Read every arm's and K1's chains one month at a time, keep their losses, add benchmarks.

    Args:
        settings: The run settings.
        root: The output folder.
        months: The test months.
        national: The output of experiment 779's `national_rows`.

    Returns:
        The per-row losses of every system, with `iso_week`.
    """
    frames = []
    for month in months:
        for seed in settings.seeds:
            frames += [
                arm_losses(
                    settings=settings,
                    root=root,
                    arm=arm.name,
                    month=month,
                    seed=seed,
                    kind="test",
                    national=national,
                )
                for arm in settings.arms
            ]
            frames.append(
                k1_chain_losses(
                    settings=settings.base,
                    root=source_dir(settings=settings),
                    arm=settings.source_arm,
                    month=month,
                    seed=seed,
                    kind="test",
                    national=national,
                ).with_columns(system=pl.lit(K1))
            )
        print(f"Read the chains of {month}.", flush=True)
    frames.append(
        benchmark_losses(settings=settings.base, origin=ORIGIN, months=months, national=national)
    )
    return pl.concat(frames, how="diagonal_relaxed").with_columns(
        iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )


def bound(*, result: dict) -> BoundType:
    """Return where a contrast's interval lies: `below` or `above` zero, or `contains` zero.

    Args:
        result: A contrast from experiment 779's `contrast`.

    Returns:
        `below` when the bootstrap and t upper bounds are both below zero, `above` when both lower
        bounds are above zero, and `contains` otherwise.
    """
    if result["bootstrap_upper"] < 0 and result["t_upper"] < 0:
        return "below"
    if result["bootstrap_lower"] > 0 and result["t_lower"] > 0:
        return "above"
    return "contains"


def verdict(*, c1: dict, c2: dict, plain: dict) -> str:
    """Map C1, C2, and the plain contrast to the pre-registered verdict (module docstring).

    Args:
        c1: `n` against 0.99 times K1.
        c2: `n` against `f`.
        plain: `n` against K1.

    Returns:
        `supported`, `small gain`, `partly supported`, `refuted`, or `inconclusive`.
    """
    first, second, gain = bound(result=c1), bound(result=c2), bound(result=plain)
    if first == "below" and second == "below":
        return "supported"
    if first != "below" and gain == "below" and second == "below":
        return "small gain"
    if "below" in (first, gain) and second == "contains":
        return "partly supported"
    if gain == "above":
        return "refuted"
    return "inconclusive"


def seed_averaged_mae(*, losses: pl.DataFrame) -> dict[str, float]:
    """Return each seeded system's MAE of the median averaged over its seeds, hour by hour.

    Experiment 779 reports both this and the mean of the per-seed MAEs, and asks later experiments
    to say which they compare; the planned contrasts use the per-seed pairing.

    Args:
        losses: The per-row losses.

    Returns:
        Each seeded system's MAE in MW.
    """
    seeded = losses.filter(pl.col("seed") != BENCHMARK_SEED)
    table = (
        seeded.group_by("system", "time")
        .agg(median=pl.col(MEDIAN_COLUMN).mean(), actual_mw=pl.col("actual_mw").first())
        .group_by("system")
        .agg(mae=(pl.col("median") - pl.col("actual_mw")).abs().mean())
    )
    return {str(row["system"]): float(row["mae"]) for row in table.iter_rows(named=True)}


def write_json(*, path: Path, payload: dict) -> None:
    """Write a JSON file atomically."""
    write_atomic(path=path, text=json.dumps(payload, indent=1, default=str) + "\n")


def score_screen(*, settings: SumSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the screen months (interim) and write the advance decision."""
    months = list(settings.base.country.screen_months)
    losses = gather(settings=settings, root=root, months=months, national=national)
    table = metrics(rows=losses)
    mae = {row["system"]: row["mae_mw"] for row in table.iter_rows(named=True)}
    ratio = mae["n"] / mae[K1]
    payload = {
        "interim": True,
        "months": months,
        "metrics": table.to_dicts(),
        "n_over_k1_mae": ratio,
        "limit": settings.screen_ratio_limit,
        "advance": ratio <= settings.screen_ratio_limit,
    }
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(table)
    print(f"Interim screen: N MAE / K1 MAE = {ratio:.3f}; advance = {payload['advance']}.")
    write_json(path=root / "scores" / "screen.json", payload=payload)


def score_final(*, settings: SumSettings, root: Path, national: pl.DataFrame) -> None:
    """Score every development month: C1 to C3, the plain contrast, the verdict, and the slices."""
    months = list(settings.base.country.dev_months)
    losses = with_slices(
        losses=gather(settings=settings, root=root, months=months, national=national),
        national=national,
    )

    def planned(*, reference: str, factor: float = 1.0) -> dict[str, float | str | int]:
        return contrast(
            losses=losses,
            origin=ORIGIN,
            treatment="n",
            reference=reference,
            level=CONTRAST_LEVEL,
            block="month",
            reference_factor=factor,
        )

    results = {
        "C1": planned(reference=K1, factor=settings.c1_factor),
        "C2": planned(reference="f"),
        "C3": planned(reference="s"),
        "plain_n_vs_k1": planned(reference=K1),
    }
    for name, result in results.items():
        print_contrast(name=name, result=result)
        print(f"  {name} interval: {bound(result=result)} zero", flush=True)
    decision = verdict(c1=results["C1"], c2=results["C2"], plain=results["plain_n_vs_k1"])
    print(f"Verdict: {decision}", flush=True)
    averaged = seed_averaged_mae(losses=losses)
    print(f"MAE of the seed-averaged median (MW): {averaged}", flush=True)
    out = root / "scores"
    slices = slice_table(settings=settings.base, losses=losses)
    slices.write_parquet(out / "slices.parquet")
    temperature_deciles(losses=losses).write_parquet(out / "temperature_deciles.parquet")
    losses.write_parquet(out / "rows.parquet")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250):
        print(slices.filter(pl.col("slice") == "all"))
    write_json(
        path=out / "final.json",
        payload={
            "months": months,
            "level_pct": CONTRAST_LEVEL,
            "contrasts": results,
            "bounds": {name: bound(result=result) for name, result in results.items()},
            "seed_averaged_median_mae_mw": averaged,
        },
    )
    write_json(
        path=out / "verdict.json",
        payload={"verdict": decision, "C1": results["C1"], "C2": results["C2"]},
    )


def score_validation(*, settings: SumSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the smoke chains' held-out weeks (`n` against `f` and `s`); count benchmark rows."""
    month = settings.base.country.screen_months[0]
    frames = [
        arm_losses(
            settings=settings,
            root=root,
            arm=arm.name,
            month=month,
            seed=0,
            kind="val",
            national=national,
        )
        for arm in settings.arms
    ]
    losses = with_slices(
        losses=pl.concat(frames, how="diagonal_relaxed").with_columns(
            iso_week=pl.col("local_date").dt.strftime("%G-W%V")
        ),
        national=national,
    )
    results = {
        reference: contrast(
            losses=losses,
            origin=ORIGIN,
            treatment="n",
            reference=reference,
            level=SMOKE_LEVEL,
            block="iso_week",
        )
        for reference in ("f", "s")
    }
    for name, result in results.items():
        print_contrast(name=f"validation n vs {name}", result=result)
    benchmark_rows = {
        f"{stored}-{ORIGIN}": read_predictions(
            experiment_id=settings.base.benchmark_experiment_id,
            name=f"{stored}-{ORIGIN}",
            row_set_id=row_set_id(origin=ORIGIN),
        ).height
        for stored in settings.base.benchmarks.values()
    }
    print(f"Benchmark sets readable (rows only, not scored): {benchmark_rows}")
    out = root / "scores"
    table = metrics(rows=losses)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(table)
    losses.write_parquet(out / "rows.parquet")
    write_json(
        path=out / "validation.json",
        payload={
            "month": month,
            "metrics": table.to_dicts(),
            "contrasts": results,
            "benchmarks": benchmark_rows,
        },
    )


def export(*, settings: SumSettings, root: Path) -> None:
    """Write each arm's national test forecasts as prediction sets of this experiment."""
    country = settings.base.country
    levels = dict(zip(QUANTILE_COLUMNS, QUANTILE_LEVELS, strict=True))
    for arm in settings.arms:
        frames = [
            pl.scan_parquet(
                chain_dir(root=root, arm=arm.name, month=month, seed=seed) / "predictions.parquet"
            )
            .filter(pl.col("row_kind") == "test")
            .select("valid_time", "local_date", *QUANTILE_COLUMNS, seed=pl.lit(seed))
            .collect()
            for month in country.dev_months
            for seed in settings.seeds
        ]
        long = (
            pl.concat(frames)
            .unpivot(
                index=["valid_time", "local_date", "seed"],
                on=list(QUANTILE_COLUMNS),
                variable_name="column",
                value_name="forecast_mw",
            )
            .drop_nulls("forecast_mw")
            .with_columns(quantile=pl.col("column").replace_strict(levels).cast(pl.Float64))
            .drop("column")
            .sort("seed", "valid_time", "quantile")
        )
        path = write_predictions(
            experiment_id=settings.experiment_id,
            name=f"{arm.name}-{ORIGIN}",
            frame=long,
            kind="quantiles",
            row_set_id=row_set_id(origin=ORIGIN),
        )
        print(f"Wrote {path} ({long.height} rows).")


SCORERS: Final[dict[str, Callable[..., None]]] = {"screen": score_screen, "final": score_final}


def main() -> None:
    """Run one scoring mode, or the validation scoring of a smoke run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=MODES, default="final")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    national = national_rows(settings=settings.base, sealed=args.sealed)
    if args.smoke:
        score_validation(settings=settings, root=root, national=national)
        return
    country = settings.base.country
    months = country.screen_months if args.mode == "screen" else country.dev_months
    check_months(settings=settings, months=list(months), sealed=args.sealed)
    if args.mode == "export":
        export(settings=settings, root=root)
        return
    SCORERS[args.mode](settings=settings, root=root, national=national)


if __name__ == "__main__":
    main()
