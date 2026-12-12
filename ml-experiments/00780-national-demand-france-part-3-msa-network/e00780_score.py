"""Experiment 780: score the chains against experiment 779's K1 and 778's benchmarks, by month.

A scored row is one national hour that experiment 778 scores (`national_hourly.parquet`'s
`scored`), in a development month, at the 08:00 UTC origin. The scorer reads the chains of one test
month at a time (France's test rows only), turns each into per-row losses, and keeps only those, so
its memory grows with the row count and not with the chains' files. Every system must forecast
every scored row of the months it is scored on: a missing chain or a missing row stops the scorer.

The per-row losses, the benchmark rows, the pairing, the intervals, and the slices are experiment
779's (`e00779_score`), called with `MsaSettings.base`. K1 is experiment 779's stored prediction
set `k1-08utc` (seeds 0, 1, and 2, 11 quantiles), read through
`studies.experiment_store.read_predictions`; a contrast against K1 pairs seed `s` of the arm with
seed `s` of K1. The benchmarks of experiment 778 (`gk`, `g`, `rte`, `rte_debiased`, `last_week`,
`climatology`) are medians, repeated once per seed.

Modes (`--mode`):

- `screen`: the four screen months, interim. M advances to the main phase unless its MAE is more
  than `screen_ratio_limit` (1.20) times K1's. Q, K, and P against M, with 95% intervals resampling
  ISO weeks, also interim. Writes `scores/screen.json`.
- `final`: every development month. The three planned contrasts at 98.33% (Bonferroni across
  three), from 20,000 resamples of whole target months (`studies.bootstrap`), each with a t
  interval at the same level over the 24 monthly mean differences:
    - C1, which sets the verdict with C2: M's absolute error minus 0.98 times K1's;
    - C2: M against the placebo Q;
    - C3: M against the read-out without attention K, which credits the attention only when its
      upper bound is below zero;
    - the plain contrast, M against K1 (factor 1.0), beside C1.

  The verdict, with the bootstrap and t bounds agreeing in every branch (`verdict`): `supported`
  if C1's and C2's upper bounds are below zero; `small gain` if C1's upper bound is not below
  zero, and the plain contrast's and C2's upper bounds are below zero; `partly supported` if C1's
  or the plain contrast's upper bound is below zero and C2 contains zero; `refuted` if the plain
  contrast's lower bound is above zero; otherwise `inconclusive`. C1 pairs M and K1 seed by seed.
  K1's and M's MAE are each reported twice (`seed_maes`): the mean of the per-seed MAEs, and the
  MAE of the median averaged over seeds. Writes `scores/final.json`, `scores/verdict.json`, the
  slice and decile tables, and `scores/rows.parquet`.
- `controls`: the calendar control (M without the day of year) against M on the screen months,
  seed 0, interim, with 95% intervals resampling ISO weeks. Experiment 779's audit trigger fires
  when the control's MAE differs from M's by more than 5%. Writes `scores/controls.json`.
- `ablation`: the ablation arm (`e00780_gate.ranked_ablation_arm` unless `--ablation-arm` names
  one) against M on experiment 779's six ablation months, every seed, with
  95% intervals resampling ISO weeks, on 779's four scopes (ordinary winter weekdays and the coldest
  tenth of days, each at all hours and at midday). Writes `scores/ablation.json`.
- `export`: write M's, Q's, and K's national test quantiles as prediction sets of this experiment.

`--smoke` scores the held-out validation rows of the smoke chains instead (every arm against M,
with ISO-week blocks), never reads a chain's test rows, and only counts K1's and the benchmark
sets' rows.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal

import polars as pl
from e00779_gate import chain_dir
from e00779_score import (
    AUDIT_SHARE,
    C1_FACTOR,
    MEDIAN_COLUMN,
    QUANTILE_COLUMNS,
    SECONDARY_LEVEL,
    ablation_scopes,
    benchmark_losses,
    chain_losses,
    contrast,
    metrics,
    national_rows,
    print_contrast,
    quantile_losses,
    row_set_id,
    slice_table,
    temperature_deciles,
    with_slices,
    write_json,
)
from e00779_settings import QUANTILE_LEVELS
from e00780_gate import add_common_arguments, check_months, gate_or_smoke, ranked_ablation_arm
from e00780_settings import (
    CONTROL_ARMS,
    PLANNED_ARMS,
    SCREEN_ONLY_ARMS,
    SETTINGS_BY_NAME,
    MsaSettings,
)
from studies.experiment_store import read_predictions, write_predictions

ModeType = Literal["screen", "controls", "final", "ablation", "export"]
MODES: Final[tuple[ModeType, ...]] = ("screen", "controls", "final", "ablation", "export")
N_PLANNED: Final[int] = 3
"""The planned contrasts C1, C2, and C3."""
CONTRAST_LEVEL: Final[float] = 100.0 - 5.0 / N_PLANNED
"""98.33%: Bonferroni across the three planned contrasts."""
K1: Final[str] = "k1"
"""The system name of experiment 779's K1 in the loss frames."""
MAIN_ARM: Final[str] = "m"
EXPORT_ARMS: Final[tuple[str, ...]] = PLANNED_ARMS
VerdictType = Literal["supported", "small gain", "partly supported", "refuted", "inconclusive"]


def k1_losses(
    *, settings: MsaSettings, origin: str, months: list[str], national: pl.DataFrame
) -> pl.DataFrame:
    """Return experiment 779's K1 on the scored rows of the months, with its losses, every seed.

    Args:
        settings: The run settings.
        origin: The origin.
        months: The months scored.
        national: The output of `national_rows`.

    Returns:
        The rows in `chain_losses`' layout, with `system` set to `K1`.

    Raises:
        RuntimeError: If a seed of K1 misses a scored hour.
    """
    stored = read_predictions(
        experiment_id=settings.reference_experiment_id,
        name=settings.reference_name(origin=origin),
        row_set_id=row_set_id(origin=origin),
    )
    columns = dict(zip(QUANTILE_LEVELS, QUANTILE_COLUMNS, strict=True))
    wide = (
        stored.with_columns(
            time=pl.col("valid_time").dt.replace_time_zone(None),
            column=pl.col("quantile").replace_strict(columns, return_dtype=pl.String),
            seed=pl.col("seed").cast(pl.Int64),
        )
        .pivot(on="column", index=["time", "seed"], values="forecast_mw")
        .select("time", "seed", *QUANTILE_COLUMNS)
    )
    base = (
        national.filter(pl.col("scored"))
        .with_columns(month=pl.col("local_date").dt.strftime("%Y-%m"))
        .filter(pl.col("month").is_in(months))
        .select("time", "local_date", "actual_mw")
    )
    frames = []
    for seed in sorted(wide["seed"].unique().to_list()):
        joined = base.join(wide.filter(pl.col("seed") == seed), on="time", how="left")
        missing = joined[MEDIAN_COLUMN].null_count()
        if missing:
            msg = f"K1 seed {seed} misses {missing} scored hours"
            raise RuntimeError(msg)
        frames.append(joined.with_columns(seed=pl.lit(seed, dtype=pl.Int64)))
    return quantile_losses(frame=pl.concat(frames)).with_columns(
        origin=pl.lit(origin),
        system=pl.lit(K1),
        month=pl.col("local_date").dt.strftime("%Y-%m"),
    )


def gather(
    *,
    settings: MsaSettings,
    root: Path,
    arms_seeds: dict[str, tuple[int, ...]],
    months: list[str],
    national: pl.DataFrame,
    references: bool,
) -> pl.DataFrame:
    """Read the chains one month at a time, keep their losses, and add K1 and the benchmarks.

    Args:
        settings: The run settings.
        root: The output folder.
        arms_seeds: Each arm mapped to its seeds.
        months: The test months.
        national: The output of `national_rows`.
        references: Whether to add K1 and experiment 778's benchmarks at every origin the arms use.

    Returns:
        The per-row losses of every system, with `iso_week`.
    """
    base = settings.base
    frames = []
    for month in months:
        frames += [
            chain_losses(
                settings=base,
                root=root,
                arm=arm,
                month=month,
                seed=seed,
                kind="test",
                national=national,
            )
            for arm, seeds in arms_seeds.items()
            for seed in seeds
        ]
        print(f"Read the chains of {month}.", flush=True)
    if references:
        for origin in sorted({settings.arm(name=arm).origin for arm in arms_seeds}):
            frames.append(
                k1_losses(settings=settings, origin=origin, months=months, national=national)
            )
            frames.append(
                benchmark_losses(settings=base, origin=origin, months=months, national=national)
            )
    return pl.concat(frames, how="diagonal_relaxed").with_columns(
        seed=pl.col("seed").cast(pl.Int64), iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )


def seed_maes(*, losses: pl.DataFrame, origin: str, system: str) -> dict[str, float | int]:
    """Return a system's MAE as the mean of its per-seed MAEs and as its seed-averaged median's.

    Args:
        losses: The per-row losses, with `MEDIAN_COLUMN`.
        origin: The origin.
        system: The system.

    Returns:
        `mean_of_seed_maes_mw`, `seed_averaged_median_mae_mw`, and `seeds`.
    """
    rows = losses.filter((pl.col("origin") == origin) & (pl.col("system") == system))
    per_seed = rows.group_by("seed").agg(mae=pl.col("ae").mean())
    averaged = rows.group_by("time").agg(
        median=pl.col(MEDIAN_COLUMN).mean(), actual=pl.col("actual_mw").first()
    )
    errors = (averaged["median"] - averaged["actual"]).abs().to_numpy()
    return {
        "mean_of_seed_maes_mw": float(per_seed["mae"].to_numpy().mean()),
        "seed_averaged_median_mae_mw": float(errors.mean()),
        "seeds": per_seed.height,
    }


def below(*, result: dict) -> bool:
    """Return whether a contrast's bootstrap and t upper bounds are both below zero."""
    return result["bootstrap_upper"] < 0 and result["t_upper"] < 0


def above(*, result: dict) -> bool:
    """Return whether a contrast's bootstrap and t lower bounds are both above zero."""
    return result["bootstrap_lower"] > 0 and result["t_lower"] > 0


def contains_zero(*, result: dict) -> bool:
    """Return whether a contrast is neither below nor above zero by both intervals."""
    return not below(result=result) and not above(result=result)


def verdict(*, c1: dict, c2: dict, plain: dict) -> VerdictType:
    """Map C1, C2, and the plain contrast to the pre-registered verdict.

    Args:
        c1: M against 0.98 times K1.
        c2: M against the placebo Q.
        plain: M against K1.

    Returns:
        The verdict.
    """
    if below(result=c1) and below(result=c2):
        return "supported"
    if not below(result=c1) and below(result=plain) and below(result=c2):
        return "small gain"
    if (below(result=c1) or below(result=plain)) and contains_zero(result=c2):
        return "partly supported"
    if above(result=plain):
        return "refuted"
    return "inconclusive"


def interim_against_m(*, losses: pl.DataFrame, origin: str, arms: list[str]) -> dict[str, dict]:
    """Return each arm against M at 95%, resampling ISO weeks, and print each contrast.

    Args:
        losses: The per-row losses.
        origin: The origin.
        arms: The arms besides M.

    Returns:
        Arm mapped to its contrast.
    """
    results = {}
    for arm in arms:
        result = contrast(
            losses=losses,
            origin=origin,
            treatment=arm,
            reference=MAIN_ARM,
            level=SECONDARY_LEVEL,
            block="iso_week",
        )
        results[arm] = result
        print_contrast(name=f"interim {arm}", result=result)
    return results


def score_screen(*, settings: MsaSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the screen months (interim) and write the advance decision."""
    months = list(settings.country.screen_months)
    arms = [*PLANNED_ARMS, *SCREEN_ONLY_ARMS]
    losses = gather(
        settings=settings,
        root=root,
        arms_seeds=dict.fromkeys(arms, settings.seeds),
        months=months,
        national=national,
        references=True,
    )
    table = metrics(rows=losses)
    origin = settings.arm(name=MAIN_ARM).origin
    mae = {(row["origin"], row["system"]): row["mae_mw"] for row in table.iter_rows(named=True)}
    ratio = mae[(origin, MAIN_ARM)] / mae[(origin, K1)]
    payload = {
        "interim": True,
        "months": months,
        "metrics": table.to_dicts(),
        "m_over_k1_mae": ratio,
        "limit": settings.screen_ratio_limit,
        "advance": ratio <= settings.screen_ratio_limit,
        "against_m": interim_against_m(
            losses=losses, origin=origin, arms=[arm for arm in arms if arm != MAIN_ARM]
        ),
    }
    print(table)
    print(f"Interim screen: M MAE / K1 MAE = {ratio:.3f}; advance = {payload['advance']}.")
    write_json(path=root / "scores" / "screen.json", payload=payload)


def score_controls(*, settings: MsaSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the calendar control against M on the screen months (interim), with its audit."""
    seeds = settings.control_seeds
    losses = gather(
        settings=settings,
        root=root,
        arms_seeds={MAIN_ARM: seeds} | dict.fromkeys(CONTROL_ARMS, seeds),
        months=list(settings.country.screen_months),
        national=national,
        references=False,
    )
    origin = settings.arm(name=MAIN_ARM).origin
    results = {}
    for control, result in interim_against_m(
        losses=losses, origin=origin, arms=list(CONTROL_ARMS)
    ).items():
        change = float(result["treatment_mean"]) / float(result["reference_mean"]) - 1
        audit = abs(change) > AUDIT_SHARE
        results[control] = result | {"mae_change_share": change, "audit_trigger": audit}
        print(f"  {control}: MAE change {change:+.2%} against M; audit trigger: {audit}")
    write_json(
        path=root / "scores" / "controls.json",
        payload={"interim": True, "seeds": list(seeds), "controls": results},
    )


def score_final(*, settings: MsaSettings, root: Path, national: pl.DataFrame) -> None:
    """Score every development month: C1 to C3, the plain contrast, the verdict, and the slices."""
    months = list(settings.country.dev_months)
    losses = with_slices(
        losses=gather(
            settings=settings,
            root=root,
            arms_seeds=dict.fromkeys(PLANNED_ARMS, settings.seeds),
            months=months,
            national=national,
            references=True,
        ),
        national=national,
    )
    origin = settings.arm(name=MAIN_ARM).origin

    def planned(*, reference: str, factor: float = 1.0) -> dict[str, float | str | int]:
        return contrast(
            losses=losses,
            origin=origin,
            treatment=MAIN_ARM,
            reference=reference,
            level=CONTRAST_LEVEL,
            block="month",
            reference_factor=factor,
        )

    results = {
        "C1": planned(reference=K1, factor=C1_FACTOR),
        "C2": planned(reference="q"),
        "C3": planned(reference="k"),
        "plain_m_vs_k1": planned(reference=K1),
    }
    for name, result in results.items():
        print_contrast(name=name, result=result)
    maes = {
        system: seed_maes(losses=losses, origin=origin, system=system) for system in (K1, MAIN_ARM)
    }
    for system, pair in maes.items():
        print(
            f"{system} MAE: mean of {pair['seeds']} per-seed MAEs "
            f"{pair['mean_of_seed_maes_mw']:.0f} MW; seed-averaged median "
            f"{pair['seed_averaged_median_mae_mw']:.0f} MW",
            flush=True,
        )
    decision = verdict(c1=results["C1"], c2=results["C2"], plain=results["plain_m_vs_k1"])
    attention = below(result=results["C3"])
    print(f"Verdict: {decision}; attention credited by C3: {attention}", flush=True)
    out = root / "scores"
    slices = slice_table(settings=settings.base, losses=losses)
    slices.write_parquet(out / "slices.parquet")
    temperature_deciles(losses=losses).write_parquet(out / "temperature_deciles.parquet")
    losses.write_parquet(out / "rows.parquet")
    print(slices.filter(pl.col("slice") == "all"))
    write_json(
        path=out / "final.json",
        payload={
            "months": months,
            "level_pct": CONTRAST_LEVEL,
            "contrasts": results,
            "maes": maes,
        },
    )
    write_json(
        path=out / "verdict.json",
        payload={
            "verdict": decision,
            "attention_credited": attention,
            "C1": results["C1"],
            "C2": results["C2"],
            "C3": results["C3"],
            "plain_m_vs_k1": results["plain_m_vs_k1"],
        },
    )


def score_ablation(
    *, settings: MsaSettings, root: Path, national: pl.DataFrame, ablation_arm: str
) -> None:
    """Score the ablation arm against M on the four scopes of experiment 779's ablation.

    Args:
        settings: The run settings.
        root: The output folder.
        national: The output of `national_rows`.
        ablation_arm: The ablation arm that ran.
    """
    losses = with_slices(
        losses=gather(
            settings=settings,
            root=root,
            arms_seeds=dict.fromkeys((MAIN_ARM, ablation_arm), settings.seeds),
            months=list(settings.base.ablation_months),
            national=national,
            references=False,
        ),
        national=national,
    )
    origin = settings.arm(name=MAIN_ARM).origin
    results: dict[str, dict] = {}
    for scope, mask in ablation_scopes(settings=settings.base, losses=losses).items():
        result = contrast(
            losses=losses.filter(mask),
            origin=origin,
            treatment=ablation_arm,
            reference=MAIN_ARM,
            level=SECONDARY_LEVEL,
            block="iso_week",
        )
        results[scope] = result | {"scope": scope}
        print_contrast(name=f"ablation {ablation_arm} {scope}", result=result)
    write_json(
        path=root / "scores" / "ablation.json",
        payload={"arm": ablation_arm, "contrasts": results},
    )


def score_validation(*, settings: MsaSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the smoke chains' held-out rows (every arm against M) and count K1's rows."""
    base = settings.base
    month = settings.country.screen_months[0]
    arms = [
        arm.name
        for arm in settings.arms
        if (chain_dir(root=root, arm=arm.name, month=month, seed=0) / "done.json").exists()
    ]
    if MAIN_ARM not in arms:
        msg = f"no finished smoke chain of {MAIN_ARM} for {month} under {root}"
        raise FileNotFoundError(msg)
    frames = [
        chain_losses(
            settings=base, root=root, arm=arm, month=month, seed=0, kind="val", national=national
        )
        for arm in arms
    ]
    losses = with_slices(
        losses=pl.concat(frames, how="diagonal_relaxed").with_columns(
            seed=pl.col("seed").cast(pl.Int64),
            iso_week=pl.col("local_date").dt.strftime("%G-W%V"),
        ),
        national=national,
    )
    origin = settings.arm(name=MAIN_ARM).origin
    results = interim_against_m(
        losses=losses, origin=origin, arms=[arm for arm in arms if arm != MAIN_ARM]
    )
    reference_rows = {
        name: read_predictions(
            experiment_id=settings.reference_experiment_id,
            name=name,
            row_set_id=row_set_id(origin=origin_name),
        ).height
        for origin_name, name in settings.reference_names
    }
    benchmark_rows = {
        f"{stored}-{origin}": read_predictions(
            experiment_id=base.benchmark_experiment_id,
            name=f"{stored}-{origin}",
            row_set_id=row_set_id(origin=origin),
        ).height
        for stored in base.benchmarks.values()
    }
    print(f"K1 sets readable (rows only, not scored): {reference_rows}")
    print(f"Benchmark sets readable (rows only, not scored): {benchmark_rows}")
    out = root / "scores"
    slices = slice_table(settings=base, losses=losses)
    slices.write_parquet(out / "slices.parquet")
    losses.write_parquet(out / "rows.parquet")
    print(slices.filter(pl.col("slice") == "all"))
    write_json(
        path=out / "validation.json",
        payload={
            "month": month,
            "arms": arms,
            "contrasts": results,
            "k1_rows": reference_rows,
            "benchmark_rows": benchmark_rows,
        },
    )


def export(*, settings: MsaSettings, root: Path) -> None:
    """Write M's, Q's, and K's national test quantiles as prediction sets of this experiment."""
    country = settings.country
    for arm in EXPORT_ARMS:
        origin = settings.arm(name=arm).origin
        frames = [
            pl.scan_parquet(
                chain_dir(root=root, arm=arm, month=month, seed=seed) / "predictions.parquet"
            )
            .filter(
                (pl.col("series_id") == country.national_series_id) & (pl.col("row_kind") == "test")
            )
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
            .with_columns(
                quantile=pl.col("column")
                .replace_strict(dict(zip(QUANTILE_COLUMNS, QUANTILE_LEVELS, strict=True)))
                .cast(pl.Float64)
            )
            .drop("column")
            .sort("seed", "valid_time", "quantile")
        )
        path = write_predictions(
            experiment_id=settings.experiment_id,
            name=f"{arm}-{origin}",
            frame=long,
            kind="quantiles",
            row_set_id=row_set_id(origin=origin),
        )
        print(f"Wrote {path} ({long.height} rows).")


SCORERS: Final[dict[str, Callable[..., None]]] = {
    "screen": score_screen,
    "controls": score_controls,
    "final": score_final,
}


def main() -> None:
    """Run one scoring mode, or the validation scoring of a smoke run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=MODES, default="final")
    parser.add_argument(
        "--ablation-arm", default=None, help="the ablation arm; 779's ranking by default"
    )
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    national = national_rows(settings=settings.base, sealed=args.sealed)
    if args.smoke:
        score_validation(settings=settings, root=root, national=national)
        return
    months = {
        "screen": settings.country.screen_months,
        "controls": settings.country.screen_months,
        "final": settings.country.dev_months,
        "export": settings.country.dev_months,
        "ablation": settings.base.ablation_months,
    }[args.mode]
    check_months(settings=settings, months=list(months), sealed=args.sealed)
    if args.mode == "export":
        export(settings=settings, root=root)
    elif args.mode == "ablation":
        score_ablation(
            settings=settings,
            root=root,
            national=national,
            ablation_arm=args.ablation_arm or ranked_ablation_arm(),
        )
    else:
        SCORERS[args.mode](settings=settings, root=root, national=national)


if __name__ == "__main__":
    main()
