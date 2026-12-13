"""Experiment 801: score the chains of M, Q, and K against experiment 799's K1 and the benchmarks.

A scored row is one national hour that experiment 793 scores at the 09:00 UTC origin, in a
development month (`e00799_score.scored_national_rows`). The scorer reads the chains of one test
month at a time, turns each chain's forecasts into per-row losses, and keeps only those losses, so
its memory grows with the row count and not with the chains' files. Every system must forecast
every scored row of the months it is scored on: a missing chain or a missing row stops the scorer.

**K1 is read from experiment 799's chains and nothing is written to experiment 799's folder.** The
chains of arm `k1` sit under `chains/k1/<month>/s<seed>` of `reference_root()`, in the layout this
experiment's chains also use, so `e00799_score.read_chain` reads both. A contrast pairs seed `s` of
the treatment with seed `s` of K1. The benchmarks (`gk`, `neso`, `neso_debiased`, `last_week`,
`climatology`) are medians, repeated once per seed.

Each row's losses, the 11-quantile score, the tail pinball losses and coverages, the metrics (MAE,
MAPE, normalised MAE, mean error), the slices (including summer, 24 December to 1 January, and days
below 0 degrees Celsius), and the temperature deciles are experiment 799's.

Modes (`--mode`):

- `screen`: the four screen months, interim. M advances to the main phase unless M's MAE is more
  than `SCREEN_RATIO_LIMIT` (1.2) times K1's, or more than 5% of stage A's chains failed or did not
  finish. A chain without `done.json` is left out of the metrics and counted as failed, so a
  permanently failed chain never stops the scorer, and K1's chains are always required. Q and K
  against M, with 95% intervals resampling ISO weeks, are also interim, and read only the months in
  which both arms finished every seed (`paired_chains`). Writes `scores/screen.json`, whose
  `advance` the launcher reads.
- `final`: every development month. The planned contrasts at 98.33% (Bonferroni across three),
  from 20,000 resamples of whole target months (`studies.bootstrap`), each with a t interval at the
  same level over the monthly mean differences and with experiment 799's two sensitivity
  resamplings (months within season, and moving blocks of 3 months), stored as `season_lower`,
  `season_upper`, `block3_lower`, and `block3_upper`:
    - C1, which sets the verdict with C2: M's absolute error minus 0.98 times K1's;
    - C2: M against the placebo Q;
    - C3: M against the read-out without attention K, which credits the attention only when its
      upper bound is below zero;
    - the plain contrast, M against K1 (factor 1.0), beside C1.

  C2 and C3 need the chains of Q and K on every development month, which only the approved
  comparison phase runs. Without them the two contrasts are `pending` and the verdict is at most
  `partly supported` (see `verdict`). Writes `scores/final.json`, `scores/verdict.json`, the slice
  and decile tables, the regional table, and `scores/rows.parquet`.

The verdict, with the bootstrap and t bounds agreeing in every branch (`verdict`): `supported` if
C1's and C2's upper bounds are below zero; `small gain` if C1's upper bound is not below zero and
the plain contrast's and C2's upper bounds are below zero; `partly supported` if C1's or the plain
contrast's upper bound is below zero and C2 contains zero or is pending; `refuted` if the plain
contrast's lower bound is above zero; otherwise `inconclusive`.

`--smoke` scores the held-out validation rows of the smoke chains instead, never reads a chain's
test rows (the `test` rows of a smoke chain are validation rows too), requires every validation row
that falls on a scored hour to join, and only counts K1's and the benchmarks' rows.
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl
from e00799_gate import chain_dir, failure_path
from e00799_score import (
    BENCHMARK_COLUMNS,
    MEDIAN_COLUMN,
    benchmark_losses,
    contrast,
    metrics,
    print_contrast,
    quantile_losses,
    read_chain,
    regional_chain_losses,
    regional_table,
    require_joined_rows,
    scored_national_rows,
    slice_table,
    temperature_deciles,
    write_json,
)
from e00799_settings import NATIONAL_SERIES_ID, SECONDARY_LEVEL
from e00799_world import source_dir
from e00801_gate import (
    EXIT_GATE,
    add_common_arguments,
    check_months,
    foreign_chains,
    gate_or_smoke,
    reference_root,
)
from e00801_settings import (
    C1_FACTOR,
    CONTRAST_LEVEL,
    MAIN_ARM,
    SCREEN_FAILED_CHAIN_SHARE,
    SCREEN_RATIO_LIMIT,
    SETTINGS_BY_NAME,
    MsaSettings,
    plan_jobs,
)

ModeType = Literal["screen", "final"]
MODES: Final[tuple[ModeType, ...]] = ("screen", "final")
K1: Final[str] = "k1"
"""The system name of experiment 799's K1, in the loss frames and in 799's chain folders."""
ORIGIN: Final[str] = "09utc"
"""The one forecast origin of every system."""
VerdictType = Literal["supported", "small gain", "partly supported", "refuted", "inconclusive"]
PENDING: Final[dict[str, str]] = {"pending": "the chains of Q and K on every development month"}
"""What C2 and C3 hold while the comparison phase has not run."""
PENDING_CHAINS: Final[dict[str, str]] = {"pending": "a month and seed finished by both arms"}
"""What an interim contrast holds when the two arms share no finished chain."""


def chain_losses(
    *,
    settings: MsaSettings,
    root: Path,
    arm: str,
    month: str,
    seed: int,
    kind: Literal["test", "val"],
    rows: pl.DataFrame,
) -> pl.DataFrame:
    """Return one chain's national forecasts of one kind on the scored rows, with their losses.

    Args:
        settings: The run settings.
        root: The output folder holding `chains/` (experiment 799's for arm `k1`).
        arm: The arm, or `k1`.
        month: The fold's test month.
        seed: The seed.
        kind: `test` (the scored hours of the month) or `val` (the last step's held-out rows).
        rows: The output of `scored_national_rows`.

    Returns:
        Columns `origin`, `system`, `seed`, `time`, `local_date`, `month`, `actual_mw`, the
        quantiles, the slice columns, and the losses.

    Raises:
        RuntimeError: If a test chain misses a scored hour of its month.
    """
    national = (
        read_chain(settings=settings.base, root=root, arm=arm, month=month, seed=seed, kind=kind)
        .filter(pl.col("series_id") == NATIONAL_SERIES_ID)
        .drop("series_id", "target_mw", "local_date")
    )
    if kind == "test":
        joined = rows.filter(pl.col("month") == month).join(national, on="time", how="left")
        missing = joined[MEDIAN_COLUMN].null_count()
        if missing:
            msg = f"chain {arm} {month} s{seed} misses {missing} scored hours of {month}"
            raise RuntimeError(msg)
    else:
        joined = rows.join(national, on="time", how="inner")
    return quantile_losses(frame=joined.drop(*BENCHMARK_COLUMNS.values())).with_columns(
        origin=pl.lit(ORIGIN), system=pl.lit(arm), seed=pl.lit(seed, dtype=pl.Int64)
    )


def gather(
    *,
    settings: MsaSettings,
    root: Path,
    arms_seeds: dict[str, tuple[int, ...]],
    months: list[str],
    source: Path,
    benchmarks: bool,
    regional: bool = False,
    skip_unfinished: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the chains one month at a time, keep their losses, and add K1 and the benchmarks.

    Args:
        settings: The run settings.
        root: The output folder.
        arms_seeds: Each arm of this experiment mapped to its seeds.
        months: The test months, in order.
        source: Experiment 793's data folder.
        benchmarks: Whether to add K1 (read from experiment 799's folder) and the benchmarks.
        regional: Whether to read the GSP groups' forecasts of M and K1 too.
        skip_unfinished: Whether to leave out a chain of this experiment that has no `done.json`
            (it failed or has not run), instead of raising. The screen scorer sets it, because
            the futility gate counts such chains. K1's chains are always required.

    Returns:
        The national per-row losses of every system, with `iso_week`, and the GSP groups' per-row
        losses (empty without `regional`).
    """
    rows = scored_national_rows(source=source, origin=ORIGIN, months=months)
    sf = (
        pl.read_parquet(source / "tables" / "regional_hourly.parquet")
        .select(series_id="gsp_group", time="time", actual_mw="sf_mw")
        .drop_nulls("actual_mw")
    )
    reads = [(arm, root, seeds) for arm, seeds in arms_seeds.items()]
    if benchmarks:
        reads.append((K1, reference_root(), settings.seeds))
    national_frames: list[pl.DataFrame] = []
    regional_frames: list[pl.DataFrame] = []
    for month in months:
        for arm, folder, seeds in reads:
            for seed in seeds:
                if (
                    skip_unfinished
                    and arm != K1
                    and not (
                        chain_dir(root=folder, arm=arm, month=month, seed=seed) / "done.json"
                    ).exists()
                ):
                    print(f"Skipped the unfinished chain {arm} {month} s{seed}.", flush=True)
                    continue
                national_frames.append(
                    chain_losses(
                        settings=settings,
                        root=folder,
                        arm=arm,
                        month=month,
                        seed=seed,
                        kind="test",
                        rows=rows,
                    )
                )
                if regional and arm in {MAIN_ARM, K1}:
                    regional_frames.append(
                        regional_chain_losses(
                            settings=settings.base,
                            root=folder,
                            arm=arm,
                            month=month,
                            seed=seed,
                            scored_hours=rows,
                            sf=sf,
                        )
                    )
        print(f"Read the chains of {month}.", flush=True)
    if benchmarks:
        national_frames.append(
            benchmark_losses(rows=rows, origin=ORIGIN, systems=list(BENCHMARK_COLUMNS))
        )
    national = pl.concat(national_frames, how="diagonal_relaxed").with_columns(
        iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )
    regional_losses = (
        pl.concat(regional_frames, how="diagonal_relaxed") if regional_frames else pl.DataFrame()
    )
    return national, regional_losses


def seed_maes(*, losses: pl.DataFrame, system: str) -> dict[str, float | int]:
    """Return a system's MAE as the mean of its per-seed MAEs and as its seed-averaged median's.

    Args:
        losses: The per-row losses, with `MEDIAN_COLUMN`.
        system: The system.

    Returns:
        `mean_of_seed_maes_mw`, `seed_averaged_median_mae_mw`, and `seeds`.
    """
    rows = losses.filter((pl.col("origin") == ORIGIN) & (pl.col("system") == system))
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


def below(*, result: dict[str, Any]) -> bool:
    """Return whether a contrast's bootstrap and t upper bounds are both below zero."""
    return result["bootstrap_upper"] < 0 and result["t_upper"] < 0


def above(*, result: dict[str, Any]) -> bool:
    """Return whether a contrast's bootstrap and t lower bounds are both above zero."""
    return result["bootstrap_lower"] > 0 and result["t_lower"] > 0


def pending(*, result: dict[str, Any] | None) -> bool:
    """Return whether a contrast has not been computed."""
    return result is None or "pending" in result


def contains_zero(*, result: dict[str, Any]) -> bool:
    """Return whether a contrast is neither below nor above zero by both intervals."""
    return not below(result=result) and not above(result=result)


def verdict(*, c1: dict[str, Any], c2: dict[str, Any] | None, plain: dict[str, Any]) -> VerdictType:
    """Map C1, C2, and the plain contrast to the pre-registered verdict.

    Without C2 (the placebo Q has not run on every development month) the verdict cannot be
    `supported` or `small gain`, because both name C2.

    Args:
        c1: M against 0.98 times K1.
        c2: M against the placebo Q, or None or a pending record.
        plain: M against K1.

    Returns:
        The verdict.
    """
    known = not pending(result=c2)
    if known and c2 is not None:
        if below(result=c1) and below(result=c2):
            return "supported"
        if not below(result=c1) and below(result=plain) and below(result=c2):
            return "small gain"
    placebo_open = not known or (c2 is not None and contains_zero(result=c2))
    if (below(result=c1) or below(result=plain)) and placebo_open:
        return "partly supported"
    if above(result=plain):
        return "refuted"
    return "inconclusive"


def screen_failures(*, settings: MsaSettings, root: Path) -> tuple[int, int]:
    """Return how many of stage A's chains failed or are unfinished, and how many there are.

    Args:
        settings: The run settings.
        root: The output folder.

    Returns:
        The failed count and the total.
    """
    jobs = plan_jobs(settings=settings, phase="screen")
    failed = sum(
        1
        for job in jobs
        if failure_path(root=root, arm=job.arm, month=job.month, seed=job.seed).exists()
        or not (
            chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
        ).exists()
    )
    return failed, len(jobs)


def futility_gate(
    *, m_mae_mw: float | None, k1_mae_mw: float, failed_chains: int, total_chains: int
) -> dict[str, Any]:
    """Decide whether stage B may start: M must be near K1, and few chains may fail.

    Args:
        m_mae_mw: M's mean MAE over the screen months, MW, or None if no chain of M finished.
        k1_mae_mw: K1's mean MAE over the same months, MW.
        failed_chains: Stage A's chains that failed or did not finish.
        total_chains: Stage A's chains.

    Returns:
        `advance`, `reasons`, `m_over_k1_mae` (None where no chain of M finished), and
        `failed_share`.
    """
    ratio = None if m_mae_mw is None else m_mae_mw / k1_mae_mw
    share = failed_chains / total_chains if total_chains else 1.0
    reasons = []
    if m_mae_mw is None:
        reasons.append("no chain of M finished on the screen months")
    elif ratio is not None and ratio > SCREEN_RATIO_LIMIT:
        reasons.append(
            f"M's screen MAE is {ratio:.3f} times K1's, above the limit {SCREEN_RATIO_LIMIT}"
        )
    if share > SCREEN_FAILED_CHAIN_SHARE:
        reasons.append(
            f"{failed_chains} of {total_chains} chains failed ({share:.1%}, above "
            f"{SCREEN_FAILED_CHAIN_SHARE:.0%})"
        )
    return {
        "advance": not reasons,
        "reasons": reasons,
        "m_over_k1_mae": ratio,
        "failed_share": share,
    }


def paired_chains(*, losses: pl.DataFrame, treatment: str, reference: str) -> pl.DataFrame:
    """Return the two systems' rows of the months in which every seed finished on both sides.

    A contrast pairs seed `s` of month `m` of one system with the same seed and month of the other,
    and `studies.bootstrap` stacks the seeds, so every seed needs the same months. A month in
    which a chain failed on either side leaves out, and the interim contrast reads the other months.

    Args:
        losses: The per-row losses.
        treatment: The treatment system.
        reference: The reference system.

    Returns:
        The rows of both systems in the months where both finished every seed.
    """
    both = losses.filter(pl.col("system").is_in([treatment, reference]))
    n_seeds = both["seed"].n_unique()
    complete = (
        both.group_by("system", "month")
        .agg(seeds=pl.col("seed").n_unique())
        .filter(pl.col("seeds") == n_seeds)
        .group_by("month")
        .agg(systems=pl.col("system").n_unique())
        .filter(pl.col("systems") == 2)
    )
    return both.join(complete.select("month"), on="month", how="semi")


def interim_against_m(*, losses: pl.DataFrame, arms: list[str]) -> dict[str, dict[str, Any]]:
    """Return each arm against M at 95%, resampling ISO weeks, and print each contrast.

    Args:
        losses: The per-row losses.
        arms: The arms besides M.

    Returns:
        Arm mapped to its contrast.
    """
    results = {}
    for arm in arms:
        shared = paired_chains(losses=losses, treatment=arm, reference=MAIN_ARM)
        if shared.is_empty():
            results[arm] = dict(PENDING_CHAINS)
            print(f"interim {arm}: no month and seed has a finished chain of both {arm} and M.")
            continue
        result = contrast(
            losses=shared,
            origin=ORIGIN,
            treatment=arm,
            reference=MAIN_ARM,
            level=SECONDARY_LEVEL,
            block="iso_week",
        )
        results[arm] = result
        print_contrast(name=f"interim {arm}", result=result)
    return results


def score_screen(*, settings: MsaSettings, root: Path, source: Path) -> None:
    """Score the screen months (interim) and write the futility gate's decision."""
    months = list(settings.base.country.screen_months)
    arms = [arm.name for arm in settings.arms]
    losses, _ = gather(
        settings=settings,
        root=root,
        arms_seeds=dict.fromkeys(arms, settings.seeds),
        months=months,
        source=source,
        benchmarks=True,
        skip_unfinished=True,
    )
    table = metrics(rows=losses)
    mae = {row["system"]: row["mae_mw"] for row in table.iter_rows(named=True)}
    failed, total = screen_failures(settings=settings, root=root)
    decision = futility_gate(
        m_mae_mw=mae.get(MAIN_ARM), k1_mae_mw=mae[K1], failed_chains=failed, total_chains=total
    )
    payload = {
        "interim": True,
        "months": months,
        "metrics": table.to_dicts(),
        "limit": SCREEN_RATIO_LIMIT,
        "failed_chains": failed,
        "total_chains": total,
        **decision,
        "against_m": interim_against_m(
            losses=losses, arms=[arm for arm in arms if arm != MAIN_ARM]
        ),
    }
    print(table)
    ratio = decision["m_over_k1_mae"]
    print(
        f"Interim screen: M MAE / K1 MAE = {'n/a' if ratio is None else f'{ratio:.3f}'}; "
        f"advance = {decision['advance']}; {decision['reasons']}"
    )
    write_json(path=root / "scores" / "screen.json", payload=payload)


def comparison_arms_ready(*, settings: MsaSettings, root: Path, months: list[str]) -> bool:
    """Return whether Q and K finished on every month and seed.

    Args:
        settings: The run settings.
        root: The output folder.
        months: The months scored.

    Returns:
        True if every chain of arms `q` and `k` has a `done.json`.
    """
    return all(
        (chain_dir(root=root, arm=arm, month=month, seed=seed) / "done.json").exists()
        for arm in ("q", "k")
        for month in months
        for seed in settings.seeds
    )


def score_final(*, settings: MsaSettings, root: Path, source: Path) -> None:
    """Score every development month: C1 to C3, the plain contrast, the verdict, and the slices."""
    months = list(settings.base.country.dev_months)
    comparison = comparison_arms_ready(settings=settings, root=root, months=months)
    arms = [arm.name for arm in settings.arms] if comparison else [MAIN_ARM]
    if not comparison:
        print("Q and K have not finished on every development month: C2 and C3 are pending.")
    national, regional = gather(
        settings=settings,
        root=root,
        arms_seeds=dict.fromkeys(arms, settings.seeds),
        months=months,
        source=source,
        benchmarks=True,
        regional=True,
    )

    def planned(*, reference: str, factor: float = 1.0) -> dict[str, Any]:
        return contrast(
            losses=national,
            origin=ORIGIN,
            treatment=MAIN_ARM,
            reference=reference,
            level=CONTRAST_LEVEL,
            block="month",
            reference_factor=factor,
            sensitivities=True,
        )

    results: dict[str, dict[str, Any]] = {
        "C1": planned(reference=K1, factor=C1_FACTOR),
        "C2": planned(reference="q") if comparison else dict(PENDING),
        "C3": planned(reference="k") if comparison else dict(PENDING),
        "plain_m_vs_k1": planned(reference=K1),
    }
    for name, result in results.items():
        if "pending" in result:
            print(f"{name}: pending, needs {result['pending']}", flush=True)
        else:
            print_contrast(name=name, result=result)
    maes = {system: seed_maes(losses=national, system=system) for system in (K1, MAIN_ARM)}
    for system, pair in maes.items():
        print(
            f"{system} MAE: mean of {pair['seeds']} per-seed MAEs "
            f"{pair['mean_of_seed_maes_mw']:.0f} MW; seed-averaged median "
            f"{pair['seed_averaged_median_mae_mw']:.0f} MW",
            flush=True,
        )
    decision = verdict(c1=results["C1"], c2=results["C2"], plain=results["plain_m_vs_k1"])
    attention = None if pending(result=results["C3"]) else below(result=results["C3"])
    print(f"Verdict: {decision}; attention credited by C3: {attention}", flush=True)
    out = root / "scores"
    slices = slice_table(losses=national)
    slices.write_parquet(out / "slices.parquet")
    temperature_deciles(losses=national).write_parquet(out / "temperature_deciles.parquet")
    regional_table(losses=regional).write_parquet(out / "regional.parquet")
    national.write_parquet(out / "rows.parquet")
    print(slices.filter(pl.col("slice") == "all"))
    write_json(
        path=out / "final.json",
        payload={
            "months": months,
            "level_pct": CONTRAST_LEVEL,
            "comparison_ran": comparison,
            "contrasts": results,
            "maes": maes,
        },
    )
    write_json(
        path=out / "verdict.json",
        payload={"verdict": decision, "attention_credited": attention, **results},
    )


def score_validation(*, settings: MsaSettings, root: Path, source: Path) -> None:
    """Score the smoke chains' held-out rows (every arm against M) and count K1's rows.

    Args:
        settings: The run settings.
        root: The smoke folder.
        source: Experiment 793's data folder.

    Raises:
        FileNotFoundError: If no smoke chain of M finished.
        RuntimeError: If a join is empty.
    """
    month = settings.base.country.screen_months[0]
    arms = [
        arm.name
        for arm in settings.arms
        if (chain_dir(root=root, arm=arm.name, month=month, seed=0) / "done.json").exists()
    ]
    if MAIN_ARM not in arms:
        msg = f"no finished smoke chain of {MAIN_ARM} for {month} under {root}"
        raise FileNotFoundError(msg)
    rows = scored_national_rows(
        source=source, origin=ORIGIN, months=list(settings.base.country.dev_months)
    )
    frames = []
    scored_times = rows["time"]
    for arm in arms:
        forecasts = read_chain(
            settings=settings.base, root=root, arm=arm, month=month, seed=0, kind="val"
        )
        frame = chain_losses(
            settings=settings, root=root, arm=arm, month=month, seed=0, kind="val", rows=rows
        )
        require_joined_rows(
            joined=frame.height,
            expected=forecasts.filter(
                (pl.col("series_id") == NATIONAL_SERIES_ID) & pl.col("time").is_in(scored_times)
            ).height,
            label=f"validation {arm}",
        )
        frames.append(frame)
    losses = pl.concat(frames, how="diagonal_relaxed").with_columns(
        iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )
    print(metrics(rows=losses))
    results = interim_against_m(losses=losses, arms=[arm for arm in arms if arm != MAIN_ARM])
    k1_rows = (
        pl.scan_parquet(
            chain_dir(root=reference_root(), arm=K1, month=month, seed=0) / "predictions.parquet"
        )
        .filter(pl.col("row_kind") == "test")
        .select(pl.len())
        .collect()
        .item()
    )
    print(f"K1's chain of {month} is readable ({k1_rows} test rows counted, not scored).")
    write_json(
        path=root / "scores" / "validation.json",
        payload={
            "month": month,
            "arms": arms,
            "benchmark_rows": rows.height,
            "k1_test_rows_counted": k1_rows,
            "validation_rows_per_arm": {str(frame["system"][0]): frame.height for frame in frames},
            "contrasts": results,
        },
    )


SCORERS: Final[dict[str, Callable[..., None]]] = {"screen": score_screen, "final": score_final}


def main() -> None:
    """Run one scoring mode, or the validation scoring of a smoke run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=MODES, default="final")
    parser.add_argument(
        "--accept-fingerprint",
        action="append",
        default=[],
        help="a code fingerprint of finished chains the scorer may read besides the current one",
    )
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    foreign = foreign_chains(root=root, accepted=frozenset(args.accept_fingerprint))
    if foreign:
        print(
            f"Refused: {len(foreign)} chains finished under other code, e.g. "
            f"{dict(list(foreign.items())[:3])}; rerun them or pass --accept-fingerprint <sha>.",
            file=sys.stderr,
        )
        sys.exit(EXIT_GATE)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    source = source_dir(settings=settings.base)
    if args.smoke:
        score_validation(settings=settings, root=root, source=source)
        return
    months = {
        "screen": settings.base.country.screen_months,
        "final": settings.base.country.dev_months,
    }[args.mode]
    check_months(settings=settings, months=list(months), sealed=args.sealed)
    SCORERS[args.mode](settings=settings, root=root, source=source)


if __name__ == "__main__":
    main()
