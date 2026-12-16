"""Experiment 802: score the oracle arms against K1 and NESO, one fold at a time.

Every loss, benchmark, and contrast function is experiment 799's (`e00799_score`). This script
reads K1, `K1-L`, and the benchmarks from experiment 799's folder (`gather` with 799's settings and
root) and the oracle arms from experiment 802's folder (`gather` with 802's settings), then joins
the two loss tables. A scored row is one hour that experiment 793 scores at the 09:00 UTC origin.
Every system must forecast every scored row of the months it is scored on, or the scorer stops.

Modes (`--mode`):

- `screen`: the four screen months, interim. The gate advances to stage B unless more than 5% of
  stage A's chains failed, the positive control fails (pooled over the four months, and in April
  and July singly, `K1-O`'s MAE over the daylight hours 08:00 to 17:59 UTC must be below K1's), or
  the placebo `K1-Op` moves K1's MAE by more than 5%. Writes `scores/screen.json`.
- `final`: every development month. The three planned contrasts at 98.33% (Bonferroni across 3),
  each from 20,000 resamples of whole target months and a t interval over the monthly mean
  differences: C1 `K1-O` minus K1, C2 `K1-O` minus NESO's 09:00 UTC forecast, C3 `K1-Ns` minus K1.
  The verdict reads C1 in MW against two lines fixed in the plan (`verdict`). The share of the gap
  that the oracle closes is printed for the national row, with the two measured gaps.

The slices are experiment 799's with two added: the daylight hours, and the sunniest tenth of days
(the top tenth of each calendar month by PV_Live's national energy on the local day).

`--smoke` reads the held-out validation rows of the smoke chains instead, and never reads a test
month.
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00799_score import (
    BENCHMARK_COLUMNS,
    gather,
    metrics,
    national_chain_losses,
    print_contrast,
    read_chain,
    regional_table,
    require_joined_rows,
    scored_national_rows,
    slice_masks,
    write_json,
)
from e00799_score import contrast as paired_contrast
from e00799_settings import GB_799, NATIONAL_SERIES_ID, StageType
from e00799_world import source_dir
from e00802_gate import (
    EXIT_GATE,
    add_common_arguments,
    chain_dir,
    check_months,
    code_fingerprint,
    failure_path,
    foreign_chains,
    gate_or_smoke,
    reference_dir,
)
from e00802_inputs import pv_live_hourly
from e00802_settings import (
    CONTRAST_LEVEL,
    DAYLIGHT_UTC_HOURS,
    FAILED_CHAIN_SHARE,
    GAP_MW,
    NESO_SOLAR_ARM,
    ORACLE_ARM,
    PLACEBO_ARM,
    PLACEBO_AUDIT_SHARE,
    POSITIVE_CONTROL_MONTHS,
    REFERENCE_ARM,
    REFUTED_ABOVE_MW,
    SETTINGS_802,
    SETTINGS_BY_NAME,
    SUNNY_DAY_SHARE,
    SUPPORTED_BELOW_MW,
    plan_jobs,
)

LEVEL_95: Final[float] = 95.0
"""The coverage of the interim placebo interval, in percent."""
LONDON: Final[str] = "Europe/London"
LEVEL_FOLLOWING: Final[str] = "k1-l"


def sunny_days(*, share: float = SUNNY_DAY_SHARE) -> pl.DataFrame:
    """Return, per local date, whether the day is among the sunniest tenth of its calendar month.

    The ranking is by PV_Live's national energy on the local day, so a sunny day is sunny whatever
    the season.

    Args:
        share: The share of each month's days that counts as sunny.

    Returns:
        Columns `local_date` and `sunny_day`.
    """
    national = (
        pv_live_hourly()
        .filter(pl.col("series_id") == NATIONAL_SERIES_ID)
        .with_columns(
            local_date=pl.col("time")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(LONDON)
            .dt.date()
        )
        .group_by("local_date")
        .agg(energy_mwh=pl.col("pv_live_generation_mw").sum(), hours=pl.len())
        .filter(pl.col("hours") >= 23)
    )
    return (
        national.with_columns(
            year=pl.col("local_date").dt.year(), month=pl.col("local_date").dt.month()
        )
        .with_columns(
            limit=pl.col("energy_mwh").quantile(1.0 - share).over("year", "month"),
        )
        .select("local_date", sunny_day=pl.col("energy_mwh") >= pl.col("limit"))
    )


def extra_masks() -> dict[str, pl.Expr]:
    """Return the two slices experiment 802 adds to experiment 799's."""
    return {
        "daylight_hours": pl.col("utc_hour").is_in(DAYLIGHT_UTC_HOURS),
        "sunniest_tenth_of_days": pl.col("sunny_day").fill_null(value=False),
    }


def slice_table(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return `metrics` of every non-empty slice, experiment 799's and the two added.

    Args:
        losses: The national per-row losses, with `sunny_day` and `utc_hour`.

    Returns:
        One row per slice and system.
    """
    masks = slice_masks(rows=losses) | extra_masks()
    frames = [
        metrics(rows=part).with_columns(slice=pl.lit(name))
        for name, mask in masks.items()
        if (part := losses.filter(mask.fill_null(value=False))).height
    ]
    return pl.concat(frames, how="diagonal_relaxed")


def hour_table(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return each system's MAE and mean error by UTC hour of the target hour."""
    return (
        losses.group_by("system", "utc_hour")
        .agg(
            mae_mw=pl.col("ae").mean(),
            mean_error_mw=pl.col("error").mean(),
            actual_mw=pl.col("actual_mw").mean(),
            hours=pl.col("time").n_unique(),
        )
        .sort("system", "utc_hour")
    )


def load_losses(
    *, months: list[str], root: Path, source: Path, oracle_arms: list[str], level_following: bool
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the national and GSP-group losses of K1, the benchmarks, and the 802 arms.

    Args:
        months: The test months.
        root: Experiment 802's output folder.
        source: Experiment 793's data folder.
        oracle_arms: The 802 arms to read, each with every seed.
        level_following: Whether to add `K1-L` (it needs consecutive months).

    Returns:
        The national losses and the GSP-group losses, with `sunny_day`, `utc_hour`, and `iso_week`.
    """
    seeds = SETTINGS_802.seeds
    reference_national, reference_regional = gather(
        settings=GB_799,
        root=reference_dir(),
        arms_seeds={REFERENCE_ARM: GB_799.seeds},
        months=months,
        source=source,
        benchmark_systems=list(BENCHMARK_COLUMNS),
        level_following_arm=level_following,
        regional=True,
    )
    own_national, own_regional = gather(
        settings=SETTINGS_802,
        root=root,
        arms_seeds=dict.fromkeys(oracle_arms, seeds),
        months=months,
        source=source,
        benchmark_systems=[],
        regional=True,
    )
    national = pl.concat([reference_national, own_national], how="diagonal_relaxed")
    regional = pl.concat([reference_regional, own_regional], how="diagonal_relaxed")
    national = national.join(sunny_days(), on="local_date", how="left")
    return national, regional


def failed_chains(*, root: Path, phase: StageType = "A") -> tuple[int, int]:
    """Return how many of a stage's chains failed or are unfinished, and how many there are."""
    jobs = plan_jobs(settings=SETTINGS_802, phase=phase)
    failed = sum(
        1
        for job in jobs
        if failure_path(root=root, arm=job.arm, month=job.month, seed=job.seed).exists()
        or not (
            chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
        ).exists()
    )
    return failed, len(jobs)


def mae(*, losses: pl.DataFrame, system: str, months: list[str] | None = None) -> float:
    """Return one system's MAE over the rows, optionally of some months.

    Args:
        losses: The per-row losses.
        system: The system.
        months: Keep only these months, or all if None.

    Returns:
        The mean absolute error of the median, in MW.
    """
    rows = losses.filter(pl.col("system") == system)
    if months is not None:
        rows = rows.filter(pl.col("month").is_in(months))
    return float(rows.select(pl.col("ae").mean()).item())


def positive_control(*, losses: pl.DataFrame, months: list[str]) -> dict[str, Any]:
    """Check that the oracle beats K1 in the daylight hours of the screen months.

    Pooled over the screen months, and in April and July singly, `K1-O`'s daylight MAE must be below
    K1's. January has too little solar to require it.

    Args:
        losses: The national losses of the screen months.
        months: The screen months.

    Returns:
        Each daylight MAE, the differences, and whether the control passes.
    """
    daylight = losses.filter(pl.col("utc_hour").is_in(DAYLIGHT_UTC_HOURS))
    pooled = {system: mae(losses=daylight, system=system) for system in (REFERENCE_ARM, ORACLE_ARM)}
    by_month = {
        month: {
            system: mae(losses=daylight, system=system, months=[month])
            for system in (REFERENCE_ARM, ORACLE_ARM)
        }
        for month in months
    }
    passes = pooled[ORACLE_ARM] < pooled[REFERENCE_ARM] and all(
        by_month[month][ORACLE_ARM] < by_month[month][REFERENCE_ARM]
        for month in POSITIVE_CONTROL_MONTHS
    )
    return {
        "daylight_hours_utc": [DAYLIGHT_UTC_HOURS[0], DAYLIGHT_UTC_HOURS[-1]],
        "pooled_mae_mw": pooled,
        "by_month_mae_mw": by_month,
        "passes": passes,
    }


def placebo_check(*, losses: pl.DataFrame) -> dict[str, Any]:
    """Compare the placebo `K1-Op` with K1 on the screen months, paired over ISO weeks.

    Args:
        losses: The national losses of the screen months.

    Returns:
        The paired difference with its 95% interval, the share of K1's MAE it moves, and whether the
        share is within the audit limit.
    """
    result = paired_contrast(
        losses=losses,
        origin="09utc",
        treatment=PLACEBO_ARM,
        reference=REFERENCE_ARM,
        level=LEVEL_95,
        block="iso_week",
    )
    share = result["estimate"] / result["reference_mean"]
    result["share_of_k1_mae"] = share
    result["contains_zero"] = result["bootstrap_lower"] <= 0 <= result["bootstrap_upper"]
    result["within_audit_limit"] = abs(share) <= PLACEBO_AUDIT_SHARE
    return result


def score_screen(*, root: Path, source: Path) -> None:
    """Score the screen months (interim) and write the gate's decision."""
    months = list(SETTINGS_802.country.screen_months)
    national, _ = load_losses(
        months=months,
        root=root,
        source=source,
        oracle_arms=[ORACLE_ARM, NESO_SOLAR_ARM, PLACEBO_ARM],
        level_following=False,
    )
    table = metrics(rows=national)
    control = positive_control(losses=national, months=months)
    placebo = placebo_check(losses=national)
    failed, total = failed_chains(root=root)
    reasons = []
    if failed > FAILED_CHAIN_SHARE * total:
        reasons.append(f"{failed} of {total} chains failed, over {FAILED_CHAIN_SHARE:.0%}")
    if not control["passes"]:
        reasons.append("the positive control failed: the oracle does not beat K1 in daylight")
    if not placebo["within_audit_limit"]:
        reasons.append(f"the placebo moved K1's MAE by {placebo['share_of_k1_mae']:.1%}")
    payload = {
        "code_fingerprint": code_fingerprint(),
        "interim": True,
        "months": months,
        "metrics": table.to_dicts(),
        "positive_control": control,
        "placebo": placebo,
        "failed_chains": failed,
        "total_chains": total,
        "advance": not reasons,
        "reasons": reasons,
    }
    print(table)
    print(f"Interim screen: advance = {not reasons}; {reasons}")
    write_json(path=root / "scores" / "screen.json", payload=payload)


def verdict(*, c1: dict[str, Any]) -> str:
    """Map C1 to the pre-registered verdict, in MW.

    Args:
        c1: C1 (`K1-O` minus K1), whose bounds are in MW.

    Returns:
        `supported` if both upper bounds are below -51 MW; `refuted` if both lower bounds are above
        -20 MW; `partly supported` if neither holds and the point estimate lies from -51 to -20 MW;
        otherwise `inconclusive`.
    """
    if c1["bootstrap_upper"] < SUPPORTED_BELOW_MW and c1["t_upper"] < SUPPORTED_BELOW_MW:
        return "supported"
    if c1["bootstrap_lower"] > REFUTED_ABOVE_MW and c1["t_lower"] > REFUTED_ABOVE_MW:
        return "refuted"
    if SUPPORTED_BELOW_MW <= c1["estimate"] <= REFUTED_ABOVE_MW:
        return "partly supported"
    return "inconclusive"


def share_of_gap(*, c1: dict[str, Any], measured_gap_mw: float) -> dict[str, float]:
    """Return the share of the gap to NESO that the oracle closes, with C1's interval scaled.

    Args:
        c1: C1.
        measured_gap_mw: K1's mean MAE minus NESO's, on the scored rows.

    Returns:
        The share against the plan's fixed gap and against the measured gap, and the interval of
        the first.
    """
    return {
        "gap_mw_plan": GAP_MW,
        "gap_mw_measured": measured_gap_mw,
        "share_of_plan_gap": -c1["estimate"] / GAP_MW,
        "share_of_plan_gap_lower": -c1["bootstrap_upper"] / GAP_MW,
        "share_of_plan_gap_upper": -c1["bootstrap_lower"] / GAP_MW,
        "share_of_measured_gap": -c1["estimate"] / measured_gap_mw,
    }


def score_final(*, root: Path, source: Path) -> None:
    """Score every development month: C1 to C3, the verdict, the share, the slices, the hours."""
    months = list(SETTINGS_802.country.dev_months)
    national, regional = load_losses(
        months=months,
        root=root,
        source=source,
        oracle_arms=[ORACLE_ARM, NESO_SOLAR_ARM],
        level_following=True,
    )
    planned = {
        "C1": (ORACLE_ARM, REFERENCE_ARM),
        "C2": (ORACLE_ARM, "neso"),
        "C3": (NESO_SOLAR_ARM, REFERENCE_ARM),
    }
    descriptive = {
        "K1-Ns minus NESO": (NESO_SOLAR_ARM, "neso"),
        "K1 minus NESO": (REFERENCE_ARM, "neso"),
        "K1-O minus K1-L": (ORACLE_ARM, LEVEL_FOLLOWING),
    }
    results: dict[str, dict[str, Any]] = {}
    for name, (treatment, reference) in {**planned, **descriptive}.items():
        result = paired_contrast(
            losses=national,
            origin="09utc",
            treatment=treatment,
            reference=reference,
            level=CONTRAST_LEVEL,
            block="month",
            sensitivities=name in planned,
        )
        result["planned"] = name in planned
        results[name] = result
        print_contrast(name=name, result=result)
    daylight = national.filter(pl.col("utc_hour").is_in(DAYLIGHT_UTC_HOURS))
    results["C1_daylight"] = paired_contrast(
        losses=daylight,
        origin="09utc",
        treatment=ORACLE_ARM,
        reference=REFERENCE_ARM,
        level=CONTRAST_LEVEL,
        block="month",
    )
    print_contrast(name="C1_daylight", result=results["C1_daylight"])
    decision = verdict(c1=results["C1"])
    share = share_of_gap(c1=results["C1"], measured_gap_mw=results["K1 minus NESO"]["estimate"])
    share["c1_daylight_share_of_k1_daylight_mae"] = (
        results["C1_daylight"]["estimate"] / results["C1_daylight"]["reference_mean"]
    )
    print(f"Verdict (C1 in MW): {decision}; share of the gap: {share}", flush=True)
    out = root / "scores"
    write_json(path=out / "final.json", payload={"months": months, "contrasts": results})
    write_json(
        path=out / "verdict.json", payload={"verdict": decision, "C1": results["C1"], **share}
    )
    slices = slice_table(losses=national)
    slices.write_parquet(out / "slices.parquet")
    hour_table(losses=national).write_parquet(out / "by_hour.parquet")
    metrics(rows=national).write_parquet(out / "metrics.parquet")
    regional_table(losses=regional).write_parquet(out / "regional.parquet")
    national.write_parquet(out / "rows.parquet")
    print(slices.filter(pl.col("slice") == "all"))


def score_validation(*, root: Path, source: Path) -> None:
    """Score the smoke chains' held-out rows: every arm, with every join checked non-empty.

    Args:
        root: The smoke folder.
        source: Experiment 793's data folder.

    Raises:
        FileNotFoundError: If no smoke chain finished.
    """
    month = SETTINGS_802.country.screen_months[0]
    arms = [
        arm.name
        for arm in SETTINGS_802.arms
        if (chain_dir(root=root, arm=arm.name, month=month, seed=0) / "done.json").exists()
    ]
    if not arms:
        msg = f"no finished smoke chain for {month} under {root}"
        raise FileNotFoundError(msg)
    rows = scored_national_rows(
        source=source, origin="09utc", months=list(SETTINGS_802.country.dev_months)
    )
    frames = []
    for arm in arms:
        forecasts = read_chain(
            settings=SETTINGS_802, root=root, arm=arm, month=month, seed=0, kind="val"
        )
        expected = forecasts.filter(
            (pl.col("series_id") == NATIONAL_SERIES_ID) & pl.col("time").is_in(rows["time"])
        ).height
        frame = national_chain_losses(
            settings=SETTINGS_802, root=root, arm=arm, month=month, seed=0, kind="val", rows=rows
        )
        require_joined_rows(joined=frame.height, expected=expected, label=f"validation {arm}")
        frames.append(frame)
    losses = pl.concat(frames, how="diagonal_relaxed")
    print(metrics(rows=losses))
    write_json(
        path=root / "scores" / "validation.json",
        payload={
            "month": month,
            "arms": arms,
            "validation_rows_per_arm": {str(frame["system"][0]): frame.height for frame in frames},
        },
    )


SCORERS: Final[dict[str, Callable[..., None]]] = {"screen": score_screen, "final": score_final}


def main() -> None:
    """Run one scoring mode, or the validation scoring of a smoke run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=sorted(SCORERS), default="final")
    parser.add_argument("--accept-fingerprint", action="append", default=[])
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    foreign = foreign_chains(root=root, accepted=frozenset(args.accept_fingerprint))
    if foreign:
        print(
            f"Refused: {len(foreign)} chains finished under other code, e.g. "
            f"{dict(list(foreign.items())[:3])}; rerun them or pass --accept-fingerprint <sha>.",
            file=sys.stderr,
        )
        sys.exit(EXIT_GATE)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    source = source_dir(settings=settings)
    if args.smoke:
        score_validation(root=root, source=source)
        return
    months = (
        settings.country.screen_months if args.mode == "screen" else settings.country.dev_months
    )
    check_months(settings=settings, months=list(months), sealed=args.sealed)
    SCORERS[args.mode](root=root, source=source)


if __name__ == "__main__":
    main()
