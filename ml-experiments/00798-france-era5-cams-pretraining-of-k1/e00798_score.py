"""Experiment 798: score K1, L, P, and the placebo, and apply the pre-registered verdict rule.

K1's chains are experiment 779's stored 08:00 UTC chains, unless the control check fails, and then
they are the chains that `k1_rerun` wrote under experiment 798's folder. Every other arm's chains
are under experiment 798's folder. The unit of every interval is the calendar month on the mean of
the three seeds.

Modes (`--mode`):

- `hour_profile`: the mean ERA5-or-CAMS minus ENS difference per weather column and UTC hour on
  the overlap, which needs no chain. Writes `scores/era5_minus_ens.parquet`.
- `control_check`: re-fits of K1 on the first screen month, all three seeds, against the stored
  chains. The check passes if the 3-seed mean MAE is within 25 MW of the stored value and each new
  seed lies within the stored seeds' range widened by 25 MW. Writes `scores/control_check.json`.
- `stage_a`: the four screen months, interim. Stage B advances unless P's 3-seed mean MAE exceeds
  K1's by more than 50 MW, or more than 5% of the stage's chains failed. Writes
  `scores/stage_a.json`.
- `final`: the 24 development months. The four contrasts at 98.75% (Bonferroni across four), from
  20,000 resamples of whole months (`studies.bootstrap.bootstrap_difference_at_level`), each with
  a t interval at the same level over the 24 monthly mean differences: C1 (P minus K1), C2 (P minus
  L), C3 (P minus placebo), and C4 (L minus K1). The placebo minus K1 is reported beside them, and
  C1 is repeated on the 20 months outside the screen. Every statement uses the wider of the two
  intervals. Writes `scores/final.json`, `scores/verdict.json`, and the reporting tables.

The reporting tables are the mean error by month, the CRPS and tails by arm, the coldest-tenth
slice, the held-out loss before the ENS step's first update (`initial_val`) per arm and fold, the
mean ERA5-minus-ENS difference of every weather column on the overlap, and the share of chains
that stopped at their epoch limit in each step.
"""

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00779_score import (
    MEDIAN_COLUMN,
    N_RESAMPLES,
    QUANTILE_COLUMNS,
    chain_losses,
    contrast,
    metrics,
    national_rows,
    slice_masks,
    with_slices,
    write_json,
)
from e00779_settings import RunSettings
from e00779_world import read_weather
from e00798_gate import (
    add_common_arguments,
    chain_dir,
    check_months,
    failure_path,
    gate_or_smoke,
    input_tables,
    stored_k1_root,
)
from e00798_settings import (
    CONTROL_CHECK_SEEDS,
    CONTROL_CHECK_TOLERANCE_MW,
    FRANCE_798,
    K1_ARM,
    K1_STORED_SETTINGS,
    NEW_ARMS,
    SETTINGS_BY_NAME_798,
    STAGE_A_FAILURE_SHARE,
    STAGE_A_FUTILITY_MW,
    STEPS_BY_ARM,
    knot_freeze_index,
    plan_jobs_798,
)
from e00798_world import ENS_COLUMN_MAP, local_midnight_utc, read_hourly_weather

MODES: Final[tuple[str, ...]] = ("hour_profile", "control_check", "stage_a", "final")
CONTRAST_LEVEL: Final[float] = 98.75
"""Bonferroni across four contrasts: 100 - 5 / 4."""
THRESHOLD_MW: Final[float] = 17.0
"""2% of K1's MAE: the smallest gain that justifies a step and a data source in production."""
ORIGIN: Final[str] = "08utc"
COLDEST_SLICE: Final[str] = "coldest_tenth_of_days"
LABELS: Final[dict[int, str]] = {
    1: "supported (pre-training on ERA5 and CAMS helps, through the weather)",
    2: "pre-training helps, cause not attributed",
    3: "no gain beyond extra training of the threshold's size",
    4: "small gain",
    5: "not supported",
    6: "inconclusive",
}
"""The six outcomes of the verdict rule, by the number the brief gives them."""


# ---------------------------------------------------------------------------------------------
# Reading chains
# ---------------------------------------------------------------------------------------------


def k1_location(*, root: Path) -> tuple[RunSettings, Path]:
    """Return the settings and folder of K1's chains: experiment 779's, or the re-run's.

    Args:
        root: Experiment 798's output folder.

    Returns:
        The stored 779 location, unless `scores/control_check.json` says the check failed.
    """
    check = root / "scores" / "control_check.json"
    if check.exists() and not json.loads(check.read_text()).get("passed", False):
        return FRANCE_798, root
    return K1_STORED_SETTINGS, stored_k1_root()


def read_losses(
    *,
    settings: RunSettings,
    root: Path,
    arm: str,
    months: list[str],
    seeds: tuple[int, ...],
    national: pl.DataFrame,
) -> pl.DataFrame:
    """Read one arm's chains and return their per-row losses.

    Args:
        settings: The settings that know the arm.
        root: The folder holding `chains/`.
        arm: The arm.
        months: The test months.
        seeds: The seeds.
        national: The output of `national_rows`.

    Returns:
        The per-row losses of `e00779_score.chain_losses`.
    """
    return pl.concat(
        [
            chain_losses(
                settings=settings,
                root=root,
                arm=arm,
                month=month,
                seed=seed,
                kind="test",
                national=national,
            )
            for month in months
            for seed in seeds
        ]
    )


def read_all(
    *, root: Path, months: list[str], national: pl.DataFrame, arms: tuple[str, ...] = NEW_ARMS
) -> pl.DataFrame:
    """Read K1 and the new arms for the months, every seed.

    Args:
        root: Experiment 798's output folder.
        months: The test months.
        national: The output of `national_rows`.
        arms: The new arms to read.

    Returns:
        The per-row losses of every arm with its slice columns.
    """
    k1_settings, k1_root = k1_location(root=root)
    seeds = FRANCE_798.seeds
    frames = [
        read_losses(
            settings=k1_settings,
            root=k1_root,
            arm=K1_ARM,
            months=months,
            seeds=seeds,
            national=national,
        )
    ]
    frames += [
        read_losses(
            settings=FRANCE_798, root=root, arm=arm, months=months, seeds=seeds, national=national
        )
        for arm in arms
    ]
    return with_slices(losses=pl.concat(frames), national=national)


def monthly_mae(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return each arm's MAE per month and seed, in MW.

    Args:
        losses: The per-row losses.

    Returns:
        Columns `system`, `month`, `seed`, `mae_mw`, and `mean_error_mw`.
    """
    return (
        losses.group_by("system", "month", "seed")
        .agg(mae_mw=pl.col("ae").mean(), mean_error_mw=pl.col("error").mean())
        .sort("system", "month", "seed")
    )


# ---------------------------------------------------------------------------------------------
# The control check and stage A
# ---------------------------------------------------------------------------------------------


def evaluate_control_check(*, stored: list[float], new: list[float]) -> dict[str, float | bool]:
    """Apply the control check's rule to per-seed MAEs of one fold.

    Args:
        stored: The stored chains' MAE of each seed, in MW.
        new: The re-fitted chains' MAE of each seed, in MW.

    Returns:
        The two means, their difference, and whether the check passed.
    """
    tolerance = CONTROL_CHECK_TOLERANCE_MW
    difference = float(np.mean(new) - np.mean(stored))
    inside = all(min(stored) - tolerance <= value <= max(stored) + tolerance for value in new)
    return {
        "stored_mean_mw": float(np.mean(stored)),
        "new_mean_mw": float(np.mean(new)),
        "difference_mw": difference,
        "seeds_inside_range": inside,
        "passed": abs(difference) <= tolerance and inside,
    }


def score_control_check(*, root: Path, national: pl.DataFrame) -> None:
    """Compare K1 re-fitted under the 798 code with the stored chains of the same fold and seeds."""
    month = FRANCE_798.country.screen_months[0]
    seeds = CONTROL_CHECK_SEEDS
    stored = read_losses(
        settings=K1_STORED_SETTINGS,
        root=stored_k1_root(),
        arm=K1_ARM,
        months=[month],
        seeds=seeds,
        national=national,
    )
    new = read_losses(
        settings=FRANCE_798, root=root, arm=K1_ARM, months=[month], seeds=seeds, national=national
    )
    per_seed = {
        label: frame.group_by("seed").agg(mae=pl.col("ae").mean()).sort("seed")["mae"].to_list()
        for label, frame in (("stored", stored), ("new", new))
    }
    result = evaluate_control_check(stored=per_seed["stored"], new=per_seed["new"])
    payload = {"month": month, "seeds": list(seeds), "per_seed_mae_mw": per_seed, **result}
    print(payload)
    write_json(path=root / "scores" / "control_check.json", payload=payload)


def failed_chain_share(*, root: Path, jobs: list) -> float:
    """Return the share of a phase's chains that have no finished folder.

    Args:
        root: The output folder.
        jobs: The phase's chains.

    Returns:
        The share with a failure record or no `done.json`.
    """
    failed = sum(
        1
        for job in jobs
        if failure_path(root=root, arm=job.arm, month=job.month, seed=job.seed).exists()
        or not (
            chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
        ).exists()
    )
    return failed / max(len(jobs), 1)


def score_stage_a(*, root: Path, national: pl.DataFrame) -> None:
    """Score the screen months (interim) and write the advance decision.

    Only K1 and the finished chains of `p` enter the futility gate, so an unfinished or failed
    chain of `p`, the placebo, or `l` does not stop the scorer; it counts towards the failure share.
    """
    months = list(FRANCE_798.country.screen_months)
    jobs = plan_jobs_798(settings=FRANCE_798, phase="stage_a")
    share = failed_chain_share(root=root, jobs=jobs)
    finished_p = [
        job
        for job in jobs
        if job.arm == "p"
        and (
            chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
        ).exists()
    ]
    k1_settings, k1_root = k1_location(root=root)
    frames = [
        read_losses(
            settings=k1_settings,
            root=k1_root,
            arm=K1_ARM,
            months=months,
            seeds=FRANCE_798.seeds,
            national=national,
        )
    ]
    frames += [
        chain_losses(
            settings=FRANCE_798,
            root=root,
            arm=job.arm,
            month=job.month,
            seed=job.seed,
            kind="test",
            national=national,
        )
        for job in finished_p
    ]
    losses = pl.concat(frames)
    # each arm's MAE: the mean over months of the mean over that month's finished seeds
    per_month = losses.group_by("system", "month").agg(mae=pl.col("ae").mean())
    mae = dict(per_month.group_by("system").agg(pl.col("mae").mean()).iter_rows())
    p_months = {job.month for job in finished_p}
    complete = p_months == set(months)
    excess = mae["p"] - mae[K1_ARM] if "p" in mae else None
    payload = {
        "interim": True,
        "months": months,
        "mae_mw": mae,
        "p_minus_k1_mw": excess,
        "futility_limit_mw": STAGE_A_FUTILITY_MW,
        "failed_chain_share": share,
        "finished_p_chains": len(finished_p),
        "p_months_covered": sorted(p_months),
        "advance": complete
        and excess is not None
        and excess <= STAGE_A_FUTILITY_MW
        and share <= STAGE_A_FAILURE_SHARE,
    }
    print(payload)
    write_json(path=root / "scores" / "stage_a.json", payload=payload)


# ---------------------------------------------------------------------------------------------
# The contrasts and the verdict
# ---------------------------------------------------------------------------------------------


def wide_bounds(*, result: dict) -> tuple[float, float]:
    """Return the wider of the bootstrap and t intervals of a contrast.

    Args:
        result: One output of `e00779_score.contrast`.

    Returns:
        The lower and upper bounds.
    """
    return (
        min(result["bootstrap_lower"], result["t_lower"]),
        max(result["bootstrap_upper"], result["t_upper"]),
    )


def decide(*, c1: dict, c2: dict, c3: dict, c4: dict, placebo_k1: dict) -> dict[str, object]:
    """Apply the six-outcome verdict rule, checking the outcomes in order.

    Every bound is the wider of the bootstrap and t intervals. The threshold is 17 MW.

    Args:
        c1: P minus K1.
        c2: P minus L.
        c3: P minus placebo.
        c4: L minus K1.
        placebo_k1: Placebo minus K1.

    Returns:
        `outcome` (1 to 6), `label`, `k1_under_trained` (C4's upper bound is below zero), and
        `placebo_worse_than_k1` (the estimate is above zero, so C3 overstates the weather link).
    """
    lo1, hi1 = wide_bounds(result=c1)
    lo2, hi2 = wide_bounds(result=c2)
    _, hi3 = wide_bounds(result=c3)
    _, hi4 = wide_bounds(result=c4)
    lo_placebo, _ = wide_bounds(result=placebo_k1)
    gain = hi1 < 0 and c1["estimate"] <= -THRESHOLD_MW
    if gain and hi2 < 0 and hi3 < 0 and lo_placebo <= 0:
        outcome = 1
    elif gain and hi2 < 0 and (hi3 >= 0 or lo_placebo > 0):
        outcome = 2
    elif hi1 < 0 and lo2 > -THRESHOLD_MW:
        outcome = 3
    elif hi1 < 0 and lo1 > -THRESHOLD_MW:
        outcome = 4
    elif lo1 > -THRESHOLD_MW and hi1 >= 0:
        outcome = 5
    else:
        outcome = 6
    return {
        "outcome": outcome,
        "label": LABELS[outcome],
        "k1_under_trained": hi4 < 0,
        "recommend_120_epoch_cap_in_k1": hi4 < 0,
        "placebo_worse_than_k1": placebo_k1["estimate"] > 0,
    }


def contrasts(*, losses: pl.DataFrame) -> dict[str, dict]:
    """Return C1 to C4 and the placebo minus K1, each at `CONTRAST_LEVEL`.

    Args:
        losses: The per-row losses of K1, L, P, and the placebo.

    Returns:
        Each contrast's name mapped to the output of `e00779_score.contrast`.
    """
    pairs = {
        "C1_p_minus_k1": ("p", K1_ARM),
        "C2_p_minus_l": ("p", "l"),
        "C3_p_minus_placebo": ("p", "placebo"),
        "C4_l_minus_k1": ("l", K1_ARM),
        "placebo_minus_k1": ("placebo", K1_ARM),
    }
    return {
        name: contrast(
            losses=losses,
            origin=ORIGIN,
            treatment=treatment,
            reference=reference,
            level=CONTRAST_LEVEL,
            block="month",
        )
        for name, (treatment, reference) in pairs.items()
    }


# ---------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------


def initial_validation_losses(*, root: Path, months: list[str]) -> pl.DataFrame:
    """Return the held-out loss before the ENS step's first update, per arm, fold, and seed.

    Args:
        root: The output folder.
        months: The test months.

    Returns:
        Columns `arm`, `month`, `seed`, and `initial_val`.
    """
    _, k1_root = k1_location(root=root)
    rows = []
    for arm in (K1_ARM, *NEW_ARMS):
        base = k1_root if arm == K1_ARM else root
        index = knot_freeze_index(steps=STEPS_BY_ARM[arm])
        for month in months:
            for seed in FRANCE_798.seeds:
                path = chain_dir(root=base, arm=arm, month=month, seed=seed) / "summary.json"
                summary = json.loads(path.read_text())
                rows.append(
                    {
                        "arm": arm,
                        "month": month,
                        "seed": seed,
                        "initial_val": summary["steps"][index]["initial_val"],
                    }
                )
    return pl.DataFrame(rows)


def epoch_limit_shares(*, root: Path, months: list[str]) -> pl.DataFrame:
    """Return the share of chains that stopped at their epoch limit, per arm and step.

    Args:
        root: The output folder.
        months: The test months.

    Returns:
        Columns `arm`, `step_index`, `step`, `chains`, and `epoch_limit_share`.
    """
    _, k1_root = k1_location(root=root)
    rows = []
    for arm in (K1_ARM, *NEW_ARMS):
        base = k1_root if arm == K1_ARM else root
        for month in months:
            for seed in FRANCE_798.seeds:
                summary = json.loads(
                    (
                        chain_dir(root=base, arm=arm, month=month, seed=seed) / "summary.json"
                    ).read_text()
                )
                rows += [
                    {
                        "arm": arm,
                        "step_index": index,
                        "step": step["step"],
                        "limit": step["stopped_by"] == "epoch_limit",
                    }
                    for index, step in enumerate(summary["steps"])
                ]
    return (
        pl.DataFrame(rows)
        .group_by("arm", "step_index", "step")
        .agg(chains=pl.len(), epoch_limit_share=pl.col("limit").mean())
        .sort("arm", "step_index")
    )


def write_parquet_atomic(*, frame: pl.DataFrame, path: Path) -> None:
    """Write a Parquet file through a temporary name, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.write_parquet(temporary)
    temporary.replace(path)


def median_minus_mean_forecast(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return, per arm, the median forecast minus the mean of the 11 quantiles, and its error.

    The neural network emits 11 quantiles and no mean, so the mean forecast is the mean of the
    11 quantile columns. The table is for the national series, the only series that `losses` holds.

    Args:
        losses: The per-row losses.

    Returns:
        Columns `system`, `median_minus_mean_mw`, `mae_median_mw`, and `mae_mean_of_quantiles_mw`.
    """
    mean_forecast = pl.mean_horizontal(*QUANTILE_COLUMNS)
    return (
        losses.group_by("system")
        .agg(
            median_minus_mean_mw=(pl.col(MEDIAN_COLUMN) - mean_forecast).mean(),
            mae_median_mw=(pl.col(MEDIAN_COLUMN) - pl.col("actual_mw")).abs().mean(),
            mae_mean_of_quantiles_mw=(mean_forecast - pl.col("actual_mw")).abs().mean(),
        )
        .sort("system")
    )


def era5_minus_ens(*, settings: RunSettings, first_fold_day: date) -> pl.DataFrame:
    """Return the mean ERA5 (or CAMS) minus ENS day-1 difference per weather column and UTC hour.

    The overlap runs from `settings.ens_first_day` to the day before the first fold. The ENS value
    is the 08:00 UTC origin's mean for the target hour, which is a day-1 forecast. The hour-of-day
    profile of the difference is the input of the hour-convention check (gate 4).

    Args:
        settings: The run settings.
        first_fold_day: The first day of the first fold.

    Returns:
        Columns `column`, `utc_hour` (null for the mean over every hour), `mean_difference`, and
        `rows`, for the national series.
    """
    country = settings.country
    end = local_midnight_utc(country=country, day=first_fold_day)
    columns = list(ENS_COLUMN_MAP)
    era5 = read_hourly_weather(country=country, end=end, sealed=False)
    ens = read_weather(
        tables=input_tables(settings=settings),
        origin=country.origin(name=ORIGIN),
        columns=["series_id", "time", *columns],
        country=country,
    )
    joined = era5.join(ens, on=["series_id", "time"], suffix="_ens").filter(
        pl.col("series_id") == country.national_series_id
    )
    long = pl.concat(
        [
            joined.select(
                column=pl.lit(column),
                utc_hour=pl.col("time").dt.hour().cast(pl.Int32),
                difference=pl.col(column) - pl.col(f"{column}_ens"),
            )
            for column in columns
        ]
    ).drop_nulls("difference")
    by_hour = long.group_by("column", "utc_hour").agg(
        mean_difference=pl.col("difference").mean(), rows=pl.len()
    )
    overall = (
        long.group_by("column")
        .agg(mean_difference=pl.col("difference").mean(), rows=pl.len())
        .with_columns(utc_hour=pl.lit(None, dtype=pl.Int32))
    )
    return pl.concat([by_hour, overall.select(by_hour.columns)]).sort("column", "utc_hour")


def score_final(*, settings: RunSettings, root: Path, national: pl.DataFrame) -> None:
    """Score the 24 development months: the contrasts, the verdict, and the reporting tables."""
    months = list(settings.country.dev_months)
    losses = read_all(root=root, months=months, national=national)
    results = contrasts(losses=losses)
    rest = [month for month in months if month not in settings.country.screen_months]
    sensitivity = contrast(
        losses=losses.filter(pl.col("month").is_in(rest)),
        origin=ORIGIN,
        treatment="p",
        reference=K1_ARM,
        level=CONTRAST_LEVEL,
        block="month",
    )
    verdict = decide(
        c1=results["C1_p_minus_k1"],
        c2=results["C2_p_minus_l"],
        c3=results["C3_p_minus_placebo"],
        c4=results["C4_l_minus_k1"],
        placebo_k1=results["placebo_minus_k1"],
    )
    scores = root / "scores"
    monthly = monthly_mae(losses=losses)
    table = metrics(rows=losses)
    cold = metrics(rows=losses.filter(slice_masks(settings=settings, rows=losses)[COLDEST_SLICE]))
    tables = {
        "monthly_mae": monthly,
        "metrics": table,
        "coldest_tenth": cold,
        "initial_val": initial_validation_losses(root=root, months=months),
        "epoch_limit_shares": epoch_limit_shares(root=root, months=months),
        "median_minus_mean": median_minus_mean_forecast(losses=losses),
        "era5_minus_ens": era5_minus_ens(
            settings=settings, first_fold_day=date.fromisoformat(f"{months[0]}-01")
        ),
    }
    for name, frame in tables.items():
        write_parquet_atomic(frame=frame, path=scores / f"{name}.parquet")
    for name, result in results.items():
        print(
            f"{name}: {result['estimate']:.1f} MW, {CONTRAST_LEVEL}% bootstrap "
            f"[{result['bootstrap_lower']:.1f}, {result['bootstrap_upper']:.1f}], t "
            f"[{result['t_lower']:.1f}, {result['t_upper']:.1f}]",
            flush=True,
        )
    print(f"Verdict: outcome {verdict['outcome']}, {verdict['label']}", flush=True)
    write_json(
        path=scores / "final.json",
        payload={
            "contrasts": results,
            "c1_on_non_screen_months": sensitivity,
            "n_resamples": N_RESAMPLES,
            "threshold_mw": THRESHOLD_MW,
        },
    )
    write_json(path=scores / "verdict.json", payload=verdict)
    print(table)


def main() -> None:
    """Run one scoring mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=MODES, default="final")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME_798[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    if args.mode == "hour_profile":
        first_dev_month = settings.country.dev_months[0]
        check_months(settings=settings, months=[first_dev_month], sealed=args.sealed)
        write_parquet_atomic(
            frame=era5_minus_ens(
                settings=settings, first_fold_day=date.fromisoformat(f"{first_dev_month}-01")
            ),
            path=root / "scores" / "era5_minus_ens.parquet",
        )
        return
    months = {
        "control_check": settings.country.screen_months[:1],
        "stage_a": settings.country.screen_months,
        "final": settings.country.dev_months,
    }[args.mode]
    check_months(settings=settings, months=list(months), sealed=args.sealed)
    national = national_rows(settings=K1_STORED_SETTINGS, sealed=args.sealed)
    if args.mode == "control_check":
        score_control_check(root=root, national=national)
    elif args.mode == "stage_a":
        score_stage_a(root=root, national=national)
    else:
        score_final(settings=settings, root=root, national=national)


if __name__ == "__main__":
    main()
