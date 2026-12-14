"""Experiment 799, stage D1: score the D1 arms against `K1`, one fold at a time.

The scorer reuses `e00799_score` (the losses of a chain, the paired contrast, the month bootstrap,
and the t interval) and adds the contrasts of stage D1. Every D1 contrast but `C5` is exploratory,
sits outside the Bonferroni family, and is read through the wider of the 95% month-bootstrap
interval and the t interval over the 41 monthly differences (`wider_bounds`).

Modes (`--mode`):

- `d1c`: `D-C4`, `K1-E200` minus `K1`, on every development month; also the share of `K1-E200`
  chains whose first step stopped at the 200-epoch cap. If more than half stopped at the cap,
  `D-C4` is a lower bound on the effect of more training. Writes `scores/d1_e200.json`.

- `control_check`: re-fit of `K1` under the D1 code (`k1-rerun`) on fold 2025-07 with 3 seeds,
  against the stored `K1` chains. Passes if the 3-seed mean MAE is within 25 MW of the stored
  one and each new seed lies within the stored seeds' range widened by 25 MW. Writes
  `scores/d1_control_check.json`.
- `screen`: the futility gate of `K1-P` on the 4 screen months. Advances unless `K1-P`'s 3-seed
  mean MAE exceeds the comparator's by more than 5%, or more than 5% of the screen's chains
  failed. Writes `scores/d1_screen.json`. Every number is interim.
- `final`: `C5` (`K1-P` minus the comparator, in the Bonferroni family at 99.29%), the
  exploratory `D-C2` (`K1-P` minus `K1-E200`), `D-C3` (`K1-P` minus the placebo), `D-C4`, and
  the placebo minus the comparator, with the six-outcome attribution verdict of the plan. Writes
  `scores/d1_final.json`. The comparator is stored `K1`, or `K1-rerun` if the control check failed.
- `d1e`: `K1-P` with the 3-month cut-off minus `K1-P` with the 7-day cut-off on the 4 screen
  months, with a 95% t interval over the 4 monthly differences. Descriptive only. Writes
  `scores/d1_cutoff_sensitivity.json`.

- `pw_screen`: `K1-Pw` minus `K1-P` on the 4 screen months, per month and as a mean. The full
  `K1-Pw` run and its 3-month variant may start only if the mean is at least 15 MW below zero.
  Writes `scores/d1_pw_screen.json`.
- `pw_final`: `K1-Pw` minus `K1-P` on the 37 months that were not in the screen (the basis of
  the wording) and on all 41, and `K1-Pw` minus the comparator, each at 95% through the wider of
  the bootstrap and t intervals, with the kept step-0 epochs side by side. Exploratory: outside
  the Bonferroni family and the attribution mapping. Writes `scores/d1_pw_final.json`.
- `ns_screen`, `ns_final`: `K1-P-Ns` minus `K1-Ns` (802's `k1-ns` chains, read from experiment
  802's folder) on the screen months and on all 41, and `K1-P-Ns` against NESO's 09:00 UTC forecast.
  The 802 chains must all exist with their code fingerprint recorded and accepted through
  `--accept-fingerprint`, or the contrast is refused with the missing chains named. Writes
  `scores/d1_ns_screen.json` and `scores/d1_ns_final.json`.

`--smoke` is not scored here: the D1 smoke chains are checked by reading their `summary.json` and
`predictions.parquet`, because `e00799_score.py --smoke` scores only the arms of stages A to E.
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl
from e00799_d1_settings import (
    D1_SETTINGS_BY_NAME,
    E200_ARM,
    K1_ARM,
    NS_ARM,
    NS_REFERENCE_ARM,
    NS_REFERENCE_ARM_SETTINGS,
    NS_REFERENCE_SLUG,
    P_3MONTH_ARM,
    P_ARM,
    PLACEBO_ARM,
    PW_ARM,
    RERUN_ARM,
    SMOKE_MONTH,
    plan_jobs_d1,
)
from e00799_gate import (
    D1_MARKERS,
    EXIT_GATE,
    add_common_arguments,
    chain_dir,
    chain_fingerprint,
    check_months,
    code_fingerprint,
    experiment_dir,
    foreign_chains,
    gate_or_smoke,
)
from e00799_score import (
    CONTRAST_LEVEL,
    SECONDARY_LEVEL,
    contrast,
    gather,
    print_contrast,
    write_json,
    zero_threshold_verdict,
)
from e00799_settings import RunSettings
from e00799_world import source_dir

ModeType = Literal[
    "d1c",
    "control_check",
    "screen",
    "final",
    "d1e",
    "pw_screen",
    "pw_final",
    "ns_screen",
    "ns_final",
]
MODES: Final[tuple[ModeType, ...]] = (
    "d1c",
    "control_check",
    "screen",
    "final",
    "d1e",
    "pw_screen",
    "pw_final",
    "ns_screen",
    "ns_final",
)
ACCEPTING_MODES: Final[frozenset[str]] = frozenset({"ns_screen", "ns_final"})
"""The modes that read chains of another experiment and so need `--accept-fingerprint`."""
PW_GAIN_MW: Final[float] = 15.0
"""The K1-Pw screen lets the full run start only if K1-Pw is at least this much below K1-P."""
POWER_NOTE: Final[str] = (
    "the smallest effect the experiment could detect is about 60 to 65 MW (80% power)"
)
HALF_OF_CHAINS: Final[float] = 0.5
CONTROL_TOLERANCE_MW: Final[float] = 25.0
"""The control check's tolerance on the 3-seed mean and on each seed's distance from the range."""
FUTILITY_MAE_RATIO: Final[float] = 1.05
"""The screen stops if `K1-P`'s MAE is more than 5% above the comparator's."""
FUTILITY_FAILED_SHARE: Final[float] = 0.05
ATTRIBUTION_THRESHOLD_MW: Final[float] = 15.0
"""The size of a gain that justifies adding a data source and a training step to production."""
CUTOFF_FLAG_MW: Final[float] = 15.0
"""The 3-month cut-off changes `K1-P` by more than this: C5 rests on the ERA5T look-ahead."""


@dataclass(frozen=True)
class D1Contrast:
    """One exploratory contrast of stage D1.

    Attributes:
        name: `D-C2` to `D-C4`.
        treatment: The treatment arm.
        reference: The reference arm.
    """

    name: str
    treatment: str
    reference: str


D_C4: Final[D1Contrast] = D1Contrast(name="D-C4", treatment=E200_ARM, reference=K1_ARM)
"""`K1-E200` minus `K1`: the effect of training K1's first step for up to 200 epochs."""


def wider_bounds(*, result: dict[str, Any]) -> tuple[float, float]:
    """Return the wider of the bootstrap and t intervals of a contrast.

    Args:
        result: A contrast from `e00799_score.contrast`.

    Returns:
        The lower bound (the smaller of the two) and the upper bound (the larger).
    """
    lower = min(float(result["bootstrap_lower"]), float(result["t_lower"]))
    upper = max(float(result["bootstrap_upper"]), float(result["t_upper"]))
    return lower, upper


def epoch_limit_share(
    *, root: Path, arm: str, months: list[str], seeds: tuple[int, ...]
) -> dict[str, float | int]:
    """Return how many first steps of an arm's chains stopped at their epoch cap.

    Args:
        root: The output folder.
        arm: The arm.
        months: The fold months.
        seeds: The seeds.

    Returns:
        The chains read, the chains whose first step stopped at its cap, and the share.

    Raises:
        FileNotFoundError: If a chain has no `summary.json`.
    """
    chains = 0
    capped = 0
    for month in months:
        for seed in seeds:
            path = chain_dir(root=root, arm=arm, month=month, seed=seed) / "summary.json"
            if not path.exists():
                msg = f"{path} is missing; the arm {arm} has not finished"
                raise FileNotFoundError(msg)
            first = json.loads(path.read_text())["steps"][0]
            chains += 1
            capped += int(bool(first["epoch_limit"]))
    return {"chains": chains, "capped": capped, "share": capped / chains if chains else 0.0}


def score_d1c(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score `D-C4` on every development month and write `scores/d1_e200.json`."""
    months = list(settings.country.dev_months)
    national, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={K1_ARM: settings.seeds, E200_ARM: settings.seeds},
        months=months,
        source=source,
        benchmark_systems=[],
    )
    result = contrast(
        losses=national,
        origin="09utc",
        treatment=D_C4.treatment,
        reference=D_C4.reference,
        level=SECONDARY_LEVEL,
        block="month",
        sensitivities=False,
    )
    lower, upper = wider_bounds(result=result)
    result["wider_lower"] = lower
    result["wider_upper"] = upper
    capped = epoch_limit_share(root=root, arm=E200_ARM, months=months, seeds=settings.seeds)
    result["lower_bound_on_more_training"] = capped["share"] > HALF_OF_CHAINS
    print_contrast(name=D_C4.name, result=result)
    print(f"K1-E200 first steps at the 200-epoch cap: {capped}", flush=True)
    write_json(
        path=root / "scores" / "d1_e200.json",
        payload={
            "months": months,
            "reference_arm": D_C4.reference,
            "D-C4": result,
            "epoch_limit": capped,
            "exploratory": True,
        },
    )


def seed_maes(*, losses: pl.DataFrame, arm: str) -> dict[int, float]:
    """Return an arm's MAE of the median by seed, in MW.

    Args:
        losses: The national per-row losses of `e00799_score.gather`.
        arm: The arm.

    Returns:
        Each seed mapped to its mean absolute error.
    """
    frame = losses.filter((pl.col("system") == arm) & (pl.col("origin") == "09utc"))
    table = frame.group_by("seed").agg(mae=pl.col("ae").mean()).sort("seed")
    return {int(seed): float(mae) for seed, mae in table.iter_rows()}


def control_check_rule(*, stored: dict[int, float], rerun: dict[int, float]) -> dict[str, Any]:
    """Apply the control check's rule to the stored `K1` seeds and the re-run seeds.

    The check passes if the 3-seed mean MAE of the re-run is within `CONTROL_TOLERANCE_MW` of the
    stored value, and each re-run seed lies within the stored seeds' range widened by the same
    tolerance on each side.

    Args:
        stored: The stored `K1` chains' MAE by seed.
        rerun: The re-run chains' MAE by seed.

    Returns:
        The two means, their difference, the widened range, each seed's verdict, and `passed`.
    """
    stored_mean = sum(stored.values()) / len(stored)
    rerun_mean = sum(rerun.values()) / len(rerun)
    low = min(stored.values()) - CONTROL_TOLERANCE_MW
    high = max(stored.values()) + CONTROL_TOLERANCE_MW
    inside = {seed: low <= value <= high for seed, value in rerun.items()}
    difference = rerun_mean - stored_mean
    return {
        "stored_mean_mw": stored_mean,
        "rerun_mean_mw": rerun_mean,
        "difference_mw": difference,
        "tolerance_mw": CONTROL_TOLERANCE_MW,
        "stored_range_widened_mw": [low, high],
        "rerun_seeds_mw": rerun,
        "stored_seeds_mw": stored,
        "seed_inside_range": inside,
        "passed": abs(difference) <= CONTROL_TOLERANCE_MW and all(inside.values()),
    }


def screen_gate(
    *, p_mae_mw: float, reference_mae_mw: float, failed_chains: int, total_chains: int
) -> dict[str, Any]:
    """Decide whether `K1-P` advances past the screen: a futility gate only.

    Args:
        p_mae_mw: `K1-P`'s 3-seed mean MAE over the screen months, MW.
        reference_mae_mw: The comparator's mean MAE over the same months, MW.
        failed_chains: The screen's chains that failed or did not finish.
        total_chains: The screen's chains.

    Returns:
        `advance`, the reasons it is false, and the numbers.
    """
    share = failed_chains / total_chains if total_chains else 1.0
    reasons = []
    if p_mae_mw > FUTILITY_MAE_RATIO * reference_mae_mw:
        reasons.append(
            f"K1-P's screen MAE {p_mae_mw:.1f} MW is more than 5% above the comparator's "
            f"{reference_mae_mw:.1f} MW"
        )
    if share > FUTILITY_FAILED_SHARE:
        reasons.append(f"{failed_chains} of {total_chains} chains failed ({share:.1%}, above 5%)")
    return {
        "advance": not reasons,
        "reasons": reasons,
        "p_mae_mw": p_mae_mw,
        "reference_mae_mw": reference_mae_mw,
        "failed_chains": failed_chains,
        "total_chains": total_chains,
    }


def attribution_verdict(
    *,
    c5: dict[str, Any],
    d_c2: dict[str, Any],
    d_c3: dict[str, Any] | None,
    placebo_minus_k1: dict[str, Any] | None,
    d_c4: dict[str, Any],
    threshold_mw: float = ATTRIBUTION_THRESHOLD_MW,
) -> dict[str, Any]:
    """Map `C5` and the exploratory contrasts to the plan's six outcomes, checked in order.

    The bounds of every contrast are the wider ones (`wider_bounds`). The outcomes are (1)
    supported through the weather, (2) pre-training helps, cause not attributed, (3) no gain beyond
    extra training of the threshold's size, (4) small gain, (5) not supported, and (6) inconclusive.
    Without the placebo (`d_c3` and `placebo_minus_k1` None), outcome 1 cannot be reached and a
    result that would have reached it is outcome 2.

    Args:
        c5: `K1-P` minus the comparator.
        d_c2: `K1-P` minus `K1-E200`.
        d_c3: `K1-P` minus the placebo, or None.
        placebo_minus_k1: The placebo minus the comparator, or None.
        d_c4: `K1-E200` minus the comparator.
        threshold_mw: The 15 MW threshold.

    Returns:
        `outcome` (1 to 6), `label`, and `under_trained` (whether `K1` is under-trained: `D-C4`'s
        upper bound below zero).
    """
    c5_low, c5_high = wider_bounds(result=c5)
    c2_low, c2_high = wider_bounds(result=d_c2)
    estimate = float(c5["estimate"])
    placebo_ok = False
    if d_c3 is not None and placebo_minus_k1 is not None:
        _, c3_high = wider_bounds(result=d_c3)
        placebo_low, _ = wider_bounds(result=placebo_minus_k1)
        placebo_ok = c3_high < 0 and placebo_low <= 0
    under_trained = wider_bounds(result=d_c4)[1] < 0
    gain = c5_high < 0 and estimate <= -threshold_mw and c2_high < 0
    if gain and placebo_ok:
        outcome, label = 1, "supported through the weather"
    elif gain:
        outcome, label = 2, "pre-training helps, cause not attributed"
    elif c5_high < 0 and c2_low > -threshold_mw:
        outcome, label = 3, "no gain beyond extra training of the threshold's size"
    elif c5_high < 0 and c5_low > -threshold_mw:
        outcome, label = 4, "small gain"
    elif c5_low > -threshold_mw and c5_high >= 0:
        outcome, label = 5, "not supported"
    else:
        outcome, label = 6, "inconclusive"
    return {"outcome": outcome, "label": label, "under_trained": under_trained}


def comparator_arm(*, root: Path) -> str:
    """Return the arm that C5 and the exploratory contrasts compare with.

    Args:
        root: The output folder.

    Returns:
        `k1` (the stored chains) if the control check passed, `k1-rerun` if it failed.

    Raises:
        FileNotFoundError: If the control check has not been scored.
    """
    path = root / "scores" / "d1_control_check.json"
    if not path.exists():
        msg = f"{path} is missing; score the control check first"
        raise FileNotFoundError(msg)
    return K1_ARM if json.loads(path.read_text())["passed"] else RERUN_ARM


def chain_done(*, folder: Path) -> bool:
    """Return whether a chain has a `done.json`.

    `main` refuses chains finished under a fingerprint that is neither the current one nor one
    passed with `--accept-fingerprint`, so by the time a scorer runs, every `done.json` is current
    or accepted, and an edit to a hashed file no longer makes finished chains count as failed.
    """
    return (folder / "done.json").exists()


def arm_finished(*, settings: RunSettings, root: Path, arm: str, months: list[str]) -> bool:
    """Return whether every chain of an arm on the given months has a `done.json`."""
    return all(
        chain_done(folder=chain_dir(root=root, arm=arm, month=month, seed=seed))
        for month in months
        for seed in settings.seeds
    )


def score_control_check(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score the re-run of `K1` on fold 2025-07 against the stored chains."""
    losses, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={K1_ARM: settings.seeds, RERUN_ARM: settings.seeds},
        months=[SMOKE_MONTH],
        source=source,
        benchmark_systems=[],
    )
    result = control_check_rule(
        stored=seed_maes(losses=losses, arm=K1_ARM), rerun=seed_maes(losses=losses, arm=RERUN_ARM)
    )
    print(f"Control check on {SMOKE_MONTH}: {result}", flush=True)
    write_json(
        path=root / "scores" / "d1_control_check.json", payload={"month": SMOKE_MONTH, **result}
    )


def score_screen_d1(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score the screen months (interim) and write the futility gate's decision."""
    months = list(settings.country.screen_months)
    reference = comparator_arm(root=root)
    losses, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={reference: settings.seeds, P_ARM: settings.seeds},
        months=months,
        source=source,
        benchmark_systems=[],
    )
    mae = {
        arm: sum(seed_maes(losses=losses, arm=arm).values()) / len(settings.seeds)
        for arm in (reference, P_ARM)
    }
    jobs = plan_jobs_d1(settings=settings, phase="D1a")
    failed = sum(
        not chain_done(folder=chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed))
        for job in jobs
    )
    result = screen_gate(
        p_mae_mw=mae[P_ARM],
        reference_mae_mw=mae[reference],
        failed_chains=failed,
        total_chains=len(jobs),
    )
    print(f"Interim screen: {result}", flush=True)
    write_json(
        path=root / "scores" / "d1_screen.json",
        payload={"interim": True, "months": months, "reference_arm": reference, **result},
    )


def score_final_d1(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score every development month: `C5`, `D-C2` to `D-C4`, the placebo, and the verdict."""
    months = list(settings.country.dev_months)
    reference = comparator_arm(root=root)
    placebo_ran = arm_finished(settings=settings, root=root, arm=PLACEBO_ARM, months=months)
    arms = [reference, P_ARM, E200_ARM, *([PLACEBO_ARM] if placebo_ran else [])]
    national, _ = gather(
        settings=settings,
        root=root,
        arms_seeds=dict.fromkeys(dict.fromkeys(arms), settings.seeds),
        months=months,
        source=source,
        benchmark_systems=[],
    )

    def pair(*, treatment: str, reference_arm: str, level: float, exploratory: bool) -> dict:
        result = contrast(
            losses=national,
            origin="09utc",
            treatment=treatment,
            reference=reference_arm,
            level=level,
            block="month",
            sensitivities=not exploratory,
        )
        lower, upper = wider_bounds(result=result)
        result["wider_lower"], result["wider_upper"] = lower, upper
        return result

    c5 = pair(treatment=P_ARM, reference_arm=reference, level=CONTRAST_LEVEL, exploratory=False)
    c5["verdict"] = zero_threshold_verdict(result=c5)
    d_c2 = pair(treatment=P_ARM, reference_arm=E200_ARM, level=SECONDARY_LEVEL, exploratory=True)
    d_c4 = pair(
        treatment=E200_ARM, reference_arm=reference, level=SECONDARY_LEVEL, exploratory=True
    )
    d_c3 = placebo = None
    if placebo_ran:
        d_c3 = pair(
            treatment=P_ARM, reference_arm=PLACEBO_ARM, level=SECONDARY_LEVEL, exploratory=True
        )
        placebo = pair(
            treatment=PLACEBO_ARM, reference_arm=reference, level=SECONDARY_LEVEL, exploratory=True
        )
    attribution = attribution_verdict(
        c5=c5, d_c2=d_c2, d_c3=d_c3, placebo_minus_k1=placebo, d_c4=d_c4
    )
    for name, result in (
        ("C5", c5),
        ("D-C2", d_c2),
        ("D-C3", d_c3),
        ("placebo minus comparator", placebo),
        ("D-C4", d_c4),
    ):
        if result is not None:
            print_contrast(name=name, result=result)
    print(f"Attribution: {attribution}", flush=True)
    write_json(
        path=root / "scores" / "d1_final.json",
        payload={
            "months": months,
            "reference_arm": reference,
            "placebo_ran": placebo_ran,
            "C5": c5,
            "D-C2": d_c2,
            "D-C3": d_c3,
            "placebo_minus_comparator": placebo,
            "D-C4": d_c4,
            "attribution": attribution,
            "production_candidate": c5["verdict"] == "supported",
            "exploratory_contrasts": ["D-C2", "D-C3", "D-C4", "placebo_minus_comparator"],
        },
    )


def score_d1e(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Read the 3-month cut-off against the 7-day cut-off on the screen months, descriptively."""
    months = list(settings.country.screen_months)
    losses, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={P_3MONTH_ARM: settings.seeds, P_ARM: settings.seeds},
        months=months,
        source=source,
        benchmark_systems=[],
    )
    result = contrast(
        losses=losses,
        origin="09utc",
        treatment=P_3MONTH_ARM,
        reference=P_ARM,
        level=SECONDARY_LEVEL,
        block="month",
        sensitivities=False,
    )
    flagged = abs(float(result["estimate"])) > CUTOFF_FLAG_MW
    payload = {
        "descriptive": True,
        "months": months,
        "estimate_mw": result["estimate"],
        "t_lower_mw": result["t_lower"],
        "t_upper_mw": result["t_upper"],
        "level_pct": SECONDARY_LEVEL,
        "blocks": result["blocks"],
        "threshold_mw": CUTOFF_FLAG_MW,
        "c5_rests_on_era5t_look_ahead": flagged,
    }
    print(f"3-month minus 7-day cut-off on the screen months: {payload}", flush=True)
    write_json(path=root / "scores" / "d1_cutoff_sensitivity.json", payload=payload)


def pw_wording(*, result: dict[str, Any]) -> str:
    """Word `K1-Pw` minus `K1-P` by the interval bounds `[a, b]` and the estimate `d`.

    Args:
        result: A contrast from `e00799_score.contrast` (the estimate in MW).

    Returns:
        The sentence of the amendment: the gain with its interval and the 15 MW threshold, no
        difference detectable at this sample size, or a rise in the error.
    """
    lower, upper = wider_bounds(result=result)
    estimate = float(result["estimate"])
    interval = f"95% interval {lower:.1f} to {upper:.1f}"
    if upper < 0 and estimate <= -ATTRIBUTION_THRESHOLD_MW:
        return (
            f"recency weighting lowers the error by {abs(estimate):.1f} MW ({interval}), above the "
            f"{ATTRIBUTION_THRESHOLD_MW:.0f} MW threshold"
        )
    if upper < 0:
        return (
            f"recency weighting lowers the error by {abs(estimate):.1f} MW ({interval}), below the "
            f"{ATTRIBUTION_THRESHOLD_MW:.0f} MW threshold"
        )
    if lower > 0:
        return f"recency weighting raises the error by {estimate:.1f} MW ({interval})"
    return f"no difference detectable at this sample size ({interval}); {POWER_NOTE}"


def pw_against_k1_wording(*, result: dict[str, Any]) -> str:
    """Word `K1-Pw` minus `K1`, descriptively, with the same bounds."""
    lower, upper = wider_bounds(result=result)
    estimate = float(result["estimate"])
    side = "below" if estimate < 0 else "above"
    return (
        f"pre-training with recency weighting is {abs(estimate):.1f} MW (95% interval "
        f"{lower:.1f} to {upper:.1f}) {side} K1"
    )


def pw_screen_decision(*, differences: dict[str, float]) -> dict[str, Any]:
    """Decide whether the full `K1-Pw` run may start, from the screen months' differences.

    Args:
        differences: `K1-Pw` minus `K1-P` MAE of the median in MW, by screen month, on the mean of
            the seeds.

    Returns:
        The mean difference, the number of months below zero, `advance` (the mean is at least
        `PW_GAIN_MW` below zero), and the screen-failure wording when it does not advance.
    """
    mean = sum(differences.values()) / len(differences)
    advance = mean <= -PW_GAIN_MW
    result: dict[str, Any] = {
        "differences_mw": differences,
        "mean_difference_mw": mean,
        "months_negative": sum(value < 0 for value in differences.values()),
        "gain_needed_mw": PW_GAIN_MW,
        "advance": advance,
    }
    if not advance:
        result["wording"] = (
            "the screen months alone (4 months, descriptive) did not favour recency weighting, "
            "and the full run was not made"
        )
    return result


def monthly_mean_mae(*, losses: pl.DataFrame, arm: str) -> dict[str, float]:
    """Return an arm's MAE of the median by month, averaged over the seeds, in MW."""
    frame = losses.filter((pl.col("system") == arm) & (pl.col("origin") == "09utc"))
    per_seed = frame.group_by("month", "seed").agg(mae=pl.col("ae").mean())
    table = per_seed.group_by("month").agg(mae=pl.col("mae").mean()).sort("month")
    return {str(month): float(mae) for month, mae in table.iter_rows()}


def pair_with_bounds(
    *, losses: pl.DataFrame, treatment: str, reference: str, months: list[str] | None = None
) -> dict[str, Any]:
    """Return an exploratory 95% contrast with the wider bounds, on the given months or all."""
    scoped = losses if months is None else losses.filter(pl.col("month").is_in(months))
    result = contrast(
        losses=scoped,
        origin="09utc",
        treatment=treatment,
        reference=reference,
        level=SECONDARY_LEVEL,
        block="month",
        sensitivities=False,
    )
    lower, upper = wider_bounds(result=result)
    result["wider_lower"], result["wider_upper"] = lower, upper
    return result


def step0_kept_epochs(
    *, root: Path, arm: str, months: list[str], seeds: tuple[int, ...]
) -> dict[str, float]:
    """Return the mean kept epoch (0-based) and the mean epochs run of an arm's step 0."""
    kept: list[int] = []
    run: list[int] = []
    for month in months:
        for seed in seeds:
            path = chain_dir(root=root, arm=arm, month=month, seed=seed) / "summary.json"
            summary = json.loads(path.read_text())
            step = next(entry for entry in summary["steps"] if entry["step"] == "pretrain")
            kept.append(int(step["best_epoch"]))
            run.append(int(step["epochs"]))
    return {"mean_kept_epoch": sum(kept) / len(kept), "mean_epochs_run": sum(run) / len(run)}


def require_finished(*, settings: RunSettings, root: Path, arm: str, months: list[str]) -> None:
    """Exit with the missing chains named unless every chain of the arm on the months has finished.

    Raises:
        SystemExit: With `EXIT_GATE` if a chain is missing.
    """
    missing = [
        f"{arm} {month} s{seed}"
        for month in months
        for seed in settings.seeds
        if not chain_done(folder=chain_dir(root=root, arm=arm, month=month, seed=seed))
    ]
    if missing:
        print(f"Refused: {len(missing)} chains are missing, e.g. {missing[:5]}", file=sys.stderr)
        sys.exit(EXIT_GATE)


def score_pw_screen(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score `K1-Pw` minus `K1-P` on the screen months and write the full run's gate."""
    months = list(settings.country.screen_months)
    for arm in (PW_ARM, P_ARM):
        require_finished(settings=settings, root=root, arm=arm, months=months)
    losses, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={PW_ARM: settings.seeds, P_ARM: settings.seeds},
        months=months,
        source=source,
        benchmark_systems=[],
    )
    pw, p = monthly_mean_mae(losses=losses, arm=PW_ARM), monthly_mean_mae(losses=losses, arm=P_ARM)
    result = pw_screen_decision(differences={month: pw[month] - p[month] for month in months})
    print(f"K1-Pw screen: {result}", flush=True)
    write_json(
        path=root / "scores" / "d1_pw_screen.json",
        payload={"interim": True, "descriptive": True, "months": months, **result},
    )


def score_pw_final(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score `K1-Pw` minus `K1-P` (37 and 41 months) and minus the comparator, exploratory."""
    months = list(settings.country.dev_months)
    unscreened = [month for month in months if month not in settings.country.screen_months]
    reference = comparator_arm(root=root)
    for arm in (PW_ARM, P_ARM):
        require_finished(settings=settings, root=root, arm=arm, months=months)
    national, _ = gather(
        settings=settings,
        root=root,
        arms_seeds=dict.fromkeys((PW_ARM, P_ARM, reference), settings.seeds),
        months=months,
        source=source,
        benchmark_systems=[],
    )
    on_37 = pair_with_bounds(losses=national, treatment=PW_ARM, reference=P_ARM, months=unscreened)
    on_41 = pair_with_bounds(losses=national, treatment=PW_ARM, reference=P_ARM)
    against_k1 = pair_with_bounds(losses=national, treatment=PW_ARM, reference=reference)
    payload = {
        "exploratory": True,
        "months": months,
        "reference_arm": reference,
        "pw_minus_p_37_months": on_37,
        "pw_minus_p_41_months": on_41,
        "pw_minus_k1": against_k1,
        "wording": pw_wording(result=on_37),
        "wording_k1": pw_against_k1_wording(result=against_k1),
        "step0_kept_epochs": {
            arm: step0_kept_epochs(root=root, arm=arm, months=months, seeds=settings.seeds)
            for arm in (PW_ARM, P_ARM)
        },
    }
    for name, result in (("Pw-P 37", on_37), ("Pw-P 41", on_41), ("Pw-K1", against_k1)):
        print_contrast(name=name, result=result)
    print(payload["wording"], flush=True)
    write_json(path=root / "scores" / "d1_pw_final.json", payload=payload)


def ns_reference_problems(
    *, ref_root: Path, months: list[str], seeds: tuple[int, ...], accepted: frozenset[str]
) -> list[str]:
    """Name every chain of 802's `k1-ns` that is missing, or whose fingerprint is not accepted.

    Args:
        ref_root: Experiment 802's data folder.
        months: The months the contrast needs.
        seeds: The seeds.
        accepted: The fingerprints passed with `--accept-fingerprint`.

    Returns:
        One line per problem; empty when every chain exists with an accepted, recorded fingerprint.
    """
    problems: list[str] = []
    for month in months:
        for seed in seeds:
            folder = chain_dir(root=ref_root, arm=NS_REFERENCE_ARM, month=month, seed=seed)
            name = f"{NS_REFERENCE_ARM} {month} s{seed}"
            if not chain_done(folder=folder):
                problems.append(f"{name}: no done.json")
                continue
            fingerprint = chain_fingerprint(folder=folder)
            if fingerprint is None:
                problems.append(f"{name}: done.json records no fingerprint")
            elif fingerprint not in accepted:
                problems.append(f"{name}: fingerprint {fingerprint} is not accepted")
    return problems


def score_ns(
    *,
    settings: RunSettings,
    root: Path,
    source: Path,
    accepted: frozenset[str],
    months: list[str],
    name: str,
) -> None:
    """Score `K1-P-Ns` minus `K1-Ns` and `K1-P-Ns` against NESO's forecast on the given months."""
    ref_root = experiment_dir(settings=replace(settings, experiment_slug=NS_REFERENCE_SLUG))
    problems = ns_reference_problems(
        ref_root=ref_root, months=months, seeds=settings.seeds, accepted=accepted
    )
    if problems:
        print(
            f"Refused: {len(problems)} of the reference chains of experiment 802 are unusable, "
            f"e.g. {problems[:5]}",
            file=sys.stderr,
        )
        sys.exit(EXIT_GATE)
    require_finished(settings=settings, root=root, arm=NS_ARM, months=months)
    ns_settings = replace(settings, arms=(*settings.arms, NS_REFERENCE_ARM_SETTINGS))
    own, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={NS_ARM: settings.seeds},
        months=months,
        source=source,
        benchmark_systems=["neso"],
    )
    reference, _ = gather(
        settings=ns_settings,
        root=ref_root,
        arms_seeds={NS_REFERENCE_ARM: settings.seeds},
        months=months,
        source=source,
        benchmark_systems=[],
    )
    losses = pl.concat([own, reference], how="vertical_relaxed")
    versus_ns = pair_with_bounds(losses=losses, treatment=NS_ARM, reference=NS_REFERENCE_ARM)
    versus_neso = pair_with_bounds(losses=losses, treatment=NS_ARM, reference="neso")
    payload = {
        "exploratory": True,
        "descriptive": True,
        "months": months,
        "accepted_fingerprints": sorted(accepted),
        "ns_minus_ns_reference": versus_ns,
        "ns_minus_neso": versus_neso,
        "wording": pw_wording(result=versus_ns).replace("recency weighting", "pre-training"),
    }
    for label, result in (("K1-P-Ns minus K1-Ns", versus_ns), ("K1-P-Ns minus NESO", versus_neso)):
        print_contrast(name=label, result=result)
    write_json(path=root / "scores" / f"d1_{name}.json", payload=payload)


def score_ns_screen(
    *, settings: RunSettings, root: Path, source: Path, accepted: frozenset[str]
) -> None:
    """Score `K1-P-Ns` against `K1-Ns` on the 4 screen months."""
    score_ns(
        settings=settings,
        root=root,
        source=source,
        accepted=accepted,
        months=list(settings.country.screen_months),
        name="ns_screen",
    )


def score_ns_final(
    *, settings: RunSettings, root: Path, source: Path, accepted: frozenset[str]
) -> None:
    """Score `K1-P-Ns` against `K1-Ns` on the 41 development months."""
    score_ns(
        settings=settings,
        root=root,
        source=source,
        accepted=accepted,
        months=list(settings.country.dev_months),
        name="ns_final",
    )


SCORERS: Final[dict[str, Callable[..., None]]] = {
    "d1c": score_d1c,
    "control_check": score_control_check,
    "screen": score_screen_d1,
    "final": score_final_d1,
    "d1e": score_d1e,
    "pw_screen": score_pw_screen,
    "pw_final": score_pw_final,
    "ns_screen": score_ns_screen,
    "ns_final": score_ns_final,
}


def main() -> None:
    """Run one D1 scoring mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--accept-fingerprint",
        action="append",
        default=[],
        help="a code fingerprint of finished chains the scorer may read besides the current one",
    )
    args = parser.parse_args()
    settings = D1_SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir, markers=D1_MARKERS
    )
    foreign = foreign_chains(root=root, accepted=frozenset(args.accept_fingerprint))
    if foreign:
        print(
            f"Refused: {len(foreign)} chains finished under other code, e.g. "
            f"{dict(list(foreign.items())[:3])}; rerun them or pass --accept-fingerprint <sha>.",
            file=sys.stderr,
        )
        sys.exit(EXIT_GATE)
    current = code_fingerprint()
    recorded = {
        chain_fingerprint(folder=done.parent) for done in root.glob("chains/*/*/s*/done.json")
    }
    print(
        f"Current code fingerprint {current[:12]}; chains also read under accepted fingerprints "
        f"{sorted(fp[:12] for fp in recorded if fp and fp != current)}",
        flush=True,
    )
    if args.smoke:
        print("The D1 smoke chains are read from their folders, not scored.", file=sys.stderr)
        sys.exit(EXIT_GATE)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    check_months(settings=settings, months=list(settings.country.dev_months), sealed=args.sealed)
    extra = {"accepted": frozenset(args.accept_fingerprint)} if args.mode in ACCEPTING_MODES else {}
    SCORERS[args.mode](settings=settings, root=root, source=source_dir(settings=settings), **extra)


if __name__ == "__main__":
    main()
