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

`--smoke` is not scored here: the stage-D1 smoke run is read by `e00799_score.py --smoke`.
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl
from e00799_d1_settings import (
    D1_SETTINGS_BY_NAME,
    E200_ARM,
    K1_ARM,
    P_3MONTH_ARM,
    P_ARM,
    PLACEBO_ARM,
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

ModeType = Literal["d1c", "control_check", "screen", "final", "d1e"]
MODES: Final[tuple[ModeType, ...]] = ("d1c", "control_check", "screen", "final", "d1e")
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

    The bounds of D-C2 to D-C4 are the wider ones (`wider_bounds`); C5's lower bound is its
    bootstrap bound, and its upper bound is the wider one. The outcomes are (1)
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
    # C5 is a family contrast at 99.29%: its lower bound is the bootstrap bound, and its upper bound
    # is the wider of the two, which is the sign-agreement rule of `zero_threshold_verdict`.
    c5_low = float(c5["bootstrap_lower"])
    c5_high = wider_bounds(result=c5)[1]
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


SCORERS: Final[dict[str, Callable[..., None]]] = {
    "d1c": score_d1c,
    "control_check": score_control_check,
    "screen": score_screen_d1,
    "final": score_final_d1,
    "d1e": score_d1e,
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
        print("The D1 smoke run is scored by e00799_score.py --smoke.", file=sys.stderr)
        sys.exit(EXIT_GATE)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    check_months(settings=settings, months=list(settings.country.dev_months), sealed=args.sealed)
    SCORERS[args.mode](settings=settings, root=root, source=source_dir(settings=settings))


if __name__ == "__main__":
    main()
