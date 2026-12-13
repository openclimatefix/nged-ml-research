"""Experiment 799, stage D1: score the D1 arms against `K1`, one fold at a time.

The scorer reuses `e00799_score` (the losses of a chain, the paired contrast, the month bootstrap,
and the t interval) and adds the contrasts of stage D1. Every D1 contrast but `C5` is exploratory,
sits outside the Bonferroni family, and is read through the wider of the 95% month-bootstrap
interval and the t interval over the 41 monthly differences (`wider_bounds`).

Modes (`--mode`):

- `d1c`: `D-C4`, `K1-E200` minus `K1`, on every development month; also the share of `K1-E200`
  chains whose first step stopped at the 200-epoch cap. If more than half stopped at the cap,
  `D-C4` is a lower bound on the effect of more training. Writes `scores/d1_e200.json`.

`--smoke` is not scored here: the stage-D1 smoke run is read by `e00799_score.py --smoke`.
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from e00799_d1_settings import D1_SETTINGS_BY_NAME, E200_ARM
from e00799_gate import (
    D1_MARKERS,
    EXIT_GATE,
    add_common_arguments,
    chain_dir,
    check_months,
    foreign_chains,
    gate_or_smoke,
)
from e00799_score import SECONDARY_LEVEL, contrast, gather, print_contrast, write_json
from e00799_settings import RunSettings
from e00799_world import source_dir

ModeType = Literal["d1c"]
MODES: Final[tuple[ModeType, ...]] = ("d1c",)
K1_ARM: Final[str] = "k1"
"""The reference arm of the D1 contrasts: K1's stored chains of stages A and B."""
HALF_OF_CHAINS: Final[float] = 0.5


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
        payload={"months": months, "D-C4": result, "epoch_limit": capped, "exploratory": True},
    )


SCORERS: Final[dict[str, Callable[..., None]]] = {"d1c": score_d1c}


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
    if args.smoke:
        print("The D1 smoke run is scored by e00799_score.py --smoke.", file=sys.stderr)
        sys.exit(EXIT_GATE)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    check_months(settings=settings, months=list(settings.country.dev_months), sealed=args.sealed)
    SCORERS[args.mode](settings=settings, root=root, source=source_dir(settings=settings))


if __name__ == "__main__":
    main()
