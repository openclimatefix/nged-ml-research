"""Experiment 799, stage D1: the arms, steps, stages, stop lines, and chains of the D1 plan.

Stage D1 adds exploratory and pre-trained arms to the K1 arms of stages A to E. Importing this
module reads no file. The arms of stage D1 are not in `e00799_settings.ARMS`, so stages A, B, and
E plan the same chains as before. `GB_799_D1` is `GB_799` with the D1 arms added, and the D1
scripts read their settings from `D1_SETTINGS_BY_NAME`.

- `k1-e200`: K1 with the first step's epoch cap raised from 100 to 200 (the exploratory arm of the
  plan; it needs no new weather data).
"""

from dataclasses import dataclass, replace
from typing import Final

from e00799_settings import (
    ARMS,
    GB_799,
    STEP_ENS,
    STEP_FINETUNE,
    Arm,
    Job,
    RunSettings,
    Stage,
    StageType,
    Step,
)

D1_FIRST_STEP_EPOCHS: Final[int] = 200
"""`K1-E200`'s first-step epoch cap, against `FIRST_STEP_MAX_EPOCHS` of 100 for K1."""
STEP_ENS_E200: Final[Step] = replace(STEP_ENS, max_epochs=D1_FIRST_STEP_EPOCHS)
"""K1's first step with up to 200 epochs; every other setting is K1's."""

E200_ARM: Final[str] = "k1-e200"
"""The name of the arm that trains K1's first step for up to 200 epochs."""
SMOKE_MONTH: Final[str] = "2025-07"
"""The fold of the D1 smoke run and of the control check (named before any D1 result exists)."""

STEPS_BY_D1_ARM: Final[dict[str, tuple[Step, ...]]] = {E200_ARM: (STEP_ENS_E200, STEP_FINETUNE)}
"""The steps of each D1 arm, in order."""


@dataclass(frozen=True)
class D1Arm(Arm):
    """An arm of stage D1; its steps come from `STEPS_BY_D1_ARM`."""

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return the arm's steps in order."""
        return STEPS_BY_D1_ARM[self.name]


D1_ARMS: Final[tuple[D1Arm, ...]] = (
    D1Arm(
        name=E200_ARM, label="K1-E200 (up to 200 first-step epochs)", origin="09utc", kind="control"
    ),
)
"""The arms of stage D1."""

GB_799_D1: Final[RunSettings] = replace(GB_799, arms=(*ARMS, *D1_ARMS))
"""`GB_799` with the D1 arms."""
D1_SETTINGS_BY_NAME: Final[dict[str, RunSettings]] = {"gb": GB_799_D1}
"""The settings a D1 script's `--country` argument may name."""

D1_STAGES: Final[tuple[Stage, ...]] = (
    Stage(
        name="D1c",
        content="K1-E200, 41 folds, 3 seeds (exploratory, outside the contrast family)",
        chains=123,
        estimate_gpu_hours=1.8,
        estimate_gpu_hours_per_chain=0.015,
        stop_line_gpu_hours=3.0,
        starts_when="D1 markers recorded; look-ahead reports clean",
        ready=True,
    ),
)
"""The stages of D1, with the plan's estimates and stop lines."""
D1_STOP_LINE_COUNTS: Final[dict[str, tuple[str, ...]]] = {}
"""A stage's stop line counts the logged hours of these stages (default: its own)."""


def plan_jobs_d1(*, settings: RunSettings, phase: StageType) -> list[Job]:
    """Return the chains of one D1 stage, in the order the launcher starts them.

    Args:
        settings: The run settings (`GB_799_D1`).
        phase: A D1 stage, or `D1smoke`.

    Returns:
        The jobs, month by month and seed by seed.

    Raises:
        KeyError: If the phase is not a D1 stage.
    """
    months = list(settings.country.dev_months)
    seeds = settings.seeds
    if phase == "D1c":
        return [
            Job(phase=phase, arm=E200_ARM, month=month, seed=seed)
            for month in months
            for seed in seeds
        ]
    if phase == "D1smoke":
        return [Job(phase=phase, arm=arm.name, month=SMOKE_MONTH, seed=0) for arm in D1_ARMS]
    msg = f"{phase} is not a D1 stage"
    raise KeyError(msg)
