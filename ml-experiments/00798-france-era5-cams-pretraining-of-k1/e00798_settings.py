"""Experiment 798: the arms, the recipes, the phases, and the stop line, as data.

Experiment 798 asks whether pre-training K1 (experiment 779's neural network for French national
demand) on ERA5 and CAMS weather lowers its error. It reuses experiment 779's `RunSettings`,
`Step`, and `Arm`, and adds four arms:

- `k1`: K1's two steps, `STEP_ENS` then `STEP_FINETUNE`. Experiment 798 reads K1's stored chains
  from experiment 779's folder and re-fits only one fold of three seeds as a control check.
- `l`: K1's recipe with the ENS step's epoch cap raised to 120.
- `p`: step 0 on ERA5 and CAMS rows, then 779's station-control ENS step and fine-tune.
- `placebo`: the recipe of `p`, with the weather of each demand day taken from the same ISO week
  and weekday of another year.

Importing this module reads no file.
"""

from dataclasses import dataclass, replace
from datetime import date
from typing import Final, Literal, cast

from e00779_settings import (
    FRANCE_779,
    STEP_ENS,
    STEP_FINETUNE,
    STEP_STATION_ENS,
    STEP_STATION_FINETUNE,
    STEP_STATION_PRETRAIN,
    Arm,
    RowsType,
    RunSettings,
    Step,
)

Phase798Type = Literal["smoke", "control_check", "stage_a", "stage_b", "k1_rerun"]
"""The launcher's phases. `k1_rerun` runs only if the control check fails."""
ArmSourceType = Literal["ens", "era5", "placebo"]
"""Where step 0's weather comes from: none (`ens`), ERA5 and CAMS, or the placebo's donor years."""

FIRST_DEMAND_DAY: Final[date] = date(2015, 1, 15)
"""Step 0's first demand day: 14 days of warm-up after the first ERA5 day, 2015-01-01."""
FIRST_WEATHER_DAY: Final[date] = date(2015, 1, 1)
"""The first day of experiment 789's ERA5 and CAMS tables."""
STEP0_CUTOFF_MONTHS: Final[int] = 3
"""Step 0's rows end this many calendar months before the fold's first day, because ERA5 final
values arrive about three months after the day they describe."""
MAX_GPU_PROCESSES: Final[int] = 2
"""The most chains that run on the GPU at once."""
SEED_STRIDE: Final[int] = 1000
"""A step's seed is `seed * SEED_STRIDE + step index`, as in experiment 779."""
PRETRAINING_ROWS: Final[tuple[str, ...]] = ("era5", "station")
"""The row kinds whose steps train the pre-training mixer, `mixer_pre`."""

ERA5_ROWS: Final[RowsType] = cast("RowsType", "era5")
"""The row kind of step 0. Experiment 779's `RowsType` lists `station`, `ens_all`, and
`ens_recent`; the cast adds `era5` without editing 779's file."""

STEP_ERA5_PRETRAIN: Final[Step] = replace(STEP_STATION_PRETRAIN, rows=ERA5_ROWS)
"""Step 0: learning rate 5e-4, up to 60 epochs, patience 8, on ERA5 and CAMS rows."""
STEP_L_ENS: Final[Step] = replace(STEP_ENS, max_epochs=120)
"""Arm `l`'s ENS step: K1's `STEP_ENS` with up to 120 epochs."""

STEPS_K1: Final[tuple[Step, ...]] = (STEP_ENS, STEP_FINETUNE)
STEPS_L: Final[tuple[Step, ...]] = (STEP_L_ENS, STEP_FINETUNE)
STEPS_PRETRAINED: Final[tuple[Step, ...]] = (
    STEP_ERA5_PRETRAIN,
    STEP_STATION_ENS,
    STEP_STATION_FINETUNE,
)
"""The three steps of `p` and `placebo`: the ENS step freezes the weather and date-time encoders
and trains a fresh mixer, and the fine-tune keeps them frozen."""

ARMS_798: Final[tuple[Arm, ...]] = (
    Arm(name="k1", label="K1 control", origin="08utc", kind="main"),
    Arm(name="l", label="L (longer K1)", origin="08utc", kind="control"),
    Arm(name="p", label="P (ERA5 and CAMS pre-training)", origin="08utc", kind="control"),
    Arm(name="placebo", label="placebo (derangement of years)", origin="08utc", kind="control"),
)
"""The four arms. None of them sets `station_pretraining`, so 779's `layout_for` returns K1's
layout for each, and `e00798_world.step0_layout` removes the mixer columns from step 0."""
STEPS_BY_ARM: Final[dict[str, tuple[Step, ...]]] = {
    "k1": STEPS_K1,
    "l": STEPS_L,
    "p": STEPS_PRETRAINED,
    "placebo": STEPS_PRETRAINED,
}
SOURCE_BY_ARM: Final[dict[str, ArmSourceType]] = {
    "k1": "ens",
    "l": "ens",
    "p": "era5",
    "placebo": "placebo",
}
SCORED_ARMS: Final[tuple[str, ...]] = ("k1", "l", "p", "placebo")
NEW_ARMS: Final[tuple[str, ...]] = ("p", "placebo", "l")
"""The arms of stages A and B, in the order the launcher starts them."""
K1_ARM: Final[str] = "k1"
K1_STORED_SETTINGS: Final[RunSettings] = FRANCE_779
"""Experiment 779's settings, whose data folder holds K1's stored chains."""

FRANCE_798: Final[RunSettings] = replace(
    FRANCE_779,
    experiment_id=798,
    experiment_slug="00798-france-era5-cams-pretraining-of-k1",
    station_first_day=FIRST_DEMAND_DAY,
    stop_line_gpu_hours=8.0,
    arms=ARMS_798,
)
"""France's run settings for experiment 798. `station_first_day` is step 0's first demand day, so
that 779's `station_frame` builds the demand rows of step 0."""
SETTINGS_BY_NAME_798: Final[dict[str, RunSettings]] = {"france": FRANCE_798}
"""The settings a script's `--country` argument may name."""

CONTROL_CHECK_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
CONTROL_CHECK_TOLERANCE_MW: Final[float] = 25.0
"""The control check passes if the 3-seed mean monthly MAE is within this of the stored value and
each seed lies within the stored seeds' range widened by this."""
STAGE_A_FUTILITY_MW: Final[float] = 50.0
"""Stage A advances unless P's 3-seed mean MAE exceeds K1's by more than this (MW)."""
STAGE_A_FAILURE_SHARE: Final[float] = 0.05
"""Stage A advances unless more than this share of its chains fail."""


@dataclass(frozen=True)
class Job798:
    """One chain: one arm, fold, and seed.

    Attributes:
        phase: The launcher phase the chain belongs to.
        arm: The arm's name.
        month: The fold's test month, `YYYY-MM`.
        seed: The seed.
    """

    phase: Phase798Type
    arm: str
    month: str
    seed: int


def steps_for(*, arm: Arm) -> tuple[Step, ...]:
    """Return an arm's steps in order.

    Args:
        arm: One of `ARMS_798`.

    Returns:
        The arm's steps.
    """
    return STEPS_BY_ARM[arm.name]


def is_pretraining(*, step: Step) -> bool:
    """Return whether a step trains the pre-training mixer, which reads no mixer column.

    Args:
        step: The step.

    Returns:
        True for step 0 (ERA5 rows) and for 779's station rows; False otherwise.
    """
    return step.rows in PRETRAINING_ROWS


def knot_freeze_index(*, steps: tuple[Step, ...]) -> int:
    """Return the index of the step after which the old monthly knots freeze.

    K1 freezes them after its ENS step, which is its first step. In the three-step arms the ENS
    step is the second, so a step 0 on ERA5 rows trains every knot and the old knots freeze after
    index 1.

    Args:
        steps: The arm's steps.

    Returns:
        The index of the first step whose rows are every ENS row.

    Raises:
        ValueError: If no step trains on every ENS row.
    """
    for index, step in enumerate(steps):
        if step.rows == "ens_all":
            return index
    msg = f"no step of {[step.name for step in steps]} trains on every ENS row"
    raise ValueError(msg)


def step0_cutoff(*, month: str) -> date:
    """Return step 0's cut-off: the fold's first day minus `STEP0_CUTOFF_MONTHS` calendar months.

    Args:
        month: The fold's test month, `YYYY-MM`.

    Returns:
        The first day of the month three months earlier; step 0's rows end before it.
    """
    year, number = (int(part) for part in month.split("-"))
    index = year * 12 + (number - 1) - STEP0_CUTOFF_MONTHS
    return date(index // 12, index % 12 + 1, 1)


def plan_jobs_798(*, settings: RunSettings, phase: Phase798Type) -> list[Job798]:
    """Return the chains of one phase, in the order the launcher starts them.

    Args:
        settings: The run settings.
        phase: `smoke` (one chain of every arm on the first screen month), `control_check` (K1 on
            the first screen month with `CONTROL_CHECK_SEEDS`), `stage_a` (`p`, `placebo`, and `l`
            on the screen months, every seed), `stage_b` (the same arms on the other months), or
            `k1_rerun` (K1 on every development month, if the control check fails).

    Returns:
        The jobs.
    """
    country = settings.country
    screen = list(country.screen_months)
    rest = [month for month in country.dev_months if month not in screen]
    if phase == "smoke":
        return [Job798(phase=phase, arm=arm.name, month=screen[0], seed=0) for arm in settings.arms]
    if phase == "control_check":
        return [
            Job798(phase=phase, arm=K1_ARM, month=screen[0], seed=seed)
            for seed in CONTROL_CHECK_SEEDS
        ]
    if phase == "k1_rerun":
        return [
            Job798(phase=phase, arm=K1_ARM, month=month, seed=seed)
            for month in country.dev_months
            for seed in settings.seeds
        ]
    months = screen if phase == "stage_a" else rest
    return [
        Job798(phase=phase, arm=arm, month=month, seed=seed)
        for month in months
        for seed in settings.seeds
        for arm in NEW_ARMS
    ]
