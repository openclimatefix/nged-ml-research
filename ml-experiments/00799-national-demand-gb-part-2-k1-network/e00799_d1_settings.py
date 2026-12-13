"""Experiment 799, stage D1: the arms, steps, stages, stop lines, and chains of the D1 plan.

Stage D1 adds exploratory and pre-trained arms to the K1 arms of stages A to E. Importing this
module reads no file. The arms of stage D1 are not in `e00799_settings.ARMS`, so stages A, B, and
E plan the same chains as before. `GB_799_D1` is `GB_799` with the D1 arms added, and the D1
scripts read their settings from `D1_SETTINGS_BY_NAME`.

- `k1-e200`: K1 with the first step's epoch cap raised from 100 to 200 (the exploratory arm of the
  plan; it needs no new weather data).
- `k1-p`: K1 pre-trained on ERA5 and 15-minute CAMS weather from 2015 (step 0), then K1's ENS
  step with frozen encoders, then the fine-tune. Step 0 stops 7 days before the fold's first day.
- `k1-p-placebo`: `k1-p` with each demand day's weather taken from the same ISO week and weekday
  of a donor ISO year (shuffled-year rule S4 of experiment 798).
- `k1-p-3mo`: `k1-p` with step 0 stopping 3 calendar months before the fold's first day, as
  experiment 798 did (the ERA5T sensitivity run).
- `k1-rerun`: K1's own steps under the D1 code, with the corrected public-holiday flag left out;
  the control check of the comparator, and the reference of the contrasts if the check fails.
"""

from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Final, Literal, cast

from e00799_settings import (
    ARMS,
    BASE_LR,
    FINE_TUNE_LR,
    GB_799,
    RECENT_DAYS,
    STEP_ENS,
    STEP_FINETUNE,
    Arm,
    Job,
    RowsType,
    RunSettings,
    Stage,
    StageType,
    Step,
    StepNameType,
    fold_first_day,
)

D1_FIRST_STEP_EPOCHS: Final[int] = 200
"""`K1-E200`'s first-step epoch cap, against `FIRST_STEP_MAX_EPOCHS` of 100 for K1."""
STEP_ENS_E200: Final[Step] = replace(STEP_ENS, max_epochs=D1_FIRST_STEP_EPOCHS)
"""K1's first step with up to 200 epochs; every other setting is K1's."""

STEP0_ROWS: Final[RowsType] = cast("RowsType", "era5")
"""The row kind of step 0: ERA5 and CAMS rows. `e00799_settings.RowsType` lists the ENS kinds."""
STEP0_NAME: Final[StepNameType] = cast("StepNameType", "pretrain")
STEP_ERA5_PRETRAIN: Final[Step] = Step(
    name=STEP0_NAME, rows=STEP0_ROWS, lr=BASE_LR, max_epochs=60, patience=8
)
"""Step 0: learning rate 5e-4, up to 60 epochs, patience 8, on ERA5 and CAMS rows, no mixer."""
STEP_P_ENS: Final[Step] = Step(
    name="ens",
    rows="ens_all",
    lr=FINE_TUNE_LR,
    fresh_mixer_lr=BASE_LR,
    frozen_encoders=True,
    max_epochs=60,
    patience=8,
)
"""The ENS step of the pre-trained arms: a fresh mixer at 5e-4, the weather and date-time encoders
frozen, the other weights at 2e-4, up to 60 epochs, patience 8."""
STEP_P_FINETUNE: Final[Step] = Step(
    name="finetune",
    rows="ens_recent",
    lr=FINE_TUNE_LR,
    frozen_encoders=True,
    max_epochs=60,
    patience=8,
    half_life_days=90.0,
    embargo_days=7,
    down_weight_days=7,
    down_weight=0.5,
    window_days=RECENT_DAYS,
)
"""The fine-tune of the pre-trained arms: encoders still frozen, up to 60 epochs, patience 8, the
90-day half-life, the 7-day embargo with half weight on the next 7 days, a 730-day window."""

E200_ARM: Final[str] = "k1-e200"
P_ARM: Final[str] = "k1-p"
PLACEBO_ARM: Final[str] = "k1-p-placebo"
P_3MONTH_ARM: Final[str] = "k1-p-3mo"
RERUN_ARM: Final[str] = "k1-rerun"
K1_ARM: Final[str] = "k1"
SMOKE_MONTH: Final[str] = "2025-07"
"""The fold of the D1 smoke run and of the control check (named before any D1 result exists)."""
CUTOFF_DAYS_BEFORE_FOLD: Final[int] = 7
"""Step 0 reads weather valid at least this many days before the fold's first day."""
CUTOFF_MONTHS_BEFORE_FOLD: Final[int] = 3
"""The cut-off of experiment 798, which `k1-p-3mo` repeats."""
EXIT_WEATHER_TABLES_ABSENT: Final[int] = 10
"""The exit code of a launcher or chain that needs the GB ERA5 and CAMS tables and finds none."""

STEPS_K1: Final[tuple[Step, ...]] = (STEP_ENS, STEP_FINETUNE)
STEPS_PRETRAINED: Final[tuple[Step, ...]] = (STEP_ERA5_PRETRAIN, STEP_P_ENS, STEP_P_FINETUNE)
STEPS_BY_D1_ARM: Final[dict[str, tuple[Step, ...]]] = {
    E200_ARM: (STEP_ENS_E200, STEP_FINETUNE),
    P_ARM: STEPS_PRETRAINED,
    PLACEBO_ARM: STEPS_PRETRAINED,
    P_3MONTH_ARM: STEPS_PRETRAINED,
    RERUN_ARM: STEPS_K1,
}
"""The steps of each D1 arm, in order."""

Step0SourceType = Literal["ens", "era5", "placebo"]


@dataclass(frozen=True)
class D1Arm(Arm):
    """An arm of stage D1; its steps come from `STEPS_BY_D1_ARM`.

    Attributes:
        step0_source: `ens` (no step 0), `era5` (step 0 on each demand day's own weather), or
            `placebo` (step 0 on the donor ISO year's weather).
        cutoff_days: Step 0 stops this many days before the fold's first day (when
            `cutoff_months` is None).
        cutoff_months: Step 0 stops this many calendar months before the fold's first day, or None.
        corrected_holidays: Whether the ENS rows carry the rule-based public-holiday flag.
    """

    step0_source: Step0SourceType = "ens"
    cutoff_days: int = CUTOFF_DAYS_BEFORE_FOLD
    cutoff_months: int | None = None
    corrected_holidays: bool = False

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return the arm's steps in order."""
        return STEPS_BY_D1_ARM[self.name]


def knot_freeze_index(*, arm: D1Arm) -> int:
    """Return the index of the step after which the old monthly knots freeze.

    Args:
        arm: The arm.

    Returns:
        The index of the first step that trains on every ENS row.

    Raises:
        ValueError: If no step trains on every ENS row.
    """
    for index, step in enumerate(arm.steps):
        if step.rows == "ens_all":
            return index
    msg = f"no step of {[step.name for step in arm.steps]} trains on every ENS row"
    raise ValueError(msg)


def step0_cutoff_date(*, arm: D1Arm, month: str) -> date:
    """Return the first local date that step 0 may not read: its cut-off.

    Args:
        arm: The arm.
        month: The fold's test month, `YYYY-MM`.

    Returns:
        The fold's first day minus `arm.cutoff_days`, or minus `arm.cutoff_months` calendar months.
    """
    first = fold_first_day(month=month)
    if arm.cutoff_months is None:
        return first - timedelta(days=arm.cutoff_days)
    index = first.year * 12 + first.month - 1 - arm.cutoff_months
    return date(index // 12, index % 12 + 1, 1)


D1_ARMS: Final[tuple[D1Arm, ...]] = (
    D1Arm(
        name=E200_ARM, label="K1-E200 (up to 200 first-step epochs)", origin="09utc", kind="control"
    ),
    D1Arm(
        name=P_ARM,
        label="K1-P (pre-trained on ERA5 and CAMS)",
        origin="09utc",
        kind="control",
        step0_source="era5",
        corrected_holidays=True,
    ),
    D1Arm(
        name=PLACEBO_ARM,
        label="K1-P placebo (shuffled-year weather)",
        origin="09utc",
        kind="control",
        step0_source="placebo",
        corrected_holidays=True,
    ),
    D1Arm(
        name=P_3MONTH_ARM,
        label="K1-P with the 3-month cut-off",
        origin="09utc",
        kind="control",
        step0_source="era5",
        cutoff_months=CUTOFF_MONTHS_BEFORE_FOLD,
        corrected_holidays=True,
    ),
    D1Arm(name=RERUN_ARM, label="K1 re-run under the D1 code", origin="09utc", kind="control"),
)
"""The arms of stage D1."""

GB_799_D1: Final[RunSettings] = replace(GB_799, arms=(*ARMS, *D1_ARMS))
"""`GB_799` with the D1 arms."""
D1_SETTINGS_BY_NAME: Final[dict[str, RunSettings]] = {"gb": GB_799_D1}
"""The settings a D1 script's `--country` argument may name."""

D1_STAGES: Final[tuple[Stage, ...]] = (
    Stage(
        name="D1ctl",
        content="control check of the comparator: K1 re-run on 2025-07, 3 seeds",
        chains=3,
        estimate_gpu_hours=0.05,
        estimate_gpu_hours_per_chain=0.015,
        stop_line_gpu_hours=0.1,
        starts_when="D1 markers recorded; look-ahead reports clean",
        ready=True,
    ),
    Stage(
        name="D1rerun",
        content="K1 re-run under the D1 code, 41 folds, 3 seeds (only if the control check failed)",
        chains=123,
        estimate_gpu_hours=0.9,
        estimate_gpu_hours_per_chain=0.0075,
        stop_line_gpu_hours=0.9,
        starts_when="the control check failed",
        ready=True,
    ),
    Stage(
        name="D1a",
        content="K1-P screen: 4 screen months, 3 seeds (futility gate only)",
        chains=12,
        estimate_gpu_hours=0.3,
        estimate_gpu_hours_per_chain=0.025,
        stop_line_gpu_hours=0.5,
        starts_when="the control check passed or the K1 re-run is done; weather tables validated",
        ready=True,
    ),
    Stage(
        name="D1b",
        content="K1-P on the other 37 folds, 3 seeds",
        chains=111,
        estimate_gpu_hours=2.8,
        estimate_gpu_hours_per_chain=0.025,
        stop_line_gpu_hours=5.0,
        starts_when="the screen advanced",
        ready=True,
    ),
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
    Stage(
        name="D1d",
        content="K1-P placebo, 41 folds, 3 seeds (exploratory, runs after K1-E200)",
        chains=123,
        estimate_gpu_hours=3.1,
        estimate_gpu_hours_per_chain=0.025,
        stop_line_gpu_hours=4.0,
        starts_when="K1-E200 done; weather tables validated",
        ready=True,
    ),
    Stage(
        name="D1e",
        content="K1-P with the 3-month cut-off, 4 screen months, 3 seeds (descriptive)",
        chains=12,
        estimate_gpu_hours=0.3,
        estimate_gpu_hours_per_chain=0.025,
        stop_line_gpu_hours=0.5,
        starts_when="the screen is done; weather tables validated",
        ready=True,
    ),
)
"""The stages of D1, with the plan's estimates and stop lines."""
D1_STOP_LINE_COUNTS: Final[dict[str, tuple[str, ...]]] = {"D1b": ("D1a", "D1b")}
"""A stage's stop line counts the logged hours of these stages (default: its own). The 5-hour line
of D1b is for every `K1-P` chain, the screen's 12 included."""
NEEDS_WEATHER_TABLES: Final[frozenset[str]] = frozenset({"D1smoke", "D1a", "D1b", "D1d", "D1e"})
"""The phases whose chains read the GB ERA5 and CAMS tables."""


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
    country = settings.country
    seeds = settings.seeds
    screen = list(country.screen_months)
    rest = [month for month in country.dev_months if month not in screen]
    plans: dict[str, tuple[str, list[str]]] = {
        "D1c": (E200_ARM, list(country.dev_months)),
        "D1ctl": (RERUN_ARM, [SMOKE_MONTH]),
        "D1rerun": (RERUN_ARM, list(country.dev_months)),
        "D1a": (P_ARM, screen),
        "D1b": (P_ARM, rest),
        "D1d": (PLACEBO_ARM, list(country.dev_months)),
        "D1e": (P_3MONTH_ARM, screen),
    }
    if phase == "D1smoke":
        return [Job(phase=phase, arm=arm.name, month=SMOKE_MONTH, seed=0) for arm in D1_ARMS]
    if phase not in plans:
        msg = f"{phase} is not a D1 stage"
        raise KeyError(msg)
    arm, months = plans[phase]
    return [Job(phase=phase, arm=arm, month=month, seed=seed) for month in months for seed in seeds]
