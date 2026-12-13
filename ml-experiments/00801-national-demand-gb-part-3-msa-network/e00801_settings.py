"""Experiment 801: the arms, the grid, the recipe, the stages, and the stop lines, as data.

Great Britain's country settings, the forecast origin, and the recipe come from experiment 799's
`RunSettings` (`GB_799`), which `MsaSettings.base` holds re-keyed to experiment 801: its experiment
id, data folder, and stop line are 801's, and the rest (the origins, the first ENS day, the
development and screen months, the lockdown windows) is 799's. Every 799 helper that takes a
`RunSettings` therefore reads 801's folder where it needs one when it is given `base`, and the
rows and vintage tables of experiment 799 where the caller passes 799's output root. Importing this
module reads no file.

The recipe is experiment 799's two steps (experiment 710's arm `FTh90d`, with experiment 677's
embargo in step 2), with step 1 capped at 60 epochs as experiment 780 capped it (experiment 799's
K1 allows 100). One sample is one series and one target day, the grid of 15 rows by 25 columns that
experiment 713's network reads, and a batch holds `batch_samples` samples (experiment 713's 256).

The arms:

- `m`, the axial-attention network on the 14 days before the target day;
- `q`, the placebo: rows 1 and 7 (the day before and the week before) kept, the other 12 history
  rows drawn at random, without repeats, from days that lie 16 to 366 days before the target day,
  with a fixed seed per target day;
- `k`, the read-out without attention: experiment 713's arm `K`, whose two blocks keep their
  transition layers and lose both attentions.

K1 is the reference: experiment 799's stored forecasts of arm `k1`, read from its chain files.
"""

from dataclasses import dataclass, replace
from typing import Final, Literal

from e00799_settings import (
    GB_799,
    STEP_ENS,
    STEP_FINETUNE,
    Arm,
    GbOrigin,
    RunSettings,
    Step,
)

PhaseType = Literal["screen", "main", "comparison"]
ArmKindType = Literal["main", "placebo", "readout"]
HistoryDrawType = Literal["recent", "placebo_keep_day_and_week", "placebo_all"]
SwitchesType = Literal["M", "K"]

EXPERIMENT_ID: Final[int] = 801
EXPERIMENT_SLUG: Final[str] = "00801-national-demand-gb-part-3-msa-network"
N_HISTORY: Final[int] = 14
"""History rows of the grid: the 14 British calendar days before the target day, newest first."""
N_COLUMNS: Final[int] = 25
"""Columns of the grid: one per hour of the British day; column 24 only on the autumn change."""
EXTRA_COLUMN: Final[int] = 24
"""The column of the repeated local hour on the day the clocks go back."""
KEPT_PLACEBO_AGES: Final[tuple[int, ...]] = (1, 7)
"""The ages (days before the target day) that the placebo `q` keeps: the day before and the week
before, which K1 also reads."""
BATCH_SAMPLES: Final[int] = 256
"""Samples per batch, experiment 713's `BATCH`."""
STEP_1_MAX_EPOCHS: Final[int] = 60
"""The first step's epoch cap, as in experiment 780 (experiment 799's K1 allows 100)."""
STEP_ENS_801: Final[Step] = replace(STEP_ENS, max_epochs=STEP_1_MAX_EPOCHS)
"""Step 1: every weight from scratch on every ENS row, flat weights, up to 60 epochs."""
STEPS: Final[tuple[Step, ...]] = (STEP_ENS_801, STEP_FINETUNE)
"""The two steps of every arm."""
REFERENCE_ARM: Final[str] = "k1"
"""The name of K1 in experiment 799's chain folders and in the loss frames."""

N_PLANNED: Final[int] = 3
"""The planned contrasts C1, C2, and C3."""
CONTRAST_LEVEL: Final[float] = round(100.0 - 5.0 / N_PLANNED, 2)
"""98.33%: Bonferroni across the three planned contrasts."""
C1_FACTOR: Final[float] = 0.98
"""C1 compares `M` with this multiple of K1's loss: the 2% threshold of the plan."""
N_RESAMPLES: Final[int] = 20_000
SCREEN_RATIO_LIMIT: Final[float] = 1.2
"""The futility gate: `M` advances unless its screen MAE exceeds this multiple of K1's."""
SCREEN_FAILED_CHAIN_SHARE: Final[float] = 0.05
"""The futility gate: the screen stops when more than this share of its chains still fail."""

SCREEN_STOP_LINE_GPU_HOURS: Final[float] = 5.0
MAIN_STOP_LINE_GPU_HOURS: Final[float] = 15.0
SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS: Final[float] = 18.0
COMPARISON_STOP_LINE_GPU_HOURS: Final[float] = 26.0
"""The stop lines of the stages A, B, A and B together, and C, in GPU-process-hours."""
APPROVAL_FILE: Final[str] = "approvals/comparison.json"
"""The file, under the experiment's data folder, that the manager writes to approve stage C."""


@dataclass(frozen=True)
class MsaArm:
    """One arm: its origin, its network switches, and its history rows.

    Attributes:
        name: The arm's name in folder and prediction-set names.
        label: The arm's name on the plan page.
        kind: `main` (`M`), `placebo` (`Q`), or `readout` (`K`).
        switches: The key of experiment 713's `ARM_SWITCHES`: `M` (both attentions) or `K` (none).
        draw: How the 14 history rows are chosen.
        origin: The forecast origin, which names experiment 799's origin.
    """

    name: str
    label: str
    kind: ArmKindType
    switches: SwitchesType = "M"
    draw: HistoryDrawType = "recent"
    origin: Literal["09utc"] = "09utc"

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return the arm's steps in order."""
        return STEPS

    def as_k1_arm(self) -> Arm:
        """Return the 799 `Arm` of the same name and origin, for 799's layout function.

        Returns:
            An arm with K1's layout: no column dropped or added.
        """
        return Arm(name=self.name, label=self.label, origin=self.origin, kind="main")


ARMS: Final[tuple[MsaArm, ...]] = (
    MsaArm(name="m", label="M", kind="main"),
    MsaArm(name="q", label="Q", kind="placebo", draw="placebo_keep_day_and_week"),
    MsaArm(name="k", label="K", kind="readout", switches="K"),
)
"""The three arms. There is no placebo `p`, no day-of-year control, and no ablation arm."""
MAIN_ARM: Final[str] = "m"
SCREEN_ARMS: Final[tuple[str, ...]] = ("m", "q", "k")
"""The arms of the four screen months."""
MAIN_PHASE_ARMS: Final[tuple[str, ...]] = ("m",)
"""The arm of the other 37 development months."""
COMPARISON_ARMS: Final[tuple[str, ...]] = ("q", "k")
"""The arms of the other 37 development months in the comparison phase."""


@dataclass(frozen=True)
class Stage:
    """One stage of the plan.

    Attributes:
        name: `screen`, `main`, or `comparison`.
        letter: The plan's letter, `A`, `B`, or `C`.
        content: What the stage runs.
        chains: The number of chains.
        estimate_gpu_hours: The plan's estimate, in GPU-process-hours.
        estimate_gpu_hours_per_chain: The plan's estimate of the stage's first chain.
        stop_line_gpu_hours: The stage's own stop line.
        starts_when: The condition the plan states.
        needs_approval: Whether the launcher refuses the stage without the manager's approval file.
    """

    name: PhaseType
    letter: str
    content: str
    chains: int
    estimate_gpu_hours: float
    estimate_gpu_hours_per_chain: float
    stop_line_gpu_hours: float
    starts_when: str
    needs_approval: bool = False


STAGES: Final[tuple[Stage, ...]] = (
    Stage(
        name="screen",
        letter="A",
        content="M, Q, and K on 2025-01, 2025-04, 2025-07, and 2025-10 with 3 seeds",
        chains=36,
        estimate_gpu_hours=3.7,
        estimate_gpu_hours_per_chain=0.114,
        stop_line_gpu_hours=SCREEN_STOP_LINE_GPU_HOURS,
        starts_when="plan reviewed, code reviewed, smoke test passed",
    ),
    Stage(
        name="main",
        letter="B",
        content="M on the other 37 development months with 3 seeds",
        chains=111,
        estimate_gpu_hours=12.7,
        estimate_gpu_hours_per_chain=0.114,
        stop_line_gpu_hours=MAIN_STOP_LINE_GPU_HOURS,
        starts_when="stage A passes its futility gate",
    ),
    Stage(
        name="comparison",
        letter="C",
        content="Q and K on the other 37 development months with 3 seeds",
        chains=222,
        estimate_gpu_hours=21.8,
        estimate_gpu_hours_per_chain=0.098,
        stop_line_gpu_hours=COMPARISON_STOP_LINE_GPU_HOURS,
        starts_when="the manager approves, after reading stage B",
        needs_approval=True,
    ),
)
"""The stages. The per-chain estimates scale experiment 780's measured rates by 15/13."""


@dataclass(frozen=True)
class MsaSettings:
    """Everything 801's code needs besides Great Britain's `CountrySettings`.

    Attributes:
        base: Experiment 799's run settings re-keyed to experiment 801.
        arms: Every arm of the experiment.
        reference_experiment_id: The experiment whose stored K1 forecasts are the reference.
        seeds: The seeds of every arm.
        chain_gpu_gb: The default GPU memory cap of one chain, in GB.
        batch_samples: Samples per batch.
        placebo_min_age: The youngest age, in days before the target day, a placebo row may take.
        placebo_max_age: The oldest such age.
        placebo_seed: The first entry of every placebo draw's seed; the target day's ordinal is
            the second.
        attention_seed: The seed whose chains store their national attention weights.
    """

    base: RunSettings
    arms: tuple[MsaArm, ...]
    reference_experiment_id: int = 799
    seeds: tuple[int, ...] = (0, 1, 2)
    chain_gpu_gb: float = 3.0
    batch_samples: int = BATCH_SAMPLES
    placebo_min_age: int = 16
    placebo_max_age: int = 366
    placebo_seed: int = EXPERIMENT_ID
    attention_seed: int = 0

    @property
    def experiment_id(self) -> int:
        """Return this experiment's id."""
        return self.base.experiment_id

    @property
    def experiment_slug(self) -> str:
        """Return this experiment's data folder name."""
        return self.base.experiment_slug

    @property
    def origin(self) -> GbOrigin:
        """Return the forecast origin of every arm (09:00 UTC)."""
        return self.base.origin(name="09utc")

    def arm(self, *, name: str) -> MsaArm:
        """Return the arm called `name`.

        Args:
            name: An arm name such as `m`.

        Returns:
            The arm.

        Raises:
            KeyError: If no arm has that name.
        """
        for arm in self.arms:
            if arm.name == name:
                return arm
        msg = f"no arm called {name!r}; the arms are {[arm.name for arm in self.arms]}"
        raise KeyError(msg)

    def stage(self, *, phase: str) -> Stage:
        """Return the stage of a phase.

        Args:
            phase: `screen`, `main`, or `comparison`.

        Returns:
            The stage.

        Raises:
            KeyError: If no stage has that name.
        """
        for stage in STAGES:
            if stage.name == phase:
                return stage
        msg = f"no stage called {phase!r}; the stages are {[stage.name for stage in STAGES]}"
        raise KeyError(msg)


GB_801: Final[MsaSettings] = MsaSettings(
    base=replace(
        GB_799,
        experiment_id=EXPERIMENT_ID,
        experiment_slug=EXPERIMENT_SLUG,
        stop_line_gpu_hours=SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS,
    ),
    arms=ARMS,
)
"""Great Britain's settings."""

SETTINGS_BY_NAME: Final[dict[str, MsaSettings]] = {"gb": GB_801}
"""The settings a script's `--country` argument may name."""


@dataclass(frozen=True)
class Job:
    """One chain: one arm, fold, and seed.

    Attributes:
        phase: The stage the chain belongs to.
        arm: The arm's name.
        month: The fold's test month, `YYYY-MM`.
        seed: The seed.
    """

    phase: PhaseType
    arm: str
    month: str
    seed: int


def plan_jobs(*, settings: MsaSettings, phase: PhaseType) -> list[Job]:
    """Return the chains of one phase, in the order the launcher starts them.

    Args:
        settings: The run settings.
        phase: `screen` (`m`, `q`, and `k` on the four screen months), `main` (`m` on the other 37
            development months), or `comparison` (`q` and `k` on those 37 months), every seed.

    Returns:
        The jobs, with `m` before the other arms so that the first chain measures the cost of `m`.
    """
    country = settings.base.country
    others = [month for month in country.dev_months if month not in country.screen_months]
    if phase == "screen":
        months, arms = list(country.screen_months), SCREEN_ARMS
    elif phase == "main":
        months, arms = others, MAIN_PHASE_ARMS
    else:
        months, arms = others, COMPARISON_ARMS
    return [
        Job(phase=phase, arm=arm, month=month, seed=seed)
        for month in months
        for seed in settings.seeds
        for arm in arms
    ]
