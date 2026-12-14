"""Experiment 803: the arms, the stages, the contrasts, and the constants of the plan.

The plan is `docs/ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum/
result.md`. The run settings are experiment 799's `GB_799`, unchanged, so the folds, the origin, the
embargo, the held weeks, and the tables are 799's. The constants here are the plan's own.
"""

from dataclasses import dataclass
from typing import Final, Literal

from e00799_settings import (
    BASE_LR,
    GB_799,
    HELD_WEEK_ANCHOR,
    HELD_WEEK_PERIOD,
    NATIONAL_SERIES_ID,
    SCREEN_MONTHS,
    WEIGHT_DECAY,
    RunSettings,
)

EXPERIMENT_ID: Final[int] = 803
EXPERIMENT_SLUG: Final[str] = "00803-national-demand-gb-part-4-group-forecasts-then-sum"
INPUT_ROOT_SLUG: Final[str] = "00799-national-demand-gb-part-2-k1-network"
"""Experiment 799's data folder: its built tables and stored K1 chains, which 803 only reads."""
REFERENCE_ROOT_SLUG: Final[str] = "00802-national-demand-gb-part-2b-pvlive-oracle"
"""Experiment 802's data folder: its stored `K1-Ns` chains (K1 plus NESO's embedded solar forecast),
the comparator of the contrasts, which 803 only reads."""
NESO_SOLAR_COLUMNS: Final[tuple[str, ...]] = ("embedded_solar_forecast_gw",)
"""NESO's embedded solar forecast for the target hour. NESO publishes it for Great Britain only, so
every group row carries the same national value."""
REFERENCE_ARM: Final[str] = "k1-ns"
"""The comparator in the contrasts: experiment 802's `K1-Ns`."""
SECOND_REFERENCE_ARM: Final[str] = "k1"
"""Experiment 799's K1, the second reference."""
RUN: Final[RunSettings] = GB_799
"""The run settings 803 reuses."""

GROUP_IDS: Final[tuple[str, ...]] = tuple(
    series for series in RUN.country.series_ids if series != NATIONAL_SERIES_ID
)
"""The 14 GSP groups."""
N_GROUPS: Final[int] = len(GROUP_IDS)

# Out-of-fold split of stage 2's training weeks.
OOF_GROUPS: Final[int] = 4
OOF_GROUP_LADDER: Final[tuple[int, ...]] = (4, 5, 6, 7, 8)
"""Out-of-fold group counts, tried in order until every network has `MIN_OOF_TRAIN_HOURS`."""
OOF_BLOCK_DAYS: Final[int] = 28
"""A block is 4 weeks; block number modulo `OOF_GROUPS` gives the group."""
OOF_EMBARGO_DAYS: Final[int] = 3
MIN_OOF_TRAIN_HOURS: Final[int] = 10_000
"""The 10,000-hour rule applies to an out-of-fold network's training rows."""

# What stage 2 reads from stage 1: the mean, log standard deviation, and skewness per group.
MOMENTS: Final[tuple[str, ...]] = ("mean", "log_sd", "skew")
SKEW_LIMIT: Final[float] = 5.0
STAGE2_INPUTS: Final[int] = N_GROUPS * len(MOMENTS)
"""42 inputs."""

# Stage 2's recipe.
STAGE2_LR: Final[float] = BASE_LR
STAGE2_WEIGHT_DECAY: Final[float] = WEIGHT_DECAY
STAGE2_BATCH: Final[int] = 2_048
STAGE2_MAX_EPOCHS: Final[int] = 200
STAGE2_PATIENCE: Final[int] = 10
STAGE2_HIDDEN: Final[int] = 128
STAGE2_DROPOUT: Final[float] = 0.1
RIDGE_ALPHA: Final[float] = 0.01
"""The ridge penalty per training row, on features that are about unit scale."""

# H3's recipe.
H3_STAGE1_LR: Final[float] = 2e-5
H3_STAGE2_LR: Final[float] = 1e-4
H3_MAX_EPOCHS: Final[int] = 15
H3_PATIENCE: Final[int] = 3
H3_BATCH: Final[int] = 512
"""National hours per batch; each hour carries its 14 group rows."""

ArmKindType = Literal["main", "control", "descriptive"]
StageType = Literal["S", "F"]


@dataclass(frozen=True)
class Arm:
    """One arm of the experiment.

    Attributes:
        name: The arm's name in folder and prediction-set names.
        label: The arm's name on the plan page.
        kind: `main` (in the family), `control` (screen only), or `descriptive`.
        encoders: Whether stage 2 reads the national weather and calendar columns.
        stage2_rows: `oof` (out-of-fold forecasts), `insample` (stage 1's forecasts of its own
            training rows), or `held` (only the held weeks, forecast by the all-rows network).
        stage1: `groups` (the 14 groups only) or `all15` (K1 on all 15 series).
        joint: Whether stage 1 and stage 2 then train together on the national loss.
        group_loss_weight: The weight of the group loss in the joint training.
    """

    name: str
    label: str
    kind: ArmKindType
    encoders: bool
    stage2_rows: Literal["oof", "insample", "held"] = "oof"
    stage1: Literal["groups", "all15"] = "groups"
    joint: bool = False
    group_loss_weight: float = 0.0


ARMS: Final[tuple[Arm, ...]] = (
    Arm(name="h1", label="H1", kind="main", encoders=True),
    Arm(name="h2", label="H2", kind="main", encoders=False),
    Arm(name="h3a", label="H3a", kind="control", encoders=True, joint=True, group_loss_weight=0.0),
    Arm(name="h3b", label="H3b", kind="control", encoders=True, joint=True, group_loss_weight=1.0),
    Arm(name="h1-ins", label="H1-ins", kind="control", encoders=True, stage2_rows="insample"),
    Arm(name="h1-held", label="H1-held", kind="control", encoders=True, stage2_rows="held"),
    Arm(name="h1-all15", label="H1-all15", kind="main", encoders=True, stage1="all15"),
)
"""The arms. `H0` and the plain sum are references that the chain computes from `H1`'s inputs."""
ARM_BY_NAME: Final[dict[str, Arm]] = {arm.name: arm for arm in ARMS}
SCREEN_ARMS: Final[tuple[str, ...]] = tuple(arm.name for arm in ARMS)
FULL_ARMS: Final[tuple[str, ...]] = ("h1", "h2", "h1-all15")
"""The full run's arms; `H3a` and `H3b` kept `H1`'s weights in the screen, so they stay there."""

# The five planned contrasts: (name, treatment, reference). `k1-ns` is 802's K1-Ns.
CONTRASTS: Final[tuple[tuple[str, str, str], ...]] = (
    ("C1", "h1", "k1-ns"),
    ("C2", "h2", "k1-ns"),
    ("C3", "h1-all15", "k1-ns"),
    ("C4", "h1-all15", "h1"),
    ("C5", "h1", "h2"),
)
DESCRIPTIVE_CONTRASTS: Final[tuple[tuple[str, str, str], ...]] = (
    ("D1", "k1-ns", "k1"),
    ("D2", "h1", "k1"),
)
"""Outside the family: 802's K1-Ns against 799's K1 (what the input alone does), and `H1` against
799's K1. They use the 95% interval."""
CONTRAST_COUNT: Final[int] = len(CONTRASTS)
CONTRAST_LEVEL: Final[float] = round(100 * (1 - 0.05 / CONTRAST_COUNT), 2)
"""99%, Bonferroni across 5."""
CONTROL_LEVEL: Final[float] = 95.0
C1_FACTOR: Final[float] = 0.98

# Budget: its own line of 20 GPU-process-hours, with a stop line for each stage.
FULL_RUN_PAIRS: Final[int] = 37 * 3
"""The full run's pairs: the 37 development months outside the screen, 3 seeds each."""
FULL_RUN_STAGE1_FITS: Final[int] = FULL_RUN_PAIRS * (OOF_GROUPS + 1)
"""The full run's stage 1 fits: one all-rows and `OOF_GROUPS` out-of-fold networks per pair."""
STOP_LINE_SCREEN_GPU_HOURS: Final[float] = 4.0
STOP_LINE_FULL_STAGE1_GPU_HOURS: Final[float] = 12.0
STOP_LINE_FULL_H3_GPU_HOURS: Final[float] = 3.0
STOP_LINE_TOTAL_GPU_HOURS: Final[float] = 20.0
FUTILITY_SHARE: Final[float] = 0.08
"""The screen stops the experiment when `H1`'s 3-seed mean MAE exceeds K1's by more than 8%."""
FAILED_CHAIN_SHARE: Final[float] = 0.05
SCREEN_MONTH_LIST: Final[tuple[str, ...]] = SCREEN_MONTHS


@dataclass(frozen=True)
class Job:
    """One pair of month and seed: its stage 1 fits, stage 2 fits, and fine-tunes.

    Attributes:
        stage: `S` (the screen) or `F` (the full run).
        month: The fold's test month.
        seed: The seed.
    """

    stage: StageType
    month: str
    seed: int


def plan_jobs(*, stage: StageType) -> list[Job]:
    """Return the pairs of one stage, in the order the launcher starts them.

    Args:
        stage: `S` (the 4 screen months) or `F` (the other 37 development months).

    Returns:
        The jobs.
    """
    country = RUN.country
    months = (
        list(country.screen_months)
        if stage == "S"
        else [month for month in country.dev_months if month not in country.screen_months]
    )
    return [Job(stage=stage, month=month, seed=seed) for month in months for seed in RUN.seeds]


def arms_of(*, stage: StageType) -> tuple[str, ...]:
    """Return the arms a stage runs: every arm in the screen, the main arms in the full run."""
    return SCREEN_ARMS if stage == "S" else FULL_ARMS


__all__ = ["HELD_WEEK_ANCHOR", "HELD_WEEK_PERIOD"]
