"""Experiment 804: the arms, the stages, and the advance rule of the K1 size and training sweep.

Every arm is K1-Ns (experiment 799's K1 plus NESO's embedded solar forecast column, 09:00 UTC)
with sizes or training settings changed. `SweepArm` states the changes. An arm that changes no
layer size keeps the initial weights of experiment 799's `GbK1` for the same seed
(`e00804_model`); an arm that changes a size cannot.

The stages are `S1` (the 13 one-change arms on the 4 screen months, 3 seeds), `S2` (the combined
arm on the screen months), and `C` (the confirmed arms on the 37 other development months). `C`
reads `scores/screen.json`, which `e00804_report.py screen` writes by the advance rule below.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Any, Final, Literal

from e00799_settings import (
    BASE_LR,
    BATCH,
    FINE_TUNE_LR,
    GB_799,
    STEP_ENS,
    STEP_FINETUNE,
    WEIGHT_DECAY,
    Arm,
    RunSettings,
    Step,
)

EXPERIMENT_ID: Final[int] = 804
EXPERIMENT_SLUG: Final[str] = "00804-national-demand-gb-part-5-k1-size-and-training-sweep"
BASE_EXPERIMENT_SLUG: Final[str] = "00799-national-demand-gb-part-2-k1-network"
"""The folder of experiment 799's data, whose `tables/` and stored K1 chains 804 only reads."""
K1_ARM: Final[str] = "k1"
"""Experiment 799's plain K1, the second, descriptive reference."""
REFERENCE_ARM: Final[str] = "k1-ns"
"""K1-Ns, K1 plus NESO's embedded solar forecast, which every contrast is made against."""
REFERENCE_EXPERIMENT_SLUG: Final[str] = "00802-national-demand-gb-part-2b-pvlive-oracle"
"""The folder of experiment 802's data, whose stored `k1-ns` chains 804 reads as the reference."""
REFERENCE_COMMIT: Final[str] = "e611216e4"
"""The commit of experiment 802's branch `ml-exp-pvlive-oracle-gb-part-2b` that defines K1-Ns."""
REFERENCE_CODE_FOLDER: Final[str] = "ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle"
NESO_SOLAR_COLUMNS: Final[tuple[str, ...]] = ("embedded_solar_forecast_gw",)
"""NESO's embedded solar forecast of the target hour, the one column K1-Ns adds to K1."""
REPRO_MONTH: Final[str] = "2025-07"
REPRO_SEED: Final[int] = 0
REPRO_MAE_TOLERANCE_MW: Final[float] = 15.0
"""The reproduction check passes if the refit's test MAE is this close to the stored one."""
REPRO_EPOCH_TOLERANCE: Final[int] = 3
"""... and each step's epochs differ by at most this many."""
SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
SCREEN_MONTHS: Final[tuple[str, ...]] = GB_799.country.screen_months
CONFIRM_MONTHS: Final[tuple[str, ...]] = tuple(
    month for month in GB_799.country.dev_months if month not in SCREEN_MONTHS
)
"""The 37 development months the screen did not use."""

ADVANCE_MARGIN_MW: Final[float] = 20.0
"""An arm advances when its screen MAE is at least this far below K1-Ns's."""
ADVANCE_MIN_MONTHS: Final[int] = 3
"""An arm must also beat K1-Ns in at least this many of the 4 screen months."""
CONFIRM_LEVEL: Final[float] = 97.5
"""The interval level of the 2 confirmation contrasts (Bonferroni across 2)."""
SLOW_CHAIN_FACTOR: Final[float] = 2.0
"""An arm whose mean chain time exceeds this many K1-Ns chains gets the stricter threshold."""
SLOW_CHAIN_THRESHOLD_SHARE: Final[float] = 0.02
"""That threshold: the gain must exceed this share of K1-Ns's MAE."""

AxisType = Literal[
    "reference", "width", "depth", "embedding", "dropout", "learning rate", "weight decay", "batch"
]


@dataclass(frozen=True)
class SweepArm:
    """One arm: K1 with the changes below.

    Attributes:
        name: The arm's name in folder names.
        axis: The settings axis the arm varies (`combined` arms use the axis `reference`).
        label: The arm in plain words.
        enc_hidden: Hidden units of the weather, date-time, and lag encoders (K1: 64).
        enc_layers: Hidden layers of the weather and date-time encoders (K1: 1).
        mixer_hidden: Hidden units of the mixer (K1: 64).
        mixer_layers: Hidden layers of the mixer (K1: 2).
        embedding: Width of the series embedding (K1: 8).
        dropout: Dropout of every layer that has dropout (K1: 0.1).
        lr_scale: A factor on both steps' learning rates (K1: 1).
        weight_decay: AdamW weight decay (K1: 1e-3).
        batch: Rows per batch (K1: 16,384).
        step1_max_epochs: The most epochs of step 1 (K1: 100).
    """

    name: str
    axis: AxisType
    label: str
    enc_hidden: int = 64
    enc_layers: int = 1
    mixer_hidden: int = 64
    mixer_layers: int = 2
    embedding: int = 8
    dropout: float = 0.1
    lr_scale: float = 1.0
    weight_decay: float = WEIGHT_DECAY
    batch: int = BATCH
    step1_max_epochs: int = STEP_ENS.max_epochs

    @property
    def resizes(self) -> bool:
        """Return whether the arm changes a layer size, and so cannot start from K1's weights."""
        return (
            self.enc_hidden != 64
            or self.enc_layers != 1
            or self.mixer_hidden != 64
            or self.mixer_layers != 2
            or self.embedding != 8
        )

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return the arm's two steps: 799's, with the learning rates and step 1's cap changed."""
        return (
            replace(STEP_ENS, lr=BASE_LR * self.lr_scale, max_epochs=self.step1_max_epochs),
            replace(STEP_FINETUNE, lr=FINE_TUNE_LR * self.lr_scale),
        )


ONE_CHANGE_ARMS: Final[tuple[SweepArm, ...]] = (
    SweepArm("enc128", "width", "encoders with 128 hidden units", enc_hidden=128),
    SweepArm("mix128", "width", "mixer with 128 hidden units", mixer_hidden=128),
    SweepArm(
        "all256", "width", "every hidden layer with 256 units", enc_hidden=256, mixer_hidden=256
    ),
    SweepArm("mix3", "depth", "mixer with 3 hidden layers", mixer_layers=3),
    SweepArm("enc2", "depth", "encoders with 2 hidden layers", enc_layers=2),
    SweepArm("emb16", "embedding", "series embedding 16 wide", embedding=16),
    SweepArm("drop0", "dropout", "no dropout", dropout=0.0),
    SweepArm("drop20", "dropout", "dropout 0.2", dropout=0.2),
    SweepArm("lr-up", "learning rate", "learning rates doubled", lr_scale=2.0),
    SweepArm(
        "lr-down",
        "learning rate",
        "learning rates halved, step 1 allowed 200 epochs",
        lr_scale=0.5,
        step1_max_epochs=200,
    ),
    SweepArm("wd-up", "weight decay", "weight decay 1e-2", weight_decay=1e-2),
    SweepArm("wd-down", "weight decay", "weight decay 1e-4", weight_decay=1e-4),
    SweepArm("batch4k", "batch", "batch of 4,096 rows", batch=4096),
)
"""The 13 arms of stage S1, in the order the launcher runs them."""
COMBINED_ARM: Final[str] = "combined"
ARM_NAMES: Final[tuple[str, ...]] = (*(arm.name for arm in ONE_CHANGE_ARMS), COMBINED_ARM)
REFERENCE_SWEEP_ARM: Final[SweepArm] = SweepArm(
    REFERENCE_ARM, "reference", "K1-Ns, K1 plus NESO's embedded solar forecast"
)
"""K1-Ns as a sweep arm with no change; stages `R` and `repro` refit it."""
BASE_ARM_799: Final[Arm] = Arm(
    name=REFERENCE_ARM,
    label="K1-Ns (NESO's embedded solar forecast)",
    origin="09utc",
    kind="main",
    add_weather=NESO_SOLAR_COLUMNS,
)
"""The 799 `Arm` that every 804 chain trains: 802's definition of K1-Ns, built from 799's class."""


def combine(*, kept: tuple[SweepArm, ...]) -> SweepArm:
    """Return the arm that applies the kept one-change arms together.

    Args:
        kept: The best advancing arm of each axis that advanced.

    Returns:
        The combined arm: every setting that a kept arm changes from K1-Ns's. Two kept arms of the
        same axis are refused, because the plan keeps one arm per axis.

    Raises:
        ValueError: If two kept arms share an axis.
    """
    axes = [arm.axis for arm in kept]
    if len(set(axes)) != len(axes):
        msg = f"the kept arms share an axis: {axes}"
        raise ValueError(msg)
    fields: dict[str, float | int] = {}
    for arm in kept:
        base = next(item for item in ONE_CHANGE_ARMS if item.name == arm.name)
        defaults = SweepArm("k1", "reference", "K1")
        for key in (
            "enc_hidden",
            "enc_layers",
            "mixer_hidden",
            "mixer_layers",
            "embedding",
            "dropout",
            "lr_scale",
            "weight_decay",
            "batch",
            "step1_max_epochs",
        ):
            if getattr(base, key) != getattr(defaults, key):
                fields[key] = getattr(base, key)
    return SweepArm(COMBINED_ARM, "reference", "the kept arms of each axis together", **fields)  # ty: ignore[invalid-argument-type]


def arm_by_name(*, name: str, combined: SweepArm | None = None) -> SweepArm:
    """Return an arm by name.

    Args:
        name: An arm name.
        combined: The combined arm, if the name is `combined`.

    Returns:
        The arm.

    Raises:
        KeyError: If the name is unknown, or is `combined` and no combined arm is given.
    """
    if name == REFERENCE_ARM:
        return REFERENCE_SWEEP_ARM
    if name == COMBINED_ARM:
        if combined is None:
            msg = "the combined arm exists only after the screen has chosen its parts"
            raise KeyError(msg)
        return combined
    for arm in ONE_CHANGE_ARMS:
        if arm.name == name:
            return arm
    msg = f"unknown arm {name}"
    raise KeyError(msg)


@dataclass(frozen=True)
class Stage:
    """One stage of the plan.

    Attributes:
        name: `S1`, `S2`, `C`, `repro`, or `R`.
        content: What the stage runs.
        chains: The most chains.
        estimate_gpu_hours: The plan's estimate, in GPU-process-hours.
        stop_line_gpu_hours: The stage's stop line.
    """

    name: str
    content: str
    chains: int
    estimate_gpu_hours: float
    stop_line_gpu_hours: float


STAGES: Final[tuple[Stage, ...]] = (
    Stage("S1", "the 13 one-change arms on the 4 screen months, 3 seeds", 156, 3.3, 5.0),
    Stage("S2", "the combined arm on the 4 screen months, 3 seeds", 12, 0.3, 0.5),
    Stage("C", "the confirmed arms on the 37 other months, 3 seeds", 222, 5.5, 8.0),
    Stage(
        "repro", "K1-Ns refitted once (2025-07, seed 0) to compare with 802's chain", 1, 0.01, 0.05
    ),
    Stage(
        "R", "K1-Ns refitted on all 41 months, 3 seeds, if 802's chains never arrive", 123, 1.2, 2.0
    ),
)
STAGE_BY_NAME: Final[dict[str, Stage]] = {stage.name: stage for stage in STAGES}
SWEEP_STOP_LINE_GPU_HOURS: Final[float] = 15.55
"""Every stage's stop line summed: the sweep stops here."""
ESTIMATE_OVERRUN_FACTOR: Final[float] = 2.0
"""The first chain of a stage may take this many times the plan's estimate per chain."""


@dataclass(frozen=True)
class Job:
    """One chain: one arm, test month, and seed.

    Attributes:
        phase: The stage.
        arm: The arm's name.
        month: The test month.
        seed: The seed.
    """

    phase: str
    arm: str
    month: str
    seed: int


def plan_jobs(*, phase: str, confirm_arms: tuple[str, ...] = ()) -> list[Job]:
    """Return the chains of a stage, in the order the launcher starts them.

    Args:
        phase: `S1`, `S2`, `C`, `repro`, or `R`.
        confirm_arms: The arms stage `C` confirms (from `scores/screen.json`).

    Returns:
        The jobs; the first chain of each stage measures its cost.

    Raises:
        ValueError: If the phase is unknown, or `C` has no arm.
    """
    if phase == "S1":
        names: tuple[str, ...] = tuple(arm.name for arm in ONE_CHANGE_ARMS)
        months = SCREEN_MONTHS
    elif phase == "S2":
        names, months = (COMBINED_ARM,), SCREEN_MONTHS
    elif phase == "repro":
        names, months = (REFERENCE_ARM,), (REPRO_MONTH,)
    elif phase == "R":
        names, months = (REFERENCE_ARM,), (*SCREEN_MONTHS, *CONFIRM_MONTHS)
    elif phase == "C":
        if not confirm_arms:
            msg = "stage C needs the arms that the screen advanced"
            raise ValueError(msg)
        names, months = confirm_arms, CONFIRM_MONTHS
    else:
        msg = f"unknown stage {phase}"
        raise ValueError(msg)
    return [
        Job(phase=phase, arm=name, month=month, seed=seed)
        for month in months
        for seed in ((REPRO_SEED,) if phase == "repro" else SEEDS)
        for name in names
    ]


RUN_SETTINGS: Final[RunSettings] = GB_799
"""Experiment 799's run settings, unchanged: the rows, folds, and inputs of K1."""


def arm_fingerprint(*, arm: SweepArm) -> str:
    """Return a sha256 of an arm's settings, which a finished chain records in its `done.json`.

    Args:
        arm: The sweep arm.

    Returns:
        The hash; a chain finished under other settings of the same arm name counts as unfinished.
    """
    return hashlib.sha256(json.dumps(asdict(arm), sort_keys=True).encode()).hexdigest()


def choose(*, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the advance rule: keep the best advancing arm per axis, and pick the arms to confirm.

    Args:
        rows: The screen rows of the one-change arms (`arm`, `axis`, `difference_mw`,
            `advances`).

    Returns:
        `kept` (arm names), `best_single` (the best advancing arm, or None), `combined` (the
        combined arm's fields when 2 or more axes are kept, else None), and `confirm` (the best
        single arm, or nothing).
    """
    kept: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r["difference_mw"]):
        if row["advances"] and row["axis"] not in kept:
            kept[row["axis"]] = row
    best = min(kept.values(), key=lambda r: r["difference_mw"]) if kept else None
    arms = tuple(next(a for a in ONE_CHANGE_ARMS if a.name == r["arm"]) for r in kept.values())
    combined = asdict(combine(kept=arms)) if len(arms) >= 2 else None
    return {
        "kept": [r["arm"] for r in kept.values()],
        "best_single": best["arm"] if best else None,
        "combined": combined,
        "confirm": [best["arm"]] if best else [],
    }
